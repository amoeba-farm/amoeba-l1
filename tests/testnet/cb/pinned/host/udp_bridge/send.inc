// Part of udp_bridge.cc, included only from there, in order (inside its anonymous namespace).
// Holds: the outbound path: GPU ring -> sendmmsg, pacing per host and per peer, and the per-peer
// transmit threads.

// ---------- outbound: GPU ring -> sendmmsg ----------

struct Out {  // one datagram ready to send
  int fd;
  uint16_t lane;
  sockaddr_in to;
  const uint8_t* bytes;
  uint32_t len;
  const uint8_t* shared = nullptr;
  uint32_t header_len = 0;
};

unsigned out_vectors(const Out& frame, iovec* parts) {
  const uint32_t first = frame.shared ? frame.header_len : frame.len;
  parts[0] = {const_cast<uint8_t*>(frame.bytes), first};
  if (!frame.shared) return 1;
  parts[1] = {const_cast<uint8_t*>(frame.shared), frame.len - first};
  return 2;
}

void count_sent(Bridge* b, uint16_t lane, uint64_t packets, uint64_t bytes) {
  b->add(C_SENT, packets);
  b->add(C_BYTES_OUT, bytes);
  b->add(C_OUT_LANE + lane, packets);
  b->add(C_OUT_BYTES_LANE + lane, bytes);
}

bool same_destination(const Out& a, const Out& b) {
  return a.fd == b.fd && a.len == b.len && a.to.sin_port == b.to.sin_port &&
         a.to.sin_addr.s_addr == b.to.sin_addr.s_addr;
}

double pace_rate_for(const Bridge* b, uint32_t addr, uint32_t peer_key = 0) {
  for (unsigned k = 0; k < b->peer_pace_override_count; ++k)
    if (b->peer_pace_overrides[k].addr == addr && b->peer_pace_overrides[k].peer_key == peer_key && peer_key != 0)
      return b->peer_pace_overrides[k].bytes_per_ns;
  for (unsigned k = 0; k < b->peer_pace_override_count; ++k)
    if (b->peer_pace_overrides[k].addr == addr && b->peer_pace_overrides[k].peer_key == 0)
      return b->peer_pace_overrides[k].bytes_per_ns;
  return b->pace_bytes_per_ns;
}

bool is_bulk_frame(const Out& d) {
  // Never pace or bulk-queue lane 0 (consensus control/votes/replies) or small (<256 B) control/want frames.
  return (d.lane & 1) == 1 && d.len >= 256;
}

bool is_remote_addr(const Bridge* b, uint32_t addr) {
  return b->pace_loopback || (ntohl(addr) >> 24) != 127;
}

bool paced(const Bridge* b, const Out& d) {
  if (!is_bulk_frame(d) || !is_remote_addr(b, d.to.sin_addr.s_addr)) return false;
  return pace_rate_for(b, d.to.sin_addr.s_addr) > 0;
}

// Take `bytes` from a destination's token bucket (legacy single-thread fallback path).
void pace_take(Bridge* b, uint32_t addr, uint64_t bytes) {
  const double rate = pace_rate_for(b, addr);
  if (rate <= 0) return;
  Bridge::Pace* p = nullptr;
  for (unsigned k = 0; k < b->paces; ++k)
    if (b->pace[k].addr == addr) p = &b->pace[k];
  if (!p) {
    p = &b->pace[b->paces < 16 ? b->paces++ : 15];
    *p = {addr, b->pace_burst, now_ns(), rate};
  }
  const double want = std::min(double(bytes), b->pace_burst);
  uint64_t t = now_ns();
  const uint64_t began = t;
  for (;;) {
    p->tokens = std::min(b->pace_burst, p->tokens + double(t - p->at) * p->bytes_per_ns);
    p->at = t;
    if (p->tokens >= want || b->stop.load(std::memory_order_relaxed)) break;
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
    t = now_ns();
  }
  p->tokens -= double(bytes);
  if (t != began) {
    b->pace_waits.fetch_add(1, std::memory_order_relaxed);
    b->pace_wait_ns.fetch_add(t - began, std::memory_order_relaxed);
  }
}

Bridge::HostPace* host_pace_get(Bridge* b, uint32_t addr, double rate_bytes_per_ns) {
  if (rate_bytes_per_ns <= 0) return nullptr;
  const unsigned n = b->host_pace_count.load(std::memory_order_acquire);
  for (unsigned i = 0; i < n; ++i)
    if (b->host_paces[i]->addr == addr) return b->host_paces[i].get();
  std::lock_guard<std::mutex> g(b->host_pace_lock);
  const unsigned cur = b->host_pace_count.load(std::memory_order_relaxed);
  for (unsigned i = 0; i < cur; ++i)
    if (b->host_paces[i]->addr == addr) return b->host_paces[i].get();
  if (cur >= Bridge::MAX_TX_PEERS) return nullptr;
  auto hp = std::make_unique<Bridge::HostPace>();
  hp->addr = addr;
  hp->bytes_per_ns = rate_bytes_per_ns;
  hp->pace_burst = b->pace_burst > 0 ? b->pace_burst : double(131072);
  hp->tokens = hp->pace_burst;
  hp->pace_at = now_ns();
  Bridge::HostPace* raw = hp.get();
  b->host_paces[cur] = std::move(hp);
  b->host_pace_count.store(cur + 1, std::memory_order_release);
  return raw;
}

void host_pace_take(Bridge* b, Bridge::PeerTx* p, Bridge::HostPace* hp, uint64_t bytes) {
  const double want = std::min(double(bytes), hp->pace_burst);
  uint64_t t = now_ns();
  const uint64_t began = t;
  for (;;) {
    double need_ns = 0;
    bool got = false;
    {
      std::lock_guard<std::mutex> g(hp->mu);
      t = now_ns();  // monotonic read inside lock prevents unsigned (t - pace_at) underflow across threads!
      if (t > hp->pace_at) {
        hp->tokens = std::min(hp->pace_burst, hp->tokens + double(t - hp->pace_at) * hp->bytes_per_ns);
        hp->pace_at = t;
      }
      if (hp->tokens >= want || b->peer_tx_stop.load(std::memory_order_relaxed)) {
        hp->tokens -= double(bytes);
        got = true;
      } else {
        need_ns = (want - hp->tokens) / hp->bytes_per_ns;
      }
    }
    if (got) break;
    if (need_ns > 2000000.0) {
      const long slp = long(std::min(need_ns - 1000000.0, 2000000.0));
      timespec ts{0, slp};
      nanosleep(&ts, nullptr);
    } else if (t - began > 200000ull) {
      sched_yield();
    } else {
#if defined(__x86_64__) || defined(__i386__)
      _mm_pause();
#endif
    }
    t = now_ns();
  }
  if (t != began) {
    p->pace_waits.fetch_add(1, std::memory_order_relaxed);
    p->pace_wait_ns.fetch_add(t - began, std::memory_order_relaxed);
    b->pace_waits.fetch_add(1, std::memory_order_relaxed);
    b->pace_wait_ns.fetch_add(t - began, std::memory_order_relaxed);
  }
}

void pace_take_peer(Bridge* b, Bridge::PeerTx* p, uint64_t bytes) {
  if (p->host_pace) {
    host_pace_take(b, p, p->host_pace, bytes);
    return;
  }
  if (p->bytes_per_ns <= 0) return;
  const double want = std::min(double(bytes), p->pace_burst);
  uint64_t t = now_ns();
  const uint64_t began = t;
  for (;;) {
    p->tokens = std::min(p->pace_burst, p->tokens + double(t - p->pace_at) * p->bytes_per_ns);
    p->pace_at = t;
    if (p->tokens >= want || b->peer_tx_stop.load(std::memory_order_relaxed)) break;
    const double deficit = want - p->tokens;
    const double need_ns = deficit / p->bytes_per_ns;
    if (need_ns > 2000000.0) {
      // Only sleep for multi-millisecond waits (slow/throttled peers): avoids Linux nanosleep
      // oversleep hurting 100-1000 Mbps pacing accuracy while keeping slow peers at ~0% CPU.
      const long slp = long(std::min(need_ns - 1000000.0, 2000000.0));
      timespec ts{0, slp};
      nanosleep(&ts, nullptr);
    } else if (t - began > 200000ull) {
      sched_yield();
    } else {
#if defined(__x86_64__) || defined(__i386__)
      _mm_pause();
#endif
    }
    t = now_ns();
  }
  p->tokens -= double(bytes);
  if (t != began) {
    p->pace_waits.fetch_add(1, std::memory_order_relaxed);
    p->pace_wait_ns.fetch_add(t - began, std::memory_order_relaxed);
    b->pace_waits.fetch_add(1, std::memory_order_relaxed);
    b->pace_wait_ns.fetch_add(t - began, std::memory_order_relaxed);
  }
}

// Fragment trace: datagrams o[0..n) left through sendmmsg (WIRE_SENT) or were lost to a hard error.
void trace_sent(const Out* o, unsigned n, uint8_t event = ftrace::WIRE_SENT) {
  for (unsigned k = 0; k < n; ++k) {
    const uint32_t first = o[k].shared ? o[k].header_len : o[k].len;
    ftrace::frame(ftrace::parse_datagram(o[k].bytes, first, o[k].shared, o[k].shared ? o[k].len - first : 0),
                  event, event);
  }
}

inline bool peer_is_paced(const Bridge::PeerTx* peer) {
  return peer->host_pace != nullptr || peer->bytes_per_ns > 0;
}

// Let Linux segment an adjacent run of equal-size datagrams. The stack
// emits each original datagram to the original peer, in the original order.
unsigned send_segments_ex(Bridge* b, Bridge::PeerTx* peer, Out* records, unsigned n) {
  const auto& first = records[0];
  const unsigned limit = 65507 / first.len;
  unsigned group = 1;
  const bool pacing = peer ? peer_is_paced(peer) : paced(b, first);
  const double burst = peer ? peer->pace_burst : b->pace_burst;
  while (group < n && group < limit && same_destination(first, records[group]) &&
         (!pacing || double(group + 1) * first.len <= burst)) ++group;
  if (group < 2) return 0;
  if (pacing) {
    if (peer) pace_take_peer(b, peer, uint64_t(group) * first.len);
    else pace_take(b, first.to.sin_addr.s_addr, uint64_t(group) * first.len);
  }
  iovec parts[BATCH * 2];
  unsigned pieces = 0;
  for (unsigned k = 0; k < group; ++k)
    pieces += out_vectors(records[k], parts + pieces);
  alignas(cmsghdr) unsigned char control[CMSG_SPACE(sizeof(uint16_t))]{};
  msghdr message{};
  message.msg_name = &records[0].to;
  message.msg_namelen = sizeof first.to;
  message.msg_iov = parts;
  message.msg_iovlen = pieces;
  message.msg_control = control;
  message.msg_controllen = sizeof control;
  auto* option = CMSG_FIRSTHDR(&message);
  option->cmsg_level = IPPROTO_UDP;
  option->cmsg_type = UDP_SEGMENT;
  option->cmsg_len = CMSG_LEN(sizeof(uint16_t));
  const auto segment = uint16_t(first.len);
  memcpy(CMSG_DATA(option), &segment, sizeof segment);
  if (sendmsg(first.fd, &message, 0) < 0) {
    if (errno == ENOPROTOOPT || errno == EOPNOTSUPP || errno == EINVAL)
      b->segment_tx.store(false, std::memory_order_relaxed);
    return 0;
  }
  count_sent(b, first.lane & 1, group, uint64_t(group) * first.len);
  if (ftrace::on) trace_sent(records, group);
  if (peer) {
    peer->sent_pkts.fetch_add(group, std::memory_order_relaxed);
    peer->sent_bytes.fetch_add(uint64_t(group) * first.len, std::memory_order_relaxed);
  }
  b->segment_calls.fetch_add(1, std::memory_order_relaxed);
  b->segmented_packets.fetch_add(group, std::memory_order_relaxed);
  return group;
}

// Send `n` datagrams in order, grouped into sendmmsg calls by socket. EAGAIN/ENOBUFS: wait and
// try again (the ring stays). Any other error: that datagram is lost on the wire, counted.
void send_all_ex(Bridge* b, Bridge::PeerTx* peer, Out* o, unsigned n) {
  unsigned i = 0;
  while (i < n) {
    if (b->segment_tx.load(std::memory_order_relaxed)) {
      const unsigned sent = send_segments_ex(b, peer, o + i, n - i);
      if (sent) { i += sent; continue; }
    }
    unsigned j = i + 1;
    const bool pacing = peer ? peer_is_paced(peer) : paced(b, o[i]);
    const double burst = peer ? peer->pace_burst : b->pace_burst;
    uint64_t group_bytes = o[i].len;
    while (j < n && j - i < BATCH && o[j].fd == o[i].fd) {
      if (b->segment_tx.load(std::memory_order_relaxed) && j + 1 < n && same_destination(o[j], o[j + 1])) break;
      if (pacing && (o[j].to.sin_addr.s_addr != o[i].to.sin_addr.s_addr ||
                     double(group_bytes + o[j].len) > burst)) break;
      if (!peer && pacing != paced(b, o[j])) break;
      group_bytes += o[j].len;
      ++j;
    }
    if (pacing) {
      if (peer) pace_take_peer(b, peer, group_bytes);
      else pace_take(b, o[i].to.sin_addr.s_addr, group_bytes);
    }
    mmsghdr msgs[BATCH];
    iovec iov[BATCH][2];
    for (unsigned k = i; k < j; ++k) {
      memset(&msgs[k - i], 0, sizeof msgs[k - i]);
      msgs[k - i].msg_hdr.msg_iov = iov[k - i];
      msgs[k - i].msg_hdr.msg_iovlen = out_vectors(o[k], iov[k - i]);
      msgs[k - i].msg_hdr.msg_name = &o[k].to;
      msgs[k - i].msg_hdr.msg_namelen = sizeof o[k].to;
    }
    int sent = sendmmsg(o[i].fd, msgs, j - i, 0);
    if (sent < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ENOBUFS || errno == EINTR) {
        const bool stopping = peer ? b->peer_tx_stop.load(std::memory_order_relaxed)
                                   : b->stop.load(std::memory_order_relaxed);
        if (stopping) return;
        if (!peer) ++b->tx.retries;
        continue;
      }
      b->add(C_SEND_ERRORS, 1);
      if (ftrace::on) trace_sent(o + i, 1, ftrace::SEND_ERROR);
      sent = 1;
    } else {
      const auto lane = o[i].lane & 1;
      uint64_t bytes = 0;
      for (int k = 0; k < sent; ++k) bytes += o[i + k].len;
      count_sent(b, lane, sent, bytes);
      if (ftrace::on) trace_sent(o + i, unsigned(sent));
      if (peer) {
        peer->sent_pkts.fetch_add(unsigned(sent), std::memory_order_relaxed);
        peer->sent_bytes.fetch_add(bytes, std::memory_order_relaxed);
      }
    }
    i += unsigned(sent);
  }
}

void send_all(Bridge* b, Out* o, unsigned n) { send_all_ex(b, nullptr, o, n); }

void* peer_tx_worker(void* arg) {
  auto* p = static_cast<Bridge::PeerTx*>(arg);
  Bridge* b = p->owner;
  pthread_setname_np(pthread_self(), "bridge-peer");
  Out batch[BATCH];
  unsigned idle = 0;
  // Host idle (idle.inc): the 20 us naps below while the process is busy; once it is quiet, a wait the
  // producer's note ends (the transmit or relay thread notes every batch it queues).
  idle::Backoff idle_rest(idle::PEER);
  auto queued = [b, p] {
    return b->peer_tx_stop.load(std::memory_order_relaxed) ||
           p->head.load(std::memory_order_acquire) != p->tail.load(std::memory_order_relaxed);
  };
  for (;;) {
    const uint64_t head = p->head.load(std::memory_order_acquire);
    uint64_t tail = p->tail.load(std::memory_order_relaxed);
    if (head == tail) {
      // Stop follows the producers' last publish. Recheck the cursor after observing it.
      if (b->peer_tx_stop.load(std::memory_order_acquire) && p->head.load(std::memory_order_acquire) == tail) break;
      if (++idle < 4000) {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
      } else if (idle_rest.rest(now_ns(), idle::no_fds, queued) == idle::Phase::hot) {
        timespec ts{0, 20000};  // 20 us idle sleep (low range-boundary wakeup jitter)
        nanosleep(&ts, nullptr);
      }
      continue;
    }
    idle = 0;
    const uint64_t avail = head - tail;
    uint64_t prev_max = p->max_depth.load(std::memory_order_relaxed);
    while (avail > prev_max && !p->max_depth.compare_exchange_weak(prev_max, avail, std::memory_order_relaxed)) {}
    const unsigned n = unsigned(std::min<uint64_t>(avail, BATCH));
    for (unsigned k = 0; k < n; ++k) {
      const auto& s = p->ring[(tail + k) & p->mask];
      Out& d = batch[k];
      d.fd = s.fd;
      d.lane = s.lane;
      d.to = s.to;
      d.bytes = s.bytes;
      d.len = s.len;
      d.shared = nullptr;
      d.header_len = 0;
    }
    send_all_ex(b, p, batch, n);
    p->tail.store(tail + n, std::memory_order_release);
  }
  return nullptr;
}

Bridge::PeerTx* peer_tx_get(Bridge* b, const sockaddr_in& to, uint32_t peer_key) {
  const uint32_t addr = to.sin_addr.s_addr;
  const uint16_t port = b->per_peer_all && (ntohl(addr) >> 24) == 127 && !peer_key ? to.sin_port : 0;
  const auto matches = [&](const Bridge::PeerTx& peer) {
    return peer.addr == addr && peer.port == port && (port || peer.peer_key == peer_key);
  };
  const unsigned n = b->peer_tx_count.load(std::memory_order_acquire);
  for (unsigned i = 0; i < n; ++i)
    if (matches(*b->peer_tx[i])) return b->peer_tx[i].get();
  std::lock_guard<std::mutex> g(b->peer_tx_lock);
  const unsigned cur = b->peer_tx_count.load(std::memory_order_relaxed);
  for (unsigned i = 0; i < cur; ++i)
    if (matches(*b->peer_tx[i])) return b->peer_tx[i].get();
  if (cur >= Bridge::MAX_TX_PEERS || b->peer_tx_stop.load(std::memory_order_acquire)) return nullptr;
  auto p = std::make_unique<Bridge::PeerTx>();
  p->owner = b;
  p->addr = addr;
  p->peer_key = peer_key;
  p->port = port;
  p->pace_burst = b->pace_burst > 0 ? b->pace_burst : double(131072);
  p->tokens = p->pace_burst;
  p->pace_at = now_ns();
  if (!is_remote_addr(b, addr)) {
    // Never pace loopback (e.g., 2x2 follower-to-follower loopback relay forwarding).
    p->bytes_per_ns = 0;
    p->host_pace = nullptr;
  } else {
    // Check if there is an explicit per-validator override (ip#key=mbps).
    bool has_explicit_key = false;
    for (unsigned k = 0; k < b->peer_pace_override_count; ++k)
      if (b->peer_pace_overrides[k].addr == addr && b->peer_pace_overrides[k].peer_key == peer_key && peer_key != 0)
        has_explicit_key = true;
    const double rate = pace_rate_for(b, addr, peer_key);
    if (has_explicit_key) {
      p->bytes_per_ns = rate;
      p->host_pace = nullptr;
    } else if (rate > 0) {
      // Share per-host (per-IP) aggregate token bucket so co-located followers on a 2x2 box
      // never burst 2x the NIC limit while keeping independent per-validator TX threads.
      p->bytes_per_ns = 0;
      p->host_pace = host_pace_get(b, addr, rate);
    }
  }
  p->cap = b->peer_tx_queue_cap;
  p->mask = p->cap - 1;
  p->ring.reset(new Bridge::PeerTxSlot[p->cap]);  // uninitialized: avoids page-fault stall on first bulk packet
  Bridge::PeerTx* raw = p.get();
  if (pthread_create(&raw->thread, nullptr, peer_tx_worker, raw) != 0) return nullptr;
  raw->started = true;
  b->peer_tx[cur] = std::move(p);
  b->peer_tx_count.store(cur + 1, std::memory_order_release);
  return raw;
}

// Called with the producer lock held and the accepted prefix already published.
bool peer_tx_wait_room(Bridge* b, Bridge::PeerTx* p, uint64_t head, uint64_t& tail) {
  tail = p->tail.load(std::memory_order_acquire);
  if (head - tail < p->cap) return true;
  const uint64_t now = now_ns();
  if (p->congested && now >= p->congested_until_ns) p->congested = false;
  // A full queue is backpressure only for a bounded time (peer_tx_stall_ns, default 25 ms), whatever
  // TC_BRIDGE_TX_PEER_DROP says: this thread serves every peer, so an unbounded wait on one wedged peer stopped
  // every follower's datagrams at once (a four-validator run, 4 December; bridge-drop/bridge_wedged_peer_test.cc).
  // After the bound the peer is isolated as with TC_BRIDGE_TX_PEER_DROP=1: its datagrams are dropped (counted)
  // for 10 ms windows until its queue has room; the card asks for what it lost. PEER_DROP=0 with
  // TC_BRIDGE_TX_PEER_STALL_US=0 keeps the unbounded wait.
  if (p->congested || (b->peer_tx_drop && !b->peer_tx_stall_ns)) return false;
  const uint64_t t0 = now;
  for (;;) {
    tail = p->tail.load(std::memory_order_acquire);
    if (head - tail < p->cap) break;
    if (b->stop.load(std::memory_order_relaxed) || b->peer_tx_stop.load(std::memory_order_relaxed)) return false;
    const uint64_t cur_ns = now_ns();
    const uint64_t elapsed = cur_ns - t0;
    if ((b->peer_tx_drop || b->peer_tx_stall_ns) && elapsed >= b->peer_tx_stall_ns) {
      p->congested = true;
      p->congested_until_ns = cur_ns + 10000000ull;  // 10 ms fast-drop window before re-probing
      return false;
    }
    if (elapsed > 200000ull) {
      timespec ts{0, 100000};  // 100 us sleep while backpressured: zero CPU starvation of peer workers
      nanosleep(&ts, nullptr);
    } else if (elapsed > 50000ull) {
      sched_yield();
    } else {
#if defined(__x86_64__) || defined(__i386__)
      _mm_pause();
#endif
    }
  }
  return true;
}

struct PeerPacket {
  Out frame;
  const uint8_t* prefix;
  uint32_t prefix_len;
};

// Keep all bytes (including shared card payloads and transient relay headers) in the peer's
// slots before retiring the source records. Publish once per batch, or per available prefix
// when a bounded queue must drain before it can hold the remainder.
unsigned peer_tx_enqueue_batch(Bridge* b, Bridge::PeerTx* p, const PeerPacket* const* packets, unsigned n) {
  std::lock_guard<std::mutex> lock(p->enqueue_mu);
  uint64_t head = p->head.load(std::memory_order_relaxed);
  uint64_t tail = p->tail.load(std::memory_order_acquire);
  if (head - tail < p->cap / 2) p->congested = false;
  for (unsigned i = 0; i < n;) {
    if (head - tail == p->cap && !peer_tx_wait_room(b, p, head, tail)) {
      if (b->stop.load(std::memory_order_relaxed) || b->peer_tx_stop.load(std::memory_order_relaxed)) return i;
      p->drops.fetch_add(n - i, std::memory_order_relaxed);
      b->peer_queue_drops.fetch_add(n - i, std::memory_order_relaxed);
      if (ftrace::on) for (; i < n; ++i) trace_sent(&packets[i]->frame, 1, ftrace::PEERQ_DROP);
      return n;
    }
    const unsigned end = i + std::min<uint64_t>(n - i, p->cap - (head - tail));
    for (; i < end; ++i, ++head) {
      const PeerPacket& packet = *packets[i];
      const Out& d = packet.frame;
      const uint32_t prefix_len = packet.prefix_len;
      auto& slot = p->ring[head & p->mask];
      slot.fd = d.fd;
      slot.lane = d.lane;
      slot.to = d.to;
      slot.len = uint16_t(prefix_len + d.len);
      const unsigned first = d.shared ? d.header_len : d.len;
      if (prefix_len) memcpy(slot.bytes, packet.prefix, prefix_len);
      memcpy(slot.bytes + prefix_len, d.bytes, first);
      if (d.shared) memcpy(slot.bytes + prefix_len + first, d.shared, d.len - first);
    }
    p->head.store(head, std::memory_order_release);
    // Host idle (idle.inc): a sender asleep on an empty queue wakes now, not when its wait runs out (this thread may
    // go on to wait for room in that very queue, peer_tx_wait_room, and must not wait for a sleeping drain).
    idle::note(now_ns());
  }
  return n;
}

bool peer_tx_enqueue_raw(Bridge* b, int fd, uint16_t lane, const sockaddr_in& to, uint32_t peer_key,
                         const uint8_t* prefix, uint32_t prefix_len,
                         const uint8_t* body1, uint32_t body1_len,
                         const uint8_t* body2 = nullptr, uint32_t body2_len = 0) {
  if (prefix_len + body1_len + body2_len > TC_WIRE_FRAME_MAX + 24) { b->add(C_SEND_ERRORS, 1); return false; }
  auto* peer = peer_tx_get(b, to, peer_key);
  const Out d{fd, lane, to, body1, body1_len + body2_len, body2, body1_len};
  const PeerPacket packet{d, prefix, prefix_len};
  const PeerPacket* single = &packet;
  return peer && peer_tx_enqueue_batch(b, peer, &single, 1);
}

uint32_t peer_tx_key_for(const Out& d) {
  const uint32_t first = d.shared ? d.header_len : d.len;
  if (first >= 34 && d.bytes[0] == 2 && d.bytes[6] == 2) {
    const uint32_t dst_id = (uint32_t(d.bytes[30]) << 24) | (uint32_t(d.bytes[31]) << 16) |
                            (uint32_t(d.bytes[32]) << 8) | uint32_t(d.bytes[33]);
    if (dst_id >= 1 && dst_id <= 16) return dst_id;
  }
  return ntohs(d.to.sin_port);
}

void stop_peer_tx(Bridge* b) {
  b->peer_tx_stop.store(true, std::memory_order_release);
  idle::wake_all();  // a sender asleep on its queue sees the stop now
  const unsigned n = b->peer_tx_count.load(std::memory_order_acquire);
  for (unsigned i = 0; i < n; ++i) {
    if (b->peer_tx[i] && b->peer_tx[i]->started) {
      pthread_join(b->peer_tx[i]->thread, nullptr);
      b->peer_tx[i]->started = false;
    }
  }
}
