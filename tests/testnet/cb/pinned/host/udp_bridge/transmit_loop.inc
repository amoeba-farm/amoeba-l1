// Part of udp_bridge.cc, included only from there, in order (inside its anonymous namespace).
// Holds: dispatch_out, the outbound poll, the receive/transmit/copier threads, the ingest kernel's stop
// and release().

// Send control first. Only remote relay traffic enters the relay topology. Direct bulk
// fanout keeps the card's order within each peer and makes a whole batch visible at once.
void dispatch_out(Bridge* b, Out* o, unsigned m) {
  if (!b->per_peer_tx && b->relay.mode != Bridge::RelayMode::leader) {
    send_all(b, o, m);
    return;
  }
  Out fast[BATCH];
  Out bulk[BATCH];
  unsigned nf = 0, nb = 0;
  for (unsigned i = 0; i < m; ++i) {
    const bool remote = is_remote_addr(b, o[i].to.sin_addr.s_addr);
    if (((remote || b->per_peer_all) && is_bulk_frame(o[i])) ||
        (remote && b->relay.mode == Bridge::RelayMode::leader && is_relay_body_out(o[i]))) {
      bulk[nb++] = o[i];
    } else {
      fast[nf++] = o[i];
    }
  }
  if (nf) send_all(b, fast, nf);
  nf = 0;
  struct Group { Bridge::PeerTx* peer; const PeerPacket* packets[BATCH]; unsigned count; };
  Group groups[Bridge::MAX_TX_PEERS];
  PeerPacket packets[BATCH];
  uint8_t relay_headers[BATCH][16];
  unsigned ng = 0;
  for (unsigned i = 0; i < nb; ++i) {
    const auto& d = bulk[i];
    auto enqueue = [&](const sockaddr_in& to, uint32_t key, const uint8_t* relay_header) {
      auto* peer = peer_tx_get(b, to, key);
      if (!peer) return false;
      packets[i] = {d, nullptr, 0};
      if (relay_header) {
        memcpy(relay_headers[i], relay_header, sizeof relay_headers[i]);
        packets[i].frame.to = to;
        packets[i].prefix = relay_headers[i];
        packets[i].prefix_len = sizeof relay_headers[i];
      }
      unsigned g = 0;
      while (g < ng && groups[g].peer != peer) ++g;
      if (g == ng) { groups[g].peer = peer; groups[g].count = 0; ++ng; }
      groups[g].packets[groups[g].count++] = &packets[i];
      return true;
    };
    if (b->relay.mode == Bridge::RelayMode::leader && is_remote_addr(b, d.to.sin_addr.s_addr) &&
        relay_dispatch_leader(b, d, enqueue)) continue;
    if (!b->per_peer_tx || !enqueue(d.to, peer_tx_key_for(d), nullptr)) fast[nf++] = d;
  }
  for (unsigned g = 0; g < ng; ++g) {
    const auto& group = groups[g];
    for (unsigned i = peer_tx_enqueue_batch(b, group.peer, group.packets, group.count); i < group.count; ++i)
      fast[nf++] = bulk[group.packets[i] - packets];
  }
  if (nf) send_all(b, fast, nf);
}

#ifdef TC_BRIDGE_IMPAIR
void hold(Bridge* b, const Out& d, uint64_t at) {
  Held h{d.fd, d.to, std::vector<uint8_t>(d.bytes, d.bytes + d.len), d.lane};
  b->held.emplace(at, std::move(h));
}

void release_held(Bridge* b, uint64_t now) {
  while (!b->held.empty() && b->held.begin()->first <= now) {
    Held h = std::move(b->held.begin()->second);
    b->held.erase(b->held.begin());
    Out d{h.fd, h.lane, h.to, h.bytes.data(), uint32_t(h.bytes.size())};
    send_all(b, &d, 1);
    b->add(C_IMPAIR_HELD, 1);
  }
}

// TEST ONLY: the frame's bytes, reading through a shared payload reference.
uint32_t frame_byte(const Out& d, uint32_t i) {
  const uint32_t first = d.shared ? d.header_len : d.len;
  return i < first ? d.bytes[i] : (i < d.len ? d.shared[i - first] : 0u);
}
uint64_t frame_le(const Out& d, uint32_t at, unsigned bytes) {
  uint64_t v = 0;
  for (unsigned i = 0; i < bytes; ++i) v |= uint64_t(frame_byte(d, at + i)) << (8 * i);
  return v;
}
// A directed drop reads the transport envelope (destination id at 30, big-endian) and, for a
// control frame, the term-wire header (kind at payload+52, phase +56, target position +68).
bool directed_drop(Impair& m, const Out& d) {
  constexpr uint32_t payload = 42 + 64;
  if (m.drops.empty() || d.len <= payload) return false;
  auto be32 = [&](uint32_t at) {
    return (frame_byte(d, at) << 24) | (frame_byte(d, at + 1) << 16) | (frame_byte(d, at + 2) << 8) | frame_byte(d, at + 3);
  };
  const uint32_t dst = be32(30), src = be32(26);
  for (auto& r : m.drops) {
    if (!r.armed || r.dst != dst || (r.src && r.src != src)) continue;
    bool hit = false;
    if (r.kind == 1001 || r.kind == 1002) {
      static const char want[] = "TC/bwant/v1";
      bool tagged = d.lane == 1;
      for (unsigned i = 0; tagged && i < sizeof(want); ++i) tagged = frame_byte(d, 42 + i) == uint8_t(want[i]);
      const uint32_t total = uint32_t(frame_le(d, 90, 4));
      const uint32_t first = uint32_t(frame_le(d, payload, 4));
      hit = tagged && (r.kind == 1001 ? (total == 1 || first == 1 || first == 4) : (total == 8 && first == 2));
    } else if (d.lane == 0 && d.len >= payload + 76) {
      const uint32_t kind = uint32_t(frame_le(d, payload + 52, 4)), phase = uint32_t(frame_le(d, payload + 56, 4));
      const uint64_t pos = frame_le(d, payload + 68, 8);
      hit = kind == r.kind && (!r.phase || phase == r.phase) &&
            (r.kind == 0x53544154u || (r.kind == 3 ? pos == r.pos : pos >= r.pos));
    }
    if (hit) { r.armed = false; return true; }
  }
  return false;
}

// Apply the test impairment to `n` outbound datagrams; what goes now is compacted into o[0..ret).
unsigned impair_out(Bridge* b, Out* o, unsigned n, uint64_t now) {
  Impair& m = b->impair;
  if (!m.any()) return n;
  unsigned w = 0;
  for (unsigned i = 0; i < n; ++i) {
    Out d = o[i];
    if (directed_drop(m, d) || cut_matches(m, d.to.sin_addr.s_addr, d.to.sin_port, now) ||
        (m.loss > 0 && b->rng.unit() * 100 < m.loss)) {
      b->add(C_IMPAIR_DROPPED, 1);
      continue;
    }
    int copies = (m.dup > 0 && b->rng.unit() * 100 < m.dup) ? 2 : 1;
    if (copies == 2) b->add(C_IMPAIR_DUPLICATED, 1);
    for (int c = 0; c < copies; ++c) {
      double ms = m.delay + (m.jitter > 0 ? b->rng.unit() * m.jitter : 0);
      if (m.reorder > 0 && b->rng.unit() * 100 < m.reorder) ms += m.reorder_ms;
      if (ms > 0) {
        // Delayed: sent from the held queue at its time. The
        // record's bytes are copied, so the ring slot is free once the tail moves.
        hold(b, d, now + uint64_t(ms * 1e6));
      } else {
        o[w++] = d;
      }
    }
  }
  return w;
}
#endif

bool mirror_slots(Bridge* b, uint64_t from, uint64_t until) {
  const uint64_t count = until - from;
  if (!count) return true;
  const uint64_t first = from & b->out_mask;
  const uint64_t span = std::min(count, b->out_cap - first);
  return cu_ok(cuMemcpyDtoHAsync(b->out_records + first * REC, b->d_out_records + first * REC,
                                span * REC, b->out_stream), "D2H slots") &&
      (span == count || cu_ok(cuMemcpyDtoHAsync(b->out_records, b->d_out_records,
                                               (count - span) * REC, b->out_stream), "D2H slots (wrap)")) &&
      cu_ok(cuStreamSynchronize(b->out_stream), "out stream");
}

void tx_note(uint64_t* hist, uint64_t& max, uint64_t& total, uint64_t ns) {
  if (ns > max) max = ns;
  total += ns;
  uint64_t us = ns / 1000; unsigned k = 0;
  while (us && k < 15) { us >>= 1; ++k; }
  ++hist[k];
}

bool poll_out_inner(Bridge* b, uint64_t now);
// Section 12.10: poll_out with the outbound stamps around it.
bool poll_out(Bridge* b, uint64_t now) {
  auto& t = b->tx;
  const uint64_t t0 = now_ns();
  if (t.last_pass && t0 - t.last_pass > t.gap_max) t.gap_max = t0 - t.last_pass;
  t.last_pass = t0;
  const uint64_t tail0 = b->tail;
  const bool moved = poll_out_inner(b, now);
  if (moved && b->tail != tail0) {
    const uint64_t t1 = now_ns();
    t.busy_ns += t1 - t0;  // passes that sent something
    uint64_t unused = 0;
    if (t.waiting_since) tx_note(t.lag_hist, t.lag_max, unused, t1 - t.waiting_since);
    ++t.batches;
    t.datagrams += b->tail - tail0;
    t.waiting_since = 0;
  }
  return moved;
}

bool poll_out_inner(Bridge* b, uint64_t now) {
  uint64_t head;
  if (b->out_hybrid) {
    head = b->mirrored_head;
    if (head == b->tail) {
      head = __atomic_load_n(b->out_head, __ATOMIC_ACQUIRE);
      const uint64_t m0 = now_ns();
      if (head - b->tail > b->out_cap || !mirror_slots(b, b->tail, head)) return false;
      if (head != b->tail) { tx_note(b->tx.mirror_hist, b->tx.mirror_max, b->tx.mirror_ns, now_ns() - m0); b->tx.cuda_calls += 3; }
      // A reference can name slots beyond the next sendmmsg batch. Publish
      // the mirror frontier only after DMA has copied the entire release.
      b->mirrored_head = head;
    }
  } else if (b->out_vram) {
    // Design (b): pull the head word, then the slots [tail, head), on the non-blocking stream.
    if (!cu_ok(cuMemcpyDtoHAsync(const_cast<uint64_t*>(b->out_head), b->d_out_head, 8, b->out_stream), "D2H head") ||
        !cu_ok(cuStreamSynchronize(b->out_stream), "out stream"))
      return false;
    head = *b->out_head;
  } else {
    head = __atomic_load_n(b->out_head, __ATOMIC_ACQUIRE);
  }
  if (head == b->tail) return false;
  {
    auto& t = b->tx;
    if (!t.waiting_since) t.waiting_since = now_ns();  // first pass that saw these records unsent
    if (head - b->tail > t.backlog_max) t.backlog_max = head - b->tail;
    if (head - b->tail >= b->out_cap) ++t.full;  // the card's ring is full: it holds
  }
  uint64_t n = head - b->tail;
  if (n > BATCH) n = BATCH;  // one call's worth; the rest next turn
  if (b->out_vram && !b->out_hybrid) {
    const uint64_t m0 = now_ns();
    if (!mirror_slots(b, b->tail, b->tail + n)) return false;
    tx_note(b->tx.mirror_hist, b->tx.mirror_max, b->tx.mirror_ns, now_ns() - m0);
    b->tx.cuda_calls += 3;  // copies (up to two) and a stream wait
  }
  Out o[BATCH];
  unsigned m = 0;
  for (uint64_t k = 0; k < n; ++k) {
    const tc_wire_record* rec = reinterpret_cast<const tc_wire_record*>(b->out_records + ((b->tail + k) & b->out_mask) * REC);
    // The record's own fields only: length, lane, destination.
    if (rec->length == 0 || rec->length > TC_WIRE_FRAME_MAX || (b->bulk_tx_only && rec->lane!=1) || rec->lane >= b->rings || rec->lane >= TC_WIRE_LANES) {
      b->add(C_SEND_ERRORS, 1);
      continue;
    }
    const uint8_t* shared = nullptr;
    if (rec->pad0) {
      const uint64_t owner = b->tail + k + rec->pad0;
      if (!b->out_refs || owner >= head || !rec->pad1 || rec->pad1 >= rec->length) {
        b->add(C_SEND_ERRORS, 1);
        continue;
      }
      const auto* payload = reinterpret_cast<const tc_wire_record*>(
          b->out_records + (owner & b->out_mask) * REC);
      if (payload->pad0 || payload->length != rec->length || payload->lane != rec->lane) {
        b->add(C_SEND_ERRORS, 1);
        continue;
      }
      // The payload slot follows every reference. The producer may reuse it
      // only after the consumer retires those references and the payload.
      shared = payload->bytes + rec->pad1;
    }
    Out& d = o[m++];
    d.fd = b->in[rec->lane].fd;
    d.lane = rec->lane;
    memset(&d.to, 0, sizeof d.to);
    d.to.sin_family = AF_INET;
    d.to.sin_addr.s_addr = rec->addr;
    d.to.sin_port = rec->port;
    d.bytes = rec->bytes;
    d.len = rec->length;
    d.shared = shared;
    d.header_len = rec->pad1;
  }
  if (ftrace::on) {
    const uint8_t event = b->bulk_tx_only ? ftrace::CARD_OUT_BULK : ftrace::CARD_OUT_MAIN;
    for (unsigned i = 0; i < m; ++i) {
      const uint32_t first = o[i].shared ? o[i].header_len : o[i].len;
      ftrace::frame(ftrace::parse2(o[i].bytes, first, o[i].shared, o[i].shared ? o[i].len - first : 0),
                    event, ftrace::WANT_OUT);
    }
  }
#ifdef TC_BRIDGE_IMPAIR
  m = impair_out(b, o, m, now);
#endif
  (void)now;
  if (b->wire_clock_direction == 'S' && m) {
    const uint64_t sending_at = wire_clock_ns();
    for (unsigned i = 0; i < m; ++i) {
      const auto& d = o[i];
      if (d.lane == 0 && !d.shared)
        wire_clock_record(b, sending_at, b->tail + i, d.to, d.bytes, d.len);
    }
  }
  {
    const uint64_t s0 = now_ns();
    dispatch_out(b, o, m);
    tx_note(b->tx.send_hist, b->tx.send_max, b->tx.send_ns, now_ns() - s0);
  }
  b->tail += n;
  __atomic_store_n(b->out_tail, b->tail, __ATOMIC_RELEASE);
  return true;
}

enum class Io { both, receive, transmit };

uint64_t thread_cpu_ns() {
  timespec t;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

template<Io io> void* run(void* arg) {
  Bridge* b = static_cast<Bridge*>(arg);
  uint64_t last_pass = 0;
  // Section 12: with the mapped ring the receiving thread calls no CUDA API at all (create forces
  // a separate transmit thread when the outbound ring needs copies).
  // Section 12.11: likewise a transmit loop over a mapped outbound ring (no copies to wait on).
  const bool cuda_free = !((io != Io::transmit && !b->rx_mapped) || (io != Io::receive && b->out_vram));
  if (!cuda_free && !cu_ok(cuCtxSetCurrent(b->ctx), "cuCtxSetCurrent")) {
    fprintf(stderr, "udp_bridge: %s\n", last_error.c_str());
    return nullptr;
  }
  while (!b->stop.load(std::memory_order_relaxed)) {
#ifdef TC_BRIDGE_IMPAIR
    const uint64_t now = now_ns();
    impair_poll(b, now);
    release_held(b, now);
#else
    constexpr uint64_t now = 0;
#endif
    if constexpr (io != Io::transmit) {
      const uint64_t pass = now_ns();
      if (last_pass) {
        const uint64_t gap = pass - last_pass;
        raise_max(b->pass_gap_max, gap);
        if (gap >= 1000000) b->pass_gaps_over_ms.fetch_add(1, std::memory_order_relaxed);
      }
      last_pass = pass;
#ifdef TC_BRIDGE_TEST_STALL
      // TEST ONLY (bridge-drop/bridge_drop_test.cc): the receive thread stops once for
      // TC_BRIDGE_TEST_STALL_US after TC_BRIDGE_TEST_STALL_AFTER datagrams, as when descheduled.
      static const uint64_t stall_us = getenv("TC_BRIDGE_TEST_STALL_US") ? strtoull(getenv("TC_BRIDGE_TEST_STALL_US"), nullptr, 10) : 0;
      static const uint64_t stall_after = getenv("TC_BRIDGE_TEST_STALL_AFTER") ? strtoull(getenv("TC_BRIDGE_TEST_STALL_AFTER"), nullptr, 10) : 0;
      static bool stalled = false;
      if (stall_us && !stalled && b->counters[C_RECEIVED].load() >= stall_after) {
        stalled = true;
        timespec t{time_t(stall_us / 1000000), long(stall_us % 1000000) * 1000};
        nanosleep(&t, nullptr);
      }
#endif
      bool moved = false;
      for (unsigned r = 0; r < b->rings; ++r) moved |= poll_in(b, r, now);
      if (moved) b->rx_busy_ns.fetch_add(now_ns() - pass, std::memory_order_relaxed);
    }
    if constexpr (io != Io::receive) poll_out(b, now);
  }
  // Leave nothing half-done: the last head copies complete before the thread ends.
  if constexpr (io == Io::transmit) b->tx.cpu_ns = thread_cpu_ns();
  if constexpr (io != Io::transmit) {
    b->rx_cpu_ns.store(thread_cpu_ns(), std::memory_order_relaxed);
    b->rx_done.store(true, std::memory_order_release);
    if (!b->copier && !b->rx_mapped) cuStreamSynchronize(b->in_stream);
  }
  return nullptr;
}

// Copier (TC_BRIDGE_RX_COPIER=1): the host-to-device copies of what the receive thread staged.
// It yields when idle, so it costs a core only while there is copying to do.
void* run_copier(void* arg) {
  Bridge* b = static_cast<Bridge*>(arg);
  if (!cu_ok(cuCtxSetCurrent(b->ctx), "cuCtxSetCurrent")) {
    fprintf(stderr, "udp_bridge: %s\n", last_error.c_str());
    return nullptr;
  }
  for (bool last = false;;) {
    // After stop, one more pass copies whatever the receive thread staged before it ended.
    if (!last) last = b->stop.load(std::memory_order_acquire) && b->rx_done.load(std::memory_order_acquire);
    bool moved = false;
    for (unsigned ri = 0; ri < b->rings; ++ri) {
      InRing& r = b->in[ri];
      const uint64_t staged = r.staged.load(std::memory_order_acquire);
      if (staged == r.head) { track_card(r, now_ns()); continue; }
      raise_max(b->backlog_max, staged - r.head);
      timed_push(b, r, staged - r.head);
      moved = true;
    }
    if (last) break;
    if (!moved) sched_yield();
  }
  b->copier_cpu_ns.store(thread_cpu_ns(), std::memory_order_relaxed);
  cuStreamSynchronize(b->in_stream);
  return nullptr;
}

// Section 12: stop the ingest kernel (its stop words, then its stream). Called before any context
// synchronisation could wait on it forever, and at stop/destroy. Idempotent.
void ingest_stop(Bridge* b) {
  if (!b->ingest_running) return;
  for (unsigned r = 0; r < b->rings; ++r)
    if (b->in[r].map.ctrl) __atomic_store_n(const_cast<uint64_t*>(&b->in[r].map.ctrl->stop), 1, __ATOMIC_RELEASE);
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
  if (cu_ok(cuCtxPushCurrent(b->ctx), "cuCtxPushCurrent")) {
    cu_ok(cuStreamSynchronize(b->ingest_stream), "ingest stream");
    CUcontext x;
    cuCtxPopCurrent(&x);
  }
  b->ingest_running = false;
}

void release(Bridge* b) {
  ingest_stop(b);
  if (b->ctx) cuCtxPushCurrent(b->ctx);
  if (b->in_stream) cuStreamSynchronize(b->in_stream);
  if (b->out_stream) cuStreamSynchronize(b->out_stream);
  for (unsigned r = 0; r < TC_WIRE_IN_RINGS_MAX; ++r) {
    InRing& x = b->in[r];
    if (x.fd >= 0) close(x.fd);
    for (unsigned s = 1; s < x.stripes; ++s) if (x.extra[s] > 0) close(x.extra[s]);
    if (x.epoll >= 0) close(x.epoll);
    if (x.d_records) cuMemFree(x.d_records);
    if (x.d_head) cuMemFree(x.d_head);
    if (x.staging) cuMemFreeHost(x.staging);
    if (x.head_words) cuMemFreeHost(x.head_words);
    if (x.tail) cuMemFreeHost(const_cast<uint64_t*>(x.tail));
    if (x.map.data) cuMemFreeHost(x.map.data);
    if (x.map.ctrl) cuMemFreeHost(x.map.ctrl);
    if (x.map.d_staging) cuMemFree(x.map.d_staging);
    if (b->rx_mapped && x.d_tail) cuMemFree(x.d_tail);  // VRAM in this mode
  }
  if (b->ingest_desc) cuMemFree(b->ingest_desc);
  if (b->ingest_module) cuModuleUnload(b->ingest_module);
  if (b->ingest_stream) cuStreamDestroy(b->ingest_stream);
  if (b->out_vram && b->d_out_records) cuMemFree(b->d_out_records);
  if (b->out_vram && !b->out_hybrid && b->d_out_head) cuMemFree(b->d_out_head);
  if (b->out_records) cuMemFreeHost(b->out_records);
  if (b->out_head) cuMemFreeHost(const_cast<uint64_t*>(b->out_head));
  if (b->out_tail) cuMemFreeHost(const_cast<uint64_t*>(b->out_tail));
  if (b->relay.fd >= 0) { close(b->relay.fd); b->relay.fd = -1; }
  if (b->in_stream) cuStreamDestroy(b->in_stream);
  if (b->out_stream) cuStreamDestroy(b->out_stream);
  if (b->ctx) { CUcontext x; cuCtxPopCurrent(&x); }
  delete b;
}
