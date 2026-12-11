// Part of udp_bridge.cc, included only from there, in order (inside its anonymous namespace).
// Holds: socket setup, the TEST ONLY impairment (cuts, held datagrams), and the inbound path: sockets ->
// pinned staging -> VRAM ring (GRO, striped and ordered receive), the mapped receive ring and poll_in.

// reuse: SO_REUSEPORT before bind (several sockets on one port, TC_BRIDGE_RX_REUSEPORT: the kernel spreads the
// senders over them by their address and port, so each socket buffer holds a share).
int open_socket(uint32_t bind_addr, uint16_t port, bool reuse = false) {
  int fd = socket(AF_INET, SOCK_DGRAM, 0);
  if (fd < 0) { last_error = std::string("socket: ") + strerror(errno); return -1; }
  // Socket buffers: larger OS buffers are an allocation (they only delay the Ethernet-like drop).
  // TC_BRIDGE_SOCKET_BUFFER bytes (default 8 MB). SO_RCVBUFFORCE / SO_SNDBUFFORCE (CAP_NET_ADMIN) go past
  // net.core.rmem_max / wmem_max; without the capability the kernel grants at most twice those (a container
  // without CAP_NET_ADMIN, e.g. a container host: 425,984 bytes, 184 datagrams of 1,200 bytes). The host
  // sets them (tensor/release/docs/runtime.md section 3.1).
  const char* want = getenv("TC_BRIDGE_SOCKET_BUFFER");
  int bytes = want && *want ? int(strtoull(want, nullptr, 0)) : 8 << 20;
  if (setsockopt(fd, SOL_SOCKET, SO_RCVBUFFORCE, &bytes, sizeof bytes) != 0)
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bytes, sizeof bytes);
  if (setsockopt(fd, SOL_SOCKET, SO_SNDBUFFORCE, &bytes, sizeof bytes) != 0)
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bytes, sizeof bytes);
#ifdef SO_BUSY_POLL
  // Best-effort low-latency NIC busy-poll (ignored silently when unprivileged/containerized). Off unless
  // TC_BRIDGE_BUSY_POLL_US is set: the single-box path stays as measured on the cards (1 December).
  const char* bp_env = getenv("TC_BRIDGE_BUSY_POLL_US");
  const int bp_us = (bp_env && *bp_env) ? int(strtoull(bp_env, nullptr, 0)) : 0;
  if (bp_us > 0) (void)setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &bp_us, sizeof bp_us);
#endif
  if (reuse) {
    int on = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &on, sizeof on) != 0) {
      last_error = std::string("SO_REUSEPORT: ") + strerror(errno);
      close(fd);
      return -1;
    }
  }
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = bind_addr;
  a.sin_port = htons(port);
  if (bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0) {
    last_error = "bind port " + std::to_string(port) + ": " + strerror(errno);
    close(fd);
    return -1;
  }
  return fd;
}

#ifdef TC_BRIDGE_IMPAIR
bool cut_matches(const Impair& m, uint32_t addr, uint16_t port, uint64_t now) {
  for (const auto& c : m.cuts)
    if (now < c.until && (c.addr == 0 || c.addr == addr) && (c.port == 0 || c.port == port)) return true;
  return false;
}

void impair_poll(Bridge* b, uint64_t now) {
  // A control file (env TC_BRIDGE_CONTROL) the test harness rewrites; read when it changes.
  if (!b->control_path.empty() && now - b->control_checked > 20000000ull) {
    b->control_checked = now;
    struct stat st;
    if (stat(b->control_path.c_str(), &st) == 0 &&
        (st.st_size != b->control_size || st.st_mtim.tv_sec != b->control_mtime.tv_sec ||
         st.st_mtim.tv_nsec != b->control_mtime.tv_nsec)) {
      b->control_size = st.st_size;
      b->control_mtime = st.st_mtim;
      if (FILE* f = fopen(b->control_path.c_str(), "r")) {
        std::string text;
        char buf[512];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        fclose(f);
        std::lock_guard<std::mutex> g(b->impair_lock);
        Impair m = b->impair_next;
        if (parse_impair(text.c_str(), &m, now)) {
          b->impair_next = m;
          b->impair_pending = true;
        } else {
          fprintf(stderr, "udp_bridge: control file: %s\n", last_error.c_str());
        }
      }
    }
  }
  if (b->impair_pending.load()) {
    std::lock_guard<std::mutex> g(b->impair_lock);
    if (b->impair_next.seed != b->impair.seed) b->rng.s = b->impair_next.seed;
    b->impair = b->impair_next;
    b->impair_pending = false;
  }
  // Drop expired cuts.
  auto& cuts = b->impair.cuts;
  for (size_t i = 0; i < cuts.size();) {
    if (now >= cuts[i].until) { cuts[i] = cuts.back(); cuts.pop_back(); } else ++i;
  }
}
#endif

// ---------- inbound: sockets -> pinned staging -> VRAM ring ----------

void raise_max(std::atomic<uint64_t>& m, uint64_t v) {
  uint64_t old = m.load(std::memory_order_relaxed);
  while (v > old && !m.compare_exchange_weak(old, v, std::memory_order_relaxed)) {}
}

// The kernel's own per-socket counters: [0] bytes charged to the receive queue, [1] drops.
void socket_memory(int fd, uint64_t* queued, uint64_t* dropped) {
  uint32_t info[SK_MEMINFO_VARS] = {};
  socklen_t n = sizeof info;
  if (fd < 0 || getsockopt(fd, SOL_SOCKET, SO_MEMINFO, info, &n) != 0) return;
  if (queued) *queued = info[SK_MEMINFO_RMEM_ALLOC];
  if (dropped && n > SK_MEMINFO_DROPS * sizeof(uint32_t)) *dropped = info[SK_MEMINFO_DROPS];
}

void push(Bridge* b, InRing& r, uint64_t n) {
  // Slots [head, head+n) of the staging mirror are filled; copy them (one or two spans), then the
  // head word, on the non-blocking stream. The head word's pinned source is head_words[(new
  // head - 1) & mask]: it is written again only for a later batch ending on the same slot, which
  // the free-slot rule allows only after the GPU took a record at or past this batch's last one,
  // i.e. after it read a head copy enqueued no earlier than this one (same stream: completed).
  uint64_t first = r.head & r.mask, span = n;
  if (first + span > r.capacity) span = r.capacity - first;
  cu_ok(cuMemcpyHtoDAsync(r.d_records + first * REC, r.staging + first * REC, span * REC, b->in_stream), "H2D slots");
  if (span < n)
    cu_ok(cuMemcpyHtoDAsync(r.d_records, r.staging, (n - span) * REC, b->in_stream), "H2D slots (wrap)");
  r.head += n;
  uint64_t* word = &r.head_words[(r.head - 1) & r.mask];
  *word = r.head;
  cu_ok(cuMemcpyHtoDAsync(r.d_head, word, sizeof(uint64_t), b->in_stream), "H2D head");
}

// Section 11: called by the thread that owns r.head (the copier, or the receive thread without it).
void track_card(InRing& r, uint64_t now) {
  const uint64_t taken = __atomic_load_n(r.tail, __ATOMIC_ACQUIRE);
  if (taken != r.seen_tail || r.head == taken) { r.seen_tail = taken; r.tail_at = now; return; }
  if (now - r.tail_at > r.card_stall_max) {
    r.card_stall_max = now - r.tail_at; r.card_stall_at = r.tail_at; r.card_stall_unread = r.head - taken;
  }
}

void timed_push(Bridge* b, InRing& r, uint64_t n) {
  const uint64_t t0 = now_ns();
  push(b, r, n);
  const uint64_t spent = now_ns() - t0;
  b->push_ns.fetch_add(spent, std::memory_order_relaxed);
  if (spent > b->push_max.load(std::memory_order_relaxed)) {
    b->push_max_at.store(t0, std::memory_order_relaxed);
    b->push_max_records.store(n, std::memory_order_relaxed);
  }
  raise_max(b->push_max, spent);
  if (spent >= 1000000) b->pushes_over_ms.fetch_add(1, std::memory_order_relaxed);
  uint64_t us = spent / 1000; unsigned bucket = 0;
  while (us && bucket < 15) { us >>= 1; ++bucket; }
  b->push_hist[bucket].fetch_add(1, std::memory_order_relaxed);
  track_card(r, t0 + spent);
}

// The receive thread filled staging slots [filled, filled + n): hand them on to the card, now
// or (copier) through the copy thread.
void commit(Bridge* b, InRing& r, uint64_t n) {
  r.filled += n;
  if (b->copier) {
    r.staged.store(r.filled, std::memory_order_release);
    // Host idle (idle.inc): a sleeping copier wakes now. Only when something sleeps (one load on a busy process): this
    // pass's own note, after it, refreshes the clock and closes the race with a copier just going to sleep.
    if (idle::hub().words[1].load(std::memory_order_relaxed)) idle::note(now_ns());
    return;
  }
  timed_push(b, r, n);
}

tc_wire_record* record_header(uint8_t* slot, uint32_t length, uint16_t lane, const sockaddr_in& sender) {
  auto* record = reinterpret_cast<tc_wire_record*>(slot);
  record->length = length;
  record->lane = lane;
  record->pad0 = 0;
  record->addr = sender.sin_addr.s_addr;
  record->port = sender.sin_port;
  record->pad1 = 0;
  return record;
}

bool receive_gro(Bridge* b, int fd, GroReceive& g, unsigned want) {
  if (!g.pending()) {
    // recv writes these lengths, including zero control bytes for an ordinary datagram.
    for (unsigned i = 0; i < g.count; ++i) {
      g.messages[i].msg_hdr.msg_controllen = sizeof g.slots[i].control;
      g.messages[i].msg_hdr.msg_namelen = sizeof(sockaddr_in);
    }
    g.count = g.index = 0;
    const int got = recvmmsg(fd, g.messages.get(), std::min(want, g.capacity), MSG_DONTWAIT, nullptr);
    b->rx_syscalls.fetch_add(1, std::memory_order_relaxed);
    if (got <= 0) {
      if (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) b->add(C_RECV_ERRORS, 1);
      return false;
    }
    b->rx_syscalls_data.fetch_add(1, std::memory_order_relaxed);
    g.count = unsigned(got);
  }
  auto& message = g.messages[g.index].msg_hdr;
  const unsigned size = g.messages[g.index].msg_len;
  if (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) { b->add(C_OVERSIZE, 1); ++g.index; return false; }
  int segment = 0;
  for (auto* info = CMSG_FIRSTHDR(&message); info; info = CMSG_NXTHDR(&message, info)) {
    if (info->cmsg_level == IPPROTO_UDP && info->cmsg_type == UDP_GRO) {
      if (info->cmsg_len < CMSG_LEN(sizeof segment)) { b->add(C_RECV_ERRORS, 1); ++g.index; return false; }
      memcpy(&segment, CMSG_DATA(info), sizeof segment);
      if (segment <= 0 || unsigned(segment) > size) { b->add(C_RECV_ERRORS, 1); ++g.index; return false; }
      break;
    }
  }
  g.offset = 0;
  g.stride = segment ? unsigned(segment) : (size ? size : 1);
  const unsigned packets = size ? (size + g.stride - 1) / g.stride : 1;
  b->add(C_RECEIVED, packets);
  if (packets > 1) {
    b->gro_messages.fetch_add(1, std::memory_order_relaxed);
    b->gro_packets.fetch_add(packets, std::memory_order_relaxed);
  }
  return true;
}

uint64_t wire_clock_ns() {
  timespec ts{};
  clock_gettime(CLOCK_REALTIME, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
}

void wire_clock_record(Bridge* b, uint64_t time, uint64_t index,
                       const sockaddr_in& peer, const uint8_t* bytes, uint32_t len) {
  const uint64_t at = b->wire_clock_count++;
  if (at >= WIRE_CLOCK_CAP) return;
  auto& entry = b->wire_clock[at];
  entry.realtime_ns = time;
  entry.ring_index = index;
  entry.address = peer.sin_addr.s_addr;
  entry.port = peer.sin_port;
  entry.length = uint16_t(len);
  memcpy(entry.prefix, bytes, std::min(size_t(len), sizeof entry.prefix));
}

void counted_in(Bridge* b, InRing& r, unsigned ri, uint64_t kept, uint64_t bytes,
                uint8_t trace_event = ftrace::RX_SOCKET) {
  if (!kept) return;
  if (ftrace::on && trace_event) {  // fragment trace: slots [filled, filled + kept) as the card will read them
    for (uint64_t i = 0; i < kept; ++i) {
      const auto* rec = reinterpret_cast<const tc_wire_record*>(r.staging + ((r.filled + i) & r.mask) * REC);
      ftrace::frame(ftrace::parse(rec->bytes, rec->length), trace_event, ftrace::WANT_IN);
    }
  }
  commit(b, r, kept);
  b->add(C_COPIED_IN, kept);
  b->add(C_RING_IN + ri, kept);
  b->add(C_BYTES_IN, bytes);
}

// One full call's worth means the socket may hold more: sample its queue (a diagnostic).
void sample_queue(InRing& r, int fd) {
  uint64_t queued = 0;
  socket_memory(fd, &queued, nullptr);
  if (queued > r.rmem_high) r.rmem_high = queued;
}

unsigned poll_gro(Bridge* b, InRing& r, unsigned ri, unsigned want, unsigned stripe = 0) {
  auto& g = *r.stripe_gro(stripe);
  const int fd = r.stripe_fd(stripe);
  unsigned kept = 0, bytes = 0, seen = 0;
  while (seen < want) {
    if (!g.stride && !receive_gro(b, fd, g, want - seen)) break;
    const auto& slot_data = g.slots[g.index];
    const unsigned size = g.messages[g.index].msg_len;
    const unsigned remaining = size - g.offset;
    const unsigned len = remaining < g.stride ? remaining : g.stride;
    if (len <= TC_WIRE_FRAME_MAX) {
      uint8_t* slot = r.staging + ((r.filled + kept) & r.mask) * REC;
      auto* rec = record_header(slot, len, r.lane, slot_data.from);
      memcpy(rec->bytes, static_cast<const uint8_t*>(slot_data.data.iov_base) + g.offset, len);
      ++kept;
      bytes += len;
    } else {
      b->add(C_OVERSIZE, 1);
    }
    g.offset += len;
    if (g.offset == size) { ++g.index; g.stride = 0; }
    ++seen;
  }
  if (seen == want) sample_queue(r, fd);
  counted_in(b, r, ri, kept, bytes);
  return seen;
}

unsigned poll_socket(Bridge* b, unsigned ri, unsigned want, uint64_t now, unsigned stripe = 0) {
  InRing& r = b->in[ri];
  if (r.gro) return poll_gro(b, r, ri, want, stripe);
  // Empty polls leave both the cursor and the input descriptors intact.
  // Rebuild them only after recvmmsg fills a slot or more space opens.
  if (r.stripes > 1) r.prepared = 0;  // several sockets share the descriptors
  for (unsigned i = r.prepared; i < want; ++i) {
    uint8_t* slot = r.staging + ((r.filled + i) & r.mask) * REC;
    r.payloads[i] = {slot + 16, TC_WIRE_FRAME_MAX};
    auto& message = r.messages[i];
    message = {};
    message.msg_hdr.msg_iov = &r.payloads[i];
    message.msg_hdr.msg_iovlen = 1;
    message.msg_hdr.msg_name = &r.senders[i];
    message.msg_hdr.msg_namelen = sizeof r.senders[i];
  }
  r.prepared = want;
  const int fd = r.stripe_fd(stripe);
  int got = recvmmsg(fd, r.messages, want, MSG_DONTWAIT, nullptr);
  b->rx_syscalls.fetch_add(1, std::memory_order_relaxed);
  if (got > 0) b->rx_syscalls_data.fetch_add(1, std::memory_order_relaxed);
  if (got <= 0) {
    if (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) b->add(C_RECV_ERRORS, 1);
    return 0;
  }
  r.prepared = 0;
  if (unsigned(got) == want) sample_queue(r, fd);
  const uint64_t received_at = ri == 0 && b->wire_clock_direction == 'R' ? wire_clock_ns() : 0;
  b->add(C_RECEIVED, uint64_t(got));
  uint64_t kept = 0, bytes = 0;
  for (int i = 0; i < got; ++i) {
    const auto& from = r.senders[i];
    uint32_t len = r.messages[i].msg_len;
    // A datagram longer than a record cannot be a frame: dropped whole (a size, not a parse).
    if (r.messages[i].msg_hdr.msg_flags & MSG_TRUNC) { b->add(C_OVERSIZE, 1); continue; }
#ifdef TC_BRIDGE_IMPAIR
    if (cut_matches(b->impair, from.sin_addr.s_addr, from.sin_port, now)) {
      b->add(C_IMPAIR_DROPPED, 1);
      continue;
    }
#endif
    uint8_t* dst = r.staging + ((r.filled + kept) & r.mask) * REC;
    if (kept != uint64_t(i)) memmove(dst + 16, r.staging + ((r.filled + i) & r.mask) * REC + 16, len);
    [[maybe_unused]] auto* rec = record_header(dst, len, r.lane, from);
    if (received_at)
      wire_clock_record(b, received_at, r.filled + kept, from, rec->bytes, len);
#ifdef TC_BRIDGE_STAMP
    // TEST ONLY (diagnostic): after the frame's bytes, past its
    // length, "TCSTAMP1" and this host's CLOCK_REALTIME receive time in ns. The frame itself is untouched; a
    // TC_ROUND_TIMING card reads the stamp (BODY_BRIDGE), nothing else looks past the length.
    if (len + 16 <= TC_WIRE_FRAME_MAX) {
      timespec ts; clock_gettime(CLOCK_REALTIME, &ts);
      const uint64_t ns = uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
      memcpy(rec->bytes + len, "TCSTAMP1", 8); memcpy(rec->bytes + len + 8, &ns, 8);
    }
#endif
    bytes += len;
    ++kept;
  }
  (void)now;
  counted_in(b, r, ri, kept, bytes);
  return unsigned(got);
}

// Free staging slots: the card's tail bounds them; staged-but-uncopied slots count as used.
unsigned room(Bridge* b, unsigned ri) {
  InRing& r = b->in[ri];
  const uint64_t taken = __atomic_load_n(r.tail, __ATOMIC_ACQUIRE);
  const uint64_t free_slots = r.capacity - (r.filled - taken);
  if (free_slots == 0) {
    if (!r.full) { r.full = true; b->add(C_IN_FULL, 1); }
    return 0;  // the sockets stay unread: the OS buffers hold, then drop
  }
  r.full = false;
  return free_slots < BATCH ? unsigned(free_slots) : BATCH;
}

// Section 11: the striped drain in the sender's rotation. Take what stripe next_stripe holds of the
// current run; when the run is complete, or the stripe is empty while the next one holds data (the
// sender has moved on: the rest of that run was lost), go on to the next stripe. Stop when both are
// empty. Data on any other stripe (a run lost whole, or the rotation out of step) resynchronises
// the drain to the first such stripe after this one. Order only: every datagram is still taken.
std::atomic<uint64_t> rx_syscall_count{0};  // FIONREAD probes (stripe_has_data has no bridge at hand)
bool stripe_has_data(InRing& r, unsigned t) {
  if (r.gro && r.stripe_gro(t)->pending()) return true;
  int queued = 0;
  rx_syscall_count.fetch_add(1, std::memory_order_relaxed);
  return ioctl(r.stripe_fd(t), FIONREAD, &queued) == 0 && queued > 0;
}

bool poll_ordered(Bridge* b, unsigned ri, uint64_t now) {
  InRing& r = b->in[ri];
  if (!r.run_left) r.run_left = STRIPE_RUN;
  bool any = false;
  for (unsigned step = 0; step < 2 * r.stripes; ++step) {
    const unsigned want = room(b, ri);
    if (!want) return any;
    const unsigned s = r.next_stripe;
    const unsigned asked = std::min(want, r.run_left);
    const unsigned got = r.gro ? poll_gro(b, r, ri, asked, s) : poll_socket(b, ri, asked, now, s);
    any |= got != 0;
    if (got >= r.run_left) {
      r.run_left = STRIPE_RUN; r.next_stripe = (s + 1) % r.stripes; ++r.ordered_steps;
      continue;
    }
    r.run_left -= got;
    if (got == asked) return any;  // the ring is short of room: continue on the next pass
    // Stripe s is empty before its run ended. Has the sender moved on?
    const unsigned t = (s + 1) % r.stripes;
    if (stripe_has_data(r, t)) {
      r.run_left = STRIPE_RUN; r.next_stripe = t; ++r.ordered_skips;
      continue;
    }
    epoll_event ready[STRIPES_MAX];
    const int n = epoll_wait(r.epoll, ready, int(r.stripes), 0);
    b->rx_syscalls.fetch_add(1, std::memory_order_relaxed);
    unsigned best = r.stripes;
    auto consider = [&](unsigned u) {
      const unsigned ahead = (u + r.stripes - s) % r.stripes;
      if (ahead && (best == r.stripes || ahead < (best + r.stripes - s) % r.stripes)) best = u;
    };
    for (int i = 0; i < n; ++i) consider(ready[i].data.u32);
    // A GRO group split earlier (a run plus datagrams outside the rotation) is off its socket:
    // epoll no longer reports it.
    for (unsigned u = 0; r.gro && u < r.stripes; ++u) if (r.stripe_gro(u)->pending()) consider(u);
    if (best == r.stripes) return any;  // nothing else waiting: the sender is inside this run
    r.run_left = STRIPE_RUN; r.next_stripe = best; ++r.ordered_resyncs;
  }
  return any;
}

// ---------- section 12: the mapped receive ring (no CUDA call, no copy) ----------

void publish_slots(tc_rx_ctrl* ctrl, uint64_t head) {
#ifndef TC_BRIDGE_RX_MUTANT_NO_FENCE
  // The slots' bytes were written through write-combining buffers (by recvmmsg in the kernel and
  // by this thread's header stores): drain them before the head can be seen.
#if defined(__x86_64__) || defined(__i386__)
  _mm_sfence();
#else
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
#endif
  __atomic_store_n(const_cast<uint64_t*>(&ctrl->head), head, __ATOMIC_RELEASE);
}

// One record header, written as two aligned 8-byte stores (the slot is write-combined: write
// once, never read back).
void mapped_header(uint8_t* slot, uint32_t length, uint16_t lane, const sockaddr_in& from) {
  const uint64_t w0 = uint64_t(length) | (uint64_t(lane) << 32);
  const uint64_t w1 = uint64_t(from.sin_addr.s_addr) | (uint64_t(from.sin_port) << 32);
  auto* words = reinterpret_cast<volatile uint64_t*>(slot);
  words[0] = w0;
  words[1] = w1;
}

// Section 12: free slots of a mapped ring (the card's tail bounds them); 0 leaves the sockets unread.
unsigned mapped_room(Bridge* b, InRing& r) {
  auto& m = r.map;
  const uint64_t tail = __atomic_load_n(const_cast<const uint64_t*>(&m.ctrl->tail), __ATOMIC_ACQUIRE);
  const uint64_t free_slots = m.slots - (m.head - tail);
  if (!free_slots) {
    if (!m.full_since) { m.full_since = now_ns(); ++m.full_stops; b->add(C_IN_FULL, 1); }
    return 0;  // the OS buffers hold, then drop (counted by the kernel)
  }
  if (m.full_since) {
    const uint64_t stalled = now_ns() - m.full_since;
    if (stalled > m.full_max_ns) m.full_max_ns = stalled;
    m.full_since = 0;
  }
  return unsigned(std::min<uint64_t>(free_slots, m.batch));
}

int mapped_receive(Bridge* b, unsigned ri, int fd, unsigned want);

// Section 12. One receive call straight into the next free slots, the headers, one fence, one
// head store. Section 12.11: with several sockets (TC_BRIDGE_RX_STRIPES, groups only) they are
// drained into the same ring in the sending card's rotation (one run, i.e. one coalesced group,
// per socket), so the card's fast path sees the fragments in send order; when the expected socket
// is empty while another holds data, the drain moves to the nearest one ahead that does.
bool poll_mapped(Bridge* b, unsigned ri) {
  InRing& r = b->in[ri];
  if (r.stripes > 1) {
    bool any = false;
    for (unsigned step = 0; step < 2 * r.stripes; ++step) {
      const unsigned want = mapped_room(b, r);
      if (!want) return any;
      // REUSEPORT hashes independent clients; there is no inter-socket stripe rotation to preserve.
      const unsigned batch = r.reuseport ? BATCH : b->stripe_groups;
      const int got = mapped_receive(b, ri, r.stripe_fd(r.next_stripe), std::min(want, batch));
      if (got > 0) { any = true; r.next_stripe = (r.next_stripe + 1) % r.stripes; ++r.ordered_steps; continue; }
      epoll_event ready[STRIPES_MAX];
      const int n = epoll_wait(r.epoll, ready, int(r.stripes), 0);
      b->rx_syscalls.fetch_add(1, std::memory_order_relaxed);
      unsigned best = r.stripes;
      for (int i = 0; i < n; ++i) {
        const unsigned u = ready[i].data.u32, ahead = (u + r.stripes - r.next_stripe) % r.stripes;
        if (ahead && (best == r.stripes || ahead < (best + r.stripes - r.next_stripe) % r.stripes)) best = u;
      }
      if (best == r.stripes) return any;  // nothing waiting anywhere else
      r.next_stripe = best;
      ++r.ordered_resyncs;
    }
    return any;
  }
  const unsigned want = mapped_room(b, r);
  if (!want) return false;
  return mapped_receive(b, ri, r.fd, want) > 0;
}

int mapped_receive(Bridge* b, unsigned ri, int fd, unsigned want) {
  InRing& r = b->in[ri];
  auto& m = r.map;
  // Descriptors for slots [head, head + want): rebuilt only when the head moved or more room opened.
  if (m.prepared_at != m.head || m.prepared < want) {
    for (unsigned i = 0; i < want; ++i) {
      uint8_t* slot = m.data + ((m.head + i) & m.mask) * m.slot_bytes;
      auto& message = m.messages[i];
      message = {};
      if (b->rx_mapped == 1) {
        m.payloads[i] = {slot + TC_RX_HEADER_BYTES, TC_WIRE_FRAME_MAX};
      } else {
        m.payloads[i] = {slot + TC_RX_GROUP_HEADER, size_t(TC_RX_GROUP_BYTES)};
        message.msg_hdr.msg_control = m.control.get() + size_t(i) * CMSG_SPACE(sizeof(int));
        message.msg_hdr.msg_controllen = CMSG_SPACE(sizeof(int));
      }
      message.msg_hdr.msg_iov = &m.payloads[i];
      message.msg_hdr.msg_iovlen = 1;
      message.msg_hdr.msg_name = &m.senders[i];
      message.msg_hdr.msg_namelen = sizeof(sockaddr_in);
    }
    m.prepared_at = m.head;
    m.prepared = want;
  }
  const int got = recvmmsg(fd, m.messages.get(), want, MSG_DONTWAIT, nullptr);
  b->rx_syscalls.fetch_add(1, std::memory_order_relaxed);
  if (got <= 0) {
    if (got < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) b->add(C_RECV_ERRORS, 1);
    return 0;
  }
  b->rx_syscalls_data.fetch_add(1, std::memory_order_relaxed);
  uint64_t bytes = 0, datagrams = 0;
  for (int i = 0; i < got; ++i) {
    uint8_t* slot = m.data + ((m.head + i) & m.mask) * m.slot_bytes;
    const auto& h = m.messages[i].msg_hdr;
    uint32_t len = m.messages[i].msg_len;
    // A datagram longer than a slot cannot be a frame: delivered as an empty record (a size, not a parse).
    if (h.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) { b->add(C_OVERSIZE, 1); ++m.empty; len = 0; }
    if (b->rx_mapped == 1) {
      mapped_header(slot, len, r.lane, m.senders[i]);
      datagrams += 1;
      if (ftrace::on) ftrace::frame(ftrace::parse(slot + TC_RX_HEADER_BYTES, len), ftrace::RX_SOCKET, ftrace::WANT_IN);
      // The leader's control-lane capture (ring 0 is never write-combined, so this read is cached).
      if (ri == 0 && b->wire_clock_direction == 'R')
        wire_clock_record(b, wire_clock_ns(), m.head + i, m.senders[i], slot + TC_RX_HEADER_BYTES, len);
    } else {
      int segment = 0;
      for (auto* info = CMSG_FIRSTHDR(&h); info; info = CMSG_NXTHDR(const_cast<msghdr*>(&h), info))
        if (info->cmsg_level == IPPROTO_UDP && info->cmsg_type == UDP_GRO && info->cmsg_len >= CMSG_LEN(sizeof segment))
          memcpy(&segment, CMSG_DATA(info), sizeof segment);
      const uint32_t stride = segment > 0 ? uint32_t(segment) : (len ? len : 1);
      // Group header: [0] size, [1] stride | lane << 32, [2] address | port << 32.
      auto* words = reinterpret_cast<volatile uint64_t*>(slot);
      words[0] = len;
      words[1] = uint64_t(stride) | (uint64_t(r.lane) << 32);
      words[2] = uint64_t(m.senders[i].sin_addr.s_addr) | (uint64_t(m.senders[i].sin_port) << 32);
      datagrams += len ? (len + stride - 1) / stride : 0;
      ++m.groups;
      // Fragment trace (reads the group back: slow on write-combined slots, a diagnostic only).
      for (uint32_t off = 0; ftrace::on && off < len; off += stride)
        ftrace::frame(ftrace::parse(slot + TC_RX_GROUP_HEADER + off, std::min(stride, len - off)),
                      ftrace::RX_SOCKET, ftrace::WANT_IN);
      // Ring 0 has no receive coalescing (one datagram per group) and is never write-combined.
      if (ri == 0 && b->wire_clock_direction == 'R')
        wire_clock_record(b, wire_clock_ns(), m.head + i, m.senders[i], slot + TC_RX_GROUP_HEADER, len);
    }
    bytes += len;
  }
  m.head += uint64_t(got);
  m.prepared = 0;
  publish_slots(m.ctrl, m.head);
  b->add(C_RECEIVED, datagrams);
  b->add(C_BYTES_IN, bytes);
  return got;
}

bool poll_bootstrap(Bridge* b, unsigned ri) {
  InRing& r = b->in[ri];
  auto& m = r.map;
  const unsigned limit = b->rx_mapped ? mapped_room(b, r) : room(b, ri);
  uint64_t kept = 0, bytes = 0;
  b->bootstrap.drain(std::min(limit, BATCH), [&](const uint8_t* frame, uint32_t size, const sockaddr_in& peer) {
    if (!b->rx_mapped) {
      uint8_t* slot = r.staging + ((r.filled + kept) & r.mask) * REC;
      record_header(slot, size, r.lane, peer);
      memcpy(slot + 16, frame, size);
    } else {
      uint8_t* slot = m.data + ((m.head + kept) & m.mask) * m.slot_bytes;
      if (b->rx_mapped == 1) {
        mapped_header(slot, size, r.lane, peer);
        memcpy(slot + TC_RX_HEADER_BYTES, frame, size);
      } else {
        auto* words = reinterpret_cast<volatile uint64_t*>(slot);
        words[0] = size;
        words[1] = uint64_t(size) | (uint64_t(r.lane) << 32);
        words[2] = uint64_t(peer.sin_addr.s_addr) | (uint64_t(peer.sin_port) << 32);
        memcpy(slot + TC_RX_GROUP_HEADER, frame, size);
        ++m.groups;
      }
    }
    ++kept;
    bytes += size;
  });
  if (b->bootstrap.error()) b->add(C_RECV_ERRORS, 1);
  if (!kept) return false;
  b->add(C_RECEIVED, kept);
  if (b->rx_mapped) {
    m.head += kept;
    m.prepared = 0;
    publish_slots(m.ctrl, m.head);
    b->add(C_BYTES_IN, bytes);
  } else {
    r.prepared = 0;
    counted_in(b, r, ri, kept, bytes, 0);  // the TCP bootstrap lane carries no bodies
  }
  return true;
}

bool poll_udp_in(Bridge* b, unsigned ri, uint64_t now) {
  if (b->rx_mapped) return poll_mapped(b, ri);
  InRing& r = b->in[ri];
  if (!b->copier) track_card(r, now_ns());
  unsigned want = room(b, ri);
  if (!want) return false;
  if (r.stripes == 1) return poll_socket(b, ri, want, now) != 0;
  if (b->rx_ordered && !r.reuseport) return poll_ordered(b, ri, now);
  // Striped: one readiness call, then one batch from each socket that holds data (and any GRO
  // group still being split from an earlier call).
  bool any = false;
  const unsigned quantum = r.reuseport ? BATCH : STRIPE_BATCH;
  for (unsigned s = 0; r.gro && s < r.stripes; ++s)
    if (r.stripe_gro(s)->pending() && (want = room(b, ri))) any |= poll_gro(b, r, ri, std::min(want, quantum), s) != 0;
  epoll_event ready[STRIPES_MAX];
  const int n = epoll_wait(r.epoll, ready, int(r.stripes), 0);
  b->rx_syscalls.fetch_add(1, std::memory_order_relaxed);
  for (int i = 0; i < n; ++i)
    if ((want = room(b, ri))) any |= poll_socket(b, ri, std::min(want, quantum), now, ready[i].data.u32) != 0;
  return any;
}

bool poll_relay_in(Bridge* b, unsigned ri) {
  auto& rl = b->relay;
  const uint64_t head = rl.in_head.load(std::memory_order_acquire);
  uint64_t tail = rl.in_tail.load(std::memory_order_relaxed);
  if (head == tail) return false;
  InRing& r = b->in[ri];
  auto& m = r.map;
  const unsigned limit = b->rx_mapped ? mapped_room(b, r) : room(b, ri);
  if (!limit) return false;
  uint64_t slots_written = 0, datagrams = 0, bytes = 0;
  if (!b->rx_mapped) {
    const uint64_t avail = std::min<uint64_t>(head - tail, std::min<unsigned>(limit, BATCH));
    for (uint64_t i = 0; i < avail; ++i) {
      const auto& src = rl.in_ring[(tail + i) & (Bridge::RelayState::IN_CAP - 1)];
      uint8_t* dst = r.staging + ((r.filled + i) & r.mask) * REC;
      record_header(dst, src.len, r.lane, src.from);
      memcpy(dst + 16, src.bytes, src.len);
      bytes += src.len;
    }
    tail += avail;
    datagrams = slots_written = avail;
  } else if (b->rx_mapped == 1) {
    const uint64_t avail = std::min<uint64_t>(head - tail, std::min<unsigned>(limit, BATCH));
    for (uint64_t i = 0; i < avail; ++i) {
      const auto& src = rl.in_ring[(tail + i) & (Bridge::RelayState::IN_CAP - 1)];
      uint8_t* dst = m.data + ((m.head + i) & m.mask) * m.slot_bytes;
      if (ftrace::on) ftrace::frame(ftrace::parse(src.bytes, src.len), ftrace::RX_RELAY, ftrace::WANT_IN);
      mapped_header(dst, src.len, r.lane, src.from);
      memcpy(dst + TC_RX_HEADER_BYTES, src.bytes, src.len);
      bytes += src.len;
    }
    tail += avail;
    datagrams = slots_written = avail;
  } else {
    // rx_mapped == 2 (coalesced groups): pack consecutive same-length frames from the same source
    // into one write-combined group slot (up to TC_RX_GROUP_BYTES), matching native UDP GRO.
    while (tail < head && slots_written < limit) {
      const auto& first = rl.in_ring[tail & (Bridge::RelayState::IN_CAP - 1)];
      const uint32_t stride = first.len ? first.len : 1;
      const sockaddr_in from = first.from;
      uint8_t* dst = m.data + ((m.head + slots_written) & m.mask) * m.slot_bytes;
      uint32_t total = 0;
      uint64_t grp_pkts = 0;
      while (tail < head) {
        const auto& cur = rl.in_ring[tail & (Bridge::RelayState::IN_CAP - 1)];
        if (grp_pkts && (cur.len != first.len || cur.from.sin_addr.s_addr != from.sin_addr.s_addr ||
                         cur.from.sin_port != from.sin_port)) break;
        if (total + cur.len > TC_RX_GROUP_BYTES) break;
        if (ftrace::on) ftrace::frame(ftrace::parse(cur.bytes, cur.len), ftrace::RX_RELAY, ftrace::WANT_IN);
        memcpy(dst + TC_RX_GROUP_HEADER + total, cur.bytes, cur.len);
        total += cur.len;
        ++grp_pkts;
        ++tail;
      }
      auto* words = reinterpret_cast<volatile uint64_t*>(dst);
      words[0] = total;
      words[1] = uint64_t(stride) | (uint64_t(r.lane) << 32);
      words[2] = uint64_t(from.sin_addr.s_addr) | (uint64_t(from.sin_port) << 32);
      ++m.groups;
      ++slots_written;
      datagrams += grp_pkts;
      bytes += total;
    }
  }
  rl.in_tail.store(tail, std::memory_order_release);
  if (!slots_written) return false;
  if (b->rx_mapped) {
    m.head += slots_written;
    m.prepared = 0;
    publish_slots(m.ctrl, m.head);
    b->add(C_RECEIVED, datagrams);
    b->add(C_BYTES_IN, bytes);
  } else {
    r.prepared = 0;
    counted_in(b, r, ri, datagrams, bytes, ftrace::RX_RELAY);
  }
  return true;
}

bool poll_in(Bridge* b, unsigned ri, uint64_t now) {
  auto poll_main = [&] {
    if (b->bootstrap_ring != ri || !b->bootstrap.active()) return poll_udp_in(b, ri, now);
    // Alternate the first reader after a productive visit. Either may otherwise
    // use the only free slot on every visit. Both use this thread's ring cursor.
    return bootstrap_tcp::poll_both(b->bootstrap_first, [&] { return poll_bootstrap(b, ri); },
                                   [&] { return poll_udp_in(b, ri, now); });
  };
  if (ri == 1 && b->relay.mode == Bridge::RelayMode::follower && b->relay.in_ring) {
    return bootstrap_tcp::poll_both(b->relay.drain_first, [&] { return poll_relay_in(b, ri); }, poll_main);
  }
  return poll_main();
}
