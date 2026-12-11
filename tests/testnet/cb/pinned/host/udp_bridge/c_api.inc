// Part of udp_bridge.cc, included only from there, in order (inside its extern "C" block).
// Holds: the library's exported C API (tc_bridge_*), which bridge/udp_bridge_lib.py loads.

void* tc_bridge_create(const tc_bridge_config* config, tc_wire_attach* attach) {
  last_error.clear();
  ftrace::open_once();  // TC_TERM_FRAG_TRACE=1: the process's fragment trace (all its bridges)
  if (!config || !attach) { last_error = "null argument"; return nullptr; }
  const tc_bridge_config& c = *config;
  if (c.version != TC_WIRE_ABI_VERSION) { last_error = "ABI version"; return nullptr; }
  if (c.in_rings < 1 || c.in_rings > TC_WIRE_IN_RINGS_MAX) { last_error = "in_rings"; return nullptr; }
  if (!pow2(c.out_capacity) || !pow2(c.in_capacity)) { last_error = "capacities must be powers of two"; return nullptr; }
  if (c.out_mode > 2) { last_error = "out_mode"; return nullptr; }
  const char* mode = getenv("TC_BRIDGE_SPLIT_IO");
  bool split = mode && strcmp(mode, "1") == 0;
  const char* repair = getenv("TC_BRIDGE_REPAIR_PORT");
  const bool separate_repair = repair && !strcmp(repair, "1") && c.in_rings == 3;
  const char* segmentation = getenv("TC_BRIDGE_GSO");
  const bool segment_tx = segmentation && strcmp(segmentation, "1") == 0;
#ifdef TC_BRIDGE_IMPAIR
  if (split || segment_tx) { last_error = "split I/O and segmentation require the plain bridge"; return nullptr; }
#endif
  const char* coalescing = getenv("TC_BRIDGE_GRO_LANE_ONE");
  const bool coalesce_rx = coalescing && strcmp(coalescing, "1") == 0;
#if defined(TC_BRIDGE_IMPAIR) || defined(TC_BRIDGE_STAMP)
  if (coalesce_rx) { last_error = "receive coalescing requires the plain bridge"; return nullptr; }
#endif
  if (coalesce_rx && c.in_rings < 2) { last_error = "receive coalescing requires lane one"; return nullptr; }
  const char* striping = getenv("TC_BRIDGE_RX_STRIPES");
  const unsigned stripes = striping ? unsigned(atoi(striping)) : 1;
  const char* striped_ring = getenv("TC_BRIDGE_STRIPE_RING");
  const unsigned stripe_ring = striped_ring ? unsigned(atoi(striped_ring)) : 1;
  if (stripes < 1 || stripes > STRIPES_MAX || (stripes > 1 && stripe_ring >= c.in_rings)) {
    last_error = "TC_BRIDGE_RX_STRIPES: 1.." + std::to_string(STRIPES_MAX) + " sockets on an existing ring";
    return nullptr;
  }
  const bool reuseport = env_u64("TC_BRIDGE_RX_REUSEPORT", 0) != 0;
  const char* copying = getenv("TC_BRIDGE_RX_COPIER");
  const char* ordered = getenv("TC_BRIDGE_RX_ORDERED");
  // Section 12: the mapped receive ring replaces the staging copies; the transport-only pieces of
  // round two (stripes, copier, ordered drain) have nothing to do with it and are refused with it.
  const unsigned rx_mapped = unsigned(env_u64("TC_BRIDGE_RX_MAPPED", 0));
  // Section 12.11: the card writes outbound records straight into mapped, cached host memory (the
  // host never reads write-combined memory), publishes the head after a system fence, and holds
  // when the ring is full; the transmit thread sends from the slots and stores the tail.
  const bool tx_mapped = env_u64("TC_BRIDGE_TX_MAPPED", 0) != 0;
  const uint32_t out_mode = tx_mapped ? 0 : c.out_mode;
  const char* ingest = getenv("TC_BRIDGE_RX_INGEST_CUBIN");
  if (rx_mapped) {
    std::string why;
    if (rx_mapped > 2) why = "TC_BRIDGE_RX_MAPPED: 0, 1 (slots) or 2 (coalesced groups, host tests)";
    else if ((copying && !strcmp(copying, "1")) || (ordered && !strcmp(ordered, "1")))
      why = "the mapped ring replaces the copier and the ordered drain (it drains stripes in order itself): turn them off";
    else if (stripes > 1 && rx_mapped != 2) why = "several sockets in front of the mapped ring need groups (format 2)";
    else if (rx_mapped == 1 && coalesce_rx) why = "mapped slots hold one datagram each: receive coalescing off";
    else if (!ingest || !*ingest) why = "TC_BRIDGE_RX_INGEST_CUBIN: the ingest kernel's cubin";
    else if (c.in_rings > TC_RX_RINGS_MAX) why = "mapped receive: at most 4 rings";
#ifdef TC_BRIDGE_STAMP
    why = "the mapped ring has no receive stamps";
#endif
    if (!why.empty()) { last_error = why; return nullptr; }
    // The receive thread must never call CUDA: an outbound ring that needs copies gets its own thread.
    if (out_mode != 0) split = true;
  }
  Bridge* b = new Bridge();
  b->copier = copying && !strcmp(copying, "1");
  b->rx_ordered = ordered && !strcmp(ordered, "1");
  b->rx_mapped = rx_mapped;
  b->tx_mapped = tx_mapped;
  b->stripe_groups = unsigned(std::max<uint64_t>(1, env_u64("TC_BRIDGE_RX_STRIPE_GROUPS", 1)));
  if (rx_mapped) b->ingest_cubin = ingest;
  b->split_io = split;
  b->segment_tx.store(segment_tx, std::memory_order_relaxed);
  if (const double mbps = double(env_u64("TC_BRIDGE_TX_PACE_MBPS", 0)); mbps > 0) {
    b->pace_bytes_per_ns = mbps * 1e6 / 8.0 / 1e9;
  }
  b->pace_burst = double(std::max<uint64_t>(env_u64("TC_BRIDGE_TX_PACE_BURST", 131072), TC_WIRE_FRAME_MAX));
  b->pace_loopback = env_u64("TC_BRIDGE_TX_PACE_LOOPBACK", 0) != 0;
  parse_peer_pace_overrides(b, getenv("TC_BRIDGE_TX_PEER_PACE_MBPS"));
  if (!parse_relay_config(b)) { delete b; return nullptr; }
  const char* per_peer_env = getenv("TC_BRIDGE_TX_PER_PEER");
  if (per_peer_env && *per_peer_env) {
    b->per_peer_tx = strcmp(per_peer_env, "0") != 0;
  } else {
    // Auto-enable per-peer TX threads whenever pacing or Turbine relay is active (eliminates HOL blocking).
    b->per_peer_tx = b->pace_bytes_per_ns > 0 || b->peer_pace_override_count > 0 ||
                     b->relay.mode != Bridge::RelayMode::off;
  }
  b->per_peer_all = env_u64("TC_BRIDGE_TX_PER_PEER_ALL", 0) != 0 || (per_peer_env && !strcmp(per_peer_env, "1"));
  b->per_peer_tx |= b->per_peer_all;
  b->peer_tx_drop = env_u64("TC_BRIDGE_TX_PEER_DROP", 0) != 0;
  b->peer_tx_stall_ns = env_u64("TC_BRIDGE_TX_PEER_STALL_US", 25000) * 1000ull;
  const uint64_t pq = env_u64("TC_BRIDGE_TX_PEER_QUEUE", 128);
  if (!pow2(pq) || pq < 32 || pq > 65536) {
    last_error = "TC_BRIDGE_TX_PEER_QUEUE: power of two in 32..65536";
    delete b;
    return nullptr;
  }
  b->peer_tx_queue_cap = uint32_t(pq);
  for (auto& w : b->counters) w.store(0);
  b->cfg = c;
  b->ctx = static_cast<CUcontext>(c.cu_context);
  if (!b->ctx && !cu_ok(cuCtxGetCurrent(&b->ctx), "cuCtxGetCurrent")) { delete b; return nullptr; }
  if (!b->ctx) { last_error = "no CUDA context"; delete b; return nullptr; }
  if (!cu_ok(cuCtxPushCurrent(b->ctx), "cuCtxPushCurrent")) { delete b; return nullptr; }
  bool ok = cu_ok(cuStreamCreate(&b->in_stream, CU_STREAM_NON_BLOCKING), "in stream") &&
            cu_ok(cuStreamCreate(&b->out_stream, CU_STREAM_NON_BLOCKING), "out stream");
  b->rings = c.in_rings;
  for (unsigned r = 0; ok && r < b->rings; ++r) {
    InRing& x = b->in[r];
    const bool repair_lane = separate_repair && r == 2;
    x.lane = repair_lane ? 1 : uint16_t(r % TC_WIRE_LANES);
    x.capacity = repair_lane ? c.out_capacity : c.in_capacity;
    x.mask = x.capacity - 1;
    const unsigned socks = r == stripe_ring ? stripes : 1;
    x.reuseport = reuseport && socks > 1;
    x.fd = open_socket(c.bind_addr, c.port[r], x.reuseport);
    // Shared port: the probe of measure_capacity could land on any of the sockets, so one is measured first.
    if (x.fd >= 0 && x.reuseport) measure_capacity(x, c.bind_addr);
    if (x.fd >= 0 && socks > 1 && !open_stripes(x, c.bind_addr, socks)) { ok = false; break; }
    if (coalesce_rx && r == 1 && x.fd >= 0) {
      int enabled = 1;
      for (unsigned s = 0; ok && s < x.stripes; ++s)
        if (setsockopt(x.stripe_fd(s), IPPROTO_UDP, UDP_GRO, &enabled, sizeof enabled)) {
          last_error = std::string("UDP_GRO: ") + strerror(errno);
          ok = false;
        }
      if (!ok) break;
      const unsigned batch = !b->rx_mapped && (x.reuseport || x.stripes == 1) ? BATCH : 1;
      x.gro = std::make_unique<GroReceive>(batch);
      for (unsigned s = 1; s < x.stripes; ++s) x.extra_gro[s] = std::make_unique<GroReceive>(batch);
    }
    if (x.fd >= 0 && !x.reuseport) measure_capacity(x, c.bind_addr);
    else if (x.fd >= 0) x.capacity_datagrams *= x.stripes;  // the senders' share of each socket, all of them
    ok = x.fd >= 0 &&
         cu_ok(cuMemAlloc(&x.d_records, x.capacity * REC), "inbound ring") &&
         cu_ok(cuMemAlloc(&x.d_head, 16), "inbound head") &&
         cu_ok(cuMemsetD8(x.d_head, 0, 16), "inbound head clear");
    if (ok && b->rx_mapped) {
      // Write-combined slots on the frame lanes (TC_BRIDGE_RX_WC, default on). Ring 0 (control lane)
      // stays cached: it is small, and the leader's wire-clock capture reads its frames' first bytes.
      ok = alloc_mapped(b, x, r != 0 && env_u64("TC_BRIDGE_RX_WC", 1) != 0);
      continue;
    }
    ok = ok &&
         (x.staging = static_cast<uint8_t*>(pinned(x.capacity * REC))) != nullptr &&
         (x.head_words = static_cast<uint64_t*>(pinned(x.capacity * 8))) != nullptr &&
         (x.tail = static_cast<volatile uint64_t*>(mapped(64, &x.d_tail))) != nullptr;
  }
  b->out_cap = c.out_capacity;
  b->out_mask = c.out_capacity - 1;
  b->out_vram = out_mode != 0;
  b->out_hybrid = out_mode == 2;
  b->cfg.out_mode = out_mode;
#ifndef TC_BRIDGE_IMPAIR
  if (const char* refs = getenv("TC_BRIDGE_TX_REFS"))
    b->out_refs = (!b->out_vram || b->out_hybrid) && !strcmp(refs, "1");
#endif
  if (ok) {
    if (b->out_vram) {
      ok = cu_ok(cuMemAlloc(&b->d_out_records, b->out_cap * REC), "outbound ring") &&
           (b->out_records = static_cast<uint8_t*>(pinned(b->out_cap * REC))) != nullptr;
      if (ok && b->out_hybrid) {
        b->out_head = static_cast<volatile uint64_t*>(mapped(64, &b->d_out_head));
        ok = b->out_head != nullptr;
      } else if (ok) {
        ok = cu_ok(cuMemAlloc(&b->d_out_head, 16), "outbound head") &&
             cu_ok(cuMemsetD8(b->d_out_head, 0, 16), "outbound head clear") &&
             (b->out_head = static_cast<volatile uint64_t*>(pinned(64))) != nullptr;
      }
    } else {
      ok = (b->out_records = static_cast<uint8_t*>(mapped(b->out_cap * REC, &b->d_out_records))) != nullptr &&
           (b->out_head = static_cast<volatile uint64_t*>(mapped(64, &b->d_out_head))) != nullptr;
    }
    ok = ok && (b->out_tail = static_cast<volatile uint64_t*>(mapped(64, &b->d_out_tail))) != nullptr;
  }
  if (ok) ok = cu_ok(cuCtxSynchronize(), "synchronize");
  CUcontext popped;
  cuCtxPopCurrent(&popped);
  if (!ok) { std::string e = last_error; release(b); last_error = e; return nullptr; }
  // The ring fields of the attach block; the caller fills hosted and peers.
  attach->version = TC_WIRE_ABI_VERSION;
  attach->in_rings = b->rings;
  attach->flags = b->out_refs ? TC_WIRE_ATTACH_TX_REFS : 0;
  attach->out_capacity = b->out_cap;
  attach->out_records = b->d_out_records;
  attach->out_head = b->d_out_head;
  attach->out_tail = b->d_out_tail;
  for (unsigned r = 0; r < TC_WIRE_IN_RINGS_MAX; ++r) {
    bool on = r < b->rings;
    attach->in_capacity[r] = on ? b->in[r].capacity : 0;
    attach->in_records[r] = on ? b->in[r].d_records : 0;
    attach->in_head[r] = on ? b->in[r].d_head : 0;
    attach->in_tail[r] = on ? b->in[r].d_tail : 0;
  }
#ifdef TC_BRIDGE_IMPAIR
  if (const char* p = getenv("TC_BRIDGE_CONTROL")) b->control_path = p;
  if (const char* s = getenv("TC_BRIDGE_IMPAIR")) {
    if (!parse_impair(s, &b->impair, now_ns())) { std::string e = last_error; release(b); last_error = e; return nullptr; }
  }
  b->impair_next = b->impair;
  b->rng.s = b->impair.seed;
#endif
  return b;
}

// Isolated KAT: the small standard create path owns both sets of allocations.
 // Only a TX worker starts for the child. Duplicating the same open file
 // description preserves the exact authenticated UDP source address/port.
int tc_bridge_start_bulk_child(void* parent,void* child) {
  auto* p=static_cast<Bridge*>(parent);auto* b=static_cast<Bridge*>(child);
  if(!p||!b||p==b||b->running||p->rings<2||b->rings<2||p->ctx!=b->ctx)return -1;
  int fd=dup(p->in[1].fd);if(fd<0)return -1;
  close(b->in[1].fd);b->in[1].fd=fd;
  b->bulk_tx_only=true;b->split_io=false;b->stop.store(false);b->peer_tx_stop.store(false);
  if (b->relay.mode == Bridge::RelayMode::leader)
    p->relay.has_bulk_child.store(true, std::memory_order_relaxed);
  if (!start_relay_if_needed(b, true)) return -1;
  int rc=pthread_create(&b->thread,nullptr,run<Io::transmit>,b);
  if(rc)return -1;
  b->running=true;return 0;
}
int tc_bridge_bootstrap_tcp(void* handle, uint32_t ring, uint32_t peer_addr, uint16_t peer_port) {
  auto* b = static_cast<Bridge*>(handle);
  if (!b || b->running || ring >= b->rings) return EINVAL;
  sockaddr_in address{}, peer{};
  socklen_t length = sizeof(address);
  if (getsockname(b->in[ring].fd, reinterpret_cast<sockaddr*>(&address), &length)) return errno;
  peer.sin_family = AF_INET;
  peer.sin_addr.s_addr = peer_addr;
  peer.sin_port = peer_port;
  const int error = b->bootstrap.listen_at(address, peer);
  if (!error) b->bootstrap_ring = ring;
  return error;
}

int tc_bridge_start(void* handle) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || b->running) return -1;
  if (const char* trace = getenv("TC_BRIDGE_WIRE_CLOCK_FILE")) {
    if ((trace[0] != 'R' && trace[0] != 'S') || trace[1] != ':' || trace[2] != '/') {
      last_error = "invalid wire clock direction/path";
      return -1;
    }
    b->wire_clock = std::make_unique<WireClockEntry[]>(WIRE_CLOCK_CAP);
    b->wire_clock_direction = trace[0];
    b->wire_clock_path = trace + 2;
    b->wire_clock_count = 0;
  }
  b->stop.store(false);
  b->peer_tx_stop.store(false);
  if (!start_relay_if_needed(b, false)) return -1;
  if (b->rx_mapped && !ingest_start(b)) { stop_relay_if_needed(b); return -1; }
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  if (b->cfg.cpu >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(b->cfg.cpu, &set);
    pthread_attr_setaffinity_np(&attr, sizeof set, &set);
  }
  int rc = pthread_create(&b->thread, &attr, b->split_io ? run<Io::receive> : run<Io::both>, b);
  pthread_attr_destroy(&attr);
  if (rc != 0) { last_error = std::string("pthread_create: ") + strerror(rc); return -1; }
  if (b->split_io && (rc = pthread_create(&b->tx_thread, nullptr, run<Io::transmit>, b)) != 0) {
    b->stop.store(true);
    pthread_join(b->thread, nullptr);
    last_error = std::string("pthread_create transmit: ") + strerror(rc);
    return -1;
  }
  if (b->copier && (rc = pthread_create(&b->copy_thread, nullptr, run_copier, b)) != 0) {
    b->stop.store(true);
    pthread_join(b->thread, nullptr);
    if (b->split_io) pthread_join(b->tx_thread, nullptr);
    last_error = std::string("pthread_create copier: ") + strerror(rc);
    return -1;
  }
  b->running = true;
  return 0;
}

int tc_bridge_stop(void* handle) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b) return -1;
  if (!b->running) return 0;
  stop_relay_if_needed(b);
  b->stop.store(true);
  idle::wake_all();  // this bridge's threads, if asleep (idle.inc), see the stop now
  pthread_join(b->thread, nullptr);
  if (b->split_io) pthread_join(b->tx_thread, nullptr);
  if (b->copier && !b->bulk_tx_only) pthread_join(b->copy_thread, nullptr);
  stop_peer_tx(b);
  ingest_stop(b);
  if (b->wire_clock) {
    const uint64_t count = b->wire_clock_count;
    const auto kept = std::min(count, uint64_t(WIRE_CLOCK_CAP));
    auto* log = fopen(b->wire_clock_path, "wbx");
    if (!log) {
      fprintf(stderr, "udp_bridge: wire clock open failed: %s\n", strerror(errno));
    } else {
      const bool wrote = fwrite(&count, sizeof count, 1, log) == 1 &&
          fwrite(b->wire_clock.get(), sizeof(WireClockEntry), kept, log) == kept;
      if (fclose(log) || !wrote) fprintf(stderr, "udp_bridge: wire clock write failed\n");
    }
    b->wire_clock.reset();
  }
  b->running = false;
  return 0;
}

void tc_bridge_counters(void* handle, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  for (int i = 0; i < C_WORDS; ++i) out[i] = b ? b->counters[i].load(std::memory_order_relaxed) : 0;
  // Section 12: "copied in" is what reached the device ring, which the card itself publishes.
  if (b && b->rx_mapped) {
    out[C_COPIED_IN] = 0;
    for (unsigned r = 0; r < b->rings && r < 16; ++r) {
      const uint64_t n = __atomic_load_n(const_cast<const uint64_t*>(&b->in[r].map.ctrl->published), __ATOMIC_ACQUIRE);
      out[C_RING_IN + r] = n;
      out[C_COPIED_IN] += n;
    }
  }
}

void tc_bridge_destroy(void* handle) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b) return;
  tc_bridge_stop(b);
  release(b);
}

// ----- additions beyond wire_abi.h (this library's own; documented in the host record) -----

// Bit 0: test impairment. Bit 1: split I/O. Bit 2: TX segmentation. Bit 3: RX coalescing.
// Bit 4: shared outbound payload references. Bits 8..15: the ABI version.
// ---------- host idle (idle.inc): the driver's side ----------
// The driver's service loop and launch workers (bundle/driver/host_idle.py) share this process's activity clock
// with the bridge's threads: they read words[0] (the latest activity, CLOCK_MONOTONIC ns) as a plain u64, note
// what they see the card do, and wait here (ctypes releases the interpreter's lock for the call).
uint64_t* tc_idle_words(void) {
  return reinterpret_cast<uint64_t*>(&idle::hub().words[0]);
}
// Activity now: refresh the clock and wake every loop of this process that waits.
void tc_idle_note(void) { idle::note(now_ns()); }
// Wake every waiting loop (a stop).
void tc_idle_wake(void) { idle::wake_all(); }
// Wait up to timeout_ns on this thread's wake descriptor, unless the process saw activity within spin_ns.
// loop: the idle::Loop it is counted under (5 TURN, 6 WORKER). 1 woken, 0 ran out, -1 did not wait.
int tc_idle_wait(uint64_t timeout_ns, uint64_t spin_ns, uint32_t loop) {
  pollfd fds[1];
  return idle::block(idle::thread_sleeper(), idle::Loop(loop < idle::LOOPS ? loop : idle::WORKER), fds, 0,
                     timeout_ns, spin_ns, [] { return false; });
}
// A loop's settings as the environment gives them: out[0] on, [1] spin, [2] yield, [3] first wait, [4] longest
// wait, [5] the quiet after which [6] is the longest wait (ns); out holds 8 words. loop: an idle::Loop. Returns 0, or
// -1 for an unknown loop.
int tc_idle_settings(uint32_t loop, uint64_t* out) {
  if (loop >= idle::LOOPS || !out) return -1;
  const idle::Settings s = idle::settings(idle::Loop(loop));
  out[0] = s.on; out[1] = s.spin_ns; out[2] = s.yield_ns; out[3] = s.first_ns; out[4] = s.max_ns;
  out[5] = s.deep_ns; out[6] = s.deep_max_ns; out[7] = 0;
  return 0;
}
// Diagnostics: [0] the latest activity, [1] loops waiting now, [2] clock refreshes, [3] eventfd wakes, then per
// loop (idle::LOOPS of them, in idle::Loop order) four words: waits, waits woken, waits run out, ns waited.
void tc_idle_stats(uint64_t* out) {
  idle::Hub& h = idle::hub();
  out[0] = h.words[0].load(); out[1] = h.words[1].load(); out[2] = h.refreshes.load(); out[3] = h.wakes.load();
  for (unsigned l = 0; l < idle::LOOPS; ++l) {
    out[4 + 4 * l] = h.waits[l].load(); out[5 + 4 * l] = h.woken[l].load();
    out[6 + 4 * l] = h.expired[l].load(); out[7 + 4 * l] = h.waited_ns[l].load();
  }
}

// The waits' timeline: up to max (start ns, waits) pairs, oldest first, for the 100 ms buckets in which a loop of
// this process began a wait (idle::BUCKET_NS, the last idle::BUCKETS of them). Returns the pairs written.
unsigned tc_idle_timeline(uint64_t* out, unsigned max) {
  idle::Hub& h = idle::hub();
  std::vector<std::pair<uint64_t, uint64_t>> rows;
  for (auto& w : h.timeline) {
    const uint64_t v = w.load(std::memory_order_relaxed);
    if (v & 0xffffff) rows.emplace_back((v >> 24) * idle::BUCKET_NS, v & 0xffffff);
  }
  std::sort(rows.begin(), rows.end());
  const unsigned n = unsigned(std::min<size_t>(rows.size(), max));
  const size_t skip = rows.size() - n;  // the newest max
  for (unsigned i = 0; i < n; ++i) { out[2 * i] = rows[skip + i].first; out[2 * i + 1] = rows[skip + i].second; }
  return n;
}

uint32_t tc_bridge_info(void) {
#ifdef TC_BRIDGE_IMPAIR
  return 1u | (TC_WIRE_ABI_VERSION << 8);
#elif defined(TC_BRIDGE_STAMP)
  return 22u | (TC_WIRE_ABI_VERSION << 8);
#else
  return 30u | (TC_WIRE_ABI_VERSION << 8);
#endif
}

void tc_bridge_segment_counters(void* handle, uint64_t* out) {
  auto* b = static_cast<Bridge*>(handle);
  if (!b || !out) return;
  out[0] = b->segment_calls.load(std::memory_order_relaxed);
  out[1] = b->segmented_packets.load(std::memory_order_relaxed);
}

void tc_bridge_gro_counters(void* handle, uint64_t* out) {
  auto* b = static_cast<Bridge*>(handle);
  if (!b || !out) return;
  out[0] = b->gro_messages.load(std::memory_order_relaxed);
  out[1] = b->gro_packets.load(std::memory_order_relaxed);
}

const char* tc_bridge_last_error(void) { return last_error.c_str(); }

// Fragment trace (TC_TERM_FRAG_TRACE=1): [0] on, [1] records written, [2] ring records, [3] CLOCK_REALTIME now.
void tc_bridge_frag_trace_info(uint64_t* out) {
  out[0] = ftrace::on;
  out[1] = ftrace::on ? ftrace::header->head.load(std::memory_order_relaxed) : 0;
  out[2] = ftrace::on ? ftrace::header->records : 0;
  out[3] = ftrace::realtime();
}
// Write the mapped trace file's dirty pages now (a stall dump calls it; the file is complete without it once
// the process ends). 0, or errno.
int tc_bridge_frag_trace_sync(void) {
  if (!ftrace::on) return 0;
  return msync(ftrace::header, ftrace::mapped_bytes, MS_SYNC) == 0 ? 0 : errno;
}

// Section 10: the local port of each of ring's sockets (stripe 0 first); returns how many.
int tc_bridge_stripe_ports(void* handle, uint32_t ring, uint16_t* out, uint32_t room) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out || ring >= b->rings) return -1;
  const InRing& x = b->in[ring];
  for (unsigned s = 0; s < x.stripes && s < room; ++s) {
    sockaddr_in a{};
    socklen_t n = sizeof a;
    if (getsockname(x.stripe_fd(s), reinterpret_cast<sockaddr*>(&a), &n) != 0) return -1;
    out[s] = ntohs(a.sin_port);
  }
  return int(x.stripes);
}

// Section 10. out[0] datagrams of the largest frame all of ring's sockets hold, [1] granted
// buffer per socket (bytes), [2] the kernel's charge for one such datagram, [3] sockets.
// 0 on success; -1 for a ring that does not exist.
int tc_bridge_rx_capacity(void* handle, uint32_t ring, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out || ring >= b->rings) return -1;
  const InRing& x = b->in[ring];
  out[0] = x.capacity_datagrams; out[1] = x.rcvbuf; out[2] = x.truesize; out[3] = x.stripes;
  return 0;
}

// Section 10 diagnostics (16 words): [0] longest gap between receive passes (ns), [1] gaps of
// 1 ms or more, [2] longest copy enqueue (ns), [3] enqueues of 1 ms or more, [4] most slots
// staged but not yet copied, [5] copier on, then per ring r < 2: [6+5r] sockets, [7+5r] datagrams
// held (capacity), [8+5r] highest queue charge seen on one socket (bytes), [9+5r] kernel drops
// summed over the ring's sockets, [10+5r] queue charge now (bytes).
void tc_bridge_rx_diag(void* handle, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out) return;
  for (unsigned i = 0; i < 16; ++i) out[i] = 0;
  out[0] = b->pass_gap_max.load(); out[1] = b->pass_gaps_over_ms.load();
  out[2] = b->push_max.load(); out[3] = b->pushes_over_ms.load();
  out[4] = b->backlog_max.load(); out[5] = b->copier;
  for (unsigned r = 0; r < b->rings && r < 2; ++r) {
    const InRing& x = b->in[r];
    uint64_t drops = 0, queued_now = 0;
    for (unsigned s = 0; s < x.stripes; ++s) {
      uint64_t q = 0, d = 0;
      socket_memory(x.stripe_fd(s), &q, &d);
      drops += d; queued_now += q;
    }
    out[6 + 5 * r] = x.stripes; out[7 + 5 * r] = x.capacity_datagrams; out[8 + 5 * r] = x.rmem_high;
    out[9 + 5 * r] = drops; out[10 + 5 * r] = queued_now;
  }
}

// Section 11 diagnostics (64 words): [0..15] copy-enqueue durations (bucket b: under 2^b us),
// [16] when the longest began (CLOCK_MONOTONIC ns), [17] records it carried, [18] ordered drain on,
// then per ring r < 2 at 20+8r: [0] longest time records handed to the card stayed unread with
// its tail not moving (ns), [1] when that began, [2] records unread then, [3] ordered steps,
// [4] runs cut short (next stripe already held data), [5] resynchronisations, [6] sockets.
void tc_bridge_rx_diag2(void* handle, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out) return;
  for (unsigned i = 0; i < 64; ++i) out[i] = 0;
  for (unsigned i = 0; i < 16; ++i) out[i] = b->push_hist[i].load();
  out[16] = b->push_max_at.load(); out[17] = b->push_max_records.load(); out[18] = b->rx_ordered;
  for (unsigned r = 0; r < b->rings && r < 2; ++r) {
    const InRing& x = b->in[r];
    uint64_t* w = out + 20 + 8 * r;
    w[0] = x.card_stall_max; w[1] = x.card_stall_at; w[2] = x.card_stall_unread;
    w[3] = x.ordered_steps; w[4] = x.ordered_skips; w[5] = x.ordered_resyncs; w[6] = x.stripes;
  }
}

// The local port socket r is bound to (host order; useful with port 0 = any).
int tc_bridge_port(void* handle, uint32_t ring) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || ring >= b->rings) return -1;
  sockaddr_in a{};
  socklen_t n = sizeof a;
  if (getsockname(b->in[ring].fd, reinterpret_cast<sockaddr*>(&a), &n) != 0) return -1;
  return ntohs(a.sin_port);
}

// Section 12. Stop the ingest kernel now (before a context synchronisation that would wait on it);
// tc_bridge_stop also does it. 0 on success.
int tc_bridge_rx_ingest_stop(void* handle) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b) return -1;
  ingest_stop(b);
  return 0;
}

// Section 12 diagnostics (160 words). [0] format (0 off, 1 slots, 2 groups), [1] rings, [2] ingest
// blocks, [3] threads, [4] idle sleep cap (ns), [5] receive syscalls, [6] those that returned data,
// [7] time in receive passes that moved data (ns), [8] receive thread CPU (ns, at its end), [9]
// copy-enqueue time total (ns), [10] copier CPU (ns), [11] longest gap between receive passes
// (ns), [12] FIONREAD probes. Per ring r < 3 at 16 + 48r: [0] slots, [1] slot bytes, [2]
// write-combined, [3] head (published), [4] card tail, [5] card published (device records),
// [6] producer full stops, [7] longest full stall (ns; one still open counts to now), [8] empty
// records, [9] groups, [10] batch; then [16..47] the card's tc_rx_diag.
void tc_bridge_rx_mapped_diag(void* handle, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out) return;
  for (unsigned i = 0; i < 160; ++i) out[i] = 0;
  out[0] = b->rx_mapped; out[1] = b->rings; out[2] = b->ingest_blocks; out[3] = b->ingest_threads;
  out[4] = b->ingest_sleep_ns; out[5] = b->rx_syscalls.load() + rx_syscall_count.load(); out[6] = b->rx_syscalls_data.load();
  out[7] = b->rx_busy_ns.load(); out[8] = b->rx_cpu_ns.load(); out[9] = b->push_ns.load(); out[10] = b->copier_cpu_ns.load();
  out[11] = b->pass_gap_max.load(); out[12] = rx_syscall_count.load();
  for (unsigned r = 0; b->rx_mapped && r < b->rings && r < 3; ++r) {
    const auto& m = b->in[r].map;
    uint64_t* w = out + 16 + 48 * r;
    w[0] = m.slots; w[1] = m.slot_bytes; w[2] = m.wc; w[3] = m.head;
    w[4] = __atomic_load_n(const_cast<const uint64_t*>(&m.ctrl->tail), __ATOMIC_ACQUIRE);
    w[5] = __atomic_load_n(const_cast<const uint64_t*>(&m.ctrl->published), __ATOMIC_ACQUIRE);
    w[6] = m.full_stops;
    w[7] = std::max(m.full_max_ns, m.full_since ? now_ns() - m.full_since : 0);
    w[8] = m.empty; w[9] = m.groups; w[10] = m.batch;
    memcpy(w + 16, const_cast<const tc_rx_diag*>(&m.ctrl->diag), sizeof(tc_rx_diag));
  }
}

// Section 12, TEST ONLY (host tests and the card ring test drive an external consumer): ring r's
// host view. out[0] data ring (host address), [1] control block (host address), [2] slots, [3] slot
// bytes, [4] device records, [5] device head, [6] device tail, [7] device capacity. -1 when off.
int tc_bridge_rx_mapped_view(void* handle, uint32_t ring, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out || !b->rx_mapped || ring >= b->rings) return -1;
  const InRing& x = b->in[ring];
  out[0] = uint64_t(uintptr_t(x.map.data)); out[1] = uint64_t(uintptr_t(x.map.ctrl));
  out[2] = x.map.slots; out[3] = x.map.slot_bytes;
  out[4] = x.d_records; out[5] = x.d_head; out[6] = x.d_tail; out[7] = x.capacity;
  return 0;
}

// Section 12.10 outbound diagnostics (64 words): [0] batches, [1] datagrams, [2] longest lag
// (first pass that saw unsent records -> their tail store, ns), [3] longest device-to-host copy and
// wait, [4] longest send of one batch, [5] most records unsent, [6] passes that found the outbound
// ring full (the card holds), [7] EAGAIN/ENOBUFS retries, [8] out_mode, [9] longest gap between
// transmit passes, [10] outbound capacity, [11] copy time total, [12] send time total; [16..31]
// lag, [32..47] send, [48..63] copy histograms (bucket k: under 2^k us). Read after the run.
void tc_bridge_tx_diag(void* handle, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out) return;
  const auto& t = b->tx;
  for (unsigned i = 0; i < 64; ++i) out[i] = 0;
  out[0] = t.batches; out[1] = t.datagrams; out[2] = t.lag_max; out[3] = t.mirror_max; out[4] = t.send_max;
  out[5] = t.backlog_max; out[6] = t.full; out[7] = t.retries; out[8] = b->cfg.out_mode; out[9] = t.gap_max;
  out[10] = b->out_cap; out[11] = t.mirror_ns; out[12] = t.send_ns;
  out[13] = t.busy_ns; out[14] = t.cpu_ns; out[15] = t.cuda_calls;  // section 12.11
  // [14]: the transmit thread's CPU time, set when it ends (it busy-polls: about its lifetime).
  for (unsigned i = 0; i < 16; ++i) { out[16 + i] = t.lag_hist[i]; out[32 + i] = t.send_hist[i]; out[48 + i] = t.mirror_hist[i]; }
}

// TEST ONLY: set the impairment from text (the format of TC_BRIDGE_IMPAIR / the control file).
// -1 on a build without -DTC_BRIDGE_IMPAIR or bad text.
int tc_bridge_impair(void* handle, const char* text) {
#ifdef TC_BRIDGE_IMPAIR
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b) return -1;
  std::lock_guard<std::mutex> g(b->impair_lock);
  Impair m = b->impair_next;
  if (!parse_impair(text, &m, now_ns())) return -1;
  b->impair_next = m;
  b->impair_pending = true;
  return 0;
#else
  (void)handle; (void)text;
  last_error = "not an impairment build";
  return -1;
#endif
}

// Multihost TX & Turbine relay diagnostics (32 words):
// [0] per_peer_tx on, [1] active tx peers, [2] peer_queue_drops, [3] pace_waits, [4] pace_wait_ns,
// [5] relay mode (0 off, 1 leader, 2 follower), [6] relay leader_sent, [7] relay leader_saved,
// [8] relay leader_saved_bytes, [9] relay leader_repairs, [10] relay follower_rx,
// [11] relay follower_fwd, [12] relay follower_in_drops, [13] relay bad_src, [14] relay hb_rx,
// [16..31] per-peer (up to 4 peers x 4 words): addr, sent_pkts, sent_bytes, drops.
void tc_bridge_multihost_diag(void* handle, uint64_t* out) {
  Bridge* b = static_cast<Bridge*>(handle);
  if (!b || !out) return;
  for (unsigned i = 0; i < 32; ++i) out[i] = 0;
  const unsigned np = b->peer_tx_count.load(std::memory_order_acquire);
  out[0] = b->per_peer_tx ? 1 : 0;
  out[1] = np;
  out[2] = b->peer_queue_drops.load(std::memory_order_relaxed);
  out[3] = b->pace_waits.load(std::memory_order_relaxed);
  out[4] = b->pace_wait_ns.load(std::memory_order_relaxed);
  out[5] = uint64_t(b->relay.mode);
  out[6] = b->relay.leader_sent.load(std::memory_order_relaxed);
  out[7] = b->relay.leader_saved.load(std::memory_order_relaxed);
  out[8] = b->relay.leader_saved_bytes.load(std::memory_order_relaxed);
  out[9] = b->relay.leader_repairs.load(std::memory_order_relaxed);
  out[10] = b->relay.follower_rx.load(std::memory_order_relaxed);
  out[11] = b->relay.follower_fwd.load(std::memory_order_relaxed);
  out[12] = b->relay.follower_in_drops.load(std::memory_order_relaxed);
  out[13] = b->relay.bad_src.load(std::memory_order_relaxed);
  out[14] = b->relay.hb_rx.load(std::memory_order_relaxed);
  out[15] = b->relay.leader_demotions.load(std::memory_order_relaxed);
  for (unsigned i = 0; i < np && i < 4; ++i) {
    const auto* p = b->peer_tx[i].get();
    if (!p) continue;
    out[16 + 4 * i + 0] = p->addr;
    out[16 + 4 * i + 1] = p->sent_pkts.load(std::memory_order_relaxed);
    out[16 + 4 * i + 2] = p->sent_bytes.load(std::memory_order_relaxed);
    out[16 + 4 * i + 3] = p->drops.load(std::memory_order_relaxed);
  }
}
