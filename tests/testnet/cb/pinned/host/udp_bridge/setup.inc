// Part of udp_bridge.cc, included only from there, in order (inside its anonymous namespace).
// Holds: what tc_bridge_create and tc_bridge_start set up: striped sockets, the receive capacity
// measurement, mapped and pinned allocations, the ingest kernel's start, pace overrides and the relay's
// configuration, start and stop.

bool pow2(uint64_t x) { return x && !(x & (x - 1)); }

// Stripes 1..S-1: one more socket each, on a port of its own; one readiness set for all.
bool open_stripes(InRing& x, uint32_t bind_addr, unsigned stripes) {
  x.stripes = stripes;
  uint16_t port = 0;
  if (x.reuseport) {
    sockaddr_in a{};
    socklen_t n = sizeof a;
    if (getsockname(x.fd, reinterpret_cast<sockaddr*>(&a), &n) != 0) { last_error = "getsockname"; return false; }
    port = ntohs(a.sin_port);
  }
  // TC_BRIDGE_STRIPE_PORTS=p1,...,p(S-1): the ports of stripes 1..S-1 (stripe 0 is the ring's own port). Validators on
  // separate hosts (driver/multihost.py) are reached at ports their host maps, so every stripe needs a fixed one;
  // unset, each stripe takes an ephemeral port as before.
  uint16_t fixed[STRIPES_MAX] = {};
  if (!x.reuseport) {
    if (const char* list = getenv("TC_BRIDGE_STRIPE_PORTS"); list && *list) {
      unsigned n = 1;
      for (const char* p = list; *p;) {
        char* end = nullptr;
        const unsigned long v = strtoul(p, &end, 10);
        if (end == p || !v || v > 65535 || (*end && *end != ',') || n >= STRIPES_MAX) {
          last_error = "TC_BRIDGE_STRIPE_PORTS: ports 1..65535, comma-separated";
          return false;
        }
        fixed[n++] = uint16_t(v);
        p = *end ? end + 1 : end;
      }
      if (n != stripes) { last_error = "TC_BRIDGE_STRIPE_PORTS: one port for each stripe after the first"; return false; }
    }
  }
  for (unsigned s = 1; s < stripes; ++s) {
    x.extra[s] = -1;
    if ((x.extra[s] = open_socket(bind_addr, fixed[s] ? fixed[s] : port, x.reuseport)) < 0) return false;
  }
  if ((x.epoll = epoll_create1(0)) < 0) { last_error = std::string("epoll_create1: ") + strerror(errno); return false; }
  for (unsigned s = 0; s < stripes; ++s) {
    epoll_event e{};
    e.events = EPOLLIN;
    e.data.u32 = s;
    if (epoll_ctl(x.epoll, EPOLL_CTL_ADD, x.stripe_fd(s), &e) != 0) {
      last_error = std::string("epoll_ctl: ") + strerror(errno);
      return false;
    }
  }
  return true;
}

// What the ring's sockets hold: the granted buffer, and the kernel's charge for one datagram of
// the largest frame, read back from stripe 0 after sending one to it over loopback (the datagram
// is read and discarded here, before the ring exists for the card). Every stripe is opened the
// same way, so each is granted the same.
void measure_capacity(InRing& x, uint32_t bind_addr) {
  int granted = 0;
  socklen_t n = sizeof granted;
  if (getsockopt(x.fd, SOL_SOCKET, SO_RCVBUF, &granted, &n) != 0) return;
  x.rcvbuf = uint64_t(granted);
  sockaddr_in to{};
  n = sizeof to;
  if (getsockname(x.fd, reinterpret_cast<sockaddr*>(&to), &n) != 0) return;
  if (!to.sin_addr.s_addr) to.sin_addr.s_addr = bind_addr ? bind_addr : htonl(INADDR_LOOPBACK);
  const int tx = socket(AF_INET, SOCK_DGRAM, 0);
  if (tx < 0) return;
  static uint8_t probe[TC_WIRE_FRAME_MAX];
  if (sendto(tx, probe, sizeof probe, 0, reinterpret_cast<sockaddr*>(&to), sizeof to) == ssize_t(sizeof probe)) {
    uint64_t charged = 0;
    socket_memory(x.fd, &charged, nullptr);
    static uint8_t sink[65536];
    while (recv(x.fd, sink, sizeof sink, MSG_DONTWAIT) > 0) {}
    x.truesize = charged;
    const uint64_t each = charged ? x.rcvbuf / charged : 0, slack = x.stripes > 1 ? STRIPE_BATCH + STRIPE_RUN : 0;
    x.capacity_datagrams = each > slack ? uint64_t(x.stripes) * (each - slack) : 0;
  }
  close(tx);
}

void* mapped(size_t bytes, CUdeviceptr* dev) {
  void* p = nullptr;
  if (!cu_ok(cuMemHostAlloc(&p, bytes, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE), "cuMemHostAlloc (mapped)")) return nullptr;
  memset(p, 0, bytes);
  if (!cu_ok(cuMemHostGetDevicePointer(dev, p, 0), "cuMemHostGetDevicePointer")) { cuMemFreeHost(p); return nullptr; }
  return p;
}

void* pinned(size_t bytes) {
  void* p = nullptr;
  if (!cu_ok(cuMemHostAlloc(&p, bytes, CU_MEMHOSTALLOC_PORTABLE), "cuMemHostAlloc")) return nullptr;
  memset(p, 0, bytes);
  return p;
}

uint64_t env_u64(const char* name, uint64_t fallback) {
  const char* v = getenv(name);
  return v && *v ? strtoull(v, nullptr, 0) : fallback;
}

// Section 12: ring r's slot ring (write-combined if asked), its control block, and the device
// ring's tail in VRAM (the card code that consumes the device ring stores it; the ingest kernel
// reads it there instead of over PCIe). Slot count: TC_BRIDGE_RX_MAPPED_SLOTS, default the device
// ring's capacity (format 2: a 32nd of it, at least 64). Allocations only.
bool alloc_mapped(Bridge* b, InRing& x, bool wc) {
  auto& m = x.map;
  m.slot_bytes = b->rx_mapped == 1 ? TC_RX_SLOT_BYTES : TC_RX_GROUP_SLOT_BYTES;
  // Groups: a 32nd of the device ring's records, 1,024..4,096 slots (64..256 MB): each slot holds
  // up to 48 body datagrams, or one control datagram. A ring smaller than 1,024 records (the
  // leader's transmit-only child bridges: 2) gets as many slots as it has records.
  const uint64_t groups = std::min<uint64_t>(4096, std::max<uint64_t>(std::min<uint64_t>(1024, x.capacity), x.capacity / 32));
  m.slots = env_u64("TC_BRIDGE_RX_MAPPED_SLOTS", b->rx_mapped == 1 ? x.capacity : groups);
  if (!pow2(m.slots)) { last_error = "TC_BRIDGE_RX_MAPPED_SLOTS must be a power of two"; return false; }
  m.mask = m.slots - 1;
  m.batch = unsigned(env_u64("TC_BRIDGE_RX_MAPPED_BATCH", b->rx_mapped == 1 ? 256 : 16));
  if (m.batch < 1 || m.batch > 1024) { last_error = "TC_BRIDGE_RX_MAPPED_BATCH: 1..1024"; return false; }
  m.wc = wc;
  void* p = nullptr;
  const unsigned flags = CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE | (wc ? CU_MEMHOSTALLOC_WRITECOMBINED : 0);
  if (!cu_ok(cuMemHostAlloc(&p, m.slots * m.slot_bytes, flags), "cuMemHostAlloc (mapped receive ring)")) return false;
  m.data = static_cast<uint8_t*>(p);
  memset(m.data, 0, m.slots * m.slot_bytes);
  if (!cu_ok(cuMemHostGetDevicePointer(&m.d_data, p, 0), "cuMemHostGetDevicePointer (receive ring)")) return false;
  if (!(m.ctrl = static_cast<tc_rx_ctrl*>(mapped(sizeof(tc_rx_ctrl), &m.d_ctrl)))) return false;
  m.messages = std::make_unique<mmsghdr[]>(m.batch);
  m.payloads = std::make_unique<iovec[]>(m.batch);
  m.senders = std::make_unique<sockaddr_in[]>(m.batch);
  if (b->rx_mapped == 2) {
    m.control = std::make_unique<uint8_t[]>(size_t(m.batch) * CMSG_SPACE(sizeof(int)));
    if (!cu_ok(cuMemAlloc(&m.d_staging, size_t(TC_RX_GROUP_BATCH) * TC_RX_GROUP_SLOT_BYTES), "group staging (VRAM)")) return false;
  }
  return cu_ok(cuMemAlloc(&x.d_tail, 64), "inbound tail (VRAM)") && cu_ok(cuMemsetD8(x.d_tail, 0, 64), "inbound tail clear");
}

// Section 12: load the ingest kernel and start it on its own stream (one block per ring by default,
// TC_BRIDGE_RX_INGEST_BLOCKS / _THREADS / _SLEEP_NS). Called once, from tc_bridge_start, before the
// receive thread exists; the receive thread never calls CUDA.
bool ingest_start(Bridge* b) {
  if (b->ingest_cubin == "none") return true;  // TEST ONLY: an external consumer (host tests, card ring test)
  tc_rx_ring_desc desc[TC_RX_RINGS_MAX] = {};
  for (unsigned r = 0; r < b->rings; ++r) {
    const InRing& x = b->in[r];
    desc[r] = {x.map.d_data, x.map.d_ctrl, x.d_records, x.d_head, x.d_tail, x.map.slots, x.capacity,
               x.map.d_staging, b->rx_mapped, uint32_t(x.map.slot_bytes), 0};
  }
  b->ingest_blocks = unsigned(env_u64("TC_BRIDGE_RX_INGEST_BLOCKS", b->rings));
  b->ingest_threads = unsigned(env_u64("TC_BRIDGE_RX_INGEST_THREADS", 256));
  b->ingest_sleep_ns = unsigned(env_u64("TC_BRIDGE_RX_INGEST_SLEEP_NS", 1000));
  if (b->ingest_blocks < 1 || b->ingest_blocks > b->rings || b->ingest_threads % 32 || b->ingest_threads < 64 ||
      b->ingest_threads > 1024) {
    last_error = "ingest kernel: 1..rings blocks of 64..1024 threads (whole warps)";
    return false;
  }
  if (!cu_ok(cuCtxPushCurrent(b->ctx), "cuCtxPushCurrent")) return false;
  int least = 0, greatest = 0;
  bool ok = cu_ok(cuModuleLoad(&b->ingest_module, b->ingest_cubin.c_str()), "cuModuleLoad (ingest kernel)") &&
            cu_ok(cuModuleGetFunction(&b->ingest_function, b->ingest_module, "tc_rx_ingest"), "tc_rx_ingest") &&
            cu_ok(cuCtxGetStreamPriorityRange(&least, &greatest), "stream priorities") &&
            cu_ok(cuStreamCreateWithPriority(&b->ingest_stream, CU_STREAM_NON_BLOCKING, greatest), "ingest stream") &&
            cu_ok(cuMemAlloc(&b->ingest_desc, sizeof desc), "ingest descriptors") &&
            cu_ok(cuMemcpyHtoD(b->ingest_desc, desc, sizeof desc), "ingest descriptors");
  unsigned rings = b->rings, sleep_ns = b->ingest_sleep_ns;
  void* params[] = {&b->ingest_desc, &rings, &sleep_ns};
  ok = ok && cu_ok(cuLaunchKernel(b->ingest_function, b->ingest_blocks, 1, 1, b->ingest_threads, 1, 1, 0,
                                  b->ingest_stream, params, nullptr), "launch tc_rx_ingest");
  b->ingest_running = ok;
  // Started means resident: every block announces itself (a launch the card cannot place would
  // otherwise only show as a ring that never moves).
  for (uint64_t t0 = now_ns(); ok;) {
    unsigned up = 0;
    for (unsigned r = 0; r < b->ingest_blocks; ++r)
      up += __atomic_load_n(const_cast<const uint64_t*>(&b->in[r].map.ctrl->running), __ATOMIC_ACQUIRE) == 1;
    if (up == b->ingest_blocks) break;
    if (cuStreamQuery(b->ingest_stream) != CUDA_ERROR_NOT_READY) { last_error = "ingest kernel ended at start"; ok = false; }
    else if (now_ns() - t0 > 10000000000ull) { last_error = "ingest kernel not resident after 10 s"; ok = false; }
  }
  CUcontext x;
  cuCtxPopCurrent(&x);
  if (!ok && b->ingest_running) ingest_stop(b);
  return ok;
}

void parse_peer_pace_overrides(Bridge* b, const char* spec) {
  if (!spec || !*spec) return;
  const char* p = spec;
  while (*p && b->peer_pace_override_count < 16) {
    while (*p == ',' || *p == ' ') ++p;
    if (!*p) break;
    const char* eq = strchr(p, '=');
    if (!eq) break;
    const char* comma = strchr(eq + 1, ',');
    std::string target(p, size_t(eq - p));
    std::string val(eq + 1, comma ? size_t(comma - (eq + 1)) : strlen(eq + 1));
    uint32_t peer_key = 0;
    if (const auto hash = target.find('#'); hash != std::string::npos) {
      peer_key = uint32_t(strtoul(target.c_str() + hash + 1, nullptr, 10));
      target.resize(hash);
    }
    in_addr ia{};
    if (inet_pton(AF_INET, target.c_str(), &ia) == 1) {
      const double mbps = strtod(val.c_str(), nullptr);
      if (mbps >= 0) {
        auto& o = b->peer_pace_overrides[b->peer_pace_override_count++];
        o.addr = ia.s_addr;
        o.peer_key = peer_key;
        o.bytes_per_ns = mbps > 0 ? mbps * 1e6 / 8.0 / 1e9 : 0.0;
      }
    }
    if (!comma) break;
    p = comma + 1;
  }
}

bool load_relay_auth_key(Bridge::RelayState& rl, const char* path) {
  if (!path || !*path) return true;
  FILE* f = fopen(path, "rb");
  if (!f) { last_error = std::string("TC_BRIDGE_RELAY_KEY_FILE: ") + strerror(errno); return false; }
  uint8_t buf[256] = {};
  const size_t n = fread(buf, 1, sizeof buf, f);
  fclose(f);
  if (n < 16) { last_error = "TC_BRIDGE_RELAY_KEY_FILE: key too short (<16 bytes)"; return false; }
  rl.auth_k0 = relay_siphash24_split(0x0123456789abcdefull, 0xfedcba9876543210ull, buf, uint32_t(n), nullptr, 0);
  rl.auth_k1 = relay_siphash24_split(0x52454c41594b4559ull, rl.auth_k0, buf, uint32_t(n), nullptr, 0);
  rl.has_auth_key = true;
  return true;
}

bool parse_relay_config(Bridge* b) {
  const char* mode = getenv("TC_BRIDGE_RELAY_MODE");
  if (!mode || !*mode || !strcmp(mode, "off") || !strcmp(mode, "0")) return true;
  auto& rl = b->relay;
  if (!strcmp(mode, "leader")) rl.mode = Bridge::RelayMode::leader;
  else if (!strcmp(mode, "follower")) rl.mode = Bridge::RelayMode::follower;
  else { last_error = "TC_BRIDGE_RELAY_MODE: off, leader or follower"; return false; }

  rl.self_id = uint8_t(env_u64("TC_BRIDGE_RELAY_SELF", rl.mode == Bridge::RelayMode::leader ? 0 : 1));
  rl.bind_port = uint16_t(env_u64("TC_BRIDGE_RELAY_PORT", 0));
  rl.shard_run = uint32_t(std::max<uint64_t>(1, env_u64("TC_BRIDGE_RELAY_SHARD_RUN", STRIPE_RUN)));
  rl.hb_timeout_ns = env_u64("TC_BRIDGE_RELAY_HB_TIMEOUT_MS", 1500) * 1000000ull;
  rl.withhold_limit = uint32_t(std::max<uint64_t>(1, env_u64("TC_BRIDGE_RELAY_WITHHOLD_REPAIRS", 512)));
  rl.repair_cooldown_ns = env_u64("TC_BRIDGE_REPAIR_COOLDOWN_MS", 15) * 1000000ull;
  rl.wave_frames = std::max<uint64_t>(1, env_u64("TC_BRIDGE_RELAY_WAVE_FRAMES", 1024));
  if (!load_relay_auth_key(rl, getenv("TC_BRIDGE_RELAY_KEY_FILE"))) return false;

  // Format: ip:body_src_port:hb_port (all host byte order in env)
  if (const char* ls = getenv("TC_BRIDGE_RELAY_LEADER"); ls && *ls) {
    char ipbuf[64] = {};
    unsigned bp = 0, hp = 0;
    if (sscanf(ls, "%63[^:]:%u:%u", ipbuf, &bp, &hp) >= 2) {
      in_addr ia{};
      if (inet_pton(AF_INET, ipbuf, &ia) == 1) {
        rl.leader_addr = ia.s_addr;
        rl.leader_body_port = htons(uint16_t(bp));
        rl.leader_hb_port = htons(uint16_t(hp));
      }
    }
  }
  // Format: id:ip:relay_port[:body_port],...
  if (const char* ps = getenv("TC_BRIDGE_RELAY_PEERS"); ps && *ps) {
    const char* p = ps;
    while (*p && rl.peer_count < 8) {
      while (*p == ',' || *p == ' ') ++p;
      if (!*p) break;
      const char* comma = strchr(p, ',');
      std::string item(p, comma ? size_t(comma - p) : strlen(p));
      unsigned id = 0, rport = 0, bport = 0;
      char ipbuf[64] = {};
      const int fields = sscanf(item.c_str(), "%u:%63[^:]:%u:%u", &id, ipbuf, &rport, &bport);
      in_addr ia{};
      if (fields >= 3 && id > 0 && id < 16 && rport > 0 && rport <= 65535 && inet_pton(AF_INET, ipbuf, &ia) == 1) {
        auto& rp = rl.peers[rl.peer_count++];
        rp.id = uint8_t(id);
        rp.addr = ia.s_addr;
        rp.relay_port = htons(uint16_t(rport));
        rp.body_port = htons(uint16_t(fields >= 4 ? bport : 0));
        rp.excluded = false;
      }
      if (!comma) break;
      p = comma + 1;
    }
  }
  if (const char* ex = getenv("TC_BRIDGE_RELAY_EXCLUDE"); ex && *ex) {
    const char* p = ex;
    while (*p) {
      while (*p == ',' || *p == ' ') ++p;
      if (!*p) break;
      const unsigned id = unsigned(strtoul(p, const_cast<char**>(&p), 10));
      for (unsigned i = 0; i < rl.peer_count; ++i)
        if (rl.peers[i].id == id) rl.peers[i].excluded = true;
    }
  }
  if (rl.mode == Bridge::RelayMode::leader) {
    rl.seen_frag = std::make_unique<uint64_t[]>(Bridge::RelayState::SEEN_CAP);
    rl.seen_ns = std::make_unique<uint64_t[]>(Bridge::RelayState::SEEN_CAP);
    rl.seen_meta = std::make_unique<uint32_t[]>(Bridge::RelayState::SEEN_CAP);
    rl.seen_seq = std::make_unique<uint64_t[]>(Bridge::RelayState::SEEN_CAP);
    rl.seen_next = std::make_unique<uint8_t[]>(Bridge::RelayState::SEEN_SETS);
    memset(rl.seen_frag.get(), 0, Bridge::RelayState::SEEN_CAP * sizeof(uint64_t));
    memset(rl.seen_ns.get(), 0, Bridge::RelayState::SEEN_CAP * sizeof(uint64_t));
    memset(rl.seen_meta.get(), 0, Bridge::RelayState::SEEN_CAP * sizeof(uint32_t));
    memset(rl.seen_seq.get(), 0, Bridge::RelayState::SEEN_CAP * sizeof(uint64_t));
    memset(rl.seen_next.get(), 0, Bridge::RelayState::SEEN_SETS);
  } else {
    rl.in_ring.reset(new Bridge::RelayInSlot[Bridge::RelayState::IN_CAP]);
  }
  return true;
}

bool start_relay_if_needed(Bridge* b, bool is_bulk_child) {
  auto& rl = b->relay;
  if (rl.mode == Bridge::RelayMode::off) return true;
  rl.start_ns = now_ns();
  rl.stop.store(false, std::memory_order_relaxed);
  if (rl.mode == Bridge::RelayMode::leader) {
    // Capture leader's bound body socket port if not explicitly given.
    if (!rl.leader_body_port && b->rings >= 2 && b->in[1].fd >= 0) {
      sockaddr_in a{}; socklen_t n = sizeof a;
      if (getsockname(b->in[1].fd, reinterpret_cast<sockaddr*>(&a), &n) == 0) rl.leader_body_port = a.sin_port;
    }
    if (is_bulk_child) return true;  // parent owns the HB socket; bulk_child reads g_relay_hb_ns
    for (unsigned i = 0; i < 16; ++i) {
      g_relay_hb_ns[i].store(0, std::memory_order_relaxed);
      g_relay_hb_seen[i].store(0, std::memory_order_relaxed);
      g_relay_demoted_until[i].store(0, std::memory_order_relaxed);
    }
    if (rl.bind_port > 0) {
      rl.fd = open_socket(b->cfg.bind_addr, rl.bind_port, false);
      if (rl.fd < 0) return false;
      if (pthread_create(&rl.rx_thread, nullptr, relay_leader_hb_worker, b) != 0) {
        close(rl.fd); rl.fd = -1;
        last_error = "pthread_create relay leader hb";
        return false;
      }
      rl.rx_started = true;
    }
    return true;
  }
  // Follower relay receiver + forwarder.
  if (rl.bind_port == 0) { last_error = "TC_BRIDGE_RELAY_PORT required for follower relay"; return false; }
  rl.fd = open_socket(b->cfg.bind_addr, rl.bind_port, false);
  if (rl.fd < 0) return false;
  int gro_on = 1;
  (void)setsockopt(rl.fd, IPPROTO_UDP, UDP_GRO, &gro_on, sizeof gro_on);  // best-effort GRO
  if (pthread_create(&rl.rx_thread, nullptr, relay_follower_rx_worker, b) != 0) {
    close(rl.fd); rl.fd = -1;
    last_error = "pthread_create relay follower rx";
    return false;
  }
  rl.rx_started = true;
  return true;
}

void stop_relay_if_needed(Bridge* b) {
  auto& rl = b->relay;
  rl.stop.store(true, std::memory_order_release);
  idle::wake_all();  // the relay's receive thread, if asleep, sees the stop now
  if (rl.rx_started) {
    pthread_join(rl.rx_thread, nullptr);
    rl.rx_started = false;
  }
}
