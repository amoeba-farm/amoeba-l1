// Part of udp_bridge.cc, included only from there, in order (inside its anonymous namespace).
// Holds: the opt-in transport-layer body relay (Turbine): its MAC, the leader heartbeat, the follower's
// receive and forward thread and the leader's dispatch.

// ---------- Transport-layer Turbine body relay (opt-in, zero card/protocol change) ----------

// Shared across leader parent (HB listener) and bulk_child (body TX) in the same process.
std::atomic<uint64_t> g_relay_hb_ns[16] = {};
std::atomic<uint64_t> g_relay_hb_seen[16] = {};
std::atomic<uint64_t> g_relay_demoted_until[16] = {};

// Standard SipHash-2-4 over immutable payload bytes[42..len] (identical across all 3 followers).
inline uint64_t sip_rotl(uint64_t x, int b) { return (x << b) | (x >> (64 - b)); }
inline void sip_round(uint64_t& v0, uint64_t& v1, uint64_t& v2, uint64_t& v3) {
  v0 += v1; v1 = sip_rotl(v1, 13); v1 ^= v0; v0 = sip_rotl(v0, 32);
  v2 += v3; v3 = sip_rotl(v3, 16); v3 ^= v2;
  v0 += v3; v3 = sip_rotl(v3, 21); v3 ^= v0;
  v2 += v1; v1 = sip_rotl(v1, 17); v1 ^= v2; v2 = sip_rotl(v2, 32);
}
uint64_t relay_siphash24_split(uint64_t k0, uint64_t k1,
                               const uint8_t* p1, uint32_t n1,
                               const uint8_t* p2, uint32_t n2) {
  uint64_t v0 = 0x736f6d6570736575ull ^ k0;
  uint64_t v1 = 0x646f72616e646f6dull ^ k1;
  uint64_t v2 = 0x6c7967656e657261ull ^ k0;
  uint64_t v3 = 0x7465646279746573ull ^ k1;
  const uint32_t total = n1 + n2;
  auto byte_at = [&](uint32_t idx) -> uint8_t { return idx < n1 ? p1[idx] : p2[idx - n1]; };
  uint32_t i = 0;
  for (; i + 8 <= total; i += 8) {
    uint64_t m = 0;
    if (i + 8 <= n1) {
      memcpy(&m, p1 + i, 8);
    } else if (i >= n1) {
      memcpy(&m, p2 + (i - n1), 8);
    } else {
      for (uint32_t k = 0; k < 8; ++k) m |= uint64_t(byte_at(i + k)) << (8 * k);
    }
    v3 ^= m;
    sip_round(v0, v1, v2, v3); sip_round(v0, v1, v2, v3);
    v0 ^= m;
  }
  uint64_t b = uint64_t(total & 0xffu) << 56;
  for (uint32_t k = 0; i + k < total; ++k) b |= uint64_t(byte_at(i + k)) << (8 * k);
  v3 ^= b;
  sip_round(v0, v1, v2, v3); sip_round(v0, v1, v2, v3);
  v0 ^= b;
  v2 ^= 0xff;
  for (int r = 0; r < 4; ++r) sip_round(v0, v1, v2, v3);
  return v0 ^ v1 ^ v2 ^ v3;
}

uint64_t relay_payload_mac(const Bridge::RelayState& rl,
                           const uint8_t* body1, uint32_t len1,
                           const uint8_t* body2, uint32_t len2) {
  if (!rl.has_auth_key) return 0;
  // Authenticate bytes[42..total] (invariant across hop-1 -> hop-2 dst patching).
  if (len1 >= 42) return relay_siphash24_split(rl.auth_k0, rl.auth_k1, body1 + 42, len1 - 42, body2, len2);
  const uint32_t skip2 = 42 - len1;
  return relay_siphash24_split(rl.auth_k0, rl.auth_k1, body2 + skip2, len2 - skip2, nullptr, 0);
}

inline void relay_put16(uint8_t* p, uint32_t v) { p[0] = uint8_t(v >> 8); p[1] = uint8_t(v); }
inline void relay_put32(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v >> 24); p[1] = uint8_t(v >> 16); p[2] = uint8_t(v >> 8); p[3] = uint8_t(v);
}
inline uint32_t relay_get32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
inline uint32_t relay_le32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint16_t relay_ip_checksum(const uint8_t* p) {
  uint32_t s = 0;
  for (int i = 0; i < 20; i += 2) s += (uint32_t(p[i]) << 8) | uint32_t(p[i + 1]);
  while (s >> 16) s = (s & 0xffffu) + (s >> 16);
  return uint16_t(~s);
}
// Matches net::encode / transport::encode_header exactly: updates dst at b[2..5], b[30..33] and IPv4 checksum.
inline void relay_patch_dst(uint8_t* frame, uint32_t card_dst_id) {
  relay_put32(frame + 2, card_dst_id);
  relay_put32(frame + 30, card_dst_id);
  frame[24] = 0; frame[25] = 0;
  relay_put16(frame + 24, relay_ip_checksum(frame + 14));
}

bool is_card_body_frame(const uint8_t* hdr, uint32_t len, bool& is_packed) {
  if (len < 98 || hdr[0] != 2 || hdr[6] != 2) return false;
  static constexpr uint8_t TAG_BATCH[16] = "TC/batch/v1";
  static constexpr uint8_t TAG_BPACK[16] = "TC/bpack/v1";
  static constexpr uint8_t TAG_BINT[16] = "TC/binterior/v1";
  if (memcmp(hdr + 42, TAG_BATCH, 16) == 0) { is_packed = false; return true; }
  if (memcmp(hdr + 42, TAG_BPACK, 16) == 0 || memcmp(hdr + 42, TAG_BINT, 16) == 0) {
    is_packed = true; return true;
  }
  return false;
}

uint64_t relay_frag_hash(const uint8_t* body_id, uint32_t frag_idx, uint8_t dst_peer) {
  uint64_t h = 14695981039346656037ull;
  for (int i = 0; i < 32; ++i) { h ^= body_id[i]; h *= 1099511628211ull; }
  h ^= uint64_t(frag_idx) | (uint64_t(dst_peer) << 32);
  h *= 1099511628211ull;
  h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
  return h ? h : 1ull;
}

void* relay_leader_hb_worker(void* arg) {
  Bridge* b = static_cast<Bridge*>(arg);
  pthread_setname_np(pthread_self(), "bridge-relayhb");
  auto& rl = b->relay;
  uint8_t buf[64];
  while (!rl.stop.load(std::memory_order_relaxed)) {
    sockaddr_in from{};
    socklen_t flen = sizeof from;
    const ssize_t n = recvfrom(rl.fd, buf, sizeof buf, MSG_DONTWAIT, reinterpret_cast<sockaddr*>(&from), &flen);
    if (n >= 16 && memcmp(buf, "TCHB", 4) == 0) {
      const uint8_t pid = buf[4];
      bool ok = false;
      for (unsigned i = 0; i < rl.peer_count; ++i)
        if (rl.peers[i].id == pid && rl.peers[i].addr == from.sin_addr.s_addr) { ok = true; break; }
      if (ok && pid < 16) {
        g_relay_hb_ns[pid].store(now_ns(), std::memory_order_relaxed);
        g_relay_hb_seen[pid].store(1, std::memory_order_relaxed);
        rl.hb_rx.fetch_add(1, std::memory_order_relaxed);
      } else {
        rl.bad_src.fetch_add(1, std::memory_order_relaxed);
      }
      continue;
    }
    timespec ts{0, 2000000};  // 2 ms idle poll for heartbeats
    nanosleep(&ts, nullptr);
  }
  return nullptr;
}

bool relay_follower_push_local(Bridge* b, const uint8_t* frame, uint32_t flen, const sockaddr_in& spoof_leader) {
  auto& rl = b->relay;
  const uint64_t head = rl.in_head.load(std::memory_order_relaxed);
  const uint64_t tail = rl.in_tail.load(std::memory_order_acquire);
  if (head - tail >= Bridge::RelayState::IN_CAP) {
    rl.follower_in_drops.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  auto& slot = rl.in_ring[head & (Bridge::RelayState::IN_CAP - 1)];
  slot.len = uint16_t(flen);
  slot.from = spoof_leader;
  memcpy(slot.bytes, frame, flen);
  // Ensure card dst matches this follower's validator id (self_id + 1).
  if (flen >= 42 && relay_get32(slot.bytes + 30) != uint32_t(rl.self_id) + 1u)
    relay_patch_dst(slot.bytes, uint32_t(rl.self_id) + 1u);
  rl.in_head.store(head + 1, std::memory_order_release);
  idle::note(now_ns());  // host idle: the bridge thread that drains this ring wakes now (idle.inc)
  return true;
}

// Direct zero-hop GSO/sendmmsg flush for unpaced follower relay forwarding (avoids cross-thread handoff).
void relay_flush_fwd(Bridge* b, Out* o, unsigned n) {
  unsigned i = 0;
  while (i < n) {
    if (b->segment_tx.load(std::memory_order_relaxed)) {
      const unsigned sent = send_segments_ex(b, nullptr, o + i, n - i);
      if (sent) { i += sent; continue; }
    }
    unsigned j = i + 1;
    while (j < n && j - i < BATCH && o[j].fd == o[i].fd) {
      if (b->segment_tx.load(std::memory_order_relaxed) && j + 1 < n && same_destination(o[j], o[j + 1])) break;
      ++j;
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
        if (b->relay.stop.load(std::memory_order_relaxed)) return;
        continue;
      }
      b->add(C_SEND_ERRORS, 1);
      if (ftrace::on) trace_sent(o + i, 1, ftrace::SEND_ERROR);
      sent = 1;
    } else {
      uint64_t bytes = 0;
      for (int k = 0; k < sent; ++k) bytes += o[i + k].len;
      count_sent(b, 1, unsigned(sent), bytes);
      if (ftrace::on) trace_sent(o + i, unsigned(sent));
    }
    i += unsigned(sent);
  }
}

void* relay_follower_rx_worker(void* arg) {
  Bridge* b = static_cast<Bridge*>(arg);
  pthread_setname_np(pthread_self(), "bridge-relay");
  auto& rl = b->relay;
  constexpr unsigned RBATCH = 16;
  constexpr size_t RBUF = 65536;
  constexpr unsigned FWDCAP = STRIPE_RUN;
  struct FwdSlot {
    uint16_t len;
    uint8_t bytes[TC_WIRE_FRAME_MAX + 24];
  };
  auto bufs = std::make_unique<uint8_t[]>(RBATCH * RBUF);
  auto ctrl = std::make_unique<uint8_t[]>(RBATCH * CMSG_SPACE(sizeof(int)));
  auto fwd_slots = std::make_unique<FwdSlot[]>(8 * FWDCAP);
  unsigned fwd_cnt[8] = {};
  mmsghdr msgs[RBATCH];
  iovec iovs[RBATCH];
  sockaddr_in senders[RBATCH];
  uint8_t fwd_buf[TC_WIRE_FRAME_MAX];
  uint64_t last_hb = 0;
  unsigned idle = 0;
  // Host idle (idle.inc): once the process is quiet, the 20 us naps become a wait on the relay socket (the
  // heartbeat, every 100 ms, is sent after at most the longest wait, TC_HOST_IDLE_RELAY_MAX_US, default 20 ms).
  idle::Backoff idle_rest(idle::RELAY);
  auto relay_fd = [&rl](pollfd* out, uint64_t&) -> int { out[0] = {rl.fd, POLLIN, 0}; return 1; };
  auto stopping = [&rl] { return rl.stop.load(std::memory_order_relaxed); };

  auto flush_peer_fwd = [&](unsigned p) {
    const unsigned cnt = fwd_cnt[p];
    if (!cnt) return;
    const auto& rp = rl.peers[p];
    Out out[FWDCAP];
    for (unsigned k = 0; k < cnt; ++k) {
      const auto& s = fwd_slots[p * FWDCAP + k];
      out[k].fd = rl.fd;
      out[k].lane = 1;
      memset(&out[k].to, 0, sizeof out[k].to);
      out[k].to.sin_family = AF_INET;
      out[k].to.sin_addr.s_addr = rp.addr;
      out[k].to.sin_port = rp.relay_port;
      out[k].bytes = s.bytes;
      out[k].len = s.len;
      out[k].shared = nullptr;
      out[k].header_len = 0;
    }
    relay_flush_fwd(b, out, cnt);
    rl.follower_fwd.fetch_add(cnt, std::memory_order_relaxed);
    fwd_cnt[p] = 0;
  };

  while (!rl.stop.load(std::memory_order_relaxed)) {
    const uint64_t now = now_ns();
    if (rl.leader_hb_port && rl.leader_addr && now - last_hb >= 100000000ull) {
      uint8_t hb[16] = {'T', 'C', 'H', 'B', rl.self_id, 0, 0, 0};
      const uint64_t rxn = rl.follower_rx.load(std::memory_order_relaxed);
      memcpy(hb + 8, &rxn, 8);
      sockaddr_in to{};
      to.sin_family = AF_INET;
      to.sin_addr.s_addr = rl.leader_addr;
      to.sin_port = rl.leader_hb_port;
      sendto(rl.fd, hb, sizeof hb, MSG_DONTWAIT, reinterpret_cast<const sockaddr*>(&to), sizeof to);
      last_hb = now;
    }
    for (unsigned i = 0; i < RBATCH; ++i) {
      memset(&msgs[i], 0, sizeof msgs[i]);
      iovs[i] = {bufs.get() + size_t(i) * RBUF, RBUF};
      msgs[i].msg_hdr.msg_iov = &iovs[i];
      msgs[i].msg_hdr.msg_iovlen = 1;
      msgs[i].msg_hdr.msg_name = &senders[i];
      msgs[i].msg_hdr.msg_namelen = sizeof(sockaddr_in);
      msgs[i].msg_hdr.msg_control = ctrl.get() + size_t(i) * CMSG_SPACE(sizeof(int));
      msgs[i].msg_hdr.msg_controllen = CMSG_SPACE(sizeof(int));
    }
    const int got = recvmmsg(rl.fd, msgs, RBATCH, MSG_DONTWAIT, nullptr);
    if (got <= 0) {
      if (++idle < 4000) {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
      } else if (idle_rest.rest(now, relay_fd, stopping) == idle::Phase::hot) {
        timespec ts{0, 20000};  // 20 us idle sleep
        nanosleep(&ts, nullptr);
      }
      continue;
    }
    idle = 0;
    idle_rest.worked(now);  // the bridge thread drains the local ring, the per-peer senders the forwards
    for (int i = 0; i < got; ++i) {
      const uint32_t from_ip = senders[i].sin_addr.s_addr;
      const bool from_leader = (from_ip == rl.leader_addr);
      bool allowed = from_leader;
      for (unsigned p = 0; !allowed && p < rl.peer_count; ++p)
        if (rl.peers[p].addr == from_ip) allowed = true;
      if (!allowed) { rl.bad_src.fetch_add(1, std::memory_order_relaxed); continue; }
      int seg = 0;
      for (auto* c = CMSG_FIRSTHDR(&msgs[i].msg_hdr); c; c = CMSG_NXTHDR(&msgs[i].msg_hdr, c))
        if (c->cmsg_level == IPPROTO_UDP && c->cmsg_type == UDP_GRO && c->cmsg_len >= CMSG_LEN(sizeof seg))
          memcpy(&seg, CMSG_DATA(c), sizeof seg);
      const uint32_t total_len = msgs[i].msg_len;
      const uint32_t stride = seg > 0 ? uint32_t(seg) : total_len;
      const uint8_t* base = bufs.get() + size_t(i) * RBUF;
      for (uint32_t off = 0; off < total_len; off += stride) {
        const uint32_t plen = std::min(stride, total_len - off);
        const uint8_t* pkt = base + off;
        if (plen <= 16 || memcmp(pkt, "TCR2", 4) != 0) continue;
        const uint8_t fwd_mask = pkt[4];
        const uint16_t orig_src_port = uint16_t(pkt[6]) | (uint16_t(pkt[7]) << 8);  // network byte order
        uint64_t pkt_mac = 0;
        memcpy(&pkt_mac, pkt + 8, 8);
        const uint32_t flen = plen - 16;
        if (flen < 98 || flen > TC_WIRE_FRAME_MAX) continue;
        const uint8_t* frame = pkt + 16;
        // Fragment trace: who sent this datagram (the leader, or the sibling that forwarded it).
        ftrace::Fields tf{};
        uint8_t sender = 15;
        if (ftrace::on) {
          tf = ftrace::parse(frame, flen);
          if (from_leader) sender = 0;
          for (unsigned q = 0; sender == 15 && q < rl.peer_count; ++q)
            if (rl.peers[q].addr == from_ip && rl.peers[q].relay_port == senders[i].sin_port) sender = rl.peers[q].id;
          for (unsigned q = 0; sender == 15 && q < rl.peer_count; ++q)
            if (rl.peers[q].addr == from_ip) sender = rl.peers[q].id;
        }
        if (rl.has_auth_key) {
          const uint64_t expect_mac = relay_payload_mac(rl, frame, flen, nullptr, 0);
          if (pkt_mac != expect_mac) {
            rl.bad_src.fetch_add(1, std::memory_order_relaxed);
            if (ftrace::on) ftrace::frame(tf, ftrace::RELAY_MAC_BAD, 0, sender, rl.self_id);
            continue;
          }
        }
        rl.follower_rx.fetch_add(1, std::memory_order_relaxed);
        if (ftrace::on) ftrace::frame(tf, ftrace::RELAY_RX, 0, sender, rl.self_id);

        // Hop 1 -> Hop 2 forwarding: only when received directly from the leader and forward_mask != 0.
        if (from_leader && fwd_mask) {
          memcpy(fwd_buf, frame, flen);
          for (unsigned p = 0; p < rl.peer_count; ++p) {
            const auto& rp = rl.peers[p];
            if (rp.id == rl.self_id || !(fwd_mask & (1u << rp.id))) continue;
            relay_patch_dst(fwd_buf, uint32_t(rp.id) + 1u);
            uint8_t hdr[16] = {'T', 'C', 'R', '2', 0, rp.id, pkt[6], pkt[7]};
            memcpy(hdr + 8, pkt + 8, 8);  // same payload MAC over bytes[42..flen]
            if (!is_remote_addr(b, rp.addr)) {
              // Co-located loopback fast path (e.g. 2x2 v2<->v3): zero-hop batched GSO/sendmmsg.
              auto& slot = fwd_slots[p * FWDCAP + fwd_cnt[p]++];
              slot.len = uint16_t(16 + flen);
              memcpy(slot.bytes, hdr, 16);
              memcpy(slot.bytes + 16, fwd_buf, flen);
              if (ftrace::on) ftrace::frame(tf, ftrace::RELAY_FWD, 0, rl.self_id, rp.id);
              if (fwd_cnt[p] == FWDCAP) flush_peer_fwd(p);
            } else {
              // Remote peers (4-separate-machines): dispatch to dedicated per-peer TX threads in parallel
              // so two remote WAN/LAN forwards never serialize or stall recvmmsg / local card delivery.
              sockaddr_in to{};
              to.sin_family = AF_INET;
              to.sin_addr.s_addr = rp.addr;
              to.sin_port = rp.relay_port;
              if (ftrace::on) ftrace::frame(tf, ftrace::RELAY_FWD, 0, rl.self_id, rp.id);
              if (peer_tx_enqueue_raw(b, rl.fd, 1, to, uint32_t(rp.id) + 1u, hdr, 16, fwd_buf, flen))
                rl.follower_fwd.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }

        // Deliver locally to the follower's lane-1 card ring with the authenticated leader tuple.
        sockaddr_in leader_tuple{};
        leader_tuple.sin_family = AF_INET;
        leader_tuple.sin_addr.s_addr = rl.leader_addr;
        leader_tuple.sin_port = rl.leader_body_port ? rl.leader_body_port : orig_src_port;
        const bool queued = relay_follower_push_local(b, frame, flen, leader_tuple);
        if (ftrace::on) ftrace::frame(tf, queued ? ftrace::RELAY_LOCAL : ftrace::RELAY_LOCAL_DROP, 0, sender, rl.self_id);
      }
    }
    for (unsigned p = 0; p < rl.peer_count; ++p) flush_peer_fwd(p);
  }
  return nullptr;
}

bool is_relay_body_out(const Out& d) {
  if ((d.lane & 1) != 1 || d.len < 98) return false;
  uint8_t hdr[98];
  const uint32_t first = d.shared ? d.header_len : d.len;
  if (first >= 98) {
    memcpy(hdr, d.bytes, 98);
  } else {
    memcpy(hdr, d.bytes, first);
    memcpy(hdr + first, d.shared, 98 - first);
  }
  bool is_packed = false;
  return is_card_body_frame(hdr, d.len, is_packed);
}

// Returns true if the Turbine leader relay handled (wrapped+enqueued or skipped) `d`.
// Returns false if `d` is not a relayable body frame (caller sends normally).
template<class Enqueue>
bool relay_dispatch_leader(Bridge* b, const Out& d, Enqueue enqueue) {
  auto& rl = b->relay;
  if (rl.mode != Bridge::RelayMode::leader || (d.lane & 1) != 1 || d.len < 98 || rl.peer_count == 0) return false;

  uint8_t hdr[98];
  const uint32_t first = d.shared ? d.header_len : d.len;
  if (first >= 98) {
    memcpy(hdr, d.bytes, 98);
  } else {
    memcpy(hdr, d.bytes, first);
    memcpy(hdr + first, d.shared, 98 - first);
  }
  bool is_packed = false;
  if (!is_card_body_frame(hdr, d.len, is_packed)) return false;

  // Match destination to configured relay follower (using card dst_id + addr so 2x2 co-located peers separate cleanly).
  const uint32_t card_dst_id = relay_get32(hdr + 30);
  int dst_idx = -1;
  for (unsigned i = 0; i < rl.peer_count; ++i)
    if (rl.peers[i].addr == d.to.sin_addr.s_addr && uint32_t(rl.peers[i].id) + 1u == card_dst_id) {
      dst_idx = int(i);
      break;
    }
  if (dst_idx < 0) return false;
  const auto& dst_peer = rl.peers[dst_idx];
  // Fragment trace: the relay's decision for this (fragment, destination).
  ftrace::Fields tf{};
  if (ftrace::on) {
    const uint32_t hl = d.shared ? d.header_len : d.len;
    tf = ftrace::parse2(d.bytes, hl, d.shared, d.shared ? d.len - hl : 0);
  }
  auto trace = [&](uint8_t event, uint8_t from, uint8_t to) { if (ftrace::on) ftrace::frame(tf, event, 0, from, to); };

  // Keep the authenticated relay envelope and its original source port. The dispatcher
  // retains the header with this batch until it has copied the packet into the peer queue.
  auto send_tcr2 = [&](const Bridge::RelayPeer& dst, uint8_t fwd_mask) {
    const uint32_t hlen = d.shared ? d.header_len : d.len;
    const uint32_t slen = d.shared ? d.len - hlen : 0;
    const uint64_t mac = relay_payload_mac(rl, d.bytes, hlen, d.shared, slen);
    uint8_t rhdr[16] = {'T', 'C', 'R', '2', fwd_mask, dst.id,
                        uint8_t(rl.leader_body_port & 0xff), uint8_t(rl.leader_body_port >> 8)};
    memcpy(rhdr + 8, &mac, 8);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_addr.s_addr = dst.addr;
    to.sin_port = dst.relay_port;
    return enqueue(to, uint32_t(dst.id) + 1u, rhdr);
  };

  // When detached_bulk is active, bulk_child sends initial waves; parent sends selective repairs
  // directly as 1-hop TCR2 (fwd_mask = 0) so they keep SipHash auth and leader_body_port stamping.
  if (!b->bulk_tx_only && rl.has_bulk_child.load(std::memory_order_relaxed)) {
    rl.leader_repairs.fetch_add(1, std::memory_order_relaxed);
    trace(ftrace::RELAY_DIRECT, 0, dst_peer.id);
    return send_tcr2(dst_peer, 0);
  }
  if (rl.peer_count < 2 || !rl.seen_frag) {
    trace(ftrace::RELAY_DIRECT, 0, dst_peer.id);
    return send_tcr2(dst_peer, 0);
  }

  // Build active relay set (non-excluded, non-demoted peers whose heartbeats are fresh).
  const uint64_t now = now_ns();
  if (now - rl.repair_win_ns >= 1000000000ull) {
    rl.repair_win_ns = now;
    memset(rl.owner_repairs, 0, sizeof rl.owner_repairs);
  }
  const bool grace = (now - rl.start_ns) < 2000000000ull;  // 2s startup grace before HB enforcement
  unsigned active[8];
  unsigned active_count = 0;
  uint8_t active_mask = 0;
  for (unsigned i = 0; i < rl.peer_count; ++i) {
    const auto& rp = rl.peers[i];
    if (rp.excluded || !is_remote_addr(b, rp.addr)) continue;  // never include loopback peers in remote LAN relay ring
    const uint64_t demoted_until = g_relay_demoted_until[rp.id].load(std::memory_order_relaxed);
    if (demoted_until && now < demoted_until) continue;
    const bool seen_hb = g_relay_hb_seen[rp.id].load(std::memory_order_relaxed) != 0;
    const uint64_t last_hb = g_relay_hb_ns[rp.id].load(std::memory_order_relaxed);
    const bool alive = seen_hb ? (now - last_hb <= rl.hb_timeout_ns) : grace;
    if (alive) {
      active[active_count++] = i;
      active_mask |= uint8_t(1u << rp.id);
    }
  }
  if (active_count < 2) {  // <2 active relay peers: 1-hop direct TCR2
    trace(ftrace::RELAY_DIRECT, 0, dst_peer.id);
    return send_tcr2(dst_peer, 0);
  }

  const uint32_t frag_idx = relay_le32(hdr + 94);
  const uint64_t seq = ++rl.dispatch_seq;
  const uint64_t tag56 = relay_frag_hash(hdr + 58, frag_idx, 0) & 0x00ffffffffffffffull;
  const uint64_t key56 = tag56 ? tag56 : 1ull;
  const uint32_t set = uint32_t(key56 & (Bridge::RelayState::SEEN_SETS - 1));
  uint64_t* way_tags = rl.seen_frag.get() + set * Bridge::RelayState::SEEN_WAYS;
  uint64_t* way_ns = rl.seen_ns.get() + set * Bridge::RelayState::SEEN_WAYS;
  uint32_t* way_meta = rl.seen_meta.get() + set * Bridge::RelayState::SEEN_WAYS;
  uint64_t* way_seq = rl.seen_seq.get() + set * Bridge::RelayState::SEEN_WAYS;
  const uint32_t bit = 1u << dst_peer.id;
  constexpr uint32_t COVERED = 0, CONSUMED = 8, REPAIRED = 16, PRIMARY = 1u << 24;
  const bool dst_active = (active_mask & bit) != 0;
  const uint32_t step = is_packed ? 2u : 1u;
  // The fragment's PRIMARY: one copy to its shard owner, which delivers it and forwards it to every other
  // active follower (fwd_mask). It carries the copy the card made for dst, whoever dst is.
  auto primary = [&](uint32_t w) -> bool {
    const auto& owner = rl.peers[active[(frag_idx / (step * rl.shard_run)) % active_count]];
    way_tags[w] = key56 | (uint64_t(owner.id) << 56);
    way_meta[w] = (way_meta[w] & ~0xffu) | uint32_t(active_mask) << COVERED | bit << CONSUMED | PRIMARY;
    way_seq[w] = seq;
    trace(ftrace::RELAY_PRIMARY, 0, owner.id);
    if (dst_peer.id != owner.id) trace(ftrace::RELAY_SKIP, owner.id, dst_peer.id);
    if (!send_tcr2(owner, uint8_t(active_mask & ~(1u << owner.id)))) return false;
    rl.leader_sent.fetch_add(1, std::memory_order_relaxed);
    return true;
  };
  for (uint32_t w = 0; w < Bridge::RelayState::SEEN_WAYS; ++w) {
    if ((way_tags[w] & 0x00ffffffffffffffull) != key56) continue;
    uint32_t& meta = way_meta[w];
    if (meta & (bit << CONSUMED)) {
      // A second copy of this fragment for dst: a full-body replay after a WANT, or a repair. 1-hop direct.
      // A repeat to the same follower inside repair_cooldown_ns is suppressed (resend storms on overloaded
      // links; counted in peer_queue_drops): its first copy went out at most that long ago.
      const uint64_t prev_ns = way_ns[w];
      if ((meta & (bit << REPAIRED)) && rl.repair_cooldown_ns && now > prev_ns && now - prev_ns < rl.repair_cooldown_ns) {
        b->peer_queue_drops.fetch_add(1, std::memory_order_relaxed);
        trace(ftrace::RELAY_SUPPRESS, 0, dst_peer.id);
        return true;
      }
      way_ns[w] = now;
      meta |= bit << REPAIRED;
      // A sibling repairing a shard another peer owns counts against that owner (withholding peers).
      const uint8_t orig_owner = uint8_t(way_tags[w] >> 56);
      if (orig_owner > 0 && orig_owner < 16 && orig_owner != dst_peer.id && active_count > 2) {
        if (++rl.owner_repairs[orig_owner] >= rl.withhold_limit) {
          g_relay_demoted_until[orig_owner].store(now + 5000000000ull, std::memory_order_relaxed);
          rl.owner_repairs[orig_owner] = 0;
          rl.leader_demotions.fetch_add(1, std::memory_order_relaxed);
        }
      }
      rl.leader_repairs.fetch_add(1, std::memory_order_relaxed);
      trace(ftrace::RELAY_REPAIR, 0, dst_peer.id);
      return send_tcr2(dst_peer, 0);
    }
    meta |= bit << CONSUMED;
    if ((meta & PRIMARY) && (meta & (bit << COVERED)) && seq - way_seq[w] <= rl.wave_frames) {
      // The owner's PRIMARY of this wave carries dst's copy: skip the leader's own send.
      trace(ftrace::RELAY_SKIP, uint8_t(way_tags[w] >> 56), dst_peer.id);
      rl.leader_saved.fetch_add(1, std::memory_order_relaxed);
      rl.leader_saved_bytes.fetch_add(d.len, std::memory_order_relaxed);
      return true;
    }
    if (!(meta & PRIMARY) && dst_active) return primary(w);
    // No PRIMARY of this wave covers dst (its copy is late: its window opened after the wave, or it was
    // not active then): this copy goes to dst itself.
    rl.leader_late.fetch_add(1, std::memory_order_relaxed);
    trace(ftrace::RELAY_DIRECT, 0, dst_peer.id);
    return send_tcr2(dst_peer, 0);
  }

  // The fragment's first copy here (or its entry was evicted: then a replay starts over the same way).
  const uint32_t w = rl.seen_next[set] & (Bridge::RelayState::SEEN_WAYS - 1);
  rl.seen_next[set] = uint8_t(w + 1);
  way_tags[w] = key56;  // owner 0 (direct) until a PRIMARY names one
  way_ns[w] = now;
  way_meta[w] = bit << CONSUMED;
  way_seq[w] = seq;
  if (dst_active) return primary(w);
  // Excluded/dead/demoted follower: 1-hop direct (never relied on to forward).
  trace(ftrace::RELAY_DIRECT, 0, dst_peer.id);
  return send_tcr2(dst_peer, 0);
}
