// Part of udp_bridge.cc, included only from there, in order (inside its anonymous namespace).
// Holds: the call and allocation sizes, the counter words, the fragment trace (diagnostic), the TEST ONLY
// impairment parser, the inbound ring and the Bridge struct (one bridge's sockets, rings, threads and counters).

constexpr unsigned BATCH = 64;  // datagrams per recvmmsg/sendmmsg call: a call size, not a limit
constexpr uint64_t REC = TC_WIRE_RECORD_BYTES;
constexpr unsigned STRIPES_MAX = 64;  // sockets per striped ring: an allocation size
// Striped rings: datagrams read from one socket per call, and the sending card's run length per
// socket (TC_TERM_BODY_STRIPE_RUN in the ordering tree). Each socket's share of the advertised
// capacity leaves room for one of each, so an uneven moment (the drain reached some sockets
// first, the sender topped up the others) stays inside every socket's own buffer.
constexpr unsigned STRIPE_BATCH = 16, STRIPE_RUN = 16;

enum Counter {  // the 32 words of tc_bridge_counters (header order first)
  C_SENT = 0, C_RECEIVED, C_SEND_ERRORS, C_OVERSIZE, C_COPIED_IN, C_BYTES_OUT, C_BYTES_IN, C_IN_FULL,
  C_RING_IN = 8,                     // 16 words: records into inbound ring r
  C_OUT_LANE = 24,                   // 2 words: datagrams sent on lane 0 / 1
  C_OUT_BYTES_LANE = 26,             // 2 words: bytes sent on lane 0 / 1
  C_RECV_ERRORS = 28,                // recvmmsg errors other than EAGAIN
  C_IMPAIR_DROPPED = 29,             // test impairment: datagrams dropped (loss + cut, both ways)
  C_IMPAIR_DUPLICATED = 30,          // test impairment: extra copies sent
  C_IMPAIR_HELD = 31,                // test impairment: datagrams sent late (delay/jitter/reorder)
  C_WORDS = 32
};

thread_local std::string last_error;

[[maybe_unused]] uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

// ---------- fragment trace (diagnostic; TC_TERM_FRAG_TRACE=1, off by default) ----------
// Follows body fragments (and the followers' WANTs) through this process's bridges: what the card put in
// its outbound ring, what the leader's Turbine relay did with it (sent to the shard owner, skipped because
// the owner forwards it, sent direct, suppressed), what the per-peer queues dropped, what reached sendmmsg,
// what a follower's relay received, forwarded and delivered, and what entered the card's inbound ring.
// One 16-byte record an event, the card's layout (kernels/protocol/frag_trace.cuh), host CLOCK_REALTIME; the index
// of a packed or interior datagram (two native fragments) has bit 15 set.
// The ring is a file mapped MAP_SHARED (TC_BRIDGE_FRAG_TRACE_FILE, which the driver sets to frag-host-<role>.bin;
// TC_TERM_FRAG_TRACE_HOST_RECORDS records, default 2^26 = 1 GiB of file, written sparsely; the newest records
// overwrite the oldest): what was recorded survives the process (a crash included).
// tests/testnet/cb/trace_decode.py reads it.
// The bridge stays a byte pipe: the trace reads header bytes and decides nothing.
namespace ftrace {
enum : uint8_t {
  CARD_OUT_BULK = 1,   // taken from the card's outbound ring of a transmit-only (bulk child) bridge: bulk sends and replays
  CARD_OUT_MAIN = 2,   // taken from the card's main outbound ring: repairs (and a follower's WANTs: WANT_OUT)
  RELAY_PRIMARY = 3,   // leader relay: sent once to the shard owner (to), which forwards it to the others
  RELAY_SKIP = 4,      // leader relay: NOT sent to `to`; the shard owner (from) is relied on to forward it
  RELAY_DIRECT = 5,    // leader relay: sent 1-hop to `to` (repair via the parent, owner absent, < 2 active relays)
  RELAY_SUPPRESS = 6,  // leader relay: a repeated repair inside the cooldown: DROPPED
  PEERQ_DROP = 7,      // the per-peer transmit queue was full (congested): DROPPED
  WIRE_SENT = 8,       // handed to sendmmsg/sendmsg successfully
  SEND_ERROR = 9,      // sendmmsg failed with a hard error: DROPPED
  RELAY_RX = 10,       // follower relay: a TCR2 datagram arrived (from: the leader or the forwarding sibling)
  RELAY_MAC_BAD = 11,  // follower relay: MAC refused: DROPPED
  RELAY_FWD = 12,      // follower relay: forwarded to sibling `to` (queued)
  RELAY_LOCAL = 14,    // follower relay: queued for this card's body ring
  RELAY_LOCAL_DROP = 15,  // follower relay: its local ring was full: DROPPED
  RX_SOCKET = 16,      // into the card's inbound ring from a socket
  RX_RELAY = 17,       // into the card's inbound ring from the relay's local ring
  WANT_OUT = 18,       // a WANT taken from the card's ring (index: 0xffff full body, else the request kind)
  WANT_IN = 19,        // a WANT entered the card's inbound ring
  RELAY_REPAIR = 20,   // leader relay: the fragment was sent before (a repair or replay): sent 1-hop to `to`
};
struct Rec { uint64_t ns; uint32_t body; uint16_t index; uint8_t peers; uint8_t event; };
static_assert(sizeof(Rec) == 16, "trace record");
struct FileHeader {  // 64 bytes, then the records
  char magic[8];     // "FGTRHST1"
  uint64_t records, realtime_at_open, monotonic_at_open, pid;
  std::atomic<uint64_t> head;
  uint64_t pad[2];
};
static_assert(sizeof(FileHeader) == 64, "trace header");
Rec* ring = nullptr;
uint64_t mask = 0;
FileHeader* header = nullptr;
size_t mapped_bytes = 0;
bool on = false;
std::once_flag opened;

uint64_t realtime() {
  timespec t;
  clock_gettime(CLOCK_REALTIME, &t);
  return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}
void open_once() {
  std::call_once(opened, [] {
    const char* want = getenv("TC_TERM_FRAG_TRACE");
    if (!want || strcmp(want, "1") != 0) return;
    // The driver names the file (cb_term_bridge_process_gpu.py: frag-host-<role>.bin in the run directory, roles
    // 0-3 only); without a name this process does not trace.
    const char* path = getenv("TC_BRIDGE_FRAG_TRACE_FILE");
    if (!path || !*path) return;
    uint64_t records = 1ull << 26;
    if (const char* n = getenv("TC_TERM_FRAG_TRACE_HOST_RECORDS")) records = strtoull(n, nullptr, 0);
    if (records < 1024) records = 1024;
    while (records & (records - 1)) records &= records - 1;  // a power of two (rounded down)
    const size_t bytes = sizeof(FileHeader) + records * sizeof(Rec);
    const int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { fprintf(stderr, "udp_bridge: fragment trace %s: %s\n", path, strerror(errno)); return; }
    if (ftruncate(fd, off_t(bytes)) != 0) {
      fprintf(stderr, "udp_bridge: fragment trace %s: %s\n", path, strerror(errno)); close(fd); return;
    }
    void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) { fprintf(stderr, "udp_bridge: fragment trace mmap: %s\n", strerror(errno)); return; }
    header = static_cast<FileHeader*>(m);
    memcpy(header->magic, "FGTRHST1", 8);
    header->records = records;
    header->realtime_at_open = realtime();
    header->monotonic_at_open = now_ns();
    header->pid = uint64_t(getpid());
    header->head.store(0, std::memory_order_relaxed);
    ring = reinterpret_cast<Rec*>(static_cast<uint8_t*>(m) + sizeof(FileHeader));
    mask = records - 1;
    mapped_bytes = bytes;
    on = true;
    fprintf(stderr, "udp_bridge: fragment trace on: %s (%llu records)\n", path, (unsigned long long)records);
  });
}
inline uint32_t le32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
inline uint32_t be32(const uint8_t* p) {
  return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | uint32_t(p[3]);
}
inline uint8_t validator(uint32_t card_id) { return card_id >= 1 && card_id <= 15 ? uint8_t(card_id - 1) : 15; }
// What a frame is: 1 a body fragment (TC/batch, TC/bpack, TC/binterior), 2 a WANT (TC/bwant, not the window
// credit), 0 anything else. Fields from the transport header (fragments.cuh): body key, index, card ids.
struct Fields { uint32_t body; uint16_t index; uint8_t src, dst, kind; };
inline Fields parse(const uint8_t* b, uint32_t len) {
  Fields f{0, 0, 15, 15, 0};
  if (len < 106 || b[0] != 2 || b[6] != 2) return f;
  static constexpr uint8_t BATCH[16] = "TC/batch/v1", PACK[16] = "TC/bpack/v1", INTERIOR[16] = "TC/binterior/v1",
                           WANT[16] = "TC/bwant/v1";
  const uint8_t* tag = b + 42;
  if (!memcmp(tag, BATCH, 16) || !memcmp(tag, PACK, 16) || !memcmp(tag, INTERIOR, 16)) {
    f.kind = 1;
    // A packed or interior datagram carries the pair index, index + 1 (bit 15 marks a pair).
    f.index = uint16_t((le32(b + 94) & 0x7fffu) | (memcmp(tag, BATCH, 16) ? 0x8000u : 0u));
  } else if (!memcmp(tag, WANT, 16)) {
    const uint32_t total = le32(b + 90);
    if (total == 1) f.index = 0xffff;
    else if (len >= 110) {
      const uint32_t kind = le32(b + 106);
      if (kind == 2) return f;  // the window credit
      f.index = uint16_t(kind);
    }
    f.kind = 2;
  } else {
    return f;
  }
  f.body = (le32(b + 58) & 0xfffffu) | ((le32(b + 62) - 1u) & 0xfffu) << 20;
  f.src = validator(be32(b + 26));
  f.dst = validator(be32(b + 30));
  return f;
}
// The first bytes of a datagram held in two pieces (a header and a shared payload).
inline Fields parse2(const uint8_t* p1, uint32_t n1, const uint8_t* p2, uint32_t n2) {
  if (n1 >= 112 || !p2) return parse(p1, n1);
  uint8_t head[112];
  const uint32_t a = std::min<uint32_t>(n1, 112), c = std::min<uint32_t>(n2, 112 - a);
  memcpy(head, p1, a);
  memcpy(head + a, p2, c);
  return parse(head, n1 + n2);
}
// A datagram as sent: a "TCR2" relay datagram carries the frame after its 16-byte header.
inline Fields parse_datagram(const uint8_t* p1, uint32_t n1, const uint8_t* p2, uint32_t n2) {
  if (n1 >= 16 && !memcmp(p1, "TCR2", 4)) return parse2(p1 + 16, n1 - 16, p2, n2);
  return parse2(p1, n1, p2, n2);
}
inline void put(uint32_t body, uint16_t index, uint8_t from, uint8_t to, uint8_t event) {
  const uint64_t at = header->head.fetch_add(1, std::memory_order_relaxed);
  ring[at & mask] = Rec{realtime(), body, index, uint8_t((from & 15) << 4 | (to & 15)), event};
}
// One record for a frame; `want_event` replaces `event` for a WANT (0: WANTs are not recorded here).
inline void frame(const Fields& f, uint8_t event, uint8_t want_event = 0, int from = -1, int to = -1) {
  if (!f.kind) return;
  if (f.kind == 2) {
    if (!want_event) return;
    event = want_event;
  }
  put(f.body, f.index, uint8_t(from < 0 ? f.src : from), uint8_t(to < 0 ? f.dst : to), event);
}
}  // namespace ftrace

bool cu_ok(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) return true;
  const char* s = nullptr;
  cuGetErrorString(r, &s);
  last_error = std::string(what) + ": " + (s ? s : "CUDA error");
  return false;
}

// Seeded generator for the test impairment (splitmix64).
struct Rng {
  uint64_t s = 1;
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

struct Impair {  // TEST ONLY; percentages 0..100, times in ms
  double loss = 0, dup = 0, reorder = 0, delay = 0, jitter = 0, reorder_ms = 2;
  uint64_t seed = 1;
  struct Cut { uint32_t addr; uint16_t port; uint64_t until; };  // addr 0: every peer; port 0: any
  std::vector<Cut> cuts;
  // Directed drop (for loss and repair tests): drop exactly one datagram of one
  // control kind, the first whose target position is >= pos (== pos for a proposal), to one
  // endpoint. kind: term-wire kind, or 0x53544154 STATUS, 0x70503233 peer copy, 1001 body want,
  // 1002 window credit. phase 0 = any.
  struct Drop { uint32_t kind, phase; uint64_t pos; uint32_t dst, src; bool armed; };  // src 0: any sender
  std::vector<Drop> drops;
  bool any() const {
    return loss > 0 || dup > 0 || reorder > 0 || delay > 0 || jitter > 0 || !cuts.empty() || !drops.empty();
  }
};

// Parse "loss=5 delay=10 jitter=2 dup=1 reorder=3 reorder_ms=2 seed=7 cut=ADDR[:PORT]/MS cut=all/MS
// clear" (whitespace, ';' or ',' between items). `base` is the current setting; the result replaces it.
[[maybe_unused]] bool parse_impair(const char* text, Impair* io, uint64_t now) {
  Impair m = *io;
  std::string s(text ? text : "");
  for (char& ch : s) if (ch == ';' || ch == ',' || ch == '\n' || ch == '\t') ch = ' ';
  size_t i = 0;
  while (i < s.size()) {
    while (i < s.size() && s[i] == ' ') ++i;
    size_t j = i;
    while (j < s.size() && s[j] != ' ') ++j;
    if (j == i) break;
    std::string item = s.substr(i, j - i);
    i = j;
    if (item == "clear") { m = Impair(); m.seed = io->seed; continue; }
    size_t eq = item.find('=');
    if (eq == std::string::npos) { last_error = "impair: bad item " + item; return false; }
    std::string key = item.substr(0, eq), val = item.substr(eq + 1);
    if (key == "drop") {  // drop=NAME/POS/TO[/FROM], e.g. drop=proposal/327688/3 (roles 0..4)
      std::string from;
      if (std::count(val.begin(), val.end(), '/') == 3) { from = val.substr(val.rfind('/') + 1); val.resize(val.rfind('/')); }
      size_t a = val.find('/'), z = val.rfind('/');
      if (a == std::string::npos || z == a) { last_error = "impair: drop=NAME/POS/TO[/FROM]"; return false; }
      const std::string name = val.substr(0, a);
      static const struct { const char* name; uint32_t kind, phase; } kinds[] = {
          {"proposal", 3, 3}, {"prepare", 1, 1}, {"commit", 1, 2}, {"pcert", 2, 1}, {"ccert", 2, 2},
          {"copy", 0x70503233u, 1}, {"status", 0x53544154u, 0}, {"want", 1001, 0}, {"credit", 1002, 0}};
      Impair::Drop d{0, 0, strtoull(val.substr(a + 1, z - a - 1).c_str(), nullptr, 10),
                     uint32_t(atoi(val.c_str() + z + 1)) + 1, from.empty() ? 0u : uint32_t(atoi(from.c_str())) + 1, true};
      for (const auto& k : kinds) if (name == k.name) { d.kind = k.kind; d.phase = k.phase; }
      if (!d.kind) { last_error = "impair: unknown drop kind " + name; return false; }
      m.drops.push_back(d);
      continue;
    }
    if (key == "cut") {
      size_t slash = val.find('/');
      if (slash == std::string::npos) { last_error = "impair: cut=ADDR[:PORT]/MS"; return false; }
      std::string who = val.substr(0, slash);
      double ms = atof(val.substr(slash + 1).c_str());
      Impair::Cut c{0, 0, now + uint64_t(ms * 1e6)};
      if (who != "all") {
        size_t colon = who.find(':');
        std::string a = who.substr(0, colon);
        in_addr ia;
        if (inet_pton(AF_INET, a.c_str(), &ia) != 1) { last_error = "impair: bad address " + a; return false; }
        c.addr = ia.s_addr;
        if (colon != std::string::npos) c.port = htons(uint16_t(atoi(who.c_str() + colon + 1)));
      }
      m.cuts.push_back(c);
      continue;
    }
    double v = atof(val.c_str());
    if (key == "loss") m.loss = v;
    else if (key == "dup") m.dup = v;
    else if (key == "reorder") m.reorder = v;
    else if (key == "reorder_ms") m.reorder_ms = v;
    else if (key == "delay") m.delay = v;
    else if (key == "jitter") m.jitter = v;
    else if (key == "seed") m.seed = uint64_t(strtoull(val.c_str(), nullptr, 0));
    else { last_error = "impair: unknown key " + key; return false; }
  }
  *io = m;
  return true;
}

struct GroReceive {
  static constexpr size_t Bytes = 65536;
  struct Slot {
    sockaddr_in from{};
    iovec data{};
    alignas(cmsghdr) unsigned char control[CMSG_SPACE(sizeof(int))];
  };
  const unsigned capacity;
  std::unique_ptr<uint8_t[]> bytes;
  std::unique_ptr<Slot[]> slots;
  std::unique_ptr<mmsghdr[]> messages;
  unsigned index = 0, count = 0, offset = 0, stride = 0;
  explicit GroReceive(unsigned n) : capacity(n), bytes(new uint8_t[n * Bytes]), slots(new Slot[n]),
                                    messages(new mmsghdr[n]{}) {
    for (unsigned i = 0; i < n; ++i) {
      slots[i].data = {bytes.get() + i * Bytes, Bytes};
      auto& h = messages[i].msg_hdr;
      h.msg_name = &slots[i].from;
      h.msg_namelen = sizeof(sockaddr_in);
      h.msg_iov = &slots[i].data;
      h.msg_iovlen = 1;
      h.msg_control = slots[i].control;
      h.msg_controllen = sizeof slots[i].control;
    }
  }
  bool pending() const { return index < count; }
};

struct InRing {
  int fd = -1;
  uint16_t lane = 0;
  uint64_t capacity = 0, mask = 0;
  CUdeviceptr d_records = 0, d_head = 0;  // VRAM
  uint8_t* staging = nullptr;              // pinned host mirror of the slots
  uint64_t* head_words = nullptr;          // pinned: one head word per slot (see push())
  volatile uint64_t* tail = nullptr;       // mapped pinned, stored by the GPU
  CUdeviceptr d_tail = 0;
  uint64_t head = 0;                       // records copied in (enqueued)
  bool full = false;
  unsigned prepared = 0;
  mmsghdr messages[BATCH];
  iovec payloads[BATCH];
  sockaddr_in senders[BATCH];
  std::unique_ptr<GroReceive> gro;
  // Stripes (section 10): fd is stripe 0; extra[] are the others, bound to the same port.
  unsigned stripes = 1;
  int extra[STRIPES_MAX] = {};
  std::unique_ptr<GroReceive> extra_gro[STRIPES_MAX];
  int epoll = -1;
  // filled: slots the receive thread wrote; head: slots copied to the card. Without the copier
  // thread they move together; with it, staged publishes filled to the copier.
  uint64_t filled = 0;
  std::atomic<uint64_t> staged{0};
  // Measured at create: per-socket granted buffer, the kernel's charge for one largest datagram,
  // and the datagrams all of this ring's sockets hold.
  uint64_t rcvbuf = 0, truesize = 0, capacity_datagrams = 0;
  uint64_t rmem_high = 0;  // highest receive-queue charge seen on one socket (sampled)
  // TC_BRIDGE_RX_REUSEPORT: the stripes share stripe 0's port (SO_REUSEPORT), many senders spread over them;
  // drained as they hold data (never in a sender's rotation).
  bool reuseport = false;
  // Section 11, ordered drain (TC_BRIDGE_RX_ORDERED=1): the sender writes runs of STRIPE_RUN
  // datagrams to the stripes in rotation; the drain follows the same rotation, so the ring gets
  // them in send order. next_stripe/run_left: where the next datagram is expected.
  unsigned next_stripe = 0, run_left = 0;
  uint64_t ordered_steps = 0, ordered_skips = 0, ordered_resyncs = 0;
  // Section 11, card consumption: the longest time records handed to the card stayed unread with
  // the card's tail not moving, when it began (CLOCK_MONOTONIC) and how many were unread.
  uint64_t seen_tail = 0, tail_at = 0, card_stall_max = 0, card_stall_at = 0, card_stall_unread = 0;
  // Section 12, mapped receive ring (TC_BRIDGE_RX_MAPPED): the slot ring the card pulls from, its
  // control block, and the receive thread's own bookkeeping. head: slots published.
  struct Mapped {
    uint8_t* data = nullptr;
    tc_rx_ctrl* ctrl = nullptr;
    CUdeviceptr d_data = 0, d_ctrl = 0, d_staging = 0;
    uint64_t slots = 0, mask = 0, head = 0, slot_bytes = 0;
    unsigned batch = 0;
    bool wc = false;
    std::unique_ptr<mmsghdr[]> messages;
    std::unique_ptr<iovec[]> payloads;
    std::unique_ptr<sockaddr_in[]> senders;
    std::unique_ptr<uint8_t[]> control;  // format 2: one UDP_GRO control buffer per message
    uint64_t prepared_at = ~0ull;         // head the descriptors were built for
    unsigned prepared = 0;
    uint64_t full_since = 0, full_max_ns = 0, full_stops = 0, empty = 0, groups = 0;
  } map;
  int stripe_fd(unsigned s) const { return s ? extra[s] : fd; }
  GroReceive* stripe_gro(unsigned s) { return s ? extra_gro[s].get() : gro.get(); }
};

struct Held {  // TEST ONLY: a datagram the impairment sends later
  int fd;
  sockaddr_in to;
  std::vector<uint8_t> bytes;
  uint16_t lane;
};

// One bounded, opaque record capture per diagnostic bridge. Rx and Tx roles
// are mutually exclusive, so the capture retains a single writer.
struct WireClockEntry {
  uint64_t realtime_ns, ring_index;
  uint32_t address;
  uint16_t port, length;
  uint8_t prefix[384];
};
static_assert(sizeof(WireClockEntry) == 408, "wire clock entry layout");
constexpr unsigned WIRE_CLOCK_CAP = 32768;

struct Bridge {
  tc_bridge_config cfg{};
  CUcontext ctx = nullptr;
  CUstream in_stream = nullptr, out_stream = nullptr;
  InRing in[TC_WIRE_IN_RINGS_MAX];
  unsigned rings = 0;
  bootstrap_tcp::Receiver<TC_WIRE_FRAME_MAX> bootstrap;
  unsigned bootstrap_ring = TC_WIRE_IN_RINGS_MAX;
  bool bootstrap_first = true;
  // Outbound
  uint64_t out_cap = 0, out_mask = 0;
  uint8_t* out_records = nullptr;          // mode 0: mapped pinned slots; mode 1: pinned mirror of VRAM slots
  volatile uint64_t* out_head = nullptr;   // mode 0: mapped pinned; mode 1: pinned copy target
  volatile uint64_t* out_tail = nullptr;   // mapped pinned, stored by the host
  CUdeviceptr d_out_records = 0, d_out_head = 0, d_out_tail = 0;
  bool out_vram = false;
  bool out_hybrid = false;
  bool bulk_tx_only = false;
  bool out_refs = false;
  uint64_t tail = 0, mirrored_head = 0;
  // Thread
  pthread_t thread{}, tx_thread{}, copy_thread{};
  bool split_io = false;
  bool copier = false;
  // Receive diagnostics (section 10): time between receive passes, time inside the copy enqueue,
  // and the most slots staged but not yet copied.
  std::atomic<uint64_t> pass_gap_max{0}, pass_gaps_over_ms{0}, push_max{0}, pushes_over_ms{0}, backlog_max{0};
  // Section 11: copy-enqueue durations (bucket b: under 2^b us), when the longest began and the
  // records it carried.
  std::atomic<uint64_t> push_hist[16] = {}, push_max_at{0}, push_max_records{0};
  bool rx_ordered = false;
  std::atomic<bool> rx_done{false};
  // Section 12: the mapped receive ring and its ingest kernel.
  unsigned rx_mapped = 0;  // 0 off, 1 slots (one datagram each), 2 coalesced groups (host tests)
  std::string ingest_cubin;
  CUmodule ingest_module = nullptr;
  CUfunction ingest_function = nullptr;
  CUstream ingest_stream = nullptr;
  CUdeviceptr ingest_desc = 0;
  unsigned ingest_blocks = 1, ingest_threads = 256, ingest_sleep_ns = 0;
  bool ingest_running = false;
  // Section 12.11: the outbound ring in mapped host memory whatever out_mode asked for, and a
  // transmit thread that calls no CUDA API (TC_BRIDGE_TX_MAPPED=1).
  bool tx_mapped = false;
  // Section 12.11: coalesced groups taken from one socket per visit of the striped mapped drain
  // (TC_BRIDGE_RX_STRIPE_GROUPS; 1 keeps the sender's rotation exactly).
  unsigned stripe_groups = 1;
  // Receive-side cost, every mode (section 12's comparison): receive syscalls (all, and those that
  // returned data), time in passes that moved data, the receive thread's CPU time, copy enqueue time.
  std::atomic<uint64_t> rx_syscalls{0}, rx_syscalls_data{0}, rx_busy_ns{0}, rx_cpu_ns{0}, push_ns{0},
      copier_cpu_ns{0};
  // Section 12.10, the outbound side as it is: written by the one thread that runs poll_out, read
  // after the run (tc_bridge_tx_diag). lag: from the first pass that saw unsent records to the
  // tail store that covers them; mirror: the device-to-host copy and its wait (out_mode 1/2);
  // send: sendmmsg/GSO calls of one batch; retries: EAGAIN/ENOBUFS waits inside send_all.
  struct TxDiag {
    uint64_t batches = 0, datagrams = 0, lag_max = 0, mirror_max = 0, send_max = 0, backlog_max = 0, full = 0,
             retries = 0, retry_ns = 0, gap_max = 0, mirror_ns = 0, send_ns = 0, waiting_since = 0, last_pass = 0,
             busy_ns = 0, cpu_ns = 0, cuda_calls = 0;
    uint64_t lag_hist[16] = {}, send_hist[16] = {}, mirror_hist[16] = {};
  } tx;
  char wire_clock_direction = 0;
  const char* wire_clock_path = nullptr;
  std::unique_ptr<WireClockEntry[]> wire_clock;
  uint64_t wire_clock_count = 0;
  std::atomic<bool> segment_tx{false};
  // TC_BRIDGE_TX_PACE_MBPS (tensor/release/docs/runtime.md section 3.1): validators on separate hosts.
  // Enhanced for zero head-of-line blocking:
  // - lane 0 (consensus control / replies) and small (<256 B) control/want frames are NEVER paced
  //   and always sent immediately on the dispatcher thread;
  // - pacing/relay auto-enables remote per-peer queues; TC_BRIDGE_TX_PER_PEER=1 or
  //   TC_BRIDGE_TX_PER_PEER_ALL=1 also queues loopback IP/port pairs, independently of pacing;
  // - TC_BRIDGE_TX_PEER_DROP=1 (default on with per-peer TX): if one slow/lossy peer fills its queue,
  //   excess bulk datagrams for that peer drop non-blockingly so healthy peers & control never stall;
  // - TC_BRIDGE_TX_PEER_PACE_MBPS=ip=mbps,...: optional per-destination rate override (0 = unpaced).
  double pace_bytes_per_ns = 0;
  double pace_burst = 0;
  bool pace_loopback = false;
  bool per_peer_tx = false, per_peer_all = false;
  bool peer_tx_drop = false;
  uint32_t peer_tx_queue_cap = 128;              // ~167 KB = <2 ms at 650 Mbps (prevents bufferbloat repair storms)
  uint64_t peer_tx_stall_ns = 25000000ull;       // 25 ms backpressure before isolating a wedged peer (when drop=1)
  struct PeerPaceOverride { uint32_t addr; uint32_t peer_key; double bytes_per_ns; };
  PeerPaceOverride peer_pace_overrides[16] = {};
  unsigned peer_pace_override_count = 0;
  struct Pace { uint32_t addr; double tokens; uint64_t at; double bytes_per_ns; };
  Pace pace[16] = {};
  unsigned paces = 0;
  std::atomic<uint64_t> pace_waits{0}, pace_wait_ns{0};

  static constexpr unsigned MAX_TX_PEERS = 16;
  // Shared per-host (per-IP) aggregate token bucket.
  // Prevents two co-located followers on a 2x2 box from bursting 2x the NIC limit while keeping
  // independent per-validator TX threads and queues.
  struct HostPace {
    uint32_t addr = 0;
    std::mutex mu;
    double bytes_per_ns = 0;
    double pace_burst = 131072.0;
    double tokens = 131072.0;
    uint64_t pace_at = 0;
  };
  std::mutex host_pace_lock;
  std::unique_ptr<HostPace> host_paces[MAX_TX_PEERS];
  std::atomic<unsigned> host_pace_count{0};
  struct PeerTxSlot {
    int fd;
    uint16_t lane;
    uint16_t len;
    sockaddr_in to;
    uint8_t bytes[TC_WIRE_FRAME_MAX + 24];
  };
  struct PeerTx {
    Bridge* owner = nullptr;
    HostPace* host_pace = nullptr;               // non-null when sharing per-host aggregate pacing bucket
    uint32_t addr = 0;
    uint16_t port = 0;                           // endpoint-keyed loopback queues (network byte order)
    uint32_t peer_key = 0;                       // validator dst_id (separates co-located followers on 2x2 hosts)
    double bytes_per_ns = 0;                     // used only for explicit per-validator overrides (ip#key=mbps)
    double pace_burst = 0;
    double tokens = 0;
    uint64_t pace_at = 0;
    uint32_t cap = 0, mask = 0;
    std::unique_ptr<PeerTxSlot[]> ring;
    std::mutex enqueue_mu;                       // MPSC-safe (tx_thread + relay_rx_thread)
    bool congested = false;                      // hysteresis: drop fast briefly while wedged
    uint64_t congested_until_ns = 0;
    alignas(64) std::atomic<uint64_t> head{0};
    alignas(64) std::atomic<uint64_t> tail{0};
    pthread_t thread{};
    bool started = false;
    std::atomic<uint64_t> sent_pkts{0}, sent_bytes{0}, drops{0}, max_depth{0}, pace_waits{0}, pace_wait_ns{0};
  };
  std::mutex peer_tx_lock;
  std::unique_ptr<PeerTx> peer_tx[MAX_TX_PEERS];
  std::atomic<unsigned> peer_tx_count{0};
  std::atomic<bool> peer_tx_stop{false};
  std::atomic<uint64_t> peer_queue_drops{0};

  // Transport-layer Turbine body relay (TC_BRIDGE_RELAY_MODE=leader|follower, off by default).
  // Cuts leader outbound body bandwidth by 3x without modifying card code or vote rules:
  // leader sends each 16-fragment shard once (wrapped with 16-byte "TCR2" header + SipHash-2-4 MAC
  // over immutable payload bytes[42..len]) to one healthy follower, which delivers locally and
  // forwards to the other healthy followers; repairs go direct and auto-demote withholding peers.
  enum class RelayMode : uint8_t { off = 0, leader = 1, follower = 2 };
  struct RelayPeer {
    uint8_t id = 0;            // validator index 1..3
    uint32_t addr = 0;         // network byte order IPv4
    uint16_t relay_port = 0;   // network byte order
    uint16_t body_port = 0;    // network byte order (optional)
    bool excluded = false;
  };
  struct RelayInSlot {
    uint16_t len;
    uint16_t pad;
    sockaddr_in from;
    uint8_t bytes[TC_WIRE_FRAME_MAX];
  };
  struct RelayState {
    RelayMode mode = RelayMode::off;
    uint8_t self_id = 0;
    uint16_t bind_port = 0;        // host byte order
    uint32_t leader_addr = 0;      // network byte order
    uint16_t leader_body_port = 0; // network byte order (expected card src_port[1])
    uint16_t leader_hb_port = 0;   // network byte order
    uint32_t shard_run = STRIPE_RUN;
    uint64_t hb_timeout_ns = 1500000000ull;  // 1500 ms
    uint32_t withhold_limit = 512;           // sibling repairs/sec on an owner's shards -> 5s demotion
    uint64_t repair_cooldown_ns = 15000000ull;  // 15 ms per-fragment cooldown for 2nd+ storm repairs (0 = off)
    uint64_t start_ns = 0;
    bool has_auth_key = false;
    uint64_t auth_k0 = 0, auth_k1 = 0;
    RelayPeer peers[8] = {};
    unsigned peer_count = 0;
    int fd = -1;
    pthread_t rx_thread{};
    bool rx_started = false;
    std::atomic<bool> stop{false};
    std::atomic<bool> has_bulk_child{false};
    bool drain_first = true;
    // The leader's record of every body fragment it has relayed: 4-way set-associative, one entry a
    // FRAGMENT (body id, index), whatever the destination (65536 sets * 4 ways = 262144 entries, about
    // 300 ranges of 840 fragments: more than the range ring keeps open). seen_frag: tag56 | (owner id << 56),
    // the owner attributing sibling repairs; seen_ns: when the entry last sent a repair; seen_meta: which
    // followers the entry's PRIMARY covered (bits 0-7), whose own copy already passed (8-15), which were
    // repaired (16-23), and whether a PRIMARY went out (24); seen_seq: dispatch_seq of that PRIMARY.
    // A follower's copy may be SKIPPED (left to the owner's forward) only when a PRIMARY covering it went
    // out in the same wave (within wave_frames relayed frames); any other copy is sent: a second copy of a
    // fragment is a replay or a repair (1-hop direct), a late one (lagging window, or the entry gone)
    // goes direct or, as the fragment's first copy here, as a fresh PRIMARY (relay_dispatch_leader).
    static constexpr uint32_t SEEN_SETS = 65536, SEEN_WAYS = 4;
    static constexpr uint32_t SEEN_CAP = SEEN_SETS * SEEN_WAYS;
    std::unique_ptr<uint64_t[]> seen_frag;
    std::unique_ptr<uint64_t[]> seen_ns;
    std::unique_ptr<uint32_t[]> seen_meta;
    std::unique_ptr<uint64_t[]> seen_seq;
    std::unique_ptr<uint8_t[]> seen_next;
    uint64_t dispatch_seq = 0;     // relayable body frames dispatched (the leader's bulk thread only)
    uint64_t wave_frames = 1024;   // TC_BRIDGE_RELAY_WAVE_FRAMES: a native wave is <= 32 frames a peer
    uint64_t repair_win_ns = 0;
    uint32_t owner_repairs[16] = {};
    // Lock-free SPSC ring from follower relay RX thread -> poll_in(ring 1).
    static constexpr uint32_t IN_CAP = 8192;
    std::unique_ptr<RelayInSlot[]> in_ring;
    alignas(64) std::atomic<uint64_t> in_head{0};
    alignas(64) std::atomic<uint64_t> in_tail{0};
    // Telemetry
    std::atomic<uint64_t> leader_sent{0}, leader_saved{0}, leader_saved_bytes{0}, leader_repairs{0}, leader_demotions{0};
    std::atomic<uint64_t> leader_late{0};  // copies sent direct: no PRIMARY of their wave covered them
    std::atomic<uint64_t> follower_rx{0}, follower_fwd{0}, follower_in_drops{0}, bad_src{0}, hb_rx{0};
  } relay;
  bool running = false;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> counters[C_WORDS];
  std::atomic<uint64_t> segment_calls{0}, segmented_packets{0};
  std::atomic<uint64_t> gro_messages{0}, gro_packets{0};
  // Test impairment
  std::mutex impair_lock;
  std::atomic<bool> impair_pending{false};  // impair_next holds the latest setting (API and control file)
  Impair impair_next, impair;
  Rng rng;
  std::multimap<uint64_t, Held> held;
  std::string control_path;
  timespec control_mtime{};
  off_t control_size = -1;
  uint64_t control_checked = 0;

  void add(int c, uint64_t v) { counters[c].fetch_add(v, std::memory_order_relaxed); }
};
