// External UDP load client for the isolated funded term fixture.
// c++ -std=c++17 -O2 -pthread cb_term_api_bench.cc -lcrypto -o cb-term-api-bench
#include <arpa/inet.h>
#include <linux/udp.h>
#include <openssl/sha.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr size_t FrameHeader = 106, ApiHeader = 32, BatchHeader = 28, RecordBytes = 80;
constexpr size_t PacketMax = FrameHeader + 1200, Burst = 16, ReceiveBurst = 32;
constexpr size_t GsoSegments = 8;
static_assert(GsoSegments <= Burst && GsoSegments * PacketMax <= 65507);
constexpr size_t TradeBytes = 234, MaxGroup = (1200 - BatchHeader) / TradeBytes;
constexpr size_t GenesisBytes = 32, CompactHeader = BatchHeader + GenesisBytes, CompactBytes = 114;
constexpr size_t MaxCompactGroup = (1200 - CompactHeader) / CompactBytes;
constexpr size_t GroupedResultBytes = 28, GroupedResultRows = 32, RepairWordBits = 32;
constexpr size_t PaletteRows = 1024, PaletteEntries = 16;
constexpr size_t GroupedReplyHeader = ApiHeader + 32;
static_assert(GroupedReplyHeader + GroupedResultRows * GroupedResultBytes <= 1200);
constexpr size_t RepairProbeBudget = 32, RepairWindow = 64, RepairTrials = 8;
constexpr uint32_t Trade = 3;
constexpr char FragmentTag[16] = "TC/fragment/v1";
constexpr char SubmitTag[16] = "TC/api-order/v1";
constexpr char BatchTag[16] = "TC/api-batch/v1";
constexpr char CompactTag[16] = "TC/api-pack/v1";
constexpr char AuthDomain[32] = "amoeba/tensor/auth/v1";
constexpr uint8_t CompactMarket = 7;
constexpr char ResponseTag[] = "TC/api-result/v1", GroupedResponseTag[] = "TC/api-result/v4";
constexpr char PaletteResponseTag[] = "TC/api-result/v5";
constexpr char BodyLeafDomain[32] = "amoeba/tensor/request-body/f1";
constexpr char BodyNodeDomain[32] = "amoeba/tensor/merkle-node/v2";
constexpr char RepairTag[] = "TC/api-repair/v1";
constexpr uint32_t Leader = 1, Client = 6;
constexpr uint64_t Second = 1000000000;
using Packet = std::array<uint8_t, PacketMax>;
using Hash = std::array<uint8_t, SHA256_DIGEST_LENGTH>;
using Result = std::array<uint8_t, RecordBytes>;

void put16(uint8_t* p, uint32_t n) { p[0] = n >> 8; p[1] = n; }
void put16le(uint8_t* p, uint32_t n) { p[0] = n; p[1] = n >> 8; }
void put32be(uint8_t* p, uint32_t n) { put16(p, n >> 16); put16(p + 2, n); }
void put32le(uint8_t* p, uint32_t n) { for (int i = 0; i < 4; ++i) p[i] = n >> (8 * i); }
uint32_t get16(const uint8_t* p) { return uint32_t(p[0]) << 8 | p[1]; }
uint32_t get32be(const uint8_t* p) { return get16(p) << 16 | get16(p + 2); }
uint32_t get32le(const uint8_t* p) {
  uint32_t n = 0;
  for (int i = 0; i < 4; ++i) n |= uint32_t(p[i]) << (8 * i);
  return n;
}
uint64_t get64le(const uint8_t* p) { return uint64_t(get32le(p + 4)) << 32 | get32le(p); }

uint16_t checksum(const uint8_t* ip) {
  uint32_t sum = 0;
  for (int i = 0; i < 20; i += 2) sum += get16(ip + i);
  while (sum >> 16) sum = (sum & 65535) + (sum >> 16);
  return uint16_t(~sum);
}

uint64_t now() {
  timespec t{};
  if (clock_gettime(CLOCK_MONOTONIC, &t)) throw std::runtime_error("clock_gettime failed");
  return uint64_t(t.tv_sec) * Second + t.tv_nsec;
}

void sleep_until(uint64_t when) {
  timespec t{time_t(when / Second), long(when % Second)};
  int err;
  do { err = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, nullptr); } while (err == EINTR);
  if (err) throw std::runtime_error("clock_nanosleep failed");
}

uint64_t pace_until(uint64_t due, uint64_t spin_ns) {
  auto stamp = now();
  if (stamp < due && due - stamp > spin_ns) {
    sleep_until(due - spin_ns);
    stamp = now();
  }
  while (stamp < due) stamp = now();
  return stamp;
}

static_assert(PaletteRows == GroupedResultRows * RepairWordBits);
static_assert(GroupedReplyHeader + PaletteEntries * GroupedResultBytes + PaletteRows / 2 <= 1200);

struct Request {
  Hash identity{};
  uint64_t sent{}, expected{}, received{};
  Result result{};
};

struct Submission {
  size_t range{}, first{}, count{};
  std::vector<uint8_t> datagram;
};

struct Corpus {
  std::vector<Request> requests;
  std::vector<Submission> submissions;
  // One sentinel makes all range bounds explicit, including the final range.
  std::vector<size_t> begins{0};
  std::vector<size_t> submission_begins{0};
  std::vector<Hash> body_reply_roots;
  std::vector<size_t> body_reply_ranges{0};
  std::vector<Hash> palette_roots;
  std::vector<size_t> palette_ranges{0};
};

struct OfferSchedule {
  uint64_t rate, burst_start, burst_count, burst_rate;

  uint64_t offset(size_t position) const {
    if (position <= burst_start) return position * Second / rate;
    const auto after_start = position - burst_start;
    const auto in_burst = std::min(after_start, burst_count);
    return burst_start * Second / rate + in_burst * Second / burst_rate
         + (after_start - in_burst) * Second / rate;
  }
};

OfferSchedule offer_schedule(const Corpus& corpus, uint64_t rate) {
  const char* start = std::getenv("TC_API_BENCH_BURST_START");
  const char* count = std::getenv("TC_API_BENCH_BURST_COUNT");
  const char* speed = std::getenv("TC_API_BENCH_BURST_RATE");
  if (!start && !count && !speed) return {rate, corpus.requests.size(), 0, rate};
  if (!start || !count || !speed) throw std::runtime_error("burst needs start, count and rate");
  const auto number = [](const char* text) {
    size_t parsed = 0;
    const auto value = std::stoull(text, &parsed);
    if (text[0] == '-' || text[parsed]) throw std::runtime_error("invalid burst number");
    return value;
  };
  const auto first = number(start), length = number(count), burst_rate = number(speed);
  const auto funded = corpus.requests.size() - corpus.begins[1];
  if (first > funded || length > funded - first || !length || !burst_rate)
    throw std::runtime_error("burst must fit the funded stream and use a positive rate");
  return {rate, corpus.begins[1] + first, length, burst_rate};
}

void wrap(Submission& submission, const Hash& single_identity) {
  auto& bytes = submission.datagram;
  auto* b = bytes.data();
  b[0] = b[6] = 2;
  put32be(b + 2, Leader); put32be(b + 8, Client); put16(b + 12, 0x800);
  b[14] = 0x45; put16(b + 16, bytes.size() - 14); b[22] = 64; b[23] = 17;
  put32be(b + 26, Client); put32be(b + 30, Leader); put16(b + 24, checksum(b + 14));
  put16(b + 34, 9100); put16(b + 36, 9100); put16(b + 38, bytes.size() - 34);
  std::memcpy(b + 42, FragmentTag, sizeof(FragmentTag));
  const auto payload = bytes.size() - FrameHeader;
  put32le(b + 90, payload); put32le(b + 98, payload);
  if (!std::memcmp(b + FrameHeader, SubmitTag, sizeof(SubmitTag)) ||
      !std::memcmp(b + FrameHeader, RepairTag, 16))
    std::memcpy(b + 58, single_identity.data(), single_identity.size());
  else
    SHA256(b + FrameHeader, payload, b + 58);
}

bool compact_trade(const uint8_t* request, std::array<uint8_t, CompactBytes>& packed) {
  size_t next = 0;
  for (size_t i = 0; i < TradeBytes; ++i) {
    const auto field = i + 4;
    if (field >= 174 || (132 <= field && field < 148) || (116 <= field && field < 128) ||
        (109 <= field && field < 111) || (84 <= field && field < 100) || (76 <= field && field < 80)) {
      packed[next++] = request[i];
      continue;
    }
    if (36 <= field && field < 68) continue;  // Carried once in the batch header.
    uint8_t expected = 0;
    if (field < 36) expected = AuthDomain[field - 4];
    if (field == 68) expected = Trade;
    if (field == 72 || field == 112) expected = CompactMarket;
    if (field == 100 || field == 172) expected = 64;
    if (request[i] != expected) return false;
  }
  return next == packed.size();
}

Hash body_leaf(const uint8_t* bytes, uint32_t size) {
  std::array<uint8_t,36 + 1200 - ApiHeader> payload;
  std::memcpy(payload.data(), BodyLeafDomain, sizeof BodyLeafDomain);
  put32le(payload.data() + 32, size);
  std::memcpy(payload.data() + 36, bytes, size);
  Hash digest;
  SHA256(payload.data(), size + 36, digest.data());
  return digest;
}

Hash body_group_root(std::array<Hash, GroupedResultRows>& leaves, size_t count) {
  std::array<uint8_t, 96> payload;
  std::memcpy(payload.data(), BodyNodeDomain, sizeof BodyNodeDomain);
  for (size_t stride = 1; stride < count; stride *= 2)
    for (size_t pos = 0; pos + stride < count; pos += 2 * stride) {
      std::memcpy(payload.data() + 32, leaves[pos].data(), 32);
      std::memcpy(payload.data() + 64, leaves[pos + stride].data(), 32);
      SHA256(payload.data(), payload.size(), leaves[pos].data());
    }
  return leaves[0];
}

// Each aligned wide subtree is the same Merkle reduction over up to 32
// consecutive signed 32-row subtree roots. Finish the ragged final group
// independently for every range. Retransmissions use the same immutable cache.
void prepare_palette_roots(Corpus& corpus) {
  constexpr size_t groups_per_palette = PaletteRows / GroupedResultRows;
  for (size_t range = 1; range < corpus.body_reply_ranges.size(); ++range) {
    const size_t end = corpus.body_reply_ranges[range];
    for (size_t first = corpus.body_reply_ranges[range - 1]; first < end; first += groups_per_palette) {
      std::array<Hash, groups_per_palette> roots;
      const size_t count = std::min(groups_per_palette, end - first);
      std::copy_n(corpus.body_reply_roots.begin() + first, count, roots.begin());
      corpus.palette_roots.push_back(body_group_root(roots, count));
    }
    corpus.palette_ranges.push_back(corpus.palette_roots.size());
  }
}

Corpus load(const char* path, size_t group, bool body_replies) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open client corpus");
  Corpus corpus;
  std::array<uint8_t, 16> header{};
  std::array<Hash,GroupedResultRows> members;
  size_t members_count = 0;
  const auto finish_group = [&] {
    if (members_count) {
      corpus.body_reply_roots.push_back(body_group_root(members, members_count));
      members_count = 0;
    }
  };
  std::array<uint8_t, 1200 - ApiHeader> signed_bytes{};
  bool previous_batch = false, previous_compact = false;
  uint32_t previous_range = 0, previous_offset = 0;
  for (;;) {
    if (!file.read(reinterpret_cast<char*>(header.data()), header.size())) {
      if (!file.eof() || file.gcount()) throw std::runtime_error("truncated client corpus index");
      break;
    }
    const auto range = get32le(header.data()), index = get32le(header.data() + 4);
    const auto offset = get32le(header.data() + 8), size = get32le(header.data() + 12);
    if (!size || size > 1200 - ApiHeader) throw std::runtime_error("request exceeds a UDP envelope");
    if (range == corpus.begins.size() && !index && corpus.requests.size() > corpus.begins.back()) {
      if (body_replies) {
        finish_group();
        corpus.body_reply_ranges.push_back(corpus.body_reply_roots.size());
      }
      corpus.begins.push_back(corpus.requests.size());
      corpus.submission_begins.push_back(corpus.submissions.size());
    }
    if (range + 1 != corpus.begins.size() || index != corpus.requests.size() - corpus.begins.back())
      throw std::runtime_error("unexpected client corpus ordinal");
    if (!file.read(reinterpret_cast<char*>(signed_bytes.data()), size))
      throw std::runtime_error("truncated client signed request");
    const bool batch = group > 1 && range && index <= UINT16_MAX && size == TradeBytes &&
        get32le(signed_bytes.data() + 64) == Trade;
    std::array<uint8_t, CompactBytes> packed;
    const bool compact = batch && group > MaxGroup && compact_trade(signed_bytes.data(), packed);
    const bool same_genesis = !compact || (previous_compact &&
        !std::memcmp(corpus.submissions.back().datagram.data() + FrameHeader + BatchHeader,
                     signed_bytes.data() + 32, GenesisBytes));
    const bool extend = batch && previous_batch && compact == previous_compact && same_genesis &&
        range == previous_range && offset == previous_offset + 4 + TradeBytes &&
        corpus.submissions.back().count < (compact ? group : std::min(group, MaxGroup));
    if (!extend) {
      if (!corpus.submissions.empty()) {
        auto& previous = corpus.submissions.back();
        wrap(previous, corpus.requests[previous.first].identity);
      }
      auto& submission = corpus.submissions.emplace_back();
      submission.range = range;
      submission.first = corpus.requests.size();
      submission.datagram.resize(FrameHeader + (compact ? CompactHeader : batch ? BatchHeader : ApiHeader));
      auto* payload = submission.datagram.data() + FrameHeader;
      if (batch) {
        std::memcpy(payload, compact ? CompactTag : BatchTag, sizeof(BatchTag));
        if (compact) std::memcpy(payload + BatchHeader, signed_bytes.data() + 32, GenesisBytes);
        put32le(payload + 16, range);
        put16le(payload + 20, index);
        put32le(payload + 24, offset);
      } else {
        std::memcpy(payload, SubmitTag, sizeof(SubmitTag));
        std::memcpy(payload + 16, header.data(), header.size());
      }
    }
    Request& request = corpus.requests.emplace_back();
    auto& submission = corpus.submissions.back();
    auto& bytes = submission.datagram;
    if (compact) bytes.insert(bytes.end(), packed.begin(), packed.end());
    else bytes.insert(bytes.end(), signed_bytes.data(), signed_bytes.data() + size);
    SHA256(signed_bytes.data(), size, request.identity.data());
    if (body_replies) {
      members[members_count++] = body_leaf(signed_bytes.data(), size);
      if (members_count == GroupedResultRows) finish_group();
    }
    ++submission.count;
    if (batch) put16le(bytes.data() + FrameHeader + 22, submission.count);
    previous_batch = batch;
    previous_compact = compact;
    previous_range = range;
    previous_offset = offset;
  }
  if (corpus.begins.size() < 2 || corpus.requests.size() <= corpus.begins.back())
    throw std::runtime_error("client corpus requires bootstrap and funded requests");
  auto& last = corpus.submissions.back();
  wrap(last, corpus.requests[last.first].identity);
  corpus.begins.push_back(corpus.requests.size());
  corpus.submission_begins.push_back(corpus.submissions.size());
  if (body_replies) {
    finish_group();
    corpus.body_reply_ranges.push_back(corpus.body_reply_roots.size());
  }
  return corpus;
}

struct Progress {
  struct Range {
    std::atomic<uint64_t> submitted{0};
    std::atomic<bool> seen{false};
    std::atomic<uint64_t> last_reply{0};
    size_t received{};  // Only the receiver reads and writes the exact count.
  };

  struct RepairWord {
    std::atomic<uint32_t> received{0};
    uint64_t last_probe{};  // Only the repair thread owns the retry schedule.
    unsigned backoff{};

    bool due(uint64_t time, uint64_t delay) const {
      const uint64_t cap = Second / 2;
      const uint64_t interval = std::min(delay, cap >> backoff) << backoff;
      return !last_probe || time - last_probe >= interval;
    }

    void probed(uint64_t time, bool known_width) {
      last_probe = time;
      if (known_width) backoff = std::min(5u, backoff + 1);
    }
  };

  static std::vector<size_t> word_offsets(const Corpus& corpus, bool repair, size_t reply_rows) {
    if (!repair) return {0};
    std::vector<size_t> offsets{0};
    for (size_t i = 1; i < corpus.begins.size(); ++i) {
      const size_t width = corpus.begins[i] - corpus.begins[i - 1];
      const size_t records_per_word = reply_rows * RepairWordBits;
      offsets.push_back(offsets.back() + (width + records_per_word - 1) / records_per_word);
    }
    return offsets;
  }

  explicit Progress(const Corpus& corpus, bool repair, bool grouped, bool palette = false)
      : grouped_replies(grouped), palette_replies(palette), header_bytes(grouped ? GroupedReplyHeader : ApiHeader),
        record_bytes(grouped ? GroupedResultBytes : RecordBytes),
        reply_rows(grouped ? GroupedResultRows : (1200 - ApiHeader) / RecordBytes),
        ranges(corpus.begins.size() - 1), offsets(word_offsets(corpus, repair, reply_rows)), words(offsets.back()) {}
  const bool grouped_replies, palette_replies;
  const size_t header_bytes, record_bytes, reply_rows;
  std::vector<Range> ranges;
  std::vector<size_t> offsets;
  std::vector<RepairWord> words;
  std::atomic<size_t> oldest{0};
  std::atomic<size_t> highest_seen{0};  // Exclusive.
  std::atomic<uint64_t> last_new_reply{0};
  std::atomic<bool> finished{false};
};

struct Observations {
  size_t input_gap_probes{}, input_gap_replays{};
  size_t gro_groups{}, gro_segments{}, palette_frames{}, palette_rows{};
  size_t received{}, bootstrap_received{}, received_datagrams{}, duplicates{}, malformed{};
  int socket_error{};
};

struct Transmissions {
  size_t sent_datagrams{}, batched_datagrams{}, send_calls{};
  bool gso{};
  int socket_error{};
};

struct Retransmissions {
  size_t rounds{}, datagrams{};
  int socket_error{};
};

struct Repairs {
  size_t probes{}, completion_datagrams{}, terminal_witnesses{};
  int socket_error{};
};

bool reply_header(const uint8_t* b, size_t len, const char* tag, bool palette = false) {
  return len >= FrameHeader + ApiHeader && len <= PacketMax &&
      b[0] == 2 && !b[1] && b[6] == 2 && !b[7] &&
      get32be(b + 2) == Client && get32be(b + 8) == Leader && get16(b + 12) == 0x800 &&
      b[14] == 0x45 && b[23] == 17 && !get16(b + 20) && get16(b + 16) == len - 14 && !checksum(b + 14) &&
      get32be(b + 26) == Leader && get32be(b + 30) == Client &&
      get16(b + 34) == 9100 && get16(b + 36) == 9100 && get16(b + 38) == len - 34 && !get16(b + 40) &&
      !std::memcmp(b + 42, FragmentTag, sizeof(FragmentTag)) && get32le(b + 90) == len - FrameHeader &&
      !get32le(b + 94) && get32le(b + 98) == len - FrameHeader && !get32le(b + 102) &&
      (!std::memcmp(b + FrameHeader, tag, 16) ||
       (palette && !std::memcmp(b + FrameHeader, PaletteResponseTag, 16)));
}

void expand_body_result(const uint8_t* wire, const Hash& identity, uint64_t position, Result& result) {
  std::memcpy(result.data(), identity.data(), identity.size());
  if (!wire[0])
    for (size_t i = 0; i < sizeof position; ++i) result[32 + i] = position >> (8 * i);
  result[40] = wire[0];
  result[44] = wire[1];
  result[52] = wire[2];
  result[53] = wire[3];
  std::memcpy(result.data() + 48, wire + 4, 4);
  std::memcpy(result.data() + 56, wire + 8, 12);
  std::memcpy(result.data() + 72, wire + 20, 8);
}

constexpr char IngressGapUnionTag[16] = "TC/api-gap/v2";
constexpr size_t GapWords = 32;

Hash ingress_gap_id(const uint8_t* payload, size_t size) {
  std::array<uint8_t, 32 + ApiHeader + GapWords * 4> message{};
  constexpr char domain[] = "amoeba/tensor/message/v1";
  std::memcpy(message.data(), domain, sizeof(domain));
  std::memcpy(message.data() + 32, payload, size);
  Hash id{};
  SHA256(message.data(), 32 + size, id.data());
  return id;
}

void receive_ingress_gap(int fd, const Corpus& corpus, const uint8_t* bytes, size_t len,
                         Observations& stats, Progress& progress) {
  const auto* payload = bytes + FrameHeader;
  if (!reply_header(bytes, len, IngressGapUnionTag) ||
      len > FrameHeader + ApiHeader + 4 * GapWords || get32le(payload + 28) ||
      std::memcmp(bytes + 58, ingress_gap_id(payload, len - FrameHeader).data(), 32)) {
    ++stats.malformed;
    return;
  }
  const size_t range = get32le(payload + 16), first = get32le(payload + 20);
  const uint32_t words = get32le(payload + 24);
  if (!range || range >= progress.ranges.size() || first % 32 || !words ||
      words > GapWords || len != FrameHeader + ApiHeader + 4 * words) {
    ++stats.malformed;
    return;
  }
  const size_t begin = corpus.begins[range], width = corpus.begins[range + 1] - begin;
  if (first >= width || words > (width - first + 31) / 32) {
    ++stats.malformed;
    return;
  }
  std::array<uint32_t, GapWords> needed{};
  uint32_t any_needed = 0;
  for (size_t word = 0; word < words; ++word) {
    const unsigned remaining = std::min<size_t>(32, width - first - 32 * word);
    needed[word] = get32le(payload + ApiHeader + 4 * word);
    if (remaining < 32 && needed[word] >> remaining) {
      ++stats.malformed;
      return;
    }
    any_needed |= needed[word];
  }
  if (!any_needed) {
    ++stats.malformed;
    return;
  }
  const auto& state = progress.ranges[range];
  if (!state.submitted.load(std::memory_order_relaxed) || state.seen.load(std::memory_order_relaxed)) return;
  ++stats.input_gap_probes;
  const auto end = corpus.submissions.begin() + corpus.submission_begins[range + 1];
  const auto start = std::lower_bound(corpus.submissions.begin() + corpus.submission_begins[range],
      end, begin + first, [](const Submission& packet, size_t x) { return packet.first + packet.count <= x; });
  constexpr size_t batch = 64;
  std::array<mmsghdr, batch> messages{};
  std::array<iovec, batch> payloads{};
  size_t count = 0;
  auto flush = [&]() {
    if (!count) return true;
    int sent;
    do { sent = sendmmsg(fd, messages.data(), count, MSG_DONTWAIT); }
    while (sent < 0 && errno == EINTR);
    if (sent < 0 && errno != EAGAIN) {
      stats.socket_error = errno;
      return false;
    }
    for (int i = 0; i < sent; ++i) {
      if (messages[i].msg_len != payloads[i].iov_len) {
        stats.socket_error = EIO;
        return false;
      }
      ++stats.input_gap_replays;
    }
    count = 0;
    return true;
  };
  const size_t base = begin + first, limit = base + 32 * words;
  for (auto it = start; it != end && it->first < limit; ++it) {
    const size_t hi = std::min(it->first + it->count, limit);
    bool selected = false;
    for (size_t order = std::max(it->first, base); order < hi; ++order) {
      const size_t offset = order - base;
      selected |= (needed[offset / 32] >> (offset % 32)) & 1u;
    }
    if (!selected) continue;
    payloads[count] = {const_cast<uint8_t*>(it->datagram.data()), it->datagram.size()};
    messages[count].msg_hdr.msg_iov = &payloads[count];
    messages[count].msg_hdr.msg_iovlen = 1;
    if (++count == batch && !flush()) return;
  }
  flush();
}

void receive_reply(Corpus& corpus, const uint8_t* bytes, size_t len, uint64_t timestamp,
                   Observations& stats, Progress& progress, int gap_fd) {
  if (gap_fd >= 0 && len >= FrameHeader + ApiHeader &&
      !std::memcmp(bytes + FrameHeader, IngressGapUnionTag, 16)) {
    receive_ingress_gap(gap_fd, corpus, bytes, len, stats, progress);
    return;
  }
  const bool grouped = progress.grouped_replies;
  if (!reply_header(bytes, len, grouped ? GroupedResponseTag : ResponseTag, progress.palette_replies)) { ++stats.malformed; return; }
  const uint8_t* payload = bytes + FrameHeader;
  const bool palette = !std::memcmp(payload, PaletteResponseTag, 16);
  const uint32_t range = get32le(payload + 16), first = get32le(payload + 20), count = get32le(payload + 24);
  if (range >= corpus.begins.size() - 1 || !count) { ++stats.malformed; return; }
  const size_t start = corpus.begins[range], width = corpus.begins[range + 1] - start;
  if (first >= width || count > width - first) { ++stats.malformed; return; }
  const bool repair = !progress.words.empty();
  const uint32_t dictionary_entries = get32le(payload + 28);
  const uint8_t* dictionary = payload + progress.header_bytes;
  const uint8_t* codes = nullptr;
  if (palette) {
    if (first % PaletteRows || count != std::min(PaletteRows, width - first) ||
        !dictionary_entries || dictionary_entries > PaletteEntries ||
        len != FrameHeader + GroupedReplyHeader + dictionary_entries * GroupedResultBytes + (count + 1) / 2) {
      ++stats.malformed;
      return;
    }
    const auto& root = corpus.palette_roots[corpus.palette_ranges[range] + first / PaletteRows];
    codes = dictionary + dictionary_entries * GroupedResultBytes;
    if (std::memcmp(root.data(), payload + ApiHeader, root.size()) || (count % 2 && codes[count / 2] >> 4)) {
      ++stats.malformed;
      return;
    }
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t code = (codes[i / 2] >> (4 * (i % 2))) & 15;
      if (code >= dictionary_entries) { ++stats.malformed; return; }
      const auto* outcome = dictionary + code * GroupedResultBytes;
      const auto& request = corpus.requests[start + first + i];
      if (outcome[0]) { ++stats.malformed; return; }
      if (request.received) {
        Result prior{};
        expand_body_result(outcome, request.identity, start + first + i + 1, prior);
        if (prior != request.result) { ++stats.malformed; return; }
      }
    }
    ++stats.palette_frames;
    stats.palette_rows += count;
  } else {
    if (dictionary_entries || count > progress.reply_rows ||
        len != FrameHeader + progress.header_bytes + uint64_t(count) * progress.record_bytes ||
        ((repair || grouped) &&
         (first % progress.reply_rows || count != std::min(progress.reply_rows, width - first)))) {
      ++stats.malformed;
      return;
    }
    if (grouped) {
      const auto& root = corpus.body_reply_roots[corpus.body_reply_ranges[range] + first / GroupedResultRows];
      if (std::memcmp(root.data(), payload + ApiHeader, root.size())) {
        ++stats.malformed;
        return;
      }
    }
  }
  auto& state = progress.ranges[range];
  const auto before = state.received;
  const auto malformed_before = stats.malformed;
  for (size_t i = 0; i < count; ++i) {
    auto& request = corpus.requests[start + first + i];
    const auto index = palette ? ((codes[i / 2] >> (4 * (i % 2))) & 15) : i;
    const auto* record = dictionary + index * progress.record_bytes;
    Result expanded{};
    if (grouped) {
      expand_body_result(record, request.identity, start + first + i + 1, expanded);
      record = expanded.data();
    }
    // The funded fixture expects every submitted signed request to be admitted.
    // Trading rejects still carry their executed position and outcome.
    if (std::memcmp(record, request.identity.data(), request.identity.size()) ||
        get64le(record + 32) != start + first + i + 1 || record[54] || record[55] || get32le(record + 68)) {
      ++stats.malformed;
    } else if (request.received) {
      if (std::memcmp(record, request.result.data(), RecordBytes)) ++stats.malformed;
      else ++stats.duplicates;
    } else {
      request.received = timestamp;
      std::memcpy(request.result.data(), record, RecordBytes);
      ++stats.received;
      ++state.received;
      if (!range) ++stats.bootstrap_received;
    }
  }
  if (repair && stats.malformed == malformed_before) {
    const size_t frame = first / progress.reply_rows;
    const size_t frames = (count + progress.reply_rows - 1) / progress.reply_rows;
    const uint32_t bits = (UINT32_MAX >> (RepairWordBits - frames)) << (frame % RepairWordBits);
    progress.words[progress.offsets[range] + frame / RepairWordBits].received.fetch_or(bits, std::memory_order_relaxed);
    if (state.received != before) {
      state.last_reply.store(timestamp, std::memory_order_relaxed);
      progress.last_new_reply.store(timestamp, std::memory_order_relaxed);
    }
    if (range >= progress.highest_seen.load(std::memory_order_relaxed))
      progress.highest_seen.store(range + 1, std::memory_order_relaxed);
  }
  if (!before && state.received) state.seen.store(true, std::memory_order_relaxed);
  size_t oldest = progress.oldest.load(std::memory_order_relaxed);
  if (range == oldest && state.received == width) {
    do { ++oldest; } while (oldest < progress.ranges.size() &&
        progress.ranges[oldest].received == corpus.begins[oldest + 1] - corpus.begins[oldest]);
    progress.oldest.store(oldest, std::memory_order_relaxed);
  }
}

// Linux returns the original UDP payload size in a UDP_GRO ancillary int.
void receive_group(Corpus& corpus, const uint8_t* bytes, mmsghdr& message, uint64_t stamp,
                   Observations& stats, Progress& progress, int gap_fd) {
  auto& header = message.msg_hdr;
  const size_t length = message.msg_len;
  if (!length || (header.msg_flags & (MSG_TRUNC | MSG_CTRUNC))) { ++stats.malformed; return; }
  size_t segment = 0;
  for (auto* c = CMSG_FIRSTHDR(&header); c; c = CMSG_NXTHDR(&header, c)) {
    if (c->cmsg_level != IPPROTO_UDP || c->cmsg_type != UDP_GRO) continue;
    int value = 0;
    if (c->cmsg_len == CMSG_LEN(sizeof(value))) std::memcpy(&value, CMSG_DATA(c), sizeof(value));
    if (segment || value <= 0 || size_t(value) > std::min(length, PacketMax)) {
      ++stats.malformed;
      return;
    }
    segment = size_t(value);
  }
  if (segment) {
    ++stats.gro_groups;
    stats.gro_segments += (length + segment - 1) / segment;
  } else {
    segment = length;
  }
  for (size_t offset = 0; offset < length; offset += segment) {
    ++stats.received_datagrams;
    receive_reply(corpus, bytes + offset, std::min(segment, length - offset), stamp, stats, progress, gap_fd);
  }
}

void receive(int fd, Corpus& corpus, uint64_t deadline, const std::atomic<bool>& failed,
             Observations& stats, Progress& progress) {
  const char* setting = std::getenv("TC_API_CLIENT_GRO");
  const bool gro = setting && !std::strcmp(setting, "1");
  const char* gap = std::getenv("TC_API_CLIENT_INPUT_GAP");
  const int gap_fd = gap && !std::strcmp(gap, "1") ? fd : -1;
  const int yes = 1;
  if (gro && setsockopt(fd, IPPROTO_UDP, UDP_GRO, &yes, sizeof(yes))) {
    stats.socket_error = errno;
    return;
  }
  constexpr size_t GroupBytes = 65536;
  struct Ancillary { alignas(cmsghdr) unsigned char bytes[CMSG_SPACE(sizeof(int))]; };
  std::array<Ancillary, ReceiveBurst> ancillary{};
  std::vector<uint8_t> groups(gro ? ReceiveBurst * GroupBytes : 0);
  std::array<Packet, ReceiveBurst> packets;
  std::array<iovec, ReceiveBurst> buffers{};
  std::array<mmsghdr, ReceiveBurst> messages{};
  for (size_t i = 0; i < messages.size(); ++i) {
    buffers[i] = {packets[i].data(), packets[i].size()};
    if (gro) {
      buffers[i] = {groups.data() + i * GroupBytes, GroupBytes};
      messages[i].msg_hdr.msg_control = ancillary[i].bytes;
    }
    messages[i].msg_hdr.msg_iov = &buffers[i];
    messages[i].msg_hdr.msg_iovlen = 1;
  }
  while (stats.received < corpus.requests.size() && !failed.load(std::memory_order_relaxed) && now() < deadline) {
    pollfd watch{fd, POLLIN, 0};
    const int ready = poll(&watch, 1, 25);
    if (ready < 0 && errno == EINTR) continue;
    if (ready < 0) { stats.socket_error = errno; return; }
    if (!ready) continue;
    if (gro) for (auto& m : messages) m.msg_hdr.msg_controllen = sizeof(Ancillary);
    const int n = recvmmsg(fd, messages.data(), messages.size(), MSG_DONTWAIT, nullptr);
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (n < 0) { stats.socket_error = errno; return; }
    if (!gro) stats.received_datagrams += n;
    const uint64_t stamp = now();
    for (int i = 0; i < n; ++i) {
      if (gro) receive_group(corpus, groups.data() + i * GroupBytes, messages[i], stamp, stats, progress, gap_fd);
      else if (messages[i].msg_hdr.msg_flags & MSG_TRUNC) ++stats.malformed;
      else receive_reply(corpus, packets[i].data(), messages[i].msg_len, stamp, stats, progress, gap_fd);
    }
  }
}

int send_requests(int fd, Corpus& corpus, const OfferSchedule& offer, uint64_t origin, uint64_t deadline,
                  bool wait_bootstrap, uint64_t spin_ns, Transmissions& stats, Progress& progress) {
  std::array<iovec, Burst> payloads{};
  std::array<mmsghdr, Burst> messages{};
  for (size_t i = 0; i < messages.size(); ++i) {
    messages[i].msg_hdr.msg_iov = &payloads[i];
    messages[i].msg_hdr.msg_iovlen = 1;
  }
  msghdr segmented{};
  alignas(cmsghdr) unsigned char control[CMSG_SPACE(sizeof(uint16_t))]{};
  segmented.msg_iov = payloads.data();
  segmented.msg_control = control;
  segmented.msg_controllen = sizeof(control);
  auto* option = CMSG_FIRSTHDR(&segmented);
  option->cmsg_level = IPPROTO_UDP;
  option->cmsg_type = UDP_SEGMENT;
  option->cmsg_len = CMSG_LEN(sizeof(uint16_t));
  size_t next = 0;
  const size_t bootstrap = corpus.begins[1];
  while (next < corpus.submissions.size()) {
    const auto& first = corpus.submissions[next];
    if (wait_bootstrap && first.first == bootstrap) {
      while (!progress.oldest.load(std::memory_order_relaxed)) {
        const auto time = now();
        if (time >= deadline || progress.finished.load(std::memory_order_relaxed)) return ETIMEDOUT;
        sleep_until(std::min(deadline, time + 100000));
      }
      origin = now() - offer.offset(bootstrap);
    }
    const size_t limit = first.first + Burst;
    size_t count = 0;
    while (next + count < corpus.submissions.size()) {
      auto& packet = corpus.submissions[next + count];
      if (stats.gso) {
        if (count == GsoSegments || packet.range != first.range || packet.datagram.size() > first.datagram.size()) break;
      } else if (packet.first + packet.count > limit || (first.first < bootstrap && packet.first >= bootstrap)) break;
      payloads[count++] = {packet.datagram.data(), packet.datagram.size()};
      // UDP_SEGMENT allows only the last datagram to be shorter than the stride.
      if (stats.gso && packet.datagram.size() < first.datagram.size()) break;
    }
    size_t due_order = first.first;
    if (stats.gso) {
      const auto& last = corpus.submissions[next + count - 1];
      due_order = last.first + last.count - 1;
      const uint16_t stride = first.datagram.size();
      std::memcpy(CMSG_DATA(option), &stride, sizeof stride);
      segmented.msg_iovlen = count;
      segmented.msg_controllen = count > 1 ? sizeof(control) : 0;
    }
    const uint64_t due = origin + offer.offset(due_order);
    const uint64_t stamp = pace_until(due, spin_ns);
    if (stamp >= deadline) return ETIMEDOUT;
    int accepted;
    if (stats.gso) {
      const ssize_t written = sendmsg(fd, &segmented, MSG_DONTWAIT);
      ++stats.send_calls;
      const size_t bytes = (count - 1) * first.datagram.size() + payloads[count - 1].iov_len;
      if (written >= 0 && size_t(written) != bytes) return EIO;
      accepted = written < 0 ? -1 : int(count);
    } else {
      accepted = sendmmsg(fd, messages.data(), unsigned(count), MSG_DONTWAIT);
    }
    if (accepted < 0 && (errno == EAGAIN || errno == EINTR)) continue;
    if (accepted < 0) return errno;
    if (!accepted) return EIO;
    for (int i = 0; i < accepted; ++i) {
      const auto& packet = corpus.submissions[next + i];
      ++stats.sent_datagrams;
      if (packet.count > 1) ++stats.batched_datagrams;
      for (size_t r = packet.first; r < packet.first + packet.count; ++r) {
        auto& req = corpus.requests[r];
        req.sent = stamp;
        req.expected = origin + offer.offset(r);
      }
      if (packet.first + packet.count == corpus.begins[packet.range + 1])
        progress.ranges[packet.range].submitted.store(stamp, std::memory_order_relaxed);
    }
    next += accepted;
  }
  return 0;
}

void retry_requests(int fd, const Corpus& corpus, uint64_t rate, uint64_t deadline, uint64_t delay,
                    size_t limit, const Progress& progress, Retransmissions& stats) {
  // Keep original request timestamps. Once a prefix returns any result its
  // input was assembled, and resending input cannot repair a lost reply.
  std::vector<size_t> attempts(progress.ranges.size());
  std::vector<uint64_t> last(progress.ranges.size());
  while (!progress.finished.load(std::memory_order_relaxed)) {
    const auto time = now();
    const size_t range = progress.oldest.load(std::memory_order_relaxed);
    if (time >= deadline || range == progress.ranges.size()) return;
    const auto& state = progress.ranges[range];
    const auto previously_sent = std::max(last[range], state.submitted.load(std::memory_order_relaxed));
    if (!previously_sent || time < previously_sent || time - previously_sent < delay || attempts[range] >= limit ||
        state.seen.load(std::memory_order_relaxed)) {
      sleep_until(std::min(deadline, time + 250000));
      continue;
    }
    ++attempts[range];
    ++stats.rounds;
    for (size_t i = corpus.submission_begins[range]; i < corpus.submission_begins[range + 1]; ++i) {
      const auto& packet = corpus.submissions[i];
      const uint64_t due = time + (packet.first - corpus.begins[range]) * Second / rate;
      if (due >= deadline) return;
      if (now() < due) sleep_until(due);
      if (progress.finished.load(std::memory_order_relaxed) || state.seen.load(std::memory_order_relaxed)) break;
      ssize_t accepted;
      do { accepted = send(fd, packet.datagram.data(), packet.datagram.size(), MSG_DONTWAIT); }
      while (accepted < 0 && errno == EINTR);
      if (accepted < 0 && errno == EAGAIN) continue;
      if (accepted != ssize_t(packet.datagram.size())) { stats.socket_error = accepted < 0 ? errno : EIO; return; }
      ++stats.datagrams;
    }
    last[range] = now();
  }
}

bool send_repair(int fd, const Hash& identity, uint32_t range, uint32_t first, uint32_t mask,
                 uint32_t floor, Repairs& stats) {
  Submission submission;
  submission.datagram.resize(FrameHeader + ApiHeader);
  auto* payload = submission.datagram.data() + FrameHeader;
  std::memcpy(payload, RepairTag, 16);
  put32le(payload + 16, range);
  put32le(payload + 20, first);
  put32le(payload + 24, mask);
  put32le(payload + 28, floor);
  wrap(submission, identity);
  ssize_t sent;
  do { sent = send(fd, submission.datagram.data(), submission.datagram.size(), MSG_DONTWAIT); }
  while (sent < 0 && errno == EINTR);
  if (sent < 0 && errno == EAGAIN) return false;
  if (sent == ssize_t(submission.datagram.size())) return true;
  stats.socket_error = sent < 0 ? errno : EIO;
  return false;
}

void repair_replies(int fd, const Corpus& corpus, uint64_t deadline, uint64_t delay,
                    Progress& progress, Repairs& stats) {
  std::vector<uint64_t> last_probe(progress.ranges.size());
  std::vector<size_t> unseen_probes(progress.ranges.size());
  const uint64_t grace = std::max(delay * 4, 250 * Second / 1000);
  const char* setting = std::getenv("TC_API_TERMINAL_WITNESS");
  const bool terminal_witness = setting && !std::strcmp(setting, "1");
  constexpr uint64_t terminal_grace = 40 * Second / 1000;
  uint64_t last_terminal = 0;
  while (!progress.finished.load(std::memory_order_relaxed) && !stats.socket_error) {
    const uint64_t time = now();
    const size_t oldest = progress.oldest.load(std::memory_order_relaxed);
    const size_t stop = progress.ranges.size();
    if (time >= deadline || oldest == stop) return;
    if (terminal_witness) {
      const auto& terminal = progress.ranges.back();
      const uint64_t submitted = terminal.submitted.load(std::memory_order_relaxed);
      if (submitted && !terminal.seen.load(std::memory_order_relaxed) &&
          time >= std::max(submitted, last_terminal) &&
          time - std::max(submitted, last_terminal) >= terminal_grace) {
        const auto& datagram = corpus.submissions.back().datagram;
        last_terminal = time;
        ssize_t sent;
        do { sent = send(fd, datagram.data(), datagram.size(), MSG_DONTWAIT); }
        while (sent < 0 && errno == EINTR);
        if (sent == ssize_t(datagram.size())) ++stats.terminal_witnesses;
        else if (sent >= 0 || errno != EAGAIN) {
          stats.socket_error = sent < 0 ? errno : EIO;
          return;
        }
      }
    }
    const size_t highest = progress.highest_seen.load(std::memory_order_relaxed);
    const size_t end = std::min({stop, oldest + RepairWindow, std::max(highest, oldest + 1)});
    size_t probes = 0;
    for (size_t k = oldest; k < end && probes < RepairProbeBudget && !stats.socket_error; ++k) {
      const auto& range = progress.ranges[k];
      const auto submitted = range.submitted.load(std::memory_order_relaxed);
      const auto seen = range.last_reply.load(std::memory_order_relaxed);
      if (!submitted || time < last_probe[k] + delay) continue;
      // A later reply proves this range has already been queued. An unseen
      // frontier might still be awaiting input repair, ordering or execution.
      const bool later_reply = k + 1 < highest;
      const bool unseen_frontier = !seen && !later_reply;
      if (unseen_frontier) {
        const auto end_submitted = progress.ranges.back().submitted.load(std::memory_order_relaxed);
        const auto latest_reply = progress.last_new_reply.load(std::memory_order_relaxed);
        const auto interval = std::min(2 * Second, grace << std::min<size_t>(unseen_probes[k], 3));
        if ((k && !end_submitted) || time < std::max({submitted, end_submitted, latest_reply}) + grace ||
            (last_probe[k] && time < last_probe[k] + interval)) continue;
      } else if (time < (seen ? seen : submitted) + (later_reply ? delay / 4 : delay)) {
        continue;
      }
      const size_t width = corpus.begins[k + 1] - corpus.begins[k];
      const size_t frames = (width + progress.reply_rows - 1) / progress.reply_rows;
      for (size_t first = 0; first < frames && probes < RepairProbeBudget; first += RepairWordBits) {
        auto& word = progress.words[progress.offsets[k] + first / RepairWordBits];
        const uint32_t valid = UINT32_MAX >> (RepairWordBits - std::min(RepairWordBits, frames - first));
        const uint32_t missing = valid & ~word.received.load(std::memory_order_relaxed);
        // A sent datagram may still be missing after repeated requests.
        if (!missing || !word.due(time, delay)) continue;
        ++probes;
        if (send_repair(fd, corpus.requests[corpus.begins[k]].identity, k, first, missing, oldest, stats)) {
          word.probed(time, true);
          ++stats.probes;
          last_probe[k] = time;
        }
        if (stats.socket_error) break;
      }
      if (unseen_frontier && last_probe[k] == time) ++unseen_probes[k];
    }
    sleep_until(std::min(deadline, time + Second / 1000));
  }
}

void finish_replies(int fd, const Corpus& corpus, uint64_t deadline, size_t ranges, Repairs& stats) {
  const auto& identity = corpus.requests[corpus.begins[ranges - 1]].identity;
  for (size_t attempt = 0; attempt < RepairTrials && !stats.socket_error && now() < deadline; ++attempt) {
    if (send_repair(fd, identity, ranges, 0, 0, ranges, stats)) ++stats.completion_datagrams;
    // The leader can close its socket immediately after consuming a token.
    // A connected loopback socket may then report ICMP port unreachable.
    if (stats.socket_error == ECONNREFUSED && stats.completion_datagrams) stats.socket_error = 0;
    sleep_until(std::min(deadline, now() + Second / 1000));
  }
}

void write64(std::ostream& file, uint64_t n) {
  std::array<uint8_t, 8> bytes;
  put32le(bytes.data(), n);
  put32le(bytes.data() + 4, n >> 32);
  file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void summarize(const Corpus& corpus, Observations stats, Transmissions tx, Retransmissions retry, Repairs repair,
               size_t group, bool bootstrap_waited, uint64_t spin_ns, const char* samples, const char* summary) {
  std::ofstream out(samples, std::ios::binary);
  if (!out) throw std::runtime_error("cannot open client samples");
  std::vector<uint64_t> elapsed, send_late, offered_elapsed;
  uint64_t first_sent = 0, last_sent = 0, last_receive = 0;
  size_t sent_count = 0;
  for (size_t i = 0; i < corpus.requests.size(); ++i) {
    const auto& req = corpus.requests[i];
    write64(out, req.sent); write64(out, req.expected); write64(out, req.received);
    out.write(reinterpret_cast<const char*>(req.result.data()), req.result.size());
    if (i < corpus.begins[1]) continue;
    if (req.sent) {
      if (!first_sent) first_sent = req.sent;
      last_sent = req.sent;
      ++sent_count;
      send_late.push_back(req.sent > req.expected ? req.sent - req.expected : 0);
    }
    if (req.received && (!req.sent || req.received < req.sent)) { ++stats.malformed; continue; }
    if (!req.received) continue;
    last_receive = std::max(last_receive, req.received);
    elapsed.push_back(req.received - req.sent);
    if (tx.gso) offered_elapsed.push_back(req.received - req.expected);
  }
  if (!out) throw std::runtime_error("failed writing client samples");
  std::sort(elapsed.begin(), elapsed.end());
  std::sort(send_late.begin(), send_late.end());
  const auto quantile = [](const std::vector<uint64_t>& series, size_t percentile) {
    return series.empty() ? -1.0 : series[(series.size() * percentile + 99) / 100 - 1] / 1e6;
  };
  std::ofstream report(summary);
  if (!report) throw std::runtime_error("cannot open client summary");
  const size_t funded = corpus.requests.size() - corpus.begins[1];
  report << std::fixed << std::setprecision(4) << '{';
  if (tx.gso) {
    std::sort(offered_elapsed.begin(), offered_elapsed.end());
    report << "\"submission_gso_segments\":" << GsoSegments << ",\"send_calls\":" << tx.send_calls
           << ",\"offered_p50_ms\":" << quantile(offered_elapsed, 50)
           << ",\"offered_p99_ms\":" << quantile(offered_elapsed, 99) << ',';
  }
  if (!corpus.palette_roots.empty())
    report << "\"palette_frames\":" << stats.palette_frames << ",\"palette_rows\":" << stats.palette_rows << ',';
  report << "\"expected\":" << funded << ",\"submitted\":" << sent_count << ",\"committed_responses\":" << elapsed.size()
         << ",\"missing_responses\":" << funded - elapsed.size() << ",\"duplicates\":" << stats.duplicates
         << ",\"malformed\":" << stats.malformed << ",\"send_errno\":" << tx.socket_error << ",\"receive_errno\":" << stats.socket_error
         << ",\"bootstrap_responses\":" << stats.bootstrap_received
         << ",\"bootstrap_waited\":" << (bootstrap_waited ? "true" : "false")
         << ",\"submission_groups_max\":" << group << ",\"submission_datagrams\":" << tx.sent_datagrams
         << ",\"batched_submission_datagrams\":" << tx.batched_datagrams << ",\"reply_datagrams\":" << stats.received_datagrams
         << ",\"gro_groups\":" << stats.gro_groups << ",\"gro_segments\":" << stats.gro_segments
         << ",\"retransmission_rounds\":" << retry.rounds << ",\"retransmitted_datagrams\":" << retry.datagrams
         << ",\"retransmission_errno\":" << retry.socket_error
         << ",\"input_gap_probes\":" << stats.input_gap_probes
         << ",\"input_gap_replays\":" << stats.input_gap_replays
         << ",\"terminal_witnesses\":" << repair.terminal_witnesses
         << ",\"reply_repair_probes\":" << repair.probes
         << ",\"reply_repair_completion_datagrams\":" << repair.completion_datagrams
         << ",\"reply_repair_errno\":" << repair.socket_error
         << ",\"send_rate\":" << (last_sent > first_sent ? (sent_count - 1) * double(Second) / (last_sent - first_sent) : 0)
         << ",\"send_spin_us\":" << spin_ns / 1000
         << ",\"send_late_p50_ms\":" << quantile(send_late, 50)
         << ",\"send_late_p99_ms\":" << quantile(send_late, 99)
         << ",\"completed_per_second\":" << (last_receive > first_sent ? elapsed.size() * double(Second) / (last_receive - first_sent) : 0)
         << ",\"p50_ms\":" << quantile(elapsed, 50) << ",\"p99_ms\":" << quantile(elapsed, 99) << "}\n";
  if (!report) throw std::runtime_error("failed writing client summary");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 8 || argc > 12)
      throw std::runtime_error("usage: cb-term-api-bench FD PORT CORPUS SAMPLES SUMMARY RATE SECONDS"
                               " [MAX_GROUP [RETRY_MS [MAX_RETRIES [WAIT_BOOTSTRAP]]]]");
    const int fd = std::stoi(argv[1]);
    const uint32_t port = std::stoul(argv[2]);
    const size_t group = argc > 8 ? std::stoul(argv[8]) : 1;
    const uint64_t delay_ms = argc > 9 ? std::stoull(argv[9]) : 0;
    const size_t retries = argc > 10 ? std::stoul(argv[10]) : 0;
    const bool wait_bootstrap = argc > 11 && std::stoul(argv[11]);
    if (!group || group > MaxCompactGroup) throw std::runtime_error("invalid maximum UDP submission group");
    const char* grouped = std::getenv("TC_TERM_FUNDED_GROUPED_REPLIES");
    const bool palette_replies = grouped && !std::strcmp(grouped, "3");
    const bool grouped_replies = palette_replies || (grouped && !std::strcmp(grouped, "1"));
    auto corpus = load(argv[3], group, grouped_replies);
    if (palette_replies) prepare_palette_roots(corpus);
    const uint64_t rate = std::stoull(argv[6]), seconds = std::stoull(argv[7]);
    if (!port || port > UINT16_MAX || !rate || !seconds || seconds >= std::numeric_limits<uint64_t>::max() / Second)
      throw std::runtime_error("invalid port, offer rate or timeout");
    const auto offer = offer_schedule(corpus, rate);
    if (bool(delay_ms) != bool(retries) || delay_ms >= seconds * 1000)
      throw std::runtime_error("retry delay must be shorter than the timeout and paired with a retry count");
    const char* spin = std::getenv("TC_API_BENCH_SPIN_US");
    const uint64_t spin_us = spin ? std::stoull(spin) : 0;
    if (spin_us > std::numeric_limits<uint64_t>::max() / 1000) throw std::runtime_error("send spin duration overflow");
    const uint64_t spin_ns = spin_us * 1000;
    const char* repair = std::getenv("TC_TERM_API_REPLY_REPAIR");
    const bool repair_enabled = repair && !std::strcmp(repair, "1");
    const char* repair_delay = std::getenv("TC_API_BENCH_REPAIR_MS");
    const uint64_t repair_ms = repair_enabled && repair_delay ? std::stoull(repair_delay) : 20;
    if (repair_enabled && (!repair_ms || repair_ms > 1000 || repair_ms >= seconds * 1000))
      throw std::runtime_error("invalid reply repair delay");
    sockaddr_in peer{};
    peer.sin_family = AF_INET;
    peer.sin_port = htons(port);
    peer.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer))) throw std::runtime_error("connect failed");
    const uint64_t origin = now() + 1000000, deadline = origin + seconds * Second;
    std::atomic<bool> failed{false};
    Observations stats;
    Transmissions tx;
    const char* gso = std::getenv("TC_API_BENCH_GSO");
    tx.gso = gso && !std::strcmp(gso, "1");
    Retransmissions retry;
    Repairs repairs;
    Progress progress(corpus, repair_enabled, grouped_replies, palette_replies);
    std::thread receiver([&] {
      receive(fd, corpus, deadline, failed, stats, progress);
      progress.finished.store(true, std::memory_order_relaxed);
    });
    std::thread retransmitter, replier;
    try {
      if (retries) retransmitter = std::thread([&] {
        retry_requests(fd, corpus, rate, deadline, delay_ms * 1000000, retries, progress, retry);
      });
      if (repair_enabled) replier = std::thread([&] {
        repair_replies(fd, corpus, deadline, repair_ms * 1000000, progress, repairs);
      });
      tx.socket_error = send_requests(fd, corpus, offer, origin, deadline, wait_bootstrap, spin_ns, tx, progress);
    } catch (...) {
      failed.store(true, std::memory_order_relaxed);
      receiver.join();
      if (retransmitter.joinable()) retransmitter.join();
      if (replier.joinable()) replier.join();
      throw;
    }
    if (tx.socket_error) failed.store(true, std::memory_order_relaxed);
    receiver.join();
    if (retransmitter.joinable()) retransmitter.join();
    if (replier.joinable()) replier.join();
    if (repair_enabled && progress.oldest.load(std::memory_order_relaxed) == progress.ranges.size())
      finish_replies(fd, corpus, deadline, progress.ranges.size(), repairs);
    summarize(corpus, stats, tx, retry, repairs, group, wait_bootstrap, spin_ns, argv[4], argv[5]);
  } catch (const std::exception& e) {
    std::cerr << "cb-term-api-bench: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
