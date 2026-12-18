// External UDP load client for the isolated funded term fixture.
// c++ -std=c++17 -O2 -pthread cb_term_api_bench.cc -lcrypto -o cb-term-api-bench
#include <arpa/inet.h>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <linux/sock_diag.h>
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
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "bootstrap_tcp.h"

#ifndef SO_MEMINFO
#define SO_MEMINFO 55  // asm-generic/socket.h (Linux 4.6)
#endif

namespace {
constexpr size_t FrameHeader = 106, ApiHeader = 32, BatchHeader = 28, RecordBytes = 80;
constexpr size_t PacketMax = FrameHeader + 1200, Burst = 16, ReceiveBurst = 32;
constexpr size_t DefaultGsoSegments = 8, MaxGsoSegments = 32;
static_assert(MaxGsoSegments * PacketMax <= 65507);
constexpr size_t TradeBytes = 234, MaxGroup = (1200 - BatchHeader) / TradeBytes;
constexpr size_t GenesisBytes = 32, CompactHeader = BatchHeader + GenesisBytes, CompactBytes = 114;
constexpr size_t MaxCompactGroup = (1200 - CompactHeader) / CompactBytes;
constexpr size_t CompactResultBytes = 68, BodyResultBytes = 28, BodyResultRows = 32, RepairWordBits = 32;
constexpr size_t BodyApiHeader = ApiHeader + 32;
static_assert(BodyApiHeader + BodyResultRows * BodyResultBytes <= 1200);
// Format 3 (tensor/release/docs/receipts.md, "Reply rows"): 8 bytes of the request's identity, then the
// body-bound row; the header adds the range's first stream position. 32 rows per datagram.
constexpr size_t PrefixApiHeader = ApiHeader + 8, PrefixResultBytes = 8 + BodyResultBytes;
static_assert((1200 - PrefixApiHeader) / PrefixResultBytes == BodyResultRows);
// Every reply datagram carries, right after the header above, a u32
// `shift`: the requests of this term before its first row that the engine refused (they take no execution
// position). An applied row's position is its slot + 1 - shift - (refused rows before it in the datagram).
constexpr size_t ShiftBytes = 4;
constexpr uint32_t LastAdmission = 17;  // protocol/auth.cuh: APPLIED 0, refusals 1 (RETRY) .. 15 (NONCE_EXPIRED), 16 (KEY_INCOMPLETE), 17 (ACCOUNT_TAKEN)
constexpr uint64_t UnseenFrame = ~uint64_t(0);
constexpr size_t UnknownStart = ~size_t(0);
enum class ReplyFormat { Full, Compact, BodyBound, Prefixed };
constexpr size_t RepairProbeBudget = 32, RepairWindow = 64, RepairTrials = 8;
constexpr size_t ArrivalMaxRanges = 2049, ArrivalMaxWidth = 8192;
constexpr uint32_t Trade = 3;
constexpr char FragmentTag[16] = "TC/fragment/v1";
constexpr char SubmitTag[16] = "TC/api-order/v1";
constexpr char EdgeDenialTag[16] = "TC/api-deny/v1";
constexpr char EdgeReliableTag[16] = "TC/api-deny/v2";
constexpr char EdgeAckTag[16] = "TC/api-dack/v1";
constexpr size_t EdgeAckBytes = 64;
constexpr size_t EdgeDenialBytes = 16 + 4 + 8 + 32;
constexpr uint32_t BadSignature = 6;
constexpr char BatchTag[16] = "TC/api-batch/v1";
constexpr char CompactTag[16] = "TC/api-pack/v1";
constexpr char AuthDomain[32] = "amoeba/tensor/auth/v1";
constexpr uint8_t CompactMarket = 7;
constexpr char ResponseTag[] = "TC/api-result/v1", CompactResponseTag[] = "TC/api-result/v2";
constexpr char BodyResponseTag[] = "TC/api-result/v4", PrefixResponseTag[] = "TC/api-result/v5";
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

constexpr size_t NoDuplicateGroup = std::numeric_limits<size_t>::max();

struct Request {
  Hash identity{};
  uint64_t sent{}, expected{}, received{}, denied_at{};
  Result result{};
};

struct Submission {
  size_t range{}, first{}, count{};
  // The signed requests' account (header word at byte 72: kind, market, account), or MixedAccounts when a grouped
  // datagram carries several: what TC_API_BENCH_SEND_THREADS shards on.
  uint32_t account{};
  std::vector<uint8_t> datagram;
};
constexpr uint32_t MixedAccounts = std::numeric_limits<uint32_t>::max();

struct DuplicateGroup {
  struct ArchiveReply {
    uint64_t received{};
    Result result{};
  };
  std::vector<size_t> occurrences;
  std::map<std::pair<uint32_t, uint32_t>, ArchiveReply> archive;
  size_t denied{};
};

struct Corpus {
  std::vector<Request> requests;
  // Arrival sequencing (tensor/release/docs/receipts.md, TC_TERM_ARRIVAL=1): the leader orders
  // requests by arrival, so a reply row is matched to its request by signed identity. Sorted
  // (first 8 identity bytes, request index) pairs, built before the clock starts.
  bool arrival = false;
  bool edge = false;
  // Stage B (TC_TERM_ARRIVAL_CLOSE=1): the leader may close a range early, so a range's width and
  // its first position are learned from its replies (header word 7 and the rows' positions), and
  // there may be more ranges than the corpus's schedule (up to ArrivalMaxRanges).
  bool close = false;
  // An open-clients service leader (TC_API_BENCH_OPEN=1; tensor/release/docs/transactions.md, open clients and the
  // range ring): a term-long run of ranges named by their term-wide number k, so a client that joins a running term
  // sees ranges far past ArrivalMaxRanges; each reply datagram is one client's run of rows (its own first, count and
  // shift), so runs need not start on a frame boundary and two runs of one client can share a frame. The ranges are
  // counted from a base learned from the first reply (its k less open_slack), open_ranges of them; the frame alignment
  // and per-frame shift checks (and so the position chain walk) do not apply. Stage B (close) only, no reply repair.
  bool open = false;
  size_t open_ranges = 0, open_slack = 0;
  std::vector<std::pair<uint64_t, size_t>> by_identity;
  std::vector<DuplicateGroup> duplicate_groups;
  std::vector<size_t> duplicate_group_by_request;

  size_t duplicate_group(size_t index) const {
    return duplicate_group_by_request.empty() ? NoDuplicateGroup : duplicate_group_by_request[index];
  }
  std::vector<Submission> submissions;
  // Every account whose requests share a grouped datagram with another account's (TC_API_BENCH_SEND_THREADS pins
  // these to one sender, so each account keeps its order); duplicates allowed.
  std::vector<uint32_t> shared_accounts;
  // One sentinel makes all range bounds explicit, including the final range.
  std::vector<size_t> begins{0};
  std::vector<size_t> submission_begins{0};
  std::vector<Hash> body_reply_roots;
  std::vector<size_t> body_reply_ranges{0};
};

struct OfferStep {
  size_t first;
  uint64_t offset_ns;
  uint64_t rate;
};

struct OfferSchedule {
  uint64_t rate, burst_start, burst_count, burst_rate;
  std::vector<OfferStep> steps;

  uint64_t offset(size_t position) const {
    if (!steps.empty()) {
      const auto next = std::upper_bound(steps.begin(), steps.end(), position,
          [](size_t index, const OfferStep& step) { return index < step.first; });
      const auto& step = *(next - 1);
      return step.offset_ns + (position - step.first) * Second / step.rate;
    }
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
  const char* rate_steps = std::getenv("TC_API_BENCH_RATE_STEPS");
  const auto funded = corpus.requests.size() - corpus.begins[1];
  if (rate_steps) {
    if (start || count || speed) throw std::runtime_error("rate steps and a single burst are exclusive");
    OfferSchedule schedule{rate, corpus.requests.size(), 0, rate, {{0, 0, rate}}};
    size_t previous = 0;
    std::string changes(rate_steps);
    const auto parse_unsigned = [](const std::string& text) {
      if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("rate steps need unsigned decimal numbers");
      return std::stoull(text);
    };
    for (size_t begin = 0;;) {
      const auto end = changes.find(',', begin);
      const auto field = changes.substr(begin, end == std::string::npos ? end : end - begin);
      const auto colon = field.find(':');
      if (colon == std::string::npos) throw std::runtime_error("rate steps need start:rate pairs");
      const auto first = parse_unsigned(field.substr(0, colon));
      const auto step_rate = parse_unsigned(field.substr(colon + 1));
      if (first >= funded || !step_rate || (begin && first <= previous))
        throw std::runtime_error("rate steps need increasing funded positions and positive rates");
      const size_t position = corpus.begins[1] + first;
      const uint64_t at = schedule.offset(position);
      schedule.steps.push_back({position, at, step_rate});
      if (end == std::string::npos) break;
      previous = first;
      begin = end + 1;
    }
    return schedule;
  }
  if (!start && !count && !speed) return {rate, corpus.requests.size(), 0, rate, {}};
  if (!start || !count || !speed) throw std::runtime_error("burst needs start, count and rate");
  const auto number = [](const char* text) {
    size_t parsed = 0;
    const auto value = std::stoull(text, &parsed);
    if (text[0] == '-' || text[parsed]) throw std::runtime_error("invalid burst number");
    return value;
  };
  const auto first = number(start), length = number(count), burst_rate = number(speed);
  if (first > funded || length > funded - first || !length || !burst_rate)
    throw std::runtime_error("burst must fit the funded stream and use a positive rate");
  return {rate, corpus.begins[1] + first, length, burst_rate, {}};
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

Hash body_group_root(std::array<Hash, BodyResultRows>& leaves, size_t count) {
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

// Ranges whose every record is a signed TRADE of the fixed envelope. Only those have the fixed
// layout the leader's batch and packed ingress accept (api_source fixed_layout); a range that also
// carries other requests (a session grant during the run) is sent
// one request a datagram on the scalar path. The recorded corpus's funded ranges are all fixed.
std::vector<bool> fixed_ranges(const char* path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open client corpus");
  std::vector<bool> fixed;
  std::array<uint8_t, 16> header{};
  std::array<uint8_t, 68> head{};
  while (file.read(reinterpret_cast<char*>(header.data()), header.size())) {
    const auto range = get32le(header.data()), size = get32le(header.data() + 12);
    if (range >= fixed.size()) fixed.resize(range + 1, true);
    if (size != TradeBytes) {
      fixed[range] = false;
      file.seekg(size, std::ios::cur);
      continue;
    }
    if (!file.read(reinterpret_cast<char*>(head.data()), head.size()))
      throw std::runtime_error("truncated client signed request");
    if (get32le(head.data() + 64) != Trade) fixed[range] = false;
    file.seekg(size - head.size(), std::ios::cur);
  }
  return fixed;
}

Corpus load(const char* path, size_t group, bool body_replies, bool arrival, bool edge = false) {
  const char* mixed_mode = std::getenv("TC_API_BENCH_MIXED_GROUPS");
  const bool mixed_groups = mixed_mode && !std::strcmp(mixed_mode, "1");
  const auto fixed = mixed_groups ? std::vector<bool>{} : fixed_ranges(path);
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open client corpus");
  Corpus corpus;
  corpus.edge = edge;
  std::array<uint8_t, 16> header{};
  std::array<Hash,BodyResultRows> members;
  size_t members_count = 0;
  const auto finish_group = [&] {
    if (members_count) {
      corpus.body_reply_roots.push_back(body_group_root(members, members_count));
      members_count = 0;
    }
  };
  std::array<uint8_t, 1200 - ApiHeader> signed_bytes{};
  std::array<uint8_t, GenesisBytes> corpus_genesis{};
  bool have_corpus_genesis = false;
  bool previous_batch = false, previous_compact = false;
  uint32_t previous_range = 0, previous_offset = 0;
  for (;;) {
    if (!file.read(reinterpret_cast<char*>(header.data()), header.size())) {
      if (!file.eof() || file.gcount()) throw std::runtime_error("truncated client corpus index");
      break;
    }
    const auto range = get32le(header.data()), index = get32le(header.data() + 4);
    const auto offset = get32le(header.data() + 8), size = get32le(header.data() + 12);
    if (size < 1 || size > 1200 - ApiHeader)
      throw std::runtime_error("request length is outside the UDP envelope");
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
    if (!have_corpus_genesis && !range && size >= 32 + GenesisBytes) {
      std::memcpy(corpus_genesis.data(), signed_bytes.data() + 32, GenesisBytes);
      have_corpus_genesis = true;
    }
    const bool batch = group > 1 && range && index <= UINT16_MAX && size == TradeBytes &&
        get32le(signed_bytes.data() + 64) == Trade && (mixed_groups || fixed[range]);
    std::array<uint8_t, CompactBytes> packed;
    const bool compact = batch && group > MaxGroup &&
        (!have_corpus_genesis || !std::memcmp(signed_bytes.data() + 32, corpus_genesis.data(), GenesisBytes)) &&
        compact_trade(signed_bytes.data(), packed);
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
      if (edge) {
        // This correlation token is never part of the signed request or assigned order.
        const uint64_t cookie = submission.first + 1;
        put32le(payload + 16, uint32_t(cookie));
        put32le(payload + 24, uint32_t(cookie >> 32));
      }
      if (batch) {
        std::memcpy(payload, compact ? CompactTag : BatchTag, sizeof(BatchTag));
        if (compact) std::memcpy(payload + BatchHeader, signed_bytes.data() + 32, GenesisBytes);
        // Arrival-mode datagrams carry signed requests and their framing.
        // The leader assigns every position from its own ingress cursor.
        if (!arrival) {
          put32le(payload + 16, range);
          put16le(payload + 20, index);
          put32le(payload + 24, offset);
        }
      } else {
        std::memcpy(payload, SubmitTag, sizeof(SubmitTag));
        if (arrival) put32le(payload + 28, size);
        else std::memcpy(payload + 16, header.data(), header.size());
      }
    }
    Request& request = corpus.requests.emplace_back();
    auto& submission = corpus.submissions.back();
    {
      const uint32_t account = size >= 76 ? get32le(signed_bytes.data() + 72) : 0;
      if (!submission.count) {
        submission.account = account;
      } else if (submission.account != account) {
        if (submission.account != MixedAccounts) corpus.shared_accounts.push_back(submission.account);
        submission.account = MixedAccounts;
        corpus.shared_accounts.push_back(account);
      }
    }
    auto& bytes = submission.datagram;
    if (compact) bytes.insert(bytes.end(), packed.begin(), packed.end());
    else bytes.insert(bytes.end(), signed_bytes.data(), signed_bytes.data() + size);
    SHA256(signed_bytes.data(), size, request.identity.data());
    if (body_replies) {
      members[members_count++] = body_leaf(signed_bytes.data(), size);
      if (members_count == BodyResultRows) finish_group();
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

  static size_t range_count(const Corpus& corpus) {
    return corpus.open ? corpus.open_ranges : corpus.close ? ArrivalMaxRanges : corpus.begins.size() - 1;
  }
  static std::vector<size_t> word_offsets(const Corpus& corpus, bool repair, size_t reply_rows) {
    if (!repair) return {0};
    std::vector<size_t> offsets{0};
    if (corpus.close) {  // every range may be as wide as the widest configured one
      const size_t records_per_word = reply_rows * RepairWordBits;
      for (size_t i = 0; i < ArrivalMaxRanges; ++i)
        offsets.push_back(offsets.back() + (ArrivalMaxWidth + records_per_word - 1) / records_per_word);
      return offsets;
    }
    for (size_t i = 1; i < corpus.begins.size(); ++i) {
      const size_t width = corpus.begins[i] - corpus.begins[i - 1];
      const size_t records_per_word = reply_rows * RepairWordBits;
      offsets.push_back(offsets.back() + (width + records_per_word - 1) / records_per_word);
    }
    return offsets;
  }

  // Each range's first datagram in the per-datagram shift table (as many datagrams as its widest width).
  static std::vector<size_t> frame_offsets(const Corpus& corpus, size_t reply_rows) {
    std::vector<size_t> out{0};
    if (corpus.open) return out;  // no per-frame shift table: an open leader's runs are not whole frames
    for (size_t i = 0; i < range_count(corpus); ++i) {
      const size_t width = corpus.close ? ArrivalMaxWidth : corpus.begins[i + 1] - corpus.begins[i];
      out.push_back(out.back() + (width + reply_rows - 1) / reply_rows);
    }
    return out;
  }

  explicit Progress(const Corpus& corpus, bool repair, ReplyFormat wire_format)
      : format(wire_format), shift_offset(format == ReplyFormat::BodyBound ? BodyApiHeader :
                                          format == ReplyFormat::Prefixed ? PrefixApiHeader : ApiHeader),
        header_bytes(shift_offset + ShiftBytes),
        record_bytes(format == ReplyFormat::BodyBound ? BodyResultBytes :
                     format == ReplyFormat::Prefixed ? PrefixResultBytes :
                     format == ReplyFormat::Compact ? CompactResultBytes : RecordBytes),
        reply_rows(format == ReplyFormat::BodyBound ? BodyResultRows : (1200 - shift_offset) / record_bytes),
        ranges(range_count(corpus)), offsets(word_offsets(corpus, repair, reply_rows)), words(offsets.back()),
        shift_frames(frame_offsets(corpus, reply_rows)), frame_shift(shift_frames.back(), UnseenFrame),
        first_identity(range_count(corpus)), first_known(range_count(corpus)),
        learned_width(range_count(corpus)), learned_start(range_count(corpus)),
        any_identity(range_count(corpus)), any_row(range_count(corpus)), any_known(range_count(corpus)) {}
  const ReplyFormat format;
  // shift_offset: where the shift sits (the format's header before it); header_bytes: where rows begin.
  const size_t shift_offset, header_bytes, record_bytes, reply_rows;
  std::vector<Range> ranges;
  std::vector<size_t> offsets;
  std::vector<RepairWord> words;
  // Every datagram's (shift << 32 | refused rows in it), as first accepted; only the receiver writes it.
  std::vector<size_t> shift_frames;
  std::vector<uint64_t> frame_shift;
  std::atomic<size_t> oldest{0};
  std::atomic<size_t> highest_seen{0};  // Exclusive.
  size_t range_base = UnknownStart;     // open leader: the term-wide k of local range 0 (only the receiver writes it)
  size_t open_highest = 0;              // open leader: the highest local range a reply named, plus one (receiver)
  std::vector<Hash> first_identity;     // Arrival: the request the leader put first in each range.
  std::vector<std::atomic<bool>> first_known;
  // Stage B: a range's width and first position as its replies state them (0: no reply yet).
  std::vector<std::atomic<size_t>> learned_width, learned_start;
  // Stage B repair (tensor/release/docs/transactions.md, "Repair"): one row this client holds per range
  // (its index and request identity) authenticates a probe for that range or the next one, so a range
  // whose first reply datagram was lost, or whose every reply was lost, can still be asked for.
  std::vector<Hash> any_identity;
  std::vector<std::atomic<uint32_t>> any_row;
  std::vector<std::atomic<bool>> any_known;
  std::atomic<uint64_t> last_new_reply{0};
  std::atomic<size_t> answered{0};  // requests with their reply (the receiver's count, for the repair thread)
  std::atomic<bool> finished{false};
};

struct Observations {
  size_t input_gap_probes{}, input_gap_replays{};
  size_t edge_acks{}, edge_ack_eagain{}, edge_duplicate_notices{};
  size_t gro_groups{}, gro_segments{};
  size_t received{}, bootstrap_received{}, received_datagrams{}, duplicates{}, malformed{}, skipped_datagrams{};
  int socket_error{};
};

struct Transmissions {
  size_t sent_datagrams{}, batched_datagrams{}, send_calls{};
  size_t bootstrap_tcp_frames{}, funded_tcp_frames{};
  bootstrap_tcp::Sends funded_tcp{}, opening_tcp{};
  uint64_t bootstrap_tcp_first_send{}, bootstrap_tcp_ready{};
  size_t gso_segments = DefaultGsoSegments;
  uint64_t catchup_rate = 0;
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

bool reply_header(const uint8_t* b, size_t len, const char* tag) {
  return len >= FrameHeader + ApiHeader && len <= PacketMax &&
      b[0] == 2 && !b[1] && b[6] == 2 && !b[7] &&
      get32be(b + 2) == Client && get32be(b + 8) == Leader && get16(b + 12) == 0x800 &&
      b[14] == 0x45 && b[23] == 17 && !get16(b + 20) && get16(b + 16) == len - 14 && !checksum(b + 14) &&
      get32be(b + 26) == Leader && get32be(b + 30) == Client &&
      get16(b + 34) == 9100 && get16(b + 36) == 9100 && get16(b + 38) == len - 34 && !get16(b + 40) &&
      !std::memcmp(b + 42, FragmentTag, sizeof(FragmentTag)) && get32le(b + 90) == len - FrameHeader &&
      !get32le(b + 94) && get32le(b + 98) == len - FrameHeader && !get32le(b + 102) &&
      !std::memcmp(b + FrameHeader, tag, 16);
}

void expand_compact_result(const uint8_t* wire, Result& result) {
  std::memcpy(result.data(), wire, 40);
  result[40] = wire[40];
  result[44] = wire[41];
  result[52] = wire[42];
  result[53] = wire[43];
  std::memcpy(result.data() + 48, wire + 44, 4);
  std::memcpy(result.data() + 56, wire + 48, 12);
  std::memcpy(result.data() + 72, wire + 60, 8);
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

uint64_t identity_key(const uint8_t* identity) {
  uint64_t key = 0;
  for (int i = 0; i < 8; ++i) key = key << 8 | identity[i];
  return key;
}

// Arrival: the request whose signed identity this row names (the position's request if it matches).
Request* arrival_request(Corpus& corpus, size_t guess, const uint8_t* identity) {
  if (guess < corpus.requests.size() && !std::memcmp(corpus.requests[guess].identity.data(), identity, 32))
    return &corpus.requests[guess];
  const uint64_t key = identity_key(identity);
  auto it = std::lower_bound(corpus.by_identity.begin(), corpus.by_identity.end(), std::make_pair(key, size_t(0)));
  for (; it != corpus.by_identity.end() && it->first == key; ++it)
    if (!std::memcmp(corpus.requests[it->second].identity.data(), identity, 32)) return &corpus.requests[it->second];
  return nullptr;
}
// Format 3: the request whose identity starts with these 8 bytes; the position's request when it does.
// Two of the client's requests sharing the prefix make the row ambiguous (nullptr: malformed).
Request* arrival_request_prefix(Corpus& corpus, size_t guess, const uint8_t* prefix) {
  if (guess < corpus.requests.size() && !std::memcmp(corpus.requests[guess].identity.data(), prefix, 8))
    return &corpus.requests[guess];
  const uint64_t key = identity_key(prefix);
  auto it = std::lower_bound(corpus.by_identity.begin(), corpus.by_identity.end(), std::make_pair(key, size_t(0)));
  if (it == corpus.by_identity.end() || it->first != key) return nullptr;
  for (auto other = std::next(it); other != corpus.by_identity.end() && other->first == key; ++other)
    if (!corpus.edge || corpus.requests[other->second].identity != corpus.requests[it->second].identity)
      return nullptr;
  return &corpus.requests[it->second];
}


void index_edge_duplicates(Corpus& corpus, bool prefixed) {
  for (auto first = corpus.by_identity.begin(); first != corpus.by_identity.end();) {
    auto last = std::next(first);
    while (last != corpus.by_identity.end() && last->first == first->first) ++last;
    if (std::next(first) != last) {
      std::map<Hash, std::vector<size_t>> groups;
      for (auto it = first; it != last; ++it)
        groups[corpus.requests[it->second].identity].push_back(it->second);
      if (prefixed && groups.size() != 1)
        throw std::runtime_error("edge reply prefix names multiple signed identities");
      for (auto& item : groups) {
        auto& occurrences = item.second;
        if (occurrences.size() == 1) continue;
        if (corpus.duplicate_group_by_request.empty())
          corpus.duplicate_group_by_request.resize(corpus.requests.size(), NoDuplicateGroup);
        for (size_t index : occurrences)
          corpus.duplicate_group_by_request[index] = corpus.duplicate_groups.size();
        corpus.duplicate_groups.emplace_back();
        corpus.duplicate_groups.back().occurrences = std::move(occurrences);
      }
    }
    first = last;
  }
}

void correlate_edge_duplicates(Corpus& corpus) {
  for (const auto& group : corpus.duplicate_groups) {
    if (group.archive.size() + group.denied != group.occurrences.size()) continue;
    auto row = group.archive.begin();
    for (size_t index : group.occurrences) {
      auto& request = corpus.requests[index];
      if (request.denied_at) continue;
      request.result = row->second.result;
      request.received = row->second.received;
      ++row;
    }
  }
}

// A range's width: the corpus schedule's, or (stage B) the one its replies stated; 0 when unknown.
size_t range_width(const Corpus& corpus, const Progress& progress, size_t k) {
  if (corpus.close) return progress.learned_width[k].load(std::memory_order_acquire);
  return corpus.begins[k + 1] - corpus.begins[k];
}

struct EdgeAckChannel {
  int fd;
  sockaddr_in peer;
};

void ack_edge_denial(const EdgeAckChannel& channel, uint64_t sequence, uint64_t cookie,
                     const Hash& identity, Observations& stats) {
  Submission ack;
  ack.datagram.resize(FrameHeader + EdgeAckBytes);
  auto* payload = ack.datagram.data() + FrameHeader;
  std::memcpy(payload, EdgeAckTag, sizeof EdgeAckTag);
  put32le(payload + 16, uint32_t(sequence));
  put32le(payload + 20, uint32_t(sequence >> 32));
  put32le(payload + 24, uint32_t(cookie));
  put32le(payload + 28, uint32_t(cookie >> 32));
  std::memcpy(payload + 32, identity.data(), identity.size());
  const auto id = ingress_gap_id(payload, EdgeAckBytes);
  wrap(ack, id);
  std::memcpy(ack.datagram.data() + 58, id.data(), id.size());
  ssize_t sent;
  do {
    sent = sendto(channel.fd, ack.datagram.data(), ack.datagram.size(), MSG_DONTWAIT,
                  reinterpret_cast<const sockaddr*>(&channel.peer), sizeof(channel.peer));
  } while (sent < 0 && errno == EINTR);
  if (sent == ssize_t(ack.datagram.size())) ++stats.edge_acks;
  else if (sent < 0 && (errno == EAGAIN || errno == ENOBUFS)) ++stats.edge_ack_eagain;
  else if (sent < 0 && errno != ECONNREFUSED) stats.socket_error = errno;
  else if (sent >= 0) stats.socket_error = EIO;
}

// The range ring's refusal (TC/api-busy/v1, core_b_external_api_source.cuh transmit_busy): the leader dropped one
// of our datagrams (the open range had no room yet) and names its fragment identity. The datagram is sent again
// BusyRetryNs later by the BUSY resender (busy_resend); the receiver only queues it. Unknown identities are ignored.
constexpr char BusyTag[16] = "TC/api-busy/v1";
constexpr uint32_t BusyCode = 18;
constexpr uint64_t BusyRetryNs = 1000000;
struct BusyResends {
  std::mutex lock;
  std::deque<std::pair<uint64_t, size_t>> due;  // (time, submission index)
  std::unordered_map<std::string, size_t> by_id;  // a submission's fragment identity -> its index
  std::atomic<uint64_t> received{}, resent{}, unknown{};
};
BusyResends busy_resends;

void index_busy_identities(const Corpus& corpus) {
  busy_resends.by_id.reserve(corpus.submissions.size());
  for (size_t i = 0; i < corpus.submissions.size(); ++i) {
    const auto& d = corpus.submissions[i].datagram;
    if (d.size() >= FrameHeader) busy_resends.by_id.emplace(std::string(reinterpret_cast<const char*>(d.data() + 58), 32), i);
  }
}

void busy_resend(int fd, const Corpus& corpus, const Progress& progress) {
  while (!progress.finished.load(std::memory_order_relaxed)) {
    std::pair<uint64_t, size_t> next{0, 0};
    {
      std::lock_guard<std::mutex> guard(busy_resends.lock);
      if (!busy_resends.due.empty() && busy_resends.due.front().first <= now()) {
        next = busy_resends.due.front();
        busy_resends.due.pop_front();
      }
    }
    if (!next.first) { sleep_until(now() + 200000); continue; }
    const auto& datagram = corpus.submissions[next.second].datagram;
    ssize_t sent;
    do { sent = send(fd, datagram.data(), datagram.size(), MSG_DONTWAIT); } while (sent < 0 && errno == EINTR);
    if (sent == ssize_t(datagram.size())) busy_resends.resent.fetch_add(1, std::memory_order_relaxed);
    else {  // a full socket buffer: try again a little later
      std::lock_guard<std::mutex> guard(busy_resends.lock);
      busy_resends.due.emplace_back(now() + BusyRetryNs, next.second);
    }
  }
}

void receive_reply(Corpus& corpus, const uint8_t* bytes, size_t len, uint64_t timestamp,
                   Observations& stats, Progress& progress, int gap_fd,
                   const EdgeAckChannel* ack_channel) {
  if (len >= FrameHeader + 64 && !std::memcmp(bytes + FrameHeader, BusyTag, 16)) {
    --stats.received_datagrams;
    if (get32le(bytes + FrameHeader + 16) != BusyCode) { ++stats.malformed; return; }
    busy_resends.received.fetch_add(1, std::memory_order_relaxed);
    const auto at = busy_resends.by_id.find(std::string(reinterpret_cast<const char*>(bytes + FrameHeader + 24), 32));
    if (at == busy_resends.by_id.end()) { busy_resends.unknown.fetch_add(1, std::memory_order_relaxed); return; }
    std::lock_guard<std::mutex> guard(busy_resends.lock);
    busy_resends.due.emplace_back(now() + BusyRetryNs, at->second);
    return;
  }
  if (gap_fd >= 0 && len >= FrameHeader + ApiHeader &&
      !std::memcmp(bytes + FrameHeader, IngressGapUnionTag, 16)) {
    --stats.received_datagrams;
    receive_ingress_gap(gap_fd, corpus, bytes, len, stats, progress);
    return;
  }
  const char* denial_tag = ack_channel ? EdgeReliableTag : EdgeDenialTag;
  if (corpus.edge && len >= FrameHeader + 16 &&
      !std::memcmp(bytes + FrameHeader, denial_tag, 16)) {
    const auto* payload = bytes + FrameHeader;
    const size_t payload_bytes = EdgeDenialBytes + (ack_channel ? 8 : 0);
    if (len != FrameHeader + payload_bytes || !reply_header(bytes, len, denial_tag) ||
        get32le(payload + 16) != BadSignature ||
        std::memcmp(bytes + 58, ingress_gap_id(payload, payload_bytes).data(), 32) ||
        (ack_channel && !get64le(payload + 60))) {
      ++stats.malformed;
      return;
    }
    const uint64_t cookie = get64le(payload + 20);
    if (cookie <= corpus.begins[1] || cookie > corpus.requests.size()) { ++stats.malformed; return; }
    auto& request = corpus.requests[cookie - 1];
    if (std::memcmp(request.identity.data(), payload + 28, 32) || request.received) {
      ++stats.malformed;
      return;
    }
    if (request.denied_at) {
      if (ack_channel) ++stats.edge_duplicate_notices;
      else ++stats.duplicates;
    } else {
      const size_t duplicate_group = corpus.duplicate_group(cookie - 1);
      if (duplicate_group != NoDuplicateGroup) {
        auto& group = corpus.duplicate_groups[duplicate_group];
        if (group.denied + group.archive.size() == group.occurrences.size()) { ++stats.malformed; return; }
        ++group.denied;
      }
      request.denied_at = timestamp;
      ++stats.received;
      progress.answered.fetch_add(1, std::memory_order_relaxed);
    }
    if (ack_channel) ack_edge_denial(*ack_channel, get64le(payload + 60), cookie, request.identity, stats);
    return;
  }
  // A production leader's result certificates (TC/api-cert/v1) and row proofs (TC/api-proof/v1, v2) come beside the
  // replies; this bench client checks neither (the gateway and l1_client.py do): skipped, not counted malformed.
  if (len >= FrameHeader + 16 && (!std::memcmp(bytes + FrameHeader, "TC/api-cert/v1\0\0", 16) ||
                                  !std::memcmp(bytes + FrameHeader, "TC/api-proof/v1\0", 16) ||
                                  !std::memcmp(bytes + FrameHeader, "TC/api-proof/v2\0", 16))) {
    --stats.received_datagrams;
    ++stats.skipped_datagrams;
    return;
  }
  const bool grouped = progress.format == ReplyFormat::BodyBound;
  const bool prefixed = progress.format == ReplyFormat::Prefixed;
  const char* tag = grouped ? BodyResponseTag : prefixed ? PrefixResponseTag :
                    progress.format == ReplyFormat::Compact ? CompactResponseTag : ResponseTag;
  if (!reply_header(bytes, len, tag)) { ++stats.malformed; return; }
  const uint8_t* payload = bytes + FrameHeader;
  uint32_t range = get32le(payload + 16);
  const uint32_t first = get32le(payload + 20), count = get32le(payload + 24);
  if (corpus.open) {
    // The term-wide k to a local range: the base is the first reply's k less the slack (replies leave in k's order,
    // so a later reply names an earlier range only by a little).
    if (progress.range_base == UnknownStart) progress.range_base = range > corpus.open_slack ? range - corpus.open_slack : 0;
    if (range < progress.range_base) { ++stats.malformed; return; }
    range -= uint32_t(progress.range_base);
    if (range < progress.ranges.size()) progress.open_highest = std::max(progress.open_highest, size_t(range) + 1);
  }
  const uint32_t stated = get32le(payload + 28);  // stage B: the range's width; otherwise zero
  if (range >= progress.ranges.size() || !count || (corpus.close ? !stated || stated > ArrivalMaxWidth : stated != 0) ||
      count > progress.reply_rows || len != FrameHeader + progress.header_bytes + uint64_t(count) * progress.record_bytes) { ++stats.malformed; return; }
  size_t start = corpus.close ? 0 : corpus.begins[range], width = corpus.close ? stated : corpus.begins[range + 1] - start;
  if (prefixed && !corpus.close && get64le(payload + ApiHeader) != start) { ++stats.malformed; return; }
  const uint32_t shift = get32le(payload + progress.shift_offset);
  const auto row_at = [&](size_t i) { return payload + progress.header_bytes + i * progress.record_bytes; };
  // A row's admission code as the wire puts it (applied 0, a refusal its nonzero code).
  const auto admission_at = [&](const uint8_t* row) -> uint32_t {
    return progress.format == ReplyFormat::Full ? get32le(row + 40) : progress.format == ReplyFormat::Compact ? row[40] :
           row[prefixed ? 8 : 0];
  };
  if (corpus.close) {
    // A range's first slot: format 3 states it; formats 0 and 1 give it through the first applied row's position
    // (its slot + 1 - shift - refused rows before it). A datagram of refusals only names no position. Every reply
    // of a range must state the same width and, where it gives one, the same start.
    size_t learned = UnknownStart;
    if (prefixed) {
      learned = get64le(payload + ApiHeader);
    } else {
      uint64_t refused = shift;
      for (size_t i = 0; i < count; ++i) {
        const uint8_t* row = row_at(i);
        if (admission_at(row)) { ++refused; continue; }
        const uint64_t position = get64le(row + 32);
        if (position + refused < uint64_t(first) + i + 1) { ++stats.malformed; return; }
        learned = position + refused - first - i - 1;
        break;
      }
    }
    const size_t known_width = progress.learned_width[range].load(std::memory_order_relaxed);
    if (known_width) {
      const size_t known_start = progress.learned_start[range].load(std::memory_order_relaxed);
      if (known_width != width || (learned != UnknownStart && known_start != UnknownStart && known_start != learned)) {
        ++stats.malformed;
        return;
      }
      if (learned == UnknownStart) learned = known_start;
      else if (known_start == UnknownStart) progress.learned_start[range].store(learned, std::memory_order_relaxed);
    } else {
      progress.learned_start[range].store(learned, std::memory_order_relaxed);
      progress.learned_width[range].store(width, std::memory_order_release);
    }
    start = learned;
  }
  if (first >= width || count > width - first) { ++stats.malformed; return; }
  const bool repair = !progress.words.empty();
  if ((repair || grouped) &&
      (first % progress.reply_rows || count != std::min(progress.reply_rows, width - first))) {
    ++stats.malformed;
    return;
  }
  if (grouped) {
    const auto& root = corpus.body_reply_roots[corpus.body_reply_ranges[range] + first / BodyResultRows];
    bool bound = !std::memcmp(root.data(), payload + ApiHeader, root.size());
#if TC_REFUSAL_CLIENT_MUTANT_BINDING  // broken client: a datagram holding a refusal is not checked against the body
    for (size_t i = 0; i < count; ++i) bound = bound || admission_at(row_at(i));
#endif
    if (!bound) {
      ++stats.malformed;
      return;
    }
  }
  auto& state = progress.ranges[range];
  const auto before = state.received;
  const auto malformed_before = stats.malformed;
  const bool slots_known = start != UnknownStart;  // stage B, refusals only and no start yet: no slot to name
  if (!slots_known) start = 0;
  uint32_t refused_rows = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto* record = row_at(i);
    const uint32_t wire_admission = admission_at(record);
    const uint64_t slot = start + first + i + 1;   // the request's slot (1-based) in the agreed order
    const uint64_t refused_before = uint64_t(shift) + refused_rows;
    if (wire_admission) ++refused_rows;
    Result expanded{};
    if (progress.format == ReplyFormat::Compact) {
      expand_compact_result(record, expanded);
      record = expanded.data();
    }
    Request* chosen = &corpus.requests[std::min(start + first + i, corpus.requests.size() - 1)];
    if (prefixed && !corpus.arrival && std::memcmp(chosen->identity.data(), record, 8)) { ++stats.malformed; continue; }
    if (corpus.arrival) {
      // The row's request is found by identity (format 3: by its 8-byte prefix); its position is checked below.
      chosen = prefixed ? arrival_request_prefix(corpus, start + first + i, record)
                        : arrival_request(corpus, start + first + i, record);
      if (!chosen) { ++stats.malformed; continue; }
      if (first + i == 0 && !progress.first_known[range].load(std::memory_order_relaxed)) {
        progress.first_identity[range] = chosen->identity;
        progress.first_known[range].store(true, std::memory_order_release);
      }
      if (!progress.any_known[range].load(std::memory_order_relaxed)) {
        progress.any_identity[range] = chosen->identity;
        progress.any_row[range].store(uint32_t(first + i), std::memory_order_relaxed);
        progress.any_known[range].store(true, std::memory_order_release);
      }
    }
    auto& request = *chosen;
    const uint64_t position = slots_known && slot > refused_before ? slot - refused_before : 0;
    if (grouped || prefixed) {
      expand_body_result(record + (prefixed ? 8 : 0), request.identity, wire_admission ? 0 : position, expanded);
      record = expanded.data();
    }
    // Applied (admission 0): its execution position, its outcome. Refused: its code (1..15) and no execution
    // field at all (no position, kind, control, status, reason, fills, filled, rested or notional), bound to
    // its request exactly as an applied row is (identity, or the body group root checked above).
    const uint32_t admission = get32le(record + 40);
    bool valid = !std::memcmp(record, request.identity.data(), request.identity.size()) && !record[54] && !record[55] &&
                 !get32le(record + 68);
#if TC_REFUSAL_CLIENT_MUTANT_BINDING  // broken client (fix-refusal selftest): a refusal is not bound to its request
    if (admission) valid = !record[54] && !record[55] && !get32le(record + 68);
#endif
    if (!admission) {
      valid = valid && position && get64le(record + 32) == position;
    } else {
      valid = valid && admission <= LastAdmission && (!slots_known || slot > refused_before);
#ifndef TC_REFUSAL_CLIENT_MUTANT_FIELDS  // broken client (fix-refusal selftest): a refusal may carry an outcome
      valid = valid && std::all_of(record + 32, record + 40, [](uint8_t b) { return !b; }) &&
              std::all_of(record + 44, record + RecordBytes, [](uint8_t b) { return !b; });
#endif
    }
    const size_t duplicate_group = corpus.duplicate_group(chosen - corpus.requests.data());
    if (valid && duplicate_group != NoDuplicateGroup) {
      // A compact archive slot cannot name a cookie after compaction. Bind repairs to
      // the slot now and assign the remaining cookies once the full partition is known.
      auto& group = corpus.duplicate_groups[duplicate_group];
      const auto slot_key = std::make_pair(range, uint32_t(first + i));
      const auto kept = group.archive.find(slot_key);
      if (kept != group.archive.end()) {
        if (std::memcmp(record, kept->second.result.data(), RecordBytes)) ++stats.malformed;
        else ++stats.duplicates;
        continue;
      }
      if (group.archive.size() + group.denied == group.occurrences.size()) {
        ++stats.malformed;
        continue;
      }
      auto& archived = group.archive[slot_key];
      archived.received = timestamp;
      std::memcpy(archived.result.data(), record, RecordBytes);
      ++stats.received;
      progress.answered.fetch_add(1, std::memory_order_relaxed);
      ++state.received;
      if (!range) ++stats.bootstrap_received;
    } else if (!valid || request.denied_at) {
      ++stats.malformed;
    } else if (request.received) {
      if (std::memcmp(record, request.result.data(), RecordBytes)) ++stats.malformed;
      else ++stats.duplicates;
    } else {
      request.received = timestamp;
      std::memcpy(request.result.data(), record, RecordBytes);
      ++stats.received;
      progress.answered.fetch_add(1, std::memory_order_relaxed);
      ++state.received;
      if (!range) ++stats.bootstrap_received;
    }
  }
  // Replies are aligned, one shift a frame (an open leader's are per-client runs: neither holds).
  if (!corpus.open && stats.malformed == malformed_before && first % progress.reply_rows) ++stats.malformed;
  if (!corpus.open && stats.malformed == malformed_before) {
    // The datagram's shift, for the end-of-run chain check; a copy (repair) must state the same.
    auto& kept = progress.frame_shift[progress.shift_frames[range] + first / progress.reply_rows];
    const uint64_t value = uint64_t(shift) << 32 | refused_rows;
    if (kept == UnseenFrame) kept = value;
    else if (kept != value) ++stats.malformed;
  }
  if (repair && stats.malformed == malformed_before) {
    const size_t frame = first / progress.reply_rows;
    progress.words[progress.offsets[range] + frame / RepairWordBits].received.fetch_or(
        uint32_t(1) << (frame % RepairWordBits), std::memory_order_relaxed);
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
    do { ++oldest; } while (oldest < progress.ranges.size() && range_width(corpus, progress, oldest) &&
        progress.ranges[oldest].received == range_width(corpus, progress, oldest));
    progress.oldest.store(oldest, std::memory_order_relaxed);
  }
}

// Linux returns the original UDP payload size in a UDP_GRO ancillary int.
void receive_group(Corpus& corpus, const uint8_t* bytes, mmsghdr& message, uint64_t stamp,
                   Observations& stats, Progress& progress, int gap_fd, const EdgeAckChannel* ack_channel) {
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
    receive_reply(corpus, bytes + offset, std::min(segment, length - offset), stamp, stats, progress, gap_fd, ack_channel);
  }
}

void receive(int fd, Corpus& corpus, uint64_t deadline, const std::atomic<bool>& failed,
             Observations& stats, Progress& progress, const EdgeAckChannel* ack_channel) {
  const char* setting = std::getenv("TC_API_CLIENT_GRO");
  const bool gro = setting && !std::strcmp(setting, "1");
  const char* gap = std::getenv("TC_API_CLIENT_INPUT_GAP");
  // TC_API_CLIENT_BUSY_RX=1 reads the socket in a busy loop
  // instead of sleeping in poll() between bursts, so a reply burst is drained as it lands.
  const char* busy_setting = std::getenv("TC_API_CLIENT_BUSY_RX");
  const bool busy = busy_setting && !std::strcmp(busy_setting, "1");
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
  while (stats.received < corpus.requests.size() && !stats.socket_error && !failed.load(std::memory_order_relaxed) && now() < deadline) {
    if (!busy) {
      pollfd watch{fd, POLLIN, 0};
      const int ready = poll(&watch, 1, 25);
      if (ready < 0 && errno == EINTR) continue;
      if (ready < 0) { stats.socket_error = errno; return; }
      if (!ready) continue;
    }
    if (gro) for (auto& m : messages) m.msg_hdr.msg_controllen = sizeof(Ancillary);
    const int n = recvmmsg(fd, messages.data(), messages.size(), MSG_DONTWAIT, nullptr);
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (n < 0) { stats.socket_error = errno; return; }
    if (!gro) stats.received_datagrams += n;
    const uint64_t stamp = now();
    for (int i = 0; i < n; ++i) {
      if (gro) receive_group(corpus, groups.data() + i * GroupBytes, messages[i], stamp, stats, progress, gap_fd, ack_channel);
      else if (messages[i].msg_hdr.msg_flags & MSG_TRUNC) ++stats.malformed;
      else receive_reply(corpus, packets[i].data(), messages[i].msg_len, stamp, stats, progress, gap_fd, ack_channel);
    }
  }
}

// TC_API_BENCH_SEND_THREADS=N (bench only; default 1, the single sender below): the funded datagrams are sent by N
// threads, each the datagrams of the accounts with account % N its own, in corpus order, on the same schedule and the
// same socket. One account's requests keep their order (one thread sends them); different accounts' interleave as
// independent senders' would (the leader orders by arrival either way). The bootstrap is sent and awaited first, by
// the single sender. Plain UDP only (no GSO, no TCP). A grouped datagram carrying several accounts' requests (the
// corpora group some trades: 192 of F100L's 1,051,262 funded datagrams) goes to thread 0, and so does every request
// of every account any such datagram carries, so each account is still sent by one thread, in order.
// The chain-speed bench's 300k-450k rungs ran a sender of this kind (account-sharded, sendmmsg).
unsigned send_threads() {
  const char* v = std::getenv("TC_API_BENCH_SEND_THREADS");
  const unsigned n = v && *v ? unsigned(std::stoul(v)) : 1;
  if (!n || n > 64) throw std::runtime_error("TC_API_BENCH_SEND_THREADS: 1..64");
  return n;
}

int send_shard(int fd, Corpus& corpus, const OfferSchedule& offer, uint64_t origin, uint64_t deadline,
               uint64_t spin_ns, uint64_t catchup_rate, unsigned shards, const std::vector<size_t>& mine,
               Transmissions& stats, Progress& progress, std::vector<std::atomic<size_t>>& left) {
  std::array<iovec, Burst> payloads{};
  std::array<mmsghdr, Burst> messages{};
  for (size_t i = 0; i < messages.size(); ++i) {
    messages[i].msg_hdr.msg_iov = &payloads[i];
    messages[i].msg_hdr.msg_iovlen = 1;
  }
  uint64_t earliest = 0;
  for (size_t k = 0; k < mine.size();) {
    const auto& first = corpus.submissions[mine[k]];
    // One call: this thread's next datagrams within the stretch of the schedule a single sender's call covers,
    // times the threads (so the threads' calls together cover what one sender's would).
    const size_t limit = first.first + Burst * shards;
    size_t count = 0;
    while (k + count < mine.size() && count < Burst) {
      auto& packet = corpus.submissions[mine[k + count]];
      if (count && packet.first + packet.count > limit) break;
      payloads[count++] = {packet.datagram.data(), packet.datagram.size()};
    }
    const uint64_t due = origin + offer.offset(first.first);
    const uint64_t stamp = pace_until(std::max(due, earliest), spin_ns);
    if (stamp >= deadline) return ETIMEDOUT;
    const int accepted = sendmmsg(fd, messages.data(), unsigned(count), MSG_DONTWAIT);
    if (accepted < 0 && (errno == EAGAIN || errno == EINTR)) continue;
    if (accepted < 0) return errno;
    if (!accepted) return EIO;
    for (int i = 0; i < accepted; ++i) {
      const auto& packet = corpus.submissions[mine[k + size_t(i)]];
      ++stats.sent_datagrams;
      if (packet.count > 1) ++stats.batched_datagrams;
      for (size_t r = packet.first; r < packet.first + packet.count; ++r) {
        auto& req = corpus.requests[r];
        req.sent = stamp;
        req.expected = origin + offer.offset(r);
      }
      // A range counts as submitted once every thread has sent its part of it.
      if (left[packet.range].fetch_sub(1, std::memory_order_acq_rel) == 1)
        progress.ranges[packet.range].submitted.store(stamp, std::memory_order_relaxed);
    }
    if (catchup_rate) {
      const auto& last = corpus.submissions[mine[k + size_t(accepted) - 1]];
      const auto duration = (last.first + last.count - first.first) * Second;
      earliest = stamp + duration / catchup_rate + (duration % catchup_rate != 0);
    }
    k += size_t(accepted);
  }
  return 0;
}

int send_requests_single(int fd, Corpus& corpus, const OfferSchedule& offer, uint64_t origin, uint64_t deadline,
                         bool wait_bootstrap, uint64_t spin_ns, Transmissions& stats, Progress& progress,
                         int bootstrap_fd, bootstrap_tcp::Clock::time_point bootstrap_deadline, bool reliable_ingress,
                         size_t stop = std::numeric_limits<size_t>::max());

int send_requests(int fd, Corpus& corpus, const OfferSchedule& offer, uint64_t origin, uint64_t deadline,
                  bool wait_bootstrap, uint64_t spin_ns, Transmissions& stats, Progress& progress,
                  int bootstrap_fd, bootstrap_tcp::Clock::time_point bootstrap_deadline, bool reliable_ingress) {
  const unsigned shards = send_threads();
  if (shards == 1)
    return send_requests_single(fd, corpus, offer, origin, deadline, wait_bootstrap, spin_ns, stats, progress,
                                bootstrap_fd, bootstrap_deadline, reliable_ingress);
  if (stats.gso || bootstrap_fd >= 0 || reliable_ingress || corpus.submission_begins.size() < 3)
    throw std::runtime_error("TC_API_BENCH_SEND_THREADS > 1: plain UDP (TC_API_BENCH_GSO=0, no TCP) and a funded stream");
  const size_t funded_from = corpus.submission_begins[1], bootstrap = corpus.begins[1];
  std::vector<std::vector<size_t>> shard(shards);
  std::vector<std::atomic<size_t>> left(corpus.begins.size());
  const std::unordered_set<uint32_t> pinned(corpus.shared_accounts.begin(), corpus.shared_accounts.end());
  for (size_t i = funded_from; i < corpus.submissions.size(); ++i) {
    const auto& packet = corpus.submissions[i];
    const bool together = packet.account == MixedAccounts || pinned.count(packet.account);
    shard[together ? 0 : packet.account % shards].push_back(i);
    left[packet.range].fetch_add(1, std::memory_order_relaxed);
  }
  // The bootstrap: the single sender, then (as it does at the first funded datagram) the wait for its commit.
  if (const int error = send_requests_single(fd, corpus, offer, origin, deadline, wait_bootstrap, spin_ns, stats,
                                             progress, bootstrap_fd, bootstrap_deadline, reliable_ingress, funded_from))
    return error;
  if (wait_bootstrap) {
    while (!progress.oldest.load(std::memory_order_relaxed)) {
      const auto time = now();
      if (time >= deadline || progress.finished.load(std::memory_order_relaxed)) return ETIMEDOUT;
      sleep_until(std::min(deadline, time + 100000));
    }
    origin = now() - offer.offset(bootstrap);
  }
  std::vector<Transmissions> part(shards, stats);
  std::vector<int> errors(shards, 0);
  std::vector<std::thread> senders;
  for (unsigned t = 0; t < shards; ++t) {
    part[t].sent_datagrams = part[t].batched_datagrams = part[t].send_calls = 0;
    senders.emplace_back([&, t] {
      errors[t] = send_shard(fd, corpus, offer, origin, deadline, spin_ns, stats.catchup_rate, shards, shard[t],
                             part[t], progress, left);
    });
  }
  for (auto& sender : senders) sender.join();
  for (unsigned t = 0; t < shards; ++t) {
    stats.sent_datagrams += part[t].sent_datagrams;
    stats.batched_datagrams += part[t].batched_datagrams;
  }
  for (int error : errors) if (error) return error;
  return 0;
}

int send_requests_single(int fd, Corpus& corpus, const OfferSchedule& offer, uint64_t origin, uint64_t deadline,
                         bool wait_bootstrap, uint64_t spin_ns, Transmissions& stats, Progress& progress,
                         int bootstrap_fd, bootstrap_tcp::Clock::time_point bootstrap_deadline, bool reliable_ingress,
                         size_t stop) {
  std::array<iovec, std::max(Burst, MaxGsoSegments)> payloads{};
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
  uint64_t earliest = 0;
  const size_t bootstrap = corpus.begins[1];
  // Pace UDP bootstrap grants so 1 KB Falcon datagrams do not overflow a small
  // container SO_RCVBUF; origin resets below once bootstrap commits.
  uint64_t bootstrap_rate = 5000;
  if (const char* cap = std::getenv("TC_API_BENCH_BOOTSTRAP_RATE")) {
    bootstrap_rate = std::stoull(cap);
  }
  const uint64_t effective_bootstrap_rate =
      (wait_bootstrap && bootstrap_fd < 0 && bootstrap_rate && bootstrap_rate < offer.rate) ? bootstrap_rate : 0;
  // The paced bootstrap starts when its first datagram leaves, not at `origin`: the client fixes `origin` before it
  // indexes its datagrams (index_busy_identities), which takes long enough on a large corpus (F100L's 1,051,262)
  // that the whole bootstrap was due at once and left at the catch-up rate (TC_API_BENCH_CATCHUP_RATE, 1.65M/s): 2,880
  // datagrams in about 2 ms into one leader socket, which a box without CAP_NET_ADMIN holds 184 of. Card runs
  // 12101704, 12101923c and 12102021d lost bootstraps that way, main's validators and host idle's alike.
  uint64_t bootstrap_origin = 0;
  while (next < std::min(stop, corpus.submissions.size())) {
    const auto& first = corpus.submissions[next];
    if (wait_bootstrap && first.first == bootstrap && !stats.bootstrap_tcp_ready) {
      if (bootstrap_fd >= 0 && !reliable_ingress)
        if (const int error = bootstrap_tcp::finish_sender(bootstrap_fd, bootstrap_deadline)) return error;
      while (!progress.oldest.load(std::memory_order_relaxed)) {
        const auto time = now();
        if (time >= deadline || progress.finished.load(std::memory_order_relaxed)) return ETIMEDOUT;
        sleep_until(std::min(deadline, time + 100000));
      }
      const auto ready = now();
      if (bootstrap_fd >= 0) stats.bootstrap_tcp_ready = ready;
      origin = ready - offer.offset(bootstrap);
    }
    const size_t limit = first.first + Burst;
    const bool startup = bootstrap_fd >= 0 && first.first < bootstrap;
    const bool gso = stats.gso && !startup && !reliable_ingress;
    const bool grouped = gso || (reliable_ingress && !startup);
    size_t count = 0;
    while (next + count < std::min(stop, corpus.submissions.size())) {
      auto& packet = corpus.submissions[next + count];
      if (grouped) {
        if (count == stats.gso_segments || packet.range != first.range || packet.datagram.size() > first.datagram.size()) break;
      } else if (packet.first + packet.count > limit || (first.first < bootstrap && packet.first >= bootstrap)) break;
      payloads[count++] = {packet.datagram.data(), packet.datagram.size()};
      // UDP_SEGMENT allows only the last datagram to be shorter than the stride.
      if (stats.gso && packet.datagram.size() < first.datagram.size()) break;
    }
    size_t due_order = first.first;
    if (grouped) {
      const auto& last = corpus.submissions[next + count - 1];
      due_order = last.first + last.count - 1;
    }
    if (gso) {
      const uint16_t stride = first.datagram.size();
      std::memcpy(CMSG_DATA(option), &stride, sizeof stride);
      segmented.msg_iovlen = count;
      segmented.msg_controllen = count > 1 ? sizeof(control) : 0;
    }
    const bool paced_bootstrap = first.first < bootstrap && effective_bootstrap_rate;
    if (paced_bootstrap && !bootstrap_origin) bootstrap_origin = now() - due_order * Second / effective_bootstrap_rate;
    const uint64_t due = paced_bootstrap ? bootstrap_origin + due_order * Second / effective_bootstrap_rate
                                         : origin + offer.offset(due_order);
    const uint64_t stamp = pace_until(std::max(due, earliest), spin_ns);
    if (stamp >= deadline) return ETIMEDOUT;
    int accepted;
    if (reliable_ingress) {
      if (startup && !stats.bootstrap_tcp_first_send) stats.bootstrap_tcp_first_send = stamp;
      auto& counters = startup ? stats.opening_tcp : stats.funded_tcp;
      const int error = bootstrap_tcp::send_frames<MaxGsoSegments>(bootstrap_fd, count, [&](size_t i) -> const auto& {
        return corpus.submissions[next + i].datagram;
      }, bootstrap_deadline, counters);
      if (error) return error;
      auto& frames = startup ? stats.bootstrap_tcp_frames : stats.funded_tcp_frames;
      frames += count;
      accepted = int(count);
    } else if (startup) {
      if (!stats.bootstrap_tcp_first_send) stats.bootstrap_tcp_first_send = stamp;
      for (size_t i = 0; i < count; ++i) {
        const auto& packet = corpus.submissions[next + i].datagram;
        if (const int error = bootstrap_tcp::send_frame(bootstrap_fd, packet.data(), packet.size(), bootstrap_deadline))
          return error;
        ++stats.bootstrap_tcp_frames;
      }
      accepted = int(count);
    } else if (gso) {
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
    if (stats.catchup_rate) {
      const auto& last = corpus.submissions[next + size_t(accepted) - 1];
      const auto duration = (last.first + last.count - first.first) * Second;
      earliest = (reliable_ingress ? now() : stamp) + duration / stats.catchup_rate + (duration % stats.catchup_rate != 0);
    }
    next += accepted;
  }
  return reliable_ingress ? bootstrap_tcp::finish_sender(bootstrap_fd, bootstrap_deadline) : 0;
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
      // Stage B: submissions follow the corpus schedule, not the leader's ranges; a range is probed
      // only once a reply stated its width (then by its last reply's time).
      // Section 14: a range none of whose replies arrived is still probed once a later range answered
      // (it exists) or, at the tail, while requests are unanswered; its width is then asked as a word.
      const bool known_width = range_width(corpus, progress, k) != 0;
      const bool tail = corpus.close && k == oldest && k + 1 >= highest &&
                        progress.answered.load(std::memory_order_relaxed) < corpus.requests.size();
      const auto submitted = corpus.close ? uint64_t(known_width || k + 1 < highest || tail)
                                          : range.submitted.load(std::memory_order_relaxed);
      const auto seen = range.last_reply.load(std::memory_order_relaxed);
      if (!submitted || time < last_probe[k] + delay) continue;
      // A later reply proves this range has already been queued. An unseen
      // frontier might still be awaiting input repair, ordering or execution.
      const bool later_reply = k + 1 < highest;
      const bool unseen_frontier = !seen && !later_reply;
      if (unseen_frontier) {
        // Stage B: the sender stamps the corpus schedule's ranges, not the leader's (section 14).
        const auto& last_scheduled = corpus.close ? progress.ranges[corpus.begins.size() - 2] : progress.ranges.back();
        const auto end_submitted = last_scheduled.submitted.load(std::memory_order_relaxed);
        const auto latest_reply = progress.last_new_reply.load(std::memory_order_relaxed);
        const auto interval = std::min(2 * Second, grace << std::min<size_t>(unseen_probes[k], 3));
        if ((k && !end_submitted) || time < std::max({submitted, end_submitted, latest_reply}) + grace ||
            (last_probe[k] && time < last_probe[k] + interval)) continue;
      } else if (time < (seen ? seen : submitted) + (later_reply ? delay / 4 : delay)) {
        continue;
      }
      const size_t width = range_width(corpus, progress, k);
      // Stage B: with no reply of this range yet its width is not known: ask for the first word (the
      // leader clips the mask to the range's frames); its replies then state the width.
      const size_t frames = width ? (width + progress.reply_rows - 1) / progress.reply_rows : RepairWordBits;
      for (size_t first = 0; first < frames && probes < RepairProbeBudget; first += RepairWordBits) {
        auto& word = progress.words[progress.offsets[k] + first / RepairWordBits];
        const uint32_t valid = UINT32_MAX >> (RepairWordBits - std::min(RepairWordBits, frames - first));
        const uint32_t missing = valid & ~word.received.load(std::memory_order_relaxed);
        // A sent datagram may still be missing after repeated requests.
        if (!missing || !word.due(time, delay)) continue;
        ++probes;
        uint32_t field = uint32_t(first);
        const Hash* head = nullptr;
        if (corpus.close) {
          // Authenticated by a row this client holds: of range k, else of range k - 1 (flag bit 24).
          const size_t from = progress.any_known[k].load(std::memory_order_acquire) ? k
                            : k && progress.any_known[k - 1].load(std::memory_order_acquire) ? k - 1 : SIZE_MAX;
          if (from == SIZE_MAX) continue;
          head = &progress.any_identity[from];
          field |= progress.any_row[from].load(std::memory_order_relaxed) << 10 | uint32_t(from != k) << 24;
        } else {
          head = progress.first_known[k].load(std::memory_order_acquire) ? &progress.first_identity[k]
                                                                         : &corpus.requests[corpus.begins[k]].identity;
        }
        if (send_repair(fd, *head, k, field, missing, oldest, stats)) {
          word.probed(time, width != 0);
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

void finish_replies(int fd, const Corpus& corpus, const Progress& progress, uint64_t deadline, size_t ranges,
                    Repairs& stats) {
  const auto& identity = progress.first_known[ranges - 1].load(std::memory_order_acquire)
                             ? progress.first_identity[ranges - 1] : corpus.requests[corpus.begins[ranges - 1]].identity;
  for (size_t attempt = 0; attempt < RepairTrials && !stats.socket_error && now() < deadline; ++attempt) {
    if (send_repair(fd, identity, ranges, 0, 0, ranges, stats)) ++stats.completion_datagrams;
    // The leader can close its socket immediately after consuming a token.
    // A connected loopback socket may then report ICMP port unreachable.
    if (stats.socket_error == ECONNREFUSED && stats.completion_datagrams) stats.socket_error = 0;
    sleep_until(std::min(deadline, now() + Second / 1000));
  }
}

// Section 14: the client's own stall dump. When the harness stops a client that has not finished
// (SIGTERM at its timeout), the client writes what it waits for to <summary>.stall: the oldest
// incomplete range, the highest range seen, the answered count and, for the ranges around the oldest,
// their stated width and start, the rows received, whether a row and row 0 are held, and the first
// repair word's received frames. Diagnostic only (written from the signal handler, best effort).
const Progress* stall_progress = nullptr;
const Corpus* stall_corpus = nullptr;
std::string stall_path;
extern "C" void client_stall_dump(int sig) {
  if (stall_progress && stall_corpus && !stall_path.empty()) {
    const auto& p = *stall_progress;
    char text[8192];
    size_t at = 0;
    const size_t oldest = p.oldest.load(), highest = p.highest_seen.load();
    at += std::snprintf(text + at, sizeof text - at,
                        "{\"signal\":%d,\"oldest\":%zu,\"highest_seen\":%zu,\"answered\":%zu,\"expected\":%zu,\"ranges\":[",
                        sig, oldest, highest, p.answered.load(), stall_corpus->requests.size());
    for (size_t k = oldest ? oldest - 1 : 0, n = 0; k < p.ranges.size() && n < 8 && at < sizeof text - 256; ++k, ++n)
      at += std::snprintf(text + at, sizeof text - at,
                          "%s{\"k\":%zu,\"width\":%zu,\"start\":%zu,\"received\":%zu,\"any\":%d,\"row0\":%d,\"word0\":%u}",
                          n ? "," : "", k, p.learned_width[k].load(), p.learned_start[k].load(), p.ranges[k].received,
                          int(p.any_known[k].load()), int(p.first_known[k].load()),
                          p.words.empty() ? 0u : p.words[p.offsets[k]].received.load());
    at += std::snprintf(text + at, sizeof text - at, "]}\n");
    const int fd = open(stall_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) { (void)!write(fd, text, at); close(fd); }
  }
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}

void write64(std::ostream& file, uint64_t n) {
  std::array<uint8_t, 8> bytes;
  put32le(bytes.data(), n);
  put32le(bytes.data() + 4, n >> 32);
  file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

// Walking the ranges in use and their datagrams in order from the genesis slot,
// each datagram's shift must equal the refused rows of every datagram before it. So with every reply in hand the
// positions follow from the refusals the replies report, as before they followed from the slots alone. A missing
// datagram ends the walk (the run is incomplete anyway: missing_responses).
size_t position_chain_breaks(const Corpus& corpus, const Progress& progress, size_t in_use) {
#if TC_REFUSAL_CLIENT_MUTANT_CHAIN  // broken client (fix-refusal selftest): the shifts are not checked
  return 0;
#endif
  size_t breaks = 0;
  uint64_t refused = 0;
  for (size_t k = 0; k < in_use; ++k) {
    const size_t width = range_width(corpus, progress, k);
    for (size_t f = 0; f < (width + progress.reply_rows - 1) / progress.reply_rows; ++f) {
      const uint64_t kept = progress.frame_shift[progress.shift_frames[k] + f];
      if (kept == UnseenFrame) return breaks;
      if ((kept >> 32) != refused) {
        ++breaks;
        refused = kept >> 32;
      }
      refused += kept & 0xffffffffu;
    }
  }
  return breaks;
}

// An open leader's ranges (TC_API_BENCH_OPEN=1), for the summary: the base, the local ranges replies named, the cap.
struct OpenSummary {
  bool open{};
  size_t base{}, highest{}, ranges{};
} open_summary;

// The receive socket at the run's end, for the summary (contract 20.9): the buffer the kernel granted
// (getsockopt SO_RCVBUF: a container host may hold it at 2 x net.core.rmem_max whatever the caller asked) and the
// datagrams it dropped because that buffer was full (SO_MEMINFO's SK_MEMINFO_DROPS, counted since the socket was
// made), with the most rows a reply datagram carries: a missing reply the leader sent but the socket dropped is
// bounded by drops x rows. -1 where the kernel does not say. Read once, after the receiver stopped: nothing on the
// measured path.
struct SocketSummary {
  long long buffer = -1, drops = -1;
  size_t reply_rows{};
} socket_summary;

void summarize(const Corpus& corpus, Observations stats, Transmissions tx, Retransmissions retry, Repairs repair,
               size_t group, bool bootstrap_waited, uint64_t spin_ns, const char* samples, const char* summary,
               size_t chain_breaks) {
  std::ofstream out(samples, std::ios::binary);
  if (!out) throw std::runtime_error("cannot open client samples");
  std::vector<uint64_t> elapsed, send_late, offered_elapsed, edge_latency;
  std::ofstream edge_rows;
  if (corpus.edge) {
    edge_rows.open(std::filesystem::path(samples).parent_path() / "api-edge-denials.bin", std::ios::binary);
    if (!edge_rows) throw std::runtime_error("cannot open edge refusal samples");
  }
  uint64_t first_sent = 0, last_sent = 0, last_receive = 0;
  size_t sent_count = 0, refused = 0, committed = 0, ambiguous = 0;
  for (size_t i = 0; i < corpus.requests.size(); ++i) {
    const auto& req = corpus.requests[i];
    const size_t duplicate_group = corpus.duplicate_group(i);
    const bool ambiguous_timing = duplicate_group != NoDuplicateGroup &&
                                  corpus.duplicate_groups[duplicate_group].archive.size() > 1;
    // Keep the archive outcome, but leave the per-submission clock empty when
    // identical surviving wires cannot be bound back to individual cookies.
    write64(out, req.sent); write64(out, req.expected); write64(out, ambiguous_timing ? 0 : req.received);
    out.write(reinterpret_cast<const char*>(req.result.data()), req.result.size());
    if (i < corpus.begins[1]) continue;
    refused += req.received && get32le(req.result.data() + 40);
    if (req.sent) {
      if (!first_sent) first_sent = req.sent;
      last_sent = req.sent;
      ++sent_count;
      send_late.push_back(req.sent > req.expected ? req.sent - req.expected : 0);
    }
    if (req.denied_at) {
      if (!req.sent || req.denied_at < req.sent || req.received) { ++stats.malformed; continue; }
      write64(edge_rows, i); write64(edge_rows, req.sent); write64(edge_rows, req.denied_at);
      edge_rows.write(reinterpret_cast<const char*>(req.identity.data()), req.identity.size());
      std::array<uint8_t, 4> reason{};
      put32le(reason.data(), BadSignature);
      edge_rows.write(reinterpret_cast<const char*>(reason.data()), reason.size());
      edge_latency.push_back(req.denied_at - req.sent);
      continue;
    }
    if (!req.received) continue;
    if (!req.sent || (!ambiguous_timing && req.received < req.sent)) { ++stats.malformed; continue; }
    last_receive = std::max(last_receive, req.received);
    ++committed;
    if (ambiguous_timing) {
      ++ambiguous;
      continue;
    }
    elapsed.push_back(req.received - req.sent);
    if (tx.gso) offered_elapsed.push_back(req.received - req.expected);
  }
  if (!out) throw std::runtime_error("failed writing client samples");
  if (corpus.edge) {
    edge_rows.close();
    if (!edge_rows) throw std::runtime_error("failed writing edge refusal samples");
    std::sort(edge_latency.begin(), edge_latency.end());
  }
  std::sort(elapsed.begin(), elapsed.end());
  std::sort(send_late.begin(), send_late.end());
  const auto quantile = [](const std::vector<uint64_t>& series, size_t percentile) {
    return series.empty() ? -1.0 : series[(series.size() * percentile + 99) / 100 - 1] / 1e6;
  };
  std::ofstream report(summary);
  if (!report) throw std::runtime_error("cannot open client summary");
  const size_t funded = corpus.requests.size() - corpus.begins[1];
  report << std::fixed << std::setprecision(4) << '{';
  if (corpus.edge) {
    report << "\"edge_denials\":" << edge_latency.size() << ",\"edge_p50_ms\":" << quantile(edge_latency, 50)
           << ",\"edge_p99_ms\":" << quantile(edge_latency, 99)
           << ",\"ambiguous_committed_timings\":" << ambiguous << ',';
  }
  if (tx.gso) {
    std::sort(offered_elapsed.begin(), offered_elapsed.end());
    report << "\"client_catchup_rate\":" << tx.catchup_rate << ",\"submission_gso_segments\":" << tx.gso_segments << ",\"send_calls\":" << tx.send_calls
           << ",\"offered_p50_ms\":" << quantile(offered_elapsed, 50)
           << ",\"offered_p99_ms\":" << quantile(offered_elapsed, 99) << ',';
  }
  if (open_summary.open)
    report << "\"open_leader\":true,\"open_range_base\":" << open_summary.base << ",\"open_ranges_seen\":"
           << open_summary.highest << ",\"open_ranges\":" << open_summary.ranges << ',';
  report << "\"expected\":" << funded << ",\"submitted\":" << sent_count << ",\"committed_responses\":" << committed
         << ",\"missing_responses\":" << funded - committed - edge_latency.size() << ",\"duplicates\":" << stats.duplicates
         << ",\"malformed\":" << stats.malformed << ",\"skipped_datagrams\":" << stats.skipped_datagrams
         << ",\"busy_refusals\":" << busy_resends.received.load() << ",\"busy_resent\":" << busy_resends.resent.load()
         << ",\"busy_unknown\":" << busy_resends.unknown.load()
         << ",\"refused_responses\":" << refused
         << ",\"position_chain_breaks\":" << chain_breaks << ",\"send_errno\":" << tx.socket_error << ",\"receive_errno\":" << stats.socket_error
         << ",\"receive_buffer_bytes\":" << socket_summary.buffer << ",\"receive_drops\":" << socket_summary.drops
         << ",\"reply_rows_max\":" << socket_summary.reply_rows
         << ",\"bootstrap_responses\":" << stats.bootstrap_received
         << ",\"bootstrap_waited\":" << (bootstrap_waited ? "true" : "false")
         << ",\"bootstrap_tcp_frames\":" << tx.bootstrap_tcp_frames
         << ",\"reliable_tcp_funded_frames\":" << tx.funded_tcp_frames
         << ",\"reliable_tcp_funded_send_calls\":" << tx.funded_tcp.calls
         << ",\"reliable_tcp_funded_bytes\":" << tx.funded_tcp.bytes
         << ",\"reliable_tcp_funded_partial_writes\":" << tx.funded_tcp.partial_writes
         << ",\"reliable_tcp_funded_blocked_waits\":" << tx.funded_tcp.blocked
         << ",\"reliable_tcp_funded_blocked_ms\":" << tx.funded_tcp.blocked_ns / 1e6
         << ",\"reliable_tcp_bootstrap_send_calls\":" << tx.opening_tcp.calls
         << ",\"reliable_tcp_bootstrap_blocked_ms\":" << tx.opening_tcp.blocked_ns / 1e6
         << ",\"bootstrap_tcp_barrier_ms\":" << (tx.bootstrap_tcp_ready ?
              (tx.bootstrap_tcp_ready - tx.bootstrap_tcp_first_send) / 1e6 : 0)
         << ",\"submission_groups_max\":" << group << ",\"submission_datagrams\":" << tx.sent_datagrams
         << ",\"send_threads\":" << send_threads()
         << ",\"batched_submission_datagrams\":" << tx.batched_datagrams << ",\"reply_datagrams\":" << stats.received_datagrams
         << ",\"gro_groups\":" << stats.gro_groups << ",\"gro_segments\":" << stats.gro_segments
         << ",\"retransmission_rounds\":" << retry.rounds << ",\"retransmitted_datagrams\":" << retry.datagrams
         << ",\"retransmission_errno\":" << retry.socket_error
         << ",\"input_gap_probes\":" << stats.input_gap_probes
         << ",\"input_gap_replays\":" << stats.input_gap_replays
         << ",\"edge_ack_datagrams\":" << stats.edge_acks
         << ",\"edge_ack_eagain\":" << stats.edge_ack_eagain
         << ",\"edge_duplicate_notices\":" << stats.edge_duplicate_notices
         << ",\"terminal_witnesses\":" << repair.terminal_witnesses
         << ",\"reply_repair_probes\":" << repair.probes
         << ",\"reply_repair_completion_datagrams\":" << repair.completion_datagrams
         << ",\"reply_repair_errno\":" << repair.socket_error
         << ",\"send_rate\":" << (last_sent > first_sent ? (sent_count - 1) * double(Second) / (last_sent - first_sent) : 0)
         << ",\"send_spin_us\":" << spin_ns / 1000
         << ",\"send_late_p50_ms\":" << quantile(send_late, 50)
         << ",\"send_late_p99_ms\":" << quantile(send_late, 99)
         << ",\"completed_per_second\":" << (last_receive > first_sent ? committed * double(Second) / (last_receive - first_sent) : 0)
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
    const char* bootstrap_option = std::getenv("TC_TERM_BOOTSTRAP_TCP");
    const char* reliable_option = std::getenv("TC_TERM_RELIABLE_INGRESS");
    const bool reliable_ingress = reliable_option && !std::strcmp(reliable_option, "1");
    const bool tcp_bootstrap = reliable_ingress || (bootstrap_option && !std::strcmp(bootstrap_option, "1"));
    const bool wait_bootstrap = tcp_bootstrap || (argc > 11 && std::stoul(argv[11]));
    if (!group || group > MaxCompactGroup) throw std::runtime_error("invalid maximum UDP submission group");
    ReplyFormat reply_format = ReplyFormat::Full;
    if (const char* mode = std::getenv("TC_API_BENCH_COMPACT_RESULTS")) {
      if (!std::strcmp(mode, "1")) reply_format = ReplyFormat::Compact;
      else if (!std::strcmp(mode, "2")) reply_format = ReplyFormat::BodyBound;
      else if (!std::strcmp(mode, "3")) reply_format = ReplyFormat::Prefixed;
      else if (std::strcmp(mode, "0")) throw std::runtime_error("invalid reply format");
    }
    const char* arrival_mode = std::getenv("TC_TERM_ARRIVAL");
    const bool arrival = arrival_mode && !std::strcmp(arrival_mode, "1");
    const char* edge_mode = std::getenv("TC_TERM_EDGE_SIGNATURE");
    const bool edge = edge_mode && !std::strcmp(edge_mode, "1");
    if (edge && !arrival) throw std::runtime_error("edge refusals need GPU arrival ordering");
    auto corpus = load(argv[3], group, reply_format == ReplyFormat::BodyBound, arrival, edge);
    if (arrival) {
      if (reply_format == ReplyFormat::BodyBound)
        throw std::runtime_error("arrival sequencing needs identity-bearing replies (TC_API_BENCH_COMPACT_RESULTS 0, 1 or 3)");
      corpus.arrival = true;
      corpus.by_identity.reserve(corpus.requests.size());
      for (size_t i = 0; i < corpus.requests.size(); ++i)
        corpus.by_identity.emplace_back(identity_key(corpus.requests[i].identity.data()), i);
      std::sort(corpus.by_identity.begin(), corpus.by_identity.end());
      if (edge) index_edge_duplicates(corpus, reply_format == ReplyFormat::Prefixed);
      if (const char* close = std::getenv("TC_TERM_ARRIVAL_CLOSE"); close && !std::strcmp(close, "1"))
        corpus.close = true;
    }
    if (const char* open = std::getenv("TC_API_BENCH_OPEN"); open && !std::strcmp(open, "1")) {
      // An open-clients service leader (Corpus::open). TC_API_BENCH_OPEN_RANGES (65536) local ranges from the base,
      // TC_API_BENCH_OPEN_SLACK (256) below the first reply's k.
      if (!corpus.arrival || !corpus.close || edge || reply_format != ReplyFormat::Compact)
        throw std::runtime_error("an open leader needs arrival, stage B and compact replies (TC_TERM_ARRIVAL=1, "
                                 "TC_TERM_ARRIVAL_CLOSE=1, TC_API_BENCH_COMPACT_RESULTS=1), no edge refusals");
      const auto setting = [](const char* name, size_t fallback) {
        const char* text = std::getenv(name);
        if (!text) return fallback;
        size_t used = 0;
        const auto value = std::stoull(text, &used);
        if (text[0] == '-' || text[used]) throw std::runtime_error(std::string("invalid ") + name);
        return size_t(value);
      };
      corpus.open = true;
      corpus.open_ranges = setting("TC_API_BENCH_OPEN_RANGES", 65536);
      corpus.open_slack = setting("TC_API_BENCH_OPEN_SLACK", 256);
      if (corpus.open_ranges <= corpus.open_slack || corpus.open_ranges > (size_t(1) << 24))
        throw std::runtime_error("TC_API_BENCH_OPEN_RANGES must exceed the slack and be at most 2^24");
    }
    const uint64_t rate = std::stoull(argv[6]), seconds = std::stoull(argv[7]);
    if (!port || port > UINT16_MAX || !rate || !seconds || seconds >= std::numeric_limits<uint64_t>::max() / Second)
      throw std::runtime_error("invalid port, offer rate or timeout");
    const auto offer = offer_schedule(corpus, rate);
    if (corpus.close && retries)
      throw std::runtime_error("stage B (TC_TERM_ARRIVAL_CLOSE) has no per-range input retransmission");
    if (tcp_bootstrap && (!corpus.close || corpus.begins.size() < 3))
      throw std::runtime_error("TCP bootstrap requires card-ordered arrival with a funded range after bootstrap");
    if (bool(delay_ms) != bool(retries) || delay_ms >= seconds * 1000)
      throw std::runtime_error("retry delay must be shorter than the timeout and paired with a retry count");
    const char* spin = std::getenv("TC_API_BENCH_SPIN_US");
    const uint64_t spin_us = spin ? std::stoull(spin) : 0;
    if (spin_us > std::numeric_limits<uint64_t>::max() / 1000) throw std::runtime_error("send spin duration overflow");
    const uint64_t spin_ns = spin_us * 1000;
    const char* repair = std::getenv("TC_TERM_API_REPLY_REPAIR");
    const bool repair_enabled = repair && !std::strcmp(repair, "1");
    if (corpus.open && (repair_enabled || retries || wait_bootstrap))
      throw std::runtime_error("an open leader's client runs without reply repair, retransmission or a bootstrap wait");
    const char* repair_delay = std::getenv("TC_API_BENCH_REPAIR_MS");
    const uint64_t repair_ms = repair_enabled && repair_delay ? std::stoull(repair_delay) : 20;
    if (repair_enabled && (!repair_ms || repair_ms > 1000 || repair_ms >= seconds * 1000))
      throw std::runtime_error("invalid reply repair delay");
    sockaddr_in peer{};
    peer.sin_family = AF_INET;
    peer.sin_port = htons(port);
    peer.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (const char* host = std::getenv("TC_API_BENCH_HOST"))
      if (inet_pton(AF_INET, host, &peer.sin_addr) != 1)
        throw std::runtime_error("TC_API_BENCH_HOST requires an IPv4 address");
    if (connect(fd, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer))) throw std::runtime_error("connect failed");
    bootstrap_tcp::Socket bootstrap_channel;
    auto bootstrap_deadline = bootstrap_tcp::Clock::time_point::max();
    if (tcp_bootstrap) {
      const auto started = bootstrap_tcp::Clock::now();
      const auto max_delay = std::chrono::duration_cast<std::chrono::seconds>(bootstrap_deadline - started);
      if (seconds > uint64_t(max_delay.count())) throw std::runtime_error("TCP bootstrap timeout overflow");
      bootstrap_deadline = started + std::chrono::seconds(seconds);
      sockaddr_in local{};
      socklen_t length = sizeof(local);
      if (getsockname(fd, reinterpret_cast<sockaddr*>(&local), &length) || length != sizeof(local))
        throw std::runtime_error("cannot get the UDP client's return address for TCP bootstrap");
      const int error = bootstrap_tcp::open_sender(bootstrap_channel, local, peer, bootstrap_deadline, reliable_ingress);
      if (error) throw std::runtime_error(std::string("TCP bootstrap connect: ") + std::strerror(error));
    }
    const uint64_t origin = now() + 1000000, deadline = origin + seconds * Second;
    std::atomic<bool> failed{false};
    Observations stats;
    Transmissions tx;
    if (const char* segments = std::getenv("TC_API_BENCH_GSO_SEGMENTS")) {
      size_t used = 0;
      tx.gso_segments = std::stoul(segments, &used);
      if (segments[used] || !tx.gso_segments || tx.gso_segments > MaxGsoSegments)
        throw std::runtime_error("invalid submission UDP GSO segment count");
    }
    if (const char* catchup = std::getenv("TC_API_BENCH_CATCHUP_RATE")) {
      size_t used = 0;
      tx.catchup_rate = std::stoull(catchup, &used);
      if (catchup[used] || (tx.catchup_rate && tx.catchup_rate < rate))
        throw std::runtime_error("catchup rate must be zero or at least the offered rate");
    }
    const char* gso = std::getenv("TC_API_BENCH_GSO");
    tx.gso = gso && !std::strcmp(gso, "1");
    Retransmissions retry;
    Repairs repairs;
    EdgeAckChannel ack_channel{};
    const EdgeAckChannel* edge_delivery = nullptr;
    if (const char* configured = std::getenv("TC_TERM_EDGE_ACK_PORT")) {
      const auto ack_port = std::stoul(configured);
      if (!edge || !repair_enabled || !ack_port || ack_port > UINT16_MAX)
        throw std::runtime_error("edge delivery needs edge mode and its separate repair port");
      ack_channel = {fd, peer};
      ack_channel.peer.sin_port = htons(ack_port);
      edge_delivery = &ack_channel;
    }
    Progress progress(corpus, repair_enabled, reply_format);
    stall_progress = &progress; stall_corpus = &corpus; stall_path = std::string(argv[5]) + ".stall";
    std::signal(SIGTERM, client_stall_dump);
    std::thread receiver([&] {
      receive(fd, corpus, deadline, failed, stats, progress, edge_delivery);
      progress.finished.store(true, std::memory_order_relaxed);
    });
    std::thread retransmitter, replier, busier;
    index_busy_identities(corpus);
    // TEST (send_threads_client_check.py): start this much late, as indexing a large corpus does.
    if (const char* late = std::getenv("TC_API_BENCH_TEST_LATE_START_MS"))
      std::this_thread::sleep_for(std::chrono::milliseconds(std::stoul(late)));
    try {
      busier = std::thread([&] { busy_resend(fd, corpus, progress); });
      if (retries) retransmitter = std::thread([&] {
        retry_requests(fd, corpus, rate, deadline, delay_ms * 1000000, retries, progress, retry);
      });
      if (repair_enabled) replier = std::thread([&] {
        repair_replies(fd, corpus, deadline, repair_ms * 1000000, progress, repairs);
      });
      tx.socket_error = send_requests(fd, corpus, offer, origin, deadline, wait_bootstrap, spin_ns, tx, progress,
                                      bootstrap_channel.get(), bootstrap_deadline, reliable_ingress);
    } catch (...) {
      failed.store(true, std::memory_order_relaxed);
      receiver.join();
      if (retransmitter.joinable()) retransmitter.join();
      if (replier.joinable()) replier.join();
      if (busier.joinable()) busier.join();
      throw;
    }
    if (tx.socket_error) failed.store(true, std::memory_order_relaxed);
    receiver.join();
    if (retransmitter.joinable()) retransmitter.join();
    if (replier.joinable()) replier.join();
    if (busier.joinable()) busier.join();
    // Stage B: the ranges in use are the complete ones once every request has its reply.
    // An open leader's ranges hold other clients' rows and keep no shift table: no position chain to walk.
    const size_t in_use = corpus.open ? 0 : corpus.close ? progress.oldest.load(std::memory_order_relaxed) :
                          progress.ranges.size();
    if (repair_enabled && progress.oldest.load(std::memory_order_relaxed) == in_use &&
        (!corpus.close || stats.received == corpus.requests.size()))
      finish_replies(fd, corpus, progress, deadline, in_use, repairs);
    correlate_edge_duplicates(corpus);
    if (corpus.open) open_summary = {true, progress.range_base == UnknownStart ? 0 : progress.range_base,
                                     progress.open_highest, corpus.open_ranges};
    {
      int bytes = 0;
      socklen_t length = sizeof bytes;
      if (!getsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bytes, &length)) socket_summary.buffer = bytes;
      uint32_t memory[SK_MEMINFO_VARS] = {};
      length = sizeof memory;
      if (!getsockopt(fd, SOL_SOCKET, SO_MEMINFO, memory, &length) && length > SK_MEMINFO_DROPS * sizeof(uint32_t))
        socket_summary.drops = memory[SK_MEMINFO_DROPS];
      socket_summary.reply_rows = progress.reply_rows;
    }
    summarize(corpus, stats, tx, retry, repairs, group, wait_bootstrap, spin_ns, argv[4], argv[5],
              position_chain_breaks(corpus, progress, in_use));
  } catch (const std::exception& e) {
    std::cerr << "cb-term-api-bench: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
