// Differential replay of a WVMCB001 command stream (tensor-worm-vm dump-coreb) against the
// Core B embedding headers. Build as C++17 with -DTC_WORM_VM_HOST_ONLY=1 -pthread (host replay)
// or with nvcc -arch=sm_89 (adds --gpu: the same stream on the device; one thread runs each
// command, and a TICK's invocations run as one 32-thread block per admitted worm).
//   coreb_selftest --verify FILE        host replay, byte-exact against every expectation
//   coreb_selftest --lanes N --verify FILE
//                                       the same with each TICK's prepare and settle on N lanes
//                                       (host threads: tick_lanes.cuh)
//   coreb_selftest --compare K [--lanes N] [--seed S] --verify FILE
//                                       the scalar replay; at every TICK also the lanes on a
//                                       copy of the state (the same outcome, record, manifest
//                                       head and market), then K times generated intents
//                                       settled by both (record, manifest head, market)
//   coreb_selftest --synthetic T [--lanes N] [--compare K] [--seed S]
//                                       the same comparison on a state at the card latency run's
//                                       scale (80 worms, about 440 resting orders), T ticks
//   coreb_selftest --gpu [--lanes] --verify FILE  device replay (CUDA build only); --lanes:
//                                       prepare and settle on one block of 128 threads
#include "coreb.cuh"

#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifndef TC_WORM_VM_HOST_ONLY
#include <cuda_runtime.h>
#endif

namespace {
using namespace tc_worm;
using namespace tc_worm::coreb;

constexpr uint32_t TEST_ACCOUNTS = 4096;
constexpr uint32_t TEST_BOOK = 4096;
constexpr uint64_t TEST_BLOB_BYTES = 16ull << 20;
constexpr uint32_t OUT_BYTES = 1u << 18;

// CbMarket (market.rs / bundle.rs Script) as an array-backed market view: accounts
// ascending, live orders ascending position. (API.md's M::find is not called by the
// headers, so this view omits it.) As itself it is a futures market; while `spot_on` (op 17
// SPOT) the ticks see it through AsSpot (on_market), a spot section with `spot`'s grid and house.
struct TestMarket {
    uint32_t market;
    uint64_t exec;
    uint32_t cap;
    uint32_t n_accounts, n_book;
    uint32_t acc_id[TEST_ACCOUNTS];
    Funded acc_row[TEST_ACCOUNTS];
    CbOrder book[TEST_BOOK];
    uint8_t spot_on;
    SpotTerms spot;

    WORM_FN FuturesKind kind() const { return {}; }
    WORM_FN uint64_t executed() const { return exec; }
    WORM_FN void set_executed(uint64_t v) { exec = v; }
    WORM_FN uint32_t acc_at(uint32_t a, bool &found) const {
        uint32_t lo = 0, hi = n_accounts;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (acc_id[mid] < a)
                lo = mid + 1;
            else
                hi = mid;
        }
        found = lo < n_accounts && acc_id[lo] == a;
        return lo;
    }
    WORM_FN Funded row(uint32_t a) const {
        bool found;
        const uint32_t at = acc_at(a, found);
        return found ? acc_row[at] : Funded{0, 0};
    }
    // false: the test's account table is full.
    WORM_FN bool put_row(uint32_t a, Funded f) {
        bool found;
        const uint32_t at = acc_at(a, found);
        if (!found) {
            if (n_accounts >= TEST_ACCOUNTS)
                return false;
            for (uint32_t i = n_accounts; i > at; --i) {
                acc_id[i] = acc_id[i - 1];
                acc_row[i] = acc_row[i - 1];
            }
            ++n_accounts;
            acc_id[at] = a;
        }
        acc_row[at] = f;
        return true;
    }
    WORM_FN void set_row(uint32_t a, Funded f) { put_row(a, f); }
    WORM_FN uint32_t live() const { return n_book; }
    WORM_FN uint32_t capacity() const { return cap; }
    template <class F> WORM_FN void each(F f) const {
        for (uint32_t i = 0; i < n_book; ++i)
            f(book[i]);
    }
    // The book in independent parts (tick_prepare_lanes): here each order is one.
    WORM_FN uint32_t units() const { return n_book; }
    template <class F> WORM_FN void each_unit(uint32_t u, F f) const {
        if (u < n_book)
            f(book[u]);
    }
    WORM_FN uint32_t at_position(uint64_t position) const {
        for (uint32_t i = 0; i < n_book; ++i)
            if (book[i].position == position)
                return i;
        return NONE;
    }
    WORM_FN void remove_at(uint32_t i) {
        for (uint32_t k = i; k + 1 < n_book; ++k)
            book[k] = book[k + 1];
        --n_book;
    }
    WORM_FN void remove(const CbOrder &o) {
        const uint32_t i = at_position(o.position);
        if (i != NONE)
            remove_at(i);
    }
    WORM_FN void set_remaining(const CbOrder &o, uint32_t remaining) {
        const uint32_t i = at_position(o.position);
        if (i != NONE)
            book[i].remaining = remaining;
    }
    // The reference's book has no pool limit (order_capacity only bounds admission); this
    // test refuses only past its own array.
    WORM_FN bool append(const CbOrder &o) {
        if (n_book >= TEST_BOOK)
            return false;
        uint32_t i = n_book++;
        for (; i > 0 && book[i - 1].position > o.position; --i)
            book[i] = book[i - 1];
        book[i] = o;
        return true;
    }
};

// The same market as a spot section (registry.rs Kind::Spot, market.rs House): every view call
// forwarded, the kind a SpotKind with the market's terms.
struct AsSpot {
    TestMarket &m;
    WORM_FN SpotKind kind() const { return SpotKind{m.spot}; }
    WORM_FN uint64_t executed() const { return m.executed(); }
    WORM_FN void set_executed(uint64_t v) { m.set_executed(v); }
    WORM_FN Funded row(uint32_t a) const { return m.row(a); }
    WORM_FN void set_row(uint32_t a, Funded f) { m.set_row(a, f); }
    WORM_FN uint32_t live() const { return m.live(); }
    WORM_FN uint32_t capacity() const { return m.capacity(); }
    template <class F> WORM_FN void each(F f) const { m.each(f); }
    WORM_FN uint32_t units() const { return m.units(); }
    template <class F> WORM_FN void each_unit(uint32_t u, F f) const { m.each_unit(u, f); }
    WORM_FN void remove(const CbOrder &o) { m.remove(o); }
    WORM_FN void set_remaining(const CbOrder &o, uint32_t remaining) { m.set_remaining(o, remaining); }
    WORM_FN bool append(const CbOrder &o) { return m.append(o); }
};
// f(view): the market as its kind (the futures view itself, or AsSpot).
template <class F> WORM_FN Outcome on_market(TestMarket &m, F f) {
    if (m.spot_on) {
        AsSpot v{m};
        return f(v);
    }
    return f(m);
}
// The VM price a lot of `tick` on the market's grid (bundle.rs Script::fill's, fuzz_results').
WORM_FN int64_t grid_price(const TestMarket &m, int64_t tick) {
    return m.spot_on ? m.spot.lo + tick * m.spot.step : tick * CO_K;
}

// bundle.rs market_digest.
WORM_FN void market_digest(const TestMarket &m, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-cbmarket/v1");
    put32(s, m.market);
    put64(s, m.exec);
    put32(s, m.n_accounts);
    for (uint32_t i = 0; i < m.n_accounts; ++i) {
        put32(s, m.acc_id[i]);
        put64(s, uint64_t(m.acc_row[i].net_lots));
        put64(s, uint64_t(m.acc_row[i].collateral));
    }
    put32(s, m.n_book);
    for (uint32_t i = 0; i < m.n_book; ++i) { // ascending position by construction
        const CbOrder &o = m.book[i];
        put64(s, o.position);
        put32(s, o.account);
        put8(s, o.side);
        put8(s, 0);
        put16(s, o.tick);
        put32(s, o.remaining);
    }
    hash_end(s, out);
}

struct Harness {
    Bank *bank;
    Blobs blobs;
    TestMarket *market;
    Work *work;
    TickRecord *rec;
    LaneWork *lanes;
    bool keep_arena; // RESET keeps the blob arena and its index (verify_shared_arena)
};

// Harness errors (the stream asks for something this replay cannot represent).
enum : uint32_t {
    E_OK = 0, E_PAYLOAD, E_OP, E_CAPACITY, E_SETUP, E_FILL, E_OUTPUT, E_SINK
};

// The head as the sink's grid forms it at a tick (worm_vm_grid_head): `size` ranks, each hashing the chunks
// manifest_chunk_owner gives it, then manifest_head_of_chunks. Here one rank after another: a chunk's digest is its own,
// whoever hashes it, so the ranks' shares are counted (every chunk exactly one owner) and the chunks hashed in order.
// False: a chunk with no owner or two, or more chunks than the sink's digest table.
WORM_FN bool manifest_head_by_grid(const Bank &b, uint32_t size, uint8_t out[32]) {
    const uint64_t n = manifest_length(b);
    const uint32_t chunks = manifest_chunks(n);
    if (chunks > MANIFEST_CHUNKS_MAX)
        return false;
    uint8_t owners[MANIFEST_CHUNKS_MAX];
    bytes_fill(owners, 0, chunks);
    for (uint32_t r = 0; r < size; ++r) {
        const ChunkOwner o = manifest_chunk_owner(r, size, chunks);
        for (uint32_t k = o.first; k < chunks; k += o.stride)
            if (owners[k]++)
                return false;
    }
    Sha h;
    sha_begin(h);
    sha_text(h, COREB_MANIFEST_DOMAIN);
    for (uint32_t k = 0; k < chunks; ++k) {
        if (owners[k] != 1)
            return false;
        uint8_t d[32];
        manifest_chunk(b, nullptr, false, k, d);
        sha_add(h, d, 32);
    }
    uint8_t len[8];
    wr64(len, n);
    sha_add(h, len, 8);
    sha_end(h, out);
    return true;
}
// Every CHECK and every compared tick holds the grid's head, at grid sizes from one thread to 30,720 (one rank, a warp,
// a warp and one, 480, 7,680, 30,720), to manifest_head's one pass.
WORM_FN bool grid_heads_agree(const Bank &b, const uint8_t head[32]) {
    const uint32_t sizes[] = {1, 32, 33, 480, 7680, 30720};
    for (uint32_t size : sizes) {
        uint8_t g[32];
        if (!manifest_head_by_grid(b, size, g) || !bytes_equal(g, head, 32))
            return false;
    }
    return true;
}

WORM_FN void put_outcome(BufSink &out, Outcome o) {
    put8(out, o.cls);
    put8(out, o.code);
}

// Everything but TICK. Returns a harness error code.
WORM_FN uint32_t exec_command(Harness &h, uint8_t op, const uint8_t *p, uint32_t len, BufSink &out) {
    Bank &b = *h.bank;
    TestMarket &m = *h.market;
    switch (op) {
    case 1: { // RESET
        if (len != 56)
            return E_PAYLOAD;
        const uint32_t staging = rd32(p + 36), registry = rd32(p + 40), order_cap = rd32(p + 44);
        if (staging > PARTS || registry > WORMS || order_cap > TEST_BOOK)
            return E_CAPACITY;
        init(b, p, rd32(p + 32), staging, registry);
        if (!h.keep_arena) {
            h.blobs.used = 0;
            if (h.blobs.index.slots && h.blobs.index.n) {
                bytes_fill(reinterpret_cast<uint8_t *>(h.blobs.index.slots), 0,
                           uint32_t(h.blobs.index.cap * sizeof(BlobKey)));
                *h.blobs.index.n = 0;
            }
        }
        m.market = rd32(p + 32);
        m.cap = order_cap;
        m.exec = rd64(p + 48);
        m.n_accounts = 0;
        m.n_book = 0;
        m.spot_on = 0; // a new bank and market: futures, no house (Script::reset)
        m.spot = SpotTerms{};
        return E_OK;
    }
    case 2: // FUNDS
        if (len != 12)
            return E_PAYLOAD;
        return ok(set_funds(b, rd32(p), rd64(p + 4))) ? E_OK : E_CAPACITY;
    case 3: // ALLOC
        if (len != 8)
            return E_PAYLOAD;
        return ok(set_alloc(b, rd32(p), rd32(p + 4))) ? E_OK : E_CAPACITY;
    case 4: // MARK
        if (len != 4)
            return E_PAYLOAD;
        set_mark(b, rd16(p), p[2] != 0);
        return E_OK;
    case 5: // ROW
        if (len != 20)
            return E_PAYLOAD;
        return m.put_row(rd32(p), Funded{rdi64(p + 4), rdi64(p + 12)}) ? E_OK : E_CAPACITY;
    case 6: { // REST: position = ++executed
        if (len != 12)
            return E_PAYLOAD;
        m.exec += 1;
        const CbOrder o{m.exec, rd32(p), p[4], rd16(p + 6), rd32(p + 8)};
        if (!m.append(o))
            return E_CAPACITY;
        put64(out, o.position);
        return E_OK;
    }
    case 7: // UPLOAD
        put_outcome(out, upload(b, p, len));
        return E_OK;
    case 8: { // REGISTER
        if (len != 68)
            return E_PAYLOAD;
        const uint8_t *body = p + 4;
        uint64_t worm_id = 0;
        uint32_t parts = 0;
        uint32_t live = 0;
        m.each([&](const CbOrder &c) { live += c.account == rd32(body + 32); });
        const Outcome o = m.spot_on ? register_worm(b, h.blobs, rd32(p), body, m.row(rd32(body + 32)), live,
                                                    &worm_id, &parts, m.spot)
                                    : register_worm(b, h.blobs, rd32(p), body, m.row(rd32(body + 32)), live,
                                                    &worm_id, &parts);
        if (o.cls == CLASS_PROVISION)
            return E_CAPACITY;
        put_outcome(out, o);
        if (ok(o)) {
            put64(out, worm_id);
            put32(out, parts);
        }
        return E_OK;
    }
    case 9: { // CONTROL
        if (len != 68)
            return E_PAYLOAD;
        const uint8_t *body = p + 4;
        uint32_t sub = UINT32_MAX; // written only when the worm stops at once
        const Outcome o = control(b, h.blobs, rd32(p), body, &sub);
        if (o.cls == CLASS_PROVISION)
            return E_CAPACITY;
        put_outcome(out, o);
        if (ok(o) && sub != UINT32_MAX) // PAUSE, or every AMBA withdrawn (Unstaked, staked 0)
            put32(out, cancel_all(m, sub));
        return E_OK;
    }
    case 13: { // CHECK
        if (len != 0)
            return E_PAYLOAD;
        uint8_t digest[32];
        manifest_head(b, digest);
        if (!grid_heads_agree(b, digest)) // the grid's head disagrees: a head no reference has (the CHECK fails)
            bytes_fill(digest, 0, 32);
        out.add(digest, 32);
        market_digest(m, digest);
        out.add(digest, 32);
        put32(out, uint32_t(manifest_length(b)));
        return E_OK;
    }
    case 16: // STORAGE: a test bank's storage caps (Script::storage)
        if (len != 24)
            return E_PAYLOAD;
        set_storage(b, rd64(p), rd64(p + 8), rd32(p + 16), rd32(p + 20));
        return E_OK;
    case 15: { // FUND: kind 23 WORM_FUND's bank effect (Script::fund): the outcome, then the AMBA credited
        if (len != 12)
            return E_PAYLOAD;
        uint64_t credited = 0;
        const Outcome o = fund(b, rd32(p), rd64(p + 4), &credited);
        put_outcome(out, o);
        if (ok(o))
            put64(out, credited);
        return E_OK;
    }
    case 14: { // FILL: a continuous fill at the maker's own tick (Script::fill)
        if (len != 16)
            return E_PAYLOAD;
        const uint32_t at = m.at_position(rd64(p));
        if (at == NONE)
            return E_FILL;
        const CbOrder o = m.book[at];
        const uint32_t lots = rd32(p + 8), taker = rd32(p + 12);
        const uint32_t take = lots < o.remaining ? lots : o.remaining;
        const int64_t signed_lots = o.side == BID ? -int64_t(take) : int64_t(take);
        const int64_t cash = signed64(uint64_t(signed_lots) * uint64_t(grid_price(m, o.tick)));
        // A spot lot is `lot` base units of the row's net_lots.
        const int64_t base = m.spot_on ? signed64(uint64_t(signed_lots) * uint64_t(m.spot.lot)) : signed_lots;
        Funded t = m.row(taker);
        t.net_lots = wrap_add64(t.net_lots, base);
        t.collateral = wrap_add64(t.collateral, -cash);
        if (!m.put_row(taker, t))
            return E_CAPACITY;
        Funded mk = m.row(o.account);
        mk.net_lots = wrap_add64(mk.net_lots, -base);
        mk.collateral = wrap_add64(mk.collateral, cash);
        if (!m.put_row(o.account, mk))
            return E_CAPACITY;
        m.book[at].remaining -= take;
        if (m.book[at].remaining == 0)
            m.remove_at(at);
        return E_OK;
    }
    case 17: { // SPOT: the market's kind and house (Script::spot)
        if (len != 48 || p[2] || p[3] || p[0] > 1 || p[1] > p[0])
            return E_PAYLOAD;
        SpotTerms t{rdi64(p + 4), rdi64(p + 12), rdi64(p + 20), rd32(p + 28), p[1], rdi64(p + 32), rdi64(p + 40)};
        if (p[0] && (t.lo < 0 || t.step < 1 || t.lot < 1))
            return E_PAYLOAD;
        m.spot_on = p[0];
        m.spot = p[0] ? t : SpotTerms{};
        return E_OK;
    }
    default:
        return E_OP;
    }
}

// TICK, phase 1: parse and prepare. *proceed: the invocations and tick_end follow;
// otherwise the refusal is already written.
WORM_FN bool tick_input(const uint8_t *p, uint32_t len, TickInput &in) {
    if (len != 58)
        return false;
    in.tick_id = rd64(p);
    bytes_copy(in.block_hash, p + 8, 32);
    in.units = rd64(p + 40);
    in.margin_bps = rd16(p + 48);
    in.time_ms = rd64(p + 50);
    return true;
}
WORM_FN uint32_t tick_begin(Harness &h, const uint8_t *p, uint32_t len, BufSink &out, bool &proceed) {
    proceed = false;
    TickInput in;
    if (!tick_input(p, len, in))
        return E_PAYLOAD;
    const Outcome o =
        on_market(*h.market, [&](const auto &m) { return tick_prepare(*h.bank, h.blobs, m, in, *h.work); });
    if (!ok(o)) {
        put_outcome(out, o);
        return E_OK;
    }
    proceed = true;
    return E_OK;
}
// TICK, phase 3.
WORM_FN uint32_t tick_end(Harness &h, BufSink &out) {
    const Outcome o =
        on_market(*h.market, [&](auto &m) { return tick_finish(*h.bank, h.blobs, m, *h.work, *h.rec); });
    if (o.cls == CLASS_PROVISION)
        return E_CAPACITY; // a placement past this test's book array
    put_outcome(out, o);
    if (ok(o))
        put_tick_record(out, *h.rec);
    return E_OK;
}

// ---- host side ----
using Bytes = std::vector<uint8_t>;
struct Command {
    uint8_t op;
    size_t payload, len, expect, elen;
};
struct Bundle {
    Bytes bytes;
    std::vector<Command> commands;
};
const char *op_name(uint8_t op) {
    static const char *names[] = {"?",     "RESET",  "FUNDS",   "ALLOC",   "MARK",
                                  "ROW",   "REST",   "UPLOAD",  "REGISTER", "CONTROL",
                                  "TICK",  "-",      "-",       "CHECK", "FILL",
                                  "FUND",  "STORAGE", "SPOT"};  // 11, 12: version 1's slot rows
    return op < 18 ? names[op] : "?";
}
const char *error_name(uint32_t e) {
    static const char *names[] = {"ok", "bad payload", "unknown op", "test capacity",
                                  "setup", "fill without maker", "output overflow", "sink"};
    return e < 8 ? names[e] : "?";
}
uint32_t le32(const Bytes &b, size_t at) {
    if (at + 4 > b.size())
        throw std::runtime_error("truncated bundle");
    return rd32(b.data() + at);
}
Bundle read_bundle(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("cannot read " + path);
    Bundle out;
    out.bytes.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    const Bytes &b = out.bytes;
    if (b.size() < 16 || std::memcmp(b.data(), "WVMCB001", 8) != 0 || le32(b, 8) != 2)
        throw std::runtime_error("not a WVMCB001 version 2 bundle (placements inside the TICK, 9 December)");
    const uint32_t count = le32(b, 12);
    size_t at = 16;
    for (uint32_t i = 0; i < count; ++i) {
        if (at + 8 > b.size())
            throw std::runtime_error("truncated bundle");
        Command c;
        c.op = b[at];
        if (b[at + 1] || b[at + 2] || b[at + 3])
            throw std::runtime_error("nonzero command padding");
        c.len = le32(b, at + 4);
        c.payload = at + 8;
        at = c.payload + c.len;
        c.elen = le32(b, at);
        c.expect = at + 4;
        at = c.expect + c.elen;
        if (at > b.size())
            throw std::runtime_error("truncated bundle");
        out.commands.push_back(c);
    }
    if (at != b.size())
        throw std::runtime_error("trailing bundle bytes");
    if (out.commands.empty() || out.commands[0].op != 1)
        throw std::runtime_error("the stream must start with RESET");
    return out;
}
std::string hex(const uint8_t *p, size_t n) {
    static const char digits[] = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s.push_back(digits[p[i] >> 4]);
        s.push_back(digits[p[i] & 15]);
    }
    return s;
}
// Compare one command's produced bytes with the expectation; throw with a hex diff.
void compare(const Bundle &bundle, size_t index, const uint8_t *got, size_t n) {
    const Command &c = bundle.commands[index];
    const uint8_t *want = bundle.bytes.data() + c.expect;
    if (n == c.elen && std::memcmp(got, want, n) == 0)
        return;
    size_t first = 0;
    while (first < n && first < c.elen && got[first] == want[first])
        ++first;
    const size_t from = first > 32 ? first - 32 : 0;
    auto window = [&](const uint8_t *p, size_t len) {
        const size_t to = from + 96 < len ? from + 96 : len;
        return from < to ? hex(p + from, to - from) : std::string();
    };
    char head[200];
    std::snprintf(head, sizeof head,
                  "command %zu (op %u %s): %zu bytes produced, %zu expected; first difference at "
                  "byte %zu (window from byte %zu)",
                  index, unsigned(c.op), op_name(c.op), n, size_t(c.elen), first, from);
    throw std::runtime_error(std::string(head) + "\n  expected " + window(want, c.elen) +
                             "\n  produced " + window(got, n));
}
void harness_error(const Bundle &bundle, size_t index, uint32_t e) {
    const Command &c = bundle.commands[index];
    throw std::runtime_error("command " + std::to_string(index) + " (op " + std::to_string(c.op) +
                             " " + op_name(c.op) + "): " + error_name(e));
}

template <class T> struct HostBox {
    std::unique_ptr<T> p{new T};
};

// ---- lanes on the host: one thread a lane, a barrier as sync ----
struct HostBarrier {
    std::mutex mu;
    std::condition_variable cv;
    unsigned n = 1, waiting = 0;
    uint64_t gen = 0;
    void wait() {
        std::unique_lock<std::mutex> lock(mu);
        const uint64_t g = gen;
        if (++waiting == n) {
            waiting = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lock, [&] { return gen != g; });
        }
    }
};
struct HostLanes {
    unsigned r, n;
    HostBarrier *b;
    WORM_FN unsigned rank() const { return r; }
    WORM_FN unsigned size() const { return n; }
    WORM_FN void sync() const {
#ifndef __CUDA_ARCH__ // (host threads only; nvcc also compiles a device copy of the templates)
        if (n > 1)
            b->wait();
#endif
    }
};
// f(lanes) on n lanes; every lane's outcome must agree. Returns it.
template <class F> Outcome run_lanes(unsigned n, F f) {
    HostBarrier bar;
    bar.n = n;
    std::vector<Outcome> out(n);
    std::vector<std::thread> threads;
    for (unsigned r = 1; r < n; ++r)
        threads.emplace_back([&, r] { out[r] = f(HostLanes{r, n, &bar}); });
    out[0] = f(HostLanes{0, n, &bar});
    for (auto &t : threads)
        t.join();
    for (unsigned r = 1; r < n; ++r)
        if (out[r].cls != out[0].cls || out[r].code != out[0].code)
            throw std::runtime_error("lanes returned different outcomes");
    return out[0];
}

// TICK with prepare and settle on `lanes` lanes, then the commit on one thread.
uint32_t tick_lanes(Harness &h, const uint8_t *p, uint32_t len, BufSink &out, unsigned lanes) {
    TickInput in;
    if (!tick_input(p, len, in))
        return E_PAYLOAD;
    const Outcome o = run_lanes(lanes, [&](const HostLanes &g) {
        return on_market(*h.market, [&](const auto &m) {
            return tick_prepare_lanes(*h.bank, h.blobs, m, in, *h.work, *h.lanes, g);
        });
    });
    if (!ok(o)) {
        put_outcome(out, o);
        return E_OK;
    }
    for (uint32_t k = 0; k < h.work->admitted; ++k)
        tick_invoke(*h.work, k, Workers{0, 1});
    Outcome so = run_lanes(lanes, [&](const HostLanes &g) {
        return on_market(*h.market,
                         [&](const auto &m) { return tick_settle_lanes(*h.bank, m, *h.work, *h.lanes, *h.rec, g); });
    });
    if (ok(so))
        so = on_market(*h.market, [&](auto &m) { return tick_commit(*h.bank, m, *h.work, *h.rec); });
    if (so.cls == CLASS_PROVISION)
        return E_CAPACITY; // a placement past this test's book array (as tick_end)
    put_outcome(out, so);
    if (ok(so))
        put_tick_record(out, *h.rec);
    return E_OK;
}

// The kept subroot (when kept) is the subroot computed afresh.
void check_kept(const Bank &b, size_t index) {
    if (!b.kept_ok)
        return;
    uint8_t fresh[32];
    subroot_fresh(b, fresh);
    if (std::memcmp(fresh, b.kept_subroot, 32) != 0)
        throw std::runtime_error("command " + std::to_string(index) + ": the kept subroot is stale");
}

// What a prepared tick hands to the VM and to settle (Work), as a digest: the two prepares
// must agree on all of it.
void prepare_digest(const Work &w, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "coreb-selftest/prepare");
    put8(s, w.ready);
    put8(s, w.release_only);
    put64(s, w.position);
    put64(s, w.epoch);
    if (!w.ready || w.release_only) { // (the rest is not written by such a prepare)
        hash_end(s, out);
        return;
    }
    put64(s, uint64_t(w.mark_atoms));
    put32(s, w.order_capacity);
    put32(s, w.n_worms);
    put32(s, w.n_mkt);
    put32(s, w.n_accts);
    put32(s, w.admitted);
    put32(s, w.n_tripped);
    s.add(w.snapshot, SNAPSHOT_BYTES);
    for (uint32_t k = 0; k < w.admitted; ++k) {
        s.add(w.ctx[k], CONTEXT_BYTES);
        put64(s, w.admitted_ids[k]);
        put32(s, w.adm_wi[k]);
        put32(s, w.inv[k].state_len);
        put32(s, w.inv[k].weights_len);
        put64(s, uint64_t(reinterpret_cast<uintptr_t>(w.inv[k].code)));
        put64(s, uint64_t(reinterpret_cast<uintptr_t>(w.inv[k].weights)));
        put64(s, uint64_t(w.inv[k].state - w.state));
    }
    for (uint32_t k = 0; k < w.n_tripped; ++k)
        put64(s, w.tripped_ids[k]);
    for (uint32_t wi = 0; wi < w.n_worms; ++wi) {
        const WormRec &r = w.worms[wi];
        put_header(s, r.header);
        put64(s, uint64_t(r.basis_lots));
        put128(s, r.basis_cost);
        put32(s, r.faults);
        put32(s, r.n_orders);
        for (uint32_t j = 0; j < r.n_orders; ++j) {
            put32(s, r.orders[j].client);
            put64(s, r.orders[j].position);
            put32(s, r.orders[j].remaining);
            put8(s, r.orders[j].flags);
        }
        put32(s, w.levels[wi]);
        put8(s, w.was_active[wi]);
        put32(s, w.adm_of[wi]);
    }
    for (uint32_t i = 0; i < w.n_mkt; ++i) {
        const CbOrder &c = w.mkt[i];
        const TOrder &o = w.ord[i];
        put64(s, c.position);
        put32(s, c.account);
        put32(s, c.remaining);
        put32(s, o.acct);
        put32(s, o.client_id);
        put64(s, o.id);
        put8(s, o.flags);
        put32(s, w.mkt_client[i]);
        put8(s, w.mkt_flags[i]);
    }
    for (uint32_t k = 0; k < w.n_accts; ++k) {
        const Acct &a = w.accts[k];
        put8(s, a.worm);
        put8(s, a.tripped);
        put32(s, a.slot);
        put32(s, a.wi);
        put32(s, a.count);
        put64(s, uint64_t(a.row.net_lots));
        put64(s, uint64_t(a.row.collateral));
        put64(s, uint64_t(a.position));
        uint8_t v[VIEW_BYTES];
        view_bytes(a.view, v);
        s.add(v, VIEW_BYTES);
    }
    s.add(w.state, w.state_used);
    hash_end(s, out);
}

// The state after a tick: its output bytes, the manifest head, the market digest, the subroot.
std::string state_of(const Harness &h, const uint8_t *outp, uint32_t len) {
    uint8_t d[32];
    std::string r(reinterpret_cast<const char *>(outp), len);
    manifest_head(*h.bank, d);
    if (!grid_heads_agree(*h.bank, d))
        throw std::runtime_error("the grid's manifest head differs from the one-pass head");
    r.append(reinterpret_cast<const char *>(d), 32);
    market_digest(*h.market, d);
    r.append(reinterpret_cast<const char *>(d), 32);
    subroot(*h.bank, h.blobs, d);
    r.append(reinterpret_cast<const char *>(d), 32);
    return r;
}

struct Rng {
    uint64_t x;
    uint64_t next() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    }
    uint32_t below(uint32_t n) { return uint32_t(next() % n); }
};

// Generated results for the admitted invocations: intents near the book (PLACE, CANCEL, MODIFY
// on the worm's client ids, every flag, prices on and off the grid around the mark, sizes from
// one lot to unrepresentable, some non-canonical), some faults.
void fuzz_results(Work &w, const TestMarket &m, Rng &rng) {
    const int64_t mark_tick = m.spot_on ? (w.mark_atoms - m.spot.lo) / m.spot.step : w.mark_atoms / CO_K;
    for (uint32_t k = 0; k < w.admitted; ++k) {
        Result &r = w.res[k];
        r.status = rng.below(10) == 0 ? Status::FAULT_OUT_OF_GAS : Status::OK;
        r.intent_count = uint8_t(rng.below(9));
        std::memset(r.intents, 0, sizeof r.intents);
        for (uint32_t i = 0; i < r.intent_count; ++i) {
            uint8_t *b = reinterpret_cast<uint8_t *>(&r.intents[i]);
            const uint32_t roll = rng.below(20);
            const uint8_t action = roll < 10 ? 1 : roll < 14 ? 2 : roll < 18 ? 3 : uint8_t(rng.below(5));
            const uint8_t side = rng.below(25) == 0 ? 2 : uint8_t(rng.below(2));
            static const uint8_t flag_set[] = {0, 0, 0, POST_ONLY, POST_ONLY, IOC, REDUCE_ONLY,
                                               POST_ONLY | REDUCE_ONLY, IOC | REDUCE_ONLY, 3, 8};
            const uint8_t flags = flag_set[rng.below(sizeof flag_set)];
            const uint32_t client = rng.below(12) + (rng.below(8) == 0 ? 0 : 1);
            const uint64_t target = rng.below(13);
            int64_t tick = mark_tick + (rng.below(2) ? int64_t(rng.below(5)) - 2 : int64_t(rng.below(13)) - 6);
            int64_t price = grid_price(m, tick) + (rng.below(30) == 0 ? 1 : 0);
            if (rng.below(40) == 0)
                price = -price;
            static const int64_t size_set[] = {1, 1, 1, 2, 2, 3, 5, 8, 0, int64_t(UINT32_MAX),
                                               int64_t(UINT32_MAX) + 1, INT64_MAX};
            int64_t size = size_set[rng.below(sizeof size_set / sizeof size_set[0])];
            b[0] = action;
            b[1] = side;
            b[2] = flags;
            if (action == 2) { // CANCEL: canonical mostly
                b[1] = rng.below(10) == 0 ? side : 0;
                b[2] = rng.below(10) == 0 ? flags : 0;
                wr64(b + 8, target);
                if (rng.below(10) == 0)
                    wr32(b + 4, client);
            } else {
                wr32(b + 4, client);
                wr64(b + 8, action == 3 ? target : (rng.below(15) == 0 ? target : 0));
                wr64(b + 16, uint64_t(price));
                wr64(b + 24, uint64_t(size));
            }
            if (rng.below(50) == 0)
                b[3] = 1;
            if (rng.below(50) == 0)
                b[44] = 1;
        }
    }
}

template <class T> T *copy_of(const T &x) {
    T *c = new T;
    std::memcpy(static_cast<void *>(c), static_cast<const void *>(&x), sizeof(T));
    return c;
}

// What the compared rounds exercised (printed with the pass line).
struct CompareStats {
    size_t rounds, applied, refused, fills, placements, dropped, deferred, intents, accepted, staged_scalar,
        prepared_scalar;
};
CompareStats compare_stats{};

// At a TICK: the lanes against the scalar phases on copies of the state.
void compare_tick(const Harness &h, const TickInput &in, const std::string &where, unsigned lanes,
                  unsigned rounds, Rng &rng, bool invoke) {
    const auto fail = [&](const std::string &what) {
        throw std::runtime_error(where + " (TICK, " + std::to_string(lanes) + " lanes): " + what);
    };
    std::unique_ptr<uint8_t[]> buf(new uint8_t[OUT_BYTES]);
    for (unsigned round = 0; round <= rounds; ++round) {
        // a: scalar; b: lanes. Both from the same state and the same arena bytes.
        std::unique_ptr<Bank> ba(copy_of(*h.bank)), bb(copy_of(*h.bank));
        std::unique_ptr<TestMarket> ma(copy_of(*h.market)), mb(copy_of(*h.market));
        std::unique_ptr<Work> wa(new Work()), wb(new Work());
        std::unique_ptr<TickRecord> ra(new TickRecord()), rb(new TickRecord());
        std::unique_ptr<LaneWork> lb(new LaneWork());
        Harness a{ba.get(), h.blobs, ma.get(), wa.get(), ra.get(), nullptr, false};
        Harness b{bb.get(), h.blobs, mb.get(), wb.get(), rb.get(), lb.get(), false};
        // Some rounds start from a state the protocol never makes (what the lanes check for
        // and hand to the scalar prepare): a position twice in the book, two worms on one
        // sub-account, a client id twice in an ownership index, worm ids out of order.
        if (round > 0 && rng.below(8) == 0) {
            const uint32_t kind = rng.below(4);
            for (Harness *x : {&a, &b}) {
                Bank &bk = *x->bank;
                TestMarket &mk = *x->market;
                if (kind == 0 && mk.n_book >= 2)
                    mk.book[1].position = mk.book[0].position;
                if (kind == 1 && bk.n_worms >= 2)
                    bk.worms[1].sub_account = bk.worms[0].sub_account;
                if (kind == 2 && bk.n_worms >= 1 && bk.worms[0].n_orders >= 2)
                    bk.worms[0].orders[1].client = bk.worms[0].orders[0].client;
                if (kind == 3 && bk.n_worms >= 2)
                    bk.worms[1].header.worm_id = bk.worms[0].header.worm_id;
                bk.kept_ok = 0; // (as every mutator of the registry does)
            }
        }
        const Outcome pa =
            on_market(*a.market, [&](const auto &m) { return tick_prepare(*a.bank, a.blobs, m, in, *a.work); });
        const Outcome pb = run_lanes(lanes, [&](const HostLanes &g) {
            return on_market(*b.market, [&](const auto &m) {
                return tick_prepare_lanes(*b.bank, b.blobs, m, in, *b.work, *b.lanes, g);
            });
        });
        if (pa.cls != pb.cls || pa.code != pb.code)
            fail("prepare outcomes differ");
        if (!ok(pa))
            continue;
        const bool lanes_prepared = b.work->lanes_ok;
        uint8_t da[32], db[32];
        prepare_digest(*a.work, da);
        prepare_digest(*b.work, db);
        if (std::memcmp(da, db, 32) != 0)
            fail("prepared work differs (round " + std::to_string(round) + ")");
        for (uint32_t k = 0; invoke && k < a.work->admitted; ++k) {
            tick_invoke(*a.work, k, Workers{0, 1});
            tick_invoke(*b.work, k, Workers{0, 1});
        }
        if (round > 0) { // generated intents (the same for both), some capacity squeezes
            fuzz_results(*a.work, *a.market, rng);
            std::memcpy(static_cast<void *>(b.work->res), a.work->res, sizeof a.work->res);
            if (rng.below(4) == 0) {
                const uint32_t cap = a.market->n_book + rng.below(5) - (a.market->n_book >= 2 ? 2 : 0);
                a.work->order_capacity = b.work->order_capacity = cap;
            }
        }
        Outcome sa = on_market(*a.market, [&](const auto &m) { return tick_settle(*a.bank, m, *a.work, *a.rec); });
        if (ok(sa))
            sa = on_market(*a.market, [&](auto &m) { return tick_commit(*a.bank, m, *a.work, *a.rec); });
        Outcome sb = run_lanes(lanes, [&](const HostLanes &g) {
            return on_market(*b.market, [&](const auto &m) {
                return tick_settle_lanes(*b.bank, m, *b.work, *b.lanes, *b.rec, g);
            });
        });
        if (ok(sb))
            sb = on_market(*b.market, [&](auto &m) { return tick_commit(*b.bank, m, *b.work, *b.rec); });
        if (sa.cls != sb.cls || sa.code != sb.code)
            fail("settle outcomes differ (round " + std::to_string(round) + ")");
        BufSink oa{buf.get(), 0, OUT_BYTES, true};
        put_outcome(oa, sa);
        if (ok(sa))
            put_tick_record(oa, *a.rec);
        const std::string xa = state_of(a, buf.get(), oa.len);
        BufSink ob{buf.get(), 0, OUT_BYTES, true};
        put_outcome(ob, sb);
        if (ok(sb))
            put_tick_record(ob, *b.rec);
        const std::string xb = state_of(b, buf.get(), ob.len);
        if (xa != xb)
            fail("records or states differ (round " + std::to_string(round) + ")");
        CompareStats &st = compare_stats;
        ++st.rounds;
        if (ok(sa)) {
            ++st.applied;
            st.fills += a.rec->n_fills;
            st.placements += a.rec->n_placements;
            st.dropped += a.rec->n_dropped;
            st.intents += a.rec->n_outcomes;
            for (uint32_t k = 0; k < a.rec->n_outcomes; ++k) {
                st.deferred += a.rec->outcomes[k].disposition >= D_DEFERRED_INSERTED;
                st.accepted += a.rec->outcomes[k].disposition != D_REJECTED;
            }
        } else {
            ++st.refused;
        }
        st.staged_scalar += (b.lanes->flags & LF_FALLBACK) != 0;
        st.prepared_scalar += !lanes_prepared && !b.work->release_only;
        check_kept(*a.bank, 0);
        check_kept(*b.bank, 0);
    }
}

// A bank and a market at the card latency run's scale (drive_worm_vm_card.py lat_worm): 64 Tier 1
// and 16 Tier 2 worms, four resting quotes each (some post-only), 120 plain resting orders, the
// mark at tick 300. The worms are written into the registry as REGISTER leaves them (its checks
// are WVMCB001's business); their code never runs here: every tick's intents are generated.
void build_synthetic(Harness &h, Rng &rng) {
    Bank &b = *h.bank;
    TestMarket &m = *h.market;
    uint8_t chain[32] = {7};
    init(b, chain, 1);
    set_mark(b, 300, true);
    m.market = 1;
    m.exec = 1000;
    m.cap = TEST_BOOK;
    m.n_accounts = 0;
    m.n_book = 0;
    m.spot_on = 0;
    const StakeParams params = test_stake();
    for (uint32_t k = 0; k < 80; ++k) {
        const uint32_t owner = 100 + k, sub = 300 + k;
        set_funds(b, owner, 50000 * AMBA);
        set_alloc(b, sub, owner);
        WormRec &w = b.worms[k];
        std::memset(static_cast<void *>(&w), 0, sizeof w);
        const int64_t collateral = 1000000000000ll + k;
        WormHeader &hd = w.header;
        hd.worm_id = 1000 + k;
        hd.tier = k < 64 ? 1 : 2;
        hd.staked_amba = params.min_slot_stake * tier_weight(hd.tier);
        hd.max_position_notional = 10000000000000ull;
        hd.max_drawdown_bps = k % 7 == 0 ? 30 : 10000;
        hd.active = 1;
        hd.code_len = 8;
        hd.state_len = 48;
        hd.peak_equity = collateral;
        w.owner = owner;
        w.sub_account = sub;
        w.state_off = 48 * k;
        m.put_row(sub, Funded{0, collateral});
        for (uint32_t q = 0; q < 4; ++q) {
            const uint8_t side = q % 2 ? ASK : BID;
            const uint16_t tick = uint16_t(side == BID ? 296 - k % 4 - q / 2 : 304 + k % 4 + q / 2);
            const uint32_t lots = 1 + rng.below(3);
            const CbOrder o{++m.exec, sub, side, tick, lots};
            m.append(o);
            w.orders[w.n_orders++] = Owned{q + 1, side, uint8_t(k % 4 >= 2 ? POST_ONLY : 0), tick, o.position, lots};
        }
    }
    b.n_worms = 80;
    b.state_used = 80 * 48;
    for (uint32_t i = 0; i < b.state_used; ++i)
        b.state[i] = uint8_t(rng.next());
    for (uint32_t a = 500; a < 564; ++a)
        m.put_row(a, Funded{0, 100000000000ll});
    for (uint32_t i = 0; i < 120; ++i) {
        const uint8_t side = uint8_t(rng.below(2));
        const uint16_t tick = uint16_t(side == BID ? 280 + rng.below(20) : 301 + rng.below(20));
        m.append(CbOrder{++m.exec, 500 + rng.below(64), side, tick, 1 + rng.below(5)});
    }
}

// --synthetic TICKS: the synthetic state, then TICKS ticks; at each, the lanes against the scalar
// phases (compare_tick, `rounds` generated rounds), then the scalar tick with generated intents,
// its slot rows and a few continuous fills move the state on.
void verify_synthetic(unsigned ticks, unsigned lanes, unsigned rounds, uint64_t seed) {
    HostBox<Bank> bank;
    HostBox<Work> work;
    HostBox<TickRecord> rec;
    HostBox<TestMarket> market;
    std::unique_ptr<uint8_t[]> blob_bytes(new uint8_t[64]());
    Harness h{bank.p.get(), Blobs{blob_bytes.get(), 64, 64, BlobIndex{}}, market.p.get(), work.p.get(), rec.p.get(),
              nullptr, false};
    Rng rng{seed ? seed : 0x2545f4914f6cdd1dull};
    build_synthetic(h, rng);
    size_t fills = 0, placed = 0, applied = 0;
    for (unsigned t = 0; t < ticks; ++t) {
        TickInput in{};
        in.tick_id = h.market->exec + 1;
        for (unsigned i = 0; i < 32; ++i)
            in.block_hash[i] = uint8_t(rng.next());
        in.units = 8388608;
        in.margin_bps = 1000;
        in.time_ms = 1000ull * (t + 1);
        compare_tick(h, in, "synthetic tick " + std::to_string(t), lanes, rounds, rng, false);
        // The state moves on by the scalar tick (generated intents: its placements rest in its own event) and fills.
        if (ok(tick_prepare(*h.bank, h.blobs, *h.market, in, *h.work))) {
            fuzz_results(*h.work, *h.market, rng);
            if (ok(tick_settle(*h.bank, *h.market, *h.work, *h.rec)) &&
                ok(tick_commit(*h.bank, *h.market, *h.work, *h.rec))) {
                ++applied;
                fills += h.rec->n_fills;
                placed += h.rec->n_placements;
            }
        }
        for (unsigned f = 0; f < 4 && h.market->n_book; ++f) { // a continuous fill of one lot
            CbOrder &o = h.market->book[rng.below(h.market->n_book)];
            const uint32_t taker = 500 + rng.below(64);
            const int64_t lots = o.side == BID ? -1 : 1, cash = lots * int64_t(o.tick) * CO_K;
            Funded tr = h.market->row(taker), mk = h.market->row(o.account);
            tr.net_lots += lots;
            tr.collateral -= cash;
            mk.net_lots -= lots;
            mk.collateral += cash;
            h.market->put_row(taker, tr);
            h.market->put_row(o.account, mk);
            if (--o.remaining == 0)
                h.market->remove(o);
        }
        check_kept(*h.bank, t);
    }
    const CompareStats &st = compare_stats;
    std::printf("PASS synthetic: %u ticks (80 worms, %u resting orders at the end; %zu applied, %zu fills, %zu "
                "placed); lanes (%u) = one thread in %zu rounds (%zu applied; %zu intents, %zu accepted, %zu "
                "deferred, %zu fills, %zu placements, %zu dropped; scalar fallbacks: %zu prepares, %zu stagings)\n",
                ticks, h.market->n_book, applied, fills, placed, lanes, st.rounds, st.applied, st.intents,
                st.accepted, st.deferred, st.fills, st.placements, st.dropped, st.prepared_scalar, st.staged_scalar);
}

void verify_host(const Bundle &bundle, unsigned lanes, unsigned rounds, uint64_t seed,
                 size_t &compared) {
    HostBox<Bank> bank;
    HostBox<Work> work;
    HostBox<TickRecord> rec;
    HostBox<TestMarket> market;
    HostBox<LaneWork> lane_work;
    std::unique_ptr<uint8_t[]> blob_bytes(new uint8_t[TEST_BLOB_BYTES]);
    Harness h{bank.p.get(), Blobs{blob_bytes.get(), 0, TEST_BLOB_BYTES, BlobIndex{}}, market.p.get(),
              work.p.get(), rec.p.get(), lane_work.p.get(), false};
    Bytes out(OUT_BYTES);
    Rng rng{seed ? seed : 0x9e3779b97f4a7c15ull};
    for (size_t i = 0; i < bundle.commands.size(); ++i) {
        const Command &c = bundle.commands[i];
        const uint8_t *p = bundle.bytes.data() + c.payload;
        BufSink sink{out.data(), 0, OUT_BYTES, true};
        uint32_t e;
        if (c.op == 10) {
            TickInput in;
            if (rounds && tick_input(p, uint32_t(c.len), in)) {
                compare_tick(h, in, "command " + std::to_string(i), lanes ? lanes : 4, rounds, rng, true);
                ++compared;
            }
            if (lanes && !rounds) {
                e = tick_lanes(h, p, uint32_t(c.len), sink, lanes);
            } else {
                bool proceed;
                e = tick_begin(h, p, uint32_t(c.len), sink, proceed);
                if (e == E_OK && proceed) {
                    for (uint32_t k = 0; k < h.work->admitted; ++k)
                        tick_invoke(*h.work, k, Workers{0, 1});
                    e = tick_end(h, sink);
                }
            }
        } else {
            e = exec_command(h, c.op, p, uint32_t(c.len), sink);
        }
        if (e == E_OK && !sink.fits)
            e = E_OUTPUT;
        if (e != E_OK)
            harness_error(bundle, i, e);
        compare(bundle, i, out.data(), sink.len);
        check_kept(*h.bank, i);
    }
}

// The bundle replayed twice into one blob arena with a content index, the way every walk of a market shares one: each
// write of the second pass finds its object already there (blob_find) and appends nothing, and both passes produce every
// expected byte (where an object lies is no consensus).
void verify_shared_arena(const Bundle &bundle) {
    HostBox<Bank> bank;
    HostBox<Work> work;
    HostBox<TickRecord> rec;
    HostBox<TestMarket> market;
    HostBox<LaneWork> lane_work;
    constexpr uint64_t ARENA = 64ull << 20;
    constexpr uint32_t KEYS = 16384;
    std::unique_ptr<uint8_t[]> blob_bytes(new uint8_t[ARENA]);
    std::unique_ptr<BlobKey[]> keys(new BlobKey[KEYS]());
    uint32_t n_keys = 0;
    Harness h{bank.p.get(), Blobs{blob_bytes.get(), 0, ARENA, BlobIndex{keys.get(), KEYS, &n_keys}}, market.p.get(),
              work.p.get(), rec.p.get(), lane_work.p.get(), true};
    Bytes out(OUT_BYTES);
    uint64_t used[2] = {0, 0};
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < bundle.commands.size(); ++i) {
            const Command &c = bundle.commands[i];
            const uint8_t *p = bundle.bytes.data() + c.payload;
            BufSink sink{out.data(), 0, OUT_BYTES, true};
            uint32_t e;
            if (c.op == 10) {
                bool proceed;
                e = tick_begin(h, p, uint32_t(c.len), sink, proceed);
                if (e == E_OK && proceed) {
                    for (uint32_t k = 0; k < h.work->admitted; ++k)
                        tick_invoke(*h.work, k, Workers{0, 1});
                    e = tick_end(h, sink);
                }
            } else {
                e = exec_command(h, c.op, p, uint32_t(c.len), sink);
            }
            if (e == E_OK && !sink.fits)
                e = E_OUTPUT;
            if (e != E_OK)
                harness_error(bundle, i, e);
            compare(bundle, i, out.data(), sink.len);
        }
        used[pass] = h.blobs.used;
    }
    if (used[1] != used[0] || !n_keys)
        throw std::runtime_error("shared arena: the second pass appended " + std::to_string(used[1] - used[0]) +
                                 " bytes (" + std::to_string(n_keys) + " objects indexed)");
    std::printf("PASS shared arena: the bundle twice into one arena, every expected byte; the second pass appended "
                "nothing (%llu bytes, %u objects indexed)\n", (unsigned long long)used[0], n_keys);
}

#ifndef TC_WORM_VM_HOST_ONLY
void cuda_check(cudaError_t err, const char *what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
template <class T> struct DeviceBox {
    T *ptr = nullptr;
    explicit DeviceBox(size_t n = 1) { cuda_check(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc"); }
    DeviceBox(const DeviceBox &) = delete;
    DeviceBox &operator=(const DeviceBox &) = delete;
    ~DeviceBox() { cudaFree(ptr); }
};
struct DeviceResult {
    uint32_t error, len, proceed;
};

// One thread runs the command (or a TICK's prepare / finish phase).
__global__ void k_command(Harness *h, uint8_t op, const uint8_t *p, uint32_t len, uint8_t *out,
                          DeviceResult *r) {
    if (blockIdx.x || threadIdx.x)
        return;
    BufSink sink{out, 0, OUT_BYTES, true};
    uint32_t e;
    if (op == 10) {
        bool proceed = false;
        e = tick_begin(*h, p, len, sink, proceed);
        r->proceed = proceed;
    } else {
        e = exec_command(*h, op, p, len, sink);
        r->proceed = 0;
    }
    r->error = e == E_OK && !sink.fits ? E_OUTPUT : e;
    r->len = sink.len;
}
__global__ void k_tick_finish(Harness *h, uint8_t *out, DeviceResult *r) {
    if (blockIdx.x || threadIdx.x)
        return;
    BufSink sink{out, 0, OUT_BYTES, true};
    const uint32_t e = tick_end(*h, sink);
    r->error = e == E_OK && !sink.fits ? E_OUTPUT : e;
    r->len = sink.len;
    r->proceed = 0;
}
// One block's threads as the lanes (the sink runs the tick's prepare and settle on one block
// of the execution walk's grid).
struct BlockLanes {
#ifdef __CUDA_ARCH__
    __host__ __device__ unsigned rank() const { return threadIdx.x; }
    __host__ __device__ unsigned size() const { return blockDim.x; }
    __host__ __device__ void sync() const { __syncthreads(); }
#else // (never run on the host; nvcc also compiles a host copy of the templates)
    __host__ __device__ unsigned rank() const { return 0; }
    __host__ __device__ unsigned size() const { return 1; }
    __host__ __device__ void sync() const {}
#endif
};
__global__ void k_prepare_lanes(Harness *h, const uint8_t *p, uint32_t len, uint8_t *out, DeviceResult *r) {
    if (blockIdx.x)
        return;
    TickInput in;
    if (!tick_input(p, len, in)) {
        if (!threadIdx.x) {
            r->error = E_PAYLOAD;
            r->len = 0;
            r->proceed = 0;
        }
        return;
    }
    const Outcome o = on_market(*h->market, [&](const auto &m) {
        return tick_prepare_lanes(*h->bank, h->blobs, m, in, *h->work, *h->lanes, BlockLanes{});
    });
    if (threadIdx.x)
        return;
    BufSink sink{out, 0, OUT_BYTES, true};
    if (!ok(o))
        put_outcome(sink, o);
    r->error = !sink.fits ? E_OUTPUT : E_OK;
    r->len = sink.len;
    r->proceed = ok(o);
}
__global__ void k_settle_lanes(Harness *h, uint8_t *out, DeviceResult *r) {
    if (blockIdx.x)
        return;
    const Outcome o = on_market(*h->market, [&](const auto &m) {
        return tick_settle_lanes(*h->bank, m, *h->work, *h->lanes, *h->rec, BlockLanes{});
    });
    if (threadIdx.x)
        return;
    Outcome c = o;
    if (ok(o))
        c = on_market(*h->market, [&](auto &m) { return tick_commit(*h->bank, m, *h->work, *h->rec); });
    BufSink sink{out, 0, OUT_BYTES, true};
    put_outcome(sink, c);
    if (ok(c))
        put_tick_record(sink, *h->rec);
    r->error = c.cls == CLASS_PROVISION ? E_CAPACITY : !sink.fits ? E_OUTPUT : E_OK;
    r->len = sink.len;
    r->proceed = 0;
}
// The invocation phase: block i runs admitted invocation i as one warp (tc_worm_vm_tick's
// shape, with the scratch, VM state and context in Work). Blocks past the count return.
__global__ void k_tick_invoke(Work *w) {
    const unsigned i = blockIdx.x;
    if (i >= w->admitted)
        return;
    tick_invoke(*w, i, Workers{threadIdx.x, 32});
}

void verify_gpu(const Bundle &bundle, bool lanes) {
    int devices = 0;
    const cudaError_t err = cudaGetDeviceCount(&devices);
    if (err != cudaSuccess || devices == 0)
        throw std::runtime_error("no CUDA device available");
    cuda_check(cudaDeviceSetLimit(cudaLimitStackSize, 4 * 1024), "stack size");
    DeviceBox<Bank> bank;
    DeviceBox<Work> work;
    DeviceBox<TickRecord> rec;
    DeviceBox<TestMarket> market;
    DeviceBox<uint8_t> blobs(TEST_BLOB_BYTES), stream(bundle.bytes.size()), out(OUT_BYTES);
    DeviceBox<DeviceResult> result;
    DeviceBox<Harness> harness;
    DeviceBox<LaneWork> lane_work;
    const Harness h{bank.ptr,  Blobs{blobs.ptr, 0, TEST_BLOB_BYTES, BlobIndex{}}, market.ptr, work.ptr, rec.ptr,
                    lane_work.ptr, false};
    cuda_check(cudaMemcpy(harness.ptr, &h, sizeof h, cudaMemcpyHostToDevice), "upload harness");
    cuda_check(cudaMemcpy(stream.ptr, bundle.bytes.data(), bundle.bytes.size(),
                          cudaMemcpyHostToDevice),
               "upload stream");
    Bytes host_out(OUT_BYTES);
    for (size_t i = 0; i < bundle.commands.size(); ++i) {
        const Command &c = bundle.commands[i];
        if (lanes && c.op == 10) {
            k_prepare_lanes<<<1, 128>>>(harness.ptr, stream.ptr + c.payload, uint32_t(c.len), out.ptr,
                                        result.ptr);
            cuda_check(cudaGetLastError(), "launch k_prepare_lanes");
        } else {
            k_command<<<1, 1>>>(harness.ptr, c.op, stream.ptr + c.payload, uint32_t(c.len), out.ptr,
                                result.ptr);
            cuda_check(cudaGetLastError(), "launch k_command");
        }
        DeviceResult r;
        cuda_check(cudaMemcpy(&r, result.ptr, sizeof r, cudaMemcpyDeviceToHost), "k_command");
        if (r.error == E_OK && r.proceed) {
            k_tick_invoke<<<WORMS, 32>>>(work.ptr);
            cuda_check(cudaGetLastError(), "launch k_tick_invoke");
            if (lanes) {
                k_settle_lanes<<<1, 128>>>(harness.ptr, out.ptr, result.ptr);
                cuda_check(cudaGetLastError(), "launch k_settle_lanes");
            } else {
                k_tick_finish<<<1, 1>>>(harness.ptr, out.ptr, result.ptr);
                cuda_check(cudaGetLastError(), "launch k_tick_finish");
            }
            cuda_check(cudaMemcpy(&r, result.ptr, sizeof r, cudaMemcpyDeviceToHost),
                       "k_tick_finish");
        }
        if (r.error != E_OK)
            harness_error(bundle, i, r.error);
        cuda_check(cudaMemcpy(host_out.data(), out.ptr, r.len, cudaMemcpyDeviceToHost), "output");
        compare(bundle, i, host_out.data(), r.len);
    }
}
#endif

int run(int argc, char **argv) {
    bool gpu = false, gpu_lanes = false;
    unsigned lanes = 0, rounds = 0, synthetic = 0;
    uint64_t seed = 0;
    std::string path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gpu")
            gpu = true;
        else if (arg == "--lanes" && gpu)
            gpu_lanes = true;
        else if (arg == "--lanes" && i + 1 < argc)
            lanes = unsigned(std::stoul(argv[++i]));
        else if (arg == "--compare" && i + 1 < argc)
            rounds = unsigned(std::stoul(argv[++i]));
        else if (arg == "--seed" && i + 1 < argc)
            seed = std::stoull(argv[++i]);
        else if (arg == "--synthetic" && i + 1 < argc)
            synthetic = unsigned(std::stoul(argv[++i]));
        else if (arg == "--verify" && i + 1 < argc)
            path = argv[++i];
        else
            path.clear(), i = argc;
    }
    if (synthetic) {
        verify_synthetic(synthetic, lanes ? lanes : 4, rounds ? rounds : 4, seed);
        return 0;
    }
    if (path.empty() || lanes > 1024) {
        std::fprintf(stderr, "usage: coreb_selftest [--gpu [--lanes]] [--lanes N] [--compare K [--seed S]] "
                             "--verify FILE\n       coreb_selftest --synthetic TICKS [--lanes N] [--compare K] "
                             "[--seed S]\n");
        return 2;
    }
    const Bundle bundle = read_bundle(path);
    if (gpu) {
#ifdef TC_WORM_VM_HOST_ONLY
        (void)gpu_lanes;
        throw std::runtime_error("--gpu needs the CUDA build");
#else
        verify_gpu(bundle, gpu_lanes);
        std::printf("PASS WVMCB001 (GPU%s): %zu commands\n", gpu_lanes ? ", lanes: one block of 128" : "",
                    bundle.commands.size());
#endif
    } else {
        size_t compared = 0;
        verify_host(bundle, lanes, rounds, seed, compared);
        if (!lanes && !rounds)
            verify_shared_arena(bundle);
        if (rounds) {
            const CompareStats &st = compare_stats;
            std::printf("PASS WVMCB001: %zu commands; lanes (%u) = one thread at %zu ticks, %u generated "
                        "intent rounds each (%zu settled: %zu applied, %zu refused; %zu intents, %zu accepted, "
                        "%zu deferred, %zu fills, %zu placements, %zu dropped; scalar fallbacks: %zu prepares, "
                        "%zu stagings)\n",
                        bundle.commands.size(), lanes ? lanes : 4, compared, rounds, st.rounds, st.applied,
                        st.refused, st.intents, st.accepted, st.deferred, st.fills, st.placements, st.dropped,
                        st.prepared_scalar, st.staged_scalar);
        }
        else if (lanes)
            std::printf("PASS WVMCB001: %zu commands (ticks on %u lanes)\n", bundle.commands.size(), lanes);
        else
            std::printf("PASS WVMCB001: %zu commands\n", bundle.commands.size());
    }
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
