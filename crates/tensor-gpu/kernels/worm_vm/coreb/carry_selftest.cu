// Host test of the v2 section (carry.cuh, Slice 3): a bank exported and installed into a fresh bank and another blob
// arena is the same bank (carried manifest head, subroot, active count, the section's bytes again), at the same chain
// and at another (a re-anchored chain); and every corruption is refused with its reason. Build as C++17 with
// -DTC_WORM_VM_HOST_ONLY=1 (scripts/worm_vm_carry_check.sh, which scripts/worm_vm_coreb_check.sh --host-replay runs).
//   carry_selftest                 the checks; exit 1 on any failure
//   carry_selftest --emit FILE     also writes the active+paused bank's section to FILE and prints its head, subroot,
//                                  active count and length as one JSON line (the Python codec's cross-check:
//                                  tests/testnet/cb/service/test_worm_vm_carry.py)
#include "coreb.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace tc_worm;
using namespace tc_worm::coreb;

constexpr uint32_t MARKET = 1;
constexpr uint64_t EXECUTED = 5000;
constexpr uint64_t ARENA = 4ull << 20;
int failures = 0;

void check(bool ok, const char *what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

struct Arena {
    std::vector<uint8_t> bytes = std::vector<uint8_t>(ARENA);
    Blobs blobs{nullptr, 0, ARENA, BlobIndex{}};
    explicit Arena(uint64_t skew = 0) {
        blobs.bytes = bytes.data();
        blobs.used = skew; // another node's arena: other offsets
    }
};

uint64_t append(Blobs &a, const std::vector<uint8_t> &v) {
    const uint64_t base = align8(a.used);
    std::memcpy(a.bytes + base, v.data(), v.size());
    a.used = base + v.size();
    return base;
}

std::vector<uint8_t> program(uint32_t jumps) {
    // `jumps` JMP +0 words, then HALT: valid bytecode (verify_bytecode).
    std::vector<uint8_t> code(8 * (jumps + 1), 0);
    for (uint32_t i = 0; i < jumps; ++i)
        code[8 * i] = uint8_t(Opcode::JMP);
    code[8 * jumps] = uint8_t(Opcode::HALT);
    return code;
}

void add_worm(Bank &b, Blobs &a, uint64_t id, uint32_t owner, uint32_t sub, uint8_t tier, bool active,
              const std::vector<uint8_t> &code, const std::vector<uint8_t> &weights, uint32_t state_len,
              uint32_t orders) {
    uint32_t at;
    worm_find(b, id, at);
    for (uint32_t i = b.n_worms; i > at; --i)
        b.worms[i] = b.worms[i - 1];
    ++b.n_worms;
    WormRec &w = b.worms[at];
    std::memset(&w, 0, sizeof w);
    WormHeader &h = w.header;
    h.worm_id = id;
    owner_id(b.chain, b.market, owner, h.owner_account);
    h.staked_amba = 10000 * AMBA * tier_weight(tier);
    code_hash(code.data(), uint32_t(code.size()), h.bytecode_hash);
    weights_hash(weights.data(), uint32_t(weights.size()), h.weights_hash);
    h.max_position_notional = 5 * USDC;
    h.max_drawdown_bps = 2500;
    h.tier = tier;
    h.active = active;
    h.code_len = uint32_t(code.size());
    h.weights_len = uint32_t(weights.size());
    h.state_len = state_len;
    h.peak_equity = 1000000 + int64_t(id);
    w.owner = owner;
    w.sub_account = sub;
    // The same bytes twice in the arena (two uploads of one object): the section carries them once.
    w.code_off = append(a, code);
    w.weights_off = append(a, weights);
    w.state_off = b.state_used;
    for (uint32_t i = 0; i < state_len; ++i)
        b.state[b.state_used + i] = uint8_t(id * 31 + i);
    b.state_used += state_len;
    w.basis_lots = active ? 3 : -2;
    w.basis_cost = s128(u128(0) - (u128(7) << 70)); // a cost past 64 bits, negative
    w.faults = active ? 0 : 3;
    w.n_orders = orders;
    for (uint32_t j = 0; j < orders; ++j)
        w.orders[j] = Owned{10 + 3 * j, uint8_t(j & 1), uint8_t(j % 3), uint16_t(290 + j), 100 + 7 * id + j, 2 + j};
}

// The banks under test. `kind`: 0 active and paused, 1 paused only, 2 opened but empty, 3 init only.
void build(Bank &b, Blobs &a, int kind) {
    uint8_t chain[32];
    for (int i = 0; i < 32; ++i)
        chain[i] = uint8_t(0xa0 + i);
    init(b, chain, MARKET);
    if (kind == 3)
        return;
    StakeParams k = test_stake();
    k.epoch_ms = 60000;
    set_params(b, k);
    set_funds(b, 11, 50000 * AMBA);
    set_funds(b, 10, 90000 * AMBA);
    b.funds[0].unstaking = 7 * AMBA; // owner 10: withdrawn stake waiting for its epoch
    b.funds[0].unlock_epoch = 41;
    set_alloc(b, 23, 10);
    set_alloc(b, 20, 10);
    set_alloc(b, 21, 10);
    set_alloc(b, 22, 11);
    set_mark(b, 300, true);
    b.last_tick = 4990;
    b.last_time_ms = 2500000;
    b.epoch = 41;
    for (unsigned i = 0; i < 3; ++i) {
        b.tape[i].price = 300 * 2000 + i;
        b.tape[i].size = 2 + i;
        b.tape[i].side = uint8_t(i & 1);
    }
    if (kind == 2)
        return;
    const std::vector<uint8_t> shared = program(2), other = program(5);
    std::vector<uint8_t> w1(1000), w2(333), w3(0);
    for (size_t i = 0; i < w1.size(); ++i)
        w1[i] = uint8_t(i * 7);
    for (size_t i = 0; i < w2.size(); ++i)
        w2[i] = uint8_t(i * 13 + 1);
    if (kind == 1) {
        add_worm(b, a, 9, 11, 22, 2, false, shared, w2, 16384, 0);
        return;
    }
    add_worm(b, a, 12, 10, 21, 1, true, other, w3, 64, 2);
    add_worm(b, a, 7, 10, 20, 1, true, shared, w1, 4096, 3);
    add_worm(b, a, 9, 11, 22, 2, false, shared, w2, 16384, 0);
    // The term-local part the section drops: a staged part.
    b.staging.count = 1;
    b.staging.used[0] = 1;
    b.staging.order[0] = 0;
    std::memset(&b.staging.parts[0], 0x5a, sizeof b.staging.parts[0]);
    if (kind == 5) {
        // RETIRE frees the retired worm's state: worm 12, the first registered (state bytes 0..64), stopped and
        // retired; worms 7 and 9 keep their state bytes, moved down by 64.
        uint32_t at = 0;
        check(worm_find(b, 12, at), "retired first: worm 12 registered");
        b.worms[at].header.staked_amba = 0;
        b.worms[at].header.active = 0;
        b.worms[at].n_orders = 0;
        uint8_t body[64] = {OP_RETIRE, AUTH_ROOT};
        wr64(body + 8, 12);
        uint32_t sub = UINT32_MAX;
        const uint32_t before = b.state_used;
        check(ok(control(b, a, 10, body, &sub)), "retired first: the stopped worm 12 RETIREd");
        bool same = b.state_used == before - 64 && b.n_worms == 2;
        const uint32_t want_off[2] = {0, 4096};
        const uint64_t ids[2] = {7, 9};
        for (int k = 0; k < 2; ++k) {
            same = same && worm_find(b, ids[k], at) && b.worms[at].state_off == want_off[k];
            for (uint32_t i = 0; same && i < b.worms[at].header.state_len; ++i)
                same = b.state[b.worms[at].state_off + i] == uint8_t(ids[k] * 31 + i);
        }
        check(same, "retired first: its 64 state bytes freed, worms 7 and 9's state moved down intact");
        return;
    }
    if (kind != 4)
        return;
    // Kind 4 (docs/worm.md): owner 10's bridged AMBA, and worm 9 (paused) RETIREd once stopped:
    // an active worm's RETIRE is refused (34), a stopped one's leaves the registry and frees its sub-account.
    uint64_t credited = 0;
    check(ok(fund(b, 10, 5 * AMBA, &credited)) && credited == 5 * AMBA, "retired+bridged: 5 AMBA credited to owner 10");
    uint8_t body[64] = {OP_RETIRE, AUTH_ROOT};
    wr64(body + 8, 7);
    uint32_t sub = UINT32_MAX;
    const Outcome busy = control(b, a, 10, body, &sub);
    check(busy.cls == CLASS_REFUSED && busy.code == R_NOT_STOPPED, "retired+bridged: an active worm's RETIRE: 34");
    uint32_t at = 0;
    check(worm_find(b, 9, at), "retired+bridged: worm 9 registered");
    b.worms[at].header.staked_amba = 0; // stopped: its whole stake withdrawn (STAKE_DELTA's effect)
    b.worms[at].n_orders = 0;
    wr64(body + 8, 9);
    check(is_bound(b, 22), "retired+bridged: worm 9's sub-account 22 bound before");
    check(ok(control(b, a, 11, body, &sub)), "retired+bridged: the stopped worm 9 RETIREd");
    check(!worm_find(b, 9, at) && !is_bound(b, 22) && b.n_worms == 2, "retired+bridged: gone, sub-account 22 free");
}

const CarryWords WORDS{524288, 77, 10000};
CarryScratch scratch; // the tables export and install work in (the sink's are in global memory)
const uint8_t CHAIN_B[32] = {9, 8, 7, 6, 5, 4, 3, 2, 1};

std::vector<uint8_t> section_of(const Bank &b, const Blobs &a, const CarryWords &w = WORDS) {
    const uint64_t n = section_length(b, a, w, scratch);
    std::vector<uint8_t> out(n);
    BufSink s{out.data(), 0, uint32_t(n), true};
    if (!n || !put_section(s, b, a, w, scratch) || !s.fits || s.len != n)
        out.clear();
    return out;
}

std::string hex(const uint8_t *p, size_t n) {
    static const char *d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += d[p[i] >> 4];
        s += d[p[i] & 15];
    }
    return s;
}

// The manifest's declared head, recomputed after an edit (so a test reaches the checks past the head).
void rehead(std::vector<uint8_t> &x) {
    const uint64_t moff = rd64(x.data() + 64), mlen = rd64(x.data() + 72);
    manifest_head_of_bytes(x.data() + moff, mlen, x.data() + 32);
}

uint32_t install(const std::vector<uint8_t> &x, Bank &into, Blobs &a, const uint8_t *chain, CarryWords &w) {
    uint8_t head[32];
    return install_section(into, a, x.data(), x.size(), MARKET, EXECUTED, chain, w, head, scratch);
}

// Byte offsets inside the active+paused bank's manifest (manifest.rs): the fixed head (312 bytes), funds, allocations,
// then the first registry entry (worm 7).
constexpr uint64_t FIXED = 312;
uint64_t first_worm(const Bank &b) { return FIXED + 4 + 32ull * b.n_funds + 4 + 8ull * b.n_allocs + 4; }

void round_trip(int kind, const char *name, std::vector<uint8_t> *keep) {
    auto bank = std::make_unique<Bank>();
    Arena arena;
    build(*bank, arena.blobs, kind);
    const auto x = section_of(*bank, arena.blobs);
    char label[160];
    std::snprintf(label, sizeof label, "%s: exported (%zu bytes)", name, x.size());
    check(!x.empty(), label);
    if (x.empty())
        return;
    uint8_t want_head[32], want_sub[32];
    carried_head(*bank, nullptr, want_head);
    subroot(*bank, arena.blobs, want_sub);
    for (int other = 0; other < 2; ++other) {
        auto into = std::make_unique<Bank>();
        Arena fresh(1235 + 64 * other); // a different arena: other code and weights offsets
        std::memset(into.get(), 0xee, sizeof(Bank));
        CarryWords w{};
        const uint8_t *chain = other ? CHAIN_B : bank->chain;
        const uint32_t r = install(x, *into, fresh.blobs, chain, w);
        std::snprintf(label, sizeof label, "%s: installed at %s chain (reason %u)", name, other ? "another" : "its", r);
        check(r == 0, label);
        if (r)
            continue;
        uint8_t head[32], sub[32], again_head[32];
        carried_head(*into, bank->chain, head);
        subroot(*into, fresh.blobs, sub);
        manifest_head(*into, again_head);
        std::snprintf(label, sizeof label, "%s: same carried head, subroot, active count, words (%s chain)", name,
                      other ? "another" : "its");
        check(std::memcmp(head, want_head, 32) == 0 && std::memcmp(sub, want_sub, 32) == 0 &&
                  active_count(*into) == active_count(*bank) && w.units == WORDS.units && w.mark_n == WORDS.mark_n &&
                  w.margin_bps == WORDS.margin_bps,
              label);
        uint8_t own[32];
        carried_head(*into, nullptr, own);
        std::snprintf(label, sizeof label, "%s: the installed bank names the opening's chain and holds no staged part "
                      "(its manifest head is its carried head)", name);
        check(std::memcmp(into->chain, chain, 32) == 0 && std::memcmp(own, again_head, 32) == 0 &&
                  into->staging.count == 0,
              label);
        uint64_t charged = 0;
        for (uint64_t at = rd64(x.data() + 96), j = 0; j < rd32(x.data() + 28); ++j) {
            const uint32_t len = rd32(x.data() + at + 4);
            charged += blob_charge(len);
            at += align8(BLOB_HEAD + uint64_t(len));
        }
        std::snprintf(label, sizeof label, "%s: the term's storage opens with the carried blobs' charge (%llu), no "
                      "owner's share, the market's caps (%s chain)", name, (unsigned long long)charged,
                      other ? "another" : "its");
        check(into->blob_term == charged && into->n_blob_use == 0 && into->blob_cap == TERM_BLOB_BYTES &&
                  into->owner_cap == OWNER_BLOB_BYTES && into->state_cap == STATE_BYTES,
              label);
        if (!other) {
            const auto y = section_of(*into, fresh.blobs, w);
            std::snprintf(label, sizeof label, "%s: the installed bank exports the same bytes", name);
            check(y == x, label);
        }
    }
    if (kind == 4) {
        // Worm 9's weights left with it: 2 code blobs + 2 weights blobs; 2 entries, 2 active; the bridged AMBA carried.
        check(rd32(x.data() + 28) == 4 && rd32(x.data() + 112) == 2 && rd32(x.data() + 116) == 2,
              "retired+bridged: 4 blobs, 2 entries, 2 active");
    }
    if (kind == 0) {
        // Code shared by two entries travels once: 2 code blobs + 3 weights blobs (one empty).
        check(rd32(x.data() + 28) == 5, "active+paused: one blob per hash (5 for 6 references)");
        check(rd32(x.data() + 112) == 3 && rd32(x.data() + 116) == 2, "active+paused: 3 entries, 2 active");
        if (keep)
            *keep = x;
    }
}

void corruptions() {
    auto bank = std::make_unique<Bank>();
    Arena arena;
    build(*bank, arena.blobs, 0);
    const auto x = section_of(*bank, arena.blobs);
    const uint64_t moff = rd64(x.data() + 64), boff = rd64(x.data() + 96);
    const uint64_t worm = moff + first_worm(*bank); // worm 7's header in the section
    const uint64_t order = worm + 152 + 4 + 4 + 8 + 16 + 4 + 4; // its first ownership entry
    struct Case {
        const char *what;
        uint32_t want;
        void (*edit)(std::vector<uint8_t> &, uint64_t, uint64_t, uint64_t, uint64_t);
    };
    const Case cases[] = {
        {"a blob byte flipped: its hash", X_BLOB_HASH,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t b, uint64_t, uint64_t) { y[b + BLOB_HEAD + 3] ^= 1; }},
        {"a blob's hash field flipped (no blob of the entry's hash)", X_BLOB_HASH,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t b, uint64_t, uint64_t) { y[b + 8] ^= 0x80; }},
        {"mapping: an entry's sub-account not allocated to its owner (head recomputed)", X_WORMS,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t w, uint64_t) {
             wr32(y.data() + w + 152 + 4, 22); // sub-account 22 is owner 11's
             rehead(y);
         }},
        {"mapping: an entry's code hash names no blob (head recomputed)", X_MAPPING,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t w, uint64_t) {
             y[w + 48] ^= 1; // header.bytecode_hash
             rehead(y);
         }},
        {"mapping: an entry's weights length disagrees with its blob (head recomputed)", X_WORMS,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t w, uint64_t) {
             wr32(y.data() + w + 128, 0x7fffffff); // header.weights_len past the tier's image
             rehead(y);
         }},
        {"paused byte flipped (worm 9: 0 -> 1)", X_HEAD,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t w, uint64_t) {
             // Worm 9 (the second entry by id, paused): after worm 7 (3 orders, 4,096 state bytes).
             const uint64_t w9 = w + 152 + 4 + 4 + 8 + 16 + 4 + 4 + 3 * 24 + 4 + 4096;
             if (rd64(y.data() + w9) == 9 && y[w9 + 123] == 0)
                 y[w9 + 123] = 1;
         }},
        {"paused byte 2 (no worm holds it; head recomputed)", X_WORMS,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t w, uint64_t) {
             y[w + 123] = 2;
             rehead(y);
         }},
        {"an ownership position flipped", X_HEAD,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t o) { y[o + 8] ^= 4; }},
        {"an ownership position past the opening's (head recomputed)", X_ORDERS,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t o) {
             wr64(y.data() + o + 8, EXECUTED + 1);
             rehead(y);
         }},
        {"a manifest byte flipped (an owner's funds)", X_HEAD,
         [](std::vector<uint8_t> &y, uint64_t m, uint64_t, uint64_t, uint64_t) { y[m + FIXED + 4 + 8] ^= 1; }},
        {"the declared head flipped", X_HEAD,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) { y[40] ^= 1; }},
        {"a bridged-AMBA count with no entry (the word once reserved; head recomputed)", X_AMBA,
         [](std::vector<uint8_t> &y, uint64_t m, uint64_t, uint64_t, uint64_t) {
             const uint64_t mlen = rd64(y.data() + 72);
             wr32(y.data() + m + mlen - 8, 1);
             rehead(y);
         }},
        {"the last reserved word set (head recomputed)", X_STAGED,
         [](std::vector<uint8_t> &y, uint64_t m, uint64_t, uint64_t, uint64_t) {
             const uint64_t mlen = rd64(y.data() + 72);
             wr32(y.data() + m + mlen - 4, 1);
             rehead(y);
         }},
        {"the words' margin 0", X_WORDS,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) {
             wr32(y.data() + rd64(y.data() + 80) + 16, 0);
         }},
        {"the words' offset moved", X_LAYOUT,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) { wr64(y.data() + 80, rd64(y.data() + 80) + 8); }},
        {"another market's", X_MARKET,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) { wr32(y.data() + 24, MARKET + 1); }},
        {"the trailer's length", X_LENGTH,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) { y[y.size() - 16] ^= 8; }},
        {"not a section", X_MAGIC, [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) { y[0] ^= 1; }},
        {"another version", X_VERSION,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) { wr32(y.data() + 8, 2); }},
        {"the active count in the header", X_LAYOUT,
         [](std::vector<uint8_t> &y, uint64_t, uint64_t, uint64_t, uint64_t) { wr32(y.data() + 116, 3); }},
    };
    for (const Case &c : cases) {
        std::vector<uint8_t> y = x;
        c.edit(y, moff, boff, worm, order);
        if (y == x) {
            check(false, c.what); // the edit did not land where the test expects the field
            continue;
        }
        auto into = std::make_unique<Bank>();
        Arena fresh;
        CarryWords w{};
        const uint32_t r = install(y, *into, fresh.blobs, bank->chain, w);
        char label[200];
        std::snprintf(label, sizeof label, "refused: %s (reason %u, want %u)", c.what, r, c.want);
        check(r == c.want, label);
    }
    {
        std::vector<uint8_t> y(x.begin(), x.end() - 8);
        auto into = std::make_unique<Bank>();
        Arena fresh;
        CarryWords w{};
        char label[120];
        const uint32_t r = install(y, *into, fresh.blobs, bank->chain, w);
        std::snprintf(label, sizeof label, "refused: truncated (reason %u)", r);
        check(r == X_LENGTH, label);
    }
    {
        // Code that hashes to its header but is no valid bytecode (no HALT last): a section of such a bank is refused.
        auto bad = std::make_unique<Bank>();
        Arena a;
        build(*bad, a.blobs, 2);
        std::vector<uint8_t> code(16, 0);
        code[0] = uint8_t(Opcode::HALT);
        add_worm(*bad, a.blobs, 3, 10, 20, 1, true, code, std::vector<uint8_t>(8, 1), 0, 0);
        const auto y = section_of(*bad, a.blobs);
        auto into = std::make_unique<Bank>();
        Arena fresh;
        CarryWords w{};
        char label[120];
        const uint32_t r = install(y, *into, fresh.blobs, bad->chain, w);
        std::snprintf(label, sizeof label, "refused: a code blob that is not valid bytecode (reason %u)", r);
        check(r == X_CODE, label);
    }
    {
        // The node's arena cannot hold the blobs: provisioning, said apart.
        auto into = std::make_unique<Bank>();
        Arena fresh;
        fresh.blobs.capacity = 1024;
        CarryWords w{};
        char label[120];
        const uint32_t r = install(x, *into, fresh.blobs, bank->chain, w);
        std::snprintf(label, sizeof label, "refused: this node's blob arena too small (reason %u)", r);
        check(r == X_ARENA, label);
    }
}

} // namespace

// The chunked manifest head at the chunk boundaries (bank.cuh ManifestHashSink, and the grid's way: manifest_chunk's
// window over the same bytes is checked at every CHECK by coreb_selftest), against the values manifest.rs head_of and
// worm_vm_section.py manifest_head give for the same bytes (byte i = 7 i + 3).
void chunk_boundaries() {
    const struct {
        uint32_t n;
        const char *head;
    } cases[] = {
        {1, "a209cd21ef9abbf9146f3459f0a34d1f9accbd98ab2a4febaf0bc2cdb4958cec"},
        {2047, "7b55939506d01133c11e54df898adb78fd90ed698d3aab2b7bd535ae80b6c18e"},
        {2048, "5a9f7307480801647a149dcfc9a7fd3c45faa56f43905dac819c89e142611a38"},
        {2049, "e12a962b18c4167dfcb9ab87798baab673a14d63fa61f5c852f1eacc1b4f2b2f"},
        {4096, "2c5b54f1dca12b599bf411a798e3e1ac03d64c9066725b1e0bd19804df7eed1e"},
        {6000, "931723f0ce10bc76415febcc8f2741fdcafbb1c53d7f61bf132526cf42b82bab"},
    };
    bool ok = true;
    for (const auto &c : cases) {
        std::vector<uint8_t> m(c.n);
        for (uint32_t i = 0; i < c.n; ++i)
            m[i] = uint8_t(i * 7 + 3);
        uint8_t got[32];
        manifest_head_of_bytes(m.data(), m.size(), got);
        // The same bytes fed in uneven pieces (the serializer's fields cross chunk edges anywhere).
        ManifestHashSink s;
        manifest_hash_begin(s);
        for (uint32_t at = 0, step = 1; at < c.n; at += step, step = step % 13 + 5)
            s.add(m.data() + at, std::min<uint64_t>(step, c.n - at));
        uint8_t pieces[32];
        manifest_hash_end(s, pieces);
        ok = ok && hex(got, 32) == c.head && hex(pieces, 32) == c.head;
    }
    check(ok, "the chunked manifest head at the chunk edges (1, 2047, 2048, 2049, 4096, 6000 bytes) is manifest.rs's");
}

int main(int argc, char **argv) {
    chunk_boundaries();
    std::vector<uint8_t> keep;
    round_trip(0, "active+paused", &keep);
    round_trip(1, "paused only", nullptr);
    round_trip(2, "opened, no worm", nullptr);
    round_trip(3, "init only", nullptr);
    round_trip(4, "retired+bridged", nullptr);
    round_trip(5, "retired first (state freed)", nullptr);
    corruptions();
    if (argc == 3 && std::string(argv[1]) == "--emit" && !keep.empty()) {
        std::ofstream(argv[2], std::ios::binary).write(reinterpret_cast<const char *>(keep.data()), keep.size());
        auto bank = std::make_unique<Bank>();
        Arena arena;
        build(*bank, arena.blobs, 0);
        uint8_t head[32], sub[32], live[32];
        carried_head(*bank, nullptr, head);
        subroot(*bank, arena.blobs, sub);
        manifest_head(*bank, live);
        std::printf("{\"head\":\"%s\",\"subroot\":\"%s\",\"live_head\":\"%s\",\"active\":%u,\"length\":%zu,"
                    "\"chain\":\"%s\"}\n",
                    hex(head, 32).c_str(), hex(sub, 32).c_str(), hex(live, 32).c_str(), active_count(*bank),
                    keep.size(), hex(bank->chain, 32).c_str());
    }
    std::printf("%s carry_selftest: %d failed\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
