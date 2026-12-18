#pragma once
// Shared definitions of the Core B embedding of Worm VM v2 (reference: crate
// tensor-worm-vm, module coreb). Capacities, codes, little-endian helpers, byte sinks and
// a stable merge sort. Everything is WORM_FN: host (g++ -DTC_WORM_VM_HOST_ONLY=1) and
// device (nvcc) share one code path, with no heap and no STL containers.
#include "../worm_vm.cuh"
#include "sha256.cuh"

#ifndef TC_WORM_VM_WORMS
#define TC_WORM_VM_WORMS 80
#endif
#ifndef TC_WORM_VM_PARTS
#define TC_WORM_VM_PARTS 1024
#endif
#ifndef TC_WORM_VM_OWNERS
#define TC_WORM_VM_OWNERS 256
#endif
#ifndef TC_WORM_VM_ALLOCS
#define TC_WORM_VM_ALLOCS 256
#endif
#ifndef TC_WORM_VM_STATE_BYTES
#define TC_WORM_VM_STATE_BYTES 524288
#endif
#ifndef TC_WORM_VM_WORM_ORDERS
#define TC_WORM_VM_WORM_ORDERS 64
#endif
#ifndef TC_WORM_VM_BOOK
#define TC_WORM_VM_BOOK 4096
#endif

// The large entry points: out of line on the device, so a caller instantiated many times (the sink's apply_with for each
// state type, the exec walk) holds a call, not the whole tick inlined (ptxas memory and time). Host builds: plain inline.
#if defined(__CUDACC__) && !defined(TC_WORM_VM_HOST_ONLY)
#define COREB_FN __host__ __device__ inline __noinline__
#else
#define COREB_FN inline
#endif

namespace tc_worm::coreb {

using i128 = __int128;
using u128 = unsigned __int128;

constexpr uint32_t WORMS = TC_WORM_VM_WORMS;
constexpr uint32_t PARTS = TC_WORM_VM_PARTS;
constexpr uint32_t OWNERS = TC_WORM_VM_OWNERS;
constexpr uint32_t ALLOCS = TC_WORM_VM_ALLOCS;
constexpr uint32_t STATE_BYTES = TC_WORM_VM_STATE_BYTES;
constexpr uint32_t WORM_ORDERS = TC_WORM_VM_WORM_ORDERS; // Rust MAX_WORM_ORDERS
constexpr uint32_t BOOK = TC_WORM_VM_BOOK;
constexpr uint32_t INTENTS = 8 * WORMS;  // eight intents per admitted worm
constexpr uint32_t PENDING = INTENTS;    // surviving fresh orders of one tick (each placed in the TICK's event)
constexpr uint32_t ACCOUNTS = BOOK + WORMS;

// One AMBA in atomic units (9 decimals on the L1); one USDC in quote atoms (6 decimals).
constexpr uint64_t AMBA = 1000000000ull;
constexpr uint64_t USDC = 1000000ull;

// Core B's tick grid (tc.cuh TICKS, CO_K, CO_TOP).
constexpr int64_t CO_K = 2000;
#if TC_RELIST
#define WORM_TICK_K(x) (x)
#else
#define WORM_TICK_K(x) CO_K
#endif
constexpr int64_t CO_TOP = 1023;
constexpr uint16_t TICK_MIN = 1;
constexpr uint16_t TICK_MAX = 1022;
constexpr uint8_t BID = 0;
constexpr uint8_t ASK = 1;
constexpr uint8_t POST_ONLY = 1;
constexpr uint8_t IOC = 2;
constexpr uint8_t REDUCE_ONLY = 4;

// Wire (coreb/wire.rs).
constexpr uint32_t HEADER_BYTES = 104;
constexpr uint32_t MAX_SIGNATURE_BYTES = 713;
constexpr uint32_t KIND_UPLOAD_PART = 19;
constexpr uint32_t KIND_REGISTER = 20;
constexpr uint32_t KIND_CONTROL = 21;
// Bridged AMBA into an owner's worm-stake funds, ordered by the validators' quorum as kind 12 orders a USDC deposit
// (docs/worm.md). 22 is the leader's WORM_TICK.
constexpr uint32_t KIND_FUND = 23;
constexpr uint32_t PART_LINK_BYTES = 32;
constexpr uint32_t PART_PAYLOAD_BYTES = 736;
constexpr uint32_t PART_BODY_BYTES = PART_LINK_BYTES + PART_PAYLOAD_BYTES;
constexpr uint32_t PART_REQUEST_BYTES = HEADER_BYTES + PART_BODY_BYTES + 2;
constexpr uint32_t SIGNED_BODY_BYTES = 64;
constexpr uint32_t OBJECT_IMAGE = 1;
constexpr uint32_t OBJECT_WEIGHTS = 2;
constexpr uint32_t WORM_HEADER_BYTES = 152;
constexpr uint32_t MAX_PAYLOAD = 262144;
constexpr uint32_t SNAPSHOT_BYTES = 1072;
constexpr uint32_t VIEW_BYTES = 40;
constexpr uint32_t CONTEXT_BYTES = SNAPSHOT_BYTES + VIEW_BYTES;

// Outcome classes and codes (coreb/bundle.rs).
struct Outcome {
    uint8_t cls, code;
};
constexpr uint8_t CLASS_APPLIED = 0;
constexpr uint8_t CLASS_MALFORMED = 1;
constexpr uint8_t CLASS_REFUSED = 2;
// Class 3 (this port only): node provisioning ran out (the reference has no such limit), so
// a sink can tell it apart from a protocol refusal. Nothing changed.
constexpr uint8_t CLASS_PROVISION = 3;
// P_ORDER_POOL: the market refused a placement's append (tick_finish), unreachable while admission's order_capacity is
// the market's capacity; the market may already hold part of the tick then (a sink stops: CORRUPT_STATE).
enum : uint8_t { P_BLOB_ARENA = 1, P_STATE_ARENA = 2, P_ORDER_POOL = 3 };
WORM_FN Outcome provision(uint8_t code) { return Outcome{CLASS_PROVISION, code}; }
WORM_FN Outcome applied(uint8_t code = 0) { return Outcome{CLASS_APPLIED, code}; }
WORM_FN Outcome malformed(uint8_t code) { return Outcome{CLASS_MALFORMED, code}; }
WORM_FN Outcome refused(uint8_t code) { return Outcome{CLASS_REFUSED, code}; }
WORM_FN bool ok(Outcome o) { return o.cls == CLASS_APPLIED; }

// malformed_code: Malformed as u8 + 1.
enum : uint8_t {
    M_LENGTH = 1, M_DOMAIN, M_KIND, M_BODY_LENGTH, M_SIGNATURE, M_R_COMMIT, M_SESSION, M_OBJECT,
    M_PART_INDEX, M_PART_LINK, M_PART_PADDING, M_PADDING, M_OPERATION, M_MODE
};
// refusal_code.
enum : uint8_t {
    R_MALFORMED = 1, R_WRONG_MARKET, R_WRONG_CHAIN, R_BAD_IMAGE, R_DUPLICATE_WORM, R_WRONG_OWNER,
    R_NOT_ALLOCATED, R_SUB_ACCOUNT_BOUND, R_INSUFFICIENT_STAKE, R_STAKE_OVERFLOW,
    R_EQUITY_MISMATCH, R_NO_MARK, R_UNKNOWN_WORM, R_OVER_BUDGET, R_BAD_LIMITS,
    R_INCOMPLETE = 16, // + Incomplete: MissingPart 0, WrongIndex 1, WrongObject 2,
                       //   WrongLength 3, WrongOwner 4, BadLink 5
    R_REGISTRY_FULL = 24, R_STAGING_FULL = 25, R_SUB_ACCOUNT_BUSY = 26,
    R_STAKE_BELOW_MINIMUM = 27, R_NOTIONAL_OVER_CAP = 28, R_OWNER_UNFUNDED = 29,
    // The owner-level CONTROL ops and the bridged AMBA (docs/worm.md).
    R_ALREADY_ALLOCATED = 30, R_INSUFFICIENT_FUNDS = 31, R_WRONG_TOTAL = 32, R_SELF_ALLOCATION = 33,
    R_NOT_STOPPED = 34, // RETIRE of a worm with stake, still active, or with orders
    // A write past this term's code and weights or persistent state (Bank::blob_cap, state_cap), or past its owner's
    // share of this term's code and weights (owner_cap).
    R_STORAGE_FULL = 35, R_OWNER_QUOTA = 36,
    R_OWNER_STAGING = 37 // an owner's staged parts at OWNER_PARTS (Bank::owner_parts)
};
enum : uint8_t {
    I_MISSING_PART = 0, I_WRONG_INDEX, I_WRONG_OBJECT, I_WRONG_LENGTH, I_WRONG_OWNER, I_BAD_LINK
};
// tick_refusal_code.
enum : uint8_t { T_NO_ACTIVE_WORMS = 1, T_STALE_TICK, T_NO_MARK, T_INVALID_INPUT, T_OVERFLOW };

// ---- little-endian scalars ----
WORM_FN uint16_t rd16(const uint8_t *p) { return uint16_t(p[0] | uint16_t(p[1]) << 8); }
WORM_FN uint32_t rd32(const uint8_t *p) { return uint32_t(load_le(p, 4)); }
WORM_FN uint64_t rd64(const uint8_t *p) { return load_le(p, 8); }
WORM_FN int64_t rdi64(const uint8_t *p) { return signed64(load_le(p, 8)); }
WORM_FN void wr16(uint8_t *p, uint16_t v) { store_le(p, 2, v); }
WORM_FN void wr32(uint8_t *p, uint32_t v) { store_le(p, 4, v); }
WORM_FN void wr64(uint8_t *p, uint64_t v) { store_le(p, 8, v); }

// ---- wide integers without signed-overflow UB ----
WORM_FN u128 uabs128(i128 v) { return v < 0 ? u128(0) - u128(v) : u128(v); }
WORM_FN i128 s128(u128 v) {
    // Two's-complement reinterpretation (well defined: no out-of-range signed conversion).
    const u128 top = u128(1) << 127;
    return v < top ? i128(v) : -i128(~v) - 1;
}
WORM_FN i128 add128(i128 a, i128 b) { return s128(u128(a) + u128(b)); }
WORM_FN i128 sub128(i128 a, i128 b) { return s128(u128(a) - u128(b)); }
WORM_FN i128 mul128(i128 a, i128 b) { return s128(u128(a) * u128(b)); }
WORM_FN bool fits_i64(i128 v) { return v >= i128(INT64_MIN) && v <= i128(INT64_MAX); }
// Rust `as i64` on an i128: the low 64 bits.
WORM_FN int64_t low_i64(i128 v) { return signed64(uint64_t(u128(v))); }
WORM_FN int64_t wrap_add64(int64_t a, int64_t b) { return signed64(uint64_t(a) + uint64_t(b)); }
WORM_FN int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }
WORM_FN i128 max128(i128 a, i128 b) { return a > b ? a : b; }
WORM_FN i128 min128(i128 a, i128 b) { return a < b ? a : b; }

// ---- byte sinks (explicit little-endian serialization, never native structs) ----
struct HashSink {
    Sha sha;
    uint64_t len;
    WORM_FN void add(const uint8_t *p, uint64_t n) {
        sha_add(sha, p, n);
        len += n;
    }
};
WORM_FN void hash_begin(HashSink &s, const char *domain) {
    sha_begin(s.sha);
    s.len = 0;
    sha_text(s.sha, domain); // the domain is not part of the counted payload
}
struct CountSink {
    uint64_t len;
    WORM_FN void add(const uint8_t *, uint64_t n) { len += n; }
};
// Writes into a caller buffer; `fits` turns false (and writing stops) past `cap`.
struct BufSink {
    uint8_t *p;
    uint32_t len, cap;
    bool fits;
    WORM_FN void add(const uint8_t *src, uint64_t n) {
        if (!fits || n > uint64_t(cap - len)) {
            fits = false;
            return;
        }
        for (uint64_t i = 0; i < n; ++i)
            p[len + i] = src[i];
        len += uint32_t(n);
    }
};
template <class S> WORM_FN void put8(S &s, uint8_t v) { s.add(&v, 1); }
template <class S> WORM_FN void put16(S &s, uint16_t v) {
    uint8_t b[2];
    wr16(b, v);
    s.add(b, 2);
}
template <class S> WORM_FN void put32(S &s, uint32_t v) {
    uint8_t b[4];
    wr32(b, v);
    s.add(b, 4);
}
template <class S> WORM_FN void put64(S &s, uint64_t v) {
    uint8_t b[8];
    wr64(b, v);
    s.add(b, 8);
}
template <class S> WORM_FN void put128(S &s, i128 v) {
    put64(s, uint64_t(u128(v)));
    put64(s, uint64_t(u128(v) >> 64));
}
template <class S> WORM_FN void put_bytes(S &s, const uint8_t *p, uint64_t n) { s.add(p, n); }
// The same bytes into a hash with no buffer in between (manifest_head serializes the whole bank
// this way on one thread).
WORM_FN void hash_le(HashSink &s, uint64_t v, uint32_t n) {
    sha_add_le(s.sha, v, n);
    s.len += n;
}
WORM_FN void put8(HashSink &s, uint8_t v) { hash_le(s, v, 1); }
WORM_FN void put16(HashSink &s, uint16_t v) { hash_le(s, v, 2); }
WORM_FN void put32(HashSink &s, uint32_t v) { hash_le(s, v, 4); }
WORM_FN void put64(HashSink &s, uint64_t v) { hash_le(s, v, 8); }
WORM_FN void put128(HashSink &s, i128 v) {
    hash_le(s, uint64_t(u128(v)), 8);
    hash_le(s, uint64_t(u128(v) >> 64), 8);
}

// sha256(domain || a || b ...) helpers.
WORM_FN void hash_end(HashSink &s, uint8_t out[32]) { sha_end(s.sha, out); }

// pad32(text) comparison and emission.
WORM_FN bool is_pad32(const uint8_t *b, const char *text) {
    uint32_t i = 0;
    uint8_t d = 0;
    for (; text[i]; ++i)
        d |= uint8_t(b[i] ^ uint8_t(text[i]));
    for (; i < 32; ++i)
        d |= b[i];
    return d == 0;
}
template <class S> WORM_FN void put_pad32(S &s, const char *text) {
    uint8_t b[32];
    uint32_t i = 0;
    for (; text[i]; ++i)
        b[i] = uint8_t(text[i]);
    for (; i < 32; ++i)
        b[i] = 0;
    s.add(b, 32);
}

// ---- spec §2 records ----
WORM_FN void header_bytes(const WormHeader &h, uint8_t out[WORM_HEADER_BYTES]) {
    wr64(out, h.worm_id);
    bytes_copy(out + 8, h.owner_account, 32);
    wr64(out + 40, h.staked_amba);
    bytes_copy(out + 48, h.bytecode_hash, 32);
    bytes_copy(out + 80, h.weights_hash, 32);
    wr64(out + 112, h.max_position_notional);
    wr16(out + 120, h.max_drawdown_bps);
    out[122] = h.tier;
    out[123] = h.active;
    wr32(out + 124, h.code_len);
    wr32(out + 128, h.weights_len);
    wr32(out + 132, h.state_len);
    wr64(out + 136, uint64_t(h.peak_equity));
    bytes_copy(out + 144, h.reserved, 8);
}
WORM_FN void header_parse(const uint8_t *b, WormHeader &h) {
    h.worm_id = rd64(b);
    bytes_copy(h.owner_account, b + 8, 32);
    h.staked_amba = rd64(b + 40);
    bytes_copy(h.bytecode_hash, b + 48, 32);
    bytes_copy(h.weights_hash, b + 80, 32);
    h.max_position_notional = rd64(b + 112);
    h.max_drawdown_bps = rd16(b + 120);
    h.tier = b[122];
    h.active = b[123];
    h.code_len = rd32(b + 124);
    h.weights_len = rd32(b + 128);
    h.state_len = rd32(b + 132);
    h.peak_equity = rdi64(b + 136);
    bytes_copy(h.reserved, b + 144, 8);
}
// WormHeader's layout is its 152 wire bytes, little-endian (worm_abi.cuh's offsets, no padding): on a little-endian
// machine (every CUDA device; the host when the compiler says so) its bytes are added as they lie.
#if defined(__CUDA_ARCH__) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
#define COREB_HEADER_AS_BYTES 1
#else
#define COREB_HEADER_AS_BYTES 0
#endif
template <class S> WORM_FN void put_header(S &s, const WormHeader &h) {
#if COREB_HEADER_AS_BYTES
    static_assert(sizeof(WormHeader) == WORM_HEADER_BYTES, "the header's wire bytes are its layout");
    s.add(reinterpret_cast<const uint8_t *>(&h), WORM_HEADER_BYTES);
#else
    uint8_t b[WORM_HEADER_BYTES];
    header_bytes(h, b);
    s.add(b, WORM_HEADER_BYTES);
#endif
}
#if COREB_HEADER_AS_BYTES
// Into a hash: its 19 words read at once (one wait on memory), then added little-endian.
WORM_FN void put_header(HashSink &s, const WormHeader &h) {
    static_assert(alignof(WormHeader) >= 8 && WORM_HEADER_BYTES % 8 == 0, "the header is whole 8-byte words");
    uint64_t v[WORM_HEADER_BYTES / 8];
#ifdef __CUDA_ARCH__
    const uint64_t *w = reinterpret_cast<const uint64_t *>(&h);
    for (uint32_t i = 0; i < WORM_HEADER_BYTES / 8; ++i)
        v[i] = w[i];
#else
    __builtin_memcpy(v, &h, WORM_HEADER_BYTES);
#endif
    for (uint32_t i = 0; i < WORM_HEADER_BYTES / 8; ++i)
        hash_le(s, v[i], 8);
}
#endif
template <class S> WORM_FN void put_trade(S &s, const TradeEntry &t) {
    put64(s, uint64_t(t.price));
    put64(s, uint64_t(t.size));
    put8(s, t.side);
    for (unsigned i = 0; i < 7; ++i)
        put8(s, t._pad[i]);
}
WORM_FN bool trade_is_default(const TradeEntry &t) {
    return t.price == 0 && t.size == 0 && t.side == 0 && bytes_zero(t._pad, 7);
}
WORM_FN TradeEntry trade_zero() {
    TradeEntry t;
    t.price = 0;
    t.size = 0;
    t.side = 0;
    for (unsigned i = 0; i < 7; ++i)
        t._pad[i] = 0;
    return t;
}

// What one term may put into the code and weights arena (registry.rs TERM_BLOB_BYTES, OWNER_BLOB_BYTES; consensus): every
// REGISTER and UPDATE_WEIGHTS since the term opened is charged blob_charge(its object's bytes), and so is each blob the
// term's opening carried; a write that would take the term past TERM_BLOB_BYTES, or its owner's writes this term past
// OWNER_BLOB_BYTES, is refused.
constexpr uint64_t TERM_BLOB_BYTES = 24ull << 20;
constexpr uint64_t OWNER_BLOB_BYTES = 2ull << 20;
constexpr uint64_t BLOB_MIN_CHARGE = 4096;
// The parts one owner may hold staged at once (registry.rs OWNER_PARTS; consensus): a Tier 2 image at its maximum is
// 357 parts.
constexpr uint32_t OWNER_PARTS = 384;
WORM_FN uint64_t blob_charge(uint64_t len) {
    const uint64_t c = ((len + 7) & ~uint64_t(7)) + 8;
    return c < BLOB_MIN_CHARGE ? BLOB_MIN_CHARGE : c;
}

// Tier helpers (abi.rs Tier).
WORM_FN bool tier_valid(uint8_t t) { return t == 1 || t == 2; }
WORM_FN uint32_t tier_budget(uint8_t t) { return t == 1 ? 65536u : 262144u; }
WORM_FN uint64_t tier_weight(uint8_t t) { return t == 1 ? 1u : 4u; }
WORM_FN uint32_t tier_state_limit(uint8_t t) { return t == 1 ? 4096u : 16384u; }
WORM_FN uint32_t tier_image_limit(uint8_t t) { return t == 1 ? 32768u : 262144u; }

WORM_FN void code_hash(const uint8_t *code, uint32_t n, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-code/v2");
    s.add(code, n);
    hash_end(s, out);
}
WORM_FN void weights_hash(const uint8_t *w, uint32_t n, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-weights/v2");
    s.add(w, n);
    hash_end(s, out);
}

// ---- stable bottom-up merge sort over a fixed array with a caller buffer ----
template <class T, class Less> WORM_FN void merge_sort(T *a, T *tmp, uint32_t n, Less less) {
    for (uint32_t width = 1; width < n; width *= 2) {
        for (uint32_t lo = 0; lo < n; lo += 2 * width) {
            const uint32_t mid = lo + width < n ? lo + width : n;
            const uint32_t hi = lo + 2 * width < n ? lo + 2 * width : n;
            uint32_t i = lo, j = mid, k = lo;
            while (i < mid && j < hi)
                tmp[k++] = less(a[j], a[i]) ? a[j++] : a[i++];
            while (i < mid)
                tmp[k++] = a[i++];
            while (j < hi)
                tmp[k++] = a[j++];
        }
        for (uint32_t k = 0; k < n; ++k)
            a[k] = tmp[k];
    }
}

} // namespace tc_worm::coreb
