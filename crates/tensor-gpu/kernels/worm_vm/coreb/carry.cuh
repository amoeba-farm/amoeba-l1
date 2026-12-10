#pragma once
// Carrying one market's v2 bank across a checkpoint or a term (Slice 3, recovery): the v2 section, written from a
// bank (put_section) and installed into a fresh one (install_section). The sink exports it at a term's end beside the
// state export, the host lays the same bytes out of a checkpoint's raw snapshot (checkpoint_export.py), and a carried
// opening installs it (the sink's open_carried). docs/worm.md, "Slice 3
// (recovery)"; the Python codec is pinned/bundle/driver/worm_vm_section.py.
//
// The section (little-endian, every length explicit, 8-byte aligned throughout):
//   0   u64 "WVMBANK1"   u32 version 1   u32 header bytes 128   u64 section bytes (trailer included)
//   24  u32 market       u32 blobs
//   32  head[32]: the carried manifest head (bank.cuh: the manifest below hashed in 2,048-byte chunks, the chunks'
//       digests and its length hashed under "amoeba/tensor/worm-manifest/v3")
//   64  u64 manifest offset, u64 its bytes;  u64 words offset, u64 32;  u64 blobs offset, u64 their bytes
//   112 u32 worms        u32 active        u64 0
//   128 the manifest (manifest.rs) in its carried form: every registry entry, active and paused, ascending id, with
//       its header, owner, sub-account, basis, faults, ownership index and state; funds (available, withdrawn stake
//       waiting and its epoch) and allocations; last tick, time and epoch, the stake rules, mark and tape. Term-local
//       parts are left out (bank.cuh put_manifest, `carried`): no staged part (clients restage). Its last two words
//       are zero (the open slot group's until 9 December; a tick has placed its orders by its own event's end).
//       Zero-padded to 8.
//   ..  the words (CarryWords): u64 units, u64 mark_n, u32 margin_bps, u32 0, u64 0
//   ..  the blobs, once per (kind, hash), ascending (kind, hash): u32 kind (1 code, 2 weights) u32 length
//       hash[32] bytes[length], zero-padded to 8; exactly the blobs the registry references
//   end u64 section bytes, u64 "WVMBEND1"
// The offsets are the canonical ones (an installer refuses any other), so equal banks give equal bytes on every
// validator and on the host. Code and weights offsets, the state arena's layout, the staging table and the registry
// capacity are this node's and are not carried: install rebuilds them, never reloading a stored offset or pointer.
#include "tick.cuh"

namespace tc_worm::coreb {

// The market's v2 words kept beside the bank in the enclosing state (the sink's auth::State fields): the opening's
// max_tick_compute_units and initial_margin_bps, and the oracle position of the bank's mark (only a newer import
// replaces it).
struct CarryWords {
    uint64_t units, mark_n;
    uint32_t margin_bps;
};

constexpr uint64_t SECTION_MAGIC = 0x314b4e41424d5657ull; // "WVMBANK1"
constexpr uint64_t SECTION_END = 0x31444e45424d5657ull;   // "WVMBEND1"
constexpr uint32_t SECTION_VERSION = 1;
constexpr uint32_t SECTION_HEAD = 128;
constexpr uint32_t SECTION_WORDS = 32;
constexpr uint32_t SECTION_TRAILER = 16;
constexpr uint32_t BLOB_HEAD = 40; // kind u32, length u32, hash[32]
enum : uint32_t { BLOB_CODE = 1, BLOB_WEIGHTS = 2 };
constexpr uint32_t MAX_BLOBS = 2 * WORMS;

// install_section's reasons (0: installed).
enum : uint32_t {
    X_LENGTH = 1, // shorter than its header, not whole words, or its length / trailer disagree
    X_MAGIC,      // not a v2 section
    X_VERSION,    // another version or header size
    X_LAYOUT,     // offsets or lengths other than the canonical ones, or nonzero padding / reserved bytes
    X_MARKET,     // another market's
    X_HEAD,       // the manifest does not hash to the declared head
    X_MANIFEST,   // the manifest's fields are not one a bank holds (magic, version, market, params, mark, tape)
    X_FUNDS,      // funds not ascending, or past capacity
    X_ALLOCS,     // allocations not ascending, past capacity, or a sub-account allocated to itself
    X_WORMS,      // registry entries not ascending, past capacity, a header no registered worm has, or a sub-account
                  // not allocated to the entry's owner or bound twice
    X_ORDERS,     // an ownership index not ascending, past capacity, or a position outside 1..executed
    X_STAGED,     // staged parts in a carried manifest, or its last two (reserved) words nonzero
    X_WORDS,      // the words: margin outside 1..10000, or nonzero reserved bytes
    X_BLOBS,      // a blob record out of order, of an unknown kind or over the tier maximum, or one no entry uses
    X_BLOB_HASH,  // a blob's bytes do not hash to its hash
    X_CODE,       // a code blob that is not valid bytecode
    X_ARENA,      // this node's blob or state arena is full (provisioning: the opening cannot be held here)
    X_MAPPING,    // an entry's code or weights hash names no blob of its length
    X_REHEAD,     // the installed bank's manifest is not the declared one
    X_AMBA        // the owners' bridged AMBA not ascending, past capacity, or its padding nonzero
};

// The head of the manifest a bank is carried in (no staged part), with `chain` in place of its own (null: its own).
COREB_FN void carried_head(const Bank &b, const uint8_t *chain, uint8_t out[32]) {
    manifest_head(b, chain, true, out);
}

struct BlobRef {
    uint32_t kind, len;
    uint64_t off;
    uint8_t hash[32];
};
WORM_FN bool blob_less(const BlobRef &a, const BlobRef &b) {
    if (a.kind != b.kind)
        return a.kind < b.kind;
    return bytes_cmp(a.hash, b.hash, 32) < 0;
}
// The blobs the registry references, once per (kind, hash), ascending. False: two references to one hash disagree on
// the length (no bank holds that).
WORM_FN bool blob_refs(const Bank &b, BlobRef *refs, BlobRef *tmp, uint32_t &n) {
    n = 0;
    for (uint32_t i = 0; i < b.n_worms && i < WORMS; ++i) {
        const WormRec &w = b.worms[i];
        BlobRef &c = refs[n++];
        c.kind = BLOB_CODE;
        c.len = w.header.code_len;
        c.off = w.code_off;
        bytes_copy(c.hash, w.header.bytecode_hash, 32);
        BlobRef &x = refs[n++];
        x.kind = BLOB_WEIGHTS;
        x.len = w.header.weights_len;
        x.off = w.weights_off;
        bytes_copy(x.hash, w.header.weights_hash, 32);
    }
    merge_sort(refs, tmp, n, [](const BlobRef &a, const BlobRef &c) { return blob_less(a, c); });
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (k && refs[k - 1].kind == refs[i].kind && bytes_equal(refs[k - 1].hash, refs[i].hash, 32)) {
            if (refs[k - 1].len != refs[i].len)
                return false;
            continue;
        }
        refs[k++] = refs[i];
    }
    n = k;
    return true;
}

template <class S> WORM_FN void put_zeros(S &s, uint64_t n) {
    const uint8_t z[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    while (n) {
        const uint64_t k = n < 8 ? n : 8;
        s.add(z, k);
        n -= k;
    }
}

// The blob tables export and install work in (a few kilobytes): the caller's, so that a device thread's stack stays
// small (the sink keeps one in global memory, worm/worm_vm_auth.cuh).
struct CarryScratch {
    BlobRef refs[MAX_BLOBS], tmp[MAX_BLOBS];
    uint8_t used[MAX_BLOBS];
};

// Writes the bank's section into `s` (a BufSink, CountSink or HashSink). False: a referenced blob is not in `blobs`
// (or two references disagree), which no bank built by register_worm and control holds.
template <class S>
COREB_FN bool put_section(S &s, const Bank &b, const Blobs &blobs, const CarryWords &w, CarryScratch &x) {
    BlobRef *refs = x.refs;
    uint32_t n = 0;
    if (b.n_worms > WORMS || !blob_refs(b, refs, x.tmp, n))
        return false;
    CountSink c{0};
    put_manifest(c, b, nullptr, true);
    const uint64_t mlen = c.len, moff = SECTION_HEAD, woff = moff + align8(mlen), boff = woff + SECTION_WORDS;
    uint64_t blen = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (!blobs.bytes || refs[i].off > blobs.used || refs[i].len > blobs.used - refs[i].off)
            return false;
        blen += align8(BLOB_HEAD + uint64_t(refs[i].len));
    }
    const uint64_t total = boff + blen + SECTION_TRAILER;
    uint8_t head[32];
    carried_head(b, nullptr, head);
    put64(s, SECTION_MAGIC);
    put32(s, SECTION_VERSION);
    put32(s, SECTION_HEAD);
    put64(s, total);
    put32(s, b.market);
    put32(s, n);
    s.add(head, 32);
    put64(s, moff);
    put64(s, mlen);
    put64(s, woff);
    put64(s, SECTION_WORDS);
    put64(s, boff);
    put64(s, blen);
    put32(s, b.n_worms);
    put32(s, active_count(b));
    put64(s, 0);
    put_manifest(s, b, nullptr, true);
    put_zeros(s, align8(mlen) - mlen);
    put64(s, w.units);
    put64(s, w.mark_n);
    put32(s, w.margin_bps);
    put32(s, 0);
    put64(s, 0);
    for (uint32_t i = 0; i < n; ++i) {
        put32(s, refs[i].kind);
        put32(s, refs[i].len);
        s.add(refs[i].hash, 32);
        s.add(blobs.bytes + refs[i].off, refs[i].len);
        put_zeros(s, align8(BLOB_HEAD + uint64_t(refs[i].len)) - (BLOB_HEAD + uint64_t(refs[i].len)));
    }
    put64(s, total);
    put64(s, SECTION_END);
    return true;
}
// The section's length in bytes (0: put_section would refuse).
COREB_FN uint64_t section_length(const Bank &b, const Blobs &blobs, const CarryWords &w, CarryScratch &x) {
    CountSink c{0};
    return put_section(c, b, blobs, w, x) ? c.len : 0;
}

// A bounds-checked reader over the manifest's bytes.
struct Reader {
    const uint8_t *p;
    uint64_t n, at;
    bool ok;
    WORM_FN const uint8_t *take(uint64_t k) {
        if (!ok || k > n - at) {
            ok = false;
            return nullptr;
        }
        const uint8_t *q = p + at;
        at += k;
        return q;
    }
    WORM_FN uint8_t u8() {
        const uint8_t *q = take(1);
        return q ? q[0] : 0;
    }
    WORM_FN uint16_t u16() {
        const uint8_t *q = take(2);
        return q ? rd16(q) : 0;
    }
    WORM_FN uint32_t u32() {
        const uint8_t *q = take(4);
        return q ? rd32(q) : 0;
    }
    WORM_FN uint64_t u64() {
        const uint8_t *q = take(8);
        return q ? rd64(q) : 0;
    }
};

// Parses a carried manifest into `b` (fresh from init) and its state arena. 0, or the reason.
COREB_FN uint32_t read_manifest(Bank &b, const uint8_t *p, uint64_t n, uint32_t market, uint64_t executed) {
    Reader r{p, n, 0, true};
    const uint8_t *magic = r.take(8);
    const uint8_t want[8] = {'W', 'V', 'M', 'M', 'A', 'N', '0', '2'};
    if (!magic || !bytes_equal(magic, want, 8) || r.u32() != 1 || r.u32() != market)
        return X_MANIFEST;
    const uint8_t *chain = r.take(32);
    if (!chain)
        return X_MANIFEST;
    bytes_copy(b.chain, chain, 32);
    b.last_tick = r.u64();
    b.last_time_ms = r.u64();
    b.epoch = r.u64();
    StakeParams k;
    k.min_slot_stake = r.u64();
    k.notional_per_amba = r.u64();
    k.levels_base = r.u32();
    k.levels_step = r.u32();
    k.levels_max = r.u32();
    k.fault_limit = r.u32();
    k.epoch_ms = r.u64();
    // An opening's stake rules (tc_live_sink_worm_vm_open): a slot minimum and an epoch of zero are no rules.
    if (!k.min_slot_stake || !k.epoch_ms)
        return X_MANIFEST;
    b.params = k;
    const uint16_t mark = r.u16();
    const uint8_t present = r.u8();
    if (r.u8() != 0 || r.u32() != 0 || present > 1 || (!present && mark) || mark >= CO_TOP + 1)
        return X_MANIFEST;
    b.mark = mark;
    b.mark_present = present;
    for (unsigned i = 0; i < 8; ++i) {
        TradeEntry &t = b.tape[i];
        t.price = signed64(r.u64());
        t.size = signed64(r.u64());
        t.side = r.u8();
        const uint8_t *pad = r.take(7);
        if (!pad)
            return X_MANIFEST;
        bytes_copy(t._pad, pad, 7);
    }
    if (!r.ok)
        return X_MANIFEST;
    const uint32_t nf = r.u32();
    if (!r.ok || nf > OWNERS)
        return X_FUNDS;
    for (uint32_t i = 0; i < nf; ++i) {
        FundsEntry &f = b.funds[i];
        f.owner = r.u32();
        if (r.u32() != 0 || (i && f.owner <= b.funds[i - 1].owner))
            return X_FUNDS;
        f.available = r.u64();
        f.unstaking = r.u64();
        f.unlock_epoch = r.u64();
    }
    if (!r.ok)
        return X_FUNDS;
    b.n_funds = nf;
    const uint32_t na = r.u32();
    if (!r.ok || na > ALLOCS)
        return X_ALLOCS;
    for (uint32_t i = 0; i < na; ++i) {
        AllocEntry &a = b.allocs[i];
        a.sub = r.u32();
        a.owner = r.u32();
        if (a.sub == a.owner || (i && a.sub <= b.allocs[i - 1].sub))
            return X_ALLOCS;
    }
    if (!r.ok)
        return X_ALLOCS;
    b.n_allocs = na;
    const uint32_t nw = r.u32();
    if (!r.ok || nw > b.registry_cap)
        return X_WORMS;
    for (uint32_t i = 0; i < nw; ++i) {
        WormRec &w = b.worms[i];
        const uint8_t *h = r.take(WORM_HEADER_BYTES);
        if (!h)
            return X_WORMS;
        header_parse(h, w.header);
        const WormHeader &x = w.header;
        w.owner = r.u32();
        w.sub_account = r.u32();
        w.basis_lots = signed64(r.u64());
        const uint64_t lo = r.u64(), hi = r.u64();
        w.basis_cost = s128(u128(lo) | (u128(hi) << 64));
        w.faults = r.u32();
        if (!r.ok || (i && x.worm_id <= b.worms[i - 1].header.worm_id) || x.active > 1 || !tier_valid(x.tier) ||
            !bytes_zero(x.reserved, 8) || x.max_drawdown_bps > 10000 || x.code_len == 0 || x.code_len % 8 ||
            uint64_t(x.code_len) + x.weights_len > tier_image_limit(x.tier) || x.state_len > tier_state_limit(x.tier))
            return X_WORMS;
        uint32_t at;
        b.n_worms = i; // the entries before this one: is_bound looks at them only
        if (!alloc_find(b, w.sub_account, at) || b.allocs[at].owner != w.owner || is_bound(b, w.sub_account))
            return X_WORMS;
        const uint32_t no = r.u32();
        if (!r.ok || no > WORM_ORDERS)
            return X_ORDERS;
        w.n_orders = no;
        for (uint32_t j = 0; j < no; ++j) {
            Owned &o = w.orders[j];
            o.client = r.u32();
            o.side = r.u8();
            o.flags = r.u8();
            o.tick = r.u16();
            o.position = r.u64();
            o.remaining = r.u32();
            if (r.u32() != 0 || !r.ok || o.side > 1 || o.tick > CO_TOP || !o.position || o.position > executed ||
                (j && o.client <= w.orders[j - 1].client))
                return X_ORDERS;
        }
        const uint32_t sl = r.u32();
        if (!r.ok || sl != x.state_len)
            return X_WORMS;
        const uint8_t *st = r.take(sl);
        if (!st)
            return X_WORMS;
        if (uint64_t(b.state_used) + sl > STATE_BYTES)
            return X_ARENA;
        w.state_off = b.state_used;
        bytes_copy(b.state + b.state_used, st, sl);
        b.state_used += sl;
        w.code_off = w.weights_off = 0; // set from the blobs (install_section)
    }
    b.n_worms = nw;
    // The carried form: no staged part (n_parts 0), the owners' bridged AMBA, then the last word, 0.
    const uint32_t parts = r.u32();
    if (!r.ok || parts)
        return X_STAGED;
    const uint32_t nb = r.u32();
    if (!r.ok || nb > OWNERS)
        return X_AMBA;
    for (uint32_t i = 0; i < nb; ++i) {
        AmbaEntry &a = b.amba[i];
        a.owner = r.u32();
        const uint32_t pad = r.u32();
        a.received = r.u64();
        a.sent = r.u64();
        if (!r.ok || pad || (i && a.owner <= b.amba[i - 1].owner))
            return X_AMBA;
    }
    b.n_amba = nb;
    const uint32_t reserved = r.u32();
    if (!r.ok || reserved)
        return X_STAGED;
    if (r.at != n)
        return X_MANIFEST;
    return 0;
}

// Installs a section into `b` and this node's blob arena: every check above, the blobs verified by hash (code also
// statically, as REGISTER decodes it) and appended once per hash, each entry's code and weights mapped to them, and
// the installed bank's carried manifest re-hashed against the declared head. Only then is the bank's chain set to
// `chain` (the opening's signing chain: the same id at a term rollover, the new one when a chain is re-anchored).
// `executed`: the opening's position (an ownership index names no later one). On success, `w` holds the carried words
// and `head` the declared head. Nothing outside `b`, `w` and the arena's free tail is written; on refusal `b` is not
// a bank to use (the caller refuses the opening) and the arena keeps only unreferenced bytes.
COREB_FN uint32_t install_section(Bank &b, Blobs &blobs, const uint8_t *p, uint64_t n, uint32_t market,
                                  uint64_t executed, const uint8_t chain[32], CarryWords &w, uint8_t head[32],
                                  CarryScratch &x) {
    if (!p || n < SECTION_HEAD + SECTION_WORDS + SECTION_TRAILER || n % 8)
        return X_LENGTH;
    if (rd64(p) != SECTION_MAGIC)
        return X_MAGIC;
    if (rd32(p + 8) != SECTION_VERSION || rd32(p + 12) != SECTION_HEAD)
        return X_VERSION;
    if (rd64(p + 16) != n || rd64(p + n - 16) != n || rd64(p + n - 8) != SECTION_END)
        return X_LENGTH;
    if (rd32(p + 24) != market)
        return X_MARKET;
    const uint32_t nblobs = rd32(p + 28);
    const uint64_t moff = rd64(p + 64), mlen = rd64(p + 72), woff = rd64(p + 80), wlen = rd64(p + 88),
                   boff = rd64(p + 96), blen = rd64(p + 104);
    if (moff != SECTION_HEAD || mlen > n || woff != moff + align8(mlen) || wlen != SECTION_WORDS ||
        boff != woff + SECTION_WORDS || blen > n || boff + blen + SECTION_TRAILER != n || rd64(p + 120) != 0 ||
        !bytes_zero(p + moff + mlen, uint32_t(woff - moff - mlen)) || nblobs > MAX_BLOBS)
        return X_LAYOUT;
    bytes_copy(head, p + 32, 32);
    {
        uint8_t got[32];
        manifest_head_of_bytes(p + moff, mlen, got);
        if (!bytes_equal(got, head, 32))
            return X_HEAD;
    }
    init(b, chain, market);
    const uint32_t m = read_manifest(b, p + moff, mlen, market, executed);
    if (m)
        return m;
    if (rd32(p + 112) != b.n_worms || rd32(p + 116) != active_count(b))
        return X_LAYOUT;
    const uint8_t *q = p + woff;
    w.units = rd64(q);
    w.mark_n = rd64(q + 8);
    w.margin_bps = rd32(q + 16);
    if (!w.margin_bps || w.margin_bps > 10000 || rd32(q + 20) != 0 || rd64(q + 24) != 0)
        return X_WORDS;
    // The blobs: verified, appended once each, and remembered for the mapping.
    BlobRef *got = x.refs;
    uint8_t *used = x.used;
    uint64_t at = boff;
    for (uint32_t i = 0; i < nblobs; ++i) {
        if (boff + blen - at < BLOB_HEAD)
            return X_BLOBS;
        BlobRef &g = got[i];
        g.kind = rd32(p + at);
        g.len = rd32(p + at + 4);
        bytes_copy(g.hash, p + at + 8, 32);
        const uint64_t span = align8(BLOB_HEAD + uint64_t(g.len));
        if ((g.kind != BLOB_CODE && g.kind != BLOB_WEIGHTS) || g.len > MAX_PAYLOAD || span > boff + blen - at ||
            (i && !blob_less(got[i - 1], g)) ||
            !bytes_zero(p + at + BLOB_HEAD + g.len, uint32_t(span - BLOB_HEAD - g.len)))
            return X_BLOBS;
        const uint8_t *bytes = p + at + BLOB_HEAD;
        uint8_t digest[32];
        if (g.kind == BLOB_CODE)
            code_hash(bytes, g.len, digest);
        else
            weights_hash(bytes, g.len, digest);
        if (!bytes_equal(digest, g.hash, 32))
            return X_BLOB_HASH;
        const uint64_t base = align8(blobs.used);
        const uint64_t scratch = align8(base + g.len);
        if (!blobs.bytes || scratch + 4 * (uint64_t(g.len) / 8 + 1) > blobs.capacity)
            return X_ARENA;
        if (g.kind == BLOB_CODE &&
            !verify_bytecode(bytes, g.len, reinterpret_cast<uint32_t *>(blobs.bytes + scratch)))
            return X_CODE;
        bytes_copy(blobs.bytes + base, bytes, g.len);
        blobs.used = base + g.len;
        g.off = base;
        used[i] = 0;
        at += span;
    }
    if (at != boff + blen)
        return X_BLOBS;
    // Each entry's code and weights: the blob of its hash and length.
    for (uint32_t i = 0; i < b.n_worms; ++i) {
        WormRec &r = b.worms[i];
        bool code = false, weights = false;
        for (uint32_t j = 0; j < nblobs; ++j) {
            const BlobRef &g = got[j];
            if (g.kind == BLOB_CODE && !code && bytes_equal(g.hash, r.header.bytecode_hash, 32) &&
                g.len == r.header.code_len) {
                r.code_off = g.off;
                code = true;
                used[j] = 1;
            } else if (g.kind == BLOB_WEIGHTS && !weights && bytes_equal(g.hash, r.header.weights_hash, 32) &&
                       g.len == r.header.weights_len) {
                r.weights_off = g.off;
                weights = true;
                used[j] = 1;
            }
        }
        if (!code || !weights)
            return X_MAPPING;
    }
    for (uint32_t j = 0; j < nblobs; ++j)
        if (!used[j])
            return X_BLOBS; // exactly the referenced blobs (one bank, one section)
    uint8_t again[32];
    carried_head(b, nullptr, again);
    if (!bytes_equal(again, head, 32))
        return X_REHEAD;
    // The term's storage opens with the carried blobs' charge (bank.cuh Bank::blob_term) and no owner's share.
    for (uint32_t j = 0; j < nblobs; ++j)
        b.blob_term += blob_charge(got[j].len);
    bytes_copy(b.chain, chain, 32);
    return 0;
}

} // namespace tc_worm::coreb
