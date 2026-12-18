#pragma once
// One market's v2 bank (coreb/staging.rs, registry.rs, manifest.rs): ordered staging of
// upload parts, owners' worm-stake funds, sub-account allocations, the funded registry
// with stake escrow, the canonical manifest and the active subroot.
#include "wire.cuh"
#include "leaf.cuh"

namespace tc_worm::coreb {

struct Funded {
    int64_t net_lots, collateral;
#if TC_RELIST
    int64_t k;
#endif
};
struct CbOrder {
    uint64_t position;
    uint32_t account;
    uint8_t side;
    uint16_t tick;
    uint32_t remaining;
#if TC_RANGES
    uint32_t range;
#endif
};
// A spot section's grid and house (docs/worm.md 6.8; registry.rs Kind::Spot, market.rs House): tick t
// costs lo + t x step quote atoms a lot of `lot` base units (a row's net_lots holds the base units, AMBA's 10^-9, and its
// collateral the quote atoms); the house account's VM orders only make, bids at most bid_max and asks at least ask_min.
// Never part of a bank or a commitment: the market adapter supplies it (M::kind, tick.cuh) at every tick.
struct SpotTerms {
    int64_t lo, step, lot; // step and lot positive
    uint32_t house;        // the house's Core B account (has_house)
    uint8_t has_house;
    int64_t bid_max, ask_min;
};
// Floor division by a positive divisor (Rust div_euclid there).
WORM_FN i128 floor_div128(i128 a, i128 b) {
    const i128 q = a / b;
    return a % b != 0 && a < 0 ? q - 1 : q;
}
// registry.rs Kind::Spot equity at `price` quote atoms a lot: the quote atoms plus the base units' worth, rounded down;
// false where the reference returns None (unrepresentable).
WORM_FN bool spot_equity(const SpotTerms &s, Funded row, int64_t price, int64_t &equity) {
    if (row.net_lots == 0) {
        equity = row.collateral;
        return true;
    }
    const i128 v = i128(row.collateral) + floor_div128(i128(row.net_lots) * i128(price), i128(s.lot));
    if (!fits_i64(v))
        return false;
    equity = int64_t(v);
    return true;
}

// ---- staging (staging.rs) ----
struct StagedPart {
    uint8_t id[32], chain[32], next[32];
    uint32_t market, account, index, object, total_len;
    uint8_t payload[PART_PAYLOAD_BYTES];
};
struct Staging {
    uint32_t cap, count;
    uint32_t order[PARTS]; // slots in ascending id order (the manifest's order)
    uint8_t used[PARTS];
    StagedPart parts[PARTS];
};
// Binary search: the insertion point of `id`; `found` when it is staged there.
WORM_FN uint32_t staging_find(const Staging &s, const uint8_t id[32], bool &found) {
    uint32_t lo = 0, hi = s.count;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (bytes_cmp(s.parts[s.order[mid]].id, id, 32) < 0)
            lo = mid + 1;
        else
            hi = mid;
    }
    found = lo < s.count && bytes_cmp(s.parts[s.order[lo]].id, id, 32) == 0;
    return lo;
}
enum : uint8_t { STAGED_ADDED, STAGED_PRESENT, STAGED_FULL };
COREB_FN uint8_t staging_stage(Staging &s, const PartView &p) {
    bool found;
    const uint32_t at = staging_find(s, p.id, found);
    if (found)
        return STAGED_PRESENT;
    if (s.count >= s.cap)
        return STAGED_FULL;
    uint32_t slot = 0;
    while (s.used[slot])
        ++slot;
    StagedPart &q = s.parts[slot];
    bytes_copy(q.id, p.id, 32);
    bytes_copy(q.chain, p.chain, 32);
    bytes_copy(q.next, p.next, 32);
    q.market = p.market;
    q.account = p.account;
    q.index = p.index;
    q.object = p.object;
    q.total_len = p.total_len;
    bytes_copy(q.payload, p.payload, PART_PAYLOAD_BYTES);
    s.used[slot] = 1;
    for (uint32_t i = s.count; i > at; --i)
        s.order[i] = s.order[i - 1];
    s.order[at] = slot;
    ++s.count;
    return STAGED_ADDED;
}
// The parts `owner` has staged (staging.rs Staging::owned).
WORM_FN uint32_t staging_owned(const Staging &s, uint32_t owner) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < s.count; ++i)
        n += s.parts[s.order[i]].account == owner;
    return n;
}
WORM_FN void staging_remove(Staging &s, const uint8_t id[32]) {
    bool found;
    const uint32_t at = staging_find(s, id, found);
    if (!found)
        return;
    s.used[s.order[at]] = 0;
    for (uint32_t i = at; i + 1 < s.count; ++i)
        s.order[i] = s.order[i + 1];
    --s.count;
}
constexpr uint8_t WALK_OK = 0xff;
// Staging::assemble's chain walk: WALK_OK or the Incomplete code. With `dst` it also
// copies the object bytes (index order). Nothing changes.
COREB_FN uint8_t staging_walk(const Staging &s, const uint8_t head[32], const uint8_t chain[32],
                             uint32_t market, uint32_t account, uint32_t object, uint8_t *dst,
                             uint32_t &len, uint32_t &count) {
    bool found;
    uint32_t at = staging_find(s, head, found);
    if (!found)
        return I_MISSING_PART;
    if (s.parts[s.order[at]].object != object)
        return I_WRONG_OBJECT;
    len = s.parts[s.order[at]].total_len;
    count = part_count(len);
    uint8_t id[32];
    bytes_copy(id, head, 32);
    for (uint32_t index = 0; index < count; ++index) {
        if (index > 0 && bytes_zero(id, 32))
            return I_BAD_LINK;
        at = staging_find(s, id, found);
        if (!found)
            return I_MISSING_PART;
        const StagedPart &p = s.parts[s.order[at]];
        if (!bytes_equal(p.chain, chain, 32) || p.market != market || p.account != account)
            return I_WRONG_OWNER;
        if (p.object != object)
            return I_WRONG_OBJECT;
        if (p.total_len != len)
            return I_WRONG_LENGTH;
        if (p.index != index)
            return I_WRONG_INDEX;
        if (dst)
            bytes_copy(dst + index * PART_PAYLOAD_BYTES, p.payload, part_used(p.total_len, p.index));
        bytes_copy(id, p.next, 32);
    }
    if (!bytes_zero(id, 32))
        return I_BAD_LINK;
    return WALK_OK;
}
// Drop the parts of a chain that staging_walk accepted (Staging::consume).
WORM_FN void staging_consume(Staging &s, const uint8_t head[32], uint32_t count) {
    uint8_t id[32], next[32];
    bytes_copy(id, head, 32);
    for (uint32_t i = 0; i < count; ++i) {
        bool found;
        const uint32_t at = staging_find(s, id, found);
        if (!found)
            return;
        bytes_copy(next, s.parts[s.order[at]].next, 32);
        staging_remove(s, id);
        bytes_copy(id, next, 32);
    }
}

// ---- the bank (registry.rs) ----
struct Owned {
    uint32_t client;
    uint8_t side, flags;
    uint16_t tick;
    uint64_t position;
    uint32_t remaining;
};
struct WormRec {
    WormHeader header;
    uint32_t owner, sub_account;
    uint64_t code_off, weights_off; // in Blobs; lengths are header.code_len / weights_len
    uint32_t state_off;             // in Bank::state; length header.state_len
    uint32_t n_orders;
    int64_t basis_lots;
    i128 basis_cost;
    uint32_t faults;           // consecutive faulted invocations (StakeParams::fault_limit)
    Owned orders[WORM_ORDERS]; // the ownership index, ascending client id
};
// An owner's worm-stake AMBA (registry.rs OwnerFunds): available to stake, and withdrawn
// stake waiting for its epoch to end (unlocking at the first tick of an epoch after
// unlock_epoch).
struct FundsEntry {
    uint32_t owner;
    uint64_t available, unstaking, unlock_epoch;
};

// The market's worm stake rules (registry.rs StakeParams): consensus parameters set by the
// market's opening and committed in the manifest.
struct StakeParams {
    uint64_t min_slot_stake;    // AMBA atoms a Tier 1 slot needs (a tier: x its weight)
    uint64_t notional_per_amba; // quote atoms of max_position_notional per whole AMBA staked
    uint32_t levels_base, levels_step, levels_max; // distinct quote levels per side
    uint64_t epoch_ms;          // withdrawn stake unlocks at the first tick of a later epoch
    uint32_t fault_limit;       // consecutive faults that pause a worm; 0: none
};
// registry.rs TEST_STAKE (the numbers chosen on 7 December 2026; test values but the minimum).
WORM_FN StakeParams test_stake() {
    StakeParams p;
    p.min_slot_stake = 10000 * AMBA;
    p.notional_per_amba = USDC;
    p.levels_base = 8;
    p.levels_step = 8;
    p.levels_max = 32;
    p.epoch_ms = 3600000;
    p.fault_limit = 3;
    return p;
}
// The stake a tier's slot needs.
WORM_FN u128 tier_stake(const StakeParams &p, uint8_t tier) {
    return u128(p.min_slot_stake) * tier_weight(tier);
}
// The largest max_position_notional a stake allows (whole AMBA only).
WORM_FN u128 notional_cap(const StakeParams &p, uint64_t stake) {
    return u128(stake / AMBA) * u128(p.notional_per_amba);
}
// Distinct quote levels a side may hold at this stake (0 below the minimum).
WORM_FN uint32_t stake_levels(const StakeParams &p, uint64_t stake) {
    if (stake < p.min_slot_stake || p.min_slot_stake == 0)
        return 0;
    const uint64_t extra = (stake - p.min_slot_stake) / p.min_slot_stake;
    const u128 levels = u128(p.levels_base) + u128(p.levels_step) * extra;
    return levels < p.levels_max ? uint32_t(levels) : p.levels_max;
}
struct AllocEntry {
    uint32_t sub, owner;
};
// An owner's bridged AMBA (registry.rs Bridged): ever credited from the bridge (kind 23 WORM_FUND, the quorum's
// figure of the owner's ledger) and ever sent back out (FUNDS_OUT's `after`). docs/worm.md.
struct AmbaEntry {
    uint32_t owner;
    uint64_t received, sent;
};
// An owner's charge this term for code and weights (registry.rs Bank::blob_use): blob_charge of each write.
struct BlobUse {
    uint32_t owner;
    uint64_t bytes;
};
// One order a tick placed (market.rs Placement): the j-th, from 1, rests at position = the TICK's + j.
struct Placement {
    uint64_t worm_id;
    uint32_t client_id;
    uint8_t side, flags;
    uint16_t tick;
    uint32_t size;
    uint64_t position;
};
struct Bank {
    uint8_t chain[32];
    uint32_t market;
    uint32_t registry_cap;
    uint16_t mark;
    uint8_t mark_present;
    uint64_t last_tick;    // the last logical tick applied (0: none),
    uint64_t last_time_ms; // its leader-stamped time
    uint64_t epoch;        // and epoch (time_ms / params.epoch_ms)
    StakeParams params;
    TradeEntry tape[8];
    uint32_t n_funds, n_allocs, n_worms, state_used;
    FundsEntry funds[OWNERS];  // ascending owner
    AllocEntry allocs[ALLOCS]; // ascending sub-account
    WormRec worms[WORMS];      // ascending worm id
    uint8_t state[STATE_BYTES]; // persistent-state arena, packed: RETIRE frees a worm's bytes, later ones move down
    Staging staging;
    // The kept subroot (subroot below, the value the seal folds into the authority while a worm is active): valid
    // while kept_ok. The tick that computed it keeps it (tick_commit: the tick record's subroot, over the headers and
    // states it commits); whatever else can change a header, a state or the registry clears it (init, register_worm,
    // control), and the next tick keeps it again. A copy of the bank carries it as it is; it is never serialized
    // (the manifest and the section hold what it is computed from), and a carried bank starts without it (init).
    uint8_t kept_subroot[32];
    uint32_t kept_ok;
    // The owners' bridged AMBA (AmbaEntry), ascending owner. In the manifest after the staged parts (the first of the
    // two words that were reserved), so a bank without an entry writes the bytes it wrote before it (05d36d1c9).
    uint32_t n_amba;
    AmbaEntry amba[OWNERS];
    // This term's storage (registry.rs Bank::blob_term, blob_use, state_used, Storage): what its code and weights
    // writes were charged (blob_charge; the opening's carried blobs included), each owner's share of this term's writes
    // (ascending owner), and the caps (TERM_BLOB_BYTES, OWNER_BLOB_BYTES, STATE_BYTES, OWNER_PARTS: an owner's staged
    // parts; a test's bank may hold less).
    // Consensus, as every validator applies the same writes, and never serialized: a term opens with its carried
    // blobs' charge and no owner's share (install_section), as its arena opens with only those blobs. After amba, so
    // every earlier field keeps its offset.
    uint64_t blob_term, blob_cap, owner_cap;
    uint32_t state_cap, n_blob_use, owner_parts;
    BlobUse blob_use[OWNERS];
};
// Append-only arena of code and weights bytes shared by all banks of a market. `index` (this port only, not consensus;
// none: every write appends): the objects already in the arena by content, so a write that two walks of the market
// apply (a speculative one, the committed one) takes its bytes once. Open addressing on a key's first eight bytes;
// entries are only added, and only below half the table.
struct BlobKey {
    uint64_t off;
    uint32_t len, kind; // kind 0: an empty slot
    uint8_t key[32];
};
struct BlobIndex {
    BlobKey *slots;
    uint32_t cap;
    uint32_t *n;
};
enum : uint32_t { BLOB_KEY_IMAGE = 1, BLOB_KEY_WEIGHTS = 2 };
constexpr uint64_t NO_BLOB = ~uint64_t(0);
struct Blobs {
    uint8_t *bytes;
    uint64_t used, capacity;
    BlobIndex index;
};
// The offset of an object of this kind, length and key already in the arena, or NO_BLOB.
WORM_FN uint64_t blob_find(const Blobs &b, uint32_t kind, uint32_t len, const uint8_t key[32]) {
    const BlobIndex &x = b.index;
    if (!x.slots || !x.cap || !x.n)
        return NO_BLOB;
    uint32_t at = uint32_t(rd64(key) % x.cap);
    for (uint32_t i = 0; i < x.cap; ++i, at = at + 1 == x.cap ? 0 : at + 1) {
        const BlobKey &e = x.slots[at];
        if (!e.kind)
            return NO_BLOB;
        if (e.kind == kind && e.len == len && bytes_equal(e.key, key, 32) && e.off <= b.used &&
            uint64_t(len) <= b.used - e.off)
            return e.off;
    }
    return NO_BLOB;
}
// Index an object just appended at `off` (a full table indexes nothing more).
WORM_FN void blob_index_add(Blobs &b, uint32_t kind, uint32_t len, const uint8_t key[32], uint64_t off) {
    BlobIndex &x = b.index;
    if (!x.slots || !x.cap || !x.n || 2ull * (uint64_t(*x.n) + 1) > x.cap)
        return;
    uint32_t at = uint32_t(rd64(key) % x.cap);
    for (uint32_t i = 0; i < x.cap; ++i, at = at + 1 == x.cap ? 0 : at + 1) {
        BlobKey &e = x.slots[at];
        if (e.kind)
            continue;
        e.off = off;
        e.len = len;
        bytes_copy(e.key, key, 32);
        e.kind = kind;
        ++*x.n;
        return;
    }
}

WORM_FN void init(Bank &b, const uint8_t chain[32], uint32_t market, uint32_t staging_cap,
                  uint32_t registry_cap) {
    bytes_copy(b.chain, chain, 32);
    b.market = market;
    b.registry_cap = registry_cap < WORMS ? registry_cap : WORMS;
    b.mark = 0;
    b.mark_present = 0;
    b.last_tick = 0;
    b.last_time_ms = 0;
    b.epoch = 0;
    b.params = test_stake();
    for (unsigned i = 0; i < 8; ++i)
        b.tape[i] = trade_zero();
    b.n_funds = b.n_allocs = b.n_worms = b.state_used = 0;
    b.n_amba = 0;
    b.blob_term = 0;
    b.blob_cap = TERM_BLOB_BYTES;
    b.owner_cap = OWNER_BLOB_BYTES;
    b.state_cap = STATE_BYTES;
    b.n_blob_use = 0;
    b.owner_parts = OWNER_PARTS;
    b.staging.cap = staging_cap < PARTS ? staging_cap : PARTS;
    b.staging.count = 0;
    for (uint32_t i = 0; i < PARTS; ++i)
        b.staging.used[i] = 0;
    b.kept_ok = 0;
}
WORM_FN void init(Bank &b, const uint8_t chain[32], uint32_t market) {
    init(b, chain, market, PARTS, WORMS);
}
// The opening's stake rules (init sets TEST_STAKE, as Bank::new).
WORM_FN void set_params(Bank &b, const StakeParams &p) { b.params = p; }
// A test bank's storage caps (registry.rs Bank::storage; a market's are TERM_BLOB_BYTES, OWNER_BLOB_BYTES, STATE_BYTES,
// OWNER_PARTS).
WORM_FN void set_storage(Bank &b, uint64_t blob_cap, uint64_t owner_cap, uint32_t state_cap, uint32_t owner_parts) {
    b.blob_cap = blob_cap;
    b.owner_cap = owner_cap;
    b.state_cap = state_cap < STATE_BYTES ? state_cap : STATE_BYTES;
    b.owner_parts = owner_parts;
}
// An owner's charge this term (blob_use): its entry's index in `at`, or where it would go.
WORM_FN bool blob_use_find(const Bank &b, uint32_t owner, uint32_t &at) {
    uint32_t lo = 0, hi = b.n_blob_use;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (b.blob_use[mid].owner < owner)
            lo = mid + 1;
        else
            hi = mid;
    }
    at = lo;
    return lo < b.n_blob_use && b.blob_use[lo].owner == owner;
}
// Whether `owner` may write `charge` more bytes of code and weights this term (registry.rs Bank::storage_room).
WORM_FN Outcome blob_room(const Bank &b, uint32_t owner, uint64_t charge) {
    uint32_t at;
    const bool known = blob_use_find(b, owner, at);
    const uint64_t used = known ? b.blob_use[at].bytes : 0;
    if (used > b.owner_cap || charge > b.owner_cap - used || (!known && b.n_blob_use >= OWNERS))
        return refused(R_OWNER_QUOTA);
    if (b.blob_term > b.blob_cap || charge > b.blob_cap - b.blob_term)
        return refused(R_STORAGE_FULL);
    return applied();
}
// Charge a write blob_room allowed.
WORM_FN void blob_spend(Bank &b, uint32_t owner, uint64_t charge) {
    uint32_t at;
    if (!blob_use_find(b, owner, at)) {
        for (uint32_t i = b.n_blob_use; i > at; --i)
            b.blob_use[i] = b.blob_use[i - 1];
        ++b.n_blob_use;
        b.blob_use[at].owner = owner;
        b.blob_use[at].bytes = 0;
    }
    b.blob_use[at].bytes += charge;
    b.blob_term += charge;
}
// The content key of an assembled image (BLOB_KEY_IMAGE): its header names its code and weights by hash and length.
WORM_FN void image_key(const uint8_t *img, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-blob-key/v1");
    s.add(img, WORM_HEADER_BYTES);
    hash_end(s, out);
}

WORM_FN bool funds_find(const Bank &b, uint32_t owner, uint32_t &at) {
    uint32_t lo = 0, hi = b.n_funds;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (b.funds[mid].owner < owner)
            lo = mid + 1;
        else
            hi = mid;
    }
    at = lo;
    return lo < b.n_funds && b.funds[lo].owner == owner;
}
WORM_FN bool alloc_find(const Bank &b, uint32_t sub, uint32_t &at) {
    uint32_t lo = 0, hi = b.n_allocs;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (b.allocs[mid].sub < sub)
            lo = mid + 1;
        else
            hi = mid;
    }
    at = lo;
    return lo < b.n_allocs && b.allocs[lo].sub == sub;
}
WORM_FN bool amba_find(const Bank &b, uint32_t owner, uint32_t &at) {
    uint32_t lo = 0, hi = b.n_amba;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (b.amba[mid].owner < owner)
            lo = mid + 1;
        else
            hi = mid;
    }
    at = lo;
    return lo < b.n_amba && b.amba[lo].owner == owner;
}
// What the bridge ever credited to `owner` (registry.rs Bank::amba_received).
WORM_FN uint64_t amba_received(const Bank &b, uint32_t owner) {
    uint32_t at;
    return amba_find(b, owner, at) ? b.amba[at].received : 0;
}
WORM_FN uint64_t amba_sent(const Bank &b, uint32_t owner) {
    uint32_t at;
    return amba_find(b, owner, at) ? b.amba[at].sent : 0;
}
// registry.rs has_standing: an allocated sub-account, or worm-stake funds (available or unstaking).
WORM_FN bool has_standing(const Bank &b, uint32_t owner) {
    for (uint32_t i = 0; i < b.n_allocs; ++i)
        if (b.allocs[i].owner == owner)
            return true;
    uint32_t at;
    return funds_find(b, owner, at) && (b.funds[at].available != 0 || b.funds[at].unstaking != 0);
}
WORM_FN bool worm_find(const Bank &b, uint64_t id, uint32_t &at) {
    uint32_t lo = 0, hi = b.n_worms;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (b.worms[mid].header.worm_id < id)
            lo = mid + 1;
        else
            hi = mid;
    }
    at = lo;
    return lo < b.n_worms && b.worms[lo].header.worm_id == id;
}

// funds[owner] = available (insert or replace). Full table: RegistryFull (no reference
// code; the reference's map is unbounded).
WORM_FN Outcome set_funds(Bank &b, uint32_t owner, uint64_t available) {
    uint32_t at;
    if (!funds_find(b, owner, at)) {
        if (b.n_funds >= OWNERS)
            return refused(R_REGISTRY_FULL);
        for (uint32_t i = b.n_funds; i > at; --i)
            b.funds[i] = b.funds[i - 1];
        ++b.n_funds;
        b.funds[at].owner = owner;
        b.funds[at].unstaking = 0;
        b.funds[at].unlock_epoch = 0;
    }
    b.funds[at].available = available;
    return applied();
}
WORM_FN Outcome set_alloc(Bank &b, uint32_t sub, uint32_t owner) {
    uint32_t at;
    if (!alloc_find(b, sub, at)) {
        if (b.n_allocs >= ALLOCS)
            return refused(R_REGISTRY_FULL);
        for (uint32_t i = b.n_allocs; i > at; --i)
            b.allocs[i] = b.allocs[i - 1];
        ++b.n_allocs;
        b.allocs[at].sub = sub;
    }
    b.allocs[at].owner = owner;
    return applied();
}
WORM_FN void amba_insert(Bank &b, uint32_t at, uint32_t owner) {
    for (uint32_t i = b.n_amba; i > at; --i)
        b.amba[i] = b.amba[i - 1];
    ++b.n_amba;
    b.amba[at].owner = owner;
    b.amba[at].received = 0;
    b.amba[at].sent = 0;
}
// Kind 23 WORM_FUND (registry.rs Bank::fund): `total` is the validators' quorum figure of `owner`'s bridged AMBA (its
// ledger's deposited - staked). total - received goes to funds[owner].available and received becomes total. The
// enclosing auth refuses a total at or below received first (ALREADY_EXECUTED, no position); here it is wrong-total.
// No room for a new owner in funds or the bridge table: registry-full (the reference's maps are unbounded).
// *credited: the AMBA credited.
WORM_FN Outcome fund(Bank &b, uint32_t owner, uint64_t total, uint64_t *credited) {
    uint32_t at, fat;
    const bool known = amba_find(b, owner, at);
    const uint64_t received = known ? b.amba[at].received : 0;
    if (total <= received)
        return refused(R_WRONG_TOTAL);
    const uint64_t add = total - received;
    const bool funded = funds_find(b, owner, fat);
    const uint64_t available = funded ? b.funds[fat].available : 0;
    if (available > UINT64_MAX - add)
        return refused(R_STAKE_OVERFLOW);
    if ((!known && b.n_amba >= OWNERS) || (!funded && b.n_funds >= OWNERS))
        return refused(R_REGISTRY_FULL);
    set_funds(b, owner, available + add); // an existing entry keeps its unstaking
    if (!known)
        amba_insert(b, at, owner);
    b.amba[at].received = total;
    if (credited)
        *credited = add;
    return applied();
}
WORM_FN void set_mark(Bank &b, uint16_t tick, bool present) {
    b.mark = present ? tick : 0;
    b.mark_present = present ? 1 : 0;
}

WORM_FN uint32_t active_count(const Bank &b) {
    uint32_t n = 0;
    for (uint32_t i = 0; i < b.n_worms; ++i)
        n += b.worms[i].header.active == 1;
    return n;
}
// Whether a Core B account is a bound worm sub-account (only the VM trades it).
WORM_FN bool is_bound(const Bank &b, uint32_t account) {
    for (uint32_t i = 0; i < b.n_worms; ++i)
        if (b.worms[i].sub_account == account)
            return true;
    return false;
}

WORM_FN void owner_id(const uint8_t chain[32], uint32_t market, uint32_t slot, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-owner/v2");
    s.add(chain, 32);
    put32(s, market);
    put32(s, slot);
    hash_end(s, out);
}

// registry.rs marked_equity: false where the reference returns None.
WORM_FN bool marked_equity(Funded row, uint16_t mark, bool present, int64_t &equity) {
    if (row.net_lots == 0) {
        equity = row.collateral;
        return true;
    }
    if (!present)
        return false;
    const i128 v = i128(row.collateral) + i128(row.net_lots) * i128(mark) * i128(WORM_TICK_K(row.k));
    if (!fits_i64(v))
        return false;
    equity = int64_t(v);
    return true;
}
// The same on a spot section (registry.rs Kind::Spot equity at the bank's mark).
WORM_FN bool spot_marked_equity(const SpotTerms &s, Funded row, uint16_t mark, bool present, int64_t &equity) {
    if (row.net_lots == 0) {
        equity = row.collateral;
        return true;
    }
    if (!present)
        return false;
    return spot_equity(s, row, s.lo + int64_t(mark) * s.step, equity);
}

// Kind 19: parse and stage one datagram.
COREB_FN Outcome upload(Bank &b, const uint8_t *bytes, uint32_t length) {
    PartView p{};
    const uint8_t m = parse_part(bytes, length, p);
    if (m)
        return malformed(m);
    if (p.market != b.market)
        return refused(R_WRONG_MARKET);
    if (!bytes_equal(p.chain, b.chain, 32))
        return refused(R_WRONG_CHAIN);
    // A part is unsigned: only an owner with standing stages (registry.rs upload), so an opening with no funds and no
    // allocations applies no v2 row at all (9 December: v2 rows have no row proofs yet; shared USDC verifies every row).
    if (!has_standing(b, p.account))
        return refused(R_OWNER_UNFUNDED);
    // One owner holds at most owner_parts staged at once; a part already staged is still answered (present).
    bool staged;
    staging_find(b.staging, p.id, staged);
    if (!staged && staging_owned(b.staging, p.account) >= b.owner_parts)
        return refused(R_OWNER_STAGING);
    switch (staging_stage(b.staging, p)) {
    case STAGED_ADDED:
        return applied(0);
    case STAGED_PRESENT:
        return applied(1);
    default:
        return refused(R_STAGING_FULL);
    }
}

WORM_FN uint64_t align8(uint64_t v) { return (v + 7) & ~uint64_t(7); }

// Upload::decode's checks on an assembled image (any failure is BadImage). `enclosing`
// holds one u32 per code word for the verifier.
COREB_FN bool image_valid(const uint8_t *img, uint32_t len, const WormHeader &h, uint32_t *enclosing) {
    if (len < WORM_HEADER_BYTES || !tier_valid(h.tier))
        return false;
    if (h.active > 1 || h.max_drawdown_bps > 10000 || !bytes_zero(h.reserved, 8))
        return false;
    const uint64_t total = uint64_t(h.code_len) + uint64_t(h.weights_len);
    if (h.code_len == 0 || h.code_len % 8 || total > tier_image_limit(h.tier) ||
        h.state_len > tier_state_limit(h.tier))
        return false;
    if (total != uint64_t(len - WORM_HEADER_BYTES))
        return false;
    uint8_t digest[32];
    code_hash(img + WORM_HEADER_BYTES, h.code_len, digest);
    if (!bytes_equal(digest, h.bytecode_hash, 32))
        return false;
    weights_hash(img + WORM_HEADER_BYTES + h.code_len, h.weights_len, digest);
    if (!bytes_equal(digest, h.weights_hash, 32))
        return false;
    return verify_bytecode(img + WORM_HEADER_BYTES, h.code_len, enclosing);
}

// Kind 20 after authentication of `signer`'s current root. `row` is the body's
// sub-account funded row at this position (sub-account = LE u32 at body[32]). Nothing
// changes unless every check passes. The term's state and code-and-weights caps, and the
// owner's share of the latter, are refusals after RegistryFull (StorageFull, OwnerQuota);
// a node's blob arena too small for a write the caps allow (node provisioning) is class 3,
// checked after the chain walk (where the reference assembles).
// The verifier's per-word scratch is taken from the blob arena's free tail.
// `live_orders`: the sub-account's resting orders at this position, which must be none (registry.rs
// SubAccountBusy: the worm's ownership index starts empty). `marked(row, equity)`: the row's equity at the bank's
// mark as the market's kind values it (false: no mark, or unrepresentable).
template <class E>
WORM_FN Outcome register_with(Bank &b, Blobs &blobs, uint32_t signer, const uint8_t body[64], Funded row,
                              uint32_t live_orders, uint64_t *worm_id, uint32_t *parts, E marked) {
    const uint8_t *head;
    uint32_t sub;
    if (!parse_register(body, head, sub))
        return refused(R_MALFORMED);
    uint32_t at;
    if (!alloc_find(b, sub, at) || b.allocs[at].owner != signer)
        return refused(R_NOT_ALLOCATED);
    if (is_bound(b, sub))
        return refused(R_SUB_ACCOUNT_BOUND);
    if (live_orders)
        return refused(R_SUB_ACCOUNT_BUSY);
    uint32_t len = 0, count = 0;
    uint8_t walk = staging_walk(b.staging, head, b.chain, b.market, signer, OBJECT_IMAGE, nullptr,
                                len, count);
    if (walk != WALK_OK)
        return refused(uint8_t(R_INCOMPLETE + walk));
    const uint64_t base = align8(blobs.used);
    const uint64_t scratch = align8(base + len);
    if (!blobs.bytes || scratch + 4 * uint64_t(len / 8 + 1) > blobs.capacity)
        return provision(P_BLOB_ARENA);
    uint8_t *img = blobs.bytes + base;
    staging_walk(b.staging, head, b.chain, b.market, signer, OBJECT_IMAGE, img, len, count);
    WormHeader h;
    header_parse(img, h);
    if (!image_valid(img, len, h, reinterpret_cast<uint32_t *>(blobs.bytes + scratch)))
        return refused(R_BAD_IMAGE);
    uint32_t wat;
    if (worm_find(b, h.worm_id, wat))
        return refused(R_DUPLICATE_WORM);
    uint8_t owner[32];
    owner_id(b.chain, b.market, signer, owner);
    if (!bytes_equal(owner, h.owner_account, 32))
        return refused(R_WRONG_OWNER);
    if (!tier_valid(h.tier))
        return refused(R_BAD_IMAGE); // unreachable: the image decoded
    if (u128(h.staked_amba) < tier_stake(b.params, h.tier))
        return refused(R_STAKE_BELOW_MINIMUM);
    if (u128(h.max_position_notional) > notional_cap(b.params, h.staked_amba))
        return refused(R_NOTIONAL_OVER_CAP);
    uint32_t fat;
    const bool funded = funds_find(b, signer, fat);
    if ((funded ? b.funds[fat].available : 0) < h.staked_amba)
        return refused(R_INSUFFICIENT_STAKE);
    int64_t equity;
    if (!marked(row, equity))
        return refused(R_NO_MARK);
    if (h.peak_equity != equity)
        return refused(R_EQUITY_MISMATCH);
    if (b.n_worms >= b.registry_cap)
        return refused(R_REGISTRY_FULL);
    if (uint64_t(b.state_used) + h.state_len > b.state_cap)
        return refused(R_STORAGE_FULL);
    const uint64_t charge = blob_charge(len);
    const Outcome room = blob_room(b, signer, charge);
    if (!ok(room))
        return room;
    // Effects, all at this position. (With stake 0 and no funds entry the reference
    // unwraps a missing entry; nothing is subtracted here.) An image already in the arena is mapped where it is.
    uint8_t key[32];
    image_key(img, key);
    const uint64_t seen = blob_find(blobs, BLOB_KEY_IMAGE, len, key);
    const uint64_t put = seen == NO_BLOB ? base : seen;
    b.kept_ok = 0;
    blob_spend(b, signer, charge);
    if (funded)
        b.funds[fat].available -= h.staked_amba;
    for (uint32_t i = b.n_worms; i > wat; --i)
        b.worms[i] = b.worms[i - 1];
    ++b.n_worms;
    WormRec &w = b.worms[wat];
    w.header = h;
    w.owner = signer;
    w.sub_account = sub;
    w.code_off = put + WORM_HEADER_BYTES;
    w.weights_off = put + WORM_HEADER_BYTES + h.code_len;
    w.state_off = b.state_used;
    bytes_fill(b.state + b.state_used, 0, h.state_len);
    b.state_used += h.state_len;
    w.n_orders = 0;
    w.basis_lots = 0;
    w.basis_cost = 0;
    w.faults = 0;
    if (seen == NO_BLOB) {
        blobs.used = base + len;
        blob_index_add(blobs, BLOB_KEY_IMAGE, len, key, base);
    }
    staging_consume(b.staging, head, count);
    if (worm_id)
        *worm_id = h.worm_id;
    if (parts)
        *parts = count;
    return applied();
}
// On a futures market (registry.rs Kind::Futures: marked_equity).
COREB_FN Outcome register_worm(Bank &b, Blobs &blobs, uint32_t signer, const uint8_t body[64],
                              Funded row, uint32_t live_orders, uint64_t *worm_id, uint32_t *parts) {
    return register_with(b, blobs, signer, body, row, live_orders, worm_id, parts,
                         [&b](Funded r, int64_t &equity) { return marked_equity(r, b.mark, b.mark_present, equity); });
}
// On a spot section (registry.rs Kind::Spot): the row's base units valued at the mark's cost.
COREB_FN Outcome register_worm(Bank &b, Blobs &blobs, uint32_t signer, const uint8_t body[64], Funded row,
                              uint32_t live_orders, uint64_t *worm_id, uint32_t *parts, const SpotTerms &spot) {
    return register_with(b, blobs, signer, body, row, live_orders, worm_id, parts,
                         [&b, &spot](Funded r, int64_t &equity) {
                             return spot_marked_equity(spot, r, b.mark, b.mark_present, equity);
                         });
}

// The owner-level CONTROL ops (worm_id 0, the root: parse_control), registry.rs Bank::control's first arms.
// docs/worm.md. ALLOCATE and DEALLOCATE are the sub-account's (the signer); FUNDS_OUT is the
// owner's: `after` is the owner's sent once it applies, so its release needs nothing but this applied row.
WORM_FN Outcome owner_ops(Bank &b, uint32_t signer, const Control &c) {
    uint32_t at;
    switch (c.op) {
    case OP_ALLOCATE:
        if (c.owner == signer)
            return refused(R_SELF_ALLOCATION);
        if (alloc_find(b, signer, at))
            return refused(R_ALREADY_ALLOCATED);
        return set_alloc(b, signer, c.owner); // registry-full when the table is
    case OP_DEALLOCATE:
        if (!alloc_find(b, signer, at))
            return refused(R_NOT_ALLOCATED);
        for (uint32_t i = 0; i < b.n_worms; ++i)
            if (b.worms[i].sub_account == signer)
                return refused(R_SUB_ACCOUNT_BOUND);
        for (uint32_t i = at; i + 1 < b.n_allocs; ++i)
            b.allocs[i] = b.allocs[i + 1];
        --b.n_allocs;
        return applied();
    default: { // OP_FUNDS_OUT (amount > 0: parse_control)
        uint32_t fat;
        const bool funded = funds_find(b, signer, fat);
        const uint64_t available = funded ? b.funds[fat].available : 0;
        if (c.magnitude > available)
            return refused(R_INSUFFICIENT_FUNDS);
        const bool known = amba_find(b, signer, at);
        const uint64_t sent = known ? b.amba[at].sent : 0;
        if (sent > UINT64_MAX - c.magnitude || sent + c.magnitude != c.after)
            return refused(R_WRONG_TOTAL);
        if (!known && b.n_amba >= OWNERS)
            return refused(R_REGISTRY_FULL);
        b.funds[fat].available = available - c.magnitude;
        if (!known)
            amba_insert(b, at, signer);
        b.amba[at].sent = c.after;
        return applied();
    }
    }
}

// Kind 21 after authentication under body[1]'s authority. When the worm stops at once (an
// applied PAUSE, or a STAKE_DELTA withdrawing all of its stake: Applied::Unstaked with
// staked 0) *cancel_sub is the sub-account whose live orders the caller cancels with
// cancel_all at this position; it is not written otherwise (callers preset a sentinel).
COREB_FN Outcome control_ops(Bank &b, Blobs &blobs, uint32_t signer, const uint8_t body[64],
                            uint32_t *cancel_sub) {
    Control c{};
    const uint8_t m = parse_control(body, c);
    if (m)
        return malformed(m);
    if (owner_level(c.op))
        return owner_ops(b, signer, c);
    uint32_t wi;
    if (!worm_find(b, c.worm_id, wi))
        return refused(R_UNKNOWN_WORM);
    WormRec &w = b.worms[wi];
    if (w.owner != signer)
        return refused(R_WRONG_OWNER);
    if (c.authority == AUTH_HOT && c.op != OP_PAUSE)
        return refused(R_MALFORMED);
    switch (c.op) {
    case OP_PAUSE:
        w.header.active = 0;
        w.n_orders = 0;
        if (cancel_sub)
            *cancel_sub = w.sub_account;
        return applied();
    case OP_RESUME:
        if (!tier_valid(w.header.tier))
            return refused(R_BAD_IMAGE);
        if (u128(w.header.staked_amba) < tier_stake(b.params, w.header.tier))
            return refused(R_STAKE_BELOW_MINIMUM);
        // A worm re-funded after withdrawing everything may hold less than its limits need.
        if (u128(w.header.max_position_notional) > notional_cap(b.params, w.header.staked_amba))
            return refused(R_NOTIONAL_OVER_CAP);
        w.header.active = 1;
        w.faults = 0;
        return applied();
    case OP_UPDATE_WEIGHTS: {
        uint32_t len = 0, count = 0;
        const uint8_t walk = staging_walk(b.staging, c.head, b.chain, b.market, signer,
                                          OBJECT_WEIGHTS, nullptr, len, count);
        if (walk != WALK_OK)
            return refused(uint8_t(R_INCOMPLETE + walk));
        const uint64_t base = align8(blobs.used);
        if (!blobs.bytes || base + len > blobs.capacity)
            return provision(P_BLOB_ARENA);
        uint8_t *object = blobs.bytes + base;
        staging_walk(b.staging, c.head, b.chain, b.market, signer, OBJECT_WEIGHTS, object, len,
                     count);
        uint8_t digest[32];
        weights_hash(object + 32, len - 32, digest);
        if (!bytes_equal(digest, object, 32))
            return refused(R_BAD_IMAGE);
        if (!tier_valid(w.header.tier))
            return refused(R_BAD_IMAGE);
        if (uint64_t(w.header.code_len) + (len - 32) > tier_image_limit(w.header.tier))
            return refused(R_OVER_BUDGET);
        const uint64_t charge = blob_charge(len);
        const Outcome room = blob_room(b, signer, charge);
        if (!ok(room))
            return room;
        // Weights already in the arena (the object's first 32 bytes are its weights' checked hash) are used there.
        const uint64_t seen = blob_find(blobs, BLOB_KEY_WEIGHTS, len, object);
        blob_spend(b, signer, charge);
        bytes_copy(w.header.weights_hash, object, 32);
        w.header.weights_len = len - 32;
        w.weights_off = (seen == NO_BLOB ? base : seen) + 32;
        if (seen == NO_BLOB) {
            blobs.used = base + len;
            blob_index_add(blobs, BLOB_KEY_WEIGHTS, len, object, base);
        }
        staging_consume(b.staging, c.head, count);
        return applied();
    }
    case OP_RETIRE: {
        // A stopped worm only (registry.rs Operation::Retire): stake 0, inactive, no orders. It leaves the registry,
        // so its sub-account is bound no more (is_bound) and signs again, and its state bytes are freed: every later
        // worm's state moves down by them (where a state lies is no consensus; the manifest holds its bytes).
        if (w.header.staked_amba != 0 || w.header.active != 0 || w.n_orders != 0)
            return refused(R_NOT_STOPPED);
        const uint32_t off = w.state_off, len = w.header.state_len;
        for (uint32_t i = wi; i + 1 < b.n_worms; ++i)
            b.worms[i] = b.worms[i + 1];
        --b.n_worms;
        if (len && off <= b.state_used && len <= b.state_used - off) {
            for (uint32_t i = off; i + len < b.state_used; ++i)
                b.state[i] = b.state[i + len];
            for (uint32_t i = 0; i < b.n_worms; ++i)
                if (b.worms[i].state_off > off)
                    b.worms[i].state_off -= len;
            b.state_used -= len;
        }
        return applied();
    }
    case OP_UPDATE_LIMITS:
        if (c.max_drawdown_bps > 10000)
            return refused(R_BAD_LIMITS);
        if (u128(c.max_position_notional) > notional_cap(b.params, w.header.staked_amba))
            return refused(R_NOTIONAL_OVER_CAP);
        w.header.max_position_notional = c.max_position_notional;
        w.header.max_drawdown_bps = c.max_drawdown_bps;
        return applied();
    default: { // OP_STAKE_DELTA
        uint32_t fat;
        const bool funded = funds_find(b, signer, fat);
        const uint64_t available = funded ? b.funds[fat].available : 0;
        const uint64_t staked = w.header.staked_amba;
        if (!c.withdraw) { // add: available -> the worm's escrow
            if (staked > UINT64_MAX - c.magnitude)
                return refused(R_STAKE_OVERFLOW);
            if (c.magnitude > available)
                return refused(R_INSUFFICIENT_STAKE);
            if (!funded && b.n_funds >= OWNERS)
                return refused(R_REGISTRY_FULL);
            w.header.staked_amba = staked + c.magnitude;
            set_funds(b, signer, available - c.magnitude);
            return applied();
        }
        // Withdraw: the amount waits for the epoch's end. All of it stops the worm at once;
        // part of it must leave the tier's slot stake and the worm's limits covered.
        if (c.magnitude > staked)
            return refused(R_INSUFFICIENT_STAKE);
        const uint64_t s = staked - c.magnitude;
        if (!tier_valid(w.header.tier))
            return refused(R_BAD_IMAGE);
        if (s != 0) {
            if (u128(s) < tier_stake(b.params, w.header.tier))
                return refused(R_STAKE_BELOW_MINIMUM);
            if (u128(w.header.max_position_notional) > notional_cap(b.params, s))
                return refused(R_NOTIONAL_OVER_CAP);
        }
        const uint64_t unstaking = funded ? b.funds[fat].unstaking : 0;
        if (unstaking > UINT64_MAX - c.magnitude)
            return refused(R_STAKE_OVERFLOW);
        if (!funded && b.n_funds >= OWNERS)
            return refused(R_REGISTRY_FULL);
        set_funds(b, signer, available);
        funds_find(b, signer, fat);
        b.funds[fat].unstaking = unstaking + c.magnitude;
        b.funds[fat].unlock_epoch = b.epoch;
        w.header.staked_amba = s;
        if (s == 0) {
            w.header.active = 0;
            w.n_orders = 0;
            if (cancel_sub)
                *cancel_sub = w.sub_account;
        }
        return applied();
    }
    }
}

COREB_FN Outcome control(Bank &b, Blobs &blobs, uint32_t signer, const uint8_t body[64],
                        uint32_t *cancel_sub) {
    const Outcome o = control_ops(b, blobs, signer, body, cancel_sub);
    if (o.cls == CLASS_APPLIED)
        b.kept_ok = 0; // every applied op changes a header (the kept subroot is over the active ones)
    return o;
}

// Withdrawn stake whose epoch ended (an epoch before the tick's) becomes available.
WORM_FN bool releasable(const Bank &b, uint64_t epoch) {
    for (uint32_t i = 0; i < b.n_funds; ++i)
        if (b.funds[i].unstaking > 0 && b.funds[i].unlock_epoch < epoch)
            return true;
    return false;
}
COREB_FN bool release(Bank &b, uint64_t epoch) {
    bool any = false;
    for (uint32_t i = 0; i < b.n_funds; ++i) {
        FundsEntry &f = b.funds[i];
        if (f.unstaking > 0 && f.unlock_epoch < epoch) {
            f.available = f.available > UINT64_MAX - f.unstaking ? UINT64_MAX : f.available + f.unstaking;
            f.unstaking = 0;
            any = true;
        }
    }
    return any;
}

// PAUSE's cancel-all at the control's position: every live order of the sub-account.
template <class M> COREB_FN uint32_t cancel_all(M &m, uint32_t sub_account) {
    uint32_t n = 0;
    while (true) {
        bool found = false;
        CbOrder hit{};
        m.each([&](const CbOrder &o) {
            if (!found && o.account == sub_account) {
                hit = o;
                found = true;
            }
        });
        if (!found)
            return n;
        m.remove(hit);
        ++n;
    }
}

// ---- subroot (tick.rs Registry::subroot) over a worm table and its state arena ----
WORM_FN void state_leaf(const WormHeader &h, const uint8_t *state, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-state/v2");
    put_header(s, h);
    s.add(state, h.state_len);
    hash_end(s, out);
}
// `nodes` holds one hash per worm. Merkle pairs in place (j <= 2j), the odd last node
// paired with itself.
COREB_FN void subroot_of(const WormRec *worms, uint32_t n, const uint8_t *arena,
                        uint8_t (*nodes)[32], uint8_t out[32]) {
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; ++i)
        if (worms[i].header.active == 1)
            state_leaf(worms[i].header, arena + worms[i].state_off, nodes[k++]);
    const uint64_t count = k;
    while (k > 1) {
        const uint32_t next = (k + 1) / 2;
        for (uint32_t j = 0; j < next; ++j) {
            HashSink s;
            hash_begin(s, "amoeba/tensor/worm-root/v2");
            put8(s, 1);
            s.add(nodes[2 * j], 32);
            s.add(nodes[2 * j + 1 < k ? 2 * j + 1 : 2 * j], 32);
            uint8_t h[32];
            hash_end(s, h);
            bytes_copy(nodes[j], h, 32);
        }
        k = next;
    }
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-root/v2");
    put8(s, 2);
    put64(s, count);
    if (count) {
        s.add(nodes[0], 32);
    } else {
        for (unsigned i = 0; i < 32; ++i)
            put8(s, 0);
    }
    hash_end(s, out);
}
COREB_FN void subroot(const Bank &b, const Blobs &blobs, uint8_t out[32]) {
    (void)blobs;
    if (b.kept_ok) {
        bytes_copy(out, b.kept_subroot, 32);
        return;
    }
    uint8_t nodes[WORMS][32];
    subroot_of(b.worms, b.n_worms, b.state, nodes, out);
}
// The subroot computed afresh, never the kept one (tests compare the two).
COREB_FN void subroot_fresh(const Bank &b, uint8_t out[32]) {
    uint8_t nodes[WORMS][32];
    subroot_of(b.worms, b.n_worms, b.state, nodes, out);
}

// ---- the manifest (manifest.rs) ----
// The head is hashed in chunks, so that a tick on the walk's grid hashes them side by side (9 December card run: the
// 29,968-byte manifest of 80 worms hashed on one thread was 2 of a tick's 2.7 ms). Chunk k is the manifest's bytes
// [2048 k, 2048 (k + 1)) (the last one shorter), its digest sha256("amoeba/tensor/worm-manifest-chunk/v3" || chunk), and
//   head = sha256("amoeba/tensor/worm-manifest/v3" || digest_0 || ... || digest_(m-1) || u64 manifest bytes)
// (manifest.rs head, worm_vm_section.py manifest_head). One thread: ManifestHashSink, one pass. A grid: lane k runs
// manifest_chunk(k) (ManifestWindowSink: the same serialization, only chunk k's bytes hashed, whole records outside it
// skipped), then manifest_head_of_chunks.
constexpr uint32_t MANIFEST_CHUNK = 2048;
#define COREB_MANIFEST_DOMAIN "amoeba/tensor/worm-manifest/v3"
#define COREB_MANIFEST_CHUNK_DOMAIN "amoeba/tensor/worm-manifest-chunk/v3"
// The largest manifest a bank of this build can write (the fixed 312 bytes, every list at its capacity, the whole state
// arena), and its chunks: the bound of a grid's digest table.
constexpr uint64_t MANIFEST_MAX = 312 + 4 + uint64_t(OWNERS) * 32 + 4 + uint64_t(ALLOCS) * 8 + 4 +
                                  uint64_t(WORMS) * (WORM_HEADER_BYTES + 44 + uint64_t(WORM_ORDERS) * 24) + STATE_BYTES +
                                  4 + uint64_t(PARTS) * 32 + 4 + uint64_t(OWNERS) * 24 + 4;
constexpr uint32_t MANIFEST_CHUNKS_MAX = uint32_t((MANIFEST_MAX + MANIFEST_CHUNK - 1) / MANIFEST_CHUNK);
WORM_FN uint32_t manifest_chunks(uint64_t length) { return uint32_t((length + MANIFEST_CHUNK - 1) / MANIFEST_CHUNK); }

struct ManifestHashSink {
    Sha head, chunk;
    uint64_t len;
    WORM_FN void chunk_end() {
        uint8_t d[32];
        sha_end(chunk, d);
        sha_add(head, d, 32);
    }
    WORM_FN void add(const uint8_t *p, uint64_t n) {
        while (n) {
            if (len % MANIFEST_CHUNK == 0) {
                sha_begin(chunk);
                sha_text(chunk, COREB_MANIFEST_CHUNK_DOMAIN);
            }
            const uint64_t room = MANIFEST_CHUNK - len % MANIFEST_CHUNK, take = n < room ? n : room;
            sha_add(chunk, p, take);
            p += take;
            n -= take;
            len += take;
            if (len % MANIFEST_CHUNK == 0)
                chunk_end();
        }
    }
};
WORM_FN void manifest_hash_begin(ManifestHashSink &s) {
    sha_begin(s.head);
    sha_text(s.head, COREB_MANIFEST_DOMAIN);
    s.len = 0;
}
WORM_FN void manifest_hash_end(ManifestHashSink &s, uint8_t out[32]) {
    if (s.len % MANIFEST_CHUNK)
        s.chunk_end();
    uint8_t n[8];
    wr64(n, s.len);
    sha_add(s.head, n, 8);
    sha_end(s.head, out);
}
// One chunk's bytes of the serialization hashed, everything else only counted.
struct ManifestWindowSink {
    Sha chunk;
    uint64_t len, from;
    WORM_FN void add(const uint8_t *p, uint64_t n) {
        const uint64_t at = len, to = from + MANIFEST_CHUNK;
        len += n;
        if (len <= from || at >= to)
            return;
        const uint64_t lo = at < from ? from - at : 0, hi = (len < to ? len : to) - at;
        sha_add(chunk, p + lo, hi - lo);
    }
};
// manifest_skip(s, n): put_manifest is about to write n bytes as one record or list; true (and counted) when the sink
// takes none of them, so the record is not serialized. A count skips every one (manifest_length: a step a record, not
// a field), a window the ones outside it.
template <class S> WORM_FN bool manifest_skip(S &, uint64_t) { return false; }
WORM_FN bool manifest_skip(CountSink &s, uint64_t n) {
    s.len += n;
    return true;
}
WORM_FN bool manifest_skip(ManifestWindowSink &s, uint64_t n) {
    if (s.len + n <= s.from || s.len >= s.from + MANIFEST_CHUNK) {
        s.len += n;
        return true;
    }
    return false;
}
// A registry entry's bytes in the manifest: header, owner, sub-account, basis lots and cost, faults, its orders and its
// state, each with its count.
WORM_FN uint64_t worm_manifest_bytes(const WormRec &w) {
    return WORM_HEADER_BYTES + 44 + uint64_t(w.n_orders) * 24 + w.header.state_len;
}

// put_manifest(s, b) is manifest.rs encode. The carried form (carry.cuh: the bank as a checkpoint or a term's opening
// carries it) passes `carried` true: no staged part (n_parts 0), term-local: an opening drops staged uploads (clients
// restage). After the parts, the owners' bridged AMBA (both forms: it is term-crossing state) counted in the first of
// the two words that held the open slot group until a tick's orders rested inside its own event (9 December); the
// last word is zero. An opening's binding passes `chain` in place of the bank's own (null: the bank's).
template <class S> WORM_FN void put_manifest(S &s, const Bank &b, const uint8_t *chain, bool carried) {
    const uint8_t magic[8] = {'W', 'V', 'M', 'M', 'A', 'N', '0', '2'};
    s.add(magic, 8);
    put32(s, 1);
    put32(s, b.market);
    s.add(chain ? chain : b.chain, 32);
    put64(s, b.last_tick);
    put64(s, b.last_time_ms);
    put64(s, b.epoch);
    put64(s, b.params.min_slot_stake);
    put64(s, b.params.notional_per_amba);
    put32(s, b.params.levels_base);
    put32(s, b.params.levels_step);
    put32(s, b.params.levels_max);
    put32(s, b.params.fault_limit);
    put64(s, b.params.epoch_ms);
    put16(s, b.mark_present ? b.mark : 0);
    put8(s, b.mark_present);
    put8(s, 0);
    put32(s, 0);
    if (!manifest_skip(s, 8 * 24))
        for (unsigned i = 0; i < 8; ++i)
            put_trade(s, b.tape[i]);
    // (Each record's fields are read into locals before any of them is added: on one GPU thread
    // the reads then wait on memory together, not once per field.)
    put32(s, b.n_funds);
    if (!manifest_skip(s, uint64_t(b.n_funds) * 32))
        for (uint32_t i = 0; i < b.n_funds; ++i) {
            const FundsEntry f = b.funds[i];
            put32(s, f.owner);
            put32(s, 0);
            put64(s, f.available);
            put64(s, f.unstaking);
            put64(s, f.unlock_epoch);
        }
    put32(s, b.n_allocs);
    if (!manifest_skip(s, uint64_t(b.n_allocs) * 8))
        for (uint32_t i = 0; i < b.n_allocs; ++i) {
            const AllocEntry a = b.allocs[i];
            put32(s, a.sub);
            put32(s, a.owner);
        }
    put32(s, b.n_worms);
    for (uint32_t i = 0; i < b.n_worms; ++i) {
        const WormRec &w = b.worms[i];
        if (manifest_skip(s, worm_manifest_bytes(w)))
            continue;
        const uint32_t owner = w.owner, sub = w.sub_account, faults = w.faults, n_orders = w.n_orders;
        const uint32_t state_off = w.state_off, state_len = w.header.state_len;
        const int64_t basis_lots = w.basis_lots;
        const i128 basis_cost = w.basis_cost;
        put_header(s, w.header);
        put32(s, owner);
        put32(s, sub);
        put64(s, uint64_t(basis_lots));
        put128(s, basis_cost);
        put32(s, faults);
        put32(s, n_orders);
        for (uint32_t j = 0; j < n_orders; ++j) {
            const Owned o = w.orders[j];
            put32(s, o.client);
            put8(s, o.side);
            put8(s, o.flags);
            put16(s, o.tick);
            put64(s, o.position);
            put32(s, o.remaining);
            put32(s, 0);
        }
        put32(s, state_len);
        s.add(b.state + state_off, state_len);
    }
    const uint32_t parts = carried ? 0 : b.staging.count;
    put32(s, parts);
    if (!manifest_skip(s, uint64_t(parts) * 32))
        for (uint32_t i = 0; i < parts; ++i)
            s.add(b.staging.parts[b.staging.order[i]].id, 32);
    // The owners' bridged AMBA in the first of the two words that were reserved: none writes 05d36d1c9's bytes.
    put32(s, b.n_amba);
    if (!manifest_skip(s, uint64_t(b.n_amba) * 24))
        for (uint32_t i = 0; i < b.n_amba; ++i) {
            const AmbaEntry a = b.amba[i];
            put32(s, a.owner);
            put32(s, 0);
            put64(s, a.received);
            put64(s, a.sent);
        }
    put32(s, 0);
}
template <class S> WORM_FN void put_manifest(S &s, const Bank &b) { put_manifest(s, b, nullptr, false); }
// The head (above) of the manifest put_manifest(b, chain, carried) writes, on one thread.
COREB_FN void manifest_head(const Bank &b, const uint8_t *chain, bool carried, uint8_t out[32]) {
    ManifestHashSink s;
    manifest_hash_begin(s);
    put_manifest(s, b, chain, carried);
    manifest_hash_end(s, out);
}
COREB_FN void manifest_head(const Bank &b, uint8_t out[32]) { manifest_head(b, nullptr, false, out); }
// The head of a manifest's bytes (a carried section's, as read).
COREB_FN void manifest_head_of_bytes(const uint8_t *p, uint64_t n, uint8_t out[32]) {
    ManifestHashSink s;
    manifest_hash_begin(s);
    s.add(p, n);
    manifest_hash_end(s, out);
}
COREB_FN uint64_t manifest_length(const Bank &b, const uint8_t *chain, bool carried) {
    CountSink s{0};
    put_manifest(s, b, chain, carried);
    return s.len;
}
COREB_FN uint64_t manifest_length(const Bank &b) { return manifest_length(b, nullptr, false); }
// Chunk k's digest (k < manifest_chunks(its length)): one lane's share of the head.
COREB_FN void manifest_chunk(const Bank &b, const uint8_t *chain, bool carried, uint32_t k, uint8_t out[32]) {
    ManifestWindowSink s;
    sha_begin(s.chunk);
    sha_text(s.chunk, COREB_MANIFEST_CHUNK_DOMAIN);
    s.len = 0;
    s.from = uint64_t(k) * MANIFEST_CHUNK;
    put_manifest(s, b, chain, carried);
    sha_end(s.chunk, out);
}
// Which chunks rank `rank` of a grid of `size` threads hashes at a tick (the sink's worm_vm_grid_head): first, first +
// stride, ... below the chunk count (first >= chunks: none). One chunk a warp, the warps that hash them spread evenly
// over the grid: neighbouring lanes of one warp hashing different chunks diverge and run one after another (9 December,
// a 4080 SUPER, the latency run's 80-worm bank, 16 chunks: 1.92 ms on 16 lanes of one warp, 0.18 ms on 16 blocks'
// first threads, 2.31 ms one thread hashing the whole manifest). Which thread hashes a chunk changes no byte; every
// chunk has exactly one owner at every grid size (coreb_selftest's manifest_head_by_grid).
struct ChunkOwner {
    uint32_t first, stride;
};
WORM_FN ChunkOwner manifest_chunk_owner(uint32_t rank, uint32_t size, uint32_t chunks) {
    const uint32_t warps = size / 32 ? size / 32 : 1;      // lane 0 of warp w is rank 32 w (< size)
    const uint32_t spread = chunks && warps / chunks ? warps / chunks : 1;
    const uint32_t owners = warps / spread;                 // warps 0, spread, 2 spread, ... hash chunks
    if (rank % 32 || (rank / 32) % spread || rank / 32 / spread >= owners)
        return ChunkOwner{chunks, 1};
    return ChunkOwner{rank / 32 / spread, owners};
}
// The head from the m = manifest_chunks(length) digests of its chunks, in order.
WORM_FN void manifest_head_of_chunks(const uint8_t (*digests)[32], uint32_t m, uint64_t length, uint8_t out[32]) {
    Sha h;
    sha_begin(h);
    sha_text(h, COREB_MANIFEST_DOMAIN);
    for (uint32_t k = 0; k < m; ++k)
        sha_add(h, digests[k], 32);
    uint8_t n[8];
    wr64(n, length);
    sha_add(h, n, 8);
    sha_end(h, out);
}

} // namespace tc_worm::coreb
