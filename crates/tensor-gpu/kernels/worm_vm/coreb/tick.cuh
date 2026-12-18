#pragma once
// One funded logical tick on Core B's grid (coreb/market.rs apply_tick) with the generic
// transition it calls (tick.rs transition_with, tick/auction.rs stage and clear), split in
// three phases:
//   tick_prepare  (one thread)  steps 1-3: checks, continuous fills, the frozen snapshot and
//                               funded views, breakers, ranking, admission, invocations;
//   tick_invoke   (one warp per admitted worm, independent): the VM;
//   tick_finish   (one thread)  intent staging, the batch auction, steps 4-6, commit: the surviving fresh orders
//                               rest in the same event, the j-th at the TICK's position + j (9 December);
//                               tick_settle (nothing written) then tick_commit (the bank, then the market).
// Neither the bank nor the market changes before tick_finish commits, and nothing changes
// on refusal. The caller must not change the bank or the market between the phases.
// The market is futures (Core B's grid) or a spot section: M::kind() (FuturesKind, SpotKind below;
// docs/worm.md 6.8).
#include "bank.cuh"

namespace tc_worm::coreb {

struct TickInput {
    uint64_t tick_id;
    uint8_t block_hash[32]; // the certified parent hash carried by the TICK row
    uint64_t units;         // max_tick_compute_units
    uint16_t margin_bps;    // initial_margin_bps
    uint64_t time_ms;       // the TICK row's leader-stamped time, never before the last tick's
};
// The most orders one tick can place (market.rs placement_bound): eight intents per admitted worm, at most
// floor(units / 65,536) worms (the Tier 1 budget) and at most the registry's capacity.
WORM_FN uint64_t placement_bound(uint64_t units, uint32_t capacity) {
    const uint64_t worms = units / 65536;
    return 8 * (worms < capacity ? worms : uint64_t(capacity));
}
WORM_FN bool in_domain(uint16_t tick) { return tick >= TICK_MIN && tick <= TICK_MAX; }

constexpr uint32_t NONE = 0xffffffffu;
enum : uint8_t { D_ACCEPTED = 0, D_REJECTED, D_DEFERRED_INSERTED, D_DEFERRED_DROPPED };

// tick::Order in the working book. Accounts are indices into Work::accts (worm accounts
// are the worm table's indices); the reference's Account ordering never reaches an output.
struct TOrder {
    uint32_t acct;
    uint32_t client_id;
    uint64_t id;
    int64_t price, size;
    uint8_t side, flags;
    uint8_t fresh; // Priority::Fresh (else Priority::Opening(opening))
    uint8_t live;    // in the staged / cleared book
    uint32_t idx;    // Fresh: intent index
    uint32_t origin; // opening orders: index into Work::mkt; fresh: NONE
    uint64_t opening;
    uint64_t wid; // Fresh: worm id
    uint8_t key[32];
};
// Priority order: Opening(position) < Fresh(tie key, worm id, intent index).
WORM_FN bool prio_less(const TOrder &a, const TOrder &b) {
    if (a.fresh != b.fresh)
        return !a.fresh;
    if (!a.fresh)
        return a.opening < b.opening;
    const int c = bytes_cmp(a.key, b.key, 32);
    if (c)
        return c < 0;
    if (a.wid != b.wid)
        return a.wid < b.wid;
    return a.idx < b.idx;
}

struct Acct {
    uint8_t worm, tripped, touched;
    uint32_t slot;  // the Core B account (a worm's sub-account)
    uint32_t wi;    // worm accounts: index into the worm table
    uint32_t count; // open orders in the opening book
    Funded row;     // the funded row; batch fills update it in tick_finish
    WormAccountView view;
    int64_t position; // the auction's position (the ledger's position_lots)
};
struct IntentOutcome {
    uint64_t worm_id;
    uint32_t idx;
    uint8_t disposition;
};
struct FillRec {
#if TC_RANGES
    uint32_t order[2]; // indices of the executable bid and ask, before slot recycling
#endif
    uint32_t buyer, seller; // account indices
    int64_t size;
    uint8_t side; // the younger order's side
};

struct Work {
#if TC_RELIST
    int64_t k;
#endif
    uint8_t ready;
    uint8_t release_only; // no active worm: the tick only releases withdrawn stake
    TickInput in;
    uint64_t epoch; // in.time_ms / params.epoch_ms
    StakeParams params;
    uint32_t levels[WORMS];     // distinct quote levels per side each worm's stake allows
    uint8_t was_active[WORMS];  // active before the breakers and the fault limit
    int64_t lvl_prices[WORM_ORDERS + 1]; // admit's scratch
    uint64_t position;
    int64_t mark_atoms;
    uint32_t order_capacity;
    // The bank's registry as this tick changes it (headers, ownership, basis, states).
    uint32_t n_worms, state_used;
    WormRec worms[WORMS];
    alignas(16) uint8_t state[STATE_BYTES]; // committed states; successful invocations write
    alignas(16) uint8_t priv[STATE_BYTES];  // the VM's private working states
    // The market's live orders in ascending position, and the funded accounts.
    uint32_t n_mkt, n_accts;
    CbOrder mkt[BOOK];
    CbOrder mkt_tmp[BOOK];
    Acct accts[ACCOUNTS];
    // The working book: opening orders, then fresh orders appended; cancelled and tripped
    // slots are compacted away when it fills (its order never reaches an output), so it
    // needs no more than the staged book, which admission bounds by order_capacity.
    uint32_t n_ord, n_live;
    uint8_t overflow;
    TOrder ord[BOOK];
    int64_t keep[BOOK]; // per market order: its remaining after the tick, or -1: it left
    uint32_t mkt_client[BOOK]; // per market order: worm client id (0 for ordinary orders)
    uint8_t mkt_flags[BOOK];
    // VM phase.
    uint32_t admitted; // invocations: tick_invoke(work, i, ...) for i < admitted
    uint32_t n_tripped;
    uint64_t admitted_ids[WORMS]; // rank order
    uint64_t tripped_ids[WORMS];  // ascending
    uint32_t adm_wi[WORMS];       // admitted -> worm index
    uint32_t adm_of[WORMS];       // worm index -> admitted or NONE
    alignas(16) uint8_t snapshot[SNAPSHOT_BYTES];
    alignas(16) uint8_t ctx[WORMS][CONTEXT_BYTES];
    Invocation inv[WORMS];
    Result res[WORMS];
    VmState vm[WORMS];
    alignas(16) uint8_t scratch[WORMS][49152]; // per-invocation VM scratch (Tier 2 size)
    // Prepare scratch.
    int64_t lvl_size[2][1024];
    uint32_t lvl_count[2][1024];
    int64_t cf_lots[WORM_ORDERS], cf_price[WORM_ORDERS];
    // Auction scratch.
    uint32_t n_out;
    IntentOutcome outcomes[INTENTS];
    uint32_t nb, na, n_def, n_final, n_cand;
    uint32_t bids[BOOK], asks[BOOK], def[BOOK], fin[BOOK], tmp[BOOK + 1];
    int64_t cand[BOOK + 1], cand_tmp[BOOK + 1];
    int64_t consumed[BOOK]; // per-order overlay of a trial (lots taken or cancelled)
    int64_t delta[ACCOUNTS]; // per-account position overlay of a trial
    uint8_t dropped[BOOK];
    uint32_t n_fills;
    FillRec fills[2 * BOOK];
    int64_t clearing; // 0: none
    uint8_t nodes[WORMS][32];
    // Settlement, for the commit: the tape after the fills, the opening orders that left or
    // shrank (ascending market index) and the accounts the fills touched (ascending).
    TradeEntry tape[8];
    uint8_t settled;  // tick_settle applied; tick_commit may follow
    uint8_t lanes_ok; // tick_prepare_lanes prepared it with its indexes (tick_settle_lanes may follow)
    uint32_t n_chg, n_tch;
    uint32_t chg[BOOK];
    uint32_t tch[ACCOUNTS];
    // A spot section's terms for this tick (SpotKind::stash; unread on futures).
    SpotTerms spot;
};

struct RecFill {
    uint32_t buyer, seller, lots;
};
struct RecDropped {
    uint64_t worm;
    uint32_t client;
};
// The WVMCB001 tick record (put_tick_record serializes it).
struct TickRecord {
    uint64_t position;
    uint32_t n_admitted, n_tripped, n_outcomes, n_fills, n_placements, n_dropped;
    uint64_t admitted[WORMS];
    uint64_t tripped[WORMS];
    IntentOutcome outcomes[INTENTS];
    uint16_t clearing_tick; // 0: none
    RecFill fills[2 * BOOK];
    Placement placements[PENDING];
    RecDropped dropped[PENDING];
    uint8_t subroot[32];
    uint32_t active_after;
};
template <class S> WORM_FN void put_tick_record(S &s, const TickRecord &r) {
    put64(s, r.position);
    put32(s, r.n_admitted);
    for (uint32_t i = 0; i < r.n_admitted; ++i)
        put64(s, r.admitted[i]);
    put32(s, r.n_tripped);
    for (uint32_t i = 0; i < r.n_tripped; ++i)
        put64(s, r.tripped[i]);
    put32(s, r.n_outcomes);
    for (uint32_t i = 0; i < r.n_outcomes; ++i) {
        put64(s, r.outcomes[i].worm_id);
        put32(s, r.outcomes[i].idx);
        put8(s, r.outcomes[i].disposition);
    }
    put16(s, r.clearing_tick);
    put32(s, r.n_fills);
    for (uint32_t i = 0; i < r.n_fills; ++i) {
        put32(s, r.fills[i].buyer);
        put32(s, r.fills[i].seller);
        put32(s, r.fills[i].lots);
    }
    put32(s, r.n_placements);
    for (uint32_t i = 0; i < r.n_placements; ++i) {
        const Placement &p = r.placements[i];
        put64(s, p.worm_id);
        put32(s, p.client_id);
        put8(s, p.side);
        put8(s, p.flags);
        put16(s, p.tick);
        put32(s, p.size);
        put64(s, p.position);
        uint8_t leaf[32];
        placement_leaf(r.position, i + 1, leaf);
        s.add(leaf, 32);
    }
    put32(s, r.n_dropped);
    for (uint32_t i = 0; i < r.n_dropped; ++i) {
        put64(s, r.dropped[i].worm);
        put32(s, r.dropped[i].client);
    }
    s.add(r.subroot, 32);
    put32(s, r.active_after);
}

// ---- Core B's capped-claim predicate (tc.cuh co_free / CoAgg), in wide integers ----
struct Agg {
    i128 bid_lots, bid_cost, ask_lots, ask_cost;
};
WORM_FN void agg_add(Agg &g, uint8_t side, i128 lots, i128 tick) {
    if (side == BID) {
        g.bid_lots += lots;
        g.bid_cost += lots * tick;
    } else {
        g.ask_lots += lots;
        g.ask_cost += lots * tick;
    }
}
WORM_FN bool agg_fits_i64(const Agg &g) {
    return fits_i64(g.bid_lots) && fits_i64(g.bid_cost) && fits_i64(g.ask_lots) &&
           fits_i64(g.ask_cost);
}
#if TC_RELIST
WORM_FN i128 worm_free_at(int64_t k, int64_t net_lots, int64_t collateral, const Agg &g) {
#else
#define worm_free_at(k, ...) co_free(__VA_ARGS__)
WORM_FN i128 co_free(int64_t net_lots, int64_t collateral, const Agg &g) {
#endif
    const i128 n = net_lots;
    const i128 short_ = n < 0 ? -n : 0, long_ = n > 0 ? n : 0;
    const i128 b = min128(g.bid_lots, short_);
    const i128 bid_gain = i128(CO_TOP) * b - g.bid_cost;
    const i128 over = g.ask_lots - long_;
    const i128 ask_gain = g.ask_cost - i128(CO_TOP) * max128(over, 0);
    const i128 reserve = max128(max128(0, -bid_gain), -ask_gain);
    return i128(collateral) - i128(WORM_TICK_K(k)) * (i128(CO_TOP) * short_ + reserve);
}

// ---- the market kind (registry.rs Kind; docs/worm.md 6.8) ----
// What a tick's prices, funded views, funding test and fills mean is the market's kind: M::kind() returns a
// FuturesKind (Core B's grid, today's expressions exactly) or a SpotKind (a spot section's grid and house); the tick
// stashes it in Work (stash) and reads it through the kind's static functions, so a futures build inlines the very
// expressions it always had. Nothing here is persisted or committed.
struct FuturesKind {
    static constexpr bool SPOT = false;
    WORM_FN void stash(Work &) const {}
    // Quote atoms a lot at `tick` (any integer type: the call keeps the caller's own conversion).
    template <class T> static WORM_FN int64_t price(const Work &w, T tick) {
        (void)w;
        return int64_t(tick) * WORM_TICK_K(w.k);
    }
    // Whether a VM price is on the grid, and its tick (on the grid; the domain is the caller's).
    static WORM_FN bool on_grid(const Work &w, int64_t price) {
        (void)w;
        return price % WORM_TICK_K(w.k) == 0;
    }
    static WORM_FN int64_t tick_at(const Work &w, int64_t price) {
        (void)w;
        return price / WORM_TICK_K(w.k);
    }
    // The record's clearing tick (0: no clearing price).
    static WORM_FN uint16_t clearing_tick(const Work &w, int64_t clearing) {
        (void)w;
        return uint16_t(clearing / WORM_TICK_K(w.k));
    }
    // The VM's position_lots (and the auction's position).
    static WORM_FN int64_t position_lots(const Work &, const Funded &row) { return row.net_lots; }
    // The row's equity at the mark (w.mark_atoms); false: unrepresentable.
    static WORM_FN bool equity(const Work &w, const Funded &row, int64_t &out) {
        const i128 e = i128(row.collateral) + i128(row.net_lots) * i128(w.mark_atoms);
        if (!fits_i64(e))
            return false;
        out = int64_t(e);
        return true;
    }
    // The VM's collateral, given the row's equity.
    static WORM_FN int64_t view_collateral(const Work &, const Funded &row, int64_t) { return row.collateral; }
    // Whether the row funds the resting sums g (Core B's capped claim).
    static WORM_FN bool funds(const Work &w, const Funded &row, const Agg &g) {
        (void)w;
        return worm_free_at(w.k, row.net_lots, row.collateral, g) >= 0;
    }
    // A fill of `lots` (positive: bought) for `cash` quote atoms (positive: received); false: unrepresentable.
    static WORM_FN bool fill(const Work &, Funded &row, int64_t lots, i128 cash) {
        const i128 n = i128(row.net_lots) + lots;
        const i128 c = i128(row.collateral) + cash;
        if (!fits_i64(n) || !fits_i64(c))
            return false;
        row.net_lots = int64_t(n);
        row.collateral = int64_t(c);
        return true;
    }
    // Whether staging refuses a candidate for its account's bounds (a spot house's; futures has none).
    template <class O> static WORM_FN bool house_refuses(const Work &, const O &) { return false; }
};
// A spot section (registry.rs Kind::Spot, market.rs House): tick t costs lo + t x step quote atoms a lot of `lot`
// base units; a row's net_lots are base units (never negative: no short) and its collateral quote atoms. The VM sees
// whole lots held as its position and the row's value at the mark as both collateral and equity, so the spec's margin
// rule at 10,000 bps (the only margin a spot tick takes) allows no leverage; funding is fully paid (unified req_with).
struct SpotKind {
    static constexpr bool SPOT = true;
    SpotTerms terms;
    WORM_FN void stash(Work &w) const { w.spot = terms; }
    template <class T> static WORM_FN int64_t price(const Work &w, T tick) {
        return w.spot.lo + int64_t(tick) * w.spot.step;
    }
    static WORM_FN bool on_grid(const Work &w, int64_t price) {
        return price >= w.spot.lo && (price - w.spot.lo) % w.spot.step == 0;
    }
    static WORM_FN int64_t tick_at(const Work &w, int64_t price) { return (price - w.spot.lo) / w.spot.step; }
    static WORM_FN uint16_t clearing_tick(const Work &w, int64_t clearing) {
        return clearing ? uint16_t(tick_at(w, clearing)) : uint16_t(0);
    }
    static WORM_FN int64_t position_lots(const Work &w, const Funded &row) {
        return low_i64(floor_div128(row.net_lots, w.spot.lot));
    }
    static WORM_FN bool equity(const Work &w, const Funded &row, int64_t &out) {
        return spot_equity(w.spot, row, w.mark_atoms, out);
    }
    static WORM_FN int64_t view_collateral(const Work &, const Funded &, int64_t equity) { return equity; }
    // Fully paid: quote atoms for every bid at its cost, base units for every ask's lots.
    static WORM_FN bool funds(const Work &w, const Funded &row, const Agg &g) {
        const i128 quote = i128(w.spot.lo) * g.bid_lots + i128(w.spot.step) * g.bid_cost;
        const i128 base = i128(w.spot.lot) * g.ask_lots;
        return i128(row.collateral) >= quote && i128(row.net_lots) >= base;
    }
    static WORM_FN bool fill(const Work &w, Funded &row, int64_t lots, i128 cash) {
        const i128 n = i128(row.net_lots) + i128(lots) * i128(w.spot.lot);
        const i128 c = i128(row.collateral) + cash;
        if (!fits_i64(n) || !fits_i64(c))
            return false;
        row.net_lots = int64_t(n);
        row.collateral = int64_t(c);
        return true;
    }
    // The house only makes, inside its committed bounds (contract 21.4): post-only, bids at most bid_max, asks at
    // least ask_min.
    template <class O> static WORM_FN bool house_refuses(const Work &w, const O &c) {
        return w.spot.has_house && w.accts[c.acct].slot == w.spot.house &&
               (!(c.flags & POST_ONLY) || (c.side == BID ? c.price > w.spot.bid_max : c.price < w.spot.ask_min));
    }
};

// Average-cost basis after a fill of `lots` (positive: bought) at `price` atoms
// (market.rs basis_fill; wrapping where the reference's debug build would panic).
WORM_FN void basis_fill(WormRec &w, int64_t lots, int64_t price) {
    const i128 l = lots, p = price, b = w.basis_lots;
    if (b == 0 || (b > 0) == (l > 0)) {
        w.basis_lots = wrap_add64(w.basis_lots, lots);
        w.basis_cost = add128(w.basis_cost, mul128(l, p));
    } else if (uabs128(l) <= uabs128(b)) {
        w.basis_cost = sub128(w.basis_cost, mul128(w.basis_cost, i128(uabs128(l))) / i128(uabs128(b)));
        w.basis_lots = wrap_add64(w.basis_lots, lots);
        if (w.basis_lots == 0)
            w.basis_cost = 0;
    } else {
        const i128 rest = b + l;
        w.basis_lots = low_i64(rest);
        w.basis_cost = mul128(rest, p);
    }
}
WORM_FN int64_t entry_price(const WormRec &w) {
    return w.basis_lots == 0 ? 0 : low_i64(w.basis_cost / i128(w.basis_lots));
}

WORM_FN void tie_key(const uint8_t block_hash[32], uint64_t id, uint32_t idx, uint8_t out[32]) {
    HashSink s;
    hash_begin(s, "amoeba/tensor/worm-tie/v1");
    s.add(block_hash, 32);
    put64(s, id);
    put32(s, idx);
    hash_end(s, out);
}

// The view's 40 bytes and the snapshot's 1,072 (spec §2, little-endian).
WORM_FN void view_bytes(const WormAccountView &v, uint8_t *o) {
    wr64(o, uint64_t(v.collateral));
    wr64(o + 8, uint64_t(v.position_lots));
    wr64(o + 16, uint64_t(v.entry_price));
    wr64(o + 24, uint64_t(v.equity));
    wr32(o + 32, v.open_orders);
    wr32(o + 36, v._pad);
}
WORM_FN void level_bytes(int64_t price, int64_t size, uint32_t count, uint8_t *o) {
    wr64(o, uint64_t(price));
    wr64(o + 8, uint64_t(size));
    wr32(o + 16, count);
    wr32(o + 20, 0);
}
WORM_FN void trade_bytes(const TradeEntry &t, uint8_t *o) {
    wr64(o, uint64_t(t.price));
    wr64(o + 8, uint64_t(t.size));
    o[16] = t.side;
    bytes_copy(o + 17, t._pad, 7);
}

// MarketInput::snapshot over the opening book (every price on the grid), then
// MarketSnapshot::book_metrics, serialized into Work::snapshot.
template <class K> COREB_FN void build_snapshot(Work &w, const Bank &bank) {
    for (unsigned s = 0; s < 2; ++s)
        for (unsigned t = 0; t < 1024; ++t) {
            w.lvl_size[s][t] = 0;
            w.lvl_count[s][t] = 0;
        }
    for (uint32_t i = 0; i < w.n_mkt; ++i) {
        const CbOrder &o = w.mkt[i];
        w.lvl_size[o.side][o.tick] += o.remaining;
        w.lvl_count[o.side][o.tick] += 1;
    }
    uint8_t *s = w.snapshot;
    bytes_fill(s, 0, SNAPSHOT_BYTES);
    wr64(s, w.in.tick_id);
    wr32(s + 8, bank.market);
    bytes_copy(s + 16, w.in.block_hash, 32);
    wr64(s + 48, uint64_t(w.mark_atoms));
    uint32_t nb = 0, na = 0;
    int64_t bid0 = 0, ask0 = 0;
    i128 bsum = 0, asum = 0;
    for (int t = 1023; t >= 0 && nb < 16; --t)
        if (w.lvl_count[BID][t]) {
            const int64_t price = K::price(w, t);
            if (!nb)
                bid0 = price;
            level_bytes(price, w.lvl_size[BID][t], w.lvl_count[BID][t], s + 112 + 24 * nb++);
            bsum += w.lvl_size[BID][t];
        }
    for (int t = 0; t < 1024 && na < 16; ++t)
        if (w.lvl_count[ASK][t]) {
            const int64_t price = K::price(w, t);
            if (!na)
                ask0 = price;
            level_bytes(price, w.lvl_size[ASK][t], w.lvl_count[ASK][t], s + 496 + 24 * na++);
            asum += w.lvl_size[ASK][t];
        }
    int64_t mid, spread;
    if (nb > 0 && na > 0) {
        mid = int64_t((i128(bid0) + i128(ask0)) / 2);
        spread = ask0 - bid0;
    } else {
        mid = w.mark_atoms;
        spread = 0;
    }
    const int64_t imbalance = bsum + asum == 0 ? 0 : low_i64(65536 * (bsum - asum) / (bsum + asum));
    wr64(s + 64, uint64_t(mid));
    wr64(s + 72, uint64_t(spread));
    wr64(s + 80, uint64_t(imbalance));
    wr64(s + 88, uint64_t(bank.tape[0].price));
    wr64(s + 96, uint64_t(bank.tape[0].size));
    wr32(s + 104, nb);
    wr32(s + 108, na);
    for (unsigned i = 0; i < 8; ++i)
        trade_bytes(bank.tape[i], s + 880 + 24 * i);
}

// Binary search of the opening book by position.
WORM_FN const CbOrder *mkt_at(const Work &w, uint64_t position) {
    uint32_t lo = 0, hi = w.n_mkt;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (w.mkt[mid].position < position)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < w.n_mkt && w.mkt[lo].position == position ? &w.mkt[lo] : nullptr;
}
WORM_FN uint32_t worm_of_sub(const Work &w, uint32_t slot) {
    for (uint32_t i = 0; i < w.n_worms; ++i)
        if (w.worms[i].sub_account == slot)
            return i;
    return NONE;
}

// Binary search of the worm table (ascending id): the index of worm `id`, or NONE.
WORM_FN uint32_t worm_index(const Work &w, uint64_t id) {
    uint32_t lo = 0, hi = w.n_worms;
    while (lo < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (w.worms[mid].header.worm_id < id)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < w.n_worms && w.worms[lo].header.worm_id == id ? lo : NONE;
}

// Phase 1 (one thread). Applied: the tick can proceed; work.admitted invocations wait.
template <class M>
COREB_FN Outcome tick_prepare(const Bank &bank, const Blobs &blobs, const M &m, const TickInput &in,
                             Work &w) {
    using K = decltype(m.kind());
#if TC_RELIST
    w.k = m.tick_k();
#endif
    m.kind().stash(w);
    w.ready = 0;
    w.lanes_ok = 0;
    w.admitted = 0;
    w.release_only = 0;
    // The TICK row's id and leader-stamped time never go back.
    if (in.tick_id <= bank.last_tick || in.time_ms < bank.last_time_ms)
        return refused(T_STALE_TICK);
    w.in = in;
    w.epoch = bank.params.epoch_ms ? in.time_ms / bank.params.epoch_ms : 0;
    // 1. Active count after the preceding controls; zero skips every v2 phase. Withdrawn
    //    stake whose epoch ended is released all the same: the tick then only ends the
    //    epoch, at its own position (tick_finish).
    if (active_count(bank) == 0) {
        if (!releasable(bank, w.epoch))
            return refused(T_NO_ACTIVE_WORMS);
        w.release_only = 1;
        w.position = m.executed() + 1;
        w.ready = 1;
        return applied();
    }
    if (!bank.mark_present)
        return refused(T_NO_MARK);
    // The complete book, ascending position (M::each may visit in any order).
    w.n_mkt = 0;
    bool bad = false;
    const bool over = m.live() > BOOK;
    m.each([&](const CbOrder &o) {
        bad |= !in_domain(o.tick) || o.remaining == 0;
        if (w.n_mkt < BOOK)
            w.mkt[w.n_mkt++] = o;
    });
    // A spot tick takes full margin only (no leverage: market.rs apply_tick).
    if (!in_domain(bank.mark) || bad || in.margin_bps < 1 || in.margin_bps > 10000 ||
        (K::SPOT && in.margin_bps != 10000))
        return refused(T_INVALID_INPUT);
    // Core B's continuous book is never crossed; a crossed opening is no valid input (market.rs).
    {
        uint32_t bb = 0, ba = 0xffffffffu;
        for (uint32_t i = 0; i < w.n_mkt; ++i) {
            const CbOrder &o = w.mkt[i];
            if (o.side == BID && (bb == 0 || o.tick > bb))
                bb = o.tick;
            if (o.side == ASK && o.tick < ba)
                ba = o.tick;
        }
        if (bb && ba != 0xffffffffu && bb >= ba)
            return refused(T_INVALID_INPUT);
    }
    if (over || bank.n_worms > WORMS)
        return refused(T_OVERFLOW); // node provisioning (working book)
    merge_sort(w.mkt, w.mkt_tmp, w.n_mkt,
               [](const CbOrder &a, const CbOrder &b) { return a.position < b.position; });
    w.position = m.executed() + 1;
    w.mark_atoms = K::price(w, bank.mark);
    w.params = bank.params;
    w.order_capacity = m.capacity();
    w.n_worms = bank.n_worms;
    for (uint32_t i = 0; i < w.n_worms; ++i) {
        w.worms[i] = bank.worms[i];
        w.levels[i] = stake_levels(bank.params, bank.worms[i].header.staked_amba);
        w.was_active[i] = bank.worms[i].header.active == 1;
    }
    w.state_used = bank.state_used;
    bytes_copy(w.state, bank.state, bank.state_used);

    // 2. Continuous fills of worm orders since the last tick (at each order's own tick):
    //    a position-only lookup in the gathered book, as the reference's by_position map.
    for (uint32_t wi = 0; wi < w.n_worms; ++wi) {
        WormRec &r = w.worms[wi];
        uint32_t nf = 0, kept = 0;
        for (uint32_t j = 0; j < r.n_orders; ++j) {
            Owned o = r.orders[j];
            const CbOrder *c = mkt_at(w, o.position);
            const uint32_t now = c && c->account == r.sub_account ? c->remaining : 0;
            const uint32_t filled = o.remaining > now ? o.remaining - now : 0;
            o.remaining = now;
            if (filled > 0) {
                w.cf_lots[nf] = o.side == BID ? int64_t(filled) : -int64_t(filled);
                w.cf_price[nf] = K::price(w, o.tick);
                ++nf;
            }
            if (now != 0)
                r.orders[kept++] = o;
        }
        r.n_orders = kept;
        for (uint32_t k = 0; k < nf; ++k)
            basis_fill(r, w.cf_lots[k], w.cf_price[k]);
        const int64_t held = K::position_lots(w, m.row(r.sub_account));
        if (r.basis_lots != held) {
            r.basis_lots = held;
            r.basis_cost = i128(held) * i128(w.mark_atoms);
        }
    }

    // 3. The transition's inputs: the complete book and the funded views.
    for (uint32_t wi = 0; wi < w.n_worms; ++wi) {
        Acct &a = w.accts[wi];
        a.worm = 1;
        a.tripped = a.touched = 0;
        a.slot = w.worms[wi].sub_account;
        a.wi = wi;
        a.count = 0;
        a.row = m.row(a.slot);
    }
    w.n_accts = w.n_worms;
    // Ordinary accounts: their orders grouped by account (stable: ascending position).
    uint32_t n_plain = 0;
    for (uint32_t i = 0; i < w.n_mkt; ++i) {
        const uint32_t wi = worm_of_sub(w, w.mkt[i].account);
        TOrder &o = w.ord[i];
        const CbOrder &c = w.mkt[i];
        o.side = c.side;
        o.price = K::price(w, c.tick);
        o.size = c.remaining;
        o.fresh = 0;
        o.live = 1;
        o.opening = c.position;
        o.idx = 0;
        o.origin = i;
        o.wid = 0;
        if (wi != NONE) {
            const WormRec &r = w.worms[wi];
            uint32_t j = 0;
            while (j < r.n_orders && r.orders[j].position != c.position)
                ++j;
            // The reference indexes its ownership map here and panics on a worm
            // sub-account order outside it; this port refuses the tick.
            if (j == r.n_orders)
                return refused(T_INVALID_INPUT);
            o.acct = wi;
            o.client_id = r.orders[j].client;
            o.id = r.orders[j].client;
            o.flags = r.orders[j].flags;
            w.mkt_client[i] = o.client_id;
            w.mkt_flags[i] = o.flags;
        } else {
            o.acct = NONE;
            o.client_id = 0;
            o.id = c.position;
            o.flags = 0;
            w.mkt_client[i] = 0;
            w.mkt_flags[i] = 0;
            w.tmp[n_plain++] = i;
        }
    }
    merge_sort(w.tmp, w.bids, n_plain, [&w](uint32_t a, uint32_t b) {
        return w.mkt[a].account < w.mkt[b].account;
    });
    for (uint32_t k = 0; k < n_plain; ++k) {
        const uint32_t i = w.tmp[k];
        if (k == 0 || w.mkt[w.tmp[k - 1]].account != w.mkt[i].account) {
            Acct &a = w.accts[w.n_accts++];
            a.worm = 0;
            a.tripped = a.touched = 0;
            a.slot = w.mkt[i].account;
            a.wi = NONE;
            a.count = 0;
            a.row = m.row(a.slot);
        }
        w.ord[i].acct = w.n_accts - 1;
    }
    for (uint32_t i = 0; i < w.n_mkt; ++i)
        w.accts[w.ord[i].acct].count += 1;
    // The funded views; an unrepresentable equity refuses the tick.
    for (uint32_t k = 0; k < w.n_accts; ++k) {
        Acct &a = w.accts[k];
        int64_t equity;
        if (!K::equity(w, a.row, equity))
            return refused(T_OVERFLOW);
        const int64_t lots = K::position_lots(w, a.row);
        a.view.collateral = K::view_collateral(w, a.row, equity);
        a.view.position_lots = lots;
        a.view.entry_price = a.worm && lots != 0 ? entry_price(w.worms[a.wi]) : 0;
        a.view.equity = equity;
        a.view.open_orders = a.count;
        a.view._pad = 0;
        a.position = lots;
    }
    // transition_with's input validation (MarketInput::snapshot, validate_book): what the
    // adapter does not already guarantee by construction.
    for (uint32_t i = 0; i < w.n_mkt; ++i) {
        const uint8_t f = w.ord[i].flags;
        if ((i > 0 && w.mkt[i - 1].position == w.mkt[i].position) || (f & ~7) ||
            (f & (POST_ONLY | IOC)) == (POST_ONLY | IOC))
            return refused(T_INVALID_INPUT);
    }
    bool missing = false;
    for (unsigned i = 0; i < 8; ++i) {
        const TradeEntry &t = bank.tape[i];
        if (trade_is_default(t))
            missing = true;
        else if (missing || t.price <= 0 || t.size <= 0 || t.side > 1 || !bytes_zero(t._pad, 7))
            return refused(T_INVALID_INPUT);
    }
    build_snapshot<K>(w, bank);

    // Breakers (tick.rs): a tripped worm stops and its orders leave; the rest raise peaks.
    w.n_tripped = 0;
    uint32_t n_rank = 0;
    for (uint32_t wi = 0; wi < w.n_worms; ++wi) {
        w.adm_of[wi] = NONE;
        WormHeader &h = w.worms[wi].header;
        if (h.active != 1)
            continue;
        const int64_t equity = w.accts[wi].view.equity;
        const i128 peak = h.peak_equity;
        if (peak > 0 && equity < h.peak_equity &&
            (peak - i128(equity)) * 10000 > peak * i128(h.max_drawdown_bps)) {
            h.active = 0;
            w.accts[wi].tripped = 1;
            w.tripped_ids[w.n_tripped++] = h.worm_id;
        } else {
            if (equity > h.peak_equity)
                h.peak_equity = equity;
            w.tmp[n_rank++] = wi;
        }
    }
    // Rank by stake per tier weight, exactly (u128 cross products), then worm id.
    for (uint32_t i = 1; i < n_rank; ++i) {
        const uint32_t x = w.tmp[i];
        uint32_t j = i;
        while (j > 0) {
            const WormHeader &a = w.worms[x].header, &b = w.worms[w.tmp[j - 1]].header;
            const u128 left = u128(a.staked_amba) * tier_weight(b.tier);
            const u128 right = u128(b.staked_amba) * tier_weight(a.tier);
            if (!(left > right || (left == right && a.worm_id < b.worm_id)))
                break;
            w.tmp[j] = w.tmp[j - 1];
            --j;
        }
        w.tmp[j] = x;
    }
    // Admission by full tier budget.
    uint64_t remaining = in.units;
    for (uint32_t k = 0; k < n_rank; ++k) {
        const uint32_t wi = w.tmp[k];
        const uint64_t cost = tier_budget(w.worms[wi].header.tier);
        if (remaining < cost)
            continue;
        remaining -= cost;
        w.adm_of[wi] = w.admitted;
        w.adm_wi[w.admitted] = wi;
        w.admitted_ids[w.admitted++] = w.worms[wi].header.worm_id;
    }
    // Invocations: each admitted worm sees the frozen snapshot and its own funded view.
    for (uint32_t k = 0; k < w.admitted; ++k) {
        const uint32_t wi = w.adm_wi[k];
        const WormRec &r = w.worms[wi];
        bytes_copy(w.ctx[k], w.snapshot, SNAPSHOT_BYTES);
        view_bytes(w.accts[wi].view, w.ctx[k] + SNAPSHOT_BYTES);
        Invocation &v = w.inv[k];
        v.worm_id = r.header.worm_id;
        v.tier = Tier(r.header.tier);
        v.code = blobs.bytes + r.code_off;
        v.weights = blobs.bytes + r.weights_off;
        v.state = w.state + r.state_off;
        v.private_state = w.priv + r.state_off;
        v.weights_len = r.header.weights_len;
        v.state_len = r.header.state_len;
    }
    w.ready = 1;
    return applied();
}

// Phase 2: invocation i < work.admitted, by one warp (Workers{lane, 32}) or one thread
// (Workers{0, 1}). Invocations are independent. This overload uses Work's scratch, the
// other lets a kernel pass shared memory (scratch of the tier's size, a 256-byte LUT
// cache or nullptr, and the warp's VmState).
COREB_FN void tick_invoke(Work &w, uint32_t i, Workers workers, uint8_t *scratch, int8_t *lut_cache,
                         VmState *state) {
    execute_worm(w.inv[i], w.ctx[i], scratch, w.res[i], workers, lut_cache, state);
}
COREB_FN void tick_invoke(Work &w, uint32_t i, Workers workers) {
    tick_invoke(w, i, workers, w.scratch[i], nullptr, &w.vm[i]);
}

// ---- intent staging (tick/auction.rs stage + market.rs CoreB::admit) ----
WORM_FN uint32_t find_order(const Work &w, uint32_t acct, uint64_t id) {
    for (uint32_t j = 0; j < w.n_ord; ++j)
        if (w.ord[j].live && w.ord[j].acct == acct && w.ord[j].id == id)
            return j;
    return NONE;
}
// The working book as staging sees and changes it (a policy of stage_intent and admit).
// StageAll is the reference's one book: every slot is scanned, the capacity is the live
// count, a MODIFY replaces in place, a PLACE appends (compacting a full book). StageOwn
// (tick_lanes.cuh) stages one worm alone; tick_lanes.cuh says why it is the same.
struct StageAll {
    Work &w;
    WORM_FN uint32_t find(uint32_t acct, uint64_t id) const { return find_order(w, acct, id); }
    // f(j) for each live slot of account `acct`.
    template <class F> WORM_FN void own(uint32_t acct, F f) const {
        for (uint32_t j = 0; j < w.n_ord; ++j)
            if (w.ord[j].live && w.ord[j].acct == acct)
                f(j);
    }
    // The price level's lots (every account's live orders on this side at this price, the
    // MODIFY target excluded, the candidate's size included) stay representable.
    WORM_FN bool level_ok(uint8_t side, int64_t price, int64_t size, uint32_t replace) const {
        int64_t level = size;
        for (uint32_t j = 0; j < w.n_ord; ++j) {
            const TOrder &o = w.ord[j];
            if (!o.live || j == replace || o.side != side || o.price != price)
                continue;
            if (level > INT64_MAX - o.size)
                return false; // price level lots overflow
            level += o.size;
        }
        return true;
    }
    // Book capacity: every staged order (the MODIFY target replaced in place).
    WORM_FN bool capacity(uint32_t replaced) const {
        const uint64_t staged = uint64_t(w.n_live) + (replaced == NONE ? 1 : 0);
        return staged <= w.order_capacity;
    }
    WORM_FN int64_t *prices() const { return w.lvl_prices; }
    WORM_FN void cancel(uint32_t j) {
        w.ord[j].live = 0;
        --w.n_live;
    }
    WORM_FN void modify(uint32_t j, const TOrder &f) { w.ord[j] = f; }
    WORM_FN bool place(const TOrder &f) {
        if (w.n_ord == BOOK) { // drop the removed slots (order within the book is immaterial)
            uint32_t k = 0;
            for (uint32_t j = 0; j < w.n_ord; ++j)
                if (w.ord[j].live)
                    w.ord[k++] = w.ord[j];
            w.n_ord = k;
        }
        if (w.n_ord == BOOK) { // order_capacity above the provisioned book: refuse the tick
            w.overflow = 1;
            return false;
        }
        w.ord[w.n_ord++] = f;
        ++w.n_live;
        return true;
    }
};
template <class K, class S> COREB_FN bool admit(Work &w, S &st, uint32_t replaced, const TOrder &c) {
    if (!K::on_grid(w, c.price))
        return false;
    const int64_t tick = K::tick_at(w, c.price);
    if (tick < TICK_MIN || tick > TICK_MAX || c.size > int64_t(UINT32_MAX))
        return false;
    // (Before the capacity check, as the reference's: StageOwn's records what it took.)
    if (K::house_refuses(w, c))
        return false;
    if (!st.capacity(replaced))
        return false;
    Agg g{0, 0, 0, 0};
    uint32_t own = 1;
    // Distinct prices on the candidate's side among the worm's staged orders and the
    // candidate (stored while they can matter: past WORM_ORDERS orders it is refused anyway).
    uint32_t n_prices = 1;
    int64_t *const prices = st.prices();
    prices[0] = c.price;
    st.own(c.acct, [&](uint32_t j) {
        const TOrder &o = w.ord[j];
        if (j == replaced)
            return;
        ++own;
        if (o.side == c.side && n_prices <= WORM_ORDERS) {
            uint32_t q = 0;
            while (q < n_prices && prices[q] != o.price)
                ++q;
            if (q == n_prices)
                prices[n_prices++] = o.price;
        }
        agg_add(g, o.side, o.size, K::tick_at(w, o.price));
    });
    if (own > WORM_ORDERS || n_prices > w.levels[c.acct])
        return false;
    agg_add(g, c.side, c.size, tick);
    const Funded row = w.accts[c.acct].row;
    return agg_fits_i64(g) && K::funds(w, row, g);
}
template <class K> COREB_FN bool admit(Work &w, uint32_t replaced, const TOrder &c) {
    StageAll st{w};
    return admit<K>(w, st, replaced, c);
}
// One intent of worm `wi` (index `idx`): whether it passed validation.
template <class K, class S>
COREB_FN bool stage_intent(Work &w, S &st, uint32_t wi, uint32_t idx, const OrderIntent &intent) {
    const uint8_t *b = reinterpret_cast<const uint8_t *>(&intent);
    const uint8_t action = b[0], side = b[1], flags = b[2];
    const uint32_t client = rd32(b + 4);
    const uint64_t target = rd64(b + 8);
    const int64_t price = rdi64(b + 16), size = rdi64(b + 24);
    if (action > 3 || side > 1)
        return false;
    if (b[3] != 0 || rd64(b + 32) != 0 || !bytes_zero(b + 40, 8) || (flags & ~7) ||
        (flags & 3) == 3)
        return false;
    const WormHeader &h = w.worms[wi].header;
    uint64_t id;
    uint32_t replace = NONE;
    switch (action) {
    case 0: // NONE: canonical only
        return bytes_zero(b, 48);
    case 2: { // CANCEL
        if (side == 0 && flags == 0 && client == 0 && price == 0 && size == 0) {
            const uint32_t j = st.find(wi, target);
            if (j != NONE) {
                st.cancel(j);
                return true;
            }
        }
        return false;
    }
    case 1: // PLACE
        id = client;
        if (target != 0 || st.find(wi, id) != NONE)
            return false;
        break;
    default: { // MODIFY
        const uint32_t j = st.find(wi, target);
        if (j == NONE || w.ord[j].side != side || w.ord[j].client_id != client)
            return false;
        id = target;
        replace = j;
    }
    }
    if (price <= 0 || size <= 0)
        return false;
    if (!st.level_ok(side, price, size, replace))
        return false;
    i128 quantity = size;
    st.own(wi, [&](uint32_t j) {
        if (j != replace && w.ord[j].side == side)
            quantity += w.ord[j].size;
    });
    const WormAccountView &view = w.accts[wi].view;
    const i128 l = view.position_lots;
    const i128 projected = side == BID ? l + quantity : l - quantity;
    const uint64_t p = uint64_t(price > w.mark_atoms ? price : w.mark_atoms);
    if (uabs128(projected) > u128(h.max_position_notional / p))
        return false;
    if ((flags & REDUCE_ONLY) &&
        !(side == BID ? (l < 0 && projected <= 0) : (l > 0 && projected >= 0)))
        return false;
    if (uabs128(projected) > uabs128(l) || (l < 0 && projected > 0) || (l > 0 && projected < 0)) {
        // The notional check above bounds this first product by u64::MAX.
        const u128 notional = uabs128(projected) * u128(p);
        if (view.collateral <= 0 ||
            notional * u128(w.in.margin_bps) > u128(uint64_t(view.collateral)) * 10000)
            return false;
    }
    TOrder f;
    f.acct = wi;
    f.client_id = client;
    f.id = id;
    f.price = price;
    f.size = size;
    f.side = side;
    f.flags = flags;
    f.fresh = 1;
    f.live = 1;
    f.idx = idx;
    f.origin = NONE;
    f.opening = 0;
    f.wid = h.worm_id;
    tie_key(w.in.block_hash, h.worm_id, idx, f.key);
    if (!admit<K>(w, st, replace, f))
        return false;
    if (replace != NONE) {
        st.modify(replace, f);
        return true;
    }
    return st.place(f);
}
template <class K> COREB_FN bool stage_intent(Work &w, uint32_t wi, uint32_t idx, const OrderIntent &intent) {
    StageAll st{w};
    return stage_intent<K>(w, st, wi, idx, intent);
}
// Intent staging over the opening book less tripped worms' orders, in ascending worm id
// then intent order (the reference's executions map), on one thread. w.overflow: the
// working book ran out (the tick is refused).
template <class K> COREB_FN void stage_all(Work &w) {
    w.n_ord = w.n_mkt;
    w.n_live = 0;
    w.overflow = 0;
    for (uint32_t i = 0; i < w.n_mkt; ++i) {
        w.ord[i].live = !w.accts[w.ord[i].acct].tripped;
        w.n_live += w.ord[i].live;
    }
    w.n_out = 0;
    for (uint32_t wi = 0; wi < w.n_worms; ++wi) {
        const uint32_t k = w.adm_of[wi];
        if (k == NONE)
            continue;
        const Result &r = w.res[k];
        const uint32_t n = r.status == Status::OK ? r.intent_count : 0;
        for (uint32_t idx = 0; idx < n; ++idx) {
            const bool accepted = stage_intent<K>(w, wi, idx, r.intents[idx]);
            IntentOutcome &o = w.outcomes[w.n_out++];
            o.worm_id = w.worms[wi].header.worm_id;
            o.idx = idx;
            o.disposition = accepted ? D_ACCEPTED : D_REJECTED;
        }
    }
}

// ---- the uniform-price batch auction (tick/auction.rs clear) ----
WORM_FN int64_t offer(uint8_t side, int64_t size, uint8_t flags, int64_t pos) {
    const i128 p = pos;
    const i128 headroom = side == BID ? i128(INT64_MAX) - p : p - i128(INT64_MIN);
    const i128 reducible = side == BID ? -p : p;
    i128 s = min128(size, headroom);
    if (flags & REDUCE_ONLY)
        s = min128(s, max128(reducible, 0));
    return int64_t(s);
}
// One trial at price p over the sorted queues, on overlays (Work::consumed per order,
// Work::delta per account) instead of a copy of the book; returns its volume. With
// `record` the trial's fills, sizes and positions are applied. Trials at different
// candidate prices are independent: with per-candidate overlays they can run in
// parallel (one per thread) and the winner be re-run with `record`; this is the
// sequential version.
COREB_FN u128 trial(Work &w, int64_t p, bool record) {
    for (uint32_t k = 0; k < w.nb; ++k)
        w.consumed[w.bids[k]] = 0;
    for (uint32_t k = 0; k < w.na; ++k)
        w.consumed[w.asks[k]] = 0;
    for (uint32_t k = 0; k < w.n_accts; ++k)
        w.delta[k] = 0;
    if (record)
        w.n_fills = 0;
    u128 volume = 0;
    uint32_t b = 0, a = 0;
    while (b < w.nb && a < w.na) {
        const uint32_t bi = w.bids[b], ai = w.asks[a];
        const TOrder &bid = w.ord[bi], &ask = w.ord[ai];
        if (bid.price < p || ask.price > p)
            break;
        const uint32_t buyer = bid.acct, seller = ask.acct;
        const int64_t bid_size = offer(BID, bid.size - w.consumed[bi], bid.flags,
                                       w.accts[buyer].position + w.delta[buyer]);
        const int64_t ask_size = offer(ASK, ask.size - w.consumed[ai], ask.flags,
                                       w.accts[seller].position + w.delta[seller]);
        const bool bid_younger = prio_less(ask, bid);
        uint32_t cancel = NONE;
        if (bid_size == 0)
            cancel = bi;
        else if (ask_size == 0)
            cancel = ai;
        else if (buyer == seller)
            cancel = bid_younger ? bi : ai;
        if (cancel != NONE) {
            w.consumed[cancel] = w.ord[cancel].size;
        } else {
            const int64_t size = bid_size < ask_size ? bid_size : ask_size;
            if (record) {
                FillRec &f = w.fills[w.n_fills++];
                f.buyer = buyer;
#if TC_RANGES
                f.order[0] = bi; f.order[1] = ai;
#endif
                f.seller = seller;
                f.size = size;
                f.side = bid_younger ? BID : ASK;
            }
            volume += u128(size);
            w.delta[buyer] += size;
            w.delta[seller] -= size;
            w.consumed[bi] += size;
            w.consumed[ai] += size;
        }
        b += w.ord[bi].size - w.consumed[bi] == 0;
        a += w.ord[ai].size - w.consumed[ai] == 0;
    }
    if (record) {
        for (uint32_t k = 0; k < w.nb; ++k)
            w.ord[w.bids[k]].size -= w.consumed[w.bids[k]];
        for (uint32_t k = 0; k < w.na; ++k)
            w.ord[w.asks[k]].size -= w.consumed[w.asks[k]];
        for (uint32_t k = 0; k < w.n_accts; ++k)
            w.accts[k].position += w.delta[k];
    }
    return volume;
}
// Clears the staged book; the cleared book is Work::fin (priority order).
COREB_FN void clear(Work &w) {
    w.nb = w.na = w.n_def = 0;
    for (uint32_t j = 0; j < w.n_ord; ++j) {
        const TOrder &o = w.ord[j];
        if (!o.live)
            continue;
        if (o.fresh && (o.flags & POST_ONLY))
            w.def[w.n_def++] = j;
        else if (o.side == BID)
            w.bids[w.nb++] = j;
        else
            w.asks[w.na++] = j;
    }
    merge_sort(w.bids, w.tmp, w.nb, [&w](uint32_t i, uint32_t j) {
        const TOrder &a = w.ord[i], &b = w.ord[j];
        return a.price > b.price || (a.price == b.price && prio_less(a, b));
    });
    merge_sort(w.asks, w.tmp, w.na, [&w](uint32_t i, uint32_t j) {
        const TOrder &a = w.ord[i], &b = w.ord[j];
        return a.price < b.price || (a.price == b.price && prio_less(a, b));
    });
    // The winning trial: largest volume, then nearest the mark, then the lower price.
    w.clearing = 0;
    w.n_fills = 0;
    if (w.nb && w.na && w.ord[w.asks[0]].price <= w.ord[w.bids[0]].price) {
        const int64_t lo = w.ord[w.asks[0]].price, hi = w.ord[w.bids[0]].price;
        w.n_cand = 0;
        for (uint32_t k = 0; k < w.nb + w.na; ++k) {
            const int64_t q = w.ord[k < w.nb ? w.bids[k] : w.asks[k - w.nb]].price;
            if (q >= lo && q <= hi)
                w.cand[w.n_cand++] = q;
        }
        if (w.mark_atoms >= lo && w.mark_atoms <= hi)
            w.cand[w.n_cand++] = w.mark_atoms;
        merge_sort(w.cand, w.cand_tmp, w.n_cand, [](int64_t a, int64_t b) { return a < b; });
        bool have = false;
        u128 best_volume = 0;
        uint64_t best_dist = 0;
        int64_t best = 0;
        for (uint32_t k = 0; k < w.n_cand; ++k) {
            const int64_t q = w.cand[k];
            if (k > 0 && w.cand[k - 1] == q)
                continue;
            const u128 v = trial(w, q, false);
            if (v == 0)
                continue;
            const uint64_t dist = q > w.mark_atoms ? uint64_t(q) - uint64_t(w.mark_atoms)
                                                   : uint64_t(w.mark_atoms) - uint64_t(q);
            if (!have || v > best_volume ||
                (v == best_volume && (dist < best_dist || (dist == best_dist && q < best)))) {
                have = true;
                best_volume = v;
                best_dist = dist;
                best = q;
            }
        }
        if (have) {
            w.clearing = best;
            trial(w, best, true);
        }
    }
    // Retain resting remainders (no IOC), then the deferred post-only orders.
    w.n_final = 0;
    for (uint32_t k = 0; k < w.nb + w.na; ++k) {
        const uint32_t j = k < w.nb ? w.bids[k] : w.asks[k - w.nb];
        if (w.ord[j].size > 0 && !(w.ord[j].flags & IOC))
            w.fin[w.n_final++] = j;
        else
            w.ord[j].live = 0;
    }
    merge_sort(w.def, w.tmp, w.n_def,
               [&w](uint32_t i, uint32_t j) { return prio_less(w.ord[i], w.ord[j]); });
    for (uint32_t k = 0; k < w.n_def; ++k) {
        TOrder &d = w.ord[w.def[k]];
        bool crosses = false;
        for (uint32_t q = 0; q < w.n_final && !crosses; ++q) {
            const TOrder &o = w.ord[w.fin[q]];
            crosses = o.side != d.side && (d.side == BID ? o.price <= d.price : o.price >= d.price);
        }
        uint32_t lo = 0, hi = w.n_out;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            const IntentOutcome &x = w.outcomes[mid];
            if (x.worm_id < d.wid || (x.worm_id == d.wid && x.idx < d.idx))
                lo = mid + 1;
            else
                hi = mid;
        }
        if (crosses) {
            w.outcomes[lo].disposition = D_DEFERRED_DROPPED;
            d.live = 0;
        } else {
            w.outcomes[lo].disposition = D_DEFERRED_INSERTED;
            w.fin[w.n_final++] = w.def[k];
        }
    }
    merge_sort(w.fin, w.tmp, w.n_final,
               [&w](uint32_t i, uint32_t j) { return prio_less(w.ord[i], w.ord[j]); });
}

// The tape after the batch's fills: each fill, at the clearing price, pushes the tape down one
// entry, so entry i is the (i+1)-th newest fill, then the old tape from its start.
WORM_FN void settle_tape(const Bank &bank, Work &w) {
    for (uint32_t i = 0; i < 8; ++i) {
        if (i < w.n_fills) {
            const FillRec &f = w.fills[w.n_fills - 1 - i];
            w.tape[i] = trade_zero();
            w.tape[i].price = w.clearing;
            w.tape[i].size = f.size;
            w.tape[i].side = f.side;
        } else {
            w.tape[i] = bank.tape[i - w.n_fills];
        }
    }
}

// Step 5: Core B publishes an uncrossed book: the youngest fresh order at either best level
// is dropped until it is (an opening book never crosses). w.dropped[q] (per fin index) starts
// zero. false: the tick is refused (InvalidInput).
COREB_FN bool uncross(Work &w, TickRecord &rec) {
    rec.n_dropped = 0;
    while (true) {
        bool hb = false, ha = false;
        int64_t bb = 0, ba = 0;
        for (uint32_t q = 0; q < w.n_final; ++q) {
            const TOrder &o = w.ord[w.fin[q]];
            if (w.dropped[q])
                continue;
            if (o.side == BID) {
                if (!hb || o.price > bb)
                    bb = o.price;
                hb = true;
            } else {
                if (!ha || o.price < ba)
                    ba = o.price;
                ha = true;
            }
        }
        if (!hb || !ha || bb < ba)
            break;
        uint32_t at = NONE;
        for (uint32_t q = 0; q < w.n_final; ++q) {
            const TOrder &o = w.ord[w.fin[q]];
            if (!w.dropped[q] && o.fresh && o.price == (o.side == BID ? bb : ba))
                at = q; // the last in priority order is the youngest
        }
        // The reference expects a fresh order here (and panics otherwise).
        if (at == NONE || rec.n_dropped >= PENDING)
            return false;
        w.dropped[at] = 1;
        const TOrder &o = w.ord[w.fin[at]];
        rec.dropped[rec.n_dropped++] = RecDropped{o.wid, uint32_t(o.id)};
    }
    return true;
}

// A worm's placements into its ownership index (after its kept opening orders, in placement
// order; one of a client id already there replaces it) and its reserve sums. false: the index
// is full (unreachable: admission bounds a worm's orders).
WORM_FN bool own_placed(WormRec &r, const Placement *placements, uint32_t n, Agg &g) {
    for (uint32_t k = 0; k < n; ++k) {
        const Placement &p = placements[k];
        if (p.worm_id != r.header.worm_id)
            continue;
        uint32_t j = 0;
        while (j < r.n_orders && r.orders[j].client < p.client_id)
            ++j;
        if (j == r.n_orders || r.orders[j].client != p.client_id) {
            if (r.n_orders >= WORM_ORDERS)
                return false;
            for (uint32_t x = r.n_orders; x > j; --x)
                r.orders[x] = r.orders[x - 1];
            ++r.n_orders;
        }
        r.orders[j] = Owned{p.client_id, p.side, p.flags, p.tick, p.position, p.size};
        agg_add(g, p.side, p.size, p.tick);
    }
    return true;
}

// The record's words every settled tick fills the same way (tick_settle, tick_settle_lanes):
// position, admitted, tripped, outcomes, clearing tick, active after.
template <class K> WORM_FN void settle_record(const Work &w, TickRecord &rec) {
    rec.position = w.position;
    rec.n_admitted = w.admitted;
    for (uint32_t k = 0; k < w.admitted; ++k)
        rec.admitted[k] = w.admitted_ids[k];
    // Tripped: active before the tick, inactive after (breakers and the fault limit).
    rec.n_tripped = 0;
    uint32_t active_after = 0;
    for (uint32_t wi = 0; wi < w.n_worms; ++wi) {
        if (w.was_active[wi] && w.worms[wi].header.active != 1)
            rec.tripped[rec.n_tripped++] = w.worms[wi].header.worm_id;
        active_after += w.worms[wi].header.active == 1;
    }
    rec.n_outcomes = w.n_out;
    for (uint32_t k = 0; k < w.n_out; ++k)
        rec.outcomes[k] = w.outcomes[k];
    rec.clearing_tick = K::clearing_tick(w, w.clearing);
    rec.active_after = active_after;
}

// Phase 3a (one thread): staging, auction, ledger, into Work and the record; neither the
// bank nor the market changes (tick_commit writes them). Refused: nothing to commit (the
// record is then unspecified). tick_settle_lanes (tick_lanes.cuh) is the same on a group.
template <class M>
COREB_FN Outcome tick_settle(const Bank &bank, const M &m, Work &w, TickRecord &rec) {
    (void)m;
    using K = decltype(m.kind()); // (the kind's terms: stashed in Work by the prepare)
    w.settled = 0;
    if (!w.ready)
        return refused(T_INVALID_INPUT);
    w.ready = 0;
    if (w.release_only) {
        rec.position = w.position;
        rec.n_admitted = rec.n_tripped = rec.n_outcomes = rec.n_fills = rec.n_placements =
            rec.n_dropped = 0;
        rec.clearing_tick = 0;
        subroot_of(w.worms, 0, w.state, w.nodes, rec.subroot); // the empty registry's
        rec.active_after = 0;
        w.settled = 1;
        return applied();
    }
    // Consecutive faults (tick.rs): an OK invocation resets them, a fault adds one; at the
    // market's limit the worm stops like a tripped breaker (its orders leave before staging).
    for (uint32_t k = 0; k < w.admitted; ++k) {
        WormRec &r = w.worms[w.adm_wi[k]];
        r.faults = w.res[k].status == Status::OK ? 0 : r.faults == UINT32_MAX ? r.faults : r.faults + 1;
        if (w.params.fault_limit > 0 && r.faults >= w.params.fault_limit) {
            r.header.active = 0;
            w.accts[w.adm_wi[k]].tripped = 1;
        }
    }
    stage_all<K>(w);
    if (w.overflow)
        return refused(T_OVERFLOW); // node provisioning (working book)
    clear(w);
    for (uint32_t i = 0; i < w.n_mkt; ++i)
        w.keep[i] = -1;
    for (uint32_t j = 0; j < w.n_ord; ++j)
        if (w.ord[j].live && !w.ord[j].fresh)
            w.keep[w.ord[j].origin] = w.ord[j].size;
    settle_tape(bank, w);
    // 4. The registry after the transition: headers (breakers, peaks) and states.
    subroot_of(w.worms, w.n_worms, w.state, w.nodes, rec.subroot);

    // 5. Core B publishes an uncrossed book (uncross).
    for (uint32_t q = 0; q < w.n_final; ++q)
        w.dropped[q] = 0;
    if (!uncross(w, rec))
        return refused(T_INVALID_INPUT);
    // Fills at the one clearing price; an unrepresentable row refuses the tick.
    for (uint32_t f = 0; f < w.n_fills; ++f) {
        const FillRec &x = w.fills[f];
        const i128 cash = i128(x.size) * i128(w.clearing);
        for (unsigned leg = 0; leg < 2; ++leg) {
            Acct &a = w.accts[leg ? x.seller : x.buyer];
            const int64_t dl = leg ? -x.size : x.size;
            if (!K::fill(w, a.row, dl, leg ? cash : -cash))
                return refused(T_OVERFLOW);
            a.touched = 1;
            if (a.worm)
                basis_fill(w.worms[a.wi], dl, w.clearing);
        }
        rec.fills[f] = RecFill{w.accts[x.buyer].slot, w.accts[x.seller].slot, uint32_t(x.size)};
    }
    rec.n_fills = w.n_fills;
    // 6. The same event rests every surviving fresh order, in priority order: the j-th (from 1) at position P + j,
    //    a real Core B row at its level's tail (market.rs apply_tick; tick_commit appends them, the sink gives each
    //    position its leaf).
    rec.n_placements = 0;
    for (uint32_t q = 0; q < w.n_final; ++q) {
        const TOrder &o = w.ord[w.fin[q]];
        if (!o.fresh || w.dropped[q])
            continue;
        const uint32_t k = rec.n_placements++;
        rec.placements[k] = Placement{o.wid, o.client_id, o.side, o.flags, uint16_t(K::tick_at(w, o.price)),
                                      uint32_t(o.size), w.position + 1 + k};
    }
    // Opening orders keep their place (remaining may shrink); the rest left. Ownership
    // index: exactly each worm's orders now in the book, the placed ones after the kept (a
    // placement replaces an entry of its client id, as a MODIFY's new order does). Every
    // worm's reserve must stay funded (the published state's invariant).
    for (uint32_t wi = 0; wi < w.n_worms; ++wi) {
        WormRec &r = w.worms[wi];
        r.n_orders = 0;
        Agg g{0, 0, 0, 0};
        for (uint32_t i = 0; i < w.n_mkt; ++i) {
            const CbOrder &c = w.mkt[i];
            if (w.keep[i] < 0 || c.account != r.sub_account)
                continue;
            if (r.n_orders >= WORM_ORDERS)
                return refused(T_OVERFLOW); // unreachable: the index held them before
            // Client id and flags as step 3 found them in the ownership index.
            const uint32_t client = w.mkt_client[i];
            uint32_t j = r.n_orders++;
            for (; j > 0 && r.orders[j - 1].client > client; --j)
                r.orders[j] = r.orders[j - 1];
            r.orders[j] = Owned{client, c.side, w.mkt_flags[i], c.tick, c.position,
                                uint32_t(w.keep[i])};
            agg_add(g, c.side, w.keep[i], c.tick);
        }
        if (!own_placed(r, rec.placements, rec.n_placements, g))
            return refused(T_OVERFLOW); // unreachable: admission bounds a worm's orders
        // (The reference checks rows present in the market; an absent row is zero and
        // such a sub-account can never have admitted an order, so the outcome agrees.)
        if (!K::funds(w, w.accts[wi].row, g))
            return refused(T_OVERFLOW);
    }
    // What the commit writes to the market, ascending: the opening orders that left or
    // shrank, and the accounts whose rows the fills changed.
    w.n_chg = 0;
    for (uint32_t i = 0; i < w.n_mkt; ++i)
        if (w.keep[i] < 0 || uint64_t(w.keep[i]) != w.mkt[i].remaining)
            w.chg[w.n_chg++] = i;
    w.n_tch = 0;
    for (uint32_t k = 0; k < w.n_accts; ++k)
        if (w.accts[k].touched)
            w.tch[w.n_tch++] = k;
    settle_record<K>(w, rec);
    w.settled = 1;
    return applied();
}

// One worm's record as the tick leaves it: every field but the unused ownership slots.
WORM_FN void commit_worm(WormRec &dst, const WormRec &src) {
    dst.header = src.header;
    dst.owner = src.owner;
    dst.sub_account = src.sub_account;
    dst.code_off = src.code_off;
    dst.weights_off = src.weights_off;
    dst.state_off = src.state_off;
    dst.n_orders = src.n_orders;
    dst.basis_lots = src.basis_lots;
    dst.basis_cost = src.basis_cost;
    dst.faults = src.faults;
    const uint32_t n = src.n_orders < WORM_ORDERS ? src.n_orders : WORM_ORDERS;
    for (uint32_t j = 0; j < n; ++j)
        dst.orders[j] = src.orders[j];
}

// Phase 3b (one thread): a settled tick into the bank, then the market: the opening orders
// that left or shrank, the placements appended at P + 1 .. P + n, executed P + n, the fills'
// rows. Only after tick_settle (or tick_settle_lanes) applied, on the same bank and market.
// Provision P_ORDER_POOL: the market refused a placement's append (unreachable while admission's
// order_capacity is the market's; the market may hold part of the tick then: a sink stops).
template <class M>
COREB_FN Outcome tick_commit(Bank &bank, M &m, Work &w, const TickRecord &rec) {
    w.settled = 0;
    if (w.release_only) {
        release(bank, w.epoch);
        bank.last_tick = w.in.tick_id;
        bank.last_time_ms = w.in.time_ms;
        bank.epoch = w.epoch;
        m.set_executed(w.position);
        bytes_copy(bank.kept_subroot, rec.subroot, 32); // no worm active: the empty registry's
        bank.kept_ok = 1;
        return applied();
    }
    // The bank: every worm's record; the states only the admitted invocations can have
    // written (the rest are the bank's own bytes, copied by tick_prepare).
    for (uint32_t wi = 0; wi < w.n_worms; ++wi)
        commit_worm(bank.worms[wi], w.worms[wi]);
    for (uint32_t k = 0; k < w.admitted; ++k) {
        const WormRec &r = w.worms[w.adm_wi[k]];
        bytes_copy(bank.state + r.state_off, w.state + r.state_off, r.header.state_len);
    }
    for (unsigned i = 0; i < 8; ++i)
        bank.tape[i] = w.tape[i];
    release(bank, w.epoch);
    bank.last_tick = w.in.tick_id;
    bank.last_time_ms = w.in.time_ms;
    bank.epoch = w.epoch;
    // The subroot over the headers and states just committed (rec.subroot, step 4).
    bytes_copy(bank.kept_subroot, rec.subroot, 32);
    bank.kept_ok = 1;
    for (uint32_t c = 0; c < w.n_chg; ++c) {
        const uint32_t i = w.chg[c];
        if (w.keep[i] < 0)
            m.remove(w.mkt[i]);
        else
            m.set_remaining(w.mkt[i], uint32_t(w.keep[i]));
    }
    // The placements, after the orders that left: admission kept the staged book within the market's capacity
    // (order_capacity), so every append fits.
    for (uint32_t k = 0; k < rec.n_placements; ++k) {
        const Placement &p = rec.placements[k];
        const uint32_t wi = worm_index(w, p.worm_id);
        if (wi == NONE || !m.append(CbOrder{p.position, w.worms[wi].sub_account, p.side, p.tick, p.size}))
            return provision(P_ORDER_POOL);
    }
    m.set_executed(w.position + rec.n_placements);
    for (uint32_t c = 0; c < w.n_tch; ++c)
        m.set_row(w.accts[w.tch[c]].slot, w.accts[w.tch[c]].row);
    return applied();
}

// Phase 3 (one thread): staging, auction, ledger, commit. Nothing changes on refusal
// (the record is then unspecified).
template <class M>
COREB_FN Outcome tick_finish(Bank &bank, Blobs &blobs, M &m, Work &w, TickRecord &rec) {
    (void)blobs;
    const Outcome o = tick_settle(bank, m, w, rec);
    if (!ok(o))
        return o;
    return tick_commit(bank, m, w, rec);
}

} // namespace tc_worm::coreb
