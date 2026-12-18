#pragma once
// The funded tick's prepare and settle on a group of lanes (lanes.cuh: rank, size, sync). In the
// sink they run on the first block of the execution walk's grid, whose barrier is cheap, while the
// whole grid runs the VM phase between them (worm_vm_auth.cuh worm_vm_grid_tick):
//   tick_prepare_lanes  = tick_prepare   (the book gathered by parts and sorted, the worms' fills,
//                         accounts, views, snapshot, breakers, ranking, admission, invocations)
//   tick_settle_lanes   = tick_settle    (faults, staging a worm a lane, the auction with its
//                         candidate prices tried in parallel, the ledger, the subroot, the record)
// then tick_commit on one thread, as after tick_settle. Same Work, record and outcome as the
// one-thread phases for every input, for any number of lanes (coreb_selftest.cu --lanes replays
// WVMCB001 through them, and --compare checks them against the one-thread phases on every tick's
// state with generated intents).
//
// How the bytes stay the same:
// - Sorts are stable merge sorts (lanes_sort) by the scalar comparators or by integer keys that
//   order exactly as they do; counts and offsets are prefix sums in index order (lanes_prefix);
//   the only atomics are integer sums (level sizes, order counts) and ors (flags). No float.
// - Refusals: each check sets a flag and the flags are read at the scalar phase's points, in its
//   order of checks, so the first refusal the scalar code would meet is the one returned.
// - Where the lanes would rely on what the protocol guarantees but the scalar code does not
//   assume (unique positions in the book, unique sub-accounts and worm ids, unique positions and
//   client ids in an ownership index, a working book with room for 8 orders per admitted worm,
//   capacity checks that pass), they check it, and rank 0 runs the scalar phase instead.
// - Staging (StageOwn): each admitted worm's intents only read and change that worm's own orders
//   (find, the quantity on a side, the ownership count, levels and reserve of admit all filter on
//   the worm's account). Two things in stage_intent look beyond them:
//   * the book capacity (n_live + 1 <= order_capacity): the lanes record what each worm needs
//     beyond the live count before it and check, in worm order, that every check passed; if one
//     would not have, the scalar staging runs instead;
//   * the price level's lots (every account's live orders at that price): it can refuse only a
//     size above INT64_MAX - BOOK * (2^32 - 1), since every live order is at most 2^32 - 1 lots
//     (opening rows are u32, fresh ones passed admit), and admit refuses every size above 2^32 - 1
//     anyway, with nothing changed in between: the outcome is the same without it.
//   A MODIFY in the lanes appends its replacement instead of overwriting the target's slot, and
//   fresh orders go to a region per worm: the working book's slot order never reaches an output
//   (every list built from it is sorted by a strict total order, or keyed by the market index).
// - The auction: a live order's priority (prio_less) is its market index for opening orders and,
//   after them, its rank among the fresh ones by (tie key, worm id, intent index); bids sort by
//   (price descending, priority), asks by (price, priority). Each candidate price's trial walks
//   compact copies of the crossing orders with its own position overlay (per crossing account),
//   exactly as trial() walks; the winner is the scalar's (volume, then distance to the mark, then
//   the lower price), and the winning trial is walked again to record. The deferred post-only
//   orders cross or not against the running best bid and ask, which is the scalar's scan.
#include "lanes.cuh"
#include "tick.cuh"

namespace tc_worm::coreb {

struct SortKey {
    uint64_t key;
    uint32_t j;
};
// A crossing order of the auction: what a trial reads, its compact account (x) and priority.
struct XOrd {
    int64_t price, size;
    uint32_t j, acct, x, prank;
    uint8_t flags;
};
#ifndef TC_WORM_VM_XDELTA
#define TC_WORM_VM_XDELTA 16384
#endif
constexpr uint32_t XDELTA = TC_WORM_VM_XDELTA; // trial position overlays (crossing accounts x trials at once)
constexpr uint32_t LEVEL_CHUNKS = 32;  // the snapshot's levels: each side's 1,024 ticks in chunks of 32
constexpr uint32_t MAX_TICKS = 1024;

static_assert(BOOK < (1u << 21), "the lanes pack three book counts in 64 bits");
static_assert(BOOK <= (1u << 31) - 1, "the level-lots argument (tick_lanes.cuh) needs BOOK * 2^32 < 2^63");

// The lanes' own scratch (beside Work: the scalar path never needs it). One per Work that the
// lanes use; large, so in global memory.
struct LaneWork {
    uint32_t decided, flags, units, n_live0, cfall;
    Outcome out;
    uint64_t part[LANE_PARTS + 1];
    // prepare
    uint32_t gcnt[LANE_PARTS + 1];
    uint32_t gbad[LANE_PARTS], gbb[LANE_PARTS], gba[LANE_PARTS];
    uint8_t active[WORMS];
    uint32_t sub_of[WORMS];
    uint32_t own_n[WORMS];             // each worm's opening orders: their market indices, ascending
    uint32_t own[WORMS][WORM_ORDERS];
    uint64_t pk[BOOK], pk_tmp[BOOK];   // plain orders by (account, market index)
    uint32_t lvc[2][LEVEL_CHUNKS];
    uint16_t top[2][16];
    uint32_t n_top[2];
    uint8_t trip[WORMS], rankable[WORMS];
    uint32_t rank_wi[WORMS], rank_cost[WORMS];
    uint64_t rank_id[WORMS];
    // settle: staging
    uint32_t n_int[WORMS], out_base[WORMS];
    int32_t need[WORMS], net[WORMS];
    uint8_t any[WORMS];
    int64_t prices[WORMS][WORM_ORDERS + 1];
    // settle: the auction
    uint32_t pl[BOOK];                  // live orders in priority order
    uint32_t prank[BOOK];               // per slot: its priority rank
    uint8_t infin[BOOK];                // per slot: rests after the auction
    SortKey fk[INTENTS], fk_tmp[INTENTS];
    SortKey sk[BOOK], sk2[BOOK], sk_tmp[BOOK];
    uint32_t cflag[MAX_TICKS];
    uint32_t nbx, nax, nx, first_bid, first_ask;
    XOrd xb[BOOK], xa[BOOK];
    int64_t xbc[BOOK], xac[BOOK];
    uint32_t xmark[ACCOUNTS], xid[ACCOUNTS], xacct[ACCOUNTS];
    int64_t xpos[ACCOUNTS];
    int64_t xdelta[XDELTA];
    u128 tvol[MAX_TICKS];
    int64_t dprice[BOOK];
    uint32_t dout[BOOK];
    uint8_t dside[BOOK], dcross[BOOK];
    // settle: the ledger
    uint8_t uhb[LANE_PARTS], uha[LANE_PARTS];
    int64_t ubb[LANE_PARTS], uba[LANE_PARTS];
    uint64_t legs[4 * BOOK], legs_tmp[4 * BOOK];
    uint8_t tflag[WORMS], aflag[WORMS];
    uint8_t nodes[WORMS][32];
};

// Flags (LaneWork::flags).
enum : uint32_t {
    LF_FALLBACK = 1u, // the scalar phase runs instead
    LF_OWN = 2u,      // a worm sub-account's order outside its ownership index (InvalidInput)
    LF_EQUITY = 4u,   // an unrepresentable equity (Overflow)
    LF_INVALID = 8u,  // the book's flags or the tape (InvalidInput)
    LF_FILL = 16u,    // a fill's row overflows (Overflow)
    LF_RESERVE = 32u, // an ownership index or reserve fails (Overflow)
};

// The tie key's first 8 bytes, big-endian: their order is bytes_cmp's on those bytes.
WORM_FN uint64_t key_head(const uint8_t *k) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i)
        v = v << 8 | k[i];
    return v;
}

// ---- the subroot on lanes (subroot_of) ----
// Leaves: the k-th active worm's at a[k] (k counted in table order); pairs a level at a time
// between a and b; one lane hashes the root.
template <class G>
COREB_FN void subroot_lanes(const G &g, const WormRec *worms, uint32_t n, const uint8_t *arena,
                            uint8_t (*a)[32], uint8_t (*b)[32], uint8_t out[32]) {
    const uint32_t R = g.rank(), P = g.size();
    uint32_t count = 0;
    for (uint32_t i = 0; i < n; ++i)
        count += worms[i].header.active == 1;
    for (uint32_t i = R; i < n; i += P) {
        if (worms[i].header.active != 1)
            continue;
        uint32_t k = 0;
        for (uint32_t j = 0; j < i; ++j)
            k += worms[j].header.active == 1;
        state_leaf(worms[i].header, arena + worms[i].state_off, a[k]);
    }
    g.sync();
    uint8_t (*src)[32] = a, (*dst)[32] = b;
    uint32_t k = count;
    while (k > 1) {
        const uint32_t next = (k + 1) / 2;
        for (uint32_t j = R; j < next; j += P) {
            HashSink s;
            hash_begin(s, "amoeba/tensor/worm-root/v2");
            put8(s, 1);
            s.add(src[2 * j], 32);
            s.add(src[2 * j + 1 < k ? 2 * j + 1 : 2 * j], 32);
            hash_end(s, dst[j]);
        }
        g.sync();
        uint8_t (*const t)[32] = src;
        src = dst;
        dst = t;
        k = next;
    }
    if (R == 0) {
        HashSink s;
        hash_begin(s, "amoeba/tensor/worm-root/v2");
        put8(s, 2);
        put64(s, count);
        if (count) {
            s.add(src[0], 32);
        } else {
            for (unsigned i = 0; i < 32; ++i)
                put8(s, 0);
        }
        hash_end(s, out);
    }
    g.sync();
}

// ---- prepare ----
// One worm's step 2 (its continuous fills since the last tick: the ownership index against the
// book, the basis) and its account; its opening orders' market indices (ascending) for staging.
// A duplicate position or client id among them sends the tick to the scalar phase.
template <class M>
WORM_FN void prepare_worm(Work &w, LaneWork &L, const M &m, uint32_t wi) {
    using K = decltype(m.kind());
    WormRec &r = w.worms[wi];
    uint32_t kept = 0, n_own = 0;
    for (uint32_t j = 0; j < r.n_orders; ++j) {
        Owned o = r.orders[j];
        const CbOrder *c = mkt_at(w, o.position);
        const uint32_t now = c && c->account == r.sub_account ? c->remaining : 0;
        const uint32_t filled = o.remaining > now ? o.remaining - now : 0;
        o.remaining = now;
        // (The scalar collects the fills and applies them after the loop, in this order; the
        // loop does not read the basis.)
        if (filled > 0)
            basis_fill(r, o.side == BID ? int64_t(filled) : -int64_t(filled), K::price(w, o.tick));
        if (now != 0) {
            r.orders[kept++] = o;
            // Ascending market index (insertion: at most WORM_ORDERS).
            const uint32_t at = uint32_t(c - w.mkt);
            uint32_t e = n_own++;
            for (; e > 0 && L.own[wi][e - 1] > at; --e)
                L.own[wi][e] = L.own[wi][e - 1];
            L.own[wi][e] = at;
        }
    }
    r.n_orders = kept;
    const Funded row = m.row(r.sub_account);
    const int64_t held = K::position_lots(w, row);
    if (r.basis_lots != held) {
        r.basis_lots = held;
        r.basis_cost = i128(held) * i128(w.mark_atoms);
    }
    L.own_n[wi] = n_own;
    bool dup = false;
    for (uint32_t e = 1; e < n_own; ++e)
        dup |= L.own[wi][e] == L.own[wi][e - 1];
    for (uint32_t x = 0; x < kept; ++x)
        for (uint32_t y = x + 1; y < kept; ++y)
            dup |= r.orders[x].client == r.orders[y].client;
    if (dup)
        lane_or32(&L.flags, LF_FALLBACK);
    Acct &a = w.accts[wi];
    a.worm = 1;
    a.tripped = a.touched = 0;
    a.slot = r.sub_account;
    a.wi = wi;
    a.count = 0;
    a.row = row;
}

// Phase 1 on lanes (tick_prepare). M also offers units() and each_unit(u, f): the book in
// independent parts (API.md).
template <class M, class G>
COREB_FN Outcome tick_prepare_lanes(const Bank &bank, const Blobs &blobs, const M &m,
                                    const TickInput &in, Work &w, LaneWork &L, const G &g) {
    using K = decltype(m.kind());
    const uint32_t R = g.rank(), P = g.size();
    if (R == 0) {
        L.decided = 0;
        L.flags = 0;
#if TC_RELIST
        w.k = m.tick_k();
#endif
        m.kind().stash(w);
        L.units = m.units();
        w.ready = 0;
        w.admitted = 0;
        w.release_only = 0;
        w.lanes_ok = 0;
    }
    g.sync();
    const uint32_t units = lane_read(L.units), gparts = lane_parts(units);
    const uint32_t nw = bank.n_worms < WORMS ? bank.n_worms : WORMS;
    // P1: the book's parts counted and checked (domain, empty rows, the best bid and ask); the
    // worms' active flags and sub-accounts; worm ids ascending.
    for (uint32_t c = R; c < gparts; c += P) {
        const uint32_t lo = lane_part_lo(units, gparts, c), hi = lane_part_lo(units, gparts, c + 1);
        uint32_t cnt = 0, bad = 0, bb = 0, ba = 0xffffffffu;
        for (uint32_t u = lo; u < hi; ++u)
            m.each_unit(u, [&](const CbOrder &o) {
                ++cnt;
                bad |= !in_domain(o.tick) || o.remaining == 0;
                if (o.side == BID && (bb == 0 || o.tick > bb))
                    bb = o.tick;
                if (o.side == ASK && o.tick < ba)
                    ba = o.tick;
            });
        L.gcnt[c] = cnt;
        L.gbad[c] = bad;
        L.gbb[c] = bb;
        L.gba[c] = ba;
    }
    for (uint32_t wi = R; wi < nw; wi += P) {
        L.active[wi] = bank.worms[wi].header.active == 1;
        L.sub_of[wi] = bank.worms[wi].sub_account;
        if (wi > 0 && !(bank.worms[wi - 1].header.worm_id < bank.worms[wi].header.worm_id))
            lane_or32(&L.flags, LF_FALLBACK);
    }
    g.sync();
    // P2 (one lane): the checks before the book, in the scalar order; the parts' offsets. The
    // scalar prepare decides every tick the lanes do not run (refusals, a tick that only
    // releases stake, a book over the working book, what P1 found).
    if (R == 0) {
        uint32_t active = 0;
        for (uint32_t wi = 0; wi < nw; ++wi)
            active += L.active[wi];
        uint32_t total = 0, bad = 0, bb = 0, ba = 0xffffffffu;
        for (uint32_t c = 0; c < gparts; ++c) {
            const uint32_t x = L.gcnt[c];
            L.gcnt[c] = total;
            total += x;
            bad |= L.gbad[c];
            if (L.gbb[c] > bb)
                bb = L.gbb[c];
            if (L.gba[c] < ba)
                ba = L.gba[c];
        }
        L.gcnt[gparts] = total;
        const bool scalar = in.tick_id <= bank.last_tick || in.time_ms < bank.last_time_ms ||
                            active == 0 || !bank.mark_present || bank.n_worms > WORMS ||
                            m.live() > BOOK || total > BOOK || bad || !in_domain(bank.mark) ||
                            in.margin_bps < 1 || in.margin_bps > 10000 || (K::SPOT && in.margin_bps != 10000) ||
                            (bb && ba != 0xffffffffu && bb >= ba) || (L.flags & LF_FALLBACK);
        if (scalar) {
            L.out = tick_prepare(bank, blobs, m, in, w);
            L.decided = 1;
        } else {
            w.in = in;
            w.epoch = bank.params.epoch_ms ? in.time_ms / bank.params.epoch_ms : 0;
            w.n_mkt = total;
            w.position = m.executed() + 1;
            w.mark_atoms = K::price(w, bank.mark);
            w.params = bank.params;
            w.order_capacity = m.capacity();
            w.n_worms = nw;
            w.state_used = bank.state_used;
        }
    }
    g.sync();
    if (lane_read(L.decided))
        return L.out;
    const uint32_t n = w.n_mkt;
    // P3: the book written part by part; the registry and the state arena copied; the stake
    // levels; the level counters cleared.
    for (uint32_t c = R; c < gparts; c += P) {
        const uint32_t lo = lane_part_lo(units, gparts, c), hi = lane_part_lo(units, gparts, c + 1);
        uint32_t at = L.gcnt[c];
        for (uint32_t u = lo; u < hi; ++u)
            m.each_unit(u, [&](const CbOrder &o) { w.mkt[at++] = o; });
    }
    lanes_copy(g, reinterpret_cast<uint8_t *>(w.worms), reinterpret_cast<const uint8_t *>(bank.worms),
               uint64_t(nw) * sizeof(WormRec));
    lanes_copy(g, w.state, bank.state, bank.state_used);
    for (uint32_t wi = R; wi < nw; wi += P) {
        w.levels[wi] = stake_levels(bank.params, bank.worms[wi].header.staked_amba);
        w.was_active[wi] = L.active[wi];
    }
    for (uint32_t t = R; t < 2 * MAX_TICKS; t += P) {
        w.lvl_size[t / MAX_TICKS][t % MAX_TICKS] = 0;
        w.lvl_count[t / MAX_TICKS][t % MAX_TICKS] = 0;
    }
    g.sync();
    // P4: ascending position.
    lanes_sort(g, w.mkt, w.mkt_tmp, n,
               [](const CbOrder &a, const CbOrder &b) { return a.position < b.position; });
    // P5: what the lanes rely on (unique positions and sub-accounts); each worm's step 2 and
    // account; the levels' sizes and counts.
    for (uint32_t i = R + 1; i < n; i += P)
        if (w.mkt[i - 1].position == w.mkt[i].position)
            lane_or32(&L.flags, LF_FALLBACK);
    for (uint32_t wi = R; wi < nw; wi += P)
        for (uint32_t wj = wi + 1; wj < nw; ++wj)
            if (L.sub_of[wi] == L.sub_of[wj])
                lane_or32(&L.flags, LF_FALLBACK);
    for (uint32_t wi = R; wi < nw; wi += P)
        prepare_worm(w, L, m, wi);
    for (uint32_t i = R; i < n; i += P) {
        const CbOrder &o = w.mkt[i];
        lane_add64(reinterpret_cast<uint64_t *>(&w.lvl_size[o.side][o.tick]), o.remaining);
        lane_add32(&w.lvl_count[o.side][o.tick], 1);
    }
    g.sync();
    if (lane_read(L.flags) & LF_FALLBACK) {
        if (R == 0)
            L.out = tick_prepare(bank, blobs, m, in, w);
        g.sync();
        return L.out;
    }
    // P6 (step 3): every market order as the transition's order; a worm's matched to its
    // ownership index by position; plain orders keyed (account, market index); the book's flags.
    for (uint32_t i = R; i < n; i += P) {
        const CbOrder &c = w.mkt[i];
        uint32_t wi = NONE;
        for (uint32_t k = 0; k < nw; ++k)
            if (L.sub_of[k] == c.account) {
                wi = k;
                break;
            }
        TOrder &o = w.ord[i];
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
            L.pk[i] = ~uint64_t(0);
            if (j == r.n_orders) {
                lane_or32(&L.flags, LF_OWN);
                continue;
            }
            o.acct = wi;
            o.client_id = r.orders[j].client;
            o.id = r.orders[j].client;
            o.flags = r.orders[j].flags;
            w.mkt_client[i] = o.client_id;
            w.mkt_flags[i] = o.flags;
            lane_add32(&w.accts[wi].count, 1);
        } else {
            o.acct = NONE;
            o.client_id = 0;
            o.id = c.position;
            o.flags = 0;
            w.mkt_client[i] = 0;
            w.mkt_flags[i] = 0;
            L.pk[i] = uint64_t(c.account) << 32 | i;
        }
        const uint8_t f = o.flags;
        if ((f & ~7) || (f & (POST_ONLY | IOC)) == (POST_ONLY | IOC))
            lane_or32(&L.flags, LF_INVALID);
    }
    if (R == 0) {
        bool missing = false, bad = false;
        for (unsigned i = 0; i < 8; ++i) {
            const TradeEntry &t = bank.tape[i];
            if (trade_is_default(t))
                missing = true;
            else if (missing || t.price <= 0 || t.size <= 0 || t.side > 1 || !bytes_zero(t._pad, 7))
                bad = true;
        }
        if (bad)
            lane_or32(&L.flags, LF_INVALID);
    }
    g.sync();
    if (lane_read(L.flags) & LF_OWN)
        return refused(T_INVALID_INPUT);
    // P7: plain orders grouped by account (stable: ascending position); one account each.
    lanes_sort(g, L.pk, L.pk_tmp, n, [](uint64_t a, uint64_t b) { return a < b; });
    uint32_t n_plain;
    {
        uint32_t lo = 0, hi = n;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (L.pk[mid] != ~uint64_t(0))
                lo = mid + 1;
            else
                hi = mid;
        }
        n_plain = lo;
    }
    const auto start = [&L](uint32_t k) { return k == 0 || (L.pk[k] >> 32) != (L.pk[k - 1] >> 32); };
    const uint32_t n_accts =
        nw + uint32_t(lanes_prefix(
                 g, n_plain, L.part, [&](uint32_t k) -> uint64_t { return start(k) ? 1 : 0; },
                 [&](uint32_t k, uint64_t before) {
                     const bool first = start(k);
                     const uint32_t a = nw + uint32_t(before) - (first ? 0 : 1);
                     const uint32_t i = uint32_t(L.pk[k]);
                     w.ord[i].acct = a;
                     if (!first)
                         return;
                     const uint32_t account = uint32_t(L.pk[k] >> 32);
                     uint32_t cnt = 1;
                     while (k + cnt < n_plain && uint32_t(L.pk[k + cnt] >> 32) == account)
                         ++cnt;
                     Acct &x = w.accts[a];
                     x.worm = 0;
                     x.tripped = x.touched = 0;
                     x.slot = account;
                     x.wi = NONE;
                     x.count = cnt;
                     x.row = m.row(account);
                 }));
    // P8: the funded views (an unrepresentable equity refuses the tick); the snapshot cleared;
    // the levels' chunks counted (bids from the top tick down, asks from the bottom up).
    for (uint32_t k = R; k < n_accts; k += P) {
        Acct &a = w.accts[k];
        int64_t equity;
        if (!K::equity(w, a.row, equity)) {
            lane_or32(&L.flags, LF_EQUITY);
            continue;
        }
        const int64_t lots = K::position_lots(w, a.row);
        a.view.collateral = K::view_collateral(w, a.row, equity);
        a.view.position_lots = lots;
        a.view.entry_price = a.worm && lots != 0 ? entry_price(w.worms[a.wi]) : 0;
        a.view.equity = equity;
        a.view.open_orders = a.count;
        a.view._pad = 0;
        a.position = lots;
    }
    for (uint32_t i = R; i < SNAPSHOT_BYTES; i += P)
        w.snapshot[i] = 0;
    for (uint32_t t = R; t < 2 * LEVEL_CHUNKS; t += P) {
        const uint32_t side = t / LEVEL_CHUNKS, c = t % LEVEL_CHUNKS;
        uint32_t cnt = 0;
        for (uint32_t k = 0; k < 32; ++k) {
            const uint32_t tick = side == BID ? MAX_TICKS - 1 - (32 * c + k) : 32 * c + k;
            cnt += w.lvl_count[side][tick] != 0;
        }
        L.lvc[side][c] = cnt;
    }
    if (R == 0)
        w.n_accts = n_accts;
    g.sync();
    {
        const uint32_t f = lane_read(L.flags);
        if (f & LF_EQUITY)
            return refused(T_OVERFLOW);
        if (f & LF_INVALID)
            return refused(T_INVALID_INPUT);
    }
    // P9: the levels' places (one lane); breakers: a tripped worm stops and its orders leave,
    // the rest raise their peaks.
    if (R == 0)
        for (uint32_t side = 0; side < 2; ++side) {
            uint32_t run = 0;
            for (uint32_t c = 0; c < LEVEL_CHUNKS; ++c) {
                const uint32_t x = L.lvc[side][c];
                L.lvc[side][c] = run;
                run += x;
            }
            L.n_top[side] = run < 16 ? run : 16;
        }
    for (uint32_t wi = R; wi < nw; wi += P) {
        w.adm_of[wi] = NONE;
        L.trip[wi] = L.rankable[wi] = 0;
        WormHeader &h = w.worms[wi].header;
        if (h.active != 1)
            continue;
        const int64_t equity = w.accts[wi].view.equity;
        const i128 peak = h.peak_equity;
        if (peak > 0 && equity < h.peak_equity &&
            (peak - i128(equity)) * 10000 > peak * i128(h.max_drawdown_bps)) {
            h.active = 0;
            w.accts[wi].tripped = 1;
            L.trip[wi] = 1;
        } else {
            if (equity > h.peak_equity)
                h.peak_equity = equity;
            L.rankable[wi] = 1;
        }
    }
    g.sync();
    // P10: the top 16 levels a side into the snapshot; each rankable worm's rank (stake per
    // tier weight, exactly, then worm id: a strict order) and each tripped one's (worm id).
    for (uint32_t t = R; t < 2 * LEVEL_CHUNKS; t += P) {
        const uint32_t side = t / LEVEL_CHUNKS, c = t % LEVEL_CHUNKS;
        uint32_t at = L.lvc[side][c];
        for (uint32_t k = 0; k < 32 && at < 16; ++k) {
            const uint32_t tick = side == BID ? MAX_TICKS - 1 - (32 * c + k) : 32 * c + k;
            if (!w.lvl_count[side][tick])
                continue;
            level_bytes(K::price(w, tick), w.lvl_size[side][tick], w.lvl_count[side][tick],
                        w.snapshot + (side == BID ? 112 : 496) + 24 * at);
            L.top[side][at] = uint16_t(tick);
            ++at;
        }
    }
    for (uint32_t wi = R; wi < nw; wi += P) {
        if (L.rankable[wi]) {
            const WormHeader &a = w.worms[wi].header;
            uint32_t rank = 0;
            for (uint32_t wj = 0; wj < nw; ++wj) {
                if (!L.rankable[wj] || wj == wi)
                    continue;
                const WormHeader &b = w.worms[wj].header;
                const u128 left = u128(b.staked_amba) * tier_weight(a.tier);
                const u128 right = u128(a.staked_amba) * tier_weight(b.tier);
                rank += left > right || (left == right && b.worm_id < a.worm_id);
            }
            L.rank_wi[rank] = wi;
            L.rank_cost[rank] = tier_budget(a.tier);
            L.rank_id[rank] = a.worm_id;
        }
        if (L.trip[wi]) {
            uint32_t k = 0;
            for (uint32_t wj = 0; wj < wi; ++wj)
                k += L.trip[wj];
            w.tripped_ids[k] = w.worms[wi].header.worm_id;
        }
    }
    g.sync();
    // P11 (one lane): the snapshot's words; admission by full tier budget, in rank order.
    if (R == 0) {
        uint8_t *s = w.snapshot;
        wr64(s, w.in.tick_id);
        wr32(s + 8, bank.market);
        bytes_copy(s + 16, w.in.block_hash, 32);
        wr64(s + 48, uint64_t(w.mark_atoms));
        const uint32_t nb = L.n_top[BID], na = L.n_top[ASK];
        i128 bsum = 0, asum = 0;
        for (uint32_t k = 0; k < nb; ++k)
            bsum += w.lvl_size[BID][L.top[BID][k]];
        for (uint32_t k = 0; k < na; ++k)
            asum += w.lvl_size[ASK][L.top[ASK][k]];
        int64_t mid, spread;
        if (nb > 0 && na > 0) {
            const int64_t bid0 = K::price(w, L.top[BID][0]), ask0 = K::price(w, L.top[ASK][0]);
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
        uint32_t n_rank = 0, n_tripped = 0;
        for (uint32_t wi = 0; wi < nw; ++wi) {
            n_rank += L.rankable[wi];
            n_tripped += L.trip[wi];
        }
        w.n_tripped = n_tripped;
        uint64_t remaining = in.units;
        for (uint32_t k = 0; k < n_rank; ++k) {
            const uint64_t cost = L.rank_cost[k];
            if (remaining < cost)
                continue;
            remaining -= cost;
            const uint32_t wi = L.rank_wi[k];
            w.adm_of[wi] = w.admitted;
            w.adm_wi[w.admitted] = wi;
            w.admitted_ids[w.admitted++] = L.rank_id[k];
        }
    }
    g.sync();
    // P12: the invocations: each admitted worm's context (the frozen snapshot, its own view).
    const uint32_t adm = w.admitted;
    static_assert(SNAPSHOT_BYTES % 8 == 0 && CONTEXT_BYTES % 8 == 0, "contexts copy in 8-byte words");
    constexpr uint32_t SW = SNAPSHOT_BYTES / 8;
    const uint64_t *snap = reinterpret_cast<const uint64_t *>(w.snapshot);
    for (uint32_t t = R; t < adm * SW; t += P)
        reinterpret_cast<uint64_t *>(w.ctx[t / SW])[t % SW] = snap[t % SW];
    for (uint32_t k = R; k < adm; k += P) {
        const uint32_t wi = w.adm_wi[k];
        const WormRec &r = w.worms[wi];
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
    g.sync();
    if (R == 0) {
        w.ready = 1;
        w.lanes_ok = 1;
    }
    g.sync();
    return applied();
}

// ---- settle ----
// One worm's staging alone (a lane a worm): its own orders are its opening ones (LaneWork::own)
// and the fresh ones it appends to its region of 8 slots after the book. See the header for why
// this is the scalar staging.
struct StageOwn {
    Work &w;
    LaneWork &L;
    uint32_t wi, base, nf;
    int32_t delta, need; // live orders added so far; the most it needed beyond the live count
    uint8_t any;         // it took a capacity check for granted
    template <class F> WORM_FN void own(uint32_t, F f) const {
        for (uint32_t e = 0; e < L.own_n[wi]; ++e) {
            const uint32_t j = L.own[wi][e];
            if (w.ord[j].live)
                f(j);
        }
        for (uint32_t s = 0; s < nf; ++s)
            if (w.ord[base + s].live)
                f(base + s);
    }
    WORM_FN uint32_t find(uint32_t, uint64_t id) const {
        for (uint32_t e = 0; e < L.own_n[wi]; ++e) {
            const uint32_t j = L.own[wi][e];
            if (w.ord[j].live && w.ord[j].id == id)
                return j;
        }
        for (uint32_t s = 0; s < nf; ++s)
            if (w.ord[base + s].live && w.ord[base + s].id == id)
                return base + s;
        return NONE;
    }
    WORM_FN bool level_ok(uint8_t, int64_t, int64_t, uint32_t) const { return true; }
    WORM_FN bool capacity(uint32_t replaced) {
        const int32_t at = delta + (replaced == NONE ? 1 : 0);
        if (!any || at > need)
            need = at;
        any = 1;
        return true;
    }
    WORM_FN int64_t *prices() const { return L.prices[wi]; }
    WORM_FN void cancel(uint32_t j) {
        w.ord[j].live = 0;
        --delta;
    }
    WORM_FN void modify(uint32_t j, const TOrder &f) {
        w.ord[j].live = 0;
        w.ord[base + nf++] = f;
    }
    WORM_FN bool place(const TOrder &f) {
        w.ord[base + nf++] = f;
        ++delta;
        return true;
    }
};

// One trial at price p over the compact crossing orders (trial()): its volume. `delta` is the
// trial's position overlay, per crossing account. With `rec` (the winner) its fills are recorded
// and each crossing order's lots taken or cancelled go to xbc / xac.
WORM_FN u128 xwalk(LaneWork &L, uint32_t nbx, uint32_t nax, int64_t p, int64_t *delta, Work *rec) {
    u128 volume = 0;
    uint32_t b = 0, a = 0;
    int64_t cb = 0, ca = 0;
    while (b < nbx && a < nax) {
        const XOrd &bid = L.xb[b], &ask = L.xa[a];
        if (bid.price < p || ask.price > p)
            break;
        const int64_t bid_size = offer(BID, bid.size - cb, bid.flags, L.xpos[bid.x] + delta[bid.x]);
        const int64_t ask_size = offer(ASK, ask.size - ca, ask.flags, L.xpos[ask.x] + delta[ask.x]);
        const bool bid_younger = ask.prank < bid.prank;
        uint32_t cancel = 0; // 1: the bid, 2: the ask
        if (bid_size == 0)
            cancel = 1;
        else if (ask_size == 0)
            cancel = 2;
        else if (bid.x == ask.x)
            cancel = bid_younger ? 1 : 2;
        if (cancel == 1) {
            cb = bid.size;
        } else if (cancel == 2) {
            ca = ask.size;
        } else {
            const int64_t size = bid_size < ask_size ? bid_size : ask_size;
            if (rec) {
                FillRec &f = rec->fills[rec->n_fills++];
                f.buyer = bid.acct;
#if TC_RANGES
                f.order[0] = bid.j; f.order[1] = ask.j;
#endif
                f.seller = ask.acct;
                f.size = size;
                f.side = bid_younger ? BID : ASK;
            }
            volume += u128(size);
            delta[bid.x] += size;
            delta[ask.x] -= size;
            cb += size;
            ca += size;
        }
        if (bid.size - cb == 0) {
            if (rec)
                L.xbc[b] = cb;
            ++b;
            cb = 0;
        }
        if (ask.size - ca == 0) {
            if (rec)
                L.xac[a] = ca;
            ++a;
            ca = 0;
        }
    }
    if (rec) {
        if (b < nbx)
            L.xbc[b] = cb;
        if (a < nax)
            L.xac[a] = ca;
    }
    return volume;
}

// The auction on lanes (clear): the same bids, asks, deferred list, cleared book (fin, in
// priority order), fills, clearing price, sizes, positions and deferred dispositions.
template <class K, class G> COREB_FN void clear_lanes(Work &w, LaneWork &L, const G &g) {
    const uint32_t R = g.rank(), P = g.size();
    const uint32_t n_ord = w.n_ord, n_mkt = w.n_mkt;
    if (R == 0)
        L.cfall = 0;
    // C1: live orders: the opening ones in slot order (= market order = position), the fresh
    // ones keyed by their tie key's head. A price the keys below cannot carry: the scalar clear.
    const uint64_t c1 = lanes_prefix(
        g, n_ord, L.part,
        [&](uint32_t j) -> uint64_t {
            const TOrder &o = w.ord[j];
            return !o.live ? 0 : o.fresh ? uint64_t(1) << 32 : 1;
        },
        [&](uint32_t j, uint64_t before) {
            const TOrder &o = w.ord[j];
            if (!o.live)
                return;
            if (o.price <= 0 || o.price >= int64_t(0x7fffffff) || !K::on_grid(w, o.price))
                lane_or32(&L.cfall, 1);
            if (o.fresh)
                L.fk[uint32_t(before >> 32)] = SortKey{key_head(o.key), j};
            else
                L.pl[uint32_t(before)] = j;
        });
    if (lane_read(L.cfall)) {
        if (R == 0)
            clear(w);
        g.sync();
        return;
    }
    const uint32_t n_open = uint32_t(c1), n_fresh = uint32_t(c1 >> 32), n_lv = n_open + n_fresh;
    // C2: the fresh ones in priority order (tie key, worm id, intent index).
    lanes_sort(g, L.fk, L.fk_tmp, n_fresh, [&w](const SortKey &a, const SortKey &b) {
        if (a.key != b.key)
            return a.key < b.key;
        return prio_less(w.ord[a.j], w.ord[b.j]);
    });
    // C3: the list in priority order and each order's rank in it.
    for (uint32_t r = R; r < n_fresh; r += P) {
        const uint32_t j = L.fk[r].j;
        L.pl[n_open + r] = j;
        L.prank[j] = n_mkt + r;
    }
    for (uint32_t r = R; r < n_open; r += P)
        L.prank[L.pl[r]] = w.ord[L.pl[r]].origin;
    g.sync();
    // C4: the deferred post-only orders (priority order); bids by (price descending, priority)
    // and asks by (price, priority).
    constexpr uint64_t M21 = (uint64_t(1) << 21) - 1;
    const uint64_t c4 = lanes_prefix(
        g, n_lv, L.part,
        [&](uint32_t r) -> uint64_t {
            const TOrder &o = w.ord[L.pl[r]];
            return o.fresh && (o.flags & POST_ONLY) ? 1 : o.side == BID ? uint64_t(1) << 21 : uint64_t(1) << 42;
        },
        [&](uint32_t r, uint64_t before) {
            const uint32_t j = L.pl[r];
            const TOrder &o = w.ord[j];
            if (o.fresh && (o.flags & POST_ONLY))
                w.def[before & M21] = j;
            else if (o.side == BID)
                L.sk[(before >> 21) & M21] =
                    SortKey{uint64_t(int64_t(0x7fffffff) - o.price) << 32 | L.prank[j], j};
            else
                L.sk2[before >> 42] = SortKey{uint64_t(o.price) << 32 | L.prank[j], j};
        });
    const uint32_t n_def = uint32_t(c4 & M21), nb = uint32_t((c4 >> 21) & M21), na = uint32_t(c4 >> 42);
    const auto by_key = [](const SortKey &a, const SortKey &b) { return a.key < b.key; };
    lanes_sort(g, L.sk, L.sk_tmp, nb, by_key);
    lanes_sort(g, L.sk2, L.sk_tmp, na, by_key);
    for (uint32_t k = R; k < nb; k += P)
        w.bids[k] = L.sk[k].j;
    for (uint32_t k = R; k < na; k += P)
        w.asks[k] = L.sk2[k].j;
    if (R == 0) {
        w.nb = nb;
        w.na = na;
        w.n_def = n_def;
        w.clearing = 0;
        w.n_fills = 0;
        L.first_bid = L.first_ask = 0xffffffffu;
    }
    g.sync();
    // C5: the crossing (bids at or above the best ask, asks at or below the best bid) and the
    // candidate prices (theirs and the mark's within it: ticks, flagged then listed ascending).
    const bool cross = nb && na && w.ord[w.asks[0]].price <= w.ord[w.bids[0]].price;
    if (cross) {
        const int64_t lo = w.ord[w.asks[0]].price, hi = w.ord[w.bids[0]].price;
        uint32_t nbx, nax;
        {
            uint32_t l = 0, h = nb;
            while (l < h) {
                const uint32_t m = l + (h - l) / 2;
                if (w.ord[w.bids[m]].price >= lo)
                    l = m + 1;
                else
                    h = m;
            }
            nbx = l;
            l = 0;
            h = na;
            while (l < h) {
                const uint32_t m = l + (h - l) / 2;
                if (w.ord[w.asks[m]].price <= hi)
                    l = m + 1;
                else
                    h = m;
            }
            nax = l;
        }
        const uint32_t tlo = uint32_t(K::tick_at(w, lo)), thi = uint32_t(K::tick_at(w, hi)), span = thi - tlo + 1;
        const uint32_t n_accts = w.n_accts;
        for (uint32_t t = R; t < span; t += P)
            L.cflag[t] = 0;
        for (uint32_t k = R; k < n_accts; k += P)
            L.xmark[k] = 0;
        g.sync();
        for (uint32_t k = R; k < nbx; k += P) {
            const TOrder &o = w.ord[w.bids[k]];
            lane_or32(&L.cflag[uint32_t(K::tick_at(w, o.price)) - tlo], 1);
            lane_or32(&L.xmark[o.acct], 1);
        }
        for (uint32_t k = R; k < nax; k += P) {
            const TOrder &o = w.ord[w.asks[k]];
            lane_or32(&L.cflag[uint32_t(K::tick_at(w, o.price)) - tlo], 1);
            lane_or32(&L.xmark[o.acct], 1);
        }
        if (R == 0 && w.mark_atoms >= lo && w.mark_atoms <= hi)
            lane_or32(&L.cflag[uint32_t(K::tick_at(w, w.mark_atoms)) - tlo], 1);
        g.sync();
        const uint64_t c5 = lanes_prefix(
            g, span + n_accts, L.part,
            [&](uint32_t t) -> uint64_t {
                return t < span ? (L.cflag[t] ? 1 : 0) : (L.xmark[t - span] ? uint64_t(1) << 32 : 0);
            },
            [&](uint32_t t, uint64_t before) {
                if (t < span) {
                    if (L.cflag[t])
                        w.cand[uint32_t(before)] = K::price(w, tlo + t);
                } else if (L.xmark[t - span]) {
                    const uint32_t x = uint32_t(before >> 32), a = t - span;
                    L.xid[a] = x;
                    L.xacct[x] = a;
                    L.xpos[x] = w.accts[a].position;
                }
            });
        const uint32_t n_cand = uint32_t(c5), nx = uint32_t(c5 >> 32);
        // The crossing orders, compact (trial()'s reads), each with its lots taken cleared.
        for (uint32_t k = R; k < nbx; k += P) {
            const uint32_t j = w.bids[k];
            const TOrder &o = w.ord[j];
            L.xb[k] = XOrd{o.price, o.size, j, o.acct, L.xid[o.acct], L.prank[j], o.flags};
            L.xbc[k] = 0;
        }
        for (uint32_t k = R; k < nax; k += P) {
            const uint32_t j = w.asks[k];
            const TOrder &o = w.ord[j];
            L.xa[k] = XOrd{o.price, o.size, j, o.acct, L.xid[o.acct], L.prank[j], o.flags};
            L.xac[k] = 0;
        }
        g.sync();
        // C6: the trials, a candidate a lane (as many at once as the overlays hold).
        const uint32_t batch = nx && XDELTA / nx < n_cand ? XDELTA / nx : n_cand;
        if (batch == 0) {
            // More crossing accounts than the overlays hold: the scalar trials (one lane).
            if (R == 0) {
                w.n_cand = n_cand;
                bool have = false;
                u128 best_volume = 0;
                uint64_t best_dist = 0;
                int64_t best = 0;
                for (uint32_t k = 0; k < n_cand; ++k) {
                    const int64_t q = w.cand[k];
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
            g.sync();
        } else {
            for (uint32_t s = 0; s < n_cand; s += batch) {
                for (uint32_t t = R; t < batch && s + t < n_cand; t += P) {
                    int64_t *const d = L.xdelta + uint64_t(t) * nx;
                    for (uint32_t x = 0; x < nx; ++x)
                        d[x] = 0;
                    L.tvol[s + t] = xwalk(L, nbx, nax, w.cand[s + t], d, nullptr);
                }
                g.sync();
            }
            // C7: the winner (largest volume, then nearest the mark, then the lower price),
            // walked again to record; then its lots and positions applied.
            if (R == 0) {
                w.n_cand = n_cand;
                bool have = false;
                u128 best_volume = 0;
                uint64_t best_dist = 0;
                int64_t best = 0;
                for (uint32_t k = 0; k < n_cand; ++k) {
                    const int64_t q = w.cand[k];
                    const u128 v = L.tvol[k];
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
                    for (uint32_t x = 0; x < nx; ++x)
                        L.xdelta[x] = 0;
                    w.n_fills = 0;
                    xwalk(L, nbx, nax, best, L.xdelta, &w);
                }
            }
            g.sync();
            if (w.clearing) {
                for (uint32_t k = R; k < nbx; k += P)
                    w.ord[L.xb[k].j].size -= L.xbc[k];
                for (uint32_t k = R; k < nax; k += P)
                    w.ord[L.xa[k].j].size -= L.xac[k];
                for (uint32_t x = R; x < nx; x += P)
                    w.accts[L.xacct[x]].position += L.xdelta[x];
                g.sync();
            }
        }
    }
    // C8: resting remainders (no IOC) stay, the rest leave; the deferred orders' bests read,
    // their outcomes found.
    for (uint32_t k = R; k < nb + na; k += P) {
        const uint32_t j = k < nb ? w.bids[k] : w.asks[k - nb];
        const bool keep = w.ord[j].size > 0 && !(w.ord[j].flags & IOC);
        L.infin[j] = keep;
        if (!keep)
            w.ord[j].live = 0;
        else
            lane_min32(k < nb ? &L.first_bid : &L.first_ask, k < nb ? k : k - nb);
    }
    for (uint32_t k = R; k < n_def; k += P) {
        const uint32_t j = w.def[k];
        const TOrder &d = w.ord[j];
        L.infin[j] = 0;
        L.dprice[k] = d.price;
        L.dside[k] = d.side;
        uint32_t lo = 0, hi = w.n_out;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            const IntentOutcome &x = w.outcomes[mid];
            if (x.worm_id < d.wid || (x.worm_id == d.wid && x.idx < d.idx))
                lo = mid + 1;
            else
                hi = mid;
        }
        L.dout[k] = lo;
    }
    g.sync();
    // C9 (one lane): each deferred order, in priority order, crosses what rests by then or is
    // inserted (the running best bid and ask are the scalar's scan of the cleared book).
    if (R == 0) {
        bool hb = L.first_bid != 0xffffffffu, ha = L.first_ask != 0xffffffffu;
        int64_t bb = hb ? w.ord[w.bids[L.first_bid]].price : 0;
        int64_t ba = ha ? w.ord[w.asks[L.first_ask]].price : 0;
        for (uint32_t k = 0; k < n_def; ++k) {
            const int64_t p = L.dprice[k];
            const bool bid = L.dside[k] == BID;
            const bool crosses = bid ? (ha && ba <= p) : (hb && bb >= p);
            L.dcross[k] = crosses;
            if (crosses)
                continue;
            if (bid) {
                if (!hb || p > bb)
                    bb = p;
                hb = true;
            } else {
                if (!ha || p < ba)
                    ba = p;
                ha = true;
            }
        }
    }
    g.sync();
    for (uint32_t k = R; k < n_def; k += P) {
        const uint32_t j = w.def[k];
        if (L.dcross[k]) {
            w.outcomes[L.dout[k]].disposition = D_DEFERRED_DROPPED;
            w.ord[j].live = 0;
        } else {
            w.outcomes[L.dout[k]].disposition = D_DEFERRED_INSERTED;
            L.infin[j] = 1;
        }
    }
    g.sync();
    // C10: the cleared book in priority order.
    const uint64_t nf = lanes_prefix(
        g, n_lv, L.part, [&](uint32_t r) -> uint64_t { return L.infin[L.pl[r]] ? 1 : 0; },
        [&](uint32_t r, uint64_t before) {
            if (L.infin[L.pl[r]])
                w.fin[uint32_t(before)] = L.pl[r];
        });
    if (R == 0)
        w.n_final = uint32_t(nf);
    g.sync();
}

// Phase 3a on lanes (tick_settle). The scalar settle decides a tick the lanes did not prepare
// (lanes_ok), a tick that only releases stake, and a refused one.
template <class M, class G>
COREB_FN Outcome tick_settle_lanes(const Bank &bank, const M &m, Work &w, LaneWork &L,
                                   TickRecord &rec, const G &g) {
    using K = decltype(m.kind());
    const uint32_t R = g.rank(), P = g.size();
    if (R == 0) {
        L.decided = 0;
        L.flags = 0;
        L.n_live0 = 0;
        if (!w.ready || w.release_only || !w.lanes_ok) {
            L.out = tick_settle(bank, m, w, rec);
            L.decided = 1;
        } else {
            w.ready = 0;
            w.settled = 0;
            w.lanes_ok = 0;
        }
    }
    g.sync();
    if (lane_read(L.decided))
        return L.out;
    const uint32_t nw = w.n_worms, n = w.n_mkt, adm = w.admitted;
    // Q1: consecutive faults (an invocation a lane); the intents each worm stages.
    for (uint32_t k = R; k < adm; k += P) {
        WormRec &r = w.worms[w.adm_wi[k]];
        r.faults = w.res[k].status == Status::OK ? 0 : r.faults == UINT32_MAX ? r.faults : r.faults + 1;
        if (w.params.fault_limit > 0 && r.faults >= w.params.fault_limit) {
            r.header.active = 0;
            w.accts[w.adm_wi[k]].tripped = 1;
        }
    }
    for (uint32_t wi = R; wi < nw; wi += P) {
        const uint32_t k = w.adm_of[wi];
        L.n_int[wi] = k == NONE || w.res[k].status != Status::OK ? 0 : w.res[k].intent_count;
    }
    g.sync();
    // Q2: the opening book less tripped worms' orders; each worm's outcomes' place (ascending
    // worm id, then intent); whether the working book has a region of 8 for each admitted worm.
    for (uint32_t i = R; i < n; i += P) {
        const uint8_t live = !w.accts[w.ord[i].acct].tripped;
        w.ord[i].live = live;
        if (live)
            lane_add32(&L.n_live0, 1);
    }
    if (R == 0) {
        uint32_t run = 0;
        for (uint32_t wi = 0; wi < nw; ++wi) {
            L.out_base[wi] = run;
            run += L.n_int[wi];
        }
        w.n_out = run;
        if (uint64_t(n) + 8ull * adm > BOOK || w.order_capacity > BOOK)
            L.flags |= LF_FALLBACK;
    }
    g.sync();
    // Q3: each admitted worm's intents, by one lane, on its own orders.
    if (!(lane_read(L.flags) & LF_FALLBACK))
        for (uint32_t k = R; k < adm; k += P) {
            const uint32_t wi = w.adm_wi[k];
            StageOwn st{w, L, wi, n + 8 * k, 0, 0, 0, 0};
            const Result &r = w.res[k];
            const uint64_t worm_id = w.worms[wi].header.worm_id;
            for (uint32_t idx = 0; idx < L.n_int[wi]; ++idx) {
                const bool accepted = stage_intent<K>(w, st, wi, idx, r.intents[idx]);
                IntentOutcome &o = w.outcomes[L.out_base[wi] + idx];
                o.worm_id = worm_id;
                o.idx = idx;
                o.disposition = accepted ? D_ACCEPTED : D_REJECTED;
            }
            for (uint32_t s = st.nf; s < 8; ++s)
                w.ord[st.base + s].live = 0;
            L.need[wi] = st.need;
            L.net[wi] = st.delta;
            L.any[wi] = st.any;
        }
    g.sync();
    // Q4 (one lane): in worm order, every capacity check the lanes took for granted passes with
    // the live count before it, or the scalar staging runs (from the opening book again).
    if (R == 0) {
        bool scalar = L.flags & LF_FALLBACK;
        if (!scalar) {
            int64_t live = L.n_live0;
            for (uint32_t wi = 0; wi < nw && !scalar; ++wi) {
                if (w.adm_of[wi] == NONE)
                    continue;
                if (L.any[wi] && live + L.need[wi] > int64_t(w.order_capacity))
                    scalar = true;
                live += L.net[wi];
            }
            if (!scalar) {
                w.n_ord = n + 8 * adm;
                w.n_live = uint32_t(live);
                w.overflow = 0;
            }
        }
        if (scalar) {
            L.flags |= LF_FALLBACK; // (evidence: the self-test counts these)
            stage_all<K>(w);
        }
        if (w.overflow) {
            L.out = refused(T_OVERFLOW); // node provisioning (working book)
            L.decided = 1;
        }
    }
    g.sync();
    if (lane_read(L.decided))
        return L.out;
    // Q5: the auction.
    clear_lanes<K>(w, L, g);
    // Q6: the market orders that leave unless they rest; the tape; the uncross's partial bests.
    for (uint32_t i = R; i < n; i += P)
        w.keep[i] = -1;
    if (R == 0)
        settle_tape(bank, w);
    const uint32_t n_final = w.n_final, uparts = lane_parts(n_final);
    for (uint32_t q = R; q < n_final; q += P)
        w.dropped[q] = 0;
    for (uint32_t c = R; c < uparts; c += P) {
        bool hb = false, ha = false;
        int64_t bb = 0, ba = 0;
        for (uint32_t q = lane_part_lo(n_final, uparts, c); q < lane_part_lo(n_final, uparts, c + 1); ++q) {
            const TOrder &o = w.ord[w.fin[q]];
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
        L.uhb[c] = hb;
        L.uha[c] = ha;
        L.ubb[c] = bb;
        L.uba[c] = ba;
    }
    g.sync();
    // Q7: what rests (an opening order by its market index); the uncross (one lane: crossed,
    // the scalar loop).
    for (uint32_t j = R; j < w.n_ord; j += P)
        if (w.ord[j].live && !w.ord[j].fresh)
            w.keep[w.ord[j].origin] = w.ord[j].size;
    if (R == 0) {
        bool hb = false, ha = false;
        int64_t bb = 0, ba = 0;
        for (uint32_t c = 0; c < uparts; ++c) {
            if (L.uhb[c] && (!hb || L.ubb[c] > bb)) {
                bb = L.ubb[c];
                hb = true;
            }
            if (L.uha[c] && (!ha || L.uba[c] < ba)) {
                ba = L.uba[c];
                ha = true;
            }
        }
        rec.n_dropped = 0;
        if (hb && ha && bb >= ba && !uncross(w, rec)) {
            L.out = refused(T_INVALID_INPUT);
            L.decided = 1;
        }
    }
    g.sync();
    if (lane_read(L.decided))
        return L.out;
    // Q8: the registry's subroot (step 4: headers and states as the tick leaves them).
    subroot_lanes(g, w.worms, nw, w.state, w.nodes, L.nodes, rec.subroot);
    // Q9: the fills at the one clearing price, an account a lane, in fill order (its legs sorted
    // by account then fill); an unrepresentable row refuses the tick.
    const uint32_t n_fills = w.n_fills, n_legs = 2 * n_fills;
    for (uint32_t f = R; f < n_fills; f += P) {
        const FillRec &x = w.fills[f];
        L.legs[2 * f] = uint64_t(x.buyer) << 32 | (2 * f);
        L.legs[2 * f + 1] = uint64_t(x.seller) << 32 | (2 * f + 1);
        rec.fills[f] = RecFill{w.accts[x.buyer].slot, w.accts[x.seller].slot, uint32_t(x.size)};
    }
    g.sync();
    lanes_sort(g, L.legs, L.legs_tmp, n_legs, [](uint64_t a, uint64_t b) { return a < b; });
    for (uint32_t k = R; k < n_legs; k += P) {
        if (k > 0 && (L.legs[k] >> 32) == (L.legs[k - 1] >> 32))
            continue; // not the first leg of its account
        Acct &a = w.accts[uint32_t(L.legs[k] >> 32)];
        for (uint32_t t = k; t < n_legs && (L.legs[t] >> 32) == (L.legs[k] >> 32); ++t) {
            const uint32_t leg = uint32_t(L.legs[t]) & 1;
            const FillRec &x = w.fills[uint32_t(L.legs[t]) >> 1];
            const i128 cash = i128(x.size) * i128(w.clearing);
            const int64_t dl = leg ? -x.size : x.size;
            if (!K::fill(w, a.row, dl, leg ? cash : -cash)) {
                lane_or32(&L.flags, LF_FILL);
                break;
            }
            a.touched = 1;
            if (a.worm)
                basis_fill(w.worms[a.wi], dl, w.clearing);
        }
    }
    if (R == 0)
        rec.n_fills = n_fills;
    g.sync();
    if (lane_read(L.flags) & LF_FILL)
        return refused(T_OVERFLOW);
    // Q10 (step 6): the surviving fresh orders, in priority order, the j-th (from 1) placed at P + j.
    const uint32_t np = uint32_t(lanes_prefix(
        g, n_final, L.part,
        [&](uint32_t q) -> uint64_t { return w.ord[w.fin[q]].fresh && !w.dropped[q] ? 1 : 0; },
        [&](uint32_t q, uint64_t before) {
            const TOrder &o = w.ord[w.fin[q]];
            if (o.fresh && !w.dropped[q])
                rec.placements[uint32_t(before)] =
                    Placement{o.wid, o.client_id, o.side, o.flags, uint16_t(K::tick_at(w, o.price)), uint32_t(o.size),
                              w.position + 1 + before};
        }));
    // Q11: each worm's ownership index (its resting opening orders by client id, then its placements) and reserve.
    for (uint32_t wi = R; wi < nw; wi += P) {
        WormRec &r = w.worms[wi];
        r.n_orders = 0;
        Agg ag{0, 0, 0, 0};
        bool bad = false;
        for (uint32_t e = 0; e < L.own_n[wi] && !bad; ++e) {
            const uint32_t i = L.own[wi][e];
            if (w.keep[i] < 0)
                continue;
            if (r.n_orders >= WORM_ORDERS) {
                bad = true; // unreachable: the index held them before
                break;
            }
            const CbOrder &c = w.mkt[i];
            const uint32_t client = w.mkt_client[i];
            uint32_t j = r.n_orders++;
            for (; j > 0 && r.orders[j - 1].client > client; --j)
                r.orders[j] = r.orders[j - 1];
            r.orders[j] = Owned{client, c.side, w.mkt_flags[i], c.tick, c.position, uint32_t(w.keep[i])};
            agg_add(ag, c.side, w.keep[i], c.tick);
        }
        if (!bad && !own_placed(r, rec.placements, np, ag))
            bad = true; // unreachable: admission bounds a worm's orders
        if (bad || !K::funds(w, w.accts[wi].row, ag))
            lane_or32(&L.flags, LF_RESERVE);
    }
    if (R == 0)
        rec.n_placements = np;
    g.sync();
    if (lane_read(L.flags) & LF_RESERVE)
        return refused(T_OVERFLOW);
    // Q12: what the commit writes to the market (ascending); the record.
    const uint32_t n_accts = w.n_accts;
    const uint64_t lists = lanes_prefix(
        g, n + n_accts, L.part,
        [&](uint32_t t) -> uint64_t {
            if (t < n)
                return w.keep[t] < 0 || uint64_t(w.keep[t]) != w.mkt[t].remaining ? 1 : 0;
            return w.accts[t - n].touched ? uint64_t(1) << 32 : 0;
        },
        [&](uint32_t t, uint64_t before) {
            if (t < n) {
                if (w.keep[t] < 0 || uint64_t(w.keep[t]) != w.mkt[t].remaining)
                    w.chg[uint32_t(before)] = t;
            } else if (w.accts[t - n].touched) {
                w.tch[uint32_t(before >> 32)] = t - n;
            }
        });
    for (uint32_t k = R; k < adm; k += P)
        rec.admitted[k] = w.admitted_ids[k];
    for (uint32_t k = R; k < w.n_out; k += P)
        rec.outcomes[k] = w.outcomes[k];
    for (uint32_t wi = R; wi < nw; wi += P) {
        L.tflag[wi] = w.was_active[wi] && w.worms[wi].header.active != 1;
        L.aflag[wi] = w.worms[wi].header.active == 1;
    }
    g.sync();
    if (R == 0) {
        w.n_chg = uint32_t(lists);
        w.n_tch = uint32_t(lists >> 32);
        rec.position = w.position;
        rec.n_admitted = adm;
        rec.n_tripped = 0;
        uint32_t active_after = 0;
        for (uint32_t wi = 0; wi < nw; ++wi) {
            if (L.tflag[wi])
                rec.tripped[rec.n_tripped++] = w.worms[wi].header.worm_id;
            active_after += L.aflag[wi];
        }
        rec.n_outcomes = w.n_out;
        rec.clearing_tick = K::clearing_tick(w, w.clearing);
        rec.active_after = active_after;
        w.settled = 1;
    }
    g.sync();
    return applied();
}

} // namespace tc_worm::coreb
