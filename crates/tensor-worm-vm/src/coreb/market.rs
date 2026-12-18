//! The funded Core B adapter of one logical tick (plan, "One certified tick in the funded
//! execution job", steps 3-7; Slice 2).
//!
//! A Core B market is a 1,024-tick grid (`tc.cuh` TICKS) of FIFO levels of `Order
//! {position, account, remaining}` and a funded row `Balance {net_lots, collateral}` per
//! account; one tick is `CO_K` = 2,000 quote atoms per lot and a long lot's claim is
//! capped at `CO_TOP` = 1,023 ticks. The adapter maps that market onto the VM's tick
//! transition (`tick::transition_with`) and back:
//!
//! - Prices: a VM price is quote atoms per lot = tick x 2,000. On a v2 market every limit
//!   (external and VM), the oracle mark and every fill price is a tick in 1..=1022; an
//!   opening book or mark outside that interval invalidates the tick before any VM runs,
//!   and a VM limit off the grid or outside it is rejected at staging.
//! - Reserve: each VM PLACE or MODIFY must keep Core B's capped-claim predicate
//!   `co_free(net_lots, collateral, agg) >= 0`, where agg sums every live and staged
//!   remainder of the worm's sub-account plus the candidate (MODIFY's old remainder
//!   provisionally released), exactly as `tc.cuh` co_free/co_agg_add compute it, in wide
//!   integers. Sizes above u32 (Core B's remaining) and a book past `order_capacity` are
//!   rejected too.
//! - Marking: equity = collateral + net_lots x mark x 2,000 (a long lot is worth the mark;
//!   a short lot owes it). Entry price is the average-cost basis the v2 bank keeps per
//!   worm (`Worm::basis_*`), updated for batch fills at the clearing price and for
//!   continuous fills of the worm's resting orders, which Core B always fills at the
//!   resting order's own tick (found at the next tick by comparing the ownership index
//!   with the book). A basis that disagrees with the funded row is reset to the row at the
//!   mark.
//! - Positions (changed 9 December: no slot rows): the TICK row takes position P =
//!   executed + 1 (breaker cancels, the batch's fills and cancellations apply at P), and
//!   the same event places every surviving fresh order (ascending tie priority), the j-th
//!   (from 1) at position P + j, a real Core B row at its level's tail: the event takes
//!   positions P ..= P + n and leaves `executed` at P + n. Positions stay unique, ascending
//!   in every level and bounded by `executed`. n is bounded only by the intent limits
//!   (`placement_bound`); each position's leaf is `leaf.rs`'s.
//! - The tape (the snapshot's eight trades) holds the newest v2 batch fills. Continuous
//!   fills are not recorded in it yet (see the Slice 2 report).
use super::registry::{
    Bank, Funded, Kind, Owned, Worm, CO_K, CO_TOP, MAX_WORM_ORDERS, TICK_MAX, TICK_MIN,
};
use crate::{
    abi::{OrderIntent, Side, TradeEntry, WormAccountView, WormHeader},
    tick::{
        transition_with, Account, Disposition, Embedding, Fill, IntentOutcome, MarketInput, Order,
        Priority, Registry, POST_ONLY,
    },
    Hash,
};
use std::collections::BTreeMap;

pub const BID: u8 = 0;
pub const ASK: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CbOrder {
    pub position: u64,
    pub account: u32,
    pub side: u8,
    pub tick: u16,
    pub remaining: u32,
}

/// One Core B market as the funded execution job holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbMarket {
    pub market: u32,
    pub executed: u64,
    pub accounts: BTreeMap<u32, Funded>,
    /// Live orders in any order; FIFO within a level is ascending position.
    pub book: Vec<CbOrder>,
    /// The order pool's size (`tc.cuh` ORDERS).
    pub order_capacity: usize,
    /// A spot section's house and its committed bounds (contract 21.4); none on futures.
    pub house: Option<House>,
}

/// The spot house's bounds, in quote atoms a lot: its bids at most `bid_max` (min(target,
/// ref)), its asks at least `ask_min` (max(target, ref)); it only makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct House {
    pub account: u32,
    pub bid_max: i64,
    pub ask_min: i64,
}

/// Core B's per-account resting sums (`tc.cuh` CoAgg), in wide integers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Agg {
    pub bid_lots: i128,
    pub bid_cost: i128,
    pub ask_lots: i128,
    pub ask_cost: i128,
}
impl Agg {
    pub fn add(&mut self, side: u8, lots: i128, tick: i128) {
        if side == BID {
            self.bid_lots += lots;
            self.bid_cost += lots * tick;
        } else {
            self.ask_lots += lots;
            self.ask_cost += lots * tick;
        }
    }
    fn fits_i64(&self) -> bool {
        [self.bid_lots, self.bid_cost, self.ask_lots, self.ask_cost]
            .iter()
            .all(|v| i64::try_from(*v).is_ok())
    }
}
/// `tc.cuh` co_free, exactly.
pub fn co_free(net_lots: i64, collateral: i64, g: &Agg) -> i128 {
    let n = i128::from(net_lots);
    let (short, long) = (n.min(0).abs(), n.max(0));
    let b = g.bid_lots.min(short);
    let bid_gain = i128::from(CO_TOP) * b - g.bid_cost;
    let over = g.ask_lots - long;
    let ask_gain = g.ask_cost - i128::from(CO_TOP) * over.max(0);
    let reserve = 0.max(-bid_gain).max(-ask_gain);
    i128::from(collateral) - i128::from(CO_K) * (i128::from(CO_TOP) * short + reserve)
}
pub fn agg_of(book: &[CbOrder], account: u32) -> Agg {
    let mut g = Agg::default();
    for o in book.iter().filter(|o| o.account == account) {
        g.add(o.side, i128::from(o.remaining), i128::from(o.tick));
    }
    g
}

/// The logical tick's agreed input (the TICK row and the market's protocol parameters).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TickInput {
    pub tick_id: u64,
    /// The certified parent hash carried by the TICK row.
    pub block_hash: Hash,
    pub max_tick_compute_units: u64,
    pub initial_margin_bps: u16,
    /// The TICK row's leader-stamped time (milliseconds), never earlier than the last
    /// tick's; its epoch (`StakeParams::epoch_ms`) releases withdrawn stake.
    pub time_ms: u64,
}
/// The most orders one tick can place (the positions after its own): eight intents per
/// admitted worm, and admission admits at most floor(units / 65,536) worms (the Tier 1
/// budget) and at most the registry's `capacity`. The leader keeps this much room in the
/// range that closes with a TICK; the reference itself has no such cap.
pub fn placement_bound(max_tick_compute_units: u64, capacity: usize) -> u64 {
    8 * (max_tick_compute_units / 65_536).min(capacity as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TickRefusal {
    /// No active worm after the preceding controls: every v2 phase is skipped.
    NoActiveWorms,
    StaleTick,
    NoMark,
    /// A live order, the mark or the tape is outside the v2 price domain.
    InvalidInput,
    /// The proposed ledger is not representable; nothing is published.
    Overflow,
}

/// One placed order: the tick's j-th (from 1) rests at `position` = P + j.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub worm_id: u64,
    pub client_id: u32,
    pub side: u8,
    pub flags: u8,
    pub tick: u16,
    pub size: u32,
    pub position: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TickOutcome {
    /// The TICK row's position.
    pub position: u64,
    pub admitted: Vec<u64>,
    pub tripped: Vec<u64>,
    pub intent_outcomes: Vec<IntentOutcome>,
    pub clearing_tick: Option<u16>,
    /// (buyer account, seller account, lots) at the clearing tick, in walk order.
    pub fills: Vec<(u32, u32, u32)>,
    /// Surviving fresh orders in priority order, each resting at its position P + j.
    pub placements: Vec<Placement>,
    /// Fresh orders still crossing after the batch, dropped to keep the book uncrossed
    /// (worm id, client id), youngest first.
    pub dropped_crossing: Vec<(u64, u32)>,
    pub subroot: Hash,
    pub active_after: usize,
}

/// Ordinary accounts' identity in the VM transition (their slot, little-endian).
fn ordinary(slot: u32) -> Account {
    let mut a = [0; 32];
    a[..4].copy_from_slice(&slot.to_le_bytes());
    Account::Ordinary(a)
}

struct CoreB<'a> {
    kind: Kind,
    /// The house's VM account and bounds (a spot section's), if it runs a worm.
    house: Option<(Account, i64, i64)>,
    rows: &'a BTreeMap<Account, Funded>,
    order_capacity: usize,
    /// Distinct quote levels per side each worm's stake allows (`StakeParams::levels`).
    levels: &'a BTreeMap<Account, u32>,
}
impl Embedding for CoreB<'_> {
    fn admit(&self, book: &[Order], replaced: Option<usize>, c: &Order) -> bool {
        let Some(tick) = self.kind.tick_of(c.price) else {
            return false;
        };
        if let Some((house, bid_max, ask_min)) = self.house {
            // The house only makes, inside its committed bounds (contract 21.4).
            if c.account == house
                && (c.flags & POST_ONLY == 0
                    || if c.side == Side::Bid {
                        c.price > bid_max
                    } else {
                        c.price < ask_min
                    })
            {
                return false;
            }
        }
        if !(i64::from(TICK_MIN)..=i64::from(TICK_MAX)).contains(&tick)
            || c.size > i64::from(u32::MAX)
        {
            return false;
        }
        // Book capacity: every staged order (the MODIFY target replaced in place).
        let staged = book.len() + usize::from(replaced.is_none());
        if staged > self.order_capacity {
            return false;
        }
        let mut g = Agg::default();
        let mut own = 1;
        let mut prices = std::collections::BTreeSet::from([c.price]);
        for (i, o) in book.iter().enumerate() {
            if Some(i) == replaced || o.account != c.account {
                continue;
            }
            own += 1;
            if o.side == c.side {
                prices.insert(o.price);
            }
            let t = self.kind.tick_of(o.price).unwrap_or(0);
            g.add(o.side as u8, i128::from(o.size), i128::from(t));
        }
        if own > MAX_WORM_ORDERS
            || prices.len() as u64 > u64::from(self.levels.get(&c.account).copied().unwrap_or(0))
        {
            return false;
        }
        g.add(c.side as u8, i128::from(c.size), i128::from(tick));
        let row = self.rows[&c.account];
        g.fits_i64() && self.kind.funds(row, &g)
    }
}

/// Average-cost basis after a fill of `lots` (positive: bought) at `price` atoms.
pub fn basis_fill(w: &mut Worm, lots: i64, price: i64) {
    // Wrapping, as the CUDA port: only sizes far beyond any market reach the edges.
    let (l, p) = (i128::from(lots), i128::from(price));
    let b = i128::from(w.basis_lots);
    if b == 0 || (b > 0) == (l > 0) {
        w.basis_lots = w.basis_lots.wrapping_add(lots);
        w.basis_cost = w.basis_cost.wrapping_add(l.wrapping_mul(p));
    } else if l.abs() <= b.abs() {
        let part = w.basis_cost.wrapping_mul(l.abs()).wrapping_div(b.abs());
        w.basis_cost = w.basis_cost.wrapping_sub(part);
        w.basis_lots = w.basis_lots.wrapping_add(lots);
        if w.basis_lots == 0 {
            w.basis_cost = 0;
        }
    } else {
        let rest = b + l;
        w.basis_lots = rest as i64;
        w.basis_cost = rest.wrapping_mul(p);
    }
}

fn in_domain(tick: u16) -> bool {
    (TICK_MIN..=TICK_MAX).contains(&tick)
}

/// Apply one logical tick to the bank and the market. On refusal neither changes.
pub fn apply_tick(
    bank: &mut Bank,
    market: &mut CbMarket,
    input: &TickInput,
) -> Result<TickOutcome, TickRefusal> {
    // The TICK row's id and leader-stamped time never go back.
    if input.tick_id <= bank.last_tick || input.time_ms < bank.last_time_ms {
        return Err(TickRefusal::StaleTick);
    }
    let epoch = input.time_ms.checked_div(bank.params.epoch_ms).unwrap_or(0);
    // 1. Active count after the preceding controls; zero skips every v2 phase. Withdrawn
    //    stake whose epoch ended is released all the same: the tick then only ends the
    //    epoch, at its own position.
    if bank.active_count() == 0 {
        if !bank.releasable(epoch) {
            return Err(TickRefusal::NoActiveWorms);
        }
        bank.release(epoch);
        bank.last_tick = input.tick_id;
        bank.last_time_ms = input.time_ms;
        bank.epoch = epoch;
        market.executed += 1;
        return Ok(TickOutcome {
            position: market.executed,
            admitted: Vec::new(),
            tripped: Vec::new(),
            intent_outcomes: Vec::new(),
            clearing_tick: None,
            fills: Vec::new(),
            placements: Vec::new(),
            dropped_crossing: Vec::new(),
            subroot: Registry::default().subroot(bank.market),
            active_after: 0,
        });
    }
    let mark = bank.mark.ok_or(TickRefusal::NoMark)?;
    if !in_domain(mark)
        || market
            .book
            .iter()
            .any(|o| !in_domain(o.tick) || o.remaining == 0)
        || !(1..=10_000).contains(&input.initial_margin_bps)
        || matches!(bank.kind, Kind::Spot { .. }) && input.initial_margin_bps != 10_000
    {
        return Err(TickRefusal::InvalidInput);
    }
    // Core B's continuous book is never crossed; a crossed opening is no valid input.
    let bb = market
        .book
        .iter()
        .filter(|o| o.side == BID)
        .map(|o| o.tick)
        .max();
    let ba = market
        .book
        .iter()
        .filter(|o| o.side == ASK)
        .map(|o| o.tick)
        .min();
    if matches!((bb, ba), (Some(b), Some(a)) if b >= a) {
        return Err(TickRefusal::InvalidInput);
    }
    let mut b = bank.clone();
    let mut m = market.clone();
    b.release(epoch);
    let position = m.executed + 1;
    let kind = bank.kind;
    let mark_atoms = kind.price(mark);

    // 2. Continuous fills of worm orders since the last tick (at each order's own tick).
    let by_position: BTreeMap<u64, &CbOrder> = m.book.iter().map(|o| (o.position, o)).collect();
    for w in b.worms.values_mut() {
        let mut gone = Vec::new();
        let fills: Vec<(i64, i64)> = w
            .orders
            .iter_mut()
            .filter_map(|(&client, o)| {
                let now = by_position
                    .get(&o.position)
                    .filter(|c| c.account == w.sub_account)
                    .map_or(0, |c| c.remaining);
                let filled = o.remaining.saturating_sub(now);
                o.remaining = now;
                if now == 0 {
                    gone.push(client);
                }
                (filled > 0).then(|| {
                    let lots = i64::from(filled);
                    (if o.side == BID { lots } else { -lots }, kind.price(o.tick))
                })
            })
            .collect();
        for client in gone {
            w.orders.remove(&client);
        }
        for (lots, price) in fills {
            basis_fill(w, lots, price);
        }
        let row = m.accounts.get(&w.sub_account).copied().unwrap_or_default();
        let held = kind.position_lots(row);
        if w.basis_lots != held {
            w.basis_lots = held;
            w.basis_cost = i128::from(held) * i128::from(mark_atoms);
        }
    }

    // 3. The VM transition's inputs: the complete book and the funded views.
    let sub_of: BTreeMap<u32, u64> = b
        .worms
        .values()
        .map(|w| (w.sub_account, w.header.worm_id))
        .collect();
    let account_of = |slot: u32| match sub_of.get(&slot) {
        Some(&id) => Account::Worm(id),
        None => ordinary(slot),
    };
    let mut client_at: BTreeMap<u64, (u32, u8)> = BTreeMap::new();
    for w in b.worms.values() {
        for (&client, o) in &w.orders {
            client_at.insert(o.position, (client, o.flags));
        }
    }
    let mut book = Vec::with_capacity(m.book.len());
    let mut rows: BTreeMap<Account, Funded> = BTreeMap::new();
    let mut counts: BTreeMap<Account, u32> = BTreeMap::new();
    for o in &m.book {
        let account = account_of(o.account);
        let (id, client_id, flags) = match account {
            Account::Worm(_) => {
                let (client, flags) = client_at[&o.position];
                (u64::from(client), client, flags)
            }
            Account::Ordinary(_) => (o.position, 0, 0),
        };
        book.push(Order {
            account,
            id,
            client_id,
            side: if o.side == BID { Side::Bid } else { Side::Ask },
            flags,
            price: kind.price(o.tick),
            size: i64::from(o.remaining),
            priority: Priority::Opening(o.position),
        });
        rows.insert(
            account,
            m.accounts.get(&o.account).copied().unwrap_or_default(),
        );
        *counts.entry(account).or_default() += 1;
    }
    let mut registry = Registry::default();
    for w in b.worms.values() {
        let image = [w.header.to_bytes().as_slice(), &w.code, &w.weights].concat();
        registry
            .restore(bank.market, &image, &w.state)
            .expect("the bank holds verified images");
        registry.set_faults(w.header.worm_id, w.faults);
        rows.insert(
            Account::Worm(w.header.worm_id),
            m.accounts.get(&w.sub_account).copied().unwrap_or_default(),
        );
    }
    let ledger = rows
        .iter()
        .map(|(&account, row)| {
            let position_lots = kind.position_lots(*row);
            let entry_price = match account {
                Account::Worm(id) if position_lots != 0 => b.worms[&id].entry_price(),
                _ => 0,
            };
            let equity = kind.equity(*row, Some(mark)).ok_or(TickRefusal::Overflow)?;
            let collateral = kind
                .view_collateral(*row, Some(mark))
                .ok_or(TickRefusal::Overflow)?;
            Ok((
                account,
                WormAccountView {
                    collateral,
                    position_lots,
                    entry_price,
                    equity,
                    open_orders: counts.get(&account).copied().unwrap_or(0),
                    _pad: 0,
                },
            ))
        })
        .collect::<Result<BTreeMap<_, _>, TickRefusal>>()?;
    let mi = MarketInput {
        market_id: bank.market,
        tick: input.tick_id,
        block_hash: input.block_hash,
        oracle_mark_price: mark_atoms,
        funding_rate_bps: 0,
        initial_margin_bps: input.initial_margin_bps,
        book,
        trades: b.tape,
        ledger,
        max_tick_compute_units: input.max_tick_compute_units,
        fault_limit: b.params.fault_limit,
    };
    let was_active: Vec<u64> = b
        .worms
        .values()
        .filter(|w| w.header.active == 1)
        .map(|w| w.header.worm_id)
        .collect();
    let levels: BTreeMap<Account, u32> = b
        .worms
        .values()
        .map(|w| {
            (
                Account::Worm(w.header.worm_id),
                b.params.levels(w.header.staked_amba),
            )
        })
        .collect();
    let embedding = CoreB {
        kind,
        // A house's bounds are a spot section's (contract 21.4): none on futures, as in CUDA.
        house: m
            .house
            .filter(|_| matches!(kind, Kind::Spot { .. }))
            .map(|h| (account_of(h.account), h.bid_max, h.ask_min)),
        rows: &rows,
        order_capacity: m.order_capacity,
        levels: &levels,
    };
    let result =
        transition_with(&mut registry, &mi, &embedding).map_err(|_| TickRefusal::InvalidInput)?;

    // 4. Registry: headers (breakers, peaks) and committed states.
    let mut tripped = Vec::new();
    for w in b.worms.values_mut() {
        let e = registry.get(w.header.worm_id).unwrap();
        let h: WormHeader = *e.header();
        if was_active.contains(&h.worm_id) && h.active == 0 {
            tripped.push(h.worm_id);
        }
        w.header = h;
        w.state = e.state().to_vec();
        w.faults = e.faults();
    }

    // 5. The book: opening orders survive in place (remaining may shrink); the rest of
    //    them left (cancelled, tripped, modified, filled). Fresh survivors rest after P.
    //    Core B publishes an uncrossed book. A zero-volume batch keeps its trial
    //    cancellations out (spec §7 step 4), so a self-crossing pair or a reduce-only order
    //    offering nothing can survive crossed: the youngest fresh order at either best
    //    level is dropped until the book is uncrossed (an opening book never crosses).
    let rank: BTreeMap<(Account, u64), usize> = result
        .fresh
        .iter()
        .enumerate()
        .map(|(i, &k)| (k, i))
        .collect();
    let mut live: Vec<&Order> = result.book.iter().collect();
    let mut dropped = Vec::new();
    loop {
        let bb = live
            .iter()
            .filter(|o| o.side == Side::Bid)
            .map(|o| o.price)
            .max();
        let ba = live
            .iter()
            .filter(|o| o.side == Side::Ask)
            .map(|o| o.price)
            .min();
        let (Some(bb), Some(ba)) = (bb, ba) else {
            break;
        };
        if bb < ba {
            break;
        }
        let at = live
            .iter()
            .enumerate()
            .filter(|(_, o)| {
                rank.contains_key(&(o.account, o.id))
                    && if o.side == Side::Bid {
                        o.price == bb
                    } else {
                        o.price == ba
                    }
            })
            .max_by_key(|(_, o)| rank[&(o.account, o.id)])
            .map(|(i, _)| i)
            .expect("a crossed book has a fresh order at a best level");
        dropped.push((live[at].account, live[at].id));
        live.remove(at);
    }
    let survivors: BTreeMap<(Account, u64), &Order> =
        live.iter().map(|o| ((o.account, o.id), *o)).collect();
    let fresh: std::collections::BTreeSet<(Account, u64)> = result.fresh.iter().copied().collect();
    let sub_slot: BTreeMap<u64, u32> = b
        .worms
        .values()
        .map(|w| (w.header.worm_id, w.sub_account))
        .collect();
    let slot_of = |a: Account| -> u32 {
        match a {
            Account::Worm(id) => sub_slot[&id],
            Account::Ordinary(bytes) => u32::from_le_bytes(bytes[..4].try_into().unwrap()),
        }
    };
    let mut next_book = Vec::with_capacity(m.book.len());
    for o in &m.book {
        let account = account_of(o.account);
        let id = match account {
            Account::Worm(_) => u64::from(client_at[&o.position].0),
            Account::Ordinary(_) => o.position,
        };
        if fresh.contains(&(account, id)) {
            continue; // modified: it leaves its old place and rests anew after P
        }
        if let Some(s) = survivors.get(&(account, id)) {
            next_book.push(CbOrder {
                remaining: s.size as u32,
                ..*o
            });
        }
    }
    // Fills at the one clearing price.
    let clearing_tick = result
        .clearing_price
        .map(|p| kind.tick_of(p).expect("a clearing price on the grid") as u16);
    let mut fills = Vec::new();
    for f in &result.fills {
        let Fill {
            buyer,
            seller,
            trade,
            ..
        } = f;
        let lots = trade.size;
        let cash = i128::from(lots) * i128::from(trade.price);
        for (account, dl, dc) in [(*buyer, lots, -cash), (*seller, -lots, cash)] {
            let slot = slot_of(account);
            let row = m.accounts.entry(slot).or_default();
            *row = kind.fill(*row, dl, dc).ok_or(TickRefusal::Overflow)?;
            if let Account::Worm(id) = account {
                basis_fill(b.worms.get_mut(&id).unwrap(), dl, trade.price);
            }
        }
        fills.push((slot_of(*buyer), slot_of(*seller), lots as u32));
    }
    // 6. The same event rests every surviving fresh order, in priority order, the j-th at
    //    P + j: at its level's tail, after every order already there.
    m.executed = position;
    let mut placements = Vec::new();
    for &(account, id) in result.fresh.iter().filter(|k| !dropped.contains(k)) {
        let o = survivors[&(account, id)];
        let Account::Worm(worm_id) = account else {
            unreachable!("only worms place fresh orders")
        };
        m.executed += 1;
        placements.push(Placement {
            worm_id,
            client_id: o.client_id,
            side: o.side as u8,
            flags: o.flags,
            tick: kind.tick_of(o.price).expect("a placed price on the grid") as u16,
            size: o.size as u32,
            position: m.executed,
        });
    }
    m.book = next_book;
    // Ownership index: exactly the worms' orders now in the book, the placed ones after the
    // kept (a placement replaces an entry of its client id, as a MODIFY's new order does).
    for w in b.worms.values_mut() {
        w.orders = m
            .book
            .iter()
            .filter(|o| o.account == w.sub_account)
            .map(|o| {
                let (client, flags) = client_at[&o.position];
                (
                    client,
                    Owned {
                        side: o.side,
                        flags,
                        tick: o.tick,
                        position: o.position,
                        remaining: o.remaining,
                    },
                )
            })
            .collect();
    }
    for p in &placements {
        let w = b.worms.get_mut(&p.worm_id).expect("a placing worm");
        m.book.push(CbOrder {
            position: p.position,
            account: w.sub_account,
            side: p.side,
            tick: p.tick,
            remaining: p.size,
        });
        w.orders.insert(
            p.client_id,
            Owned {
                side: p.side,
                flags: p.flags,
                tick: p.tick,
                position: p.position,
                remaining: p.size,
            },
        );
    }
    // Every reserve still funded and every row representable (makers need no check in
    // Core B; this is the published state's invariant).
    for (&slot, row) in &m.accounts {
        let g = agg_of(&m.book, slot);
        if !kind.funds(*row, &g) && sub_of.contains_key(&slot) {
            return Err(TickRefusal::Overflow);
        }
    }
    b.tape = result.trades;
    b.last_tick = input.tick_id;
    b.last_time_ms = input.time_ms;
    b.epoch = epoch;
    let active_after = b.active_count();
    let outcome = TickOutcome {
        position,
        admitted: result.admitted.clone(),
        tripped,
        intent_outcomes: result.intent_outcomes.clone(),
        clearing_tick,
        fills,
        placements,
        dropped_crossing: dropped
            .iter()
            .map(|&(a, id)| match a {
                Account::Worm(w) => (w, id as u32),
                Account::Ordinary(_) => unreachable!("only fresh orders are dropped"),
            })
            .collect(),
        subroot: result.subroot,
        active_after,
    };
    *bank = b;
    *market = m;
    Ok(outcome)
}

/// Apply PAUSE's cancel-all to the market at the control's position.
pub fn cancel_all(market: &mut CbMarket, sub_account: u32) -> usize {
    let before = market.book.len();
    market.book.retain(|o| o.account != sub_account);
    before - market.book.len()
}

/// Spec §2 intent record helpers for tests and vectors.
pub fn place(side: u8, client: u32, tick: u16, size: u32, flags: u8) -> OrderIntent {
    OrderIntent {
        action: 1,
        side,
        flags,
        client_order_id: client,
        price: i64::from(tick) * CO_K,
        size: i64::from(size),
        ..Default::default()
    }
}
pub fn trade_entry(tick: u16, size: i64, side: u8) -> TradeEntry {
    TradeEntry {
        price: i64::from(tick) * CO_K,
        size,
        side,
        _pad: [0; 7],
    }
}
pub fn disposition_code(d: Disposition) -> u8 {
    match d {
        Disposition::Accepted => 0,
        Disposition::Rejected => 1,
        Disposition::DeferredPostOnlyInserted => 2,
        Disposition::DeferredPostOnlyDropped => 3,
    }
}
