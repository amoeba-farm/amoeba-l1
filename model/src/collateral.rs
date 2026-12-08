//! Collateral: the funded ledger of one market
//! (`tensor/release/docs/markets.md`, "Collateral and solvency").
//!
//! The rulebook a later GPU kernel must match: limit orders with their
//! collateral check, cancels, the close, settlement paying out of collateral,
//! deposits and withdrawals, and the cash list that moves collateral between
//! markets. Matching follows `tc.cuh` (`do_limit`, `do_cancel`): price then
//! FIFO, fills at the resting price, self-trades move nothing, a remainder
//! rests unless every order slot is taken.
//!
//! The account's free collateral, in cash units (one cash unit is one fine
//! unit of settlement; `k` of them make a tick), with `T = 1,023`:
//!
//! ```text
//! lock     = T * max(0, -net_lots)
//! bid_gain = T * min(B, max(0, -net_lots)) - SB
//! ask_gain = SA - T * max(0, A - max(0, net_lots))
//! reserve  = max(0, -bid_gain, -ask_gain)
//! free     = collateral - k * (lock + reserve)
//! ```
//!
//! `B`, `SB`, `A`, `SA` are the account's resting bid lots, bid lots times
//! price, ask lots and ask lots times price.
//!
//! [`Variant`] holds deliberately broken rules. They exist only so the tests
//! can show that each one is caught; [`Variant::Correct`] is the rulebook.
use std::collections::{BTreeMap, VecDeque};

use sha2::{Digest, Sha256};

use crate::settle::{Terms, TICKS};

/// The grid's top: the cap of every claim, in ticks.
pub const T: i128 = TICKS as i128 - 1;

pub const BID: u8 = 0;
pub const ASK: u8 = 1;

/// Reasons (`tc.cuh` `Reason`, then the layers above it).
pub const OK: u8 = 0;
pub const BAD_ACCOUNT: u8 = 5;
pub const BAD_SIDE: u8 = 6;
pub const BAD_PRICE: u8 = 7;
pub const BAD_QTY: u8 = 8;
pub const NOT_FOUND: u8 = 9;
pub const NOT_OWNER: u8 = 10;
pub const REMAINDER_DROPPED: u8 = 11;
pub const MARKET_CLOSED: u8 = 14;
/// New: the order, withdrawal or deposit would leave collateral short.
pub const COLLATERAL_SHORT: u8 = 15;

/// Ops of the market's stream. 1 to 4 as today; 8 and 9 are new.
pub const OP_LIMIT: u8 = 1;
pub const OP_CANCEL: u8 = 2;
pub const OP_CLOSE: u8 = 3;
pub const OP_SETTLE: u8 = 4;
pub const OP_DEPOSIT: u8 = 8;
pub const OP_WITHDRAW: u8 = 9;

/// A market's total collateral never exceeds this (cash units), so every
/// row stays in i64 (specification §6.2).
pub const TOTAL_MAX: u64 = 1 << 62;

/// Deliberately broken rules, for the tests that show each is caught.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Correct,
    /// A cancel takes the order's lots out of the aggregates twice.
    DoubleReleaseOnCancel,
    /// A fill leaves the maker's reservation where it was.
    FillKeepsReservation,
    /// The admission check lets the asks' proceeds fund the bids, so an
    /// account quoting both sides reserves less than its worst case.
    NetBothSides,
    /// A withdrawal is checked against the position's lock only.
    WithdrawReserved,
    /// Settlement returns a loser's whole collateral.
    SettleOverpays,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Account {
    pub net_lots: i64,
    /// Cash units held in this market, `>= 0`. A fill of `q` lots at `p`
    /// moves `k * q * p` of it from buyer to seller (it replaces
    /// `cash_ticks`, which is `k` times smaller and moved the same way).
    pub collateral: i64,
    /// Cash units moved out by withdrawals, ever.
    pub sent: u64,
    /// The cash list's outbound total to this market last credited.
    pub received: u64,
    /// Aggregates of the resting orders (not committed: the book gives them).
    pub bid_lots: i128,
    pub bid_cost: i128,
    pub ask_lots: i128,
    pub ask_cost: i128,
}

/// What the position holds in ticks: a short holds the complete set,
/// `T` a lot; a long has paid its price to the seller and holds nothing.
pub fn lock_ticks(net_lots: i64) -> i128 {
    T * i128::from(net_lots).min(0).abs()
}

/// The resting orders' worst further loss in ticks (specification §3.2).
pub fn reserve_ticks(a: &Account) -> i128 {
    let n = i128::from(a.net_lots);
    let bid_gain = T * a.bid_lots.min((-n).max(0)) - a.bid_cost;
    let ask_gain = a.ask_cost - T * (a.ask_lots - n.max(0)).max(0);
    0.max(-bid_gain).max(-ask_gain)
}

/// What [`Variant::NetBothSides`] reserves: the asks' proceeds offset the
/// bids' cost. Wrong: only one side can fill in the worst case, and the
/// proceeds of the side that did not fill do not exist.
fn reserve_ticks_netted(a: &Account) -> i128 {
    let n = i128::from(a.net_lots);
    let bid_gain = T * a.bid_lots.min((-n).max(0)) - a.bid_cost + a.ask_cost;
    let ask_gain = a.ask_cost - T * (a.ask_lots - n.max(0)).max(0);
    0.max(-bid_gain).max(-ask_gain)
}

/// Free collateral in cash units.
pub fn free(a: &Account, k: u64) -> i128 {
    i128::from(a.collateral) - i128::from(k) * (lock_ticks(a.net_lots) + reserve_ticks(a))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Order {
    pub position: u64,
    pub account: u32,
    pub remaining: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Limit {
        account: u32,
        side: u8,
        price: u32,
        qty: u32,
    },
    Cancel {
        account: u32,
        side: u8,
        price: u32,
        target: u64,
    },
    Close,
    Settle {
        value: u64,
    },
    /// Credits `outbound - received`: `outbound` is the cash list's total sent
    /// to this market for this account, read at the position the event names.
    Deposit {
        account: u32,
        outbound: u64,
    },
    Withdraw {
        account: u32,
        amount: u64,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub position: u64,
    pub accepted: bool,
    pub reason: u8,
    pub fills: u32,
    pub filled: u32,
    /// Limit: lots left resting. Cancel: lots removed. Close and settle:
    /// orders removed.
    pub rested: u32,
    /// Limit: sum of qty times price. Deposit and withdraw: the amount.
    /// Close and settle: lots removed.
    pub notional: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Open,
    Closed,
    /// Settled at `s` fine units per long lot.
    Final(u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Market {
    pub terms: Terms,
    /// Order slots (`tc.cuh` `ORDERS`; smaller in tests to reach a full book).
    pub capacity: usize,
    pub phase: Phase,
    /// Events applied: the stream position of the last one.
    pub executed: u64,
    pub accounts: Vec<Account>,
    /// (side, price) to the level's FIFO queue; empty levels are removed.
    pub levels: BTreeMap<(u8, u32), VecDeque<Order>>,
    pub live: usize,
    /// Sum of collateral, kept as a header field.
    pub total: u64,
    pub genesis_total: u64,
    pub deposited: u64,
    pub withdrawn: u64,
    pub variant: Variant,
}

impl Market {
    pub fn new(terms: Terms, accounts: usize, capacity: usize) -> Self {
        Self {
            terms,
            capacity,
            phase: Phase::Open,
            executed: 0,
            accounts: vec![Account::default(); accounts],
            levels: BTreeMap::new(),
            live: 0,
            total: 0,
            genesis_total: 0,
            deposited: 0,
            withdrawn: 0,
            variant: Variant::Correct,
        }
    }

    /// Genesis allocation of collateral (test network).
    pub fn genesis(&mut self, account: usize, amount: u64) {
        assert!(self.executed == 0 && self.total + amount <= TOTAL_MAX);
        self.accounts[account].collateral += amount as i64;
        self.total += amount;
        self.genesis_total += amount;
    }

    pub fn free(&self, account: usize) -> i128 {
        free(&self.accounts[account], self.terms.k)
    }

    fn best(&self, side: u8) -> Option<u32> {
        if side == BID {
            self.levels
                .range((BID, 0)..=(BID, TICKS - 1))
                .next_back()
                .map(|(&(_, p), _)| p)
        } else {
            self.levels
                .range((ASK, 0)..=(ASK, TICKS - 1))
                .next()
                .map(|(&(_, p), _)| p)
        }
    }

    fn add_resting(&mut self, account: u32, side: u8, price: u32, lots: u32, sign: i128) {
        let a = &mut self.accounts[account as usize];
        let (l, c) = (
            sign * i128::from(lots),
            sign * i128::from(lots) * i128::from(price),
        );
        if side == BID {
            a.bid_lots += l;
            a.bid_cost += c;
        } else {
            a.ask_lots += l;
            a.ask_cost += c;
        }
    }

    /// The matching walk of `tc.cuh` `do_limit`, with the aggregates kept.
    fn exec_limit(&mut self, account: u32, side: u8, price: u32, qty: u32, o: &mut Outcome) {
        let opp = side ^ 1;
        let mut remaining = qty;
        while remaining > 0 {
            let Some(best) = self.best(opp) else { break };
            if (side == BID && best > price) || (side == ASK && best < price) {
                break;
            }
            let level = self.levels.get_mut(&(opp, best)).unwrap();
            let maker = level.front_mut().unwrap();
            let take = remaining.min(maker.remaining);
            maker.remaining -= take;
            let (maker_account, emptied) = (maker.account, maker.remaining == 0);
            if emptied {
                level.pop_front();
                if level.is_empty() {
                    self.levels.remove(&(opp, best));
                }
                self.live -= 1;
            }
            if self.variant != Variant::FillKeepsReservation {
                self.add_resting(maker_account, opp, best, take, -1);
            }
            if maker_account != account {
                let lots = if side == BID {
                    i64::from(take)
                } else {
                    -i64::from(take)
                };
                let cash = lots * i64::from(best) * self.terms.k as i64;
                let t = &mut self.accounts[account as usize];
                t.net_lots += lots;
                t.collateral -= cash;
                let m = &mut self.accounts[maker_account as usize];
                m.net_lots -= lots;
                m.collateral += cash;
            }
            remaining -= take;
            o.fills += 1;
            o.filled += take;
            o.notional += u64::from(take) * u64::from(best);
        }
        if remaining == 0 {
            return;
        }
        if self.live == self.capacity {
            o.reason = REMAINDER_DROPPED;
            return;
        }
        self.levels
            .entry((side, price))
            .or_default()
            .push_back(Order {
                position: o.position,
                account,
                remaining,
            });
        self.live += 1;
        self.add_resting(account, side, price, remaining, 1);
        o.rested = remaining;
    }

    fn taker_short(&self, account: usize) -> bool {
        let a = &self.accounts[account];
        let reserve = if self.variant == Variant::NetBothSides {
            reserve_ticks_netted(a)
        } else {
            reserve_ticks(a)
        };
        i128::from(a.collateral) - i128::from(self.terms.k) * (lock_ticks(a.net_lots) + reserve) < 0
    }

    fn empty_book(&mut self) -> (u32, u64) {
        let (mut orders, mut lots) = (0u32, 0u64);
        for q in self.levels.values() {
            for o in q {
                orders += 1;
                lots += u64::from(o.remaining);
            }
        }
        self.levels.clear();
        self.live = 0;
        for a in &mut self.accounts {
            a.bid_lots = 0;
            a.bid_cost = 0;
            a.ask_lots = 0;
            a.ask_cost = 0;
        }
        (orders, lots)
    }

    /// Apply one event at the next stream position.
    pub fn apply(&mut self, e: &Event) -> Outcome {
        self.apply_checked(e, true)
    }

    /// `check = false` admits a limit order without its collateral check: only
    /// for an order the step bound (`step_bound`) has shown passes.
    fn apply_checked(&mut self, e: &Event, check: bool) -> Outcome {
        self.executed += 1;
        let mut o = Outcome {
            position: self.executed,
            accepted: true,
            ..Outcome::default()
        };
        let reason = self.run(e, &mut o, check);
        if reason != OK {
            o = Outcome {
                position: self.executed,
                accepted: false,
                reason,
                ..Outcome::default()
            };
        }
        o
    }

    fn valid_account(&self, account: u32) -> bool {
        (account as usize) < self.accounts.len()
    }

    fn run(&mut self, e: &Event, o: &mut Outcome, check: bool) -> u8 {
        match *e {
            Event::Limit {
                account,
                side,
                price,
                qty,
            } => {
                if !self.valid_account(account) {
                    return BAD_ACCOUNT;
                }
                if side > ASK {
                    return BAD_SIDE;
                }
                if price >= TICKS {
                    return BAD_PRICE;
                }
                if qty == 0 {
                    return BAD_QTY;
                }
                if self.phase != Phase::Open {
                    return MARKET_CLOSED;
                }
                if !check {
                    self.exec_limit(account, side, price, qty, o);
                    return OK;
                }
                let mut after = self.clone();
                after.exec_limit(account, side, price, qty, o);
                if after.taker_short(account as usize) {
                    return COLLATERAL_SHORT;
                }
                *self = after;
                OK
            }
            Event::Cancel {
                account,
                side,
                price,
                target,
            } => {
                if !self.valid_account(account) {
                    return BAD_ACCOUNT;
                }
                if side > ASK {
                    return BAD_SIDE;
                }
                if price >= TICKS {
                    return BAD_PRICE;
                }
                if self.phase != Phase::Open {
                    return MARKET_CLOSED;
                }
                let Some(level) = self.levels.get_mut(&(side, price)) else {
                    return NOT_FOUND;
                };
                let Some(i) = level.iter().position(|x| x.position == target) else {
                    return NOT_FOUND;
                };
                if level[i].account != account {
                    return NOT_OWNER;
                }
                let order = level.remove(i).unwrap();
                if level.is_empty() {
                    self.levels.remove(&(side, price));
                }
                self.live -= 1;
                self.add_resting(account, side, price, order.remaining, -1);
                if self.variant == Variant::DoubleReleaseOnCancel {
                    self.add_resting(account, side, price, order.remaining, -1);
                }
                o.rested = order.remaining;
                OK
            }
            Event::Close => {
                if self.phase != Phase::Open {
                    return MARKET_CLOSED;
                }
                let (orders, lots) = self.empty_book();
                self.phase = Phase::Closed;
                o.rested = orders;
                o.notional = lots;
                OK
            }
            Event::Settle { value } => {
                if matches!(self.phase, Phase::Final(_)) {
                    return MARKET_CLOSED;
                }
                let (orders, lots) = self.empty_book();
                let s = self.terms.per_lot(value);
                for a in &mut self.accounts {
                    let mut payout =
                        i128::from(a.collateral) + i128::from(a.net_lots) * i128::from(s);
                    if self.variant == Variant::SettleOverpays {
                        // The loser's lock is never consumed.
                        payout = payout.max(i128::from(a.collateral));
                    }
                    a.collateral = payout as i64;
                    a.net_lots = 0;
                }
                if self.variant == Variant::SettleOverpays {
                    self.total = self.accounts.iter().map(|a| a.collateral as u64).sum();
                }
                self.phase = Phase::Final(s);
                o.rested = orders;
                o.notional = lots;
                OK
            }
            Event::Deposit { account, outbound } => {
                if !self.valid_account(account) {
                    return BAD_ACCOUNT;
                }
                if self.phase != Phase::Open {
                    return MARKET_CLOSED;
                }
                let a = self.accounts[account as usize];
                let credit = outbound.saturating_sub(a.received);
                if u128::from(self.total) + u128::from(credit) > u128::from(TOTAL_MAX) {
                    return COLLATERAL_SHORT;
                }
                let a = &mut self.accounts[account as usize];
                a.received = a.received.max(outbound);
                a.collateral += credit as i64;
                self.total += credit;
                self.deposited += credit;
                o.notional = credit;
                OK
            }
            Event::Withdraw { account, amount } => {
                if !self.valid_account(account) {
                    return BAD_ACCOUNT;
                }
                if amount == 0 {
                    return BAD_QTY;
                }
                let a = self.accounts[account as usize];
                let room = if self.variant == Variant::WithdrawReserved {
                    i128::from(a.collateral) - i128::from(self.terms.k) * lock_ticks(a.net_lots)
                } else {
                    free(&a, self.terms.k)
                };
                if i128::from(amount) > room {
                    return COLLATERAL_SHORT;
                }
                let a = &mut self.accounts[account as usize];
                a.collateral -= amount as i64;
                a.sent += amount;
                self.total -= amount;
                self.withdrawn += amount;
                o.notional = amount;
                OK
            }
        }
    }

    /// One step of events, as a parallel lane would run it (specification
    /// §5): each account's limit orders, in arrival order, carry a bound on
    /// what they can take from its free collateral; the orders before the
    /// first one whose running bound exceeds its free collateral at the
    /// step's start are admitted without a check (`cut`), and the rest run
    /// with the exact check. Returns the outcomes and the cut.
    pub fn step(&mut self, events: &[Event]) -> (Vec<Outcome>, usize) {
        let cut = step_cut(self, events);
        let out = events
            .iter()
            .enumerate()
            .map(|(i, e)| self.apply_checked(e, i >= cut))
            .collect();
        (out, cut)
    }

    /// A broken step for the tests: each account's orders are decided in
    /// reverse arrival order (latest first), then applied in stream order
    /// with those decisions.
    pub fn step_reverse_admission(&mut self, events: &[Event]) -> Vec<Outcome> {
        let mut admit = vec![true; events.len()];
        let mut probe = self.clone();
        for i in (0..events.len()).rev() {
            if let Event::Limit { .. } = events[i] {
                let mut p = probe.clone();
                p.executed = self.executed + i as u64;
                let o = p.apply(&events[i]);
                admit[i] = o.reason != COLLATERAL_SHORT;
                if admit[i] {
                    probe = p;
                }
            }
        }
        events
            .iter()
            .enumerate()
            .map(|(i, e)| {
                if admit[i] {
                    self.apply_checked(e, false)
                } else {
                    self.executed += 1;
                    Outcome {
                        position: self.executed,
                        reason: COLLATERAL_SHORT,
                        ..Outcome::default()
                    }
                }
            })
            .collect()
    }

    /// The canonical committed bytes: every row (32 bytes), the book (bids
    /// then asks, price ascending, FIFO: position u64, account u32, remaining
    /// u32), the phase (u8, then `s` u64), the total (u64).
    pub fn state_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        for a in &self.accounts {
            b.extend(a.net_lots.to_le_bytes());
            b.extend(a.collateral.to_le_bytes());
            b.extend(a.sent.to_le_bytes());
            b.extend(a.received.to_le_bytes());
        }
        for ((_, _), q) in &self.levels {
            for o in q {
                b.extend(o.position.to_le_bytes());
                b.extend(o.account.to_le_bytes());
                b.extend(o.remaining.to_le_bytes());
            }
        }
        let (tag, s) = match self.phase {
            Phase::Open => (0u8, 0u64),
            Phase::Closed => (1, 0),
            Phase::Final(s) => (2, s),
        };
        b.push(tag);
        b.extend(s.to_le_bytes());
        b.extend(self.total.to_le_bytes());
        b
    }

    pub fn state_hash(&self) -> [u8; 32] {
        Sha256::digest(self.state_bytes()).into()
    }

    /// Every invariant of the specification, computed from scratch with the
    /// correct rules whatever the variant: the aggregates equal the book's,
    /// I1 (no negative free collateral), I2 (conservation), and the book's
    /// own shape. Returns the first violation.
    pub fn check(&self) -> Result<(), String> {
        let mut agg = vec![[0i128; 4]; self.accounts.len()];
        let mut live = 0;
        for (&(side, price), q) in &self.levels {
            if q.is_empty() {
                return Err("empty level kept".into());
            }
            for o in q {
                live += 1;
                let g = &mut agg[o.account as usize];
                let i = if side == BID { 0 } else { 2 };
                g[i] += i128::from(o.remaining);
                g[i + 1] += i128::from(o.remaining) * i128::from(price);
            }
        }
        if live != self.live || live > self.capacity {
            return Err("live count".into());
        }
        if let (Some(b), Some(a)) = (self.best(BID), self.best(ASK)) {
            if b >= a {
                return Err("book crossed".into());
            }
        }
        let (mut lots, mut coll) = (0i128, 0i128);
        for (i, a) in self.accounts.iter().enumerate() {
            if [a.bid_lots, a.bid_cost, a.ask_lots, a.ask_cost] != agg[i] {
                return Err(format!("account {i}: aggregates differ from the book"));
            }
            let true_free = free(a, self.terms.k);
            if true_free < 0 {
                return Err(format!("account {i}: free collateral {true_free} < 0"));
            }
            if a.collateral < 0 {
                return Err(format!("account {i}: negative collateral"));
            }
            lots += i128::from(a.net_lots);
            coll += i128::from(a.collateral);
        }
        if lots != 0 {
            return Err("lots do not sum to zero".into());
        }
        let expect = i128::from(self.genesis_total) + i128::from(self.deposited)
            - i128::from(self.withdrawn);
        if coll != expect || coll != i128::from(self.total) {
            return Err(format!("conservation: held {coll}, expected {expect}"));
        }
        if coll > i128::from(TOTAL_MAX) {
            return Err("total above the bound".into());
        }
        Ok(())
    }
}

/// The most one limit order can lower its account's free collateral, in
/// cash units: `k * q * p` for a buy, `k * q * (T - p)` for a sell
/// (specification §5.1). 0 for every other event.
pub fn order_bound(e: &Event, k: u64) -> i128 {
    match *e {
        Event::Limit {
            side, price, qty, ..
        } if side <= ASK && price < TICKS => {
            let per = if side == BID {
                i128::from(price)
            } else {
                T - i128::from(price)
            };
            i128::from(k) * i128::from(qty) * per
        }
        _ => 0,
    }
}

/// The first event of the step that needs the exact check: the first limit
/// order whose account's running bound (in arrival order) exceeds its free
/// collateral at the step's start, or the first event that could lower free
/// collateral in another way (a withdrawal; settlement ends trading anyway).
/// `events.len()` when none does.
pub fn step_cut(m: &Market, events: &[Event]) -> usize {
    let mut used: BTreeMap<u32, i128> = BTreeMap::new();
    for (i, e) in events.iter().enumerate() {
        match *e {
            Event::Limit { account, .. } => {
                if (account as usize) >= m.accounts.len() {
                    continue;
                }
                let u = used.entry(account).or_insert(0);
                *u += order_bound(e, m.terms.k);
                if *u > m.free(account as usize) {
                    return i;
                }
            }
            Event::Withdraw { .. } | Event::Settle { .. } | Event::Close => return i,
            Event::Cancel { .. } | Event::Deposit { .. } => {}
        }
    }
    events.len()
}

/// The worst further loss of an account's resting orders, in ticks, by
/// enumerating every combination of lots that could fill (small books
/// only): the definition `reserve_ticks` must equal.
pub fn reserve_by_enumeration(net_lots: i64, orders: &[(u8, u32, u32)]) -> i128 {
    fn rec(i: usize, orders: &[(u8, u32, u32)], n: i128, cash: i128, n0: i128, worst: &mut i128) {
        if i == orders.len() {
            let f = cash + T * (n.min(0) - n0.min(0));
            *worst = (*worst).min(f);
            return;
        }
        let (side, price, qty) = orders[i];
        for x in 0..=i128::from(qty) {
            let (dn, dc) = if side == BID {
                (x, -x * i128::from(price))
            } else {
                (-x, x * i128::from(price))
            };
            rec(i + 1, orders, n + dn, cash + dc, n0, worst);
        }
    }
    let n0 = i128::from(net_lots);
    let mut worst = 0;
    rec(0, orders, n0, 0, n0, &mut worst);
    -worst
}

/// The cash list's side of moving collateral (specification §4.1): each
/// account's cash outside markets, what it has sent to each market and
/// collected from each. Credits are differences of totals that only grow.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CashList {
    pub test_faucet: bool,
    pub cash: BTreeMap<u32, u64>,
    /// (account, market) to the total sent to that market.
    pub outbound: BTreeMap<(u32, u32), u64>,
    /// (account, market) to the market's `sent` last collected.
    pub collected: BTreeMap<(u32, u32), u64>,
}

impl CashList {
    /// Test network only: refused unless genesis set `test_faucet`.
    pub fn faucet(&mut self, account: u32, amount: u64) -> Result<(), &'static str> {
        if !self.test_faucet {
            return Err("faucet: not a test network");
        }
        *self.cash.entry(account).or_default() += amount;
        Ok(())
    }

    /// Credits what the market's committed `sent`, read at a position the
    /// event names, adds to what was already collected.
    pub fn collect(&mut self, account: u32, market: u32, sent_at_position: u64) -> u64 {
        let c = self.collected.entry((account, market)).or_default();
        let credit = sent_at_position.saturating_sub(*c);
        *c = (*c).max(sent_at_position);
        *self.cash.entry(account).or_default() += credit;
        credit
    }

    pub fn send(&mut self, account: u32, market: u32, amount: u64) -> Result<(), &'static str> {
        let cash = self.cash.entry(account).or_default();
        if *cash < amount {
            return Err("send: not enough cash");
        }
        *cash -= amount;
        *self.outbound.entry((account, market)).or_default() += amount;
        Ok(())
    }

    pub fn outbound(&self, account: u32, market: u32) -> u64 {
        self.outbound.get(&(account, market)).copied().unwrap_or(0)
    }
}

/// A deterministic generator for the vectors and the property tests
/// (splitmix64).
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// A random event for a market with `accounts` accounts, around `mid`, with
/// cancels of orders that were placed (by position) and the odd withdrawal
/// and deposit. Used by the vectors and the property tests.
pub fn random_event(r: &mut Rng, m: &Market, mid: u32) -> Event {
    let n = m.accounts.len() as u64;
    let account = r.below(n) as u32;
    match r.below(20) {
        0..=11 => {
            let side = r.below(2) as u8;
            let spread = r.below(40) as i64 - 20;
            let price = (i64::from(mid) + spread).clamp(0, i64::from(TICKS) - 1) as u32;
            let big = r.below(8) == 0;
            let qty = 1 + r.below(if big { 400 } else { 30 }) as u32;
            Event::Limit {
                account,
                side,
                price,
                qty,
            }
        }
        12..=16 => {
            let resting: Vec<_> = m
                .levels
                .iter()
                .flat_map(|(&(s, p), q)| q.iter().map(move |o| (s, p, *o)))
                .collect();
            if resting.is_empty() {
                return Event::Cancel {
                    account,
                    side: 0,
                    price: mid,
                    target: 1,
                };
            }
            let (side, price, o) = resting[r.below(resting.len() as u64) as usize];
            let account = if r.below(10) == 0 { account } else { o.account };
            Event::Cancel {
                account,
                side,
                price,
                target: o.position,
            }
        }
        17 | 18 => {
            let free = m.free(account as usize).max(0) as u64;
            let amount = if r.below(2) == 0 {
                free.max(1)
            } else {
                1 + r.below(free / 2 + m.terms.k * 100)
            };
            Event::Withdraw { account, amount }
        }
        _ => {
            let a = m.accounts[account as usize];
            Event::Deposit {
                account,
                outbound: a.received + r.below(m.terms.k * 20_000),
            }
        }
    }
}

// ---- Vectors ---------------------------------------------------------------

fn event_text(e: &Event) -> String {
    match *e {
        Event::Limit {
            account,
            side,
            price,
            qty,
        } => format!("limit {account} {side} {price} {qty}"),
        Event::Cancel {
            account,
            side,
            price,
            target,
        } => format!("cancel {account} {side} {price} {target}"),
        Event::Close => "close".into(),
        Event::Settle { value } => format!("settle {value}"),
        Event::Deposit { account, outbound } => format!("deposit {account} {outbound}"),
        Event::Withdraw { account, amount } => format!("withdraw {account} {amount}"),
    }
}

fn outcome_text(o: &Outcome) -> String {
    format!(
        "{} {} {} {} {} {}",
        u8::from(!o.accepted),
        o.reason,
        o.fills,
        o.filled,
        o.rested,
        o.notional
    )
}

/// One vector case: the market's shape, genesis, and its events.
pub struct Case {
    pub name: &'static str,
    pub accounts: usize,
    pub capacity: usize,
    pub genesis: Vec<(usize, u64)>,
    pub events: Vec<Event>,
}

fn lim(account: u32, side: u8, price: u32, qty: u32) -> Event {
    Event::Limit {
        account,
        side,
        price,
        qty,
    }
}

fn canc(account: u32, side: u8, price: u32, target: u64) -> Event {
    Event::Cancel {
        account,
        side,
        price,
        target,
    }
}

/// The terms every vector uses: RAMX's derived terms (`k = 2,000`).
pub fn vector_terms() -> Terms {
    let mut product = [0u8; 32];
    product[..4].copy_from_slice(b"RAMX");
    Terms::derived(product, 1_800_000_000)
}

pub fn cases() -> Vec<Case> {
    let k = vector_terms().k;
    let mut v = vec![
        // A buy at 500 needs 500 ticks; a sell at 500 needs 523.
        Case {
            name: "exact-cover",
            accounts: 4,
            capacity: 16,
            genesis: vec![(0, 500 * k), (1, 523 * k), (2, 499 * k), (3, 522 * k)],
            events: vec![
                lim(2, BID, 500, 1),
                lim(0, BID, 500, 1),
                lim(3, ASK, 500, 1),
                lim(1, ASK, 500, 1),
                Event::Withdraw {
                    account: 0,
                    amount: 1,
                },
                Event::Withdraw {
                    account: 2,
                    amount: 499 * k,
                },
            ],
        },
        // Quoting both sides reserves the larger side only; a third order
        // that would need more is refused; a cancel frees it.
        Case {
            name: "both-sides",
            accounts: 3,
            capacity: 16,
            genesis: vec![(0, 600 * k), (1, 100_000 * k)],
            events: vec![
                lim(0, BID, 400, 1),
                lim(0, ASK, 600, 1),
                lim(0, BID, 300, 1),
                canc(0, BID, 400, 1),
                lim(0, BID, 300, 1),
                lim(1, BID, 600, 1),
                lim(1, ASK, 300, 1),
                Event::Withdraw {
                    account: 0,
                    amount: 1,
                },
            ],
        },
        // A long backs its asks (inventory); selling more than it holds is
        // funded by the proceeds.
        Case {
            name: "inventory",
            accounts: 3,
            capacity: 16,
            genesis: vec![(0, 2_500 * k), (1, 1_000_000 * k)],
            events: vec![
                lim(1, ASK, 500, 5),
                lim(0, BID, 500, 5),
                lim(0, ASK, 600, 7),
                lim(1, BID, 600, 7),
                Event::Withdraw {
                    account: 0,
                    amount: 2_154 * k + 1,
                },
                Event::Withdraw {
                    account: 0,
                    amount: 2_154 * k,
                },
            ],
        },
        // Partial fills, a self-trade, a full book (remainder dropped), a
        // cancel by a stranger, a cancel of a filled order.
        Case {
            name: "walk",
            accounts: 4,
            capacity: 3,
            genesis: vec![(0, 50_000 * k), (1, 50_000 * k), (2, 50_000 * k)],
            events: vec![
                lim(0, ASK, 510, 10),
                lim(1, ASK, 505, 4),
                lim(2, ASK, 520, 6),
                lim(1, BID, 400, 3),
                lim(0, BID, 512, 20),
                canc(1, ASK, 520, 3),
                canc(2, ASK, 520, 3),
                canc(1, ASK, 505, 2),
                lim(1, BID, 520, 6),
                lim(3, BID, 0, 50),
                lim(3, ASK, 1023, 50),
                lim(3, ASK, 1022, 1),
            ],
        },
        // Settlement at the floor, the cap and inside: payouts sum to the
        // total; withdraw everything after.
        Case {
            name: "settle-inside",
            accounts: 3,
            capacity: 16,
            genesis: vec![(0, 10_000 * k), (1, 10_000 * k), (2, 7)],
            events: vec![
                lim(0, BID, 300, 10),
                lim(1, ASK, 290, 4),
                lim(1, ASK, 300, 6),
                lim(0, BID, 200, 3),
                Event::Close,
                lim(0, BID, 200, 3),
                Event::Settle { value: 77_777_777 },
                Event::Deposit {
                    account: 0,
                    outbound: 5,
                },
                Event::Withdraw {
                    account: 1,
                    amount: 1,
                },
                Event::Settle { value: 1 },
            ],
        },
        Case {
            name: "settle-cap",
            accounts: 2,
            capacity: 16,
            genesis: vec![(0, 400 * k * 3), (1, 623 * k * 3)],
            events: vec![
                lim(1, ASK, 400, 3),
                lim(0, BID, 400, 3),
                Event::Settle {
                    value: u64::MAX / 2,
                },
            ],
        },
        // Deposits: a repeated or stale read credits nothing twice.
        Case {
            name: "deposits",
            accounts: 2,
            capacity: 16,
            genesis: vec![],
            events: vec![
                lim(0, BID, 10, 1),
                Event::Deposit {
                    account: 0,
                    outbound: 10 * k,
                },
                Event::Deposit {
                    account: 0,
                    outbound: 10 * k,
                },
                Event::Deposit {
                    account: 0,
                    outbound: 3,
                },
                lim(0, BID, 10, 1),
                Event::Deposit {
                    account: 1,
                    outbound: TOTAL_MAX,
                },
                Event::Withdraw {
                    account: 0,
                    amount: 0,
                },
            ],
        },
    ];
    // Random streams around three prices.
    for (name, seed, mid) in [
        ("random-a", 11u64, 500u32),
        ("random-b", 12, 30),
        ("random-c", 13, 990),
    ] {
        let mut r = Rng(seed);
        let accounts = 6;
        let genesis: Vec<(usize, u64)> = (0..accounts)
            .map(|a| (a, k * (r.below(30_000) + 100)))
            .collect();
        let mut m = Market::new(vector_terms(), accounts, 24);
        for &(a, x) in &genesis {
            m.genesis(a, x);
        }
        let mut events = Vec::new();
        for _ in 0..400 {
            let e = random_event(&mut r, &m, mid);
            m.apply(&e);
            events.push(e);
        }
        events.push(Event::Settle {
            value: u64::from(mid) * 200_000 + 123_457,
        });
        v.push(Case {
            name,
            accounts,
            capacity: 24,
            genesis,
            events,
        });
    }
    v
}

/// The vector file `vectors/collateral-v1.txt`. Per case: its shape and
/// genesis, then each event with its outcome (`status reason fills filled
/// rested notional`), then every account's final row with its aggregates and
/// free collateral, and the hash of `state_bytes`.
pub fn vectors() -> String {
    let terms = vector_terms();
    let mut s = String::from(
        "# Collateral rulebook vectors v1 (tensor/release/docs/markets.md).\n\
         # terms: k value_per_tick lo_value. ev: event | status reason fills filled rested notional.\n\
         # row: account net_lots collateral sent received B SB A SA free.\n",
    );
    s += &format!(
        "terms {} {} {}\n",
        terms.k, terms.value_per_tick, terms.lo_value
    );
    for c in cases() {
        let mut m = Market::new(terms, c.accounts, c.capacity);
        s += &format!("case {} {} {}\n", c.name, c.accounts, c.capacity);
        for &(a, x) in &c.genesis {
            m.genesis(a, x);
            s += &format!("genesis {a} {x}\n");
        }
        for e in &c.events {
            let o = m.apply(e);
            s += &format!("ev {} | {}\n", event_text(e), outcome_text(&o));
        }
        for (i, a) in m.accounts.iter().enumerate() {
            s += &format!(
                "row {i} {} {} {} {} {} {} {} {} {}\n",
                a.net_lots,
                a.collateral,
                a.sent,
                a.received,
                a.bid_lots,
                a.bid_cost,
                a.ask_lots,
                a.ask_cost,
                m.free(i)
            );
        }
        let h: String = m.state_hash().iter().map(|b| format!("{b:02x}")).collect();
        s += &format!("end {h}\n");
    }
    s
}

// ---- The runtime demo's expected rows ----

/// The runtime's normal demo with collateral (`runtime/runtime.cu`
/// `tc_runtime_demo`): account 0 offers 1 lot at 10, account 1 bids 1 lot at
/// 10, `rounds` times each (in whatever order they commit: the rows do not
/// depend on it), then close and settle at `value` with lo_value 700,000,
/// value_per_tick 1,000 and k 2,000 (the runner's `--settle-terms
/// 700000,1000,2000`). Genesis collateral `g0`, `g1`. Returns the rows after
/// the trades and after settlement, and the refusals per account.
pub struct RuntimeDemo {
    pub before_close: Vec<Account>,
    pub settled: Vec<Account>,
    pub live_before_close: usize,
    pub refused: [u32; 2],
    pub s: u64,
}

pub fn runtime_terms() -> Terms {
    let mut t = vector_terms();
    t.lo_value = 700_000;
    t.value_per_tick = 1_000;
    t.k = 2_000;
    t
}

pub fn runtime_demo(rounds: u32, g0: u64, g1: u64, value: u64) -> RuntimeDemo {
    runtime_demo_terms(rounds, g0, g1, value, runtime_terms())
}

/// [`runtime_demo`] under other market terms (the runner's `--settle-terms`;
/// the reference profile's `--terms collateral` gives lo_value 0,
/// value_per_tick 200,000, k 2,000). The trades are in ticks, so the rows
/// before the close depend on `k` only.
pub fn runtime_demo_terms(rounds: u32, g0: u64, g1: u64, value: u64, terms: Terms) -> RuntimeDemo {
    let mut m = Market::new(terms, crate::settle::ACCOUNTS, 4096);
    m.genesis(0, g0);
    m.genesis(1, g1);
    let mut refused = [0u32; 2];
    for _ in 0..rounds {
        for (account, side) in [(0u32, ASK), (1u32, BID)] {
            let o = m.apply(&Event::Limit {
                account,
                side,
                price: 10,
                qty: 1,
            });
            if !o.accepted {
                assert_eq!(o.reason, COLLATERAL_SHORT);
                refused[account as usize] += 1;
            }
        }
        m.check().expect("invariants");
    }
    let before_close = m.accounts.clone();
    let live_before_close = m.live;
    assert!(m.apply(&Event::Close).accepted);
    let o = m.apply(&Event::Settle { value });
    assert!(o.accepted);
    m.check().expect("invariants after settlement");
    RuntimeDemo {
        before_close,
        settled: m.accounts.clone(),
        live_before_close,
        refused,
        s: m.terms.per_lot(value),
    }
}

/// The settled rows as the chain commits them: 32 bytes an account
/// (net_lots, collateral, sent, received, little-endian), every account.
pub fn row_bytes(rows: &[Account]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.len() * 32);
    for a in rows {
        out.extend_from_slice(&a.net_lots.to_le_bytes());
        out.extend_from_slice(&a.collateral.to_le_bytes());
        out.extend_from_slice(&a.sent.to_le_bytes());
        out.extend_from_slice(&a.received.to_le_bytes());
    }
    out
}

/// The cases of `vectors/collateral-runtime-v1.txt`: funded (both accounts
/// 10^12) and account 0 under-funded (1,000,000: below one lot's lock less
/// its proceeds, 2,026,000), at 2 and 100 rounds (the 6- and 202-order runs).
pub fn runtime_vectors() -> String {
    let mut s = String::new();
    for (name, g0, g1) in [
        ("funded", 1_000_000_000_000u64, 1_000_000_000_000u64),
        ("short0", 1_000_000u64, 1_000_000_000_000u64),
    ] {
        for rounds in [2u32, 100] {
            s += &runtime_case(name, rounds, g0, g1, 712_345, runtime_terms());
        }
    }
    s
}

/// One case of `vectors/collateral-runtime-v1.txt`'s format (the runner's
/// `collateral_expected` reads it) for any value and terms:
/// `tensor-collateral-demo` writes it for a run whose settle value or terms
/// are not the vector file's.
pub fn runtime_case(name: &str, rounds: u32, g0: u64, g1: u64, value: u64, terms: Terms) -> String {
    let mut s = String::new();
    let d = runtime_demo_terms(rounds, g0, g1, value, terms);
    s += &format!(
        "case {name} rounds={rounds} g0={g0} g1={g1} value={value} terms={},{},{} s={}\n",
        terms.lo_value, terms.value_per_tick, terms.k, d.s
    );
    s += &format!(
        "refused {} {} live_before_close {}\n",
        d.refused[0], d.refused[1], d.live_before_close
    );
    for (tag, rows) in [("pre", &d.before_close), ("post", &d.settled)] {
        for (a, r) in rows.iter().enumerate().take(2) {
            s += &format!(
                "{tag} {a} {} {} {} {}\n",
                r.net_lots, r.collateral, r.sent, r.received
            );
        }
    }
    s += &format!(
        "settled_rows_sha256 {:x}\n",
        Sha256::digest(row_bytes(&d.settled))
    );
    s
}

/// The demo's requests by stream (`runtime/runtime.cu` `make_demo_request`
/// with `tc_runtime_demo_cash`): account 0's asks (1 lot at 10, `rounds`
/// times), account 1's bids (1 lot at 10, `rounds` times), and the cash
/// requests (a deposit of outbound total `deposit` for account 0, a withdraw
/// of `withdraw` from account 1; 0: none). Each stream keeps its own order on
/// the chain (session nonces of one account in the order the client signed
/// them); the streams interleave in whatever order the network gives, and the
/// cash requests (root nonces, a stream of their own each) may land anywhere
/// among the trades.
pub fn runtime_demo_streams(rounds: u32, deposit: u64, withdraw: u64) -> Vec<Vec<Event>> {
    let lim = |account: u32, side: u8| Event::Limit {
        account,
        side,
        price: 10,
        qty: 1,
    };
    let mut streams = vec![
        (0..rounds).map(|_| lim(0, ASK)).collect::<Vec<_>>(),
        (0..rounds).map(|_| lim(1, BID)).collect(),
    ];
    if deposit != 0 {
        streams.push(vec![Event::Deposit {
            account: 0,
            outbound: deposit,
        }]);
    }
    if withdraw != 0 {
        streams.push(vec![Event::Withdraw {
            account: 1,
            amount: withdraw,
        }]);
    }
    streams
}

/// The order the v1 demo and the v2 vectors use: the cash requests first, then
/// round by round account 0's ask and account 1's bid.
pub fn runtime_demo_canonical(rounds: u32, deposit: u64, withdraw: u64) -> Vec<Event> {
    let s = runtime_demo_streams(rounds, deposit, withdraw);
    let mut out: Vec<Event> = s[2..].iter().flatten().copied().collect();
    for (ask, bid) in s[0].iter().zip(&s[1]).take(rounds as usize) {
        out.push(*ask);
        out.push(*bid);
    }
    out
}

/// A random interleaving of `streams` that keeps each stream's own order.
pub fn interleave(streams: &[Vec<Event>], r: &mut Rng) -> Vec<Event> {
    let mut at = vec![0usize; streams.len()];
    let total: usize = streams.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    while out.len() < total {
        // Weighted by what is left, so every interleaving is possible.
        let left: Vec<usize> = streams.iter().zip(&at).map(|(s, &i)| s.len() - i).collect();
        let mut pick = r.below(left.iter().sum::<usize>() as u64) as usize;
        let mut k = 0;
        while pick >= left[k] {
            pick -= left[k];
            k += 1;
        }
        out.push(streams[k][at[k]]);
        at[k] += 1;
    }
    out
}

/// The demo's outcome for a v2 case: as [`RuntimeDemo`], plus the cash
/// requests' outcomes (credit taken by the deposit, amount taken by the
/// withdraw; 0 for none or refused) and the cash refusals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeDemoV2 {
    pub before_close: Vec<Account>,
    pub settled: Vec<Account>,
    pub live_before_close: usize,
    pub refused: [u32; 2],
    pub deposited: u64,
    pub withdrawn: u64,
    pub cash_refused: u32,
    pub s: u64,
}

/// Runs the demo's requests in the order given (genesis `g0`, `g1`), then
/// close and settle at `value` (terms of [`runtime_terms`]).
pub fn runtime_demo_ordered(events: &[Event], g0: u64, g1: u64, value: u64) -> RuntimeDemoV2 {
    let mut m = Market::new(runtime_terms(), crate::settle::ACCOUNTS, 4096);
    m.genesis(0, g0);
    m.genesis(1, g1);
    let (mut refused, mut deposited, mut withdrawn, mut cash_refused) = ([0u32; 2], 0, 0, 0);
    for e in events {
        let o = m.apply(e);
        match *e {
            Event::Limit { account, .. } => {
                if !o.accepted {
                    assert_eq!(o.reason, COLLATERAL_SHORT);
                    refused[account as usize] += 1;
                }
            }
            Event::Deposit { .. } if o.accepted => deposited += o.notional,
            Event::Withdraw { .. } if o.accepted => withdrawn += o.notional,
            _ => cash_refused += 1,
        }
        m.check().expect("invariants");
    }
    let before_close = m.accounts.clone();
    let live_before_close = m.live;
    assert!(m.apply(&Event::Close).accepted);
    assert!(m.apply(&Event::Settle { value }).accepted);
    m.check().expect("invariants after settlement");
    RuntimeDemoV2 {
        before_close,
        settled: m.accounts.clone(),
        live_before_close,
        refused,
        deposited,
        withdrawn,
        cash_refused,
        s: m.terms.per_lot(value),
    }
}

/// [`runtime_demo_ordered`] in the canonical order.
pub fn runtime_demo_v2(
    rounds: u32,
    g0: u64,
    g1: u64,
    value: u64,
    deposit: u64,
    withdraw: u64,
) -> RuntimeDemoV2 {
    runtime_demo_ordered(
        &runtime_demo_canonical(rounds, deposit, withdraw),
        g0,
        g1,
        value,
    )
}

/// One ask's bound, `k * q * (T - p)` for 1 lot at 10: 2,026,000 cash units.
pub const RUNTIME_ASK_BOUND: u64 = 2_000 * (1023 - 10);
/// near0's genesis for account 0: three asks' bound and 1,000,000 more, so
/// three asks are admitted (in any order: each takes exactly one bound of free
/// collateral, resting or filled) and every later one is refused.
pub const NEAR0_G0: u64 = 3 * RUNTIME_ASK_BOUND + 1_000_000;
/// The cash case's amounts: account 0's deposit (the cash list's outbound
/// total; credit = total - received = all of it) and account 1's withdraw.
pub const CASH_DEPOSIT: u64 = 5_000_000;
pub const CASH_WITHDRAW: u64 = 3_000_000;

/// The v2 cases: (name, g0, g1, faucet, deposit, withdraw).
pub fn runtime_cases_v2() -> Vec<(&'static str, u64, u64, u32, u64, u64)> {
    vec![
        ("near0", NEAR0_G0, 1_000_000_000_000, 0, 0, 0),
        (
            "cash",
            1_000_000_000_000,
            1_000_000_000_000,
            1,
            CASH_DEPOSIT,
            CASH_WITHDRAW,
        ),
    ]
}

/// The cases of `vectors/collateral-runtime-v2.txt`, in v1's line format; the
/// case line also names the faucet flag and the cash amounts.
pub fn runtime_vectors_v2() -> String {
    use sha2::{Digest, Sha256};
    let mut s = String::new();
    for (name, g0, g1, faucet, deposit, withdraw) in runtime_cases_v2() {
        for rounds in [2u32, 100] {
            let d = runtime_demo_v2(rounds, g0, g1, 712_345, deposit, withdraw);
            s += &format!("case {name} rounds={rounds} g0={g0} g1={g1} faucet={faucet} deposit={deposit} withdraw={withdraw} value=712345 terms=700000,1000,2000 s={}\n", d.s);
            s += &format!(
                "refused {} {} live_before_close {}\n",
                d.refused[0], d.refused[1], d.live_before_close
            );
            for (tag, rows) in [("pre", &d.before_close), ("post", &d.settled)] {
                for (a, r) in rows.iter().enumerate().take(2) {
                    s += &format!(
                        "{tag} {a} {} {} {} {}\n",
                        r.net_lots, r.collateral, r.sent, r.received
                    );
                }
            }
            s += &format!(
                "settled_rows_sha256 {:x}\n",
                Sha256::digest(row_bytes(&d.settled))
            );
        }
    }
    s
}
