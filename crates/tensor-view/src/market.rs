//! A port of the provisional market rules of `kernels/tc.cuh` (`apply_event`,
//! `do_limit`, `do_cancel`, `validate`, `preflight_limit`), used ONLY to
//! re-derive, after the fact and for display, what certified events did: the
//! chain stores hashes of fills and outcomes, not the fills themselves. It is
//! not a reference matcher and nothing on the chain reads it.
//!
//! Kept to the GPU's structure on purpose (slot free list, per-level FIFO
//! lists, best-price cursors), so that the same events give the same book.
//!
//! A market opened with Worm VM v2 (`crate::worm`) is a funded Core B market
//! (`TC_COLLATERAL`, which `TC_WORM_VM` needs): a taker must pass `co_admits`
//! (free collateral after the walk, `tc.cuh`; the sums come from the book,
//! the arithmetic is `tensor_worm_vm::coreb::market::co_free`), a fill moves
//! `k x q x p` (`CO_K` = 2,000 quote atoms per tick and lot) of collateral, and
//! a `Balance`'s `cash_ticks` holds the row's collateral in quote atoms.
use tensor_worm_vm::coreb::{
    market::{co_free, Agg, CbMarket, CbOrder},
    registry::{Funded, CO_K},
};

pub const TICKS: u32 = 1024;
pub const ORDERS: u32 = 4096;
pub const ACCOUNTS: u32 = 1024;
pub const NIL: u32 = u32::MAX;
pub const OP_LIMIT: u8 = 1;
pub const OP_CANCEL: u8 = 2;
pub const BID: u8 = 0;
pub const ASK: u8 = 1;

/// Reason codes (tc.cuh `Reason`).
pub mod reason {
    pub const OK: u8 = 0;
    pub const BAD_VERSION: u8 = 1;
    pub const BAD_FORMAT: u8 = 2;
    pub const BAD_MARKET: u8 = 3;
    pub const UNKNOWN_OP: u8 = 4;
    pub const BAD_ACCOUNT: u8 = 5;
    pub const BAD_SIDE: u8 = 6;
    pub const BAD_PRICE: u8 = 7;
    pub const BAD_QTY: u8 = 8;
    pub const NOT_FOUND: u8 = 9;
    pub const NOT_OWNER: u8 = 10;
    pub const REMAINDER_DROPPED: u8 = 11;
    pub const ARITHMETIC_OVERFLOW: u8 = 12;
    /// Funded markets only: the taker's free collateral would go negative.
    pub const COLLATERAL_SHORT: u8 = 15;
    pub fn name(r: u8) -> &'static str {
        if r == COLLATERAL_SHORT {
            return "COLLATERAL_SHORT";
        }
        [
            "OK",
            "BAD_VERSION",
            "BAD_FORMAT",
            "BAD_MARKET",
            "UNKNOWN_OP",
            "BAD_ACCOUNT",
            "BAD_SIDE",
            "BAD_PRICE",
            "BAD_QTY",
            "NOT_FOUND",
            "NOT_OWNER",
            "REMAINDER_DROPPED",
            "ARITHMETIC_OVERFLOW",
        ]
        .get(r as usize)
        .copied()
        .unwrap_or("?")
    }
}

/// The 64-byte trade row (tc.cuh `TxVector`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tx {
    pub version: u8,
    pub op: u8,
    pub side: u8,
    pub flags: u8,
    pub market: u32,
    pub account: u32,
    pub price: u32,
    pub qty: u32,
    pub pad: u32,
    pub nonce: u64,
    pub target: u64,
    pub reserved: [u64; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Balance {
    pub net_lots: i64,
    /// Cash in ticks; on a funded market the row's collateral in quote atoms.
    pub cash_ticks: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub maker_position: u64,
    pub maker_account: u32,
    pub price: u32,
    pub qty: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub position: u64,
    pub rejected: bool,
    pub reason: u8,
    pub filled: u32,
    pub rested: u32,
    pub notional: u64,
    pub fills: Vec<Fill>,
}

#[derive(Clone, Copy, Debug)]
pub struct Order {
    pub position: u64,
    pub account: u32,
    pub remaining: u32,
    next: u32,
    prev: u32,
    /// Display only (not GPU state): the lots it was placed with.
    pub placed: u32,
}

#[derive(Clone, Copy, Debug)]
struct Level {
    head: u32,
    tail: u32,
}

#[derive(Clone)]
pub struct Market {
    pub market: u32,
    pub executed: u64,
    free_head: u32,
    pub live: u32,
    pub best_bid: u32,
    pub best_ask: u32,
    levels: Vec<[Level; 2]>,
    orders: Vec<Order>,
    pub accounts: Vec<Balance>,
    /// A funded Core B market (`co_admits`, collateral fills).
    pub funded: bool,
}

/// One resting order, for display.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resting {
    pub side: u8,
    pub price: u32,
    pub position: u64,
    pub account: u32,
    pub remaining: u32,
    pub placed: u32,
}

fn checked_add(a: i64, b: i64) -> Option<i64> {
    a.checked_add(b)
}

impl Market {
    pub fn new(market: u32) -> Market {
        let orders = (0..ORDERS)
            .map(|i| Order {
                position: 0,
                account: 0,
                remaining: 0,
                prev: NIL,
                next: if i + 1 < ORDERS { i + 1 } else { NIL },
                placed: 0,
            })
            .collect();
        Market {
            market,
            executed: 0,
            free_head: 0,
            live: 0,
            best_bid: NIL,
            best_ask: NIL,
            levels: vec![
                [Level {
                    head: NIL,
                    tail: NIL
                }; 2];
                TICKS as usize
            ],
            orders,
            accounts: vec![Balance::default(); ACCOUNTS as usize],
            funded: false,
        }
    }

    /// A funded Core B market (see the module's notes).
    pub fn funded(market: u32) -> Market {
        Market {
            funded: true,
            ..Market::new(market)
        }
    }

    fn level(&mut self, side: u8, price: u32) -> &mut Level {
        &mut self.levels[price as usize][side as usize]
    }

    fn refresh_best(&mut self, side: u8) {
        if side == BID {
            let mut p = self.best_bid;
            while p != NIL && self.levels[p as usize][BID as usize].head == NIL {
                p = if p == 0 { NIL } else { p - 1 };
            }
            self.best_bid = p;
        } else {
            let mut p = self.best_ask;
            while p != NIL && self.levels[p as usize][ASK as usize].head == NIL {
                p = if p + 1 == TICKS { NIL } else { p + 1 };
            }
            self.best_ask = p;
        }
    }

    fn unlink(&mut self, side: u8, price: u32, slot: u32) {
        let o = self.orders[slot as usize];
        if o.prev != NIL {
            self.orders[o.prev as usize].next = o.next;
        } else {
            self.level(side, price).head = o.next;
        }
        if o.next != NIL {
            self.orders[o.next as usize].prev = o.prev;
        } else {
            self.level(side, price).tail = o.prev;
        }
        self.orders[slot as usize].next = self.free_head;
        self.free_head = slot;
        self.live -= 1;
        if self.level(side, price).head == NIL {
            self.refresh_best(side);
        }
    }

    /// `preflight_limit`: would every fill's balance change be representable?
    fn preflight(&self, tx: &Tx) -> bool {
        let opp = tx.side ^ 1;
        let mut remaining = tx.qty;
        let mut price = if opp == ASK {
            self.best_ask
        } else {
            self.best_bid
        };
        let mut projected: Vec<(u32, Balance)> = Vec::new();
        let mut project = |accounts: &Vec<Balance>, account: u32, lots: i64, cash: i64| -> bool {
            let i = match projected.iter().position(|(a, _)| *a == account) {
                Some(i) => i,
                None => {
                    projected.push((account, accounts[account as usize]));
                    projected.len() - 1
                }
            };
            let b = projected[i].1;
            match (
                checked_add(b.net_lots, lots),
                checked_add(b.cash_ticks, cash),
            ) {
                (Some(n), Some(c)) => {
                    projected[i].1 = Balance {
                        net_lots: n,
                        cash_ticks: c,
                    };
                    true
                }
                _ => false,
            }
        };
        while remaining > 0
            && price != NIL
            && (if tx.side == BID {
                price <= tx.price
            } else {
                price >= tx.price
            })
        {
            let mut slot = self.levels[price as usize][opp as usize].head;
            while slot != NIL && remaining > 0 {
                let order = &self.orders[slot as usize];
                let take = remaining.min(order.remaining);
                if order.account != tx.account {
                    let lots = if tx.side == BID {
                        take as i64
                    } else {
                        -(take as i64)
                    };
                    let cash = lots * price as i64;
                    if !project(&self.accounts, tx.account, lots, -cash)
                        || !project(&self.accounts, order.account, -lots, cash)
                    {
                        return false;
                    }
                }
                remaining -= take;
                slot = order.next;
            }
            price = if opp == ASK {
                if price + 1 == TICKS {
                    NIL
                } else {
                    price + 1
                }
            } else if price == 0 {
                NIL
            } else {
                price - 1
            };
        }
        true
    }

    /// The resting sums of one account's orders (`tc.cuh` CoAgg, recomputed
    /// from the book: `co_rebuild` for one account).
    fn agg(&self, account: u32) -> Agg {
        let mut g = Agg::default();
        for r in self.resting().iter().filter(|r| r.account == account) {
            g.add(r.side, i128::from(r.remaining), i128::from(r.price));
        }
        g
    }

    /// `co_admits`: the taker's after-state, read-only. What the walk would
    /// fill (self-trades included) and whether the remainder could rest;
    /// OK, COLLATERAL_SHORT, or ARITHMETIC_OVERFLOW outside i64.
    fn co_admits(&self, tx: &Tx) -> u8 {
        let opp = tx.side ^ 1;
        let (mut remaining, mut freed) = (tx.qty, 0u32);
        let mut price = if opp == ASK {
            self.best_ask
        } else {
            self.best_bid
        };
        let (mut dl, mut dc) = (0i128, 0i128);
        let (mut self_lots, mut self_cost) = (0i128, 0i128);
        while remaining > 0
            && price != NIL
            && (if tx.side == BID {
                price <= tx.price
            } else {
                price >= tx.price
            })
        {
            let mut slot = self.levels[price as usize][opp as usize].head;
            while slot != NIL && remaining > 0 {
                let o = &self.orders[slot as usize];
                let take = remaining.min(o.remaining);
                if o.account == tx.account {
                    self_lots += i128::from(take);
                    self_cost += i128::from(take) * i128::from(price);
                } else {
                    let lots = if tx.side == BID {
                        i128::from(take)
                    } else {
                        -i128::from(take)
                    };
                    dl += lots;
                    dc -= lots * i128::from(price) * i128::from(CO_K);
                }
                if take == o.remaining {
                    freed += 1;
                }
                remaining -= take;
                slot = o.next;
            }
            price = if opp == ASK {
                if price + 1 == TICKS {
                    NIL
                } else {
                    price + 1
                }
            } else if price == 0 {
                NIL
            } else {
                price - 1
            };
        }
        let mut g = self.agg(tx.account);
        if opp == BID {
            g.bid_lots -= self_lots;
            g.bid_cost -= self_cost;
        } else {
            g.ask_lots -= self_lots;
            g.ask_cost -= self_cost;
        }
        if remaining > 0 && self.live - freed < ORDERS {
            g.add(tx.side, i128::from(remaining), i128::from(tx.price));
        }
        let a = self.accounts[tx.account as usize];
        let (n, c) = (i128::from(a.net_lots) + dl, i128::from(a.cash_ticks) + dc);
        let (Ok(n), Ok(c)) = (i64::try_from(n), i64::try_from(c)) else {
            return reason::ARITHMETIC_OVERFLOW;
        };
        if co_free(n, c, &g) >= 0 {
            reason::OK
        } else {
            reason::COLLATERAL_SHORT
        }
    }

    fn limit(&mut self, tx: &Tx, o: &mut Outcome) -> u8 {
        if self.funded {
            let admitted = self.co_admits(tx);
            if admitted != reason::OK {
                return admitted;
            }
        } else if !self.preflight(tx) {
            return reason::ARITHMETIC_OVERFLOW;
        }
        let (side, opp) = (tx.side, tx.side ^ 1);
        let mut remaining = tx.qty;
        while remaining > 0 {
            let best = if opp == ASK {
                self.best_ask
            } else {
                self.best_bid
            };
            if best == NIL
                || (if side == BID {
                    best > tx.price
                } else {
                    best < tx.price
                })
            {
                break;
            }
            let slot = self.levels[best as usize][opp as usize].head;
            let maker = self.orders[slot as usize];
            let take = remaining.min(maker.remaining);
            o.fills.push(Fill {
                maker_position: maker.position,
                maker_account: maker.account,
                price: best,
                qty: take,
            });
            let lots = if side == BID {
                take as i64
            } else {
                -(take as i64)
            };
            let cash = lots * best as i64 * if self.funded { CO_K } else { 1 };
            if maker.account != tx.account {
                let t = &mut self.accounts[tx.account as usize];
                t.net_lots += lots;
                t.cash_ticks -= cash;
                let m = &mut self.accounts[maker.account as usize];
                m.net_lots -= lots;
                m.cash_ticks += cash;
            }
            self.orders[slot as usize].remaining -= take;
            remaining -= take;
            o.filled += take;
            o.notional += take as u64 * best as u64;
            if self.orders[slot as usize].remaining == 0 {
                self.unlink(opp, best, slot);
            }
        }
        if remaining == 0 {
            return reason::OK;
        }
        if self.free_head == NIL {
            o.reason = reason::REMAINDER_DROPPED;
            return reason::OK;
        }
        let slot = self.free_head;
        self.free_head = self.orders[slot as usize].next;
        let tail = self.levels[tx.price as usize][side as usize].tail;
        self.orders[slot as usize] = Order {
            position: self.executed,
            account: tx.account,
            remaining,
            next: NIL,
            prev: tail,
            placed: remaining,
        };
        if tail != NIL {
            self.orders[tail as usize].next = slot;
        } else {
            self.level(side, tx.price).head = slot;
        }
        self.level(side, tx.price).tail = slot;
        self.live += 1;
        o.rested = remaining;
        if side == BID {
            if self.best_bid == NIL || tx.price > self.best_bid {
                self.best_bid = tx.price;
            }
        } else if self.best_ask == NIL || tx.price < self.best_ask {
            self.best_ask = tx.price;
        }
        reason::OK
    }

    fn cancel(&mut self, tx: &Tx, o: &mut Outcome) -> u8 {
        let mut slot = self.levels[tx.price as usize][tx.side as usize].head;
        while slot != NIL && self.orders[slot as usize].position != tx.target {
            slot = self.orders[slot as usize].next;
        }
        if slot == NIL {
            return reason::NOT_FOUND;
        }
        if self.orders[slot as usize].account != tx.account {
            return reason::NOT_OWNER;
        }
        o.rested = self.orders[slot as usize].remaining;
        self.unlink(tx.side, tx.price, slot);
        reason::OK
    }

    fn validate(&self, tx: &Tx) -> u8 {
        if tx.version != 0 {
            return reason::BAD_VERSION;
        }
        if tx.flags != 0 || tx.pad != 0 || tx.reserved.iter().any(|&r| r != 0) {
            return reason::BAD_FORMAT;
        }
        if tx.market != self.market {
            return reason::BAD_MARKET;
        }
        if tx.op != OP_LIMIT && tx.op != OP_CANCEL {
            return reason::UNKNOWN_OP;
        }
        if tx.account >= ACCOUNTS {
            return reason::BAD_ACCOUNT;
        }
        if tx.side > ASK {
            return reason::BAD_SIDE;
        }
        if tx.price >= TICKS {
            return reason::BAD_PRICE;
        }
        if tx.op == OP_LIMIT && tx.qty == 0 {
            return reason::BAD_QTY;
        }
        reason::OK
    }

    /// `apply_event`: one event takes the next position, rejected or not.
    pub fn apply(&mut self, tx: &Tx) -> Outcome {
        self.executed += 1;
        let mut o = Outcome {
            position: self.executed,
            ..Default::default()
        };
        let mut r = self.validate(tx);
        if r == reason::OK {
            r = if tx.op == OP_LIMIT {
                self.limit(tx, &mut o)
            } else {
                self.cancel(tx, &mut o)
            };
        }
        if r != reason::OK {
            // A rejection changes nothing: preflight runs before any change,
            // and validate/cancel failures touch nothing.
            o.rejected = true;
            o.reason = r;
            o.fills.clear();
            o.filled = 0;
            o.notional = 0;
            o.rested = 0;
        }
        o
    }

    /// An account's funded row (`WormVmMarket::row`): zero past the accounts.
    pub fn row(&self, account: u32) -> Funded {
        self.accounts
            .get(account as usize)
            .map_or(Funded::default(), |b| Funded {
                net_lots: b.net_lots,
                collateral: b.cash_ticks,
            })
    }

    /// This market as the v2 reference's tick adapter holds it
    /// (`coreb::market::CbMarket`): every resting order and every row that is
    /// not zero; the order pool's size is the capacity.
    pub fn cb_market(&self) -> CbMarket {
        CbMarket {
            market: self.market,
            executed: self.executed,
            accounts: self
                .accounts
                .iter()
                .enumerate()
                .filter(|(_, b)| **b != Balance::default())
                .map(|(a, _)| (a as u32, self.row(a as u32)))
                .collect(),
            book: self
                .resting()
                .into_iter()
                .map(|r| CbOrder {
                    position: r.position,
                    account: r.account,
                    side: r.side,
                    tick: r.price as u16,
                    remaining: r.remaining,
                })
                .collect(),
            order_capacity: ORDERS as usize,
            house: None,
        }
    }

    fn slot_of(&self, side: u8, price: u32, position: u64) -> Option<u32> {
        let mut slot = self.levels.get(price as usize)?[side as usize].head;
        while slot != NIL {
            if self.orders[slot as usize].position == position {
                return Some(slot);
            }
            slot = self.orders[slot as usize].next;
        }
        None
    }

    /// Rest an order at the tail of its level, as `do_limit` rests a remainder
    /// (`WormVmMarket::append`). False when the pool is full.
    fn append(&mut self, c: &CbOrder) -> bool {
        let price = u32::from(c.tick);
        if self.free_head == NIL || c.side > ASK || price >= TICKS || c.account >= ACCOUNTS {
            return false;
        }
        let slot = self.free_head;
        self.free_head = self.orders[slot as usize].next;
        let tail = self.levels[price as usize][c.side as usize].tail;
        self.orders[slot as usize] = Order {
            position: c.position,
            account: c.account,
            remaining: c.remaining,
            next: NIL,
            prev: tail,
            placed: c.remaining,
        };
        if tail != NIL {
            self.orders[tail as usize].next = slot;
        } else {
            self.level(c.side, price).head = slot;
        }
        self.level(c.side, price).tail = slot;
        self.live += 1;
        if c.side == BID {
            if self.best_bid == NIL || price > self.best_bid {
                self.best_bid = price;
            }
        } else if self.best_ask == NIL || price < self.best_ask {
            self.best_ask = price;
        }
        true
    }

    /// Write what the v2 reference did to `before` (this market's
    /// `cb_market`) into this market, as the sink's market view does: orders
    /// gone are unlinked, shrunk ones keep their place, new ones (ascending
    /// position) rest at their level's tail; changed rows and `executed`.
    pub fn take_cb(&mut self, before: &CbMarket, after: &CbMarket) -> Result<(), String> {
        let now: std::collections::BTreeMap<u64, &CbOrder> =
            after.book.iter().map(|o| (o.position, o)).collect();
        let was: std::collections::BTreeMap<u64, &CbOrder> =
            before.book.iter().map(|o| (o.position, o)).collect();
        for o in &before.book {
            let price = u32::from(o.tick);
            let Some(slot) = self.slot_of(o.side, price, o.position) else {
                return Err(format!(
                    "order at position {} is not in the book",
                    o.position
                ));
            };
            match now.get(&o.position) {
                None => self.unlink(o.side, price, slot),
                Some(n) if (n.account, n.side, n.tick) != (o.account, o.side, o.tick) => {
                    return Err(format!("order at position {} moved", o.position));
                }
                Some(n) if n.remaining == 0 => self.unlink(o.side, price, slot),
                Some(n) => self.orders[slot as usize].remaining = n.remaining,
            }
        }
        for (_, o) in now.iter().filter(|(p, _)| !was.contains_key(p)) {
            if !self.append(o) {
                return Err(format!("no free order slot for position {}", o.position));
            }
        }
        for (&a, r) in &after.accounts {
            let Some(b) = self.accounts.get_mut(a as usize) else {
                return Err(format!("account {a} is past the market's accounts"));
            };
            b.net_lots = r.net_lots;
            b.cash_ticks = r.collateral;
        }
        self.executed = after.executed;
        Ok(())
    }

    /// Resting orders: per side, best price first, FIFO within a price.
    pub fn resting(&self) -> Vec<Resting> {
        let mut out = Vec::new();
        for side in [BID, ASK] {
            let prices: Vec<u32> = if side == BID {
                (0..TICKS).rev().collect()
            } else {
                (0..TICKS).collect()
            };
            for p in prices {
                let mut slot = self.levels[p as usize][side as usize].head;
                while slot != NIL {
                    let o = &self.orders[slot as usize];
                    out.push(Resting {
                        side,
                        price: p,
                        position: o.position,
                        account: o.account,
                        remaining: o.remaining,
                        placed: o.placed,
                    });
                    slot = o.next;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    //! Expected values worked out by hand from tc.cuh, not from this port.
    use super::*;

    fn limit(account: u32, side: u8, price: u32, qty: u32) -> Tx {
        Tx {
            op: OP_LIMIT,
            side,
            market: 1,
            account,
            price,
            qty,
            ..Default::default()
        }
    }
    fn cancel(account: u32, side: u8, price: u32, target: u64) -> Tx {
        Tx {
            op: OP_CANCEL,
            side,
            market: 1,
            account,
            price,
            target,
            ..Default::default()
        }
    }
    fn bal(m: &Market, a: u32) -> (i64, i64) {
        let b = m.accounts[a as usize];
        (b.net_lots, b.cash_ticks)
    }

    #[test]
    fn rests_when_nothing_crosses() {
        let mut m = Market::new(1);
        let o = m.apply(&limit(0, ASK, 10, 3));
        assert_eq!(
            (o.position, o.rejected, o.rested, o.filled),
            (1, false, 3, 0)
        );
        let o = m.apply(&limit(1, BID, 9, 2));
        assert_eq!((o.position, o.rested), (2, 2));
        assert_eq!((m.live, m.best_ask, m.best_bid), (2, 10, 9));
        assert_eq!(bal(&m, 0), (0, 0));
    }

    #[test]
    fn crossing_fills_at_the_makers_price() {
        let mut m = Market::new(1);
        m.apply(&limit(0, ASK, 10, 1)); // position 1
        let o = m.apply(&limit(1, BID, 12, 1)); // buys at 10, not 12
        assert_eq!(
            o.fills,
            vec![Fill {
                maker_position: 1,
                maker_account: 0,
                price: 10,
                qty: 1
            }]
        );
        assert_eq!((o.filled, o.notional, o.rested), (1, 10, 0));
        assert_eq!(bal(&m, 1), (1, -10));
        assert_eq!(bal(&m, 0), (-1, 10));
        assert_eq!(m.live, 0);
        assert_eq!(m.best_ask, NIL);
    }

    #[test]
    fn partial_fills_walk_prices_and_rest_the_remainder() {
        let mut m = Market::new(1);
        m.apply(&limit(0, ASK, 10, 2)); // 1
        m.apply(&limit(0, ASK, 11, 2)); // 2
        m.apply(&limit(0, ASK, 13, 5)); // 3
                                        // Buy 5 up to 11: 2 @ 10, 2 @ 11, then 1 rests as a bid at 11.
        let o = m.apply(&limit(1, BID, 11, 5));
        assert_eq!(o.fills.len(), 2);
        assert_eq!((o.filled, o.notional, o.rested), (4, 2 * 10 + 2 * 11, 1));
        assert_eq!(bal(&m, 1), (4, -42));
        assert_eq!(bal(&m, 0), (-4, 42));
        assert_eq!((m.best_bid, m.best_ask, m.live), (11, 13, 2));
        // A partial fill of a maker leaves it at its place with fewer lots.
        let o = m.apply(&limit(1, BID, 13, 2)); // 5
        assert_eq!(
            o.fills,
            vec![Fill {
                maker_position: 3,
                maker_account: 0,
                price: 13,
                qty: 2
            }]
        );
        let r = m.resting();
        assert!(r.contains(&Resting {
            side: ASK,
            price: 13,
            position: 3,
            account: 0,
            remaining: 3,
            placed: 5
        }));
    }

    #[test]
    fn fifo_within_a_level() {
        let mut m = Market::new(1);
        m.apply(&limit(0, BID, 5, 1)); // 1
        m.apply(&limit(1, BID, 5, 1)); // 2
        m.apply(&limit(0, BID, 5, 1)); // 3
        let o = m.apply(&limit(1, ASK, 5, 2));
        let makers: Vec<u64> = o.fills.iter().map(|f| f.maker_position).collect();
        assert_eq!(makers, vec![1, 2]);
        // account 1 sold 1 to account 0 and 1 to itself (a self-trade: no change)
        assert_eq!(bal(&m, 0), (1, -5));
        assert_eq!(bal(&m, 1), (-1, 5));
        assert_eq!(
            m.resting().iter().map(|r| r.position).collect::<Vec<_>>(),
            vec![3]
        );
    }

    #[test]
    fn cancel_by_target_and_its_refusals() {
        let mut m = Market::new(1);
        m.apply(&limit(0, BID, 5, 3)); // 1
        m.apply(&limit(0, BID, 5, 4)); // 2
                                       // wrong owner
        let o = m.apply(&cancel(1, BID, 5, 2));
        assert_eq!(
            (o.position, o.rejected, o.reason),
            (3, true, reason::NOT_OWNER)
        );
        // wrong price: not found (the cancel names side and price)
        let o = m.apply(&cancel(0, BID, 6, 2));
        assert_eq!(o.reason, reason::NOT_FOUND);
        let o = m.apply(&cancel(0, BID, 5, 2));
        assert_eq!((o.rejected, o.rested, o.position), (false, 4, 5));
        assert_eq!(m.live, 1);
        // a filled order is gone: cancelling it is NOT_FOUND
        m.apply(&limit(1, ASK, 5, 3)); // 6: fills order 1 whole
        let o = m.apply(&cancel(0, BID, 5, 1));
        assert_eq!(
            (o.rejected, o.reason, o.position),
            (true, reason::NOT_FOUND, 7)
        );
        // absent position
        let o = m.apply(&cancel(0, ASK, 5, 99));
        assert_eq!(o.reason, reason::NOT_FOUND);
        assert_eq!(m.executed, 8);
        assert_eq!(m.live, 0);
        assert_eq!(m.best_bid, NIL);
    }

    #[test]
    fn self_trade_moves_no_balance() {
        let mut m = Market::new(1);
        m.apply(&limit(0, ASK, 10, 1));
        let o = m.apply(&limit(0, BID, 10, 1));
        assert_eq!((o.filled, o.fills.len()), (1, 1));
        assert_eq!(bal(&m, 0), (0, 0));
        assert_eq!(m.live, 0);
    }

    #[test]
    fn overflow_rejects_the_whole_event_before_any_change() {
        let mut m = Market::new(1);
        m.accounts[1].cash_ticks = i64::MIN + 15; // buying 2 @ 10 debits 20
        m.apply(&limit(0, ASK, 10, 1)); // 1
        m.apply(&limit(0, ASK, 10, 1)); // 2
                                        // First fill: cash -10 (fits, MIN+5); second: -10 more overflows.
        let o = m.apply(&limit(1, BID, 10, 2));
        assert_eq!(
            (o.rejected, o.reason, o.position),
            (true, reason::ARITHMETIC_OVERFLOW, 3)
        );
        assert!(o.fills.is_empty());
        assert_eq!(m.live, 2);
        assert_eq!(bal(&m, 0), (0, 0));
        assert_eq!(m.accounts[1].cash_ticks, i64::MIN + 15);
        // one lot still fits
        let o = m.apply(&limit(1, BID, 10, 1));
        assert!(!o.rejected);
        assert_eq!(m.accounts[1].cash_ticks, i64::MIN + 5);
    }

    #[test]
    fn validation_reasons_take_a_position() {
        let mut m = Market::new(1);
        assert_eq!(m.apply(&limit(0, BID, 1024, 1)).reason, reason::BAD_PRICE);
        assert_eq!(m.apply(&limit(0, BID, 5, 0)).reason, reason::BAD_QTY);
        assert_eq!(m.apply(&limit(0, 2, 5, 1)).reason, reason::BAD_SIDE);
        assert_eq!(
            m.apply(&Tx {
                market: 2,
                ..limit(0, BID, 5, 1)
            })
            .reason,
            reason::BAD_MARKET
        );
        assert_eq!(
            m.apply(&Tx {
                op: 3,
                ..limit(0, BID, 5, 1)
            })
            .reason,
            reason::UNKNOWN_OP
        );
        assert_eq!(m.executed, 5);
    }

    #[test]
    fn a_full_pool_drops_the_remainder_but_keeps_the_fills() {
        let mut m = Market::new(1);
        for _ in 0..ORDERS {
            assert_eq!(m.apply(&limit(0, BID, 3, 1)).rested, 1);
        }
        assert_eq!(m.live, ORDERS);
        // No slot: a non-crossing order is accepted with nothing resting.
        let o = m.apply(&limit(1, ASK, 9, 2));
        assert_eq!(
            (o.rejected, o.reason, o.rested, o.filled),
            (false, reason::REMAINDER_DROPPED, 0, 0)
        );
        // Selling 2 at 3 fills the two oldest bids (positions 1 and 2) and frees their slots.
        let o = m.apply(&limit(1, ASK, 3, 2));
        assert_eq!((o.reason, o.filled, o.rested), (reason::OK, 2, 0));
        assert_eq!(
            o.fills.iter().map(|f| f.maker_position).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(m.live, ORDERS - 2);
        // Now a remainder rests again.
        let o = m.apply(&limit(1, ASK, 9, 1));
        assert_eq!(
            (o.reason, o.rested, o.position),
            (reason::OK, 1, ORDERS as u64 + 3)
        );
        assert_eq!(m.live, ORDERS - 1);
        assert_eq!(bal(&m, 1), (-2, 6));
    }
}
