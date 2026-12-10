//! One certified market tick. The embedding marks the funded ledger before calling
//! this transition and settles the returned ordered fills before the next tick.
use crate::{
    abi::*,
    hash,
    vm::{self, Execution},
    Error, Hash,
};
use std::collections::{BTreeMap, BTreeSet};
mod auction;
use auction::{clear, stage};

pub const POST_ONLY: u8 = 1;
pub const IOC: u8 = 2;
pub const REDUCE_ONLY: u8 = 4;
#[derive(Clone, Debug)]
pub struct Entry {
    market: u32,
    upload: Upload,
    state: Vec<u8>,
    /// Consecutive faulted invocations (`MarketInput::fault_limit`).
    faults: u32,
}
impl Entry {
    pub fn header(&self) -> &WormHeader {
        self.upload.header()
    }
    pub fn state(&self) -> &[u8] {
        &self.state
    }
    pub fn faults(&self) -> u32 {
        self.faults
    }
}
#[derive(Clone, Debug, Default)]
pub struct Registry {
    entries: BTreeMap<u64, Entry>,
}
impl Registry {
    pub fn get(&self, id: u64) -> Option<&Entry> {
        self.entries.get(&id)
    }
    /// Carry an entry's consecutive-fault count from the enclosing registry.
    pub fn set_faults(&mut self, id: u64, faults: u32) {
        if let Some(e) = self.entries.get_mut(&id) {
            e.faults = faults;
        }
    }
    /// Ownership, recorded stake and opening equity come from the authenticated ledger.
    pub fn register(
        &mut self,
        market: u32,
        image: &[u8],
        owner: [u8; 32],
        stake: u64,
        equity: i64,
    ) -> Result<(), Error> {
        let upload = Upload::decode(image)?;
        let h = upload.header();
        if h.owner_account != owner || h.staked_amba != stake || h.peak_equity != equity {
            return Err("registration disagrees with ledger");
        }
        let state = vec![0; h.state_len as usize];
        self.insert(market, upload, state)
    }
    /// Import one entry from an authenticated committed parent, including inactive worms.
    pub fn restore(&mut self, market: u32, image: &[u8], state: &[u8]) -> Result<(), Error> {
        let upload = Upload::decode(image)?;
        if state.len() != upload.header.state_len as usize {
            return Err("committed state length differs from header");
        }
        self.insert(market, upload, state.to_vec())
    }
    fn insert(&mut self, market: u32, upload: Upload, state: Vec<u8>) -> Result<(), Error> {
        use std::collections::btree_map::Entry::Vacant;
        let Vacant(slot) = self.entries.entry(upload.header.worm_id) else {
            return Err("duplicate worm id");
        };
        slot.insert(Entry {
            market,
            upload,
            state,
            faults: 0,
        });
        Ok(())
    }
    pub fn subroot(&self, market: u32) -> Hash {
        let mut nodes: Vec<Hash> = self
            .entries
            .values()
            .filter(|e| e.market == market && e.header().active == 1)
            .map(|e| state_leaf(e.header(), &e.state))
            .collect();
        let count = (nodes.len() as u64).to_le_bytes();
        while nodes.len() > 1 {
            nodes = nodes
                .chunks(2)
                .map(|p| hash(&[ROOT, &[1], &p[0], p.get(1).unwrap_or(&p[0])]))
                .collect();
        }
        hash(&[ROOT, &[2], &count, nodes.first().unwrap_or(&[0; 32])])
    }
}
const ROOT: &[u8] = b"amoeba/tensor/worm-root/v2";
pub fn state_leaf(h: &WormHeader, state: &[u8]) -> Hash {
    hash(&[b"amoeba/tensor/worm-state/v2", &h.to_bytes(), state])
}
pub fn tie_key(block_hash: &Hash, id: u64, idx: u32) -> Hash {
    hash(&[
        b"amoeba/tensor/worm-tie/v1",
        block_hash,
        &id.to_le_bytes(),
        &idx.to_le_bytes(),
    ])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Account {
    Ordinary([u8; 32]),
    Worm(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Opening(u64),
    Fresh(Hash, u64, u32),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Order {
    pub account: Account,
    pub id: u64,
    pub client_id: u32,
    pub side: Side,
    pub flags: u8,
    pub price: i64,
    pub size: i64,
    pub priority: Priority,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fill {
    pub buyer: Account,
    pub bid_id: u64,
    pub seller: Account,
    pub ask_id: u64,
    pub trade: TradeEntry,
}
#[derive(Clone, Debug)]
pub struct MarketInput {
    pub market_id: u32,
    pub tick: u64,
    pub block_hash: Hash,
    pub oracle_mark_price: i64,
    pub funding_rate_bps: i64,
    pub initial_margin_bps: u16,
    pub book: Vec<Order>,
    pub trades: [TradeEntry; 8],
    pub ledger: BTreeMap<Account, WormAccountView>,
    pub max_tick_compute_units: u64,
    /// An enclosing market's penalty (not spec §7): this many consecutive faulted
    /// invocations set the worm inactive and cancel its orders before clearing, like a
    /// tripped breaker; 0 for none.
    pub fault_limit: u32,
}
impl Default for MarketInput {
    fn default() -> Self {
        Self {
            market_id: 0,
            tick: 0,
            block_hash: [0; 32],
            oracle_mark_price: 0,
            funding_rate_bps: 0,
            initial_margin_bps: 10_000,
            book: Vec::new(),
            trades: Default::default(),
            ledger: BTreeMap::new(),
            max_tick_compute_units: 0,
            fault_limit: 0,
        }
    }
}

impl BookLevel {
    // Every remaining order has a positive whole-lot size.
    fn add_order(&mut self, size: i64) -> Result<(), Error> {
        *self = Self {
            size: self
                .size
                .checked_add(size)
                .ok_or("price level lots overflow")?,
            order_count: self
                .order_count
                .checked_add(1)
                .ok_or("order count overflow")?,
            ..*self
        };
        Ok(())
    }
}

impl MarketInput {
    /// Project the complete opening book to the sixteen displayed prices on each side.
    pub fn snapshot(&self) -> Result<MarketSnapshot, Error> {
        let mut snapshot = MarketSnapshot {
            market_id: self.market_id,
            tick: self.tick,
            block_hash: self.block_hash,
            oracle_mark_price: self.oracle_mark_price,
            funding_rate_bps: self.funding_rate_bps,
            trades: self.trades,
            last_trade_price: self.trades[0].price,
            last_trade_size: self.trades[0].size,
            ..Default::default()
        };
        for side in [Side::Bid, Side::Ask] {
            let mut levels = BTreeMap::<i64, BookLevel>::new();
            for order in self.book.iter().filter(|o| o.side == side) {
                if order.price <= 0 || order.size <= 0 {
                    return Err("invalid opening order");
                }
                levels
                    .entry(order.price)
                    .or_insert(BookLevel {
                        price: order.price,
                        ..Default::default()
                    })
                    .add_order(order.size)?;
            }
            let count = levels.len().min(16);
            let dst = match side {
                Side::Bid => {
                    snapshot.bid_levels = count as u32;
                    &mut snapshot.bids
                }
                Side::Ask => {
                    snapshot.ask_levels = count as u32;
                    &mut snapshot.asks
                }
            };
            for slot in &mut dst[..count] {
                let (_, level) = match side {
                    Side::Bid => levels.pop_last(),
                    Side::Ask => levels.pop_first(),
                }
                .unwrap();
                *slot = level;
            }
        }
        (snapshot.mid_price, snapshot.spread, snapshot.imbalance_q16) = snapshot.book_metrics();
        snapshot.validate()?;
        Ok(snapshot)
    }
    fn validate_book(&self, registry: &Registry) -> Result<(), Error> {
        let mut ids = BTreeSet::new();
        let mut ordinals = BTreeSet::new();
        let mut counts = BTreeMap::<Account, u64>::new();
        for order in &self.book {
            let Priority::Opening(fifo) = order.priority else {
                return Err("missing opening FIFO ordinal");
            };
            if !ordinals.insert(fifo)
                || !ids.insert((order.account, order.id))
                || !self.ledger.contains_key(&order.account)
                || order.flags & !7 != 0
                || order.flags & (POST_ONLY | IOC) == (POST_ONLY | IOC)
            {
                return Err("invalid opening book");
            }
            if let Account::Worm(id) = order.account {
                if registry.get(id).map(|e| e.market) != Some(self.market_id)
                    || order.id != u64::from(order.client_id)
                {
                    return Err("invalid worm order binding");
                }
            }
            *counts.entry(order.account).or_default() += 1;
        }
        for (id, a) in &self.ledger {
            if a._pad != 0
                || (a.position_lots == 0 && a.entry_price != 0)
                || counts.get(id).copied().unwrap_or(0) != u64::from(a.open_orders)
            {
                return Err("inconsistent funded ledger view");
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disposition {
    /// Passed staging, including NONE and orders later cancelled or replaced during staging.
    Accepted,
    Rejected,
    DeferredPostOnlyInserted,
    DeferredPostOnlyDropped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntentOutcome {
    pub worm_id: u64,
    pub intent_idx: u32,
    pub disposition: Disposition,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TickResult {
    pub admitted: Vec<u64>,
    pub executions: BTreeMap<u64, Execution>,
    /// One entry per emitted intent in ascending (worm_id, intent_idx) order.
    pub intent_outcomes: Vec<IntentOutcome>,
    pub clearing_price: Option<i64>,
    pub fills: Vec<Fill>,
    pub book: Vec<Order>,
    pub positions: BTreeMap<Account, i64>,
    pub trades: [TradeEntry; 8],
    pub subroot: Hash,
    /// Surviving fresh orders (accepted PLACE/MODIFY remainders and inserted deferred
    /// post-only orders) in ascending tie priority: the order in which they take FIFO
    /// ordinals after every opening order.
    pub fresh: Vec<(Account, u64)>,
}

/// Predicates an enclosing market adds to intent staging (spec §7 "Intent validation"),
/// run on each PLACE or MODIFY after the VM layer's own checks and before the order can
/// contribute a clearing candidate. `book` is the staged book; `replaced` is the MODIFY
/// target, provisionally removed.
pub trait Embedding {
    fn admit(&self, book: &[Order], replaced: Option<usize>, candidate: &Order) -> bool;
}
/// No predicates beyond the specification's.
pub struct Plain;
impl Embedding for Plain {
    fn admit(&self, _: &[Order], _: Option<usize>, _: &Order) -> bool {
        true
    }
}

pub fn transition(registry: &mut Registry, input: &MarketInput) -> Result<TickResult, Error> {
    transition_with(registry, input, &Plain)
}

pub fn transition_with(
    registry: &mut Registry,
    input: &MarketInput,
    embedding: &dyn Embedding,
) -> Result<TickResult, Error> {
    if !(1..=10_000).contains(&input.initial_margin_bps) {
        return Err("invalid initial margin bps");
    }
    let market = input.snapshot()?;
    input.validate_book(registry)?;
    let active: Vec<u64> = registry
        .entries
        .values()
        .filter(|e| e.market == input.market_id && e.header().active == 1)
        .map(|e| e.header().worm_id)
        .collect();
    if active
        .iter()
        .any(|id| !input.ledger.contains_key(&Account::Worm(*id)))
    {
        return Err("missing funded worm account");
    }
    // All fallible enclosing-input checks precede the first registry mutation.
    let mut tripped = BTreeSet::new();
    let mut rank = Vec::new();
    for id in active {
        let h = &mut registry.entries.get_mut(&id).unwrap().upload.header;
        let equity = input.ledger[&Account::Worm(id)].equity;
        let peak = i128::from(h.peak_equity);
        if peak > 0
            && equity < h.peak_equity
            && (peak - i128::from(equity)) * 10000 > peak * i128::from(h.max_drawdown_bps)
        {
            h.active = 0;
            tripped.insert(Account::Worm(id));
        } else {
            h.peak_equity = h.peak_equity.max(equity);
            rank.push((id, h.staked_amba, Tier::try_from(h.tier).unwrap()));
        }
    }
    rank.sort_unstable_by(|&(a, stake_a, tier_a), &(b, stake_b, tier_b)| {
        let left = u128::from(stake_a) * u128::from(tier_b.weight());
        let right = u128::from(stake_b) * u128::from(tier_a.weight());
        right.cmp(&left).then(a.cmp(&b))
    });
    let mut remaining = input.max_tick_compute_units;
    let mut admitted = Vec::new();
    let mut executions = BTreeMap::new();
    for (id, _, tier) in rank {
        let Some(rest) = remaining.checked_sub(u64::from(tier.budget())) else {
            continue;
        };
        remaining = rest;
        admitted.push(id);
        let e = registry.entries.get_mut(&id).unwrap();
        let ctx = WormContext {
            market,
            account: input.ledger[&Account::Worm(id)],
        };
        let result = vm::run(
            &e.upload.program,
            tier,
            id,
            &ctx,
            &e.upload.weights,
            &e.state,
        );
        e.state.clone_from(&result.state);
        e.faults = if result.status == Status::Ok {
            0
        } else {
            e.faults.saturating_add(1)
        };
        if input.fault_limit > 0 && e.faults >= input.fault_limit {
            e.upload.header.active = 0;
            tripped.insert(Account::Worm(id));
        }
        executions.insert(id, result);
    }
    let mut book: Vec<_> = input
        .book
        .iter()
        .filter(|o| !tripped.contains(&o.account))
        .cloned()
        .collect();
    let mut intent_outcomes = Vec::new();
    for (&id, result) in &executions {
        let view = &input.ledger[&Account::Worm(id)];
        for (idx, intent) in result.intents.iter().enumerate() {
            let accepted = stage(
                &mut book,
                &market,
                registry.entries[&id].header(),
                view,
                input.initial_margin_bps,
                idx as u32,
                intent,
                embedding,
            );
            intent_outcomes.push(IntentOutcome {
                worm_id: id,
                intent_idx: idx as u32,
                disposition: if accepted {
                    Disposition::Accepted
                } else {
                    Disposition::Rejected
                },
            });
        }
    }
    let positions = input
        .ledger
        .iter()
        .map(|(&k, v)| (k, v.position_lots))
        .collect();
    let (price, batch) = clear(
        book,
        positions,
        input.oracle_mark_price,
        &mut intent_outcomes,
    );
    let mut trades = input.trades;
    for f in &batch.fills {
        trades.rotate_right(1);
        trades[0] = f.trade;
    }
    Ok(TickResult {
        admitted,
        executions,
        intent_outcomes,
        clearing_price: price,
        fills: batch.fills,
        book: batch.book,
        positions: batch.positions,
        trades,
        subroot: registry.subroot(input.market_id),
        fresh: batch.fresh,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn price_level_order_count_boundary() {
        let mut level = BookLevel {
            price: 10,
            size: i64::from(u32::MAX - 1),
            order_count: u32::MAX - 1,
            _pad: 0,
        };
        level.add_order(1).unwrap();
        assert_eq!(level.order_count, u32::MAX);
        assert!(level.add_order(1).is_err());
        assert_eq!(level.size, i64::from(u32::MAX));
    }
}
