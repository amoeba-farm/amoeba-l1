//! The unified engine: one row an account and every market a section of
//! one engine (the unified contract, slice U0).
//!
//! The rulebook the engine core (`TC_UNIFIED`, slice U1) is checked against,
//! written from the contract beside `traffic/oracle.py`'s `UnifiedBook` and
//! sharing nothing with it or with the CUDA sources. Both read the hand
//! vectors `vectors/unified-u1.txt` (`tests/unified.rs`).
//!
//! - A row holds `usdc` (10^-6 USDC) and `amba` (10^-9 AMBA) and the bridge's
//!   received and sent totals of each. Only deposits and withdrawals move the
//!   counters.
//! - A section is a futures market (its terms with its own `k`, positions,
//!   settlement record, credit line and oracle cash) or a spot market (its grid
//!   and the roll input). Sections sit in `sections` live slots; the directory
//!   remembers every id ever listed, and a retired id is never listed again.
//! - What an account holds back is summed over the live sections, never
//!   netted: a futures section `k (T max(0, -n) + reserve)` USDC, a spot
//!   section its bids' cost in USDC and its asks' lots in AMBA. Nothing is kept
//!   incrementally here: every sum is recounted from the book.
//! - Two entry points take events, requests and imports, plus the harness's
//!   PLACE. An event naming a live section takes that section's next position
//!   whatever its outcome; one naming none takes position 0; a LIST takes 1 of
//!   the section it makes, or 0 when refused. A refusal changes nothing but the
//!   two counts.
//!
//! Where the contract is silent this follows the readings listed in
//! `traffic/unified_fuzz.py` (R1-R10): a retired directory entry keeps its
//! last slot, LIST takes the lowest free slot, every admitted ROLL counts, the
//! import form comes before BAD_MARKET (LIST too) and an unknown import op uses
//! no field, PLACE checks the request form then refuses a crossing, a spot
//! section reports no credit owner, and only live sections have credit owners.
//!
//! With [`Config::spot_house`] (contract 21, `TC_UNIFIED_SPOT_HOUSE`) a spot
//! section also has a house: its credit owner, bound by the first
//! `HOUSE_LINE`, with a USDC line as a futures house has, and a quoting
//! target that each `HOUSE_TARGET` (a Meteora sample) moves by
//! [`house_follow`]. The house only makes, inside its target; no AMBA leaves
//! it while it has drawn on its line. Off, ops 40 and 41 are unknown imports
//! and every rule is the sections before 21.
use std::collections::{BTreeMap, VecDeque};

/// Prices are ticks `0..TICKS`.
pub const TICKS: u32 = 1024;
/// The top tick: a lot's whole range.
const T: i128 = TICKS as i128 - 1;
/// Each asset's total never passes this.
pub const TOTAL_MAX: i128 = 1 << 62;
/// A futures section with no credit owner.
pub const CREDIT_NONE: u32 = u32::MAX;
/// The least a MOVE that opens a slot carries (`shared-usdc` section 10).
pub const OPEN_TRANSFER_MIN: u64 = 1_000_000;
/// `TC_UNIFIED_SECTIONS` and `TC_UNIFIED_DIRECTORY` defaults.
pub const SECTIONS: usize = 8;
pub const DIRECTORY: usize = 256;

/// Outcome reasons (`tc::Reason`, then the contract's three).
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
    pub const MARKET_CLOSED: u8 = 14;
    pub const COLLATERAL_SHORT: u8 = 15;
    pub const CREDIT_OWNER: u8 = 16;
    pub const ORACLE_OUT_ORDER: u8 = 18;
    pub const SECTION_FULL: u8 = 24;
    pub const SECTION_BUSY: u8 = 25;
    pub const ROLL_MISMATCH: u8 = 26;
}

/// Request ops (signed TRADE and CASH requests, the bridge's deposits).
pub mod request {
    pub const LIMIT: u8 = 1;
    pub const CANCEL: u8 = 2;
    pub const DEPOSIT: u8 = 8;
    pub const WITHDRAW: u8 = 9;
    pub const BRIDGE_IN: u8 = 10;
    pub const ORACLE_IN: u8 = 11;
    pub const MOVE: u8 = 14;
}

/// Import ops (the chain's one-thread admission); a separate op space.
pub mod import {
    pub const CLOSE: u8 = 3;
    pub const SETTLE: u8 = 4;
    pub const ORACLE_PRICE: u8 = 5;
    pub const CREDIT: u8 = 7;
    pub const ORACLE_OUT: u8 = 8;
    pub const HOUSE_REVENUE: u8 = 9;
    pub const LIST: u8 = 20;
    pub const RETIRE: u8 = 21;
    pub const ROLL: u8 = 22;
    /// Contract 21 (with `Config::spot_house`): the spot house's line and
    /// its target.
    pub const HOUSE_LINE: u8 = 40;
    pub const HOUSE_TARGET: u8 = 41;
}

/// Basis points in a whole.
pub const HOUSE_BPS: u128 = 10_000;
/// A Meteora price is USDC atoms a whole AMBA times 10^6; a whole AMBA is
/// 10^9 atoms: a price times a lot's atoms over this is USDC atoms a lot.
pub const METEORA_DIV: u128 = 1_000_000_000_000_000;
/// The grid's centre tick: a first target starts from its cost.
pub const SPOT_CENTRE: u32 = 512;

/// Contract 21.3: a Meteora sample as USDC atoms a lot of `lot` AMBA atoms,
/// rounded down.
pub fn house_ref_cost(price: u64, lot: u64) -> u128 {
    u128::from(price) * u128::from(lot) / METEORA_DIV
}

/// Contract 21.3, the target rule: from `base` toward `reference` by at most
/// `step_bps` of `base` for each `window_s` seconds since the last sample at
/// `last_t` (pro rata, at most one window's worth), rounded down; frozen when
/// the reference is more than `band_bps` of the new target away from it.
/// Needs `t >= last_t` and `window_s >= 1`. Returns (target', frozen').
pub fn house_follow(
    base: u64,
    last_t: u64,
    reference: u64,
    t: u64,
    step_bps: u32,
    window_s: u64,
    band_bps: u32,
) -> (u64, bool) {
    let dt = u128::from((t - last_t).min(window_s));
    let allow = u128::from(base) * u128::from(step_bps) * dt / (HOUSE_BPS * u128::from(window_s));
    let (b, r) = (u128::from(base), u128::from(reference));
    let new = if r >= b {
        b + (r - b).min(allow)
    } else {
        b - (b - r).min(allow)
    };
    let gap = r.abs_diff(new);
    let new_u64 = u64::try_from(new).expect("between the base and the reference");
    (new_u64, gap * HOUSE_BPS > u128::from(band_bps) * new)
}

use reason::*;

/// Which entry point takes an event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Entry {
    Request,
    Import,
    /// The harness's stand-in for a worm quote: a rest with no check.
    Place,
}

/// The 64-byte transaction vector, field by field.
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

/// An event's outcome (its first 32 bytes; the digest is the leaf's).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub position: u64,
    pub status: u8,
    pub reason: u8,
    pub fills: u32,
    pub filled: u32,
    pub rested: u32,
    pub notional: u64,
}

/// A fill record as it happens: the maker's order and what it gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub maker_position: u64,
    pub maker_account: u32,
    pub price: u32,
    pub qty: u32,
}

/// An account's row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub usdc: i64,
    pub amba: i64,
    pub usdc_received: u64,
    pub usdc_sent: u64,
    pub amba_received: u64,
    pub amba_sent: u64,
}

impl Row {
    fn add(&mut self, asset: u8, by: i128) {
        let at = if asset == 0 {
            &mut self.usdc
        } else {
            &mut self.amba
        };
        *at = i64::try_from(i128::from(*at) + by).expect("a row leaves i64");
    }
    fn received(&mut self, asset: u8) -> &mut u64 {
        if asset == 0 {
            &mut self.usdc_received
        } else {
            &mut self.amba_received
        }
    }
    fn sent(&mut self, asset: u8) -> &mut u64 {
        if asset == 0 {
            &mut self.usdc_sent
        } else {
            &mut self.amba_sent
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Futures = 0,
    Spot = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Open = 0,
    Closed = 1,
    Final = 2,
}

/// A resting order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resting {
    pub position: u64,
    pub account: u32,
    pub remaining: u32,
}

/// The settlement record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub n: u64,
    pub value: u64,
    pub k: u64,
    pub s: u64,
    pub source: u8,
}

/// One market of the engine.
#[derive(Clone, Debug)]
pub struct Section {
    pub market: u32,
    pub kind: Kind,
    /// The section's own event count: its positions.
    pub executed: u64,
    pub product: u32,
    pub expiry: u64,
    /// Futures: `lo_value`, `value_per_tick`, `k`. Spot: `lo`, `step`, `lot`.
    pub terms: [u64; 3],
    /// Bids (0) and asks (1): price to its FIFO.
    pub book: [BTreeMap<u32, VecDeque<Resting>>; 2],
    /// Futures positions; absent is 0.
    pub net: BTreeMap<u32, i64>,
    /// Spot: lots and lots x tick of fills between two accounts since the last ROLL.
    pub roll_lots: u128,
    pub roll_ticks: u128,
    pub rolls: u64,
    pub phase: Phase,
    pub record: Record,
    pub credit_owner: u32,
    pub credit_limit: u64,
    pub short_d: u64,
    pub short_r: u64,
    pub oracle_in: u64,
    pub oracle_out: u64,
    /// Contract 21 (spot): the house's quoting target and the last Meteora
    /// sample in USDC atoms a lot, the sample's number and time, and the
    /// circuit breaker. Zero until the first `HOUSE_TARGET`.
    pub target: u64,
    pub reference: u64,
    pub ref_n: u64,
    pub ref_t: u64,
    pub frozen: bool,
}

impl Section {
    /// Resting orders.
    pub fn live(&self) -> usize {
        self.book
            .iter()
            .flat_map(|side| side.values())
            .map(VecDeque::len)
            .sum()
    }

    /// The book in order: bids then asks, price ascending, FIFO in a price.
    pub fn orders(&self) -> Vec<(u8, u32, Resting)> {
        let mut out = Vec::new();
        for (side, levels) in self.book.iter().enumerate() {
            for (&price, level) in levels {
                out.extend(level.iter().map(|&o| (side as u8, price, o)));
            }
        }
        out
    }

    /// The account's bid lots, bid lots x price, ask lots, ask lots x price,
    /// counted over the whole book.
    pub fn sums(&self, account: u32) -> [i128; 4] {
        let mut out = [0i128; 4];
        for (side, price, o) in self.orders() {
            if o.account == account {
                out[2 * side as usize] += i128::from(o.remaining);
                out[2 * side as usize + 1] += i128::from(o.remaining) * i128::from(price);
            }
        }
        out
    }

    pub fn position(&self, account: u32) -> i64 {
        self.net.get(&account).copied().unwrap_or(0)
    }

    /// Contract 21.4: a house bid costs at most min(target, ref), an ask at
    /// least max(target, ref), so a moving Meteora only widens its quotes.
    pub fn house_inside(&self, side: u8, cost: i128) -> bool {
        let (t, r) = (i128::from(self.target), i128::from(self.reference));
        if side == 0 {
            cost <= t.min(r)
        } else {
            cost >= t.max(r)
        }
    }

    /// A spot tick's cost a lot, in USDC.
    fn cost(&self, price: u32) -> i128 {
        i128::from(self.terms[0]) + i128::from(price) * i128::from(self.terms[1])
    }

    /// What a futures position `n` and resting sums hold: `k (T max(0, -n) +
    /// reserve)`.
    fn futures_hold(&self, n: i128, sums: [i128; 4]) -> i128 {
        let [b, sb, a, sa] = sums;
        let short = (-n).max(0);
        let bid_gain = T * b.min(short) - sb;
        let ask_gain = sa - T * (a - n.max(0)).max(0);
        let reserve = 0.max(-bid_gain).max(-ask_gain);
        i128::from(self.terms[2]) * (T * short + reserve)
    }

    /// (USDC, AMBA) this section holds back of the account.
    pub fn holds(&self, account: u32) -> (i128, i128) {
        let sums = self.sums(account);
        match self.kind {
            Kind::Futures => (
                self.futures_hold(i128::from(self.position(account)), sums),
                0,
            ),
            Kind::Spot => (
                sums[0] * i128::from(self.terms[0]) + sums[1] * i128::from(self.terms[1]),
                sums[2] * i128::from(self.terms[2]),
            ),
        }
    }

    fn footprint(&self, account: u32) -> bool {
        self.position(account) != 0 || self.orders().iter().any(|(_, _, o)| o.account == account)
    }

    /// The fills a taker's order would make, in order: (price, the maker's
    /// order, lots taken), and the remainder.
    fn walk(&self, side: u8, price: u32, qty: u32) -> (Vec<(u32, Resting, u32)>, u32) {
        let mut left = qty;
        let mut plan = Vec::new();
        let crossing: Vec<(&u32, &VecDeque<Resting>)> = if side == 0 {
            self.book[1].range(..=price).collect()
        } else {
            self.book[0].range(price..).rev().collect()
        };
        for (&p, level) in crossing {
            for o in level {
                if left == 0 {
                    return (plan, 0);
                }
                let take = left.min(o.remaining);
                plan.push((p, *o, take));
                left -= take;
            }
        }
        (plan, left)
    }

    fn rest(&mut self, side: u8, price: u32, order: Resting) {
        self.book[side as usize]
            .entry(price)
            .or_default()
            .push_back(order);
    }

    /// Empty the book: (orders, lots) it held.
    fn empty(&mut self) -> (u32, u64) {
        let orders = self.orders();
        let lots = orders.iter().map(|(_, _, o)| u64::from(o.remaining)).sum();
        self.book = [BTreeMap::new(), BTreeMap::new()];
        (orders.len() as u32, lots)
    }
}

/// A directory entry: every id ever listed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirEntry {
    pub market: u32,
    pub kind: Kind,
    pub live: bool,
    /// The slot it occupies (a retired entry: the one it last occupied).
    pub slot: u32,
}

/// What an admitted event reports beside its position.
#[derive(Clone, Copy, Debug, Default)]
struct Done {
    reason: u8,
    fills: u32,
    filled: u32,
    rested: u32,
    notional: u64,
}

impl Done {
    fn notional(notional: u64) -> Self {
        Done {
            notional,
            ..Done::default()
        }
    }
}

type Res = Result<Done, u8>;

/// The engine's sizes and its genesis flag.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub accounts: u32,
    pub orders: usize,
    pub sections: usize,
    pub directory: usize,
    pub faucet: bool,
    /// Contract 21: spot sections take a house (`HOUSE_LINE`, `HOUSE_TARGET`).
    pub spot_house: bool,
}

/// The engine.
#[derive(Clone, Debug)]
pub struct Engine {
    pub config: Config,
    pub rows: Vec<Row>,
    pub total_usdc: i128,
    pub total_amba: i128,
    /// Every event, any section.
    pub executed: u64,
    pub slots: Vec<Option<Section>>,
    pub directory: Vec<DirEntry>,
    /// The last event's fills.
    pub fills: Vec<Fill>,
}

// The import fields a rule reads (contract section 4); any other nonzero is BAD_FORMAT.
const F_SIDE: u8 = 1;
const F_ACCOUNT: u8 = 2;
const F_PRICE: u8 = 4;
const F_NONCE: u8 = 8;
const F_TARGET: u8 = 16;
const F_R0: u8 = 32;
const F_R1: u8 = 64;
const F_R2: u8 = 128;

fn import_uses(op: u8) -> Option<u8> {
    use import::*;
    Some(match op {
        CLOSE => F_TARGET,
        SETTLE | ORACLE_PRICE | CREDIT => F_TARGET | F_R0 | F_SIDE,
        ORACLE_OUT => F_ACCOUNT | F_TARGET | F_R0 | F_SIDE,
        HOUSE_REVENUE => F_ACCOUNT | F_TARGET | F_R0 | F_PRICE | F_SIDE,
        LIST => F_SIDE | F_ACCOUNT | F_PRICE | F_NONCE | F_R0 | F_R1 | F_R2,
        RETIRE => 0,
        // The coordinator's ruling of 10 December: a ROLL names its number only;
        // the engine applies the rule (`rolled_grid`) when it applies the ROLL.
        ROLL => F_TARGET,
        _ => return None,
    })
}

/// Contract 21's imports' fields, read only with `Config::spot_house`.
fn house_import_uses(op: u8) -> Option<u8> {
    use import::*;
    Some(match op {
        HOUSE_LINE => F_ACCOUNT | F_TARGET | F_R0,
        HOUSE_TARGET => F_ACCOUNT | F_PRICE | F_NONCE | F_TARGET | F_R0 | F_R1,
        _ => return None,
    })
}

fn present(tx: &Tx) -> u8 {
    let fields = [
        (u64::from(tx.side), F_SIDE),
        (u64::from(tx.account), F_ACCOUNT),
        (u64::from(tx.price), F_PRICE),
        (tx.nonce, F_NONCE),
        (tx.target, F_TARGET),
        (tx.reserved[0], F_R0),
        (tx.reserved[1], F_R1),
        (tx.reserved[2], F_R2),
    ];
    fields
        .iter()
        .filter(|(v, _)| *v != 0)
        .fold(0, |m, (_, f)| m | f)
}

/// `spot_grid_valid`: whole steps and lots, every tick's cost and a lot within
/// a total.
pub fn grid_valid(lo: u64, step: u64, lot: u64) -> bool {
    let max = TOTAL_MAX as u128;
    step >= 1
        && lot >= 1
        && u128::from(lot) <= max
        && u128::from(lo) <= max
        && u128::from(step) <= (max - u128::from(lo)) / (T as u128)
}

/// The spot grid a ROLL rolls to: the roll input's volume-weighted tick
/// (rounded to the nearest, ties up) priced on the grid; the step doubles
/// above twice its reference (1,000 steps) and halves (to at least 1) under
/// half of it; then, when the step changed or the tick is outside 256..767,
/// that price is put on tick 512 (or the highest tick below it that keeps lo
/// at 0 or more). No input, or no valid grid: the grid stays.
pub fn rolled_grid(grid: [u64; 3], lots: u128, ticks: u128) -> [u64; 3] {
    if lots == 0 {
        return grid;
    }
    let [lo, step, lot] = grid.map(u128::from);
    let tick = (2 * ticks + lots) / (2 * lots);
    let price = lo + tick * step;
    let reference = step * 1000;
    let new_step = if price > 2 * reference {
        step * 2
    } else if 2 * price < reference && step >= 2 {
        step / 2
    } else {
        step
    };
    if new_step == step && (256..=767).contains(&tick) {
        return grid;
    }
    let centre = (price / new_step).min(512);
    let (Ok(new_lo), Ok(new_step)) = (
        u64::try_from(price - centre * new_step),
        u64::try_from(new_step),
    ) else {
        return grid;
    };
    let new = [new_lo, new_step, lot as u64];
    if grid_valid(new[0], new[1], new[2]) {
        new
    } else {
        grid
    }
}

fn fits_i64(v: i128) -> bool {
    i64::try_from(v).is_ok()
}

impl Engine {
    pub fn new(config: Config) -> Self {
        Engine {
            config,
            rows: vec![Row::default(); config.accounts as usize],
            total_usdc: 0,
            total_amba: 0,
            executed: 0,
            slots: vec![None; config.sections],
            directory: Vec::new(),
            fills: Vec::new(),
        }
    }

    pub fn genesis(&mut self, account: u32, usdc: i64, amba: i64) {
        let row = &mut self.rows[account as usize];
        row.usdc += usdc;
        row.amba += amba;
        self.total_usdc += i128::from(usdc);
        self.total_amba += i128::from(amba);
    }

    fn slot_of(&self, market: u32) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|s| s.market == market))
    }

    /// The live section with this id.
    pub fn section(&self, market: u32) -> Option<&Section> {
        self.slot_of(market).and_then(|i| self.slots[i].as_ref())
    }

    fn sec(&self, i: usize) -> &Section {
        self.slots[i].as_ref().expect("a live slot")
    }

    fn sec_mut(&mut self, i: usize) -> &mut Section {
        self.slots[i].as_mut().expect("a live slot")
    }

    /// The live sections in directory order.
    pub fn live_sections(&self) -> Vec<&Section> {
        self.directory
            .iter()
            .filter(|e| e.live)
            .map(|e| self.sec(e.slot as usize))
            .collect()
    }

    /// (USDC, AMBA) the live sections hold back of the account, summed.
    pub fn holds(&self, account: u32) -> (i128, i128) {
        self.slots.iter().flatten().fold((0, 0), |(u, a), s| {
            let (du, da) = s.holds(account);
            (u + du, a + da)
        })
    }

    /// (free USDC, free AMBA).
    pub fn free(&self, account: u32) -> (i128, i128) {
        let row = self.rows[account as usize];
        let (u, a) = self.holds(account);
        (i128::from(row.usdc) - u, i128::from(row.amba) - a)
    }

    fn free_of(&self, account: u32, asset: u8) -> i128 {
        let (u, a) = self.free(account);
        if asset == 0 {
            u
        } else {
            a
        }
    }

    /// The live section whose house the account is.
    fn house_of(&self, account: u32) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|s| s.credit_owner == account))
    }

    /// The house's revenue in a section: its row's USDC above the line and
    /// above its net bridge funding; 0 with no house or after a short
    /// settlement.
    pub fn house_revenue(&self, s: &Section) -> u64 {
        if s.credit_owner == CREDIT_NONE || s.short_d != 0 {
            return 0;
        }
        let row = self.rows[s.credit_owner as usize];
        let funded = (i128::from(row.usdc_received) - i128::from(row.usdc_sent)).max(0);
        let r = i128::from(row.usdc) - i128::from(s.credit_limit) - funded;
        u64::try_from(r.max(0)).expect("revenue fits u64")
    }

    fn total_mut(&mut self, asset: u8) -> &mut i128 {
        if asset == 0 {
            &mut self.total_usdc
        } else {
            &mut self.total_amba
        }
    }

    /// One event.
    pub fn apply(&mut self, entry: Entry, tx: &Tx) -> Outcome {
        self.executed += 1;
        self.fills.clear();
        if entry == Entry::Import && tx.op == import::LIST {
            return match self.list(tx) {
                Ok(()) => Outcome {
                    position: 1,
                    ..Outcome::default()
                },
                Err(reason) => Outcome {
                    status: 1,
                    reason,
                    ..Outcome::default()
                },
            };
        }
        let slot = self.slot_of(tx.market);
        let position = match slot {
            Some(i) => {
                let s = self.sec_mut(i);
                s.executed += 1;
                s.executed
            }
            None => 0,
        };
        let result = match entry {
            Entry::Request => self.request(slot, tx),
            Entry::Import => self.import(slot, tx),
            Entry::Place => self.place(slot, tx),
        };
        match result {
            Ok(done) => Outcome {
                position,
                status: 0,
                reason: done.reason,
                fills: done.fills,
                filled: done.filled,
                rested: done.rested,
                notional: done.notional,
            },
            Err(reason) => {
                self.fills.clear();
                Outcome {
                    position,
                    status: 1,
                    reason,
                    ..Outcome::default()
                }
            }
        }
    }

    // ---- requests --------------------------------------------------------------

    /// Contract 3.1, in its order: the live slot the request names.
    fn request_form(&self, slot: Option<usize>, tx: &Tx) -> Result<usize, u8> {
        use request::*;
        let cash = matches!(tx.op, DEPOSIT | WITHDRAW | BRIDGE_IN | ORACLE_IN | MOVE);
        if tx.version != 0 {
            return Err(BAD_VERSION);
        }
        let malformed = tx.flags != 0
            || tx.pad != 0
            || (!cash && tx.reserved[0] != 0)
            || (!matches!(tx.op, WITHDRAW | MOVE) && tx.reserved[1] != 0)
            || (tx.op != WITHDRAW && tx.reserved[2] != 0)
            || (cash && (tx.price != 0 || tx.qty != 0))
            || (cash && tx.op != MOVE && tx.target != 0)
            || (tx.op == ORACLE_IN && tx.side != 0)
            || (tx.op == MOVE && tx.target > u64::from(u32::MAX))
            || (tx.op == MOVE && tx.reserved[1] != 0 && tx.reserved[1] & 7 != 1);
        if malformed {
            return Err(BAD_FORMAT);
        }
        let i = slot.ok_or(BAD_MARKET)?;
        let known = matches!(tx.op, LIMIT | CANCEL) || cash;
        if !known || (tx.op == ORACLE_IN && self.sec(i).kind == Kind::Spot) {
            return Err(UNKNOWN_OP);
        }
        if tx.account >= self.config.accounts {
            return Err(BAD_ACCOUNT);
        }
        if tx.side > 1 {
            return Err(BAD_SIDE);
        }
        if tx.price >= TICKS {
            return Err(BAD_PRICE);
        }
        if tx.op == LIMIT && tx.qty == 0 {
            return Err(BAD_QTY);
        }
        Ok(i)
    }

    fn request(&mut self, slot: Option<usize>, tx: &Tx) -> Res {
        use request::*;
        let i = self.request_form(slot, tx)?;
        match tx.op {
            LIMIT | CANCEL => {
                let (kind, phase, line) = {
                    let s = self.sec(i);
                    (s.kind, s.phase, s.credit_limit)
                };
                let spot_house = self.config.spot_house && kind == Kind::Spot;
                if kind == Kind::Futures && phase != Phase::Open {
                    return Err(MARKET_CLOSED);
                }
                if tx.op == CANCEL {
                    return self.cancel(i, tx);
                }
                // A house trades only in its own section, and there not while it borrows.
                match self.house_of(tx.account) {
                    Some(h) if spot_house && h == i => self.house_limit(i, tx),
                    Some(h) if h != i || line > 0 => Err(CREDIT_OWNER),
                    _ => self.limit(i, tx),
                }
            }
            DEPOSIT if !self.config.faucet => Err(UNKNOWN_OP),
            DEPOSIT | BRIDGE_IN => self.bridge_in(tx.account, tx.side, tx.reserved[0]),
            WITHDRAW => self.withdraw(tx.account, tx.side, tx.reserved[0]),
            MOVE => self.move_(tx),
            _ => self.oracle_in(i, tx.account, tx.reserved[0]),
        }
    }

    fn cancel(&mut self, i: usize, tx: &Tx) -> Res {
        let s = self.sec_mut(i);
        let level = s.book[tx.side as usize]
            .get_mut(&tx.price)
            .ok_or(NOT_FOUND)?;
        let at = level
            .iter()
            .position(|o| o.position == tx.target)
            .ok_or(NOT_FOUND)?;
        if level[at].account != tx.account {
            return Err(NOT_OWNER);
        }
        let gone = level.remove(at).expect("found");
        if level.is_empty() {
            s.book[tx.side as usize].remove(&tx.price);
        }
        Ok(Done {
            rested: gone.remaining,
            ..Done::default()
        })
    }

    fn limit(&mut self, i: usize, tx: &Tx) -> Res {
        let (side, price, qty, taker) = (tx.side, tx.price, tx.qty, tx.account);
        let s = self.sec(i);
        let (plan, left) = s.walk(side, price, qty);
        let emptied = plan
            .iter()
            .filter(|(_, o, take)| *take == o.remaining)
            .count();
        let rests = left > 0 && s.live() - emptied < self.config.orders;
        match s.kind {
            Kind::Futures => {
                let k = i128::from(s.terms[2]);
                let mut n = i128::from(s.position(taker));
                let mut usdc = i128::from(self.rows[taker as usize].usdc);
                let mut own_taken: BTreeMap<u64, i128> = BTreeMap::new();
                for &(p, o, take) in &plan {
                    if o.account == taker {
                        *own_taken.entry(o.position).or_default() += i128::from(take);
                    } else {
                        let lots = if side == 0 {
                            i128::from(take)
                        } else {
                            -i128::from(take)
                        };
                        n += lots;
                        usdc -= k * lots * i128::from(p);
                    }
                }
                let mut sums = [0i128; 4];
                for (sd, p, o) in s.orders() {
                    if o.account == taker {
                        let after = i128::from(o.remaining)
                            - own_taken.get(&o.position).copied().unwrap_or(0);
                        sums[2 * sd as usize] += after;
                        sums[2 * sd as usize + 1] += after * i128::from(p);
                    }
                }
                if rests {
                    sums[2 * side as usize] += i128::from(left);
                    sums[2 * side as usize + 1] += i128::from(left) * i128::from(price);
                }
                if !fits_i64(n) || !fits_i64(usdc) {
                    return Err(ARITHMETIC_OVERFLOW);
                }
                let elsewhere = self.holds(taker).0 - s.holds(taker).0;
                if usdc - (elsewhere + s.futures_hold(n, sums)) < 0 {
                    return Err(COLLATERAL_SHORT);
                }
            }
            Kind::Spot => {
                let (need, asset) = if side == 0 {
                    (i128::from(qty) * s.cost(price), 0)
                } else {
                    (i128::from(qty) * i128::from(s.terms[2]), 1)
                };
                if need > self.free_of(taker, asset) {
                    return Err(COLLATERAL_SHORT);
                }
            }
        }
        let mut done = Done::default();
        for &(p, o, take) in &plan {
            self.fill(i, side, taker, p, o, take);
            done.fills += 1;
            done.filled += take;
            done.notional += u64::from(take) * u64::from(p);
        }
        if left > 0 {
            if rests {
                let s = self.sec_mut(i);
                let position = s.executed;
                s.rest(
                    side,
                    price,
                    Resting {
                        position,
                        account: taker,
                        remaining: left,
                    },
                );
                done.rested = left;
            } else {
                done.reason = REMAINDER_DROPPED;
            }
        }
        Ok(done)
    }

    /// One fill against the front order at `p` on the other side.
    fn fill(&mut self, i: usize, side: u8, taker: u32, p: u32, maker: Resting, take: u32) {
        let s = self.slots[i].as_mut().expect("a live slot");
        let level = s.book[(side ^ 1) as usize]
            .get_mut(&p)
            .expect("a level the walk crossed");
        let front = level.front_mut().expect("its order");
        debug_assert_eq!(front.position, maker.position);
        front.remaining -= take;
        if front.remaining == 0 {
            level.pop_front();
            if level.is_empty() {
                s.book[(side ^ 1) as usize].remove(&p);
            }
        }
        // terms[2] is a futures section's k and a spot section's lot.
        let (kind, k_or_lot, cost) = (s.kind, i128::from(s.terms[2]), s.cost(p));
        if maker.account != taker {
            let (buyer, seller) = if side == 0 {
                (taker, maker.account)
            } else {
                (maker.account, taker)
            };
            let lots = i128::from(take);
            match kind {
                Kind::Futures => {
                    *s.net.entry(buyer).or_default() += take as i64;
                    *s.net.entry(seller).or_default() -= take as i64;
                    self.rows[buyer as usize].add(0, -k_or_lot * lots * i128::from(p));
                    self.rows[seller as usize].add(0, k_or_lot * lots * i128::from(p));
                }
                Kind::Spot => {
                    s.roll_lots += u128::from(take);
                    s.roll_ticks += u128::from(take) * u128::from(p);
                    self.rows[buyer as usize].add(1, lots * k_or_lot);
                    self.rows[seller as usize].add(1, -lots * k_or_lot);
                    self.rows[buyer as usize].add(0, -lots * cost);
                    self.rows[seller as usize].add(0, lots * cost);
                }
            }
        }
        self.fills.push(Fill {
            maker_position: maker.position,
            maker_account: maker.account,
            price: p,
            qty: take,
        });
    }

    fn bridge_in(&mut self, account: u32, asset: u8, total: u64) -> Res {
        let row = &mut self.rows[account as usize];
        let credit = total.saturating_sub(*row.received(asset));
        let sum = if asset == 0 {
            self.total_usdc
        } else {
            self.total_amba
        };
        if sum + i128::from(credit) > TOTAL_MAX {
            return Err(COLLATERAL_SHORT);
        }
        let received = row.received(asset);
        *received = (*received).max(total);
        row.add(asset, i128::from(credit));
        *self.total_mut(asset) += i128::from(credit);
        Ok(Done::notional(credit))
    }

    fn withdraw(&mut self, account: u32, asset: u8, amount: u64) -> Res {
        if amount == 0 {
            return Err(BAD_QTY);
        }
        if self.rows[account as usize]
            .sent(asset)
            .checked_add(amount)
            .is_none()
        {
            return Err(ARITHMETIC_OVERFLOW);
        }
        let free = self.free_of(account, asset);
        let line = self
            .house_of(account)
            .map_or(0, |h| i128::from(self.sec(h).credit_limit));
        let bound = if asset == 0 { free - line } else { free };
        if i128::from(amount) > free || i128::from(amount) > bound {
            return Err(COLLATERAL_SHORT);
        }
        // Contract 21.4: no AMBA leaves a spot house while it has drawn.
        let drawn = self.house_of(account).is_some_and(|h| {
            let s = self.sec(h);
            s.kind == Kind::Spot
                && i128::from(self.rows[account as usize].usdc) < i128::from(s.credit_limit)
        });
        if asset == 1 && drawn {
            return Err(COLLATERAL_SHORT);
        }
        let row = &mut self.rows[account as usize];
        row.add(asset, -i128::from(amount));
        *row.sent(asset) += amount;
        *self.total_mut(asset) -= i128::from(amount);
        Ok(Done::notional(amount))
    }

    fn move_(&mut self, tx: &Tx) -> Res {
        let (from, asset, amount, tag) = (tx.account, tx.side, tx.reserved[0], tx.reserved[1]);
        if amount == 0 {
            return Err(BAD_QTY);
        }
        let to = u32::try_from(tx.target).map_err(|_| BAD_ACCOUNT)?;
        if to >= self.config.accounts || to == from {
            return Err(BAD_ACCOUNT);
        }
        if tag != 0 && asset == 1 {
            return Err(BAD_SIDE);
        }
        if tag != 0 && amount < OPEN_TRANSFER_MIN {
            return Err(BAD_QTY);
        }
        if self.house_of(from).is_some() || self.house_of(to).is_some() {
            return Err(CREDIT_OWNER);
        }
        if i128::from(amount) > self.free_of(from, asset) {
            return Err(COLLATERAL_SHORT);
        }
        self.rows[from as usize].add(asset, -i128::from(amount));
        self.rows[to as usize].add(asset, i128::from(amount));
        Ok(Done::notional(amount))
    }

    fn oracle_in(&mut self, i: usize, account: u32, amount: u64) -> Res {
        if self.sec(i).phase != Phase::Open {
            return Err(MARKET_CLOSED);
        }
        if amount == 0 {
            return Err(BAD_QTY);
        }
        if self.house_of(account).is_some() {
            return Err(CREDIT_OWNER);
        }
        if i128::from(amount) > self.free_of(account, 0)
            || self.sec(i).oracle_in.checked_add(amount).is_none()
        {
            return Err(COLLATERAL_SHORT);
        }
        self.rows[account as usize].add(0, -i128::from(amount));
        self.total_usdc -= i128::from(amount);
        self.sec_mut(i).oracle_in += amount;
        Ok(Done::notional(amount))
    }

    // ---- imports ---------------------------------------------------------------

    /// Contract 4's common form up to BAD_MARKET: the version, then a nonzero
    /// flags, qty, pad or field the op does not read.
    /// The fields an import op uses: section 4's, and with the switch
    /// contract 21's.
    fn uses(&self, op: u8) -> Option<u8> {
        import_uses(op).or_else(|| {
            if self.config.spot_house {
                house_import_uses(op)
            } else {
                None
            }
        })
    }

    fn import_form(&self, tx: &Tx) -> Result<(), u8> {
        if tx.version != 0 {
            return Err(BAD_VERSION);
        }
        let uses = self.uses(tx.op).unwrap_or(0);
        if tx.flags != 0 || tx.qty != 0 || tx.pad != 0 || present(tx) & !uses != 0 {
            return Err(BAD_FORMAT);
        }
        Ok(())
    }

    fn import(&mut self, slot: Option<usize>, tx: &Tx) -> Res {
        use import::*;
        self.import_form(tx)?;
        let i = slot.ok_or(BAD_MARKET)?;
        let kind = self.sec(i).kind;
        if self.config.spot_house && house_import_uses(tx.op).is_some() {
            return match (kind, tx.op) {
                (Kind::Futures, _) => Err(UNKNOWN_OP),
                (_, HOUSE_LINE) => self.house_line(i, tx),
                _ => self.house_target(i, tx),
            };
        }
        let takes = import_uses(tx.op).is_some() && ((kind == Kind::Spot) == (tx.op == ROLL));
        if !takes {
            return Err(UNKNOWN_OP);
        }
        match tx.op {
            ROLL => self.roll(i, tx),
            RETIRE => self.retire(i),
            CLOSE => {
                let s = self.sec_mut(i);
                if s.phase != Phase::Open {
                    return Err(MARKET_CLOSED);
                }
                let (orders, lots) = s.empty();
                s.phase = Phase::Closed;
                s.record.n = tx.target;
                Ok(Done {
                    rested: orders,
                    notional: lots,
                    ..Done::default()
                })
            }
            SETTLE => {
                if tx.side > 1 {
                    return Err(BAD_SIDE);
                }
                if self.sec(i).phase == Phase::Final {
                    return Err(MARKET_CLOSED);
                }
                Ok(self.settle(i, tx))
            }
            _ if tx.side != 0 => Err(BAD_SIDE),
            ORACLE_PRICE if self.sec(i).phase != Phase::Open => Err(MARKET_CLOSED),
            ORACLE_PRICE => Ok(Done::default()),
            CREDIT => self.credit(i, tx.reserved[0]),
            ORACLE_OUT => self.oracle_out(i, tx),
            _ => self.house_revenue_import(i, tx),
        }
    }

    fn settle(&mut self, i: usize, tx: &Tx) -> Done {
        let s = self.sec_mut(i);
        let [lo, vpt, k] = s.terms;
        let value = tx.reserved[0];
        let per_lot = if value <= lo {
            0
        } else {
            let raw = u128::from(value - lo) * u128::from(k) / u128::from(vpt);
            u64::try_from(raw.min(T as u128 * u128::from(k))).expect("the cap fits u64")
        };
        let (orders, lots) = s.empty();
        let payouts: Vec<(u32, i64)> = std::mem::take(&mut s.net).into_iter().collect();
        s.record = Record {
            n: tx.target,
            value,
            k,
            s: per_lot,
            source: tx.side,
        };
        s.phase = Phase::Final;
        let (owner, line) = (s.credit_owner, s.credit_limit);
        s.credit_limit = 0;
        for (account, lots) in payouts {
            self.rows[account as usize].add(0, i128::from(lots) * i128::from(per_lot));
        }
        let mut done = Done {
            rested: orders,
            notional: lots,
            ..Done::default()
        };
        if owner != CREDIT_NONE {
            let paid = i128::from(self.rows[owner as usize].usdc);
            let real = paid - i128::from(line);
            if real >= 0 {
                self.rows[owner as usize].usdc = real as i64;
                self.total_usdc -= i128::from(line);
            } else {
                self.rows[owner as usize].usdc = 0;
                self.total_usdc -= paid;
                let d = u64::try_from(-real).expect("D fits u64");
                let total = u64::try_from(self.total_usdc).expect("the total fits u64");
                let s = self.sec_mut(i);
                s.short_d = d;
                s.short_r = total;
                done.fills = d as u32;
                done.filled = (d >> 32) as u32;
            }
        }
        done
    }

    fn credit(&mut self, i: usize, target: u64) -> Res {
        let s = self.sec(i);
        if s.phase == Phase::Final {
            return Err(MARKET_CLOSED);
        }
        if s.credit_owner == CREDIT_NONE {
            return Err(BAD_ACCOUNT);
        }
        let owner = s.credit_owner;
        let was = i128::from(s.credit_limit);
        let line = i128::from(target).max(was - self.free_of(owner, 0));
        if line > TOTAL_MAX || self.total_usdc + line - was > TOTAL_MAX {
            return Err(COLLATERAL_SHORT);
        }
        self.rows[owner as usize].add(0, line - was);
        self.total_usdc += line - was;
        let line = u64::try_from(line).expect("a line is at least 0");
        self.sec_mut(i).credit_limit = line;
        Ok(Done::notional(line))
    }

    fn oracle_out(&mut self, i: usize, tx: &Tx) -> Res {
        let (payee, n, amount) = (tx.account, tx.target, tx.reserved[0]);
        if payee >= self.config.accounts {
            return Err(BAD_ACCOUNT);
        }
        if amount == 0 {
            return Err(BAD_QTY);
        }
        let s = self.sec(i);
        if n < amount || n - amount != s.oracle_out || n > s.oracle_in {
            return Err(ORACLE_OUT_ORDER);
        }
        if self.total_usdc + i128::from(amount) > TOTAL_MAX {
            return Err(COLLATERAL_SHORT);
        }
        self.rows[payee as usize].add(0, i128::from(amount));
        self.total_usdc += i128::from(amount);
        self.sec_mut(i).oracle_out = n;
        Ok(Done::notional(amount))
    }

    fn house_revenue_import(&mut self, i: usize, tx: &Tx) -> Res {
        let s = self.sec(i);
        let (house, n, amount) = (tx.account, tx.target, tx.reserved[0]);
        if s.credit_owner == CREDIT_NONE || house != s.credit_owner {
            return Err(BAD_ACCOUNT);
        }
        if amount == 0 {
            return Err(BAD_QTY);
        }
        let dest = if tx.price == 0 {
            Some(i)
        } else {
            self.slot_of(tx.price)
        };
        let dest = dest
            .filter(|&d| self.sec(d).kind == Kind::Futures)
            .ok_or(BAD_MARKET)?;
        let after = self.sec(dest).oracle_in.checked_add(amount);
        if s.phase != Phase::Final || amount != self.house_revenue(s) || after != Some(n) {
            return Err(ORACLE_OUT_ORDER);
        }
        self.rows[house as usize].add(0, -i128::from(amount));
        self.total_usdc -= i128::from(amount);
        self.sec_mut(dest).oracle_in = n;
        Ok(Done::notional(amount))
    }

    fn retire(&mut self, i: usize) -> Res {
        let s = self.sec(i);
        let busy = s.phase != Phase::Final
            || s.live() != 0
            || s.oracle_in != s.oracle_out
            || s.credit_limit != 0
            || s.short_d != 0;
        if busy {
            return Err(SECTION_BUSY);
        }
        let market = s.market;
        self.slots[i] = None;
        for e in self.directory.iter_mut().filter(|e| e.market == market) {
            e.live = false;
        }
        Ok(Done::default())
    }

    // ---- contract 21: the spot house ---------------------------------------------

    /// The spot house's own LIMIT: a maker only, a bid costing at most
    /// min(target, ref) and an ask at least max(target, ref) (else
    /// CREDIT_OWNER, [`Section::house_inside`]), funded from the frees
    /// (a bid from its own cash, free USDC less the line, while the breaker
    /// holds). It never fills.
    fn house_limit(&mut self, i: usize, tx: &Tx) -> Res {
        let (side, price, qty, account) = (tx.side, tx.price, tx.qty, tx.account);
        let s = self.sec(i);
        let crosses = if side == 0 {
            s.book[1].keys().next().is_some_and(|&a| a <= price)
        } else {
            s.book[0].keys().next_back().is_some_and(|&b| b >= price)
        };
        let cost = s.cost(price);
        if crosses || !s.house_inside(side, cost) {
            return Err(CREDIT_OWNER);
        }
        let (need, free) = if side == 0 {
            let line = if s.frozen {
                i128::from(s.credit_limit)
            } else {
                0
            };
            (i128::from(qty) * cost, self.free_of(account, 0) - line)
        } else {
            (
                i128::from(qty) * i128::from(s.terms[2]),
                self.free_of(account, 1),
            )
        };
        if need > free {
            return Err(COLLATERAL_SHORT);
        }
        if s.live() >= self.config.orders {
            return Ok(Done {
                reason: REMAINDER_DROPPED,
                ..Done::default()
            });
        }
        let s = self.sec_mut(i);
        let position = s.executed;
        s.rest(
            side,
            price,
            Resting {
                position,
                account,
                remaining: qty,
            },
        );
        Ok(Done {
            rested: qty,
            ..Done::default()
        })
    }

    /// HOUSE_LINE: the futures CREDIT's rule on a spot section, the owner
    /// named; the first binds it (LIST's owner checks). While the breaker
    /// holds the line does not rise.
    fn house_line(&mut self, i: usize, tx: &Tx) -> Res {
        let account = tx.account;
        if account >= self.config.accounts {
            return Err(BAD_ACCOUNT);
        }
        let s = self.sec(i);
        if s.credit_owner == CREDIT_NONE {
            if self.house_of(account).is_some()
                || self.slots.iter().flatten().any(|s| s.footprint(account))
            {
                return Err(BAD_ACCOUNT);
            }
        } else if account != s.credit_owner {
            return Err(BAD_ACCOUNT);
        }
        let was = i128::from(s.credit_limit);
        let wanted = i128::from(tx.reserved[0]);
        let wanted = if s.frozen { wanted.min(was) } else { wanted };
        let line = wanted.max(was - self.free_of(account, 0));
        if line > TOTAL_MAX || self.total_usdc + line - was > TOTAL_MAX {
            return Err(COLLATERAL_SHORT);
        }
        self.rows[account as usize].add(0, line - was);
        self.total_usdc += line - was;
        let line = u64::try_from(line).expect("a line is at least 0");
        let s = self.sec_mut(i);
        s.credit_owner = account;
        s.credit_limit = line;
        Ok(Done::notional(line))
    }

    /// HOUSE_TARGET: a Meteora sample moves the target by [`house_follow`];
    /// the house's orders no longer inside ([`Section::house_inside`]) are
    /// removed, and every bid of the house when the breaker trips. `rested` = orders
    /// removed, `notional` = their lots.
    fn house_target(&mut self, i: usize, tx: &Tx) -> Res {
        let (n, t, price, window) = (tx.target, tx.nonce, tx.reserved[0], tx.reserved[1]);
        let s = self.sec(i);
        if n <= s.ref_n || t < s.ref_t {
            return Err(ORACLE_OUT_ORDER);
        }
        let reference = house_ref_cost(price, s.terms[2]);
        if price == 0
            || reference == 0
            || reference > TOTAL_MAX as u128
            || window == 0
            || window >= 1 << 32
        {
            return Err(BAD_PRICE);
        }
        let base = if s.target != 0 {
            s.target
        } else {
            u64::try_from(s.cost(SPOT_CENTRE)).expect("a valid grid's cost")
        };
        let reference = reference as u64;
        let (target, frozen) =
            house_follow(base, s.ref_t, reference, t, tx.account, window, tx.price);
        let trip = frozen && !s.frozen;
        let s = self.sec_mut(i);
        (s.target, s.reference, s.ref_n, s.ref_t, s.frozen) = (target, reference, n, t, frozen);
        let mut done = Done::default();
        let owner = s.credit_owner;
        if owner == CREDIT_NONE {
            return Ok(done);
        }
        let (lo, step) = (i128::from(s.terms[0]), i128::from(s.terms[1]));
        let (bid_max, ask_min) = (target.min(reference), target.max(reference));
        for side in 0..2 {
            let mut emptied = Vec::new();
            for (&p, level) in s.book[side].iter_mut() {
                let cost = lo + i128::from(p) * step;
                let out = if side == 0 {
                    trip || cost > i128::from(bid_max)
                } else {
                    cost < i128::from(ask_min)
                };
                if !out {
                    continue;
                }
                level.retain(|o| {
                    let keep = o.account != owner;
                    if !keep {
                        done.rested += 1;
                        done.notional += u64::from(o.remaining);
                    }
                    keep
                });
                if level.is_empty() {
                    emptied.push(p);
                }
            }
            for p in emptied {
                s.book[side].remove(&p);
            }
        }
        Ok(done)
    }

    fn roll(&mut self, i: usize, tx: &Tx) -> Res {
        let s = self.sec(i);
        if tx.target != s.rolls + 1 {
            return Err(ROLL_MISMATCH);
        }
        let next = rolled_grid(s.terms, s.roll_lots, s.roll_ticks);
        let s = self.sec_mut(i);
        let old = std::mem::take(&mut s.book);
        let (lo, step) = (i128::from(next[0]), i128::from(next[1]));
        let mut done = Done::default();
        for (side, levels) in old.into_iter().enumerate() {
            for (price, level) in levels {
                let cost = i128::from(s.terms[0]) + i128::from(price) * i128::from(s.terms[1]);
                let tick = (cost - lo) / step;
                if cost >= lo && (cost - lo) % step == 0 && tick <= T {
                    s.book[side].insert(tick as u32, level);
                } else {
                    done.rested += level.len() as u32;
                    done.notional += level.iter().map(|o| u64::from(o.remaining)).sum::<u64>();
                }
            }
        }
        s.terms = next;
        s.roll_lots = 0;
        s.roll_ticks = 0;
        s.rolls += 1;
        Ok(done)
    }

    fn list(&mut self, tx: &Tx) -> Result<(), u8> {
        self.import_form(tx)?;
        if tx.market == 0 || self.directory.iter().any(|e| e.market == tx.market) {
            return Err(BAD_MARKET);
        }
        let kind = match tx.side {
            0 => Kind::Futures,
            1 => Kind::Spot,
            _ => return Err(BAD_SIDE),
        };
        let free_slot = self.slots.iter().position(Option::is_none);
        let Some(slot) = free_slot.filter(|_| self.directory.len() < self.config.directory) else {
            return Err(SECTION_FULL);
        };
        let [a, b, c] = tx.reserved;
        let valid = match kind {
            Kind::Futures => b != 0 && c != 0 && c <= 1 << 32,
            Kind::Spot => grid_valid(a, b, c),
        };
        if !valid {
            return Err(BAD_PRICE);
        }
        let owner = tx.account;
        if owner != CREDIT_NONE {
            let taken = owner >= self.config.accounts
                || kind == Kind::Spot
                || self.house_of(owner).is_some()
                || self.slots.iter().flatten().any(|s| s.footprint(owner));
            if taken {
                return Err(BAD_ACCOUNT);
            }
        }
        self.slots[slot] = Some(Section {
            market: tx.market,
            kind,
            executed: 1,
            product: tx.price,
            expiry: tx.nonce,
            terms: tx.reserved,
            book: [BTreeMap::new(), BTreeMap::new()],
            net: BTreeMap::new(),
            roll_lots: 0,
            roll_ticks: 0,
            rolls: 0,
            phase: Phase::Open,
            record: Record::default(),
            credit_owner: owner,
            credit_limit: 0,
            short_d: 0,
            short_r: 0,
            oracle_in: 0,
            oracle_out: 0,
            target: 0,
            reference: 0,
            ref_n: 0,
            ref_t: 0,
            frozen: false,
        });
        self.directory.push(DirEntry {
            market: tx.market,
            kind,
            live: true,
            slot: slot as u32,
        });
        Ok(())
    }

    // ---- the harness's PLACE -----------------------------------------------------

    fn place(&mut self, slot: Option<usize>, tx: &Tx) -> Res {
        let i = slot.ok_or(BAD_MARKET)?;
        if tx.account >= self.config.accounts {
            return Err(BAD_ACCOUNT);
        }
        if tx.side > 1 {
            return Err(BAD_SIDE);
        }
        if tx.price >= TICKS {
            return Err(BAD_PRICE);
        }
        if tx.qty == 0 {
            return Err(BAD_QTY);
        }
        let s = self.sec_mut(i);
        let crosses = if tx.side == 0 {
            s.book[1].keys().next().is_some_and(|&ask| ask <= tx.price)
        } else {
            s.book[0]
                .keys()
                .next_back()
                .is_some_and(|&bid| bid >= tx.price)
        };
        if crosses {
            return Err(BAD_PRICE);
        }
        let position = s.executed;
        s.rest(
            tx.side,
            tx.price,
            Resting {
                position,
                account: tx.account,
                remaining: tx.qty,
            },
        );
        Ok(Done {
            rested: tx.qty,
            ..Done::default()
        })
    }

    // ---- checks ---------------------------------------------------------------

    /// Contract 1.4's invariants and the books' structure; the first broken.
    pub fn check(&self) -> Result<(), String> {
        let usdc: i128 = self.rows.iter().map(|r| i128::from(r.usdc)).sum();
        let amba: i128 = self.rows.iter().map(|r| i128::from(r.amba)).sum();
        if usdc != self.total_usdc || amba != self.total_amba {
            return Err("the rows do not sum to the totals".into());
        }
        if !(0..=TOTAL_MAX).contains(&self.total_usdc)
            || !(0..=TOTAL_MAX).contains(&self.total_amba)
        {
            return Err("a total outside 0..2^62".into());
        }
        for (a, row) in self.rows.iter().enumerate() {
            let (fu, fa) = self.free(a as u32);
            if row.usdc < 0 || row.amba < 0 || fu < 0 || fa < 0 {
                return Err(format!("account {a}: a negative balance or free"));
            }
        }
        for s in self.slots.iter().flatten() {
            if s.kind == Kind::Futures && s.net.values().map(|&n| i128::from(n)).sum::<i128>() != 0
            {
                return Err(format!("section {}: positions do not sum to 0", s.market));
            }
            if s.live() > self.config.orders {
                return Err(format!("section {}: more orders than slots", s.market));
            }
            let (bid, ask) = (s.book[0].keys().next_back(), s.book[1].keys().next());
            if matches!((bid, ask), (Some(b), Some(a)) if b >= a) {
                return Err(format!("section {}: the book is crossed", s.market));
            }
            if s.orders()
                .iter()
                .any(|(_, _, o)| o.remaining == 0 || o.position > s.executed)
            {
                return Err(format!("section {}: an order out of form", s.market));
            }
            // Contract 21.5: the spot house quotes inside its bounds.
            let house =
                self.config.spot_house && s.kind == Kind::Spot && s.credit_owner != CREDIT_NONE;
            let outside = s.orders().iter().any(|&(side, p, o)| {
                o.account == s.credit_owner && !s.house_inside(side, s.cost(p))
            });
            if house && outside {
                return Err(format!(
                    "section {}: a house order outside the target",
                    s.market
                ));
            }
        }
        Ok(())
    }
}
