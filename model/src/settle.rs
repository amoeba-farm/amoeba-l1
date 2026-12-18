//! Settlement of a market (`tensor/release/docs/markets.md`, "Settlement").
//!
//! The rulebook a later GPU kernel must match byte for byte (owner, 16
//! November 2026: the pass over the account table runs on the card, given
//! one imported value; the CPU-side oracle list decides that value). The
//! model states the arithmetic, the market's phases, the two imports, the
//! checks a validator makes against its own oracle list, the council
//! fallback, and the after-state commitment, and it emits test vectors.
//!
//! **Settlement is a ledger**. It records what each
//! account is owed or owes inside its market. It pays nobody and moves no
//! funds: the chain has no funds, no cash leaves a market, and a negative
//! settled amount has nothing behind it.
use sha2::{Digest, Sha256};

use crate::oracle::records::Config;
use crate::oracle::{Period, PeriodStatus};
use crate::{Error, Id, Res};

/// The market's allocation sizes (`tc.cuh`): prices 0 to `TICKS - 1`.
pub const TICKS: u32 = 1024;
pub const ORDERS: usize = 4096;
pub const ACCOUNTS: usize = 1024;
/// Accounts or prices to a commitment leaf (format 2).
pub const GROUP: usize = 16;

pub const BID: u8 = 0;
pub const ASK: u8 = 1;

/// The new reject reason for every order and import a closed or final
/// market refuses (`tc.cuh` stops at 12; 13 is the maker-slots layer's
/// `SLOT_QUOTE`, so 14: tensor/release/docs/oracle.md).
pub const MARKET_CLOSED: u8 = 14;
/// The import ops (rows of the market's own stream).
pub const OP_CLOSE: u8 = 3;
pub const OP_SETTLE: u8 = 4;

/// A market's capped-future terms, fixed in its genesis (§3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Terms {
    pub product: [u8; 32],
    pub expiry: u64,
    pub value_decimals: u8,
    /// The oracle value that tick 0 stands for.
    pub lo_value: u64,
    /// Oracle units one tick spans.
    pub value_per_tick: u64,
    /// Fine units per tick in the settled amounts.
    pub k: u64,
}

impl Terms {
    /// RAMX, NANDX and BATX: derived by the approved method (§9.1), not
    /// individually confirmed. The same numbers for all three.
    pub fn derived(product: [u8; 32], expiry: u64) -> Self {
        Self {
            product,
            expiry,
            value_decimals: 6,
            lo_value: 0,
            value_per_tick: 200_000,
            k: 2_000,
        }
    }

    pub fn validate(&self) -> Res<()> {
        if self.value_per_tick == 0
            || self.k == 0
            || self.k > 1 << 32
            || self.value_decimals > crate::oracle::period::MAX_VALUE_DECIMALS
        {
            return Err(Error("invalid terms"));
        }
        Ok(())
    }

    /// The settlement per long lot, in fine units (§4):
    /// `min(floor((value - lo_value) * k / value_per_tick), (TICKS - 1) * k)`,
    /// and 0 at or below `lo_value`.
    pub fn per_lot(&self, value: u64) -> u64 {
        if value <= self.lo_value {
            return 0;
        }
        let fine = u128::from(value - self.lo_value) * u128::from(self.k)
            / u128::from(self.value_per_tick);
        let cap = u128::from(TICKS - 1) * u128::from(self.k);
        fine.min(cap) as u64
    }
}

/// One account's row before settlement (`tc.cuh` `Balance`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub net_lots: i64,
    pub cash_ticks: i64,
}

/// One account's settled amount in fine units:
/// `cash_ticks * k + net_lots * s`, exact in 128 bits (§4).
pub fn settled_amount(row: Row, k: u64, s: u64) -> i128 {
    i128::from(row.cash_ticks) * i128::from(k) + i128::from(row.net_lots) * i128::from(s)
}

/// The payout pass over a whole account table, as the kernel runs it: each
/// row on its own, so any order of the pass gives the same values.
pub fn settle_rows(rows: &[Row], k: u64, s: u64) -> Vec<i128> {
    rows.iter().map(|r| settled_amount(*r, k, s)).collect()
}

/// A resting order, in book order (bids then asks, price ascending, FIFO
/// within a price).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resting {
    pub side: u8,
    pub price: u32,
    pub position: u64,
    pub account: u32,
    pub remaining: u32,
}

/// Who fixed the value a market settles on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueSource {
    /// The oracle list's settled period.
    Oracle = 0,
    /// The council's value (the fallback, Solana's `CouncilSettle`).
    Council = 1,
}

/// What a final market records beside its settled rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settlement {
    /// The oracle list's position the value was read at.
    pub position: u64,
    pub source: ValueSource,
    pub value: u64,
    pub k: u64,
    pub s: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Phase {
    Open,
    /// Expiry reached at oracle position `.0`; the book is empty.
    Closed(u64),
    Final(Settlement),
}

/// An import's result, as its outcome row records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub accepted: bool,
    pub reason: u8,
    /// Orders removed.
    pub rested: u32,
    /// Lots removed.
    pub notional: u64,
}

impl Outcome {
    fn rejected() -> Self {
        Self {
            accepted: false,
            reason: MARKET_CLOSED,
            rested: 0,
            notional: 0,
        }
    }
}

/// The part of a market settlement touches: its terms, its phase, its
/// account rows and its book. Matching is not modelled; [`Market::trade`]
/// moves lots and cash as one fill of `tc.cuh` does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Market {
    pub terms: Terms,
    pub phase: Phase,
    rows: Vec<Row>,
    book: Vec<Resting>,
    settled: Vec<i128>,
    /// The latest oracle position this market's imports named.
    oracle_reads: u64,
}

impl Market {
    pub fn new(terms: Terms) -> Res<Self> {
        terms.validate()?;
        Ok(Self {
            terms,
            phase: Phase::Open,
            rows: vec![Row::default(); ACCOUNTS],
            book: Vec::new(),
            settled: Vec::new(),
            oracle_reads: 0,
        })
    }

    /// A market with these rows and this book, for vectors and tests.
    pub fn with_state(terms: Terms, rows: Vec<Row>, book: Vec<Resting>) -> Res<Self> {
        if rows.len() != ACCOUNTS || book.len() > ORDERS {
            return Err(Error("not the market's table sizes"));
        }
        let mut m = Self::new(terms)?;
        m.rows = rows;
        m.book = book;
        m.sort_book();
        Ok(m)
    }

    fn sort_book(&mut self) {
        self.book.sort_by_key(|o| (o.side, o.price, o.position));
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    pub fn book(&self) -> &[Resting] {
        &self.book
    }

    /// The settled amounts, once final; empty before.
    pub fn settled(&self) -> &[i128] {
        &self.settled
    }

    pub fn oracle_reads(&self) -> u64 {
        self.oracle_reads
    }

    /// Whether `OP_LIMIT` and `OP_CANCEL` may run (§5): only while open.
    pub fn trading(&self) -> Result<(), u8> {
        match self.phase {
            Phase::Open => Ok(()),
            _ => Err(MARKET_CLOSED),
        }
    }

    /// One fill: `buyer` takes `qty` lots from `seller` at `price` ticks.
    /// A self-trade changes nothing. Refused, changing nothing, on a bad
    /// account or price, an overflow, or a market not open.
    pub fn trade(&mut self, buyer: usize, seller: usize, qty: u32, price: u32) -> Res<()> {
        self.trading().map_err(|_| Error("the market is closed"))?;
        if buyer >= ACCOUNTS || seller >= ACCOUNTS || price >= TICKS || qty == 0 {
            return Err(Error("a bad fill"));
        }
        if buyer == seller {
            return Ok(());
        }
        let lots = i64::from(qty);
        let cash = lots * i64::from(price);
        let (b, s) = (self.rows[buyer], self.rows[seller]);
        let b2 = Row {
            net_lots: b.net_lots.checked_add(lots).ok_or(Error("overflow"))?,
            cash_ticks: b.cash_ticks.checked_sub(cash).ok_or(Error("overflow"))?,
        };
        let s2 = Row {
            net_lots: s.net_lots.checked_sub(lots).ok_or(Error("overflow"))?,
            cash_ticks: s.cash_ticks.checked_add(cash).ok_or(Error("overflow"))?,
        };
        self.rows[buyer] = b2;
        self.rows[seller] = s2;
        Ok(())
    }

    /// A resting order joins the book. Refused unless open.
    pub fn rest(&mut self, order: Resting) -> Res<()> {
        self.trading().map_err(|_| Error("the market is closed"))?;
        if order.side > ASK
            || order.price >= TICKS
            || order.account as usize >= ACCOUNTS
            || order.remaining == 0
            || self.book.len() >= ORDERS
        {
            return Err(Error("a bad order"));
        }
        self.book.push(order);
        self.sort_book();
        Ok(())
    }

    /// Every resting order leaves; nothing was reserved, so nothing is
    /// released. Returns (orders, lots) removed.
    fn empty_book(&mut self) -> (u32, u64) {
        let orders = self.book.len() as u32;
        let lots = self.book.iter().map(|o| u64::from(o.remaining)).sum();
        self.book.clear();
        (orders, lots)
    }

    /// `OP_CLOSE` naming oracle position `n`, after [`check_close`] passed.
    pub fn close(&mut self, n: u64) -> Outcome {
        if self.phase != Phase::Open {
            return Outcome::rejected();
        }
        let (rested, notional) = self.empty_book();
        self.phase = Phase::Closed(n);
        self.oracle_reads = n;
        Outcome {
            accepted: true,
            reason: 0,
            rested,
            notional,
        }
    }

    /// `OP_SETTLE` naming oracle position `n`, after [`check_settle`]
    /// passed: the book empties, every row is settled in place, the market
    /// is final.
    pub fn settle(&mut self, n: u64, value: u64, source: ValueSource) -> Outcome {
        if matches!(self.phase, Phase::Final(_)) {
            return Outcome::rejected();
        }
        let (rested, notional) = self.empty_book();
        let s = self.terms.per_lot(value);
        self.settled = settle_rows(&self.rows, self.terms.k, s);
        self.phase = Phase::Final(Settlement {
            position: n,
            source,
            value,
            k: self.terms.k,
            s,
        });
        self.oracle_reads = n;
        Outcome {
            accepted: true,
            reason: 0,
            rested,
            notional,
        }
    }
}

// ------------------------------------------------------------ the CPU side

/// Council values, each with the oracle position it was recorded at, as
/// the oracle list keeps them (§6, approved Q5).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CouncilValues {
    values: std::collections::BTreeMap<([u8; 32], u64), (u64, u64)>,
}

impl CouncilValues {
    /// `CouncilValue { product, expiry, value, expected_epoch }` at oracle
    /// position `position`, node time `now`, under the council in
    /// `config`, signed by `signers`. Solana's `CouncilSettle` refusals.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        config: &Config,
        signers: &[Id],
        expected_epoch: u64,
        period: Option<&Period>,
        terms: &Terms,
        now: u64,
        position: u64,
        value: u64,
    ) -> Res<()> {
        let seats = config
            .council
            .iter()
            .filter(|s| signers.contains(s))
            .count();
        if seats < 3 || config.council_epoch != expected_epoch || expected_epoch == 0 {
            return Err(Error("a council value takes three council seats"));
        }
        let period = period.ok_or(Error("no such period"))?;
        if settled_for(period, terms) {
            return Err(Error("the oracle has settled the period"));
        }
        if now < terms.expiry && period.status != PeriodStatus::Failed {
            return Err(Error("not expired"));
        }
        let key = (terms.product, terms.expiry);
        if self.values.contains_key(&key) {
            return Err(Error("a council value is already recorded"));
        }
        self.values.insert(key, (value, position));
        Ok(())
    }

    /// The council's value for the market's period as of oracle position
    /// `position`.
    pub fn at(&self, terms: &Terms, position: u64) -> Option<u64> {
        self.values
            .get(&(terms.product, terms.expiry))
            .filter(|(_, at)| *at <= position)
            .map(|(v, _)| *v)
    }
}

fn settled_for(period: &Period, terms: &Terms) -> bool {
    period.status == PeriodStatus::Settled && period.value_decimals == terms.value_decimals
}

/// What the oracle list exports for a market at a position (§6): the
/// period's settled value in the market's decimals, else the council's
/// value, else nothing. The settled value is the oracle's own: formed over
/// the settlement window (the last seven days before expiry), never a last
/// print.
pub fn final_value(
    period: Option<&Period>,
    council: Option<u64>,
    terms: &Terms,
) -> Option<(u64, ValueSource)> {
    let (value, source) = if let Some(v) = council {
        (v, ValueSource::Council)
    } else {
        let p = period.filter(|p| settled_for(p, terms))?;
        (p.settlement_value, ValueSource::Oracle)
    };
    let value = if crate::time::is_weekly_expiry(terms.expiry) {
        let hi = terms
            .lo_value
            .saturating_add(terms.value_per_tick.saturating_mul(u64::from(TICKS - 1)));
        value.clamp(terms.lo_value, hi)
    } else {
        value
    };
    Some((value, source))
}

/// What a validator reads of its own oracle list at a position.
pub trait OracleAt {
    /// The time position `n` carries; `None` when the list has no such
    /// position.
    fn time_at(&self, n: u64) -> Option<u64>;
    /// The market's period at position `n`.
    fn period_at(&self, n: u64, product: &[u8; 32], expiry: u64) -> Option<Period>;
}

impl OracleAt for crate::lists::Lists {
    fn time_at(&self, n: u64) -> Option<u64> {
        self.oracle_time_at(n as usize)
    }

    fn period_at(&self, n: u64, product: &[u8; 32], expiry: u64) -> Option<Period> {
        self.oracle_at(n as usize)?.period(product, expiry)
    }
}

fn check_position(m: &Market, oracle: &dyn OracleAt, n: u64) -> Res<u64> {
    let time = oracle.time_at(n).ok_or(Error("no such oracle position"))?;
    if n < m.oracle_reads {
        return Err(Error("an earlier oracle position than one already named"));
    }
    Ok(time)
}

/// A validator's check of an `OP_CLOSE` row naming position `n` (§6).
pub fn check_close(m: &Market, oracle: &dyn OracleAt, n: u64) -> Res<()> {
    let time = check_position(m, oracle, n)?;
    if time < m.terms.expiry {
        return Err(Error("not expired at that position"));
    }
    Ok(())
}

/// A validator's check of an `OP_SETTLE` row naming position `n` with
/// `value` and `source` (§6): exactly what its own oracle list exports
/// there.
pub fn check_settle(
    m: &Market,
    oracle: &dyn OracleAt,
    councils: &CouncilValues,
    n: u64,
    value: u64,
    source: ValueSource,
) -> Res<()> {
    check_position(m, oracle, n)?;
    let period = oracle.period_at(n, &m.terms.product, m.terms.expiry);
    match final_value(period.as_ref(), councils.at(&m.terms, n), &m.terms) {
        None => Err(Error("no final value at that position")),
        Some(v) if v == (value, source) => Ok(()),
        Some(_) => Err(Error("not the value the oracle list holds")),
    }
}

// ------------------------------------------------------------ commitment

fn domain(name: &str) -> [u8; 32] {
    let mut d = [0u8; 32];
    assert!(name.len() < 32);
    d[..name.len()].copy_from_slice(name.as_bytes());
    d
}

fn sha(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

fn node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    sha(&[&domain("amoeba/tensor/merkle-node/v2"), left, right])
}

/// RFC 6962 §2.1 over already-hashed leaves, as format 2.
pub fn tree(leaves: &[[u8; 32]]) -> [u8; 32] {
    match leaves.len() {
        0 => sha(&[&domain("amoeba/tensor/merkle-empty/v2")]),
        1 => leaves[0],
        n => {
            let split = 1usize << (usize::BITS - 1 - (n - 1).leading_zeros());
            node(&tree(&leaves[..split]), &tree(&leaves[split..]))
        }
    }
}

/// Format 2's accounts leaf of the open rows (for cross-checks).
pub fn accounts_leaf(g: usize, rows: &[Row]) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/accounts-leaf/v2").to_vec();
    data.extend((g as u32).to_le_bytes());
    for r in &rows[g * GROUP..(g + 1) * GROUP] {
        data.extend(r.net_lots.to_le_bytes());
        data.extend(r.cash_ticks.to_le_bytes());
    }
    sha(&[&data])
}

/// The 16 bytes the kernel writes over an account's row.
pub fn settled_bytes(v: i128) -> [u8; 16] {
    v.to_le_bytes()
}

/// A settled leaf (§7).
pub fn settled_leaf(g: usize, settled: &[i128]) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/settled-leaf/v1").to_vec();
    data.extend((g as u32).to_le_bytes());
    for v in &settled[g * GROUP..(g + 1) * GROUP] {
        data.extend(settled_bytes(*v));
    }
    sha(&[&data])
}

pub fn settled_leaves(settled: &[i128]) -> Vec<[u8; 32]> {
    (0..settled.len() / GROUP)
        .map(|g| settled_leaf(g, settled))
        .collect()
}

/// A final market's root (§7), given its id, executed count and stream
/// digest (both include the settle event; the stream digest is the GPU's).
pub fn final_root(
    market: u32,
    executed: u64,
    digest: &[u8; 32],
    settlement: &Settlement,
    settled: &[i128],
) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/market-settled/v1").to_vec();
    data.extend(market.to_le_bytes());
    data.extend(executed.to_le_bytes());
    data.extend(digest);
    for n in [TICKS, ORDERS as u32, ACCOUNTS as u32, GROUP as u32] {
        data.extend(n.to_le_bytes());
    }
    data.extend(settlement.position.to_le_bytes());
    data.push(settlement.source as u8);
    data.extend(settlement.value.to_le_bytes());
    data.extend(settlement.k.to_le_bytes());
    data.extend(settlement.s.to_le_bytes());
    data.extend(tree(&settled_leaves(settled)));
    sha(&[&data])
}

/// Commitment format B (no running market digest): [`final_root`]'s bytes
/// with domain `amoeba/tensor/market-settled/b1` and the final node's event
/// root `events` where v1 has the stream digest.
pub fn final_root_b1(
    market: u32,
    executed: u64,
    events: &[u8; 32],
    settlement: &Settlement,
    settled: &[i128],
) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/market-settled/b1").to_vec();
    data.extend(market.to_le_bytes());
    data.extend(executed.to_le_bytes());
    data.extend(events);
    for n in [TICKS, ORDERS as u32, ACCOUNTS as u32, GROUP as u32] {
        data.extend(n.to_le_bytes());
    }
    data.extend(settlement.position.to_le_bytes());
    data.push(settlement.source as u8);
    data.extend(settlement.value.to_le_bytes());
    data.extend(settlement.k.to_le_bytes());
    data.extend(settlement.s.to_le_bytes());
    data.extend(tree(&settled_leaves(settled)));
    sha(&[&data])
}

/// Format 2's levels leaf: the resting orders at prices
/// `g * GROUP .. (g + 1) * GROUP` on `side`, in book order.
pub fn levels_leaf(book: &[Resting], side: u8, g: usize) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/levels-leaf/v2").to_vec();
    data.extend(u32::from(side).to_le_bytes());
    data.extend((g as u32).to_le_bytes());
    for price in (g * GROUP) as u32..((g + 1) * GROUP) as u32 {
        let level: Vec<&Resting> = book
            .iter()
            .filter(|o| o.side == side && o.price == price)
            .collect();
        data.extend((level.len() as u32).to_le_bytes());
        for o in level {
            data.extend(o.position.to_le_bytes());
            data.extend(o.account.to_le_bytes());
            data.extend(o.remaining.to_le_bytes());
        }
    }
    sha(&[&data])
}

/// Format B's market-state root: format 2's market root header without the
/// stream digest, domain `amoeba/tensor/market-state/b1`.
pub fn market_state_b1(
    market: u32,
    executed: u64,
    live: u32,
    accounts_root: &[u8; 32],
    bid_root: &[u8; 32],
    ask_root: &[u8; 32],
) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/market-state/b1").to_vec();
    data.extend(market.to_le_bytes());
    data.extend(executed.to_le_bytes());
    for n in [TICKS, ORDERS as u32, ACCOUNTS as u32, GROUP as u32, live] {
        data.extend(n.to_le_bytes());
    }
    data.extend(accounts_root);
    data.extend(bid_root);
    data.extend(ask_root);
    sha(&[&data])
}

/// Format B's closed root: `market-closed/b1 || market-state/b1 root ||
/// n u64 || events 32`.
pub fn closed_root_b1(state_b1: &[u8; 32], n: u64, events: &[u8; 32]) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/market-closed/b1").to_vec();
    data.extend(state_b1);
    data.extend(n.to_le_bytes());
    data.extend(events);
    sha(&[&data])
}

/// Format B with chunked price levels (label b2, `TC_CHUNKED_LEVELS`;
/// tensor/release/docs/state-commitments.md): the closed root is
/// [`closed_root_b1`]'s hash over the b2 market root
/// ([`crate::levels::market_root_b2`]), so only its input changes. The final
/// root covers the settled rows and the event root, never the book: it is
/// [`final_root_b1`] unchanged.
pub fn closed_root_b2(state_b2: &[u8; 32], n: u64, events: &[u8; 32]) -> [u8; 32] {
    closed_root_b1(state_b2, n, events)
}

/// The chunked-levels vector file (`model/vectors/settlement-b2.txt`, new):
/// per v1 case, the final root ([`final_root_b1`], the same bytes as
/// settlement-v2.txt's) and the closed root over the b2 market root of the
/// case's rows and an empty book (a close removes every resting order); then
/// one closed root over a deep book (`levels::vectors_b2`'s MARKET_B2_DEEP
/// state), which tests/chunked_levels_model.py recomputes.
pub fn vectors_b2() -> String {
    use crate::levels;
    let mut out = String::from(
        "# Settlement vectors b2 (format B with chunked price levels, TC_CHUNKED_LEVELS):\n\
         # tensor/release/docs/state-commitments.md. The cases are v1's.\n\
         # events = SHA-256(\"settlement-v2 events \" || case name), ASCII (as v2).\n\
         # final:  final_root_b1(market, executed, events, settlement, settled) (unchanged by b2).\n\
         # closed: closed_root_b2(levels::market_root_b2(market, executed, live=0, the rows before\n\
         #         settlement, an empty book), n=position, events).\n\
         # deep:   closed_root_b2 over levels::vectors_b2's MARKET_B2_DEEP state, n=2101,\n\
         #         events = SHA-256(\"settlement-b2 deep events\").\n\
         # Generated by tensor-model settle::vectors_b2():\n\
         #   SETTLEMENT_VECTORS_B2_WRITE=1 cargo test --test settle\n\
         # a test fails on any change.\n",
    );
    for c in cases() {
        let t = c.terms;
        let s = t.per_lot(c.value);
        let settled = settle_rows(&c.rows, t.k, s);
        let settlement = Settlement {
            position: c.position,
            source: c.source,
            value: c.value,
            k: t.k,
            s,
        };
        let events = sha_of("settlement-v2 events ", c.name);
        out += &format!("case {}\n", c.name);
        out += &format!(
            "final market=7 executed={} events={} root={}\n",
            c.executed,
            hex(&events),
            hex(&final_root_b1(
                7,
                c.executed,
                &events,
                &settlement,
                &settled
            ))
        );
        let rows = &c.rows;
        let balance = |a: u32| {
            rows.get(a as usize)
                .map(|r| (r.net_lots, r.cash_ticks))
                .unwrap_or((0, 0))
        };
        let state = levels::market_root_b2(7, c.executed, 0, &balance, &levels::MapBook::default());
        out += &format!(
            "closed market=7 executed={} live=0 n={} state={} root={}\n",
            c.executed,
            c.position,
            hex(&state),
            hex(&closed_root_b2(&state, c.position, &events))
        );
    }
    let deep = levels::vectors_b2()
        .into_iter()
        .find(|(k, _)| k == "MARKET_B2_DEEP")
        .expect("MARKET_B2_DEEP")
        .1;
    let events = sha(&[b"settlement-b2 deep events"]);
    out += &format!(
        "deep market=3 executed=2100 live=2098 n=2101 events={} state={} root={}\n",
        hex(&events),
        hex(&deep),
        hex(&closed_root_b2(&deep, 2101, &events))
    );
    out
}

/// An outcome row's 32-byte head (`tc.cuh` `apply_event`): position u64,
/// status u8 (0 accepted, 1 rejected), reason u8, pad u16, fills u32,
/// filled u32, rested u32, notional u64, all little-endian. An import row
/// has no fills.
pub fn import_head(position: u64, o: &Outcome) -> [u8; 32] {
    let mut h = [0u8; 32];
    h[..8].copy_from_slice(&position.to_le_bytes());
    h[8] = u8::from(!o.accepted);
    h[9] = o.reason;
    h[20..24].copy_from_slice(&o.rested.to_le_bytes());
    h[24..].copy_from_slice(&o.notional.to_le_bytes());
    h
}

/// Format B's event leaf of an import row:
/// `SHA-256(event-leaf/b1 || request 32 || head 32)`.
pub fn import_leaf_b1(request: &[u8; 32], head: [u8; 32]) -> [u8; 32] {
    sha(&[&domain("amoeba/tensor/event-leaf/b1"), request, &head])
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// One vector case: a market's state before `OP_SETTLE` and the value.
pub struct Case {
    pub name: &'static str,
    pub terms: Terms,
    pub rows: Vec<Row>,
    pub value: u64,
    pub source: ValueSource,
    pub position: u64,
    pub executed: u64,
    pub digest: [u8; 32],
}

/// The cases the vector file holds.
pub fn cases() -> Vec<Case> {
    let product = [0x52; 32];
    let expiry = 1_806_537_600;
    let derived = Terms::derived(product, expiry);
    let fine = Terms {
        k: 1,
        value_per_tick: 1_000_000,
        lo_value: 50_000_000,
        ..derived
    };
    // A few accounts trading as fills do: sums of lots and cash are zero.
    let mut traded = Market::new(derived).unwrap();
    for (b, s, q, p) in [
        (1usize, 2usize, 10u32, 500u32),
        (3, 1, 4, 520),
        (2, 4, 7, 480),
        (1023, 0, 1, 1023),
        (0, 1023, 2, 0),
        (5, 6, u32::MAX, 1023),
    ] {
        traded.trade(b, s, q, p).unwrap();
    }
    // Extreme rows: the 128-bit bound, not reachable by fills.
    let mut extreme = vec![Row::default(); ACCOUNTS];
    extreme[0] = Row {
        net_lots: i64::MAX,
        cash_ticks: i64::MIN,
    };
    extreme[1] = Row {
        net_lots: i64::MIN,
        cash_ticks: i64::MAX,
    };
    extreme[17] = Row {
        net_lots: -1,
        cash_ticks: 1,
    };
    let mut digest = [0u8; 32];
    digest[0] = 0xd1;
    let case = |name, terms, rows: Vec<Row>, value, source| Case {
        name,
        terms,
        rows,
        value,
        source,
        position: 42,
        executed: 1_000,
        digest,
    };
    vec![
        case(
            "traded-mid",
            derived,
            traded.rows().to_vec(),
            100_123_456,
            ValueSource::Oracle,
        ),
        case(
            "traded-below-lo",
            fine,
            traded.rows().to_vec(),
            49_999_999,
            ValueSource::Oracle,
        ),
        case(
            "traded-cap",
            derived,
            traded.rows().to_vec(),
            999_000_000,
            ValueSource::Council,
        ),
        case(
            "traded-fine-floor",
            fine,
            traded.rows().to_vec(),
            50_999_999,
            ValueSource::Oracle,
        ),
        case(
            "extreme",
            Terms {
                k: 1 << 32,
                ..derived
            },
            extreme,
            u64::MAX,
            ValueSource::Oracle,
        ),
        case(
            "empty",
            derived,
            vec![Row::default(); ACCOUNTS],
            100_000_000,
            ValueSource::Oracle,
        ),
    ]
}

/// The vector file's text (`model/vectors/settlement-v1.txt`). Rows and
/// settled amounts are listed only where non-zero; every other row is zero
/// before and after. Every leaf is listed.
pub fn vectors() -> String {
    vectors_in(
        String::from(
            "# Settlement vectors v1: tensor/release/docs/markets.md, Settlement.\n\
             # Generated by tensor-model settle::vectors(); a test fails on any change.\n",
        ),
        false,
    )
}

fn sha_of(prefix: &str, name: &str) -> [u8; 32] {
    sha(&[prefix.as_bytes(), name.as_bytes()])
}

/// The format B vector file (`model/vectors/settlement-v2.txt`): v1's cases
/// line for line, but the `final` line carries `events` and
/// [`final_root_b1`], and each case adds a `closed` line ([`closed_root_b1`]
/// over the case's rows before settlement, an empty book) and an
/// `event_leaf` line ([`import_leaf_b1`] of the settle import row).
pub fn vectors_v2() -> String {
    vectors_in(
        String::from(
            "# Settlement vectors v2 (commitment format B, no running market digest):\n\
             # tensor/release/docs/markets.md, Settlement, with the final node's event\n\
             # root in place of the stream digest. The cases are v1's.\n\
             # events  = SHA-256(\"settlement-v2 events \" || case name), ASCII.\n\
             # request = SHA-256(\"settlement-v2 request \" || case name), ASCII.\n\
             # final:      final_root_b1(market, executed, events, settlement, settled).\n\
             # closed:     closed_root_b1(market_state_b1(market, executed, live=0, accounts root\n\
             #             of the rows before settlement, bid root, ask root of an empty book), n=position, events).\n\
             # event_leaf: head = position executed, status 0, reason 0, rested 0, notional 0;\n\
             #             leaf = import_leaf_b1(request, head).\n\
             # Generated by tensor-model settle::vectors_v2():\n\
             #   SETTLEMENT_VECTORS_V2_WRITE=1 cargo test --test settle\n\
             # a test fails on any change.\n",
        ),
        true,
    )
}

fn vectors_in(mut out: String, b1: bool) -> String {
    for c in cases() {
        let t = c.terms;
        let s = t.per_lot(c.value);
        let settled = settle_rows(&c.rows, t.k, s);
        let settlement = Settlement {
            position: c.position,
            source: c.source,
            value: c.value,
            k: t.k,
            s,
        };
        out += &format!("case {}\n", c.name);
        out += &format!(
            "terms lo_value={} value_per_tick={} k={} ticks={}\n",
            t.lo_value, t.value_per_tick, t.k, TICKS
        );
        out += &format!(
            "import position={} source={} value={}\n",
            c.position, c.source as u8, c.value
        );
        out += &format!("s {s}\n");
        for (a, r) in c.rows.iter().enumerate() {
            if *r != Row::default() {
                out += &format!("row {a} {} {}\n", r.net_lots, r.cash_ticks);
            }
        }
        for (a, v) in settled.iter().enumerate() {
            if *v != 0 {
                out += &format!("settled {a} {v} {}\n", hex(&settled_bytes(*v)));
            }
        }
        out += &format!("sum {}\n", settled.iter().sum::<i128>());
        let leaves = settled_leaves(&settled);
        for (g, l) in leaves.iter().enumerate() {
            out += &format!("leaf {g} {}\n", hex(l));
        }
        out += &format!("accounts_root {}\n", hex(&tree(&leaves)));
        if !b1 {
            out += &format!(
                "final market=7 executed={} digest={} root={}\n",
                c.executed,
                hex(&c.digest),
                hex(&final_root(7, c.executed, &c.digest, &settlement, &settled))
            );
            continue;
        }
        let events = sha_of("settlement-v2 events ", c.name);
        out += &format!(
            "final market=7 executed={} events={} root={}\n",
            c.executed,
            hex(&events),
            hex(&final_root_b1(
                7,
                c.executed,
                &events,
                &settlement,
                &settled
            ))
        );
        let accounts: Vec<[u8; 32]> = (0..ACCOUNTS / GROUP)
            .map(|g| accounts_leaf(g, &c.rows))
            .collect();
        let side = |side| {
            let leaves: Vec<[u8; 32]> = (0..TICKS as usize / GROUP)
                .map(|g| levels_leaf(&[], side, g))
                .collect();
            tree(&leaves)
        };
        let state = market_state_b1(7, c.executed, 0, &tree(&accounts), &side(BID), &side(ASK));
        out += &format!(
            "closed market=7 executed={} live=0 n={} state={} root={}\n",
            c.executed,
            c.position,
            hex(&state),
            hex(&closed_root_b1(&state, c.position, &events))
        );
        let request = sha_of("settlement-v2 request ", c.name);
        let head = import_head(
            c.executed,
            &Outcome {
                accepted: true,
                reason: 0,
                rested: 0,
                notional: 0,
            },
        );
        out += &format!(
            "event_leaf request={} head={} leaf={}\n",
            hex(&request),
            hex(&head),
            hex(&import_leaf_b1(&request, head))
        );
    }
    out
}
