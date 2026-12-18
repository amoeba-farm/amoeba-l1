//! The oracle service: one process beside each validator
//! (`tensor/release/docs/oracle.md`, section 1).
//!
//! It holds both lists, applies the lists' nodes in the order of an ordered
//! log, and after each node derives the 64-byte ring rows its validator's
//! card needs (`settle::RingRow`, as `tests/runtime_kernel_gpu.py`
//! `ring_post` posts them): the oracle price, the close, the settle.
//!
//! **The order is not agreed by anything yet.** The log comes from a test
//! sequencer ([`crate::feed`]), a labelled stand-in for list batches ordered
//! by the card's consensus (§1.2, option 3, not built). Four services given
//! one log write the same rows; a service given another log writes other
//! rows, which the card's ring check refuses.
use borsh::{BorshDeserialize, BorshSerialize};

use crate::lists::Lists;
use crate::oracle::stakers::StakersParams;
use crate::oracle::{live_value, Call, OracleList, PeriodStatus};
use crate::settle::{final_value, Terms, ValueSource, OP_CLOSE, OP_SETTLE};
use crate::stake::{Event, Lock, StakeList};
use crate::validators::{Configuration, ValidatorParams};
use crate::{Error, Id, Res};

/// The slot-guard price import (`settle/chain.cuh` `OP_ORACLE_PRICE`).
pub const OP_ORACLE_PRICE: u8 = 5;
/// The oracle's payout (tensor/release/docs/oracle.md section 8; settle/chain.cuh `OP_ORACLE_OUT`): account = the payee,
/// n = the payouts' running total after it, value = the amount.
pub const OP_ORACLE_OUT: u8 = 8;

/// A market of the card and the oracle period it settles on, with the
/// card's terms (the card's terms have no genesis field yet: these must be
/// the ones the runner gives `tc_runtime_settle`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Market {
    pub market: u32,
    pub product: [u8; 32],
    pub expiry: u64,
    pub lo_value: u64,
    pub value_per_tick: u64,
    pub k: u64,
}

/// Everything both lists start from.
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Genesis {
    pub time: u64,
    pub balances: Vec<(Id, u64)>,
    pub validators: ValidatorParams,
    pub cash: Vec<(Id, u64)>,
    pub stakers: StakersParams,
    /// The boards, their items and components: run with the authority the
    /// operator had, at genesis.
    pub setup: Vec<Call>,
    pub markets: Vec<Market>,
    /// Locked accounts (the reference profile). Not in the borsh form of
    /// `Genesis`: a log carries it after its entries, only when present, so
    /// a log without a lock has the same bytes as before it existed.
    #[borsh_skip]
    pub lock: Option<Lock>,
}

/// One node of one list. A staking node reads the oracle list's latest
/// position, an oracle node the staking list's (the sequencer's choice).
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Entry {
    Stake {
        events: Vec<(Id, Event)>,
    },
    Oracle {
        time: u64,
        calls: Vec<(Vec<Id>, Call)>,
    },
}

/// The ordered log. Its bytes: the genesis, the entries, then the lock only
/// if the genesis has one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Log {
    pub genesis: Genesis,
    pub entries: Vec<Entry>,
}

impl BorshSerialize for Log {
    fn serialize<W: std::io::Write>(&self, w: &mut W) -> std::io::Result<()> {
        self.genesis.serialize(w)?;
        self.entries.serialize(w)?;
        if let Some(lock) = &self.genesis.lock {
            lock.serialize(w)?;
        }
        Ok(())
    }
}

impl BorshDeserialize for Log {
    fn deserialize_reader<R: std::io::Read>(r: &mut R) -> std::io::Result<Self> {
        let mut genesis = Genesis::deserialize_reader(r)?;
        let entries = Vec::<Entry>::deserialize_reader(r)?;
        let mut rest = Vec::new();
        r.read_to_end(&mut rest)?;
        if !rest.is_empty() {
            genesis.lock = Some(Lock::try_from_slice(&rest)?);
        }
        Ok(Self { genesis, entries })
    }
}

impl Log {
    pub fn to_bytes(&self) -> Vec<u8> {
        borsh::to_vec(self).expect("a log serializes")
    }

    pub fn from_bytes(bytes: &[u8]) -> Res<Self> {
        Self::try_from_slice(bytes).map_err(|_| Error("not a log"))
    }
}

/// One ring row (`settle::RingRow`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Row {
    pub market: u32,
    pub op: u8,
    pub source: u8,
    pub n: u64,
    pub value: u64,
    /// An oracle payout's payee (`OP_ORACLE_OUT`, tensor/release/docs/oracle.md section 8): reserved bytes 0..4 of the ring row
    /// and the import body's account field. 0 in every other row.
    pub account: u32,
    /// A unified chain's import body fields past `account` (the unified
    /// contract 14.7):
    /// reserved bytes 4..8 `price`, 8..16 `nonce`, 16..24 `reserved[1]`
    /// (`r1`). Only the spot house's HOUSE_TARGET row sets them (its
    /// band_bps, the sample's time and window_s, section 21.3); 0 in every
    /// other row, so every other row's bytes are as before.
    pub price: u32,
    pub nonce: u64,
    pub r1: u64,
}

impl Row {
    /// market u32, op u8, source u8, 2 zero bytes, n u64, value u64, then
    /// the 40 reserved bytes: account u32, price u32, nonce u64, r1 u64 and
    /// 16 zero bytes, little-endian (`struct.pack('<IBBxxQQ', …) +
    /// bytes(40)` for a row that sets none of them).
    pub fn bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..4].copy_from_slice(&self.market.to_le_bytes());
        b[4] = self.op;
        b[5] = self.source;
        b[8..16].copy_from_slice(&self.n.to_le_bytes());
        b[16..24].copy_from_slice(&self.value.to_le_bytes());
        b[24..28].copy_from_slice(&self.account.to_le_bytes());
        b[28..32].copy_from_slice(&self.price.to_le_bytes());
        b[32..40].copy_from_slice(&self.nonce.to_le_bytes());
        b[40..48].copy_from_slice(&self.r1.to_le_bytes());
        b
    }

    /// The row under agreed node time (`TC_NODE_TIME` builds,
    /// `tensor/release/docs/oracle.md` section 3): the 64
    /// bytes of [`Row::bytes`] unchanged (their 40 spare bytes zero), then
    /// `posted_ms` (the service's host clock when it posts the row) and
    /// `due_ms` (a close: its market's expiry in ms; any other row 0), u64
    /// little-endian each: 80 bytes.
    pub fn bytes_timed(&self, posted_ms: u64, due_ms: u64) -> [u8; 80] {
        let mut b = [0u8; 80];
        b[..64].copy_from_slice(&self.bytes());
        b[64..72].copy_from_slice(&posted_ms.to_le_bytes());
        b[72..80].copy_from_slice(&due_ms.to_le_bytes());
        b
    }
}

#[derive(Clone, Debug, Default)]
struct MarketState {
    price: Option<u64>,
    closed: bool,
    settled: bool,
}

/// The service's state: both lists and what it has emitted.
#[derive(Clone)]
pub struct Service {
    pub lists: Lists,
    markets: Vec<(Market, MarketState)>,
    /// Every row emitted, in order.
    pub rows: Vec<Row>,
    /// Expiry at the time each close row was emitted (a weekly chain reuses the market id).
    close_expiries: std::collections::BTreeMap<(u32, u64), u64>,
    /// Each entry's results, for the record: (entry, per-event refusals).
    pub refused: Vec<(usize, usize, Error)>,
    entries: usize,
    /// How many of the oracle list's payouts have their row emitted.
    payouts_emitted: usize,
}

impl Service {
    /// How many nodes this service applied: the index the next node's refusals carry in [`Service::refused`].
    pub fn applied_entries(&self) -> usize {
        self.entries
    }

    pub fn new(g: &Genesis) -> Res<Self> {
        let stake = StakeList::genesis_with_validators(g.balances.iter().copied(), g.validators)?
            .with_lock(g.lock.clone());
        let oracle = OracleList::genesis_stakers(
            g.cash.iter().copied(),
            g.stakers.clone(),
            &g.setup,
            g.time,
        )?;
        Ok(Self {
            lists: Lists::genesis(stake, oracle, g.time),
            markets: g
                .markets
                .iter()
                .map(|m| (*m, MarketState::default()))
                .collect(),
            rows: Vec::new(),
            close_expiries: Default::default(),
            refused: Vec::new(),
            entries: 0,
            payouts_emitted: 0,
        })
    }

    /// Applies one node. A node the lists refuse stops the service: the log
    /// is meant to be agreed, so a refused node means this validator's log
    /// is not the network's.
    pub fn apply(&mut self, entry: &Entry) -> Res<Vec<Row>> {
        let index = self.entries;
        let results = match entry {
            Entry::Stake { events } => {
                let pos = self.lists.oracle_pos();
                self.lists.stake_node(events, pos)?
            }
            Entry::Oracle { time, calls } => {
                let pos = self.lists.stake_pos();
                self.lists.oracle_node(*time, calls, pos)?
            }
        };
        for (i, r) in results.into_iter().enumerate() {
            if let Err(e) = r {
                self.refused.push((index, i, e));
            }
        }
        self.entries += 1;
        let rows = match entry {
            Entry::Oracle { .. } => self.derive(),
            Entry::Stake { .. } => Vec::new(),
        };
        self.rows.extend(&rows);
        Ok(rows)
    }

    /// The rows due at the oracle list's latest position.
    fn derive(&mut self) -> Vec<Row> {
        let n = self.lists.oracle_pos() as u64;
        let time = self.lists.oracle_time();
        let oracle = self.lists.oracle_now();
        let mut out = Vec::new();
        for (m, st) in self.markets.iter_mut() {
            if st.settled && crate::time::is_weekly_expiry(m.expiry) {
                let next = crate::time::next_weekly_expiry(m.expiry);
                if oracle
                    .period(&m.product, next)
                    .is_some_and(|p| p.status == PeriodStatus::Live)
                {
                    m.expiry = next;
                    *st = MarketState::default();
                }
            }
            let period = oracle.period(&m.product, m.expiry);
            let row = |op, source, value| Row {
                market: m.market,
                op,
                source,
                n,
                value,
                account: 0,
                ..Default::default()
            };
            if time < m.expiry && !st.closed {
                if let Some(v) = period
                    .as_ref()
                    .filter(|p| p.status == PeriodStatus::Live)
                    .and_then(|_| live_value(oracle, &m.product, m.expiry))
                {
                    if st.price != Some(v) {
                        st.price = Some(v);
                        out.push(row(OP_ORACLE_PRICE, 0, v));
                    }
                }
            }
            if !st.closed && time >= m.expiry {
                st.closed = true;
                self.close_expiries.insert((m.market, n), m.expiry);
                out.push(row(OP_CLOSE, 0, 0));
            }
            if st.closed && !st.settled {
                let terms = Terms {
                    product: m.product,
                    expiry: m.expiry,
                    value_decimals: period.as_ref().map(|p| p.value_decimals).unwrap_or(0),
                    lo_value: m.lo_value,
                    value_per_tick: m.value_per_tick,
                    k: m.k,
                };
                let fallback = oracle.fallback_value(&m.product, m.expiry).map(|(v, _)| v);
                if let Some((value, source)) = final_value(period.as_ref(), fallback, &terms) {
                    st.settled = true;
                    let source = match source {
                        ValueSource::Oracle => 0,
                        ValueSource::Council => 1,
                    };
                    out.push(row(OP_SETTLE, source, value));
                }
            }
        }
        // Oracle cash's payouts (tensor/release/docs/oracle.md section 8): each one OP_ORACLE_OUT row for the chain's
        // market (a market chain has one), in order, n the payouts' running total after it. Every phase.
        let payouts = oracle.payouts();
        if let Some((m, _)) = self.markets.first() {
            for p in &payouts[self.payouts_emitted.min(payouts.len())..] {
                out.push(Row {
                    market: m.market,
                    op: OP_ORACLE_OUT,
                    source: 0,
                    n: p.n,
                    value: p.amount,
                    account: p.account,
                    ..Default::default()
                });
            }
        }
        self.payouts_emitted = payouts.len();
        out
    }

    /// The market's current definition, including the latest listing on a weekly chain.
    pub fn market(&self, id: u32) -> Option<Market> {
        self.markets
            .iter()
            .find(|(m, _)| m.market == id)
            .map(|(m, _)| *m)
    }

    /// Runs a whole log from its genesis.
    pub fn run(log: &Log) -> Res<Self> {
        let mut s = Self::new(&log.genesis)?;
        for e in &log.entries {
            s.apply(e)?;
        }
        Ok(s)
    }

    /// The committee of the staking list's latest configuration.
    pub fn committee(&self) -> Option<&Configuration> {
        let pos = self.lists.stake_pos() as u64;
        self.lists.stake_now().configuration_at(pos)
    }

    /// All rows, as the bytes a ring takes.
    pub fn row_bytes(&self) -> Vec<u8> {
        self.rows.iter().flat_map(|r| r.bytes()).collect()
    }

    /// All rows as a ring takes them on a card built with agreed node time
    /// (`TC_NODE_TIME`, tensor/release/docs/oracle.md section 3): 80
    /// bytes each, [`Row::bytes_timed`]: the 64 of `row_bytes` unchanged, then
    /// `posted_ms` (this host's clock when it writes the row, the caller's) and
    /// `due_ms` (a close: its market's expiry × 1000; any other row 0).
    /// One form for the binary and the runner (the merged tree's `due_ms` 0
    /// and node time's due close
    /// reconciled to node time's).
    pub fn row_bytes_timed(&self, posted_ms: u64) -> Vec<u8> {
        self.rows
            .iter()
            .flat_map(|r| {
                let due_ms = if r.op == OP_CLOSE {
                    self.close_expiries[&(r.market, r.n)] * 1000
                } else {
                    0
                };
                r.bytes_timed(posted_ms, due_ms)
            })
            .collect()
    }
}
