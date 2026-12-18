//! Worm VM v2 rows on a VM-on market (`TC_WORM_VM`;
//! docs/worm.md): WORM_UPLOAD_PART,
//! WORM_REGISTER, WORM_CONTROL (kinds 19-21) and the leader's WORM_TICK rows
//! (22), replayed through the reference crate's own transitions
//! (`tensor_worm_vm::coreb`): staging, the funded registry, the tick adapter
//! (`market::apply_tick`, `cancel_all`). Since 9 December a TICK applied at P
//! places its surviving fresh orders inside its own event, the j-th at P + j
//! (no slot rows): the event takes positions P ..= P + n. Kind 23 (the slot
//! rows before that) is no kind: it parses as no request does (MALFORMED).
//! No v2 rule is restated here: this module carries each row to the crate, in
//! the sink's order (`worm/worm_vm_auth.cuh`), and the crate's result back into
//! the view's market (`Market::take_cb`), as the sink's market view does.
//!
//! The opening. Core B has no AMBA balance and no account hierarchy: a market's
//! v2 opening names the owners' worm-stake funds, the sub-accounts allocated to
//! them, the tick capacity and margin, the stake rules and (a test chain without
//! an oracle) the mark (`tc_live_sink_worm_vm_open`, `TC_TERM_WORM_VM_OPEN`).
//! None of it is in the mirror's `genesis.json`, and neither is a funded
//! market's opening collateral, so it comes from the optional
//! `--worm-vm-open ID=SPEC` input (`Opening::parse`).
//!
//! The block hash. A TICK's block hash is the state's history before it: the
//! last position's event leaf (format B, `auth.cuh record`). A VM-on market
//! keeps that history here (`WormVm::recorded`) for every row this reader
//! applies, a tick's placements included (`coreb::leaf`: the TICK's leaf at P
//! binds the manifest head after the whole tick, each placement's binds the
//! tick id and its index); rows it does not decode stop the replay anyway.
use crate::auth::{Applied, Refused};
use crate::journal::{domain, Id};
use crate::market::{Market, Outcome, ACCOUNTS};
use sha2::{Digest, Sha256};
use tensor_worm_vm::coreb::{
    bundle, leaf, manifest,
    market::{self as cb, TickOutcome},
    registry::{Applied as Effect, Bank, Refusal, StakeParams, TEST_STAKE},
    staging::Staged,
    wire,
};
use tensor_worm_vm::tick::Registry;

pub const WORM_UPLOAD_PART: u32 = wire::KIND_UPLOAD_PART;
pub const WORM_REGISTER: u32 = wire::KIND_REGISTER;
pub const WORM_CONTROL: u32 = wire::KIND_CONTROL;
/// The leader's row (auth_wire.cuh): unsigned, account 0, session 0, a 64-byte body.
pub const WORM_TICK: u32 = 22;

/// The sink's capacities (coreb/API.md): staged parts and registry entries.
pub const STAGING_CAPACITY: usize = 1024;
pub const REGISTRY_CAPACITY: usize = 80;

pub fn is_kind(kind: u32) -> bool {
    (WORM_UPLOAD_PART..=WORM_TICK).contains(&kind)
}
pub fn leader_row(kind: u32) -> bool {
    kind == WORM_TICK
}

/// A v2 refusal (coreb `Outcome` class 2: WORM_REFUSED, no position, no nonce
/// used), with the reply's `control` (`cls << 8 | code`, the crate's codes).
fn refused(code: u8) -> Refused {
    Refused::WormRefused {
        control: 2 << 8 | u32::from(code),
    }
}
/// A v2 body the v2 layer finds malformed (class 1: MALFORMED, no position).
fn malformed(m: wire::Malformed) -> Refused {
    Refused::WormMalformed {
        control: 1 << 8 | u32::from(bundle::malformed_code(m)),
    }
}
fn refusal(r: Refusal) -> Refused {
    refused(bundle::refusal_code(r))
}

/// A market's v2 opening, in `TC_TERM_WORM_VM_OPEN`'s form
/// (`funds;allocations;units;margin_bps[;params[;mark]]`, worm_vm_host.py),
/// with one field of this reader's after it: `rows`, the opening's collateral
/// (`account=atoms,...`), which a funded market's genesis gives and this
/// reader has no other source for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opening {
    pub funds: Vec<(u32, u64)>,
    pub allocations: Vec<(u32, u32)>,
    pub units: u64,
    pub margin_bps: u32,
    pub params: Option<StakeParams>,
    /// The opening's mark (TEST); 0: none until an oracle import.
    pub mark: u16,
    pub rows: Vec<(u32, i64)>,
}

fn pairs<A: std::str::FromStr, B: std::str::FromStr>(
    text: &str,
    what: &str,
) -> Result<Vec<(A, B)>, String> {
    text.split(',')
        .filter(|x| !x.is_empty())
        .map(|item| {
            let (a, b) = item
                .split_once('=')
                .ok_or(format!("worm vm opening: {what} item {item:?} is not a=b"))?;
            match (a.trim().parse(), b.trim().parse()) {
                (Ok(a), Ok(b)) => Ok((a, b)),
                _ => Err(format!("worm vm opening: {what} item {item:?}")),
            }
        })
        .collect()
}

impl Opening {
    pub fn parse(spec: &str) -> Result<Opening, String> {
        let f: Vec<&str> = spec.split(';').collect();
        if f.len() < 4 || f.len() > 7 {
            return Err(
                "worm vm opening: funds;allocations;units;margin_bps[;params[;mark[;rows]]]".into(),
            );
        }
        let number = |text: &str, what: &str| {
            text.trim()
                .parse::<u64>()
                .map_err(|_| format!("worm vm opening: {what} {text:?}"))
        };
        let params = match f.get(4).filter(|x| !x.is_empty()) {
            None => None,
            Some(text) => {
                let v = text
                    .split(',')
                    .map(|x| number(x, "params"))
                    .collect::<Result<Vec<u64>, String>>()?;
                let word = |i: usize| {
                    u32::try_from(v[i]).map_err(|_| format!("worm vm opening: params[{i}]"))
                };
                if v.len() != 7 {
                    return Err("worm vm opening: params are 7 integers".into());
                }
                Some(StakeParams {
                    min_slot_stake: v[0],
                    notional_per_amba: v[1],
                    levels_base: word(2)?,
                    levels_step: word(3)?,
                    levels_max: word(4)?,
                    epoch_ms: v[5],
                    fault_limit: word(6)?,
                })
            }
        };
        let mark = match f.get(5).filter(|x| !x.is_empty()) {
            None => 0,
            Some(text) => u16::try_from(number(text, "mark")?)
                .map_err(|_| "worm vm opening: mark".to_string())?,
        };
        Ok(Opening {
            funds: pairs(f[0], "funds")?,
            allocations: pairs(f[1], "allocations")?,
            units: number(f[2], "units")?,
            margin_bps: u32::try_from(number(f[3], "margin_bps")?)
                .map_err(|_| "worm vm opening: margin_bps".to_string())?,
            params,
            mark,
            rows: match f.get(6) {
                Some(text) => pairs(text, "rows")?,
                None => Vec::new(),
            },
        })
    }
}

/// One v2 row's summary, for display and for comparing with the validators'
/// `worm vm watch` lines (active count, manifest head, subroot).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WormEvent {
    /// The row's outcome code (its leaf's `rested`; the reply's control is 0):
    /// staged 0 / already staged 1, REGISTER's part count, the orders a PAUSE
    /// or a whole withdrawal cancelled, a TICK's placement count n (its event
    /// takes positions P ..= P + n).
    pub code: u32,
    /// The manifest head after the row (what its leaf binds; a TICK's: after
    /// the whole tick, its placements included).
    pub head: Id,
    pub manifest_len: usize,
    pub active: usize,
    /// After a REGISTER, CONTROL or TICK: the active subroot, zero when none
    /// is active (as `tc_live_sink_worm_vm_read`); `None` for the other kinds,
    /// which do not change it.
    pub subroot: Option<Id>,
    pub tick: Option<TickSummary>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TickSummary {
    pub tick_id: u64,
    pub time_ms: u64,
    pub admitted: Vec<u64>,
    pub tripped: Vec<u64>,
    pub intents: usize,
    pub clearing_tick: Option<u16>,
    /// (buyer account, seller account, lots) at the clearing tick.
    pub fills: Vec<(u32, u32, u32)>,
    /// The orders placed inside the event, the j-th (from 1) at `tick_id + j`.
    pub placements: usize,
    pub dropped_crossing: usize,
}

/// One VM-on market's v2 state: the reference's bank, the opening's tick
/// parameters and the stream's history.
#[derive(Clone, Debug)]
pub struct WormVm {
    pub bank: Bank,
    pub units: u64,
    pub margin_bps: u16,
    /// The history before the next row: the last position's event leaf.
    pub history: Id,
}

impl WormVm {
    /// The bank `tc_live_sink_worm_vm_open` builds from `o`, refused where it
    /// refuses; `market` takes the opening's collateral rows.
    pub fn open(chain: Id, o: &Opening, market: &mut Market) -> Result<WormVm, String> {
        if o.margin_bps == 0 || o.margin_bps > 10_000 || o.mark > 1022 {
            return Err("worm vm opening: margin_bps in 1..=10000, mark in 0..=1022".into());
        }
        let mut bank = Bank::new(chain, market.market, STAGING_CAPACITY, REGISTRY_CAPACITY);
        if let Some(p) = o.params {
            if p.min_slot_stake == 0 || p.epoch_ms == 0 {
                return Err("worm vm opening: a zero slot minimum or epoch".into());
            }
            bank.params = p;
        } else {
            bank.params = TEST_STAKE;
        }
        for &(owner, amba) in &o.funds {
            if owner >= ACCOUNTS {
                return Err(format!("worm vm opening: owner {owner} past the accounts"));
            }
            bank.set_funds(owner, amba);
        }
        for &(sub, owner) in &o.allocations {
            if sub >= ACCOUNTS || owner >= ACCOUNTS || sub == owner {
                return Err(format!("worm vm opening: allocation {sub}={owner}"));
            }
            bank.allocations.insert(sub, owner);
        }
        if o.mark != 0 {
            bank.mark = Some(o.mark);
        }
        for &(account, collateral) in &o.rows {
            let Some(b) = market.accounts.get_mut(account as usize) else {
                return Err(format!("worm vm opening: row {account} past the accounts"));
            };
            b.cash_ticks = collateral;
        }
        Ok(WormVm {
            bank,
            units: o.units,
            margin_bps: o.margin_bps as u16,
            history: [0; 32],
        })
    }

    pub fn bound(&self, account: u32) -> bool {
        self.bank.is_bound(account)
    }

    /// WORM_UPLOAD_PART: staged (code 0) or already staged (1); the caller
    /// takes the position.
    pub fn upload(&mut self, bytes: &[u8]) -> Result<u32, Refused> {
        let part = wire::parse_part(bytes).map_err(malformed)?;
        match self.bank.upload(part) {
            Ok(Staged::Added) => Ok(0),
            Ok(Staged::Present) => Ok(1),
            Ok(Staged::Full) => Err(refusal(Refusal::StagingFull)),
            Err(r) => Err(refusal(r)),
        }
    }

    /// WORM_REGISTER or WORM_CONTROL from `signer`, after the request's own
    /// rules: every v2 rule before the first change (refused: nothing
    /// changed), then the effects. The code is REGISTER's part count, or the
    /// orders a PAUSE or a whole withdrawal cancelled (at the row's position).
    pub fn signed(
        &mut self,
        market: &mut Market,
        signer: u32,
        kind: u32,
        body: &[u8],
    ) -> Result<u32, Refused> {
        if kind == WORM_REGISTER {
            let r = wire::Register::from_bytes(body).map_err(malformed)?;
            let live = if r.sub_account < ACCOUNTS {
                market
                    .resting()
                    .iter()
                    .filter(|o| o.account == r.sub_account)
                    .count() as u32
            } else {
                0
            };
            let row = market.row(r.sub_account);
            return match self.bank.register(signer, &r, row, live) {
                Ok(Effect::Registered { parts, .. }) => Ok(parts as u32),
                Ok(_) => Err(Refused::CorruptState),
                Err(e) => Err(refusal(e)),
            };
        }
        let c = wire::Control::from_bytes(body).map_err(malformed)?;
        match self.bank.control(signer, &c).map_err(refusal)? {
            Effect::Paused { .. } | Effect::Unstaked { staked: 0, .. } => {
                let sub = self.bank.worms[&c.worm_id].sub_account;
                let before = market.cb_market();
                let mut after = before.clone();
                let n = cb::cancel_all(&mut after, sub);
                market
                    .take_cb(&before, &after)
                    .map_err(|_| Refused::CorruptState)?;
                Ok(n as u32)
            }
            _ => Ok(0),
        }
    }

    /// WORM_TICK: one logical tick at P = executed + 1 (tick id P, block hash
    /// the history before it, the leader-stamped time from the row), whose
    /// surviving fresh orders rest in the same event, the j-th at P + j:
    /// `executed` ends at P + n. Refused: no position, nothing changed. The
    /// code is n, the tick's placement count.
    pub fn tick(
        &mut self,
        market: &mut Market,
        time_ms: u64,
    ) -> Result<(u32, TickOutcome), Refused> {
        let input = cb::TickInput {
            tick_id: market.executed + 1,
            block_hash: self.history,
            max_tick_compute_units: self.units,
            initial_margin_bps: self.margin_bps,
            time_ms,
        };
        let before = market.cb_market();
        let mut after = before.clone();
        let o = cb::apply_tick(&mut self.bank, &mut after, &input)
            .map_err(|t| refused(bundle::tick_refusal_code(t)))?;
        let n = o.placements.len() as u32;
        market
            .take_cb(&before, &after)
            .map_err(|_| Refused::CorruptState)?;
        if o.position != input.tick_id || market.executed != input.tick_id + u64::from(n) {
            return Err(Refused::CorruptState);
        }
        Ok((n, o))
    }

    /// After a row took its position (`auth.cuh record`): the history becomes
    /// its event leaf, and an applied v2 row (one with a summary: its control
    /// is 0, its code in the summary) gets the v2 leaf and the rest of its
    /// summary. A TICK's code is its placement count n: positions P + 1 ..=
    /// P + n follow its own, each with `coreb::leaf::placement_leaf`, and the
    /// history ends at the last (`auth/record.cuh worm_vm_placed`). A paired
    /// root's REGISTER or CONTROL that only opened its backup context
    /// (AWAITING_BACKUP) has none: a control leaf.
    pub fn recorded(&mut self, a: &mut Applied) {
        let kind = a.parsed.kind;
        let Some(e) = a.worm.as_deref_mut() else {
            // A trade's leaf with its fills; any other row's a control leaf.
            self.history = match &a.outcome {
                Some(o) => trade_leaf(&a.request, o),
                None => control_leaf(&a.request, a.position, kind, a.control),
            };
            return;
        };
        let m = manifest::encode(&self.bank);
        let head = manifest::head_of(&m);
        self.history = worm_leaf(&head, &a.request, a.position, kind, e.code);
        // A tick's placements follow at P + 1 ..= P + n: the history is the last one's leaf.
        if kind == WORM_TICK && e.code > 0 {
            self.history = leaf::placement_leaf(a.position, e.code);
        }
        e.head = head;
        e.manifest_len = m.len();
        e.active = self.bank.active_count();
        if matches!(kind, WORM_REGISTER | WORM_CONTROL | WORM_TICK) {
            e.subroot = subroot(&self.bank);
        }
    }
}

/// The active subroot of a bank, as `tc_live_sink_worm_vm_read` reports it:
/// zero when no worm is active, else the reference registry's subroot over the
/// bank's worms (restored as `apply_tick` restores them).
pub fn subroot(bank: &Bank) -> Option<Id> {
    if bank.active_count() == 0 {
        return Some([0; 32]);
    }
    let mut registry = Registry::default();
    for w in bank.worms.values() {
        let image = [w.header.to_bytes().as_slice(), &w.code, &w.weights].concat();
        registry.restore(bank.market, &image, &w.state).ok()?;
    }
    Some(registry.subroot(bank.market))
}

/// A worm's status as shown: active, paused (stake still held) or stopped
/// (its whole stake withdrawn).
pub fn status(header_active: u8, staked: u64) -> &'static str {
    if header_active == 1 {
        "active"
    } else if staked == 0 {
        "stopped"
    } else {
        "paused"
    }
}

// ---- Format B event leaves (commitment/format_b.cuh, auth.cuh record) ----------------------------------------------

/// The head status of a row that is not a trade (auth.cuh CONTROL_STATUS).
pub const CONTROL_STATUS: u8 = 2;
const STATUS_ACCEPTED: u8 = 0;
const STATUS_REJECTED: u8 = 1;

/// tc::Outcome's first 32 bytes: position u64, status u8, reason u8, pad u16,
/// fills u32, filled u32, rested u32, notional u64.
#[allow(clippy::too_many_arguments)]
pub fn outcome_head(
    position: u64,
    status: u8,
    reason: u8,
    fills: u32,
    filled: u32,
    rested: u32,
    notional: u64,
) -> [u8; 32] {
    let mut h = [0u8; 32];
    h[..8].copy_from_slice(&position.to_le_bytes());
    h[8] = status;
    h[9] = reason;
    h[12..16].copy_from_slice(&fills.to_le_bytes());
    h[16..20].copy_from_slice(&filled.to_le_bytes());
    h[20..24].copy_from_slice(&rested.to_le_bytes());
    h[24..32].copy_from_slice(&notional.to_le_bytes());
    h
}

/// leaf = H("amoeba/tensor/event-leaf/b1" || request hash || fills (24 B each) || head).
pub fn event_leaf(request: &Id, fills: &[[u8; 24]], head: &[u8; 32]) -> Id {
    let mut h = Sha256::new();
    h.update(domain("amoeba/tensor/event-leaf/b1"));
    h.update(request);
    for f in fills {
        h.update(f);
    }
    h.update(head);
    h.finalize().into()
}

pub fn control_leaf(request: &Id, position: u64, kind: u32, control: u32) -> Id {
    event_leaf(
        request,
        &[],
        &outcome_head(position, CONTROL_STATUS, 0, 0, kind, control, 0),
    )
}

/// A v2 row's leaf (`worm_vm_leaf`; the reference's `coreb::leaf::row_leaf`):
/// a control leaf whose request is
/// H(pad32("amoeba/tensor/worm-vm-leaf/v2") || request id || manifest head).
pub fn worm_leaf(head: &Id, request: &Id, position: u64, kind: u32, code: u32) -> Id {
    leaf::row_leaf(head, request, position, kind, code)
}

/// A trade's leaf (`tc::apply_event` under format B): its fill records
/// (maker position u64, maker account, price, qty, 0) then its outcome.
pub fn trade_leaf(request: &Id, o: &Outcome) -> Id {
    let fills: Vec<[u8; 24]> = o
        .fills
        .iter()
        .map(|f| {
            let mut b = [0u8; 24];
            b[..8].copy_from_slice(&f.maker_position.to_le_bytes());
            b[8..12].copy_from_slice(&f.maker_account.to_le_bytes());
            b[12..16].copy_from_slice(&f.price.to_le_bytes());
            b[16..20].copy_from_slice(&f.qty.to_le_bytes());
            b
        })
        .collect();
    let status = if o.rejected {
        STATUS_REJECTED
    } else {
        STATUS_ACCEPTED
    };
    let head = outcome_head(
        o.position,
        status,
        o.reason,
        fills.len() as u32,
        o.filled,
        o.rested,
        o.notional,
    );
    event_leaf(request, &fills, &head)
}

#[cfg(test)]
mod tests {
    //! A VM-on market's stream, replayed by the view (`chain::replay_events`,
    //! one row at a time) beside the reference: the crate's bank and Core B
    //! market driven directly, the way `coreb::bundle::Script` drives them
    //! (REST and FILL for the external trades), with each positioned row's
    //! event leaf computed here from format_b_model.py's byte layouts. After
    //! every row the book, the rows, the fills, the position, the manifest
    //! head, the subroot and the history must be equal.
    use super::*;
    use crate::auth::{request, trade_body, State, GRANT, TRADE};
    use crate::chain::{replay_events, Event, Fill};
    use crate::market::{Tx, ASK, BID, OP_LIMIT};
    use tensor_worm_vm::coreb::{
        fixtures::{self, Spec, CHAIN, MARKET, MIN},
        market::{place, CbMarket, CbOrder, TickInput},
        registry::{Funded, CO_K},
        wire::{Authority, Control, Operation, Register, OBJECT_IMAGE},
    };

    const UNITS: u64 = 2 * 65_536; // at most 16 orders placed a tick (placement_bound)
    const OWNER: u32 = 10;
    const OTHER: u32 = 11;
    const SUB: u32 = 20;
    const SUB2: u32 = 21;
    const TRADER: u32 = 5;
    const COLLATERAL: i64 = 1_000_000_000;
    const MARK: u16 = 300;

    // ---- The reference's leaves: format_b_model.py outcome_head / event_leaf / control_leaf ----
    fn pad32(text: &str) -> Vec<u8> {
        let mut d = text.as_bytes().to_vec();
        d.resize(32, 0);
        d
    }
    fn sha(parts: &[&[u8]]) -> Id {
        let mut h = Sha256::new();
        for p in parts {
            h.update(p);
        }
        h.finalize().into()
    }
    #[allow(clippy::too_many_arguments)]
    fn head(
        p: u64,
        status: u8,
        reason: u8,
        fills: u32,
        filled: u32,
        rested: u32,
        notional: u64,
    ) -> Vec<u8> {
        // struct.pack("<QBBHIIIQ", ...)
        let mut b = p.to_le_bytes().to_vec();
        b.extend([status, reason, 0, 0]);
        for v in [fills, filled, rested] {
            b.extend(v.to_le_bytes());
        }
        b.extend(notional.to_le_bytes());
        b
    }
    fn leaf(request: &[u8], fills: &[Vec<u8>], head: &[u8]) -> Id {
        let joined: Vec<u8> = fills.concat();
        sha(&[
            &pad32("amoeba/tensor/event-leaf/b1"),
            request,
            &joined,
            head,
        ])
    }
    fn control(request: &[u8], p: u64, kind: u32, control: u32) -> Id {
        leaf(request, &[], &head(p, 2, 0, 0, kind, control, 0))
    }
    fn v2(request: &[u8], manifest: &Id, p: u64, kind: u32, code: u32) -> Id {
        let bound = sha(&[&pad32("amoeba/tensor/worm-vm-leaf/v2"), request, manifest]);
        control(&bound, p, kind, code)
    }
    /// Placement j's leaf at position `tick + j` (auth/record.cuh worm_vm_placed): a control
    /// head over sha256(pad32("amoeba/tensor/worm-vm-place/v2") || tick LE64 || j LE32).
    fn placed(tick: u64, j: u32) -> Id {
        let request = sha(&[
            &pad32("amoeba/tensor/worm-vm-place/v2"),
            &tick.to_le_bytes(),
            &j.to_le_bytes(),
        ]);
        leaf(
            &request,
            &[],
            &head(tick + u64::from(j), 2, 0, 0, WORM_TICK, j, 0),
        )
    }
    fn fill_record(position: u64, account: u32, price: u32, qty: u32) -> Vec<u8> {
        let mut b = position.to_le_bytes().to_vec();
        for v in [account, price, qty, 0] {
            b.extend(v.to_le_bytes());
        }
        b
    }
    fn id_of(bytes: &[u8]) -> Id {
        let signed = u32::from_le_bytes(bytes[96..100].try_into().unwrap()) as usize + 104;
        wire::request_id(&bytes[..signed])
    }

    struct Reference {
        bank: Bank,
        market: CbMarket,
        history: Id,
        /// (taker position, buyer or taker, seller or maker, tick, lots, batch)
        fills: Vec<(u64, u32, u32, u32, u32, bool)>,
    }

    struct Pair {
        view: State,
        events: Vec<Event>,
        fills: Vec<Fill>,
        r: Reference,
        rows: usize,
    }

    fn opening() -> Opening {
        Opening::parse(&format!(
            "{OWNER}={},{OTHER}={};{SUB}={OWNER},{SUB2}={OTHER};{UNITS};10000;;{MARK};\
             {SUB}={COLLATERAL},{SUB2}={COLLATERAL},{TRADER}={COLLATERAL}",
            3 * MIN,
            MIN
        ))
        .unwrap()
    }

    impl Pair {
        fn new() -> Pair {
            let view = State::open(CHAIN, MARKET, Some(&opening())).unwrap();
            let mut bank = Bank::new(CHAIN, MARKET, 1024, 80);
            bank.set_funds(OWNER, 3 * MIN);
            bank.set_funds(OTHER, MIN);
            bank.allocations.insert(SUB, OWNER);
            bank.allocations.insert(SUB2, OTHER);
            bank.mark = Some(MARK);
            let accounts = [SUB, SUB2, TRADER]
                .into_iter()
                .map(|a| {
                    (
                        a,
                        Funded {
                            net_lots: 0,
                            collateral: COLLATERAL,
                        },
                    )
                })
                .collect();
            let market = CbMarket {
                market: MARKET,
                executed: 0,
                accounts,
                book: Vec::new(),
                order_capacity: 4096,
                house: None,
            };
            let p = Pair {
                view,
                events: Vec::new(),
                fills: Vec::new(),
                r: Reference {
                    bank,
                    market,
                    history: [0; 32],
                    fills: Vec::new(),
                },
                rows: 0,
            };
            p.compare("opening");
            p
        }
        fn w(&self) -> &WormVm {
            self.view.worm.as_deref().unwrap()
        }

        /// The row through the view's replay: applied (one more position) or not.
        fn replay(&mut self, bytes: &[u8], applied: bool) {
            self.replay_n(bytes, u64::from(applied));
        }
        /// The row through the view's replay, taking `positions` positions (a
        /// TICK: 1 + its placements; 0: not applied).
        fn replay_n(&mut self, bytes: &[u8], positions: u64) {
            let applied = positions > 0;
            let before = self.view.market.executed;
            let n = replay_events(
                &mut self.view,
                &[bytes.to_vec()],
                [1; 32],
                self.rows as u64,
                true,
                &mut self.events,
                &mut self.fills,
            )
            .unwrap();
            self.rows += 1;
            assert_eq!(
                n,
                u64::from(!applied),
                "row {} applied: {applied}",
                self.rows
            );
            assert_eq!(self.view.market.executed, before + positions);
        }
        /// A refused row: its control (or refusal) first, on a copy, then the replay.
        fn refused(&mut self, bytes: &[u8], why: Refused) {
            assert_eq!(self.view.clone().apply(bytes).unwrap_err(), why);
            self.replay(bytes, false);
        }

        fn compare(&self, at: &str) {
            let (v, r) = (&self.view, &self.r);
            assert_eq!(v.market.executed, r.market.executed, "{at}: position");
            let mut book: Vec<CbOrder> = v.market.cb_market().book;
            book.sort_by_key(|o| o.position);
            let mut want = r.market.book.clone();
            want.sort_by_key(|o| o.position);
            assert_eq!(book, want, "{at}: book");
            for a in [SUB, SUB2, TRADER, OWNER, OTHER] {
                let want = r.market.accounts.get(&a).copied().unwrap_or_default();
                assert_eq!(v.market.row(a), want, "{at}: row {a}");
            }
            assert_eq!(
                v.market.cb_market().accounts,
                r.market.accounts,
                "{at}: rows"
            );
            assert_eq!(
                manifest::head(&self.w().bank),
                manifest::head(&r.bank),
                "{at}: manifest head"
            );
            assert_eq!(subroot(&self.w().bank), subroot(&r.bank), "{at}: subroot");
            assert_eq!(self.w().history, r.history, "{at}: history");
            let fills: Vec<_> = self
                .fills
                .iter()
                .map(|f| {
                    (
                        f.taker_position,
                        f.taker_account,
                        f.maker_account,
                        f.price,
                        f.qty,
                        f.batch,
                    )
                })
                .collect();
            assert_eq!(fills, r.fills, "{at}: fills");
        }

        /// An applied v2 row: control 0, its code in `rested` (and its leaf).
        fn applied_code(&self, code: u32) {
            let e = self.events.last().unwrap();
            assert_eq!((e.control, e.rested), (0, code));
            assert_eq!(e.worm.as_ref().unwrap().code, code);
        }

        fn grant(&mut self, account: u32, nonce: u64) {
            let b = request(
                &CHAIN,
                GRANT,
                MARKET,
                account,
                nonce,
                nonce,
                &[account as u8; 32],
                700,
            );
            self.replay(&b, true);
            self.r.market.executed += 1;
            self.r.history = control(&id_of(&b), self.r.market.executed, GRANT, 0);
            self.compare("grant");
        }

        fn trade_bytes(
            account: u32,
            session: u64,
            nonce: u64,
            side: u8,
            price: u32,
            qty: u32,
        ) -> Vec<u8> {
            let t = Tx {
                op: OP_LIMIT,
                side,
                market: MARKET,
                account,
                price,
                qty,
                nonce,
                ..Default::default()
            };
            request(
                &CHAIN,
                TRADE,
                MARKET,
                account,
                nonce,
                session,
                &trade_body(&t),
                64,
            )
        }
        /// An external limit order that rests whole (nothing crosses).
        fn rest(&mut self, account: u32, session: u64, nonce: u64, side: u8, price: u32, qty: u32) {
            let b = Self::trade_bytes(account, session, nonce, side, price, qty);
            self.replay(&b, true);
            self.r.market.executed += 1;
            let position = self.r.market.executed;
            self.r.market.book.push(CbOrder {
                position,
                account,
                side,
                tick: price as u16,
                remaining: qty,
            });
            self.r.history = leaf(&id_of(&b), &[], &head(position, 0, 0, 0, 0, qty, 0));
            self.compare("rest");
        }
        /// An external limit order that fills `qty` against the one resting
        /// order at `maker` (Core B pays the maker's own tick) and rests nothing.
        fn take(&mut self, account: u32, session: u64, nonce: u64, maker: u64, qty: u32) {
            let o = *self
                .r
                .market
                .book
                .iter()
                .find(|o| o.position == maker)
                .unwrap();
            assert!(qty <= o.remaining);
            let b = Self::trade_bytes(account, session, nonce, o.side ^ 1, u32::from(o.tick), qty);
            self.replay(&b, true);
            self.r.market.executed += 1;
            let position = self.r.market.executed;
            // bundle::Script::fill, exactly.
            let signed = if o.side == BID {
                -i64::from(qty)
            } else {
                i64::from(qty)
            };
            let cash = signed * i64::from(o.tick) * CO_K;
            let t = self.r.market.accounts.entry(account).or_default();
            t.net_lots += signed;
            t.collateral -= cash;
            let m = self.r.market.accounts.entry(o.account).or_default();
            m.net_lots -= signed;
            m.collateral += cash;
            let at = self
                .r
                .market
                .book
                .iter()
                .position(|x| x.position == maker)
                .unwrap();
            self.r.market.book[at].remaining -= qty;
            if self.r.market.book[at].remaining == 0 {
                self.r.market.book.remove(at);
            }
            let (buyer, seller) = if o.side == ASK {
                (account, o.account)
            } else {
                (o.account, account)
            };
            let _ = (buyer, seller);
            self.r
                .fills
                .push((position, account, o.account, u32::from(o.tick), qty, false));
            let f = fill_record(maker, o.account, u32::from(o.tick), qty);
            self.r.history = leaf(
                &id_of(&b),
                &[f],
                &head(
                    position,
                    0,
                    0,
                    1,
                    qty,
                    0,
                    u64::from(qty) * u64::from(o.tick),
                ),
            );
            self.compare("take");
        }

        fn upload(&mut self, bytes: &[u8]) {
            let part = wire::parse_part(bytes).unwrap();
            let code = match self.r.bank.upload(part).unwrap() {
                Staged::Added => 0,
                _ => 1,
            };
            self.replay(bytes, true);
            self.r.market.executed += 1;
            let p = self.r.market.executed;
            self.r.history = v2(
                &id_of(bytes),
                &manifest::head(&self.r.bank),
                p,
                WORM_UPLOAD_PART,
                code,
            );
            self.applied_code(code);
            self.compare("upload");
        }

        fn signed_bytes(
            kind: u32,
            account: u32,
            nonce: u64,
            session: u64,
            body: [u8; 64],
        ) -> Vec<u8> {
            let sig = vec![0xAB; if session == 0 { 700 } else { 64 }];
            wire::signed_request(kind, CHAIN, MARKET, account, nonce, session, body, sig).to_bytes()
        }
        fn register(&mut self, signer: u32, nonce: u64, body: Register) -> Result<u32, u32> {
            let b = Self::signed_bytes(WORM_REGISTER, signer, nonce, 0, body.to_bytes());
            let live = self
                .r
                .market
                .book
                .iter()
                .filter(|o| o.account == body.sub_account)
                .count() as u32;
            let row = self
                .r
                .market
                .accounts
                .get(&body.sub_account)
                .copied()
                .unwrap_or_default();
            match self.r.bank.register(signer, &body, row, live) {
                Ok(Effect::Registered { parts, .. }) => {
                    self.replay(&b, true);
                    self.r.market.executed += 1;
                    let p = self.r.market.executed;
                    self.r.history = v2(
                        &id_of(&b),
                        &manifest::head(&self.r.bank),
                        p,
                        WORM_REGISTER,
                        parts as u32,
                    );
                    self.applied_code(parts as u32);
                    self.compare("register");
                    Ok(parts as u32)
                }
                Ok(_) => unreachable!(),
                Err(e) => {
                    let control = 2 << 8 | u32::from(bundle::refusal_code(e));
                    self.refused(&b, Refused::WormRefused { control });
                    self.compare("register refused");
                    Err(control)
                }
            }
        }
        fn control(&mut self, signer: u32, nonce: u64, session: u64, c: Control) -> u32 {
            let b = Self::signed_bytes(WORM_CONTROL, signer, nonce, session, c.to_bytes());
            let code = match self.r.bank.control(signer, &c).unwrap() {
                Effect::Paused { .. } | Effect::Unstaked { staked: 0, .. } => {
                    let sub = self.r.bank.worms[&c.worm_id].sub_account;
                    cb::cancel_all(&mut self.r.market, sub) as u32
                }
                _ => 0,
            };
            self.replay(&b, true);
            self.r.market.executed += 1;
            let p = self.r.market.executed;
            self.r.history = v2(
                &id_of(&b),
                &manifest::head(&self.r.bank),
                p,
                WORM_CONTROL,
                code,
            );
            self.applied_code(code);
            self.compare("control");
            code
        }

        fn leader(kind: u32, number: u64, session: u64, time_ms: u64) -> Vec<u8> {
            let mut body = [0u8; 64];
            if kind == WORM_TICK {
                body[..8].copy_from_slice(&time_ms.to_le_bytes());
            }
            request(&CHAIN, kind, MARKET, 0, number, session, &body, 0)
        }
        /// A TICK row: applied or refused as the reference decides. Applied at P, it
        /// takes P ..= P + n, its placements resting inside the event.
        fn tick(&mut self, number: u64, time_ms: u64) -> Option<TickOutcome> {
            let b = Self::leader(WORM_TICK, number, 0, time_ms);
            let input = TickInput {
                tick_id: self.r.market.executed + 1,
                block_hash: self.r.history,
                max_tick_compute_units: UNITS,
                initial_margin_bps: 10_000,
                time_ms,
            };
            match cb::apply_tick(&mut self.r.bank, &mut self.r.market, &input) {
                Ok(o) => {
                    let p = o.position;
                    let n = o.placements.len() as u32;
                    assert_eq!(p, input.tick_id);
                    assert_eq!(self.r.market.executed, p + u64::from(n));
                    assert!(u64::from(n) <= cb::placement_bound(UNITS, 80));
                    self.replay_n(&b, 1 + u64::from(n));
                    for &(buyer, seller, lots) in &o.fills {
                        self.r.fills.push((
                            p,
                            buyer,
                            seller,
                            u32::from(o.clearing_tick.unwrap()),
                            lots,
                            true,
                        ));
                    }
                    // The TICK's leaf binds the manifest head after the whole tick, its code
                    // the placement count; each placement's leaf follows at its own position.
                    self.r.history = v2(&id_of(&b), &manifest::head(&self.r.bank), p, WORM_TICK, n);
                    for (j, x) in (1..=n).zip(&o.placements) {
                        assert_eq!(x.position, p + u64::from(j));
                        self.r.history = placed(p, j);
                    }
                    self.applied_code(n);
                    let e = self.events.last().unwrap();
                    assert_eq!(e.position, p);
                    let e = e.worm.clone().unwrap();
                    let t = e.tick.as_ref().unwrap();
                    assert_eq!(
                        (t.tick_id, t.clearing_tick, &t.fills, t.placements),
                        (p, o.clearing_tick, &o.fills, n as usize)
                    );
                    assert_eq!(e.head, manifest::head(&self.r.bank));
                    // The tick's own subroot is the view's (zero when none is active, as the watch line).
                    let own = if o.active_after == 0 {
                        [0; 32]
                    } else {
                        o.subroot
                    };
                    assert_eq!(e.subroot, Some(own));
                    // The view ends at P + n, its history the last placement's leaf.
                    assert_eq!(self.view.market.executed, p + u64::from(n));
                    if n > 0 {
                        assert_eq!(self.w().history, leaf::placement_leaf(p, n));
                    }
                    self.compare("tick");
                    Some(o)
                }
                Err(t) => {
                    let control = 2 << 8 | u32::from(bundle::tick_refusal_code(t));
                    self.refused(&b, Refused::WormRefused { control });
                    self.compare("tick refused");
                    None
                }
            }
        }
        /// A TICK: the orders it placed (0 when refused).
        fn tick_placed(&mut self, number: u64, time_ms: u64) -> usize {
            self.tick(number, time_ms).map_or(0, |o| o.placements.len())
        }
        fn worm_orders(&self, sub: u32) -> Vec<CbOrder> {
            self.r
                .market
                .book
                .iter()
                .filter(|o| o.account == sub)
                .copied()
                .collect()
        }
    }

    fn ctl(worm_id: u64, authority: Authority, operation: Operation) -> Control {
        Control {
            authority,
            worm_id,
            operation,
        }
    }

    #[test]
    fn opening_parses_the_driver_form_and_the_rows() {
        let o = Opening::parse("10=1000000,11=500;20=10,21=10,22=11;524288;10000").unwrap();
        assert_eq!(o.funds, vec![(10, 1_000_000), (11, 500)]);
        assert_eq!(o.allocations, vec![(20, 10), (21, 10), (22, 11)]);
        assert_eq!(
            (o.units, o.margin_bps, o.params, o.mark),
            (524_288, 10_000, None, 0)
        );
        let o = Opening::parse("10=1;20=10;65536;5000;1,2,3,4,5,6,7;300;20=99").unwrap();
        let p = o.params.unwrap();
        assert_eq!((p.min_slot_stake, p.epoch_ms, p.fault_limit), (1, 6, 7));
        assert_eq!((o.mark, o.rows.clone()), (300, vec![(20, 99)]));
        for bad in ["", "10=1;20=10;x;1", "10=1;20=10;1;1;1,2", "1;2;3;4"] {
            assert!(Opening::parse(bad).is_err(), "{bad:?}");
        }
        // Refused where tc_live_sink_worm_vm_open refuses.
        for bad in [
            "10=1;20=20;1;10000",
            "10=1;20=10;1;0",
            "10=1;20=10;1;10000;;1023",
        ] {
            let o = Opening::parse(bad).unwrap();
            assert!(State::open(CHAIN, MARKET, Some(&o)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn v2_rows_replay_as_the_reference_after_every_row() {
        let mut s = Pair::new();
        s.grant(TRADER, 0); // session 0
        s.grant(OWNER, 0);
        s.grant(OWNER, 1); // the owner's hot session 1 (a hot control names a session other than 0)
                           // An external bid the worm's first ask will cross in the batch.
        s.rest(TRADER, 0, 1, BID, 306, 1);

        // Tier 1's maximum: code + weights exactly 32,768 bytes, 45 parts, in
        // reverse order, one sent twice (staged again: a position, code 1).
        // Six intents: the tick places them inside its event (code 6, its placement count).
        let intents = [
            place(ASK, 1, 305, 2, 0),
            place(BID, 2, 295, 2, 0),
            place(ASK, 3, 310, 1, 0),
            place(ASK, 4, 315, 1, 0),
            place(BID, 5, 290, 1, 0),
            place(BID, 6, 285, 1, 0),
        ];
        let (code, mut weights) = fixtures::emitter(&intents, true);
        weights.resize(32_768 - code.len(), 0xa5);
        let mut spec = Spec::new(1);
        spec.peak = COLLATERAL;
        let img = fixtures::image(&spec, OWNER, &code, &weights);
        let parts = fixtures::parts(OBJECT_IMAGE, &img, OWNER);
        assert_eq!(parts.len(), 45);
        for p in parts.iter().rev() {
            s.upload(&p.to_bytes());
        }
        s.upload(&parts[7].to_bytes());
        s.applied_code(1);
        // Refused parts take no position: bad padding (MALFORMED, class 1) and another market's.
        let mut bad = parts[44].to_bytes();
        bad[wire::HEADER_BYTES + 32 + 700] = 1; // past the last part's 536 used bytes
        let why = Refused::WormMalformed {
            control: 1 << 8 | u32::from(bundle::malformed_code(wire::Malformed::PartPadding)),
        };
        s.refused(&bad, why);
        let other = wire::split(OBJECT_IMAGE, &img, CHAIN, MARKET + 1, OWNER);
        s.refused(&other[0].to_bytes(), Refused::WrongMarket);
        s.compare("refused parts");

        // A REGISTER of a sub-account the owner was not allocated: refused, its nonce unused.
        let head = parts[0].id();
        let refused = s.register(
            OWNER,
            2,
            Register {
                head,
                sub_account: SUB2,
            },
        );
        assert_eq!(refused, Err(2 << 8 | 7));
        assert_eq!(
            s.register(
                OWNER,
                2,
                Register {
                    head,
                    sub_account: SUB
                }
            ),
            Ok(45)
        );
        let ev = s.events.last().unwrap().worm.clone().unwrap();
        assert_eq!((ev.active, ev.subroot), (1, subroot(&s.r.bank)));
        // From here the sub-account is the VM's alone.
        let own = Pair::trade_bytes(SUB, 0, 1, BID, 100, 1);
        s.refused(
            &own,
            Refused::WormRefused {
                control: 2 << 8 | 8,
            },
        );

        // Tick 1: the worm's ask crosses the resting bid in the batch, the rest rests inside the
        // TICK's event, at the positions after its own.
        let before = s.view.market.executed;
        let o = s.tick(1, 1_000).expect("an active worm ticks");
        assert_eq!(o.fills.len(), 1, "{o:?}");
        assert!(s.fills.last().unwrap().batch);
        assert_eq!(o.placements.len(), 6);
        assert_eq!(s.view.market.executed, before + 7);
        let orders = s.worm_orders(SUB);
        assert_eq!(orders.len(), 6, "{orders:?}");
        // External fills against the worm's resting orders, at their own ticks.
        let ask = orders
            .iter()
            .find(|o| o.side == ASK && o.tick == 305)
            .unwrap();
        let bid = orders
            .iter()
            .find(|o| o.side == BID && o.tick == 295)
            .unwrap();
        s.take(TRADER, 0, 2, ask.position, ask.remaining);
        s.take(TRADER, 0, 3, bid.position, 1);
        assert_eq!(s.fills.iter().filter(|f| !f.batch).count(), 2);

        // Tick 2 re-quotes what was taken; the next row takes the position after its last
        // placement, and nothing waits for a later row. A kind-23 row (the slot rows
        // before 9 December) is no request: MALFORMED, no position.
        s.tick(2, 2_000).expect("tick 2");
        s.grant(OTHER, 0);
        s.refused(&Pair::leader(23, 2, 0, 0), Refused::Malformed);
        s.compare("kind 23");

        // A hot control other than PAUSE does not parse; a hot PAUSE cancels the worm's orders.
        let resume = Pair::signed_bytes(WORM_CONTROL, OWNER, 1, 1, {
            let mut b = ctl(1, Authority::Root, Operation::Resume).to_bytes();
            b[1] = 0;
            b
        });
        s.refused(&resume, Refused::Malformed);
        let live = s.worm_orders(SUB).len() as u32;
        assert!(live > 0);
        assert_eq!(
            s.control(OWNER, 1, 1, ctl(1, Authority::Hot, Operation::Pause)),
            live
        );
        assert!(s.worm_orders(SUB).is_empty());
        assert_eq!(status(s.w().bank.worms[&1].header.active, MIN), "paused");
        // No active worm and nothing due: the TICK is refused, no position.
        assert!(s.tick(3, 3_000).is_none());

        // A root RESUME, then a tick places again.
        s.control(OWNER, 3, 0, ctl(1, Authority::Root, Operation::Resume));
        assert!(s.tick_placed(4, 4_000) > 0);

        // The whole stake withdrawn: the worm stops at once and its orders go.
        let live = s.worm_orders(SUB).len() as u32;
        let withdraw = Operation::StakeDelta {
            magnitude: MIN,
            withdraw: true,
        };
        assert_eq!(
            s.control(OWNER, 4, 0, ctl(1, Authority::Root, withdraw)),
            live
        );
        let w = &s.w().bank.worms[&1];
        assert_eq!(status(w.header.active, w.header.staked_amba), "stopped");
        assert_eq!(s.w().bank.funds[&OWNER].unstaking, MIN);
        // Same epoch: nothing to do. The next epoch's TICK only releases the stake, at its own
        // position, and places nothing.
        assert!(s.tick(5, 3_599_999).is_none());
        let o = s.tick(6, 3_600_000).unwrap();
        assert!(o.placements.is_empty());
        assert_eq!(s.w().bank.funds[&OWNER].available, 3 * MIN);
        s.compare("end");
        assert_eq!(s.w().bank.amba_total(), u128::from(4 * MIN));
    }

    #[test]
    fn the_worms_endpoint_shows_the_bank_and_its_ticks() {
        let mut s = Pair::new();
        s.grant(OWNER, 0);
        let (code, weights) = fixtures::emitter(&[place(BID, 1, 295, 1, 0)], true);
        let mut spec = Spec::new(9);
        spec.peak = COLLATERAL;
        let parts = fixtures::parts(
            OBJECT_IMAGE,
            &fixtures::image(&spec, OWNER, &code, &weights),
            OWNER,
        );
        for p in &parts {
            s.upload(&p.to_bytes());
        }
        s.register(
            OWNER,
            1,
            Register {
                head: parts[0].id(),
                sub_account: SUB,
            },
        )
        .unwrap();
        assert_eq!(s.tick(1, 1_000).unwrap().placements.len(), 1);
        // The tick's head is after its placement: the bank's head now.
        let at_tick = crate::journal::hex(&manifest::head(&s.r.bank));
        let head = at_tick.clone();
        let root = crate::journal::hex(&subroot(&s.r.bank).unwrap());
        let mut g =
            crate::mirror::GenesisDir::with_openings("x".into(), [(MARKET, opening())].into());
        g.chain.declare(&[MARKET]);
        let m = g.chain.markets.get_mut(&MARKET).unwrap();
        (m.state, m.events, m.fills) = (s.view, s.events, s.fills);
        let mut mirror = crate::mirror::Mirror::open(std::path::Path::new("/nonexistent"));
        mirror.geneses.push(g);
        let v = crate::api::worms(&mirror, 0, MARKET, "l1-3", 10);
        assert_eq!(
            (v["vm"].clone(), v["activeCount"].clone()),
            (true.into(), 1.into())
        );
        assert_eq!(v["manifestHead"], head.as_str());
        assert_eq!(v["subroot"], root.as_str());
        let w = &v["worms"][0];
        assert_eq!(
            (
                w["wormId"].as_str(),
                w["owner"].as_u64(),
                w["subAccount"].as_u64()
            ),
            (Some("9"), Some(10), Some(20))
        );
        assert_eq!(
            (
                w["status"].as_str(),
                w["stake"].as_str(),
                w["orders"].as_u64()
            ),
            (Some("active"), Some(MIN.to_string().as_str()), Some(1))
        );
        let t = &v["ticks"][0];
        assert_eq!(
            (t["manifestHead"].as_str(), t["subroot"].as_str()),
            (Some(at_tick.as_str()), Some(root.as_str()))
        );
        assert_eq!(v["funds"][0]["available"], (2 * MIN).to_string().as_str());
    }

    #[test]
    fn an_applied_v2_row_with_code_four_takes_the_v2_leaf() {
        // The sink's fix (9 December): an applied v2 row's control is 0 and its
        // code rides in the leaf's `rested`, so code 4 (a TICK's placement
        // count, a part or cancel count) is no AWAITING_BACKUP piece: the v2
        // leaf binds the head.
        let (h, id) = ([7u8; 32], [9u8; 32]);
        for code in [3, 4] {
            assert_eq!(
                worm_leaf(&h, &id, 12, WORM_TICK, code),
                v2(&id, &h, 12, WORM_TICK, code)
            );
            assert_ne!(
                worm_leaf(&h, &id, 12, WORM_TICK, code),
                control_leaf(&id, 12, WORM_TICK, code)
            );
        }
    }

    #[test]
    fn the_reference_placement_leaf_is_this_readers_format_b_leaf() {
        // coreb::leaf::placement_leaf (the sink's worm_vm_placed) against this
        // reader's own outcome_head / event_leaf and format_b_model.py's layout.
        for (tick, j) in [(1u64, 1u32), (12_345, 3), (u64::from(u32::MAX) + 7, 640)] {
            let request: Id = Sha256::new()
                .chain_update(domain("amoeba/tensor/worm-vm-place/v2"))
                .chain_update(tick.to_le_bytes())
                .chain_update(j.to_le_bytes())
                .finalize()
                .into();
            assert_eq!(leaf::placement_request(tick, j), request);
            let own = event_leaf(
                &request,
                &[],
                &outcome_head(tick + u64::from(j), CONTROL_STATUS, 0, 0, WORM_TICK, j, 0),
            );
            assert_eq!(leaf::placement_leaf(tick, j), own, "{tick} {j}");
            assert_eq!(placed(tick, j), own);
        }
        // The pinned bytes (coreb/leaf.rs).
        assert_eq!(
            crate::journal::hex(&leaf::placement_leaf(12_345, 3)),
            "aed13a25488608328a42514ce18aed74c4cc36b7a8fefa88abac67fa33c0bbb8"
        );
    }

    #[test]
    fn a_node_with_refused_rows_ends_at_its_applied_position() {
        let mut s = Pair::new();
        s.grant(TRADER, 0);
        let rows = vec![
            Pair::leader(WORM_TICK, 1, 0, 1_000), // no worm: refused
            Pair::leader(23, 1, 0, 0),            // kind 23 is no kind: MALFORMED
            Pair::trade_bytes(TRADER, 0, 1, BID, 200, 1),
        ];
        let (mut events, mut fills) = (Vec::new(), Vec::new());
        let n = replay_events(
            &mut s.view,
            &rows,
            [2; 32],
            0,
            true,
            &mut events,
            &mut fills,
        )
        .unwrap();
        assert_eq!((n, events.len(), s.view.market.executed), (2, 1, 2));
        // A legacy market (no opening) refuses the same rows: replay error.
        let mut legacy = State::new(CHAIN, MARKET);
        let err = replay_events(
            &mut legacy,
            &rows,
            [2; 32],
            0,
            true,
            &mut events,
            &mut fills,
        );
        assert!(err.unwrap_err().contains("Malformed"));
    }

    #[test]
    fn a_funded_taker_needs_free_collateral() {
        let mut m = Market::funded(1);
        m.accounts[0].cash_ticks = 1_000 * CO_K; // 1,000 tick-lots of collateral
        m.accounts[1].cash_ticks = 2_046 * CO_K;
        let tx = |account, side, price, qty| Tx {
            op: OP_LIMIT,
            side,
            market: 1,
            account,
            price,
            qty,
            ..Default::default()
        };
        // A bid's reserve is its cost: 3 lots at 400 need 1,200.
        let o = m.apply(&tx(0, BID, 400, 3));
        assert_eq!(
            (o.rejected, o.reason),
            (true, crate::market::reason::COLLATERAL_SHORT)
        );
        let o = m.apply(&tx(0, BID, 400, 2));
        assert!(!o.rejected && o.rested == 2);
        // A short's lock is the cap (1,023 a lot): 2 lots sold at 400 need 2 x 1,023 - 2 x 400 of margin.
        let o = m.apply(&tx(1, ASK, 400, 2));
        assert_eq!((o.filled, o.fills.len()), (2, 1));
        assert_eq!(m.accounts[0].net_lots, 2);
        assert_eq!(m.accounts[0].cash_ticks, 1_000 * CO_K - 800 * CO_K);
        assert_eq!(m.accounts[1].cash_ticks, (2_046 + 800) * CO_K);
    }
}
