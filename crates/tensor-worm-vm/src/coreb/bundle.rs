//! WVMCB001: a differential command stream for the Core B embedding. The reference
//! executes each command and records the exact bytes it produced; an independent
//! implementation (the CUDA headers under `kernels/worm_vm/coreb/`, on the host or the
//! card) replays the commands and must produce identical bytes after every one.
//!
//! ```text
//! file    = "WVMCB001" u32 version=2 u32 count command*
//! command = u8 op u8[3] 0 u32 len payload[len] u32 elen expect[elen]
//! ```
//! All integers little-endian. Ops and their payload / expected bytes:
//!
//! | op | payload | expect |
//! |---|---|---|
//! | 1 RESET | chain[32] u32 market u32 staging_cap u32 registry_cap u32 order_capacity u64 executed | — |
//! | 2 FUNDS | u32 owner u64 available | — |
//! | 3 ALLOC | u32 sub u32 owner | — |
//! | 4 MARK | u16 tick u8 present u8 0 | — |
//! | 5 ROW | u32 account i64 net_lots i64 collateral | — |
//! | 6 REST | u32 account u8 side u8 0 u16 tick u32 lots (position = ++executed) | u64 position |
//! | 7 UPLOAD | the request bytes | u8 class u8 code (0 staged: 0 added 1 present; 1 malformed; 2 refused) |
//! | 8 REGISTER | u32 signer body[64] | u8 class u8 code [u64 worm_id u32 parts] |
//! | 9 CONTROL | u32 signer body[64] | u8 class u8 code [PAUSE: u32 cancelled] |
//! | 10 TICK | u64 tick_id hash[32] u64 capacity u16 margin_bps | u8 class u8 code [tick record] |
//! | 11, 12 | (version 1's SLOT and END_GROUP: no slot rows since 9 December) | — |
//! | 13 CHECK | — | manifest head[32] market digest[32] u32 manifest_len |
//! | 14 FILL | u64 maker_position u32 lots u32 taker | — (a continuous fill at the maker's tick) |
//! | 15 FUND | u32 owner u64 total | u8 class u8 code [u64 credited] |
//! | 16 STORAGE | u64 blob_cap u64 owner_cap u32 state_cap u32 owner_parts | — (a test bank's storage caps) |
//! | 17 SPOT | u8 spot u8 house u8[2] 0 i64 lo i64 step i64 lot u32 house_account i64 bid_max i64 ask_min | — (the market's kind: `Kind::Spot {lo, step, lot}` when spot, else futures with zeros; the spot house's bounds when house; RESET makes it futures with no house) |
//!
//! On a spot market (op 17) a row's `net_lots` are base units and its `collateral` quote atoms
//! (`registry::Kind::Spot`); FILL then moves `lots x lot` base units at the maker's tick's cost.
//!
//! tick record = u64 position, u32 n {u64 admitted}, u32 n {u64 tripped},
//! u32 n {u64 worm u32 idx u8 disposition}, u16 clearing_tick (0: none),
//! u32 n {u32 buyer u32 seller u32 lots}, u32 n {u64 worm u32 client u8 side u8 flags
//! u16 tick u32 size u64 position leaf[32]} (placed in the TICK event: the j-th, from 1,
//! at position + j, with `leaf::placement_leaf(position, j)`), u32 n {u64 worm u32 client}
//! (dropped crossing), subroot[32], u32 active_after.
//!
//! market digest = sha256("amoeba/tensor/worm-cbmarket/v1" || u32 market || u64 executed
//! || u32 n {u32 account i64 net_lots i64 collateral} ascending account
//! || u32 n {u64 position u32 account u8 side u8 0 u16 tick u32 remaining} ascending position).
use super::{
    fixtures::{self, Spec, CHAIN, MARKET, MIN},
    leaf, manifest,
    market::{self, CbMarket, House, TickInput, TickRefusal, ASK, BID},
    registry::{
        blob_charge, Applied, Bank, Funded, Kind, Refusal, Storage, AMBA, BLOB_MIN_CHARGE, CO_K,
        OWNER_PARTS, USDC,
    },
    staging::{Incomplete, Staged},
    wire::{
        self, Authority, Control, Malformed, Operation, Register, Request, OBJECT_IMAGE,
        OBJECT_WEIGHTS,
    },
};
use crate::{
    abi::{weights_hash, OrderIntent},
    hash, Hash,
};
use std::io::{self, Write};

pub const MAGIC: &[u8; 8] = b"WVMCB001";
/// 2 since 9 December: no SLOT or END_GROUP commands; a tick record's placements carry
/// their positions and leaves.
pub const VERSION: u32 = 2;

pub fn malformed_code(m: Malformed) -> u8 {
    m as u8 + 1
}
pub fn refusal_code(r: Refusal) -> u8 {
    match r {
        Refusal::Malformed => 1,
        Refusal::WrongMarket => 2,
        Refusal::WrongChain => 3,
        Refusal::BadImage => 4,
        Refusal::DuplicateWorm => 5,
        Refusal::WrongOwner => 6,
        Refusal::NotAllocated => 7,
        Refusal::SubAccountBound => 8,
        Refusal::InsufficientStake => 9,
        Refusal::StakeOverflow => 10,
        Refusal::EquityMismatch => 11,
        Refusal::NoMark => 12,
        Refusal::UnknownWorm => 13,
        Refusal::OverBudget => 14,
        Refusal::BadLimits => 15,
        Refusal::Incomplete(i) => {
            16 + match i {
                Incomplete::MissingPart => 0,
                Incomplete::WrongIndex => 1,
                Incomplete::WrongObject => 2,
                Incomplete::WrongLength => 3,
                Incomplete::WrongOwner => 4,
                Incomplete::BadLink => 5,
            }
        }
        Refusal::RegistryFull => 24,
        Refusal::StagingFull => 25,
        Refusal::SubAccountBusy => 26,
        Refusal::StakeBelowMinimum => 27,
        Refusal::NotionalOverCap => 28,
        Refusal::OwnerUnfunded => 29,
        Refusal::AlreadyAllocated => 30,
        Refusal::InsufficientFunds => 31,
        Refusal::WrongTotal => 32,
        Refusal::SelfAllocation => 33,
        Refusal::NotStopped => 34,
        Refusal::StorageFull => 35,
        Refusal::OwnerQuota => 36,
        Refusal::OwnerStagingFull => 37,
    }
}
pub fn tick_refusal_code(r: TickRefusal) -> u8 {
    match r {
        TickRefusal::NoActiveWorms => 1,
        TickRefusal::StaleTick => 2,
        TickRefusal::NoMark => 3,
        TickRefusal::InvalidInput => 4,
        TickRefusal::Overflow => 5,
    }
}

pub fn market_digest(m: &CbMarket) -> Hash {
    let mut b = Vec::new();
    b.extend_from_slice(&m.market.to_le_bytes());
    b.extend_from_slice(&m.executed.to_le_bytes());
    b.extend_from_slice(&(m.accounts.len() as u32).to_le_bytes());
    for (a, r) in &m.accounts {
        b.extend_from_slice(&a.to_le_bytes());
        b.extend_from_slice(&r.net_lots.to_le_bytes());
        b.extend_from_slice(&r.collateral.to_le_bytes());
    }
    let mut book = m.book.clone();
    book.sort_unstable_by_key(|o| o.position);
    b.extend_from_slice(&(book.len() as u32).to_le_bytes());
    for o in &book {
        b.extend_from_slice(&o.position.to_le_bytes());
        b.extend_from_slice(&o.account.to_le_bytes());
        b.push(o.side);
        b.push(0);
        b.extend_from_slice(&o.tick.to_le_bytes());
        b.extend_from_slice(&o.remaining.to_le_bytes());
    }
    hash(&[b"amoeba/tensor/worm-cbmarket/v1", &b])
}

/// Executes commands on the reference and records them with their results.
pub struct Script {
    pub bank: Bank,
    pub market: CbMarket,
    out: Vec<u8>,
    count: u32,
}
impl Default for Script {
    fn default() -> Self {
        Self::new()
    }
}
impl Script {
    pub fn new() -> Self {
        let w = fixtures::World::new();
        Self {
            bank: w.bank,
            market: w.market,
            out: Vec::new(),
            count: 0,
        }
    }
    fn emit(&mut self, op: u8, payload: &[u8], expect: &[u8]) {
        self.out.extend_from_slice(&[op, 0, 0, 0]);
        self.out
            .extend_from_slice(&(payload.len() as u32).to_le_bytes());
        self.out.extend_from_slice(payload);
        self.out
            .extend_from_slice(&(expect.len() as u32).to_le_bytes());
        self.out.extend_from_slice(expect);
        self.count += 1;
    }
    pub fn reset(&mut self, staging: u32, registry: u32, order_capacity: u32, executed: u64) {
        self.bank = Bank::new(CHAIN, MARKET, staging as usize, registry as usize);
        self.market = CbMarket {
            market: MARKET,
            executed,
            accounts: Default::default(),
            book: Vec::new(),
            order_capacity: order_capacity as usize,
            house: None,
        };
        let mut p = CHAIN.to_vec();
        for v in [MARKET, staging, registry, order_capacity] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&executed.to_le_bytes());
        self.emit(1, &p, &[]);
    }
    pub fn funds(&mut self, owner: u32, amba: u64) {
        self.bank.set_funds(owner, amba);
        let p = [owner.to_le_bytes().as_slice(), &amba.to_le_bytes()].concat();
        self.emit(2, &p, &[]);
    }
    /// Kind 23 WORM_FUND's bank effect (Bank::fund): applied [0, 0] then the AMBA credited (u64), or [2, code].
    pub fn fund(&mut self, owner: u32, total: u64) -> Result<u64, Refusal> {
        let r = self.bank.fund(owner, total);
        let expect = match r {
            Ok(credited) => [[0u8, 0].as_slice(), &credited.to_le_bytes()].concat(),
            Err(e) => vec![2, refusal_code(e)],
        };
        let p = [owner.to_le_bytes().as_slice(), &total.to_le_bytes()].concat();
        self.emit(15, &p, &expect);
        r
    }
    /// A test bank's storage caps (`Bank::storage`; a market's are `MARKET_STORAGE`).
    pub fn storage(&mut self, blob_cap: u64, owner_cap: u64, state_cap: u32, owner_parts: u32) {
        self.bank.storage = Storage {
            blob_cap,
            owner_cap,
            state_cap: u64::from(state_cap),
            owner_parts: owner_parts as usize,
        };
        let p = [
            blob_cap.to_le_bytes().as_slice(),
            &owner_cap.to_le_bytes(),
            &state_cap.to_le_bytes(),
            &owner_parts.to_le_bytes(),
        ]
        .concat();
        self.emit(16, &p, &[]);
    }
    pub fn alloc(&mut self, sub: u32, owner: u32) {
        self.bank.allocations.insert(sub, owner);
        let p = [sub.to_le_bytes(), owner.to_le_bytes()].concat();
        self.emit(3, &p, &[]);
    }
    /// The market's kind and, on a spot section, its house's bounds (op 17).
    pub fn spot(&mut self, kind: Kind, house: Option<House>) {
        let (on, lo, step, lot) = match kind {
            Kind::Futures => (0u8, 0, 0, 0),
            Kind::Spot { lo, step, lot } => {
                assert!(lo >= 0 && step > 0 && lot > 0, "a spot grid");
                (1, lo, step, lot)
            }
        };
        assert!(on == 1 || house.is_none(), "a house only on a spot section");
        self.bank.kind = kind;
        self.market.house = house;
        let h = house.unwrap_or(House {
            account: 0,
            bid_max: 0,
            ask_min: 0,
        });
        let mut p = vec![on, u8::from(house.is_some()), 0, 0];
        for v in [lo, step, lot] {
            p.extend_from_slice(&v.to_le_bytes());
        }
        p.extend_from_slice(&h.account.to_le_bytes());
        p.extend_from_slice(&h.bid_max.to_le_bytes());
        p.extend_from_slice(&h.ask_min.to_le_bytes());
        self.emit(17, &p, &[]);
    }
    pub fn mark(&mut self, tick: Option<u16>) {
        self.bank.mark = tick;
        let t = tick.unwrap_or(0).to_le_bytes();
        self.emit(4, &[t[0], t[1], u8::from(tick.is_some()), 0], &[]);
    }
    pub fn row(&mut self, account: u32, net_lots: i64, collateral: i64) {
        self.market.accounts.insert(
            account,
            Funded {
                net_lots,
                collateral,
            },
        );
        let p = [
            account.to_le_bytes().as_slice(),
            &net_lots.to_le_bytes(),
            &collateral.to_le_bytes(),
        ]
        .concat();
        self.emit(5, &p, &[]);
    }
    pub fn rest(&mut self, account: u32, side: u8, tick: u16, lots: u32) -> u64 {
        self.market.executed += 1;
        let position = self.market.executed;
        self.market.book.push(market::CbOrder {
            position,
            account,
            side,
            tick,
            remaining: lots,
        });
        let mut p = account.to_le_bytes().to_vec();
        p.extend_from_slice(&[side, 0]);
        p.extend_from_slice(&tick.to_le_bytes());
        p.extend_from_slice(&lots.to_le_bytes());
        self.emit(6, &p, &position.to_le_bytes());
        position
    }
    pub fn upload_bytes(&mut self, bytes: &[u8]) -> (u8, u8) {
        let r = match wire::parse_part(bytes) {
            Err(m) => (1, malformed_code(m)),
            Ok(part) => match self.bank.upload(part) {
                Ok(Staged::Added) => (0, 0),
                Ok(Staged::Present) => (0, 1),
                Ok(Staged::Full) => unreachable!("bank maps Full to a refusal"),
                Err(r) => (2, refusal_code(r)),
            },
        };
        self.emit(7, bytes, &[r.0, r.1]);
        r
    }
    pub fn upload(&mut self, object: u32, bytes: &[u8], owner: u32) -> Hash {
        let parts = fixtures::parts(object, bytes, owner);
        for p in &parts {
            self.upload_bytes(&p.to_bytes());
        }
        parts[0].id()
    }
    pub fn register(&mut self, signer: u32, body: [u8; 64]) -> Result<Applied, Refusal> {
        let r = match Register::from_bytes(&body) {
            Err(_) => Err(Refusal::Malformed),
            Ok(reg) => {
                let live = self
                    .market
                    .book
                    .iter()
                    .filter(|o| o.account == reg.sub_account)
                    .count() as u32;
                let row = self
                    .market
                    .accounts
                    .get(&reg.sub_account)
                    .copied()
                    .unwrap_or_default();
                self.bank.register(signer, &reg, row, live)
            }
        };
        let expect = match &r {
            Ok(Applied::Registered { worm_id, parts }) => [
                [0u8, 0].as_slice(),
                &worm_id.to_le_bytes(),
                &(*parts as u32).to_le_bytes(),
            ]
            .concat(),
            Ok(_) => unreachable!(),
            Err(e) => vec![2, refusal_code(*e)],
        };
        let p = [signer.to_le_bytes().as_slice(), &body].concat();
        self.emit(8, &p, &expect);
        r
    }
    pub fn control(&mut self, signer: u32, body: [u8; 64]) -> Result<Applied, Refusal> {
        let (r, expect) = match Control::from_bytes(&body) {
            Err(m) => (Err(Refusal::Malformed), vec![1, malformed_code(m)]),
            Ok(c) => {
                let r = self.bank.control(signer, &c);
                let expect = match &r {
                    Ok(Applied::Paused { .. }) | Ok(Applied::Unstaked { staked: 0, .. }) => {
                        let sub = self.bank.worms[&c.worm_id].sub_account;
                        let n = market::cancel_all(&mut self.market, sub) as u32;
                        [[0u8, 0].as_slice(), &n.to_le_bytes()].concat()
                    }
                    Ok(_) => vec![0, 0],
                    Err(e) => vec![2, refusal_code(*e)],
                };
                (r, expect)
            }
        };
        let p = [signer.to_le_bytes().as_slice(), &body].concat();
        self.emit(9, &p, &expect);
        r
    }
    pub fn tick(&mut self, i: &TickInput) -> Result<market::TickOutcome, TickRefusal> {
        let r = market::apply_tick(&mut self.bank, &mut self.market, i);
        let mut e = Vec::new();
        match &r {
            Err(t) => e.extend_from_slice(&[2, tick_refusal_code(*t)]),
            Ok(o) => {
                e.extend_from_slice(&[0, 0]);
                e.extend_from_slice(&o.position.to_le_bytes());
                for list in [&o.admitted, &o.tripped] {
                    e.extend_from_slice(&(list.len() as u32).to_le_bytes());
                    for id in list.iter() {
                        e.extend_from_slice(&id.to_le_bytes());
                    }
                }
                e.extend_from_slice(&(o.intent_outcomes.len() as u32).to_le_bytes());
                for x in &o.intent_outcomes {
                    e.extend_from_slice(&x.worm_id.to_le_bytes());
                    e.extend_from_slice(&x.intent_idx.to_le_bytes());
                    e.push(market::disposition_code(x.disposition));
                }
                e.extend_from_slice(&o.clearing_tick.unwrap_or(0).to_le_bytes());
                e.extend_from_slice(&(o.fills.len() as u32).to_le_bytes());
                for (b, s, l) in &o.fills {
                    for v in [b, s, l] {
                        e.extend_from_slice(&v.to_le_bytes());
                    }
                }
                e.extend_from_slice(&(o.placements.len() as u32).to_le_bytes());
                for (j, p) in (1u32..).zip(&o.placements) {
                    e.extend_from_slice(&p.worm_id.to_le_bytes());
                    e.extend_from_slice(&p.client_id.to_le_bytes());
                    e.extend_from_slice(&[p.side, p.flags]);
                    e.extend_from_slice(&p.tick.to_le_bytes());
                    e.extend_from_slice(&p.size.to_le_bytes());
                    e.extend_from_slice(&p.position.to_le_bytes());
                    e.extend_from_slice(&leaf::placement_leaf(o.position, j));
                }
                e.extend_from_slice(&(o.dropped_crossing.len() as u32).to_le_bytes());
                for (w, c) in &o.dropped_crossing {
                    e.extend_from_slice(&w.to_le_bytes());
                    e.extend_from_slice(&c.to_le_bytes());
                }
                e.extend_from_slice(&o.subroot);
                e.extend_from_slice(&(o.active_after as u32).to_le_bytes());
            }
        }
        let mut p = i.tick_id.to_le_bytes().to_vec();
        p.extend_from_slice(&i.block_hash);
        p.extend_from_slice(&i.max_tick_compute_units.to_le_bytes());
        p.extend_from_slice(&i.initial_margin_bps.to_le_bytes());
        p.extend_from_slice(&i.time_ms.to_le_bytes());
        self.emit(10, &p, &e);
        r
    }
    /// A tick (its placements inside it), then the bank and the market checked.
    pub fn group(&mut self, i: &TickInput) {
        let _ = self.tick(i);
        self.check();
    }
    pub fn check(&mut self) {
        let e = [
            manifest::head(&self.bank).as_slice(),
            &market_digest(&self.market),
            &(manifest::encode(&self.bank).len() as u32).to_le_bytes(),
        ]
        .concat();
        self.emit(13, &[], &e);
    }
    /// A continuous fill against the resting order at `position` (Core B pays the maker's
    /// own tick), as an ordinary taker's do_limit would apply it (on spot: base units, a
    /// lot's cost).
    pub fn fill(&mut self, position: u64, lots: u32, taker: u32) {
        let at = self
            .market
            .book
            .iter()
            .position(|o| o.position == position)
            .expect("resting maker");
        let o = self.market.book[at];
        let take = lots.min(o.remaining);
        let signed = if o.side == BID {
            -i64::from(take)
        } else {
            i64::from(take)
        };
        let cash = signed * self.bank.kind.price(o.tick);
        let base = match self.bank.kind {
            Kind::Futures => signed,
            Kind::Spot { lot, .. } => signed * lot,
        };
        let t = self.market.accounts.entry(taker).or_default();
        t.net_lots += base;
        t.collateral -= cash;
        let mk = self.market.accounts.entry(o.account).or_default();
        mk.net_lots -= base;
        mk.collateral += cash;
        self.market.book[at].remaining -= take;
        if self.market.book[at].remaining == 0 {
            self.market.book.remove(at);
        }
        let p = [
            position.to_le_bytes().as_slice(),
            &lots.to_le_bytes(),
            &taker.to_le_bytes(),
        ]
        .concat();
        self.emit(14, &p, &[]);
    }
    pub fn finish(self) -> (Vec<u8>, u32) {
        let mut f = MAGIC.to_vec();
        f.extend_from_slice(&VERSION.to_le_bytes());
        f.extend_from_slice(&self.count.to_le_bytes());
        f.extend_from_slice(&self.out);
        (f, self.count)
    }

    // Scenario helpers.
    pub fn worm(
        &mut self,
        spec: Spec,
        owner: u32,
        sub: u32,
        intents: &[OrderIntent],
    ) -> Result<Applied, Refusal> {
        let (code, weights) = fixtures::emitter(intents, spec.state_len >= 8);
        let mut s = spec;
        let row = self.market.accounts.get(&sub).copied().unwrap_or_default();
        s.peak = self.bank.kind.equity(row, self.bank.mark).unwrap_or(0);
        let img = fixtures::image(&s, owner, &code, &weights);
        let head = self.upload(OBJECT_IMAGE, &img, owner);
        self.register(
            owner,
            Register {
                head,
                sub_account: sub,
            }
            .to_bytes(),
        )
    }
}

fn control(worm_id: u64, authority: Authority, operation: Operation) -> [u8; 64] {
    Control {
        authority,
        worm_id,
        operation,
    }
    .to_bytes()
}
fn input(tick_id: u64, units: u64) -> TickInput {
    TickInput {
        tick_id,
        block_hash: [tick_id as u8; 32],
        max_tick_compute_units: units,
        initial_margin_bps: 10_000,
        time_ms: tick_id * 1000,
    }
}

/// Transport and registration at both tier maxima, part refusals, registry refusals.
fn slice1(s: &mut Script) {
    s.reset(1024, 64, 4096, 1000);
    s.mark(Some(100));
    for owner in [10u32, 11] {
        s.funds(owner, 100 * MIN);
    }
    for (sub, owner) in [(20u32, 10u32), (21, 10), (22, 11), (23, 11)] {
        s.alloc(sub, owner);
        s.row(sub, 0, 50_000_000);
    }
    // Tier maxima: code + weights exactly 32,768 and 262,144 bytes.
    let one = [market::place(BID, 1, 50, 1, 0)];
    for (id, tier, limit, sub) in [(1u64, 1u8, 32_768usize, 20u32), (2, 2, 262_144, 21)] {
        let (code, mut weights) = fixtures::emitter(&one, true);
        weights.resize(limit - code.len(), 0xa5);
        let mut spec = Spec::new(id);
        spec.tier = tier;
        spec.stake = MIN * u64::from(tier) * u64::from(tier); // Tier 2 needs four minimums
        spec.peak = 50_000_000;
        let img = fixtures::image(&spec, 10, &code, &weights);
        let parts = fixtures::parts(OBJECT_IMAGE, &img, 10);
        // Reverse order, one duplicate.
        for p in parts.iter().rev() {
            s.upload_bytes(&p.to_bytes());
        }
        s.upload_bytes(&parts[1].to_bytes());
        s.check();
        s.register(
            10,
            Register {
                head: parts[0].id(),
                sub_account: sub,
            }
            .to_bytes(),
        )
        .expect("tier maximum registers");
        s.check();
    }
    // Malformed parts.
    let img = fixtures::image(&Spec::new(3), 11, &[0x42, 0, 0, 0, 0, 0, 0, 0], &[7; 900]);
    let parts = fixtures::parts(OBJECT_IMAGE, &img, 11);
    let good = parts[1].to_bytes();
    for (at, v) in [
        (wire::HEADER_BYTES + 32 + 400, 1u8),
        (wire::HEADER_BYTES, 1),
        (80, 9),
        (92, 7),
        (76, 1),
        (0, b'x'),
    ] {
        let mut b = good.clone();
        b[at] = v;
        s.upload_bytes(&b);
    }
    s.upload_bytes(&good[..good.len() - 1]);
    // Wrong market and chain.
    let other = wire::split(OBJECT_IMAGE, &img, CHAIN, MARKET + 1, 11);
    s.upload_bytes(&other[0].to_bytes());
    let other = wire::split(OBJECT_IMAGE, &img, [1; 32], MARKET, 11);
    s.upload_bytes(&other[0].to_bytes());
    // Standing (registry.rs has_standing): owner 12 has no funds and no allocation (refused,
    // OwnerUnfunded); owner 13 has only an allocation (staged).
    s.upload_bytes(&wire::split(OBJECT_IMAGE, &img, CHAIN, MARKET, 12)[0].to_bytes());
    s.check();
    s.alloc(24, 13);
    s.upload_bytes(&wire::split(OBJECT_IMAGE, &img, CHAIN, MARKET, 13)[0].to_bytes());
    s.check();
    // Missing part, then a conflicting one, then the right one.
    s.upload_bytes(&parts[0].to_bytes());
    let body = Register {
        head: parts[0].id(),
        sub_account: 22,
    }
    .to_bytes();
    let _ = s.register(11, body);
    let mut evil = parts[1].clone();
    evil.body[50] ^= 1;
    s.upload_bytes(&evil.to_bytes());
    let _ = s.register(11, body);
    s.upload_bytes(&parts[1].to_bytes());
    // Peak 0 is not the sub-account's equity: refused, then the rest.
    let _ = s.register(11, body);
    s.check();
    let mut spec = Spec::new(3);
    spec.peak = 50_000_000;
    let (code, weights) = fixtures::emitter(&one, true);
    for (owner_in_image, signer, sub, stake, id) in [
        (10u32, 11u32, 22u32, MIN, 4u64), // wrong owner
        (11, 11, 20, MIN, 5),             // not allocated
        (11, 11, 22, 100 * MIN + 1, 6),   // more than the owner's funds
        (11, 11, 22, MIN - 1, 7),         // below the slot minimum
        (11, 11, 20, MIN, 1),             // duplicate id... and not allocated
        (11, 11, 22, MIN, 1),             // duplicate id
    ] {
        let mut sp = spec;
        sp.worm_id = id;
        sp.stake = stake;
        let img = fixtures::image(&sp, owner_in_image, &code, &weights);
        let head = s.upload(OBJECT_IMAGE, &img, signer);
        let _ = s.register(
            signer,
            Register {
                head,
                sub_account: sub,
            }
            .to_bytes(),
        );
        s.check();
    }
    // Bad code and a bad hash.
    let bad = fixtures::image(
        &{
            let mut x = spec;
            x.worm_id = 7;
            x
        },
        11,
        &[0x11, 0x10, 0, 0, 0, 0, 0, 0],
        &[],
    );
    let head = s.upload(OBJECT_IMAGE, &bad, 11);
    let _ = s.register(
        11,
        Register {
            head,
            sub_account: 22,
        }
        .to_bytes(),
    );
    let mut badhash = fixtures::image(
        &{
            let mut x = spec;
            x.worm_id = 8;
            x
        },
        11,
        &code,
        &weights,
    );
    badhash[80] ^= 1;
    let head = s.upload(OBJECT_IMAGE, &badhash, 11);
    let _ = s.register(
        11,
        Register {
            head,
            sub_account: 22,
        }
        .to_bytes(),
    );
    // Nonzero register padding.
    let mut b = Register {
        head,
        sub_account: 22,
    }
    .to_bytes();
    b[40] = 1;
    let _ = s.register(11, b);
    s.check();
    // A sub-account with a resting order cannot be bound; an owner with no funds entry registers at stake 0.
    s.alloc(24, 11);
    s.row(24, 0, 50_000_000);
    s.rest(24, BID, 5, 1);
    let mut busy = spec;
    busy.worm_id = 20;
    let img = fixtures::image(&busy, 11, &code, &weights);
    let head = s.upload(OBJECT_IMAGE, &img, 11);
    let _ = s.register(
        11,
        Register {
            head,
            sub_account: 24,
        }
        .to_bytes(),
    );
    s.funds(12, 100 * MIN);
    s.alloc(25, 12);
    s.row(25, 0, 50_000_000);
    let mut t2 = spec;
    t2.worm_id = 21;
    t2.tier = 2;
    t2.stake = 4 * MIN - 1; // Tier 2 needs four slot minimums
    let img = fixtures::image(&t2, 12, &code, &weights);
    let head = s.upload(OBJECT_IMAGE, &img, 12);
    let _ = s.register(
        12,
        Register {
            head,
            sub_account: 25,
        }
        .to_bytes(),
    );
    let mut wide = spec;
    wide.worm_id = 22;
    wide.max_position_notional = (MIN / AMBA) * USDC + 1; // one atom over the cap
    let img = fixtures::image(&wide, 12, &code, &weights);
    let head = s.upload(OBJECT_IMAGE, &img, 12);
    let _ = s.register(
        12,
        Register {
            head,
            sub_account: 25,
        }
        .to_bytes(),
    );
    s.check();
    // Controls on worm 1 (owner 10): wrong owner, hot pause, hot resume refused, root
    // resume, limits, stake both ways, weights swap, unknown worm, bad padding.
    let _ = s.control(11, control(1, Authority::Root, Operation::Pause));
    let _ = s.control(10, control(1, Authority::Hot, Operation::Pause));
    let _ = s.control(10, control(1, Authority::Hot, Operation::Resume));
    let _ = s.control(10, control(1, Authority::Root, Operation::Resume));
    let _ = s.control(
        10,
        control(
            1,
            Authority::Root,
            Operation::UpdateLimits {
                max_position_notional: 1 << 50,
                max_drawdown_bps: 10_001,
            },
        ),
    );
    let _ = s.control(
        10,
        control(
            1,
            Authority::Root,
            Operation::UpdateLimits {
                max_position_notional: 1 << 50,
                max_drawdown_bps: 2_500,
            },
        ),
    );
    let _ = s.control(
        10,
        control(
            1,
            Authority::Root,
            Operation::UpdateLimits {
                max_position_notional: USDC * 1000,
                max_drawdown_bps: 2_500,
            },
        ),
    );
    let _ = s.control(
        10,
        control(
            1,
            Authority::Root,
            Operation::StakeDelta {
                magnitude: 96 * MIN,
                withdraw: false,
            },
        ),
    );
    let _ = s.control(
        10,
        control(
            1,
            Authority::Root,
            Operation::StakeDelta {
                magnitude: 95 * MIN,
                withdraw: false,
            },
        ),
    );
    let _ = s.control(
        10,
        control(
            1,
            Authority::Root,
            Operation::StakeDelta {
                magnitude: 50 * MIN,
                withdraw: true,
            },
        ),
    );
    for magnitude in [46 * MIN - 1, 46 * MIN] {
        // Below the minimum but not zero: refused; everything: the worm stops.
        let _ = s.control(
            10,
            control(
                1,
                Authority::Root,
                Operation::StakeDelta {
                    magnitude,
                    withdraw: true,
                },
            ),
        );
    }
    let _ = s.control(10, control(1, Authority::Root, Operation::Resume)); // no stake: refused
    let _ = s.control(10, control(9, Authority::Root, Operation::Resume));
    let mut pad = control(1, Authority::Root, Operation::Resume);
    pad[20] = 1;
    let _ = s.control(10, pad);
    let new: Vec<u8> = (0..48).map(|i| i as u8).collect();
    let object = [weights_hash(&new).as_slice(), &new].concat();
    let head = s.upload(OBJECT_WEIGHTS, &object, 10);
    let _ = s.control(
        10,
        control(1, Authority::Root, Operation::UpdateWeights { head }),
    );
    s.check();
}

/// The bridged AMBA and the owner-level CONTROL ops (docs/worm.md), on slice 1's bank:
/// an allocation made outside the opening, a deposit's credit, a worm registered on bridged AMBA, FUNDS_OUT.
fn owner_ops(s: &mut Script) {
    let root = Authority::Root;
    let allocate = |owner| control(0, Authority::Root, Operation::Allocate { owner });
    let deallocate = control(0, root, Operation::Deallocate);
    let out = |amount, after| {
        control(
            0,
            Authority::Root,
            Operation::FundsOut {
                amount,
                after,
                destination: [0x5d; 32],
            },
        )
    };
    // Sub-account 30 allocates itself to owner 14 (refused to itself, then applied, then already allocated).
    let _ = s.control(30, allocate(30));
    s.control(30, allocate(14)).expect("allocated");
    let _ = s.control(30, allocate(15));
    let _ = s.control(20, deallocate); // worm 1 is registered on 20: sub-account bound
    let _ = s.control(31, deallocate); // not allocated
    s.control(30, deallocate).expect("deallocated");
    s.control(30, allocate(14)).expect("allocated again");
    // Malformed: a hot session, a worm id on an owner op, FUNDS_OUT of nothing.
    let mut hot = allocate(14);
    hot[1] = Authority::Hot as u8;
    let _ = s.control(30, hot);
    let _ = s.control(30, control(7, root, Operation::Allocate { owner: 14 }));
    let mut zero = out(MIN, MIN);
    zero[16..24].copy_from_slice(&0u64.to_le_bytes());
    let _ = s.control(14, zero);
    s.check();
    // The bridge credits owner 14 (it had nothing): 3 MIN, then nothing new, then 2 MIN more; an opening-funded owner.
    s.fund(14, 3 * MIN).expect("credited");
    let _ = s.fund(14, 3 * MIN);
    s.fund(14, 5 * MIN).expect("credited");
    s.fund(10, MIN).expect("credited");
    s.check();
    // A worm registered on bridged AMBA, on the sub-account allocated above.
    s.row(30, 0, 50_000_000);
    let one = [market::place(BID, 1, 50, 1, 0)];
    let (code, weights) = fixtures::emitter(&one, true);
    let mut spec = Spec::new(5);
    spec.stake = MIN;
    spec.peak = 50_000_000;
    let img = fixtures::image(&spec, 14, &code, &weights);
    let head = s.upload(OBJECT_IMAGE, &img, 14);
    s.register(
        14,
        Register {
            head,
            sub_account: 30,
        }
        .to_bytes(),
    )
    .expect("registered on bridged AMBA");
    let _ = s.control(30, deallocate); // the worm is on it now: sub-account bound
    s.check();
    // FUNDS_OUT: more than available, a wrong after, then applied twice in order (sent MIN, then 2 MIN).
    let _ = s.control(14, out(5 * MIN, 5 * MIN));
    let _ = s.control(14, out(MIN, 2 * MIN));
    s.control(14, out(MIN, MIN)).expect("funds out");
    let _ = s.control(14, out(MIN, MIN));
    s.control(14, out(MIN, 2 * MIN)).expect("funds out");
    s.check();
    // RETIRE: refused while the worm has stake and is active; the whole stake withdrawn (it stops); retired; its
    // sub-account free again (DEALLOCATE applies); a second RETIRE names no worm.
    let retire = control(5, root, Operation::Retire);
    let _ = s.control(14, retire);
    let _ = s.control(
        14,
        control(
            5,
            root,
            Operation::StakeDelta {
                magnitude: MIN,
                withdraw: true,
            },
        ),
    );
    let _ = s.control(15, retire); // another owner: wrong-owner
    s.control(14, retire).expect("retired");
    s.control(30, deallocate)
        .expect("deallocated after the retire");
    let _ = s.control(14, retire);
    s.check();
    // An owner with only bridged AMBA has standing to upload.
    s.fund(15, MIN).expect("credited");
    s.upload_bytes(&wire::split(OBJECT_IMAGE, &img, CHAIN, MARKET, 15)[0].to_bytes());
    s.check();
}

/// The funded tick on the grid.
fn slice2(s: &mut Script) {
    let units = 8 * 65_536;
    // Appendix B on the grid, then a second tick with a continuous fill in between.
    s.reset(1024, 64, 4096, 100);
    s.mark(Some(10));
    for (id, owner, sub) in [(1u64, 10u32, 20u32), (2, 11, 21), (3, 12, 22)] {
        s.funds(owner, 100 * MIN);
        s.alloc(sub, owner);
        s.row(sub, 0, 10_000_000);
        let i = if id == 3 {
            market::place(ASK, 1, 9, 4, 0)
        } else {
            market::place(BID, 1, 12, 3, 0)
        };
        s.worm(Spec::new(id), owner, sub, &[i]).unwrap();
    }
    s.check();
    let mut zero = input(1, units);
    zero.block_hash = [0; 32];
    s.group(&zero);
    let pos = s
        .market
        .book
        .iter()
        .find(|o| o.account == 21)
        .map(|o| o.position)
        .unwrap();
    s.row(40, 0, 10_000_000);
    s.fill(pos, 1, 40);
    s.group(&input(2, units));

    // Reserve boundary at a low-tick ask, off-grid limits, deep levels, IOC/post-only.
    s.reset(1024, 64, 4096, 500);
    s.mark(Some(100));
    for i in 0..20u32 {
        s.row(100 + i, 0, 10_000_000);
        s.rest(100 + i, BID, 100 + i as u16, 1);
    }
    s.row(150, 0, 10_000_000);
    s.rest(150, ASK, 130, 2);
    let mut off = market::place(BID, 9, 50, 1, 0);
    off.price += 1;
    for (id, owner, sub, collateral, intents) in [
        (
            1u64,
            10u32,
            20u32,
            2_043_999i64,
            vec![market::place(ASK, 1, 1, 1, 0)],
        ),
        (2, 11, 21, 2_044_000, vec![market::place(ASK, 1, 1, 1, 0)]),
        (
            3,
            12,
            22,
            100_000_000,
            vec![
                market::place(ASK, 1, 100, 25, 0),
                off,
                market::place(BID, 2, 140, 1, 2),
                market::place(ASK, 3, 95, 1, 1),
            ],
        ),
    ] {
        s.funds(owner, 1_000 * MIN);
        s.alloc(sub, owner);
        s.row(sub, 0, collateral);
        let mut sp = Spec::new(id);
        sp.stake = 10 * id * MIN;
        sp.tier = if id == 3 { 2 } else { 1 };
        s.worm(sp, owner, sub, &intents).unwrap();
    }
    s.group(&input(1, units));
    // Capacity for one Tier 2 only: the highest stake/weight ratio first.
    s.group(&input(2, 262_144));

    // MODIFY rejected and accepted, CANCEL; self-cross; breaker; pause with live orders.
    s.reset(1024, 64, 4096, 10);
    s.mark(Some(10));
    s.funds(10, 100 * MIN);
    s.alloc(20, 10);
    s.row(20, 0, 10_000_000);
    s.worm(Spec::new(1), 10, 20, &[market::place(BID, 7, 5, 2, 0)])
        .unwrap();
    s.group(&input(1, units));
    let set = |s: &mut Script, intent: OrderIntent| {
        let object = [
            weights_hash(&intent.to_bytes()).as_slice(),
            &intent.to_bytes(),
        ]
        .concat();
        let head = s.upload(OBJECT_WEIGHTS, &object, 10);
        let _ = s.control(
            10,
            control(1, Authority::Root, Operation::UpdateWeights { head }),
        );
    };
    let modify = |client, size| OrderIntent {
        action: 3,
        side: BID,
        client_order_id: client,
        target_order_id: 7,
        price: 6 * CO_K,
        size,
        ..Default::default()
    };
    set(s, modify(8, 2));
    s.group(&input(2, units));
    set(s, modify(7, 4));
    s.group(&input(3, units));
    set(
        s,
        OrderIntent {
            action: 2,
            target_order_id: 7,
            ..Default::default()
        },
    );
    s.group(&input(4, units));
    s.funds(11, 100 * MIN);
    s.alloc(21, 11);
    s.row(21, 0, 100_000_000);
    s.worm(
        Spec::new(2),
        11,
        21,
        &[
            market::place(BID, 1, 12, 2, 0),
            market::place(ASK, 2, 11, 2, 0),
        ],
    )
    .unwrap();
    s.group(&input(5, units));
    let _ = s.control(11, control(2, Authority::Hot, Operation::Pause));
    s.check();
    s.funds(12, 100 * MIN);
    s.alloc(22, 12);
    s.row(22, 0, 1_000_000);
    let mut sp = Spec::new(3);
    sp.max_drawdown_bps = 1_000;
    s.worm(sp, 12, 22, &[market::place(BID, 1, 4, 1, 0)])
        .unwrap();
    s.group(&input(6, units));
    s.row(22, 0, 899_999);
    s.group(&input(7, units));
    // Every worm paused or tripped except worm 1: then pause it too, and a tick refuses.
    let _ = s.control(10, control(1, Authority::Root, Operation::Pause));
    s.group(&input(8, units));
    // Resumed, the worm places again: its order rests right after the TICK's position, at
    // the tail of a level that already holds an older order.
    let _ = s.control(10, control(1, Authority::Root, Operation::Resume));
    set(s, market::place(BID, 9, 3, 1, 0));
    s.row(42, 0, 10_000_000);
    s.rest(42, BID, 3, 1);
    s.group(&input(9, units));
    // Persistent reduce-only: a long sub-account rests a reduce-only ask, a continuous fill lifts it, the next tick
    // rejects intents that would take the position past zero.
    s.funds(13, 100 * MIN);
    s.alloc(23, 13);
    s.row(23, 5, 10_000_000 - 5 * 10 * CO_K);
    s.worm(
        Spec::new(4),
        13,
        23,
        &[
            market::place(ASK, 1, 60, 3, 4),
            market::place(ASK, 2, 61, 3, 4),
        ],
    )
    .unwrap();
    s.group(&input(10, units));
    let pos = s
        .market
        .book
        .iter()
        .find(|o| o.account == 23)
        .map(|o| o.position)
        .unwrap();
    s.row(41, 0, 10_000_000);
    s.fill(pos, 3, 41);
    s.group(&input(11, units));
    // Stale tick id and an invalid mark.
    let _ = s.tick(&input(11, units));
    s.mark(Some(1023));
    let _ = s.tick(&input(12, units));
    s.mark(None);
    let _ = s.tick(&input(12, units));
    s.check();
}

/// A crossed opening book is no valid tick input.
fn crossed(s: &mut Script) {
    s.reset(64, 8, 4096, 7);
    s.mark(Some(10));
    s.funds(10, 100 * MIN);
    s.alloc(20, 10);
    s.row(20, 0, 1_000_000);
    s.worm(Spec::new(1), 10, 20, &[market::place(BID, 1, 5, 1, 0)])
        .unwrap();
    s.row(30, 0, 10_000_000);
    s.rest(30, BID, 12, 1);
    s.rest(30, ASK, 11, 1);
    let _ = s.tick(&input(1, 8 * 65_536));
    s.check();
}

/// The owner's stake rules (test values): withdrawn stake unlocking at the epoch's end,
/// the fault pause, quote levels per side.
fn stake_rules(s: &mut Script) {
    let units = 8 * 65_536;
    s.reset(64, 8, 4096, 50);
    s.mark(Some(10));
    s.funds(10, 2 * MIN);
    s.alloc(20, 10);
    s.row(20, 0, 10_000_000);
    s.worm(Spec::new(1), 10, 20, &[market::place(BID, 1, 5, 1, 0)])
        .unwrap();
    s.group(&input(1, units));
    // Everything withdrawn: the worm stops, its order goes, the stake waits for the epoch.
    let _ = s.control(
        10,
        control(
            1,
            Authority::Root,
            Operation::StakeDelta {
                magnitude: MIN,
                withdraw: true,
            },
        ),
    );
    s.check();
    let mut same_epoch = input(2, units);
    same_epoch.time_ms = 3_599_999;
    let _ = s.tick(&same_epoch); // no active worm, nothing due: refused
    let mut back = input(3, units);
    back.time_ms = 1;
    let _ = s.tick(&back); // time never goes back
    let mut next = input(3, units);
    next.time_ms = 3_600_000;
    let _ = s.tick(&next); // the epoch ended: only the release, at its own position
    s.check();
    // A worm that faults on three ticks in a row pauses; RESUME restarts it at zero faults.
    s.funds(11, 10 * MIN);
    s.alloc(21, 11);
    s.row(21, 0, 10_000_000);
    let bad = fixtures::faulting();
    let mut sp = Spec::new(2);
    sp.state_len = 8;
    sp.peak = 10_000_000;
    let img = fixtures::image(&sp, 11, &bad, &[]);
    let head = s.upload(OBJECT_IMAGE, &img, 11);
    s.register(
        11,
        Register {
            head,
            sub_account: 21,
        }
        .to_bytes(),
    )
    .unwrap();
    for t in 4..=7 {
        let mut i = input(t, units);
        i.time_ms = 3_600_000 + t;
        s.group(&i);
    }
    let _ = s.control(11, control(2, Authority::Root, Operation::Resume));
    s.check();
    // Eight quote levels a side at the minimum: eight distinct bid prices rest, a ninth is
    // rejected, one more at a price already held is not.
    s.funds(12, 10 * MIN);
    s.alloc(22, 12);
    s.row(22, 0, 100_000_000);
    let eight: Vec<OrderIntent> = (0..8u16)
        .map(|k| market::place(BID, 1 + u32::from(k), 2 + k, 1, 0))
        .collect();
    s.worm(Spec::new(3), 12, 22, &eight).unwrap();
    let mut i = input(8, units);
    i.time_ms = 3_600_100;
    s.group(&i);
    let mut more = eight.clone();
    more[0] = market::place(BID, 9, 20, 1, 0); // a ninth level
    more[1] = market::place(BID, 10, 3, 1, 0); // a level it holds
    for x in &mut more[2..] {
        *x = OrderIntent::default();
    }
    let object = [
        weights_hash(&more.iter().flat_map(|x| x.to_bytes()).collect::<Vec<_>>()).as_slice(),
        &more.iter().flat_map(|x| x.to_bytes()).collect::<Vec<_>>(),
    ]
    .concat();
    let head = s.upload(OBJECT_WEIGHTS, &object, 12);
    let _ = s.control(
        12,
        control(3, Authority::Root, Operation::UpdateWeights { head }),
    );
    let mut i = input(9, units);
    i.time_ms = 3_600_200;
    s.group(&i);
}

/// The term's storage caps (registry.rs Storage), at a test bank's small caps: an owner's share of the code and
/// weights, the term's code and weights, the term's persistent state; each a refusal that changes nothing.
fn storage(s: &mut Script) {
    s.reset(1024, 64, 4096, 100);
    s.mark(Some(10));
    for (owner, subs) in [(10u32, [20u32, 21, 23]), (11, [22, 24, 25])] {
        s.funds(owner, 100 * MIN);
        for sub in subs {
            s.alloc(sub, owner);
            s.row(sub, 0, 10_000_000);
        }
    }
    let unit = BLOB_MIN_CHARGE; // what each of these images and weights is charged
    let one = [market::place(BID, 1, 12, 3, 0)];
    let (code, weights) = fixtures::emitter(&one, true);
    assert_eq!(
        blob_charge(fixtures::image(&Spec::new(1), 10, &code, &weights).len()),
        unit
    );
    let all = OWNER_PARTS as u32;
    s.storage(3 * unit, 2 * unit, 24, all);
    s.worm(Spec::new(1), 10, 20, &one)
        .expect("owner 10's first");
    s.worm(Spec::new(2), 10, 21, &one)
        .expect("owner 10's second");
    assert_eq!(s.worm(Spec::new(3), 10, 23, &one), Err(Refusal::OwnerQuota));
    s.worm(Spec::new(4), 11, 22, &one)
        .expect("owner 11's first");
    s.check();
    // Owner 11 has room; the term has none.
    let new: Vec<u8> = (0..48).map(|i| (i * 7) as u8).collect();
    let object = [weights_hash(&new).as_slice(), &new].concat();
    assert_eq!(blob_charge(object.len()), unit);
    let head = s.upload(OBJECT_WEIGHTS, &object, 11);
    let update = control(4, Authority::Root, Operation::UpdateWeights { head });
    assert_eq!(s.control(11, update), Err(Refusal::StorageFull));
    // The registered worms' state is full (3 worms of 8 bytes): refused before the code and weights.
    s.storage(1 << 20, 1 << 20, 24, all);
    assert_eq!(
        s.worm(Spec::new(5), 11, 24, &one),
        Err(Refusal::StorageFull)
    );
    s.check();
    // RETIRE frees a worm's state: worm 1 stopped (its whole stake withdrawn) and retired; worm 5 fits in it.
    let withdraw = Operation::StakeDelta {
        magnitude: MIN,
        withdraw: true,
    };
    s.control(10, control(1, Authority::Root, withdraw))
        .expect("worm 1 stopped");
    s.control(10, control(1, Authority::Root, Operation::Retire))
        .expect("worm 1 retired");
    s.worm(Spec::new(5), 11, 24, &one)
        .expect("registered in the freed state");
    s.check();
    // Room for code and weights again: the update applies; the retired worm's charge stays.
    s.control(11, update).expect("weights updated");
    s.storage(1 << 20, 3 * unit, 1 << 20, all); // owner 11 holds 3 units now (worm 4, worm 5, the update)
    assert_eq!(s.worm(Spec::new(6), 11, 25, &one), Err(Refusal::OwnerQuota));
    s.check();
    // An owner's staged parts: at most owner_parts at once. Owner 10 (holding `before`, worm 3's refused image) may
    // stage 3 more: a fourth new part is refused, one already staged is still answered present, another owner stages;
    // the parts a REGISTER consumes free the owner's room.
    let before = s.bank.staging.owned(10) as u32;
    s.storage(1 << 20, 1 << 20, 1 << 20, before + 3);
    let mut spec = Spec::new(8);
    spec.peak = 10_000_000;
    let big = fixtures::image(&spec, 10, &code, &[5u8; 2500]);
    let parts = fixtures::parts(OBJECT_IMAGE, &big, 10);
    assert!(parts.len() == 4);
    for p in &parts[..3] {
        assert_eq!(s.upload_bytes(&p.to_bytes()), (0, 0));
    }
    assert_eq!(
        s.upload_bytes(&parts[3].to_bytes()),
        (2, refusal_code(Refusal::OwnerStagingFull))
    );
    assert_eq!(s.upload_bytes(&parts[0].to_bytes()), (0, 1));
    let other = fixtures::parts(OBJECT_IMAGE, &big, 11);
    assert_eq!(s.upload_bytes(&other[0].to_bytes()), (0, 0));
    s.check();
    s.storage(1 << 20, 1 << 20, 1 << 20, all);
    assert_eq!(s.upload_bytes(&parts[3].to_bytes()), (0, 0));
    s.register(
        10,
        Register {
            head: parts[0].id(),
            sub_account: 23,
        }
        .to_bytes(),
    )
    .expect("registered from its 4 parts");
    s.storage(1 << 20, 1 << 20, 1 << 20, before + 3);
    assert_eq!(s.bank.staging.owned(10) as u32, before);
    let again = fixtures::parts(
        OBJECT_IMAGE,
        &fixtures::image(&Spec::new(9), 10, &code, &weights),
        10,
    );
    assert_eq!(s.upload_bytes(&again[0].to_bytes()), (0, 0));
    s.check();
}

pub fn write_bundle(out: &mut impl Write) -> io::Result<u32> {
    let mut s = Script::new();
    slice1(&mut s);
    owner_ops(&mut s);
    slice2(&mut s);
    crossed(&mut s);
    stake_rules(&mut s);
    storage(&mut s);
    spot(&mut s);
    let (bytes, count) = s.finish();
    out.write_all(&bytes)?;
    Ok(count)
}

/// The Worm VM on a spot section (docs/worm.md 6.8; tests/coreb_spot.rs): the
/// grid's prices, AMBA and USDC moving on batch and continuous fills, no short, fully paid bids
/// (at the mark below it), the grid's own limits, full margin only, no mark, the house's bounds,
/// equity at the mark tripping a breaker, and a roll of the grid under resting orders.
fn spot(s: &mut Script) {
    // Production's AMBA grid on 15 December: tick t costs 444,496 + 911 t USDC atoms a lot of
    // 10,000 AMBA (10^13 units).
    const LO: i64 = 444_496;
    const STEP: i64 = 911;
    const LOT: i64 = 10_000_000_000_000;
    const UNIT: i64 = 1_000_000_000; // one AMBA
    let grid = Kind::Spot {
        lo: LO,
        step: STEP,
        lot: LOT,
    };
    let cost = |t: u16| LO + i64::from(t) * STEP;
    let at = |side: u8, client: u32, tick: u16, size: u32, flags: u8| {
        let mut i = market::place(side, client, tick, size, flags);
        i.price = cost(tick);
        i
    };
    let hold = |s: &mut Script, sub: u32, owner: u32, amba: i64, usdc: i64| {
        s.funds(owner, 100 * MIN);
        s.alloc(sub, owner);
        s.row(sub, amba * UNIT, usdc);
    };
    let units = 16 * 65_536;
    let post = crate::tick::POST_ONLY;

    // A batch: a worm's bid crosses an ordinary ask and a worm's ask; both rows move AMBA and
    // USDC; the remainder rests. A continuous fill of it, a tick, then the grid rolls under it.
    s.reset(1024, 64, 4096, 100);
    s.spot(grid, None);
    s.mark(Some(400));
    hold(s, 20, 10, 0, 10_000_000);
    hold(s, 21, 11, 50_000, 0);
    s.row(50, 20_000 * UNIT, 0);
    s.rest(50, ASK, 401, 1);
    s.row(51, 0, 5_000_000);
    s.rest(51, BID, 390, 2);
    s.worm(Spec::new(1), 10, 20, &[at(BID, 1, 402, 3, 0)])
        .expect("registered at its spot equity");
    s.worm(Spec::new(2), 11, 21, &[at(ASK, 1, 398, 4, 0)])
        .expect("registered at its spot equity");
    s.check();
    let first = s.tick(&input(1, units)).expect("a spot batch");
    assert!(!first.fills.is_empty());
    s.check();
    if let Some(p) = first.placements.iter().find(|p| p.worm_id == 2) {
        s.row(40, 0, 5_000_000);
        s.fill(p.position, 1, 40);
    }
    s.group(&input(2, units));
    s.spot(
        Kind::Spot {
            lo: LO + 50 * STEP,
            step: STEP,
            lot: LOT,
        },
        None,
    );
    s.group(&input(3, units));

    // No short: an ask needs its lots' AMBA. Fully paid: a bid needs its cost in USDC, at the
    // mark below it; held AMBA pays for no bid; a futures price, an off-domain price.
    s.reset(1024, 64, 4096, 100);
    s.spot(grid, None);
    s.mark(Some(400));
    hold(s, 21, 11, 29_999, 0);
    hold(s, 22, 12, 30_000, 0);
    s.worm(Spec::new(1), 11, 21, &[at(ASK, 1, 450, 3, 0)])
        .unwrap();
    s.worm(Spec::new(2), 12, 22, &[at(ASK, 1, 450, 3, 0)])
        .unwrap();
    let mut id = 3;
    for (sub, tick, need) in [(23u32, 450u16, 2 * cost(450)), (25, 350, 2 * cost(400))] {
        for (k, usdc) in [need - 1, need].into_iter().enumerate() {
            let sub = sub + k as u32;
            hold(s, sub, sub, 0, usdc);
            s.worm(Spec::new(id), sub, sub, &[at(BID, 1, tick, 2, 0)])
                .unwrap();
            id += 1;
        }
    }
    hold(s, 27, 27, 100_000, 0);
    s.worm(Spec::new(id), 27, 27, &[at(BID, 1, 350, 1, 0)])
        .unwrap();
    let mut off = at(BID, 1, 350, 1, 0);
    off.price = 350 * 2_000;
    let mut out_of_domain = market::place(BID, 2, 0, 1, 0);
    out_of_domain.price = cost(1023);
    hold(s, 28, 28, 0, 100_000_000);
    s.worm(
        Spec::new(id + 1),
        28,
        28,
        &[off, out_of_domain, at(BID, 3, 350, 1, 0)],
    )
    .unwrap();
    s.check();
    let out = s.tick(&input(1, units)).expect("the funding tick");
    s.check();
    let taken = |o: &crate::tick::IntentOutcome| {
        matches!(
            o.disposition,
            crate::tick::Disposition::Accepted | crate::tick::Disposition::DeferredPostOnlyInserted
        )
    };
    // Worms 1-2: asks for 3 lots on 29,999 and 30,000 AMBA; 3-6: bids at 450 and 350 on their
    // cost less one atom and on it; 7: AMBA only; 8: a futures price, off the domain, on the grid.
    assert_eq!(
        out.intent_outcomes.iter().map(taken).collect::<Vec<_>>(),
        [false, true, false, true, false, true, false, false, false, true]
    );
    // Full margin only; no mark, no tick; the mark back.
    let mut half = input(2, units);
    half.initial_margin_bps = 5_000;
    assert_eq!(s.tick(&half).unwrap_err(), TickRefusal::InvalidInput);
    s.mark(None);
    assert_eq!(s.tick(&input(2, units)).unwrap_err(), TickRefusal::NoMark);
    s.mark(Some(400));
    s.group(&input(2, units));

    // The house only makes, inside its bounds; another worm's bid above them is its own.
    s.reset(1024, 64, 4096, 100);
    s.spot(
        grid,
        Some(House {
            account: 99_999,
            bid_max: cost(400),
            ask_min: cost(405),
        }),
    );
    s.mark(Some(400));
    hold(s, 99_999, 10, 100_000, 100_000_000);
    s.worm(
        Spec::new(1),
        10,
        99_999,
        &[
            at(BID, 1, 400, 1, post),
            at(BID, 2, 401, 1, post),
            at(BID, 3, 390, 1, 0),
            at(ASK, 4, 405, 1, post),
            at(ASK, 5, 404, 1, post),
        ],
    )
    .unwrap();
    hold(s, 20, 11, 0, 100_000_000);
    s.worm(Spec::new(2), 11, 20, &[at(BID, 1, 402, 1, 0)])
        .unwrap();
    s.check();
    let out = s.tick(&input(1, units)).expect("the house's tick");
    s.check();
    assert_eq!(
        out.intent_outcomes.iter().map(taken).collect::<Vec<_>>(),
        [true, false, false, true, false, true]
    );

    // Equity marks AMBA at the mark: a falling mark trips a 10% breaker.
    s.reset(1024, 64, 4096, 100);
    s.spot(grid, None);
    s.mark(Some(500));
    hold(s, 20, 10, 100_000, 1_000_000);
    let mut sp = Spec::new(1);
    sp.max_drawdown_bps = 1_000;
    s.worm(sp, 10, 20, &[at(ASK, 1, 600, 1, 0)]).unwrap();
    s.group(&input(1, units));
    s.mark(Some(300));
    let second = s.tick(&input(2, units)).expect("the breaker's tick");
    assert_eq!(second.tripped, vec![1]);
    s.check();
}

/// The requests of a part chain, for callers that build their own streams.
pub fn part_requests(object: u32, bytes: &[u8], owner: u32) -> Vec<Request> {
    fixtures::parts(object, bytes, owner)
}

/// Request-level vectors for the pinned trees' `auth_wire.cuh` parse (which checks request forms only; a part's
/// object, index, link and padding are coreb::upload's): each case is the request bytes and whether parse accepts it
/// with `TC_WORM_VM=1`. With the switch off every case is refused (no kind 19-23 parses).
pub fn wire_cases() -> Vec<(Vec<u8>, bool)> {
    let mut out = Vec::new();
    let img = fixtures::image(&Spec::new(5), 10, &[0x42, 0, 0, 0, 0, 0, 0, 0], &[3; 1500]);
    let parts = fixtures::parts(OBJECT_IMAGE, &img, 10);
    for p in &parts {
        out.push((p.to_bytes(), true));
    }
    let good = parts[0].to_bytes();
    let mutate = |at: usize, v: u8| {
        let mut b = good.clone();
        b[at] = v;
        b
    };
    // Request-level faults: domain, kind, body length, a signature, an R commitment, a short datagram.
    out.push((mutate(0, b'x'), false));
    out.push((mutate(64, 24), false));
    out.push((mutate(96, 1), false)); // body length 769
    let mut signed = good.clone();
    signed.truncate(wire::HEADER_BYTES + wire::PART_BODY_BYTES);
    signed.extend_from_slice(&[2, 0, 1, 1]);
    out.push((signed, false));
    out.push((mutate(76, 1), false));
    out.push((good[..good.len() - 1].to_vec(), false));
    // Object faults parse (coreb::upload refuses them, with its own codes).
    out.push((mutate(80, 9), true));
    out.push((mutate(92, 7), true));
    out.push((mutate(wire::HEADER_BYTES + 32 + 700, 1), true));
    // REGISTER: root-signed, session 0, zero padding; a paired root's R commitment is allowed.
    let reg = Register {
        head: [7; 32],
        sub_account: 20,
    }
    .to_bytes();
    let sig = vec![0x39; 666];
    let req = |kind, session, body: [u8; 64], r: [u8; 8], sig: &Vec<u8>| {
        let mut q = wire::signed_request(kind, CHAIN, MARKET, 10, 4, session, body, sig.clone());
        q.header.r_commit = r;
        q.to_bytes()
    };
    out.push((req(wire::KIND_REGISTER, 0, reg, [0; 8], &sig), true));
    out.push((req(wire::KIND_REGISTER, 0, reg, [1; 8], &sig), true));
    out.push((req(wire::KIND_REGISTER, 3, reg, [0; 8], &sig), false));
    let mut bad = reg;
    bad[50] = 1;
    out.push((req(wire::KIND_REGISTER, 0, bad, [0; 8], &sig), false));
    out.push((req(wire::KIND_REGISTER, 0, reg, [0; 8], &vec![1]), false));
    // CONTROL: every operation under the root; PAUSE alone under a hot session (nonzero session, no R commitment).
    let ops = [
        Operation::Pause,
        Operation::Resume,
        Operation::UpdateWeights { head: [9; 32] },
        Operation::UpdateLimits {
            max_position_notional: 5,
            max_drawdown_bps: 100,
        },
        Operation::StakeDelta {
            magnitude: 5,
            withdraw: true,
        },
    ];
    for op in ops {
        out.push((
            req(
                wire::KIND_CONTROL,
                0,
                control(1, Authority::Root, op),
                [0; 8],
                &sig,
            ),
            true,
        ));
        out.push((
            req(
                wire::KIND_CONTROL,
                0,
                control(1, Authority::Root, op),
                [2; 8],
                &sig,
            ),
            true,
        ));
        let mut hot = control(1, Authority::Root, op);
        hot[1] = 0;
        out.push((
            req(wire::KIND_CONTROL, 2, hot, [0; 8], &vec![1; 64]),
            op == Operation::Pause,
        ));
    }
    let pause = control(1, Authority::Hot, Operation::Pause);
    out.push((
        req(wire::KIND_CONTROL, 0, pause, [0; 8], &vec![1; 64]),
        false,
    )); // hot without a session
    out.push((
        req(wire::KIND_CONTROL, 2, pause, [1; 8], &vec![1; 64]),
        false,
    )); // hot with an R commitment
    out.push((
        req(
            wire::KIND_CONTROL,
            2,
            control(1, Authority::Root, Operation::Pause),
            [0; 8],
            &sig,
        ),
        false,
    )); // root with a session
    for (at, v) in [(0usize, 5u8), (1, 2), (3, 1), (40, 1)] {
        let mut b = control(1, Authority::Root, Operation::Resume);
        b[at] = v;
        out.push((req(wire::KIND_CONTROL, 0, b, [0; 8], &sig), false));
    }
    let mut stake = control(
        1,
        Authority::Root,
        Operation::StakeDelta {
            magnitude: 1,
            withdraw: false,
        },
    );
    stake[24] = 2;
    out.push((req(wire::KIND_CONTROL, 0, stake, [0; 8], &sig), false));
    // The owner-level ops (5..7, worm id 0) and RETIRE (8, a worm's): docs/worm.md.
    for (worm_id, op) in [
        (0, Operation::Allocate { owner: 14 }),
        (0, Operation::Deallocate),
        (
            0,
            Operation::FundsOut {
                amount: 5,
                after: 5,
                destination: [0x5d; 32],
            },
        ),
        (3, Operation::Retire),
    ] {
        out.push((
            req(
                wire::KIND_CONTROL,
                0,
                control(worm_id, Authority::Root, op),
                [0; 8],
                &sig,
            ),
            true,
        ));
    }
    let mut named = control(0, Authority::Root, Operation::Deallocate);
    named[8] = 3; // an owner op naming a worm
    out.push((req(wire::KIND_CONTROL, 0, named, [0; 8], &sig), false));
    let mut nothing = control(
        0,
        Authority::Root,
        Operation::FundsOut {
            amount: 5,
            after: 5,
            destination: [0x5d; 32],
        },
    );
    nothing[16..24].fill(0); // FUNDS_OUT of nothing
    out.push((req(wire::KIND_CONTROL, 0, nothing, [0; 8], &sig), false));
    let mut unknown = control(3, Authority::Root, Operation::Retire);
    unknown[0] = 9;
    out.push((req(wire::KIND_CONTROL, 0, unknown, [0; 8], &sig), false));
    // Leader rows: unsigned, account 0, zero body; a TICK's session 0. Kind 23 is no leader row since 9 December (the
    // slot rows are gone; 23 is WORM_FUND, which the sink takes before any parse, in kind 12's form): never parsed.
    let row = |kind: u32, account: u32, session: u64, body: [u8; 64], sig: Vec<u8>| {
        Request {
            header: wire::Header {
                chain: CHAIN,
                kind,
                market: MARKET,
                account,
                nonce: 77,
                session,
                body_len: 64,
                r_commit: [0; 8],
            },
            body: body.to_vec(),
            signature: sig,
        }
        .to_bytes()
    };
    out.push((row(22, 0, 0, [0; 64], vec![]), true));
    out.push((row(23, 0, 5, [0; 64], vec![]), false));
    out.push((row(22, 0, 1, [0; 64], vec![]), false));
    out.push((row(23, 1, 0, [0; 64], vec![]), false));
    let mut timed = [0; 64];
    timed[..8].copy_from_slice(&3_600_000u64.to_le_bytes());
    out.push((row(22, 0, 0, timed, vec![]), true)); // a TICK's time
    out.push((row(23, 0, 0, timed, vec![]), false));
    let mut nz = [0; 64];
    nz[8] = 1;
    out.push((row(22, 0, 0, nz, vec![]), false));
    out.push((row(23, 0, 0, [0; 64], vec![1, 1]), false));
    out
}

pub fn write_wire_cases(out: &mut impl Write) -> io::Result<u32> {
    let cases = wire_cases();
    out.write_all(b"WVMWIRE1")?;
    out.write_all(&(cases.len() as u32).to_le_bytes())?;
    for (bytes, ok) in &cases {
        out.write_all(&(bytes.len() as u32).to_le_bytes())?;
        out.write_all(bytes)?;
        out.write_all(&[u8::from(*ok)])?;
    }
    Ok(cases.len() as u32)
}
