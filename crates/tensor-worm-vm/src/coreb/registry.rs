//! The banked v2 registry of one Core B market: staged parts, the owners' worm-stake
//! funds, the sub-accounts allocated to owners, registered worms with their escrowed
//! stake, and the ordered effects of WORM_REGISTER and WORM_CONTROL.
//!
//! Core B keeps no AMBA balance and no account hierarchy (accounts are flat slots), so
//! this bank adds both, committed through the manifest:
//! - `funds[owner]`: AMBA (atomic units) the owner can stake on worms. Seeded by the
//!   market's opening (genesis or carried); REGISTER and STAKE_DELTA move it between
//!   the owner's available balance and a worm's escrow, never to anyone else.
//! - `allocations[sub_account] = owner`: the trading sub-accounts the opening allocated
//!   to each owner. REGISTER binds one free allocated sub-account to the new worm; from
//!   then on only the VM trades it.
//!
//! The owner's stable identity is `owner_id(chain, market, slot)`: an account slot does
//! not change when its root rotates (ROOT_CHANGE), so a worm follows its owner's current
//! root and current hot sessions. Signature checks (which key, which root, which
//! scheme) are the enclosing authentication's; this layer sees an authenticated signer
//! slot and the authority it signed with.
use super::{
    staging::{Incomplete, Staging},
    wire::{self, Authority, Control, Operation, Register, OBJECT_IMAGE, OBJECT_WEIGHTS},
};
use crate::{
    abi::{weights_hash, Tier, Upload, WormHeader},
    hash, Hash,
};
use std::collections::BTreeMap;

/// Ticks on Core B's grid: limits, marks and fill prices are whole ticks, and one tick
/// is `CO_K` quote atoms per lot (`tc.cuh` TICKS, CO_K, CO_TOP).
pub const CO_K: i64 = 2000;
pub const CO_TOP: i64 = 1023;
pub const TICK_MIN: u16 = 1;
pub const TICK_MAX: u16 = 1022;
/// Provisioned storage of one worm's ownership index (live and staged orders): a staged
/// PLACE that would exceed it is rejected like any other intent. A fixed allocation the
/// same on every validator, not a trading rule; raising it changes only memory.
pub const MAX_WORM_ORDERS: usize = 64;

/// One AMBA in atomic units (AMBA has 9 decimals on the L1).
pub const AMBA: u64 = 1_000_000_000;
/// What one term may put into its market's code and weights (consensus): every REGISTER and UPDATE_WEIGHTS since the
/// term opened is charged `blob_charge` of its object's bytes, and so is each blob the opening carried; a write that
/// would take the term past `TERM_BLOB_BYTES`, or its owner's writes this term past `OWNER_BLOB_BYTES`, is refused
/// (`StorageFull`, `OwnerQuota`). The CUDA port's arena holds them (kernels/worm_vm/coreb, `Blobs`).
pub const TERM_BLOB_BYTES: u64 = 24 << 20;
pub const OWNER_BLOB_BYTES: u64 = 2 << 20;
pub const BLOB_MIN_CHARGE: u64 = 4096;
/// The registered worms' persistent-state bytes: each one's `state_len` (RETIRE frees it; the CUDA port's packed
/// `Bank::state`, `STATE_BYTES`); past it a REGISTER is refused (`StorageFull`).
pub const STATE_ARENA_BYTES: u64 = 524_288;
/// The parts one owner may hold staged at once (a Tier 2 image at its maximum is 357); past it a part is refused
/// (`OwnerStagingFull`), unless it is already staged.
pub const OWNER_PARTS: usize = 384;
/// What a write of an object of `len` bytes is charged: its length rounded up to 8, plus 8, and at least
/// `BLOB_MIN_CHARGE`.
pub fn blob_charge(len: usize) -> u64 {
    (((len as u64) + 7) & !7)
        .saturating_add(8)
        .max(BLOB_MIN_CHARGE)
}
/// A bank's storage caps: a market's are the constants above; a test's bank may hold less.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Storage {
    pub blob_cap: u64,
    pub owner_cap: u64,
    pub state_cap: u64,
    pub owner_parts: usize,
}
pub const MARKET_STORAGE: Storage = Storage {
    blob_cap: TERM_BLOB_BYTES,
    owner_cap: OWNER_BLOB_BYTES,
    state_cap: STATE_ARENA_BYTES,
    owner_parts: OWNER_PARTS,
};
/// One USDC in quote atoms (6 decimals).
pub const USDC: u64 = 1_000_000;

/// The market's worm stake rules: consensus parameters, set by the market's opening (genesis
/// or carried terms) and committed in the manifest, so a new value is a new opening, never a
/// literal in a check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StakeParams {
    /// AMBA atoms a Tier 1 worm needs to hold a slot. A tier needs this times its compute
    /// weight (Tier 2: 4x), so stake per compute unit is constant, as the spec's
    /// stake x 1,000,000 / tier ranking assumes.
    pub min_slot_stake: u64,
    /// Quote atoms of max_position_notional each whole AMBA staked allows (the worm's own
    /// collateral and Core B's reserve still apply on top).
    pub notional_per_amba: u64,
    /// Distinct quote levels per side: `levels_base` at the minimum, `levels_step` more for
    /// each further `min_slot_stake`, at most `levels_max`.
    pub levels_base: u32,
    pub levels_step: u32,
    pub levels_max: u32,
    /// The epoch (milliseconds of the leader-stamped tick time): withdrawn stake unlocks at
    /// the first tick of a later epoch.
    pub epoch_ms: u64,
    /// Consecutive faulted invocations (VM error or budget overrun) that pause a worm until
    /// its owner resumes it; 0: none.
    pub fault_limit: u32,
}
/// The stake numbers: the minimum, 10,000 AMBA, is the chosen one; every other value is a TEST
/// value, sized for a handful of worm owners at the start. Nothing is pledged or burned.
///
pub const TEST_STAKE: StakeParams = StakeParams {
    min_slot_stake: 10_000 * AMBA,
    notional_per_amba: USDC,
    levels_base: 8,
    levels_step: 8,
    levels_max: 32,
    epoch_ms: 3_600_000,
    fault_limit: 3,
};
impl StakeParams {
    /// The stake a tier's slot needs.
    pub fn tier_stake(&self, tier: Tier) -> u128 {
        u128::from(self.min_slot_stake) * u128::from(tier.weight())
    }
    /// The largest max_position_notional a stake allows (whole AMBA only).
    pub fn notional_cap(&self, stake: u64) -> u128 {
        u128::from(stake / AMBA) * u128::from(self.notional_per_amba)
    }
    /// Distinct quote levels a side may hold at this stake (0 below the minimum).
    pub fn levels(&self, stake: u64) -> u32 {
        if stake < self.min_slot_stake || self.min_slot_stake == 0 {
            return 0;
        }
        let extra = (stake - self.min_slot_stake) / self.min_slot_stake;
        let levels = u64::from(self.levels_base) + u64::from(self.levels_step) * extra;
        levels.min(u64::from(self.levels_max)) as u32
    }
}

/// An owner's worm-stake AMBA: available to stake, and withdrawn stake waiting for its
/// epoch to end (`unstaking`, unlocking at the first tick of an epoch after `unlock_epoch`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnerFunds {
    pub available: u64,
    pub unstaking: u64,
    pub unlock_epoch: u64,
}

/// An owner's bridged AMBA (docs/worm.md): ever credited from the bridge (kind 23
/// WORM_FUND, the validators' quorum figure of the owner's ledger: deposited - staked) and ever sent back out
/// (FUNDS_OUT's `after`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bridged {
    pub received: u64,
    pub sent: u64,
}

pub fn owner_id(chain: &Hash, market: u32, slot: u32) -> Hash {
    hash(&[
        b"amoeba/tensor/worm-owner/v2",
        chain,
        &market.to_le_bytes(),
        &slot.to_le_bytes(),
    ])
}

/// Why an ordered v2 request applied nothing. Every check precedes the first change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Malformed,
    WrongMarket,
    WrongChain,
    /// Parts are missing, out of order, of another object or owner.
    Incomplete(Incomplete),
    /// Header, lengths, hashes or static code checks failed.
    BadImage,
    DuplicateWorm,
    WrongOwner,
    NotAllocated,
    SubAccountBound,
    /// The sub-account still has resting orders (the worm's ownership index would not
    /// cover them).
    SubAccountBusy,
    InsufficientStake,
    StakeOverflow,
    EquityMismatch,
    NoMark,
    UnknownWorm,
    /// Replacement weights exceed the tier's code + weights budget.
    OverBudget,
    BadLimits,
    RegistryFull,
    StagingFull,
    /// The stake is below the tier's slot minimum (`StakeParams::tier_stake`), or a
    /// withdrawal would leave a running worm below it.
    StakeBelowMinimum,
    /// max_position_notional above what the stake allows (`StakeParams::notional_cap`).
    NotionalOverCap,
    /// An upload part whose owner has no standing on this market: no allocated sub-account and
    /// no worm-stake funds (`Bank::has_standing`).
    OwnerUnfunded,
    /// ALLOCATE of a sub-account that already has an owner.
    AlreadyAllocated,
    /// FUNDS_OUT of more than the owner's available AMBA.
    InsufficientFunds,
    /// FUNDS_OUT whose `after` is not the owner's sent plus its amount; a fund total at or below what the bridge
    /// already credited.
    WrongTotal,
    /// ALLOCATE of a sub-account to itself.
    SelfAllocation,
    /// RETIRE of a worm that still has stake, is active, or has orders.
    NotStopped,
    /// A write past this term's code and weights or persistent state (`Storage::blob_cap`, `state_cap`).
    StorageFull,
    /// A write past its owner's share of this term's code and weights (`Storage::owner_cap`).
    OwnerQuota,
    /// A new part from an owner that already holds `Storage::owner_parts` staged.
    OwnerStagingFull,
}

/// One order a worm owns, by its client id (the VM's order id is its zero extension).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owned {
    pub side: u8,
    pub flags: u8,
    pub tick: u16,
    /// The order's Core B FIFO position (its applied row).
    pub position: u64,
    /// Remaining lots when last seen by the v2 layer (fills between ticks are found by
    /// comparing with the book).
    pub remaining: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Worm {
    pub header: WormHeader,
    pub owner: u32,
    pub sub_account: u32,
    pub code: Vec<u8>,
    pub weights: Vec<u8>,
    pub state: Vec<u8>,
    pub orders: BTreeMap<u32, Owned>,
    /// Average-cost basis of the current position: lots and their total cost in quote
    /// atoms (same sign as the position; zero when flat).
    pub basis_lots: i64,
    pub basis_cost: i128,
    /// Consecutive faulted invocations (`StakeParams::fault_limit`).
    pub faults: u32,
}
impl Worm {
    pub fn entry_price(&self) -> i64 {
        if self.basis_lots == 0 {
            0
        } else {
            self.basis_cost.wrapping_div(i128::from(self.basis_lots)) as i64
        }
    }
}

/// A sub-account's opening funded row, as the enclosing ledger shows it at this position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Funded {
    pub net_lots: i64,
    pub collateral: i64,
}
/// The market a bank's worms trade (docs/worm.md 6.8). The VM sees the same
/// units either way: a price is quote atoms per lot; only the funded row's meaning changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kind {
    /// Core B futures: a row is `Funded {net_lots, collateral}`; tick `t` is `t x CO_K`.
    #[default]
    Futures,
    /// A spot market: a row is `Funded {net_lots: AMBA units (10^-9), collateral: USDC
    /// atoms}`; tick `t` costs `lo + t x step` USDC atoms a lot of `lot` AMBA units.
    Spot { lo: i64, step: i64, lot: i64 },
}
impl Kind {
    /// Quote atoms per lot at `tick`.
    pub fn price(&self, tick: u16) -> i64 {
        match *self {
            Kind::Futures => i64::from(tick) * CO_K,
            Kind::Spot { lo, step, .. } => lo + i64::from(tick) * step,
        }
    }
    /// The tick a VM price names, if it is on the grid (not checked against the domain).
    pub fn tick_of(&self, price: i64) -> Option<i64> {
        match *self {
            Kind::Futures => (price % CO_K == 0).then_some(price / CO_K),
            Kind::Spot { lo, step, .. } => {
                (price >= lo && (price - lo) % step == 0).then_some((price - lo) / step)
            }
        }
    }
    /// The VM's `position_lots`: futures' signed net lots; spot's whole lots of AMBA held.
    pub fn position_lots(&self, row: Funded) -> i64 {
        match *self {
            Kind::Futures => row.net_lots,
            Kind::Spot { lot, .. } => row.net_lots.div_euclid(lot),
        }
    }
    /// The row's value at `mark` (quote atoms): futures' collateral plus the marked
    /// position; spot's USDC plus its AMBA at the mark's cost a lot (rounded down).
    pub fn equity(&self, row: Funded, mark: Option<u16>) -> Option<i64> {
        let v = match *self {
            Kind::Futures => {
                if row.net_lots == 0 {
                    return Some(row.collateral);
                }
                i128::from(row.collateral)
                    + i128::from(row.net_lots) * i128::from(mark?) * i128::from(CO_K)
            }
            Kind::Spot { lot, .. } => {
                if row.net_lots == 0 {
                    return Some(row.collateral);
                }
                let p = i128::from(self.price(mark?));
                i128::from(row.collateral)
                    + (i128::from(row.net_lots) * p).div_euclid(i128::from(lot))
            }
        };
        i64::try_from(v).ok()
    }
    /// The VM's `collateral`: futures' own; spot's whole value at the mark, so that the
    /// spec's margin rule at 10,000 bps allows no leverage (docs/worm-vm-spot section 1).
    pub fn view_collateral(&self, row: Funded, mark: Option<u16>) -> Option<i64> {
        match *self {
            Kind::Futures => Some(row.collateral),
            Kind::Spot { .. } => self.equity(row, mark),
        }
    }
    /// Whether the row funds resting sums `g`: futures' capped claim (`co_free >= 0`);
    /// spot's fully paid book (unified `req_with`): USDC for every bid at its cost, AMBA
    /// for every ask's lots.
    pub fn funds(&self, row: Funded, g: &super::market::Agg) -> bool {
        match *self {
            Kind::Futures => super::market::co_free(row.net_lots, row.collateral, g) >= 0,
            Kind::Spot { lo, step, lot } => {
                let usdc = i128::from(lo) * g.bid_lots + i128::from(step) * g.bid_cost;
                let amba = i128::from(lot) * g.ask_lots;
                i128::from(row.collateral) >= usdc && i128::from(row.net_lots) >= amba
            }
        }
    }
    /// A fill of `lots` (positive: bought) for `cash` quote atoms (positive: received).
    pub fn fill(&self, row: Funded, lots: i64, cash: i128) -> Option<Funded> {
        let base = match *self {
            Kind::Futures => i128::from(lots),
            Kind::Spot { lot, .. } => i128::from(lots) * i128::from(lot),
        };
        Some(Funded {
            net_lots: i64::try_from(i128::from(row.net_lots) + base).ok()?,
            collateral: i64::try_from(i128::from(row.collateral) + cash).ok()?,
        })
    }
}

pub fn marked_equity(row: Funded, mark: Option<u16>) -> Option<i64> {
    if row.net_lots == 0 {
        return Some(row.collateral);
    }
    let mark = i128::from(mark?);
    let v = i128::from(row.collateral) + i128::from(row.net_lots) * mark * i128::from(CO_K);
    i64::try_from(v).ok()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bank {
    pub chain: Hash,
    pub market: u32,
    pub staging: Staging,
    pub params: StakeParams,
    pub funds: BTreeMap<u32, OwnerFunds>,
    pub allocations: BTreeMap<u32, u32>,
    /// The owners' bridged AMBA (in the manifest after the staged parts).
    pub amba: BTreeMap<u32, Bridged>,
    pub worms: BTreeMap<u64, Worm>,
    pub capacity: usize,
    /// The certified oracle mark on the tick grid (absent until the first import). On a
    /// spot market, the section's committed Meteora sample as the nearest tick.
    pub mark: Option<u16>,
    /// The market the worms trade: futures (the default) or spot.
    pub kind: Kind,
    /// The last logical tick applied (0: none), its leader-stamped time and epoch.
    pub last_tick: u64,
    pub last_time_ms: u64,
    pub epoch: u64,
    /// The newest eight fills, newest first (spec §2 TradeEntry, prices in atoms).
    pub tape: [crate::abi::TradeEntry; 8],
    /// This term's storage: what its code and weights writes were charged (`blob_charge`), each owner's share of
    /// them, the persistent-state bytes its registrations took, and the caps. Consensus, never serialized (a term opens
    /// with its carried blobs' charge and no owner's share).
    pub blob_term: u64,
    pub blob_use: BTreeMap<u32, u64>,
    pub state_used: u64,
    pub storage: Storage,
}

/// What an applied request did, for its receipt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Applied {
    Registered {
        worm_id: u64,
        parts: usize,
    },
    Paused {
        cancelled: Vec<u32>,
    },
    Resumed,
    WeightsUpdated {
        parts: usize,
    },
    LimitsUpdated,
    Staked {
        staked: u64,
        available: u64,
    },
    /// A withdrawal: `unstaking` waits for the epoch's end. Withdrawing everything stops
    /// the worm at once (`cancelled`: its live orders, which the enclosing book cancels).
    Unstaked {
        staked: u64,
        unstaking: u64,
        cancelled: Vec<u32>,
    },
    Allocated,
    Deallocated,
    /// FUNDS_OUT: `amount` left the owner's available AMBA; the owner's sent is now `after`.
    FundsOut {
        amount: u64,
        after: u64,
    },
    /// RETIRE: the worm left the registry; its sub-account is free.
    Retired,
}

impl Bank {
    pub fn new(chain: Hash, market: u32, staging: usize, capacity: usize) -> Self {
        Self {
            chain,
            market,
            staging: Staging::new(staging),
            params: TEST_STAKE,
            funds: BTreeMap::new(),
            allocations: BTreeMap::new(),
            amba: BTreeMap::new(),
            worms: BTreeMap::new(),
            capacity,
            mark: None,
            kind: Kind::Futures,
            last_tick: 0,
            last_time_ms: 0,
            epoch: 0,
            tape: Default::default(),
            blob_term: 0,
            blob_use: BTreeMap::new(),
            state_used: 0,
            storage: MARKET_STORAGE,
        }
    }
    /// Whether `owner` may write `charge` more bytes of code and weights this term.
    fn storage_room(&self, owner: u32, charge: u64) -> Result<(), Refusal> {
        let used = self.blob_use.get(&owner).copied().unwrap_or(0);
        if used
            .checked_add(charge)
            .is_none_or(|t| t > self.storage.owner_cap)
        {
            return Err(Refusal::OwnerQuota);
        }
        if self
            .blob_term
            .checked_add(charge)
            .is_none_or(|t| t > self.storage.blob_cap)
        {
            return Err(Refusal::StorageFull);
        }
        Ok(())
    }
    fn storage_spend(&mut self, owner: u32, charge: u64) {
        *self.blob_use.entry(owner).or_default() += charge;
        self.blob_term += charge;
    }
    pub fn available(&self, owner: u32) -> u64 {
        self.funds.get(&owner).map_or(0, |f| f.available)
    }
    /// Set an owner's available worm-stake AMBA (the opening's).
    pub fn set_funds(&mut self, owner: u32, available: u64) {
        self.funds.entry(owner).or_default().available = available;
    }
    pub fn active_count(&self) -> usize {
        self.worms.values().filter(|w| w.header.active == 1).count()
    }
    fn bound(&self, sub_account: u32) -> bool {
        self.worms.values().any(|w| w.sub_account == sub_account)
    }
    /// Whether a Core B account is a bound worm sub-account (only the VM trades it).
    pub fn is_bound(&self, account: u32) -> bool {
        self.bound(account)
    }

    /// What the bridge ever credited to `owner`.
    pub fn amba_received(&self, owner: u32) -> u64 {
        self.amba.get(&owner).map_or(0, |a| a.received)
    }
    pub fn amba_sent(&self, owner: u32) -> u64 {
        self.amba.get(&owner).map_or(0, |a| a.sent)
    }
    /// Kind 23 WORM_FUND: `total` is the validators' quorum figure of `owner`'s bridged AMBA. Credits total -
    /// received to the owner's available AMBA and keeps received = total; returns the AMBA credited. The enclosing
    /// auth refuses a total at or below received first (ALREADY_EXECUTED, no position); here it is WrongTotal.
    pub fn fund(&mut self, owner: u32, total: u64) -> Result<u64, Refusal> {
        let received = self.amba_received(owner);
        if total <= received {
            return Err(Refusal::WrongTotal);
        }
        let add = total - received;
        let available = self
            .available(owner)
            .checked_add(add)
            .ok_or(Refusal::StakeOverflow)?;
        self.funds.entry(owner).or_default().available = available;
        self.amba.entry(owner).or_default().received = total;
        Ok(add)
    }

    /// Whether `owner` has standing on this market's v2 layer: an allocated sub-account, or
    /// worm-stake funds (available or unstaking).
    pub fn has_standing(&self, owner: u32) -> bool {
        self.allocations.values().any(|&o| o == owner)
            || self
                .funds
                .get(&owner)
                .is_some_and(|f| f.available != 0 || f.unstaking != 0)
    }

    /// Stage one WORM_UPLOAD_PART (already parsed). A part for another market or chain
    /// is refused like any request for them. A part is unsigned, so anyone can send one in
    /// any owner's name: only an owner with standing (`has_standing`) can stage, so a market
    /// whose opening gives no owner funds or an allocation applies no v2 row at all (9
    /// December: v2 rows have no row proofs yet, and shared USDC verifies every applied row).
    pub fn upload(&mut self, part: wire::Part) -> Result<super::staging::Staged, Refusal> {
        if part.market != self.market {
            return Err(Refusal::WrongMarket);
        }
        if part.chain != self.chain {
            return Err(Refusal::WrongChain);
        }
        if !self.has_standing(part.account) {
            return Err(Refusal::OwnerUnfunded);
        }
        if self.staging.get(&part.id).is_none()
            && self.staging.owned(part.account) >= self.storage.owner_parts
        {
            return Err(Refusal::OwnerStagingFull);
        }
        match self.staging.stage(part) {
            super::staging::Staged::Full => Err(Refusal::StagingFull),
            s => Ok(s),
        }
    }

    /// WORM_REGISTER signed by `signer`'s current root. `row` is the sub-account's funded
    /// row at this position and `live_orders` its resting orders there, which must be none.
    /// Nothing changes unless every check passes.
    pub fn register(
        &mut self,
        signer: u32,
        body: &Register,
        row: Funded,
        live_orders: u32,
    ) -> Result<Applied, Refusal> {
        if self.allocations.get(&body.sub_account) != Some(&signer) {
            return Err(Refusal::NotAllocated);
        }
        if self.bound(body.sub_account) {
            return Err(Refusal::SubAccountBound);
        }
        if live_orders != 0 {
            return Err(Refusal::SubAccountBusy);
        }
        let (image, ids) = self
            .staging
            .assemble(&body.head, &self.chain, self.market, signer, OBJECT_IMAGE)
            .map_err(Refusal::Incomplete)?;
        let upload = Upload::decode(&image).map_err(|_| Refusal::BadImage)?;
        let h = *upload.header();
        if self.worms.contains_key(&h.worm_id) {
            return Err(Refusal::DuplicateWorm);
        }
        if h.owner_account != owner_id(&self.chain, self.market, signer) {
            return Err(Refusal::WrongOwner);
        }
        let tier = Tier::try_from(h.tier).map_err(|_| Refusal::BadImage)?;
        if u128::from(h.staked_amba) < self.params.tier_stake(tier) {
            return Err(Refusal::StakeBelowMinimum);
        }
        if u128::from(h.max_position_notional) > self.params.notional_cap(h.staked_amba) {
            return Err(Refusal::NotionalOverCap);
        }
        if self.available(signer) < h.staked_amba {
            return Err(Refusal::InsufficientStake);
        }
        let equity = self.kind.equity(row, self.mark).ok_or(Refusal::NoMark)?;
        if h.peak_equity != equity {
            return Err(Refusal::EquityMismatch);
        }
        if self.worms.len() >= self.capacity {
            return Err(Refusal::RegistryFull);
        }
        if self.state_used + u64::from(h.state_len) > self.storage.state_cap {
            return Err(Refusal::StorageFull);
        }
        let charge = blob_charge(image.len());
        self.storage_room(signer, charge)?;
        // Effects, all at this position.
        self.storage_spend(signer, charge);
        self.state_used += u64::from(h.state_len);
        if h.staked_amba > 0 {
            self.funds.get_mut(&signer).unwrap().available -= h.staked_amba;
        }
        let code = upload.program().bytes();
        self.worms.insert(
            h.worm_id,
            Worm {
                header: h,
                owner: signer,
                sub_account: body.sub_account,
                code,
                weights: upload.weights().to_vec(),
                state: vec![0; h.state_len as usize],
                orders: BTreeMap::new(),
                basis_lots: 0,
                basis_cost: 0,
                faults: 0,
            },
        );
        self.staging.consume(&ids);
        Ok(Applied::Registered {
            worm_id: h.worm_id,
            parts: ids.len(),
        })
    }

    /// WORM_CONTROL from `signer` with the authority it was verified under (a hot session
    /// for PAUSE only; `Control::from_bytes` refuses other pairs). PAUSE returns the
    /// client ids whose orders the enclosing book must cancel at this position.
    pub fn control(&mut self, signer: u32, c: &Control) -> Result<Applied, Refusal> {
        // The owner-level ops (worm_id 0, the root: Control::from_bytes). ALLOCATE and DEALLOCATE are the
        // sub-account's (the signer); FUNDS_OUT is the owner's.
        match c.operation {
            Operation::Allocate { owner } => {
                if owner == signer {
                    return Err(Refusal::SelfAllocation);
                }
                if self.allocations.contains_key(&signer) {
                    return Err(Refusal::AlreadyAllocated);
                }
                self.allocations.insert(signer, owner);
                return Ok(Applied::Allocated);
            }
            Operation::Deallocate => {
                if !self.allocations.contains_key(&signer) {
                    return Err(Refusal::NotAllocated);
                }
                if self.bound(signer) {
                    return Err(Refusal::SubAccountBound);
                }
                self.allocations.remove(&signer);
                return Ok(Applied::Deallocated);
            }
            Operation::FundsOut { amount, after, .. } => {
                let available = self
                    .available(signer)
                    .checked_sub(amount)
                    .ok_or(Refusal::InsufficientFunds)?;
                if self.amba_sent(signer).checked_add(amount) != Some(after) {
                    return Err(Refusal::WrongTotal);
                }
                self.funds.entry(signer).or_default().available = available;
                self.amba.entry(signer).or_default().sent = after;
                return Ok(Applied::FundsOut { amount, after });
            }
            _ => {}
        }
        let w = self.worms.get(&c.worm_id).ok_or(Refusal::UnknownWorm)?;
        if w.owner != signer {
            return Err(Refusal::WrongOwner);
        }
        if c.authority == Authority::Hot && c.operation != Operation::Pause {
            return Err(Refusal::Malformed);
        }
        match c.operation {
            Operation::Retire => {
                if w.header.staked_amba != 0 || w.header.active != 0 || !w.orders.is_empty() {
                    return Err(Refusal::NotStopped);
                }
                self.state_used -= u64::from(w.header.state_len);
                self.worms.remove(&c.worm_id);
                Ok(Applied::Retired)
            }
            Operation::Pause => {
                let w = self.worms.get_mut(&c.worm_id).unwrap();
                w.header.active = 0;
                let cancelled: Vec<u32> = w.orders.keys().copied().collect();
                w.orders.clear();
                Ok(Applied::Paused { cancelled })
            }
            Operation::Resume => {
                let tier = Tier::try_from(w.header.tier).map_err(|_| Refusal::BadImage)?;
                if u128::from(w.header.staked_amba) < self.params.tier_stake(tier) {
                    return Err(Refusal::StakeBelowMinimum);
                }
                // A worm re-funded after withdrawing everything may hold less than its limits need.
                if u128::from(w.header.max_position_notional)
                    > self.params.notional_cap(w.header.staked_amba)
                {
                    return Err(Refusal::NotionalOverCap);
                }
                let w = self.worms.get_mut(&c.worm_id).unwrap();
                w.header.active = 1;
                w.faults = 0;
                Ok(Applied::Resumed)
            }
            Operation::UpdateWeights { head } => {
                let (object, ids) = self
                    .staging
                    .assemble(&head, &self.chain, self.market, signer, OBJECT_WEIGHTS)
                    .map_err(Refusal::Incomplete)?;
                let (declared, weights) = object.split_at(32);
                if weights_hash(weights) != declared {
                    return Err(Refusal::BadImage);
                }
                let tier = Tier::try_from(w.header.tier).map_err(|_| Refusal::BadImage)?;
                if w.code.len() + weights.len() > tier.image_limit() {
                    return Err(Refusal::OverBudget);
                }
                let charge = blob_charge(object.len());
                self.storage_room(signer, charge)?;
                self.storage_spend(signer, charge);
                let w = self.worms.get_mut(&c.worm_id).unwrap();
                w.header.weights_hash = declared.try_into().unwrap();
                w.header.weights_len = weights.len() as u32;
                w.weights = weights.to_vec();
                self.staging.consume(&ids);
                Ok(Applied::WeightsUpdated { parts: ids.len() })
            }
            Operation::UpdateLimits {
                max_position_notional,
                max_drawdown_bps,
            } => {
                if max_drawdown_bps > 10_000 {
                    return Err(Refusal::BadLimits);
                }
                if u128::from(max_position_notional)
                    > self.params.notional_cap(w.header.staked_amba)
                {
                    return Err(Refusal::NotionalOverCap);
                }
                let w = self.worms.get_mut(&c.worm_id).unwrap();
                w.header.max_position_notional = max_position_notional;
                w.header.max_drawdown_bps = max_drawdown_bps;
                Ok(Applied::LimitsUpdated)
            }
            Operation::StakeDelta {
                magnitude,
                withdraw: false,
            } => {
                let available = self.available(signer);
                let staked = w
                    .header
                    .staked_amba
                    .checked_add(magnitude)
                    .ok_or(Refusal::StakeOverflow)?;
                let available = available
                    .checked_sub(magnitude)
                    .ok_or(Refusal::InsufficientStake)?;
                self.worms.get_mut(&c.worm_id).unwrap().header.staked_amba = staked;
                self.funds.entry(signer).or_default().available = available;
                Ok(Applied::Staked { staked, available })
            }
            Operation::StakeDelta {
                magnitude,
                withdraw: true,
            } => {
                // Withdrawn stake waits for the epoch's end. All of it: the worm stops at once
                // (its orders cancelled, inactive until a RESUME with enough stake). Part of
                // it: what stays must still hold the tier's slot and the worm's limits.
                let staked = w
                    .header
                    .staked_amba
                    .checked_sub(magnitude)
                    .ok_or(Refusal::InsufficientStake)?;
                let tier = Tier::try_from(w.header.tier).map_err(|_| Refusal::BadImage)?;
                if staked != 0 {
                    if u128::from(staked) < self.params.tier_stake(tier) {
                        return Err(Refusal::StakeBelowMinimum);
                    }
                    if u128::from(w.header.max_position_notional) > self.params.notional_cap(staked)
                    {
                        return Err(Refusal::NotionalOverCap);
                    }
                }
                let f = self.funds.get(&signer).copied().unwrap_or_default();
                let unstaking = f
                    .unstaking
                    .checked_add(magnitude)
                    .ok_or(Refusal::StakeOverflow)?;
                let epoch = self.epoch;
                self.funds.insert(
                    signer,
                    OwnerFunds {
                        unstaking,
                        unlock_epoch: epoch,
                        ..f
                    },
                );
                let w = self.worms.get_mut(&c.worm_id).unwrap();
                w.header.staked_amba = staked;
                let cancelled = if staked == 0 {
                    w.header.active = 0;
                    let ids: Vec<u32> = w.orders.keys().copied().collect();
                    w.orders.clear();
                    ids
                } else {
                    Vec::new()
                };
                Ok(Applied::Unstaked {
                    staked,
                    unstaking,
                    cancelled,
                })
            }
            Operation::Allocate { .. } | Operation::Deallocate | Operation::FundsOut { .. } => {
                unreachable!("owner-level ops returned above")
            }
        }
    }

    /// Release withdrawn stake whose epoch ended (`epoch` is a tick's): whether any moved.
    pub fn release(&mut self, epoch: u64) -> bool {
        let mut any = false;
        for f in self.funds.values_mut() {
            if f.unstaking > 0 && f.unlock_epoch < epoch {
                f.available = f.available.saturating_add(f.unstaking);
                f.unstaking = 0;
                any = true;
            }
        }
        any
    }
    pub fn releasable(&self, epoch: u64) -> bool {
        self.funds
            .values()
            .any(|f| f.unstaking > 0 && f.unlock_epoch < epoch)
    }

    /// Total AMBA the bank holds for owners: available plus escrowed. Constant under every v2
    /// request but the bridge's (stake only moves between an owner and that owner's worms): a
    /// WORM_FUND adds what it credits, a FUNDS_OUT takes its amount.
    pub fn amba_total(&self) -> u128 {
        self.funds
            .values()
            .map(|f| u128::from(f.available) + u128::from(f.unstaking))
            .sum::<u128>()
            + self
                .worms
                .values()
                .map(|w| u128::from(w.header.staked_amba))
                .sum::<u128>()
    }
}
