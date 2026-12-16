//! The oracle's records: borsh values in the oracle list's store, each at a
//! key hashed from what it is ([`crate::oracle::keys`]). Lists are lists; a
//! record holds what it means and nothing a runtime needs.
use ameba_oracle_heads::channels::{Channel, LtaPrint, LtaTerms};
use borsh::{BorshDeserialize, BorshSerialize};

use crate::oracle::keys::Key;
use crate::Id;

/// Open contracts a board tracks at once: each head and delegation keeps one
/// capture per slot.
pub const RING: usize = 4;
/// Prints a head keeps, oldest first.
pub const PRINTS: usize = 32;
/// Strikes a head can hold (`max_strikes` is at most this).
pub const STRIKES: usize = 8;
/// Items a board holds; each brings its three components (32: a board definition of the Solana markets' CFM
/// rows has 22; components stay within a `u8` index).
pub const MAX_ITEMS: usize = 32;
/// Sources live on a board at once.
pub const MAX_LIVE: usize = 96;
/// Bytes of a head's name.
pub const NAME_MAX: usize = 64;
/// Channels per item: spot, contract, LTA.
pub const CHANNELS: usize = 3;
/// Sample instants per window ([`crate::oracle::samples::instants`]).
pub const WINDOW_SAMPLES: usize = 5;
/// Sample instants per contract: the freeze level's window, then the
/// settlement window's.
pub const SAMPLES: usize = 2 * WINDOW_SAMPLES;
/// The ruling deadline of a board that sets none: seven days after a claim's
/// or a case's first window, for the council to rule. Past it an unruled
/// challenge would hold bonds, escrow and settlement for ever, so it times
/// out instead (its bond back) and the case resolves on the rulings it has.
pub const DEFAULT_RULING_DEADLINE_SECS: u64 = 7 * 86_400;

/// A board's parameters (`ameba_oracle_heads::Params`, spec §7).
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub slash_rate_bps: u16,
    pub max_strikes: u8,
    pub proposer_slash_bps: u16,
    pub prize_cut_bps: u16,
    pub base_fill_prize: u64,
    pub fill_prize_slope_ppb: u64,
    pub base_update_prize: u64,
    pub update_prize_slope_ppb: u64,
    pub claim_bond: u64,
    pub challenge_bond: u64,
    pub challenge_window_secs: u64,
    pub challenge_extension_secs: u64,
    pub head_ttl_secs: u64,
    pub cooldown_secs: u64,
    pub min_delegators: u16,
    pub min_live_sources: u16,
    pub min_settle_weight: u64,
    pub alpha_bps: u16,
    pub floor_post: u64,
    pub beta_bps: u16,
    pub floor_activate: u64,
    /// Heads' window length in business days. Kept for Heads' layout; the
    /// L1 no longer reads it: its window is seven calendar days
    /// (`crate::time::SETTLEMENT_WINDOW_DAYS`).
    pub settlement_business_days: u8,
}

impl Params {
    pub fn rules(&self) -> ameba_oracle_heads::Params {
        ameba_oracle_heads::Params {
            slash_rate_bps: self.slash_rate_bps,
            max_strikes: self.max_strikes,
            proposer_slash_bps: self.proposer_slash_bps,
            prize_cut_bps: self.prize_cut_bps,
            base_fill_prize: self.base_fill_prize,
            fill_prize_slope_ppb: self.fill_prize_slope_ppb,
            base_update_prize: self.base_update_prize,
            update_prize_slope_ppb: self.update_prize_slope_ppb,
            claim_bond: self.claim_bond,
            challenge_bond: self.challenge_bond,
            challenge_window_secs: self.challenge_window_secs,
            challenge_extension_secs: self.challenge_extension_secs,
            head_ttl_secs: self.head_ttl_secs,
            cooldown_secs: self.cooldown_secs,
            min_delegators: self.min_delegators,
            min_live_sources: self.min_live_sources,
            min_settle_weight: self.min_settle_weight,
            alpha_bps: self.alpha_bps,
            floor_post: self.floor_post,
            beta_bps: self.beta_bps,
            floor_activate: self.floor_activate,
            settlement_business_days: self.settlement_business_days,
        }
    }

    pub fn from_rules(p: &ameba_oracle_heads::Params) -> Self {
        Self {
            slash_rate_bps: p.slash_rate_bps,
            max_strikes: p.max_strikes,
            proposer_slash_bps: p.proposer_slash_bps,
            prize_cut_bps: p.prize_cut_bps,
            base_fill_prize: p.base_fill_prize,
            fill_prize_slope_ppb: p.fill_prize_slope_ppb,
            base_update_prize: p.base_update_prize,
            update_prize_slope_ppb: p.update_prize_slope_ppb,
            claim_bond: p.claim_bond,
            challenge_bond: p.challenge_bond,
            challenge_window_secs: p.challenge_window_secs,
            challenge_extension_secs: p.challenge_extension_secs,
            head_ttl_secs: p.head_ttl_secs,
            cooldown_secs: p.cooldown_secs,
            min_delegators: p.min_delegators,
            min_live_sources: p.min_live_sources,
            min_settle_weight: p.min_settle_weight,
            alpha_bps: p.alpha_bps,
            floor_post: p.floor_post,
            beta_bps: p.beta_bps,
            floor_activate: p.floor_activate,
            settlement_business_days: p.settlement_business_days,
        }
    }

    /// What a board accepts: the shared checks, and strikes within a head's
    /// capacity.
    pub fn valid(&self) -> bool {
        self.rules().validate() && usize::from(self.max_strikes) <= STRIKES
    }
}

/// The oracle as a whole.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Config {
    /// The council's five seats; three of them rule each challenge.
    pub council: Vec<Id>,
    /// Bumped each time the seats change (genesis names the first, epoch 1);
    /// a ruling names the one it is under.
    pub council_epoch: u64,
    /// The boards' products, in the order they opened.
    pub boards: Vec<[u8; 32]>,
}

/// An item of a board: a basket member (a commodity bucket) and its channel
/// mix.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Item {
    pub bucket_id: [u8; 32],
    pub weight_bps: u16,
    /// Spot, contract, LTA shares; they add up to 10,000.
    pub mix: [u16; CHANNELS],
    /// `MixBasis` code: none, assumed, matched.
    pub basis: u8,
}

/// A component: one item seen through one channel, at `item * 3 + channel`.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Component {
    pub item: u8,
    pub channel: u8,
    /// Its target sentence's commitment (a sealed object); zero until set.
    pub sentence: [u8; 32],
    pub live_sources: u16,
    pub live_origins: u16,
}

/// A source live on a board.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Live {
    pub head_id: u32,
    pub component: u8,
    /// Another live source of its component shares its origin and came first:
    /// it carries no weight and earns nothing.
    pub duplicate: bool,
    pub since_ts: u64,
    pub delegation: u64,
    pub value: u64,
    pub origin: [u8; 32],
    /// Not a duplicate: the board's reward index when it started earning
    /// (its own index is the board's less this). A duplicate: its own index,
    /// frozen.
    pub reward_offset: u128,
    /// Count used only when at least two substantial delegators are required.
    pub delegators: u16,
    /// An LTA price is in effect strictly before its reset (zero: no reset).
    pub reset_ts: u64,
}

/// A board's contract slot status.
pub const SLOT_EMPTY: u8 = 0;
pub const SLOT_ACCUMULATING: u8 = 1;
pub const SLOT_COLLECTING: u8 = 2;
pub const SLOT_SETTLED: u8 = 3;

/// One of a board's contract slots.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub period: Key,
    pub listing_ts: u64,
    pub freeze_ts: u64,
    pub expiry_ts: u64,
    pub status: u8,
    /// The components' live origins as of the freeze, once captured.
    pub freeze_origins: Option<Vec<u16>>,
    /// Start of the freeze level's window.
    pub freeze_window_ts: u64,
    /// The cutoff K, the expiry plus the contract's challenge window:
    /// admission to the contract is decided on facts as of K, and it settles
    /// strictly after.
    pub cutoff_ts: u64,
    /// The contract's generation (`contract_count` once it listed): unique
    /// per board, never reused like a slot. Exposure to a contract is held
    /// by generation.
    pub gen: u32,
    /// Its members besides the listed sources: `(head, component)` of each
    /// source that went live after the listing and before the freeze.
    pub joined: Vec<(u32, u8)>,
    /// Sources admitted at listing; retirement never removes these members.
    pub listed: Vec<(u32, u8)>,
}

impl Slot {
    /// Accumulating or collecting: its captures still matter.
    pub fn open(&self) -> bool {
        matches!(self.status, SLOT_ACCUMULATING | SLOT_COLLECTING)
    }
}

/// What a board's money is: its bonds, its funding, its delegators' rewards
/// and its prizes. A board is in USDC (oracle cash) unless its definition
/// names AMBA (`Call::SetBoardCurrency`, at setup, before any money moved).
/// AMBA comes from the staking list ([`crate::stake::Event::DepositOracle`])
/// and goes back to it ([`crate::oracle::Call::WithdrawAmba`]); it never
/// mixes with oracle cash, which stays one to one with the chain's
/// `oracle_in - oracle_out`.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Currency {
    #[default]
    Usdc,
    Amba,
}

/// A product's board.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Board {
    pub product_id: [u8; 32],
    pub params: Params,
    pub params_version: u32,
    pub items: Vec<Item>,
    pub components: Vec<Component>,
    pub head_count: u32,
    /// Delegation of every Open, Active and Live head.
    pub total_delegation: u64,
    /// Delegation of Live heads that are not duplicates (what earns).
    pub live_delegation: u64,
    pub live: Vec<Live>,
    pub reward_index: u128,
    /// Delegators' funding that arrived while nothing earned.
    pub reserve: u64,
    pub delegator_funded: u64,
    pub delegator_paid: u64,
    pub prize_funded: u64,
    pub prize_paid: u64,
    /// Bonds the rules forfeit (the old port burned them): held, never paid
    /// out.
    pub cash_held: u64,
    /// Exactly [`RING`] slots.
    pub slots: Vec<Slot>,
    pub contract_count: u32,
    pub created_ts: u64,
    /// How long after its window a claim or source case may wait for its
    /// rulings (0: [`DEFAULT_RULING_DEADLINE_SECS`]).
    pub ruling_deadline_secs: u64,
}

/// Backing for one required delegator depends only on pooled stake.
pub fn heads_backed(delegation: u64, delegators: u16, threshold: u64, minimum: u16) -> bool {
    if minimum >= 2 {
        ameba_oracle_heads::thresholds::activates(delegation, delegators, threshold, minimum)
    } else {
        delegation > 0 && delegation >= threshold
    }
}

impl Live {
    pub fn in_effect(&self, at: u64) -> bool {
        self.reset_ts == 0 || at < self.reset_ts
    }
}

impl Board {
    pub fn live_backed(&self, entry: usize) -> bool {
        let live = &self.live[entry];
        heads_backed(
            live.delegation,
            live.delegators,
            self.params.floor_activate,
            self.params.min_delegators,
        )
    }

    pub fn member(&self, slot: usize, head: u32) -> bool {
        self.slots[slot]
            .listed
            .iter()
            .chain(&self.slots[slot].joined)
            .any(|&(id, _)| id == head)
    }

    pub fn weighs_in(&self, head: &Head, slot: usize, gen: u32) -> bool {
        let s = &self.slots[slot];
        gen != 0 && s.gen == gen && s.open() && self.member(slot, head.head_id)
    }

    pub fn coverage(&self, component: u8, at: u64, slot: Option<usize>) -> (u16, u16) {
        let entries: Vec<_> = self
            .live
            .iter()
            .enumerate()
            .filter(|(_, l)| {
                l.component == component
                    && l.in_effect(at)
                    && slot.is_none_or(|s| self.member(s, l.head_id))
            })
            .collect();
        let origins: Vec<_> = entries
            .iter()
            .map(|&(i, l)| ameba_oracle_heads::channels::OriginEntry {
                origin: l.origin,
                live_at: l.since_ts,
                head_id: l.head_id,
                counts: self.live_backed(i),
            })
            .collect();
        (
            entries.len() as u16,
            ameba_oracle_heads::channels::distinct_origins(&origins) as u16,
        )
    }
}

impl Default for Params {
    fn default() -> Self {
        Self::from_rules(&ameba_oracle_heads::Params::spec_defaults())
    }
}

/// A head's or delegation's running integral of its weight-bearing amount
/// over the head's live time.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Accrual {
    pub since_ts: u64,
    pub integral: u128,
}

pub const CAPTURE_LISTING: u8 = 1;
pub const CAPTURE_FREEZE: u8 = 2;
/// Heads only: it went live inside the contract's accumulation window, one of
/// its members (`Slot::joined`).
pub const CAPTURE_JOINED: u8 = 16;
/// A source admitted by this contract, listed or joined before its freeze.
pub const CAPTURE_MEMBER: u8 = 32;
pub const HELD_MASKS: usize = 1 << RING;

/// What a head or delegation held at an open contract's listing and freeze,
/// captured the first time it is touched after each.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capture {
    pub period: Key,
    pub listing: u128,
    pub freeze: u128,
    pub flags: u8,
    /// Delegations only: the contract's generation (`Slot::gen`).
    pub gen: u32,
}

/// A source's level at one of a contract's instants, from the print deciding
/// it so far: the latest the contract admits at or before the instant, by
/// source time, then claim seq (`source_ts` 0: no print).
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
    pub source_ts: u64,
    /// Raw observation value; its reset is applied at each sample instant.
    pub value: u64,
    pub reset: u64,
}

/// A head's view of the contract in one board slot: its samples and what
/// settlement waits for ([`crate::oracle::samples`]).
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Samples {
    /// [`SAMPLES`] once the slot started on a contract: the freeze window's,
    /// then the settlement window's.
    pub at: Vec<Sample>,
    /// The origin of the print deciding the expiry instant, and the freeze
    /// instant's.
    pub origin: [u8; 32],
    pub freeze_origin: [u8; 32],
    /// The head's `reveals` when the slot started: a claim revealed before
    /// may be admitted, so settlement waits for it while open.
    pub restart_reveals: u32,
    /// The open claims settlement waits for.
    pub waiting: u16,
}

/// A strike: its case (number, opening time and the contract generations
/// unsettled then), and the time it struck.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Strike {
    pub opened_ts: u64,
    pub ts: u64,
    pub case: u32,
    pub open_gens: [u32; RING],
}

/// An accepted print.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Print {
    pub value: u64,
    pub source_ts: u64,
    pub lta: Lta,
    pub claim_seq: u32,
}

impl Print {
    pub fn lta_print(&self) -> LtaPrint {
        LtaPrint {
            source_ts: self.source_ts,
            value: self.value,
            terms: self.lta.terms(),
        }
    }
}

/// A long-term agreement's terms (zero on other channels).
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lta {
    pub effective_from_ts: u64,
    pub next_reset_ts: u64,
    pub floor: u64,
    pub ceiling: u64,
}

impl Lta {
    pub fn terms(&self) -> LtaTerms {
        LtaTerms {
            effective_from_ts: self.effective_from_ts,
            next_reset_ts: self.next_reset_ts,
            floor: self.floor,
            ceiling: self.ceiling,
        }
    }

    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }

    pub fn valid(&self) -> bool {
        (self.effective_from_ts == 0
            || self.next_reset_ts == 0
            || self.effective_from_ts < self.next_reset_ts)
            && (self.floor == 0 || self.ceiling == 0 || self.floor <= self.ceiling)
    }
}

#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeadStatus {
    /// Posted, gathering delegation until its TTL.
    #[default]
    Open,
    /// Enough delegation: open to a fill.
    Active,
    /// Filled: a source on the board.
    Live,
    Retired,
    Expired,
}

/// Source case status.
pub const CASE_NONE: u8 = 0;
pub const CASE_OPEN: u8 = 1;
pub const CASE_STOOD: u8 = 2;
pub const CASE_FELL: u8 = 3;

/// A head's current source case: challenges to the source itself.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Case {
    pub number: u32,
    pub status: u8,
    pub opened_ts: u64,
    pub window_end_ts: u64,
    pub challenges: Vec<Challenge>,
    /// AMBA taken from the proposer for the winners (a fallen case): its
    /// backing's `taken`.
    pub proposer_slashed: u64,
    /// Fixed as it opens: late challenges extend the window only up to it,
    /// no ruling is taken from it, and at it the case resolves on the
    /// rulings it has.
    pub deadline_ts: u64,
    /// The generations of the contracts unsettled when it opened.
    pub open_gens: [u32; RING],
}

/// A head: a source posted by name and spec on one component.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Head {
    pub product_id: [u8; 32],
    pub head_id: u32,
    pub component: u8,
    /// `Channel` code.
    pub channel: u8,
    /// Access class code: public page, login (zkTLS), offline quote,
    /// physical.
    pub access_class: u8,
    pub status: HeadStatus,
    pub name: String,
    /// Its spec's commitment (a sealed object).
    pub spec: [u8; 32],
    pub proposer: Id,
    pub delegation: u64,
    pub delegators: u16,
    pub accrual: Accrual,
    pub posted_ts: u64,
    pub expires_ts: u64,
    pub active_ts: u64,
    pub live_ts: u64,
    pub retired_ts: u64,
    /// Exactly [`RING`].
    pub captures: Vec<Capture>,
    /// Exactly [`RING`]: per slot, the contract's samples.
    pub samples: Vec<Samples>,
    pub strikes: Vec<Strike>,
    pub reward_index_frozen: u128,
    pub value: u64,
    pub value_source_ts: u64,
    pub value_claim_seq: u32,
    pub origin: [u8; 32],
    pub duplicate: bool,
    pub lta: Lta,
    pub fill_value: u64,
    pub fill_source_ts: u64,
    /// The last [`PRINTS`], oldest first.
    pub prints: Vec<Print>,
    pub print_count: u32,
    pub claim_seq: u32,
    pub open_claims: u16,
    /// Claims revealed so far (a claim's `reveal_index`), and of them
    /// finalized, in whatever order.
    pub reveals: u32,
    pub finalized_reveals: u32,
    /// The UTC day of source time of the last update that earned a prize:
    /// one update prize per head per day.
    pub last_prize_day: u32,
    /// The open fill's claim, if any.
    pub open_fill: Option<u32>,
    pub unresolved_cases: u16,
    pub unresolved_since_ts: u64,
    pub case: Case,
    /// First instant below backing; zero while backed.
    pub unbacked_since_ts: u64,
    /// Removed from the live list, while still Live for existing contracts.
    pub evicted_ts: u64,
}

impl Head {
    pub fn channel(&self) -> Channel {
        Channel::from_code(self.channel).unwrap_or(Channel::Spot)
    }
}

/// An owner's delegation to a head.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Delegation {
    pub owner: Id,
    /// Its owner is the head's proposer (kept so on every sync).
    pub is_proposer: bool,
    pub active: u64,
    pub active_since_ts: u64,
    /// The head's case number when `active` last went from zero: only later
    /// cases strike it.
    pub active_since_case: u32,
    /// Added while a case was open against the head: that case never
    /// strikes it.
    pub fresh: u64,
    pub fresh_since_ts: u64,
    pub fresh_since_case: u32,
    pub accrual: Accrual,
    /// Exactly [`RING`].
    pub captures: Vec<Capture>,
    pub applied_strikes: u8,
    /// Leaving: in cooldown, then escrow while exposed.
    pub held_principal: u64,
    pub held: u64,
    pub cooldown_end_ts: u64,
    pub exit_ts: u64,
    /// The head's case number at the last undelegation: cases up to it
    /// strike what is held.
    pub exit_case: u32,
    /// Of `held_principal`, what the cases up to `held_exempt_case` cannot
    /// strike: cooled from `fresh`, or held already when more left during a
    /// case it was not exposed to.
    pub held_exempt: u64,
    pub held_exempt_case: u32,
    /// Per slot: the generation of a contract the held part contributed to
    /// at its last undelegation (0: none); a case opened while it was
    /// unsettled strikes what is held.
    pub held_gens: [u32; RING],
    pub reward_index: u128,
    pub rewards_accrued: u64,
    pub rewards_claimed: u64,
    pub slashed_total: u64,
    pub proposer_slashed: u64,
    pub created_ts: u64,
    /// Weight that contributed to each contract (oldest delegated stake first).
    pub weighed: [u64; RING],
    /// Held principal by the set of contract slots it contributed to.
    pub held_exposed: [u64; HELD_MASKS],
    /// Exemption when the mask answers by contract; liability otherwise.
    pub held_case_adjust: [u64; HELD_MASKS],
    pub case_ref: u32,
    /// Independent cooldowns `(end, amount)`, with no Solana account-size cap.
    pub cooling: Vec<(u64, u64)>,
    /// Positive stake below its share when at least two delegators are needed.
    pub dust: bool,
}

impl Delegation {
    pub fn mask_meets(&self, mask: usize, gens: &[u32]) -> bool {
        (0..RING)
            .any(|i| mask & (1 << i) != 0 && self.held_gens[i] != 0 && gens[i] == self.held_gens[i])
    }

    pub fn held_answering(&self, mask: usize, case: u32, gens: &[u32]) -> u64 {
        let adjust = if case != 0 && self.case_ref == case {
            self.held_case_adjust[mask]
        } else {
            0
        };
        if self.mask_meets(mask, gens) {
            self.held_exposed[mask] - adjust
        } else {
            adjust
        }
    }

    pub fn held_exposure(&self, board: &Board, head: &Head) -> u64 {
        (0..HELD_MASKS)
            .map(|m| {
                if (0..RING)
                    .any(|i| m & (1 << i) != 0 && board.weighs_in(head, i, self.held_gens[i]))
                {
                    self.held_exposed[m]
                } else if head.unresolved_cases > 0 {
                    self.held_answering(m, head.case.number, &head.case.open_gens)
                } else {
                    0
                }
            })
            .sum()
    }

    /// What carries weight: active and fresh.
    pub fn weight(&self) -> u64 {
        self.active.saturating_add(self.fresh)
    }

    pub fn held(&self) -> ameba_oracle_heads::liability::Held {
        ameba_oracle_heads::liability::Held {
            principal: self.held_principal,
            held: self.held,
        }
    }

    pub fn set_held(&mut self, held: ameba_oracle_heads::liability::Held) {
        self.held_principal = held.principal;
        self.held = held.held;
    }
}

#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClaimKind {
    /// The first print of an Active head.
    #[default]
    Fill,
    /// A new print of a Live head.
    Update,
}

#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClaimStatus {
    #[default]
    Committed,
    Revealed,
    Stood,
    Fell,
    Expired,
}

#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ruling {
    #[default]
    Pending,
    Won,
    Lost,
}

/// A bonded challenge to a claim or a source.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Challenge {
    pub challenger: Id,
    /// `ChallengeReason` code.
    pub reason: u8,
    pub bond: u64,
    pub alternative_value: u64,
    pub alternative_source_ts: u64,
    pub evidence: Evidence,
    pub reason_hash: [u8; 32],
    pub opened_ts: u64,
    pub ruling: Ruling,
    pub ruled_ts: u64,
    pub ruled_epoch: u64,
    /// What it was paid when its case closed: cash, and the AMBA awarded it
    /// (the staking list pays that on `Collect`).
    pub paid_usdc: u64,
    pub paid_amba: u64,
}

/// Evidence a claim or challenge cites: `kind` 0 (none) or a sealed object's
/// kind, and its commitment.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evidence {
    pub kind: u8,
    pub commitment: [u8; 32],
}

/// A claim on a head: a fill or an update, committed, revealed, challenged
/// and resolved.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Claim {
    pub seq: u32,
    pub kind: ClaimKind,
    pub status: ClaimStatus,
    pub fetcher: Id,
    pub commit_hash: [u8; 32],
    pub commit_height: u64,
    pub commit_ts: u64,
    pub reveal_deadline_height: u64,
    pub value: u64,
    pub source_ts: u64,
    pub origin: [u8; 32],
    pub lta: Lta,
    pub evidence: Evidence,
    pub bond: u64,
    pub revealed_ts: u64,
    pub window_end_ts: u64,
    /// Its place among the head's reveals (`Head::reveals`).
    pub reveal_index: u32,
    /// Fixed by its first challenge: late challenges extend the window only
    /// up to it, no ruling is taken from it, and at it the claim resolves on
    /// the rulings it has (each unruled challenge timing out, its bond back).
    pub ruling_deadline_ts: u64,
    pub challenges: Vec<Challenge>,
    pub to_claimant: u64,
    /// Losing bonds forfeited: held, never paid out.
    pub bonds_held: u64,
    pub finalized_ts: u64,
    pub prize_points: u64,
    pub epoch: u32,
    pub prize_paid: u64,
    pub prize_claimed: bool,
}

impl Claim {
    /// Every challenge ruled.
    pub fn ruled(&self) -> bool {
        self.challenges.iter().all(|c| c.ruling != Ruling::Pending)
    }

    /// A challenge won: it falls.
    pub fn won(&self) -> bool {
        self.challenges.iter().any(|c| c.ruling == Ruling::Won)
    }

    /// When its last challenge was ruled (0: none).
    pub fn last_ruled_ts(&self) -> u64 {
        self.challenges
            .iter()
            .map(|c| c.ruled_ts)
            .max()
            .unwrap_or(0)
    }
}

#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContractStatus {
    #[default]
    Accumulating,
    Settled,
}

pub const REFERENCE_COMPUTED: u8 = 1;
pub const REFERENCE_AVAILABLE: u8 = 2;
pub const REFERENCE_ASSUMED: u8 = 4;

/// A contract's item: the board's as listed, and its settlement.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContractItem {
    pub bucket_id: [u8; 32],
    pub weight_bps: u16,
    pub mix: [u16; CHANNELS],
    pub basis: u8,
    pub change_ppm: i64,
    pub reference_ppm: i64,
    pub reference_flags: u8,
    pub reference_reason: u8,
    pub degraded_channels: u8,
}

pub const COMPONENT_SETTLED: u8 = 1;
pub const COMPONENT_LIVE: u8 = 2;
pub const COMPONENT_LAST_VALID: u8 = 16;
pub const COMPONENT_FREEZE_RECORDED: u8 = 32;
pub const COMPONENT_FREEZE_CHECKED: u8 = 64;
pub const COMPONENT_FREEZE_PASSED: u8 = 128;

pub const DEGRADED_NONE: u8 = 0;
pub const DEGRADED_FREEZE_CHECK_FAILED: u8 = 1;
pub const DEGRADED_TOO_FEW_ORIGINS: u8 = 2;
pub const DEGRADED_TOO_LITTLE_WEIGHT: u8 = 3;

/// A contract's component: the board's as listed, and its settlement.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct ContractComponent {
    pub item: u8,
    pub channel: u8,
    pub sentence: [u8; 32],
    pub listed_sources: u16,
    pub listed_origins: u16,
    pub freeze_origins: u16,
    pub degraded: u8,
    pub duplicates: u16,
    pub flags: u8,
    pub change_ppm: i64,
    pub freeze_change_ppm: i64,
    pub eligible: u16,
    pub weight: u64,
    /// Every source it settled on, as recorded.
    pub sources: Vec<SourceRecord>,
}

pub const SOURCE_LISTED: u8 = 1;
pub const SOURCE_JOINED: u8 = 2;
pub const SOURCE_LEVEL: u8 = 8;
pub const SOURCE_FREEZE_LEVEL: u8 = 16;
pub const SOURCE_ELIGIBLE: u8 = 32;
pub const SOURCE_RETIRED: u8 = 64;
pub const SOURCE_DUPLICATE: u8 = 128;

/// A source as a contract settled it.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceRecord {
    pub head_id: u32,
    pub flags: u8,
    pub origin: [u8; 32],
    /// The origin deciding its freeze instant: the fallback's duplicates use
    /// it.
    pub freeze_origin: [u8; 32],
    pub live_at: u64,
    pub opening: u64,
    pub integral: u128,
    pub weight: u64,
    pub level: u64,
    pub freeze_level: u64,
    pub change_ppm: i64,
    pub freeze_change_ppm: i64,
}

/// A source live when its contract listed, with its value then.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Listed {
    pub head_id: u32,
    pub component: u8,
    pub duplicate: bool,
    pub opening: u64,
}

/// A contract on a period: the board frozen at listing, then its settlement.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Contract {
    pub period: Key,
    pub product_id: [u8; 32],
    pub slot: u8,
    pub status: ContractStatus,
    /// `SettlementTarget` code.
    pub target: u8,
    pub params: Params,
    pub params_version: u32,
    pub base: u64,
    pub listing_ts: u64,
    pub freeze_ts: u64,
    pub expiry_ts: u64,
    pub terms: [u8; 32],
    pub items: Vec<ContractItem>,
    pub components: Vec<ContractComponent>,
    pub listed: Vec<Listed>,
    pub index_change_ppm: i64,
    pub value: u64,
    pub digest: [u8; 32],
    pub settled_ts: u64,
    pub listed_by: Id,
}

/// A board's month of claim prizes.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Epoch {
    pub start_ts: u64,
    pub end_ts: u64,
    pub prize_pool: u64,
    pub prize_points: u64,
    pub prize_paid: u64,
    pub claims: u32,
    pub claims_paid: u32,
    /// Prize money no prize could claim, moved to a later month's pool once
    /// this one ended; and what came in from ended months.
    pub rolled_out: u64,
    pub rolled_in: u64,
}

/// Sealed bytes: a sentence, a spec, listing terms or evidence.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Object {
    pub kind: u8,
    pub bytes: Vec<u8>,
    pub sealed_by: Id,
    pub sealed_ts: u64,
}
