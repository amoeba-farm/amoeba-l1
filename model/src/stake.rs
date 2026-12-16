//! The staking list (specification §3 and §5): AMBA and where each account
//! points it. It trades nothing, and it is the only place AMBA moves.
//!
//! Backing an oracle source is
//! recorded here, and that slashed stake is held and never paid out. The
//! oracle list decides what happens to stake pointed at a source; this list
//! carries it out when an event names an oracle position that shows it
//! ([`Event::Settle`], [`Event::Collect`]). It checks what it reads: it never
//! returns, holds or takes more than was pointed, and never pays an award it
//! has not first taken.
use std::collections::BTreeMap;

use borsh::{BorshDeserialize, BorshSerialize};

use crate::validators::{ValidatorParams, Validators, ROOT_BYTES};
use crate::vote::Snapshot;
use crate::{add, sub, Error, Id, OracleView, Res, Source, StakeView};

/// What stake can be pointed at (paper §6.1). Only the source is built
/// here; stake goes to a validator by [`Event::Bond`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Target {
    Source(Source),
    /// A validator, by its place in the committee. Not available: the
    /// hand-off between weight changes is open (paper §7.10).
    Validator(u32),
    /// The market-making vault. Not available through this list: its rules,
    /// AMBA pledged against the house maker's losses, are the stake pool of
    /// [`crate::credit`] (`tensor/release/docs/markets.md`, "Credit"), which keeps
    /// its own AMBA ledger for now.
    Vault,
}

// `Register` carries the 897-byte root by value so that an event stays `Copy`,
// as the lists and their tests use it; a model, so the size does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Event {
    /// The signer's AMBA becomes its free stake.
    Stake { amount: u64 },
    /// The signer's free stake becomes AMBA again, at once: free stake backs
    /// nothing (specification §3, flagged for the owner).
    Unstake { amount: u64 },
    /// The signer's free stake is pointed at a target.
    Point { target: Target, amount: u64 },
    /// Anyone: brings `account`'s pointing at `source` in line with the
    /// oracle list at the named position. What the oracle released returns
    /// to free stake, what it slashed goes to the held pot, and what it took
    /// for winning challengers goes to the award pool.
    Settle { account: Id, source: Source },
    /// Anyone: credits `account` the AMBA the oracle list awarded it, from
    /// the award pool.
    Collect { account: Id },
    // ------------------------------------ validators (`crate::validators`)
    /// The signer registers a validator: its Falcon-512 root and its
    /// co-location attestation's hash. Opens the stakers' approval case.
    Register {
        root: [u8; ROOT_BYTES],
        site: [u8; 32],
    },
    /// The signer's free stake bonded to a validator: its own stake if the
    /// signer registered it, delegated stake otherwise.
    Bond { validator: Id, amount: u64 },
    /// A bond starts unbonding: out of the weight at the next configuration,
    /// slashable until released.
    Unbond { validator: Id, amount: u64 },
    /// The signer's unbonding stake whose delay has passed becomes free.
    Withdraw,
    /// A staker's vote on a validator's approval.
    Approve { validator: Id, approve: bool },
    /// The validator's account takes it out of every later configuration.
    Leave { validator: Id },
    /// Anyone: cuts a configuration at this position.
    Configure,
    /// Anyone: a proven fault (the proof by its hash; not checked here).
    SlashValidator { validator: Id, evidence: [u8; 32] },
    // ------------------------------- the credit pool's AMBA (`crate::credit`)
    /// The signer's AMBA grows by `amount` that the credit pool sent here
    /// (`credit::Event::OracleIn`, applied at the pool log position the
    /// submission's stamp names: `user::pool_submission`). Only a user
    /// account's, and only backed by that applied pool line
    /// (`user::CallNotes::backs`); never a user's own call.
    FromPool { amount: u64 },
    /// `amount` of the signer's AMBA (not staked) goes back to the credit
    /// pool: a [`PoolPayout`] the gateway appends to the pool log once every
    /// validator's service shows it (`credit::Event::OracleOut`). Only a user
    /// account's, never locked AMBA, and never more in all than the pool sent
    /// this list.
    ToPool { amount: u64 },
    // ------------------------- AMBA boards' money (`crate::oracle`, AMBA boards)
    /// `amount` of the signer's AMBA (not staked) goes to the oracle list's
    /// AMBA ledger, where an AMBA board takes its bonds and funding from
    /// ([`crate::StakeView::oracle_sent`]; the oracle admits it on the
    /// signer's next call). Never locked AMBA.
    DepositOracle { amount: u64 },
    /// Anyone: credits `account` the AMBA the oracle list paid back to it
    /// ([`crate::OracleView::amba_returned`]) and this list has not yet
    /// credited. Never more in all than every account sent the oracle.
    CollectOracle { account: Id },
}

/// AMBA this list paid back to the credit pool ([`Event::ToPool`]): the
/// account (its number on the market chain), the amount, and `n` the
/// payouts' running total after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct PoolPayout {
    pub account: u32,
    pub amount: u64,
    pub n: u64,
}

/// What "locked" means (`tensor/release/docs/oracle.md`, section 2; a
/// recorded assumption that can be flipped): the reference genesis gives
/// the chain owner's account 20% of the supply, locked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum LockMode {
    /// L1: locked AMBA cannot be transferred or withdrawn (no `Unstake`),
    /// but it can be staked, bonded and pointed, and it votes.
    BondAndVote,
    /// L2: locked AMBA cannot be staked at all, so it neither bonds nor
    /// votes; a stake snapshot never counts a locked account.
    NoStake,
}

/// The locked accounts and what locked means for them.
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Lock {
    pub mode: LockMode,
    pub accounts: Vec<Id>,
}

/// Deliberately broken rules, only so the tests can show each is caught.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Broken {
    #[default]
    None,
    /// A locked account may `Unstake` (withdraw) its stake.
    LockedUnstake,
    /// Under L2, locked AMBA may be staked and is counted in a vote.
    LockedCounted,
    /// A validator's weight is a flat unit, not its bonds.
    FlatWeight,
}

/// One account's pointing at one source. Each total only grows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pointing {
    /// AMBA the account has pointed at the source, ever.
    pub pointed: u64,
    /// Of that, AMBA that came back to the account's free stake.
    pub returned: u64,
    /// Of that, AMBA moved to the held pot.
    pub slashed: u64,
    /// Of that, AMBA taken to pay winning challengers.
    pub taken: u64,
}

impl Pointing {
    /// What is pointed now.
    pub fn now(&self) -> u64 {
        self.pointed - self.returned - self.slashed - self.taken
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StakeList {
    amba: BTreeMap<Id, u64>,
    free: BTreeMap<Id, u64>,
    pointings: BTreeMap<(Id, Source), Pointing>,
    held: u64,
    award_pool: u64,
    collected: BTreeMap<Id, u64>,
    pub(crate) validators: Option<Validators>,
    lock: Option<Lock>,
    #[doc(hidden)]
    pub broken: Broken,
    /// The list's position of the node being run (set by
    /// [`crate::lists::Lists`], or [`StakeList::at_position`]).
    pub(crate) position: u64,
    /// AMBA the credit pool sent this list ([`Event::FromPool`]), ever.
    pool_in: u64,
    /// AMBA this list paid back to the pool ([`Event::ToPool`]), ever.
    pool_out: u64,
    pool_payouts: Vec<PoolPayout>,
    /// AMBA each account sent the oracle list ([`Event::DepositOracle`]),
    /// ever, and AMBA each account was credited back from it
    /// ([`Event::CollectOracle`]), ever. Per account the second may exceed the
    /// first (a challenger's winnings, a delegator's rewards); in all it never
    /// does.
    oracle_sent: BTreeMap<Id, u64>,
    oracle_returned: BTreeMap<Id, u64>,
}

impl StakeList {
    /// Defined bytes of this list's state (Borsh, field by field), for the list
    /// services' fingerprint (`order.rs`), which hashed this list's Debug text
    /// before (so any new field changed every fingerprint). The test hook
    /// `broken` is not state and is left out.
    pub fn fingerprint_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let pointings: Vec<((Id, Source), [u64; 4])> = self
            .pointings
            .iter()
            .map(|(k, p)| (*k, [p.pointed, p.returned, p.slashed, p.taken]))
            .collect();
        (
            &self.amba,
            &self.free,
            pointings,
            self.held,
            self.award_pool,
            &self.collected,
            &self.validators,
            &self.lock,
            self.position,
        )
            .serialize(&mut out)
            .expect("serialize into a Vec");
        // The credit pool's AMBA, only once some came: a list without it keeps
        // its fingerprint.
        if self.pool_in > 0 {
            out.extend_from_slice(b"pool");
            (self.pool_in, self.pool_out, &self.pool_payouts)
                .serialize(&mut out)
                .expect("serialize into a Vec");
        }
        // AMBA sent to the oracle, only once some was: a list without it keeps
        // its fingerprint.
        if !self.oracle_sent.is_empty() {
            out.extend_from_slice(b"oracle-amba");
            (&self.oracle_sent, &self.oracle_returned)
                .serialize(&mut out)
                .expect("serialize into a Vec");
        }
        out
    }

    /// The list at genesis: each account's AMBA, none of it staked. The
    /// chain has no funded ledger, so these are counters.
    pub fn genesis(balances: impl IntoIterator<Item = (Id, u64)>) -> Res<Self> {
        let mut list = Self::default();
        for (account, amount) in balances {
            let have = list.amba.entry(account).or_default();
            *have = add(*have, amount)?;
        }
        list.total()?;
        Ok(list)
    }

    /// The list at genesis with validators under `params`.
    pub fn genesis_with_validators(
        balances: impl IntoIterator<Item = (Id, u64)>,
        params: ValidatorParams,
    ) -> Res<Self> {
        let mut list = Self::genesis(balances)?;
        list.validators = Some(Validators::new(params)?);
        Ok(list)
    }

    /// Marks `lock.accounts` locked under `lock.mode`: at genesis, before
    /// any event.
    pub fn with_lock(mut self, lock: Option<Lock>) -> Self {
        self.lock = lock;
        self
    }

    pub fn lock(&self) -> Option<&Lock> {
        self.lock.as_ref()
    }

    /// Whether `account` is locked, and under which meaning.
    pub fn locked(&self, account: &Id) -> Option<LockMode> {
        self.lock
            .as_ref()
            .filter(|l| l.accounts.contains(account))
            .map(|l| l.mode)
    }

    /// Breaks a rule on purpose (tests only).
    #[doc(hidden)]
    pub fn set_broken(&mut self, b: Broken) {
        self.broken = b;
        if let Some(v) = self.validators.as_mut() {
            v.flat_weight = b == Broken::FlatWeight;
        }
    }

    /// The events that follow run at staking-list position `position`.
    pub fn at_position(&mut self, position: u64) {
        self.position = position;
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    /// Every account's staked AMBA now: free stake, pointed now at sources,
    /// bonded and unbonding.
    pub fn snapshot(&self) -> Res<Snapshot> {
        let mut stake: BTreeMap<Id, u64> = BTreeMap::new();
        let mut put = |who: &Id, a: u64| -> Res<()> {
            if a > 0 {
                let e = stake.entry(*who).or_default();
                *e = add(*e, a)?;
            }
            Ok(())
        };
        let counted = |who: &Id| {
            self.locked(who) != Some(LockMode::NoStake) || self.broken == Broken::LockedCounted
        };
        let mut put = |who: &Id, a: u64| -> Res<()> {
            if counted(who) {
                put(who, a)?;
            }
            Ok(())
        };
        for (who, a) in &self.free {
            put(who, *a)?;
        }
        for ((who, _), p) in &self.pointings {
            put(who, p.now())?;
        }
        if let Some(v) = &self.validators {
            for ((_, who), a) in &v.bonds {
                put(who, *a)?;
            }
            for u in &v.unbonding {
                put(&u.account, u.amount)?;
            }
        }
        Snapshot::new(stake)
    }

    pub(crate) fn take_free(&mut self, account: &Id, amount: u64) -> Res<()> {
        nonzero(amount)?;
        take(&mut self.free, account, amount, "not that much free stake")
    }

    pub(crate) fn give_free(&mut self, account: &Id, amount: u64) -> Res<()> {
        give(&mut self.free, account, amount)
    }

    pub(crate) fn hold(&mut self, amount: u64) -> Res<()> {
        self.held = add(self.held, amount)?;
        Ok(())
    }

    /// Runs `event` sent by `signer`, reading the oracle list at the position
    /// the event names. All of it applies, or nothing changes.
    pub fn apply(&mut self, signer: &Id, event: &Event, oracle: &dyn OracleView) -> Res<()> {
        let mut next = self.clone();
        next.run(signer, event, oracle)?;
        *self = next;
        Ok(())
    }

    fn run(&mut self, signer: &Id, event: &Event, oracle: &dyn OracleView) -> Res<()> {
        match *event {
            Event::Stake { amount } => {
                nonzero(amount)?;
                if self.locked(signer) == Some(LockMode::NoStake)
                    && self.broken != Broken::LockedCounted
                {
                    return Err(Error("locked AMBA cannot be staked (L2)"));
                }
                take(&mut self.amba, signer, amount, "not that much AMBA")?;
                give(&mut self.free, signer, amount)
            }
            Event::Unstake { amount } => {
                nonzero(amount)?;
                if self.locked(signer).is_some() && self.broken != Broken::LockedUnstake {
                    return Err(Error("locked stake cannot be withdrawn"));
                }
                take(&mut self.free, signer, amount, "not that much free stake")?;
                give(&mut self.amba, signer, amount)
            }
            Event::Point { target, amount } => {
                nonzero(amount)?;
                let Target::Source(source) = target else {
                    return Err(Error("that target is not available"));
                };
                take(&mut self.free, signer, amount, "not that much free stake")?;
                let p = self.pointings.entry((*signer, source)).or_default();
                p.pointed = add(p.pointed, amount)?;
                Ok(())
            }
            Event::Settle { account, source } => self.settle(&account, &source, oracle),
            Event::Collect { account } => self.collect(&account, oracle),
            Event::Register { ref root, ref site } => self.register(signer, root, site),
            Event::Bond { validator, amount } => self.bond(signer, &validator, amount),
            Event::Unbond { validator, amount } => {
                nonzero(amount)?;
                self.unbond(signer, &validator, amount)
            }
            Event::Withdraw => self.withdraw(signer),
            Event::Approve { validator, approve } => self.vote_approve(signer, &validator, approve),
            Event::Leave { validator } => self.leave(signer, &validator),
            Event::Configure => self.configure(),
            Event::SlashValidator {
                validator,
                ref evidence,
            } => self.slash_validator(&validator, evidence),
            Event::FromPool { amount } => {
                nonzero(amount)?;
                if crate::user::user_account(signer).is_none() {
                    return Err(Error("the credit pool sends AMBA to a chain account only"));
                }
                self.pool_in = add(self.pool_in, amount)?;
                give(&mut self.amba, signer, amount)
            }
            Event::ToPool { amount } => {
                nonzero(amount)?;
                let Some(account) = crate::user::user_account(signer) else {
                    return Err(Error("only a chain account's AMBA goes to the credit pool"));
                };
                if self.locked(signer).is_some() {
                    return Err(Error("locked AMBA cannot be withdrawn"));
                }
                let out = add(self.pool_out, amount)?;
                if out > self.pool_in {
                    return Err(Error("more than the credit pool sent this list"));
                }
                take(
                    &mut self.amba,
                    signer,
                    amount,
                    "not that much AMBA (unstake first)",
                )?;
                self.pool_out = out;
                self.pool_payouts.push(PoolPayout {
                    account,
                    amount,
                    n: out,
                });
                Ok(())
            }
            Event::DepositOracle { amount } => {
                nonzero(amount)?;
                if self.locked(signer).is_some() {
                    return Err(Error("locked AMBA cannot go to the oracle"));
                }
                take(
                    &mut self.amba,
                    signer,
                    amount,
                    "not that much AMBA (unstake first)",
                )?;
                give(&mut self.oracle_sent, signer, amount)
            }
            Event::CollectOracle { account } => self.collect_oracle(&account, oracle),
        }
    }

    fn collect_oracle(&mut self, account: &Id, oracle: &dyn OracleView) -> Res<()> {
        let credited = self.oracle_returned(account);
        // A total read at an older position is smaller, and changes nothing.
        let due = oracle.amba_returned(account).saturating_sub(credited);
        nonzero(due).map_err(|_| Error("nothing to collect from the oracle"))?;
        // Never credit AMBA the oracle was not sent: in all, what comes back
        // is at most what went in.
        let (sent, returned) = self.oracle_moved()?;
        if add(returned, due)? > sent {
            return Err(Error("the oracle returns more AMBA than it was sent"));
        }
        give(&mut self.oracle_returned, account, due)?;
        give(&mut self.amba, account, due)
    }

    fn settle(&mut self, account: &Id, source: &Source, oracle: &dyn OracleView) -> Res<()> {
        let Some(p) = self.pointings.get_mut(&(*account, *source)) else {
            return Err(Error("nothing is pointed there"));
        };
        let b = oracle.backing(account, source);
        let accounted = add(add(b.released, b.slashed)?, b.taken)?;
        if b.admitted > p.pointed || accounted > b.admitted {
            return Err(Error("the oracle list accounts for more than was pointed"));
        }
        // A total read at an older position than one already applied is
        // smaller, and changes nothing.
        let returned = b.released.saturating_sub(p.returned);
        let slashed = b.slashed.saturating_sub(p.slashed);
        let taken = b.taken.saturating_sub(p.taken);
        if returned == 0 && slashed == 0 && taken == 0 {
            return Err(Error("nothing to settle"));
        }
        p.returned += returned;
        p.slashed += slashed;
        p.taken += taken;
        if add(add(p.returned, p.slashed)?, p.taken)? > p.pointed {
            return Err(Error("the oracle list accounts for more than was pointed"));
        }
        self.held = add(self.held, slashed)?;
        self.award_pool = add(self.award_pool, taken)?;
        give(&mut self.free, account, returned)
    }

    fn collect(&mut self, account: &Id, oracle: &dyn OracleView) -> Res<()> {
        let collected = self.collected(account);
        let due = oracle.awarded(account).saturating_sub(collected);
        nonzero(due).map_err(|_| Error("nothing to collect"))?;
        // Never pay out AMBA that has not first been taken: the proposer's
        // pointing is settled before its winners collect.
        self.award_pool = self
            .award_pool
            .checked_sub(due)
            .ok_or(Error("the award pool is short of this award"))?;
        self.collected.insert(*account, add(collected, due)?);
        give(&mut self.free, account, due)
    }

    /// AMBA `account` holds that is not staked.
    pub fn amba(&self, account: &Id) -> u64 {
        self.amba.get(account).copied().unwrap_or(0)
    }

    /// `account`'s stake that is pointed at nothing.
    pub fn free(&self, account: &Id) -> u64 {
        self.free.get(account).copied().unwrap_or(0)
    }

    pub fn pointing(&self, account: &Id, source: &Source) -> Pointing {
        self.pointings
            .get(&(*account, *source))
            .copied()
            .unwrap_or_default()
    }

    /// Slashed AMBA. Held, never paid out.
    pub fn held(&self) -> u64 {
        self.held
    }

    /// AMBA taken for winning challengers and not yet collected.
    pub fn award_pool(&self) -> u64 {
        self.award_pool
    }

    /// AMBA `account` has collected as awards, ever.
    pub fn collected(&self, account: &Id) -> u64 {
        self.collected.get(account).copied().unwrap_or(0)
    }

    /// AMBA the credit pool sent this list and this list paid back, ever.
    pub fn pool_moved(&self) -> (u64, u64) {
        (self.pool_in, self.pool_out)
    }

    /// AMBA `account` sent the oracle list, ever.
    pub fn oracle_sent(&self, account: &Id) -> u64 {
        self.oracle_sent.get(account).copied().unwrap_or(0)
    }

    /// AMBA `account` was credited back from the oracle list, ever.
    pub fn oracle_returned(&self, account: &Id) -> u64 {
        self.oracle_returned.get(account).copied().unwrap_or(0)
    }

    /// AMBA every account sent the oracle list and was credited back, ever:
    /// the difference is in the oracle's hands.
    pub fn oracle_moved(&self) -> Res<(u64, u64)> {
        let mut sent = 0u64;
        for a in self.oracle_sent.values() {
            sent = add(sent, *a)?;
        }
        let mut returned = 0u64;
        for a in self.oracle_returned.values() {
            returned = add(returned, *a)?;
        }
        Ok((sent, returned))
    }

    /// The payouts to the credit pool, in order.
    pub fn pool_payouts(&self) -> &[PoolPayout] {
        &self.pool_payouts
    }

    /// `account`'s pointings now: (source, what is pointed there now), those
    /// above 0.
    pub fn pointings_of(&self, account: &Id) -> Vec<(Source, u64)> {
        self.pointings
            .range((*account, Source::default())..)
            .take_while(|((who, _), _)| who == account)
            .map(|((_, s), p)| (*s, p.now()))
            .filter(|(_, now)| *now > 0)
            .collect()
    }

    /// All the AMBA in the list, the oracle's AMBA ledger counted as one
    /// amount ([`StakeList::oracle_moved`]'s sent less credited back). Only the
    /// credit pool's moves change it: it is the genesis's plus
    /// [`StakeList::pool_moved`]'s in less out.
    pub fn total(&self) -> Res<u64> {
        let (sent, returned) = self.oracle_moved()?;
        let mut total = add(add(self.held, self.award_pool)?, sub(sent, returned)?)?;
        for amount in self.amba.values().chain(self.free.values()) {
            total = add(total, *amount)?;
        }
        for p in self.pointings.values() {
            total = add(total, p.now())?;
        }
        if let Some(v) = &self.validators {
            total = add(total, v.held_by_validators()?)?;
        }
        Ok(total)
    }
}

impl StakeView for StakeList {
    fn pointed(&self, owner: &Id, source: &Source) -> u64 {
        self.pointing(owner, source).pointed
    }

    fn snapshot(&self) -> Snapshot {
        StakeList::snapshot(self).unwrap_or_default()
    }

    fn oracle_sent(&self, owner: &Id) -> u64 {
        StakeList::oracle_sent(self, owner)
    }
}

fn nonzero(amount: u64) -> Res<()> {
    if amount == 0 {
        return Err(Error("nothing to move"));
    }
    Ok(())
}

fn take(from: &mut BTreeMap<Id, u64>, account: &Id, amount: u64, why: &'static str) -> Res<()> {
    let have = from.get(account).copied().unwrap_or(0);
    if amount > have {
        return Err(Error(why));
    }
    from.insert(*account, sub(have, amount)?);
    Ok(())
}

fn give(to: &mut BTreeMap<Id, u64>, account: &Id, amount: u64) -> Res<()> {
    let have = to.entry(*account).or_default();
    *have = add(*have, amount)?;
    Ok(())
}
