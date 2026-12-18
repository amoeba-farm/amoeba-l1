//! The oracle list (specification §4): Heads, oracle v2 (heads on pikes,
//! `tensor/release/docs/oracle.md` section 9), as the records and rules of a list of the L1.
//!
//! This is the port written for the earlier chain (`chain/oracle`, removed
//! on 6 November 2026), re-hosted. The rules are Heads as they run, unchanged
//! (owner decision 7). What changed, and only that:
//!
//! - No Solana types: accounts are [`crate::Id`], records sit at the model's
//!   own [`Key`]s, and a [`Period`] is a plain record.
//! - The host is the list's own state ([`OracleList`]).
//! - The oracle keeps no stake (owner decision 5). Stake is pointed at a
//!   source in the staking list; a delegation admits at most what is pointed
//!   there less what was admitted already, and what the rules do with it is
//!   recorded per owner and source as a [`crate::Backing`] (released,
//!   slashed, taken) and per winning challenger as `awarded`. The staking
//!   list carries it out. [`Call::Bounce`] gives back stake pointed at a
//!   source that takes none.
//! - What the old port burned is held and never paid out: AMBA as `slashed`
//!   (owner decision 6), cash in [`OracleList::cash_held`], an AMBA board's
//!   forfeited bonds in [`OracleList::amba_held`].
//! - A board's money is USDC (oracle cash) or AMBA ([`records::Currency`]).
//!   An AMBA board's bonds, funding, rewards and prizes are AMBA the staking
//!   list sent here ([`crate::stake::Event::DepositOracle`], a total only
//!   growing, admitted on the sender's next call) and AMBA paid back there
//!   ([`Call::WithdrawAmba`], a total only growing, credited by
//!   [`crate::stake::Event::CollectOracle`]): the staking list counts what is
//!   here as one amount, sent less credited back. It is not stake: it backs
//!   no source and votes in no case.
//! - Genesis names the council (owner decision 4); `SetCouncil` takes three
//!   of its current seats. The chain's admin is a genesis-named operator.
//! - Time is the node's ([`Ctx::now`]); the block height is the list's
//!   position ([`Ctx::height`]). [`Call::Poke`] does nothing, so a node can
//!   carry time alone and let [`OracleList::tick`] run.
//!
//! The arithmetic is `ameba-oracle-heads`; [`rules`] holds the transitions.
//! [`OracleList::apply`] runs one [`Call`]; [`OracleList::tick`] runs what
//! fell due ([`agenda`]).
use std::collections::BTreeMap;

use borsh::{BorshDeserialize, BorshSerialize};

use crate::{Backing, Id, OracleView, Source, StakeView};

pub mod agenda;
pub mod calls;
mod claims;
mod contracts;
mod delegation;
pub mod keys;
pub mod period;
pub mod records;
mod rewards;
pub mod rules;
pub mod samples;
mod setup;
mod sources;
pub mod stakers;

pub(crate) use crate::{add, sub};
pub use crate::{Error, Res};

pub use calls::Call;
pub use contracts::{live_value, period_address, settlement_digest};
pub use keys::Key;
pub use period::{Period, PeriodKind, PeriodStatus};

/// Who sends a call, and when.
#[derive(Clone, Debug)]
pub struct Ctx {
    /// The node's time (whole UTC seconds since 1970, specification §2).
    pub now: u64,
    /// The oracle list's position: what the old port counted in blocks.
    pub height: u64,
    /// The sender.
    pub signer: Id,
    /// The sender, then every co-signer.
    pub signers: Vec<Id>,
}

/// One payout of oracle cash back to a chain account: its `OP_ORACLE_OUT` row's payee, amount and n (the payouts'
/// running total after it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Payout {
    pub account: u32,
    pub amount: u64,
    pub n: u64,
}

/// The oracle list's state: its records, the periods, its cash, and what it
/// did with the stake pointed at its sources.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct OracleList {
    records: BTreeMap<Key, Vec<u8>>,
    periods: BTreeMap<Key, Period>,
    /// The genesis-named operator: the calls the old port kept for the
    /// chain's admin are its.
    operator: Id,
    /// Each account's cash not in the oracle's hands.
    cash: BTreeMap<Id, u64>,
    /// Cash the oracle holds: bonds, funding, rewards and prizes owed.
    cash_custody: u64,
    /// Cash the old port burned: held, never paid out.
    cash_held: u64,
    backings: BTreeMap<(Id, Source), Backing>,
    awarded: BTreeMap<Id, u64>,
    /// Oracle cash (tensor/release/docs/oracle.md section 8): every unit the chain's accounts ever moved in
    /// ([`Call::CashIn`], each backed by its `OP_ORACLE_IN` on the chain; [`Call::HouseRevenue`], by its
    /// `OP_HOUSE_REVENUE` import) and every unit ever paid back
    /// ([`Call::CashOut`]), and the payouts in order, each one `OP_ORACLE_OUT` row.
    cash_in: u64,
    cash_out: u64,
    payouts: Vec<Payout>,
    /// AMBA boards' money ([`records::Currency::Amba`]), apart from cash:
    /// each account's AMBA not in the oracle's hands, AMBA the oracle holds
    /// (bonds, funding, rewards and prizes owed), AMBA forfeited (held, never
    /// paid out), and per account what it admitted from the staking list and
    /// paid back there, ever.
    amba: BTreeMap<Id, u64>,
    amba_custody: u64,
    amba_held: u64,
    amba_admitted: BTreeMap<Id, u64>,
    amba_returned: BTreeMap<Id, u64>,
    /// With no council seats and no operator: the
    /// stakers decide, the calendar runs itself. `None`: the legacy list
    /// with seats and an operator.
    pub(crate) stakers: Option<stakers::Stakers>,
}

/// The derived form, field by field, with the AMBA ledger only once some AMBA was admitted: the list services'
/// fingerprint hashes this text (`order.rs`), so a log that never moves AMBA keeps the fingerprint it had before the
/// ledger existed.
impl std::fmt::Debug for OracleList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("OracleList");
        d.field("records", &self.records)
            .field("periods", &self.periods)
            .field("operator", &self.operator)
            .field("cash", &self.cash)
            .field("cash_custody", &self.cash_custody)
            .field("cash_held", &self.cash_held)
            .field("backings", &self.backings)
            .field("awarded", &self.awarded)
            .field("cash_in", &self.cash_in)
            .field("cash_out", &self.cash_out)
            .field("payouts", &self.payouts);
        if !self.amba_admitted.is_empty() {
            d.field("amba", &self.amba)
                .field("amba_custody", &self.amba_custody)
                .field("amba_held", &self.amba_held)
                .field("amba_admitted", &self.amba_admitted)
                .field("amba_returned", &self.amba_returned);
        }
        d.field("stakers", &self.stakers).finish()
    }
}

impl OracleList {
    /// The list at genesis: its operator, the council's five seats (epoch
    /// 1), and each account's cash. No board, no head, no stake.
    pub fn genesis(
        operator: Id,
        council: &[Id],
        cash: impl IntoIterator<Item = (Id, u64)>,
    ) -> Res<Self> {
        let mut list = Self {
            operator,
            ..Self::default()
        };
        for (account, amount) in cash {
            let have = list.cash.entry(account).or_default();
            *have = add(*have, amount)?;
        }
        list.total_cash()?;
        let mut o = Oracle {
            list: &mut list,
            now: 0,
            height: 0,
        };
        setup::set_council(&mut o, council)?;
        Ok(list)
    }

    /// The list at genesis with no operator and no council seats
    /// (`tensor/release/docs/oracle.md`, section 2):
    /// the stakers decide, under `params`. `setup` (the boards, their items
    /// and components) is the genesis itself, run at `time` with the
    /// authority the operator had.
    pub fn genesis_stakers(
        cash: impl IntoIterator<Item = (Id, u64)>,
        params: stakers::StakersParams,
        setup: &[Call],
        time: u64,
    ) -> Res<Self> {
        let mut list = Self {
            stakers: Some(stakers::Stakers::new(params)?),
            ..Self::default()
        };
        for (account, amount) in cash {
            let have = list.cash.entry(account).or_default();
            *have = add(*have, amount)?;
        }
        list.total_cash()?;
        let mut o = Oracle {
            list: &mut list,
            now: time,
            height: 0,
        };
        for call in setup {
            stakers::authorised(&mut o, call)?;
        }
        Ok(list)
    }

    /// The stakers' cases and parameters (`None` on a legacy list).
    pub fn stakers(&self) -> Option<&stakers::Stakers> {
        self.stakers.as_ref()
    }

    /// The stakers' fallback value for a period, with the oracle position it
    /// was decided at.
    pub fn fallback_value(&self, product: &[u8; 32], expiry: u64) -> Option<(u64, u64)> {
        self.stakers
            .as_ref()?
            .fallback
            .get(&(*product, expiry))
            .copied()
    }

    /// Runs `call` sent by `ctx.signer` (co-signed by the rest of
    /// `ctx.signers`), reading the staking list at the position the node
    /// names (`stake`). All of it applies, or nothing changes.
    pub fn apply(&mut self, ctx: &Ctx, call: &Call, stake: &dyn StakeView) -> Res<()> {
        let mut next = self.clone();
        let mut o = Oracle {
            list: &mut next,
            now: ctx.now,
            height: ctx.height,
        };
        calls::run(&mut o, ctx, call, stake)?;
        *self = next;
        Ok(())
    }

    /// Does what fell due by `now` ([`agenda`]): claims and source cases
    /// whose windows closed, commits never revealed, heads past their time to
    /// fill, contracts past expiry and their challenge window. What isn't
    /// ready yet waits for its next turn. Each step applies on its own.
    /// Returns how many steps it took.
    pub fn tick(&mut self, now: u64, position: u64) -> Res<usize> {
        let mut next = self.clone();
        let mut o = Oracle {
            list: &mut next,
            now,
            height: position,
        };
        // A stakers' list: cases decided at their close, then the calendar,
        // then Heads' agenda (`stakers`).
        let decided = stakers::decide_due(&mut o)?;
        let calendar = stakers::calendar(&mut o)?;
        let done = decided + calendar + agenda::run(&mut o)?;
        *self = next;
        Ok(done)
    }

    // ------------------------------------------------------------- reads

    /// A record's bytes.
    pub fn record(&self, key: &Key) -> Option<&[u8]> {
        self.records.get(key).map(Vec::as_slice)
    }

    /// A record, decoded.
    pub fn get<T: BorshDeserialize>(&self, key: &Key) -> Res<Option<T>> {
        match self.record(key) {
            None => Ok(None),
            Some(mut bytes) => T::deserialize(&mut bytes)
                .map(Some)
                .map_err(|_| Error("unreadable record")),
        }
    }

    pub fn config(&self) -> records::Config {
        self.get(&keys::config()).ok().flatten().unwrap_or_default()
    }

    pub fn board(&self, product: &[u8; 32]) -> Option<records::Board> {
        self.get(&keys::board(product)).ok().flatten()
    }

    pub fn head(&self, product: &[u8; 32], head: u32) -> Option<records::Head> {
        self.get(&keys::head(product, head)).ok().flatten()
    }

    pub fn delegation(
        &self,
        product: &[u8; 32],
        head: u32,
        owner: &Id,
    ) -> Option<records::Delegation> {
        self.get(&keys::delegation(product, head, owner))
            .ok()
            .flatten()
    }

    pub fn claim(&self, product: &[u8; 32], head: u32, seq: u32) -> Option<records::Claim> {
        self.get(&keys::claim(product, head, seq)).ok().flatten()
    }

    /// The contract on the period of `product` expiring at `expiry`.
    pub fn contract(&self, product: &[u8; 32], expiry: u64) -> Option<records::Contract> {
        self.get(&keys::contract(&period_address(product, expiry)))
            .ok()
            .flatten()
    }

    pub fn epoch(&self, product: &[u8; 32], month: u32) -> Option<records::Epoch> {
        self.get(&keys::epoch(product, month)).ok().flatten()
    }

    /// The period of `product` expiring at `expiry`.
    pub fn period(&self, product: &[u8; 32], expiry: u64) -> Option<Period> {
        self.period_at(&period_address(product, expiry))
    }

    /// The newest period opened on this board, including one still forming.
    pub(crate) fn latest_period(&self, product: &[u8; 32]) -> Option<&Period> {
        self.periods
            .values()
            .filter(|p| p.product_id == *product)
            .max_by_key(|p| p.expiry_ts)
    }

    pub fn operator(&self) -> Id {
        self.operator
    }

    /// `account`'s cash not in the oracle's hands.
    pub fn cash(&self, account: &Id) -> u64 {
        self.cash.get(account).copied().unwrap_or(0)
    }

    /// Cash the oracle holds for bonds, funding, rewards and prizes.
    pub fn cash_custody(&self) -> u64 {
        self.cash_custody
    }

    /// Cash the old port would have burned. Nothing pays it out.
    pub fn cash_held(&self) -> u64 {
        self.cash_held
    }

    /// Every unit the chain's accounts ever moved into the oracle, and every unit it ever paid back.
    pub fn cash_moved(&self) -> (u64, u64) {
        (self.cash_in, self.cash_out)
    }

    /// The payouts in order: each one the chain's `OP_ORACLE_OUT` (tensor/release/docs/oracle.md section 8).
    pub fn payouts(&self) -> &[Payout] {
        &self.payouts
    }

    /// `amount` the chain moved from `account`'s collateral into the oracle: its oracle cash.
    pub(crate) fn take_in(&mut self, account: &Id, amount: u64) -> Res<()> {
        if amount == 0 {
            return Err(Error("nothing to move in"));
        }
        self.cash_in = add(self.cash_in, amount)?;
        let have = self.cash.entry(*account).or_default();
        *have = add(*have, amount)?;
        Ok(())
    }

    /// `amount` of `account`'s oracle cash back to its collateral on the chain: the next payout. Only a chain account
    /// (`crate::user`) has collateral to pay into.
    pub(crate) fn pay_out(&mut self, account: &Id, amount: u64) -> Res<()> {
        let Some(payee) = crate::user::user_account(account) else {
            return Err(Error("only a chain account's cash goes back to the chain"));
        };
        if amount == 0 {
            return Err(Error("nothing to pay out"));
        }
        let have = self.cash(account);
        if have < amount {
            return Err(Error("not that much cash"));
        }
        self.cash.insert(*account, have - amount);
        self.cash_out = add(self.cash_out, amount)?;
        self.payouts.push(Payout {
            account: payee,
            amount,
            n: self.cash_out,
        });
        Ok(())
    }

    /// All the cash in the list. Only [`Call::CashIn`], [`Call::HouseRevenue`] and [`Call::CashOut`] change it, by
    /// exactly their amounts:
    /// `total_cash - cash_in + cash_out` is the genesis cash.
    pub fn total_cash(&self) -> Res<u64> {
        let mut total = add(self.cash_custody, self.cash_held)?;
        for amount in self.cash.values() {
            total = add(total, *amount)?;
        }
        Ok(total)
    }

    /// A board's currency (USDC unless set).
    pub fn currency(&self, product: &[u8; 32]) -> records::Currency {
        self.get(&keys::board_currency(product))
            .ok()
            .flatten()
            .unwrap_or_default()
    }

    /// `account`'s AMBA not in the oracle's hands (admitted so far).
    pub fn amba(&self, account: &Id) -> u64 {
        self.amba.get(account).copied().unwrap_or(0)
    }

    /// `account`'s AMBA not in the oracle's hands, counting what the staking
    /// list at `stake` sent and this list has not admitted yet: what its next
    /// call can bond or fund with.
    pub fn amba_available(&self, account: &Id, stake: &dyn StakeView) -> u64 {
        let pending = stake
            .oracle_sent(account)
            .saturating_sub(self.amba_admitted(account));
        self.amba(account).saturating_add(pending)
    }

    /// AMBA the oracle holds for AMBA boards' bonds, funding, rewards and prizes.
    pub fn amba_custody(&self) -> u64 {
        self.amba_custody
    }

    /// AMBA boards' forfeited bonds. Nothing pays it out.
    pub fn amba_held(&self) -> u64 {
        self.amba_held
    }

    /// AMBA `account` sent from the staking list that this list admitted, ever.
    pub fn amba_admitted(&self, account: &Id) -> u64 {
        self.amba_admitted.get(account).copied().unwrap_or(0)
    }

    /// Checks the AMBA ledger: what is here is what came in less what went
    /// back, `sum(amba) + amba_custody + amba_held == sum(admitted) -
    /// sum(returned)`. Returns that amount.
    pub fn total_amba(&self) -> Res<u64> {
        let mut total = add(self.amba_custody, self.amba_held)?;
        for a in self.amba.values() {
            total = add(total, *a)?;
        }
        let (mut admitted, mut returned) = (0u64, 0u64);
        for a in self.amba_admitted.values() {
            admitted = add(admitted, *a)?;
        }
        for a in self.amba_returned.values() {
            returned = add(returned, *a)?;
        }
        if add(total, returned)? != admitted {
            return Err(Error("the AMBA ledger differs from what came and went"));
        }
        Ok(total)
    }

    /// What the staking list at `stake` sent `owner`'s way since this list
    /// last looked becomes `owner`'s AMBA here. An older staking position
    /// shows less and changes nothing.
    pub(crate) fn admit_amba(&mut self, stake: &dyn StakeView, owner: &Id) -> Res<()> {
        let sent = stake.oracle_sent(owner);
        let admitted = self.amba_admitted(owner);
        if sent > admitted {
            let have = self.amba.entry(*owner).or_default();
            *have = add(*have, sent - admitted)?;
            self.amba_admitted.insert(*owner, sent);
        }
        Ok(())
    }

    /// `amount` of `account`'s AMBA back to the staking list: its total paid
    /// back grows, which [`crate::stake::Event::CollectOracle`] credits.
    pub(crate) fn return_amba(&mut self, account: &Id, amount: u64) -> Res<()> {
        if amount == 0 {
            return Err(Error("nothing to withdraw"));
        }
        let have = self.amba(account);
        if have < amount {
            return Err(Error("not that much AMBA"));
        }
        self.amba.insert(*account, have - amount);
        let out = self.amba_returned.entry(*account).or_default();
        *out = add(*out, amount)?;
        Ok(())
    }

    /// Every owner and source the list has backing for.
    pub fn backings(&self) -> impl Iterator<Item = (&(Id, Source), &Backing)> {
        self.backings.iter()
    }

    /// Checks every backing against the delegation it stands for:
    /// `admitted == weight + held + released + slashed + taken` (weight and
    /// held zero where no delegation exists any more, or where the source's
    /// specification is not its head's), and that awards are what was taken.
    pub fn check_backing(&self) -> Res<()> {
        let mut taken = 0u64;
        for ((owner, source), b) in &self.backings {
            let (weight, held) = match self.head(&source.product, source.head) {
                Some(h) if h.spec == source.spec => self
                    .delegation(&source.product, source.head, owner)
                    .map_or((0, 0), |d| (d.weight(), d.held)),
                _ => (0, 0),
            };
            let accounted = add(
                add(add(weight, held)?, add(b.released, b.slashed)?)?,
                b.taken,
            )?;
            if accounted != b.admitted {
                return Err(Error("a backing does not match its delegation"));
            }
            taken = add(taken, b.taken)?;
        }
        let mut awarded = 0u64;
        for amount in self.awarded.values() {
            awarded = add(awarded, *amount)?;
        }
        if awarded != taken {
            return Err(Error("awards differ from what was taken"));
        }
        Ok(())
    }

    /// Model test support: writes a record as it stands, past every rule, to
    /// stage a state no call reaches cheaply (a full live list). Nothing in
    /// the rules calls it.
    #[doc(hidden)]
    pub fn stage_record(&mut self, key: Key, bytes: Vec<u8>) {
        self.records.insert(key, bytes);
    }

    // ------------------------------------- what the old port's host did

    pub(crate) fn put_record(&mut self, key: Key, bytes: Vec<u8>) -> Res<()> {
        self.records.insert(key, bytes);
        Ok(())
    }

    pub(crate) fn remove_record(&mut self, key: &Key) {
        self.records.remove(key);
    }

    pub(crate) fn period_at(&self, key: &Key) -> Option<Period> {
        self.periods.get(key).cloned()
    }

    pub(crate) fn put_period(&mut self, key: Key, period: &Period) -> Res<()> {
        self.periods.insert(key, period.clone());
        Ok(())
    }

    /// `amount` of `owner`'s cash into the oracle's hands.
    pub(crate) fn take_cash(&mut self, owner: &Id, amount: u64) -> Res<()> {
        let have = self.cash(owner);
        if amount > have {
            return Err(Error("not that much cash"));
        }
        self.cash.insert(*owner, have - amount);
        self.cash_custody = add(self.cash_custody, amount)?;
        Ok(())
    }

    /// `amount` from the oracle's hands to `owner`.
    pub(crate) fn give_cash(&mut self, owner: &Id, amount: u64) -> Res<()> {
        self.cash_custody = sub(self.cash_custody, amount)?;
        let have = self.cash.entry(*owner).or_default();
        *have = add(*have, amount)?;
        Ok(())
    }

    /// `amount` from the oracle's hands into the held pot, where the old port
    /// burned it.
    ///
    /// OPEN: slashed stake is "held, never paid out"
    /// (decision 6); holding forfeited cash bonds the same way is the
    /// specification's own choice (§4, flagged there for the owner).
    pub(crate) fn hold_cash(&mut self, amount: u64) -> Res<()> {
        self.cash_custody = sub(self.cash_custody, amount)?;
        self.cash_held = add(self.cash_held, amount)?;
        Ok(())
    }

    /// `amount` of `owner`'s money in `currency` into the oracle's hands.
    pub(crate) fn take_funds(
        &mut self,
        currency: records::Currency,
        owner: &Id,
        amount: u64,
    ) -> Res<()> {
        match currency {
            records::Currency::Usdc => self.take_cash(owner, amount),
            records::Currency::Amba => {
                let have = self.amba(owner);
                if amount > have {
                    return Err(Error("not that much AMBA in the oracle (deposit first)"));
                }
                self.amba.insert(*owner, have - amount);
                self.amba_custody = add(self.amba_custody, amount)?;
                Ok(())
            }
        }
    }

    /// `amount` in `currency` from the oracle's hands to `owner`.
    pub(crate) fn give_funds(
        &mut self,
        currency: records::Currency,
        owner: &Id,
        amount: u64,
    ) -> Res<()> {
        match currency {
            records::Currency::Usdc => self.give_cash(owner, amount),
            records::Currency::Amba => {
                self.amba_custody = sub(self.amba_custody, amount)?;
                let have = self.amba.entry(*owner).or_default();
                *have = add(*have, amount)?;
                Ok(())
            }
        }
    }

    /// `amount` in `currency` from the oracle's hands into its held pot.
    pub(crate) fn hold_funds(&mut self, currency: records::Currency, amount: u64) -> Res<()> {
        match currency {
            records::Currency::Usdc => self.hold_cash(amount),
            records::Currency::Amba => {
                self.amba_custody = sub(self.amba_custody, amount)?;
                self.amba_held = add(self.amba_held, amount)?;
                Ok(())
            }
        }
    }

    pub(crate) fn backing_mut(&mut self, owner: &Id, source: &Source) -> &mut Backing {
        self.backings.entry((*owner, *source)).or_default()
    }

    pub(crate) fn award(&mut self, account: &Id, amount: u64) -> Res<()> {
        let have = self.awarded.entry(*account).or_default();
        *have = add(*have, amount)?;
        Ok(())
    }
}

impl OracleView for OracleList {
    fn backing(&self, owner: &Id, source: &Source) -> Backing {
        self.backings
            .get(&(*owner, *source))
            .copied()
            .unwrap_or_default()
    }

    fn awarded(&self, account: &Id) -> u64 {
        self.awarded.get(account).copied().unwrap_or(0)
    }

    fn amba_returned(&self, owner: &Id) -> u64 {
        self.amba_returned.get(owner).copied().unwrap_or(0)
    }
}

/// The oracle over its list, for one call or one tick: typed reads and
/// writes.
pub(crate) struct Oracle<'a> {
    pub list: &'a mut OracleList,
    pub now: u64,
    pub height: u64,
}

impl Oracle<'_> {
    pub fn get<T: BorshDeserialize>(&self, key: &Key) -> Res<Option<T>> {
        self.list.get(key)
    }

    pub fn load<T: BorshDeserialize>(&self, key: &Key, what: &'static str) -> Res<T> {
        self.get(key)?.ok_or(Error(what))
    }

    pub fn put<T: BorshSerialize>(&mut self, key: Key, value: &T) -> Res<()> {
        let bytes = borsh::to_vec(value).map_err(|_| Error("unwritable record"))?;
        self.list.put_record(key, bytes)
    }

    pub fn config(&self) -> Res<records::Config> {
        Ok(self.get(&keys::config())?.unwrap_or_default())
    }

    pub fn board(&self, product: &[u8; 32]) -> Res<records::Board> {
        self.load(&keys::board(product), "no such board")
    }

    /// What `product`'s board takes and pays.
    pub fn currency(&self, product: &[u8; 32]) -> records::Currency {
        self.list.currency(product)
    }

    pub fn head(&self, product: &[u8; 32], head: u32) -> Res<records::Head> {
        self.load(&keys::head(product, head), "no such head")
    }

    pub fn claim(&self, product: &[u8; 32], head: u32, seq: u32) -> Res<records::Claim> {
        self.load(&keys::claim(product, head, seq), "no such claim")
    }

    /// A sealed object of `kind` with this commitment.
    pub fn sealed(&self, kind: u8, commitment: &[u8; 32]) -> Res<records::Object> {
        let o: records::Object = self.load(&keys::object(commitment), "no such object")?;
        if o.kind != kind {
            return Err(Error("object of another kind"));
        }
        Ok(o)
    }
}
