//! One stake vote (`tensor/release/docs/oracle.md`, section 2). The council
//! is the stakers.
//!
//! Who may vote, and with how much, is fixed when a case opens: the
//! staking list's state at the position the opening names, copied into the
//! case ([`Snapshot`]). Stake acquired later never counts. One vote an
//! account a case. A side wins when the stake voting reaches the quorum (a
//! share of the snapshot's total) and the side has more than the threshold
//! (a share of the stake voting). Both are the owner's parameters.
use std::collections::{BTreeMap, BTreeSet};

use borsh::{BorshDeserialize, BorshSerialize};

use crate::{add, Error, Id, Res};

/// Basis points.
pub const BPS: u64 = 10_000;

/// The owner's parameters of a stake vote. Test values only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct VoteParams {
    /// The stake voting must be at least this share of the snapshot's total.
    pub quorum_bps: u16,
    /// A side wins with more than this share of the stake voting.
    pub threshold_bps: u16,
}

impl VoteParams {
    /// Test values: half the staked AMBA votes, two thirds of it decides.
    pub const TEST: Self = Self {
        quorum_bps: 5_000,
        threshold_bps: 6_667,
    };

    pub fn valid(&self) -> bool {
        self.quorum_bps > 0
            && u64::from(self.quorum_bps) <= BPS
            && u64::from(self.threshold_bps) >= BPS / 2
            && u64::from(self.threshold_bps) < BPS
    }
}

/// Every account's staked AMBA at one staking-list position.
#[derive(Clone, Debug, Default, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Snapshot {
    pub stake: BTreeMap<Id, u64>,
    pub total: u64,
}

impl Snapshot {
    pub fn new(stake: BTreeMap<Id, u64>) -> Res<Self> {
        let mut total = 0u64;
        for v in stake.values() {
            total = add(total, *v)?;
        }
        Ok(Self { stake, total })
    }

    pub fn of(&self, account: &Id) -> u64 {
        self.stake.get(account).copied().unwrap_or(0)
    }
}

/// A case's votes.
#[derive(Clone, Debug, Default, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Tally {
    pub snapshot: Snapshot,
    pub yes: u64,
    pub no: u64,
    pub voters: BTreeSet<Id>,
    /// Value votes: (value, stake), in voting order.
    pub values: Vec<(u64, u64)>,
}

impl Tally {
    pub fn open(snapshot: Snapshot) -> Self {
        Self {
            snapshot,
            ..Self::default()
        }
    }

    /// The voter's stake at the snapshot; refuses a second vote and a voter
    /// with no stake there.
    fn admit(&mut self, voter: &Id) -> Res<u64> {
        let stake = self.snapshot.of(voter);
        if stake == 0 {
            return Err(Error("no stake at the case's snapshot"));
        }
        if !self.voters.insert(*voter) {
            return Err(Error("already voted"));
        }
        Ok(stake)
    }

    pub fn vote(&mut self, voter: &Id, yes: bool) -> Res<()> {
        let stake = self.admit(voter)?;
        if yes {
            self.yes = add(self.yes, stake)?;
        } else {
            self.no = add(self.no, stake)?;
        }
        Ok(())
    }

    pub fn vote_value(&mut self, voter: &Id, value: u64) -> Res<()> {
        let stake = self.admit(voter)?;
        self.values.push((value, stake));
        Ok(())
    }

    fn voting(&self) -> u128 {
        let values: u128 = self.values.iter().map(|(_, s)| u128::from(*s)).sum();
        u128::from(self.yes) + u128::from(self.no) + values
    }

    fn quorate(&self, p: &VoteParams) -> bool {
        let voting = self.voting();
        voting > 0
            && voting * u128::from(BPS)
                >= u128::from(self.snapshot.total) * u128::from(p.quorum_bps)
    }

    /// `Some(true)` or `Some(false)` once a side has won, `None` while
    /// neither has.
    pub fn decided(&self, p: &VoteParams) -> Option<bool> {
        if !self.quorate(p) {
            return None;
        }
        let voting = self.voting();
        let wins =
            |side: u64| u128::from(side) * u128::from(BPS) > voting * u128::from(p.threshold_bps);
        if wins(self.yes) {
            Some(true)
        } else if wins(self.no) {
            Some(false)
        } else {
            None
        }
    }

    /// A value case's decision: the stake-weighted median of the values
    /// voted (Heads' `weighted_median`), once the quorum is reached.
    pub fn median(&self, p: &VoteParams) -> Option<u64> {
        if !self.quorate(p) || self.values.iter().any(|(v, _)| *v > i64::MAX as u64) {
            return None;
        }
        let mut pairs: Vec<(i64, u64)> = self.values.iter().map(|(v, s)| (*v as i64, *s)).collect();
        ameba_oracle_heads::median::weighted_median(&mut pairs).map(|v| v as u64)
    }
}
