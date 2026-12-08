//! Validators in the staking list
//! (`tensor/release/docs/oracle.md`, section 2): register,
//! bond (own and delegated stake), approval by the stakers, configurations
//! and the committee each one gives, unbonding with its delay, leaving, and
//! a slash held for good.
//!
//! Paper §6.3: "A validator's weight is the stake delegated to it, its own
//! included"; "The weight vector changes only at configuration boundaries. A
//! configuration is a certified stake-stream position". The kernels have one
//! committee, fixed at genesis, so for now a configuration of this list is
//! what a genesis is built from (§2.4).
use std::collections::BTreeMap;

use borsh::{BorshDeserialize, BorshSerialize};
use sha2::{Digest, Sha256};

use crate::stake::StakeList;
use crate::vote::{Tally, VoteParams, BPS};
use crate::{add, sub, Error, Id, Res};

/// Bytes of a Falcon-512 public key as the kernels take it (`committee.cuh`:
/// first byte 9, then 896 bytes of the encoded key).
pub const ROOT_BYTES: usize = 897;

/// The owner's parameters (all test values; §2.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct ValidatorParams {
    /// A validator is in a configuration only with at least this weight.
    pub min_stake: u64,
    /// Staking-list positions from `Unbond` until `Withdraw` may release it.
    pub unbond_positions: u64,
    /// The share of a validator's bonds a proven fault removes.
    pub slash_bps: u16,
    /// Approval by the stakers.
    pub approval: VoteParams,
}

impl ValidatorParams {
    pub const TEST: Self = Self {
        min_stake: 1_000_000,
        unbond_positions: 4,
        slash_bps: 1_000,
        approval: VoteParams::TEST,
    };

    pub fn valid(&self) -> bool {
        self.min_stake > 0 && u64::from(self.slash_bps) <= BPS && self.approval.valid()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Approval {
    Pending,
    Approved,
    Rejected,
}

#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Validator {
    pub root: [u8; ROOT_BYTES],
    /// The registering account: its bond is the validator's own stake.
    pub account: Id,
    /// The validator's co-location attestation, by its hash.
    pub site: [u8; 32],
    /// The staking-list position of its `Register`, and its place in
    /// registration order (committee order).
    pub registered: u64,
    pub order: u64,
    pub approval: Approval,
    /// The approval case: open while `Pending`.
    pub tally: Tally,
    pub left: bool,
    pub slashed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Unbonding {
    pub validator: Id,
    pub account: Id,
    pub amount: u64,
    /// The first position at which `Withdraw` releases it.
    pub release: u64,
}

/// One committee member as a configuration fixes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Member {
    pub validator: Id,
    pub root: [u8; ROOT_BYTES],
    pub weight: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Configuration {
    /// The staking-list position of its `Configure`.
    pub position: u64,
    pub members: Vec<Member>,
    pub total: u64,
}

// BorshSerialize: defined bytes for the list services' fingerprint (order.rs), not Debug text.
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize)]
pub struct Validators {
    pub params: ValidatorParams,
    pub validators: BTreeMap<Id, Validator>,
    pub registered: u64,
    /// (validator, bonder) -> AMBA bonded now.
    pub bonds: BTreeMap<(Id, Id), u64>,
    pub unbonding: Vec<Unbonding>,
    pub configurations: Vec<Configuration>,
    /// Every root ever registered (a root is registered once, ever).
    pub roots: BTreeMap<[u8; 32], Id>,
    /// Evidence of each slash, as given (signatures are not checked).
    pub slashes: Vec<(Id, [u8; 32], u64)>,
    /// A broken rule for the tests (`stake::Broken::FlatWeight`).
    #[doc(hidden)]
    pub flat_weight: bool,
}

/// A validator's id: SHA-256 of a domain and its Falcon root.
pub fn validator_id(root: &[u8; ROOT_BYTES]) -> Id {
    let mut h = Sha256::new();
    h.update(b"amoeba/tensor/validator/v1\0\0\0\0\0\0");
    h.update(root);
    Id(h.finalize().into())
}

fn root_digest(root: &[u8; ROOT_BYTES]) -> [u8; 32] {
    Sha256::digest(root).into()
}

impl Validators {
    pub fn new(params: ValidatorParams) -> Res<Self> {
        if !params.valid() {
            return Err(Error("invalid validator parameters"));
        }
        Ok(Self {
            params,
            validators: BTreeMap::new(),
            registered: 0,
            bonds: BTreeMap::new(),
            unbonding: Vec::new(),
            configurations: Vec::new(),
            roots: BTreeMap::new(),
            slashes: Vec::new(),
            flat_weight: false,
        })
    }

    /// The validator's weight now: its bonds, own and delegated.
    pub fn weight(&self, validator: &Id) -> Res<u64> {
        let mut w = 0u64;
        for (_, amount) in self
            .bonds
            .range((*validator, Id([0; 32]))..=(*validator, Id([0xff; 32])))
        {
            w = add(w, *amount)?;
        }
        Ok(w)
    }

    /// Whether `v` would be in a configuration cut now.
    pub fn eligible(&self, v: &Validator, weight: u64) -> bool {
        v.approval == Approval::Approved && !v.left && !v.slashed && weight >= self.params.min_stake
    }

    /// AMBA in bonds and unbonding.
    pub fn held_by_validators(&self) -> Res<u64> {
        let mut t = 0u64;
        for a in self.bonds.values() {
            t = add(t, *a)?;
        }
        for u in &self.unbonding {
            t = add(t, u.amount)?;
        }
        Ok(t)
    }

    /// AMBA `account` has bonded or unbonding.
    pub fn staked_by(&self, account: &Id) -> Res<u64> {
        let mut t = 0u64;
        for ((_, who), a) in &self.bonds {
            if who == account {
                t = add(t, *a)?;
            }
        }
        for u in &self.unbonding {
            if u.account == *account {
                t = add(t, u.amount)?;
            }
        }
        Ok(t)
    }

    pub fn get(&self, validator: &Id) -> Res<&Validator> {
        self.validators
            .get(validator)
            .ok_or(Error("no such validator"))
    }

    /// The committee the next `Configure` would cut.
    pub fn derive(&self, position: u64) -> Res<Configuration> {
        let mut members: Vec<(u64, Member)> = Vec::new();
        for (id, v) in &self.validators {
            let weight = self.weight(id)?;
            if self.eligible(v, weight) {
                let weight = if self.flat_weight {
                    self.params.min_stake
                } else {
                    weight
                };
                members.push((
                    v.order,
                    Member {
                        validator: *id,
                        root: v.root,
                        weight,
                    },
                ));
            }
        }
        members.sort_by_key(|(order, _)| *order);
        let mut total = 0u64;
        for (_, m) in &members {
            total = add(total, m.weight)?;
        }
        Ok(Configuration {
            position,
            members: members.into_iter().map(|(_, m)| m).collect(),
            total,
        })
    }
}

/// The validator events of the staking list (§2.1). Run by
/// [`StakeList::apply`]; `position` is the list's position of the node.
impl StakeList {
    pub(crate) fn validators_mut(&mut self) -> Res<&mut Validators> {
        self.validators
            .as_mut()
            .ok_or(Error("this staking list has no validators"))
    }

    pub(crate) fn register(
        &mut self,
        signer: &Id,
        root: &[u8; ROOT_BYTES],
        site: &[u8; 32],
    ) -> Res<()> {
        if root[0] != 9 {
            return Err(Error("not a Falcon-512 public key"));
        }
        let snapshot = self.snapshot()?;
        let position = self.position;
        let v = self.validators_mut()?;
        let digest = root_digest(root);
        if v.roots.contains_key(&digest) {
            return Err(Error("that root is registered"));
        }
        let id = validator_id(root);
        v.roots.insert(digest, id);
        let order = v.registered;
        v.registered += 1;
        v.validators.insert(
            id,
            Validator {
                root: *root,
                account: *signer,
                site: *site,
                registered: position,
                order,
                approval: Approval::Pending,
                tally: Tally::open(snapshot),
                left: false,
                slashed: false,
            },
        );
        Ok(())
    }

    pub(crate) fn bond(&mut self, signer: &Id, validator: &Id, amount: u64) -> Res<()> {
        {
            let v = self.validators_mut()?;
            let val = v.get(validator)?;
            if val.left || val.slashed || val.approval == Approval::Rejected {
                return Err(Error("that validator takes no stake"));
            }
        }
        self.take_free(signer, amount)?;
        let v = self.validators_mut()?;
        let b = v.bonds.entry((*validator, *signer)).or_default();
        *b = add(*b, amount)?;
        Ok(())
    }

    pub(crate) fn unbond(&mut self, signer: &Id, validator: &Id, amount: u64) -> Res<()> {
        let position = self.position;
        let v = self.validators_mut()?;
        let release = add(position, v.params.unbond_positions)?;
        let have = v.bonds.get(&(*validator, *signer)).copied().unwrap_or(0);
        if amount > have {
            return Err(Error("not that much bonded"));
        }
        if amount == have {
            v.bonds.remove(&(*validator, *signer));
        } else {
            v.bonds.insert((*validator, *signer), sub(have, amount)?);
        }
        v.unbonding.push(Unbonding {
            validator: *validator,
            account: *signer,
            amount,
            release,
        });
        Ok(())
    }

    pub(crate) fn withdraw(&mut self, signer: &Id) -> Res<()> {
        let position = self.position;
        let v = self.validators_mut()?;
        let mut released = 0u64;
        let mut kept = Vec::with_capacity(v.unbonding.len());
        for u in v.unbonding.drain(..) {
            if u.account == *signer && position >= u.release {
                released = add(released, u.amount)?;
            } else {
                kept.push(u);
            }
        }
        v.unbonding = kept;
        if released == 0 {
            return Err(Error("nothing to withdraw"));
        }
        self.give_free(signer, released)
    }

    pub(crate) fn vote_approve(&mut self, signer: &Id, validator: &Id, approve: bool) -> Res<()> {
        let v = self.validators_mut()?;
        let params = v.params.approval;
        let val = v
            .validators
            .get_mut(validator)
            .ok_or(Error("no such validator"))?;
        if val.approval != Approval::Pending {
            return Err(Error("the approval is decided"));
        }
        val.tally.vote(signer, approve)?;
        match val.tally.decided(&params) {
            Some(true) => val.approval = Approval::Approved,
            Some(false) => val.approval = Approval::Rejected,
            None => {}
        }
        Ok(())
    }

    pub(crate) fn leave(&mut self, signer: &Id, validator: &Id) -> Res<()> {
        let v = self.validators_mut()?;
        let val = v
            .validators
            .get_mut(validator)
            .ok_or(Error("no such validator"))?;
        if val.account != *signer {
            return Err(Error("only the validator's account"));
        }
        if val.left {
            return Err(Error("already left"));
        }
        val.left = true;
        Ok(())
    }

    pub(crate) fn configure(&mut self) -> Res<()> {
        let position = self.position;
        let v = self.validators_mut()?;
        if v.configurations
            .last()
            .is_some_and(|c| c.position == position)
        {
            return Err(Error("a configuration is cut at this position already"));
        }
        let c = v.derive(position)?;
        v.configurations.push(c);
        Ok(())
    }

    pub(crate) fn slash_validator(&mut self, validator: &Id, evidence: &[u8; 32]) -> Res<()> {
        let position = self.position;
        let v = self.validators_mut()?;
        let bps = u128::from(v.params.slash_bps);
        let val = v
            .validators
            .get_mut(validator)
            .ok_or(Error("no such validator"))?;
        if val.slashed {
            return Err(Error("already slashed"));
        }
        val.slashed = true;
        let cut = |a: u64| (u128::from(a) * bps / u128::from(BPS)) as u64;
        let mut slashed = 0u64;
        for ((who, _), amount) in v.bonds.iter_mut() {
            if who == validator {
                let c = cut(*amount);
                *amount -= c;
                slashed = add(slashed, c)?;
            }
        }
        v.bonds.retain(|_, a| *a > 0);
        for u in v.unbonding.iter_mut() {
            if u.validator == *validator {
                let c = cut(u.amount);
                u.amount -= c;
                slashed = add(slashed, c)?;
            }
        }
        v.unbonding.retain(|u| u.amount > 0);
        v.slashes.push((*validator, *evidence, position));
        self.hold(slashed)
    }

    /// The validator bookkeeping, if this list has validators.
    pub fn validators(&self) -> Option<&Validators> {
        self.validators.as_ref()
    }

    /// The configuration in force at staking-list position `position`: the
    /// latest one cut at or before it.
    pub fn configuration_at(&self, position: u64) -> Option<&Configuration> {
        self.validators
            .as_ref()?
            .configurations
            .iter()
            .rev()
            .find(|c| c.position <= position)
    }
}
