//! The reference genesis profile
//! (`tensor/release/docs/oracle.md`, section 2): a test supply split 20% to
//! the chain owner's account (locked), 60% to general users and 20% to
//! miscellaneous accounts. The staking amounts are the test's own choice.
//!
//! **Every number here is a test value chosen by the session; the owner may
//! change it.** The supply is not AMBA's real supply. Only the decimals
//! follow the repository: AMBA has nine (`oracle/crates/heads/src/params.rs`).
//!
//! The committee is derived by running these events through the staking
//! list, never written by hand. [`table`] computes the owner's share of the
//! staked weight at a given participation, from the list itself.
use sha2::{Digest, Sha256};

use crate::stake::{Event, Lock, LockMode, StakeList};
use crate::validators::{validator_id, Configuration, ValidatorParams, ROOT_BYTES};
use crate::vote::{Snapshot, VoteParams, BPS};
use crate::{Error, Id, OracleView, Res};

/// One AMBA in atoms (nine decimals, as the oracle program's `amba_decimals`).
pub const AMBA: u64 = 1_000_000_000;
/// TEST supply: one billion AMBA. Not AMBA's real supply.
pub const SUPPLY: u64 = 1_000_000_000 * AMBA;
/// The owner: 20%, locked.
pub const OWNER: u64 = SUPPLY / 5;
/// General users: 60%.
pub const USERS: u64 = SUPPLY / 5 * 3;
/// Misc: 20% (treasury, ecosystem, other), unstaked by default.
pub const MISC: u64 = SUPPLY / 5;

/// The users' tiers (count, AMBA each): 1,000 accounts. 10 × 15M = 150M,
/// 90 × 2.5M = 225M, 900 × 250k = 225M; 600M in all.
pub const USER_TIERS: [(usize, u64); 3] = [(10, 15_000_000), (90, 2_500_000), (900, 250_000)];
/// Misc accounts (name, AMBA): 200M in all.
pub const MISC_ACCOUNTS: [(&str, u64); 3] = [
    ("treasury", 100_000_000),
    ("ecosystem", 60_000_000),
    ("other", 40_000_000),
];

/// The profile's validator parameters (test values; §8.2 gives one line of
/// reasoning for each).
pub const PARAMS: ValidatorParams = ValidatorParams {
    // 0.5% of supply: one top-tier user (15M) can run a validator alone;
    // smaller users join by delegating.
    min_stake: 5_000_000 * AMBA,
    // A configuration boundary is a list position; 1,000 positions.
    unbond_positions: 1_000,
    // 10%: a fault costs the owner's validator 20M, a user validator ≥0.5M.
    slash_bps: 1_000,
    approval: VoteParams::TEST,
};

/// User validators in the profile's table: six, each run by a top-tier user.
pub const USER_VALIDATORS: usize = 6;

fn named(name: &str) -> Id {
    Id(Sha256::digest(format!("amoeba/tensor/reference/{name}").as_bytes()).into())
}

pub fn owner() -> Id {
    named("owner")
}

/// User `i`, 0 the largest.
pub fn user(i: usize) -> Id {
    named(&format!("user-{i}"))
}

pub fn misc(name: &str) -> Id {
    named(&format!("misc-{name}"))
}

pub fn users() -> Vec<(Id, u64)> {
    let mut out = Vec::new();
    for (count, amba) in USER_TIERS {
        for _ in 0..count {
            out.push((user(out.len()), amba * AMBA));
        }
    }
    out
}

/// The genesis balances: the owner account, 1,000 users, three misc accounts.
pub fn balances() -> Vec<(Id, u64)> {
    let mut b = vec![(owner(), OWNER)];
    b.extend(users());
    for (name, amba) in MISC_ACCOUNTS {
        b.push((misc(name), amba * AMBA));
    }
    b
}

pub fn lock(mode: LockMode) -> Lock {
    Lock {
        mode,
        accounts: vec![owner()],
    }
}

/// How the profile is staked.
#[derive(Clone, Debug)]
pub struct Setup {
    pub mode: LockMode,
    /// Share of each user's AMBA staked and bonded, in basis points.
    pub participation_bps: u64,
    /// The owner's validators' roots (under L1 the owner splits its stake
    /// evenly across them; under L2 they are not registered).
    pub owner_roots: Vec<[u8; ROOT_BYTES]>,
    /// The user validators' roots: validator `j` is run by user `j` and user
    /// `i` bonds to validator `i mod n`.
    pub user_roots: Vec<[u8; ROOT_BYTES]>,
    /// The last this many users stake nothing for validators: the test
    /// network's oracle source proposers (`feed`), whose stake backs a source.
    pub source_proposers: usize,
}

impl Setup {
    /// From the test network's roots: under L1 the first is the owner's.
    pub fn from_roots(mode: LockMode, participation_bps: u64, roots: &[[u8; ROOT_BYTES]]) -> Self {
        Self::from_roots_split(mode, participation_bps, roots, 1)
    }

    /// As [`Setup::from_roots`], with the owner's stake split evenly across
    /// the first `owner_validators` roots (under L1; at least one root is
    /// left to the users). The owner's stake and vote totals do not change.
    pub fn from_roots_split(
        mode: LockMode,
        participation_bps: u64,
        roots: &[[u8; ROOT_BYTES]],
        owner_validators: usize,
    ) -> Self {
        let owner_n = if mode == LockMode::BondAndVote && roots.len() > 1 {
            owner_validators.clamp(1, roots.len() - 1)
        } else {
            0
        };
        Self {
            mode,
            participation_bps,
            owner_roots: roots[..owner_n].to_vec(),
            user_roots: roots[owner_n..].to_vec(),
            source_proposers: 0,
        }
    }

    fn owner_bonds(&self) -> bool {
        self.mode == LockMode::BondAndVote && !self.owner_roots.is_empty()
    }

    /// The staking nodes, in order: stakes; registrations; the bonds;
    /// then the approvals, voted by [`approvers`] at each validator's
    /// registration snapshot (computed by the caller with
    /// [`Setup::approvals`]); then `Configure`.
    fn bonding_users(&self) -> Vec<(Id, u64)> {
        let mut u = users();
        u.truncate(u.len() - self.source_proposers);
        u
    }

    pub fn stakes(&self) -> Vec<(Id, Event)> {
        let mut ev = Vec::new();
        if self.owner_bonds() {
            ev.push((owner(), Event::Stake { amount: OWNER }));
        }
        for (id, amount) in self.bonding_users() {
            let a =
                (u128::from(amount) * u128::from(self.participation_bps) / u128::from(BPS)) as u64;
            if a > 0 {
                ev.push((id, Event::Stake { amount: a }));
            }
        }
        ev
    }

    pub fn registrations(&self) -> Vec<(Id, Event)> {
        let mut ev = Vec::new();
        if self.owner_bonds() {
            for (j, root) in self.owner_roots.iter().enumerate() {
                ev.push((owner(), register(root, &format!("owner {j}"))));
            }
        }
        for (j, root) in self.user_roots.iter().enumerate() {
            ev.push((user(j), register(root, &format!("user {j}"))));
        }
        ev
    }

    pub fn bonds(&self) -> Vec<(Id, Event)> {
        let mut ev = Vec::new();
        if self.owner_bonds() {
            let n = self.owner_roots.len() as u64;
            for (j, root) in self.owner_roots.iter().enumerate() {
                let amount = OWNER / n + u64::from(j == 0) * (OWNER % n);
                ev.push((
                    owner(),
                    Event::Bond {
                        validator: validator_id(root),
                        amount,
                    },
                ));
            }
        }
        if !self.user_roots.is_empty() {
            for (i, (id, amount)) in self.bonding_users().into_iter().enumerate() {
                let a = (u128::from(amount) * u128::from(self.participation_bps) / u128::from(BPS))
                    as u64;
                if a > 0 {
                    let root = &self.user_roots[i % self.user_roots.len()];
                    ev.push((
                        id,
                        Event::Bond {
                            validator: validator_id(root),
                            amount: a,
                        },
                    ));
                }
            }
        }
        ev
    }

    /// Every validator's id, owner's first.
    pub fn validator_ids(&self) -> Vec<Id> {
        let owner = if self.owner_bonds() {
            self.owner_roots.as_slice()
        } else {
            &[]
        };
        owner
            .iter()
            .chain(&self.user_roots)
            .map(validator_id)
            .collect()
    }

    /// The approval votes: for each validator, the smallest set of the
    /// largest stakers at its registration snapshot that reaches the
    /// quorum, all voting yes (a vote after the decision would be refused).
    pub fn approvals(&self, list: &StakeList) -> Res<Vec<(Id, Event)>> {
        let v = list.validators().ok_or(Error("no validators"))?;
        let mut ev = Vec::new();
        for validator in self.validator_ids() {
            let snap = &v.get(&validator)?.tally.snapshot;
            for voter in approvers(snap, &v.params.approval) {
                ev.push((
                    voter,
                    Event::Approve {
                        validator,
                        approve: true,
                    },
                ));
            }
        }
        Ok(ev)
    }
}

fn register(root: &[u8; ROOT_BYTES], site: &str) -> Event {
    Event::Register {
        root: *root,
        site: Sha256::digest(format!("reference site {site}").as_bytes()).into(),
    }
}

/// The largest stakers (ties by id), as few as reach `p`'s quorum.
pub fn approvers(snap: &Snapshot, p: &VoteParams) -> Vec<Id> {
    let mut all: Vec<(u64, Id)> = snap.stake.iter().map(|(id, s)| (*s, *id)).collect();
    all.sort_by(|a, b| b.cmp(a));
    let mut out = Vec::new();
    let mut voting: u128 = 0;
    for (s, id) in all {
        if voting * u128::from(BPS) >= u128::from(snap.total) * u128::from(p.quorum_bps) {
            break;
        }
        voting += u128::from(s);
        out.push(id);
    }
    out
}

/// A stand-in Falcon root for the table (not a key).
pub fn table_root(n: u8) -> [u8; ROOT_BYTES] {
    let mut r = [n.wrapping_add(101); ROOT_BYTES];
    r[0] = 9;
    r
}

struct NoOracle;
impl OracleView for NoOracle {
    fn backing(&self, _: &Id, _: &crate::Source) -> crate::Backing {
        crate::Backing::default()
    }
    fn awarded(&self, _: &Id) -> u64 {
        0
    }
}

/// Runs the setup through a staking list from genesis: every event must be
/// admitted. Returns the list after `Configure`.
pub fn run(setup: &Setup, broken: crate::stake::Broken) -> Res<StakeList> {
    let mut l =
        StakeList::genesis_with_validators(balances(), PARAMS)?.with_lock(Some(lock(setup.mode)));
    l.set_broken(broken);
    let o = NoOracle;
    let mut position = 0u64;
    let mut node = |l: &mut StakeList, ev: Vec<(Id, Event)>| -> Res<()> {
        position += 1;
        l.at_position(position);
        for (who, e) in &ev {
            l.apply(who, e, &o)?;
        }
        Ok(())
    };
    node(&mut l, setup.stakes())?;
    node(&mut l, setup.registrations())?;
    node(&mut l, setup.bonds())?;
    let approvals = setup.approvals(&l)?;
    node(&mut l, approvals)?;
    node(&mut l, vec![(owner(), Event::Configure)])?;
    Ok(l)
}

/// One row of the table (§8.3): shares in basis points of the staked total.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub mode: LockMode,
    pub participation_bps: u64,
    /// AMBA staked (the vote's snapshot total) and the owner's part of it.
    pub staked: u64,
    pub owner_staked: u64,
    /// The owner's share of the stake vote, floor, in bps.
    pub owner_share_bps: u64,
    /// The committee: members, total weight, the owner's validators' weight.
    pub members: usize,
    pub committee_total: u64,
    pub owner_weight: u64,
    pub largest_weight: u64,
    /// The owner alone holds at least one third of the committee weight:
    /// no certificate (quorum or timeout) forms without it.
    pub owner_blocks: bool,
    /// The owner alone holds more than two thirds: certificates form on its
    /// votes alone.
    pub owner_decides: bool,
    /// Stake vote (quorum 50% of staked, threshold 2/3 of voting):
    /// the users alone reach the quorum,
    pub users_quorum: bool,
    /// the users carry a vote with the owner voting against,
    pub users_carry_against_owner: bool,
    /// the owner alone reaches the quorum (and so decides when nobody else
    /// votes),
    pub owner_quorum: bool,
    /// the owner carries a vote with every user voting against.
    pub owner_carries_against_users: bool,
}

/// Computes one table row by running the setup.
pub fn table(mode: LockMode, participation_bps: u64, owner_validators: u8) -> Res<Row> {
    let owner_roots = if mode == LockMode::BondAndVote {
        (0..owner_validators).map(|n| table_root(200 + n)).collect()
    } else {
        vec![]
    };
    let setup = Setup {
        mode,
        participation_bps,
        owner_roots,
        user_roots: (0..USER_VALIDATORS as u8).map(table_root).collect(),
        source_proposers: 0,
    };
    let l = run(&setup, crate::stake::Broken::None)?;
    row(&setup, &l)
}

/// The row for a list already run.
pub fn row(setup: &Setup, l: &StakeList) -> Res<Row> {
    let snap = l.snapshot()?;
    let c: &Configuration = l
        .configuration_at(u64::MAX)
        .ok_or(Error("no configuration"))?;
    let owner_ids: Vec<Id> = setup.owner_roots.iter().map(validator_id).collect();
    let owner_weight: u64 = c
        .members
        .iter()
        .filter(|m| owner_ids.contains(&m.validator))
        .map(|m| m.weight)
        .sum();
    let staked = snap.total;
    let o = u128::from(snap.of(&owner()));
    let u = u128::from(staked) - o;
    let t = u128::from(staked);
    let w = u128::from(owner_weight);
    let ct = u128::from(c.total);
    let q = u128::from(PARAMS.approval.quorum_bps);
    let th = u128::from(PARAMS.approval.threshold_bps);
    let b = u128::from(BPS);
    Ok(Row {
        mode: setup.mode,
        participation_bps: setup.participation_bps,
        staked,
        owner_staked: o as u64,
        owner_share_bps: (o * b).checked_div(t).unwrap_or(0) as u64,
        members: c.members.len(),
        committee_total: c.total,
        owner_weight,
        largest_weight: c.members.iter().map(|m| m.weight).max().unwrap_or(0),
        owner_blocks: 3 * w >= ct && w > 0,
        owner_decides: 3 * w > 2 * ct,
        users_quorum: u * b >= t * q,
        users_carry_against_owner: u * b > t * th,
        owner_quorum: o > 0 && o * b >= t * q,
        owner_carries_against_users: o * b > t * th,
    })
}

/// The participation (bps of the users' 60%) above which the owner's
/// staked share is below one third under L1: 200 / (200 + 600 p) < 1/3,
/// so p > 2/3.
pub fn owner_below_third_above_bps() -> u64 {
    // 3 × OWNER < OWNER + USERS × p  ⇔  p > 2 × OWNER / USERS.
    (u128::from(2 * OWNER) * u128::from(BPS) / u128::from(USERS)) as u64
}
