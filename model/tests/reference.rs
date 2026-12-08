//! The reference genesis profile (`tensor_model::reference`,
//! `tensor/release/docs/oracle.md`): the
//! distribution, the committee derived from it, the admission rules under
//! it, the table of §8.3 reproduced from the staking list, and the broken
//! variants each caught. Expected numbers are worked out by hand in the
//! comments.
use tensor_model::feed::{self, Config, MarketTerms, Profile, Scenario};
use tensor_model::reference::{self as r, Setup, AMBA};
use tensor_model::service::{Log, Service, OP_ORACLE_PRICE};
use tensor_model::settle::{Terms, OP_CLOSE, OP_SETTLE};
use tensor_model::stake::{Broken, Event, LockMode, StakeList};
use tensor_model::validators::validator_id;
use tensor_model::{Backing, Error, Id, OracleView, Source};

const L1: LockMode = LockMode::BondAndVote;
const L2: LockMode = LockMode::NoStake;
const M: u64 = 1_000_000 * AMBA;

struct NoOracle;
impl OracleView for NoOracle {
    fn backing(&self, _: &Id, _: &Source) -> Backing {
        Backing::default()
    }
    fn awarded(&self, _: &Id) -> u64 {
        0
    }
}

#[test]
fn the_distribution_is_twenty_sixty_twenty() {
    let b = r::balances();
    let total: u64 = b.iter().map(|(_, a)| a).sum();
    assert_eq!(total, r::SUPPLY);
    assert_eq!(total, 1_000 * M); // one billion AMBA, nine decimals
    assert_eq!(b[0], (r::owner(), 200 * M));
    let users: u64 = r::users().iter().map(|(_, a)| a).sum();
    assert_eq!((r::users().len(), users), (1_000, 600 * M));
    assert_eq!(b.len(), 1 + 1_000 + 3);
    let misc: u64 = b[1_001..].iter().map(|(_, a)| a).sum();
    assert_eq!(misc, 200 * M);
}

/// L1 at 50%: the owner bonds 200M to its validator; users bond 300M over
/// six (50M each). Weights follow the bonds exactly.
#[test]
fn the_committee_is_derived_and_follows_stake() {
    let row = r::table(L1, 5_000, 1).unwrap();
    assert_eq!(row.members, 7);
    assert_eq!(row.committee_total, 500 * M);
    assert_eq!(row.owner_weight, 200 * M);
    assert_eq!(row.largest_weight, 200 * M);
    let setup = Setup {
        mode: L1,
        participation_bps: 5_000,
        owner_roots: vec![r::table_root(200)],
        user_roots: (0..6).map(r::table_root).collect(),
        source_proposers: 0,
    };
    let l = r::run(&setup, Broken::None).unwrap();
    let v = l.validators().unwrap();
    let c = l.configuration_at(u64::MAX).unwrap();
    for m in &c.members {
        assert_eq!(m.weight, v.weight(&m.validator).unwrap());
    }
    // Round-robin over tiers that six does not divide: unequal, summing to 300M.
    let users: u64 = c.members[1..].iter().map(|m| m.weight).sum();
    assert_eq!(users, 300 * M);
    assert_eq!(c.members[1].weight, 52_500_000 * AMBA);
    // Nothing created or lost.
    assert_eq!(l.total().unwrap(), r::SUPPLY);
}

/// Under L2 the owner neither stakes nor appears: six user validators.
#[test]
fn under_l2_the_owner_is_absent() {
    let row = r::table(L2, 5_000, 1).unwrap();
    assert_eq!((row.members, row.owner_weight, row.owner_staked), (6, 0, 0));
    assert_eq!(row.committee_total, 300 * M);
}

/// The admission rules still hold under the profile: approval, minimum.
#[test]
fn admission_rules_still_hold() {
    // At 1% participation each user validator has 6M / 6 = 1M < 5M: out.
    assert_eq!(r::table(L2, 100, 1).unwrap().members, 0);
    let row = r::table(L1, 100, 1).unwrap();
    assert_eq!(row.members, 1); // only the owner's 200M validator
                                // A validator nobody approves is not in the committee.
    let setup = Setup {
        mode: L1,
        participation_bps: 5_000,
        owner_roots: vec![r::table_root(200)],
        user_roots: (0..6).map(r::table_root).collect(),
        source_proposers: 0,
    };
    let mut l = StakeList::genesis_with_validators(r::balances(), r::PARAMS)
        .unwrap()
        .with_lock(Some(r::lock(L1)));
    for (w, e) in setup
        .stakes()
        .into_iter()
        .chain(setup.registrations())
        .chain(setup.bonds())
    {
        l.apply(&w, &e, &NoOracle).unwrap();
    }
    l.apply(&r::owner(), &Event::Configure, &NoOracle).unwrap();
    assert!(l.configuration_at(u64::MAX).unwrap().members.is_empty());
}

/// Locked AMBA: under L1 it stakes, bonds and votes but is never withdrawn;
/// under L2 it is never staked and never counted.
#[test]
fn locked_rules() {
    let o = NoOracle;
    let owner = r::owner();
    let mut l = StakeList::genesis_with_validators(r::balances(), r::PARAMS)
        .unwrap()
        .with_lock(Some(r::lock(L1)));
    l.apply(&owner, &Event::Stake { amount: 200 * M }, &o)
        .unwrap();
    assert_eq!(
        l.apply(&owner, &Event::Unstake { amount: 1 }, &o),
        Err(Error("locked stake cannot be withdrawn"))
    );
    assert_eq!(l.snapshot().unwrap().of(&owner), 200 * M);
    // An unlocked user can unstake.
    let u = r::user(0);
    l.apply(&u, &Event::Stake { amount: M }, &o).unwrap();
    l.apply(&u, &Event::Unstake { amount: M }, &o).unwrap();

    let mut l = StakeList::genesis_with_validators(r::balances(), r::PARAMS)
        .unwrap()
        .with_lock(Some(r::lock(L2)));
    assert_eq!(
        l.apply(&owner, &Event::Stake { amount: 1 }, &o),
        Err(Error("locked AMBA cannot be staked (L2)"))
    );
    assert_eq!(l.snapshot().unwrap().of(&owner), 0);
}

/// §8.3: hand-worked. L1 owner share = 200 / (200 + 600 p):
/// 10% 76.92%, 25% 57.14%, 50% 40%, 75% 30.76%, 100% 25%. L2: 0.
#[test]
fn the_table() {
    let expect = [
        (1_000, 7_692, true, true, false, false, true, true),
        (2_500, 5_714, true, false, false, false, true, false),
        (5_000, 4_000, true, false, true, false, false, false),
        // Users 450 / 650 = 69.2% > 2/3: they carry against the owner.
        (7_500, 3_076, false, false, true, true, false, false),
        (10_000, 2_500, false, false, true, true, false, false),
    ];
    for (p, share, blocks, decides, uq, ucarry, oq, ocarry) in expect {
        for split in [1u8, 3] {
            let row = r::table(L1, p, split).unwrap();
            assert_eq!(row.owner_share_bps, share, "L1 {p}");
            assert_eq!(row.owner_staked, 200 * M);
            assert_eq!(row.staked, 200 * M + 600 * M / 10_000 * p);
            // Split across validators: the same totals.
            assert_eq!(row.owner_weight, 200 * M);
            assert_eq!(
                (
                    row.owner_blocks,
                    row.owner_decides,
                    row.users_quorum,
                    row.users_carry_against_owner,
                    row.owner_quorum,
                    row.owner_carries_against_users
                ),
                (blocks, decides, uq, ucarry, oq, ocarry),
                "L1 {p} split {split}"
            );
        }
        let row = r::table(L2, p, 1).unwrap();
        assert_eq!((row.owner_share_bps, row.owner_weight), (0, 0));
        assert!(!row.owner_blocks && !row.owner_quorum);
        assert!(row.users_quorum && row.users_carry_against_owner);
    }
    // 200 / (200 + 600 p) < 1/3  ⇔  p > 2/3.
    assert_eq!(r::owner_below_third_above_bps(), 6_666);
    assert!(r::table(L1, 6_600, 1).unwrap().owner_blocks);
    assert!(!r::table(L1, 6_700, 1).unwrap().owner_blocks);
}

// ---- Broken variants: each prediction stated, then shown caught. ---------

/// Prediction: a locked account allowed to unstake leaves the L1 rule's
/// refusal unmet: the owner's `Unstake` is admitted.
#[test]
fn broken_locked_withdrawn_is_caught() {
    let o = NoOracle;
    let mut l = StakeList::genesis_with_validators(r::balances(), r::PARAMS)
        .unwrap()
        .with_lock(Some(r::lock(L1)));
    l.set_broken(Broken::LockedUnstake);
    l.apply(&r::owner(), &Event::Stake { amount: M }, &o)
        .unwrap();
    let caught = l
        .apply(&r::owner(), &Event::Unstake { amount: M }, &o)
        .is_ok();
    assert!(caught, "the broken rule let the owner withdraw: caught");
}

/// Prediction: under L2 with locked AMBA counted, the owner's stake enters
/// the vote snapshot and the L2 row shows the owner above zero.
#[test]
fn broken_l2_locked_counted_is_caught() {
    let o = NoOracle;
    let mut l = StakeList::genesis_with_validators(r::balances(), r::PARAMS)
        .unwrap()
        .with_lock(Some(r::lock(L2)));
    l.set_broken(Broken::LockedCounted);
    l.apply(&r::owner(), &Event::Stake { amount: 200 * M }, &o)
        .unwrap();
    assert_eq!(l.snapshot().unwrap().of(&r::owner()), 200 * M);
}

/// Prediction: flat weights give every member the minimum, so the owner's
/// 200M validator weighs as a user's 50M one and the weight check fails.
#[test]
fn broken_weight_not_following_stake_is_caught() {
    let setup = Setup {
        mode: L1,
        participation_bps: 5_000,
        owner_roots: vec![r::table_root(200)],
        user_roots: (0..6).map(r::table_root).collect(),
        source_proposers: 0,
    };
    let l = r::run(&setup, Broken::FlatWeight).unwrap();
    let v = l.validators().unwrap();
    let c = l.configuration_at(u64::MAX).unwrap();
    let mismatched = c
        .members
        .iter()
        .filter(|m| m.weight != v.weight(&m.validator).unwrap())
        .count();
    assert_eq!(mismatched, 7);
    let row = r::row(&setup, &l).unwrap();
    assert_ne!(row.owner_weight, 200 * M);
}

// ---- The test network under the profile, and the collateral terms. -------

fn roots() -> Vec<[u8; tensor_model::validators::ROOT_BYTES]> {
    (0..4).map(feed::stand_in_root).collect()
}

fn reference_cfg(mode: LockMode, scenario: Scenario, terms: MarketTerms) -> Config {
    let mut cfg = Config::new(7, scenario, roots());
    cfg.profile = Profile::Reference {
        lock: mode,
        participation_bps: 5_000,
    };
    cfg.terms = terms;
    cfg
}

/// The test network's log under the profile: the committee from the lists;
/// with four roots under L1 the owner's validator holds 200 / 499.625 =
/// 40.03% (users 300M less the three proposers' 375k, over three).
#[test]
fn the_test_network_under_the_profile() {
    let log = feed::test_log(&reference_cfg(L1, Scenario::Oracle, MarketTerms::Card)).unwrap();
    let back = Log::from_bytes(&log.to_bytes()).unwrap();
    assert_eq!(back, log);
    assert!(back.genesis.lock.is_some());
    let s = Service::run(&log).unwrap();
    let c = s.committee().unwrap();
    assert_eq!(c.members.len(), 4);
    assert_eq!(c.members[0].validator, validator_id(&roots()[0]));
    assert_eq!(c.members[0].weight, 200 * M);
    assert_eq!(c.total, 200 * M + 300 * M - 375_000 * AMBA);
    assert!(3 * u128::from(c.members[0].weight) > u128::from(c.total));
    assert!(s.rows.iter().any(|r| r.op == OP_SETTLE));

    let log = feed::test_log(&reference_cfg(L2, Scenario::Fallback, MarketTerms::Card)).unwrap();
    let s = Service::run(&log).unwrap();
    let c = s.committee().unwrap();
    assert_eq!(c.members.len(), 4);
    assert!(c
        .members
        .iter()
        .all(|m| 3 * u128::from(m.weight) < u128::from(c.total)));
    let settle = s.rows.iter().find(|r| r.op == OP_SETTLE).unwrap();
    assert_eq!((settle.source, settle.value), (1, 1_012_345));
}

/// The card run's arrangement (b): under L1 at 50% the owner's 200M split
/// across the first two of the four roots (`--owner-validators 2`): 100M
/// each, the users' 299.625M across the other two. No member reaches one
/// third; two owner validators is the smallest split that achieves it (one
/// holds 40.03%). The owner's stake vote, the total and the rows are those
/// of the one-validator arrangement.
#[test]
fn the_test_network_with_the_owner_split() {
    let one = reference_cfg(L1, Scenario::Oracle, MarketTerms::Collateral);
    let mut two = one.clone();
    two.owner_validators = 2;
    let (s1, s2) = (
        Service::run(&feed::test_log(&one).unwrap()).unwrap(),
        Service::run(&feed::test_log(&two).unwrap()).unwrap(),
    );
    let (c1, c2) = (s1.committee().unwrap(), s2.committee().unwrap());
    assert_eq!(c2.members.len(), 4);
    assert_eq!(c1.total, c2.total);
    for j in 0..2 {
        let m = c2
            .members
            .iter()
            .find(|m| m.validator == validator_id(&roots()[j]))
            .unwrap();
        assert_eq!(m.weight, 100 * M);
    }
    assert!(c2
        .members
        .iter()
        .all(|m| 3 * u128::from(m.weight) < u128::from(c2.total)));
    assert!(c1
        .members
        .iter()
        .any(|m| 3 * u128::from(m.weight) >= u128::from(c1.total)));
    let snap = |s: &Service| s.lists.stake_now().snapshot().unwrap();
    assert_eq!(snap(&s1).of(&r::owner()), snap(&s2).of(&r::owner()));
    assert_eq!(snap(&s1).total, snap(&s2).total);
    assert_eq!(s1.rows, s2.rows);
}

/// The collateral terms: the market's terms are the settlement record's Q1
/// terms, which collateral requires (k 2,000); the close and settle rows
/// come out as before, and the settle value prices a lot under those terms.
#[test]
fn collateral_terms_scenario() {
    for scenario in [Scenario::Oracle, Scenario::Fallback] {
        let card =
            Service::run(&feed::test_log(&Config::new(7, scenario, roots())).unwrap()).unwrap();
        let mut cfg = Config::new(7, scenario, roots());
        cfg.terms = MarketTerms::Collateral;
        let log = feed::test_log(&cfg).unwrap();
        let m = log.genesis.markets[0];
        let q1 = Terms::derived(m.product, m.expiry);
        assert_eq!((m.lo_value, m.value_per_tick, m.k), (0, 200_000, 2_000));
        assert_eq!(
            (q1.lo_value, q1.value_per_tick, q1.k),
            (m.lo_value, m.value_per_tick, m.k)
        );
        let s = Service::run(&log).unwrap();
        // The terms change no row: the rows carry values, not ticks.
        assert_eq!(s.rows, card.rows);
        let ops: Vec<u8> = s
            .rows
            .iter()
            .filter(|r| r.op != OP_ORACLE_PRICE)
            .map(|r| r.op)
            .collect();
        assert_eq!(ops, vec![OP_CLOSE, OP_SETTLE]);
        let v = s.rows.iter().find(|r| r.op == OP_SETTLE).unwrap().value;
        // Under k 2,000 the per-lot amount stays inside the grid's top.
        let per_lot = q1.per_lot(v);
        assert_eq!(per_lot, v * 2_000 / 200_000);
        assert!(per_lot < 1_023 * 2_000);
        // And it settles a collateral market with those terms.
        let mut mk = tensor_model::collateral::Market::new(q1, 4, 16);
        assert!(mk.apply(&tensor_model::collateral::Event::Close).accepted);
        assert!(
            mk.apply(&tensor_model::collateral::Event::Settle { value: v })
                .accepted
        );
        assert_eq!(mk.phase, tensor_model::collateral::Phase::Final(per_lot));
    }
    // Under the reference profile too.
    let log = feed::test_log(&reference_cfg(
        L1,
        Scenario::Fallback,
        MarketTerms::Collateral,
    ))
    .unwrap();
    let s = Service::run(&log).unwrap();
    assert!(s.rows.iter().any(|r| r.op == OP_SETTLE));
}
