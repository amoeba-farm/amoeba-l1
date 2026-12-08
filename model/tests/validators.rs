//! Validators in the staking list
//! (`tensor/release/docs/oracle.md`, section 2): a
//! validator is in a committee only by meeting every requirement, at a
//! configuration cut after it met them; its weight is its bonds; it leaves
//! by leaving, unbonding below the minimum or a slash; and no AMBA is ever
//! counted twice or lost.
//!
//! The expected numbers are worked out by hand in the comments.
use tensor_model::lists::Lists;
use tensor_model::oracle::OracleList;
use tensor_model::stake::{Event, StakeList, Target};
use tensor_model::validators::{validator_id, Approval, ValidatorParams, ROOT_BYTES};
use tensor_model::{Error, Id, Res, Source};

const T0: u64 = 1_800_000_000;
const MIN: u64 = 1_000_000;

fn id(n: u8) -> Id {
    Id([n; 32])
}

/// A stand-in Falcon root: the kernels' first byte, then bytes of `n`.
fn root(n: u8) -> [u8; ROOT_BYTES] {
    let mut r = [n; ROOT_BYTES];
    r[0] = 9;
    r
}

fn vid(n: u8) -> Id {
    validator_id(&root(n))
}

/// Validator accounts 1..=4 (validator `n` is registered by account `n`),
/// delegators 11..=14, and stakers 21, 22 who hold most of the stake and
/// vote on approvals.
struct W {
    l: Lists,
    amba: u64,
}

impl W {
    fn new() -> Self {
        let mut balances = vec![];
        for n in 1..=4 {
            balances.push((id(n), 2_000_000));
            balances.push((id(10 + n), 2_000_000));
        }
        balances.push((id(21), 10_000_000));
        balances.push((id(22), 10_000_000));
        let stake = StakeList::genesis_with_validators(balances, ValidatorParams::TEST).unwrap();
        let oracle =
            OracleList::genesis(id(99), &(50..55).map(id).collect::<Vec<_>>(), []).unwrap();
        let amba = stake.total().unwrap();
        Self {
            l: Lists::genesis(stake, oracle, T0),
            amba,
        }
    }

    fn node(&mut self, events: &[(u8, Event)]) -> Vec<Res<()>> {
        let events: Vec<(Id, Event)> = events.iter().map(|(w, e)| (id(*w), *e)).collect();
        let pos = self.l.oracle_pos();
        let r = self.l.stake_node(&events, pos).unwrap();
        assert_eq!(
            self.s().total().unwrap(),
            self.amba,
            "the AMBA total never changes"
        );
        r
    }

    fn ok(&mut self, events: &[(u8, Event)]) {
        for (i, r) in self.node(events).into_iter().enumerate() {
            r.unwrap_or_else(|e| panic!("event {i}: {e}"));
        }
    }

    fn s(&self) -> &StakeList {
        self.l.stake_now()
    }

    /// The stakers stake (so approval votes have stake to count).
    fn stakers(&mut self) {
        self.ok(&[
            (21, Event::Stake { amount: 10_000_000 }),
            (22, Event::Stake { amount: 10_000_000 }),
        ]);
    }

    /// Validator `n`: staked, registered, own bond `own`, delegator 10+n's
    /// bond `delegated`.
    fn validator(&mut self, n: u8, own: u64, delegated: u64) {
        self.ok(&[
            (n, Event::Stake { amount: own }),
            (10 + n, Event::Stake { amount: delegated }),
            (
                n,
                Event::Register {
                    root: root(n),
                    site: [n; 32],
                },
            ),
            (
                n,
                Event::Bond {
                    validator: vid(n),
                    amount: own,
                },
            ),
            (
                10 + n,
                Event::Bond {
                    validator: vid(n),
                    amount: delegated,
                },
            ),
        ]);
    }

    fn approve(&mut self, n: u8) {
        self.ok(&[
            (
                21,
                Event::Approve {
                    validator: vid(n),
                    approve: true,
                },
            ),
            (
                22,
                Event::Approve {
                    validator: vid(n),
                    approve: true,
                },
            ),
        ]);
        assert_eq!(self.approval(n), Approval::Approved);
    }

    fn approval(&self, n: u8) -> Approval {
        self.s().validators().unwrap().validators[&vid(n)].approval
    }

    fn configure(&mut self) -> u64 {
        self.ok(&[(0, Event::Configure)]);
        self.l.stake_pos() as u64
    }

    /// The committee in force at `position`: (validator number, weight).
    fn committee(&self, position: u64) -> Vec<(u8, u64)> {
        let Some(c) = self.s().configuration_at(position) else {
            return vec![];
        };
        c.members
            .iter()
            .map(|m| ((1..=4).find(|n| vid(*n) == m.validator).unwrap(), m.weight))
            .collect()
    }

    fn four() -> Self {
        let mut w = Self::new();
        w.stakers();
        for n in 1..=4 {
            w.validator(n, 600_000, 400_000);
            w.approve(n);
        }
        w
    }
}

/// The test network's four validators qualify like real ones: each has
/// stake (600,000 own + 400,000 delegated = 1,000,000 = the minimum),
/// approval, and a configuration cut after both. Weights are the bonds,
/// equal, in registration order.
#[test]
fn four_validators_qualify_and_the_committee_is_their_bonds() {
    let mut w = W::four();
    assert_eq!(
        w.committee(w.l.stake_pos() as u64),
        vec![],
        "no configuration yet"
    );
    let at = w.configure();
    assert_eq!(
        w.committee(at),
        (1..=4).map(|n| (n, 1_000_000)).collect::<Vec<_>>()
    );
    let c = w.s().configuration_at(at).unwrap();
    assert_eq!(c.total, 4_000_000);
    assert_eq!(c.members[2].root, root(3));
}

/// Registered and bonded well over the minimum, never approved: absent.
/// A rejected one too, and it takes no more stake.
#[test]
fn no_approval_no_place() {
    let mut w = W::new();
    w.stakers();
    w.validator(1, 1_500_000, 500_000);
    w.validator(2, 1_500_000, 500_000);
    w.approve(2);
    // One staker for, the other against: 10M of 20M voting is the quorum
    // (50%), but neither side has more than two thirds of it: pending.
    w.ok(&[
        (
            21,
            Event::Approve {
                validator: vid(1),
                approve: true,
            },
        ),
        (
            22,
            Event::Approve {
                validator: vid(1),
                approve: false,
            },
        ),
    ]);
    assert_eq!(w.approval(1), Approval::Pending);
    let at = w.configure();
    assert_eq!(w.committee(at), vec![(2, 2_000_000)]);
    // Validator 3: both stakers against: rejected, and refuses bonds.
    w.validator(3, 1_000_000, 1);
    w.ok(&[
        (
            21,
            Event::Approve {
                validator: vid(3),
                approve: false,
            },
        ),
        (
            22,
            Event::Approve {
                validator: vid(3),
                approve: false,
            },
        ),
    ]);
    assert_eq!(w.approval(3), Approval::Rejected);
    w.ok(&[(3, Event::Stake { amount: 1 })]);
    assert_eq!(
        w.node(&[(
            3,
            Event::Bond {
                validator: vid(3),
                amount: 1
            }
        )]),
        vec![Err(Error("that validator takes no stake"))]
    );
    let at = w.configure();
    assert_eq!(w.committee(at), vec![(2, 2_000_000)]);
}

/// Approved, but its bonds are one AMBA unit short of the minimum: absent;
/// one more unit bonded and the next configuration has it.
#[test]
fn below_the_minimum_no_place() {
    let mut w = W::new();
    w.stakers();
    w.validator(1, 600_000, 399_999);
    w.approve(1);
    let at = w.configure();
    assert_eq!(w.committee(at), vec![]);
    w.ok(&[
        (11, Event::Stake { amount: 1 }),
        (
            11,
            Event::Bond {
                validator: vid(1),
                amount: 1,
            },
        ),
    ]);
    assert_eq!(
        w.committee(w.l.stake_pos() as u64),
        vec![],
        "not before a cut"
    );
    let at = w.configure();
    assert_eq!(w.committee(at), vec![(1, MIN)]);
}

/// Weight is exactly the bonds, own and delegated, at the cut; no rounding.
/// Changes after a cut wait for the next one.
#[test]
fn weight_follows_stake() {
    let mut w = W::four();
    w.ok(&[
        (13, Event::Stake { amount: 1_234_567 }),
        (
            13,
            Event::Bond {
                validator: vid(3),
                amount: 1_234_567,
            },
        ),
    ]);
    let first = w.configure();
    // 1,000,000 + 1,234,567.
    assert_eq!(w.committee(first)[2], (3, 2_234_567));
    w.ok(&[(
        13,
        Event::Unbond {
            validator: vid(3),
            amount: 34_567,
        },
    )]);
    assert_eq!(
        w.committee(w.l.stake_pos() as u64)[2],
        (3, 2_234_567),
        "the cut holds"
    );
    let second = w.configure();
    assert_eq!(
        w.committee(second)[2],
        (3, 2_200_000),
        "unbonding is not weight"
    );
    assert_eq!(
        w.committee(first)[2],
        (3, 2_234_567),
        "the first cut is unchanged"
    );
    assert_eq!(
        w.s().configuration_at(second).unwrap().total,
        3_000_000 + 2_200_000
    );
}

/// A validator approved after a cut is not in it, nor in the committee of
/// any position before the next cut; it is from that cut on.
#[test]
fn activation_waits_for_its_configuration() {
    let mut w = W::new();
    w.stakers();
    for n in 1..=2 {
        w.validator(n, 600_000, 400_000);
    }
    w.approve(1);
    let first = w.configure();
    w.approve(2);
    let between = w.l.stake_pos() as u64;
    assert_eq!(w.committee(first), vec![(1, MIN)]);
    assert_eq!(w.committee(between), vec![(1, MIN)]);
    let second = w.configure();
    assert_eq!(w.committee(second), vec![(1, MIN), (2, MIN)]);
    assert_eq!(
        w.committee(second - 1),
        vec![(1, MIN)],
        "the position before the cut"
    );
    assert_eq!(w.committee(first - 1), vec![], "before any cut");
}

/// A validator that leaves is out of the next configuration and every one
/// after; its stake unbonds and comes back only after the delay (4
/// positions), slashable meanwhile.
#[test]
fn an_exited_validator_leaves_the_committee() {
    let mut w = W::four();
    let first = w.configure();
    assert_eq!(
        w.node(&[(2, Event::Leave { validator: vid(1) })]),
        vec![Err(Error("only the validator's account"))]
    );
    w.ok(&[(1, Event::Leave { validator: vid(1) })]);
    let second = w.configure();
    assert_eq!(w.committee(first).len(), 4);
    assert_eq!(
        w.committee(second).iter().map(|m| m.0).collect::<Vec<_>>(),
        vec![2, 3, 4]
    );
    // Its own bond unbonds at position u; withdraw refused until u + 4.
    w.ok(&[(
        1,
        Event::Unbond {
            validator: vid(1),
            amount: 600_000,
        },
    )]);
    let u = w.l.stake_pos();
    for _ in 0..3 {
        assert_eq!(
            w.node(&[(1, Event::Withdraw)]),
            vec![Err(Error("nothing to withdraw"))]
        );
    }
    assert_eq!(w.l.stake_pos(), u + 3);
    w.ok(&[(1, Event::Withdraw)]);
    assert_eq!(w.s().free(&id(1)), 600_000);
    let third = w.configure();
    assert!(!w.committee(third).iter().any(|m| m.0 == 1));
    // It takes no more stake: it left.
    assert_eq!(
        w.node(&[(
            1,
            Event::Bond {
                validator: vid(1),
                amount: 1
            }
        )]),
        vec![Err(Error("that validator takes no stake"))]
    );
}

/// Bonding moves free stake once: a staker cannot bond what it has already
/// bonded elsewhere, the weight is the sum of the bonds, the snapshot counts
/// each bond once, to the staker who bonded it, and the AMBA total holds
/// (checked after every node).
#[test]
fn delegated_stake_is_counted_once() {
    let mut w = W::four();
    w.ok(&[(11, Event::Stake { amount: 1_000_000 })]);
    w.ok(&[(
        11,
        Event::Bond {
            validator: vid(2),
            amount: 1_000_000,
        },
    )]);
    assert_eq!(
        w.node(&[(
            11,
            Event::Bond {
                validator: vid(3),
                amount: 1
            }
        )]),
        vec![Err(Error("not that much free stake"))]
    );
    let v = w.s().validators().unwrap();
    assert_eq!(
        v.weight(&vid(1)).unwrap(),
        1_000_000,
        "11's first bond, to 1"
    );
    assert_eq!(v.weight(&vid(2)).unwrap(), 2_000_000);
    let snap = w.s().snapshot().unwrap();
    // 11 staked 400,000 + 1,000,000; validator 1's account staked 600,000.
    assert_eq!(snap.of(&id(11)), 1_400_000);
    assert_eq!(snap.of(&id(1)), 600_000);
    assert_eq!(snap.total, 20_000_000 + 4 * 1_000_000 + 1_000_000);
    let at = w.configure();
    assert_eq!(w.s().configuration_at(at).unwrap().total, 5_000_000);
}

/// A slash takes 10% of every bond and unbonding to the validator into the
/// held pot (never paid out), puts it out of every later configuration, and
/// leaves stake pointed at an oracle source untouched.
#[test]
fn a_slash_is_held_and_ends_membership() {
    let mut w = W::four();
    let src = Source {
        product: [7; 32],
        head: 0,
        spec: [1; 32],
    };
    w.ok(&[
        (14, Event::Stake { amount: 550_000 }),
        (
            14,
            Event::Point {
                target: Target::Source(src),
                amount: 50_000,
            },
        ),
        (
            14,
            Event::Bond {
                validator: vid(4),
                amount: 500_000,
            },
        ),
        (
            14,
            Event::Unbond {
                validator: vid(4),
                amount: 100_000,
            },
        ),
    ]);
    let before = w.configure();
    w.ok(&[(
        0,
        Event::SlashValidator {
            validator: vid(4),
            evidence: [5; 32],
        },
    )]);
    // Bonds 600,000 and 800,000, unbonding 100,000: 10% of each = 150,000.
    // What is left (1,260,000) is above the minimum: the slash alone puts
    // it out.
    assert_eq!(w.s().held(), 150_000);
    let v = w.s().validators().unwrap();
    assert_eq!(v.weight(&vid(4)).unwrap(), 1_260_000);
    assert_eq!(v.unbonding[0].amount, 90_000);
    assert_eq!(
        w.s().pointing(&id(14), &src).now(),
        50_000,
        "a separate fault domain"
    );
    assert_eq!(
        w.node(&[(
            0,
            Event::SlashValidator {
                validator: vid(4),
                evidence: [5; 32]
            }
        )]),
        vec![Err(Error("already slashed"))]
    );
    let after = w.configure();
    assert_eq!(w.committee(before).len(), 4);
    assert_eq!(
        w.committee(after).iter().map(|m| m.0).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

/// Approval is the stakers' (owner, 17 November: "council is really just
/// stakers"): stake counts as it stood when the validator registered, once
/// a staker; stake acquired after does not count.
#[test]
fn approval_counts_the_snapshot_once_a_staker() {
    let mut w = W::new();
    w.ok(&[(21, Event::Stake { amount: 10_000_000 })]);
    w.validator(1, 600_000, 400_000);
    // At the snapshot (Register is the node's third event): 21 has
    // 10,000,000 staked, 1 and 11 have 600,000 and 400,000 of free stake.
    // Total 11,000,000.
    let t = &w.s().validators().unwrap().validators[&vid(1)].tally;
    assert_eq!(t.snapshot.total, 11_000_000);
    // 22 stakes after the snapshot: its vote is refused.
    w.ok(&[(22, Event::Stake { amount: 10_000_000 })]);
    assert_eq!(
        w.node(&[(
            22,
            Event::Approve {
                validator: vid(1),
                approve: true
            }
        )]),
        vec![Err(Error("no stake at the case's snapshot"))]
    );
    // 11 votes against (400,000): 400,000 of 11,000,000 is no quorum.
    w.ok(&[(
        11,
        Event::Approve {
            validator: vid(1),
            approve: false,
        },
    )]);
    assert_eq!(w.approval(1), Approval::Pending);
    assert_eq!(
        w.node(&[(
            11,
            Event::Approve {
                validator: vid(1),
                approve: true
            }
        )]),
        vec![Err(Error("already voted"))]
    );
    // 21 for: 10,400,000 voting (quorum), 10,000,000 / 10,400,000 = 96% > 2/3.
    w.ok(&[(
        21,
        Event::Approve {
            validator: vid(1),
            approve: true,
        },
    )]);
    assert_eq!(w.approval(1), Approval::Approved);
    assert_eq!(
        w.node(&[(
            1,
            Event::Approve {
                validator: vid(1),
                approve: true
            }
        )]),
        vec![Err(Error("the approval is decided"))]
    );
}

/// A root is registered once, ever, and must look like a Falcon-512 key; a
/// list without validators refuses every validator event.
#[test]
fn registration_rules() {
    let mut w = W::new();
    w.ok(&[(
        1,
        Event::Register {
            root: root(1),
            site: [0; 32],
        },
    )]);
    assert_eq!(
        w.node(&[(
            2,
            Event::Register {
                root: root(1),
                site: [0; 32]
            }
        )]),
        vec![Err(Error("that root is registered"))]
    );
    let mut bad = root(2);
    bad[0] = 10;
    assert_eq!(
        w.node(&[(
            2,
            Event::Register {
                root: bad,
                site: [0; 32]
            }
        )]),
        vec![Err(Error("not a Falcon-512 public key"))]
    );
    let mut plain = StakeList::genesis([(id(1), 10)]).unwrap();
    struct None_;
    impl tensor_model::OracleView for None_ {
        fn backing(&self, _: &Id, _: &Source) -> tensor_model::Backing {
            Default::default()
        }
        fn awarded(&self, _: &Id) -> u64 {
            0
        }
    }
    assert_eq!(
        plain.apply(&id(1), &Event::Configure, &None_),
        Err(Error("this staking list has no validators"))
    );
}
