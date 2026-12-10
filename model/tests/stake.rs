//! The staking list against a stand-in oracle list: a table of the totals an
//! oracle position would show. The oracle list's own rules are tested with
//! the oracle model; here only what the staking list does with what it reads.
use std::collections::BTreeMap;

use tensor_model::stake::{Event, Pointing, StakeList, Target};
use tensor_model::{Backing, Error, Id, OracleView, Source};

#[derive(Default)]
struct Shown {
    backing: BTreeMap<(Id, Source), Backing>,
    awarded: BTreeMap<Id, u64>,
}

impl OracleView for Shown {
    fn backing(&self, owner: &Id, source: &Source) -> Backing {
        self.backing
            .get(&(*owner, *source))
            .copied()
            .unwrap_or_default()
    }
    fn awarded(&self, account: &Id) -> u64 {
        self.awarded.get(account).copied().unwrap_or(0)
    }
}

fn id(n: u8) -> Id {
    Id([n; 32])
}

fn source(head: u32) -> Source {
    Source {
        product: [7; 32],
        head,
        spec: [9; 32],
    }
}

const ALICE: u8 = 1;
const BOB: u8 = 2;
const CAROL: u8 = 3;

fn list() -> StakeList {
    StakeList::genesis([(id(ALICE), 1_000), (id(BOB), 1_000), (id(CAROL), 0)]).unwrap()
}

/// Alice with `amount` staked and pointed at source 0.
fn pointed(amount: u64) -> StakeList {
    let mut l = list();
    let none = Shown::default();
    l.apply(&id(ALICE), &Event::Stake { amount }, &none)
        .unwrap();
    let target = Target::Source(source(0));
    l.apply(&id(ALICE), &Event::Point { target, amount }, &none)
        .unwrap();
    l
}

fn shows(owner: u8, backing: Backing) -> Shown {
    let mut s = Shown::default();
    s.backing.insert((id(owner), source(0)), backing);
    s
}

fn settle(account: u8) -> Event {
    Event::Settle {
        account: id(account),
        source: source(0),
    }
}

#[test]
fn stake_point_and_unstake() {
    let mut l = list();
    let none = Shown::default();
    let alice = id(ALICE);
    l.apply(&alice, &Event::Stake { amount: 600 }, &none)
        .unwrap();
    assert_eq!((l.amba(&alice), l.free(&alice)), (400, 600));

    let target = Target::Source(source(0));
    l.apply(
        &alice,
        &Event::Point {
            target,
            amount: 250,
        },
        &none,
    )
    .unwrap();
    assert_eq!(l.free(&alice), 350);
    assert_eq!(l.pointing(&alice, &source(0)).now(), 250);

    // Free stake comes back at once; pointed stake cannot be unstaked.
    assert_eq!(
        l.apply(&alice, &Event::Unstake { amount: 351 }, &none),
        Err(Error("not that much free stake"))
    );
    l.apply(&alice, &Event::Unstake { amount: 350 }, &none)
        .unwrap();
    assert_eq!((l.amba(&alice), l.free(&alice)), (750, 0));
    assert_eq!(l.total(), Ok(2_000));
}

#[test]
fn what_cannot_be_done() {
    let mut l = list();
    let none = Shown::default();
    let alice = id(ALICE);
    let before = l.clone();
    for (event, why) in [
        (Event::Stake { amount: 0 }, "nothing to move"),
        (Event::Stake { amount: 1_001 }, "not that much AMBA"),
        (Event::Unstake { amount: 1 }, "not that much free stake"),
        (
            Event::Point {
                target: Target::Source(source(0)),
                amount: 1,
            },
            "not that much free stake",
        ),
        (settle(ALICE), "nothing is pointed there"),
        (Event::Collect { account: alice }, "nothing to collect"),
    ] {
        assert_eq!(l.apply(&alice, &event, &none), Err(Error(why)));
        assert_eq!(l, before, "a rejected event changes nothing");
    }
}

#[test]
fn validators_and_the_vault_are_not_available() {
    let mut l = list();
    let none = Shown::default();
    let alice = id(ALICE);
    l.apply(&alice, &Event::Stake { amount: 10 }, &none)
        .unwrap();
    for target in [Target::Validator(0), Target::Vault] {
        assert_eq!(
            l.apply(&alice, &Event::Point { target, amount: 10 }, &none),
            Err(Error("that target is not available"))
        );
    }
    assert_eq!(l.free(&alice), 10);
}

#[test]
fn settle_returns_what_the_oracle_released() {
    let mut l = pointed(500);
    let alice = id(ALICE);
    let admitted = Backing {
        admitted: 500,
        ..Backing::default()
    };
    // Admitted and nothing freed: nothing moves.
    assert_eq!(
        l.apply(&id(BOB), &settle(ALICE), &shows(ALICE, admitted)),
        Err(Error("nothing to settle"))
    );

    let released = Backing {
        released: 200,
        ..admitted
    };
    // Anyone may send it; the stake returns to its owner.
    l.apply(&id(BOB), &settle(ALICE), &shows(ALICE, released))
        .unwrap();
    assert_eq!(l.free(&alice), 200);
    assert_eq!(l.free(&id(BOB)), 0);
    assert_eq!(l.pointing(&alice, &source(0)).now(), 300);
    assert_eq!(l.total(), Ok(2_000));
}

#[test]
fn an_older_position_does_less_and_never_counts_twice() {
    let mut l = pointed(500);
    let alice = id(ALICE);
    let at = |released| Backing {
        admitted: 500,
        released,
        ..Backing::default()
    };
    l.apply(&alice, &settle(ALICE), &shows(ALICE, at(300)))
        .unwrap();
    assert_eq!(l.free(&alice), 300);
    // The same position again, then an older one: nothing more comes back.
    for released in [300, 100] {
        assert_eq!(
            l.apply(&alice, &settle(ALICE), &shows(ALICE, at(released))),
            Err(Error("nothing to settle"))
        );
    }
    assert_eq!(l.free(&alice), 300);
    // A newer one returns only the difference.
    l.apply(&alice, &settle(ALICE), &shows(ALICE, at(450)))
        .unwrap();
    assert_eq!(l.free(&alice), 450);
    assert_eq!(l.pointing(&alice, &source(0)).now(), 50);
}

#[test]
fn slashed_stake_is_held_and_never_paid_out() {
    let mut l = pointed(500);
    let alice = id(ALICE);
    let slashed = Backing {
        admitted: 500,
        released: 100,
        slashed: 50,
        taken: 0,
    };
    l.apply(&alice, &settle(ALICE), &shows(ALICE, slashed))
        .unwrap();
    assert_eq!(l.held(), 50);
    assert_eq!(l.free(&alice), 100);
    assert_eq!(l.pointing(&alice, &source(0)).now(), 350);
    assert_eq!(l.award_pool(), 0);
    assert_eq!(l.total(), Ok(2_000));

    // No event takes anything out of the held pot: a full release of the
    // rest, an unstake and every collect leave it where it is.
    let done = Backing {
        released: 450,
        ..slashed
    };
    let mut shown = shows(ALICE, done);
    shown.awarded.insert(alice, 0);
    l.apply(&alice, &settle(ALICE), &shown).unwrap();
    l.apply(&alice, &Event::Unstake { amount: 450 }, &shown)
        .unwrap();
    for who in [ALICE, BOB, CAROL] {
        assert_eq!(
            l.apply(&id(who), &Event::Collect { account: id(who) }, &shown),
            Err(Error("nothing to collect"))
        );
    }
    assert_eq!(l.held(), 50);
    assert_eq!(l.amba(&alice), 950);
    assert_eq!(l.total(), Ok(2_000));
}

#[test]
fn winners_are_paid_only_from_what_was_taken() {
    let mut l = pointed(500);
    let (alice, bob, carol) = (id(ALICE), id(BOB), id(CAROL));
    // The oracle took all of the proposer's stake and awarded it to two
    // winning challengers.
    let mut shown = shows(
        ALICE,
        Backing {
            admitted: 500,
            taken: 500,
            ..Backing::default()
        },
    );
    shown.awarded.insert(bob, 300);
    shown.awarded.insert(carol, 200);

    // Before the proposer's pointing is settled the pool is empty.
    assert_eq!(
        l.apply(&bob, &Event::Collect { account: bob }, &shown),
        Err(Error("the award pool is short of this award"))
    );
    l.apply(&carol, &settle(ALICE), &shown).unwrap();
    assert_eq!(l.award_pool(), 500);
    assert_eq!(l.pointing(&alice, &source(0)).now(), 0);

    l.apply(&alice, &Event::Collect { account: bob }, &shown)
        .unwrap();
    l.apply(&carol, &Event::Collect { account: carol }, &shown)
        .unwrap();
    assert_eq!((l.free(&bob), l.free(&carol)), (300, 200));
    assert_eq!(l.award_pool(), 0);
    // An award is collected once.
    assert_eq!(
        l.apply(&bob, &Event::Collect { account: bob }, &shown),
        Err(Error("nothing to collect"))
    );
    assert_eq!(l.total(), Ok(2_000));
}

#[test]
fn an_oracle_list_that_accounts_for_too_much_is_refused() {
    let before = pointed(500);
    let over = "the oracle list accounts for more than was pointed";
    for bad in [
        // More admitted than was ever pointed.
        Backing {
            admitted: 501,
            released: 1,
            ..Backing::default()
        },
        // More released, slashed and taken than it admitted.
        Backing {
            admitted: 400,
            released: 300,
            slashed: 100,
            taken: 1,
        },
    ] {
        let mut l = before.clone();
        assert_eq!(
            l.apply(&id(ALICE), &settle(ALICE), &shows(ALICE, bad)),
            Err(Error(over))
        );
        assert_eq!(l, before);
    }

    // Each position within bounds, but an older one's release with a newer
    // one's slash would pass what was pointed: refused, nothing changes.
    let mut l = before.clone();
    let first = Backing {
        admitted: 500,
        released: 400,
        ..Backing::default()
    };
    l.apply(&id(ALICE), &settle(ALICE), &shows(ALICE, first))
        .unwrap();
    let after = l.clone();
    let contradicts = Backing {
        admitted: 500,
        released: 0,
        slashed: 200,
        taken: 0,
    };
    assert_eq!(
        l.apply(&id(ALICE), &settle(ALICE), &shows(ALICE, contradicts)),
        Err(Error(over))
    );
    assert_eq!(l, after);
}

#[test]
fn stake_pointed_under_another_specification_is_its_own_pointing() {
    let mut l = pointed(300);
    let none = Shown::default();
    let alice = id(ALICE);
    let other = Source {
        spec: [8; 32],
        ..source(0)
    };
    l.apply(&alice, &Event::Stake { amount: 100 }, &none)
        .unwrap();
    let target = Target::Source(other);
    l.apply(
        &alice,
        &Event::Point {
            target,
            amount: 100,
        },
        &none,
    )
    .unwrap();
    // What the oracle did with the source under its real specification
    // moves nothing pointed under the other.
    let shown = shows(
        ALICE,
        Backing {
            admitted: 300,
            released: 300,
            ..Backing::default()
        },
    );
    l.apply(&alice, &settle(ALICE), &shown).unwrap();
    assert_eq!(l.pointing(&alice, &source(0)).now(), 0);
    assert_eq!(
        l.pointing(&alice, &other),
        Pointing {
            pointed: 100,
            ..Pointing::default()
        }
    );
}

/// A small generator, so the test needs no dependency and repeats exactly.
struct Rng(u64);

impl Rng {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below
    }
}

/// Random events against an oracle table that moves the way an oracle list
/// may (totals only grow, never past what was pointed, awards never past
/// what was taken): the AMBA in the list never changes, whatever is accepted
/// or refused.
#[test]
fn no_event_makes_or_loses_amba() {
    for seed in 0..40 {
        let mut rng = Rng(seed);
        let people = [id(ALICE), id(BOB), id(CAROL)];
        let mut l = StakeList::genesis(people.map(|p| (p, 10_000))).unwrap();
        let mut shown = Shown::default();
        let mut taken_total = 0u64;
        let mut awarded_total = 0u64;
        let mut accepted = 0;
        for _ in 0..600 {
            let who = people[rng.next(3) as usize];
            let s = source(rng.next(2) as u32);
            let amount = rng.next(400);
            let event = match rng.next(6) {
                0 => Event::Stake { amount },
                1 => Event::Unstake { amount },
                2 => Event::Point {
                    target: Target::Source(s),
                    amount,
                },
                3 => Event::Settle {
                    account: who,
                    source: s,
                },
                4 => Event::Collect { account: who },
                _ => {
                    // The oracle list moves on: it admits some of what is
                    // pointed and frees, slashes or takes some of that.
                    let pointed = l.pointing(&who, &s).pointed;
                    let b = shown.backing.entry((who, s)).or_default();
                    b.admitted += rng.next(pointed - b.admitted + 1);
                    let mut room = b.admitted - b.released - b.slashed - b.taken;
                    for part in [&mut b.released, &mut b.slashed, &mut b.taken] {
                        let more = rng.next(room + 1);
                        *part += more;
                        room -= more;
                    }
                    taken_total = shown.backing.values().map(|b| b.taken).sum();
                    let award = rng.next(taken_total - awarded_total + 1);
                    *shown
                        .awarded
                        .entry(people[rng.next(3) as usize])
                        .or_default() += award;
                    awarded_total += award;
                    continue;
                }
            };
            let before = l.clone();
            match l.apply(&who, &event, &shown) {
                Ok(()) => accepted += 1,
                Err(_) => assert_eq!(l, before, "a rejected event changes nothing"),
            }
            assert_eq!(l.total(), Ok(30_000), "seed {seed}: {event:?}");
        }
        assert!(accepted > 100, "seed {seed}: only {accepted} events ran");
        assert!(awarded_total <= taken_total);
    }
}

// ------------------------------------------- AMBA from the credit pool and back
// `FromPool` (the pool's applied oracle_in; the batch check that backs it is
// user.rs's) and `ToPool` (back to the pool, a payout the gateway turns into
// the pool's oracle_out line). Values by hand.

#[test]
fn amba_from_the_pool_backs_a_source_and_only_that_much_goes_back() {
    use tensor_model::stake::{Lock, LockMode, PoolPayout};
    use tensor_model::user::account_id;
    let none = Shown::default();
    let (u7, u8_) = (account_id(7), account_id(8));
    let mut l = list().with_lock(Some(Lock {
        mode: LockMode::BondAndVote,
        accounts: vec![u8_],
    }));
    let genesis_total = l.total().unwrap();
    // Only a chain account's; nothing is nothing.
    assert!(l
        .apply(&id(ALICE), &Event::FromPool { amount: 5 }, &none)
        .is_err());
    assert!(l.apply(&u7, &Event::FromPool { amount: 0 }, &none).is_err());
    l.apply(&u7, &Event::FromPool { amount: 900 }, &none)
        .unwrap();
    assert_eq!(l.amba(&u7), 900);
    assert_eq!(l.total().unwrap(), genesis_total + 900);
    // Staked and pointed like any AMBA.
    l.apply(&u7, &Event::Stake { amount: 600 }, &none).unwrap();
    let target = Target::Source(source(0));
    l.apply(
        &u7,
        &Event::Point {
            target,
            amount: 400,
        },
        &none,
    )
    .unwrap();
    assert_eq!((l.amba(&u7), l.free(&u7)), (300, 200));
    assert_eq!(l.pointings_of(&u7), vec![(source(0), 400)]);
    // Back to the pool: only AMBA that is not staked (300), never a genesis account's, never past what came.
    assert_eq!(
        l.apply(&u7, &Event::ToPool { amount: 301 }, &none),
        Err(Error("not that much AMBA (unstake first)"))
    );
    assert!(l
        .apply(&id(ALICE), &Event::ToPool { amount: 1 }, &none)
        .is_err());
    l.apply(&u7, &Event::ToPool { amount: 100 }, &none).unwrap();
    l.apply(&u7, &Event::Unstake { amount: 200 }, &none)
        .unwrap();
    l.apply(&u7, &Event::ToPool { amount: 400 }, &none).unwrap();
    assert_eq!(l.amba(&u7), 0);
    assert_eq!(l.pool_moved(), (900, 500));
    assert_eq!(
        l.pool_payouts(),
        &[
            PoolPayout {
                account: 7,
                amount: 100,
                n: 100
            },
            PoolPayout {
                account: 7,
                amount: 400,
                n: 500
            }
        ]
    );
    assert_eq!(l.total().unwrap(), genesis_total + 900 - 500);
    // A locked account's AMBA never leaves; and the list never pays the pool more than it sent (400 left of 900).
    l.apply(&u8_, &Event::FromPool { amount: 10 }, &none)
        .unwrap();
    assert_eq!(
        l.apply(&u8_, &Event::ToPool { amount: 10 }, &none),
        Err(Error("locked AMBA cannot be withdrawn"))
    );
    let u9 = account_id(9);
    let mut m = l.clone();
    m.apply(&u9, &Event::FromPool { amount: 1 }, &none).unwrap();
    // u9 got 410 more some other way (here: the pool, 409 more), the list sent 910 + 410 - 500 = 820 back at most.
    m.apply(&u9, &Event::FromPool { amount: 409 }, &none)
        .unwrap();
    m.apply(&u9, &Event::ToPool { amount: 410 }, &none).unwrap();
    assert_eq!(m.pool_moved(), (1_320, 910));
    // Without the pool's AMBA a list's genesis AMBA cannot be sent: 0 came, nothing goes.
    let mut g = StakeList::genesis([(u9, 1_000)]).unwrap();
    assert_eq!(
        g.apply(&u9, &Event::ToPool { amount: 1 }, &none),
        Err(Error("more than the credit pool sent this list"))
    );
    // The pool's totals are state: two lists alike but for them differ.
    let mut x = list();
    x.apply(&u7, &Event::FromPool { amount: 2 }, &none).unwrap();
    x.apply(&u7, &Event::ToPool { amount: 1 }, &none).unwrap();
    let mut y = list();
    y.apply(&u7, &Event::FromPool { amount: 1 }, &none).unwrap();
    assert_eq!(x.amba(&u7), y.amba(&u7));
    assert_ne!(x.fingerprint_bytes(), y.fingerprint_bytes());
}
