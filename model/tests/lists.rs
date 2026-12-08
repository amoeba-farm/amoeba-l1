//! Both lists end to end, through [`Lists`] (specification §2 and §5): a
//! source backed, filled, listed and settled, and the stake given back; a
//! source the council rules against; bounced stake; old positions; time.
//!
//! After every node, accepted or refused: the staking list's AMBA total and
//! the oracle list's cash total never change, every backing balances against
//! its delegation and awards equal what was taken, and for every owner and
//! source `released + slashed + taken <= admitted <= pointed`, with the
//! staking list never having carried out more than the oracle decided.
//!
//! Every expected number here is worked out by hand from Heads' rules, as
//! the comment beside it says, and not read back from the code.
use sha2::{Digest, Sha256};
use tensor_model::lists::Lists;
use tensor_model::oracle::calls::{File, ListedMix, Reveal, Target as Ruled};
use tensor_model::oracle::records::{
    ClaimKind, ClaimStatus, ContractStatus, HeadStatus, Item, Lta, Params, Ruling, CASE_FELL,
};
use tensor_model::oracle::{Call, OracleList, PeriodStatus};
use tensor_model::stake::{Event, StakeList, Target};
use tensor_model::{Error, Id, OracleView, Res, Source, StakeView};

const DAY: u64 = 86_400;
const T0: u64 = 1_800_000_000; // 2027-01-15 08:00 UTC
const P: [u8; 32] = [9; 32];
const Q: [u8; 32] = [8; 32];
/// The quarter's end: a contract on Q1 2027 expires at 2027-04-01 00:00 UTC.
const EXPIRY: u64 = 1_806_537_600;

const OP: u8 = 1;
const ALICE: u8 = 2;
const BOB: u8 = 3;
const FETCHER: u8 = 4;
const CAROL: u8 = 5;
const DAVE: u8 = 6;
const EVE: u8 = 7;
const SEATS: [u8; 3] = [50, 51, 52];

fn id(n: u8) -> Id {
    Id([n; 32])
}

fn spec(n: u8) -> [u8; 32] {
    Sha256::digest(format!("spec {n}").as_bytes()).into()
}

fn source(product: [u8; 32], head: u32, spec_of: u8) -> Source {
    Source {
        product,
        head,
        spec: spec(spec_of),
    }
}

/// Head `n` of board P and its own specification.
fn src(n: u32) -> Source {
    source(P, n, n as u8)
}

fn params() -> Params {
    Params {
        min_delegators: 1,
        floor_post: 100,
        alpha_bps: 0,
        floor_activate: 100,
        beta_bps: 0,
        claim_bond: 10,
        challenge_bond: 10,
        challenge_window_secs: 100,
        challenge_extension_secs: 10,
        base_fill_prize: 5,
        base_update_prize: 2,
        prize_cut_bps: 1_000,
        min_settle_weight: 1,
        ..Params::default()
    }
}

struct World {
    l: Lists,
    amba: u64,
    cash: u64,
    now: u64,
}

impl World {
    fn new() -> Self {
        let stake = StakeList::genesis([(id(ALICE), 100_000), (id(BOB), 10_000)]).unwrap();
        let seats: Vec<Id> = (50..55).map(id).collect();
        let cash = [ALICE, BOB, FETCHER, CAROL, DAVE, EVE].map(|w| (id(w), 1_000_000));
        let oracle = OracleList::genesis(id(OP), &seats, cash).unwrap();
        let w = Self {
            amba: stake.total().unwrap(),
            cash: oracle.total_cash().unwrap(),
            l: Lists::genesis(stake, oracle, T0),
            now: T0,
        };
        assert_eq!((w.amba, w.cash), (110_000, 6_000_000));
        w.check();
        w
    }

    fn oracle(&self) -> &OracleList {
        self.l.oracle_now()
    }

    fn stake(&self) -> &StakeList {
        self.l.stake_now()
    }

    /// Everything that holds whatever the nodes did.
    fn check(&self) {
        let (s, o) = (self.stake(), self.oracle());
        assert_eq!(s.total().unwrap(), self.amba, "AMBA total");
        assert_eq!(o.total_cash().unwrap(), self.cash, "cash total");
        o.check_backing().unwrap();
        for ((owner, source), b) in o.backings() {
            let pointed = s.pointed(owner, source);
            assert!(b.released + b.slashed + b.taken <= b.admitted);
            assert!(b.admitted <= pointed, "admitted more than was pointed");
            let p = s.pointing(owner, source);
            assert!(p.returned <= b.released && p.slashed <= b.slashed && p.taken <= b.taken);
        }
    }

    /// A staking node reading the oracle list at `oracle_pos`.
    fn stake_at(&mut self, events: &[(u8, Event)], oracle_pos: usize) -> Res<Vec<Res<()>>> {
        let events: Vec<(Id, Event)> = events.iter().map(|(w, e)| (id(*w), *e)).collect();
        let before = (self.l.stake_pos(), self.stake().clone());
        let r = self.l.stake_node(&events, oracle_pos);
        if r.is_err() {
            assert_eq!(before, (self.l.stake_pos(), self.stake().clone()));
        }
        self.check();
        r
    }

    /// A staking node reading the oracle list's latest position.
    fn stake_try(&mut self, events: &[(u8, Event)]) -> Vec<Res<()>> {
        let pos = self.l.oracle_pos();
        self.stake_at(events, pos).unwrap()
    }

    fn stake_ok(&mut self, events: &[(u8, Event)]) {
        for r in self.stake_try(events) {
            r.unwrap();
        }
    }

    /// An oracle node at `time` reading the staking list at `stake_pos`.
    fn oracle_at(
        &mut self,
        time: u64,
        calls: &[(&[u8], Call)],
        stake_pos: usize,
    ) -> Res<Vec<Res<()>>> {
        let calls: Vec<(Vec<Id>, Call)> = calls
            .iter()
            .map(|(s, c)| (s.iter().map(|w| id(*w)).collect(), c.clone()))
            .collect();
        let before = (self.l.oracle_pos(), self.oracle().clone());
        let r = self.l.oracle_node(time, &calls, stake_pos);
        match r {
            Ok(_) => self.now = time,
            Err(_) => assert_eq!(before, (self.l.oracle_pos(), self.oracle().clone())),
        }
        self.check();
        r
    }

    /// An oracle node `secs` after the last one, reading the staking list's
    /// latest position.
    fn oracle_try(&mut self, secs: u64, calls: &[(&[u8], Call)]) -> Vec<Res<()>> {
        let (time, pos) = (self.now + secs, self.l.stake_pos());
        self.oracle_at(time, calls, pos).unwrap()
    }

    fn oracle_ok(&mut self, secs: u64, calls: &[(&[u8], Call)]) {
        for r in self.oracle_try(secs, calls) {
            r.unwrap();
        }
    }

    fn poke(&mut self, secs: u64) {
        self.oracle_ok(secs, &[(&[EVE], Call::Poke)]);
    }

    /// Board `product` with one item, its sentences, and specifications 0
    /// to 9 sealed.
    fn board(&mut self, product: [u8; 32], params: Params) {
        let mut calls = vec![(
            &[OP][..],
            Call::InitBoard {
                product,
                params,
                items: vec![Item {
                    bucket_id: [1; 32],
                    weight_bps: 10_000,
                    mix: [5_000, 3_000, 2_000],
                    basis: 1,
                }],
            },
        )];
        for c in 0..3u8 {
            let bytes = format!("sentence {c}").into_bytes();
            let sentence = Sha256::digest(&bytes).into();
            calls.push((&[OP], Call::Seal { kind: 2, bytes }));
            calls.push((
                &[OP],
                Call::SetComponent {
                    product,
                    index: c,
                    sentence,
                },
            ));
        }
        for n in 0..10u8 {
            let bytes = format!("spec {n}").into_bytes();
            calls.push((&[OP], Call::Seal { kind: 2, bytes }));
        }
        self.oracle_ok(0, &calls);
    }

    fn post(&self, product: [u8; 32], head: u32, component: u8, amount: u64) -> Call {
        Call::PostHead {
            product,
            expected_head: head,
            component,
            access_class: 0,
            amount,
            spec: spec(head as u8),
            name: format!("head {head}"),
        }
    }

    /// Board P with heads 0, 1 and 2 (one per component) posted by Alice
    /// with 1,000 each, Bob's 500 more on head 0, and each head filled at
    /// 500 and Live.
    fn three_live_heads() -> Self {
        let mut w = Self::new();
        w.board(P, params());
        let mut events = vec![(ALICE, Event::Stake { amount: 3_000 })];
        for n in 0..3 {
            let target = Target::Source(src(n));
            events.push((
                ALICE,
                Event::Point {
                    target,
                    amount: 1_000,
                },
            ));
        }
        w.stake_ok(&events);
        let posts: Vec<(&[u8], Call)> = (0..3)
            .map(|n| (&[ALICE][..], w.post(P, n, n as u8, 1_000)))
            .collect();
        w.oracle_ok(1, &posts);
        w.stake_ok(&[
            (BOB, Event::Stake { amount: 500 }),
            (
                BOB,
                Event::Point {
                    target: Target::Source(src(0)),
                    amount: 500,
                },
            ),
        ]);
        w.oracle_ok(1, &[(&[BOB], delegate(0, 500))]);
        for n in 0..3 {
            assert_eq!(w.head(n).status, HeadStatus::Active);
        }
        assert_eq!(w.head(0).delegation, 1_500);
        let fills: Vec<(u32, ClaimKind, Reveal)> = (0..3)
            .map(|n| (n, ClaimKind::Fill, reveal(500, w.now + 1, n)))
            .collect();
        w.claims(&fills);
        for n in 0..3 {
            assert_eq!(w.head(n).status, HeadStatus::Live);
            assert_eq!(w.head(n).value, 500);
        }
        w
    }

    fn head(&self, n: u32) -> tensor_model::oracle::records::Head {
        self.oracle().head(&P, n).unwrap()
    }

    /// Claims committed in one node, revealed in the next, and resolved by a
    /// node at their windows' end.
    fn claims(&mut self, claims: &[(u32, ClaimKind, Reveal)]) {
        let commits: Vec<(&[u8], Call)> = claims
            .iter()
            .map(|(head, kind, r)| {
                let seq = self.head(*head).claim_seq;
                let hash = tensor_model::oracle::calls::commitment(&P, *head, seq, &id(FETCHER), r);
                (
                    &[FETCHER][..],
                    Call::Commit {
                        product: P,
                        head: *head,
                        expected_seq: seq,
                        kind: *kind,
                        commit_hash: hash,
                        bond: 10,
                    },
                )
            })
            .collect();
        let seqs: Vec<u32> = claims
            .iter()
            .map(|(h, _, _)| self.head(*h).claim_seq)
            .collect();
        self.oracle_ok(1, &commits);
        let reveals: Vec<(&[u8], Call)> = claims
            .iter()
            .zip(&seqs)
            .map(|((head, _, r), seq)| {
                (
                    &[FETCHER][..],
                    Call::Reveal {
                        product: P,
                        head: *head,
                        seq: *seq,
                        reveal: r.clone(),
                    },
                )
            })
            .collect();
        self.oracle_ok(1, &reveals);
        self.poke(100);
        for ((head, _, _), seq) in claims.iter().zip(&seqs) {
            let c = self.oracle().claim(&P, *head, *seq).unwrap();
            assert_eq!(c.status, ClaimStatus::Stood);
        }
    }
}

fn reveal(value: u64, source_ts: u64, n: u32) -> Reveal {
    Reveal {
        value,
        source_ts,
        origin: [10 + n as u8; 32],
        lta: Lta::default(),
        salt: [7; 32],
        evidence: Default::default(),
    }
}

fn delegate(head: u32, amount: u64) -> Call {
    Call::Delegate {
        product: P,
        head,
        amount,
    }
}

fn sync(head: u32, owner: u8) -> Call {
    Call::Sync {
        product: P,
        head,
        owner: id(owner),
    }
}

fn settle(account: u8, source: Source) -> Event {
    Event::Settle {
        account: id(account),
        source,
    }
}

fn point(source: Source, amount: u64) -> Event {
    Event::Point {
        target: Target::Source(source),
        amount,
    }
}

fn file(bond: u64) -> File {
    File {
        bond,
        reason: 0,
        alternative_value: 0,
        alternative_source_ts: 0,
        evidence: Default::default(),
        reason_hash: [1; 32],
    }
}

/// The listing terms carrying the quarter's mix commitment (the
/// commodity-spec's `listing_mix_commitment`, computed here on its own).
fn terms(mixes: &[ListedMix]) -> Vec<u8> {
    terms_from(mixes, 1_798_761_600) // 2027-01-01, Q1's start
}

/// The listing terms of the quarter starting at `quarter_start`.
fn terms_from(mixes: &[ListedMix], quarter_start: u64) -> Vec<u8> {
    let mut h = Sha256::new();
    h.update(b"amoeba-oracle-listing-mix-v1\n");
    h.update(P);
    h.update(quarter_start.to_le_bytes());
    h.update([1]);
    h.update([1; 32]);
    for share in mixes[0].mix {
        h.update(share.to_le_bytes());
    }
    h.update([mixes[0].basis]);
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    format!("{{\"mixCommitment\":\"{hex}\"}}").into_bytes()
}

/// (a) Stake, point, post, more delegation, fill, Live, list a contract,
/// update, settle it; undelegate, cool down, sync, and the staking list gives
/// the stake back.
#[test]
fn a_source_is_backed_settles_a_contract_and_gives_its_stake_back() {
    let mut w = World::three_live_heads();
    // Alice's 3,000 and Bob's 500 are pointed and admitted.
    assert_eq!(w.stake().free(&id(ALICE)), 0);
    assert_eq!(w.oracle().backing(&id(BOB), &src(0)).admitted, 500);

    // The operator lists the Q1 2027 contract.
    let mixes = vec![ListedMix {
        mix: [5_000, 3_000, 2_000],
        basis: 1,
    }];
    let terms = terms(&mixes);
    let terms_hash: [u8; 32] = Sha256::digest(&terms).into();
    w.oracle_ok(
        1,
        &[
            (
                &[OP],
                Call::CreateQuarterPeriod {
                    product: P,
                    planned_listing_ts: w.now + 1,
                    expiry_ts: EXPIRY,
                },
            ),
            (
                &[OP],
                Call::Seal {
                    kind: 2,
                    bytes: terms,
                },
            ),
            (
                &[OP],
                Call::ListContract {
                    product: P,
                    expiry_ts: EXPIRY,
                    base: 1_000_000,
                    target: 1,
                    terms: terms_hash,
                    mixes,
                },
            ),
        ],
    );
    assert_eq!(
        w.oracle().period(&P, EXPIRY).unwrap().status,
        PeriodStatus::Live
    );

    // Every head updates to 600: +20% on each of its three channels.
    let updates: Vec<(u32, ClaimKind, Reveal)> = (0..3)
        .map(|n| (n, ClaimKind::Update, reveal(600, w.now + 1, n)))
        .collect();
    w.claims(&updates);
    assert_eq!(w.head(0).value, 600);

    // Strictly after the cutoff K (expiry plus the 100 s window) the agenda
    // settles it. +20% on every channel blends to +20% whatever the mix:
    // 1,000,000 × 1.2.
    let k = EXPIRY + 100;
    w.poke(k + 1 - w.now);
    let period = w.oracle().period(&P, EXPIRY).unwrap();
    assert_eq!(period.status, PeriodStatus::Settled);
    assert_eq!(period.settlement_value, 1_200_000);
    let contract = w.oracle().contract(&P, EXPIRY).unwrap();
    assert_eq!(contract.status, ContractStatus::Settled);
    assert_eq!(contract.index_change_ppm, 200_000);

    // Bob leaves head 0: 500 cools down for 14 days (the default).
    w.oracle_ok(
        1,
        &[(
            &[BOB],
            Call::Undelegate {
                product: P,
                head: 0,
                amount: 500,
            },
        )],
    );
    // Before the cooldown ends nothing is released, and there is nothing
    // for the staking list to return.
    w.oracle_ok(DAY, &[(&[EVE], sync(0, BOB))]);
    assert_eq!(w.oracle().backing(&id(BOB), &src(0)).released, 0);
    let r = w.stake_try(&[(EVE, settle(BOB, src(0)))]);
    assert_eq!(r, vec![Err(Error("nothing to settle"))]);
    w.oracle_ok(13 * DAY - 1, &[(&[EVE], sync(0, BOB))]);
    assert_eq!(w.oracle().backing(&id(BOB), &src(0)).released, 0);
    // At its end the contract has settled, nothing is exposed: all 500 is
    // released.
    w.oracle_ok(1, &[(&[EVE], sync(0, BOB))]);
    let b = w.oracle().backing(&id(BOB), &src(0));
    assert_eq!(
        (b.admitted, b.released, b.slashed, b.taken),
        (500, 500, 0, 0)
    );
    assert!(w.oracle().delegation(&P, 0, &id(BOB)).is_none(), "closed");
    // Anyone settles Bob's pointing; he unstakes and has all his AMBA.
    w.stake_ok(&[
        (EVE, settle(BOB, src(0))),
        (BOB, Event::Unstake { amount: 500 }),
    ]);
    assert_eq!(w.stake().amba(&id(BOB)), 10_000);
    assert_eq!(w.stake().pointing(&id(BOB), &src(0)).now(), 0);
}

fn challenge(head: u32, bond: u64) -> Call {
    Call::ChallengeSource {
        product: P,
        head,
        file: file(bond),
    }
}

fn rule(head: u32, challenger: u8, ruling: Ruling) -> Call {
    Call::Rule {
        product: P,
        head,
        target: Ruled::Source,
        challenger: id(challenger),
        ruling,
        expected_epoch: 1,
    }
}

/// (b) The council rules against source 0. Its proposer's stake is taken
/// for the winners, its other delegator is slashed and that AMBA is held for
/// good; the winners collect exactly their awards, and not before the
/// proposer's pointing is settled.
#[test]
fn a_fallen_source_slashes_holds_and_pays_the_winners_what_was_taken() {
    let mut w = World::three_live_heads();
    w.oracle_ok(
        1,
        &[
            (&[CAROL], challenge(0, 10)),
            (&[DAVE], challenge(0, 30)),
            (&[EVE], challenge(0, 10)),
        ],
    );
    let opened = w.now;
    w.oracle_ok(
        1,
        &[
            (&SEATS, rule(0, CAROL, Ruling::Won)),
            (&SEATS, rule(0, DAVE, Ruling::Won)),
            (&SEATS, rule(0, EVE, Ruling::Lost)),
        ],
    );
    // The case resolves at its window's end (100 s after it opened).
    w.poke(opened + 100 - w.now);
    let head = w.head(0);
    assert_eq!(head.case.status, CASE_FELL);
    assert_eq!(head.strikes.len(), 1);
    // proposer_slash_bps is 10,000 (the default): all of Alice's 1,000 is
    // taken, shared by the winning bonds 10 : 30.
    assert_eq!(head.case.proposer_slashed, 1_000);
    let paid: Vec<u64> = head.case.challenges.iter().map(|c| c.paid_amba).collect();
    assert_eq!(paid, [250, 750, 0]);
    let o = w.oracle();
    let alice = o.backing(&id(ALICE), &src(0));
    assert_eq!(
        (alice.admitted, alice.taken, alice.slashed),
        (1_000, 1_000, 0)
    );
    assert_eq!((o.awarded(&id(CAROL)), o.awarded(&id(DAVE))), (250, 750));
    // Cash: the winners' bonds came back, Eve's losing 10 is held.
    assert_eq!(
        (o.cash(&id(CAROL)), o.cash(&id(DAVE))),
        (1_000_000, 1_000_000)
    );
    assert_eq!((o.cash(&id(EVE)), o.cash_held()), (999_990, 10));

    // No winner collects before the proposer's pointing is settled.
    let r = w.stake_try(&[(CAROL, Event::Collect { account: id(CAROL) })]);
    assert_eq!(r, vec![Err(Error("the award pool is short of this award"))]);

    // Bob's next sync applies the strike: 10% (the default rate) of his 500.
    w.oracle_ok(1, &[(&[EVE], sync(0, BOB))]);
    let bob = w.oracle().backing(&id(BOB), &src(0));
    assert_eq!((bob.slashed, bob.released, bob.taken), (50, 0, 0));
    assert_eq!(
        w.oracle().delegation(&P, 0, &id(BOB)).unwrap().weight(),
        450
    );

    w.stake_ok(&[
        (EVE, settle(ALICE, src(0))),
        (EVE, settle(BOB, src(0))),
        (EVE, Event::Collect { account: id(CAROL) }),
        (EVE, Event::Collect { account: id(DAVE) }),
    ]);
    let s = w.stake();
    assert_eq!((s.free(&id(CAROL)), s.free(&id(DAVE))), (250, 750));
    assert_eq!(
        (s.collected(&id(CAROL)), s.award_pool(), s.held()),
        (250, 0, 50)
    );
    assert_eq!(s.pointing(&id(ALICE), &src(0)).now(), 0);
    let r = w.stake_try(&[
        (EVE, Event::Collect { account: id(CAROL) }),
        (EVE, settle(BOB, src(0))),
    ]);
    assert_eq!(
        r,
        vec![
            Err(Error("nothing to collect")),
            Err(Error("nothing to settle"))
        ]
    );

    // Bob takes the rest out: 450 back, the 50 stays held for good.
    w.oracle_ok(
        1,
        &[(
            &[BOB],
            Call::Undelegate {
                product: P,
                head: 0,
                amount: 450,
            },
        )],
    );
    w.oracle_ok(14 * DAY, &[(&[EVE], sync(0, BOB))]);
    w.stake_ok(&[
        (EVE, settle(BOB, src(0))),
        (BOB, Event::Unstake { amount: 450 }),
    ]);
    let s = w.stake();
    assert_eq!(
        (s.amba(&id(BOB)), s.free(&id(BOB)), s.held()),
        (9_950, 0, 50)
    );
    let r = w.stake_try(&[(BOB, Event::Unstake { amount: 1 })]);
    assert_eq!(r, vec![Err(Error("not that much free stake"))]);
    assert_eq!(w.stake().held(), 50);
}

/// (c) Bounce, in each of its three cases, and bounced stake is never
/// admitted later.
#[test]
fn bounce_gives_back_stake_no_head_takes_and_never_admits_it_later() {
    let mut w = World::three_live_heads();

    // 1. No such head: board P has heads 0 to 2, and Alice points at head 3.
    w.stake_ok(&[
        (ALICE, Event::Stake { amount: 2_000 }),
        (ALICE, point(src(3), 1_000)),
    ]);
    let bounce = |head: u32, spec_of: u8, amount: u64| Call::Bounce {
        product: P,
        head,
        spec: spec(spec_of),
        amount,
    };
    let r = w.oracle_try(
        1,
        &[
            (&[ALICE], bounce(3, 3, 1_001)),
            (&[ALICE], bounce(3, 3, 1_000)),
        ],
    );
    assert_eq!(
        r,
        vec![Err(Error("not that much stake pointed there")), Ok(())]
    );
    w.stake_ok(&[(EVE, settle(ALICE, src(3)))]);
    assert_eq!(w.stake().free(&id(ALICE)), 2_000);
    // Head 3 is posted now with that very specification: the bounced 1,000
    // cannot back it; only what is pointed afresh can.
    let post = w.post(P, 3, 0, 1_000);
    let r = w.oracle_try(1, &[(&[ALICE], post.clone())]);
    assert_eq!(r, vec![Err(Error("not enough stake to post"))]);
    w.stake_ok(&[(ALICE, point(src(3), 1_000))]);
    w.oracle_ok(1, &[(&[ALICE], post)]);
    let b = w.oracle().backing(&id(ALICE), &src(3));
    assert_eq!((b.admitted, b.released), (2_000, 1_000));

    // 2. Another specification: Bob points at head 0 under spec 9.
    w.stake_ok(&[
        (BOB, Event::Stake { amount: 200 }),
        (BOB, point(source(P, 0, 9), 200)),
    ]);
    let r = w.oracle_try(
        1,
        &[
            (&[BOB], delegate(0, 200)),
            (&[BOB], bounce(0, 0, 200)),
            (&[BOB], bounce(0, 9, 200)),
        ],
    );
    assert_eq!(
        r,
        vec![
            Err(Error("not that much stake pointed at the head")),
            Err(Error("the head takes that stake as backing")),
            Ok(())
        ]
    );
    w.stake_ok(&[(EVE, settle(BOB, source(P, 0, 9)))]);
    assert_eq!(w.stake().free(&id(BOB)), 200);

    // 3. A head that takes no delegation: on board Q a 1,000 post stays Open
    // (activation needs 10,000) and expires 14 days on (the default TTL).
    w.board(
        Q,
        Params {
            floor_activate: 10_000,
            ..params()
        },
    );
    w.stake_ok(&[
        (ALICE, point(source(Q, 0, 0), 1_000)),
        (BOB, point(source(Q, 0, 0), 200)),
    ]);
    let post = w.post(Q, 0, 0, 1_000);
    w.oracle_ok(1, &[(&[ALICE], post)]);
    let posted = w.now;
    let bounce_q = Call::Bounce {
        product: Q,
        head: 0,
        spec: spec(0),
        amount: 200,
    };
    let r = w.oracle_try(1, &[(&[BOB], bounce_q.clone())]);
    assert_eq!(r, vec![Err(Error("the head takes that stake as backing"))]);
    w.poke(posted + 14 * DAY - w.now);
    let q0 = w.oracle().head(&Q, 0).unwrap();
    assert_eq!(q0.status, HeadStatus::Expired);
    let delegate_q = Call::Delegate {
        product: Q,
        head: 0,
        amount: 200,
    };
    let r = w.oracle_try(1, &[(&[BOB], delegate_q), (&[BOB], bounce_q.clone())]);
    assert_eq!(r, vec![Err(Error("the head takes no delegation")), Ok(())]);
    let r = w.oracle_try(1, &[(&[BOB], bounce_q)]);
    assert_eq!(r, vec![Err(Error("not that much stake pointed there"))]);
    w.stake_ok(&[(EVE, settle(BOB, source(Q, 0, 0)))]);
    assert_eq!(w.stake().free(&id(BOB)), 200);
}

/// (d) An event reading an old position of the other list does less and
/// never counts anything twice; naming an earlier position than one already
/// named refuses the node.
#[test]
fn old_positions_do_less_and_earlier_ones_are_refused() {
    let mut w = World::three_live_heads();
    // Bob points 300 more at head 0, in two steps.
    w.stake_ok(&[
        (BOB, Event::Stake { amount: 300 }),
        (BOB, point(src(0), 100)),
    ]);
    let s1 = w.l.stake_pos();
    w.stake_ok(&[(BOB, point(src(0), 200))]);
    let s2 = w.l.stake_pos();
    // Read at s1, only 100 more is there.
    let t = w.now + 1;
    let r = w
        .oracle_at(
            t,
            &[(&[BOB], delegate(0, 101)), (&[BOB], delegate(0, 100))],
            s1,
        )
        .unwrap();
    assert_eq!(
        r,
        vec![
            Err(Error("not that much stake pointed at the head")),
            Ok(())
        ]
    );
    // s1 again: nothing left there to admit, the 100 is not counted twice.
    let r = w.oracle_at(t, &[(&[BOB], delegate(0, 1))], s1).unwrap();
    assert_eq!(
        r,
        vec![Err(Error("not that much stake pointed at the head"))]
    );
    // s2 has the rest; then s1 may not be named again.
    let r = w.oracle_at(t, &[(&[BOB], delegate(0, 200))], s2).unwrap();
    assert_eq!(r, vec![Ok(())]);
    assert_eq!(
        w.oracle_at(t, &[(&[EVE], Call::Poke)], s1),
        Err(Error("an earlier staking position than one already named"))
    );
    assert_eq!(w.oracle().backing(&id(BOB), &src(0)).admitted, 800);

    // Bob leaves 800; once released, a Settle reading a position before the
    // release does nothing, one after it returns all of it, once.
    w.oracle_ok(
        1,
        &[(
            &[BOB],
            Call::Undelegate {
                product: P,
                head: 0,
                amount: 800,
            },
        )],
    );
    let before = w.l.oracle_pos();
    w.oracle_ok(14 * DAY, &[(&[EVE], sync(0, BOB))]);
    let after = w.l.oracle_pos();
    assert_eq!(w.oracle().backing(&id(BOB), &src(0)).released, 800);
    let r = w.stake_at(&[(EVE, settle(BOB, src(0)))], before).unwrap();
    assert_eq!(r, vec![Err(Error("nothing to settle"))]);
    let r = w
        .stake_at(
            &[(EVE, settle(BOB, src(0))), (EVE, settle(BOB, src(0)))],
            after,
        )
        .unwrap();
    assert_eq!(r, vec![Ok(()), Err(Error("nothing to settle"))]);
    assert_eq!(w.stake().free(&id(BOB)), 800);
    let pos = w.l.stake_pos();
    assert_eq!(
        w.stake_at(&[(EVE, settle(BOB, src(0)))], before),
        Err(Error("an earlier oracle position than one already named"))
    );
    // Positions that do not exist, and empty nodes, are refused.
    assert_eq!(
        w.stake_at(&[(EVE, settle(BOB, src(0)))], after + 1),
        Err(Error("no such oracle position"))
    );
    assert_eq!(w.stake_at(&[], after), Err(Error("an empty node")));
    let t = w.now;
    assert_eq!(
        w.oracle_at(t, &[(&[EVE], Call::Poke)], pos + 1),
        Err(Error("no such staking position"))
    );
    assert_eq!(w.oracle_at(t, &[], pos), Err(Error("an empty node")));
    assert_eq!(w.l.stake_pos(), pos, "refused nodes add no position");
}

/// (e) Oracle time never goes back; a node at a later time does what fell
/// due before its own calls, so a Poke alone moves things on.
#[test]
fn time_never_goes_back_and_due_things_happen_first() {
    let mut w = World::three_live_heads();
    let (t, pos) = (w.now, w.l.stake_pos());
    assert_eq!(
        w.oracle_at(t - 1, &[(&[EVE], Call::Poke)], pos),
        Err(Error("a node earlier than its parent"))
    );
    // The same second is allowed.
    w.oracle_at(t, &[(&[EVE], Call::Poke)], pos).unwrap();

    // A fill on head 3 of board P: its claim resolves at its window's end.
    w.stake_ok(&[
        (ALICE, Event::Stake { amount: 1_000 }),
        (ALICE, point(src(3), 1_000)),
    ]);
    let post = w.post(P, 3, 0, 1_000);
    w.oracle_ok(1, &[(&[ALICE], post)]);
    let fill = reveal(500, w.now + 1, 3);
    let seq = w.head(3).claim_seq;
    let hash = tensor_model::oracle::calls::commitment(&P, 3, seq, &id(FETCHER), &fill);
    w.oracle_ok(
        1,
        &[(
            &[FETCHER],
            Call::Commit {
                product: P,
                head: 3,
                expected_seq: seq,
                kind: ClaimKind::Fill,
                commit_hash: hash,
                bond: 10,
            },
        )],
    );
    w.oracle_ok(
        1,
        &[(
            &[FETCHER],
            Call::Reveal {
                product: P,
                head: 3,
                seq,
                reveal: fill,
            },
        )],
    );
    let end = w.oracle().claim(&P, 3, seq).unwrap().window_end_ts;
    // One second short of the window's end, a Poke changes nothing due.
    w.poke(end - 1 - w.now);
    assert_eq!(w.head(3).status, HeadStatus::Active);
    // At its end, a node whose own call needs the head Live: the agenda made
    // it Live first, so its update commits in the same node.
    let update = reveal(510, end, 3);
    let hash = tensor_model::oracle::calls::commitment(&P, 3, seq + 1, &id(FETCHER), &update);
    w.oracle_ok(
        1,
        &[(
            &[FETCHER],
            Call::Commit {
                product: P,
                head: 3,
                expected_seq: seq + 1,
                kind: ClaimKind::Update,
                commit_hash: hash,
                bond: 10,
            },
        )],
    );
    assert_eq!(w.head(3).status, HeadStatus::Live);
    assert_eq!(
        w.oracle().claim(&P, 3, seq).unwrap().status,
        ClaimStatus::Stood
    );
}

/// Lists the contract (mix 50/30/20) on `P` of the quarter that starts at
/// `quarter_start` and expires at `expiry`.
fn list_contract(w: &mut World, quarter_start: u64, expiry: u64) {
    let mixes = vec![ListedMix {
        mix: [5_000, 3_000, 2_000],
        basis: 1,
    }];
    let terms = terms_from(&mixes, quarter_start);
    let terms_hash: [u8; 32] = Sha256::digest(&terms).into();
    w.oracle_ok(
        1,
        &[
            (
                &[OP],
                Call::CreateQuarterPeriod {
                    product: P,
                    planned_listing_ts: w.now + 1,
                    expiry_ts: expiry,
                },
            ),
            (
                &[OP],
                Call::Seal {
                    kind: 2,
                    bytes: terms,
                },
            ),
            (
                &[OP],
                Call::ListContract {
                    product: P,
                    expiry_ts: expiry,
                    base: 1_000_000,
                    target: 1,
                    terms: terms_hash,
                    mixes,
                },
            ),
        ],
    );
}

/// Settlement (`tensor/release/docs/markets.md`, "Settlement"): a market settles on the
/// value the oracle formed over its settlement window, the last seven days
/// before expiry, and an import carrying the last print instead is refused.
#[test]
fn a_market_settles_on_the_window_value_not_the_last_print() {
    use tensor_model::settle::{check_settle, CouncilValues, Market, Terms, ValueSource};
    let mut w = World::three_live_heads();
    list_contract(&mut w, 1_798_761_600, EXPIRY);
    // Every head at 600 (+20%) long before the window.
    let updates: Vec<(u32, ClaimKind, Reveal)> = (0..3)
        .map(|n| (n, ClaimKind::Update, reveal(600, w.now + 1, n)))
        .collect();
    w.claims(&updates);
    // 1,000 s before expiry every head prints 900 (+80%). Of the five sample
    // instants in the window (1.4, 2.8, 4.2, 5.6 and 7 days in), only the
    // last, at the expiry, sees it: each source's level is the median of
    // 600, 600, 600, 600, 900 = 600.
    w.poke(EXPIRY - 1_000 - w.now);
    let late: Vec<(u32, ClaimKind, Reveal)> = (0..3)
        .map(|n| (n, ClaimKind::Update, reveal(900, w.now + 1, n)))
        .collect();
    w.claims(&late);
    assert_eq!(w.head(0).value, 900, "the last print");
    w.poke(EXPIRY + 101 - w.now);
    let period = w.oracle().period(&P, EXPIRY).unwrap();
    assert_eq!(period.status, PeriodStatus::Settled);
    // +20% on every channel: 1,000,000 × 1.2, not the last print's × 1.8.
    assert_eq!(period.settlement_value, 1_200_000);

    let terms = Terms {
        value_decimals: period.value_decimals,
        ..Terms::derived(P, EXPIRY)
    };
    let m = Market::new(terms).unwrap();
    let n = w.l.oracle_pos() as u64;
    let none = CouncilValues::default();
    assert_eq!(
        check_settle(&m, &w.l, &none, n, 1_200_000, ValueSource::Oracle),
        Ok(())
    );
    for not_the_window in [1_800_000, 1_200_001] {
        assert_eq!(
            check_settle(&m, &w.l, &none, n, not_the_window, ValueSource::Oracle),
            Err(Error("not the value the oracle list holds"))
        );
    }
}

/// The settlement window is seven calendar
/// days, not business days. On a Sunday expiry Heads' five
/// business days would freeze 6 days before it, and its freeze window would
/// start 13 days before; the L1 freezes 7 days before and starts the freeze
/// window 14 days before.
#[test]
fn the_freeze_and_its_window_are_seven_calendar_days_each() {
    const SUNDAY: u64 = 1_853_971_200; // 2028-10-01 00:00 UTC
    let mut w = World::three_live_heads();
    list_contract(&mut w, 1_846_022_400, SUNDAY); // Q3 2028 from 1 July
    let contract = w.oracle().contract(&P, SUNDAY).unwrap();
    assert_eq!(contract.freeze_ts, SUNDAY - 7 * DAY);
    let slot = &w.oracle().board(&P).unwrap().slots[usize::from(contract.slot)];
    assert_eq!(slot.freeze_ts, SUNDAY - 7 * DAY);
    assert_eq!(slot.freeze_window_ts, SUNDAY - 14 * DAY);
}

/// The oracle integration's fixture (`tensor/release/docs/oracle.md`,
/// `kernels/protocol/settle_chain_selftest.cu`): the value its market settles
/// on, formed by the oracle over the seven-day settlement window as in the
/// test above, checked as a validator checks an import row, and the
/// rulebook's settled rows for the fixture's pre-settlement table. Writes
/// `vectors/oracle-int-v1.txt` with `ORACLE_INT_VECTORS_WRITE=1`; otherwise
/// fails on any byte that differs from it.
#[test]
fn the_oracle_integration_vectors_are_what_the_rulebook_gives() {
    use tensor_model::settle::{
        check_close, check_settle, settled_bytes, settled_leaves, tree, CouncilValues, Market,
        Phase, Row, Terms, ValueSource, ACCOUNTS,
    };
    let mut w = World::three_live_heads();
    list_contract(&mut w, 1_798_761_600, EXPIRY);
    let updates: Vec<(u32, ClaimKind, Reveal)> = (0..3)
        .map(|n| (n, ClaimKind::Update, reveal(600, w.now + 1, n)))
        .collect();
    w.claims(&updates);
    w.poke(EXPIRY - 1_000 - w.now);
    let late: Vec<(u32, ClaimKind, Reveal)> = (0..3)
        .map(|n| (n, ClaimKind::Update, reveal(900, w.now + 1, n)))
        .collect();
    w.claims(&late);
    w.poke(EXPIRY + 101 - w.now);
    let period = w.oracle().period(&P, EXPIRY).unwrap();
    assert_eq!(period.status, PeriodStatus::Settled);
    let value = period.settlement_value;
    // The fixture's grid: tick t stands for 700,000 + 1,000 t; one tick is 1,000 fine units.
    let terms = Terms {
        value_decimals: period.value_decimals,
        lo_value: 700_000,
        value_per_tick: 1_000,
        k: 1_000,
        ..Terms::derived(P, EXPIRY)
    };
    // The fixture's table before the close: account 0 (the slot's owner) bought
    // 2 at 503 and sold 1 at 509; account 1 the other side.
    let mut rows = vec![Row::default(); ACCOUNTS];
    rows[0] = Row {
        net_lots: 1,
        cash_ticks: -497,
    };
    rows[1] = Row {
        net_lots: -1,
        cash_ticks: 497,
    };
    let mut m = Market::with_state(terms, rows.clone(), vec![]).unwrap();
    let n = w.l.oracle_pos() as u64;
    let none = CouncilValues::default();
    assert_eq!(check_close(&m, &w.l, n), Ok(()));
    assert_eq!(m.close(n).reason, 0);
    assert_eq!(
        check_settle(&m, &w.l, &none, n, value, ValueSource::Oracle),
        Ok(())
    );
    let out = m.settle(n, value, ValueSource::Oracle);
    assert_eq!(out.reason, 0);
    assert!(matches!(m.phase, Phase::Final(_)));
    let settled = m.settled().to_vec();
    assert_eq!(
        settled.iter().sum::<i128>(),
        0,
        "the ledger balances to the unit"
    );
    let s = terms.per_lot(value);
    let mut text = String::from(
        "# Oracle integration vectors v1: tensor/release/docs/oracle.md.\n\
         # Generated by model/tests/lists.rs; a test fails on any change.\n",
    );
    text += &format!(
        "terms lo_value={} value_per_tick={} k={} value_decimals={}\n",
        terms.lo_value, terms.value_per_tick, terms.k, terms.value_decimals
    );
    text += &format!("import n={n} value={value} source=0\n");
    text += &format!("s {s}\n");
    for a in 0..2 {
        text += &format!(
            "row {a} net_lots={} cash_ticks={} settled={} bytes={}\n",
            rows[a].net_lots,
            rows[a].cash_ticks,
            settled[a],
            hex(&settled_bytes(settled[a]))
        );
    }
    text += &format!("tree {}\n", hex(&tree(&settled_leaves(&settled))));
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("vectors/oracle-int-v1.txt");
    if std::env::var_os("ORACLE_INT_VECTORS_WRITE").is_some() {
        std::fs::write(&path, &text).unwrap();
    }
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
