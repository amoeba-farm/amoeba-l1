//! The oracle service, the fake feed and the stakers' council
//! (`tensor/release/docs/oracle.md`).
//!
//! The feed's log runs through the rules: sources commit and reveal, a
//! rogue print is challenged and ruled by the stakers, the contract is
//! listed by the calendar with no operator, and the market settles on the
//! oracle's 7-day window value or on the stakers' fallback. Four services
//! given one log write the same rows; another or a reordered log gives
//! other rows.
use tensor_model::feed::{self, account, ramx, Config, Scenario};
use tensor_model::oracle::calls::Decision;
use tensor_model::oracle::records::{ClaimStatus, Ruling};
use tensor_model::oracle::stakers::{next_quarter, Outcome, Subject};
use tensor_model::oracle::{Call, PeriodStatus};
use tensor_model::service::{Entry, Log, Row, Service, OP_ORACLE_PRICE};
use tensor_model::settle::{
    check_close, check_settle, CouncilValues, Market, Terms, ValueSource, OP_CLOSE, OP_SETTLE,
};
use tensor_model::stake::Event;
use tensor_model::validators::validator_id;
use tensor_model::{Error, Id};

fn roots() -> Vec<[u8; 897]> {
    (0..4).map(feed::stand_in_root).collect()
}

fn log(scenario: Scenario) -> Log {
    feed::test_log(&Config::new(7, scenario, roots())).unwrap()
}

fn of(s: &Service, op: u8) -> Vec<Row> {
    s.rows.iter().filter(|r| r.op == op).copied().collect()
}

fn expiry() -> u64 {
    next_quarter(feed::T0)
}

/// The oracle scenario end to end, every number read against the lists.
#[test]
fn the_market_settles_on_the_oracles_window_value() {
    let l = log(Scenario::Oracle);
    let s = Service::run(&l).unwrap();
    assert!(s.refused.is_empty(), "{:?}", s.refused);
    let oracle = s.lists.oracle_now();
    // Listed by the calendar: no operator signed anything.
    let period = oracle.period(&ramx(), expiry()).unwrap();
    assert_eq!(period.status, PeriodStatus::Settled);
    let contract = oracle.contract(&ramx(), expiry()).unwrap();
    assert_eq!(contract.base, feed::BASE);
    assert_eq!(contract.listed.len(), 3);

    // One close, at the first position at or after expiry.
    let close = of(&s, OP_CLOSE);
    assert_eq!(close.len(), 1);
    let n = close[0].n as usize;
    assert!(s.lists.oracle_time_at(n).unwrap() >= expiry());
    assert!(s.lists.oracle_time_at(n - 1).unwrap() < expiry());
    // One settle, on the period's settled value, which a validator's check
    // against its own lists accepts there.
    let settle = of(&s, OP_SETTLE);
    assert_eq!(settle.len(), 1);
    assert_eq!(
        (settle[0].value, settle[0].source),
        (period.settlement_value, 0)
    );
    let terms = Terms {
        value_decimals: period.value_decimals,
        lo_value: feed::LO_VALUE,
        value_per_tick: feed::VALUE_PER_TICK,
        k: feed::K,
        ..Terms::derived(ramx(), expiry())
    };
    let m = Market::new(terms).unwrap();
    assert_eq!(check_close(&m, &s.lists, close[0].n), Ok(()));
    let none = CouncilValues::default();
    assert_eq!(
        check_settle(
            &m,
            &s.lists,
            &none,
            settle[0].n,
            settle[0].value,
            ValueSource::Oracle
        ),
        Ok(())
    );
    // Price rows: each a change, in position order, all before the close.
    let prices = of(&s, OP_ORACLE_PRICE);
    assert!(prices.len() > 20);
    assert!(prices
        .windows(2)
        .all(|w| w[0].value != w[1].value && w[0].n < w[1].n));
    assert!(prices.iter().all(|r| r.n < close[0].n));
    // The rows' bytes are the runner's (`struct.pack('<IBBxxQQ')`).
    let b = settle[0].bytes();
    assert_eq!(&b[0..4], &7u32.to_le_bytes());
    assert_eq!((b[4], b[5], &b[6..8]), (OP_SETTLE, 0, &[0u8, 0][..]));
    assert_eq!(&b[8..16], &settle[0].n.to_le_bytes());
    assert_eq!(&b[16..24], &settle[0].value.to_le_bytes());
    assert!(b[24..].iter().all(|x| *x == 0));
    // Under agreed node time (TC_NODE_TIME): the same 64 bytes, then posted_ms
    // and due_ms appended (settle::RingRow's 80 bytes; its 40 spare bytes kept).
    let t = close[0].bytes_timed(1_700_000_000_123, 1_798_761_600_000);
    assert_eq!(&t[..64], &close[0].bytes()[..]);
    assert_eq!(&t[64..72], &1_700_000_000_123u64.to_le_bytes());
    assert_eq!(&t[72..80], &1_798_761_600_000u64.to_le_bytes());
}

/// The rogue print (three times the level) was challenged; the stakers
/// voted and the ruling, applied at the case's close, made the claim fall:
/// its value was never the head's.
#[test]
fn the_rogue_print_falls_by_the_stakers_ruling() {
    let s = Service::run(&log(Scenario::Oracle)).unwrap();
    let oracle = s.lists.oracle_now();
    let st = oracle.stakers().unwrap();
    let rulings: Vec<_> = st
        .cases
        .values()
        .filter(|c| matches!(c.subject, Subject::Ruling { .. }))
        .collect();
    assert_eq!(rulings.len(), 1);
    assert_eq!(rulings[0].outcome, Some(Outcome::Yes));
    let Subject::Ruling { head, target, .. } = rulings[0].subject else {
        unreachable!()
    };
    let tensor_model::oracle::calls::Target::Claim(seq) = target else {
        panic!()
    };
    let claim = oracle.claim(&ramx(), head, seq).unwrap();
    assert_eq!(claim.status, ClaimStatus::Fell);
    assert_eq!(claim.challenges[0].ruling, Ruling::Won);
    assert_eq!(
        claim.challenges[0].ruled_ts, rulings[0].close,
        "ruled at the close"
    );
    let others = oracle.head(&ramx(), 0).unwrap().value;
    assert!(claim.value > 2 * others, "the rogue value");
}

/// The fallback scenario: the stakers' value case, decided an hour after
/// expiry, before the oracle's cutoff (two hours): the stake-weighted median
/// of 1,012,345 (10M), 1,012,345 (10M) and 1,500,000 (600,000) is 1,012,345.
/// The oracle settles later; no second settle row.
#[test]
fn the_stakers_fallback_value_settles_when_it_comes_first() {
    let s = Service::run(&log(Scenario::Fallback)).unwrap();
    assert!(s.refused.is_empty(), "{:?}", s.refused);
    let settle = of(&s, OP_SETTLE);
    assert_eq!(settle.len(), 1);
    assert_eq!((settle[0].value, settle[0].source), (1_012_345, 1));
    let oracle = s.lists.oracle_now();
    assert_eq!(
        oracle.fallback_value(&ramx(), expiry()).map(|v| v.0),
        Some(1_012_345)
    );
    assert_eq!(
        oracle.period(&ramx(), expiry()).unwrap().status,
        PeriodStatus::Settled
    );
    assert!(s.lists.oracle_time_at(settle[0].n as usize).unwrap() >= expiry() + 1 + 3_600);
}

/// Four services given one log, entry by entry, write the same rows, byte
/// for byte; a log through its bytes too.
#[test]
fn four_services_one_log_the_same_rows() {
    let l = Log::from_bytes(&log(Scenario::Oracle).to_bytes()).unwrap();
    let mut services: Vec<Service> = (0..4).map(|_| Service::new(&l.genesis).unwrap()).collect();
    for e in &l.entries {
        let rows: Vec<Vec<Row>> = services.iter_mut().map(|s| s.apply(e).unwrap()).collect();
        assert!(rows.iter().all(|r| *r == rows[0]));
    }
    let bytes = services[0].row_bytes();
    assert!(services.iter().all(|s| s.row_bytes() == bytes));
    assert_eq!(bytes.len(), 64 * services[0].rows.len());
}

/// Under agreed node time the ring row is 80 bytes: the same 64, then
/// posted_ms and due_ms (a close: its market's expiry × 1000; else 0;
/// one form since the merged tree).
#[test]
fn timed_rows_keep_the_64_bytes_and_add_posted_and_due() {
    let l = log(Scenario::Oracle);
    let s = Service::run(&l).unwrap();
    let plain = s.row_bytes();
    let timed = s.row_bytes_timed(1_800_000_000_123);
    assert_eq!(timed.len(), 80 * s.rows.len());
    for (i, row) in timed.chunks(80).enumerate() {
        assert_eq!(&row[..64], &plain[64 * i..64 * (i + 1)]);
        assert_eq!(
            u64::from_le_bytes(row[64..72].try_into().unwrap()),
            1_800_000_000_123
        );
        let r = &s.rows[i];
        let due = if r.op == OP_CLOSE {
            let m = l.genesis.markets.iter().find(|m| m.market == r.market);
            m.unwrap().expiry * 1000
        } else {
            0
        };
        assert_eq!(u64::from_le_bytes(row[72..80].try_into().unwrap()), due);
    }
}

/// A log with two oracle nodes' contents swapped (their times kept) and a
/// log from another seed give rows that differ: what the card's ring check
/// refuses.
#[test]
fn another_or_reordered_log_gives_other_rows() {
    let l = log(Scenario::Oracle);
    let rows = Service::run(&l).unwrap().row_bytes();
    let mut r = l.clone();
    let oracle: Vec<usize> = (0..r.entries.len())
        .filter(|i| matches!(r.entries[*i], Entry::Oracle { .. }))
        .collect();
    let (a, b) = (oracle[40], oracle[41]);
    let (Entry::Oracle { calls: ca, .. }, Entry::Oracle { calls: cb, .. }) =
        (r.entries[a].clone(), r.entries[b].clone())
    else {
        unreachable!()
    };
    if let Entry::Oracle { calls, .. } = &mut r.entries[a] {
        *calls = cb;
    }
    if let Entry::Oracle { calls, .. } = &mut r.entries[b] {
        *calls = ca;
    }
    let other = Service::run(&r).map(|s| s.row_bytes()).unwrap_or_default();
    assert_ne!(other, rows);
    let other = Service::run(&feed::test_log(&Config::new(8, Scenario::Oracle, roots())).unwrap())
        .unwrap()
        .row_bytes();
    assert_ne!(other, rows);
}

/// The committee the log's staking list gives: the four validators, equal
/// weight; without approval or one unit short of the minimum, absent.
#[test]
fn the_logs_committee() {
    let s = Service::run(&log(Scenario::Oracle)).unwrap();
    let c = s.committee().unwrap();
    assert_eq!(c.members.len(), 4);
    for (i, m) in c.members.iter().enumerate() {
        assert_eq!(m.validator, validator_id(&roots()[i]));
        assert_eq!(m.weight, 1_000_000);
    }
    let mut cfg = Config::new(7, Scenario::Oracle, roots());
    cfg.unapproved = vec![1];
    cfg.short = vec![3];
    let s = Service::run(&feed::test_log(&cfg).unwrap()).unwrap();
    let ids: Vec<Id> = s
        .committee()
        .unwrap()
        .members
        .iter()
        .map(|m| m.validator)
        .collect();
    assert_eq!(
        ids,
        vec![validator_id(&roots()[0]), validator_id(&roots()[2])]
    );
}

// ------------------------------------------------- the stakers' council

/// The oracle log up to (and with) the rogue challenge, and the case it
/// opened.
fn at_the_challenge() -> (Service, u64) {
    let l = log(Scenario::Oracle);
    let at = l
        .entries
        .iter()
        .position(|e| matches!(e, Entry::Oracle { calls, .. } if matches!(calls[0].1, Call::ChallengeClaim { .. })))
        .unwrap();
    let mut s = Service::new(&l.genesis).unwrap();
    for e in &l.entries[..=at] {
        s.apply(e).unwrap();
    }
    let case = s.lists.oracle_now().stakers().unwrap().next - 1;
    (s, case)
}

fn time(s: &Service) -> u64 {
    s.lists.oracle_time()
}

/// One oracle node `secs` later; each call's refusal, if any.
fn node(s: &mut Service, secs: u64, calls: Vec<(Id, Call)>) -> Vec<Option<Error>> {
    let before = s.refused.len();
    let count = calls.len();
    let entry = Entry::Oracle {
        time: time(s) + secs,
        calls: calls.into_iter().map(|(w, c)| (vec![w], c)).collect(),
    };
    s.apply(&entry).unwrap();
    (0..count)
        .map(|i| s.refused[before..].iter().find(|r| r.1 == i).map(|r| r.2))
        .collect()
}

/// One oracle node at time `t`.
fn node_at(s: &mut Service, t: u64, calls: Vec<(Id, Call)>) -> Vec<Option<Error>> {
    let secs = t - time(s);
    node(s, secs, calls)
}

fn case(s: &Service, id: u64) -> tensor_model::oracle::stakers::Case {
    s.lists.oracle_now().stakers().unwrap().cases[&id].clone()
}

fn claim_of(
    s: &Service,
    c: &tensor_model::oracle::stakers::Case,
) -> tensor_model::oracle::records::Claim {
    let Subject::Ruling { head, target, .. } = c.subject else {
        unreachable!()
    };
    let tensor_model::oracle::calls::Target::Claim(seq) = target else {
        unreachable!()
    };
    s.lists.oracle_now().claim(&ramx(), head, seq).unwrap()
}

/// Stake acquired after the case opened does not vote; a second vote is
/// refused; an account with no stake at the snapshot is refused; a vote at
/// the close is refused.
#[test]
fn votes_count_the_snapshot_once() {
    let (mut s, id) = at_the_challenge();
    let late = account("delegator-0");
    // delegator-0 had 400,000 bonded at the snapshot; it stakes 1,000,000
    // more now.
    let pos = s.lists.oracle_pos();
    s.lists
        .stake_node(&[(late, Event::Stake { amount: 1_000_000 })], pos)
        .unwrap();
    assert_eq!(
        node(
            &mut s,
            1,
            vec![(
                late,
                Call::Vote {
                    case: id,
                    yes: true
                }
            )]
        ),
        vec![None]
    );
    assert_eq!(
        case(&s, id).tally.yes,
        400_000,
        "the snapshot's stake, not 1,400,000"
    );
    assert_eq!(
        node(
            &mut s,
            1,
            vec![(
                late,
                Call::Vote {
                    case: id,
                    yes: false
                }
            )]
        ),
        vec![Some(Error("already voted"))]
    );
    assert_eq!(
        node(
            &mut s,
            1,
            vec![(
                account("nobody"),
                Call::Vote {
                    case: id,
                    yes: true
                }
            )]
        ),
        vec![Some(Error("no stake at the case's snapshot"))]
    );
    let close = case(&s, id).close;
    assert_eq!(
        node_at(
            &mut s,
            close,
            vec![(
                account("staker-1"),
                Call::Vote {
                    case: id,
                    yes: true
                }
            )]
        ),
        vec![Some(Error("the case is closed"))]
    );
}

/// Split votes: neither side has two thirds of the stake voting, so no
/// ruling; at the deadline Heads' unruled path gives the challenger its
/// bond back and the claim stands.
#[test]
fn below_the_threshold_nothing_is_ruled() {
    let (mut s, id) = at_the_challenge();
    let r = node(
        &mut s,
        1,
        vec![
            (
                account("staker-1"),
                Call::Vote {
                    case: id,
                    yes: true,
                },
            ),
            (
                account("staker-2"),
                Call::Vote {
                    case: id,
                    yes: false,
                },
            ),
        ],
    );
    assert_eq!(r, vec![None, None]);
    let c = case(&s, id);
    let deadline = claim_of(&s, &c).ruling_deadline_ts;
    node_at(&mut s, c.close, vec![(account("keeper"), Call::Poke)]);
    assert_eq!(case(&s, id).outcome, Some(Outcome::Undecided));
    assert_eq!(claim_of(&s, &c).challenges[0].ruling, Ruling::Pending);
    let cash = s.lists.oracle_now().cash(&account("challenger"));
    node_at(&mut s, deadline, vec![(account("keeper"), Call::Poke)]);
    let claim = claim_of(&s, &c);
    assert_eq!(claim.challenges[0].ruling, Ruling::Pending);
    assert_eq!(claim.status, ClaimStatus::Stood);
    assert_eq!(
        s.lists.oracle_now().cash(&account("challenger")),
        cash + 10,
        "its bond back"
    );
}

/// No operator: its old calls are refused to every signer, as are the three
/// seats' calls; a stakers' proposal runs one once passed, at its close.
#[test]
fn there_is_no_operator_the_stakers_decide() {
    let (mut s, _) = at_the_challenge();
    let anyone = account("anyone");
    let r = node(
        &mut s,
        1,
        vec![
            (
                anyone,
                Call::SetRulingDeadline {
                    product: ramx(),
                    secs: 1,
                },
            ),
            (
                anyone,
                Call::SetCouncil {
                    seats: vec![],
                    expected_epoch: 1,
                },
            ),
        ],
    );
    assert_eq!(
        r,
        vec![
            Some(Error("there is no operator: the stakers decide")),
            Some(Error("no council seats: the stakers decide"))
        ]
    );
    let bytes = b"RAMX component 0: a better sentence".to_vec();
    let new: [u8; 32] =
        sha2::Digest::finalize(<sha2::Sha256 as sha2::Digest>::new_with_prefix(&bytes)).into();
    let decision = Decision::SetComponent {
        product: ramx(),
        index: 0,
        sentence: new,
    };
    assert_eq!(
        node(
            &mut s,
            1,
            vec![
                (anyone, Call::Seal { kind: 2, bytes }),
                (anyone, Call::Propose { decision })
            ]
        ),
        vec![None, None]
    );
    let id = s.lists.oracle_now().stakers().unwrap().next - 1;
    node(
        &mut s,
        1,
        vec![
            (
                account("staker-1"),
                Call::Vote {
                    case: id,
                    yes: true,
                },
            ),
            (
                account("staker-2"),
                Call::Vote {
                    case: id,
                    yes: true,
                },
            ),
        ],
    );
    let sentence =
        |s: &Service| s.lists.oracle_now().board(&ramx()).unwrap().components[0].sentence;
    assert_ne!(sentence(&s), new, "not before the close");
    let close = case(&s, id).close;
    node_at(&mut s, close, vec![(anyone, Call::Poke)]);
    assert_eq!(case(&s, id).outcome, Some(Outcome::Yes));
    assert_eq!(sentence(&s), new);
}

/// A value case opens only after expiry and only while the oracle has not
/// settled.
#[test]
fn a_value_case_waits_for_expiry_and_yields_to_the_oracle() {
    let (mut s, _) = at_the_challenge();
    let open = Call::OpenValueCase {
        product: ramx(),
        expiry_ts: expiry(),
    };
    assert_eq!(
        node(&mut s, 1, vec![(account("staker-1"), open.clone())]),
        vec![Some(Error("not expired"))]
    );
    let mut s = Service::run(&log(Scenario::Oracle)).unwrap();
    assert_eq!(
        node(&mut s, 1, vec![(account("staker-1"), open)]),
        vec![Some(Error("the oracle has settled the period"))]
    );
}

/// A value case opened after expiry and before the oracle's cutoff, decided
/// after the oracle settled: void, no fallback value; the oracle's stands.
#[test]
fn a_fallback_closing_after_the_oracle_settled_is_void() {
    let l = log(Scenario::Oracle);
    let mut s = Service::new(&l.genesis).unwrap();
    for e in &l.entries {
        if let Entry::Oracle { time, .. } = e {
            if *time >= expiry() {
                break;
            }
        }
        s.apply(e).unwrap();
    }
    let open = Call::OpenValueCase {
        product: ramx(),
        expiry_ts: expiry(),
    };
    let t = expiry() + 1;
    assert_eq!(
        node_at(&mut s, t, vec![(account("staker-1"), open)]),
        vec![None]
    );
    let id = s.lists.oracle_now().stakers().unwrap().next - 1;
    node(
        &mut s,
        1,
        vec![
            (
                account("staker-1"),
                Call::VoteValue {
                    case: id,
                    value: 1_012_345,
                },
            ),
            (
                account("staker-2"),
                Call::VoteValue {
                    case: id,
                    value: 1_012_345,
                },
            ),
        ],
    );
    // The oracle's cutoff is 100 s after expiry: it settles first.
    node_at(
        &mut s,
        expiry() + 101,
        vec![(account("keeper"), Call::Poke)],
    );
    assert_eq!(
        s.lists
            .oracle_now()
            .period(&ramx(), expiry())
            .unwrap()
            .status,
        PeriodStatus::Settled
    );
    let close = case(&s, id).close;
    node_at(&mut s, close, vec![(account("keeper"), Call::Poke)]);
    assert_eq!(case(&s, id).outcome, Some(Outcome::Void));
    assert_eq!(s.lists.oracle_now().fallback_value(&ramx(), expiry()), None);
    let settle = of(&s, OP_SETTLE);
    assert_eq!(settle.len(), 1);
    assert_eq!(settle[0].source, 0);
}

/// A market's definition on the service gateway (tests/testnet/cb/service/oracle_gateway.py `definitions`): another
/// product and card market, the card's terms, a log that starts 16 days before the quarterly expiry (the listing
/// must come before the first sample of the window before the 7-day window: contracts.rs list_contract) and a fake
/// feed mid-grid. Both scenarios close at the first oracle position at or after that expiry and settle on its own
/// 7-day window value (oracle) or on the stakers' value (fallback); the value pays something on the card's terms.
#[test]
fn a_market_definition_settles_on_its_own_expiry() {
    let expiry = next_quarter(feed::T0);
    for (scenario, source) in [(Scenario::Oracle, 0u8), (Scenario::Fallback, 1u8)] {
        let mut cfg = Config::new(7, scenario, roots());
        cfg.product = feed::product("NANDX");
        cfg.market = 2;
        cfg.t0 = expiry - 16 * 86_400;
        cfg.expiry = Some(expiry);
        cfg.terms = feed::MarketTerms::Given(700_000, 1_000, 2_000);
        cfg.start_level = 700_000 + 511 * 1_000;
        let log = feed::test_log(&cfg).unwrap();
        assert_eq!(log.genesis.markets[0].market, 2);
        assert_eq!(log.genesis.markets[0].expiry, expiry);
        let s = Service::run(&log).unwrap();
        let (close, settle) = (of(&s, OP_CLOSE), of(&s, OP_SETTLE));
        let period = s.lists.oracle_now().period(&feed::product("NANDX"), expiry);
        assert_eq!(
            (close.len(), settle.len()),
            (1, 1),
            "{scenario:?}: period {period:?}, refused {:?}",
            &s.refused[..s.refused.len().min(5)]
        );
        assert!(close[0].market == 2 && settle[0].market == 2);
        assert!(s.lists.oracle_time_at(close[0].n as usize).unwrap() >= expiry);
        assert!(
            close[0].n == 0 || s.lists.oracle_time_at(close[0].n as usize - 1).unwrap() < expiry
        );
        assert_eq!(settle[0].source, source);
        let terms = Terms {
            product: feed::product("NANDX"),
            expiry,
            value_decimals: 0,
            lo_value: 700_000,
            value_per_tick: 1_000,
            k: 2_000,
        };
        assert!(
            terms.per_lot(settle[0].value) > 0,
            "{scenario:?}: {}",
            settle[0].value
        );
        if scenario == Scenario::Fallback {
            assert_eq!(settle[0].value, 1_012_345);
        }
    }
}
