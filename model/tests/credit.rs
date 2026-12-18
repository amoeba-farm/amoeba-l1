//! The stake pool that backs the house maker (`tensor/release/docs/markets.md`,
//! "Credit"). Every expected value is worked out by hand from
//! the specification's formulas (the working is in the comments), not read
//! from the implementation.
use std::io::Write as _;

use tensor_model::credit::{
    base58, moved, parse_address, parse_line, placeholder, Event, Genesis, Params, Pool, Record,
    Replay, OP_CREDIT,
};
use tensor_model::{Error, Id};

const T0: u64 = 1_000_000;
/// AMBA atoms in one AMBA.
const AMBA: u64 = 1_000_000_000;
const FAR: u64 = T0 + 10_000_000;

fn id(n: u8) -> Id {
    Id([n; 32])
}

const ALICE: u8 = 1;
const BOB: u8 = 2;
const CAROL: u8 = 3;
const DAVE: u8 = 4;
const ERIN: u8 = 5;
const FRANK: u8 = 6;
/// Holds nothing: its refused events only move the clock.
const NOBODY: u8 = 99;

fn test_params() -> Params {
    Params {
        test_price: true,
        ..Params::SOLANA
    }
}

/// A pool and its log position.
struct Run {
    pool: Pool,
    pos: u64,
}

impl Run {
    fn new(params: Params, markets: &[(u32, u64)]) -> Self {
        let g = Genesis {
            params,
            markets: markets.to_vec(),
            balances: Vec::new(),
            stakes: Vec::new(),
        };
        Run {
            pool: Pool::genesis(1, T0, &g).unwrap(),
            pos: 1,
        }
    }

    fn at(&mut self, time: u64, event: Event) -> Result<(), Error> {
        self.pos += 1;
        self.pool.apply(self.pos, time, &event)
    }

    fn ok(&mut self, time: u64, event: Event) {
        self.at(time, event)
            .unwrap_or_else(|e| panic!("{event:?} at {time}: {e}"));
        assert_eq!(u128::from(self.pool.minted()), self.pool.total());
    }

    /// A refused event: the clock moves, nothing else.
    fn tick(&mut self, time: u64) {
        let before = self.pool.clone();
        assert!(self
            .at(time, Event::CancelUnstake { id: id(NOBODY) })
            .is_err());
        assert_eq!(self.pool.free(&id(NOBODY)), before.free(&id(NOBODY)));
        assert_eq!(self.pool.amba(), before.amba());
    }

    fn fund_and_stake(&mut self, time: u64, who: u8, atoms: u64) {
        self.ok(
            time,
            Event::TestAmba {
                id: id(who),
                amount: atoms,
            },
        );
        self.ok(
            time,
            Event::Stake {
                id: id(who),
                amount: atoms,
            },
        );
    }

    fn price(&mut self, time: u64, price: u64) {
        self.ok(time, Event::Price { price });
    }
}

#[test]
fn capacity_at_100_and_50_percent() {
    // 1,234.567891234 AMBA at 777.777777 USDC atoms per AMBA:
    // 1_234_567_891_234 * 777_777_777 * 10_000 / 10^19 = 960_219.47 -> 960_219
    // at 5_000 bps: 480_109.73 -> 480_109.
    for (rate_bps, want) in [(10_000, 960_219), (5_000, 480_109)] {
        let mut r = Run::new(
            Params {
                rate_bps,
                ..test_params()
            },
            &[(1, FAR)],
        );
        r.fund_and_stake(T0, ALICE, 1_234_567_891_234);
        r.price(T0, 777_777_777);
        assert_eq!(r.pool.capacity(), 0, "the first hour");
        r.tick(T0 + 3_600);
        assert_eq!(r.pool.average(), 777_777_777);
        assert_eq!(r.pool.capacity(), want);
        // Unbonding shares back nothing new: Bob's 765.432108766 AMBA make it
        // 2,000 AMBA in the pool, and once they unbond the active AMBA is
        // 2_000_000_000_000 * 1_234_567_891_234 / 2_000_000_000_000 again.
        r.fund_and_stake(T0 + 3_600, BOB, 765_432_108_766);
        assert!(r.pool.capacity() > want);
        r.ok(
            T0 + 3_600,
            Event::StartUnstake {
                id: id(BOB),
                shares: None,
            },
        );
        assert_eq!(r.pool.active_amba(), 1_234_567_891_234);
        assert_eq!(r.pool.unbonding_shares(), 765_432_108_766);
        assert_eq!(r.pool.capacity(), want);
    }
}

#[test]
fn the_average_and_staleness() {
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    let s0 = T0 + 100;
    r.fund_and_stake(s0, ALICE, 1_000 * AMBA);
    r.price(s0, 100_000_000);
    assert_eq!(r.pool.average(), 100_000_000, "the first sample sets it");
    r.price(s0 + 1_800, 200_000_000);
    // It starts at the average then (100_000_000, one sample so far) ...
    assert_eq!(r.pool.average(), 100_000_000);
    // ... and moves 900/3600 of the way: 100_000_000 + 100_000_000 / 4.
    r.tick(s0 + 2_700);
    assert_eq!(r.pool.average(), 125_000_000);
    r.price(s0 + 2_700, 50_000_001);
    // Down: 125_000_000 - 74_999_999 * 1_200 / 3_600 = 125_000_000 - 24_999_999.67,
    // the step rounded toward zero (Solana's i128 division): 100_000_001.
    r.tick(s0 + 3_900);
    assert_eq!(r.pool.average(), 100_000_001);
    // A full window after the sample the average is the sample, and still
    // fresh (3,600 s old): 1_000 AMBA * 50.000001 USDC atoms = 50_000.
    r.tick(s0 + 2_700 + 3_600);
    assert_eq!(r.pool.average(), 50_000_001);
    assert!(r.pool.fresh());
    assert_eq!(r.pool.capacity(), 50_000);
    // One second more: stale, no capacity, every target 0.
    r.tick(s0 + 2_700 + 3_601);
    assert!(!r.pool.fresh());
    assert_eq!(r.pool.capacity(), 0);
    assert_eq!(r.pool.targets(), vec![(1, 0)]);
}

#[test]
fn the_first_hour() {
    // 1_000 AMBA at 1_000 USDC atoms per AMBA: 10^12 * 10^9 * 10^4 / 10^19 = 10^6.
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    r.fund_and_stake(T0, ALICE, 1_000 * AMBA);
    r.price(T0 + 10, 1_000_000_000);
    r.tick(T0 + 10 + 3_599);
    assert!(r.pool.fresh());
    assert!(!r.pool.lends(), "prices have run 3,599 s");
    assert_eq!(r.pool.capacity(), 0);
    r.tick(T0 + 10 + 3_600);
    assert!(r.pool.lends());
    assert_eq!(r.pool.capacity(), 1_000_000);
    // Without the first-hour rule it lends from the first sample.
    let mut r = Run::new(
        Params {
            first_hour: false,
            ..test_params()
        },
        &[(1, FAR)],
    );
    r.fund_and_stake(T0, ALICE, 1_000 * AMBA);
    r.price(T0 + 10, 1_000_000_000);
    assert_eq!(r.pool.capacity(), 1_000_000);
}

/// The rows of one log, as (market, n, value).
fn rows_of(replay: &Replay) -> Vec<(u32, u64, u64)> {
    replay
        .rows
        .iter()
        .map(|r| {
            assert_eq!((r.op, r.source), (OP_CREDIT, 0));
            (r.market, r.n, r.value)
        })
        .collect()
}

fn hex_id(n: u8) -> String {
    format!("{n:02x}").repeat(32)
}

const GENESIS_PARAMS: &str = "rate_bps=10000 twap_secs=3600 max_price_age=3600 first_hour=1 \
                              expiry_window=86400 unbond_secs=604800 test_price=1";

#[test]
fn equal_split_and_the_one_percent_band() {
    // At 1_000 USDC atoms per AMBA the capacity is amba / 10^6 USDC atoms,
    // split over three markets.
    let a = hex_id(ALICE);
    let log = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR},2:{FAR},3:{FAR}"),
        format!("2 {T0} test_amba id={a} amount=400000000000"),
        format!("3 {T0} price price=1000000000"),
        format!("4 {T0} stake id={a} amount=300000000000"),
        // The first hour done: 300_000 / 3 = 100_000 each.
        format!("5 {} price price=1000000000", T0 + 3_600),
        // 302_997 / 3 = 100_999: 999 is not more than 1% of 100_000.
        format!("6 {} stake id={a} amount=2997000000", T0 + 3_600),
        // 303_000 / 3 = 101_000: exactly 1%, not more.
        format!("7 {} stake id={a} amount=3000000", T0 + 3_600),
        // 303_004 / 3 = 101_001 (rounded down): more than 1%.
        format!("8 {} stake id={a} amount=4000000", T0 + 3_600),
        // Stale: the targets fall to 0.
        format!("9 {} cancel_unstake id={a}", T0 + 3_600 + 3_601),
    ];
    let mut replay = Replay::new();
    for line in &log {
        replay.feed(line).unwrap();
    }
    assert_eq!(
        rows_of(&replay),
        vec![
            (1, 1, 0),
            (2, 1, 0),
            (3, 1, 0),
            (1, 2, 100_000),
            (2, 2, 100_000),
            (3, 2, 100_000),
            (1, 3, 101_001),
            (2, 3, 101_001),
            (3, 3, 101_001),
            (1, 4, 0),
            (2, 4, 0),
            (3, 4, 0),
        ]
    );
    assert_eq!(replay.refused.len(), 1, "line 9 moved only the clock");
    // The band itself.
    assert!(!moved(100_000, 100_999));
    assert!(!moved(100_000, 101_000));
    assert!(moved(100_000, 101_001));
    assert!(!moved(100_000, 99_000));
    assert!(moved(100_000, 98_999));
    assert!(moved(0, 1));
    assert!(!moved(0, 0));
    assert!(moved(1, 0), "falls to 0");
}

/// The next quarter's market joins the pool after its genesis
/// (`docs/markets.md`): its line 1 on the line that
/// lists it, then the equal split over the open markets; the market before it
/// leaves the split in its expiry window and stays on record; a second listing
/// of a market, or one expiring before its listing, is refused.
#[test]
fn a_market_listed_after_the_genesis_joins_the_split() {
    let a = hex_id(ALICE);
    // Market 1 (the quarter now) expires at T0 + 200_000: its window opens at T0 + 113_600.
    let q4 = T0 + 200_000;
    let log = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{q4}"),
        format!("2 {T0} test_amba id={a} amount=400000000000"),
        format!("3 {T0} price price=1000000000"),
        format!("4 {T0} stake id={a} amount=300000000000"),
        // The first hour done: 300_000 to market 1 alone.
        format!("5 {} price price=1000000000", T0 + 3_600),
        // Market 2 (the next quarter) listed: line 1 at 150_000, market 1 down to 150_000.
        format!("6 {} list market=2 expiry={FAR}", T0 + 3_600),
        // Refused: listed already; a genesis market; an expiry not after the line.
        format!("7 {} list market=2 expiry={FAR}", T0 + 3_600),
        format!("8 {} list market=1 expiry={FAR}", T0 + 3_600),
        format!("9 {} list market=3 expiry={}", T0 + 3_600, T0 + 3_600),
        // Market 1's window: market 2 alone takes the capacity; market 1 is 0.
        format!("10 {} price price=1000000000", T0 + 113_600),
    ];
    for line in &log {
        assert_eq!(parse_line(line).unwrap().text(), *line);
    }
    let mut replay = Replay::new();
    for line in &log {
        replay.feed(line).unwrap();
    }
    assert_eq!(
        rows_of(&replay),
        vec![
            (1, 1, 0),
            (1, 2, 300_000),
            (1, 3, 150_000),
            (2, 1, 150_000),
            (1, 4, 0),
            (2, 2, 300_000),
        ]
    );
    let refused: Vec<(u64, &str)> = replay.refused.iter().map(|r| (r.pos, r.reason)).collect();
    assert_eq!(
        refused,
        vec![
            (7, "the pool has this market"),
            (8, "the pool has this market"),
            (9, "a listed market expires after its listing"),
        ]
    );
    let pool = replay.pool().unwrap();
    assert_eq!(pool.open(), vec![2]);
    assert_eq!(pool.markets().len(), 2, "market 1 stays on record");
    for bad in [
        "9 9 list market=2",
        "9 9 list expiry=5",
        "9 9 list market=2 expiry=5 x=1",
    ] {
        assert!(parse_line(bad).is_err(), "{bad}");
    }
}

/// A quarter's market listed ahead of its quarter (`opens`): its line goes to 0
/// and the market that trades takes the whole split until the opening time,
/// then the split is equal again; an `opens` for a market the pool lacks is
/// refused; a log with no `opens` line keeps its fingerprint.
#[test]
fn a_market_listed_ahead_of_its_quarter_lends_nothing_until_it_opens() {
    let a = hex_id(ALICE);
    let q4 = T0 + 200_000;
    let opens = T0 + 50_000;
    let log = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{q4}"),
        format!("2 {T0} test_amba id={a} amount=400000000000"),
        format!("3 {T0} price price=1000000000"),
        format!("4 {T0} stake id={a} amount=300000000000"),
        format!("5 {} price price=1000000000", T0 + 3_600),
        // Listed now (its board opens): the split is equal at once.
        format!("6 {} list market=2 expiry={FAR}", T0 + 3_600),
        // Held until its quarter: market 1 takes the whole split again, market 2 goes to 0.
        format!("7 {} opens market=2 at={opens}", T0 + 3_600),
        format!("8 {} opens market=3 at={opens}", T0 + 3_600),
        format!("9 {} price price=1000000000", T0 + 10_000),
        // The quarter: the split is equal again.
        format!("10 {opens} price price=1000000000"),
    ];
    for line in &log {
        assert_eq!(parse_line(line).unwrap().text(), *line);
    }
    let mut replay = Replay::new();
    for line in &log {
        replay.feed(line).unwrap();
    }
    assert_eq!(
        rows_of(&replay),
        vec![
            (1, 1, 0),
            (1, 2, 300_000),
            (1, 3, 150_000),
            (2, 1, 150_000),
            (1, 4, 300_000),
            (2, 2, 0),
            (1, 5, 150_000),
            (2, 3, 150_000),
        ]
    );
    let refused: Vec<(u64, &str)> = replay.refused.iter().map(|r| (r.pos, r.reason)).collect();
    assert_eq!(refused, vec![(8, "the pool has no such market")]);
    assert_eq!(replay.pool().unwrap().open(), vec![1, 2]);
    // The same log without its `opens` lines hashes as before they existed.
    let mut plain = Replay::new();
    let mut without = Replay::new();
    for line in log.iter().take(6) {
        plain.feed(line).unwrap();
        without.feed(line).unwrap();
    }
    assert_eq!(plain.fingerprint(), without.fingerprint());
    without.feed(&log[6]).unwrap();
    assert_ne!(plain.fingerprint(), without.fingerprint());
    for bad in [
        "9 9 opens market=2",
        "9 9 opens at=5",
        "9 9 opens market=2 at=5 x=1",
    ] {
        assert!(parse_line(bad).is_err(), "{bad}");
    }
}

#[test]
fn a_line_share_lends_part_of_the_capacity() {
    let a = hex_id(ALICE);
    let log = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR},2:{FAR}"),
        format!("2 {T0} test_amba id={a} amount=400000000000"),
        format!("3 {T0} price price=1000000000"),
        format!("4 {T0} stake id={a} amount=400000000000"),
        // The first hour done: 400 AMBA at 1_000 USDC atoms each, 200_000 a market.
        format!("5 {} price price=1000000000", T0 + 3_600),
        // 95% of 400_000 is 380_000: 190_000 a market (moved 5%: new lines).
        format!("6 {} line_share bps=9500", T0 + 3_600),
        // Refused: nothing changes.
        format!("7 {} line_share bps=0", T0 + 3_600),
        format!("8 {} line_share bps=10001", T0 + 3_600),
        // 99.5%: 398_000, 199_000 a market (moved 4.7%: new lines).
        format!("9 {} line_share bps=9950", T0 + 3_600),
        // 99.6%: 199_200 a market, 0.1% from the last line: no new line.
        format!("10 {} line_share bps=9960", T0 + 3_600),
    ];
    for line in &log {
        assert_eq!(parse_line(line).unwrap().text(), *line);
    }
    let mut replay = Replay::new();
    for line in &log {
        replay.feed(line).unwrap();
    }
    assert_eq!(
        rows_of(&replay),
        vec![
            (1, 1, 0),
            (2, 1, 0),
            (1, 2, 200_000),
            (2, 2, 200_000),
            (1, 3, 190_000),
            (2, 3, 190_000),
            (1, 4, 199_000),
            (2, 4, 199_000),
        ]
    );
    let refused: Vec<(u64, &str)> = replay.refused.iter().map(|r| (r.pos, r.reason)).collect();
    assert_eq!(
        refused,
        vec![
            (7, "the line share is 1 to 10000 bps"),
            (8, "the line share is 1 to 10000 bps")
        ]
    );
    let pool = replay.pool().unwrap();
    assert_eq!(pool.line_bps(), Some(9960));
    assert_eq!((pool.capacity(), pool.lendable()), (400_000, 398_400));
    assert_eq!(pool.targets(), vec![(1, 199_200), (2, 199_200)]);
    // The same log without its `line_share` lines hashes as before they existed.
    let mut plain = Replay::new();
    let mut with = Replay::new();
    for line in log.iter().take(5) {
        plain.feed(line).unwrap();
        with.feed(line).unwrap();
    }
    assert_eq!(plain.fingerprint(), with.fingerprint());
    with.feed(&log[5]).unwrap();
    assert_ne!(plain.fingerprint(), with.fingerprint());
    for bad in [
        "9 9 line_share",
        "9 9 line_share bps=1 x=1",
        "9 9 line_share bps=x",
    ] {
        assert!(parse_line(bad).is_err(), "{bad}");
    }
}

#[test]
fn headroom_lets_an_unstake_pay_through_a_price_dip() {
    let e1 = FAR;
    let all = |who| Event::StartUnstake {
        id: id(who),
        shares: None,
    };
    let unstake = |who| Event::Unstake { id: id(who) };
    // Two pools alike but for the line share: Alice and Bob stake 1,000 AMBA
    // each, Alice starts unstaking, the market borrows its whole line, and the
    // price falls 3% before Alice's timer is done.
    let run = |share: Option<u64>| {
        let mut r = Run::new(test_params(), &[(1, e1)]);
        r.fund_and_stake(T0, ALICE, 1_000 * AMBA);
        r.fund_and_stake(T0, BOB, 1_000 * AMBA);
        r.price(T0, 1_000_000_000);
        let t1 = T0 + 3_600;
        r.tick(t1);
        if let Some(bps) = share {
            r.ok(t1, Event::LineShare { bps });
        }
        r.ok(t1, all(ALICE));
        // Bob's 1,000 AMBA: capacity 1_000_000, the line all of it or 95%.
        assert_eq!(r.pool.capacity(), 1_000_000);
        let line = r.pool.targets()[0].1;
        r.ok(
            t1,
            Event::Lent {
                market: 1,
                lent: line,
                position: 10,
            },
        );
        let done = t1 + 604_800;
        r.price(done - 3_600, 970_000_000);
        r.price(done, 970_000_000);
        // A whole window at 970: what stays backs 970_000.
        assert_eq!(r.pool.capacity(), 970_000);
        (line, r.at(done, unstake(ALICE)))
    };
    let (line, paid) = run(None);
    assert_eq!(line, 1_000_000);
    assert!(paid.unwrap_err().0.contains("credit lent"));
    let (line, paid) = run(Some(9_500));
    assert_eq!(line, 950_000);
    paid.unwrap();
}

#[test]
fn no_new_credit_in_the_window_before_expiry() {
    // Market 1 expires at T0 + 200_000, so its window opens at T0 + 113_600.
    let e1 = T0 + 200_000;
    let a = hex_id(ALICE);
    let log = [
        format!(
            "1 {T0} genesis {GENESIS_PARAMS} markets=1:{e1},2:{}",
            T0 + 1_000_000
        ),
        format!("2 {T0} test_amba id={a} amount=300000000000"),
        format!("3 {T0} stake id={a} amount=300000000000"),
        format!("4 {T0} price price=1000000000"),
        format!("5 {} price price=1000000000", T0 + 3_600),
        format!("6 {} price price=1000000000", T0 + 113_599),
        format!("7 {} cancel_unstake id={a}", T0 + 113_600),
    ];
    let mut replay = Replay::new();
    let mut open = Vec::new();
    for line in &log {
        replay.feed(line).unwrap();
        open.push(replay.pool().unwrap().open());
    }
    assert_eq!(open[5], vec![1, 2], "one second before the window");
    assert_eq!(open[6], vec![2]);
    // 300_000 split two ways, then all of it to market 2.
    assert_eq!(
        rows_of(&replay),
        vec![
            (1, 1, 0),
            (2, 1, 0),
            (1, 2, 150_000),
            (2, 2, 150_000),
            (1, 3, 0),
            (2, 3, 300_000),
        ]
    );
}

#[test]
fn unstake_waits_for_its_timer_the_capacity_and_the_window() {
    let e1 = T0 + 2_000_000;
    let window_opens = e1 - 86_400;
    let mut r = Run::new(test_params(), &[(1, e1)]);
    r.fund_and_stake(T0, ALICE, 1_000 * AMBA);
    r.fund_and_stake(T0, BOB, 1_000 * AMBA);
    r.price(T0, 1_000_000_000);
    let t1 = T0 + 3_600;
    r.tick(t1);
    assert_eq!(r.pool.capacity(), 2_000_000);
    let all = |who| Event::StartUnstake {
        id: id(who),
        shares: None,
    };
    let unstake = |who| Event::Unstake { id: id(who) };
    r.ok(t1, all(ALICE));
    assert_eq!(
        r.pool.capacity(),
        1_000_000,
        "Alice's half backs nothing new"
    );
    r.ok(
        t1,
        Event::Lent {
            market: 1,
            lent: 1_500_000,
            position: 10,
        },
    );
    assert_eq!(r.pool.allocated(), 1_500_000);

    // The timer: 604,800 s after the start.
    let e = r.at(t1 + 604_799, unstake(ALICE)).unwrap_err();
    assert!(e.0.contains("timer"), "{e}");
    // Done, but what stays (Bob's 1,000 AMBA: 1_000_000) would not back the
    // 1_500_000 lent.
    r.price(t1 + 604_800, 1_000_000_000);
    let e = r.at(t1 + 604_800, unstake(ALICE)).unwrap_err();
    assert!(e.0.contains("credit lent"), "{e}");
    r.ok(
        t1 + 604_800,
        Event::Lent {
            market: 1,
            lent: 1_000_000,
            position: 11,
        },
    );
    // An older outcome is not read again.
    assert!(r
        .at(
            t1 + 604_800,
            Event::Lent {
                market: 1,
                lent: 1,
                position: 11
            }
        )
        .is_err());
    // 1_000_000 >= 1_000_000: it leaves, the shares' AMBA, 2*10^12 * 10^12 / 2*10^12.
    r.ok(t1 + 604_800, unstake(ALICE));
    assert_eq!(r.pool.free(&id(ALICE)), 1_000 * AMBA);
    assert_eq!(r.pool.amba(), 1_000 * AMBA);
    assert_eq!(r.pool.shares(), 1_000 * u128::from(AMBA));

    // A stale price backs nothing: with credit lent, nothing leaves.
    let t2 = t1 + 604_800;
    r.ok(t2, all(BOB));
    let e = r.at(t2 + 604_800, unstake(BOB)).unwrap_err();
    assert!(e.0.contains("credit lent"), "{e}");
    // With nothing lent the capacity doesn't matter, but market 1 (lent to
    // once) keeps every unstake waiting from its window until it settles.
    r.ok(
        t2 + 604_800,
        Event::Lent {
            market: 1,
            lent: 0,
            position: 12,
        },
    );
    let mut before = r.pool.clone();
    before
        .apply(r.pos + 1, window_opens - 1, &unstake(BOB))
        .unwrap();
    let e = r.at(window_opens, unstake(BOB)).unwrap_err();
    assert!(e.0.contains("near expiry"), "{e}");
    let e = r.at(e1 + 5, unstake(BOB)).unwrap_err();
    assert!(e.0.contains("near expiry"), "past expiry, unsettled: {e}");
    r.ok(
        e1 + 10,
        Event::Settled {
            market: 1,
            d: 0,
            r: 5_000,
            position: 30,
        },
    );
    r.ok(e1 + 10, unstake(BOB));
    assert_eq!(r.pool.free(&id(BOB)), 1_000 * AMBA);
    assert_eq!(r.pool.amba(), 0);
}

#[test]
fn starting_more_restarts_the_timer_and_cancel_returns_them() {
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    r.fund_and_stake(T0, ALICE, 10);
    let some = |n| Event::StartUnstake {
        id: id(ALICE),
        shares: Some(n),
    };
    r.ok(T0, some(4));
    r.ok(T0 + 100, some(100)); // at most the 6 still active
    assert_eq!(r.pool.position(&id(ALICE)).unbonding, 10);
    assert_eq!(r.pool.position(&id(ALICE)).unbond_ts, T0 + 100);
    assert!(r
        .at(T0 + 604_800, Event::Unstake { id: id(ALICE) })
        .is_err());
    r.ok(T0 + 604_800, Event::CancelUnstake { id: id(ALICE) });
    assert_eq!(r.pool.active_shares(), 10);
    r.ok(T0 + 604_800, some(3));
    r.ok(T0 + 2 * 604_800, Event::Unstake { id: id(ALICE) });
    // 3 * 10 / 10 atoms back; 7 shares stay.
    assert_eq!(r.pool.free(&id(ALICE)), 3);
    assert_eq!(r.pool.position(&id(ALICE)).shares, 7);
}

/// The pool of the shortfall tests: Alice 3 AMBA, Bob 1, at 7 USDC atoms per
/// AMBA, markets 1, 2 and 3.
fn shortfall_pool() -> Run {
    let mut r = Run::new(test_params(), &[(1, FAR), (2, FAR), (3, FAR)]);
    r.fund_and_stake(T0, ALICE, 3 * AMBA);
    r.fund_and_stake(T0, BOB, AMBA);
    r.price(T0, 7_000_000);
    // d = 10: ceil(10 * 10^15 / 7_000_000) = ceil(1_428_571_428.57) = 1_428_571_429.
    r.ok(
        T0 + 100,
        Event::Settled {
            market: 1,
            d: 10,
            r: 1_000,
            position: 50,
        },
    );
    r
}

#[test]
fn a_shortfall_is_set_aside_rounded_up_and_capped() {
    let mut r = shortfall_pool();
    let m1 = r.pool.markets()[&1].shortfall.unwrap();
    assert_eq!(m1.amba_d, Some(1_428_571_429));
    assert_eq!(m1.left, 1_428_571_429);
    // 4 * 10^9 - 1_428_571_429, from every share pro rata.
    assert_eq!(r.pool.amba(), 2_571_428_571);
    // Alice 3/4 of it, Bob 1/4, rounded down: 1_928_571_428.25 and 642_857_142.75.
    assert_eq!(
        r.pool.amba_of(r.pool.position(&id(ALICE)).shares),
        1_928_571_428
    );
    assert_eq!(
        r.pool.amba_of(r.pool.position(&id(BOB)).shares),
        642_857_142
    );

    // A stale price: the set-aside waits, and so does an exit there.
    r.ok(
        T0 + 3_701,
        Event::Settled {
            market: 3,
            d: 5,
            r: 100,
            position: 60,
        },
    );
    assert_eq!(r.pool.markets()[&3].shortfall.unwrap().amba_d, None);
    assert!(!r.pool.markets()[&3].settlement_done());
    r.ok(
        T0 + 3_701,
        Event::Exit {
            market: 3,
            id: id(CAROL),
            x: 5,
            position: 61,
        },
    );
    assert_eq!(r.pool.exits()[&(3, 61)].paid, None);
    assert_eq!(r.pool.amba(), 2_571_428_571);
    // The next sample: the average then is still 7_000_000 (the old sample,
    // a window ago): ceil(5 * 10^15 / 7_000_000) = ceil(714_285_714.29) =
    // 714_285_715, and Carol's exit is paid 5 * 714_285_715 / 5 of it.
    r.price(T0 + 3_800, 14_000_000);
    assert_eq!(r.pool.average(), 7_000_000);
    let m3 = r.pool.markets()[&3].shortfall.unwrap();
    assert_eq!((m3.amba_d, m3.left), (Some(714_285_715), 0));
    assert_eq!(r.pool.exits()[&(3, 61)].paid, Some(714_285_715));
    assert_eq!(r.pool.free(&id(CAROL)), 714_285_715);
    assert_eq!(r.pool.amba(), 1_857_142_856);

    // Capped: d = 10^6 asks ceil(10^21 / 7_000_000) = 142_857_142_857_143
    // atoms; the pool holds 1_857_142_856, and gives all of them.
    r.ok(
        T0 + 3_800,
        Event::Settled {
            market: 2,
            d: 1_000_000,
            r: 2_000_000,
            position: 70,
        },
    );
    assert_eq!(
        r.pool.markets()[&2].shortfall.unwrap().amba_d,
        Some(1_857_142_856)
    );
    assert_eq!(r.pool.amba(), 0);
    assert_eq!(r.pool.amba_of(r.pool.position(&id(ALICE)).shares), 0);
    // Settled once.
    assert!(r
        .at(
            T0 + 3_800,
            Event::Settled {
                market: 2,
                d: 1,
                r: 1,
                position: 71
            }
        )
        .is_err());
}

#[test]
fn exits_are_paid_pro_rata_and_once() {
    let mut r = shortfall_pool();
    let exit = |who, x, position| Event::Exit {
        market: 1,
        id: id(who),
        x,
        position,
    };
    // floor(3 * 1_428_571_429 / 10) = floor(428_571_428.7) = 428_571_428.
    r.ok(T0 + 200, exit(DAVE, 3, 80));
    // floor(7 * 1_428_571_429 / 10) = floor(1_000_000_000.3) = 1_000_000_000.
    r.ok(T0 + 200, exit(ERIN, 7, 81));
    assert_eq!(r.pool.free(&id(DAVE)), 428_571_428);
    assert_eq!(r.pool.free(&id(ERIN)), 1_000_000_000);
    // 1_428_571_429 - 1_428_571_428: one atom left by rounding down.
    assert_eq!(r.pool.markets()[&1].shortfall.unwrap().left, 1);
    // The same position is paid once.
    let e = r.at(T0 + 200, exit(DAVE, 3, 80)).unwrap_err();
    assert!(e.0.contains("read already"), "{e}");
    // More recovery than the shortfall: capped at what is left.
    r.ok(T0 + 200, exit(FRANK, 7, 82));
    assert_eq!(r.pool.exits()[&(1, 82)].paid, Some(1));
    assert_eq!(r.pool.markets()[&1].shortfall.unwrap().left, 0);
    // No shortfall, no exit; not settled, no exit.
    r.ok(
        T0 + 200,
        Event::Settled {
            market: 2,
            d: 0,
            r: 10,
            position: 90,
        },
    );
    let at = |market| Event::Exit {
        market,
        id: id(DAVE),
        x: 1,
        position: 91,
    };
    assert!(r.at(T0 + 200, at(2)).is_err());
    assert!(r.at(T0 + 200, at(3)).is_err());
    assert!(r.at(T0 + 200, at(9)).is_err());
}

#[test]
fn a_new_epoch_after_a_wipe_out() {
    let mut r = Run::new(test_params(), &[(1, FAR), (2, FAR)]);
    r.price(T0, 10_000_000);
    r.fund_and_stake(T0, ALICE, AMBA);
    // d = 4: ceil(4 * 10^15 / 10^7) = 4 * 10^8.
    r.ok(
        T0 + 10,
        Event::Settled {
            market: 1,
            d: 4,
            r: 100,
            position: 1,
        },
    );
    assert_eq!(r.pool.amba(), 600_000_000);
    // A share is worth 0.6 atoms: 3 * 10^8 * 10^9 / (6 * 10^8) = 5 * 10^8 shares.
    r.fund_and_stake(T0 + 10, BOB, 300_000_000);
    assert_eq!(r.pool.position(&id(BOB)).shares, 500_000_000);
    // 9 * 10^8 atoms over 1.5 * 10^9 shares: 6 * 10^8 and 3 * 10^8.
    assert_eq!(
        r.pool.amba_of(r.pool.position(&id(ALICE)).shares),
        600_000_000
    );
    assert_eq!(
        r.pool.amba_of(r.pool.position(&id(BOB)).shares),
        300_000_000
    );
    // d = 1_000 asks 10^11 atoms: every one of the 9 * 10^8.
    r.ok(
        T0 + 20,
        Event::Settled {
            market: 2,
            d: 1_000,
            r: 2_000,
            position: 1,
        },
    );
    assert_eq!((r.pool.amba(), r.pool.shares()), (0, 1_500_000_000));
    assert_eq!(r.pool.epoch(), 0);
    // The next stake starts epoch 1, one share an atom; the old shares are
    // worth nothing.
    r.fund_and_stake(T0 + 30, CAROL, 200_000_000);
    assert_eq!(r.pool.epoch(), 1);
    assert_eq!((r.pool.amba(), r.pool.shares()), (200_000_000, 200_000_000));
    assert_eq!(r.pool.position(&id(CAROL)).shares, 200_000_000);
    assert_eq!(r.pool.position(&id(ALICE)).shares, 0);
    assert!(r
        .at(
            T0 + 30,
            Event::StartUnstake {
                id: id(ALICE),
                shares: None
            }
        )
        .is_err());
}

#[test]
fn test_events_only_on_a_test_chain() {
    let mut r = Run::new(Params::SOLANA, &[(1, FAR)]);
    assert!(r.at(T0, Event::Price { price: 1 }).is_err());
    assert!(r
        .at(
            T0,
            Event::TestAmba {
                id: id(ALICE),
                amount: 1
            }
        )
        .is_err());
    assert_eq!(r.pool.price(), None);
    assert_eq!(r.pool.free(&id(ALICE)), 0);
}

/// Through the binary's own parsing path ([`Replay::feed_bytes`]), then the
/// binary itself.
#[test]
fn a_short_log_through_the_service() {
    let a = hex_id(0xaa);
    let text = format!(
        "1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR},2:{FAR}\n\
         2 {T0} test_amba id={a} amount=400000000000\n\
         3 {T0} price price=1000000000\n\
         4 {T0} stake id={a} amount=300000000000\n\
         5 {} unstake id={a}\n\
         6 {} price price=1000000000\n",
        T0 + 100,
        T0 + 3_600
    );
    // Every line reads back as written.
    for line in text.lines() {
        assert_eq!(parse_line(line).unwrap().text(), line);
    }
    let mut replay = Replay::new();
    let (used, result) = replay.feed_bytes(text.as_bytes());
    assert_eq!((used, result), (text.len(), Ok(())));
    // 300_000 over two markets.
    assert_eq!(
        rows_of(&replay),
        vec![(1, 1, 0), (2, 1, 0), (1, 2, 150_000), (2, 2, 150_000)]
    );
    assert_eq!(replay.refused.len(), 1);
    assert_eq!(
        (replay.refused[0].pos, replay.refused[0].kind),
        (5, "unstake")
    );
    let status = replay.status_json(&[]);
    for want in [
        "\"pos\":6,",
        "\"capacity\":300000,",
        "\"allocated\":0,",
        "\"open\":[1,2]",
        "\"line\":{\"n\":2,\"value\":150000}",
        "\"stopped\":null",
        "\"refused\":[{\"pos\":5,",
        &format!("{{\"id\":\"{a}\",\"free\":100000000000,\"shares\":300000000000,"),
    ] {
        assert!(status.contains(want), "{want} in {status}");
    }
    // A partial line waits; two services on one log agree; another log not.
    let mut other = Replay::new();
    let (used, _) = other.feed_bytes(format!("{text}7 {} price pri", T0 + 3_600).as_bytes());
    assert_eq!(used, text.len());
    assert_eq!(other.fingerprint(), replay.fingerprint());
    let mut third = Replay::new();
    let (_, result) = third.feed_bytes(text.replace("300000000000", "300000000001").as_bytes());
    assert!(result.is_ok());
    assert_ne!(third.fingerprint(), replay.fingerprint());
    // A line it can't parse stops it for good.
    let (_, result) = other.feed_bytes(format!("7 {} price prize=1\n", T0 + 3_600).as_bytes());
    assert!(result.is_err());
    assert!(other
        .feed(&format!("7 {} price price=1", T0 + 3_600))
        .is_err());
    assert!(other
        .status_json(&[])
        .contains("\"stopped\":\"line 7: price"));
    // So do positions out of order and time going back.
    for bad in [
        format!("8 {} price price=1", T0 + 3_600),
        format!("7 {} price price=1", T0 + 3_599),
    ] {
        let mut s = Replay::new();
        assert!(s.feed_bytes(text.as_bytes()).1.is_ok());
        assert!(s.feed(&bad).is_err(), "{bad}");
    }
    assert!(matches!(
        parse_line(&format!("1 {T0} genesis {GENESIS_PARAMS} markets="))
            .unwrap()
            .record,
        Record::Genesis(_)
    ));
    let shares_of = |s: &str| match parse_line(&format!("9 9 start_unstake id={a} shares={s}"))
        .unwrap()
        .record
    {
        Record::Event(Event::StartUnstake { shares, .. }) => shares,
        other => panic!("{other:?}"),
    };
    assert_eq!(shares_of("max"), None);
    assert_eq!(shares_of("18446744073709551615"), None, "u64::MAX is max");
    assert_eq!(shares_of("5"), Some(5));
    for bad in [
        "9 9 start_unstake id=".to_string(),
        format!("9 9 stake  id={a} amount=5"),
        format!("9 9 stake id={a} amount=+5"),
        format!("9 9 stake id={a} amount=5 amount=5"),
        format!("9 9 stake id={a} amount=5 x=1"),
        format!("9 9 stake id={a}"),
    ] {
        assert!(parse_line(&bad).is_err(), "{bad}");
    }

    // The binary: check, run, a restart, more lines, a line it can't parse.
    let dir = std::env::temp_dir().join(format!("credit-svc-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (log, ring, status) = (
        dir.join("pool.log"),
        dir.join("ring.bin"),
        dir.join("status.json"),
    );
    std::fs::write(&log, &text).unwrap();
    let bin = &service_binary();
    let out = std::process::Command::new(bin)
        .args(["check", "--log", log.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    let printed = String::from_utf8(out.stdout).unwrap();
    assert_eq!(printed.trim_end(), replay.status_json(&[]));
    let run = || {
        std::process::Command::new(bin)
            .args(["run", "--me", "2", "--log"])
            .arg(&log)
            .arg("--ring")
            .arg(&ring)
            .arg("--status")
            .arg(&status)
            .status()
            .unwrap()
    };
    assert!(run().success());
    let bytes = std::fs::read(&ring).unwrap();
    assert_eq!(
        bytes.len(),
        4 * 64,
        "64 bytes a row, as tensor-oracle-svc run"
    );
    // Row 3: market 1, op 7, source 0, n 2, value 150_000, little-endian.
    let mut row = [0u8; 64];
    row[0..4].copy_from_slice(&1u32.to_le_bytes());
    row[4] = 7;
    row[8..16].copy_from_slice(&2u64.to_le_bytes());
    row[16..24].copy_from_slice(&150_000u64.to_le_bytes());
    assert_eq!(bytes[128..192], row);
    let st = std::fs::read_to_string(&status).unwrap();
    assert!(
        st.starts_with("{\"me\":2,\"ringFile\":4,\"posted\":0,\"pos\":6,"),
        "{st}"
    );
    // A restart appends nothing.
    assert!(run().success());
    assert_eq!(std::fs::read(&ring).unwrap(), bytes);
    // Stale an hour later: both lines fall to 0, rows 5 and 6.
    let more = format!("7 {} cancel_unstake id={a}\n", T0 + 3_600 + 3_601);
    std::fs::OpenOptions::new()
        .append(true)
        .open(&log)
        .unwrap()
        .write_all(more.as_bytes())
        .unwrap();
    assert!(run().success());
    let grown = std::fs::read(&ring).unwrap();
    assert_eq!(grown.len(), 6 * 64);
    assert_eq!(grown[..256], bytes[..]);
    // A line it can't parse: it stops (exit 2), the reason in its status.
    std::fs::OpenOptions::new()
        .append(true)
        .open(&log)
        .unwrap()
        .write_all(b"8 1 bogus\n")
        .unwrap();
    assert_eq!(run().code(), Some(2));
    let st = std::fs::read_to_string(&status).unwrap();
    assert!(
        st.contains("\"stopped\":\"line 8: not a pool event"),
        "{st}"
    );
    assert_eq!(std::fs::read(&ring).unwrap().len(), 6 * 64);
    // A ring file that is not this log's: it stops.
    std::fs::write(&ring, [1u8; 64]).unwrap();
    std::fs::write(&log, &text).unwrap();
    assert_eq!(run().code(), Some(2));
    assert!(std::fs::read_to_string(&status)
        .unwrap()
        .contains("\"ringError\""));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Where the built service is: as `tests/pipe.rs` finds its scanner (Cargo
/// names it at run time or at compile time depending on its version and on a
/// separate build directory, and `cargo clippy --all-targets` at neither).
fn service_binary() -> std::path::PathBuf {
    let name = "tensor-credit-svc";
    let mut places: Vec<std::path::PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("CARGO_BIN_EXE_tensor-credit-svc") {
        places.push(p.into());
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_tensor-credit-svc") {
        places.push(p.into());
    }
    if let Some(d) = std::env::current_exe()
        .unwrap()
        .parent()
        .and_then(|d| d.parent())
    {
        places.push(d.join(name));
    }
    places
        .into_iter()
        .find(|p| p.is_file())
        .expect("the tensor-credit-svc binary, built beside the tests")
}

// ------------------------------------------------- carryover and bridge AMBA
// tensor/release/docs/bridge.md, section 5.2.

/// A made-up unbonding carryover entry: staked 250,000.123456789 AMBA,
/// unbonding since 2026-12-02 04:16:40 UTC (`unbond_ts`, the timer's start;
/// ARSUBD01 logs its end).
const UNBONDING_AMOUNT: u64 = 250_000_123_456_789;
const UNBONDING_TS: u64 = 1_796_185_000;
/// 2026-12-03 03:00:00 UTC: the pool's clock in these tests.
const DEC3: u64 = 1_796_266_800;
const WEEK: u64 = 604_800;

fn carry(who: u8, total: u64, unbond_ts: u64) -> Event {
    Event::Carryover {
        id: id(who),
        total,
        unbond_ts,
        slot: 7,
        owner: None,
    }
}

/// Back to the account's bridge AMBA cash (all zero bytes: stays there).
fn withdraw(who: u8, amount: u64) -> Event {
    Event::WithdrawAmba {
        id: id(who),
        amount,
        destination: [0; 32],
    }
}

/// A production pool (no test events) whose clock starts at `DEC3`.
fn real_pool() -> Run {
    let g = Genesis {
        params: Params::SOLANA,
        markets: vec![(1, DEC3 + 10_000_000)],
        balances: Vec::new(),
        stakes: Vec::new(),
    };
    Run {
        pool: Pool::genesis(1, DEC3, &g).unwrap(),
        pos: 1,
    }
}

/// `ok` for a pool with vault AMBA: the ledger holds the supply.
fn ok_flow(r: &mut Run, time: u64, event: Event) {
    r.at(time, event)
        .unwrap_or_else(|e| panic!("{event:?} at {time}: {e}"));
    assert_eq!(r.pool.supply(), r.pool.total());
}

#[test]
fn carryover_credits_once_and_stakes_on_a_real_chain() {
    let mut r = real_pool();
    // Accepted with test_price 0: real AMBA. An empty pool: one share an atom.
    ok_flow(&mut r, DEC3, carry(ALICE, 3_000 * AMBA, 0));
    let p = r.pool.position(&id(ALICE));
    assert_eq!((p.shares, p.unbonding), (3_000 * u128::from(AMBA), 0));
    assert_eq!(r.pool.amba(), 3_000 * AMBA);
    assert_eq!(r.pool.free(&id(ALICE)), 0);
    assert_eq!(r.pool.flow(&id(ALICE)).carried, 3_000 * AMBA);
    assert_eq!(r.pool.minted(), 0, "carried AMBA is not test AMBA");
    // A resend and a lower total add nothing (refusals).
    let before = r.pool.clone();
    assert!(r.at(DEC3 + 1, carry(ALICE, 3_000 * AMBA, 0)).is_err());
    assert!(r.at(DEC3 + 2, carry(ALICE, 2_000 * AMBA, 0)).is_err());
    assert_eq!(r.pool.position(&id(ALICE)), before.position(&id(ALICE)));
    assert_eq!(r.pool.amba(), before.amba());
    assert_eq!(r.pool.flow(&id(ALICE)), before.flow(&id(ALICE)));
    // A higher total credits the difference: 500 AMBA, 500 * 10^9 shares
    // (one share still one atom).
    ok_flow(&mut r, DEC3 + 3, carry(ALICE, 3_500 * AMBA, 0));
    assert_eq!(r.pool.position(&id(ALICE)).shares, 3_500 * u128::from(AMBA));
    assert_eq!(r.pool.flow(&id(ALICE)).carried, 3_500 * AMBA);
    let (c, b, o) = r.pool.flow_totals();
    assert_eq!((c, b, o), (3_500 * u128::from(AMBA), 0, 0));
}

#[test]
fn carryover_mints_shares_exactly_as_a_stake() {
    // After a shortfall a share is worth less than an atom (shortfall_pool:
    // amba 2_571_428_571 over 4 * 10^9 shares). 1 AMBA carried in gets
    // floor(10^9 * 4 * 10^9 / 2_571_428_571) = floor(1_555_555_555.8) shares.
    let mut carried = shortfall_pool();
    ok_flow(&mut carried, T0 + 200, carry(CAROL, AMBA, 0));
    assert_eq!(carried.pool.position(&id(CAROL)).shares, 1_555_555_555);
    let mut staked = shortfall_pool();
    staked.fund_and_stake(T0 + 200, CAROL, AMBA);
    assert_eq!(
        carried.pool.position(&id(CAROL)),
        staked.pool.position(&id(CAROL))
    );
    assert_eq!(carried.pool.shares(), staked.pool.shares());
    assert_eq!(carried.pool.amba(), staked.pool.amba());
    // The capacity counts it as a stake's.
    assert_eq!(carried.pool.capacity(), staked.pool.capacity());
}

#[test]
fn carryover_after_a_wipe_out_starts_the_new_epoch_as_a_stake() {
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    r.fund_and_stake(T0, ALICE, 10);
    r.price(T0, 1_000_000);
    // d = 1 at 1 USDC atom an AMBA: 10^9 atoms needed, all 10 taken.
    r.ok(
        T0,
        Event::Settled {
            market: 1,
            d: 1,
            r: 1,
            position: 5,
        },
    );
    assert_eq!(r.pool.amba(), 0);
    ok_flow(&mut r, T0 + 1, carry(BOB, 7, 0));
    assert_eq!(r.pool.epoch(), 1);
    assert_eq!(r.pool.position(&id(ALICE)).shares, 0);
    assert_eq!(r.pool.position(&id(BOB)).shares, 7);
}

#[test]
fn the_snapshots_unbonding_entry_keeps_its_solana_timer() {
    let mut r = real_pool();
    ok_flow(&mut r, DEC3, carry(ALICE, 1_000 * AMBA, 0));
    ok_flow(
        &mut r,
        DEC3 + 10,
        carry(DAVE, UNBONDING_AMOUNT, UNBONDING_TS),
    );
    let p = r.pool.position(&id(DAVE));
    assert_eq!(p.shares, u128::from(UNBONDING_AMOUNT));
    assert_eq!(p.unbonding, p.shares, "all of it unbonding");
    assert_eq!(p.unbond_ts, UNBONDING_TS, "the Solana start, not the L1's");
    // It backs no capacity: the active AMBA is Alice's alone.
    assert_eq!(r.pool.active_amba(), 1_000 * AMBA);
    // Its 7 days end at 2026-12-09 04:16:40 UTC = 1_796_789_800.
    assert_eq!(UNBONDING_TS + WEEK, 1_796_789_800);
    assert!(r
        .at(UNBONDING_TS + WEEK - 1, Event::Unstake { id: id(DAVE) })
        .is_err());
    assert_eq!(r.pool.free(&id(DAVE)), 0);
    ok_flow(&mut r, UNBONDING_TS + WEEK, Event::Unstake { id: id(DAVE) });
    assert_eq!(r.pool.free(&id(DAVE)), UNBONDING_AMOUNT);
    assert_eq!(r.pool.position(&id(DAVE)).shares, 0);
    // Out to the carryover vault: all of it, once.
    ok_flow(
        &mut r,
        UNBONDING_TS + WEEK,
        withdraw(DAVE, UNBONDING_AMOUNT),
    );
    assert_eq!(r.pool.free(&id(DAVE)), 0);
    assert_eq!(r.pool.flow(&id(DAVE)).out, UNBONDING_AMOUNT);
    assert!(r.at(UNBONDING_TS + WEEK, withdraw(DAVE, 1)).is_err());
}

#[test]
fn carried_unbonding_keeps_the_later_of_two_timers() {
    let mut r = real_pool();
    let t1 = DEC3 - 1_000;
    ok_flow(&mut r, DEC3, carry(ALICE, 100, t1));
    // Earlier start: kept t1 (the later).
    ok_flow(&mut r, DEC3, carry(ALICE, 150, t1 - 500));
    assert_eq!(r.pool.position(&id(ALICE)).unbond_ts, t1);
    assert_eq!(r.pool.position(&id(ALICE)).unbonding, 150);
    // Later start: the timer moves to it.
    ok_flow(&mut r, DEC3, carry(ALICE, 170, t1 + 300));
    assert_eq!(r.pool.position(&id(ALICE)).unbond_ts, t1 + 300);
    assert_eq!(r.pool.position(&id(ALICE)).unbonding, 170);
    // No timer: active shares, the unbonding ones untouched.
    ok_flow(&mut r, DEC3, carry(ALICE, 200, 0));
    let p = r.pool.position(&id(ALICE));
    assert_eq!((p.shares, p.unbonding, p.unbond_ts), (200, 170, t1 + 300));
    assert_eq!(r.pool.active_shares(), 30);
    assert!(r
        .at(t1 + 300 + WEEK - 1, Event::Unstake { id: id(ALICE) })
        .is_err());
    ok_flow(&mut r, t1 + 300 + WEEK, Event::Unstake { id: id(ALICE) });
    assert_eq!(r.pool.free(&id(ALICE)), 170);
}

#[test]
fn withdraw_amba_only_from_free_and_never_past_what_came_in() {
    let mut r = real_pool();
    let bridge = |total| Event::BridgeAmba { id: id(BOB), total };
    ok_flow(&mut r, DEC3, bridge(100));
    assert_eq!(r.pool.free(&id(BOB)), 100);
    // A resend and a lower total add nothing.
    assert!(r.at(DEC3, bridge(100)).is_err());
    assert!(r.at(DEC3, bridge(90)).is_err());
    assert_eq!(r.pool.free(&id(BOB)), 100);
    ok_flow(
        &mut r,
        DEC3,
        Event::Stake {
            id: id(BOB),
            amount: 60,
        },
    );
    // Only free AMBA leaves: 40 of it.
    assert!(r.at(DEC3, withdraw(BOB, 41)).is_err());
    assert!(r.at(DEC3, withdraw(BOB, 0)).is_err());
    ok_flow(&mut r, DEC3, withdraw(BOB, 40));
    assert_eq!(r.pool.free(&id(BOB)), 0);
    assert_eq!(r.pool.flow(&id(BOB)).out, 40);
    // Carried and bridged count as one total in.
    ok_flow(&mut r, DEC3, carry(BOB, 30, 0));
    ok_flow(&mut r, DEC3, bridge(110));
    assert_eq!(r.pool.free(&id(BOB)), 10);
    assert!(r.at(DEC3, withdraw(BOB, 11)).is_err());
    ok_flow(&mut r, DEC3, withdraw(BOB, 10));
    // 60 + 30 staked; start, wait the week, unstake: 90 free.
    ok_flow(
        &mut r,
        DEC3,
        Event::StartUnstake {
            id: id(BOB),
            shares: None,
        },
    );
    ok_flow(&mut r, DEC3 + WEEK, Event::Unstake { id: id(BOB) });
    assert_eq!(r.pool.free(&id(BOB)), 90);
    // In 140, out 50: 90 more at most, and that is what is free. A token
    // account as the destination: the gateway's bridge withdrawal next (the
    // pool's rule is the same).
    let paid_out = Event::WithdrawAmba {
        id: id(BOB),
        amount: 60,
        destination: [9; 32],
    };
    ok_flow(&mut r, DEC3 + WEEK, paid_out);
    ok_flow(&mut r, DEC3 + WEEK, withdraw(BOB, 30));
    assert_eq!(
        r.pool.flow(&id(BOB)),
        tensor_model::credit::Flow {
            carried: 30,
            bridged: 110,
            out: 140,
        }
    );
    assert_eq!(r.pool.supply(), 0);
    assert_eq!(r.pool.total(), 0);
}

#[test]
fn amba_from_no_vault_never_leaves() {
    // Test AMBA (and a creditor's recovery, which the pool pays from staked
    // AMBA) is free AMBA that came in from no vault: none of it leaves.
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    r.ok(
        T0,
        Event::TestAmba {
            id: id(CAROL),
            amount: 50,
        },
    );
    assert!(r.at(T0, withdraw(CAROL, 1)).is_err());
    assert_eq!(r.pool.free(&id(CAROL)), 50);
    ok_flow(
        &mut r,
        T0,
        Event::BridgeAmba {
            id: id(CAROL),
            total: 5,
        },
    );
    assert!(r.at(T0, withdraw(CAROL, 6)).is_err());
    ok_flow(&mut r, T0, withdraw(CAROL, 5));
    assert_eq!(r.pool.free(&id(CAROL)), 50);
}

#[test]
fn base58_addresses() {
    assert_eq!(base58(&[0; 32]), "1".repeat(32));
    assert_eq!(parse_address(&"1".repeat(32)), Ok([0; 32]));
    for owner in [
        "C1xaUAB3HLVv4R44YsefmVBa34fPF1ntrY5s3iTsNkB",
        "4YB8zpSkshUdudGp4Y8eFkZj7QanCvAKsNoQfc87haSo",
        "BPePhbRSwiNA4dqKoJNd2End5MALXBr78zriahGNcKUg",
        "2XLGAUq7KioSjqYrrDdSKfoyVYfGgp48kaBqHAhiMs5X",
    ] {
        assert_eq!(base58(&parse_address(owner).unwrap()), owner);
    }
    let mut one = [0u8; 32];
    one[31] = 1;
    assert_eq!(base58(&one), format!("{}2", "1".repeat(31)));
    // Vectors from bridge.py's b58encode / b58decode (an independent coder).
    let hex32 = |h: &str| -> [u8; 32] {
        let mut out = [0u8; 32];
        for (k, b) in out.iter_mut().enumerate() {
            *b = u8::from_str_radix(&h[2 * k..2 * k + 2], 16).unwrap();
        }
        out
    };
    assert_eq!(
        base58(&hex32(
            "59b5f6903ddade125435a9aa0e6464d6761cedb04d68abc0a2f71fec74029332"
        )),
        "73CDReSu4QeFBR9efqzy4RBv5MhWDkgyNPnfU5Yr42xq"
    );
    assert_eq!(
        parse_address("C1xaUAB3HLVv4R44YsefmVBa34fPF1ntrY5s3iTsNkB"),
        Ok(hex32(
            "02d278ed1d15e2d3183d2df0e4ff7f9eafb063f3f5a9ba0e4ae68524a961b34c"
        ))
    );
    for bad in [
        "".to_string(),
        "0".repeat(32),                 // 0 is not in the alphabet
        "1".repeat(31),                 // 31 bytes
        format!("1{}", "z".repeat(43)), // more than 32 bytes
        "C1xaUAB3HLVv4R44YsefmVBa34fPF1ntrY5s3iTsNkI".to_string(), // I
    ] {
        assert!(parse_address(&bad).is_err(), "{bad}");
    }
}

#[test]
fn the_new_lines_read_back_and_parse_strictly() {
    let a = hex_id(0xaa);
    let dest = "C1xaUAB3HLVv4R44YsefmVBa34fPF1ntrY5s3iTsNkB";
    for line in [
        format!("9 9 carryover id={a} total=123456789000000 unbond_ts=1796789800 slot=380000000"),
        format!("9 9 bridge_amba id={a} total=5"),
        format!("9 9 withdraw_amba id={a} amount=5 destination={dest}"),
        format!(
            "9 9 withdraw_amba id={a} amount=5 destination={}",
            "1".repeat(32)
        ),
    ] {
        assert_eq!(parse_line(&line).unwrap().text(), line);
    }
    match parse_line(&format!(
        "9 9 withdraw_amba id={a} amount=5 destination={dest}"
    ))
    .unwrap()
    .record
    {
        Record::Event(Event::WithdrawAmba { destination, .. }) => {
            assert_eq!(base58(&destination), dest);
        }
        other => panic!("{other:?}"),
    }
    for bad in [
        format!("9 9 carryover id={a} total=5 unbond_ts=0"),
        format!("9 9 carryover id={a} total=5 unbond_ts=0 slot=1 x=1"),
        format!("9 9 bridge_amba id={a} amount=5"),
        format!("9 9 withdraw_amba id={a} amount=5"),
        format!("9 9 withdraw_amba id={a} amount=5 source=bridge destination={dest}"),
        format!("9 9 withdraw_amba id={a} amount=5 destination=wallet"),
        format!("9 9 withdraw_amba id={a} amount=5 destination=1{dest}"),
    ] {
        assert!(parse_line(&bad).is_err(), "{bad}");
    }
}

/// A log of every older kind of line keeps the fingerprint and status the
/// pool had before the vaults' events existed: the golden is
/// `tensor-credit-svc check` of this log built at 2cd2610e6 (before them),
/// and the status the new build prints for it was byte-identical then.
#[test]
fn a_log_without_vault_events_keeps_its_fingerprint() {
    let (a, b) = (hex_id(0xaa), hex_id(0xbb));
    let f = 11_000_000;
    let text = format!(
        "1 {T0} genesis {GENESIS_PARAMS} markets=1:{f},2:{f}\n\
         2 {T0} test_amba id={a} amount=400000000000\n\
         3 {T0} price price=1000000000\n\
         4 {T0} stake id={a} amount=300000000000\n\
         5 1000100 unstake id={a}\n\
         6 1003600 price price=1000000000\n\
         7 1003600 test_amba id={b} amount=5000000000\n\
         8 1003600 stake id={b} amount=5000000000\n\
         9 1003700 lent market=1 lent=100000 position=40\n\
         10 1003700 start_unstake id={b} shares=max\n\
         11 1003800 cancel_unstake id={b}\n\
         12 1003900 settled market=2 d=10 r=1000 position=50\n\
         13 1003900 exit market=2 id={b} x=3 position=51\n\
         14 1004000 start_unstake id={a} shares=1000\n"
    );
    let mut replay = Replay::new();
    assert_eq!(replay.feed_bytes(text.as_bytes()).1, Ok(()));
    assert_eq!(
        replay
            .fingerprint()
            .map(|d| d.iter().map(|b| format!("{b:02x}")).collect::<String>()),
        Some("297cfbea70828edb180c1da353b88a961bcdf1bf6398d907c37849c6e6184941".to_string())
    );
    let status = replay.status_json(&[]);
    assert!(
        !status.contains("flows") && !status.contains("carried"),
        "{status}"
    );
    // One vault line changes it, and shows the flows.
    let mut more = replay.clone();
    assert!(more
        .feed(&format!("15 1004000 bridge_amba id={a} total=1"))
        .is_ok());
    assert_ne!(more.fingerprint(), replay.fingerprint());
    let status = more.status_json(&[]);
    assert!(
        status.contains("\"carried\":0,\"bridged\":1,\"out\":0}")
            && status.contains("\"flows\":{\"carried\":0,\"bridged\":1,\"out\":0,"),
        "{status}"
    );
}

// --------------------------------------- carried stake from genesis, the feed
// tensor/release/docs/bridge.md, section 5.2. The owner keys below are made up.

const OWNER_A: &str = "C1xaUAB3HLVv4R44YsefmVBa34fPF1ntrY5s3iTsNkB";
const OWNER_B: &str = "BPePhbRSwiNA4dqKoJNd2End5MALXBr78zriahGNcKUg";

fn owner(b58: &str) -> [u8; 32] {
    parse_address(b58).unwrap()
}

fn claim(who: u8, total: u64, from: &str) -> Event {
    Event::Carryover {
        id: id(who),
        total,
        unbond_ts: 0,
        slot: 9,
        owner: Some(owner(from)),
    }
}

/// A pool whose genesis stakes A 100 atoms (active) and B 50 (unbonding from
/// `UNBONDING_TS`), `params` its parameters.
fn carried_pool(params: Params, a: u64, b: u64) -> Run {
    let g = Genesis {
        params,
        markets: vec![(1, DEC3 + 10_000_000)],
        balances: Vec::new(),
        stakes: vec![(owner(OWNER_A), a, 0), (owner(OWNER_B), b, UNBONDING_TS)],
    };
    Run {
        pool: Pool::genesis(1, DEC3, &g).unwrap(),
        pos: 1,
    }
}

#[test]
fn the_placeholder_id_is_the_owners_hash() {
    // sha256("amoeba/carryover/owner/v1" || owner), hashed here from the spec.
    let mut bytes = b"amoeba/carryover/owner/v1".to_vec();
    bytes.extend_from_slice(&owner(OWNER_A));
    let want = tensor_model::order::sha256(&bytes);
    assert_eq!(placeholder(&owner(OWNER_A)).0, want);
    assert_ne!(placeholder(&owner(OWNER_A)), placeholder(&owner(OWNER_B)));
    // The same from Python's hashlib (the gateway's side, carryover.placeholder).
    assert_eq!(
        hex_id_of(&placeholder(&owner(OWNER_A))),
        "f25e0872c2597d46aa26c006573dac09c6a065159c378cdcf384f9f6226f8b27"
    );
}

fn hex_id_of(id: &Id) -> String {
    id.0.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn genesis_stake_counts_from_the_start_and_a_claim_moves_it() {
    let mut r = carried_pool(Params::SOLANA, 100, 50);
    let (pa, pb) = (placeholder(&owner(OWNER_A)), placeholder(&owner(OWNER_B)));
    // An empty pool: one share an atom; B's are unbonding from its Solana start.
    assert_eq!(r.pool.position(&pa).shares, 100);
    let b = r.pool.position(&pb);
    assert_eq!((b.shares, b.unbonding, b.unbond_ts), (50, 50, UNBONDING_TS));
    assert_eq!(r.pool.amba(), 150);
    assert_eq!(r.pool.active_amba(), 100, "unbonding stake backs nothing");
    assert_eq!(r.pool.unclaimed(), (2, 150, 150));
    assert_eq!(r.pool.minted(), 0);
    assert_eq!(r.pool.supply(), r.pool.total());
    // A claim of A to Alice whose staked part is not A's genesis stake: refused.
    assert!(r.at(DEC3 + 1, claim(ALICE, 99, OWNER_A)).is_err());
    // The right one moves the shares: nothing minted, the pool unchanged.
    ok_flow(&mut r, DEC3 + 2, claim(ALICE, 100, OWNER_A));
    assert_eq!(r.pool.position(&id(ALICE)).shares, 100);
    assert_eq!(r.pool.position(&pa).shares, 0);
    assert_eq!(r.pool.flow(&id(ALICE)).carried, 100);
    assert_eq!(r.pool.flow(&pa).carried, 0);
    assert_eq!((r.pool.amba(), r.pool.shares()), (150, 150));
    assert_eq!(r.pool.unclaimed(), (1, 50, 50));
    // Again (a resend, or another claim naming A): refused.
    assert!(r.at(DEC3 + 3, claim(ALICE, 100, OWNER_A)).is_err());
    assert!(r.at(DEC3 + 3, claim(BOB, 100, OWNER_A)).is_err());
    // B's unbonding shares move with their timer: unstake at the timer's end.
    ok_flow(&mut r, DEC3 + 4, claim(BOB, 50, OWNER_B));
    let p = r.pool.position(&id(BOB));
    assert_eq!((p.shares, p.unbonding, p.unbond_ts), (50, 50, UNBONDING_TS));
    assert_eq!(r.pool.unclaimed(), (0, 0, 0));
    assert!(r
        .at(UNBONDING_TS + WEEK - 1, Event::Unstake { id: id(BOB) })
        .is_err());
    ok_flow(&mut r, UNBONDING_TS + WEEK, Event::Unstake { id: id(BOB) });
    assert_eq!(r.pool.free(&id(BOB)), 50);
    // It can leave: what came in to Bob is its carried 50.
    ok_flow(&mut r, UNBONDING_TS + WEEK, withdraw(BOB, 50));
    // A claim with no genesis owner mints as before.
    ok_flow(&mut r, UNBONDING_TS + WEEK, carry(CAROL, 10, 0));
    assert_eq!(r.pool.position(&id(CAROL)).shares, 10);
}

#[test]
fn a_shortfall_before_the_claim_takes_from_the_placeholder_pro_rata() {
    // Genesis: A 3 AMBA, B 0 (left out: only A). Bob stakes 1 AMBA. A
    // shortfall of 10 USDC atoms at 7 USDC atoms an AMBA sets aside
    // ceil(10 * 10^15 / 7_000_000) = 1_428_571_429 atoms of the 4 * 10^9:
    // 2_571_428_571 stay, A's placeholder 3/4 of them (1_928_571_428),
    // Bob's 1/4 (642_857_142), as shortfall_pool's Alice and Bob.
    let g = Genesis {
        params: test_params(),
        markets: vec![(1, FAR)],
        balances: Vec::new(),
        stakes: vec![(owner(OWNER_A), 3 * AMBA, 0)],
    };
    let mut r = Run {
        pool: Pool::genesis(1, T0, &g).unwrap(),
        pos: 1,
    };
    // (ok_flow: the ledger holds the supply, the genesis stake counted in it.)
    ok_flow(
        &mut r,
        T0,
        Event::TestAmba {
            id: id(BOB),
            amount: AMBA,
        },
    );
    ok_flow(
        &mut r,
        T0,
        Event::Stake {
            id: id(BOB),
            amount: AMBA,
        },
    );
    ok_flow(&mut r, T0, Event::Price { price: 7_000_000 });
    ok_flow(
        &mut r,
        T0 + 100,
        Event::Settled {
            market: 1,
            d: 10,
            r: 1_000,
            position: 50,
        },
    );
    let pa = placeholder(&owner(OWNER_A));
    assert_eq!(r.pool.amba_of(r.pool.position(&pa).shares), 1_928_571_428);
    assert_eq!(r.pool.unclaimed().2, 1_928_571_428);
    ok_flow(&mut r, T0 + 200, claim(ALICE, 3 * AMBA, OWNER_A));
    assert_eq!(
        r.pool.amba_of(r.pool.position(&id(ALICE)).shares),
        1_928_571_428
    );
    assert_eq!(r.pool.position(&id(BOB)).shares, u128::from(AMBA));
}

#[test]
fn fed_prices_only_with_the_feed_and_test_prices_only_on_a_test_chain() {
    let fed = Event::FeedPrice {
        price: 180_000_000,
        slot: 400_000_000,
    };
    let mut r = carried_pool(
        Params {
            price_feed: true,
            ..Params::SOLANA
        },
        100,
        50,
    );
    assert!(r.at(DEC3, Event::Price { price: 1 }).is_err());
    ok_flow(&mut r, DEC3, fed);
    assert_eq!(r.pool.price().unwrap().last, 180_000_000);
    let mut r = carried_pool(Params::SOLANA, 100, 50);
    assert!(r.at(DEC3, fed).is_err());
    assert_eq!(r.pool.price(), None);
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    assert!(r.at(T0, fed).is_err(), "a test chain takes no feed either");
}

#[test]
fn the_genesis_stakes_feed_and_owner_read_back() {
    let a = hex_id(0xaa);
    let genesis = format!(
        "1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR} stakes={OWNER_A}:100:0,{OWNER_B}:50:{UNBONDING_TS} \
         price_feed=meteora"
    );
    for line in [
        genesis.clone(),
        "9 9 price price=180000000 source=meteora slot=400000000".to_string(),
        format!("9 9 carryover id={a} total=100 unbond_ts=0 slot=5 owner={OWNER_A}"),
    ] {
        assert_eq!(parse_line(&line).unwrap().text(), line);
    }
    match parse_line(&genesis).unwrap().record {
        Record::Genesis(g) => {
            assert!(g.params.price_feed);
            assert_eq!(g.stakes[1], (owner(OWNER_B), 50, UNBONDING_TS));
        }
        other => panic!("{other:?}"),
    }
    for bad in [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR} price_feed=pyth"),
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR} stakes={OWNER_A}:100"),
        "9 9 price price=1 source=meteora".to_string(),
        "9 9 price price=1 slot=4".to_string(),
        "9 9 price price=1 source=pyth slot=4".to_string(),
        format!("9 9 carryover id={a} total=100 unbond_ts=0 slot=5 owner=x"),
    ] {
        assert!(parse_line(&bad).is_err(), "{bad}");
    }
    // Through the replay: the status shows the unclaimed stake and the feed, and
    // the placeholders name their owners; the fingerprint is not the plain
    // genesis's.
    let mut replay = Replay::new();
    assert!(replay
        .feed_bytes(
            format!("{genesis}\n2 {T0} price price=180000000 source=meteora slot=1\n").as_bytes()
        )
        .1
        .is_ok());
    let status = replay.status_json(&[]);
    for want in [
        "\"unclaimed\":{\"owners\":2,\"shares\":150,\"amba\":150}",
        "\"priceFeed\":\"meteora\"",
        &format!("\"carryoverOwner\":\"{OWNER_A}\""),
        "\"refused\":[]",
    ] {
        assert!(status.contains(want), "{want} in {status}");
    }
    let mut plain = Replay::new();
    assert!(plain
        .feed_bytes(format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR}\n").as_bytes())
        .1
        .is_ok());
    assert_ne!(plain.fingerprint(), replay.fingerprint());
}

// ------------------------------------ AMBA to a market chain's staking list
// The pool's side of the oracle's AMBA (credit.rs module documentation):
// `oracle_in` takes free AMBA, `oracle_out` gives back the list's payouts in
// order and never more than went to that chain. Values by hand.

const CHAIN_A: [u8; 32] = [0xc1; 32];
const CHAIN_B: [u8; 32] = [0xc2; 32];

fn oracle_in(who: u8, market: u32, chain: [u8; 32], account: u32, amount: u64) -> Event {
    Event::OracleIn {
        id: id(who),
        market,
        chain,
        account,
        amount,
    }
}

fn oracle_out(who: u8, chain: [u8; 32], account: u32, n: u64, amount: u64) -> Event {
    Event::OracleOut {
        id: id(who),
        market: 1,
        chain,
        account,
        n,
        amount,
    }
}

#[test]
fn oracle_in_takes_free_amba_only_and_out_returns_it_in_order() {
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    r.ok(
        T0,
        Event::TestAmba {
            id: id(ALICE),
            amount: 1_000,
        },
    );
    r.ok(
        T0,
        Event::TestAmba {
            id: id(BOB),
            amount: 500,
        },
    );
    r.ok(
        T0,
        Event::Stake {
            id: id(BOB),
            amount: 500,
        },
    );
    // Beyond free AMBA, staked shares (Bob's 500 are all staked), no market 2, nothing: refused, nothing moves.
    for e in [
        oracle_in(ALICE, 1, CHAIN_A, 7, 1_001),
        oracle_in(BOB, 1, CHAIN_A, 8, 1),
        oracle_in(ALICE, 2, CHAIN_A, 7, 1),
        oracle_in(ALICE, 1, CHAIN_A, 7, 0),
    ] {
        assert!(r.at(T0, e).is_err(), "{e:?}");
    }
    assert_eq!(r.pool.free(&id(ALICE)), 1_000);
    // 600 to chain A's list for account 7: free 1,000 - 600 = 400; the supply 1,500 - 600 = 900 = what the pool holds.
    r.at(T0, oracle_in(ALICE, 1, CHAIN_A, 7, 600)).unwrap();
    assert_eq!(r.pool.free(&id(ALICE)), 400);
    assert_eq!(r.pool.supply(), 900);
    assert_eq!(r.pool.supply(), r.pool.total());
    // Account 7 on chain A moves for Alice now: Bob may not send for it (once he has free AMBA).
    r.at(
        T0,
        Event::TestAmba {
            id: id(BOB),
            amount: 50,
        },
    )
    .unwrap();
    assert_eq!(
        r.at(T0, oracle_in(BOB, 1, CHAIN_A, 7, 50)),
        Err(Error(
            "that market chain's account moves AMBA for another id"
        ))
    );
    // Back: n is the running total. 250 (n 250), then a resend of it, a skipped total, past what went there, to
    // another id, from chain B (nothing went there): refused.
    r.at(T0, oracle_out(ALICE, CHAIN_A, 7, 250, 250)).unwrap();
    assert_eq!(r.pool.free(&id(ALICE)), 650);
    for e in [
        oracle_out(ALICE, CHAIN_A, 7, 250, 250),
        oracle_out(ALICE, CHAIN_A, 7, 400, 100),
        oracle_out(ALICE, CHAIN_A, 7, 601, 351),
        oracle_out(BOB, CHAIN_A, 7, 300, 50),
        oracle_out(ALICE, CHAIN_B, 7, 1, 1),
    ] {
        assert!(r.at(T0, e).is_err(), "{e:?}");
    }
    // The rest, 350 (n 600 = all that went there).
    r.at(T0, oracle_out(ALICE, CHAIN_A, 7, 600, 350)).unwrap();
    assert_eq!(r.pool.free(&id(ALICE)), 1_000);
    let f = r.pool.oracle_flows()[&(1, CHAIN_A)];
    assert_eq!((f.sent, f.returned), (600, 600));
    let a = r.pool.oracle_of(&id(ALICE));
    assert_eq!((a.sent, a.returned), (600, 600));
    assert_eq!(r.pool.supply(), 1_550);
    assert_eq!(r.pool.supply(), r.pool.total());
    assert_eq!(u128::from(r.pool.minted()), r.pool.total());
}

#[test]
fn oracle_lines_read_back_and_parse_strictly() {
    let a = hex_id(0xaa);
    let c = hex_id(0xc1);
    for line in [
        format!("9 9 oracle_in id={a} market=1 chain={c} account=7 amount=600"),
        format!("9 9 oracle_out id={a} market=1 chain={c} account=7 n=600 amount=350"),
    ] {
        assert_eq!(parse_line(&line).unwrap().text(), line);
    }
    for bad in [
        format!("9 9 oracle_in id={a} market=1 account=7 amount=600"),
        format!("9 9 oracle_in id={a} market=1 chain=c1 account=7 amount=600"),
        format!("9 9 oracle_in id={a} market=1 chain={c} account=7 amount=600 n=1"),
        format!("9 9 oracle_out id={a} market=1 chain={c} account=7 amount=350"),
    ] {
        assert!(parse_line(&bad).is_err(), "{bad}");
    }
}

/// A market chain's oracle service reads only the moves into its own list that the pool applied.
#[test]
fn the_pool_feed_gives_only_applied_moves_into_its_chain() {
    let (a, b) = (hex_id(0xaa), hex_id(0xbb));
    let (ca, cb) = (hex_id(0xc1), hex_id(0xc2));
    let log = format!(
        "1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR},2:{FAR}\n\
         2 {T0} test_amba id={a} amount=1000\n\
         3 {T0} oracle_in id={a} market=1 chain={ca} account=7 amount=600\n\
         4 {T0} oracle_in id={a} market=1 chain={ca} account=7 amount=600\n\
         5 {T0} oracle_in id={a} market=1 chain={cb} account=7 amount=100\n\
         6 {T0} oracle_in id={a} market=2 chain={ca} account=7 amount=100\n\
         7 {T0} test_amba id={b} amount=10\n\
         8 {T0} oracle_in id={b} market=1 chain={ca} account=9 amount=10\n\
         9 {T0} oracle_in id={a} market=1 chain={ca} account=7 amount=1"
    );
    let mut feed = tensor_model::credit::PoolFeed::new();
    // Line 4 is refused (400 left), 5 and 6 are other lists; line 9 has no newline yet.
    assert_eq!(
        feed.read(log.as_bytes(), 1, &CHAIN_A),
        vec![(3, 7, 600), (8, 9, 10)]
    );
    let more = format!("{log}\n");
    assert_eq!(feed.read(more.as_bytes(), 1, &CHAIN_A), vec![(9, 7, 1)]);
    assert_eq!(feed.read(more.as_bytes(), 1, &CHAIN_A), vec![]);
    assert_eq!(
        feed.pool().unwrap().free(&id(0xaa)),
        1000 - 600 - 100 - 100 - 1
    );
    // A log without these lines keeps its fingerprint (a_log_without_vault_events_keeps_its_fingerprint); one changes
    // it and shows the chains.
    let mut replay = Replay::new();
    assert!(replay.feed_bytes(more.as_bytes()).1.is_ok());
    let status = replay.status_json(&[]);
    assert!(
        status.contains("\"toOracle\":801,\"fromOracle\":0")
            && status.contains(&format!(
                "{{\"market\":1,\"chain\":\"{ca}\",\"sent\":611,\"returned\":0}}"
            )),
        "{status}"
    );
}

/// Every pool event the credit services read, the oracle services' feed reads too: on 2026-12-17 prod's oracle
/// services (built before `line_share` existed) stopped at the pool's first `line_share` line, so no move from
/// Earn into a board would have arrived. Roll `tensor-oracle-svc` with `tensor-credit-svc` whenever the pool log
/// gains a kind.
#[test]
fn the_pool_feed_reads_past_a_line_share() {
    let a = hex_id(ALICE);
    let ca = hex_id(0xc1);
    let log = format!(
        "1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR}\n\
         2 {T0} test_amba id={a} amount=1000\n\
         3 {T0} line_share bps=9500\n\
         4 {T0} oracle_in id={a} market=1 chain={ca} account=7 amount=600\n"
    );
    let mut feed = tensor_model::credit::PoolFeed::new();
    assert_eq!(feed.read(log.as_bytes(), 1, &CHAIN_A), vec![(4, 7, 600)]);
    assert_eq!(feed.stopped(), None);
}

#[test]
fn relisting_reuses_the_market_and_holds_its_share_until_trading_opens() {
    let (a, day) = (hex_id(ALICE), tensor_model::time::DAY);
    let first = T0 + 7 * day;
    let second = first + 7 * day;
    let third = second + 7 * day;
    let at = first + 90;
    let log = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR},6:{first}"),
        format!("2 {T0} test_amba id={a} amount=400000000000"),
        format!("3 {T0} price price=1000000000"),
        format!("4 {T0} stake id={a} amount=300000000000"),
        format!("5 {} price price=1000000000", T0 + 3600),
        format!("6 {} lent market=6 lent=150000 position=5", T0 + 3600),
        format!("7 {first} settled market=6 d=0 r=0 position=8"),
        format!("8 {first} relists market=6 at={at} expiry={second}"),
        format!("9 {} price price=1000000000", at - 1),
        format!("10 {at} price price=1000000000"),
        format!("11 {} price price=1000000000", second - day - 1),
        format!("12 {} price price=1000000000", second - day),
        format!("13 {second} settled market=6 d=0 r=0 position=18"),
        format!("14 {second} relists market=6 at={second} expiry={third}"),
        format!("15 {second} price price=1000000000"),
    ];
    let mut replay = Replay::new();
    for (i, line) in log.iter().enumerate() {
        assert_eq!(parse_line(line).unwrap().text(), *line);
        replay.feed(line).unwrap();
        let pool = replay.pool().unwrap();
        let m = &pool.markets()[&6];
        match i + 1 {
            8 => {
                assert!(!m.settled && !m.counted && m.shortfall.is_none());
                assert_eq!((m.expiry, m.lent, m.lent_position), (second, 0, None));
                assert_eq!(pool.open(), [1]);
            }
            9 | 12 => assert_eq!(pool.targets(), [(1, 300_000), (6, 0)]),
            10 | 11 | 15 => assert_eq!(pool.targets(), [(1, 150_000), (6, 150_000)]),
            14 => assert_eq!(m.expiry, third),
            _ => {}
        }
    }
    assert!(replay.refused.is_empty());
    // The daemon rebuilds the same rows and status on a restart from the text log.
    let dir = std::env::temp_dir().join(format!("credit-relists-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, ring, status) = (dir.join("pool.log"), dir.join("ring"), dir.join("status"));
    std::fs::write(&input, log.join("\n") + "\n").unwrap();
    for _ in 0..2 {
        let output = std::process::Command::new(service_binary())
            .args(["run", "--me", "1", "--log"])
            .arg(&input)
            .arg("--ring")
            .arg(&ring)
            .arg("--status")
            .arg(&status)
            .output()
            .unwrap();
        assert!(output.status.success());
        assert_eq!(std::fs::read(&ring).unwrap(), replay.row_bytes());
        let json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&status).unwrap()).unwrap();
        assert_eq!(
            json["fingerprint"],
            tensor_model::order::hex(&replay.fingerprint().unwrap())
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn refuses_invalid_relists_and_receipts_replayed_from_the_previous_week() {
    let mut r = Run::new(test_params(), &[(6, FAR)]);
    let relist = |market, at, expiry| Event::Relists { market, at, expiry };
    assert!(r.at(T0, relist(7, T0, FAR + 1)).is_err());
    assert!(r.at(T0, relist(6, T0, FAR + 1)).is_err());
    let settled = Event::Settled {
        market: 6,
        d: 0,
        r: 0,
        position: 40,
    };
    r.ok(T0, settled);
    for event in [
        relist(6, T0 - 1, FAR + 1),
        relist(6, FAR + 1, FAR + 1),
        relist(6, FAR + 2, FAR + 1),
        relist(6, T0, FAR - 1),
        relist(6, T0, FAR),
    ] {
        assert!(r.at(T0, event).is_err());
        assert!(r.pool.markets()[&6].settled);
        assert_eq!(r.pool.markets()[&6].expiry, FAR);
    }
    r.ok(T0, relist(6, T0, FAR + 1));
    assert!(r.at(T0, settled).is_err());
    assert!(r
        .at(
            T0,
            Event::Lent {
                market: 6,
                lent: 8,
                position: 39
            }
        )
        .is_err());
    r.ok(
        T0,
        Event::Lent {
            market: 6,
            lent: 8,
            position: 41,
        },
    );
    for bad in [
        "relists market=6 at=1",
        "relists market=6 expiry=5",
        "relists market=6 at=1 expiry=3 extra=4",
    ] {
        assert!(parse_line(&format!("9 9 {bad}")).is_err());
    }
}

#[test]
fn relisting_preserves_unpaid_and_queued_shortfalls_and_their_exit_positions() {
    let mut r = shortfall_pool(); // market 1 settled at position 50, d=10
    let t = T0 + 3800;
    r.ok(
        t,
        Event::Relists {
            market: 1,
            at: t,
            expiry: FAR + 1,
        },
    );
    assert!(r.pool.markets()[&1].shortfall.is_none());
    // Week two and week three settle while the price is stale. Both are still owed a set-aside.
    for (i, position) in [(1, 60), (2, 70)] {
        r.ok(
            t,
            Event::Settled {
                market: 1,
                d: 7,
                r: 100,
                position,
            },
        );
        r.ok(
            t,
            Event::Exit {
                market: 1,
                id: id(BOB),
                x: 7,
                position: position + 1,
            },
        );
        r.ok(
            t,
            Event::Relists {
                market: 1,
                at: t,
                expiry: FAR + i + 1,
            },
        );
    }
    // An exit from week one delivered late still draws from week one's reserve.
    r.ok(
        t,
        Event::Exit {
            market: 1,
            id: id(CAROL),
            x: 10,
            position: 51,
        },
    );
    assert_eq!(r.pool.exits()[&(1, 51)].paid, Some(1_428_571_429));
    assert_eq!(r.pool.exits()[&(1, 61)].paid, None);
    assert_eq!(r.pool.exits()[&(1, 71)].paid, None);
    r.price(t, 7_000_000);
    for position in [61, 71] {
        assert_eq!(r.pool.exits()[&(1, position)].paid, Some(AMBA));
    }
    assert!(r.pool.markets()[&1].shortfall.is_none());
    assert_eq!(r.pool.total(), u128::from(r.pool.minted()));
}

// ---- the spot house (unified contract 21): its line, its samples, what it holds back ------------------------------

const SPOT: u32 = 5;
const HOUSE: u32 = 0;

fn house(market: u32, account: u32) -> Event {
    // Contract 21.8's settings: 1% a 60 s window, a 20% band.
    Event::House {
        market,
        account,
        step_bps: 100,
        window_s: 60,
        band_bps: 2_000,
    }
}

/// A `house` line lists the spot section with no expiry, takes the equal
/// share of the capacity as any market (contract 21.8: no cap), and its lines
/// go out as HOUSE_LINE rows naming the house; every sample the pool applies
/// is a HOUSE_TARGET row with the settings, its count and the line's time.
#[test]
fn the_spot_house_takes_the_equal_share_and_every_sample() {
    use tensor_model::credit::{OP_HOUSE_LINE, OP_HOUSE_TARGET};
    let a = hex_id(ALICE);
    let log = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR}"),
        format!("2 {T0} test_amba id={a} amount=400000000000"),
        format!("3 {T0} price price=1000000000"),
        format!("4 {T0} stake id={a} amount=300000000000"),
        // The house: market 5 joins with expiry u64::MAX; its line 1 (0: the first hour) names account 0.
        format!(
            "5 {T0} house market={SPOT} account={HOUSE} step_bps=100 window_s=60 band_bps=2000"
        ),
        // The first hour done: 300_000 over two open markets, 150_000 each; the sample first.
        format!("6 {} price price=1000000000", T0 + 3_600),
        // A sample that moves nothing else: its HOUSE_TARGET row alone.
        format!("7 {} price price=1010000000", T0 + 3_610),
    ];
    let mut replay = Replay::new();
    for line in &log {
        replay.feed(line).unwrap();
    }
    assert!(replay.refused.is_empty(), "{:?}", replay.refused);
    let rows: Vec<_> = replay
        .rows
        .iter()
        .map(|r| {
            (
                r.market, r.op, r.n, r.value, r.account, r.price, r.nonce, r.r1,
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (1, OP_CREDIT, 1, 0, 0, 0, 0, 0),
            (SPOT, OP_HOUSE_LINE, 1, 0, HOUSE, 0, 0, 0),
            (
                SPOT,
                OP_HOUSE_TARGET,
                1,
                1_000_000_000,
                100,
                2_000,
                T0 + 3_600,
                60
            ),
            (1, OP_CREDIT, 2, 150_000, 0, 0, 0, 0),
            (SPOT, OP_HOUSE_LINE, 2, 150_000, HOUSE, 0, 0, 0),
            (
                SPOT,
                OP_HOUSE_TARGET,
                2,
                1_010_000_000,
                100,
                2_000,
                T0 + 3_610,
                60
            ),
        ]
    );
    let pool = replay.pool().unwrap();
    assert_eq!(pool.markets()[&SPOT].expiry, u64::MAX);
    assert_eq!(pool.open(), vec![1, SPOT]);
    // The ring bytes (contract 14.7): account at reserved 0..4, price 4..8, nonce 8..16, r1 16..24.
    let b = replay.rows[5].bytes();
    assert_eq!(&b[0..4], &SPOT.to_le_bytes());
    assert_eq!(b[4], OP_HOUSE_TARGET);
    assert_eq!(&b[24..28], &100u32.to_le_bytes());
    assert_eq!(&b[28..32], &2_000u32.to_le_bytes());
    assert_eq!(&b[32..40], &(T0 + 3_610).to_le_bytes());
    assert_eq!(&b[40..48], &60u64.to_le_bytes());
    assert!(b[48..].iter().all(|&x| x == 0));
    // A CREDIT row's bytes are as before: nothing past the account.
    assert!(replay.rows[3].bytes()[28..].iter().all(|&x| x == 0));
    // The status names the house.
    let status = replay.status_json(&[]);
    assert!(
        status.contains(&format!(
            "\"houses\":[{{\"market\":{SPOT},\"account\":{HOUSE},\"stepBps\":100,\"windowS\":60,\
             \"bandBps\":2000,\"samples\":2}}]"
        )),
        "{status}"
    );
}

/// What the house drew counts in what is lent, so the stakers' shares that
/// back it cannot leave (credit.rs `Unstake`, unchanged); a spot section never
/// nears its expiry, so it never holds an unstake by the window.
#[test]
fn stakers_cannot_unstake_what_the_spot_line_holds() {
    let mut r = Run::new(test_params(), &[]);
    r.fund_and_stake(T0, ALICE, 1_000 * AMBA);
    r.fund_and_stake(T0, BOB, 1_000 * AMBA);
    r.ok(T0, house(SPOT, HOUSE));
    r.price(T0, 1_000_000_000);
    let t1 = T0 + 3_600;
    r.tick(t1);
    assert_eq!(r.pool.capacity(), 2_000_000);
    assert_eq!(
        r.pool.targets(),
        vec![(SPOT, 2_000_000)],
        "the only open market: the whole capacity"
    );
    r.ok(
        t1,
        Event::StartUnstake {
            id: id(ALICE),
            shares: None,
        },
    );
    // The chain committed HOUSE_LINE with L' 1_500_000 (the gateway's `lent` line).
    r.ok(
        t1,
        Event::Lent {
            market: SPOT,
            lent: 1_500_000,
            position: 7,
        },
    );
    assert_eq!(r.pool.allocated(), 1_500_000);
    r.price(t1 + 604_800, 1_000_000_000);
    let unstake = Event::Unstake { id: id(ALICE) };
    let e = r.at(t1 + 604_800, unstake).unwrap_err();
    assert!(e.0.contains("credit lent"), "{e}");
    // The house repaid; the next line takes the line down to what stays: 1_000_000.
    r.ok(
        t1 + 604_800,
        Event::Lent {
            market: SPOT,
            lent: 1_000_000,
            position: 9,
        },
    );
    r.ok(t1 + 604_800, unstake);
    assert_eq!(r.pool.free(&id(ALICE)), 1_000 * AMBA);
    // A century later the spot section still holds nothing by the window.
    assert!(!r.pool.markets()[&SPOT].holds_unstaking(86_400, T0 + 100 * 365 * 86_400));
}

/// The house line's own refusals: no account, a window of 0 or past 2^32 - 1,
/// a market with an expiry (a futures one), another account than the bound
/// house. A later line for the same house changes the settings and keeps the
/// sample count.
#[test]
fn the_house_line_names_one_house_of_a_spot_section() {
    let mut r = Run::new(test_params(), &[(1, FAR)]);
    let e = r.at(T0, house(SPOT, u32::MAX)).unwrap_err();
    assert!(e.0.contains("account"), "{e}");
    for window_s in [0, 1 << 32] {
        let e = r
            .at(
                T0,
                Event::House {
                    market: SPOT,
                    account: HOUSE,
                    step_bps: 100,
                    window_s,
                    band_bps: 2_000,
                },
            )
            .unwrap_err();
        assert!(e.0.contains("window"), "{e}");
    }
    let e = r.at(T0, house(1, HOUSE)).unwrap_err();
    assert!(e.0.contains("spot section"), "{e}");
    r.ok(T0, house(SPOT, HOUSE));
    r.price(T0 + 10, 1_000_000_000);
    let e = r.at(T0 + 10, house(SPOT, HOUSE + 1)).unwrap_err();
    assert!(e.0.contains("another house"), "{e}");
    r.ok(
        T0 + 20,
        Event::House {
            market: SPOT,
            account: HOUSE,
            step_bps: 50,
            window_s: 120,
            band_bps: 1_000,
        },
    );
    let h = r.pool.houses()[&SPOT];
    assert_eq!(
        (h.step_bps, h.window_s, h.band_bps, h.samples),
        (50, 120, 1_000, 1)
    );
}

/// The line's text form reads back; a log without a house line keeps its
/// fingerprint and rows (no HOUSE_* row, every row a CREDIT one).
#[test]
fn the_house_line_reads_back_and_leaves_other_logs_alone() {
    let line =
        format!("9 {T0} house market={SPOT} account=7 step_bps=100 window_s=60 band_bps=2000");
    let parsed = parse_line(&line).unwrap();
    assert_eq!(parsed.text(), line);
    assert!(matches!(
        parsed.record,
        Record::Event(Event::House {
            market: SPOT,
            account: 7,
            step_bps: 100,
            window_s: 60,
            band_bps: 2_000
        })
    ));
    assert!(parse_line(&format!(
        "9 {T0} house market={SPOT} account=7 step_bps=100 window_s=60"
    ))
    .is_err());
    let a = hex_id(ALICE);
    let base = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets=1:{FAR}"),
        format!("2 {T0} test_amba id={a} amount=400000000000"),
        format!("3 {T0} price price=1000000000"),
        format!("4 {T0} stake id={a} amount=300000000000"),
    ];
    let (mut plain, mut housed) = (Replay::new(), Replay::new());
    for l in &base {
        plain.feed(l).unwrap();
        housed.feed(l).unwrap();
    }
    let fingerprint = plain.fingerprint();
    plain
        .feed(&format!("5 {} price price=1000000000", T0 + 3_600))
        .unwrap();
    assert!(plain.rows.iter().all(|r| r.op == OP_CREDIT));
    housed
        .feed(&format!(
            "5 {T0} house market={SPOT} account=0 step_bps=100 window_s=60 band_bps=2000"
        ))
        .unwrap();
    assert_ne!(
        housed.fingerprint(),
        fingerprint,
        "the house is in the state"
    );
    assert_eq!(
        {
            let mut again = Replay::new();
            for l in &base {
                again.feed(l).unwrap();
            }
            again.fingerprint()
        },
        fingerprint
    );
}

/// A restated house (a second `house` line, the gateway's once the breaker
/// released with the line held below its target) sends the market's line
/// again at its target, its next `n`; without it no row goes out while the
/// target stays within 1% of the last line sent.
#[test]
fn a_restated_house_sends_its_line_again() {
    use tensor_model::credit::OP_HOUSE_LINE;
    let a = hex_id(ALICE);
    let house =
        format!("house market={SPOT} account={HOUSE} step_bps=100 window_s=60 band_bps=2000");
    let log = [
        format!("1 {T0} genesis {GENESIS_PARAMS} markets="),
        format!("2 {T0} test_amba id={a} amount=300000000000000"),
        format!("3 {T0} stake id={a} amount=300000000000000"),
        format!("4 {T0} price price=200000000"),
        format!("5 {T0} {house}"),
        // The first hour done: 300,000 AMBA at 2 x 10^8 is 60,000,000, the only open market's.
        format!("6 {} price price=200000000", T0 + 3_600),
        format!("7 {} {house}", T0 + 3_610),
    ];
    let mut replay = Replay::new();
    for line in &log {
        replay.feed(line).unwrap();
    }
    assert!(replay.refused.is_empty(), "{:?}", replay.refused);
    let lines: Vec<_> = replay
        .rows
        .iter()
        .filter(|r| r.op == OP_HOUSE_LINE)
        .map(|r| (r.n, r.value, r.account))
        .collect();
    assert_eq!(
        lines,
        vec![
            (1, 0, HOUSE),
            (2, 60_000_000, HOUSE),
            (3, 60_000_000, HOUSE)
        ]
    );
}

// ------------------------------- AMBA deposited on Solana into the pool
// tensor/release/docs/bridge.md, section 7: the validators' bridge mode has no
// gateway bridge cash; the free part of the id's own AMBA ledger comes in as a
// `deposit_amba` total read from Solana.

#[test]
fn deposited_amba_comes_in_free_and_can_leave() {
    let (a, b) = (hex_id(0xaa), hex_id(0xbb));
    let f = 11_000_000;
    let dest = "C1xaUAB3HLVv4R44YsefmVBa34fPF1ntrY5s3iTsNkB";
    let line = format!("9 9 deposit_amba id={a} total=5 slot=7");
    assert_eq!(parse_line(&line).unwrap().text(), line);
    for bad in [
        format!("9 9 deposit_amba id={a} total=5"),
        format!("9 9 deposit_amba id={a} amount=5 slot=7"),
    ] {
        assert!(parse_line(&bad).is_err(), "{bad}");
    }
    let mut r = Replay::new();
    let text = format!(
        "1 {T0} genesis {GENESIS_PARAMS} markets=1:{f},2:{f}\n2 {T0} price price=1000000000\n"
    );
    assert_eq!(r.feed_bytes(text.as_bytes()).1, Ok(()));
    let before = r.fingerprint();
    let status = r.status_json(&[]);
    assert!(!status.contains("deposited"), "{status}");
    // In: a total, only growing; a resend or a lower total adds nothing.
    assert!(r
        .feed(&format!("3 {T0} deposit_amba id={a} total=1000 slot=1"))
        .is_ok());
    assert!(r
        .feed(&format!("4 {T0} deposit_amba id={a} total=1000 slot=2"))
        .is_ok());
    assert!(r
        .feed(&format!("5 {T0} deposit_amba id={a} total=999 slot=3"))
        .is_ok());
    assert!(r
        .feed(&format!("6 {T0} deposit_amba id={a} total=1500 slot=4"))
        .is_ok());
    assert!(r
        .feed(&format!("7 {T0} deposit_amba id={b} total=40 slot=4"))
        .is_ok());
    let pool = r.pool().unwrap();
    assert!(pool.flows().is_empty(), "a deposit is not a flow");
    assert_eq!(pool.deposited_total(), 1540);
    assert_eq!(pool.supply(), 1540, "the supply counts it");
    assert_ne!(r.fingerprint(), before);
    let status = r.status_json(&[]);
    assert!(
        status.contains("\"deposited\":{\"total\":1540,"),
        "{status}"
    );
    assert!(
        status.contains("\"free\":1500") && status.contains("\"deposited\":1500"),
        "{status}"
    );
    // It stakes like any free AMBA, and leaves: never more than came in.
    assert!(r.feed(&format!("8 {T0} stake id={a} amount=500")).is_ok());
    assert!(r
        .feed(&format!(
            "9 {T0} withdraw_amba id={a} amount=1001 destination={dest}"
        ))
        .is_ok());
    assert!(r
        .feed(&format!(
            "10 {T0} withdraw_amba id={a} amount=1000 destination={dest}"
        ))
        .is_ok());
    assert_eq!(r.pool().unwrap().supply(), 540);
    // Refused, moving only the clock: the resend, the lower total, more out than came in.
    let refused: Vec<u64> = r.refused.iter().map(|x| x.pos).collect();
    assert_eq!(refused, vec![4, 5, 9], "{:?}", r.refused);
}
