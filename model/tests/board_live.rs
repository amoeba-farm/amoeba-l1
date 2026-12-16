//! A board definition live (`tensor_model::board`, `boards/ramx.cfm.v1.json`): the genesis builds RAMX's board from
//! the CFM registry the Solana markets ran on (13 items at their weights, a source per row), the leader's intake
//! feeds each row from its own inbox line (`RAMX.R01 VALUE TS`), and the index is the Solana launch's arithmetic:
//! the base times one plus the weighted sum of each row's change since the listing. A source a user posts later on
//! a row joins the contract and moves the index with it.
use std::path::Path;

use tensor_model::board::BoardDef;
use tensor_model::feed::{self, Config, MarketTerms, Scenario};
use tensor_model::intake::{Intake, Took};
use tensor_model::oracle::calls::{commitment, Reveal};
use tensor_model::oracle::records::HeadStatus;
use tensor_model::oracle::records::{ClaimKind, Lta};
use tensor_model::oracle::Call;
use tensor_model::oracle::{live_value, PeriodStatus};
use tensor_model::order::{ticks_of_log, Orderer, Store, Submission};
use tensor_model::stake::{Event, Target};

const T0: u64 = 1_796_300_000; // 2026-12-03
const EXPIRY: u64 = 1_798_761_600; // 2027-01-01 00:00 UTC
const BASE: u64 = 100_000_000; // 100 at six decimals, the Solana board's
const DAY: u64 = 86_400;

/// The CFM prints of the Solana launch (2026-10-16, cfm-prints-evidence.json), USD.
const OCT16: [(&str, u64); 13] = [
    ("R01", 930),
    ("R02", 1630),
    ("R03", 2650),
    ("R04", 325),
    ("R05", 485),
    ("R06", 850),
    ("R07", 193),
    ("R08", 330),
    ("R09", 45),
    ("R10", 85),
    ("R11", 185),
    ("R12", 70),
    ("R13", 155),
];

fn board() -> BoardDef {
    BoardDef::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("boards/ramx.cfm.v1.json"))
        .expect("the RAMX board")
}

fn ramx() -> [u8; 32] {
    feed::product("RAMX")
}

fn settle(o: &mut Orderer) {
    while let Some((row, _)) = o.form() {
        o.certified(&row).expect("a batch applies");
    }
}

struct Run {
    o: Orderer,
    intake: Intake,
    board: BoardDef,
    seq: u64,
    _dir: std::path::PathBuf,
}

impl Run {
    fn new() -> Self {
        Self::with_users(None)
    }

    /// TEST users 1..=N with oracle cash and AMBA in the genesis (`Config::test_users`).
    fn with_users(users: Option<(u32, u64, u64)>) -> Self {
        let board = board();
        let roots = (0..4).map(feed::stand_in_root).collect();
        let mut cfg = Config::new(7, Scenario::Live, roots);
        cfg.product = ramx();
        cfg.market = 1;
        cfg.t0 = T0;
        cfg.expiry = Some(EXPIRY);
        cfg.terms = MarketTerms::Given(0, 200_000, 2_000);
        cfg.base = BASE;
        cfg.board = Some(board.clone());
        cfg.test_users = users;
        let log = feed::test_log(&cfg).expect("the board's live log");
        let dir = std::env::temp_dir().join(format!(
            "board-live-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut o = Orderer::new(&log.genesis, Store::memory()).unwrap();
        for (clock, subs) in ticks_of_log(&log) {
            for s in subs {
                o.submit(clock, s);
            }
        }
        settle(&mut o);
        let intake = Intake::for_board(&dir.join("inbox.txt"), &dir, &board);
        Run {
            o,
            intake,
            board,
            seq: 0,
            _dir: dir,
        }
    }

    /// One inbox file at `t`: the given rows' values (USD, whole), the source's time a minute before.
    fn feed(&mut self, t: u64, rows: &[(&str, u64)]) -> Took {
        self.feed_printed(t, rows, t - 60)
    }

    /// One inbox file at `t` whose rows the publisher printed at `printed`.
    fn feed_printed(&mut self, t: u64, rows: &[(&str, u64)], printed: u64) -> Took {
        self.seq += 1;
        let values: Vec<_> = rows
            .iter()
            .map(|(k, usd)| {
                let i = self.board.head_of(k).expect("a row of the board") as usize;
                (i, Some(usd * 1_000_000), Some(printed))
            })
            .collect();
        let took = self
            .intake
            .take_values(&mut self.o, self.seq, &values, t * 1000);
        settle(&mut self.o);
        took
    }

    /// Heartbeats every hour from `from` for `secs`.
    fn wait(&mut self, from: u64, secs: u64) -> u64 {
        let mut t = from;
        while t < from + secs {
            t += 3_600;
            assert_eq!(self.feed(t, &[]), Took::Poke);
        }
        t
    }

    /// A user's events at `t`, applied.
    fn user(&mut self, t: u64, who: tensor_model::Id, stake: Vec<Event>, calls: Vec<Call>) {
        self.seq += 1;
        let mut stamp = (1 << 50) + self.seq * 64;
        for event in stake {
            stamp += 1;
            self.o.submit(
                t * 1000,
                Submission::Stake {
                    stamp,
                    signer: who,
                    event,
                },
            );
        }
        for call in calls {
            stamp += 1;
            self.o.submit(
                t * 1000,
                Submission::Oracle {
                    stamp,
                    signers: vec![who],
                    call,
                },
            );
        }
        settle(&mut self.o);
    }

    fn index(&self) -> Option<u64> {
        live_value(self.o.service.lists.oracle_now(), &ramx(), EXPIRY)
    }
}

/// The Solana launch's index: base × (1 + Σ weight × change), each change in ppm as the rules round it.
fn expected(board: &BoardDef, now: &[(&str, u64)]) -> u64 {
    let mut sum: i128 = 0;
    for (k, then) in OCT16 {
        let w = i128::from(board.items[board.head_of(k).unwrap() as usize].weight_bps);
        let v = now.iter().find(|(r, _)| *r == k).map_or(then, |(_, v)| *v);
        let change_ppm = (i128::from(v) - i128::from(then)) * 1_000_000 / i128::from(then);
        sum += w * change_ppm;
    }
    (i128::from(BASE) + i128::from(BASE) * sum / 10_000 / 1_000_000) as u64
}

#[test]
fn the_cfm_board_lists_and_its_index_is_the_solana_arithmetic() {
    let mut r = Run::new();
    let board =
        r.o.service
            .lists
            .oracle_now()
            .board(&ramx())
            .expect("the board");
    assert_eq!(board.items.len(), 13);
    assert_eq!(board.components.len(), 39);
    assert_eq!(r.index(), None);

    // October's prints fill every row's source at once.
    let mut t = T0 + 600;
    assert_eq!(r.feed(t, &OCT16), Took::Claims { count: 13 });
    // The same file again prints nothing: claims in flight, then nothing newer.
    assert_eq!(r.feed(t + 60, &OCT16), Took::Poke);
    // A day's challenge window (the Solana mainnet board's): then every source is Live and the contract lists.
    t = r.wait(t + 60, DAY + 3_600);
    for h in 0..13 {
        let head = r.o.service.lists.oracle_now().head(&ramx(), h).unwrap();
        assert_eq!(head.status, HeadStatus::Live, "row {h}");
    }
    let period =
        r.o.service
            .lists
            .oracle_now()
            .period(&ramx(), EXPIRY)
            .unwrap();
    assert_eq!(period.status, PeriodStatus::Live);
    assert_eq!(r.index(), Some(BASE), "the listing is the base");

    // December's RDIMM prints (CFM, 2026-12-07): three rows move, each by its own claim.
    let dec = [("R01", 1030), ("R02", 1800), ("R03", 3025)];
    let printed = t;
    assert_eq!(
        r.feed_printed(t + 60, &dec, printed),
        Took::Claims { count: 3 }
    );
    assert_eq!(
        r.index(),
        Some(BASE),
        "unchanged while the updates' challenge window runs"
    );
    t = r.wait(t + 60, DAY + 3_600);
    let want = expected(&r.board, &dec);
    let got = r.index().expect("an index");
    // The rules round the total change to whole ppm: one ppm of the base.
    assert!(
        got.abs_diff(want) <= BASE / 1_000_000,
        "index {got}, the Solana arithmetic {want}"
    );
    assert!(
        (105_200_000..105_300_000).contains(&got),
        "RAMX about 105.25: {got}"
    );

    // The publisher's same print read again (CFM's own print time) does nothing.
    assert_eq!(
        r.feed_printed(t + 60, &[("R01", 1030)], printed),
        Took::Poke
    );
}

#[test]
fn a_users_source_joins_a_row_and_moves_the_index() {
    // One TEST user with 100 USDC of oracle cash and 10,000 AMBA (test scale).
    let mut r = Run::with_users(Some((1, 100_000_000, 10_000)));
    let mut t = T0 + 600;
    assert_eq!(r.feed(t, &OCT16), Took::Claims { count: 13 });
    // The sources stand a day on, the contract lists at the node after.
    t = r.wait(t, DAY + 7_200);
    assert_eq!(r.index(), Some(BASE));

    // The user posts a second source on R01's Spot component, backs it with three times the house's stake, and
    // fills it at +20% (a print of their own, from another publisher).
    let user = tensor_model::user::account_id(1);
    let spec_bytes = b"RAMX R01 DDR5 RDIMM 32GB: a user's own source (test)".to_vec();
    let spec: [u8; 32] = sha2::Digest::finalize(sha2::Digest::chain_update(
        sha2::Sha256::default(),
        &spec_bytes,
    ))
    .into();
    let head = 13u32;
    let source = tensor_model::Source {
        product: ramx(),
        head,
        spec,
    };
    r.user(
        t,
        user,
        vec![
            Event::Stake { amount: 3_000 },
            Event::Point {
                target: Target::Source(source),
                amount: 3_000,
            },
        ],
        vec![
            Call::Seal {
                kind: 2,
                bytes: spec_bytes,
            },
            Call::PostHead {
                product: ramx(),
                expected_head: head,
                component: 0,
                access_class: 0,
                amount: 3_000,
                spec,
                name: "user source R01".into(),
            },
        ],
    );
    let posted =
        r.o.service
            .lists
            .oracle_now()
            .head(&ramx(), head)
            .expect("the user's source");
    assert_eq!(posted.component, 0);
    let bond = r.board.params.claim_bond;
    let reveal = Reveal {
        value: 1_116_000_000,
        source_ts: t,
        origin: [7; 32],
        lta: Lta::default(),
        salt: [9; 32],
        evidence: Default::default(),
    };
    let seq = posted.claim_seq;
    r.user(
        t + 60,
        user,
        vec![],
        vec![Call::Commit {
            product: ramx(),
            head,
            expected_seq: seq,
            kind: ClaimKind::Fill,
            commit_hash: commitment(&ramx(), head, seq, &user, &reveal),
            bond,
        }],
    );
    r.user(
        t + 120,
        user,
        vec![],
        vec![Call::Reveal {
            product: ramx(),
            head,
            seq,
            reveal: reveal.clone(),
        }],
    );
    t = r.wait(t + 120, DAY + 7_200);
    let h = r.o.service.lists.oracle_now().head(&ramx(), head).unwrap();
    assert_eq!(h.status, HeadStatus::Live, "the user's source stood");
    // Joined after the listing: its opening is its fill, so its change is 0 until it moves; the index holds.
    assert_eq!(r.index(), Some(BASE));
    // The house's R01 source moves +10.75%; the user's (three times the weight) does not: the weighted median of
    // R01 is the user's 0, so the index still holds. Then the user's moves +10%: R01 reads +10%.
    let printed = t;
    assert_eq!(
        r.feed_printed(t + 60, &[("R01", 1030)], printed),
        Took::Claim {
            value: 1_030_000_000,
            kind: ClaimKind::Update
        }
    );
    t = r.wait(t + 60, DAY + 7_200);
    assert_eq!(
        r.index(),
        Some(BASE),
        "the heavier joined source decides R01"
    );
    let seq =
        r.o.service
            .lists
            .oracle_now()
            .head(&ramx(), head)
            .unwrap()
            .claim_seq;
    let reveal = Reveal {
        value: 1_227_600_000,
        source_ts: t,
        salt: [10; 32],
        ..reveal
    };
    r.user(
        t + 60,
        user,
        vec![],
        vec![Call::Commit {
            product: ramx(),
            head,
            expected_seq: seq,
            kind: ClaimKind::Update,
            commit_hash: commitment(&ramx(), head, seq, &user, &reveal),
            bond,
        }],
    );
    r.user(
        t + 120,
        user,
        vec![],
        vec![Call::Reveal {
            product: ramx(),
            head,
            seq,
            reveal,
        }],
    );
    r.wait(t + 120, DAY + 7_200);
    // R01 (800 bps) at +10%: the index +0.8%.
    assert_eq!(r.index(), Some(100_800_000));
}

/// An open quarter's board (Solana's Heads molds, 2027-Q1): the genesis makes up no money and posts no source; a user
/// backs and posts the first head with their own AMBA, and the contract waits for live origins per settling channel.
#[test]
fn an_open_quarter_starts_fresh_and_its_heads_are_the_users() {
    // Listed in December, ahead of its quarter: its board takes heads now, its own period is the quarter's.
    let b = BoardDef::read(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("boards/ramx.heads.2027-q1.json"),
    )
    .unwrap();
    const Q1: u64 = 1_798_761_600; // 2027-01-01 00:00 UTC, the quarter's start
    let amba = b.params.floor_post; // exactly the posting floor (1,000 AMBA in atoms)
    let roots = (0..4).map(feed::stand_in_root).collect();
    let mut cfg = Config::new(7, Scenario::Live, roots);
    cfg.product = b.product_id();
    cfg.t0 = T0 + 600;
    cfg.expiry = Some(b.expiry());
    cfg.base = BASE;
    cfg.board = Some(b.clone());
    cfg.test_users = Some((1, 0, amba));
    assert!(cfg.t0 < Q1);
    let log = feed::test_log(&cfg).expect("the log");
    let g = feed::genesis(&cfg);
    // No money made up: the only cash line is the TEST user's, at zero.
    assert!(g.cash.iter().all(|(_, c)| *c == 0), "{:?}", g.cash);
    let mut o = Orderer::new(&log.genesis, Store::memory()).unwrap();
    for (clock, subs) in ticks_of_log(&log) {
        for s in subs {
            o.submit(clock, s);
        }
    }
    settle(&mut o);
    let product = b.product_id();
    assert!(
        o.service.lists.oracle_now().head(&product, 0).is_none(),
        "no house source"
    );

    let user = tensor_model::user::account_id(1);
    let spec_bytes = b"RAMX DDR5_16GBIT spot: a distributor's weekly quote (test)".to_vec();
    let spec: [u8; 32] = sha2::Digest::finalize(sha2::Digest::chain_update(
        sha2::Sha256::default(),
        &spec_bytes,
    ))
    .into();
    let t = T0 + 3_600;
    let mut stamp = 1u64 << 50;
    let send = |o: &mut Orderer, s: Submission| {
        o.submit(t * 1000, s);
    };
    for event in [
        Event::Stake { amount: amba },
        Event::Point {
            target: Target::Source(tensor_model::Source {
                product,
                head: 0,
                spec,
            }),
            amount: amba,
        },
    ] {
        stamp += 1;
        send(
            &mut o,
            Submission::Stake {
                stamp,
                signer: user,
                event,
            },
        );
    }
    for call in [
        Call::Seal {
            kind: 2,
            bytes: spec_bytes,
        },
        Call::PostHead {
            product,
            expected_head: 0,
            component: 0,
            access_class: 0,
            amount: amba,
            spec,
            name: "DDR5 16Gb spot, distributor quote".into(),
        },
    ] {
        stamp += 1;
        send(
            &mut o,
            Submission::Oracle {
                stamp,
                signers: vec![user],
                call,
            },
        );
    }
    settle(&mut o);
    let list = o.service.lists.oracle_now();
    let head = list.head(&product, 0).expect("the user's head");
    assert_eq!(head.component, 0);
    assert_eq!(head.status, HeadStatus::Open);
    // An Open source (not filled, not live) is no origin: the quarter's contract does not list on it.
    assert_eq!(live_value(list, &product, b.expiry()), None);
    // Its period is the quarter's (Forming, waiting for live origins); the calendar opened no 2027-01-01 one on it.
    assert_eq!(
        list.period(&product, b.expiry()).map(|p| p.status),
        Some(PeriodStatus::Forming)
    );
    assert!(list.period(&product, Q1).is_none());
}

#[test]
fn every_board_file_sets_up() {
    for f in [
        "ramx.cfm.v1.json",
        "nandx.cfm.v1.json",
        "ramx.heads.2027-q1.json",
        "nandx.heads.2027-q1.json",
        "batx.heads.2027-q1.json",
    ] {
        let b =
            BoardDef::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("boards").join(f)).unwrap();
        let roots = (0..4).map(feed::stand_in_root).collect();
        let mut cfg = Config::new(7, Scenario::Live, roots);
        cfg.product = b.product_id();
        // Each board in its own quarter: an hour after the quarter's start.
        let (y, q) = b.quarter;
        cfg.t0 = ameba_oracle_heads::time::quarter_start(i64::from(y), q).max(T0) + 3_600;
        cfg.expiry = Some(b.expiry());
        cfg.base = BASE;
        cfg.board = Some(b.clone());
        let log = feed::test_log(&cfg).expect("the log");
        let o = Orderer::new(&log.genesis, Store::memory()).unwrap();
        let mut o = o;
        for (clock, subs) in ticks_of_log(&log) {
            for s in subs {
                o.submit(clock, s);
            }
        }
        settle(&mut o);
        let list = o.service.lists.oracle_now();
        for h in 0..b.sources.len() as u32 {
            let head = list.head(&b.product_id(), h).expect("posted");
            assert_eq!(head.name, b.sources[h as usize].name);
            assert_eq!(
                u32::from(head.component),
                u32::from(b.sources[h as usize].component())
            );
        }
    }
}
