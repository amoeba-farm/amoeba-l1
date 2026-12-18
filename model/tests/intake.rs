//! The index reporter's values through the lists (LIVE: `tensor_model::intake`): the live genesis
//! (`feed::Scenario::Live`), the leader's intake taking a value or a poke per inbox file, each batch formed and
//! applied as the leader's orderer does. The contract lists on the first value, its index is the base at the
//! listing and then moves with the fed value; the market closes at expiry and settles on the fed values.
use tensor_model::feed::{self, Config, MarketTerms, Scenario};
use tensor_model::intake::{Intake, Observation, Took};
use tensor_model::oracle::records::ClaimKind;
use tensor_model::oracle::{live_value, PeriodStatus};
use tensor_model::order::{ticks_of_log, Orderer, Store};
use tensor_model::settle::{OP_CLOSE, OP_SETTLE};

const T0: u64 = 1_796_300_000; // 2026-12-03
const EXPIRY: u64 = 1_798_761_600; // 2027-01-01 00:00 UTC
const TERMS: (u64, u64, u64) = (700_000, 1_000, 2_000);

fn live_log() -> tensor_model::service::Log {
    live_log_at(TERMS, feed::BASE)
}

/// The live log on `terms` with the board's base `base` (`make-log --terms --base`).
fn live_log_at(terms: (u64, u64, u64), base: u64) -> tensor_model::service::Log {
    let roots = (0..4).map(feed::stand_in_root).collect();
    let mut cfg = Config::new(7, Scenario::Live, roots);
    cfg.product = feed::product("RAMX");
    cfg.market = 1;
    cfg.t0 = T0;
    cfg.expiry = Some(EXPIRY);
    cfg.terms = MarketTerms::Given(terms.0, terms.1, terms.2);
    cfg.base = base;
    feed::test_log(&cfg).expect("the live log")
}

/// Forms and applies every pending batch (the leader alone: notes and acceptance are pipe.rs's, tested there).
fn settle(o: &mut Orderer) {
    while let Some((row, _)) = o.form() {
        o.certified(&row).expect("a batch applies");
    }
}

struct Run {
    o: Orderer,
    intake: Intake,
    seq: u64,
    _dir: std::path::PathBuf,
}

impl Run {
    fn new() -> Self {
        Self::of(live_log())
    }

    fn of(log: tensor_model::service::Log) -> Self {
        assert!(log.entries.len() < 20, "the live log has no fake rounds");
        let dir =
            std::env::temp_dir().join(format!("intake-test-{}-{}", std::process::id(), rand_tag()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut o = Orderer::new(&log.genesis, Store::memory()).unwrap();
        for (clock, subs) in ticks_of_log(&log) {
            for s in subs {
                o.submit(clock, s);
            }
        }
        settle(&mut o);
        let intake = Intake::new(&dir.join("inbox.txt"), &dir, feed::product("RAMX"));
        Run {
            o,
            intake,
            seq: 0,
            _dir: dir,
        }
    }

    /// One reporter step at `t` (seconds): the value (or a heartbeat), its batch formed and applied.
    fn feed(&mut self, t: u64, value: Option<u64>) -> Took {
        self.seq += 1;
        let took = self.intake.take(
            &mut self.o,
            Observation {
                seq: self.seq,
                value,
                // The source's own time: half a minute before the leader takes it.
                ts: Some(t - 30),
            },
            t * 1000,
        );
        settle(&mut self.o);
        took
    }

    fn index(&self) -> Option<u64> {
        live_value(
            self.o.service.lists.oracle_now(),
            &feed::product("RAMX"),
            EXPIRY,
        )
    }

    fn status(&self) -> Option<PeriodStatus> {
        self.o
            .service
            .lists
            .oracle_now()
            .period(&feed::product("RAMX"), EXPIRY)
            .map(|p| p.status)
    }
}

fn rand_tag() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

#[test]
fn the_index_lists_on_the_first_value_and_tracks_the_fed_value() {
    let mut r = Run::new();
    assert_eq!(r.index(), None, "no index before a value");
    // The first value fills the source; nothing lists until its claim stands (challenge window 100 s).
    let mut t = T0 + 120;
    assert_eq!(
        r.feed(t, Some(100_000_000)),
        Took::Claim {
            value: 100_000_000,
            kind: ClaimKind::Fill
        }
    );
    assert_eq!(r.index(), None);
    // Heartbeats every 60 s move the clock: the claim stands, the head goes Live, the contract lists.
    for _ in 0..3 {
        t += 60;
        assert_eq!(r.feed(t, None), Took::Poke);
    }
    assert_eq!(
        r.status(),
        Some(PeriodStatus::Live),
        "the period lists once the source is live"
    );
    // The index is the board's base at the listing (1.000000, value decimals 6): tick 300 on the card's terms.
    assert_eq!(r.index(), Some(1_000_000));
    // A new value: +2.5 %. The index follows once the claim stands.
    t += 60;
    assert_eq!(
        r.feed(t, Some(102_500_000)),
        Took::Claim {
            value: 102_500_000,
            kind: ClaimKind::Update
        }
    );
    assert_eq!(
        r.index(),
        Some(1_000_000),
        "not before the challenge window"
    );
    for _ in 0..3 {
        t += 60;
        r.feed(t, None);
    }
    assert_eq!(r.index(), Some(1_025_000));
    // And down: -4 % from the listing.
    t += 60;
    r.feed(t, Some(96_000_000));
    for _ in 0..3 {
        t += 60;
        r.feed(t, None);
    }
    assert_eq!(r.index(), Some(960_000));
    // An unchanged value at a newer source time prints again (a fresh print); at the same source time, nothing.
    t += 60;
    assert_eq!(
        r.feed(t, Some(96_000_000)),
        Took::Claim {
            value: 96_000_000,
            kind: ClaimKind::Update
        }
    );
    for _ in 0..3 {
        t += 60;
        r.feed(t, None);
    }
    let head =
        r.o.service
            .lists
            .oracle_now()
            .head(&feed::product("RAMX"), 0)
            .unwrap();
    r.seq += 1;
    let same = Observation {
        seq: r.seq,
        value: Some(96_000_000),
        ts: Some(head.value_source_ts),
    };
    assert_eq!(r.intake.take(&mut r.o, same, (t + 60) * 1000), Took::Poke);
    assert_eq!(r.index(), Some(960_000));
}

/// The service's markets (markets.json `base` 100,000,000, the Solana board's; the terms [0, 200,000, 2,000],
/// `Terms::derived`): a fed 100 lists the contract at 100.000000, tick 500 on the card's grid (settle/chain.cuh
/// oracle_tick), and the index then moves 1 point per 1 % of the fed value, a point being 5 ticks.
#[test]
fn a_base_of_100_lists_the_index_at_tick_500() {
    const DERIVED: (u64, u64, u64) = (0, 200_000, 2_000);
    const BASE_100: u64 = 100_000_000;
    let tick = |v: u64| (v.saturating_sub(DERIVED.0) / DERIVED.1).min(1023);
    let log = live_log_at(DERIVED, BASE_100);
    let derived = tensor_model::settle::Terms::derived(feed::product("RAMX"), EXPIRY);
    assert_eq!(
        (derived.lo_value, derived.value_per_tick, derived.k),
        DERIVED,
        "the derived terms"
    );
    assert_eq!(log.genesis.stakers.boards[0].base, BASE_100);
    let mut r = Run::of(log);
    let mut t = T0 + 120;
    r.feed(t, Some(100_000_000));
    for _ in 0..3 {
        t += 60;
        r.feed(t, None);
    }
    assert_eq!(r.status(), Some(PeriodStatus::Live));
    assert_eq!(r.index(), Some(BASE_100), "the base at the listing: 100");
    assert_eq!(tick(r.index().unwrap()), 500);
    // +1 %: 101, tick 505; a settlement there pays 1,010,000 a lot (a long bought at tick 500 paid 1,000,000).
    t += 60;
    r.feed(t, Some(101_000_000));
    for _ in 0..3 {
        t += 60;
        r.feed(t, None);
    }
    assert_eq!(r.index(), Some(101_000_000));
    assert_eq!(tick(101_000_000), 505);
    assert_eq!(derived.per_lot(101_000_000), 1_010_000);
    assert_eq!(derived.per_lot(100_000_000), 500 * DERIVED.2);
}

#[test]
fn the_fed_market_closes_at_expiry_and_settles_on_the_fed_values() {
    let mut r = Run::new();
    let mut t = T0 + 120;
    r.feed(t, Some(100_000_000));
    for _ in 0..3 {
        t += 60;
        r.feed(t, None);
    }
    assert_eq!(r.index(), Some(1_000_000));
    // A day apart until the expiry, the value up 0.5 % a day; the last week's samples settle it.
    let mut v = 100_000_000u64;
    while t + 86_400 < EXPIRY {
        t += 86_400;
        v += 500_000;
        r.feed(t, Some(v));
        for _ in 0..3 {
            t += 60;
            r.feed(t, None);
        }
    }
    let rows = |r: &Run| r.o.service.rows.clone();
    assert!(
        !rows(&r).iter().any(|x| x.op == OP_CLOSE),
        "open before expiry"
    );
    r.feed(EXPIRY, None);
    assert!(
        rows(&r).iter().any(|x| x.op == OP_CLOSE),
        "closed at expiry"
    );
    r.feed(EXPIRY + 101, None);
    let settle = rows(&r)
        .into_iter()
        .find(|x| x.op == OP_SETTLE)
        .expect("settled after the cutoff");
    assert_eq!(settle.source, 0, "on the oracle, not the fallback");
    // The settled value sits in the fed range, above the base (the value only rose).
    assert!(
        settle.value > 1_000_000 && settle.value < 1_200_000,
        "settled {}",
        settle.value
    );
}

// ---- the price rows (op 5) through four services: the house worm's mark ----------------------------------------

mod four {
    use super::*;
    use tensor_model::order::sha256;
    use tensor_model::pipe::{self, NoteKey, Pipe, PipeGenesis};
    use tensor_model::service::OP_ORACLE_PRICE;

    const CHAIN: [u8; 32] = [0x42; 32];

    fn key(i: usize) -> ed25519_dalek::SigningKey {
        ed25519_dalek::SigningKey::from_bytes(&sha256(
            format!("intake test note key {i}").as_bytes(),
        ))
    }

    /// Four services with price rows on; validator 0 leads (forms batches, takes the inbox). Each round: the
    /// leader's batch noted by all four, the notes committed in order, applied by all. Returns the pipes.
    struct Four {
        pipes: Vec<Pipe>,
        intake: Intake,
        position: u64,
        seq: u64,
    }

    impl Four {
        fn new() -> Self {
            Self::with_bases([0; 4])
        }

        /// Validator v's service with price base `bases[v]` (`Pipe::price_base`, the gateway's `--price-base`).
        fn with_bases(bases: [u64; 4]) -> Self {
            let log = live_log();
            let g = PipeGenesis {
                chain: CHAIN,
                market: 1,
                notes: (0..4)
                    .map(|i| NoteKey {
                        account: 8 + i as u32,
                        session: 1000 + i as u64,
                        weight: 1,
                        public: key(i).verifying_key().to_bytes(),
                    })
                    .collect(),
                quorum: 3,
                import_weight: 4,
                tolerance_ms: 5_000,
            };
            let mut pipes: Vec<Pipe> = (0..4)
                .map(|v| {
                    let mut p = Pipe::new(g.clone(), v, &log.genesis).unwrap();
                    p.prices = true;
                    p.price_base = bases[v];
                    p
                })
                .collect();
            for (clock, subs) in ticks_of_log(&log) {
                for s in subs {
                    pipes[0].orderer.submit(clock, s);
                }
            }
            let dir = std::env::temp_dir().join(format!(
                "intake-four-{}-{}",
                std::process::id(),
                rand_tag()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let intake = Intake::new(&dir.join("inbox.txt"), &dir, feed::product("RAMX"));
            let mut f = Four {
                pipes,
                intake,
                position: 0,
                seq: 0,
            };
            f.settle(T0 * 1000 + 100_000);
            f
        }

        /// Every pending batch through notes and acceptance at all four services.
        fn settle(&mut self, clock: u64) {
            while let Some((_, bytes)) = self.pipes[0].orderer.form() {
                let d = sha256(&bytes);
                let mut notes = Vec::new();
                for v in 0..4 {
                    self.pipes[v].orderer.receive(&bytes);
                    let k = key(v);
                    let mut sign = |m: &[u8]| {
                        use ed25519_dalek::Signer;
                        k.sign(m).to_bytes()
                    };
                    notes.extend(
                        self.pipes[v]
                            .note(&d, clock + 10_000, &mut sign)
                            .expect("noted"),
                    );
                }
                for r in notes {
                    self.position += 1;
                    for p in &mut self.pipes {
                        p.committed(self.position, &r);
                    }
                }
                for p in &mut self.pipes {
                    p.apply_ready(&mut |_, _| None);
                }
                // The leader's imports due: committed in turn (the card's ring check is pipe.rs's CardModel, tested there).
                for row in self.pipes[0].imports_due() {
                    let req = pipe::import_request(&CHAIN, &row);
                    self.position += 1;
                    for p in &mut self.pipes {
                        p.committed(self.position, &req);
                    }
                }
            }
        }

        fn feed(&mut self, t: u64, value: Option<u64>) {
            self.seq += 1;
            self.intake.take(
                &mut self.pipes[0].orderer,
                Observation {
                    seq: self.seq,
                    value,
                    ts: None,
                },
                t * 1000,
            );
            self.settle(t * 1000);
        }

        fn prices(&self, v: usize) -> Vec<Row> {
            self.pipes[v]
                .ring
                .iter()
                .filter(|r| r.op == OP_ORACLE_PRICE)
                .copied()
                .collect()
        }
    }

    use tensor_model::service::Row;

    #[test]
    fn every_service_derives_the_same_price_rows_and_the_leader_imports_them() {
        let mut f = Four::new();
        let mut t = T0 + 120;
        f.feed(t, Some(100_000_000));
        for _ in 0..3 {
            t += 60;
            f.feed(t, None);
        }
        let first = f.prices(0);
        assert!(!first.is_empty(), "a price row at the listing");
        assert_eq!(
            first.last().unwrap().value,
            1_000_000,
            "the listing's index: the base"
        );
        for v in 1..4 {
            assert_eq!(f.prices(v), first, "validator {v}'s ring");
        }
        // Each fresh print is a fresh mark: the same value again (leader-stamped, so a newer print).
        t += 60;
        f.feed(t, Some(100_000_000));
        for _ in 0..3 {
            t += 60;
            f.feed(t, None);
        }
        let again = f.prices(0);
        assert!(
            again.len() > first.len(),
            "a new print of the same value: a new price row"
        );
        assert!(
            again.windows(2).all(|w| w[0].n < w[1].n),
            "n only grows: {again:?}"
        );
        // A new value moves it.
        t += 60;
        f.feed(t, Some(103_000_000));
        for _ in 0..3 {
            t += 60;
            f.feed(t, None);
        }
        let moved = f.prices(0);
        assert_eq!(moved.last().unwrap().value, 1_030_000);
        for v in 1..4 {
            assert_eq!(f.prices(v), moved, "validator {v}'s ring");
        }
        // The leader imported them: every price row the ring holds is in the committed stream, and agreed.
        let imported: Vec<Row> = f.pipes[1]
            .imports
            .iter()
            .map(|(_, r)| *r)
            .filter(|r| r.op == OP_ORACLE_PRICE)
            .collect();
        assert_eq!(imported, moved);
        assert!(imported.iter().all(|r| f.pipes[2].agrees(r)));
        // Heartbeats alone (no new print) give no row.
        let before = f.prices(0).len();
        for _ in 0..3 {
            t += 60;
            f.feed(t, None);
        }
        assert_eq!(f.prices(0).len(), before);
    }

    /// The feed of the test above: a listing value, heartbeats, the same value printed again, a new value.
    fn run_feed(f: &mut Four) {
        let mut t = T0 + 120;
        for value in [Some(100_000_000), Some(100_000_000), Some(103_000_000)] {
            f.feed(t, value);
            for _ in 0..3 {
                t += 60;
                f.feed(t, None);
            }
            t += 60;
        }
    }

    /// A re-anchored chain's base (the carried mark index + 1): every price row is the unbased chain's with n moved
    /// up by the base, the same at all four services, and the leader's imports of them agree everywhere. So the card
    /// takes the first one (n above the carried index) and the ring checks match as before.
    #[test]
    fn a_base_moves_every_price_row_n_by_the_base_at_every_service() {
        const BASE: u64 = 5730; // RAMX carried worm_vm_mark_n 5729 on 11 December
        let mut plain = Four::new();
        run_feed(&mut plain);
        let mut based = Four::with_bases([BASE; 4]);
        run_feed(&mut based);
        let want: Vec<Row> = plain
            .prices(0)
            .iter()
            .map(|r| Row {
                n: r.n + BASE,
                ..*r
            })
            .collect();
        assert!(want.len() >= 3, "{want:?}");
        assert!(
            want.iter().all(|r| r.n > BASE - 1),
            "every n above the carried index"
        );
        for v in 0..4 {
            assert_eq!(based.prices(v), want, "validator {v}'s ring");
        }
        let imported: Vec<Row> = based.pipes[3]
            .imports
            .iter()
            .map(|(_, r)| *r)
            .filter(|r| r.op == OP_ORACLE_PRICE)
            .collect();
        assert_eq!(imported, want, "the leader imported each, base included");
        for v in 0..4 {
            assert!(
                imported.iter().all(|r| based.pipes[v].agrees(r)),
                "validator {v} agrees"
            );
        }
        // The rows' order and the leader's newest-only rule see the same order: n only grows.
        assert!(want.windows(2).all(|w| w[0].n < w[1].n));
    }

    /// The risk the gateway must exclude: one service on another base derives other rows. The leader's imports are then
    /// rows that service never derived (its card's ring lacks them: refused there while the others take them).
    #[test]
    fn a_service_on_another_base_disagrees_with_every_price_import() {
        let mut f = Four::with_bases([5730, 5730, 5730, 0]);
        run_feed(&mut f);
        let imported: Vec<Row> = f.pipes[0]
            .imports
            .iter()
            .map(|(_, r)| *r)
            .filter(|r| r.op == OP_ORACLE_PRICE)
            .collect();
        assert!(!imported.is_empty());
        assert!(imported.iter().all(|r| f.pipes[1].agrees(r)));
        assert!(
            imported.iter().all(|r| !f.pipes[3].agrees(r)),
            "validator 3's rows are numbered from 0"
        );
        assert_ne!(f.prices(3), f.prices(0));
    }
}
