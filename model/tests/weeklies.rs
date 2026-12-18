//! The board JSON through the service's genesis, claims, calendar and ring rows.
use serde_json::{json, Value};
use tensor_model::board::BoardDef;
use tensor_model::feed::{self, Config, Scenario};
use tensor_model::oracle::calls::{commitment, Reveal};
use tensor_model::oracle::records::{ClaimKind, Lta};
use tensor_model::oracle::{samples, Call, PeriodKind, PeriodStatus};
use tensor_model::order::{hex, sha256, ticks_of_log, Orderer, Store};
use tensor_model::service::{Entry, Log, Service};
use tensor_model::settle::{OP_CLOSE, OP_SETTLE};
use tensor_model::time::{first_weekly_expiry, is_weekly_expiry, next_weekly_expiry, DAY, WEEK};

const FIRST: u64 = 1_797_580_800; // Friday 2026-12-18 08:00 UTC.
const BASE: u64 = 50_000_000;
const TILE: u64 = 17_280;

fn board_json() -> Value {
    serde_json::from_str(include_str!("../boards/amba.heads.weekly.json")).unwrap()
}

#[test]
fn the_weekly_board_takes_its_first_date_from_the_listing() {
    let mut json = board_json();
    let board = BoardDef::parse(json.to_string().as_bytes()).unwrap();
    assert_eq!(board.schedule, PeriodKind::Weekly);
    assert_eq!(board.first_expiry(FIRST - 4 * DAY), FIRST);
    assert_eq!(first_weekly_expiry(FIRST - 3 * DAY), FIRST + WEEK);
    assert!(is_weekly_expiry(FIRST));
    for wrong in [FIRST - DAY, FIRST - 8 * 3600, FIRST + DAY] {
        assert!(!is_weekly_expiry(wrong));
    }
    json["schedule"] = json!("week");
    assert!(BoardDef::parse(json.to_string().as_bytes()).is_err());
    json.as_object_mut().unwrap().remove("schedule");
    json["quarter"] = json!("2027-Q1");
    let quarter = BoardDef::parse(json.to_string().as_bytes()).unwrap();
    assert_eq!(quarter.schedule, PeriodKind::Quarter);
    assert_eq!(quarter.first_expiry(FIRST), 1_806_537_600);
}

// The same binary log that make-log emits for a live board, including staking,
// posting its head and registering the market that consumes the oracle rows.
fn weekly_log() -> Log {
    let board = BoardDef::parse(board_json().to_string().as_bytes()).unwrap();
    let mut cfg = Config::new(7, Scenario::Live, (0..4).map(feed::stand_in_root).collect());
    cfg.t0 = FIRST - 5 * DAY;
    cfg.product = board.product_id();
    cfg.market = 6;
    cfg.base = BASE;
    cfg.terms = feed::MarketTerms::Given(0, 195_503, 2_840);
    cfg.board = Some(board);
    let bytes = feed::test_log(&cfg).unwrap().to_bytes();
    Log::from_bytes(&bytes).unwrap()
}

/// The tensor-oracle-svc binary built beside the tests (as tests/credit.rs finds tensor-credit-svc: the variable
/// at run time, at build time, or the tests' own folder's parent; `env!` fails to compile where cargo does not set it,
/// as under scripts/shared-cargo.sh).
fn oracle_svc() -> std::path::PathBuf {
    let name = "tensor-oracle-svc";
    let mut places: Vec<std::path::PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("CARGO_BIN_EXE_tensor-oracle-svc") {
        places.push(p.into());
    }
    if let Some(p) = option_env!("CARGO_BIN_EXE_tensor-oracle-svc") {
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
        .expect("the tensor-oracle-svc binary, built beside the tests")
}

#[test]
fn oracle_service_boots_a_weekly_board_and_validates_the_market_expiry() {
    let dir = std::env::temp_dir().join(format!("weekly-make-log-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let board = dir.join("board.json");
    let log = dir.join("oracle.log");
    std::fs::write(&board, board_json().to_string()).unwrap();
    let run = |expiry: Option<u64>| {
        let mut cmd = std::process::Command::new(oracle_svc());
        cmd.arg("make-log")
            .arg(&log)
            .args([
                "--product",
                "AMBA",
                "--market",
                "6",
                "--scenario",
                "live",
                "--terms",
                "0,200000,2000",
                "--t0",
            ])
            .arg((FIRST - 5 * DAY).to_string())
            .arg("--board")
            .arg(&board);
        if let Some(expiry) = expiry {
            cmd.arg("--expiry").arg(expiry.to_string());
        }
        cmd.output().unwrap()
    };
    for expiry in [None, Some(FIRST)] {
        let out = run(expiry);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let report: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(report["expiry"], FIRST);
        let log = Log::from_bytes(&std::fs::read(&log).unwrap()).unwrap();
        let service = Service::run(&log).unwrap();
        assert!(service
            .lists
            .oracle_now()
            .period(&feed::product("AMBA"), FIRST)
            .is_some());
    }
    assert!(!run(Some(FIRST + DAY)).status.success());
    std::fs::remove_dir_all(dir).unwrap();
}

fn call(service: &mut Service, t: u64, call: Call) {
    service
        .apply(&Entry::Oracle {
            time: t,
            calls: vec![(vec![feed::fetcher()], call)],
        })
        .unwrap();
    assert!(service.refused.is_empty(), "{:?}", service.refused);
}

fn print(service: &mut Service, t: u64, kind: ClaimKind, value: u64) {
    let product = feed::product("AMBA");
    let seq = service
        .lists
        .oracle_now()
        .head(&product, 0)
        .unwrap()
        .claim_seq;
    let reveal = Reveal {
        value,
        source_ts: t,
        origin: [1; 32],
        lta: Lta::default(),
        salt: [2; 32],
        evidence: Default::default(),
    };
    let commit_hash = commitment(&product, 0, seq, &feed::fetcher(), &reveal);
    call(
        service,
        t,
        Call::Commit {
            product,
            head: 0,
            expected_seq: seq,
            kind,
            commit_hash,
            bond: 0,
        },
    );
    call(
        service,
        t + 1,
        Call::Reveal {
            product,
            head: 0,
            seq,
            reveal,
        },
    );
}

#[test]
fn each_week_settles_its_own_five_tiles_on_one_market() {
    let log = weekly_log();
    let mut service = Service::run(&log).unwrap();
    let product = feed::product("AMBA");
    let fill = log.genesis.time + 600;
    print(&mut service, fill, ClaimKind::Fill, 100);
    call(&mut service, fill + 62, Call::Poke); // finalize the fill
    call(&mut service, fill + 63, Call::Poke); // calendar can now list

    for (expiry, opening, tiles, median) in [
        (FIRST, 100, [90, 180, 110, 130, 150], 130),
        (
            next_weekly_expiry(FIRST),
            120,
            [710, 490, 600, 120, 180],
            490,
        ),
    ] {
        let oracle = service.lists.oracle_now();
        let period = oracle.period(&product, expiry).unwrap();
        assert_eq!(service.market(6).unwrap().expiry, expiry);
        assert_eq!(period.status, PeriodStatus::Live);
        let board = oracle.board(&product).unwrap();
        let contract = oracle.contract(&product, expiry).unwrap();
        let slot = &board.slots[usize::from(contract.slot)];
        assert_eq!(contract.base, BASE);
        assert_eq!(contract.listed[0].opening, opening);
        assert_eq!(
            (slot.freeze_window_ts, slot.freeze_ts),
            (expiry - 2 * DAY, expiry - DAY)
        );
        let at = samples::instants(slot.freeze_window_ts, slot.freeze_ts, expiry);
        assert_eq!(
            at,
            core::array::from_fn(|i| expiry - 2 * DAY + (i as u64 + 1) * TILE)
        );
        assert!(period.effective_listing_ts <= at[0]);
        for (i, value) in [70, 95, 120, 85, 80].into_iter().chain(tiles).enumerate() {
            // The last claim must commit before expiry and reveal by expiry.
            print(&mut service, at[i] - 2, ClaimKind::Update, value);
        }
        call(&mut service, expiry, Call::Poke);
        assert!(service
            .lists
            .oracle_now()
            .period(&product, expiry + WEEK)
            .is_none());
        call(&mut service, expiry + 61, Call::Poke);
        let oracle = service.lists.oracle_now();
        let settled = oracle.period(&product, expiry).unwrap();
        let contract = oracle.contract(&product, expiry).unwrap();
        let head = &contract.components[0].sources[0];
        assert_eq!((head.freeze_level, head.level), (85, median));
        assert_eq!(settled.status, PeriodStatus::Settled);
        let change_ppm = (median - opening) * 1_000_000 / opening;
        assert_eq!(
            settled.settlement_value,
            BASE + BASE * change_ppm / 1_000_000
        );
        call(&mut service, expiry + 62, Call::Poke);
        if expiry == FIRST {
            assert_eq!(service.market(6).unwrap().expiry, FIRST);
            print(&mut service, expiry + 120, ClaimKind::Update, 120);
            call(&mut service, expiry + 182, Call::Poke);
            call(&mut service, expiry + 183, Call::Poke);
        }
    }
    let rows: Vec<_> = service
        .rows
        .iter()
        .filter(|r| matches!(r.op, OP_CLOSE | OP_SETTLE))
        .map(|r| (r.market, r.op, r.value))
        .collect();
    assert_eq!(
        rows,
        [
            (6, OP_CLOSE, 0),
            (6, OP_SETTLE, 65_000_000),
            (6, OP_CLOSE, 0),
            (6, OP_SETTLE, 1023 * 195_503)
        ]
    );
    let timed = service.row_bytes_timed(0);
    let deadlines: Vec<_> = timed
        .chunks_exact(80)
        .filter(|r| r[4] == OP_CLOSE)
        .map(|r| u64::from_le_bytes(r[72..80].try_into().unwrap()))
        .collect();
    assert_eq!(deadlines, [FIRST * 1000, (FIRST + WEEK) * 1000]);
    assert_eq!(
        service
            .lists
            .oracle_now()
            .period(&product, FIRST)
            .unwrap()
            .settlement_value,
        65_000_000
    );
}

#[test]
fn weekly_creation_checks_the_boundary_lead_time_and_previous_settlement() {
    let mut g = weekly_log().genesis;
    let product = feed::product("AMBA");
    let weekly = |expiry_ts| Call::CreateWeeklyPeriod {
        product,
        planned_listing_ts: g.time,
        expiry_ts,
    };
    let mut test = g.clone();
    for expiry in [
        FIRST - DAY,
        FIRST - 8 * 3600,
        FIRST + DAY,
        FIRST - WEEK,
        FIRST + WEEK,
    ] {
        *test.setup.last_mut().unwrap() = weekly(expiry);
        assert!(Service::new(&test).is_err());
    }
    g.setup.push(weekly(FIRST + WEEK));
    assert!(Service::new(&g).is_err());
}

#[test]
fn quarter_log_bytes_and_replay_fingerprint_match_the_pre_weekly_build() {
    let cfg = Config::new(
        7,
        Scenario::Oracle,
        (0..4).map(feed::stand_in_root).collect(),
    );
    let log = feed::test_log(&cfg).unwrap();
    assert_eq!(
        hex(&sha256(&log.to_bytes())),
        "727d5fa0c48505ce72362b40ec4c6532dc13b721b830597d6546e3421350202a"
    );
    let mut o = Orderer::new(&log.genesis, Store::memory()).unwrap();
    for (time, entries) in ticks_of_log(&log) {
        for entry in entries {
            o.submit(time, entry);
        }
        while let Some((row, _)) = o.form() {
            o.certified(&row).unwrap();
        }
    }
    assert_eq!(
        hex(&o.fingerprint()),
        "1e3ee21d1038913508d2cd907003e6cd7025491fe93742ac0ff021cdca45da05"
    );
}
