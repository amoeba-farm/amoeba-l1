//! One validator's oracle service for one market chain, on the production line
//! (`tensor/release/docs/oracle.md`, run live).
//!
//! It holds both lists (the Solana oracle's rules, Heads v2, unchanged: `tensor_model::oracle`), reads the
//! market chain's committed stream as the gateway relays it (`--feed`: every committed note and import, each
//! at its chain position), accepts a batch where the notes of distinct validators reach the quorum weight,
//! applies accepted batches in acceptance order (bytes from its own store or a holder's, checked by digest),
//! and derives the close and settle rows. For the next batch on what it applied it posts that batch's rows to
//! its validator's ring file, waits until the validator's driver has posted them (`RING.posted`), then signs its
//! four notes with its note key and leaves them in its outbox for the gateway to submit. The leader's service
//! (`--leader`) also forms the batches (leader-stamped time: each event at the leader's clock when it arrives)
//! and leaves each close or settle import in its outbox once every validator's notes of the batch that produced
//! it are committed.
//!
//! The clock: `--clock host` is the host's clock, a STAND-IN for the validator's own clock (the host's
//! for now); `--clock test:WALL0_MS:LOG0_MS:SPEED` is a TEST clock that runs the log's timeline at SPEED
//! from WALL0 (the stand-in tests compress the 7 calendar days before expiry into seconds). Events: the fetcher
//! stand-in is the test sequencer's log (`--log`; fake prices are fine for a stand-in):
//! the leader takes each event when its clock reaches the event's time.
//!
//!   tensor-oracle-svc run --me V --conf FILE --dir DIR --ring FILE --feed FILE --outbox DIR --peers DIR,...
//!       --note-secret FILE [--leader] [--clock host|test:W:L:S] [--first-nonce N] [--status FILE] [--inbox FILE]
//!       [--board FILE] [--price-rows [--price-max-age S] [--price-base N]] [--pool-log FILE]
//!   tensor-oracle-svc make-log OUT --product TICKER --market M --t0 S [--expiry S] --terms LO,VPT,K
//!       [--scenario oracle|fallback|live] [--board FILE] [--seed N] [--level V] [--base V]
//!       [--test-users N,CASH,AMBA (TEST)]
//!       --expiry can be omitted for a weekly board, which calculates it from --t0.
//!       (--base: the board's base, the contract's value at its listing at 6 decimals; default 1,000,000; the service's
//!       markets.json gives 100,000,000: index 100 = tick 500 on the terms 0,200000,2000)
//!   tensor-oracle-svc encode < JSON        a user's request from its JSON (`tensor_model::user_json`): its bytes
//!                                          (hex), the digest the user's call note carries, and what it says
//!   tensor-oracle-svc decode HEX           what a user's request's bytes say, and their digest
//!
//! USERS (`run --calls DIR`, `tensor_model::user`, tensor/release/docs/oracle.md section 7): a market chain's accounts
//! send their own oracle and staking calls. The gateway keeps each request's bytes in DIR by digest (hex) and submits
//! the four call note pieces the user's session signed; every service reads the admitted pieces from the feed. The
//! leader's service takes each call note's request into its next batch; every service notes a batch only when each
//! user's call in it is backed by that user's call note. The status shows each call's state and result, the
//! product's heads and claims, and the users' cash and stake.
//!
//! AMBA FROM THE CREDIT POOL (`run --pool-log FILE`, the credit pool's log, `tensor_model::credit`): this service
//! replays the pool log itself (`credit::PoolFeed`, the pool's own rules) and takes each `oracle_in` line for its
//! market and chain that the pool applied (the account's root signed it; the pool debited that free AMBA at that log
//! position): the leader submits it as the account's `FromPool` stamped with that position
//! (`user::pool_submission`), and every service notes a batch only when each `FromPool` in it is such a line of
//! its own replay (`CallNotes::backs`). Back out: the user's own `ToPool` call (a call note) pays the account's
//! staking-list AMBA back to the pool; the status lists each payout (`users.amba.payouts`) and the gateway appends
//! its `oracle_out` line once every service shows it.
//!
//! LIVE (`make-log --scenario live`, `run --inbox FILE`): the log holds the genesis and the sources' setup only, and
//! the leader takes the index reporter's values from FILE at its clock (`tensor_model::intake`): each new value a
//! bonded claim on the feed's source, through the oracle's rules unchanged, else a poke that moves the oracle's clock.
//! `--board FILE` (both commands, live only): the board as a definition (`tensor_model::board`, tensor/model/boards/):
//! its items, components, parameters and sources in the genesis, and one inbox line per source (`TICKER.KEY VALUE
//! [TS]`) feeding that source's head.
//! `--price-rows` (a TC_WORM_GUARD sink): the contract's live value as oracle price rows (op 5, `Pipe::price_row`) in
//! the ring file and, from the leader, imported (the newest, while the source's newest print is at most
//! `--price-max-age` seconds old): the house worm's mark.
//! `--price-base N`: the price rows' n is N + the oracle position (`Pipe::price_base`; default 0, as before). A
//! re-anchored chain's opening carries the worm VM bank's mark index, and its card refuses every price import at or
//! below it (MARK_NOT_NEWER), so the gateway gives that chain's four services N = the carried index + 1. The base is
//! the chain's for good: kept in DIR (`price-base`, written at the chain's first start here; a chain whose service ran
//! before it existed keeps 0), and a later N is not used ([`price_base`]).
//!
//! CONF lines: `chain HEX32`, `market M`, `quorum Q`, `import_weight W`, `tolerance_ms T` (genesis parameters),
//! `log PATH` (the lists' genesis and the fetcher stand-in's events), and one `note ACCOUNT:SESSION:WEIGHT:PUBLIC_HEX`
//! per validator in order. FEED: records of u64 position, u32 length, request (little-endian), appended.
//! OUTBOX: `notes-SEQ-vV.bin` (four requests, each u32 length then bytes) and `import-OP-N.bin` (one), written
//! once each (temporary file, renamed); the gateway submits them.
//!
//! RING: the validator's ring file outlives a chain (a re-anchored chain's service appends to the same file), so a
//! row is written once per chain, not once per file ([`RingFile`]; `ring-from` in DIR says where this chain's rows
//! start).
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ed25519_dalek::{Signer, SigningKey};
use tensor_model::feed::{self, Config, MarketTerms, Scenario};
use tensor_model::oracle::PeriodStatus;
use tensor_model::order::{hex, ticks_of_log, Batch, Digest32, Store};
use tensor_model::pipe::{self, Pipe, PipeGenesis};
use tensor_model::service::Log;
use tensor_model::service::OP_ORACLE_PRICE;
use tensor_model::settle::{OP_CLOSE, OP_SETTLE};
use tensor_model::user::{self, UserRequest};
use tensor_model::user_json;

fn unhex<const N: usize>(h: &str) -> [u8; N] {
    let mut out = [0u8; N];
    assert_eq!(h.len(), 2 * N, "hex of {N} bytes");
    for (k, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&h[2 * k..2 * k + 2], 16).expect("hex");
    }
    out
}

fn wall_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("a clock after 1970")
        .as_millis() as u64
}

enum Clock {
    /// The host's clock: a stand-in for the validator's own (NIC) clock.
    Host,
    TestOffset(PathBuf),
    /// TEST: the log's timeline at `speed` from `wall0`.
    Test {
        wall0: u64,
        log0: u64,
        speed: u64,
    },
}

impl Clock {
    fn parse(text: &str) -> Self {
        if text == "host" {
            return Clock::Host;
        }
        if let Some(path) = text.strip_prefix("test-offset:") {
            return Clock::TestOffset(path.into());
        }
        let f: Vec<&str> = text.split(':').collect();
        assert!(
            f.len() == 4 && f[0] == "test",
            "--clock host | test:WALL0_MS:LOG0_MS:SPEED"
        );
        Clock::Test {
            wall0: f[1].parse().expect("WALL0_MS"),
            log0: f[2].parse().expect("LOG0_MS"),
            speed: f[3].parse().expect("SPEED"),
        }
    }

    fn now_ms(&self) -> u64 {
        match self {
            Clock::Host => wall_ms(),
            Clock::TestOffset(path) => {
                let offset: i64 = std::fs::read_to_string(path)
                    .expect("test clock")
                    .trim()
                    .parse()
                    .expect("seconds");
                wall_ms().saturating_add_signed(offset * 1000)
            }
            Clock::Test { wall0, log0, speed } => log0 + wall_ms().saturating_sub(*wall0) * speed,
        }
    }
}

struct Conf {
    g: PipeGenesis,
    log: PathBuf,
}

fn read_conf(path: &Path) -> Conf {
    let text = std::fs::read_to_string(path).expect("the service's configuration");
    let mut kv = BTreeMap::new();
    let mut notes = Vec::new();
    for line in text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let (k, v) = line.split_once(' ').expect("KEY VALUE");
        if k == "note" {
            notes.push(pipe::note_key_arg(v.trim()));
        } else {
            kv.insert(k.to_string(), v.trim().to_string());
        }
    }
    let get = |k: &str| {
        kv.get(k)
            .unwrap_or_else(|| panic!("{k} in the configuration"))
            .clone()
    };
    Conf {
        g: PipeGenesis {
            chain: unhex::<32>(&get("chain")),
            market: get("market").parse().expect("market"),
            notes,
            quorum: get("quorum").parse().expect("quorum"),
            import_weight: get("import_weight").parse().expect("import_weight"),
            tolerance_ms: get("tolerance_ms").parse().expect("tolerance_ms"),
        },
        log: PathBuf::from(get("log")),
    }
}

fn write_once(path: &Path, bytes: &[u8]) {
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp).expect("an outbox file");
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .expect("write an outbox file");
    std::fs::rename(&tmp, path).expect("rename an outbox file");
}

fn framed(requests: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for r in requests {
        out.extend((r.len() as u32).to_le_bytes());
        out.extend(r);
    }
    out
}

fn unframed(bytes: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at + 4 <= bytes.len() {
        let n = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        if at + 4 + n > bytes.len() {
            break;
        }
        out.push(bytes[at + 4..at + 4 + n].to_vec());
        at += 4 + n;
    }
    out
}

/// The validator's ring file (`--ring`, 64-byte rows appended; its driver posts every row into the card's ring and
/// counts them in `RING.posted`), as one chain's service writes it.
///
/// The file outlives a chain: a re-anchored chain's service appends to the same file. A row carries no chain id and
/// n restarts on a new chain (the oracle position, the feed number), so a new chain's row can be byte-equal to a dead
/// chain's. Compared with the whole file, such a row was never appended: the card's ring (the newest rows) did not
/// hold it, the leader dropped its import (not in ring) and the market's oracle price stalled.
///
/// So a row is written once per chain: it is compared only with the rows from `from`, the file's length when this
/// chain's service first opened it, kept in its own directory (`ring-from`, written once, before it appends anything).
/// `rows` counts the whole file, every chain's rows, as the driver's `RING.posted` does.
struct RingFile {
    file: std::fs::File,
    /// Whole rows in the file.
    rows: usize,
    /// The first of this chain's rows.
    from: usize,
    /// This chain's rows (the file's from `from` on).
    mine: HashSet<[u8; 64]>,
}

impl RingFile {
    /// `ring` the file, `from_path` this chain's `ring-from`. `earlier`: when there is no `ring-from` yet, whether this
    /// chain's service ran here before (files in its outbox or store): a service that predates `ring-from` left its rows
    /// among the older chains' with no boundary, so the whole file counts as its own (as before; a dead chain's rows
    /// zeroed in place never equal a row). Otherwise the chain is new here and its rows start at the file's end.
    fn open(ring: &Path, from_path: &Path, earlier: bool) -> Self {
        let rows: Vec<[u8; 64]> = std::fs::read(ring)
            .unwrap_or_default()
            .chunks_exact(64)
            .map(|c| c.try_into().unwrap())
            .collect();
        let kept = std::fs::read_to_string(from_path)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        let from = match kept {
            Some(n) => n.min(rows.len()),
            None => {
                let n = if earlier { 0 } else { rows.len() };
                let tmp = from_path.with_extension("tmp");
                std::fs::File::create(&tmp)
                    .and_then(|mut f| {
                        f.write_all(format!("{n}\n").as_bytes())?;
                        f.sync_all()
                    })
                    .and_then(|_| std::fs::rename(&tmp, from_path))
                    .expect("write ring-from");
                n
            }
        };
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(ring)
            .expect("the ring file");
        Self {
            file,
            mine: rows[from..].iter().copied().collect(),
            rows: rows.len(),
            from,
        }
    }

    /// Appends `row` unless this chain wrote it already; true when appended (not yet synced).
    fn post(&mut self, row: [u8; 64]) -> bool {
        if !self.mine.insert(row) {
            return false;
        }
        self.file.write_all(&row).expect("append to the ring file");
        self.rows += 1;
        true
    }

    fn sync(&self) {
        self.file.sync_all().expect("sync the ring file");
    }
}

/// The chain's price row base ([`Pipe::price_base`], `--price-base N`): kept in this service's directory (`price-base`,
/// written once, before the service derives anything), so a restart on the same chain keeps the base it started with,
/// whatever it is given: every start derives the rows again from the feed, and they must be the bytes the ring file
/// and the outbox already hold (`ring-from`'s reason). A chain whose service ran here before `price-base` existed
/// (`earlier`: files in its outbox or store) numbered its rows from 0 and keeps 0. A new chain takes `asked` (none:
/// 0, as before). Returns the base and, when `asked` is not it, a line for the log. A `price-base` that does not read
/// as a number stops the service: guessing could give this validator other rows than the others'.
fn price_base(path: &Path, asked: Option<u64>, earlier: bool) -> (u64, Option<String>) {
    let base = match std::fs::read_to_string(path) {
        Ok(text) => text.trim().parse::<u64>().unwrap_or_else(|_| {
            panic!(
                "{}: not a price base ({text:?}); every validator's service of a chain must keep the same one",
                path.display()
            )
        }),
        Err(_) => {
            let b = if earlier { 0 } else { asked.unwrap_or(0) };
            let tmp = path.with_extension("tmp");
            std::fs::File::create(&tmp)
                .and_then(|mut f| {
                    f.write_all(format!("{b}\n").as_bytes())?;
                    f.sync_all()
                })
                .and_then(|_| std::fs::rename(&tmp, path))
                .expect("write price-base");
            b
        }
    };
    let note = asked.filter(|a| *a != base).map(|a| {
        format!(
            "price-base: this chain's price rows keep base {base} ({}); --price-base {a} is not used",
            if earlier && base == 0 {
                "its service ran here before the base existed"
            } else {
                "kept in price-base since its first start"
            }
        )
    });
    (base, note)
}

fn read_number(path: &Path) -> u64 {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

fn period_status(s: PeriodStatus) -> &'static str {
    match s {
        PeriodStatus::Forming => "forming",
        PeriodStatus::Live => "live",
        PeriodStatus::Settled => "settled",
        PeriodStatus::Failed => "failed",
    }
}

fn make_log(args: &[String]) {
    let out = PathBuf::from(&args[0]);
    let mut opt = BTreeMap::new();
    for pair in args[1..].chunks(2) {
        opt.insert(pair[0].clone(), pair[1].clone());
    }
    let get = |k: &str| opt.get(k).cloned().unwrap_or_else(|| panic!("{k}"));
    let scenario = match opt.get("--scenario").map(String::as_str) {
        None | Some("oracle") => Scenario::Oracle,
        Some("fallback") => Scenario::Fallback,
        Some("live") => Scenario::Live,
        Some(other) => panic!("--scenario oracle|fallback|live, not {other}"),
    };
    let roots = (0..4).map(feed::stand_in_root).collect();
    let seed = opt
        .get("--seed")
        .map(|s| s.parse().expect("seed"))
        .unwrap_or(7);
    let mut cfg = Config::new(seed, scenario, roots);
    cfg.product = feed::product(&get("--product"));
    cfg.market = get("--market").parse().expect("market");
    cfg.t0 = get("--t0").parse().expect("t0");
    cfg.expiry = opt.get("--expiry").map(|s| s.parse().expect("expiry"));
    let terms: Vec<u64> = get("--terms")
        .split(',')
        .map(|t| t.parse().expect("terms"))
        .collect();
    assert_eq!(terms.len(), 3, "--terms LO,VPT,K");
    cfg.terms = MarketTerms::Given(terms[0], terms[1], terms[2]);
    if let Some(level) = opt.get("--level") {
        cfg.start_level = level.parse().expect("level");
    }
    if let Some(base) = opt.get("--base") {
        cfg.base = base.parse().expect("base");
        assert!(cfg.base > 0, "--base is above 0");
    }
    if let Some(u) = opt.get("--test-users") {
        // TEST ONLY: accounts 1..=N with oracle cash and AMBA (users' calls on the stand-in).
        let f: Vec<u64> = u
            .split(',')
            .map(|x| x.parse().expect("--test-users N,CASH,AMBA"))
            .collect();
        assert_eq!(f.len(), 3, "--test-users N,CASH,AMBA");
        cfg.test_users = Some((f[0] as u32, f[1], f[2]));
    }
    if let Some(path) = opt.get("--board") {
        // LIVE: the board as a definition (tensor/model/boards/*.json): its items, sources and parameters.
        let board = tensor_model::board::BoardDef::read(Path::new(path))
            .unwrap_or_else(|e| panic!("--board {path}: {e}"));
        assert_eq!(board.product_id(), cfg.product, "--board is for --product");
        assert_eq!(
            cfg.scenario,
            Scenario::Live,
            "--board needs --scenario live"
        );
        cfg.board = Some(board);
    }
    assert!(
        cfg.expiry.is_some()
            || cfg
                .board
                .as_ref()
                .is_some_and(|b| b.schedule == tensor_model::oracle::PeriodKind::Weekly),
        "--expiry"
    );
    let log = feed::test_log(&cfg).unwrap_or_else(|e| panic!("the test sequencer: {e}"));
    std::fs::write(&out, log.to_bytes()).expect("write the log");
    let reference = tensor_model::service::Service::run(&log).expect("the log runs");
    let rows: Vec<String> = reference
        .rows
        .iter()
        .filter(|r| r.op == OP_CLOSE || r.op == OP_SETTLE)
        .map(|r| {
            format!(
                "{{\"op\":{},\"n\":{},\"value\":{},\"source\":{}}}",
                r.op, r.n, r.value, r.source
            )
        })
        .collect();
    println!(
        "{{\"log\":\"{}\",\"entries\":{},\"t0\":{},\"expiry\":{},\"rows\":[{}]}}",
        out.display(),
        log.entries.len(),
        log.genesis.time,
        cfg.expiry(),
        rows.join(",")
    );
}

/// The batch (bytes, digest) with sequence `seq` on top of `prev` held in any of `dirs` (their `batches/`).
fn find_batch(
    dirs: &[PathBuf],
    seq: u64,
    prev: &Digest32,
    known: &mut BTreeMap<PathBuf, Option<(u64, Digest32)>>,
) -> Option<(Vec<u8>, Digest32)> {
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir.join("batches")) else {
            continue;
        };
        for e in entries.flatten() {
            let path = e.path();
            if path.extension().is_some() {
                continue; // a file being written (.tmp)
            }
            let head = known.entry(path.clone()).or_insert_with(|| {
                let bytes = std::fs::read(&path).ok()?;
                let b = Batch::from_bytes(&bytes)?;
                Some((b.seq, b.prev))
            });
            if let Some((s, p)) = head {
                if *s == seq && p == prev {
                    let bytes = std::fs::read(&path).ok()?;
                    let d = tensor_model::order::sha256(&bytes);
                    if hex(&d) == path.file_name()?.to_string_lossy() {
                        return Some((bytes, d));
                    }
                }
            }
        }
    }
    None
}

fn run(args: &[String]) {
    let mut opt = BTreeMap::new();
    let mut leader = false;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--leader" {
            leader = true;
            i += 1;
        } else if args[i] == "--price-rows" {
            opt.insert(args[i].clone(), String::new());
            i += 1;
        } else {
            opt.insert(args[i].clone(), args[i + 1].clone());
            i += 2;
        }
    }
    let get = |k: &str| opt.get(k).cloned().unwrap_or_else(|| panic!("{k}"));
    let me: usize = get("--me").parse().expect("--me");
    let conf = read_conf(Path::new(&get("--conf")));
    let dir = PathBuf::from(get("--dir"));
    let ring_path = PathBuf::from(get("--ring"));
    let posted_path = PathBuf::from(format!("{}.posted", ring_path.display()));
    let feed_path = PathBuf::from(get("--feed"));
    let outbox = PathBuf::from(get("--outbox"));
    let peers: Vec<PathBuf> = get("--peers").split(',').map(PathBuf::from).collect();
    let clock = Clock::parse(opt.get("--clock").map(String::as_str).unwrap_or("host"));
    let status_path = opt.get("--status").map(PathBuf::from);
    let seed: [u8; 32] = std::fs::read(get("--note-secret"))
        .expect("the note key")
        .try_into()
        .expect("a 32-byte Ed25519 seed");
    let key = SigningKey::from_bytes(&seed);
    assert_eq!(
        key.verifying_key().to_bytes(),
        conf.g.notes[me].public,
        "the note key is not this validator's in the configuration"
    );
    std::fs::create_dir_all(&outbox).expect("the outbox");
    let log = Log::from_bytes(&std::fs::read(&conf.log).expect("the log")).expect("a log");
    let market = conf.g.market;
    let product = log
        .genesis
        .markets
        .iter()
        .find(|m| m.market == market)
        .map(|m| m.product)
        .expect("the log's genesis defines this market");
    // The accepted order is derived again from the feed at every start: the store keeps the bytes only.
    let _ = std::fs::remove_file(dir.join("certified.log"));
    let store = Store::open(&dir).expect("the batch store");
    let mut p = Pipe::with_store(conf.g.clone(), me, &log.genesis, store).expect("a service");
    // LIVE, a TC_WORM_GUARD sink: the oracle price rows (op 5, the house worm's mark) to the ring and imported.
    p.prices = opt.contains_key("--price-rows");
    // A locked board (the house's bootstrap quarter) takes no user call but money going back out (user::CallNotes::locked).
    p.calls.locked = opt.get("--board").is_some_and(|b| {
        tensor_model::board::BoardDef::read(Path::new(b))
            .unwrap_or_else(|e| panic!("--board {b}: {e}"))
            .locked
    });
    let price_max_age: Option<u64> = opt
        .get("--price-max-age")
        .map(|s| s.parse().expect("--price-max-age SECONDS"));
    let mut prices_passed = 0u64;
    // Notes already left in the outbox (a restart): never written twice; their nonces are used.
    let mut noted_seqs = BTreeSet::new();
    let mut max_nonce = None::<u64>;
    let mut imports_written = BTreeSet::new();
    for e in std::fs::read_dir(&outbox).expect("the outbox").flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if let Some(rest) = name.strip_prefix("notes-") {
            if let Some(seq) = rest.split('-').next().and_then(|s| s.parse::<u64>().ok()) {
                if rest.ends_with(&format!("-v{me}.bin")) {
                    noted_seqs.insert(seq);
                    for r in unframed(&std::fs::read(e.path()).unwrap_or_default()) {
                        if let Some(h) = pipe::parse(&r) {
                            max_nonce = Some(max_nonce.map_or(h.nonce, |m: u64| m.max(h.nonce)));
                        }
                    }
                }
            }
        } else if let Some(rest) = name.strip_prefix("import-") {
            imports_written.insert(rest.trim_end_matches(".bin").to_string());
        }
    }
    let first: u64 = opt
        .get("--first-nonce")
        .map(|s| s.parse().expect("nonce"))
        .unwrap_or(0);
    p.note_nonce = first.max(max_nonce.map_or(0, |m| m + 1));
    let mut intake = opt
        .get("--inbox")
        .filter(|_| leader)
        .map(|f| match opt.get("--board") {
            // A board definition's sources: one `TICKER.KEY` line each.
            Some(b) => {
                let board = tensor_model::board::BoardDef::read(Path::new(b))
                    .unwrap_or_else(|e| panic!("--board {b}: {e}"));
                assert_eq!(
                    board.product_id(),
                    product,
                    "--board is for this market's product"
                );
                tensor_model::intake::Intake::for_board(Path::new(f), &dir, &board)
            }
            None => tensor_model::intake::Intake::new(Path::new(f), &dir, product),
        });
    // Users' calls (`--calls DIR`): each call note's state, by its position.
    let calls_dir = opt.get("--calls").map(PathBuf::from);
    let mut user_calls: BTreeMap<u64, (u32, Digest32, String)> = BTreeMap::new();
    let mut deposits_seen = 0u64;
    // AMBA from the credit pool (`--pool-log`): the pool log replayed here, its applied moves into this chain's list.
    let pool_log = opt.get("--pool-log").map(PathBuf::from);
    let mut pool_feed = tensor_model::credit::PoolFeed::new();
    let mut pool_len = 0u64;
    let mut pool_ins_seen = 0u64;
    let mut revenue_seen = 0u64;
    // Every account the users' view shows (a call note's or a deposit's), newest last.
    let mut user_accounts: Vec<u32> = Vec::new();
    let ticks = if leader {
        ticks_of_log(&log)
    } else {
        Vec::new()
    };
    let mut tick = 0usize;
    // This chain's service ran here before when its outbox or its store holds anything (RingFile::open).
    let stored = std::fs::read_dir(dir.join("batches")).is_ok_and(|mut d| d.next().is_some());
    let earlier = !noted_seqs.is_empty() || !imports_written.is_empty() || stored;
    // The price rows' base (a re-anchored chain's: above the mark index its opening carries), fixed for the chain.
    let asked_base = opt
        .get("--price-base")
        .map(|s| s.parse::<u64>().expect("--price-base N"));
    let (base, note) = price_base(&dir.join("price-base"), asked_base, earlier);
    if let Some(note) = note {
        eprintln!("{note}");
    }
    p.price_base = base;
    let mut ring = RingFile::open(&ring_path, &dir.join("ring-from"), earlier);
    let mut feed_at = 0u64;
    let mut feed_records = 0u64;
    let mut known = BTreeMap::new();
    let mut waiting: Option<(u64, Vec<Vec<u8>>, usize)> = None;
    let mut last_status = String::new();
    let mut dirs = vec![dir.clone()];
    dirs.extend(peers.iter().filter(|d| **d != dir).cloned());
    let sign = |m: &[u8]| key.sign(m).to_bytes();
    loop {
        let now = clock.now_ms();
        // 1. The committed stream, as far as the gateway has relayed it.
        if let Ok(bytes) = std::fs::read(&feed_path) {
            let mut at = feed_at as usize;
            while at + 12 <= bytes.len() {
                let position = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                let n = u32::from_le_bytes(bytes[at + 8..at + 12].try_into().unwrap()) as usize;
                if at + 12 + n > bytes.len() {
                    break; // a record being appended
                }
                p.committed(position, &bytes[at + 12..at + 12 + n]);
                at += 12 + n;
                feed_records += 1;
            }
            feed_at = at as u64;
        }
        // 2. Accepted batches, applied in acceptance order (bytes from any holder, checked by digest).
        let mut fetch = |d: &Digest32, _: &[usize]| {
            dirs.iter()
                .find_map(|h| std::fs::read(h.join("batches").join(hex(d))).ok())
        };
        p.apply_ready(&mut fetch);
        // 3. Every close or settle row derived (ahead of a note, or by applying) is in the ring file.
        let derived: Vec<[u8; 64]> = p
            .ring
            .iter()
            .chain(p.derived.iter().flat_map(|(_, rows)| rows.iter()))
            .filter(|r| p.ring_op(r.op))
            .map(|r| r.bytes())
            .collect();
        let mut appended = false;
        for b in derived {
            appended |= ring.post(b);
        }
        if appended {
            ring.sync();
        }
        // 4. The leader takes each event when its clock reaches it (leader-stamped: the receipt clock).
        while leader && tick < ticks.len() && ticks[tick].0 <= now {
            for s in &ticks[tick].1 {
                p.orderer.submit(ticks[tick].0, s.clone());
            }
            tick += 1;
        }
        // 4b. LIVE: the reporter's newest value (the leader's inbox), at the leader's clock.
        if let Some(i) = intake.as_mut() {
            i.step(&mut p.orderer, now);
        }
        // 4c. Users' calls: every service records each call note; the leader takes its request (the bytes the gateway
        // kept, checked against the note's digest and this chain, market and account) into its next batch.
        // Deposits (tensor/release/docs/oracle.md section 8): the leader takes each applied OP_ORACLE_IN as the account's CashIn,
        // stamped with its position; every service checks it against the same request (CallNotes::backs).
        for (position, account, amount) in p.new_deposits.drain(..) {
            if leader {
                p.orderer
                    .submit(now, user::deposit_submission(position, account, amount));
            }
            deposits_seen += 1;
            user_accounts.retain(|a| *a != account);
            user_accounts.push(account);
        }
        // AMBA from the credit pool: each applied oracle_in line of this market and chain, read from this service's own
        // replay of the pool log; the leader takes it as the account's FromPool, every service checks it against this.
        if let Some(path) = &pool_log {
            let len = std::fs::metadata(path).map_or(0, |m| m.len());
            if len != pool_len {
                pool_len = len;
                let bytes = std::fs::read(path).unwrap_or_default();
                for (position, account, amount) in pool_feed.read(&bytes, market, &conf.g.chain) {
                    p.calls.pool_ins.insert(position, (account, amount));
                    if leader {
                        p.orderer
                            .submit(now, user::pool_submission(position, account, amount));
                    }
                    pool_ins_seen += 1;
                    user_accounts.retain(|a| *a != account);
                    user_accounts.push(account);
                }
            }
        }
        // The house's revenue (docs/oracle.md): the leader takes each applied OP_HOUSE_REVENUE
        // import as a HouseRevenue of this market's board, stamped with its position; every service checks it against
        // the same import (CallNotes::backs).
        for (position, account, amount) in p.new_revenue.drain(..) {
            if leader {
                p.orderer.submit(
                    now,
                    user::revenue_submission(
                        position,
                        account,
                        if p.calls.locked { [0; 32] } else { product },
                        amount,
                    ),
                );
            }
            revenue_seen += 1;
            user_accounts.retain(|a| *a != account);
            user_accounts.push(account);
        }
        for (position, account, digest) in p.new_calls.drain(..) {
            user_calls.insert(position, (account, digest, "noted".to_string()));
            user_accounts.retain(|a| *a != account);
            user_accounts.push(account);
            while user_calls.len() > 4096 {
                user_calls.pop_first();
            }
        }
        if leader {
            for (position, (account, digest, state)) in user_calls.iter_mut() {
                if state != "noted" && state != "missing" {
                    continue;
                }
                let Some(bytes) = calls_dir
                    .as_ref()
                    .and_then(|d| std::fs::read(d.join(hex(digest))).ok())
                else {
                    *state = "missing".to_string();
                    continue;
                };
                *state = match UserRequest::from_bytes(&bytes) {
                    _ if user::request_digest(&bytes) != *digest => {
                        "refused: the bytes are not the note's".into()
                    }
                    None => "refused: not a request".into(),
                    Some(r)
                        if r.chain != conf.g.chain
                            || r.market != market
                            || r.account != *account =>
                    {
                        "refused: another chain, market or account".into()
                    }
                    Some(r) if !user::allowed(&r.body) => "refused: not a user's call".into(),
                    Some(r) => {
                        p.orderer.submit(now, user::submission(*position, &r));
                        "submitted".into()
                    }
                };
            }
        }
        // 5. The next batch on what this service applied: note it (rows posted first).
        if waiting.is_none() {
            let seq = p.orderer.seq + 1;
            let prev = p.orderer.last;
            let mut next = find_batch(&dirs, seq, &prev, &mut known);
            if next.is_none() && leader && p.orderer.pending() > 0 {
                if let Some((row, bytes)) = p.orderer.form() {
                    next = Some((bytes, row.digest));
                }
            }
            if let Some((bytes, d)) = next {
                p.orderer.receive(&bytes);
                if !noted_seqs.contains(&seq) && !p.noted_by_me.contains(&d) {
                    if let Some(notes) = p.note(&d, now, &mut |m| sign(m)) {
                        for r in p.ring.iter().filter(|r| p.ring_op(r.op)) {
                            ring.post(r.bytes());
                        }
                        ring.sync();
                        waiting = Some((seq, notes, ring.rows));
                    }
                }
            }
        }
        // 6. Released only once the driver has posted the rows into the card's ring.
        if let Some((seq, notes, want)) = &waiting {
            if read_number(&posted_path) as usize >= *want {
                write_once(
                    &outbox.join(format!("notes-{seq:08}-v{me}.bin")),
                    &framed(notes),
                );
                noted_seqs.insert(*seq);
                waiting = None;
            }
        }
        // 7. The leader's service: each import once every validator's notes of its batch are committed.
        if leader {
            let due = p.imports_due();
            // The oracle price (op 5, --price-rows): only the newest due row is imported (an older one would only
            // be refused MARK_NOT_NEWER after it), and only while the source's newest print is at most
            // --price-max-age seconds old at the leader's clock (the coordinator, 3 December 2026: "stop posting a
            // stale index"); a stale or superseded row is passed over, never imported later.
            let newest_price = due
                .iter()
                .filter(|r| r.op == OP_ORACLE_PRICE)
                .map(|r| r.n)
                .max();
            let print_ts = (0u32..)
                .map_while(|h| p.orderer.service.lists.oracle_now().head(&product, h))
                .map(|h| h.value_source_ts)
                .max()
                .unwrap_or(0);
            let fresh = price_max_age.is_none_or(|a| (now / 1000).saturating_sub(print_ts) <= a);
            for r in due {
                let name = if r.op == OP_ORACLE_PRICE {
                    format!("{}-{:012}", r.op, r.n)
                } else {
                    format!("{}-{}", r.op, r.n)
                };
                if r.op == OP_ORACLE_PRICE && (Some(r.n) != newest_price || !fresh) {
                    if imports_written.insert(name) {
                        prices_passed += 1;
                    }
                    continue;
                }
                if imports_written.insert(name.clone()) {
                    let request = pipe::import_request(&conf.g.chain, &r);
                    write_once(
                        &outbox.join(format!("import-{name}.bin")),
                        &framed(&[request]),
                    );
                }
            }
        }
        // 8. What it holds, for the gateway's /v1 views and the tests.
        if let Some(path) = &status_path {
            let oracle = p.orderer.service.lists.oracle_now();
            let expiry = p
                .orderer
                .service
                .market(market)
                .expect("the log defines the market")
                .expiry;
            let period = oracle.period(&product, expiry);
            let live = tensor_model::oracle::live_value(oracle, &product, expiry);
            let rows: Vec<String> = p
                .derived
                .iter()
                .flat_map(|(_, rows)| rows.iter())
                .filter(|r| r.op == OP_CLOSE || r.op == OP_SETTLE)
                .map(|r| {
                    format!(
                        "{{\"op\":{},\"n\":{},\"value\":{},\"source\":{}}}",
                        r.op, r.n, r.value, r.source
                    )
                })
                .collect();
            let imports: Vec<String> = p
                .imports
                .iter()
                .map(|(at, r)| {
                    format!(
                        "{{\"position\":{at},\"op\":{},\"n\":{},\"value\":{},\"source\":{},\"agrees\":{}}}",
                        r.op, r.n, r.value, r.source, p.agrees(r)
                    )
                })
                .collect();
            let head = p
                .orderer
                .service
                .lists
                .oracle_now()
                .head(&product, tensor_model::intake::HEAD);
            let oracle_now = p.orderer.service.lists.oracle_now();
            let feed = intake.as_ref().map_or("null".to_string(), |i| {
                // Every source the intake feeds (a board definition's: one per key).
                let sources: Vec<String> = i
                    .feeds
                    .iter()
                    .map(|f| {
                        let h = oracle_now.head(&product, f.head);
                        serde_json::json!({
                            "key": f.key,
                            "head": f.head,
                            "fed": f.fed,
                            "fedTs": f.fed_ts,
                            "claims": f.claims,
                            "value": h.as_ref().map(|h| h.value),
                            "status": h.as_ref().map_or("none".to_string(), |h| format!("{:?}", h.status)),
                            "sourceTs": h.as_ref().map(|h| h.value_source_ts),
                            "openClaims": h.as_ref().map_or(0, |h| h.open_claims),
                        })
                        .to_string()
                    })
                    .collect();
                format!(
                    "{{\"seq\":{},\"fed\":{},\"claims\":{},\"pokes\":{},\"took\":\"{}\",\"headValue\":{},\"headStatus\":\"{}\",\"headSourceTs\":{},\"openClaims\":{},\"sources\":[{}]}}",
                    i.seq,
                    i.fed.map_or("null".to_string(), |v| v.to_string()),
                    i.claims,
                    i.pokes,
                    match i.took {
                        Some(tensor_model::intake::Took::Claim { .. }) => "claim",
                        Some(tensor_model::intake::Took::Claims { .. }) => "claims",
                        Some(tensor_model::intake::Took::Poke) => "poke",
                        None => "",
                    },
                    head.as_ref().map_or("null".to_string(), |h| h.value.to_string()),
                    head.as_ref().map_or("none".to_string(), |h| format!("{:?}", h.status)),
                    head.as_ref().map_or("null".to_string(), |h| h.value_source_ts.to_string()),
                    head.as_ref().map_or(0, |h| h.open_claims),
                    sources.join(",")
                )
            });
            let status = format!(
                "{{\"me\":{me},\"market\":{market},\"leader\":{leader},\"clock\":\"{}\",\"feedRecords\":{feed_records},\
                 \"seq\":{},\"accepted\":{},\"skipped\":{},\"forged\":{},\"pendingEvents\":{},\"eventsTaken\":{tick},\
                 \"eventsTotal\":{},\"noted\":{},\"ringRows\":{},\"ringFrom\":{},\"posted\":{},\"fingerprint\":\"{}\",\
                 \"oracleTime\":{},\"expiry\":{},\"period\":{},\"liveValue\":{},\"pricesPassed\":{prices_passed},\"priceBase\":{base},\"lastPrice\":{},\"feed\":{},\"rows\":[{}],\"imports\":[{}]}}",
                if matches!(clock, Clock::Host) { "host (stand-in for the validator's clock)" } else { "TEST" },
                p.orderer.seq,
                p.accepted.len(),
                p.skipped.len(),
                p.forged,
                p.orderer.pending(),
                ticks.len(),
                noted_seqs.len(),
                ring.rows,
                ring.from,
                read_number(&posted_path),
                hex(&p.fingerprint()),
                p.orderer.service.lists.oracle_time(),
                expiry,
                period.map_or("null".to_string(), |q| format!(
                    "{{\"status\":\"{}\",\"settlementValue\":{},\"settledTs\":{},\"valueDecimals\":{},\"effectiveListingTs\":{}}}",
                    period_status(q.status), q.settlement_value, q.settled_ts, q.value_decimals, q.effective_listing_ts
                )),
                live.map_or("null".to_string(), |v| v.to_string()),
                p.derived
                    .iter()
                    .flat_map(|(_, rows)| rows.iter())
                    .rfind(|r| r.op == OP_ORACLE_PRICE)
                    .map_or("null".to_string(), |r| format!(
                        "{{\"n\":{},\"value\":{}}}",
                        r.n, r.value
                    )),
                feed,
                rows.join(","),
                imports.join(",")
            );
            // Users: each call's state and result, the product's heads and claims, the users' cash and stake.
            let users = {
                let lists = &p.orderer.service.lists;
                let oracle = lists.oracle_now();
                let stake = lists.stake_now();
                let calls: Vec<serde_json::Value> = user_calls
                    .iter()
                    .rev()
                    .take(64)
                    .map(|(position, (account, digest, state))| {
                        let state = match p.orderer.user_results.get(position) {
                            Some(None) => "applied".to_string(),
                            Some(Some(e)) => format!("refused: {e}"),
                            None => state.clone(),
                        };
                        serde_json::json!({"position": position, "account": account, "digest": hex(digest), "state": state})
                    })
                    .collect();
                let mut accounts = serde_json::Map::new();
                for account in user_accounts.iter().rev().take(256) {
                    let id = user::account_id(*account);
                    // The account's staking-list AMBA: not staked (amba), staked and pointed at nothing (freeStake),
                    // pointed at sources now (pointed, by source).
                    let pointings: Vec<serde_json::Value> = stake
                        .pointings_of(&id)
                        .iter()
                        .map(|(s, now)| {
                            serde_json::json!({"product": user_json::product_name(&s.product), "head": s.head,
                                               "spec": hex(&s.spec), "pointed": now})
                        })
                        .collect();
                    let pointed: u64 = stake.pointings_of(&id).iter().map(|(_, n)| n).sum();
                    // An AMBA board's money: the account's AMBA in the oracle (what its next call can bond or fund
                    // with, counting what it sent and the oracle has not admitted yet), and AMBA the oracle paid back
                    // that the staking list has not credited yet (a CollectOracle credits it).
                    let collectable = tensor_model::OracleView::amba_returned(oracle, &id)
                        .saturating_sub(stake.oracle_returned(&id));
                    accounts.insert(
                        account.to_string(),
                        serde_json::json!({"cash": oracle.cash(&id), "amba": stake.amba(&id), "freeStake": stake.free(&id),
                                           "pointed": pointed, "staked": stake.free(&id).saturating_add(pointed),
                                           "pointings": pointings,
                                           "oracleAmba": oracle.amba_available(&id, stake),
                                           "oracleAmbaCollectable": collectable}),
                    );
                }
                let heads: Vec<serde_json::Value> = (0u32..)
                    .map_while(|h| oracle.head(&product, h))
                    .map(|h| {
                        let claims = (h.claim_seq.saturating_sub(8)..=h.claim_seq)
                            .filter_map(|q| oracle.claim(&product, h.head_id, q))
                            .map(|c| user_json::claim_json(&c))
                            .collect();
                        user_json::head_json(&h, claims)
                    })
                    .collect();
                let (cash_in, cash_out) = oracle.cash_moved();
                let (amba_in, amba_out) = stake.pool_moved();
                let amba_payouts: Vec<serde_json::Value> = stake
                    .pool_payouts()
                    .iter()
                    .rev()
                    .take(256)
                    .map(
                        |q| serde_json::json!({"account": q.account, "amount": q.amount, "n": q.n}),
                    )
                    .collect();
                let payouts: Vec<serde_json::Value> = oracle
                    .payouts()
                    .iter()
                    .rev()
                    .take(64)
                    .map(
                        |q| serde_json::json!({"account": q.account, "amount": q.amount, "n": q.n}),
                    )
                    .collect();
                let currency = match oracle.currency(&product) {
                    tensor_model::oracle::records::Currency::Usdc => "usdc",
                    tensor_model::oracle::records::Currency::Amba => "amba",
                };
                serde_json::json!({
                    "product": user_json::product_name(&product),
                    "currency": currency,
                    "oracleAmba": {"custody": oracle.amba_custody(), "held": oracle.amba_held()},
                    "cash": {"in": cash_in, "out": cash_out, "deposits": deposits_seen, "payouts": payouts},
                    "amba": {"in": amba_in, "out": amba_out, "moves": pool_ins_seen, "payouts": amba_payouts,
                             "poolLog": pool_log.is_some(), "poolStopped": pool_feed.stopped()},
                    "revenue": {
                        "imports": revenue_seen,
                        "board": oracle.board(&product).map(|b| serde_json::json!({
                            "prizeFunded": b.prize_funded, "delegatorFunded": b.delegator_funded,
                            "reserve": b.reserve, "liveDelegation": b.live_delegation,
                            "rewardIndex": b.reward_index.to_string(),
                        })),
                    },
                    "unbacked": p.unbacked,
                    "piecesDropped": p.calls.dropped,
                    "calls": calls,
                    "accounts": accounts,
                    "heads": heads,
                })
            };
            let status = format!("{},\"users\":{}}}", &status[..status.len() - 1], users);
            if status != last_status {
                write_once(path, status.as_bytes());
                last_status = status;
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A user's request from its JSON on stdin: `{"request": HEX, "digest": HEX, "says": TEXT}`, or `{"error": TEXT}`
/// (exit 1).
fn encode() {
    let mut text = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).expect("stdin");
    let out = serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|e| format!("not JSON: {e}"))
        .and_then(|v| user_json::request_from_json(&v));
    match out {
        Ok(r) => {
            let bytes = r.to_bytes();
            println!(
                "{}",
                serde_json::json!({"request": hex(&bytes), "digest": hex(&user::request_digest(&bytes)),
                                   "says": format!("{:?}", r)})
            );
        }
        Err(e) => {
            println!("{}", serde_json::json!({ "error": e }));
            std::process::exit(1);
        }
    }
}

/// What a user's request's bytes say: `{"digest": HEX, "says": TEXT, "allowed": BOOL}`, or `{"error": TEXT}` (exit 1).
fn decode(text: &str) {
    match user_json::unhex(text.trim()).and_then(|b| UserRequest::from_bytes(&b).map(|r| (b, r))) {
        Some((b, r)) => println!(
            "{}",
            serde_json::json!({"digest": hex(&user::request_digest(&b)), "says": format!("{:?}", r),
                               "allowed": user::allowed(&r.body), "chain": hex(&r.chain), "market": r.market,
                               "account": r.account})
        ),
        None => {
            println!(
                "{}",
                serde_json::json!({"error": "not a request of this version"})
            );
            std::process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => run(&args[1..]),
        Some("make-log") => make_log(&args[1..]),
        Some("encode") => encode(),
        Some("decode") => decode(args.get(1).expect("decode HEX")),
        _ => panic!("tensor-oracle-svc run ... | make-log OUT ... | encode < JSON | decode HEX"),
    }
}

#[cfg(test)]
mod tests {
    //! The ring file across a re-anchor: two chains' services on one validator's ring file.
    use super::*;
    use tensor_model::service::Row;

    /// A fresh directory: the ring file, the dead chain's and the new chain's service directories.
    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("oracle-svc-ring-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("chain-a")).unwrap();
        std::fs::create_dir_all(d.join("chain-b")).unwrap();
        d
    }

    /// An oracle price row (op 5) of market 1 at the fixed feed's value: what both chains derive at n.
    fn price(n: u64) -> [u8; 64] {
        Row {
            market: 1,
            op: OP_ORACLE_PRICE,
            source: 0,
            n,
            value: 100_000_000,
            account: 0,
            ..Default::default()
        }
        .bytes()
    }

    fn file_rows(path: &Path) -> Vec<[u8; 64]> {
        std::fs::read(path)
            .unwrap_or_default()
            .chunks_exact(64)
            .map(|c| c.try_into().unwrap())
            .collect()
    }

    /// The card's import ring (16 rows) after a term starts on the file's newest rows and its driver posts what is
    /// appended (oracle_ring.py, rules 1 and 2), and `ring_check` on it for `row`: the newest row for its (market, op,
    /// n) is the same row ("match"), another ("other"), or none ("absent": the leader drops the import).
    fn card_check(file: &[[u8; 64]], started_at: usize, row: &[u8; 64]) -> &'static str {
        let posted = &file[started_at.saturating_sub(16)..];
        let ring = &posted[posted.len().saturating_sub(16)..];
        let key = |r: &[u8; 64]| (r[0..5].to_vec(), r[8..16].to_vec());
        match ring.iter().rev().find(|r| key(r) == key(row)) {
            Some(r) if r == row => "match",
            Some(_) => "other",
            None => "absent",
        }
    }

    #[test]
    fn a_new_chain_appends_a_row_a_dead_chain_wrote() {
        let d = scratch("two-chains");
        let ring = d.join("ring-0.bin");
        // The dead chain: its first price (n 8) and 20 later prints.
        let mut a = RingFile::open(&ring, &d.join("chain-a/ring-from"), false);
        assert_eq!(a.from, 0);
        assert!(a.post(price(8)));
        for n in 9..29 {
            assert!(a.post(price(n)));
        }
        a.sync();
        drop(a);
        let dead = file_rows(&ring);
        assert_eq!(dead.len(), 21);
        // The re-anchored chain: its first price is byte-equal to the dead chain's (the reproduction's premise).
        assert!(dead.contains(&price(8)));
        let mut b = RingFile::open(&ring, &d.join("chain-b/ring-from"), false);
        assert_eq!((b.from, b.rows), (21, 21));
        // The whole-file comparison skipped this row; the per-chain one appends it.
        assert!(
            b.post(price(8)),
            "the new chain's row equal to a dead chain's was skipped"
        );
        b.sync();
        assert_eq!(b.rows, 22);
        let file = file_rows(&ring);
        assert_eq!(file.len(), 22);
        assert_eq!(file[21], price(8));
        // Importable: the card's ring, started on the newest 16 rows at the new chain's term and then posted the
        // appended row, holds it. Without it the dead chain's row is too old for the ring.
        assert_eq!(card_check(&file, 21, &price(8)), "match");
        assert_eq!(card_check(&dead, 21, &price(8)), "absent");
        // A second row of the new chain equal to a dead chain's row still in the card's ring is appended too.
        assert!(b.post(price(20)));
        assert!(!b.post(price(8)), "a row this chain wrote is written once");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_restart_on_the_same_chain_writes_nothing_twice() {
        let d = scratch("restart");
        let ring = d.join("ring-0.bin");
        let mut a = RingFile::open(&ring, &d.join("chain-a/ring-from"), false);
        a.post(price(8));
        a.sync();
        drop(a);
        let mut b = RingFile::open(&ring, &d.join("chain-b/ring-from"), false);
        b.post(price(8));
        b.post(price(9));
        b.sync();
        drop(b);
        // The new chain's service starts again: ring-from is kept, its rows are its own.
        let mut b = RingFile::open(&ring, &d.join("chain-b/ring-from"), true);
        assert_eq!((b.from, b.rows), (1, 3));
        assert!(!b.post(price(8)) && !b.post(price(9)));
        assert!(b.post(price(10)));
        b.sync();
        assert_eq!(file_rows(&ring).len(), 4);
        assert_eq!(
            std::fs::read_to_string(d.join("chain-b/ring-from")).unwrap(),
            "1\n"
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_file_written_before_ring_from_still_works() {
        let d = scratch("legacy");
        let ring = d.join("ring-0.bin");
        // Two dead chains' rows zeroed in place, then the running chain's rows, all written by a service without
        // ring-from.
        let mut bytes = vec![0u8; 64 * 5];
        bytes.extend(price(8));
        bytes.extend(price(9));
        std::fs::write(&ring, &bytes).unwrap();
        // The running chain's service, started again on this build (it ran before: earlier): the whole file is its own.
        let mut a = RingFile::open(&ring, &d.join("chain-a/ring-from"), true);
        assert_eq!((a.from, a.rows), (0, 7));
        assert!(!a.post(price(8)) && !a.post(price(9)), "nothing twice");
        assert!(a.post(price(10)));
        a.sync();
        drop(a);
        assert_eq!(
            std::fs::read_to_string(d.join("chain-a/ring-from")).unwrap(),
            "0\n"
        );
        // The next re-anchor: its rows start at the file's end.
        let mut b = RingFile::open(&ring, &d.join("chain-b/ring-from"), false);
        assert_eq!((b.from, b.rows), (8, 8));
        assert!(b.post(price(8)));
        b.sync();
        let file = file_rows(&ring);
        assert_eq!(file.len(), 9);
        assert_eq!(card_check(&file, 8, &price(8)), "match");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_ring_from_past_the_file_end_is_the_end() {
        let d = scratch("short");
        let ring = d.join("ring-0.bin");
        std::fs::write(d.join("chain-b/ring-from"), "40\n").unwrap();
        std::fs::write(&ring, price(8)).unwrap();
        let mut b = RingFile::open(&ring, &d.join("chain-b/ring-from"), true);
        assert_eq!((b.from, b.rows), (1, 1));
        assert!(b.post(price(8)));
        let _ = std::fs::remove_dir_all(&d);
    }

    // ---- the price rows' base (`--price-base`, `price-base` in DIR) ----

    /// A re-anchored chain's first start takes the base it is given and keeps it; a restart keeps it whatever it is
    /// given then (its rows, derived again from the feed, are the ones its ring file holds).
    #[test]
    fn a_new_chain_takes_its_base_and_keeps_it() {
        let d = scratch("base-new");
        let path = d.join("chain-b/price-base");
        assert_eq!(price_base(&path, Some(5730), false), (5730, None));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "5730\n");
        // The restart: the same base, given again or not given.
        assert_eq!(price_base(&path, Some(5730), true), (5730, None));
        assert_eq!(price_base(&path, None, true).0, 5730);
        // Given another one (a gateway that read another mark): kept, and said so.
        let (base, note) = price_base(&path, Some(6801), true);
        assert_eq!(base, 5730);
        assert!(note.unwrap().contains("keep base 5730"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "5730\n");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// No base given: 0, as before this option (a chain that carries no mark index).
    #[test]
    fn no_base_is_zero() {
        let d = scratch("base-none");
        let path = d.join("chain-a/price-base");
        assert_eq!(price_base(&path, None, false), (0, None));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "0\n");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A chain whose service ran here before `price-base` existed numbered its rows from 0: it keeps 0 (its ring file
    /// and outbox hold those rows; a new base would post every row of the chain again under new n).
    #[test]
    fn a_chain_from_before_the_base_keeps_zero() {
        let d = scratch("base-legacy");
        let path = d.join("chain-a/price-base");
        let (base, note) = price_base(&path, Some(5730), true);
        assert_eq!(base, 0);
        assert!(note.unwrap().contains("before the base existed"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "0\n");
        assert_eq!(price_base(&path, Some(5730), true).0, 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A `price-base` that is not a number stops the service rather than guess.
    #[test]
    #[should_panic(expected = "not a price base")]
    fn an_unreadable_base_stops_the_service() {
        let d = scratch("base-bad");
        let path = d.join("chain-a/price-base");
        std::fs::write(&path, "57x0\n").unwrap();
        price_base(&path, Some(5730), true);
    }

    /// The rows of a chain with a base are the rows without one, n moved up by the base: the ring file's "written
    /// once per chain" rule (RingFile) and the card's ring check hold as before.
    #[test]
    fn based_rows_pass_the_ring_like_any_others() {
        let d = scratch("base-ring");
        let ring = d.join("ring-0.bin");
        let base = 5730;
        let mut b = RingFile::open(&ring, &d.join("chain-b/ring-from"), false);
        for pos in [8, 19, 30] {
            assert!(b.post(price(base + pos)));
        }
        assert!(
            !b.post(price(base + 8)),
            "a row this chain wrote is written once"
        );
        b.sync();
        let file = file_rows(&ring);
        assert_eq!(card_check(&file, 0, &price(base + 30)), "match");
        assert_eq!(
            card_check(&file, 0, &price(30)),
            "absent",
            "an unbased row is not in the ring"
        );
        let _ = std::fs::remove_dir_all(&d);
    }
}
