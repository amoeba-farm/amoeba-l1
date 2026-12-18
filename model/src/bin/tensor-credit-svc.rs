//! One validator's credit service: the stake pool that backs the house maker
//! (`tensor/release/docs/markets.md`, "Credit"; the rules are
//! `tensor_model::credit`).
//!
//! It reads the pool log from its first line, applies each line, and appends
//! the ring rows the lines derive to its validator's ring file: 64 bytes a row,
//! as `tensor-oracle-svc run` writes them (`service::Row::bytes`), `op` 7,
//! `source` 0, `n` the market's line number from 1, `value` the target line.
//! A spot house's market (a `house` line, the unified contract section 21)
//! gets `op` 40 (HOUSE_LINE) rows naming the house in `account` instead, and
//! one `op` 41 (HOUSE_TARGET) row for each price sample the pool applies
//! (`tensor_model::credit` module documentation). With `--chain MARKET` the
//! ring file takes those two kinds only for that market (the chain's own: a
//! sample every few seconds would otherwise crowd every other chain's import
//! ring, whose card keeps its newest 16 rows); every other row as before.
//! A restart rebuilds everything from the log and appends only the rows beyond
//! those already in the file (it stops if the file's rows are not this log's).
//! With `--follow` it keeps polling the log for appended lines. A line it can't
//! parse stops it (exit 2), with the reason in the status.
//!
//!   tensor-credit-svc run --me V --log PATH --ring PATH --status PATH [--chain MARKET] [--follow]
//!   tensor-credit-svc check --log PATH        prints the final status (exit 1 if the log stops it)
//!
//! The status JSON (written to a temporary file and renamed): `me`, `ringFile`
//! (rows in the ring file), `posted` (`RING.posted`, the driver's), then
//! `pos` (the last log position applied), `time`, `lines`, `stopped` (null or
//! why), `fingerprint` (SHA-256 of the pool and its lines, hex), `ringRows`,
//! `refused` [{pos, time, kind, reason}], and once the genesis is read:
//! `params`, `price` {last, lastTs, firstTs, average, fresh, lends}, `pool`
//! {amba, shares, activeShares, unbondingShares, activeAmba, epoch},
//! `capacity`, `allocated`, `open` [market], `markets` [{market, expiry, open,
//! target, lent, lentPosition, counted, settled, line {n, value}, shortfall
//! {position, d, r, setAside, left, waiting}}], `accounts` [{id, free, shares,
//! unbonding, unbondTs, unbondEnds, value}; an account with AMBA from the
//! bridge's vault also carried, bridged, out], `exits` [{market, position, id,
//! x, paid}], `minted`, `totalAmba`, and once an account has AMBA from the
//! bridge's vault (`tensor/release/docs/bridge.md`, section 5.2) `flows`
//! {carried, bridged, out, supply}, and once a `house` line is read `houses`
//! [{market, account, stepBps, windowS, bandBps, samples}]. `check` prints the same without
//! the first three. A ring file whose rows are not this log's adds `ringError` and stops
//! the service (exit 2).
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use tensor_model::credit::{json_str, Replay, OP_HOUSE_LINE, OP_HOUSE_TARGET};
use tensor_model::service::Row;

const ROW: usize = 64;

fn read_number(path: &Path) -> u64 {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

fn write_atomic(path: &Path, bytes: &[u8]) {
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let mut f = std::fs::File::create(&tmp).expect("the status file");
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .expect("write the status file");
    std::fs::rename(&tmp, path).expect("rename the status file");
}

/// The log's bytes from `offset` on (none while it doesn't exist).
fn read_from(path: &Path, offset: u64) -> Vec<u8> {
    let Ok(mut f) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    f.seek(SeekFrom::Start(offset))
        .and_then(|_| f.read_to_end(&mut out))
        .expect("read the pool log");
    out
}

fn options(args: &[String]) -> (BTreeMap<String, String>, bool) {
    let mut opt = BTreeMap::new();
    let mut follow = false;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--follow" {
            follow = true;
            i += 1;
        } else {
            let v = args
                .get(i + 1)
                .unwrap_or_else(|| panic!("{} needs a value", args[i]));
            opt.insert(args[i].clone(), v.clone());
            i += 2;
        }
    }
    (opt, follow)
}

fn check(args: &[String]) {
    let (opt, _) = options(args);
    let log = PathBuf::from(opt.get("--log").expect("--log PATH"));
    let mut replay = Replay::new();
    let (_, result) = replay.feed_bytes(&read_from(&log, 0));
    println!("{}", replay.status_json(&[]));
    if result.is_err() {
        std::process::exit(1);
    }
}

fn run(args: &[String]) {
    let (opt, follow) = options(args);
    let get = |k: &str| opt.get(k).cloned().unwrap_or_else(|| panic!("{k}"));
    let me: u32 = get("--me").parse().expect("--me V");
    let log = PathBuf::from(get("--log"));
    let ring_path = PathBuf::from(get("--ring"));
    let status_path = PathBuf::from(get("--status"));
    // --chain MARKET: a spot house's rows only for this chain's own market.
    let chain: Option<u32> = opt
        .get("--chain")
        .map(|v| v.parse().expect("--chain MARKET"));
    let keep = |r: &Row| {
        chain.is_none_or(|m| (r.op != OP_HOUSE_LINE && r.op != OP_HOUSE_TARGET) || r.market == m)
    };
    let posted_path = PathBuf::from(format!("{}.posted", ring_path.display()));
    // Their folders (a service on another host starts in an empty one).
    for p in [&ring_path, &status_path] {
        if let Some(dir) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).expect("the ring and status folders");
        }
    }
    // The rows already in the ring file (a restart). A partial row at its end
    // (a write cut short) was never a row: dropped.
    let mut file = std::fs::read(&ring_path).unwrap_or_default();
    let whole = file.len() / ROW * ROW;
    if whole != file.len() {
        eprintln!(
            "tensor-credit-svc: dropping a partial row ({} bytes) at the end of {}",
            file.len() - whole,
            ring_path.display()
        );
        file.truncate(whole);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&ring_path)
            .and_then(|f| f.set_len(whole as u64))
            .expect("truncate the ring file");
    }
    let mut ring = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ring_path)
        .expect("the ring file");
    let mut in_file = file.len() / ROW;
    // The replay's rows looked at so far (the ring file holds the kept ones).
    let mut seen = 0usize;
    let mut replay = Replay::new();
    let mut offset = 0u64;
    let mut posted = None;
    let mut first = true;
    loop {
        let bytes = read_from(&log, offset);
        let (used, result) = replay.feed_bytes(&bytes);
        offset += used as u64;
        // Once, after the log as it stood at start: the file's rows must be
        // this log's first rows.
        let mut ring_error = None;
        if first {
            let mine: Vec<(usize, &Row)> = replay
                .rows
                .iter()
                .enumerate()
                .filter(|(_, r)| keep(r))
                .collect();
            let ours: Vec<u8> = mine
                .iter()
                .take(in_file)
                .flat_map(|(_, r)| r.bytes())
                .collect();
            if in_file > mine.len() || ours != file {
                ring_error = Some(format!(
                    "the ring file's {in_file} rows are not this log's (it derives {})",
                    mine.len()
                ));
            } else {
                seen = if in_file == 0 {
                    0
                } else {
                    mine[in_file - 1].0 + 1
                };
            }
        }
        if ring_error.is_none() && replay.rows.len() > seen {
            let new: Vec<u8> = replay.rows[seen..]
                .iter()
                .filter(|r| keep(r))
                .flat_map(|r| r.bytes())
                .collect();
            if !new.is_empty() {
                ring.write_all(&new)
                    .and_then(|_| ring.sync_all())
                    .expect("append to the ring file");
            }
            in_file += new.len() / ROW;
            seen = replay.rows.len();
        }
        let now_posted = read_number(&posted_path);
        let stopped = ring_error.clone().or(result.err());
        if first || used > 0 || posted != Some(now_posted) || stopped.is_some() {
            let mut head = vec![
                ("me", me.to_string()),
                ("ringFile", in_file.to_string()),
                ("posted", now_posted.to_string()),
            ];
            if let Some(e) = &ring_error {
                head.push(("ringError", json_str(e)));
            }
            write_atomic(&status_path, replay.status_json(&head).as_bytes());
            posted = Some(now_posted);
        }
        first = false;
        if let Some(e) = stopped {
            eprintln!("tensor-credit-svc: stopped: {e}");
            std::process::exit(2);
        }
        if !follow {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("run") => run(&args[1..]),
        Some("check") => check(&args[1..]),
        _ => {
            eprintln!(
                "tensor-credit-svc run --me V --log PATH --ring PATH --status PATH [--chain MARKET] [--follow]\n\
                 tensor-credit-svc check --log PATH"
            );
            std::process::exit(2);
        }
    }
}
