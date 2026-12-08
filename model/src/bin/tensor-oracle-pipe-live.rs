//! One validator's oracle service running beside it during a four-validator fixture run, in the live
//! order (`tensor/release/docs/oracle.md`): it follows the committed stream, holds the
//! batches (the plan's, from the batch store: the host-to-host channel), and for each next batch posts the
//! close and settle rows that batch produces to its ring file, waits until its validator's driver has
//! posted them (`RING.posted`), and only then releases its notes (the fixture's client holds a range
//! carrying a batch's notes until every service has released them: `TC_API_CLIENT_GATE`). The leader's
//! service (`--me 0`) releases each import once every validator's notes of the batch that produced it are
//! committed. At the end it prints what it accepted, derived and saw.
//!
//! tensor-oracle-pipe-live --me V --log LOG --plan PLAN.txt --batches DIR --gate DIR --ring FILE
//!     --chain HEX32 --market M --quorum Q --note A:S:W:PUBLIC_HEX (x4) --close-range I --settle-range I
//!     [--clock-ms MS] [--timeout-s S] BODY...
//!
//! BODY... are the committed range bodies in order (the fixture's corpus: its client sends exactly these;
//! the release audit checks every validator's archive against them). `GATE/answered` (written by the
//! client) says how many ranges are committed and answered. Batch k's notes are in range k + 1.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tensor_model::order::hex;
use tensor_model::pipe::{self, Pipe, PipeGenesis};
use tensor_model::service::Log;
use tensor_model::settle::{OP_CLOSE, OP_SETTLE};

fn touch(path: &Path) {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, b"").expect("write a gate file");
    std::fs::rename(&tmp, path).expect("rename a gate file");
}

fn read_number(path: &Path) -> u64 {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut opt = std::collections::BTreeMap::new();
    let mut notes = Vec::new();
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            let v = args[i + 1].clone();
            if args[i] == "--note" {
                notes.push(pipe::note_key_arg(&v));
            } else {
                opt.insert(args[i].clone(), v);
            }
            i += 2;
        } else {
            files.push(args[i].clone());
            i += 1;
        }
    }
    let get = |k: &str| opt.get(k).cloned().unwrap_or_else(|| panic!("{k}"));
    let me: usize = get("--me").parse().unwrap();
    let mut chain = [0u8; 32];
    let h = get("--chain");
    for (k, b) in chain.iter_mut().enumerate() {
        *b = u8::from_str_radix(&h[2 * k..2 * k + 2], 16).unwrap();
    }
    let total: u64 = notes.iter().map(|k| k.weight).sum();
    let g = PipeGenesis {
        chain,
        market: get("--market").parse().unwrap(),
        notes,
        quorum: get("--quorum").parse().unwrap(),
        import_weight: total,
        tolerance_ms: 5_000,
    };
    let log = Log::from_bytes(&std::fs::read(get("--log")).unwrap()).unwrap();
    let plan: Vec<[u8; 32]> = std::fs::read_to_string(get("--plan"))
        .unwrap()
        .lines()
        .map(|l| {
            let h = l.split_whitespace().next().unwrap();
            let mut d = [0u8; 32];
            for (k, b) in d.iter_mut().enumerate() {
                *b = u8::from_str_radix(&h[2 * k..2 * k + 2], 16).unwrap();
            }
            d
        })
        .collect();
    let batches = PathBuf::from(get("--batches"));
    let gate = PathBuf::from(get("--gate"));
    let ring_path = PathBuf::from(get("--ring"));
    let posted_path = PathBuf::from(format!("{}.posted", ring_path.display()));
    let close_range: usize = get("--close-range").parse().unwrap();
    let settle_range: usize = get("--settle-range").parse().unwrap();
    // TEST: the fixture's oracle times are the sequencer's (months ahead of the host clock): the
    // service's clock is given, so the tolerance rule applies to it (default: far ahead, rule passes).
    let clock: u64 = opt
        .get("--clock-ms")
        .map(|s| s.parse().unwrap())
        .unwrap_or(u64::MAX / 4);
    let timeout = Duration::from_secs(
        opt.get("--timeout-s")
            .map(|s| s.parse().unwrap())
            .unwrap_or(900),
    );

    let mut p = Pipe::new(g, me, &log.genesis).expect("a service");
    let mut fed = 0usize; // ranges read from the committed stream
    let mut position = 0u64;
    let mut next = 0usize; // the next batch of the plan to note
    let mut waiting: Option<(usize, usize)> = None; // (batch, ring rows that must be posted)
                                                    // The ring file is the service's durable store of what it posted: a restarted service keeps it,
                                                    // never writes a row twice, and appends any row it derived that the file lacks (it stopped between
                                                    // deriving and writing). Its validator's driver posts the file's rows before the sink's first turn.
    let mut file_rows: Vec<[u8; 64]> = std::fs::read(&ring_path)
        .unwrap_or_default()
        .chunks_exact(64)
        .map(|c| c.try_into().unwrap())
        .collect();
    let restarted_with = file_rows.len();
    let mut released = (false, false);
    let mut events: Vec<String> = Vec::new();
    let started = Instant::now();
    let mut ring = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ring_path)
        .expect("the ring file");
    loop {
        let answered = read_number(&gate.join("answered")) as usize;
        while fed < answered.min(files.len()) {
            let body = std::fs::read(&files[fed]).expect("a body");
            for r in pipe::requests_of(&body).expect("a kept body") {
                position += 1;
                p.committed(position, &r);
            }
            fed += 1;
        }
        let mut fetch = |d: &[u8; 32], _: &[usize]| std::fs::read(batches.join(hex(d))).ok();
        p.apply_ready(&mut fetch);
        // Every close or settle row derived (by noting ahead or by applying) is in the ring file.
        let derived: Vec<[u8; 64]> = p
            .ring
            .iter()
            .chain(p.derived.iter().flat_map(|(_, rows)| rows.iter()))
            .filter(|r| r.op == OP_CLOSE || r.op == OP_SETTLE)
            .map(|r| r.bytes())
            .collect();
        let mut appended = false;
        for b in derived {
            if !file_rows.contains(&b) {
                ring.write_all(&b).expect("append to the ring file");
                file_rows.push(b);
                appended = true;
            }
        }
        if appended {
            ring.sync_all().expect("sync the ring file");
        }
        // A restarted service does not release a batch again.
        while waiting.is_none()
            && next < plan.len()
            && gate.join(format!("go-{}-v{}", next + 1, me)).exists()
        {
            next += 1;
        }
        // Note the next batch: post its rows, wait for the driver's acknowledgement, then release.
        if waiting.is_none() && next < plan.len() {
            if let Ok(bytes) = std::fs::read(batches.join(hex(&plan[next]))) {
                p.orderer.receive(&bytes);
            }
            let mut no_sign = |_: &[u8]| [0u8; 64]; // the notes themselves are in the corpus, signed
            if p.note(&plan[next], clock, &mut no_sign).is_some() {
                for r in p
                    .ring
                    .iter()
                    .filter(|r| r.op == OP_CLOSE || r.op == OP_SETTLE)
                {
                    let b = r.bytes();
                    if !file_rows.contains(&b) {
                        ring.write_all(&b).expect("append to the ring file");
                        file_rows.push(b);
                    }
                }
                ring.sync_all().expect("sync the ring file");
                waiting = Some((next, file_rows.len()));
            }
        }
        if let Some((k, want)) = waiting {
            if read_number(&posted_path) as usize >= want {
                touch(&gate.join(format!("go-{}-v{}", k + 1, me)));
                events.push(format!(
                    "{{\"batch\":{k},\"ring_rows\":{want},\"released_s\":{:.3}}}",
                    started.elapsed().as_secs_f64()
                ));
                waiting = None;
                next += 1;
            }
        }
        if me == 0 {
            for r in p.imports_due() {
                let (name, done) = if r.op == OP_CLOSE {
                    (format!("go-close-{close_range}"), &mut released.0)
                } else if r.op == OP_SETTLE {
                    (format!("go-settle-{settle_range}"), &mut released.1)
                } else {
                    continue;
                };
                if !*done {
                    touch(&gate.join(name));
                    *done = true;
                    events.push(format!(
                        "{{\"import\":{},\"released_s\":{:.3}}}",
                        r.op,
                        started.elapsed().as_secs_f64()
                    ));
                }
            }
        }
        // Done once the settle import's range is read; the leader's service then lets the client send
        // the rest (`go-end`, the hold on the range after the settle's).
        if fed > settle_range || started.elapsed() > timeout {
            if me == 0 && fed > settle_range {
                touch(&gate.join("go-end"));
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let accepted: Vec<String> = p.accepted.iter().map(|(at, _)| at.to_string()).collect();
    for e in &events {
        println!("{e}");
    }
    for (at, r) in &p.imports {
        println!(
            "{{\"import_at\":{at},\"op\":{},\"n\":{},\"value\":{},\"agrees\":{}}}",
            r.op,
            r.n,
            r.value,
            p.agrees(r)
        );
    }
    println!(
        "{{\"me\":{me},\"restarted_with_ring_rows\":{restarted_with},\"ranges_read\":{fed},\"of\":{},\"accepted\":{},\"accepted_positions_sha256\":\"{}\",\"applied\":{},\"skipped\":{},\"ring_rows\":{},\"noted\":{next},\"fingerprint\":\"{}\",\"seconds\":{:.1}}}",
        files.len(),
        p.accepted.len(),
        hex(&tensor_model::order::sha256(accepted.join(",").as_bytes())),
        p.derived.len(),
        p.skipped.len(),
        file_rows.len(),
        hex(&p.fingerprint()),
        started.elapsed().as_secs_f64()
    );
}
