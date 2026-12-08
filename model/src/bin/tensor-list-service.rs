//! One validator's oracle service under option 3
//! (`tensor/release/docs/oracle.md`, section 4): a
//! long-lived process holding both lists, its pool of list events and its
//! durable batch store. The rig's runner is the host-to-host channel: it
//! carries events, announcements, batch bytes and the card's certified rows
//! between the four services, one command a line on stdin, one JSON line a
//! reply on stdout.
//!
//! tensor-list-service --log LOG --dir DIR [--max-batch-bytes N] [--journal ROWS]
//!
//! LOG gives the genesis only (its entries are not read). DIR is the durable
//! store; on start the service replays its `certified.log` (reply
//! `{"recovered":SEQ,"missing":[DIGEST,...]}`). With `--journal ROWS` it
//! recovers instead from its validator's journal rows (80-byte records, the
//! `certified.log` layout; section 9.9): checked whole by the live rules, the
//! batches by digest from DIR, `certified.log` written again from them. Rows
//! whose bytes DIR lacks are named in `missing`; the runner fetches them from
//! a holder and hands them in with `certified`.
//!
//! Commands (hex for bytes and digests):
//!   submit CLOCK_MS SUBMISSION      an event (borsh `order::Submission`)
//!   form                            as the stream's leader: batch seq + 1
//!   receive BATCH                   bytes from the channel (stored by digest)
//!   get DIGEST                      the bytes held for a digest
//!   row SEQ DIGEST                  the leader announced (SEQ, DIGEST): the ring row to post, if held
//!   certified SEQ BYTES DIGEST PREV a row the card certified: apply it (or name the missing bytes)
//!   state                           sequence, last digest, fingerprint, pending, positions
//!   pending                         sequence and pending count (cheap)
//!   rows                            every market row emitted, in order
use std::io::{BufRead, Write};
use std::path::Path;

use tensor_model::order::{hex, rows_from_records, Applied, ListRow, Orderer, Store, Submission};
use tensor_model::service::{Log, Row};

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex"))
        .collect()
}

fn d32(s: &str) -> [u8; 32] {
    unhex(s).try_into().expect("a 32-byte digest")
}

fn row_json(r: &ListRow) -> String {
    format!(
        "{{\"seq\":{},\"bytes\":{},\"digest\":\"{}\",\"prev\":\"{}\",\"ring\":\"{}\"}}",
        r.seq,
        r.bytes,
        hex(&r.digest),
        hex(&r.prev),
        hex(&r.ring_bytes())
    )
}

fn rows_json(rows: &[Row]) -> String {
    let items: Vec<String> = rows
        .iter()
        .map(|r| {
            format!(
                "{{\"market\":{},\"op\":{},\"source\":{},\"n\":{},\"value\":{}}}",
                r.market, r.op, r.source, r.n, r.value
            )
        })
        .collect();
    format!("[{}]", items.join(","))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let get = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .map(|i| args[i + 1].clone())
    };
    let log =
        Log::from_bytes(&std::fs::read(get("--log").expect("--log LOG")).expect("read the log"))
            .expect("a log");
    let dir = get("--dir").expect("--dir DIR");
    let store = Store::open(Path::new(&dir)).expect("the store");
    let (mut o, pending, from_journal) = match get("--journal") {
        Some(path) => {
            let rows = rows_from_records(&std::fs::read(path).expect("read the journal rows"))
                .expect("journal rows");
            let (o, pending) =
                Orderer::recover_from_journal(&log.genesis, store, &rows, &mut |_| Vec::new())
                    .unwrap_or_else(|e| {
                        println!("{{\"error\":\"{e}\"}}");
                        std::process::exit(2)
                    });
            (o, pending, true)
        }
        None => {
            let (o, pending) = Orderer::recover(&log.genesis, store).expect("recovery");
            (o, pending, false)
        }
    };
    if let Some(n) = get("--max-batch-bytes") {
        o.max_batch_bytes = n.parse().expect("--max-batch-bytes N");
    }
    // Certified rows not yet applied, in order: (row, from recovery).
    // From the journal they are applied as certified rows (appended to the
    // certified.log written again at recovery); from certified.log, not again.
    let mut waiting: Vec<(ListRow, bool)> =
        pending.into_iter().map(|r| (r, !from_journal)).collect();
    let out = std::io::stdout();
    let mut out = out.lock();
    let missing: Vec<String> = waiting
        .iter()
        .map(|(r, _)| format!("\"{}\"", hex(&r.digest)))
        .collect();
    writeln!(
        out,
        "{{\"recovered\":{},\"missing\":[{}]}}",
        o.seq,
        missing.join(",")
    )
    .unwrap();
    out.flush().unwrap();
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("stdin");
        let w: Vec<&str> = line.split_whitespace().collect();
        let reply = match w.first().copied() {
            Some("submit") => {
                let s: Submission =
                    borsh::BorshDeserialize::try_from_slice(&unhex(w[2])).expect("a submission");
                o.submit(w[1].parse().expect("a clock"), s);
                format!("{{\"pending\":{}}}", o.pending())
            }
            Some("form") => match o.form() {
                Some((r, bytes)) => format!("{{\"row\":{},\"batch\":\"{}\"}}", row_json(&r), hex(&bytes)),
                None => "{\"row\":null}".into(),
            },
            Some("receive") => format!("{{\"digest\":\"{}\"}}", hex(&o.receive(&unhex(w[1])))),
            Some("get") => match o.store.get(&d32(w[1])) {
                Some(b) => format!("{{\"bytes\":\"{}\"}}", hex(&b)),
                None => "{\"bytes\":null}".into(),
            },
            Some("row") => match o.row_for(w[1].parse().expect("a sequence"), &d32(w[2]), true) {
                Some(r) => format!("{{\"post\":{}}}", row_json(&r)),
                None => "{\"post\":null}".into(),
            },
            Some("certified") => {
                let row = ListRow {
                    seq: w[1].parse().expect("a sequence"),
                    bytes: w[2].parse().expect("a byte count"),
                    digest: d32(w[3]),
                    prev: d32(w[4]),
                };
                // Rows from recovery whose bytes were missing go first, in order.
                if !waiting.iter().any(|(r, _)| *r == row) {
                    waiting.push((row, false));
                }
                let mut result = String::from("{\"applied\":null}");
                while let Some((next, recovered)) = waiting.first().copied() {
                    let r = if recovered {
                        o.apply_recovered(&next)
                    } else {
                        o.certified(&next)
                    };
                    match r {
                        Ok(Applied::Rows(rows)) => {
                            waiting.remove(0);
                            result = format!("{{\"applied\":{},\"rows\":{}}}", next.seq, rows_json(&rows));
                        }
                        Ok(Applied::Missing(d)) => {
                            result = format!("{{\"missing\":\"{}\",\"seq\":{}}}", hex(&d), next.seq);
                            break;
                        }
                        Err(e) => {
                            waiting.remove(0);
                            result = format!("{{\"error\":\"{e}\",\"seq\":{}}}", next.seq);
                            break;
                        }
                    }
                }
                result
            }
            Some("state") => format!(
                "{{\"seq\":{},\"last\":\"{}\",\"fingerprint\":\"{}\",\"pending\":{},\"stake_pos\":{},\"oracle_pos\":{},\"rows\":{}}}",
                o.seq,
                hex(&o.last),
                hex(&o.fingerprint()),
                o.pending(),
                o.service.lists.stake_pos(),
                o.service.lists.oracle_pos(),
                o.service.rows.len()
            ),
            Some("pending") => format!("{{\"seq\":{},\"pending\":{}}}", o.seq, o.pending()),
            Some("rows") => format!("{{\"rows\":{}}}", rows_json(&o.service.rows)),
            Some("quit") => break,
            _ => "{\"error\":\"unknown command\"}".into(),
        };
        writeln!(out, "{reply}").unwrap();
        out.flush().unwrap();
    }
}
