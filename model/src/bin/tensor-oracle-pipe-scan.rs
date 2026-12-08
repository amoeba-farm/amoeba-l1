//! Reads a Core B term pipeline's committed range bodies (a corpus's
//! `grants.body`, `0000.body`, ... or a run's archive `body-NNNN`, in commit
//! order, the bootstrap first) and prints what the oracle service beside a
//! validator reads from them (`tensor/release/docs/oracle.md`): every
//! accepted batch digest and every import, with its
//! stream position. One JSON line each, then a summary line. LOG gives the
//! lists' genesis (as for `tensor-list-service`); batches are not applied here.
//!
//! tensor-oracle-pipe-scan --log LOG --chain HEX32 --market M --quorum Q
//!     --note ACCOUNT:SESSION:WEIGHT:PUBLIC_HEX (once per validator, in order) [--batches DIR] BODY...
//!
//! With --batches DIR (the batches' bytes by digest, the host-to-host channel's content), the
//! service also applies every accepted batch in order, prints the close and settle rows it derives,
//! and checks each committed import against them (`"agrees"`); the exit is nonzero when an accepted
//! batch's bytes are missing or an import is not one it derived.
use tensor_model::order::hex;
use tensor_model::pipe::{self, PipeGenesis};
use tensor_model::service::Log;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (mut chain, mut market, mut quorum, mut notes, mut files) =
        ([0u8; 32], 0u32, 0u64, Vec::new(), Vec::new());
    let mut log_path = None;
    let mut batches: Option<std::path::PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let value = || args.get(i + 1).cloned().expect("a value after the option");
        match args[i].as_str() {
            "--chain" => {
                let h = value();
                for (k, b) in chain.iter_mut().enumerate() {
                    *b = u8::from_str_radix(&h[2 * k..2 * k + 2], 16).expect("hex");
                }
                i += 2;
            }
            "--batches" => {
                batches = Some(value().into());
                i += 2;
            }
            "--log" => {
                log_path = Some(value());
                i += 2;
            }
            "--market" => {
                market = value().parse().expect("--market M");
                i += 2;
            }
            "--quorum" => {
                quorum = value().parse().expect("--quorum Q");
                i += 2;
            }
            "--note" => {
                let v = value();
                notes.push(pipe::note_key_arg(&v));
                i += 2;
            }
            path => {
                files.push(path.to_string());
                i += 1;
            }
        }
    }
    let total: u64 = notes.iter().map(|k| k.weight).sum();
    let g = PipeGenesis {
        chain,
        market,
        notes,
        quorum,
        import_weight: total,
        tolerance_ms: 0,
    };
    let bodies: Vec<Vec<u8>> = files
        .iter()
        .map(|f| std::fs::read(f).expect("read a body"))
        .collect();
    let stream = pipe::stream(&bodies).expect("kept bodies");
    let log = Log::from_bytes(&std::fs::read(log_path.expect("--log LOG")).expect("read the log"))
        .expect("a log");
    let mut p = pipe::Pipe::new(g, 0, &log.genesis).expect("a service");
    let mut accepted = 0;
    let mut imports = 0;
    for (pos, r) in &stream {
        p.committed(*pos, r);
        if p.accepted.len() > accepted {
            let (at, d) = p.accepted[accepted];
            println!(
                "{{\"accepted\":\"{}\",\"position\":{at},\"weight\":{}}}",
                hex(&d),
                p.note_weight(&d)
            );
            accepted += 1;
        }
        if p.imports.len() > imports {
            let (at, r) = p.imports[imports];
            println!(
                "{{\"import\":{{\"market\":{},\"op\":{},\"source\":{},\"n\":{},\"value\":{}}},\"position\":{at}}}",
                r.market, r.op, r.source, r.n, r.value
            );
            imports += 1;
        }
    }
    let mut failed = false;
    if let Some(dir) = batches {
        let mut fetch = |d: &[u8; 32], _: &[usize]| std::fs::read(dir.join(hex(d))).ok();
        p.apply_ready(&mut fetch);
        for (d, rows) in &p.derived {
            for r in rows.iter().filter(|r| r.op == 3 || r.op == 4) {
                println!(
                    "{{\"derived\":{{\"op\":{},\"n\":{},\"value\":{},\"source\":{}}},\"batch\":\"{}\"}}",
                    r.op,
                    r.n,
                    r.value,
                    r.source,
                    hex(d)
                );
            }
        }
        let applied = p.derived.len() + p.skipped.len();
        for (at, r) in &p.imports {
            let agrees = p.agrees(r);
            failed |= !agrees;
            println!("{{\"import_at\":{at},\"agrees\":{agrees}}}");
        }
        failed |= applied < p.accepted.len();
        println!(
            "{{\"applied\":{},\"skipped\":{},\"waiting_for_bytes\":{},\"fingerprint\":\"{}\"}}",
            p.derived.len(),
            p.skipped.len(),
            p.accepted.len() - applied,
            hex(&p.fingerprint())
        );
    }
    println!(
        "{{\"bodies\":{},\"positions\":{},\"accepted\":{accepted},\"imports\":{imports}}}",
        bodies.len(),
        stream.len()
    );
    if failed {
        std::process::exit(1);
    }
}
