//! The oracle service for one validator
//! (`tensor/release/docs/oracle.md`, section 1): runs the
//! ordered log through both lists and writes the ring rows its validator's
//! card needs, 64 bytes each (80 with `--node-time`), in order (`settle::RingRow`, as
//! `tests/runtime_kernel_gpu.py` `ring_post` packs them), and one JSON line
//! a row on stdout.
//!
//! tensor-oracle-service --log LOG --public KEYHEX --rows OUT
//!     [--expect PRE --expect-out FILE] [--node-time [--posted-ms MS]]
//!
//! `--node-time`: for `TC_NODE_TIME` builds, 80-byte rows
//! (`Service::row_bytes_timed`, `Row::bytes_timed`): the 64 bytes, then
//! `posted_ms` (`--posted-ms` or this host's clock when the rows are written)
//! and `due_ms` (a close: its market's expiry × 1000; else 0)
//! (`tensor/release/docs/oracle.md` section 3).
//!
//! `--expect`: a market's pre-settlement account rows (`account:net_lots:
//! cash_ticks,...`; every other account 0); with a settle row, writes the
//! model's settled rows for all 1,024 accounts to `--expect-out` (hex, 16
//! bytes each: `settle::settle_rows` on the settle row's value, the form
//! `tests/runtime_kernel_gpu.py --settle-expect` reads).
//!
//! `--store DIR` (option 3, tensor/release/docs/oracle.md
//! section 4): the lists come from the certified batches in this validator's
//! durable store (`tensor-list-service`'s directory), replayed in sequence;
//! the log gives the genesis only. Refused while a certified batch's bytes are
//! missing from the store.
//!
//! `--public`: a file holding this validator's Falcon-512 public key in
//! hex. The service refuses a validator its lists do not list in the
//! latest configuration.
use tensor_model::order::{Orderer, Store};
use tensor_model::service::{Log, Service};
use tensor_model::settle::{settle_rows, settled_bytes, Row, Terms, ACCOUNTS, OP_SETTLE};
use tensor_model::validators::validator_id;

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
    let text =
        std::fs::read_to_string(get("--public").expect("--public KEYHEX")).expect("read the key");
    let t = text.trim();
    let key: Vec<u8> = (0..t.len() / 2)
        .map(|i| u8::from_str_radix(&t[2 * i..2 * i + 2], 16).expect("hex"))
        .collect();
    let root: [u8; 897] = key.try_into().expect("an 897-byte public key");
    let s = match get("--store") {
        Some(dir) => {
            let store = Store::open(std::path::Path::new(&dir)).expect("the store");
            let (o, missing) = Orderer::recover(&log.genesis, store).expect("recovery");
            if !missing.is_empty() {
                eprintln!(
                    "refused: certified batch {} is not in the store",
                    missing[0].seq
                );
                std::process::exit(4);
            }
            o.service
        }
        None => Service::run(&log).unwrap_or_else(|e| panic!("the lists refused a node: {e}")),
    };
    let me = validator_id(&root);
    let listed = s
        .committee()
        .is_some_and(|c| c.members.iter().any(|m| m.validator == me));
    if !listed {
        eprintln!("refused: this validator is not in the lists' committee");
        std::process::exit(3);
    }
    let rows = if args.iter().any(|a| a == "--node-time") {
        let posted = get("--posted-ms")
            .map(|v| v.parse().expect("--posted-ms MS"))
            .unwrap_or_else(|| {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .expect("a clock after 1970")
                    .as_millis() as u64
            });
        s.row_bytes_timed(posted)
    } else {
        s.row_bytes()
    };
    std::fs::write(get("--rows").expect("--rows OUT"), rows).expect("write the rows");
    let terms = |market: u32| {
        let m = log
            .genesis
            .markets
            .iter()
            .find(|m| m.market == market)
            .expect("a bound market");
        Terms {
            product: m.product,
            expiry: m.expiry,
            value_decimals: 6,
            lo_value: m.lo_value,
            value_per_tick: m.value_per_tick,
            k: m.k,
        }
    };
    for r in &s.rows {
        // The settle row's settlement per lot, by the model's terms.
        let s_per_lot = if r.op == OP_SETTLE {
            format!(",\"s\":{}", terms(r.market).per_lot(r.value))
        } else {
            String::new()
        };
        println!(
            "{{\"market\":{},\"op\":{},\"source\":{},\"n\":{},\"value\":{}{}}}",
            r.market, r.op, r.source, r.n, r.value, s_per_lot
        );
    }
    if let Some(pre) = get("--expect") {
        let settle = s
            .rows
            .iter()
            .find(|r| r.op == OP_SETTLE)
            .expect("no settle row to expect from");
        let t = terms(settle.market);
        let mut rows = vec![Row::default(); ACCOUNTS];
        for item in pre.split(',').filter(|x| !x.is_empty()) {
            let f: Vec<i64> = item
                .split(':')
                .map(|x| x.parse().expect("account:net:cash"))
                .collect();
            rows[f[0] as usize] = Row {
                net_lots: f[1],
                cash_ticks: f[2],
            };
        }
        let settled = settle_rows(&rows, t.k, t.per_lot(settle.value));
        let hex: String = settled
            .iter()
            .flat_map(|v| settled_bytes(*v))
            .map(|b| format!("{b:02x}"))
            .collect();
        std::fs::write(get("--expect-out").expect("--expect-out FILE"), hex + "\n").expect("write");
    }
}
