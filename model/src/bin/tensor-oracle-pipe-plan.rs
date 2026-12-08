//! The oracle side of a four-validator fixture run (`tensor/release/docs/oracle.md`): the test sequencer's events (scenario Oracle, the collateral terms) formed into
//! batches by the leader's service, one batch every five ticks, each applied in sequence.
//!
//! tensor-oracle-pipe-plan OUT
//!
//! Writes OUT/log (the lists' genesis and the sequencer's log, as `tensor-list-service` takes it),
//! OUT/batches/<digest hex> (each batch's bytes: the host-to-host channel's content) and
//! OUT/plan.txt: one line a batch in order, "DIGEST" then each close or settle row it produces as
//! "op:n:value:source". The corpus exporter (`tests/testnet/cb/oracle/export_pipe.py`) puts each
//! batch's notes and the imports into the committed stream from it.
use std::io::Write;

use tensor_model::feed::{self, Config, MarketTerms, Scenario};
use tensor_model::order::{hex, ticks_of_log, Applied, ListRow, Orderer, Store};
use tensor_model::settle::{OP_CLOSE, OP_SETTLE};

fn main() {
    let out = std::path::PathBuf::from(std::env::args().nth(1).expect("OUT"));
    std::fs::create_dir_all(out.join("batches")).expect("OUT/batches");
    let roots = (0..4).map(feed::stand_in_root).collect();
    let mut cfg = Config::new(7, Scenario::Oracle, roots);
    cfg.terms = MarketTerms::Collateral;
    let log = feed::test_log(&cfg).expect("the test log");
    std::fs::write(out.join("log"), log.to_bytes()).expect("OUT/log");
    let mut o = Orderer::new(&log.genesis, Store::memory()).expect("a service");
    let mut plan = std::fs::File::create(out.join("plan.txt")).expect("OUT/plan.txt");
    let mut one = |o: &mut Orderer| -> bool {
        let Some((row, bytes)) = o.form() else {
            return false;
        };
        std::fs::write(out.join("batches").join(hex(&row.digest)), &bytes).expect("a batch");
        let applied = o
            .certified(&ListRow::of(&bytes, row.seq, row.prev))
            .expect("in sequence");
        let Applied::Rows(rows) = applied else {
            panic!("the leader holds its own batch")
        };
        let mut line = hex(&row.digest);
        for r in rows
            .iter()
            .filter(|r| r.op == OP_CLOSE || r.op == OP_SETTLE)
        {
            line += &format!(" {}:{}:{}:{}", r.op, r.n, r.value, r.source);
        }
        writeln!(plan, "{line}").expect("write the plan");
        true
    };
    for (i, (clock, subs)) in ticks_of_log(&log).iter().enumerate() {
        for s in subs {
            o.submit(*clock, s.clone());
        }
        if i % 5 == 4 {
            one(&mut o);
        }
    }
    while o.pending() > 0 && one(&mut o) {}
    println!(
        "{{\"batches\":{},\"rows\":{},\"pending\":{}}}",
        o.seq,
        o.service.rows.len(),
        o.pending()
    );
}
