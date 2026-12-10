//! tensor-view serve --mirror DIR --listen ADDR --market ID=SYMBOL ...
//! tensor-view check DIR --market ID=SYMBOL ...
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Duration;
use tensor_view::api::{self, Names};
use tensor_view::journal::hex;
use tensor_view::market::BID;
use tensor_view::mirror::Mirror;
use tensor_view::server::{self, Shared};
use tensor_view::worm::Opening;

const USAGE: &str =
    "tensor-view serve --mirror DIR [--listen 127.0.0.1:4710] [--market ID=SYMBOL]... [--worm-vm-open ID=SPEC]...\n\
tensor-view check DIR [--market ID=SYMBOL]... [--worm-vm-open ID=SPEC]...\n\
--worm-vm-open: market ID is a Worm VM v2 market opened with SPEC, TC_TERM_WORM_VM_OPEN's\n\
  funds;allocations;units;margin_bps[;params[;mark]] then [;rows] (account=collateral atoms,...).\n\
A read-only reader of the L1's certified history, after the fact; not a validator.";

fn main() {
    if let Err(e) = run() {
        eprintln!("tensor-view: {e}\n{USAGE}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().cloned().ok_or("no command")?;
    let mut mirror = None;
    let mut listen = "127.0.0.1:4710".to_string();
    let mut symbols = BTreeMap::new();
    let mut openings = BTreeMap::new();
    let mut i = 1;
    while i < args.len() {
        let value = || {
            args.get(i + 1)
                .cloned()
                .ok_or(format!("{} needs a value", args[i]))
        };
        match args[i].as_str() {
            "--mirror" => {
                mirror = Some(PathBuf::from(value()?));
                i += 2;
            }
            "--listen" => {
                listen = value()?;
                i += 2;
            }
            "--market" => {
                let v = value()?;
                let (id, sym) = v.split_once('=').ok_or("--market ID=SYMBOL")?;
                symbols.insert(
                    id.parse::<u32>().map_err(|e| e.to_string())?,
                    sym.to_uppercase(),
                );
                i += 2;
            }
            "--worm-vm-open" => {
                let v = value()?;
                let (id, spec) = v.split_once('=').ok_or("--worm-vm-open ID=SPEC")?;
                openings.insert(
                    id.parse::<u32>().map_err(|e| e.to_string())?,
                    Opening::parse(spec)?,
                );
                i += 2;
            }
            other if mirror.is_none() && !other.starts_with('-') => {
                mirror = Some(PathBuf::from(other));
                i += 1;
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    let root = mirror.ok_or("no mirror directory")?;
    let names = Names { symbols };
    match command.as_str() {
        "serve" => serve(root, &listen, names, openings),
        "check" => check(root, names, openings),
        _ => Err(format!("unknown command {command}")),
    }
}

fn serve(
    root: PathBuf,
    listen: &str,
    names: Names,
    openings: BTreeMap<u32, Opening>,
) -> Result<(), String> {
    let mut m = Mirror::open(&root).with_openings(openings);
    m.poll();
    let shared = Arc::new(Shared {
        mirror: RwLock::new(m),
        names,
        version: Mutex::new(1),
        changed: Condvar::new(),
    });
    let poller = shared.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(250));
        // Poll on a copy-free path: hold the write lock only while reading.
        let changed = poller.mirror.write().unwrap().poll();
        if changed {
            *poller.version.lock().unwrap() += 1;
            poller.changed.notify_all();
        }
    });
    server::serve(shared, listen)
}

fn check(root: PathBuf, names: Names, openings: BTreeMap<u32, Opening>) -> Result<(), String> {
    let mut m = Mirror::open(&root).with_openings(openings);
    m.poll();
    if m.geneses.is_empty() {
        return Err(format!("nothing to read in {}", root.display()));
    }
    for (gi, g) in m.geneses.iter().enumerate() {
        println!("== genesis {} ({})", g.chain.id_hex(), g.path.display());
        println!("   profile {:?}, archive files {}, bytes {}, log groups {}, entries {}, pending bytes {}, log error {:?}",
            g.profile(), g.archive_files, g.archive_bytes, g.chain.log.groups, g.chain.log.entries, g.chain.log.pending(), g.chain.log.error);
        if !g.errors.is_empty() {
            println!("   mirror errors: {:?}", g.errors);
        }
        let log = [g.path.join("journal.log"), g.path.join("data/journal.log")]
            .into_iter()
            .find(|p| p.is_file());
        if let Some(bytes) = log.and_then(|p| std::fs::read(p).ok()) {
            let mut joined = Vec::new();
            let mut names_: Vec<_> = std::fs::read_dir(g.path.join("archives"))
                .map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).collect())
                .unwrap_or_default();
            names_.sort();
            for p in names_ {
                joined.extend(std::fs::read(p).unwrap_or_default());
            }
            let prefix = bytes.len() >= joined.len() && bytes[..joined.len()] == joined[..];
            println!("   journal.log {} bytes; joined archives {} bytes; archives are a byte-identical prefix of journal.log: {prefix}", bytes.len(), joined.len());
        }
        println!(
            "   stdout lines {} (bad {}), starts {}, stops {}, last {:?}",
            g.reports.lines,
            g.reports.bad_lines,
            g.reports.starts,
            g.reports.stops,
            g.reports.last_kind
        );
        for (&id, mk) in &g.chain.markets {
            println!(
                "-- market {id} ({})",
                names.symbol(id).unwrap_or("unmapped")
            );
            for (v, t) in &mk.validators {
                let j = t.journal.as_ref().unwrap();
                println!("   validator {v}: records {}, last seq {}, journal error {:?}, decisions {}, fallbacks {}, catch-up commits {}, committed position {:?}, kinds {:?}",
                    j.records, j.sequence, j.error, t.decisions, t.fallbacks, t.catch_up_commits,
                    t.committed.and_then(|c| mk.nodes.get(&c)).map(|n| n.node.position),
                    t.kinds.iter().map(|(k, n)| format!("{}={n}", tensor_view::chain::journal_kind_name(*k))).collect::<Vec<_>>());
            }
            println!("   nodes stored {}, node ids checked {} (mismatches {}), committed chain {} nodes to position {} (node {}), conflicts {}, rebuilds {}",
                mk.nodes.len(), mk.nodes_checked, mk.node_id_mismatches, mk.chain.len(), mk.head_position(),
                mk.chain.last().map(|c| hex(c)).unwrap_or_default(), mk.conflicts, mk.rebuilds);
            println!(
                "   replay error {:?}; issues {} {:?}",
                mk.replay_error, mk.issue_count, mk.issues
            );
            if let Some(w) = mk.state.worm.as_deref() {
                println!(
                    "   worm vm: active {}, worms {}, manifest head {}, subroot {}, staged parts {}, rows not applied {}",
                    w.bank.active_count(),
                    w.bank.worms.len(),
                    hex(&tensor_worm_vm::coreb::manifest::head(&w.bank)),
                    tensor_view::worm::subroot(&w.bank)
                        .map(|r| hex(&r))
                        .unwrap_or_default(),
                    w.bank.staging.len(),
                    mk.worm_refused
                );
            }
            let kinds = |k: u32| mk.events.iter().filter(|e| e.kind == k).count();
            let rejected = mk.events.iter().filter(|e| e.rejected).count();
            println!("   committed events {} (grants {}, revokes {}, trades {}, market rejections {}), fills {}; tentative nodes {}, events {}, fills {}",
                mk.events.len(), kinds(1), kinds(2), kinds(3), rejected, mk.fills.len(), mk.tentative_nodes, mk.tentative_events.len(), mk.tentative_fills.len());
            let a = &mk.state.market.accounts;
            println!(
                "   accounts: 0 = [net {}, cash {}], 1 = [net {}, cash {}]; live orders {}",
                a[0].net_lots,
                a[0].cash_ticks,
                a[1].net_lots,
                a[1].cash_ticks,
                mk.state.market.live
            );
            let book = mk.state.market.resting();
            println!(
                "   book: {} resting {:?}",
                book.len(),
                book.iter()
                    .take(6)
                    .map(|r| format!(
                        "{} {}@{} acct{} pos{}",
                        if r.side == BID { "bid" } else { "ask" },
                        r.remaining,
                        r.price,
                        r.account,
                        r.position
                    ))
                    .collect::<Vec<_>>()
            );
            for f in mk.fills.iter().take(3).chain(mk.fills.iter().rev().take(2)) {
                println!(
                    "   fill: taker acct{} {} {}@{} at position {} vs maker acct{} order@{}",
                    f.taker_account,
                    if f.taker_side == BID { "buys" } else { "sells" },
                    f.qty,
                    f.price,
                    f.taker_position,
                    f.maker_account,
                    f.maker_position
                );
            }
            let c = g.reports.counts.get(&id).cloned().unwrap_or_default();
            println!("   cross-check: checked {}, matched {}, mismatched {}, pending {}, skipped (no observer node) {}", c.checked, c.matched, c.mismatched, c.pending, c.skipped);
            if names.symbol(id).is_some() {
                let key = api::market_key(&m, gi, id);
                let t = api::trades(&m, gi, id, 1, None);
                println!(
                    "   {key}: newest trade {}",
                    t["trades"]
                        .get(0)
                        .map(|x| x.to_string())
                        .unwrap_or_default()
                );
            }
        }
        println!("   first mismatch: {:?}", g.reports.first_mismatch);
    }
    Ok(())
}
