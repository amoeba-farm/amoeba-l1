//! The unified engine's rulebook (`src/unified.rs`) on the hand vectors of
//! `vectors/unified-u1.txt`, the file `traffic/oracle.py` (`check_unified`)
//! runs through `UnifiedBook` too: every outcome, fill record and checked
//! word, and the invariants at the end of each case.
use std::collections::BTreeMap;

use tensor_model::unified::{
    Config, Engine, Entry, Fill, Kind, Phase, Section, Tx, CREDIT_NONE, DIRECTORY, SECTIONS,
};

/// A vector file's number: decimal, 0x hex, `none`, `live`/`retired`,
/// 2^N, 2^N+K or 2^N-K, with `_` separators.
fn number(text: &str) -> i128 {
    let text = text.replace('_', "");
    match text.as_str() {
        "none" => return i128::from(CREDIT_NONE),
        "live" => return 1,
        "retired" => return 2,
        _ => {}
    }
    if let Some(rest) = text.strip_prefix("2^") {
        let (exp, tail) = match rest.find(['+', '-']) {
            Some(at) => (&rest[..at], &rest[at..]),
            None => (rest, ""),
        };
        let base = 1i128 << exp.parse::<u32>().expect("an exponent");
        return match tail.split_at(tail.len().min(1)) {
            ("+", k) => base + k.parse::<i128>().expect("a number"),
            ("-", k) => base - k.parse::<i128>().expect("a number"),
            _ => base,
        };
    }
    match text.strip_prefix("0x") {
        Some(hex) => i128::from_str_radix(hex, 16).expect("hex"),
        None => text
            .parse()
            .unwrap_or_else(|_| panic!("not a number: {text}")),
    }
}

fn pairs<'a>(words: &[&'a str]) -> Vec<(&'a str, &'a str)> {
    words
        .iter()
        .map(|w| {
            w.split_once('=')
                .unwrap_or_else(|| panic!("not KEY=VALUE: {w}"))
        })
        .collect()
}

fn request_op(name: &str) -> u8 {
    use tensor_model::unified::request::*;
    match name {
        "limit" => LIMIT,
        "cancel" => CANCEL,
        "deposit" => DEPOSIT,
        "withdraw" => WITHDRAW,
        "bridge_in" => BRIDGE_IN,
        "oracle_in" => ORACLE_IN,
        "move" => MOVE,
        _ => panic!("no request {name}"),
    }
}

fn import_op(name: &str) -> u8 {
    use tensor_model::unified::import::*;
    match name {
        "close" => CLOSE,
        "settle" => SETTLE,
        "oracle_price" => ORACLE_PRICE,
        "credit" => CREDIT,
        "oracle_out" => ORACLE_OUT,
        "house_revenue" => HOUSE_REVENUE,
        "list" => LIST,
        "retire" => RETIRE,
        "roll" => ROLL,
        "house_line" => HOUSE_LINE,
        "house_target" => HOUSE_TARGET,
        _ => panic!("no import {name}"),
    }
}

fn set_field(tx: &mut Tx, key: &str, value: i128) {
    let small = |v: i128| u32::try_from(v).expect("a u32 field");
    let byte = |v: i128| u8::try_from(v).expect("a u8 field");
    let wide = |v: i128| u64::try_from(v).expect("a u64 field");
    match key {
        "v" => tx.version = byte(value),
        "op" => tx.op = byte(value),
        "side" => tx.side = byte(value),
        "f" => tx.flags = byte(value),
        "m" => tx.market = small(value),
        "a" => tx.account = small(value),
        "p" => tx.price = small(value),
        "q" => tx.qty = small(value),
        "pad" => tx.pad = small(value),
        "nonce" => tx.nonce = wide(value),
        "t" => tx.target = wide(value),
        "r0" => tx.reserved[0] = wide(value),
        "r1" => tx.reserved[1] = wide(value),
        "r2" => tx.reserved[2] = wide(value),
        _ => panic!("no field {key}"),
    }
}

fn section_word(s: &Section, key: &str) -> Vec<i128> {
    let names = match s.kind {
        Kind::Futures => ["lo_value", "vpt", "k"],
        Kind::Spot => ["lo", "step", "lot"],
    };
    if let Some(at) = names.iter().position(|n| *n == key) {
        return vec![i128::from(s.terms[at])];
    }
    if let Some(a) = key.strip_prefix("net.") {
        return vec![i128::from(s.position(a.parse().expect("an account")))];
    }
    if let Some(a) = key.strip_prefix("agg.") {
        return s.sums(a.parse().expect("an account")).to_vec();
    }
    let phase = |p: Phase| p as i128;
    vec![match key {
        "kind" => s.kind as i128,
        "executed" => i128::from(s.executed),
        "live" => s.live() as i128,
        "phase" => phase(s.phase),
        "product" => i128::from(s.product),
        "expiry" => i128::from(s.expiry),
        "roll_lots" => s.roll_lots as i128,
        "roll_ticks" => s.roll_ticks as i128,
        "rolls" => i128::from(s.rolls),
        "n" => i128::from(s.record.n),
        "value" => i128::from(s.record.value),
        "rk" => i128::from(s.record.k),
        "s" => i128::from(s.record.s),
        "source" => i128::from(s.record.source),
        "owner" => i128::from(s.credit_owner),
        "credit_limit" => i128::from(s.credit_limit),
        "short_d" => i128::from(s.short_d),
        "short_r" => i128::from(s.short_r),
        "oracle_in" => i128::from(s.oracle_in),
        "oracle_out" => i128::from(s.oracle_out),
        "target" => i128::from(s.target),
        "ref" => i128::from(s.reference),
        "ref_n" => i128::from(s.ref_n),
        "ref_t" => i128::from(s.ref_t),
        "frozen" => i128::from(s.frozen),
        _ => panic!("no section key {key}"),
    }]
}

struct Case {
    name: String,
    options: BTreeMap<String, i128>,
    lines: Vec<(usize, Vec<String>)>,
}

fn cases() -> Vec<Case> {
    cases_of("unified-u1.txt")
}

fn cases_of(file: &str) -> Vec<Case> {
    let path = format!("{}/vectors/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).expect("a vector file");
    let mut out: Vec<Case> = Vec::new();
    for (number_, raw) in text.lines().enumerate() {
        let words: Vec<String> = raw
            .split('#')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .map(String::from)
            .collect();
        if words.is_empty() {
            continue;
        }
        if words[0] == "case" {
            let refs: Vec<&str> = words[2..].iter().map(String::as_str).collect();
            let options = pairs(&refs)
                .into_iter()
                .map(|(k, v)| (k.to_string(), number(v)))
                .collect();
            out.push(Case {
                name: words[1].clone(),
                options,
                lines: Vec::new(),
            });
        } else {
            out.last_mut()
                .expect("a case first")
                .lines
                .push((number_ + 1, words));
        }
    }
    out
}

/// One case; returns (events, checks).
fn run(case: &Case) -> (usize, usize) {
    let option = |k: &str, d: i128| case.options.get(k).copied().unwrap_or(d);
    let mut e = Engine::new(Config {
        accounts: option("accounts", 8) as u32,
        orders: option("orders", 24) as usize,
        sections: option("sections", SECTIONS as i128) as usize,
        directory: option("directory", DIRECTORY as i128) as usize,
        faucet: option("faucet", 1) != 0,
        spot_house: option("house", 0) != 0,
    });
    let (mut events, mut checks) = (0, 0);
    for (line, w) in &case.lines {
        let w: Vec<&str> = w.iter().map(String::as_str).collect();
        let at = format!("unified-u1 {} (line {line})", case.name);
        match w[0] {
            "genesis" => {
                let amba = w.get(3).map_or(0, |v| number(v));
                e.genesis(number(w[1]) as u32, number(w[2]) as i64, amba as i64);
            }
            "req" | "imp" | "place" => {
                let bar = w.iter().position(|x| *x == "=>").expect("=>");
                let mut tx = Tx::default();
                let (entry, fields) = match w[0] {
                    "place" => {
                        tx.op = 1;
                        (Entry::Place, &w[1..bar])
                    }
                    kind if w[1].contains('=') => (
                        if kind == "req" {
                            Entry::Request
                        } else {
                            Entry::Import
                        },
                        &w[1..bar],
                    ),
                    "req" => {
                        tx.op = request_op(w[1]);
                        (Entry::Request, &w[2..bar])
                    }
                    _ => {
                        tx.op = import_op(w[1]);
                        (Entry::Import, &w[2..bar])
                    }
                };
                for (k, v) in pairs(fields) {
                    set_field(&mut tx, k, number(v));
                }
                let o = e.apply(entry, &tx);
                let got = [
                    i128::from(o.position),
                    i128::from(o.status),
                    i128::from(o.reason),
                    i128::from(o.fills),
                    i128::from(o.filled),
                    i128::from(o.rested),
                    i128::from(o.notional),
                ];
                let want: Vec<i128> = w[bar + 1..].iter().map(|v| number(v)).collect();
                assert_eq!(got.to_vec(), want, "{at}: {}", w[..bar].join(" "));
                events += 1;
            }
            kind => {
                checks += 1;
                check(&e, kind, &w, &at);
            }
        }
    }
    if let Err(why) = e.check() {
        panic!("unified-u1 {}: invariants: {why}", case.name);
    }
    (events, checks)
}

fn check(e: &Engine, kind: &str, w: &[&str], at: &str) {
    match kind {
        "fills" => {
            let want: Vec<Fill> = w[1..]
                .iter()
                .map(|item| {
                    let v: Vec<i128> = item.split(':').map(number).collect();
                    Fill {
                        maker_position: v[0] as u64,
                        maker_account: v[1] as u32,
                        price: v[2] as u32,
                        qty: v[3] as u32,
                    }
                })
                .collect();
            assert_eq!(e.fills, want, "{at}: fills");
        }
        "row" => {
            let a = number(w[1]) as u32;
            let r = e.rows[a as usize];
            let (hu, ha) = e.holds(a);
            let (fu, fa) = e.free(a);
            for (k, v) in pairs(&w[2..]) {
                let have = match k {
                    "usdc" => i128::from(r.usdc),
                    "amba" => i128::from(r.amba),
                    "usdc_received" => i128::from(r.usdc_received),
                    "usdc_sent" => i128::from(r.usdc_sent),
                    "amba_received" => i128::from(r.amba_received),
                    "amba_sent" => i128::from(r.amba_sent),
                    "req_usdc" => hu,
                    "req_amba" => ha,
                    "free_usdc" => fu,
                    "free_amba" => fa,
                    _ => panic!("{at}: no row key {k}"),
                };
                assert_eq!(have, number(v), "{at}: row {a} {k}");
            }
        }
        "section" => {
            let s = e
                .section(number(w[1]) as u32)
                .unwrap_or_else(|| panic!("{at}: section {} is not live", w[1]));
            for (k, v) in pairs(&w[2..]) {
                let want: Vec<i128> = v.split(',').map(number).collect();
                assert_eq!(section_word(s, k), want, "{at}: section {} {k}", w[1]);
            }
        }
        "book" => {
            let s = e
                .section(number(w[1]) as u32)
                .unwrap_or_else(|| panic!("{at}: section {} is not live", w[1]));
            let have: Vec<[i128; 5]> = s
                .orders()
                .into_iter()
                .map(|(side, price, o)| {
                    [
                        i128::from(side),
                        i128::from(price),
                        i128::from(o.position),
                        i128::from(o.account),
                        i128::from(o.remaining),
                    ]
                })
                .collect();
            let want: Vec<[i128; 5]> = w[2..]
                .iter()
                .map(|item| {
                    let v: Vec<i128> = item.split(':').map(number).collect();
                    [v[0], v[1], v[2], v[3], v[4]]
                })
                .collect();
            assert_eq!(have, want, "{at}: book {}", w[1]);
        }
        "dir" => {
            let market = number(w[1]) as u32;
            let d = e
                .directory
                .iter()
                .find(|d| d.market == market)
                .unwrap_or_else(|| panic!("{at}: {market} is not in the directory"));
            for (k, v) in pairs(&w[2..]) {
                let have = match k {
                    "kind" => d.kind as i128,
                    "state" => {
                        if d.live {
                            1
                        } else {
                            2
                        }
                    }
                    "slot" => i128::from(d.slot),
                    _ => panic!("{at}: no dir key {k}"),
                };
                assert_eq!(have, number(v), "{at}: dir {market} {k}");
            }
        }
        "engine" => {
            for (k, v) in pairs(&w[1..]) {
                let have = match k {
                    "executed" => i128::from(e.executed),
                    "total_usdc" => e.total_usdc,
                    "total_amba" => e.total_amba,
                    "sections" => e.live_sections().len() as i128,
                    "directory" => e.directory.len() as i128,
                    _ => panic!("{at}: no engine key {k}"),
                };
                assert_eq!(have, number(v), "{at}: engine {k}");
            }
        }
        _ => panic!("{at}: unknown line {kind}"),
    }
}

#[test]
fn hand_vectors() {
    let all = cases();
    let (mut events, mut checks) = (0, 0);
    for case in &all {
        let (e, c) = run(case);
        events += e;
        checks += c;
    }
    // Every case of the file ran (the Python side reports the same counts).
    assert_eq!(all.len(), 20);
    assert_eq!((events, checks), (391, 204));
}

/// Contract 21: the spot house's line and target (`vectors/unified-house.txt`,
/// which `traffic/oracle.py` runs through `UnifiedBook(spot_house=True)`).
#[test]
fn house_vectors() {
    let all = cases_of("unified-house.txt");
    let (mut events, mut checks) = (0, 0);
    for case in &all {
        let (e, c) = run(case);
        events += e;
        checks += c;
    }
    assert_eq!(all.len(), 3);
    assert_eq!((events, checks), (60, 32));
}

/// The target rule on its edges: a first sample from the centre, one
/// window's worth at most, nothing banked, the freeze both ways.
#[test]
fn house_follow_rule() {
    use tensor_model::unified::{house_follow, house_ref_cost};
    assert_eq!(house_ref_cost(200_000_000, 10u64.pow(13)), 2_000_000);
    assert_eq!(house_ref_cost(99, 10u64.pow(13)), 0);
    // 1% a minute: a minute moves 20,000 of 2,000,000; an hour of quiet too
    assert_eq!(
        house_follow(2_000_000, 0, 2_200_000, 1000, 100, 60, 2000),
        (2_020_000, false)
    );
    assert_eq!(
        house_follow(2_000_000, 1000, 2_200_000, 4600, 100, 60, 2000),
        (2_020_000, false)
    );
    // half a minute, half the step; the same second, none
    assert_eq!(
        house_follow(2_000_000, 1000, 1_900_000, 1030, 100, 60, 2000),
        (1_990_000, false)
    );
    assert_eq!(
        house_follow(2_000_000, 1000, 1_900_000, 1000, 100, 60, 2000),
        (2_000_000, false)
    );
    // a sample within one step is reached exactly
    assert_eq!(
        house_follow(2_000_000, 0, 2_010_000, 60, 100, 60, 2000),
        (2_010_000, false)
    );
    // the breaker: 30% below, 20% band
    assert_eq!(
        house_follow(2_000_000, 0, 1_400_000, 60, 100, 60, 2000),
        (1_980_000, true)
    );
    // 30% above: gap 580,000 > 20% of 2,020,000
    assert_eq!(
        house_follow(2_000_000, 0, 2_600_000, 60, 100, 60, 2000),
        (2_020_000, true)
    );
}

/// The roll rule on the vectors' grids: a shift, a halving, nothing without
/// input, and the design's grid kept for a fill inside 256..767.
#[test]
fn rolled_grids() {
    use tensor_model::unified::rolled_grid;
    assert_eq!(rolled_grid([5000, 10, 1], 1, 900), [8880, 10, 1]);
    assert_eq!(rolled_grid([0, 4, 1], 1, 300), [176, 2, 1]);
    assert_eq!(rolled_grid([5000, 10, 1], 0, 0), [5000, 10, 1]);
    assert_eq!(
        rolled_grid([976_000, 2_000, 10u64.pow(13)], 3, 3 * 512),
        [976_000, 2_000, 10u64.pow(13)]
    );
}
