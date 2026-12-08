//! The settlement kernel's expected bytes, from the rulebook (`src/settle.rs`).
//!
//! Reads cases (the text form of `tests/settle_reference.py` `Case.text`) on
//! stdin and writes, per case, `case NAME` then one hex line: the bytes the
//! fixture `tests/settle.cu` must write (outcomes, the account table's 64
//! leaves, the accounts tree, root ok, the phase's root, the after state).
//!
//! The rulebook decides the phases, every outcome's acceptance, reason and
//! counts, `s`, every settled row, the settled leaves, the accounts tree and
//! `final_root`. Written here, outside the rulebook (it has none of them), and
//! held to the independent Python reference on every case: the import row's
//! field rules and the chain's validation of other rows (`tc.cuh` `validate`),
//! the stream digest over a row (`tc.cuh` `apply_event`), the canonical
//! after-state bytes, format 2's market root and `closed_root` (specification
//! section 7, not modelled in `settle.rs`).
//!
//! `cargo run --example settle_cases < cases.txt > expected.txt`
use std::io::{BufRead, Write};

use sha2::{Digest, Sha256};
use tensor_model::settle::{
    accounts_leaf, final_root, settled_bytes, settled_leaves, tree, Market, Outcome, Phase,
    Resting, Row, Terms, ValueSource, ACCOUNTS, GROUP, ORDERS, TICKS,
};

const BAD_VERSION: u8 = 1;
const BAD_FORMAT: u8 = 2;
const BAD_MARKET: u8 = 3;
const UNKNOWN_OP: u8 = 4;
const BAD_ACCOUNT: u8 = 5;
const BAD_SIDE: u8 = 6;
const BAD_PRICE: u8 = 7;
const BAD_QTY: u8 = 8;
const MARKET_CLOSED: u8 = 14;

fn domain(name: &str) -> [u8; 32] {
    let mut d = [0u8; 32];
    d[..name.len()].copy_from_slice(name.as_bytes());
    d
}

fn sha(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2)
        .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

struct Tx {
    version: u8,
    op: u8,
    side: u8,
    flags: u8,
    market: u32,
    account: u32,
    price: u32,
    qty: u32,
    pad: u32,
    nonce: u64,
    target: u64,
    reserved: [u64; 3],
}

fn decode(raw: &[u8]) -> Tx {
    let u32_at = |i: usize| u32::from_le_bytes(raw[i..i + 4].try_into().unwrap());
    let u64_at = |i: usize| u64::from_le_bytes(raw[i..i + 8].try_into().unwrap());
    Tx {
        version: raw[0],
        op: raw[1],
        side: raw[2],
        flags: raw[3],
        market: u32_at(4),
        account: u32_at(8),
        price: u32_at(12),
        qty: u32_at(16),
        pad: u32_at(20),
        nonce: u64_at(24),
        target: u64_at(32),
        reserved: [u64_at(40), u64_at(48), u64_at(56)],
    }
}

/// `tc.cuh` `validate`.
fn chain_validate(market: u32, t: &Tx) -> u8 {
    if t.version != 0 {
        BAD_VERSION
    } else if t.flags != 0 || t.pad != 0 || t.reserved.iter().any(|&r| r != 0) {
        BAD_FORMAT
    } else if t.market != market {
        BAD_MARKET
    } else if t.op != 1 && t.op != 2 {
        UNKNOWN_OP
    } else if t.account as usize >= ACCOUNTS {
        BAD_ACCOUNT
    } else if t.side > 1 {
        BAD_SIDE
    } else if t.price >= TICKS {
        BAD_PRICE
    } else if t.op == 1 && t.qty == 0 {
        BAD_QTY
    } else {
        0
    }
}

/// The import row's fields (mine): everything but `target`, and for a settle
/// `side` (the source) and `reserved[0]` (the value), is zero. The phase rule
/// is the rulebook's (`Market::close`, `Market::settle`).
fn import_format(market: u32, t: &Tx) -> u8 {
    let close = t.op == 3;
    if t.version != 0 {
        BAD_VERSION
    } else if t.flags != 0
        || t.account != 0
        || t.price != 0
        || t.qty != 0
        || t.pad != 0
        || t.nonce != 0
        || t.reserved[1] != 0
        || t.reserved[2] != 0
        || (close && (t.side != 0 || t.reserved[0] != 0))
    {
        BAD_FORMAT
    } else if t.market != market {
        BAD_MARKET
    } else if !close && t.side > 1 {
        BAD_SIDE
    } else {
        0
    }
}

struct Stream {
    market: u32,
    executed: u64,
    digest: [u8; 32],
}

impl Stream {
    /// `tc.cuh` `apply_event`'s outcome row and digest.
    fn outcome(&mut self, raw: &[u8], o: Outcome) -> Vec<u8> {
        self.executed += 1;
        let mut head = Vec::with_capacity(32);
        head.extend(self.executed.to_le_bytes());
        head.push(if o.accepted { 0 } else { 1 });
        head.push(o.reason);
        head.extend([0u8; 2]);
        head.extend(0u32.to_le_bytes());
        head.extend(0u32.to_le_bytes());
        head.extend(o.rested.to_le_bytes());
        head.extend(o.notional.to_le_bytes());
        let mut data = self.digest.to_vec();
        data.extend(raw);
        data.extend(&head);
        self.digest = sha(&data);
        head.extend(self.digest);
        head
    }
}

fn rejected(reason: u8) -> Outcome {
    Outcome {
        accepted: false,
        reason,
        rested: 0,
        notional: 0,
    }
}

fn event(m: &mut Market, st: &mut Stream, raw: &[u8]) -> Vec<u8> {
    let t = decode(raw);
    let o = if t.op == 3 || t.op == 4 {
        match import_format(st.market, &t) {
            0 if t.op == 3 => m.close(t.target),
            0 => {
                let source = if t.side == 0 {
                    ValueSource::Oracle
                } else {
                    ValueSource::Council
                };
                m.settle(t.target, t.reserved[0], source)
            }
            r => rejected(r),
        }
    } else if m.trading().is_ok() {
        match chain_validate(st.market, &t) {
            0 => panic!("an order row on an open market is not modelled here"),
            r => rejected(r),
        }
    } else {
        match chain_validate(st.market, &t) {
            0 => rejected(MARKET_CLOSED),
            r => rejected(r),
        }
    };
    st.outcome(raw, o)
}

fn rows_bytes(m: &Market) -> Vec<[u8; 16]> {
    if let Phase::Final(_) = m.phase {
        m.settled().iter().map(|v| settled_bytes(*v)).collect()
    } else {
        m.rows()
            .iter()
            .map(|r| {
                let mut b = [0u8; 16];
                b[..8].copy_from_slice(&r.net_lots.to_le_bytes());
                b[8..].copy_from_slice(&r.cash_ticks.to_le_bytes());
                b
            })
            .collect()
    }
}

/// Format 2's levels leaf.
fn levels_leaf(book: &[Resting], side: u8, g: usize) -> [u8; 32] {
    let mut data = domain("amoeba/tensor/levels-leaf/v2").to_vec();
    data.extend(u32::from(side).to_le_bytes());
    data.extend((g as u32).to_le_bytes());
    for price in (g * GROUP) as u32..((g + 1) * GROUP) as u32 {
        let level: Vec<&Resting> = book
            .iter()
            .filter(|o| o.side == side && o.price == price)
            .collect();
        data.extend((level.len() as u32).to_le_bytes());
        for o in level {
            data.extend(o.position.to_le_bytes());
            data.extend(o.account.to_le_bytes());
            data.extend(o.remaining.to_le_bytes());
        }
    }
    sha(&data)
}

/// Format 2's market root of an open or closed market.
fn market_root(m: &Market, st: &Stream) -> [u8; 32] {
    let accounts: Vec<[u8; 32]> = (0..ACCOUNTS / GROUP)
        .map(|g| accounts_leaf(g, m.rows()))
        .collect();
    let mut data = domain("amoeba/tensor/market-state/v2").to_vec();
    data.extend(st.market.to_le_bytes());
    data.extend(st.executed.to_le_bytes());
    data.extend(st.digest);
    for n in [
        TICKS,
        ORDERS as u32,
        ACCOUNTS as u32,
        GROUP as u32,
        m.book().len() as u32,
    ] {
        data.extend(n.to_le_bytes());
    }
    data.extend(tree(&accounts));
    for side in 0..2u8 {
        let leaves: Vec<[u8; 32]> = (0..TICKS as usize / GROUP)
            .map(|g| levels_leaf(m.book(), side, g))
            .collect();
        data.extend(tree(&leaves));
    }
    sha(&data)
}

fn valid_book(m: &Market, executed: u64) -> bool {
    let mut last: Option<(u8, u32, u64)> = None;
    for o in m.book() {
        if o.position > executed || o.remaining == 0 {
            return false;
        }
        if let Some((side, price, position)) = last {
            if side == o.side && price == o.price && o.position <= position {
                return false;
            }
        }
        if o.position == 0 {
            return false;
        }
        last = Some((o.side, o.price, o.position));
    }
    true
}

fn output(m: &Market, st: &Stream) -> Vec<u8> {
    let rows = rows_bytes(m);
    let valid = valid_book(m, st.executed);
    let mut out = Vec::new();
    let (leaves, root) = match &m.phase {
        Phase::Final(s) => {
            let leaves = settled_leaves(m.settled());
            (
                leaves,
                final_root(st.market, st.executed, &st.digest, s, m.settled()),
            )
        }
        phase => {
            let leaves: Vec<[u8; 32]> = (0..ACCOUNTS / GROUP)
                .map(|g| accounts_leaf(g, m.rows()))
                .collect();
            let root = if !valid {
                [0u8; 32]
            } else if let Phase::Closed(n) = phase {
                let mut data = domain("amoeba/tensor/market-closed/v1").to_vec();
                data.extend(market_root(m, st));
                data.extend(n.to_le_bytes());
                sha(&data)
            } else {
                market_root(m, st)
            };
            (leaves, root)
        }
    };
    for l in &leaves {
        out.extend(l);
    }
    out.extend(tree(&leaves));
    out.push(u8::from(valid || matches!(m.phase, Phase::Final(_))));
    out.extend(root);
    // The after state.
    out.extend(st.market.to_le_bytes());
    out.extend(st.executed.to_le_bytes());
    out.extend(st.digest);
    let (phase, n, source, value, k, s) = match &m.phase {
        Phase::Open => (0u8, 0u64, 0u8, 0u64, 0u64, 0u64),
        Phase::Closed(n) => (1, *n, 0, 0, 0, 0),
        Phase::Final(f) => (2, f.position, f.source as u8, f.value, f.k, f.s),
    };
    out.push(phase);
    out.extend(n.to_le_bytes());
    out.push(source);
    for v in [value, k, s] {
        out.extend(v.to_le_bytes());
    }
    let live = m.book().len() as u32;
    out.extend(live.to_le_bytes());
    out.extend(live.to_le_bytes());
    for o in m.book() {
        out.push(o.side);
        out.extend((o.price as u16).to_le_bytes());
        out.extend(o.position.to_le_bytes());
        out.extend(o.account.to_le_bytes());
        out.extend(o.remaining.to_le_bytes());
    }
    for r in &rows {
        out.extend(r);
    }
    out.push(u8::from(valid));
    out
}

struct Case {
    name: String,
    market: u32,
    executed: u64,
    digest: [u8; 32],
    terms: (u64, u64, u64),
    rows: Vec<Row>,
    book: Vec<Resting>,
    txs: Vec<Vec<u8>>,
    pass: Option<(u64, u8, u64)>,
}

fn run(c: &Case) -> Vec<u8> {
    let (lo_value, value_per_tick, k) = c.terms;
    let terms = Terms {
        product: [0; 32],
        expiry: 0,
        value_decimals: 6,
        lo_value,
        value_per_tick,
        k,
    };
    let mut m = Market::with_state(terms, c.rows.clone(), c.book.clone()).expect("a valid case");
    let mut st = Stream {
        market: c.market,
        executed: c.executed,
        digest: c.digest,
    };
    let mut out = Vec::new();
    if let Some((n, source, value)) = c.pass {
        let source = if source == 0 {
            ValueSource::Oracle
        } else {
            ValueSource::Council
        };
        let o = m.settle(n, value, source);
        assert!(o.accepted);
    } else {
        for raw in &c.txs {
            out.extend(event(&mut m, &mut st, raw));
        }
    }
    out.extend(output(&m, &st));
    out
}

fn main() {
    let stdin = std::io::stdin();
    let mut stdout = std::io::BufWriter::new(std::io::stdout());
    let mut case: Option<Case> = None;
    for line in stdin.lock().lines() {
        let line = line.unwrap();
        let w: Vec<&str> = line.split_whitespace().collect();
        match w.first().copied() {
            Some("case") => {
                case = Some(Case {
                    name: w[1..].join(" "),
                    market: 0,
                    executed: 0,
                    digest: [0; 32],
                    terms: (0, 1, 1),
                    rows: vec![Row::default(); ACCOUNTS],
                    book: Vec::new(),
                    txs: Vec::new(),
                    pass: None,
                })
            }
            Some("market") => {
                let c = case.as_mut().unwrap();
                c.market = w[1].parse().unwrap();
                c.executed = w[3].parse().unwrap();
                c.digest = unhex(w[5]).try_into().unwrap();
            }
            Some("terms") => {
                case.as_mut().unwrap().terms = (
                    w[1].parse().unwrap(),
                    w[2].parse().unwrap(),
                    w[3].parse().unwrap(),
                )
            }
            Some("row") => {
                let a: usize = w[1].parse().unwrap();
                case.as_mut().unwrap().rows[a] = Row {
                    net_lots: w[2].parse().unwrap(),
                    cash_ticks: w[3].parse().unwrap(),
                };
            }
            Some("order") => case.as_mut().unwrap().book.push(Resting {
                side: w[1].parse().unwrap(),
                price: w[2].parse().unwrap(),
                position: w[3].parse().unwrap(),
                account: w[4].parse().unwrap(),
                remaining: w[5].parse().unwrap(),
            }),
            Some("tx") => case.as_mut().unwrap().txs.push(unhex(w[1])),
            Some("pass") => {
                case.as_mut().unwrap().pass = Some((
                    w[1].parse().unwrap(),
                    w[2].parse().unwrap(),
                    w[3].parse().unwrap(),
                ))
            }
            Some("end") => {
                let c = case.take().unwrap();
                writeln!(stdout, "case {}", c.name).unwrap();
                writeln!(stdout, "{}", hex(&run(&c))).unwrap();
            }
            _ => panic!("unknown line: {line}"),
        }
    }
}
