//! The processor's check of a card's settlement (`tensor/release/docs/oracle.md`):
//! the account rows a card read back at the close and after the settle import,
//! against the rulebook (`pipe::payouts`, `pipe::check_settlement`).
//!
//! tensor-oracle-pipe-payouts LO VALUE_PER_TICK K VALUE BEFORE AFTER
//!
//! BEFORE and AFTER: one account a line, "net_lots collateral" (decimal).
//! Prints the per-lot amount, every account whose row differs, and the verdict
//! (exit 0 when the check passes).
use tensor_model::collateral::Account;
use tensor_model::pipe;
use tensor_model::settle::Terms;

fn rows(path: &str) -> Vec<Account> {
    std::fs::read_to_string(path)
        .expect("read rows")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<i64> = l
                .split_whitespace()
                .map(|x| x.parse().expect("an integer"))
                .collect();
            Account {
                net_lots: f[0],
                collateral: f[1],
                ..Account::default()
            }
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(a.len(), 6, "LO VALUE_PER_TICK K VALUE BEFORE AFTER");
    let n = |i: usize| -> u64 { a[i].parse().expect("a number") };
    let terms = Terms {
        product: [0; 32],
        expiry: 0,
        value_decimals: 6,
        lo_value: n(0),
        value_per_tick: n(1),
        k: n(2),
    };
    let value = n(3);
    let (before, after) = (rows(&a[4]), rows(&a[5]));
    let expected = pipe::payouts(&before, &terms, value);
    println!("per_lot {}", terms.per_lot(value));
    let mut differ = 0;
    for (i, (b, (x, e))) in before.iter().zip(after.iter().zip(&expected)).enumerate() {
        if i128::from(x.collateral) != *e || x.net_lots != 0 {
            differ += 1;
            println!(
                "account {i}: before ({}, {}) after ({}, {}) rulebook ({}, 0)",
                b.net_lots, b.collateral, x.net_lots, x.collateral, e
            );
        }
    }
    let total = |r: &[Account]| r.iter().map(|x| i128::from(x.collateral)).sum::<i128>();
    println!(
        "accounts {} with a position {} differing {} cash before {} after {}",
        before.len(),
        before.iter().filter(|x| x.net_lots != 0).count(),
        differ,
        total(&before),
        total(&after)
    );
    match pipe::check_settlement(&before, &after, &terms, value) {
        Ok(()) => println!("check_settlement: ok"),
        Err(e) => {
            println!("check_settlement: FAILED: {e}");
            std::process::exit(1);
        }
    }
}
