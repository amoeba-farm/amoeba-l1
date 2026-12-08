//! The runtime demo's expected rows for the v2 runs (collateral::runtime_vectors_v2):
//! near0 (account 0 funded for three asks, every later ask refused) and cash
//! (the funded demo plus a deposit to account 0 and a withdraw from account 1).
//! The reference values tests/runtime_kernel_gpu.py --collateral-case near0 / cash
//! compare against. New file; v1 and its vectors are unchanged.
use tensor_model::collateral::{
    interleave, runtime_cases_v2, runtime_demo_ordered, runtime_demo_streams, runtime_demo_v2,
    runtime_vectors_v2, Event, Rng, CASH_DEPOSIT, CASH_WITHDRAW, NEAR0_G0, RUNTIME_ASK_BOUND,
};

const PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/vectors/collateral-runtime-v2.txt"
);

#[test]
fn runtime_vectors_v2_match_the_file() {
    let file = std::fs::read_to_string(PATH).expect("vectors/collateral-runtime-v2.txt");
    assert!(
        file == runtime_vectors_v2(),
        "vectors/collateral-runtime-v2.txt differs from collateral::runtime_vectors_v2()"
    );
}

/// Writes the file once (run with --ignored); never used to change it.
#[test]
#[ignore]
fn write_runtime_vectors_v2() {
    assert!(
        std::fs::metadata(PATH).is_err(),
        "the vector file exists: never regenerated"
    );
    std::fs::write(PATH, runtime_vectors_v2()).unwrap();
}

#[test]
fn near0_admits_three_asks_then_refuses() {
    assert_eq!(RUNTIME_ASK_BOUND, 2_026_000);
    assert_eq!(NEAR0_G0, 7_078_000);
    let g1 = 1_000_000_000_000u64;
    let d = runtime_demo_v2(100, NEAR0_G0, g1, 712_345, 0, 0);
    assert_eq!(d.refused, [97, 0]);
    assert_eq!(d.live_before_close, 97);
    assert_eq!(d.before_close[0].net_lots, -3);
    assert_eq!(
        d.before_close[0].collateral,
        NEAR0_G0 as i64 + 3 * 10 * 2_000
    );
    assert_eq!(d.before_close[1].net_lots, 3);
    let d2 = runtime_demo_v2(2, NEAR0_G0, g1, 712_345, 0, 0);
    assert_eq!(d2.refused, [0, 0]);
    assert_eq!(d2.live_before_close, 0);
    for d in [&d, &d2] {
        let total: i64 = d.settled.iter().map(|a| a.collateral).sum();
        assert_eq!(total as u64, NEAR0_G0 + g1);
        assert!(d
            .settled
            .iter()
            .all(|a| a.collateral >= 0 && a.net_lots == 0));
    }
}

#[test]
fn cash_case_moves_sent_and_received() {
    let g = 1_000_000_000_000i64;
    for rounds in [2u32, 100] {
        let d = runtime_demo_v2(
            rounds,
            g as u64,
            g as u64,
            712_345,
            CASH_DEPOSIT,
            CASH_WITHDRAW,
        );
        let r = i64::from(rounds);
        assert_eq!(d.refused, [0, 0]);
        assert_eq!(
            (d.deposited, d.withdrawn, d.cash_refused),
            (CASH_DEPOSIT, CASH_WITHDRAW, 0)
        );
        let (a, b) = (d.before_close[0], d.before_close[1]);
        assert_eq!(
            (a.net_lots, a.collateral, a.sent, a.received),
            (-r, g + 5_000_000 + 20_000 * r, 0, CASH_DEPOSIT)
        );
        assert_eq!(
            (b.net_lots, b.collateral, b.sent, b.received),
            (r, g - 3_000_000 - 20_000 * r, CASH_WITHDRAW, 0)
        );
        // Settlement keeps sent and received; the total is genesis + deposit - withdraw.
        assert_eq!(
            (d.settled[0].received, d.settled[1].sent),
            (CASH_DEPOSIT, CASH_WITHDRAW)
        );
        let total: i64 = d.settled.iter().map(|a| a.collateral).sum();
        assert_eq!(total, 2 * g + 2_000_000);
    }
}

/// The chain commits the demo's requests in whatever order the network gives:
/// each account's trades keep their own order (session nonces), the streams
/// interleave freely, and the cash requests may land anywhere. Every case's
/// rows (after trading, after settlement, all accounts), refusals, live orders
/// and cash outcomes are the same for ask-first (the canonical order),
/// bid-first, all asks before any bid, all bids before any ask, and 200 random
/// interleavings a case and round count.
#[test]
fn v2_rows_do_not_depend_on_the_order() {
    let mut r = Rng(0x5eed_2026_1118);
    for (name, g0, g1, _faucet, deposit, withdraw) in runtime_cases_v2() {
        for rounds in [2u32, 3, 4, 5, 100] {
            let want = runtime_demo_v2(rounds, g0, g1, 712_345, deposit, withdraw);
            let streams = runtime_demo_streams(rounds, deposit, withdraw);
            let cash: Vec<Event> = streams[2..].iter().flatten().copied().collect();
            let (asks, bids) = (&streams[0], &streams[1]);
            let mut orders: Vec<(String, Vec<Event>)> = Vec::new();
            // Bid first, round by round; cash first, last and in the middle.
            let mut bid_first = Vec::new();
            for i in 0..rounds as usize {
                bid_first.push(bids[i]);
                bid_first.push(asks[i]);
            }
            for at in [0, bid_first.len() / 2, bid_first.len()] {
                let mut o = bid_first.clone();
                for (k, e) in cash.iter().enumerate() {
                    o.insert(at + k, *e);
                }
                orders.push((format!("bid-first, cash at {at}"), o));
            }
            let all_asks: Vec<Event> = asks.iter().chain(bids).chain(&cash).copied().collect();
            let all_bids: Vec<Event> = cash.iter().chain(bids).chain(asks).copied().collect();
            orders.push(("all asks first, cash last".into(), all_asks));
            orders.push(("all bids first".into(), all_bids));
            for k in 0..200 {
                orders.push((format!("random {k}"), interleave(&streams, &mut r)));
            }
            for (label, events) in orders {
                let got = runtime_demo_ordered(&events, g0, g1, 712_345);
                assert_eq!(
                    got, want,
                    "{name} rounds={rounds}: {label} differs from the canonical order"
                );
            }
        }
    }
}

#[test]
fn v2_file_carries_the_runner_fields() {
    let v = runtime_vectors_v2();
    assert!(v.contains(&format!(
        "case near0 rounds=100 g0={NEAR0_G0} g1=1000000000000 faucet=0 deposit=0 withdraw=0 "
    )));
    assert!(v.contains(&format!(
        "case cash rounds=2 g0=1000000000000 g1=1000000000000 faucet=1 deposit={CASH_DEPOSIT} withdraw={CASH_WITHDRAW} "
    )));
    assert_eq!(v.lines().count(), 4 * 7);
}
