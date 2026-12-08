//! The collateral rulebook (`src/collateral.rs`): every rule, the invariants
//! over random event streams, the step cut used by parallel lanes, the cash
//! list, the vectors, and the broken variants each caught.
use tensor_model::collateral::*;

fn market(accounts: usize, capacity: usize) -> Market {
    Market::new(vector_terms(), accounts, capacity)
}

fn lim(account: u32, side: u8, price: u32, qty: u32) -> Event {
    Event::Limit {
        account,
        side,
        price,
        qty,
    }
}

const K: u64 = 2_000;

#[test]
fn a_buy_needs_its_price_and_a_sell_its_complement() {
    let mut m = market(4, 16);
    m.genesis(0, 500 * K);
    m.genesis(1, 523 * K);
    m.genesis(2, 500 * K - 1);
    m.genesis(3, 523 * K - 1);
    assert_eq!(m.apply(&lim(2, BID, 500, 1)).reason, COLLATERAL_SHORT);
    assert_eq!(m.apply(&lim(3, ASK, 500, 1)).reason, COLLATERAL_SHORT);
    let o = m.apply(&lim(0, BID, 500, 1));
    assert!(o.accepted && o.rested == 1);
    assert_eq!(m.free(0), 0);
    let o = m.apply(&lim(1, ASK, 500, 1));
    assert!(o.accepted && o.filled == 1);
    // Reservation became the lock: both still exactly covered.
    assert_eq!((m.free(0), m.free(1)), (0, 0));
    assert_eq!(
        (m.accounts[0].collateral, m.accounts[1].collateral),
        (0, 1_023 * K as i64)
    );
    assert_eq!((lock_ticks(1), lock_ticks(-1)), (0, 1_023));
    m.check().unwrap();
}

#[test]
fn a_refused_order_changes_nothing_but_takes_a_position() {
    let mut m = market(2, 16);
    m.genesis(1, 1_000_000 * K);
    m.apply(&lim(1, ASK, 10, 5));
    let before = m.clone();
    let o = m.apply(&lim(0, BID, 10, 1));
    assert_eq!(
        (o.accepted, o.reason, o.position),
        (false, COLLATERAL_SHORT, 2)
    );
    assert_eq!((o.fills, o.filled, o.rested, o.notional), (0, 0, 0, 0));
    assert_eq!(m.accounts, before.accounts);
    assert_eq!(m.levels, before.levels);
}

#[test]
fn zero_price_buys_and_top_price_sells_need_nothing() {
    let mut m = market(1, 16);
    assert!(m.apply(&lim(0, BID, 0, u32::MAX)).accepted);
    assert!(m.apply(&lim(0, ASK, 1023, u32::MAX)).accepted);
    assert_eq!(m.apply(&lim(0, ASK, 1022, 1)).reason, COLLATERAL_SHORT);
    m.check().unwrap();
}

#[test]
fn both_sides_reserve_the_larger_side_only() {
    let mut m = market(2, 16);
    m.genesis(0, 600 * K);
    assert!(m.apply(&lim(0, BID, 400, 1)).accepted); // 400
    assert!(m.apply(&lim(0, ASK, 600, 1)).accepted); // max(400, 423) = 423
    assert_eq!(reserve_ticks(&m.accounts[0]), 423);
    // Another bid at 300: bids 700 > 600.
    assert_eq!(m.apply(&lim(0, BID, 300, 1)).reason, COLLATERAL_SHORT);
    // Cancel the 400 bid (position 1): 300 + 423 is not the rule; max(300, 423).
    assert!(
        m.apply(&Event::Cancel {
            account: 0,
            side: BID,
            price: 400,
            target: 1
        })
        .accepted
    );
    assert!(m.apply(&lim(0, BID, 300, 1)).accepted);
    assert_eq!(reserve_ticks(&m.accounts[0]), 423);
    assert_eq!(m.free(0), 177 * K as i128);
    m.check().unwrap();
}

#[test]
fn inventory_backs_asks_and_proceeds_fund_the_rest() {
    let mut m = market(2, 16);
    m.genesis(0, 2_500 * K);
    m.genesis(1, 1_000_000 * K);
    m.apply(&lim(1, ASK, 500, 5));
    assert!(m.apply(&lim(0, BID, 500, 5)).accepted);
    assert_eq!(m.free(0), 0);
    // Sell 7 at 600 while long 5: 4,200 in, 2 short lots worst 846: no reserve.
    assert!(m.apply(&lim(0, ASK, 600, 7)).accepted);
    assert_eq!(reserve_ticks(&m.accounts[0]), 0);
    m.apply(&lim(1, BID, 600, 7));
    assert_eq!(m.free(0), 2_154 * K as i128);
    let o = m.apply(&Event::Withdraw {
        account: 0,
        amount: 2_154 * K + 1,
    });
    assert_eq!(o.reason, COLLATERAL_SHORT);
    assert!(
        m.apply(&Event::Withdraw {
            account: 0,
            amount: 2_154 * K
        })
        .accepted
    );
    m.check().unwrap();
}

#[test]
fn a_closing_order_always_passes() {
    let mut m = market(2, 16);
    m.genesis(0, 300 * K);
    m.genesis(1, 1_000_000 * K);
    m.apply(&lim(1, ASK, 300, 1));
    assert!(m.apply(&lim(0, BID, 300, 1)).accepted);
    assert_eq!(m.free(0), 0);
    // Free is 0, yet the closing sell at any price passes.
    assert!(m.apply(&lim(0, ASK, 1, 1)).accepted);
    m.check().unwrap();
}

#[test]
fn close_releases_every_reservation_and_settlement_pays_exactly() {
    let mut m = market(3, 16);
    m.genesis(0, 10_000 * K);
    m.genesis(1, 10_000 * K);
    m.genesis(2, 7);
    m.apply(&lim(0, BID, 300, 10));
    m.apply(&lim(1, ASK, 300, 10));
    m.apply(&lim(0, BID, 200, 3));
    assert!(reserve_ticks(&m.accounts[0]) > 0);
    let o = m.apply(&Event::Close);
    assert!(o.accepted && o.rested == 1 && o.notional == 3);
    assert_eq!(reserve_ticks(&m.accounts[0]), 0);
    assert_eq!(m.apply(&lim(0, BID, 1, 1)).reason, MARKET_CLOSED);
    // Value 77,777,777 with value_per_tick 200,000, k 2,000: s = 777,777.
    let o = m.apply(&Event::Settle { value: 77_777_777 });
    assert!(o.accepted);
    assert_eq!(m.phase, Phase::Final(777_777));
    let k = K as i64;
    assert_eq!(
        m.accounts[0].collateral,
        10_000 * k - 3_000 * k + 10 * 777_777
    );
    assert_eq!(
        m.accounts[1].collateral,
        10_000 * k + 3_000 * k - 10 * 777_777
    );
    assert_eq!(m.accounts[1].net_lots, 0);
    assert_eq!(m.accounts[2].collateral, 7);
    assert_eq!(m.total, 20_000 * K + 7);
    m.check().unwrap();
    assert_eq!(
        m.apply(&Event::Deposit {
            account: 0,
            outbound: 1
        })
        .reason,
        MARKET_CLOSED
    );
    let all = m.accounts[1].collateral as u64;
    assert!(
        m.apply(&Event::Withdraw {
            account: 1,
            amount: all
        })
        .accepted
    );
    m.check().unwrap();
}

#[test]
fn reserve_matches_enumeration_of_every_fill() {
    let mut r = Rng(7);
    for _ in 0..3_000 {
        // Bids strictly below asks, as the book keeps them.
        let split = 1 + r.below(1_022) as u32;
        let mut orders = Vec::new();
        let mut a = Account {
            net_lots: r.below(9) as i64 - 4,
            ..Account::default()
        };
        for _ in 0..r.below(4) {
            let side = r.below(2) as u8;
            let price = if side == BID {
                r.below(u64::from(split)) as u32
            } else {
                split + r.below(u64::from(1_023 - split + 1)) as u32
            };
            let qty = 1 + r.below(3) as u32;
            orders.push((side, price, qty));
            let (l, c) = (i128::from(qty), i128::from(qty) * i128::from(price));
            if side == BID {
                a.bid_lots += l;
                a.bid_cost += c;
            } else {
                a.ask_lots += l;
                a.ask_cost += c;
            }
        }
        assert_eq!(
            reserve_ticks(&a),
            reserve_by_enumeration(a.net_lots, &orders),
            "{a:?} {orders:?}"
        );
    }
}

/// Runs a random stream, checking after every event: the invariants, that a
/// refused event changed nothing, that an admitted order lowered free
/// collateral by no more than its bound, and settlement at several values.
fn property_run(seed: u64, variant: Variant, events: usize) -> Result<[u64; 4], String> {
    let mut seen = [0u64; 4];
    let mut r = Rng(seed);
    let accounts = 2 + r.below(6) as usize;
    let capacity = 4 + r.below(40) as usize;
    let mid = r.below(1_024) as u32;
    let mut m = market(accounts, capacity);
    m.variant = variant;
    for a in 0..accounts {
        if r.below(4) != 0 {
            m.genesis(a, K * r.below(20_000) + r.below(K));
        }
    }
    m.check()?;
    for _ in 0..events {
        let e = random_event(&mut r, &m, mid);
        let before = m.clone();
        let o = m.apply(&e);
        seen[0] += u64::from(o.fills > 0);
        seen[1] += u64::from(o.reason == COLLATERAL_SHORT);
        seen[2] += u64::from(o.accepted && matches!(e, Event::Withdraw { .. }));
        seen[3] += u64::from(o.accepted && matches!(e, Event::Cancel { .. }));
        if !o.accepted
            && (m.accounts != before.accounts
                || m.levels != before.levels
                || m.total != before.total)
        {
            return Err(format!("refused {e:?} changed state"));
        }
        if let (true, Event::Limit { account, .. }) = (o.accepted, e) {
            let bound = order_bound(&e, K);
            if m.free(account as usize) < before.free(account as usize) - bound {
                return Err(format!("{e:?} lowered free by more than its bound"));
            }
        }
        m.check().map_err(|x| format!("after {e:?}: {x}"))?;
    }
    for value in [0, 1, 199_999, 200_000, r.below(204_600_000), u64::MAX] {
        let mut s = m.clone();
        let total = s.total;
        let o = s.apply(&Event::Settle { value });
        if !o.accepted {
            return Err("settle refused".into());
        }
        let paid: u128 = s.accounts.iter().map(|a| a.collateral as u128).sum();
        if s.accounts.iter().any(|a| a.collateral < 0) {
            return Err(format!("negative payout at {value}"));
        }
        if paid != u128::from(total) {
            return Err(format!("paid {paid}, held {total} at {value}"));
        }
        s.check().map_err(|x| format!("settled at {value}: {x}"))?;
    }
    Ok(seen)
}

#[test]
fn invariants_hold_over_random_streams() {
    let mut seen = [0u64; 4];
    for seed in 0..120 {
        let s = property_run(seed, Variant::Correct, 300)
            .unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        for i in 0..4 {
            seen[i] += s[i];
        }
    }
    // The streams exercise every path: fills, refusals, withdrawals, cancels.
    assert!(seen.iter().all(|&x| x > 500), "{seen:?}");
    println!("fills, refusals, withdrawals, cancels: {seen:?}");
}

/// Fills that hit an account's resting orders: an adversary who fills every
/// resting order to the end, then settles at the worst value, never takes
/// anyone below zero.
#[test]
fn filling_everything_then_settling_never_goes_negative() {
    for seed in 0..60 {
        let mut r = Rng(1_000 + seed);
        let mut m = market(5, 32);
        let mid = r.below(1_024) as u32;
        for a in 0..4 {
            m.genesis(a, K * r.below(5_000));
        }
        m.genesis(4, 1 << 61);
        for _ in 0..150 {
            let e = random_event(&mut r, &m, mid);
            if !matches!(e, Event::Withdraw { account: 4, .. }) {
                m.apply(&e);
            }
        }
        for v in [0u64, u64::MAX] {
            let mut s = m.clone();
            // Account 4, rich, takes every resting order.
            s.apply(&lim(4, BID, 1_023, u32::MAX));
            s.apply(&lim(4, ASK, 0, u32::MAX));
            s.check().unwrap();
            s.apply(&Event::Settle { value: v });
            s.check().unwrap();
        }
    }
}

#[test]
fn the_step_cut_gives_the_serial_result() {
    let mut cuts = [0usize; 2];
    for seed in 0..200 {
        let mut r = Rng(50_000 + seed);
        let accounts = 2 + r.below(5) as usize;
        let mut m = market(accounts, 64);
        let mid = 100 + r.below(800) as u32;
        for a in 0..accounts {
            m.genesis(a, K * r.below(if seed % 2 == 0 { 200_000 } else { 3_000 }));
        }
        for _ in 0..20 {
            let len = 1 + r.below(24) as usize;
            let mut probe = m.clone();
            let events: Vec<_> = (0..len)
                .map(|_| {
                    let e = random_event(&mut r, &probe, mid);
                    probe.apply(&e);
                    e
                })
                .collect();
            let mut serial = m.clone();
            let want: Vec<_> = events.iter().map(|e| serial.apply(e)).collect();
            let (got, cut) = m.step(&events);
            assert_eq!(got, want);
            assert_eq!(m, serial);
            m.check().unwrap();
            cuts[usize::from(cut < len)] += 1;
        }
    }
    // Both paths ran: whole steps without a check, and cut steps.
    assert!(cuts[0] > 100 && cuts[1] > 100, "{cuts:?}");
}

#[test]
fn moving_collateral_through_the_cash_list() {
    let mut cash = CashList::default();
    assert!(cash.faucet(0, 1).is_err());
    cash.test_faucet = true;
    cash.faucet(0, 1_000 * K).unwrap();
    let (mut a, mut b) = (market(2, 16), market(2, 16));
    cash.send(0, 1, 600 * K).unwrap();
    assert!(cash.send(0, 1, 401 * K).is_err());
    // Market 1 reads the cash list at a position after the send.
    let out = cash.outbound(0, 1);
    assert_eq!(
        a.apply(&Event::Deposit {
            account: 0,
            outbound: out
        })
        .notional,
        600 * K
    );
    // The same read again, and an older one: nothing twice.
    assert_eq!(
        a.apply(&Event::Deposit {
            account: 0,
            outbound: out
        })
        .notional,
        0
    );
    assert_eq!(
        a.apply(&Event::Deposit {
            account: 0,
            outbound: 0
        })
        .notional,
        0
    );
    assert!(a.apply(&lim(0, BID, 500, 1)).accepted);
    assert_eq!(
        a.apply(&Event::Withdraw {
            account: 0,
            amount: 100 * K + 1
        })
        .reason,
        COLLATERAL_SHORT
    );
    a.apply(&Event::Withdraw {
        account: 0,
        amount: 100 * K,
    });
    // The cash list collects market 1's `sent`, twice: once credited.
    let sent = a.accounts[0].sent;
    assert_eq!(cash.collect(0, 1, sent), 100 * K);
    assert_eq!(cash.collect(0, 1, sent), 0);
    assert_eq!(cash.collect(0, 1, 0), 0);
    cash.send(0, 2, 500 * K).unwrap();
    b.apply(&Event::Deposit {
        account: 0,
        outbound: cash.outbound(0, 2),
    });
    assert_eq!(b.accounts[0].collateral as u64, 500 * K);
    assert_eq!(cash.cash[&0], 0);
    a.check().unwrap();
    b.check().unwrap();
}

#[test]
fn deposits_stop_at_the_total_bound() {
    let mut m = market(2, 16);
    assert!(
        m.apply(&Event::Deposit {
            account: 0,
            outbound: TOTAL_MAX
        })
        .accepted
    );
    assert_eq!(
        m.apply(&Event::Deposit {
            account: 1,
            outbound: 1
        })
        .reason,
        COLLATERAL_SHORT
    );
    m.check().unwrap();
}

#[test]
fn vectors_match_the_file() {
    let text = vectors();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors/collateral-v1.txt");
    if std::env::var_os("COLLATERAL_WRITE_VECTORS").is_some() {
        std::fs::write(path, &text).unwrap();
    }
    let file = std::fs::read_to_string(path).expect("vectors/collateral-v1.txt");
    assert!(
        file == text,
        "vectors/collateral-v1.txt differs from collateral::vectors()"
    );
}

// ---- Broken variants: each prediction is stated, then shown caught. -------

fn caught(variant: Variant) -> String {
    for seed in 0..400 {
        if let Err(e) = property_run(seed, variant, 300) {
            return e;
        }
    }
    panic!("{variant:?} was not caught");
}

/// Prediction: a cancel that releases twice leaves the aggregates below the
/// book's, so the aggregate check fails at the first cancel of a resting
/// order.
#[test]
fn broken_double_release_is_caught() {
    let e = caught(Variant::DoubleReleaseOnCancel);
    assert!(e.contains("aggregates differ"), "{e}");
}

/// Prediction: a fill that does not move the reservation into the lock
/// leaves the maker's aggregates above the book's after its first fill.
#[test]
fn broken_fill_keeps_reservation_is_caught() {
    let e = caught(Variant::FillKeepsReservation);
    assert!(e.contains("aggregates differ"), "{e}");
}

/// Prediction: netting the asks' proceeds against the bids admits an account
/// quoting both sides with less than its worst case: free collateral,
/// recomputed truly, goes negative.
#[test]
fn broken_two_sided_netting_is_caught() {
    let mut m = market(2, 16);
    m.variant = Variant::NetBothSides;
    m.genesis(0, 450 * K);
    m.apply(&lim(0, ASK, 600, 1)); // needs 423
    let o = m.apply(&lim(0, BID, 500, 1)); // true need 500 > 450; broken 423
    assert!(o.accepted);
    assert!(m.check().unwrap_err().contains("free collateral"));
    let e = caught(Variant::NetBothSides);
    assert!(
        e.contains("free collateral") || e.contains("negative payout"),
        "{e}"
    );
}

/// Prediction: a withdrawal that ignores the reservation takes collateral a
/// resting order needs: free collateral goes negative.
#[test]
fn broken_withdraw_of_reserved_is_caught() {
    let e = caught(Variant::WithdrawReserved);
    assert!(e.contains("free collateral"), "{e}");
}

/// Prediction: returning a loser's whole collateral pays out more than the
/// market holds: the settlement sum fails.
#[test]
fn broken_settlement_overpay_is_caught() {
    let e = caught(Variant::SettleOverpays);
    assert!(e.contains("paid"), "{e}");
}

/// Prediction: deciding one account's orders latest first admits its second
/// order and refuses its first, the opposite of the serial rulebook.
#[test]
fn broken_out_of_order_admission_is_caught() {
    let mut m = market(2, 16);
    m.genesis(0, 500 * K);
    let events = [lim(0, BID, 500, 1), lim(0, BID, 400, 1)];
    let mut serial = m.clone();
    let want: Vec<_> = events.iter().map(|e| serial.apply(e)).collect();
    assert_eq!((want[0].reason, want[1].reason), (OK, COLLATERAL_SHORT));
    let got = m.step_reverse_admission(&events);
    assert_eq!((got[0].reason, got[1].reason), (COLLATERAL_SHORT, OK));
    assert_ne!(got, want);
    assert_ne!(m, serial);
}
