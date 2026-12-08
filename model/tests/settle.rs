//! Settlement of a market (`tensor/release/docs/markets.md`, "Settlement"): the
//! arithmetic, conservation, the phases and imports, a validator's checks,
//! the council fallback, and the vector file a later kernel is checked
//! against. Settlement is a ledger: nothing here pays anyone.
//!
//! Every expected number is worked out by hand in the comment beside it,
//! not read back from the code.
use tensor_model::oracle::records::Config;
use tensor_model::oracle::{Period, PeriodStatus};
use tensor_model::settle::*;
use tensor_model::{Error, Id};

const EXPIRY: u64 = 1_806_537_600; // 2027-04-01 00:00 UTC
const P: [u8; 32] = [0x52; 32];

fn derived() -> Terms {
    Terms::derived(P, EXPIRY)
}

/// One tick a point, from 50 points, in whole ticks.
fn whole() -> Terms {
    Terms {
        k: 1,
        value_per_tick: 1_000_000,
        lo_value: 50_000_000,
        ..derived()
    }
}

#[test]
fn the_payout_per_lot_floors_once_and_is_held_to_the_grid() {
    let t = derived();
    // 100.123456 points: value / 100 = 1,001,234.56, floored. Solana's
    // settle_fine(100,123,456, 1,000,000, 10,000) is the same 1,001,234.
    assert_eq!(t.per_lot(100_123_456), 1_001_234);
    // 200 points: tick 1,000, 2,000 fine units a tick.
    assert_eq!(t.per_lot(200_000_000), 2_000_000);
    // Above 204.6 points: held at 1,023 ticks.
    assert_eq!(t.per_lot(204_600_000), 2_046_000);
    assert_eq!(t.per_lot(999_000_000), 2_046_000);
    assert_eq!(t.per_lot(0), 0);
    let w = whole();
    assert_eq!(w.per_lot(49_999_999), 0, "below the grid");
    assert_eq!(w.per_lot(50_000_000), 0, "at its start");
    assert_eq!(w.per_lot(50_999_999), 0, "floored, not rounded");
    assert_eq!(w.per_lot(51_000_000), 1);
    assert_eq!(w.per_lot(u64::MAX), 1_023);
    // The widest terms do not overflow: k = 2^32 at the top value.
    let wide = Terms { k: 1 << 32, ..t };
    assert_eq!(wide.per_lot(u64::MAX), 1_023 << 32);
    assert_eq!(
        Terms {
            k: (1 << 32) + 1,
            ..t
        }
        .validate(),
        Err(Error("invalid terms"))
    );
    assert_eq!(
        Terms {
            value_per_tick: 0,
            ..t
        }
        .validate(),
        Err(Error("invalid terms"))
    );
}

#[test]
fn each_amount_is_exact_and_the_table_sums_to_zero() {
    // Bought 10 lots at 500 ticks: -5,000 ticks, settled at 500.617 ticks.
    // -5,000 × 2,000 + 10 × 1,001,234 = 12,340 fine units.
    let row = Row {
        net_lots: 10,
        cash_ticks: -5_000,
    };
    assert_eq!(settled_amount(row, 2_000, 1_001_234), 12_340);
    // The seller's mirror row owes exactly that.
    let mirror = Row {
        net_lots: -10,
        cash_ticks: 5_000,
    };
    assert_eq!(settled_amount(mirror, 2_000, 1_001_234), -12_340);
    // The 128-bit bound: i64::MAX lots at the widest s.
    let max = Row {
        net_lots: i64::MAX,
        cash_ticks: i64::MIN,
    };
    let s = 1_023u64 << 32;
    assert_eq!(
        settled_amount(max, 1 << 32, s),
        i128::from(i64::MIN) * (1 << 32) + i128::from(i64::MAX) * i128::from(s)
    );

    // Markets made by fills: lots and cash both sum to zero, so the settled
    // amounts sum to exactly zero at every value, to the unit.
    let mut seed = 7u64;
    let mut next = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % n
    };
    for terms in [derived(), whole()] {
        let mut m = Market::new(terms).unwrap();
        for _ in 0..5_000 {
            let (b, s) = (next(1_024) as usize, next(1_024) as usize);
            m.trade(b, s, 1 + next(1_000_000) as u32, next(1_024) as u32)
                .unwrap();
        }
        assert_eq!(m.rows().iter().map(|r| r.net_lots).sum::<i64>(), 0);
        assert_eq!(
            m.rows()
                .iter()
                .map(|r| i128::from(r.cash_ticks))
                .sum::<i128>(),
            0
        );
        for value in [
            0,
            49_999_999,
            50_000_001,
            100_123_456,
            204_599_999,
            u64::MAX,
        ] {
            let rows = settle_rows(m.rows(), terms.k, terms.per_lot(value));
            assert_eq!(rows.iter().sum::<i128>(), 0, "value {value}");
        }
    }

    // Any table: the sum is k × Σcash + s × Σlots, exactly.
    for _ in 0..200 {
        let rows: Vec<Row> = (0..ACCOUNTS)
            .map(|_| Row {
                net_lots: (next(u64::MAX) as i64).wrapping_mul(next(1 << 40) as i64 - (1 << 39)),
                cash_ticks: next(u64::MAX) as i64 - (1 << 62),
            })
            .collect();
        let (k, s) = (1 + next(1 << 32), next(1_023 << 32));
        let lots: i128 = rows.iter().map(|r| i128::from(r.net_lots)).sum();
        let cash: i128 = rows.iter().map(|r| i128::from(r.cash_ticks)).sum();
        let sum: i128 = settle_rows(&rows, k, s).iter().sum();
        assert_eq!(sum, cash * i128::from(k) + lots * i128::from(s));
    }
}

#[test]
fn any_order_of_the_pass_gives_the_same_bytes() {
    let mut m = Market::new(derived()).unwrap();
    for a in 0..ACCOUNTS {
        m.trade(
            a,
            (a * 7 + 3) % ACCOUNTS,
            (a as u32 + 1) * 13,
            (a as u32 * 31) % TICKS,
        )
        .unwrap();
    }
    let s = derived().per_lot(123_456_789);
    let forward = settle_rows(m.rows(), 2_000, s);
    let mut backward = vec![0i128; ACCOUNTS];
    for a in (0..ACCOUNTS).rev() {
        backward[a] = settled_amount(m.rows()[a], 2_000, s);
    }
    // Seven "threads", each taking every seventh row.
    let mut strided = vec![0i128; ACCOUNTS];
    for t in 0..7 {
        for a in (t..ACCOUNTS).step_by(7) {
            strided[a] = settled_amount(m.rows()[a], 2_000, s);
        }
    }
    let bytes = |v: &[i128]| {
        v.iter()
            .flat_map(|x| settled_bytes(*x))
            .collect::<Vec<u8>>()
    };
    assert_eq!(bytes(&forward), bytes(&backward));
    assert_eq!(bytes(&forward), bytes(&strided));
    assert_eq!(settled_leaves(&forward), settled_leaves(&strided));
}

fn order(side: u8, price: u32, position: u64, account: u32, remaining: u32) -> Resting {
    Resting {
        side,
        price,
        position,
        account,
        remaining,
    }
}

fn market_with_book() -> Market {
    let mut m = Market::new(derived()).unwrap();
    m.trade(1, 2, 10, 500).unwrap();
    m.rest(order(BID, 490, 5, 3, 7)).unwrap();
    m.rest(order(ASK, 510, 6, 4, 9)).unwrap();
    m.rest(order(BID, 490, 8, 1, 2)).unwrap();
    m
}

#[test]
fn closing_empties_the_book_and_changes_no_balance() {
    let mut m = market_with_book();
    let rows = m.rows().to_vec();
    assert_eq!(m.trading(), Ok(()));
    // Three orders, 7 + 9 + 2 = 18 lots.
    let out = m.close(11);
    assert_eq!(
        out,
        Outcome {
            accepted: true,
            reason: 0,
            rested: 3,
            notional: 18
        }
    );
    assert!(m.book().is_empty());
    assert_eq!(m.rows(), &rows[..]);
    assert_eq!(m.phase, Phase::Closed(11));
    // Nothing trades, rests or cancels now.
    assert_eq!(m.trading(), Err(MARKET_CLOSED));
    assert_eq!(m.trade(1, 2, 1, 500), Err(Error("the market is closed")));
    assert_eq!(
        m.rest(order(BID, 1, 9, 1, 1)),
        Err(Error("the market is closed"))
    );
    // A second close is rejected and changes nothing.
    let before = m.clone();
    assert_eq!(m.close(12).reason, MARKET_CLOSED);
    assert_eq!(m, before);
    // Settling after the close: nothing left to remove.
    let out = m.settle(12, 100_123_456, ValueSource::Oracle);
    assert_eq!((out.accepted, out.rested, out.notional), (true, 0, 0));
    // Account 1 bought 10 at 500: +12,340 (as above); account 2 owes it.
    assert_eq!(m.settled()[1], 12_340);
    assert_eq!(m.settled()[2], -12_340);
    assert_eq!(m.settled().iter().sum::<i128>(), 0);
    // Settled once only.
    let before = m.clone();
    assert_eq!(m.settle(13, 1, ValueSource::Council).reason, MARKET_CLOSED);
    assert_eq!(m, before);
    assert_eq!(m.close(13).reason, MARKET_CLOSED);
}

#[test]
fn settling_an_open_market_empties_its_book_too() {
    let mut m = market_with_book();
    let out = m.settle(4, 200_000_000, ValueSource::Oracle);
    assert_eq!((out.accepted, out.rested, out.notional), (true, 3, 18));
    assert!(m.book().is_empty());
    // At 200 points (tick 1,000): 10 × (1,000 - 500) ticks × 2,000.
    assert_eq!(m.settled()[1], 10_000_000);
    assert_eq!(
        m.phase,
        Phase::Final(Settlement {
            position: 4,
            source: ValueSource::Oracle,
            value: 200_000_000,
            k: 2_000,
            s: 2_000_000
        })
    );
    assert_eq!(m.trading(), Err(MARKET_CLOSED));
}

/// A stand-in oracle list: times by position, and one period that may
/// change at a position.
struct Stub {
    times: Vec<u64>,
    /// (from position, the period there on).
    periods: Vec<(u64, Period)>,
}

impl OracleAt for Stub {
    fn time_at(&self, n: u64) -> Option<u64> {
        self.times.get(n as usize).copied()
    }
    fn period_at(&self, n: u64, product: &[u8; 32], expiry: u64) -> Option<Period> {
        self.periods
            .iter()
            .rev()
            .find(|(from, p)| *from <= n && p.product_id == *product && p.expiry_ts == expiry)
            .map(|(_, p)| p.clone())
    }
}

fn live() -> Period {
    let mut p = Period::new_forming(P, EXPIRY - 90 * 86_400, EXPIRY, 6);
    p.status = PeriodStatus::Live;
    p.effective_listing_ts = p.planned_listing_ts;
    p
}

fn settled(value: u64, decimals: u8) -> Period {
    let mut p = live();
    p.status = PeriodStatus::Settled;
    p.value_decimals = decimals;
    p.settlement_value = value;
    p.settled_ts = EXPIRY + 101;
    p.settlement_digest = [1; 32];
    p
}

fn stub() -> Stub {
    // Positions 0..=4: before expiry, at it, after, after (settled), later.
    Stub {
        times: vec![EXPIRY - 10, EXPIRY, EXPIRY + 50, EXPIRY + 101, EXPIRY + 200],
        periods: vec![(0, live()), (3, settled(1_200_000, 6))],
    }
}

#[test]
fn a_validator_checks_a_close_against_its_own_oracle_list() {
    let o = stub();
    let mut m = market_with_book();
    assert_eq!(
        check_close(&m, &o, 0),
        Err(Error("not expired at that position"))
    );
    assert_eq!(
        check_close(&m, &o, 9),
        Err(Error("no such oracle position"))
    );
    assert_eq!(check_close(&m, &o, 1), Ok(()), "at the expiry itself");
    m.close(2);
    assert_eq!(
        check_close(&m, &o, 1),
        Err(Error("an earlier oracle position than one already named"))
    );
}

#[test]
fn a_settle_import_must_carry_exactly_the_value_the_oracle_list_holds() {
    let o = stub();
    let none = CouncilValues::default();
    let m = Market::new(derived()).unwrap();
    // Live at positions 0 to 2: nothing to settle on.
    for n in 0..3 {
        assert_eq!(
            check_settle(&m, &o, &none, n, 1_200_000, ValueSource::Oracle),
            Err(Error("no final value at that position"))
        );
    }
    // Settled from position 3: the period's value, which the oracle formed
    // over its settlement window, is the only one accepted.
    assert_eq!(
        check_settle(&m, &o, &none, 3, 1_200_000, ValueSource::Oracle),
        Ok(())
    );
    assert_eq!(
        check_settle(&m, &o, &none, 4, 1_200_000, ValueSource::Oracle),
        Ok(())
    );
    for (value, source) in [
        (1_200_001, ValueSource::Oracle),
        (1_199_999, ValueSource::Oracle),
        (1_200_000, ValueSource::Council),
    ] {
        assert_eq!(
            check_settle(&m, &o, &none, 3, value, source),
            Err(Error("not the value the oracle list holds"))
        );
    }
    // A period settled in other decimals is not a value for this market.
    let other = Stub {
        times: o.times.clone(),
        periods: vec![(0, settled(1_200_000, 5))],
    };
    assert_eq!(
        check_settle(&m, &other, &none, 3, 1_200_000, ValueSource::Oracle),
        Err(Error("no final value at that position"))
    );
}

fn council() -> (Config, Vec<Id>) {
    let seats: Vec<Id> = (50..55).map(|n| Id([n; 32])).collect();
    let config = Config {
        council: seats.clone(),
        council_epoch: 1,
        boards: vec![],
    };
    (config, seats)
}

#[test]
fn the_council_value_is_the_fallback_with_solanas_refusals() {
    let (config, seats) = council();
    let t = derived();
    let three = &seats[..3];
    let mut c = CouncilValues::default();
    let after = EXPIRY + 50;
    // Three seats under the current epoch, and nothing less.
    assert_eq!(
        c.record(&config, &seats[..2], 1, Some(&live()), &t, after, 2, 7),
        Err(Error("a council value takes three council seats"))
    );
    let two_and_stranger = [seats[0], seats[1], Id([9; 32])];
    assert_eq!(
        c.record(
            &config,
            &two_and_stranger,
            1,
            Some(&live()),
            &t,
            after,
            2,
            7
        ),
        Err(Error("a council value takes three council seats"))
    );
    assert_eq!(
        c.record(&config, three, 2, Some(&live()), &t, after, 2, 7),
        Err(Error("a council value takes three council seats"))
    );
    assert_eq!(
        c.record(&config, three, 1, None, &t, after, 2, 7),
        Err(Error("no such period"))
    );
    // Not before expiry on a period that has not failed.
    assert_eq!(
        c.record(&config, three, 1, Some(&live()), &t, EXPIRY - 1, 2, 7),
        Err(Error("not expired"))
    );
    // Not once the oracle has settled it in the market's decimals.
    assert_eq!(
        c.record(&config, three, 1, Some(&settled(1, 6)), &t, after, 2, 7),
        Err(Error("the oracle has settled the period"))
    );
    assert_eq!(c, CouncilValues::default(), "refusals record nothing");
    // A failed period: at once, even before expiry.
    let mut failed = live();
    failed.status = PeriodStatus::Failed;
    let mut early = CouncilValues::default();
    assert_eq!(
        early.record(&config, three, 1, Some(&failed), &t, EXPIRY - 1, 2, 7),
        Ok(())
    );
    // Settled in other decimals: the council's, after expiry.
    assert_eq!(
        c.record(
            &config,
            three,
            1,
            Some(&settled(1, 5)),
            &t,
            after,
            2,
            150_000_000
        ),
        Ok(())
    );
    // Once only.
    assert_eq!(
        c.record(&config, three, 1, Some(&live()), &t, after, 3, 8),
        Err(Error("a council value is already recorded"))
    );
    // Seen from the position it was recorded at, never earlier.
    assert_eq!(c.at(&t, 1), None);
    assert_eq!(c.at(&t, 2), Some(150_000_000));

    // A market settles on it as the council's value.
    let o = stub();
    let m = Market::new(t).unwrap();
    assert_eq!(
        check_settle(&m, &o, &c, 2, 150_000_000, ValueSource::Council),
        Ok(())
    );
    assert_eq!(
        check_settle(&m, &o, &c, 1, 150_000_000, ValueSource::Council),
        Err(Error("no final value at that position"))
    );
    assert_eq!(
        check_settle(&m, &o, &c, 2, 150_000_000, ValueSource::Oracle),
        Err(Error("not the value the oracle list holds"))
    );
    // final_value: the council's was recorded first whenever both exist,
    // so it is the answer in either order of reading.
    assert_eq!(
        final_value(Some(&settled(1_200_000, 6)), Some(150_000_000), &t),
        Some((150_000_000, ValueSource::Council))
    );
    assert_eq!(
        final_value(Some(&settled(1_200_000, 6)), None, &t),
        Some((1_200_000, ValueSource::Oracle))
    );
}

#[test]
fn the_vector_file_is_what_the_rulebook_gives() {
    let text = vectors();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors/settlement-v1.txt");
    if std::env::var_os("SETTLEMENT_VECTORS_WRITE").is_some() {
        std::fs::write(path, &text).unwrap();
    }
    let file = std::fs::read_to_string(path).expect("the vector file");
    assert!(
        file == text,
        "vectors/settlement-v1.txt differs from settle::vectors()"
    );
    // Every case sums as section 4 says.
    for c in cases() {
        let s = c.terms.per_lot(c.value);
        let sum: i128 = settle_rows(&c.rows, c.terms.k, s).iter().sum();
        let lots: i128 = c.rows.iter().map(|r| i128::from(r.net_lots)).sum();
        let cash: i128 = c.rows.iter().map(|r| i128::from(r.cash_ticks)).sum();
        assert_eq!(
            sum,
            cash * i128::from(c.terms.k) + lots * i128::from(s),
            "{}",
            c.name
        );
    }
}

#[test]
fn the_format_b_vector_file_is_what_the_rulebook_gives() {
    let text = vectors_v2();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors/settlement-v2.txt");
    if std::env::var_os("SETTLEMENT_VECTORS_V2_WRITE").is_some() {
        std::fs::write(path, &text).unwrap();
    }
    let file = std::fs::read_to_string(path).expect("the v2 vector file");
    assert!(
        file == text,
        "vectors/settlement-v2.txt differs from settle::vectors_v2()"
    );
    // v1 is untouched by format B.
    let v1 = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/vectors/settlement-v1.txt"
    ))
    .unwrap();
    assert!(v1 == vectors(), "settlement-v1.txt changed");
    // Every v1 line but `final` is in v2 unchanged, in order.
    let kept: Vec<&str> = v2_body(&v1).collect();
    let v2_kept: Vec<&str> = v2_body(&text)
        .filter(|l| !l.starts_with("closed ") && !l.starts_with("event_leaf "))
        .collect();
    assert_eq!(kept, v2_kept);
}

fn v2_body(t: &str) -> impl Iterator<Item = &str> {
    t.lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("final "))
}

#[test]
fn format_b_bytes() {
    // final_root_b1 is final_root with the domain and events swapped in: the
    // same digest bytes give a different root only through the domain.
    let st = Settlement {
        position: 42,
        source: ValueSource::Oracle,
        value: 1,
        k: 2_000,
        s: 0,
    };
    let rows = vec![0i128; ACCOUNTS];
    let e = [0xd1; 32];
    assert_ne!(
        final_root_b1(7, 1, &e, &st, &rows),
        final_root(7, 1, &e, &st, &rows)
    );
    // The head: position 1000 = e8 03, then zeros but status and reason.
    let head = import_head(
        1_000,
        &Outcome {
            accepted: false,
            reason: MARKET_CLOSED,
            rested: 3,
            notional: 5,
        },
    );
    let mut want = [0u8; 32];
    want[0] = 0xe8;
    want[1] = 0x03;
    want[8] = 1;
    want[9] = 14;
    want[20] = 3;
    want[24] = 5;
    assert_eq!(head, want);
    // The leaf: SHA-256 over 96 bytes, the domain zero-padded to 32.
    use sha2::{Digest, Sha256};
    let mut pre = b"amoeba/tensor/event-leaf/b1".to_vec();
    pre.resize(32, 0);
    pre.extend([7u8; 32]);
    pre.extend(head);
    let want: [u8; 32] = Sha256::digest(&pre).into();
    assert_eq!(import_leaf_b1(&[7; 32], head), want);
}

#[test]
fn the_chunked_levels_vector_file_is_what_the_rulebook_gives() {
    let text = vectors_b2();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/vectors/settlement-b2.txt");
    if std::env::var_os("SETTLEMENT_VECTORS_B2_WRITE").is_some() {
        std::fs::write(path, &text).unwrap();
    }
    let file = std::fs::read_to_string(path).expect("the b2 vector file");
    assert!(
        file == text,
        "vectors/settlement-b2.txt differs from settle::vectors_b2()"
    );
    // b2 changes no final root: each final line is settlement-v2.txt's.
    let v2 = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/vectors/settlement-v2.txt"
    ))
    .unwrap();
    let finals = |t: &str| -> Vec<String> {
        t.lines()
            .filter(|l| l.starts_with("final "))
            .map(String::from)
            .collect()
    };
    assert_eq!(finals(&text), finals(&v2));
    assert!(!finals(&text).is_empty());
}
