//! The Worm VM on a spot market (docs/worm.md 6.8): the same VM and ABI, a
//! spot grid's prices, fully paid funding, no short, AMBA and USDC moving on a fill, and the
//! spot house's bounds. After every tick: no row negative and every worm's book fully paid.
use tensor_worm_vm::{
    abi::OrderIntent,
    coreb::{
        fixtures::{self, World, MIN},
        market::{agg_of, apply_tick, House, TickInput, TickRefusal, ASK, BID},
        registry::{Funded, Kind},
    },
    tick::{Disposition, POST_ONLY},
};

// Production's AMBA grid on 15 December: tick t costs 444,496 + 911 t USDC atoms a lot of
// 10,000 AMBA (10^13 units).
const LO: i64 = 444_496;
const STEP: i64 = 911;
const LOT: i64 = 10_000_000_000_000;
const SPOT: Kind = Kind::Spot {
    lo: LO,
    step: STEP,
    lot: LOT,
};

fn cost(tick: u16) -> i64 {
    LO + i64::from(tick) * STEP
}
fn input(tick_id: u64) -> TickInput {
    TickInput {
        tick_id,
        block_hash: [0; 32],
        max_tick_compute_units: 8 * 65_536,
        initial_margin_bps: 10_000,
        time_ms: tick_id * 1000,
    }
}
fn intent(side: u8, client: u32, tick: u16, size: u32, flags: u8) -> OrderIntent {
    let mut i = tensor_worm_vm::coreb::market::place(side, client, tick, size, flags);
    i.price = cost(tick);
    i
}
fn spec(id: u64) -> fixtures::Spec {
    // The default cap: one USDC of notional per staked AMBA, ~1,250 lots at these prices.
    fixtures::Spec::new(id)
}
fn world(mark: u16) -> World {
    let mut w = World::new();
    w.bank.kind = SPOT;
    w.bank.mark = Some(mark);
    w
}
/// A spot row: `amba` whole AMBA (10^9 units each) and `usdc` atoms.
fn hold(w: &mut World, sub: u32, owner: u32, amba: i64, usdc: i64) {
    w.fund(owner, 100 * MIN);
    w.allocate(sub, owner, usdc);
    w.market.accounts.get_mut(&sub).unwrap().net_lots = amba * 1_000_000_000;
}
fn check(w: &World) {
    for (&slot, row) in &w.market.accounts {
        assert!(
            row.net_lots >= 0 && row.collateral >= 0,
            "row {slot} negative: {row:?}"
        );
        let g = agg_of(&w.market.book, slot);
        assert!(
            SPOT.funds(*row, &g),
            "row {slot} not fully paid: {row:?} {g:?}"
        );
    }
}
fn tick_(w: &mut World, id: u64) -> tensor_worm_vm::coreb::market::TickOutcome {
    let out = apply_tick(&mut w.bank, &mut w.market, &input(id)).unwrap();
    check(w);
    out
}

#[test]
fn a_batch_on_the_spot_grid_moves_amba_and_usdc() {
    let mut w = world(400);
    hold(&mut w, 20, 10, 0, 10_000_000); // a buyer with 10 USDC
    hold(&mut w, 21, 11, 50_000, 0); // a seller with 50,000 AMBA (5 lots)
    w.worm(spec(1), 10, 20, &[intent(BID, 1, 402, 3, 0)])
        .unwrap();
    w.worm(spec(2), 11, 21, &[intent(ASK, 1, 398, 4, 0)])
        .unwrap();
    let out = tick_(&mut w, 1);
    assert_eq!(out.admitted, vec![1, 2]);
    let clearing = out.clearing_tick.expect("a cross clears");
    assert!((398..=402).contains(&clearing));
    assert_eq!(out.fills, vec![(20, 21, 3)]);
    let paid = 3 * cost(clearing);
    assert_eq!(
        w.row(20),
        Funded {
            net_lots: 3 * LOT,
            collateral: 10_000_000 - paid
        }
    );
    assert_eq!(
        w.row(21),
        Funded {
            net_lots: 50_000 * 1_000_000_000 - 3 * LOT,
            collateral: paid
        }
    );
    // The seller's last lot rests at its limit; the entry basis is the clearing cost.
    assert_eq!(out.placements.len(), 1);
    assert_eq!(
        (
            out.placements[0].side,
            out.placements[0].tick,
            out.placements[0].size
        ),
        (ASK, 398, 1)
    );
    assert_eq!(w.bank.worms[&1].entry_price(), cost(clearing));
}

#[test]
fn no_short_an_ask_needs_the_amba() {
    for (amba, accepted) in [(29_999i64, false), (30_000, true)] {
        let mut w = world(400);
        hold(&mut w, 21, 11, amba, 0);
        w.worm(spec(1), 11, 21, &[intent(ASK, 1, 450, 3, 0)])
            .unwrap();
        let out = tick_(&mut w, 1);
        let d = out.intent_outcomes[0].disposition;
        assert_eq!(
            d == Disposition::Accepted,
            accepted,
            "{amba} AMBA for 3 lots"
        );
    }
}

#[test]
fn fully_paid_a_bid_needs_its_cost_in_usdc() {
    // Above the mark a bid needs its own cost; below it, cash at the mark: the spec's
    // margin rule takes max(price, mark), never less than fully paid.
    for (tick, need) in [(450u16, 2 * cost(450)), (350, 2 * cost(400))] {
        for (usdc, accepted) in [(need - 1, false), (need, true)] {
            let mut w = world(400);
            hold(&mut w, 20, 10, 0, usdc);
            w.worm(spec(1), 10, 20, &[intent(BID, 1, tick, 2, 0)])
                .unwrap();
            let out = tick_(&mut w, 1);
            assert_eq!(
                out.intent_outcomes[0].disposition == Disposition::Accepted,
                accepted,
                "tick {tick}: {usdc} for {need}"
            );
        }
    }
}

#[test]
fn held_amba_does_not_pay_for_bids() {
    // 100,000 AMBA and no USDC: worth ~8 USDC at the mark, but a bid needs cash.
    let mut w = world(400);
    hold(&mut w, 20, 10, 100_000, 0);
    w.worm(spec(1), 10, 20, &[intent(BID, 1, 350, 1, 0)])
        .unwrap();
    let out = tick_(&mut w, 1);
    assert_ne!(out.intent_outcomes[0].disposition, Disposition::Accepted);
}

#[test]
fn a_futures_price_off_the_spot_grid_is_rejected() {
    let mut w = world(400);
    hold(&mut w, 20, 10, 0, 100_000_000);
    let mut off = intent(BID, 1, 350, 1, 0);
    off.price = 350 * 2_000; // a futures price: not lo + t x step
    let mut out_of_domain = intent(BID, 2, 0, 1, 0);
    out_of_domain.price = cost(1023);
    w.worm(
        spec(1),
        10,
        20,
        &[off, out_of_domain, intent(BID, 3, 350, 1, 0)],
    )
    .unwrap();
    let out = tick_(&mut w, 1);
    let d: Vec<_> = out.intent_outcomes.iter().map(|o| o.disposition).collect();
    assert_ne!(d[0], Disposition::Accepted);
    assert_ne!(d[1], Disposition::Accepted);
    assert_eq!(d[2], Disposition::Accepted);
}

#[test]
fn spot_ticks_take_full_margin_only() {
    let mut w = world(400);
    hold(&mut w, 20, 10, 0, 100_000_000);
    w.worm(spec(1), 10, 20, &[intent(BID, 1, 350, 1, 0)])
        .unwrap();
    let mut i = input(1);
    i.initial_margin_bps = 5_000;
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &i).unwrap_err(),
        TickRefusal::InvalidInput
    );
}

#[test]
fn no_mark_no_tick() {
    let mut w = world(400);
    w.bank.mark = None;
    hold(&mut w, 20, 10, 0, 100_000_000);
    w.worm(spec(1), 10, 20, &[intent(BID, 1, 350, 1, 0)])
        .unwrap();
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &input(1)).unwrap_err(),
        TickRefusal::NoMark
    );
}

#[test]
fn the_house_worm_only_makes_inside_its_bounds() {
    let mut w = world(400);
    hold(&mut w, 99_999, 10, 100_000, 100_000_000);
    w.market.house = Some(House {
        account: 99_999,
        bid_max: cost(400),
        ask_min: cost(405),
    });
    w.worm(
        spec(1),
        10,
        99_999,
        &[
            intent(BID, 1, 400, 1, POST_ONLY), // at the bound: ok
            intent(BID, 2, 401, 1, POST_ONLY), // above min(target, ref)
            intent(BID, 3, 390, 1, 0),         // not post-only: the house never takes
            intent(ASK, 4, 405, 1, POST_ONLY), // at the bound: ok
            intent(ASK, 5, 404, 1, POST_ONLY), // below max(target, ref)
        ],
    )
    .unwrap();
    let out = tick_(&mut w, 1);
    let d: Vec<_> = out
        .intent_outcomes
        .iter()
        .map(|o| {
            matches!(
                o.disposition,
                Disposition::Accepted | Disposition::DeferredPostOnlyInserted
            )
        })
        .collect();
    assert_eq!(d, vec![true, false, false, true, false]);
}

#[test]
fn equity_marks_amba_at_the_mark_and_trips_the_breaker() {
    // 100,000 AMBA (10 lots) and 1 USDC; a 10% drawdown limit. The mark falls from tick 500
    // to 300: 10 x (cost(500) - cost(300)) = 1,822,000 atoms of 10 x cost(500) + 1,000,000
    // = 10,377,460, about 17.6%: the breaker trips.
    let mut w = world(500);
    hold(&mut w, 20, 10, 100_000, 1_000_000);
    let mut s = spec(1);
    s.max_drawdown_bps = 1_000;
    w.worm(s, 10, 20, &[intent(ASK, 1, 600, 1, 0)]).unwrap();
    let first = tick_(&mut w, 1);
    assert!(first.tripped.is_empty());
    assert_eq!(
        w.bank.worms[&1].header.peak_equity,
        1_000_000 + 10 * cost(500)
    );
    w.bank.mark = Some(300);
    let second = tick_(&mut w, 2);
    assert_eq!(second.tripped, vec![1]);
}
