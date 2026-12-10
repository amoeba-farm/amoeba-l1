//! Slice 2 evidence on the reference: the tick on Core B's grid and funded ledger. Every
//! test checks the published market's invariants after every boundary: uncrossed book,
//! positions bounded by `executed` and unique, every reserve funded (`co_free >= 0`),
//! the ownership index equal to the book, and the v2 price domain.
use tensor_worm_vm::{
    abi::{weights_hash, OrderIntent},
    coreb::{
        fixtures::{self, World, MIN},
        leaf, manifest,
        market::{
            self, agg_of, apply_tick, co_free, place, placement_bound, CbOrder, Placement,
            TickInput, TickRefusal, ASK, BID,
        },
        registry::{Funded, CO_K},
        wire::{Authority, Control, Operation, OBJECT_WEIGHTS},
    },
    tick::Disposition,
};

fn input(tick_id: u64) -> TickInput {
    TickInput {
        tick_id,
        block_hash: [0; 32],
        max_tick_compute_units: 8 * 65_536,
        initial_margin_bps: 10_000,
        time_ms: tick_id * 1000,
    }
}
fn check(w: &World) {
    let m = &w.market;
    let mut positions: Vec<u64> = m.book.iter().map(|o| o.position).collect();
    positions.sort_unstable();
    positions.dedup();
    assert_eq!(positions.len(), m.book.len(), "unique positions");
    assert!(m
        .book
        .iter()
        .all(|o| o.position <= m.executed && o.remaining > 0));
    assert!(m.book.iter().all(|o| (1..=1022).contains(&o.tick)));
    let bb = m
        .book
        .iter()
        .filter(|o| o.side == BID)
        .map(|o| o.tick)
        .max();
    let ba = m
        .book
        .iter()
        .filter(|o| o.side == ASK)
        .map(|o| o.tick)
        .min();
    if let (Some(bb), Some(ba)) = (bb, ba) {
        assert!(bb < ba, "uncrossed: bid {bb} ask {ba}");
    }
    for (&slot, row) in &m.accounts {
        assert!(
            co_free(row.net_lots, row.collateral, &agg_of(&m.book, slot)) >= 0,
            "account {slot} funded"
        );
    }
    for worm in w.bank.worms.values() {
        let mut from_book: Vec<(u64, u32)> = m
            .book
            .iter()
            .filter(|o| o.account == worm.sub_account)
            .map(|o| (o.position, o.remaining))
            .collect();
        from_book.sort_unstable();
        let mut indexed: Vec<(u64, u32)> = worm
            .orders
            .values()
            .map(|o| (o.position, o.remaining))
            .collect();
        indexed.sort_unstable();
        assert_eq!(from_book, indexed, "worm {} index", worm.header.worm_id);
    }
}
/// Apply one tick (its placements inside the event) and check the published market. The
/// event takes positions P ..= P + n: the placements are the j-th at P + j, each resting at
/// its level's tail (after every order of its level with a lower position).
fn group(
    w: &mut World,
    i: &TickInput,
) -> Result<(market::TickOutcome, Vec<Placement>), TickRefusal> {
    let before = w.market.executed;
    let out = apply_tick(&mut w.bank, &mut w.market, i)?;
    check(w);
    assert_eq!(out.position, before + 1);
    let n = out.placements.len() as u64;
    assert_eq!(
        w.market.executed,
        out.position + n,
        "the event takes P ..= P + n"
    );
    assert!(n <= placement_bound(i.max_tick_compute_units, w.bank.capacity));
    for (j, p) in (1u64..).zip(&out.placements) {
        assert_eq!(p.position, out.position + j);
        let sub = w.bank.worms[&p.worm_id].sub_account;
        let o = w
            .market
            .book
            .iter()
            .find(|o| o.position == p.position)
            .expect("placed");
        assert_eq!(
            (o.account, o.side, o.tick, o.remaining),
            (sub, p.side, p.tick, p.size)
        );
        assert!(w
            .market
            .book
            .iter()
            .filter(|q| q.side == o.side && q.tick == o.tick)
            .all(|q| q.position <= o.position
                || out.placements.iter().any(|x| x.position == q.position)));
    }
    Ok((out.clone(), out.placements))
}
fn spec(id: u64) -> fixtures::Spec {
    fixtures::Spec::new(id)
}

#[test]
fn appendix_b_auction_on_the_grid() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    for (id, owner, sub) in [(1u64, 10u32, 20u32), (2, 11, 21), (3, 12, 22)] {
        w.fund(owner, 100 * MIN);
        w.allocate(sub, owner, 10_000_000);
        let intents = if id == 3 {
            [place(ASK, 1, 9, 4, 0)]
        } else {
            [place(BID, 1, 12, 3, 0)]
        };
        w.worm(spec(id), owner, sub, &intents).unwrap();
    }
    let p0 = w.market.executed;
    let (out, placed) = group(&mut w, &input(1)).unwrap();
    assert_eq!(out.position, p0 + 1);
    assert_eq!(out.admitted, vec![1, 2, 3]);
    assert_eq!(out.clearing_tick, Some(10));
    assert_eq!(out.fills, vec![(20, 22, 3), (21, 22, 1)]);
    assert_eq!(placed.len(), 1);
    assert_eq!(
        (
            placed[0].worm_id,
            placed[0].side,
            placed[0].tick,
            placed[0].size,
            placed[0].position
        ),
        (2, BID, 12, 2, p0 + 2)
    );
    assert_eq!(w.market.executed, p0 + 2);
    let cash = |lots: i64| lots * 10 * CO_K;
    assert_eq!(
        w.row(20),
        Funded {
            net_lots: 3,
            collateral: 10_000_000 - cash(3)
        }
    );
    assert_eq!(
        w.row(21),
        Funded {
            net_lots: 1,
            collateral: 10_000_000 - cash(1)
        }
    );
    assert_eq!(
        w.row(22),
        Funded {
            net_lots: -4,
            collateral: 10_000_000 + cash(4)
        }
    );
    // Newest trade: size 1, bid initiated (spec Appendix B).
    assert_eq!((w.bank.tape[0].size, w.bank.tape[0].side), (1, 0));
    assert_eq!(w.bank.tape[0].price, 10 * CO_K);
    // Entry basis at the clearing price.
    assert_eq!(w.bank.worms[&1].entry_price(), 10 * CO_K);
    assert_eq!(w.bank.worms[&3].entry_price(), 10 * CO_K);
}

#[test]
fn low_tick_ask_fails_the_capped_claim_reserve_but_passes_vm_margin() {
    // An uncovered ask at tick 1 reserves (1023 - 1) * 2000 = 2,044,000 per lot. The VM's
    // own margin test needs only 1 * max(2000, mark 20000) = 20,000.
    for (collateral, accepted) in [(2_043_999i64, false), (2_044_000, true)] {
        let mut w = World::new();
        w.bank.mark = Some(10);
        w.fund(10, 100 * MIN);
        w.allocate(20, 10, collateral);
        w.worm(spec(1), 10, 20, &[place(ASK, 1, 1, 1, 0)]).unwrap();
        let (out, placed) = group(&mut w, &input(1)).unwrap();
        let d = out.intent_outcomes[0].disposition;
        assert_eq!(
            d == Disposition::Accepted,
            accepted,
            "collateral {collateral}"
        );
        assert_eq!(placed.len(), usize::from(accepted));
    }
}

#[test]
fn off_grid_and_out_of_domain_limits_are_rejected() {
    let mut off = place(BID, 1, 50, 1, 0);
    off.price += 1;
    let mut zero = place(BID, 2, 50, 1, 0);
    zero.price = 0;
    let top = place(ASK, 3, 1023, 1, 0);
    let huge = OrderIntent {
        size: i64::from(u32::MAX) + 1,
        ..place(BID, 4, 2, 1, 0)
    };
    let ok = place(BID, 5, 50, 1, 0);
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, i64::MAX / 4);
    w.worm(spec(1), 10, 20, &[off, zero, top, huge, ok])
        .unwrap();
    let (out, placed) = group(&mut w, &input(1)).unwrap();
    let ds: Vec<_> = out.intent_outcomes.iter().map(|o| o.disposition).collect();
    use Disposition::*;
    assert_eq!(ds, vec![Rejected, Rejected, Rejected, Rejected, Accepted]);
    assert_eq!(placed.len(), 1);
}

#[test]
fn invalid_enclosing_inputs_refuse_the_tick_before_any_vm() {
    let mut w = World::new();
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 1_000_000);
    w.bank.mark = Some(10);
    w.worm(spec(1), 10, 20, &[place(BID, 1, 5, 1, 0)]).unwrap();
    let before = (manifest::head(&w.bank), w.market.clone());
    w.bank.mark = None;
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &input(1)),
        Err(TickRefusal::NoMark)
    );
    w.bank.mark = Some(1023);
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &input(1)),
        Err(TickRefusal::InvalidInput)
    );
    w.bank.mark = Some(10);
    w.market.accounts.insert(
        30,
        Funded {
            net_lots: 0,
            collateral: 10_000_000,
        },
    );
    w.market.book.push(CbOrder {
        position: 1,
        account: 30,
        side: BID,
        tick: 0,
        remaining: 1,
    });
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &input(1)),
        Err(TickRefusal::InvalidInput)
    );
    w.market.book.pop();
    w.market.accounts.remove(&30);
    assert_eq!((manifest::head(&w.bank), w.market.clone()), before);
    // A stale tick id.
    group(&mut w, &input(1)).unwrap();
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &input(1)),
        Err(TickRefusal::StaleTick)
    );
}

#[test]
fn external_resting_liquidity_and_deep_levels() {
    let mut w = World::new();
    w.bank.mark = Some(100);
    // Twenty ordinary bids, one lot each at ticks 100..=119: deeper than the 16 displayed.
    for i in 0..20u32 {
        let account = 100 + i;
        w.market.accounts.insert(
            account,
            Funded {
                net_lots: 0,
                collateral: 10_000_000,
            },
        );
        w.rest(account, BID, 100 + i as u16, 1);
    }
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 100_000_000);
    w.worm(spec(1), 10, 20, &[place(ASK, 1, 100, 25, 0)])
        .unwrap();
    let (out, placed) = group(&mut w, &input(1)).unwrap();
    // Every bid fills at the one price 100; five lots rest.
    assert_eq!(out.clearing_tick, Some(100));
    assert_eq!(out.fills.len(), 20);
    assert_eq!(out.fills[0], (119, 20, 1), "best bid first");
    assert_eq!(w.row(20).net_lots, -20);
    assert_eq!(w.row(20).collateral, 100_000_000 + 20 * 100 * CO_K);
    assert_eq!(
        w.row(119),
        Funded {
            net_lots: 1,
            collateral: 10_000_000 - 100 * CO_K
        }
    );
    assert_eq!(placed.len(), 1);
    assert_eq!((placed[0].tick, placed[0].size), (100, 5));
}

#[test]
fn opening_fifo_precedes_fresh_and_mark_breaks_ties() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.market.accounts.insert(
        30,
        Funded {
            net_lots: 0,
            collateral: 10_000_000,
        },
    );
    let ask = w.rest(30, ASK, 11, 2);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 10_000_000);
    w.worm(spec(1), 10, 20, &[place(BID, 1, 12, 3, 0)]).unwrap();
    let (out, placed) = group(&mut w, &input(1)).unwrap();
    // V(11) = V(12) = 2; 11 is nearer the mark.
    assert_eq!(out.clearing_tick, Some(11));
    assert_eq!(out.fills, vec![(20, 30, 2)]);
    assert!(w.market.book.iter().all(|o| o.position != ask));
    assert_eq!((placed[0].tick, placed[0].size), (12, 1));
}

#[test]
fn modify_takes_fresh_priority_and_a_rejected_modify_keeps_the_original() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 10_000_000);
    w.worm(spec(1), 10, 20, &[place(BID, 7, 5, 2, 0)]).unwrap();
    let (_, placed) = group(&mut w, &input(1)).unwrap();
    let first = placed[0].position;
    let set = |w: &mut World, intent: OrderIntent| {
        let object = [
            weights_hash(&intent.to_bytes()).as_slice(),
            &intent.to_bytes(),
        ]
        .concat();
        let head = w.upload(OBJECT_WEIGHTS, &object, 10);
        w.bank
            .control(
                10,
                &Control {
                    authority: Authority::Root,
                    worm_id: 1,
                    operation: Operation::UpdateWeights { head },
                },
            )
            .unwrap();
    };
    // MODIFY with the wrong client id: rejected, the order keeps its place.
    set(
        &mut w,
        OrderIntent {
            action: 3,
            side: BID,
            client_order_id: 8,
            target_order_id: 7,
            price: 6 * CO_K,
            size: 2,
            ..Default::default()
        },
    );
    let (out, placed) = group(&mut w, &input(2)).unwrap();
    assert_eq!(out.intent_outcomes[0].disposition, Disposition::Rejected);
    assert!(placed.is_empty());
    assert_eq!(w.bank.worms[&1].orders[&7].position, first);
    // A good MODIFY: same id, new price and remaining, a new position after the tick row.
    set(
        &mut w,
        OrderIntent {
            action: 3,
            side: BID,
            client_order_id: 7,
            target_order_id: 7,
            price: 6 * CO_K,
            size: 4,
            ..Default::default()
        },
    );
    let (out, placed) = group(&mut w, &input(3)).unwrap();
    assert_eq!(out.intent_outcomes[0].disposition, Disposition::Accepted);
    assert_eq!(
        (placed[0].tick, placed[0].size, placed[0].client_id),
        (6, 4, 7)
    );
    assert!(placed[0].position > first);
    assert_eq!(w.market.book.len(), 1);
    // CANCEL removes it.
    set(
        &mut w,
        OrderIntent {
            action: 2,
            target_order_id: 7,
            ..Default::default()
        },
    );
    group(&mut w, &input(4)).unwrap();
    assert!(w.market.book.is_empty());
}

#[test]
fn self_cross_never_publishes_a_crossed_book() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 100_000_000);
    w.worm(
        spec(1),
        10,
        20,
        &[place(BID, 1, 12, 2, 0), place(ASK, 2, 11, 2, 0)],
    )
    .unwrap();
    let (out, placed) = group(&mut w, &input(1)).unwrap();
    assert!(out.fills.is_empty());
    assert_eq!(out.dropped_crossing.len(), 1);
    assert_eq!(placed.len(), 1);
}

#[test]
fn breaker_cancels_resting_orders_and_survives_without_invocation() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 1_000_000);
    let mut s = spec(1);
    s.max_drawdown_bps = 1_000;
    w.worm(s, 10, 20, &[place(BID, 1, 5, 1, 0)]).unwrap();
    group(&mut w, &input(1)).unwrap();
    assert_eq!(w.market.book.len(), 1);
    // A 10% loss is at the limit: passes. One atom more trips.
    w.market.accounts.get_mut(&20).unwrap().collateral = 900_000;
    let (out, _) = group(&mut w, &input(2)).unwrap();
    assert!(out.tripped.is_empty());
    w.market.accounts.get_mut(&20).unwrap().collateral = 899_999;
    let (out, placed) = group(&mut w, &input(3)).unwrap();
    assert_eq!(out.tripped, vec![1]);
    assert!(out.admitted.is_empty());
    assert!(placed.is_empty());
    assert!(w.market.book.is_empty());
    assert_eq!(w.bank.worms[&1].header.active, 0);
    assert_eq!(out.active_after, 0);
}

#[test]
fn continuous_fills_between_ticks_update_the_basis() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 10_000_000);
    w.worm(spec(1), 10, 20, &[place(BID, 1, 50, 2, 0)]).unwrap();
    group(&mut w, &input(1)).unwrap();
    // An ordinary taker sells one lot into the worm's bid at its tick 50 (Core B do_limit).
    let at = w.market.book.iter().position(|o| o.account == 20).unwrap();
    w.market.book[at].remaining -= 1;
    let r = w.market.accounts.get_mut(&20).unwrap();
    r.net_lots += 1;
    r.collateral -= 50 * CO_K;
    w.market.accounts.insert(
        30,
        Funded {
            net_lots: -1,
            collateral: 50 * CO_K + 3_000_000,
        },
    );
    group(&mut w, &input(2)).unwrap();
    assert_eq!(w.bank.worms[&1].basis_lots, 1);
    assert_eq!(w.bank.worms[&1].entry_price(), 50 * CO_K);
}

#[test]
fn multiple_ticks_and_a_rewound_bank_agree() {
    let build = || {
        let mut w = World::new();
        w.bank.mark = Some(300);
        for i in 0..6u32 {
            let a = 200 + i;
            w.market.accounts.insert(
                a,
                Funded {
                    net_lots: 0,
                    collateral: 50_000_000,
                },
            );
            w.rest(
                a,
                if i % 2 == 0 { BID } else { ASK },
                if i % 2 == 0 {
                    290 - i as u16
                } else {
                    310 + i as u16
                },
                3,
            );
        }
        for (id, sub) in [(1u64, 20u32), (2, 21), (3, 22)] {
            w.fund(10 + id as u32, 1_000 * MIN);
            w.allocate(sub, 10 + id as u32, 200_000_000);
            let intents = [
                place(BID, 1, 295 + id as u16, 2, 0),
                place(ASK, 2, 312 - id as u16, 2, 0),
                place(BID, 3, 320, 1, 2), // IOC
                place(ASK, 4, 299, 1, 1), // post-only
            ];
            let mut s = spec(id);
            s.tier = if id == 2 { 2 } else { 1 };
            s.stake = 10 * id * MIN;
            w.worm(s, 10 + id as u32, sub, &intents).unwrap();
        }
        w
    };
    let mut a = build();
    let mut results = Vec::new();
    for t in 1..=4 {
        let mut i = input(t);
        i.block_hash = [t as u8; 32];
        // A rewind: a discarded speculative copy runs first, then the real one.
        let mut spec_copy = World {
            bank: a.bank.clone(),
            market: a.market.clone(),
        };
        let s = group(&mut spec_copy, &i).unwrap();
        let r = group(&mut a, &i).unwrap();
        assert_eq!(s, r);
        assert_eq!(manifest::head(&spec_copy.bank), manifest::head(&a.bank));
        assert_eq!(spec_copy.market, a.market);
        results.push(r);
    }
    // Same inputs from a fresh build: same results.
    let mut b = build();
    for (t, r) in (1..=4).zip(results) {
        let mut i = input(t);
        i.block_hash = [t as u8; 32];
        assert_eq!(group(&mut b, &i).unwrap(), r);
    }
    assert_eq!(manifest::head(&a.bank), manifest::head(&b.bank));
}

#[test]
fn a_tick_places_inside_its_event_and_the_next_rows_follow() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 10_000_000);
    // An ordinary bid already rests at 5: the worm's bid at 5 rests behind it.
    w.market.accounts.insert(
        30,
        Funded {
            net_lots: 0,
            collateral: 10_000_000,
        },
    );
    w.market.executed += 1;
    let older = w.market.executed;
    w.market.book.push(CbOrder {
        position: older,
        account: 30,
        side: BID,
        tick: 5,
        remaining: 1,
    });
    w.worm(
        spec(1),
        10,
        20,
        &[place(BID, 1, 5, 1, 0), place(BID, 2, 6, 1, 0)],
    )
    .unwrap();
    let (out, placed) = group(&mut w, &input(1)).unwrap();
    let p = out.position;
    assert_eq!(placed.len(), 2);
    assert_eq!(w.market.executed, p + 2);
    // Both rested in this event, in priority order, at P + 1 and P + 2; the index holds them.
    let mut at: Vec<u64> = placed.iter().map(|x| x.position).collect();
    at.sort_unstable();
    assert_eq!(at, vec![p + 1, p + 2]);
    assert_eq!(w.bank.worms[&1].orders.len(), 2);
    let level: Vec<u64> = {
        let mut v: Vec<_> = w
            .market
            .book
            .iter()
            .filter(|o| o.side == BID && o.tick == 5)
            .map(|o| o.position)
            .collect();
        v.sort_unstable();
        v
    };
    assert_eq!(level[0], older);
    // The manifest after the tick already holds the placed orders: nothing waits for another
    // row (no group to end), and the next tick starts after P + 2.
    let head = manifest::head(&w.bank);
    assert_eq!(
        manifest::encode(&w.bank)[manifest::encode(&w.bank).len() - 8..],
        [0; 8]
    );
    let (next, _) = group(&mut w, &input(p + 3)).unwrap();
    assert_eq!(next.position, p + 3);
    assert_ne!(manifest::head(&w.bank), head);
    // Leaves: one a position, distinct, each binding the tick id and its index.
    let leaves: Vec<_> = (1..=2).map(|j| leaf::placement_leaf(p, j)).collect();
    assert_ne!(leaves[0], leaves[1]);
    assert_ne!(leaf::placement_leaf(p + 1, 1), leaves[1]);
}

#[test]
fn placement_bound_is_eight_intents_per_admissible_worm() {
    assert_eq!(placement_bound(8 * 65_536, 80), 64);
    assert_eq!(placement_bound(8_388_608, 80), 640);
    assert_eq!(placement_bound(65_535, 80), 0);
    assert_eq!(placement_bound(u64::MAX, 3), 24);
}

#[test]
fn coreb_bundle_is_deterministic_and_exercises_every_command() {
    let mut a = Vec::new();
    let n = tensor_worm_vm::coreb::bundle::write_bundle(&mut a).unwrap();
    let mut b = Vec::new();
    tensor_worm_vm::coreb::bundle::write_bundle(&mut b).unwrap();
    assert_eq!(a, b);
    assert_eq!(&a[..8], b"WVMCB001");
    // Walk the stream: every op appears, every tick record parses.
    let mut seen = [0u32; 17];
    let mut at = 16;
    let (mut ticks_ok, mut fills) = (0, 0);
    for _ in 0..n {
        let op = a[at] as usize;
        let len = u32::from_le_bytes(a[at + 4..at + 8].try_into().unwrap()) as usize;
        let e_at = at + 8 + len;
        let elen = u32::from_le_bytes(a[e_at..e_at + 4].try_into().unwrap()) as usize;
        let e = &a[e_at + 4..e_at + 4 + elen];
        assert!(op != 11 && op != 12, "no slot commands since version 2");
        seen[op] += 1;
        if op == 10 && e[0] == 0 {
            ticks_ok += 1;
            // position, admitted, tripped, outcomes (13 bytes each), clearing, fills
            let mut p = 2 + 8;
            for _ in 0..2 {
                let k = u32::from_le_bytes(e[p..p + 4].try_into().unwrap()) as usize;
                p += 4 + 8 * k;
            }
            let k = u32::from_le_bytes(e[p..p + 4].try_into().unwrap()) as usize;
            p += 4 + 13 * k + 2;
            fills += u32::from_le_bytes(e[p..p + 4].try_into().unwrap());
        }
        at = e_at + 4 + elen;
    }
    assert_eq!(at, a.len());
    assert_eq!(&a[8..12], &2u32.to_le_bytes());
    for (op, count) in seen.iter().enumerate().skip(1) {
        assert!(*count > 0 || op == 11 || op == 12, "op {op} unused");
    }
    assert!(
        ticks_ok >= 10 && fills >= 20,
        "ticks {ticks_ok} fills {fills}"
    );
}

#[test]
fn reduce_only_persists_and_is_rechecked_at_the_next_tick() {
    let mut w = World::new();
    w.bank.mark = Some(50);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 10_000_000);
    // The sub-account holds 5 lots long before registering (bought at the mark).
    w.market.accounts.insert(
        20,
        Funded {
            net_lots: 5,
            collateral: 10_000_000 - 5 * 50 * CO_K,
        },
    );
    // Reduce-only asks of 3 lots: the first rests (5 -> 2 projected), the second would take the
    // position past zero with the first still resting (5 - 6 = -1): rejected.
    w.worm(
        spec(1),
        10,
        20,
        &[place(ASK, 1, 60, 3, 4), place(ASK, 2, 61, 3, 4)],
    )
    .unwrap();
    let (out, placed) = group(&mut w, &input(1)).unwrap();
    use Disposition::*;
    let ds: Vec<_> = out.intent_outcomes.iter().map(|o| o.disposition).collect();
    assert_eq!(ds, vec![Accepted, Rejected]);
    assert_eq!(placed.len(), 1);
    assert_eq!(
        w.bank.worms[&1].orders[&1].flags, 4,
        "the flag persists in the ownership index"
    );
    // An ordinary buyer lifts all 3 at the ask's tick between ticks: 2 lots left long.
    let at = w.market.book.iter().position(|o| o.account == 20).unwrap();
    w.market.book.remove(at);
    w.market.accounts.get_mut(&20).unwrap().net_lots -= 3;
    w.market.accounts.get_mut(&20).unwrap().collateral += 3 * 60 * CO_K;
    w.market.accounts.insert(
        30,
        Funded {
            net_lots: 3,
            collateral: 10_000_000,
        },
    );
    // Tick 2: the same two intents against 2 lots long: both would cross zero (2 - 3 < 0).
    let (out, placed) = group(&mut w, &input(2)).unwrap();
    let ds: Vec<_> = out.intent_outcomes.iter().map(|o| o.disposition).collect();
    assert_eq!(ds, vec![Rejected, Rejected]);
    assert!(placed.is_empty());
    assert_eq!(w.bank.worms[&1].basis_lots, 2);
}

#[test]
fn a_crossed_opening_book_refuses_the_tick() {
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 100 * MIN);
    w.allocate(20, 10, 1_000_000);
    w.worm(spec(1), 10, 20, &[place(BID, 1, 5, 1, 0)]).unwrap();
    w.market.accounts.insert(
        30,
        Funded {
            net_lots: 0,
            collateral: 10_000_000,
        },
    );
    w.rest(30, BID, 12, 1);
    w.rest(30, ASK, 11, 1);
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &input(1)),
        Err(TickRefusal::InvalidInput)
    );
}

#[test]
fn withdrawn_stake_waits_for_the_epoch_and_everything_withdrawn_stops_the_worm() {
    use tensor_worm_vm::coreb::{
        registry::Applied,
        wire::{Authority, Control, Operation},
    };
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 2 * MIN);
    w.allocate(20, 10, 10_000_000);
    w.worm(spec(1), 10, 20, &[place(BID, 1, 5, 1, 0)]).unwrap();
    group(&mut w, &input(1)).unwrap();
    assert_eq!(w.market.book.len(), 1);
    let r = w.bank.control(
        10,
        &Control {
            authority: Authority::Root,
            worm_id: 1,
            operation: Operation::StakeDelta {
                magnitude: MIN,
                withdraw: true,
            },
        },
    );
    assert_eq!(
        r,
        Ok(Applied::Unstaked {
            staked: 0,
            unstaking: MIN,
            cancelled: vec![1]
        })
    );
    market::cancel_all(&mut w.market, 20);
    assert_eq!(w.bank.available(10), MIN);
    // Same epoch: nothing due, no active worm: refused. Time going back: refused.
    let mut i = input(2);
    i.time_ms = 3_599_999;
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &i),
        Err(TickRefusal::NoActiveWorms)
    );
    i.time_ms = 0;
    assert_eq!(
        apply_tick(&mut w.bank, &mut w.market, &i),
        Err(TickRefusal::StaleTick)
    );
    // The next epoch: the tick only releases, at its own position.
    let e = w.market.executed;
    i.time_ms = 3_600_000;
    let out = apply_tick(&mut w.bank, &mut w.market, &i).unwrap();
    assert_eq!(out.position, e + 1);
    assert_eq!(w.bank.available(10), 2 * MIN);
    assert_eq!(w.bank.epoch, 1);
}

#[test]
fn three_faults_in_a_row_pause_the_worm() {
    use tensor_worm_vm::coreb::wire::{Authority, Control, Operation, Register, OBJECT_IMAGE};
    let mut w = World::new();
    w.bank.mark = Some(10);
    w.fund(10, 2 * MIN);
    w.allocate(20, 10, 10_000_000);
    let mut s = spec(1);
    s.peak = 10_000_000;
    let img = fixtures::image(&s, 10, &fixtures::faulting(), &[]);
    let head = w.upload(OBJECT_IMAGE, &img, 10);
    let row = w.row(20);
    w.bank
        .register(
            10,
            &Register {
                head,
                sub_account: 20,
            },
            row,
            0,
        )
        .unwrap();
    for t in 1..=2 {
        let (out, _) = group(&mut w, &input(t)).unwrap();
        assert!(out.tripped.is_empty());
        assert_eq!(w.bank.worms[&1].faults, t as u32);
    }
    let (out, _) = group(&mut w, &input(3)).unwrap();
    assert_eq!(out.tripped, vec![1]);
    assert_eq!(w.bank.worms[&1].header.active, 0);
    w.bank
        .control(
            10,
            &Control {
                authority: Authority::Root,
                worm_id: 1,
                operation: Operation::Resume,
            },
        )
        .unwrap();
    assert_eq!(
        (w.bank.worms[&1].header.active, w.bank.worms[&1].faults),
        (1, 0)
    );
}

#[test]
fn quote_levels_per_side_follow_the_stake() {
    for (stake, levels) in [(MIN, 8usize), (2 * MIN, 16), (5 * MIN, 32)] {
        let mut w = World::new();
        w.bank.mark = Some(10);
        w.fund(10, 10 * MIN);
        w.allocate(20, 10, 1_000_000_000);
        // Eight distinct bid prices a tick, four ticks: up to 32 levels offered.
        let mut s = spec(1);
        s.stake = stake;
        let intents: Vec<_> = (0..8u32)
            .map(|k| place(BID, 1 + k, 2 + k as u16, 1, 0))
            .collect();
        w.worm(s, 10, 20, &intents).unwrap();
        group(&mut w, &input(1)).unwrap();
        for t in 2..=4u64 {
            let next: Vec<_> = (0..8u32)
                .map(|k| {
                    place(
                        BID,
                        1 + 8 * (t as u32 - 1) + k,
                        (2 + 8 * (t - 1)) as u16 + k as u16,
                        1,
                        0,
                    )
                })
                .collect();
            let bytes: Vec<u8> = next.iter().flat_map(|x| x.to_bytes()).collect();
            let object = [weights_hash(&bytes).as_slice(), &bytes].concat();
            let head = w.upload(OBJECT_WEIGHTS, &object, 10);
            w.bank
                .control(
                    10,
                    &Control {
                        authority: Authority::Root,
                        worm_id: 1,
                        operation: Operation::UpdateWeights { head },
                    },
                )
                .unwrap();
            group(&mut w, &input(t)).unwrap();
        }
        assert_eq!(w.market.book.len(), levels, "stake {stake}");
    }
}
