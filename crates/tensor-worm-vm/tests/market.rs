mod support;
use support::*;
use tensor_worm_vm::{
    abi::*,
    examples::{self, ReferenceWorm, SCRATCH, STATE, WEIGHTS},
    isa::{Assembler, Op::*},
    tick::*,
    vectors::appendix_program,
};
fn market() -> MarketInput {
    MarketInput {
        market_id: 31,
        tick: 1,
        block_hash: [0; 32],
        oracle_mark_price: 10,
        funding_rate_bps: -35,
        max_tick_compute_units: u64::MAX,
        ..Default::default()
    }
}
fn register(r: &mut Registry, m: &mut MarketInput, h: WormHeader, code: &[u8], weights: &[u8]) {
    r.register(
        m.market_id,
        &image(h, code, weights),
        h.owner_account,
        h.staked_amba,
        h.peak_equity,
    )
    .unwrap();
    m.ledger.insert(
        Account::Worm(h.worm_id),
        WormAccountView {
            collateral: 1000,
            equity: h.peak_equity,
            ..Default::default()
        },
    );
}
fn place(side: Side, id: u32, price: i64, size: i64, flags: u8) -> OrderIntent {
    OrderIntent {
        action: 1,
        side: side as u8,
        client_order_id: id,
        price,
        size,
        flags,
        ..Default::default()
    }
}
fn cancel(id: u64) -> OrderIntent {
    OrderIntent {
        action: 2,
        target_order_id: id,
        ..Default::default()
    }
}
fn program(
    r: &mut Registry,
    m: &mut MarketInput,
    h: WormHeader,
    intents: &[OrderIntent],
    fault: bool,
) {
    let mut a = Assembler::default();
    a.constant(4, STATE)
        .constant(5, 55)
        .store(St8, 4, 5, 0)
        .constant(6, WEIGHTS)
        .constant(7, SCRATCH);
    for index in 0..intents.len() as i32 {
        for word in 0..6 {
            a.load(Ld64, 5, 6, index * 48 + word * 8)
                .store(St64, 7, 5, word * 8);
        }
        a.emit(7);
    }
    if fault {
        a.store(St8, 0, 2, 0);
    }
    let weights: Vec<_> = intents.iter().flat_map(|i| i.to_bytes()).collect();
    register(r, m, h, &a.halt().bytes(), &weights);
}
fn open(
    m: &mut MarketInput,
    account: Account,
    id: u32,
    side: Side,
    price: i64,
    size: i64,
    flags: u8,
) {
    let ordinal = m.book.len() as u64;
    m.ledger.entry(account).or_default().open_orders += 1;
    m.book.push(Order {
        account,
        id: id.into(),
        client_id: id,
        side,
        price,
        size,
        flags,
        priority: Priority::Opening(ordinal),
    });
}
fn hex(h: [u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}
#[test]
fn appendix_hashes_and_odd_merkle_tree() {
    let mut r = Registry::default();
    let mut m = market();
    assert_eq!(
        hex(r.subroot(31)),
        "22d06ce5abc4b01963e35e141303531ec5d7abe976425a3e78d68d3ef7e0faf3"
    );
    for id in [7, 9, 8] {
        register(&mut r, &mut m, header(id), &appendix_program(), &[]);
        let tick = transition(&mut r, &m).unwrap();
        let e = r.get(7).unwrap();
        assert_eq!(e.state(), [255, 0, 0]);
        assert_eq!(tick.executions[&7].return_value, -1);
        assert_eq!(tick.executions[&7].units_used, 8);
        assert_eq!(
            hex(e.header().bytecode_hash),
            "8181bab5a1b08a456b3f8ce3026435aa6fc1f948c7de62fa037c76beb5f6458f"
        );
        assert_eq!(
            hex(e.header().weights_hash),
            "cca3f7cab715710d9e50ff0e711d42864afc20b0452950def26895a81fb6ded3"
        );
        assert_eq!(
            hex(state_leaf(e.header(), e.state())),
            "7eeeedc6d025fb8128537a591e2557fa065c923497302b6b91152b27e638cfcf"
        );
        if id == 7 {
            assert_eq!(
                hex(tick.subroot),
                "d35a8299bb9a0e06480ac0f84e47b369f7592312379c4b1a98feb3efcfdde708"
            );
        }
    }
    assert_eq!(
        hex(r.subroot(31)),
        "d1b00239e9172419c4de8146ea604d2a3acbbc46ecd20b99650c1486f7bed0be"
    );
    assert_eq!(
        hex(tie_key(&[0; 32], 7, 2)),
        "9f23bae31dcf12e846bdfd82fcbc73a681afb69c59e20c4f7d93e3316293cbd4"
    );
}
#[test]
fn registry_binding_and_invalid_tick_atomicity() {
    let mut r = Registry::default();
    let mut m = market();
    let h = header(7);
    let bytes = image(h, &appendix_program(), &[]);
    for (owner, stake, equity) in [
        ([0; 32], 9, 100),
        (h.owner_account, 10, 100),
        (h.owner_account, 9, 101),
    ] {
        assert!(r.register(31, &bytes, owner, stake, equity).is_err());
    }
    register(&mut r, &mut m, h, &appendix_program(), &[]);
    assert!(r.register(32, &bytes, h.owner_account, 9, 100).is_err());
    let old_root = r.subroot(31);
    m.oracle_mark_price = 0;
    assert!(transition(&mut r, &m).is_err());
    assert_eq!(r.subroot(31), old_root);
    m.oracle_mark_price = 1;
    m.ledger.clear();
    assert!(transition(&mut r, &m).is_err());
    assert_eq!(r.subroot(31), old_root);
    m.market_id = 32;
    assert!(transition(&mut r, &m).unwrap().executions.is_empty());
}
#[test]
fn exact_admission_and_full_budget_reservation() {
    for (capacity, ids) in [
        (131072, vec![3, 9]),
        (327680, vec![3, 7]),
        (393216, vec![3, 7, 9]),
        (65535, vec![]),
    ] {
        let mut r = Registry::default();
        let mut m = market();
        m.max_tick_compute_units = capacity;
        for (id, tier, stake) in [(7, 2, 40), (9, 1, 9), (3, 1, 10)] {
            register(
                &mut r,
                &mut m,
                WormHeader {
                    tier,
                    staked_amba: stake,
                    ..header(id)
                },
                &appendix_program(),
                &[],
            );
        }
        let tick = transition(&mut r, &m).unwrap();
        assert_eq!(tick.admitted, ids);
        assert_eq!(tick.executions.len(), ids.len());
        for id in [3, 7, 9] {
            assert_eq!(
                r.get(id).unwrap().state()[0],
                if ids.contains(&id) { 255 } else { 0 }
            );
            assert_eq!(r.get(id).unwrap().header().active, 1);
        }
    }
    let mut r = Registry::default();
    let mut m = market();
    for (id, tier, stake) in [(1, 1, u64::MAX / 4), (2, 2, u64::MAX), (3, 1, u64::MAX)] {
        register(
            &mut r,
            &mut m,
            WormHeader {
                tier,
                staked_amba: stake,
                ..header(id)
            },
            &appendix_program(),
            &[],
        );
    }
    assert_eq!(transition(&mut r, &m).unwrap().admitted, [3, 2, 1]);
}
#[test]
fn breaker_precedes_auction_and_peak_survives_fault() {
    for (equity, capacity, active, peak) in [
        (8750, 0, 1, 10000),
        (8749, 0, 0, 10000),
        (10001, 65536, 1, 10001),
        (i64::MIN, 0, 0, 10000),
    ] {
        let mut r = Registry::default();
        let mut m = market();
        m.max_tick_compute_units = capacity;
        program(
            &mut r,
            &mut m,
            WormHeader {
                peak_equity: 10000,
                ..header(7)
            },
            &[],
            true,
        );
        m.ledger.get_mut(&Account::Worm(7)).unwrap().equity = equity;
        for id in 0..12 {
            open(&mut m, Account::Worm(7), id, Side::Bid, 9, 1, 0);
        }
        let tick = transition(&mut r, &m).unwrap();
        let e = r.get(7).unwrap();
        assert_eq!(
            (e.header().active, e.header().peak_equity, e.state()),
            (active, peak, &[0; 3][..])
        );
        assert_eq!(tick.book.len(), 12 * active as usize);
        if capacity > 0 {
            assert_eq!(tick.executions[&7].status, Status::MemRo);
        } else {
            assert!(tick.executions.is_empty());
        }
        if active == 0 {
            assert_eq!(tick.subroot, Registry::default().subroot(31));
        }
    }
}
#[test]
fn projected_notional_and_commit_after_rejected_order() {
    for (size, fault, accepted) in [(3, false, true), (4, false, false), (3, true, false)] {
        let mut r = Registry::default();
        let mut m = market();
        program(
            &mut r,
            &mut m,
            WormHeader {
                max_position_notional: 96,
                ..header(7)
            },
            &[place(Side::Bid, 2, 12, size, 0)],
            fault,
        );
        m.ledger.get_mut(&Account::Worm(7)).unwrap().position_lots = 2;
        open(&mut m, Account::Worm(7), 1, Side::Bid, 11, 3, 0);
        open(&mut m, Account::Worm(7), 3, Side::Ask, 18, 3, 0);
        let tick = transition(&mut r, &m).unwrap();
        let e = r.get(7).unwrap();
        assert_eq!(tick.book.len(), 2 + usize::from(accepted));
        assert_eq!(e.state(), [if fault { 0 } else { 55 }, 0, 0]);
        let leaf = state_leaf(e.header(), e.state());
        let expected = tensor_worm_vm::hash(&[
            b"amoeba/tensor/worm-root/v2",
            &[2],
            &1u64.to_le_bytes(),
            &leaf,
        ]);
        assert_eq!(tick.subroot, expected);
    }
}
#[test]
fn appendix_uniform_clearing_and_replay() {
    let mut r = Registry::default();
    let mut m = market();
    for id in [3, 2, 1] {
        let i = if id == 3 {
            place(Side::Ask, 5, 9, 4, 0)
        } else {
            place(Side::Bid, 5, 12, 3, 0)
        };
        program(&mut r, &mut m, header(id), &[i], false);
    }
    let replay = transition(&mut r.clone(), &m).unwrap();
    let tick = transition(&mut r, &m).unwrap();
    assert_eq!(replay, tick);
    assert_eq!(tie_key(&[0; 32], 1, 0)[0], 0x7e);
    assert_eq!(tie_key(&[0; 32], 2, 0)[0], 0xeb);
    assert_eq!(tick.clearing_price, Some(10));
    assert_eq!(
        tick.fills
            .iter()
            .map(|f| (f.buyer, f.seller, f.trade.size, f.trade.price))
            .collect::<Vec<_>>(),
        [
            (Account::Worm(1), Account::Worm(3), 3, 10),
            (Account::Worm(2), Account::Worm(3), 1, 10)
        ]
    );
    assert_eq!(
        (
            tick.book.len(),
            tick.book[0].account,
            tick.book[0].price,
            tick.book[0].size
        ),
        (1, Account::Worm(2), 12, 2)
    );
    assert_eq!(
        (tick.trades[0].side, tick.trades[0].size),
        (Side::Bid as u8, 1)
    );
}
#[test]
fn snapshot_full_book_depth_and_wide_arithmetic() {
    let mut m = market();
    let owner = Account::Ordinary([0; 32]);
    for i in 1..=17 {
        open(&mut m, owner, i, Side::Bid, i64::from(i), 2, 0);
    }
    open(&mut m, owner, 18, Side::Bid, 17, 1, 0);
    open(&mut m, owner, 19, Side::Ask, 20, 3, 0);
    let s = m.snapshot().unwrap();
    assert_eq!(
        (
            s.bid_levels,
            s.ask_levels,
            s.bids[0].size,
            s.bids[0].order_count,
            s.bids[15].price
        ),
        (16, 1, 3, 2, 2)
    );
    assert_eq!(
        (s.mid_price, s.spread, s.imbalance_q16),
        (18, 3, 65536 * 30 / 36)
    );
    let mut r = Registry::default();
    assert!(transition(&mut r, &m).unwrap().fills.is_empty());
    m.book[0].price = i64::MAX - 1;
    m.book.last_mut().unwrap().price = i64::MAX;
    assert_eq!(m.snapshot().unwrap().mid_price, i64::MAX - 1);
    m.book[0].price = 17;
    m.book[0].size = i64::MAX;
    assert!(m.snapshot().is_err());
    // Move the overflowing level below sixteen better bids.
    m.book[0].price = 1;
    for price in [1, 18] {
        open(&mut m, owner, 20 + price, Side::Bid, price.into(), 1, 0);
    }
    assert!(m.snapshot().is_err());
}
#[test]
fn rejection_is_local_and_modify_is_atomic() {
    let mut r = Registry::default();
    let mut m = market();
    let wrong = OrderIntent {
        action: 3,
        target_order_id: 1,
        ..place(Side::Ask, 1, 12, 1, 0)
    };
    let too_large = OrderIntent {
        action: 3,
        target_order_id: 1,
        ..place(Side::Bid, 1, 10, 11, 0)
    };
    let malformed = OrderIntent {
        reserved_tail: [9; 8],
        ..cancel(1)
    };
    program(
        &mut r,
        &mut m,
        WormHeader {
            max_position_notional: 100,
            ..header(7)
        },
        &[
            wrong,
            too_large,
            malformed,
            place(Side::Bid, 1, 10, 1, 0),
            cancel(4096),
            place(Side::Ask, 2, 12, 1, 3),
            OrderIntent {
                action: 3,
                target_order_id: 2,
                ..place(Side::Ask, 2, 12, 1, 0)
            },
            place(Side::Ask, 3, 12, 1, 0),
        ],
        false,
    );
    open(&mut m, Account::Worm(7), 1, Side::Bid, 9, 10, 0);
    let tick = transition(&mut r, &m).unwrap();
    assert_eq!(tick.executions[&7].intents.len(), 8);
    assert_eq!(tick.book.len(), 2);
    assert_eq!(
        (tick.book[0].id, tick.book[0].size, tick.book[0].price),
        (1, 10, 9)
    );
    assert_eq!(tick.book[1].id, 3);
}
#[test]
fn staged_cancel_reuse_and_modify_priority() {
    let mut r = Registry::default();
    let mut m = market();
    let modify = OrderIntent {
        action: 3,
        target_order_id: 4,
        ..place(Side::Bid, 4, 10, 3, POST_ONLY)
    };
    program(
        &mut r,
        &mut m,
        WormHeader {
            max_position_notional: 80,
            ..header(7)
        },
        &[
            place(Side::Bid, 5, 10, 5, IOC),
            cancel(5),
            place(Side::Ask, 5, 12, 2, 0),
            modify,
        ],
        false,
    );
    open(&mut m, Account::Worm(7), 4, Side::Bid, 10, 3, 0);
    open(&mut m, Account::Ordinary([6; 32]), 77, Side::Bid, 10, 2, 0);
    let tick = transition(&mut r, &m).unwrap();
    assert_eq!(tick.book.len(), 3);
    assert_eq!(tick.book[0].id, 77);
    let order = tick.book.iter().find(|o| o.id == 4).unwrap();
    assert_eq!((order.flags, order.size), (POST_ONLY, 3));
    assert!(tick.book.iter().any(|o| o.id == 5 && o.side == Side::Ask));
}

#[test]
fn self_cross_uses_age_across_prices_and_zero_volume_discards_cancels() {
    let owner = Account::Ordinary([1; 32]);
    for third in [false, true] {
        let mut m = market();
        let mut r = Registry::default();
        open(&mut m, owner, 1, Side::Ask, 8, 1, 0);
        open(&mut m, owner, 2, Side::Bid, 12, 1, 0);
        if third {
            open(&mut m, Account::Ordinary([2; 32]), 3, Side::Bid, 11, 1, 0);
        }
        let tick = transition(&mut r, &m).unwrap();
        if third {
            assert_eq!(tick.clearing_price, Some(10));
            assert!(tick.book.is_empty());
            assert_eq!(tick.fills[0].bid_id, 3);
        } else {
            assert_eq!(tick.clearing_price, None);
            assert_eq!(tick.book, m.book);
        }
    }
}
#[test]
fn reduce_only_clips_to_current_position_and_regular_fills_respect_i64_limits() {
    let (bid, ask) = (Account::Ordinary([1; 32]), Account::Ordinary([2; 32]));
    for (buyer, seller, bflags, aflags, volume) in [
        (-2, 3, REDUCE_ONLY, REDUCE_ONLY, 2),
        (i64::MAX - 1, i64::MIN + 3, 0, 0, 1),
        (0, i64::MIN + 1, 0, 0, 1),
        (i64::MAX, 0, 0, 0, 0),
        (0, i64::MIN, 0, 0, 0),
        (1, 3, REDUCE_ONLY, 0, 0),
        (0, -1, 0, REDUCE_ONLY, 0),
    ] {
        let mut m = market();
        let mut r = Registry::default();
        open(&mut m, bid, 0, Side::Bid, 10, 5, bflags);
        open(&mut m, ask, 0, Side::Ask, 10, 5, aflags);
        m.ledger.get_mut(&bid).unwrap().position_lots = buyer;
        m.ledger.get_mut(&ask).unwrap().position_lots = seller;
        let t = transition(&mut r, &m).unwrap();
        assert_eq!(t.fills.iter().map(|f| f.trade.size).sum::<i64>(), volume);
        assert_eq!(
            (t.positions[&bid], t.positions[&ask]),
            (buyer + volume, seller - volume)
        );
        if volume == 0 {
            assert_eq!(t.book, m.book);
        }
    }
}
#[test]
fn reduce_only_projected_position_and_literal_zero_limit() {
    for (pos, side, size, cap, accepted) in [
        (-2, Side::Bid, 2, 0, true),
        (-2, Side::Bid, 1, 0, false),
        (-2, Side::Bid, 3, 10, false),
        (2, Side::Ask, 2, 0, true),
        (2, Side::Ask, 3, 10, false),
        (0, Side::Ask, 1, 100, false),
        (i64::MIN, Side::Bid, i64::MAX, 10, true),
    ] {
        let mut m = market();
        let mut r = Registry::default();
        program(
            &mut r,
            &mut m,
            WormHeader {
                max_position_notional: cap,
                ..header(1)
            },
            &[place(side, 1, 9, size, REDUCE_ONLY)],
            false,
        );
        let view = m.ledger.get_mut(&Account::Worm(1)).unwrap();
        view.position_lots = pos;
        view.collateral = 0;
        assert_eq!(
            transition(&mut r, &m).unwrap().book.len(),
            usize::from(accepted)
        );
    }
}
#[test]
fn ioc_and_deferred_post_only_sequence() {
    let mut m = market();
    let mut r = Registry::default();
    program(
        &mut r,
        &mut m,
        header(1),
        &[place(Side::Bid, 1, 12, 3, POST_ONLY)],
        false,
    );
    program(
        &mut r,
        &mut m,
        header(2),
        &[place(Side::Ask, 1, 9, 2, POST_ONLY)],
        false,
    );
    program(
        &mut r,
        &mut m,
        header(3),
        &[place(Side::Ask, 1, 7, 5, IOC)],
        false,
    );
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(t.clearing_price, None);
    assert!(t.fills.is_empty());
    assert_eq!(t.book.len(), 1);
    assert_eq!((t.book[0].account, t.book[0].size), (Account::Worm(1), 3));
    // On the following tick this post-only bid is opening liquidity.
    m.book = t.book;
    m.ledger.get_mut(&Account::Worm(1)).unwrap().open_orders = 1;
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(
        (t.clearing_price, t.fills.len(), t.fills[0].trade.size),
        (Some(10), 1, 3)
    );
    assert!(t.book.iter().all(|o| o.flags & IOC == 0));
}
#[test]
fn index_counts_none_and_rejections_and_residuals_get_global_ordinals() {
    let mut m = market();
    let mut r = Registry::default();
    program(
        &mut r,
        &mut m,
        header(1),
        &[
            OrderIntent::default(),
            cancel(999),
            place(Side::Bid, 1, 8, 1, 0),
        ],
        false,
    );
    program(
        &mut r,
        &mut m,
        header(2),
        &[place(Side::Ask, 2, 12, 1, 0)],
        false,
    );
    let tick = transition(&mut r, &m).unwrap();
    let first = if tie_key(&[0; 32], 1, 2) < tie_key(&[0; 32], 2, 0) {
        1
    } else {
        2
    };
    assert_eq!(tick.book[0].account, Account::Worm(first));
    for (i, o) in tick.book.iter().enumerate() {
        assert_eq!(o.priority, Priority::Opening(i as u64));
    }
}
#[test]
fn rejected_modify_preserves_fifo_successful_modify_rejoins_the_queue() {
    let mut r = Registry::default();
    let mut m = market();
    let modify = OrderIntent {
        action: 3,
        target_order_id: 1,
        ..place(Side::Bid, 1, 10, 1, 0)
    };
    program(&mut r, &mut m, header(1), &[modify], false);
    open(&mut m, Account::Worm(1), 1, Side::Bid, 10, 1, 0);
    open(&mut m, Account::Ordinary([1; 32]), 1, Side::Bid, 10, 1, 0);
    open(&mut m, Account::Ordinary([2; 32]), 2, Side::Ask, 9, 1, 0);
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(t.fills[0].buyer, Account::Ordinary([1; 32]));
    assert_eq!(t.book[0].account, Account::Worm(1));
}
#[test]
fn breakers_do_not_change_context_seen_by_admitted_worms() {
    let mut r = Registry::default();
    let mut m = market();
    register(&mut r, &mut m, header(1), &appendix_program(), &[]);
    let mut a = Assembler::default();
    a.load(Ld64, 0, 0, 112).halt();
    register(&mut r, &mut m, header(2), &a.bytes(), &[]);
    open(&mut m, Account::Worm(1), 1, Side::Bid, 73, 2, 0);
    m.ledger.get_mut(&Account::Worm(1)).unwrap().equity = 0;
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(t.admitted, [2]);
    assert!(t.book.is_empty());
    assert_eq!(t.executions[&2].return_value, 73);
}

fn start_example(example: ReferenceWorm) -> (Registry, MarketInput) {
    let mut m = market();
    m.oracle_mark_price = 100;
    let mut r = Registry::default();
    register(
        &mut r,
        &mut m,
        WormHeader {
            state_len: example.state_len as u32,
            ..header(7)
        },
        &example.program.bytes(),
        &example.weights,
    );
    (r, m)
}
fn advance(m: &mut MarketInput, t: &TickResult) {
    m.tick += 1;
    m.book.clone_from(&t.book);
    m.trades = t.trades;
    for (id, a) in &mut m.ledger {
        a.position_lots = t.positions[id];
        a.open_orders = m.book.iter().filter(|o| o.account == *id).count() as u32;
    }
}
fn prices(t: &TickResult) -> Vec<i64> {
    t.executions[&7]
        .intents
        .iter()
        .filter(|i| i.action == 1)
        .map(|i| i.price)
        .collect()
}
#[test]
fn ema_persists_across_ticks_and_leans_inventory() {
    let (mut r, mut m) = start_example(examples::ema());
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(prices(&t), [99, 101]);
    advance(&mut m, &t);
    // Ordinary market events remove the two prior orders before the next mark.
    m.book.clear();
    m.ledger.get_mut(&Account::Worm(7)).unwrap().open_orders = 0;
    m.oracle_mark_price = 120;
    m.ledger.get_mut(&Account::Worm(7)).unwrap().position_lots = 2;
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(prices(&t), [102, 104]);
    assert_eq!(r.get(7).unwrap().state(), 105i64.to_le_bytes());
    advance(&mut m, &t);
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(t.book.len(), 2);
    assert_eq!(prices(&t), [102, 104]);
    assert_eq!(&t.executions[&7].intents[..2], &[cancel(1), cancel(2)]);
}
#[test]
fn mlp_moves_quotes_with_displayed_imbalance() {
    let (mut r, mut m) = start_example(examples::mlp());
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(prices(&t), [99, 101]);
    advance(&mut m, &t);
    open(&mut m, Account::Ordinary([5; 32]), 7, Side::Bid, 99, 100, 0);
    let t = transition(&mut r, &m).unwrap();
    let bullish = prices(&t);
    assert!(bullish[0] > 99);
    assert_eq!(bullish[1] - bullish[0], 2);
    advance(&mut m, &t);
    m.book.clear();
    for view in m.ledger.values_mut() {
        view.open_orders = 0;
    }
    open(
        &mut m,
        Account::Ordinary([5; 32]),
        8,
        Side::Ask,
        101,
        100,
        0,
    );
    let t = transition(&mut r, &m).unwrap();
    assert!(prices(&t)[1] < 101);
}
#[test]
fn gbdt_changes_side_and_cancels_on_neutral_flow() {
    let (mut r, mut m) = start_example(examples::gbdt());
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(prices(&t), [101]);
    advance(&mut m, &t);
    open(&mut m, Account::Ordinary([1; 32]), 3, Side::Bid, 99, 10, 0);
    m.trades[0] = TradeEntry {
        price: 99,
        size: 2,
        side: 0,
        ..Default::default()
    };
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(prices(&t), [99]);
    assert_eq!(
        t.book
            .iter()
            .filter(|o| o.account == Account::Worm(7))
            .count(),
        1
    );
    advance(&mut m, &t);
    m.trades[0].side = 1;
    let t = transition(&mut r, &m).unwrap();
    assert!(prices(&t).is_empty());
    assert!(t.book.iter().all(|o| o.account != Account::Worm(7)));
}

#[test]
fn resume_from_committed_parent_and_pre_tick_stake_change() {
    let mut r = Registry::default();
    let mut m = market();
    for id in [1, 2] {
        register(&mut r, &mut m, header(id), &appendix_program(), &[]);
    }
    let t = transition(&mut r, &m).unwrap();
    let mut restored = Registry::default();
    for id in [2, 1] {
        let e = r.get(id).unwrap();
        let bytes = image(*e.header(), &appendix_program(), &[]);
        assert!(restored.restore(31, &bytes, &[0]).is_err());
        restored.restore(31, &bytes, e.state()).unwrap();
    }
    assert_eq!(restored.subroot(31), t.subroot);
    // The enclosing registry supplies the header after its ordered stake transfer.
    let mut updated = Registry::default();
    for id in [1, 2] {
        let e = restored.get(id).unwrap();
        let h = WormHeader {
            staked_amba: id,
            ..*e.header()
        };
        updated
            .restore(31, &image(h, &appendix_program(), &[]), e.state())
            .unwrap();
    }
    m.max_tick_compute_units = 65536;
    let t = transition(&mut updated, &m).unwrap();
    assert_eq!(t.admitted, [2]);
    assert_eq!(updated.get(1).unwrap().state(), [255, 0, 0]);
}

#[test]
fn clearing_maximizes_volume_before_distance_and_uses_complete_depth() {
    let mut m = market();
    let mut r = Registry::default();
    let (bidder, seller) = (Account::Ordinary([0; 32]), Account::Ordinary([1; 32]));
    m.oracle_mark_price = 18;
    for price in 1..=17 {
        open(&mut m, bidder, price, Side::Bid, price.into(), 1, 0);
    }
    open(&mut m, seller, 0, Side::Ask, 1, 17, 0);
    assert_eq!(m.snapshot().unwrap().bids[15].price, 2);
    let t = transition(&mut r, &m).unwrap();
    assert_eq!(t.clearing_price, Some(1));
    assert_eq!(t.fills.len(), 17);
    assert!(t.book.is_empty());
    assert_eq!(t.positions[&bidder], 17);
    assert!(t.fills.iter().all(|f| f.trade.price == 1));
    assert!(t
        .fills
        .windows(2)
        .all(|pair| pair[0].bid_id > pair[1].bid_id));
}

#[test]
fn aggregate_level_limit_survives_staging_and_the_next_tick() {
    for side in [Side::Bid, Side::Ask] {
        let mut m = market();
        let mut r = Registry::default();
        let ordinary = Account::Ordinary([1; 32]);
        program(
            &mut r,
            &mut m,
            header(1),
            &[place(side, 1, 10, 2, POST_ONLY)],
            false,
        );
        let modify = |size| OrderIntent {
            action: Action::Modify as u8,
            target_order_id: 2,
            ..place(side, 2, 10, size, POST_ONLY)
        };
        program(
            &mut r,
            &mut m,
            header(2),
            &[modify(1), modify(2), place(side, 3, 10, 1, 0)],
            false,
        );
        open(&mut m, ordinary, 0, side, 10, i64::MAX - 3, 0);
        open(&mut m, Account::Worm(2), 2, side, 10, 1, 0);
        let first = transition(&mut r, &m).unwrap();
        assert_eq!(first.book.len(), 3);
        let replacement = first
            .book
            .iter()
            .find(|o| o.account == Account::Worm(2))
            .unwrap();
        assert_eq!(
            (replacement.id, replacement.size, replacement.flags),
            (2, 1, POST_ONLY)
        );
        advance(&mut m, &first);
        let snapshot = m.snapshot().unwrap();
        let level = match side {
            Side::Bid => snapshot.bids[0],
            Side::Ask => snapshot.asks[0],
        };
        assert_eq!((level.size, level.order_count), (i64::MAX, 3));
        m.max_tick_compute_units = 0;
        assert_eq!(transition(&mut r, &m).unwrap().book, first.book);
    }
}

#[test]
fn only_funded_constant_bid_can_set_price_and_win_a_fill() {
    let mut m = market();
    let mut r = Registry::default();
    let bid = place(Side::Bid, 1, 12, 1, 0);
    for id in [1, 2] {
        program(&mut r, &mut m, header(id), &[bid], false);
    }
    let seller = Account::Ordinary([9; 32]);
    open(&mut m, seller, 1, Side::Ask, 9, 1, 0);
    open(&mut m, seller, 2, Side::Ask, 12, 1, 0);
    m.ledger.get_mut(&Account::Worm(2)).unwrap().collateral = 12;
    // Worm 1 wins the priority tie whenever it can afford the same bid.
    for (collateral, price, buyers) in [(11, 10, vec![2]), (12, 12, vec![1, 2])] {
        m.ledger.get_mut(&Account::Worm(1)).unwrap().collateral = collateral;
        let tick = transition(&mut r.clone(), &m).unwrap();
        for id in [1, 2] {
            assert_eq!(tick.executions[&id].intents, [bid]);
        }
        assert_eq!(tick.clearing_price, Some(price));
        assert_eq!(
            tick.fills.iter().map(|f| f.buyer).collect::<Vec<_>>(),
            buyers.into_iter().map(Account::Worm).collect::<Vec<_>>()
        );
        assert!(tick.book.iter().all(|o| o.account == seller));
    }
}

#[test]
fn margin_checks_use_projected_exposure_and_allow_reductions() {
    for (position, size, collateral, bps, accepted) in [
        (0, 3, 1, 333, true), // 30 * 333 <= 1 * 10_000
        (0, 3, 1, 334, false),
        (-3, 4, 0, 1, false), // smaller magnitude, but flips from short to long
        (-3, 3, -1, 10_000, true),
        (-3, 1, 0, 10_000, true),
        (1, 2, 2, 1000, false), // margin covers the entire resulting position
    ] {
        let mut m = market();
        let mut r = Registry::default();
        m.initial_margin_bps = bps;
        program(
            &mut r,
            &mut m,
            header(1),
            &[place(Side::Bid, 1, 9, size, 0)],
            false,
        );
        let account = m.ledger.get_mut(&Account::Worm(1)).unwrap();
        account.collateral = collateral;
        account.position_lots = position;
        assert_eq!(
            transition(&mut r, &m).unwrap().book.len(),
            usize::from(accepted)
        );
    }
}

#[test]
fn underfunded_modify_preserves_opening_priority_and_invalid_margin_is_atomic() {
    let mut r = Registry::default();
    let mut m = market();
    let modify = OrderIntent {
        action: Action::Modify as u8,
        target_order_id: 1,
        ..place(Side::Bid, 1, 11, 2, 0)
    };
    program(&mut r, &mut m, header(1), &[modify], false);
    m.ledger.get_mut(&Account::Worm(1)).unwrap().collateral = 20;
    open(&mut m, Account::Worm(1), 1, Side::Bid, 10, 2, 0);
    open(&mut m, Account::Ordinary([1; 32]), 2, Side::Bid, 10, 1, 0);
    let old_root = r.subroot(m.market_id);
    for bps in [0, 10_001] {
        m.initial_margin_bps = bps;
        assert!(transition(&mut r, &m).is_err());
        assert_eq!(r.subroot(m.market_id), old_root);
    }
    m.initial_margin_bps = 10_000;
    assert_eq!(transition(&mut r, &m).unwrap().book, m.book);
}

#[test]
fn outcomes_preserve_emission_order_through_deferred_clearing() {
    use Disposition::*;
    let mut m = market();
    let mut r = Registry::default();
    open(&mut m, Account::Ordinary([1; 32]), 1, Side::Ask, 10, 1, 0);
    program(
        &mut r,
        &mut m,
        header(2),
        &[place(Side::Bid, 1, 8, 1, POST_ONLY)],
        false,
    );
    program(
        &mut r,
        &mut m,
        header(1),
        &[
            cancel(99),
            OrderIntent::default(),
            place(Side::Bid, 1, 10, 1, POST_ONLY),
        ],
        false,
    );
    let result = transition(&mut r, &m).unwrap();
    let outcomes: Vec<_> = result
        .intent_outcomes
        .iter()
        .map(|o| (o.worm_id, o.intent_idx, o.disposition))
        .collect();
    assert_eq!(
        outcomes,
        [
            (1, 0, Rejected),
            (1, 1, Accepted),
            (1, 2, DeferredPostOnlyDropped),
            (2, 0, DeferredPostOnlyInserted),
        ]
    );
}
