//! Slice 1 evidence on the reference: bad parts, wrong or rotated owner, too little stake
//! and bad code leave funds and the registry untouched; controls; escrow conservation;
//! the manifest moves exactly with applied requests.
use tensor_worm_vm::{
    abi::weights_hash,
    coreb::{
        fixtures::{self, World, CHAIN, MARKET, MIN},
        manifest,
        market::{self, place},
        registry::{
            blob_charge, Storage, AMBA, BLOB_MIN_CHARGE, MARKET_STORAGE, OWNER_BLOB_BYTES,
            OWNER_PARTS, STATE_ARENA_BYTES, TERM_BLOB_BYTES, USDC,
        },
        registry::{owner_id, Applied, Refusal},
        staging::Incomplete,
        wire::{self, Authority, Control, Operation, Register, OBJECT_IMAGE, OBJECT_WEIGHTS},
    },
};

const OWNER: u32 = 10;
const SUB: u32 = 20;

fn world() -> World {
    let mut w = World::new();
    w.fund(OWNER, 100 * MIN);
    w.fund(11, 50 * MIN);
    w.allocate(SUB, OWNER, 5_000_000);
    w.allocate(21, OWNER, 5_000_000);
    w.allocate(22, 11, 5_000_000);
    w.bank.mark = Some(100);
    w
}
fn spec(id: u64) -> fixtures::Spec {
    let mut s = fixtures::Spec::new(id);
    s.peak = 5_000_000;
    s
}
fn staged_image(w: &mut World, s: &fixtures::Spec, owner: u32) -> ([u8; 32], Vec<u8>) {
    let (code, weights) = fixtures::emitter(&[place(0, 1, 50, 1, 0)], true);
    let img = fixtures::image(s, owner, &code, &weights);
    (w.upload(OBJECT_IMAGE, &img, owner), img)
}
/// Assert a refusal changes nothing a manifest binds.
fn refused(w: &mut World, signer: u32, body: Register, why: Refusal) {
    let before = manifest::head(&w.bank);
    let total = w.bank.amba_total();
    let row = w.row(body.sub_account);
    assert_eq!(w.bank.register(signer, &body, row, 0), Err(why));
    assert_eq!(manifest::head(&w.bank), before, "{why:?} changed the bank");
    assert_eq!(w.bank.amba_total(), total);
}

#[test]
fn register_escrows_stake_and_consumes_parts() {
    let mut w = world();
    let s = spec(7);
    let (head, img) = staged_image(&mut w, &s, OWNER);
    let parts = wire::part_count(img.len());
    assert_eq!(w.bank.staging.len(), parts);
    let total = w.bank.amba_total();
    let row = w.row(SUB);
    let r = w.bank.register(
        OWNER,
        &Register {
            head,
            sub_account: SUB,
        },
        row,
        0,
    );
    assert_eq!(r, Ok(Applied::Registered { worm_id: 7, parts }));
    assert_eq!(w.bank.available(OWNER), 99 * MIN);
    assert_eq!(w.bank.worms[&7].header.staked_amba, MIN);
    assert_eq!(w.bank.amba_total(), total);
    assert!(w.bank.staging.is_empty());
    assert!(w.bank.is_bound(SUB));
    assert_eq!(w.bank.worms[&7].state, vec![0; 8]);
}

#[test]
fn refusals_leave_funds_and_registry_untouched() {
    let mut w = world();
    // Missing part: stage all but one.
    let s = spec(7);
    let (code, weights) = fixtures::emitter(&[place(0, 1, 50, 1, 0)], true);
    let big_weights: Vec<u8> = (0..3000).map(|i| i as u8).collect();
    let img = fixtures::image(&s, OWNER, &code, &[weights.clone(), big_weights].concat());
    let ps = fixtures::parts(OBJECT_IMAGE, &img, OWNER);
    for (i, p) in ps.iter().enumerate() {
        if i != 1 {
            w.bank
                .upload(wire::parse_part(&p.to_bytes()).unwrap())
                .unwrap();
        }
    }
    let body = Register {
        head: ps[0].id(),
        sub_account: SUB,
    };
    refused(
        &mut w,
        OWNER,
        body,
        Refusal::Incomplete(Incomplete::MissingPart),
    );
    // Conflicting bytes for part 1 (another id): still missing.
    let mut evil = ps[1].clone();
    evil.body[100] ^= 0xff;
    w.bank
        .upload(wire::parse_part(&evil.to_bytes()).unwrap())
        .unwrap();
    refused(
        &mut w,
        OWNER,
        body,
        Refusal::Incomplete(Incomplete::MissingPart),
    );

    // Wrong owner: another account names this owner's parts, or its own allocation.
    w.bank
        .upload(wire::parse_part(&ps[1].to_bytes()).unwrap())
        .unwrap();
    refused(
        &mut w,
        11,
        Register {
            head: ps[0].id(),
            sub_account: 22,
        },
        Refusal::Incomplete(Incomplete::WrongOwner),
    );
    // Parts staged by 11 for an image naming OWNER as its owner.
    let (h11, _) = staged_image(&mut w, &spec(8), OWNER.wrapping_add(0));
    let _ = h11;
    let foreign = fixtures::image(&spec(9), OWNER, &code, &weights);
    let h = w.upload(OBJECT_IMAGE, &foreign, 11);
    refused(
        &mut w,
        11,
        Register {
            head: h,
            sub_account: 22,
        },
        Refusal::WrongOwner,
    );
    // A sub-account not allocated to the signer.
    refused(
        &mut w,
        OWNER,
        Register {
            head: ps[0].id(),
            sub_account: 22,
        },
        Refusal::NotAllocated,
    );
    // Too little stake.
    let mut rich = spec(10);
    rich.stake = 100 * MIN + 1;
    let (h, _) = staged_image(&mut w, &rich, OWNER);
    refused(
        &mut w,
        OWNER,
        Register {
            head: h,
            sub_account: SUB,
        },
        Refusal::InsufficientStake,
    );
    // Bad code: a final word other than HALT (hashes correct).
    let bad = [0x11u8, 0x10, 0, 0, 0, 0, 0, 0];
    let img = fixtures::image(&spec(11), OWNER, &bad, &[]);
    let h = w.upload(OBJECT_IMAGE, &img, OWNER);
    refused(
        &mut w,
        OWNER,
        Register {
            head: h,
            sub_account: SUB,
        },
        Refusal::BadImage,
    );
    // A hash that does not match the code.
    let mut img = fixtures::image(&spec(12), OWNER, &code, &weights);
    img[48] ^= 1;
    let h = w.upload(OBJECT_IMAGE, &img, OWNER);
    refused(
        &mut w,
        OWNER,
        Register {
            head: h,
            sub_account: SUB,
        },
        Refusal::BadImage,
    );
    // Peak that is not the sub-account's opening equity.
    let mut s = spec(13);
    s.peak += 1;
    let (h, _) = staged_image(&mut w, &s, OWNER);
    refused(
        &mut w,
        OWNER,
        Register {
            head: h,
            sub_account: SUB,
        },
        Refusal::EquityMismatch,
    );
    // Nothing above registered anything; the good image still does.
    assert!(w.bank.worms.is_empty());
    let row = w.row(SUB);
    assert!(w.bank.register(OWNER, &body, row, 0).is_ok());
    // A duplicate id and a bound sub-account.
    let (h, _) = staged_image(&mut w, &spec(7), OWNER);
    refused(
        &mut w,
        OWNER,
        Register {
            head: h,
            sub_account: 21,
        },
        Refusal::DuplicateWorm,
    );
    let (h, _) = staged_image(&mut w, &spec(14), OWNER);
    refused(
        &mut w,
        OWNER,
        Register {
            head: h,
            sub_account: SUB,
        },
        Refusal::SubAccountBound,
    );
}

#[test]
fn owner_binding_is_by_slot_across_root_rotation() {
    // A root change (ROOT_CHANGE) keeps the account slot: owner_id and the registry's
    // owner do not move, so the new root controls the worm. The old root's signature is
    // refused by the enclosing authentication (BAD_SIGNATURE) before this layer runs.
    let mut w = world();
    let (head, _) = staged_image(&mut w, &spec(7), OWNER);
    let row = w.row(SUB);
    w.bank
        .register(
            OWNER,
            &Register {
                head,
                sub_account: SUB,
            },
            row,
            0,
        )
        .unwrap();
    assert_eq!(
        w.bank.worms[&7].header.owner_account,
        owner_id(&CHAIN, MARKET, OWNER)
    );
    let pause = Control {
        authority: Authority::Root,
        worm_id: 7,
        operation: Operation::Pause,
    };
    let before = manifest::head(&w.bank);
    assert_eq!(w.bank.control(11, &pause), Err(Refusal::WrongOwner));
    assert_eq!(manifest::head(&w.bank), before);
    assert!(w.bank.control(OWNER, &pause).is_ok());
}

#[test]
fn controls_pause_resume_weights_limits_stake() {
    let mut w = world();
    let (head, _) = staged_image(&mut w, &spec(7), OWNER);
    let row = w.row(SUB);
    w.bank
        .register(
            OWNER,
            &Register {
                head,
                sub_account: SUB,
            },
            row,
            0,
        )
        .unwrap();
    let total = w.bank.amba_total();
    let c = |authority, operation| Control {
        authority,
        worm_id: 7,
        operation,
    };
    // Hot pause.
    assert_eq!(
        w.bank.control(OWNER, &c(Authority::Hot, Operation::Pause)),
        Ok(Applied::Paused { cancelled: vec![] })
    );
    assert_eq!(w.bank.worms[&7].header.active, 0);
    assert_eq!(w.bank.active_count(), 0);
    // Hot resume is refused (parse refuses it on the wire too).
    assert_eq!(
        w.bank.control(OWNER, &c(Authority::Hot, Operation::Resume)),
        Err(Refusal::Malformed)
    );
    assert_eq!(
        w.bank
            .control(OWNER, &c(Authority::Root, Operation::Resume)),
        Ok(Applied::Resumed)
    );
    assert_eq!(w.bank.worms[&7].header.active, 1);
    // Limits.
    assert_eq!(
        w.bank.control(
            OWNER,
            &c(
                Authority::Root,
                Operation::UpdateLimits {
                    max_position_notional: 77,
                    max_drawdown_bps: 10_001
                }
            )
        ),
        Err(Refusal::BadLimits)
    );
    assert_eq!(
        w.bank.control(
            OWNER,
            &c(
                Authority::Root,
                Operation::UpdateLimits {
                    max_position_notional: 77,
                    max_drawdown_bps: 500
                }
            )
        ),
        Ok(Applied::LimitsUpdated)
    );
    assert_eq!(w.bank.worms[&7].header.max_position_notional, 77);
    // One USDC of notional per whole AMBA staked: MIN allows exactly MIN / AMBA USDC.
    let cap = (MIN / AMBA) * USDC;
    assert_eq!(
        w.bank.control(
            OWNER,
            &c(
                Authority::Root,
                Operation::UpdateLimits {
                    max_position_notional: cap + 1,
                    max_drawdown_bps: 500
                }
            )
        ),
        Err(Refusal::NotionalOverCap)
    );
    // Stake: add beyond available, withdraw beyond staked, then both within.
    let stake = |m, withdraw| {
        c(
            Authority::Root,
            Operation::StakeDelta {
                magnitude: m,
                withdraw,
            },
        )
    };
    assert_eq!(
        w.bank.control(OWNER, &stake(99 * MIN + 1, false)),
        Err(Refusal::InsufficientStake)
    );
    assert_eq!(
        w.bank.control(OWNER, &stake(MIN + 1, true)),
        Err(Refusal::InsufficientStake)
    );
    assert_eq!(
        w.bank.control(OWNER, &stake(99 * MIN, false)),
        Ok(Applied::Staked {
            staked: 100 * MIN,
            available: 0
        })
    );
    // Part of it: the rest still holds the slot, the worm keeps running; the part waits.
    assert_eq!(
        w.bank.control(OWNER, &stake(40 * MIN, true)),
        Ok(Applied::Unstaked {
            staked: 60 * MIN,
            unstaking: 40 * MIN,
            cancelled: vec![]
        })
    );
    assert_eq!(w.bank.worms[&7].header.active, 1);
    // Leaving less than the minimum but not nothing is refused.
    assert_eq!(
        w.bank.control(OWNER, &stake(60 * MIN - 1, true)),
        Err(Refusal::StakeBelowMinimum)
    );
    assert_eq!(w.bank.amba_total(), total);
    // Weights: a replacement object of the right hash; a wrong hash; over budget.
    let new: Vec<u8> = (0..100).map(|i| i as u8).collect();
    let object = [weights_hash(&new).as_slice(), &new].concat();
    let head = w.upload(OBJECT_WEIGHTS, &object, OWNER);
    assert_eq!(
        w.bank.control(
            OWNER,
            &c(Authority::Root, Operation::UpdateWeights { head })
        ),
        Ok(Applied::WeightsUpdated { parts: 1 })
    );
    assert_eq!(w.bank.worms[&7].weights, new);
    assert_eq!(w.bank.worms[&7].header.weights_hash, weights_hash(&new));
    let mut bad = object.clone();
    bad[0] ^= 1;
    let head = w.upload(OBJECT_WEIGHTS, &bad, OWNER);
    assert_eq!(
        w.bank.control(
            OWNER,
            &c(Authority::Root, Operation::UpdateWeights { head })
        ),
        Err(Refusal::BadImage)
    );
    let huge: Vec<u8> = vec![1; 32_768];
    let object = [weights_hash(&huge).as_slice(), &huge].concat();
    let head = w.upload(OBJECT_WEIGHTS, &object, OWNER);
    assert_eq!(
        w.bank.control(
            OWNER,
            &c(Authority::Root, Operation::UpdateWeights { head })
        ),
        Err(Refusal::OverBudget)
    );
}

#[test]
fn pause_cancels_live_orders_and_resume_keeps_state_and_peak() {
    let mut w = world();
    w.worm(spec(7), OWNER, SUB, &[place(0, 1, 90, 2, 0)])
        .unwrap();
    let input = market::TickInput {
        tick_id: 1,
        block_hash: [0; 32],
        max_tick_compute_units: 65_536,
        initial_margin_bps: 10_000,
        time_ms: 1000,
    };
    let out = market::apply_tick(&mut w.bank, &mut w.market, &input).unwrap();
    assert_eq!(out.admitted, vec![7]);
    assert_eq!(out.placements[0].position, out.position + 1);
    assert_eq!(w.market.book.len(), 1);
    let state = w.bank.worms[&7].state.clone();
    assert_eq!(state, 1u64.to_le_bytes());
    let peak = w.bank.worms[&7].header.peak_equity;
    let r = w.bank.control(
        OWNER,
        &Control {
            authority: Authority::Hot,
            worm_id: 7,
            operation: Operation::Pause,
        },
    );
    assert_eq!(r, Ok(Applied::Paused { cancelled: vec![1] }));
    assert_eq!(market::cancel_all(&mut w.market, SUB), 1);
    assert!(w.market.book.is_empty());
    // A tick with the only worm paused skips every v2 phase.
    let mut i2 = input;
    i2.tick_id = 2;
    assert_eq!(
        market::apply_tick(&mut w.bank, &mut w.market, &i2),
        Err(market::TickRefusal::NoActiveWorms)
    );
    w.bank
        .control(
            OWNER,
            &Control {
                authority: Authority::Root,
                worm_id: 7,
                operation: Operation::Resume,
            },
        )
        .unwrap();
    assert_eq!(w.bank.worms[&7].state, state);
    assert_eq!(w.bank.worms[&7].header.peak_equity, peak);
    let out = market::apply_tick(&mut w.bank, &mut w.market, &i2).unwrap();
    assert_eq!(out.admitted, vec![7]);
    assert_eq!(w.bank.worms[&7].state, 2u64.to_le_bytes());
}

#[test]
fn manifest_is_canonical() {
    let mut a = world();
    let mut b = world();
    assert_eq!(manifest::head(&a.bank), manifest::head(&b.bank));
    // Same parts staged in another order give the same manifest.
    let (code, weights) = fixtures::emitter(&[place(0, 1, 50, 1, 0)], true);
    let img = fixtures::image(&spec(7), OWNER, &code, &[weights, vec![9; 2000]].concat());
    let ps = fixtures::parts(OBJECT_IMAGE, &img, OWNER);
    for p in &ps {
        a.bank
            .upload(wire::parse_part(&p.to_bytes()).unwrap())
            .unwrap();
    }
    for p in ps.iter().rev() {
        b.bank
            .upload(wire::parse_part(&p.to_bytes()).unwrap())
            .unwrap();
    }
    assert_eq!(manifest::encode(&a.bank), manifest::encode(&b.bank));
    let before = manifest::head(&a.bank);
    a.bank.set_funds(OWNER, 999);
    assert_ne!(manifest::head(&a.bank), before);
}

#[test]
fn a_busy_sub_account_cannot_be_bound_and_the_stake_rules_hold() {
    let mut w = world();
    let (head, _) = staged_image(&mut w, &spec(7), OWNER);
    let row = w.row(SUB);
    let before = manifest::head(&w.bank);
    let body = Register {
        head,
        sub_account: SUB,
    };
    assert_eq!(
        w.bank.register(OWNER, &body, row, 1),
        Err(Refusal::SubAccountBusy)
    );
    assert_eq!(manifest::head(&w.bank), before);
    // Below the slot minimum, a Tier 2 below four minimums, a notional over the cap.
    w.fund(12, 100 * MIN);
    w.allocate(23, 12, 5_000_000);
    let cases = [
        (
            MIN - 1,
            1u8,
            (MIN / AMBA) * USDC,
            Refusal::StakeBelowMinimum,
        ),
        (
            4 * MIN - 1,
            2,
            (MIN / AMBA) * USDC,
            Refusal::StakeBelowMinimum,
        ),
        (MIN, 1, (MIN / AMBA) * USDC + 1, Refusal::NotionalOverCap),
    ];
    for (k, (stake, tier, notional, why)) in cases.into_iter().enumerate() {
        let mut s = spec(30 + k as u64);
        s.stake = stake;
        s.tier = tier;
        s.max_position_notional = notional;
        let (head, _) = staged_image(&mut w, &s, 12);
        let row = w.row(23);
        let before = manifest::head(&w.bank);
        assert_eq!(
            w.bank.register(
                12,
                &Register {
                    head,
                    sub_account: 23
                },
                row,
                0
            ),
            Err(why)
        );
        assert_eq!(manifest::head(&w.bank), before);
    }
}

/// An upload part is unsigned: only an owner with standing on the market (an allocated
/// sub-account, or worm-stake funds) can stage one, so an opening with no funds and no
/// allocations (production's, 9 December) applies no v2 row at all.
#[test]
fn upload_needs_standing() {
    let mut w = World::new();
    let img: Vec<u8> = (0..900).map(|i| i as u8).collect();
    let part = |owner| {
        wire::parse_part(&fixtures::parts(OBJECT_IMAGE, &img, owner)[0].to_bytes()).unwrap()
    };
    let before = manifest::head(&w.bank);
    assert_eq!(w.bank.upload(part(OWNER)), Err(Refusal::OwnerUnfunded));
    assert_eq!(w.bank.staging.len(), 0);
    assert_eq!(
        manifest::head(&w.bank),
        before,
        "a refused part changed the bank"
    );
    // An allocation alone gives standing; so do funds alone.
    w.allocate(SUB, OWNER, 5_000_000);
    assert!(w.bank.upload(part(OWNER)).is_ok());
    assert_eq!(w.bank.upload(part(11)), Err(Refusal::OwnerUnfunded));
    w.fund(11, MIN);
    assert!(w.bank.upload(part(11)).is_ok());
    // Funds of zero are no standing.
    w.fund(12, 0);
    assert_eq!(w.bank.upload(part(12)), Err(Refusal::OwnerUnfunded));
}

/// Bridged AMBA and the owner-level CONTROL ops (docs/worm.md): a fund credits only what is
/// new; FUNDS_OUT names its after; ALLOCATE and DEALLOCATE are the sub-account's; a refusal changes no manifest byte;
/// with no bridged AMBA the manifest is the one before it.
#[test]
fn bridged_amba_and_owner_ops() {
    let mut w = world();
    let plain = manifest::encode(&w.bank);
    assert_eq!(
        &plain[plain.len() - 8..],
        &[0; 8],
        "no bridged AMBA: the two words once reserved"
    );
    let total = w.bank.amba_total();
    assert_eq!(w.bank.fund(14, 3 * AMBA), Ok(3 * AMBA));
    assert_eq!(w.bank.fund(14, 3 * AMBA), Err(Refusal::WrongTotal));
    assert_eq!(w.bank.fund(14, 5 * AMBA), Ok(2 * AMBA));
    assert_eq!(w.bank.available(14), 5 * AMBA);
    assert_eq!(w.bank.amba_total(), total + u128::from(5 * AMBA));
    // A new owner: one funds entry (32 bytes) and one bridged-AMBA entry (24).
    assert_eq!(manifest::encode(&w.bank).len(), plain.len() + 32 + 24);
    let ctl = |op| Control {
        authority: Authority::Root,
        worm_id: 0,
        operation: op,
    };
    let out = |amount, after| {
        ctl(Operation::FundsOut {
            amount,
            after,
            destination: [9; 32],
        })
    };
    for (c, why) in [
        (out(6 * AMBA, 6 * AMBA), Refusal::InsufficientFunds),
        (out(AMBA, 2 * AMBA), Refusal::WrongTotal),
    ] {
        let before = manifest::head(&w.bank);
        assert_eq!(w.bank.control(14, &c), Err(why));
        assert_eq!(manifest::head(&w.bank), before);
    }
    assert_eq!(
        w.bank.control(14, &out(AMBA, AMBA)),
        Ok(Applied::FundsOut {
            amount: AMBA,
            after: AMBA
        })
    );
    assert_eq!(w.bank.amba_sent(14), AMBA);
    assert_eq!(w.bank.available(14), 4 * AMBA);
    // Allocations: the sub-account's, never to itself, once; leaving needs no worm on it.
    let alloc = |owner| ctl(Operation::Allocate { owner });
    assert_eq!(w.bank.control(30, &alloc(30)), Err(Refusal::SelfAllocation));
    assert_eq!(w.bank.control(30, &alloc(14)), Ok(Applied::Allocated));
    assert_eq!(
        w.bank.control(30, &alloc(15)),
        Err(Refusal::AlreadyAllocated)
    );
    assert_eq!(w.bank.allocations.get(&30), Some(&14));
    assert_eq!(
        w.bank.control(31, &ctl(Operation::Deallocate)),
        Err(Refusal::NotAllocated)
    );
    assert_eq!(
        w.bank.control(30, &ctl(Operation::Deallocate)),
        Ok(Applied::Deallocated)
    );
    assert!(!w.bank.allocations.contains_key(&30));
    // A bridged-only owner has standing to upload.
    assert!(!w.bank.has_standing(15));
    w.bank.fund(15, 1).unwrap();
    assert!(w.bank.has_standing(15));
}

/// RETIRE (docs/worm.md): only a stopped worm (stake 0, inactive, no orders) leaves the
/// registry, and then its sub-account is bound no more and may leave its allocation.
#[test]
fn retire_frees_the_sub_account() {
    let mut w = world();
    let s = spec(31);
    let (head, _) = staged_image(&mut w, &s, OWNER);
    let row = w.row(SUB);
    w.bank
        .register(
            OWNER,
            &Register {
                head,
                sub_account: SUB,
            },
            row,
            0,
        )
        .expect("registered");
    assert!(w.bank.is_bound(SUB));
    let ctl = |worm_id, op| Control {
        authority: Authority::Root,
        worm_id,
        operation: op,
    };
    let before = manifest::head(&w.bank);
    assert_eq!(
        w.bank.control(OWNER, &ctl(31, Operation::Retire)),
        Err(Refusal::NotStopped)
    );
    assert_eq!(
        manifest::head(&w.bank),
        before,
        "a refused RETIRE changes nothing"
    );
    assert_eq!(
        w.bank.control(11, &ctl(31, Operation::Retire)),
        Err(Refusal::WrongOwner)
    );
    let stake = w.bank.worms[&31].header.staked_amba;
    w.bank
        .control(
            OWNER,
            &ctl(
                31,
                Operation::StakeDelta {
                    magnitude: stake,
                    withdraw: true,
                },
            ),
        )
        .expect("the whole stake withdrawn: the worm stops");
    let total = w.bank.amba_total();
    let state = w.bank.state_used;
    assert_eq!(
        w.bank.control(OWNER, &ctl(31, Operation::Retire)),
        Ok(Applied::Retired)
    );
    assert_eq!(
        w.bank.state_used,
        state - 8,
        "RETIRE frees the worm's state"
    );
    assert!(!w.bank.worms.contains_key(&31) && !w.bank.is_bound(SUB));
    assert_eq!(
        w.bank.amba_total(),
        total,
        "the owner's unstaking stays the owner's"
    );
    assert_eq!(
        w.bank.control(SUB, &ctl(0, Operation::Deallocate)),
        Ok(Applied::Deallocated)
    );
    assert_eq!(
        w.bank.control(OWNER, &ctl(31, Operation::Retire)),
        Err(Refusal::UnknownWorm)
    );
}

#[test]
fn storage_charges_and_caps() {
    // The charge: the object's length rounded up to 8, plus 8, at least BLOB_MIN_CHARGE.
    assert_eq!(blob_charge(0), BLOB_MIN_CHARGE);
    assert_eq!(blob_charge(4088), BLOB_MIN_CHARGE);
    assert_eq!(blob_charge(4089), 4104);
    assert_eq!(blob_charge(262_144 + 152), 262_304);
    assert_eq!(
        (
            MARKET_STORAGE.blob_cap,
            MARKET_STORAGE.owner_cap,
            MARKET_STORAGE.state_cap
        ),
        (TERM_BLOB_BYTES, OWNER_BLOB_BYTES, STATE_ARENA_BYTES)
    );
    let mut w = world();
    assert_eq!(w.bank.storage, MARKET_STORAGE);
    let ctl = |worm_id, op| Control {
        authority: Authority::Root,
        worm_id,
        operation: op,
    };
    // An owner's share: one image fits, the second is refused and changes nothing.
    w.bank.storage = Storage {
        blob_cap: 1 << 20,
        owner_cap: BLOB_MIN_CHARGE,
        state_cap: STATE_ARENA_BYTES,
        ..MARKET_STORAGE
    };
    let (head, img) = staged_image(&mut w, &spec(41), OWNER);
    assert_eq!(blob_charge(img.len()), BLOB_MIN_CHARGE);
    let row = w.row(SUB);
    let body = |head, sub_account| Register { head, sub_account };
    w.bank
        .register(OWNER, &body(head, SUB), row, 0)
        .expect("registered");
    assert_eq!(
        (w.bank.blob_term, w.bank.blob_use[&OWNER], w.bank.state_used),
        (BLOB_MIN_CHARGE, BLOB_MIN_CHARGE, 8)
    );
    let (head, _) = staged_image(&mut w, &spec(42), OWNER);
    let staged = w.bank.staging.len();
    refused(&mut w, OWNER, body(head, 21), Refusal::OwnerQuota);
    assert_eq!(w.bank.staging.len(), staged, "the parts stay staged");
    // Another owner's weights update past the term's cap; then the term's state.
    w.bank.storage.blob_cap = 2 * BLOB_MIN_CHARGE;
    w.bank.storage.owner_cap = 1 << 20;
    let (head11, _) = staged_image(&mut w, &spec(43), 11);
    let row = w.row(22);
    w.bank
        .register(11, &body(head11, 22), row, 0)
        .expect("owner 11's");
    let new: Vec<u8> = (0..40).collect();
    let object = [weights_hash(&new).as_slice(), &new].concat();
    let wh = w.upload(OBJECT_WEIGHTS, &object, 11);
    let before = (manifest::head(&w.bank), w.bank.blob_term);
    assert_eq!(
        w.bank
            .control(11, &ctl(43, Operation::UpdateWeights { head: wh })),
        Err(Refusal::StorageFull)
    );
    assert_eq!((manifest::head(&w.bank), w.bank.blob_term), before);
    w.bank.storage = Storage {
        blob_cap: 1 << 20,
        owner_cap: 1 << 20,
        state_cap: 16,
        ..MARKET_STORAGE
    };
    refused(&mut w, OWNER, body(head, 21), Refusal::StorageFull);
    w.bank.storage.state_cap = 24;
    w.bank
        .register(OWNER, &body(head, 21), w.row(21), 0)
        .expect("room again");
    assert_eq!(w.bank.state_used, 24);
    assert_eq!(
        w.bank
            .control(11, &ctl(43, Operation::UpdateWeights { head: wh })),
        Ok(Applied::WeightsUpdated { parts: 1 })
    );
    assert_eq!(w.bank.blob_term, 4 * BLOB_MIN_CHARGE);
}

#[test]
fn owner_staging_cap() {
    let mut w = world();
    assert_eq!(w.bank.storage.owner_parts, OWNER_PARTS);
    w.bank.storage.owner_parts = 2;
    let (code, weights) = fixtures::emitter(&[place(0, 1, 50, 1, 0)], true);
    let big = fixtures::image(&spec(51), OWNER, &code, &[9u8; 1600]);
    let parse = |rs: Vec<wire::Request>| -> Vec<wire::Part> {
        rs.iter()
            .map(|r| wire::parse_part(&r.to_bytes()).unwrap())
            .collect()
    };
    let parts = parse(wire::split(OBJECT_IMAGE, &big, CHAIN, MARKET, OWNER));
    assert!(parts.len() >= 3);
    use tensor_worm_vm::coreb::staging::Staged;
    assert_eq!(w.bank.upload(parts[0].clone()), Ok(Staged::Added));
    assert_eq!(w.bank.upload(parts[1].clone()), Ok(Staged::Added));
    let before = manifest::head(&w.bank);
    assert_eq!(
        w.bank.upload(parts[2].clone()),
        Err(Refusal::OwnerStagingFull)
    );
    assert_eq!(
        manifest::head(&w.bank),
        before,
        "a refused part changes nothing"
    );
    assert_eq!(
        w.bank.upload(parts[0].clone()),
        Ok(Staged::Present),
        "a part already staged is answered at the cap"
    );
    let theirs = parse(wire::split(
        OBJECT_IMAGE,
        &fixtures::image(&spec(52), 11, &code, &weights),
        CHAIN,
        MARKET,
        11,
    ));
    assert_eq!(w.bank.upload(theirs[0].clone()), Ok(Staged::Added));
    assert_eq!(w.bank.staging.owned(OWNER), 2);
}
