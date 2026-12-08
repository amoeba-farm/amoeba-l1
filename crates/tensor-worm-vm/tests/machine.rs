mod support;
use support::*;
use tensor_worm_vm::{
    abi::*,
    examples::{SCRATCH, STATE, WEIGHTS},
    isa::{Assembler, Instruction, Op::*},
    vectors,
    verifier::verify,
    vm::{execute, Execution},
};
fn run(a: &Assembler, weights: &[u8], state: &[u8]) -> Execution {
    let h = WormHeader {
        state_len: state.len() as u32,
        ..header(7)
    };
    let upload = Upload::decode(&image(h, &a.bytes(), weights)).unwrap();
    let ctx = WormContext {
        market: MarketSnapshot {
            mid_price: 10,
            oracle_mark_price: 10,
            ..Default::default()
        },
        ..Default::default()
    };
    execute(&upload, &ctx, state).unwrap()
}
#[test]
fn canonical_instruction_and_image() {
    let add = Instruction {
        op: Add,
        dst: 3,
        a: 1,
        b: 2,
        flags: 0,
        aux: 0,
        imm: 0,
    };
    assert_eq!(add.encode(), [1, 0x13, 2, 0, 0, 0, 0, 0]);
    assert_eq!(Instruction::decode(add.encode()).unwrap(), add);
    let code = vectors::appendix_program();
    assert_eq!(
        code,
        [
            0x12, 4, 0, 0, 0, 0, 0, 0x80, 0x13, 4, 0, 0, 0, 0, 0, 0, 0x12, 5, 0, 0, 255, 0, 0, 0,
            0x25, 0x40, 5, 0, 0, 0, 0, 0, 0x20, 0x40, 0, 0, 0, 0, 0, 0, 0x42, 0, 0, 0, 0, 0, 0, 0
        ]
    );
    let bytes = image(header(7), &code, &[]);
    let mut unaligned = vec![0];
    unaligned.extend(&bytes);
    let upload = Upload::decode(&unaligned[1..]).unwrap();
    assert_eq!(&upload.header().to_bytes(), &bytes[..152]);
    assert_eq!(upload.program().bytes(), code);
    for at in [48, 80, 122, 123, 124, 128, 135, 144, 151, 152, 199] {
        let mut bad = bytes.clone();
        bad[at] ^= 0xff;
        assert!(Upload::decode(&bad).is_err(), "offset {at}");
    }
    for len in [0, 151, 152, 199] {
        assert!(Upload::decode(&bytes[..len]).is_err());
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(Upload::decode(&trailing).is_err());
}
#[test]
fn tier_lengths_and_header_boundaries() {
    let code = Assembler::default().halt().bytes();
    for tier in [Tier::Tier1, Tier::Tier2] {
        let h = WormHeader {
            tier: tier as u8,
            state_len: tier.state_limit() as u32,
            max_drawdown_bps: 10000,
            active: 0,
            ..header(1)
        };
        let mut weights = vec![0x81; tier.image_limit() - code.len()];
        assert!(Upload::decode(&image(h, &code, &weights)).is_ok());
        weights.push(0);
        assert!(Upload::decode(&image(h, &code, &weights)).is_err());
        for invalid in [
            WormHeader {
                state_len: h.state_len + 1,
                ..h
            },
            WormHeader {
                max_drawdown_bps: 10001,
                ..h
            },
        ] {
            assert!(Upload::decode(&image(invalid, &code, &[])).is_err());
        }
        for invalid in [&[][..], &code[..7], &[0xff; 8][..]] {
            assert!(Upload::decode(&image(h, invalid, &[])).is_err());
        }
    }
}
#[test]
fn every_unused_bit_including_dead_code() {
    // Independent wire masks by opcode family. Put the instruction after an early HALT.
    for op in 0..=255u8 {
        let operands = match op {
            1..=15 | 20..=25 => 0xfff00u64,
            16 => 0xffffffff000fff00,
            17 => 0xff00,
            18 | 19 => 0xffffffff00000f00,
            0x20..=0x24 => 0xffffffff0000ff00,
            0x25..=0x28 => 0xffffffff000ff000,
            0x30 | 0x33 => 0xffffffff00000000,
            0x31 | 0x32 => 0xffffffff0000f000,
            0x40 => 0xf000,
            0x41 => 0xff000000,
            0x34 | 0x42 => 0,
            _ => {
                assert!(verify(
                    &[&[op, 0, 0, 0, 0, 0, 0, 0][..], &[0x42, 0, 0, 0, 0, 0, 0, 0]].concat()
                )
                .is_err());
                continue;
            }
        };
        let mut words = vec![0x42u64];
        if op == 0x34 {
            words.push(0x100000033);
        }
        let index = words.len();
        words.push(
            u64::from(op)
                | match op {
                    0x33 => 1 << 32,
                    0x41 => 1 << 24,
                    _ => 0,
                },
        );
        if op == 0x33 {
            words.push(0x34);
        }
        words.push(0x42);
        let bytes = |w: &[u64]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        verify(&bytes(&words)).unwrap();
        for bit in 8..64 {
            if operands & (1 << bit) != 0 {
                continue;
            }
            let mut bad = words.clone();
            bad[index] ^= 1 << bit;
            assert!(verify(&bytes(&bad)).is_err(), "opcode {op:x}, bit {bit}");
        }
    }
    for x in [0, 5, 255] {
        assert!(verify(&Assembler::default().call(x).halt().bytes()).is_err());
    }
}
#[test]
fn lexical_identity_and_control_flow() {
    let verify_ops = |ops: &[(tensor_worm_vm::isa::Op, i32)]| {
        let mut a = Assembler::default();
        for &(op, i) in ops {
            a.word(op, 0, 0, 0, i);
        }
        verify(&a.bytes()).is_ok()
    };
    for ops in [
        vec![(Jz, 1), (LoopBegin, 1), (LoopEnd, 0), (Halt, 0)],
        vec![
            (LoopBegin, 1),
            (Jmp, 2),
            (LoopEnd, 0),
            (LoopBegin, 1),
            (LoopEnd, 0),
            (Halt, 0),
        ],
        vec![(LoopBegin, 1), (Jmp, 1), (LoopEnd, 0), (Halt, 0)],
        vec![(LoopEnd, 0), (Halt, 0)],
        vec![(LoopBegin, 1), (Halt, 0)],
        vec![(LoopBegin, 0), (LoopEnd, 0), (Halt, 0)],
        vec![(LoopBegin, -1), (LoopEnd, 0), (Halt, 0)],
        vec![(Jmp, -1), (Halt, 0)],
        vec![(Jmp, 1), (Halt, 0)],
        vec![(Jmp, i32::MAX), (Halt, 0)],
        vec![(Halt, 0), (Movi, 0)],
    ] {
        assert!(!verify_ops(&ops));
    }
    assert!(verify_ops(&[
        (Jmp, 0),
        (LoopBegin, i32::MAX),
        (Jnz, 0),
        (LoopEnd, 0),
        (Halt, 0)
    ]));
    for depth in [4, 5] {
        let mut a = Assembler::default();
        for _ in 0..depth {
            a.word(LoopBegin, 0, 0, 0, 1);
        }
        a.halt();
        for _ in 0..depth {
            a.word(LoopEnd, 0, 0, 0, 0);
        }
        a.halt();
        assert_eq!(verify(&a.bytes()).is_ok(), depth == 4);
        if depth == 4 {
            assert_eq!(run(&a, &[], &[]).units_used, 5);
        }
    }
}
#[test]
fn invalid_shape_charged_only_if_budget_remains() {
    for (count, status) in [(65534, Status::Argument), (65535, Status::OutOfGas)] {
        let mut a = Assembler::default();
        a.word(LoopBegin, 0, 0, 0, count)
            .word(LoopEnd, 0, 0, 0, 0)
            .call(1)
            .halt();
        let r = run(&a, &[], &[]);
        assert_eq!((r.status, r.units_used), (status, 65536));
    }
}
#[test]
fn precompile_precedence_and_full_register_scalars() {
    let check = |id, args: &[i64], state_len, weights: &[u8], status, cost| {
        let mut a = Assembler::default();
        for (i, x) in args.iter().enumerate() {
            a.constant(i as u8 + 1, *x);
        }
        let setup = (a.bytes().len() / 8) as u32;
        a.call(id).halt();
        let state = vec![0x42; state_len];
        let r = run(&a, weights, &state);
        assert_eq!(
            (r.status, r.units_used, r.state),
            (status, setup + cost, state)
        );
    };
    check(
        1,
        &[-1, -1, -1, 1, 1, 1i64 << 32, 0],
        0,
        &[],
        Status::Argument,
        1,
    );
    check(
        1,
        &[-1, -1, -1, 256, 256, 4096, 31],
        0,
        &[],
        Status::OutOfGas,
        0,
    );
    check(
        1,
        &[STATE, STATE, SCRATCH, 1, 1, 65, 0],
        0,
        &[],
        Status::MemOob,
        2,
    );
    check(2, &[-1, 0, 1i64 << 32], 0, &[], Status::Argument, 1);
    check(2, &[-1, 9, 0], 0, &[], Status::MemOob, 2);
    check(3, &[WEIGHTS, 0, 257, 0], 0, &[], Status::Argument, 1);
    check(3, &[WEIGHTS, 0, 1, 0], 0, &[], Status::MemOob, 4);
    check(4, &[-1, 0, 17], 0, &[], Status::Argument, 1);
    check(4, &[STATE + 1, WEIGHTS, 1], 4, &[], Status::MemOob, 2);
    check(4, &[STATE, WEIGHTS + 1, 1], 0, &[0; 17], Status::MemOob, 2);
    let leaf = TreeNode {
        flags: 1,
        feature_idx: u16::MAX,
        ..Default::default()
    };
    check(
        4,
        &[STATE, WEIGHTS, 16],
        0,
        &leaf.to_bytes(),
        Status::Ok,
        33,
    );
    let branch = TreeNode {
        feature_idx: 1,
        ..Default::default()
    };
    check(
        4,
        &[STATE, WEIGHTS, 1],
        4,
        &branch.to_bytes(),
        Status::MemOob,
        2,
    );
}
#[test]
fn partial_writes_and_arbitrary_emit_bytes() {
    let mut a = Assembler::default();
    a.constant(4, STATE)
        .constant(5, 0x8123456789abcdefu64 as i64)
        .store(St16, 4, 5, 0)
        .store(St32, 4, 5, 4)
        .emit(4)
        .halt();
    let mut state = vec![255; 48];
    let r = run(&a, &[], &state);
    state[..2].copy_from_slice(&[0xef, 0xcd]);
    state[4..8].copy_from_slice(&[0xef, 0xcd, 0xab, 0x89]);
    assert_eq!(r.status, Status::Ok);
    assert_eq!(r.state, state);
    assert_eq!(r.intents[0].to_bytes().as_slice(), state);
}
#[test]
fn bundle_framing_and_all_fixture_outcomes() {
    let mut bytes = Vec::new();
    let count = vectors::write_bundle(&mut bytes).unwrap();
    assert!(count >= 30);
    assert_eq!(&bytes[..8], b"WVMVEC01");
    let u32_at = |i| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
    assert_eq!(u32_at(8), count);
    assert_eq!(u32_at(12), 0);
    let mut next = 16;
    for _ in 0..count {
        let (tier, status, n) = (bytes[next], bytes[next + 1], bytes[next + 2] as usize);
        assert!(tier == 1 || tier == 2);
        assert!(status <= 5 && n <= 8);
        assert_eq!(bytes[next + 3], 0);
        let (ctx, code, weights, state) = (
            u32_at(next + 24),
            u32_at(next + 28),
            u32_at(next + 32),
            u32_at(next + 36),
        );
        assert_eq!(ctx, 1112);
        next += 40;
        WormContext::from_bytes(&bytes[next..next + ctx])
            .unwrap()
            .validate()
            .unwrap();
        next += ctx;
        verify(&bytes[next..next + code]).unwrap();
        next += code + weights;
        if status != 0 {
            assert_eq!(n, 0);
            assert_eq!(
                &bytes[next..next + state],
                &bytes[next + state..next + 2 * state]
            );
        }
        next += 2 * state + n * 48;
    }
    assert_eq!(next, bytes.len());
}

#[test]
fn raw_record_roundtrips_and_context_validation_boundaries() {
    let mut raw = [0; 1112];
    for (i, b) in raw.iter_mut().enumerate() {
        *b = (i * 37 + 91) as u8;
    }
    let ctx = WormContext::from_bytes(&raw).unwrap();
    assert_eq!(
        ctx.market.asks[15].order_count,
        u32::from_le_bytes(raw[872..876].try_into().unwrap())
    );
    assert_eq!(ctx.market.trades[7]._pad, raw[1065..1072]);
    assert_eq!(
        ctx.account.collateral,
        i64::from_le_bytes(raw[1072..1080].try_into().unwrap())
    );
    assert_eq!(ctx.to_bytes(), raw);
    let level = BookLevel {
        price: 10,
        size: 1,
        order_count: 1,
        _pad: 0,
    };
    let mut ctx = WormContext::default();
    ctx.market.oracle_mark_price = 10;
    ctx.market.mid_price = 10;
    ctx.market.bids[0] = level;
    ctx.market.bid_levels = 1;
    ctx.market.imbalance_q16 = 65536;
    let bytes = ctx.to_bytes();
    ctx.validate().unwrap();
    ctx.market.bids[0].order_count = 2;
    assert!(ctx.validate().is_err());
    for at in [12, 104, 108, 132, 136, 496, 880, 897, 1088, 1108] {
        let mut bad = bytes;
        bad[at] ^= 1;
        assert!(
            WormContext::from_bytes(&bad).unwrap().validate().is_err(),
            "offset {at}"
        );
    }
}
