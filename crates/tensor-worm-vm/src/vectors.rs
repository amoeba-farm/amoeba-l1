//! Differential fixtures. Numeric expectations are independent of the interpreter.
use crate::{
    abi::*,
    examples::{self, ReferenceWorm, SCRATCH, STATE, WEIGHTS},
    isa::{Assembler, Op::*},
    verifier::{verify, Program},
    vm::{run, Execution},
};
use std::io::{self, Write};

struct Case {
    name: &'static str,
    tier: Tier,
    id: u64,
    context: WormContext,
    program: Program,
    weights: Vec<u8>,
    initial: Vec<u8>,
    expected: Execution,
}
fn context() -> WormContext {
    WormContext {
        market: MarketSnapshot {
            oracle_mark_price: 100,
            mid_price: 100,
            tick: 17,
            ..Default::default()
        },
        account: WormAccountView {
            equity: 100,
            ..Default::default()
        },
    }
}
fn expected(status: Status, units: u32, value: i64, state: Vec<u8>) -> Execution {
    Execution {
        status,
        units_used: units,
        return_value: value,
        state,
        intents: Vec::new(),
    }
}
fn case(
    name: &'static str,
    a: &Assembler,
    weights: Vec<u8>,
    initial: Vec<u8>,
    expected: Execution,
) -> Case {
    Case {
        name,
        tier: Tier::Tier1,
        id: 7,
        context: context(),
        program: verify(&a.bytes()).unwrap(),
        weights,
        initial,
        expected,
    }
}
pub fn appendix_program() -> Vec<u8> {
    let mut a = Assembler::default();
    a.constant(4, STATE)
        .constant(5, 255)
        .store(St8, 4, 5, 0)
        .load(Ld8, 0, 4, 0)
        .halt()
        .bytes()
}
fn alu_cases(cases: &mut Vec<Case>) {
    for (op, x, y, imm, result) in [
        (Add, i64::MAX, 1, 0, i64::MIN),
        (Sub, i64::MIN, 1, 0, i64::MAX),
        (Mul, i64::MAX, 2, 0, -2),
        (Div, i64::MIN, -1, 0, i64::MIN),
        (Mod, i64::MIN, -1, 0, 0),
        (Div, 9, 0, 0, 0),
        (Mod, 9, 0, 0, 0),
        (Div, -7, 3, 0, -2),
        (Mod, -7, 3, 0, -1),
        (And, -2, 7, 0, 6),
        (Or, 4, 3, 0, 7),
        (Xor, -1, 3, 0, -4),
        (Sar, -3, 65, 0, -2),
        (ShrU, -1, 63, 0, 1),
        (Shl, 1, -1, 0, i64::MIN),
        (Sar, -3, 64, 0, -3),
        (Sadd, i64::MAX, 1, 0, i64::MAX),
        (Sadd, i64::MIN, -1, 0, i64::MIN),
        (Ssub, i64::MIN, 1, 0, i64::MIN),
        (Ssub, i64::MAX, -1, 0, i64::MAX),
        (Smul, i64::MIN, -1, 0, i64::MAX),
        (Smul, i64::MIN, 2, 0, i64::MIN),
        (Q16Mul, -1, 1, 0, -1),
        (Q16Mul, i64::MAX, i64::MAX, 0, i64::MAX),
        (Q16Mul, i64::MIN, i64::MAX, 0, i64::MIN),
        (Clamp, 0, 9, -2, -2),
        (Clamp, 7, 8, 12, 8),
        (Clamp, 18, 8, 12, 12),
        (CmpEq, -2, -2, 0, 1),
        (CmpNe, 3, 3, 0, 0),
        (CmpLt, -1, 1, 0, 1),
        (CmpLe, -1, -1, 0, 1),
        (CmpGt, 1, -1, 0, 1),
        (CmpGe, -7, 1, 0, 0),
    ] {
        let mut a = Assembler::default();
        // Always two words per operand; destination aliases the first source.
        for (r, v) in [(4, x), (5, y)] {
            a.word(Movi, r, 0, 0, v as i32)
                .word(MoviHi, r, 0, 0, (v >> 32) as i32);
        }
        a.word(op, 4, 4, 5, imm).alu(Mov, 0, 4, 0).halt();
        cases.push(case(
            "ALU",
            &a,
            vec![],
            vec![],
            expected(Status::Ok, 7, result, vec![]),
        ));
    }
}
fn machine_cases(cases: &mut Vec<Case>) {
    let initial = vec![0x33; 48];
    for (store, addr, offset, status) in [
        (St16, 0, 1, Status::MemOob),
        (St8, 0, 0, Status::MemRo),
        (St8, WEIGHTS, 0, Status::MemRo),
        (St8, WEIGHTS, 1, Status::MemOob),
        (St8, STATE, -1, Status::MemOob),
        (St8, STATE, 48, Status::MemOob),
        (St8, -1, 0, Status::MemOob),
        (St8, 1i64 << 32, 0, Status::MemOob),
    ] {
        let mut a = Assembler::default();
        a.constant(4, STATE)
            .store(St64, 4, 2, 8)
            .emit(4)
            .constant(1, addr);
        let loads = (a.bytes().len() / 8 - 2) as u32;
        a.store(store, 1, 3, offset).halt();
        cases.push(case(
            "memory rollback",
            &a,
            vec![1],
            initial.clone(),
            expected(status, loads + 12, 0, initial.clone()),
        ));
    }
    let mut a = Assembler::default();
    a.constant(4, STATE)
        .store(St8, 4, 2, 0)
        .word(LoopBegin, 0, 0, 0, 8)
        .emit(4)
        .word(LoopEnd, 0, 0, 0, 0)
        .emit(0)
        .halt();
    cases.push(case(
        "ninth EMIT",
        &a,
        vec![],
        initial.clone(),
        expected(Status::OutputFull, 85, 0, initial.clone()),
    ));
    for (repeats, status) in [(65534, Status::Ok), (65535, Status::OutOfGas)] {
        let mut a = Assembler::default();
        a.word(LoopBegin, 0, 0, 0, repeats)
            .word(LoopEnd, 0, 0, 0, 0)
            .halt();
        cases.push(case(
            "empty metered loop",
            &a,
            vec![],
            vec![],
            expected(status, 65536, 0, vec![]),
        ));
    }
    let mut a = Assembler::default();
    a.constant(4, STATE)
        .store(St64, 4, 2, 0)
        .emit(4)
        .word(LoopBegin, 0, 0, 0, 65523)
        .word(LoopEnd, 0, 0, 0, 0)
        .halt();
    cases.push(case(
        "out of gas rolls back",
        &a,
        vec![],
        initial.clone(),
        expected(Status::OutOfGas, 65536, 0, initial),
    ));
    let mut a = Assembler::default();
    a.constant(5, 1)
        .word(LoopBegin, 0, 0, 0, 2)
        .word(LoopBegin, 0, 0, 0, 3)
        .alu(Add, 0, 0, 5)
        .word(LoopEnd, 0, 0, 0, 0)
        .word(LoopEnd, 0, 0, 0, 0)
        .halt();
    cases.push(case(
        "nested loops",
        &a,
        vec![],
        vec![],
        expected(Status::Ok, 19, 6, vec![]),
    ));
    for (op, disp, value) in [
        (Ld8, 7, -128),
        (Ld8u, 7, 128),
        (Ld16, 6, -32767),
        (Ld32, 4, -2147418112),
        (Ld64, 0, 0x8001000000000001u64 as i64),
    ] {
        let mut a = Assembler::default();
        a.constant(4, WEIGHTS + 8).load(op, 0, 4, disp - 8).halt();
        cases.push(case(
            "load width",
            &a,
            vec![1, 0, 0, 0, 0, 0, 1, 128],
            vec![],
            expected(Status::Ok, 4, value, vec![]),
        ));
    }
    let mut a = Assembler::default();
    a.constant(4, SCRATCH + 49144)
        .store(St64, 4, 3, 0)
        .load(Ld64, 0, 4, 0)
        .halt();
    let mut c = case(
        "tier two last scratch word",
        &a,
        vec![],
        vec![],
        expected(Status::Ok, 7, 17, vec![]),
    );
    c.tier = Tier::Tier2;
    cases.push(c);
    let mut a = Assembler::default();
    a.constant(4, STATE - 1).load(Ld8, 0, 4, 1).halt();
    cases.push(case(
        "tag preserved",
        &a,
        vec![],
        vec![9],
        expected(Status::MemOob, 3, 0, vec![9]),
    ));
    let mut a = Assembler::default();
    a.word(Jnz, 0, 2, 0, 1)
        .halt()
        .word(Jmp, 0, 0, 0, 1)
        .halt()
        .alu(Mov, 0, 2, 0)
        .halt();
    let mut c = case(
        "forward jumps and unsigned id",
        &a,
        vec![],
        vec![],
        expected(Status::Ok, 4, -1, vec![]),
    );
    c.id = u64::MAX;
    cases.push(c);
}
// Expected units here include argument setup, the specified call charge and (on success) HALT.
struct Call {
    id: u8,
    args: Vec<i64>,
    weights: Vec<u8>,
    initial: Vec<u8>,
}
impl Call {
    fn fixture(
        self,
        name: &'static str,
        status: Status,
        charge: u32,
        value: i64,
        output: Option<Vec<u8>>,
    ) -> Case {
        let mut a = Assembler::default();
        for (idx, arg) in self.args.into_iter().enumerate() {
            a.constant(1 + idx as u8, arg);
        }
        let units = (a.bytes().len() / 8) as u32 + charge + u32::from(status == Status::Ok);
        a.call(self.id).halt();
        let state = output.unwrap_or_else(|| self.initial.clone());
        case(
            name,
            &a,
            self.weights,
            self.initial,
            expected(status, units, value, state),
        )
    }
}
fn precompile_cases(cases: &mut Vec<Case>) {
    let matrix = |args: Vec<_>, weights: Vec<_>, initial: Vec<_>| Call {
        id: 1,
        args,
        weights,
        initial,
    };
    cases.push(
        matrix(
            vec![WEIGHTS, WEIGHTS + 6, STATE, 2, 2, 3, 1],
            vec![1, 2, 3, 254, 0, 5, 4, 255, 2, 253, 1, 254],
            vec![99; 4],
        )
        .fixture(
            "nonpacked matrix",
            Status::Ok,
            1,
            0,
            Some(vec![4, 252, 1, 254]),
        ),
    );
    cases.push(
        matrix(
            vec![WEIGHTS, WEIGHTS + 1, STATE, 1, 2, 1, 0],
            vec![128, 128, 127],
            vec![0; 2],
        )
        .fixture("matrix saturation", Status::Ok, 1, 0, Some(vec![127, 128])),
    );
    for (args, status) in [
        (vec![-1, 0, 0, 1, 1, 1, -1], Status::Argument),
        (vec![STATE, STATE, STATE, 1, 1, 1, 0], Status::Argument),
        (vec![0, 0, 0, 1, 1, 1, 0], Status::MemRo),
        (vec![WEIGHTS, 0, 0, 1, 1, 1, 0], Status::MemOob),
    ] {
        cases.push(matrix(args, vec![], vec![3]).fixture("matrix fault", status, 1, 0, None));
    }
    let mut join = matrix(vec![1071, WEIGHTS, STATE, 1, 1, 2, 0], vec![1, 3], vec![0]).fixture(
        "context/account join",
        Status::Ok,
        1,
        0,
        Some(vec![21]),
    );
    join.context.account.collateral = 7;
    cases.push(join);
    for (id, out) in [
        [0, 0, 0, 127],
        [0, 0, 0, 127],
        [254, 0, 0, 125],
        [1, 16, 16, 31],
        [224, 255, 0, 32],
    ]
    .into_iter()
    .enumerate()
    {
        cases.push(
            Call {
                id: 2,
                args: vec![STATE, 4, id as i64],
                weights: vec![],
                initial: vec![128, 255, 0, 127],
            }
            .fixture("activation row", Status::Ok, 1, 0, Some(out.to_vec())),
        );
    }
    for (ptr, len, id, status, charge) in [
        (STATE, 0, 0, Status::Ok, 1),
        (0, 0, 0, Status::MemRo, 1),
        (STATE + 1, 0, 0, Status::MemOob, 1),
        (-1, 32, 4, Status::MemOob, 4),
        (-1, -1, 5, Status::Argument, 1),
        (-1, i64::MAX, 0, Status::OutOfGas, 0),
    ] {
        cases.push(
            Call {
                id: 2,
                args: vec![ptr, len, id],
                weights: vec![],
                initial: vec![],
            }
            .fixture("activation boundary", status, charge, 0, None),
        );
    }
    for (input, shift, output) in [
        (vec![224], 0, vec![65535u16]),
        (vec![17, 17], 0, vec![32767, 32767]),
        (vec![32, 0, 224], 1, vec![37448, 18724, 9362]),
        (vec![128, 127], 31, vec![32767, 32767]),
    ] {
        let len = input.len() as i64;
        cases.push(
            Call {
                id: 3,
                args: vec![WEIGHTS, STATE, len, shift],
                weights: input,
                initial: vec![0; len as usize * 2],
            }
            .fixture(
                "softmax",
                Status::Ok,
                4 * len as u32,
                0,
                Some(output.into_iter().flat_map(u16::to_le_bytes).collect()),
            ),
        );
    }
    for (input, output, len, shift, status, cost) in [
        (STATE, STATE, 1, 0, Status::Argument, 4),
        (STATE, STATE + 1, 1, 0, Status::MemOob, 4),
        (-1, 0, 1, 32, Status::Argument, 1),
        (0, 0, 2, 0, Status::MemRo, 8),
    ] {
        cases.push(
            Call {
                id: 3,
                args: vec![input, output, len, shift],
                weights: vec![],
                initial: vec![7; 8],
            }
            .fixture("softmax fault", status, cost, 0, None),
        );
    }
    let branch = TreeNode {
        threshold: -2,
        left: 1,
        right: 2,
        ..Default::default()
    };
    let leaf = |v| TreeNode {
        flags: 1,
        leaf_value: v,
        ..Default::default()
    };
    for (feature, depth, root, left, status, result) in [
        (-2i32, 1, branch, leaf(-5), Status::Ok, -5),
        (-1, 1, branch, leaf(-5), Status::Ok, 7),
        (
            -2,
            1,
            branch,
            TreeNode {
                feature_idx: u16::MAX,
                ..branch
            },
            Status::Argument,
            0,
        ),
        (0, 16, leaf(-8), branch, Status::Ok, -8),
        (
            0,
            2,
            TreeNode { flags: 2, ..branch },
            branch,
            Status::Argument,
            0,
        ),
        (
            -2,
            2,
            TreeNode {
                left: u16::MAX,
                ..branch
            },
            leaf(0),
            Status::MemOob,
            0,
        ),
        (
            -2,
            2,
            TreeNode { left: 0, ..branch },
            leaf(0),
            Status::Argument,
            0,
        ),
    ] {
        let weights = [root, left, leaf(7)]
            .into_iter()
            .flat_map(|n| n.to_bytes())
            .collect();
        cases.push(
            Call {
                id: 4,
                args: vec![STATE, WEIGHTS, depth],
                weights,
                initial: feature.to_le_bytes().to_vec(),
            }
            .fixture("tree traversal", status, 2 * depth as u32, result, None),
        );
    }
}
fn extended_cases(cases: &mut Vec<Case>) {
    // Exercise every signed index through the VM, including the discontinuity at zero.
    for (id, row) in crate::luts::LUT_ACT.iter().enumerate() {
        let initial = (-128i16..=127).map(|x| x as u8).collect();
        cases.push(
            Call {
                id: 2,
                args: vec![STATE, 256, id as i64],
                weights: vec![],
                initial,
            }
            .fixture("full activation row", Status::Ok, 32, 0, Some(row.to_vec())),
        );
    }
    // A and B are the same maximum-length row. Exercise both legal aliasing and shift=31.
    cases.push(
        Call {
            id: 1,
            args: vec![WEIGHTS, WEIGHTS, STATE, 1, 1, 4096, 31],
            weights: vec![128; 4096],
            initial: vec![255],
        }
        .fixture("maximum dot product", Status::Ok, 64, 0, Some(vec![0])),
    );
    cases.push(
        Call {
            id: 3,
            args: vec![WEIGHTS, STATE, 256, 0],
            weights: vec![128; 256],
            initial: vec![0; 512],
        }
        .fixture(
            "maximum softmax length",
            Status::Ok,
            1024,
            0,
            Some([255, 0].repeat(256)),
        ),
    );
    let mut a = Assembler::default();
    a.constant(1, STATE)
        .constant(2, 48)
        .constant(3, 0)
        .call(2)
        .emit(1)
        .constant(3, 5)
        .call(2)
        .halt();
    cases.push(case(
        "invalid scalar rolls back precompile and emission",
        &a,
        vec![],
        vec![255; 48],
        expected(Status::Argument, 20, 0, vec![255; 48]),
    ));
    let mut a = Assembler::default();
    a.constant(1, STATE)
        .word(LoopBegin, 0, 0, 0, 65531)
        .word(LoopEnd, 0, 0, 0, 0)
        .emit(1)
        .halt();
    cases.push(case(
        "cost exceeds two remaining units",
        &a,
        vec![],
        vec![],
        expected(Status::OutOfGas, 65534, 0, vec![]),
    ));
    let mut a = Assembler::default();
    a.constant(1, STATE).emit(1).halt();
    let mut c = case(
        "malformed EMIT is an exact raw copy",
        &a,
        vec![],
        vec![255; 48],
        expected(Status::Ok, 11, 0, vec![255; 48]),
    );
    c.expected
        .intents
        .push(OrderIntent::from_bytes(&[255; 48]).unwrap());
    cases.push(c);
    for (ptr, status) in [
        (0, Status::MemRo),
        (WEIGHTS, Status::MemOob),
        (1, Status::MemOob),
    ] {
        let mut a = Assembler::default();
        a.constant(1, ptr).emit(1).halt();
        cases.push(case(
            "EMIT permission follows span validation",
            &a,
            vec![],
            vec![],
            expected(status, 9, 0, vec![]),
        ));
    }
}
fn example_case(
    name: &'static str,
    example: ReferenceWorm,
    units: u32,
    value: i64,
    state: Vec<u8>,
    sides: &[Side],
) -> Case {
    let mut intents: Vec<_> = [1, 2]
        .into_iter()
        .map(|id| OrderIntent {
            action: 2,
            target_order_id: id,
            ..Default::default()
        })
        .collect();
    for side in sides {
        let bid = *side == Side::Bid;
        intents.push(OrderIntent {
            action: 1,
            side: *side as u8,
            flags: 1,
            client_order_id: if bid { 1 } else { 2 },
            price: if bid { 99 } else { 101 },
            size: 1,
            ..Default::default()
        });
    }
    Case {
        name,
        tier: Tier::Tier1,
        id: 7,
        context: context(),
        initial: vec![0; example.state_len],
        program: example.program,
        weights: example.weights,
        expected: Execution {
            status: Status::Ok,
            return_value: value,
            units_used: units,
            intents,
            state,
        },
    }
}
fn cases() -> Vec<Case> {
    let mut cases = vec![Case {
        name: "Appendix B",
        tier: Tier::Tier1,
        id: 7,
        context: context(),
        program: verify(&appendix_program()).unwrap(),
        weights: vec![],
        initial: vec![0; 3],
        expected: expected(Status::Ok, 8, -1, vec![255, 0, 0]),
    }];
    alu_cases(&mut cases);
    machine_cases(&mut cases);
    precompile_cases(&mut cases);
    extended_cases(&mut cases);
    cases.extend([
        example_case(
            "quantized MLP",
            examples::mlp(),
            151,
            0,
            vec![],
            &[Side::Bid, Side::Ask],
        ),
        example_case("GBDT", examples::gbdt(), 87, -1, vec![], &[Side::Ask]),
        example_case(
            "EMA",
            examples::ema(),
            95,
            0,
            100i64.to_le_bytes().to_vec(),
            &[Side::Bid, Side::Ask],
        ),
    ]);
    cases
}
pub fn write_bundle(mut out: impl Write) -> io::Result<usize> {
    let cases = cases();
    let count = cases.len();
    out.write_all(b"WVMVEC01")?;
    out.write_all(&(count as u32).to_le_bytes())?;
    out.write_all(&[0; 4])?;
    for (idx, c) in cases.into_iter().enumerate() {
        c.context.validate().map_err(io::Error::other)?;
        let result = run(&c.program, c.tier, c.id, &c.context, &c.weights, &c.initial);
        if result != c.expected {
            return Err(io::Error::other(format!(
                "case {idx} ({}): expected {:?}, got {:?}",
                c.name, c.expected, result
            )));
        }
        let code = c.program.bytes();
        let ctx = c.context.to_bytes();
        out.write_all(&[
            c.tier as u8,
            result.status as u8,
            result.intents.len() as u8,
            0,
        ])?;
        out.write_all(&result.units_used.to_le_bytes())?;
        out.write_all(&result.return_value.to_le_bytes())?;
        out.write_all(&c.id.to_le_bytes())?;
        for len in [ctx.len(), code.len(), c.weights.len(), c.initial.len()] {
            out.write_all(&(len as u32).to_le_bytes())?;
        }
        for bytes in [&ctx[..], &code, &c.weights, &c.initial, &result.state] {
            out.write_all(bytes)?;
        }
        for intent in &result.intents {
            out.write_all(&intent.to_bytes())?;
        }
    }
    out.flush()?;
    Ok(count)
}
