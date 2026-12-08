//! Small verified programs. Each uses fixed client IDs to replace its own quotes on later ticks.
use crate::{
    abi::{Side, TreeNode},
    isa::{Assembler, Op::*},
    verifier::{verify, Program},
};
pub const WEIGHTS: i64 = 0x4000_0000;
pub const STATE: i64 = 0x8000_0000;
pub const SCRATCH: i64 = 0xc000_0000;

#[derive(Debug, Clone)]
pub struct ReferenceWorm {
    pub program: Program,
    pub weights: Vec<u8>,
    pub state_len: usize,
}
fn finish(a: &mut Assembler, weights: Vec<u8>, state_len: usize) -> ReferenceWorm {
    ReferenceWorm {
        program: verify(&a.halt().bytes()).expect("verified reference assembly"),
        weights,
        state_len,
    }
}
// r14 is always zero (context base). r10 holds the fair price. Two separate
// scratch records preserve the zero fields of CANCEL and PLACE across emissions.
fn cancel(a: &mut Assembler, id: i64) {
    a.constant(15, SCRATCH + 320)
        .constant(12, 2)
        .store(St64, 15, 12, 0)
        .constant(12, id)
        .store(St64, 15, 12, 8)
        .emit(15);
}
fn place(a: &mut Assembler, side: Side, id: u32) {
    let header = 1 | ((side as i64) << 8) | (1 << 16) | (i64::from(id) << 32);
    a.constant(15, SCRATCH + 256)
        .constant(12, header)
        .store(St64, 15, 12, 0);
    a.constant(12, 1);
    a.alu(if side == Side::Bid { Ssub } else { Sadd }, 11, 10, 12);
    a.alu(CmpLe, 13, 11, 14).if_nonzero(13, |a| {
        a.constant(11, 1);
    });
    a.store(St64, 15, 11, 16).store(St64, 15, 12, 24).emit(15);
}
fn requote(a: &mut Assembler) {
    cancel(a, 1);
    cancel(a, 2);
    place(a, Side::Bid, 1);
    place(a, Side::Ask, 2);
}
/// A quantized 3→4→2 network. Inputs are book imbalance, inventory and spread.
/// The difference in class probabilities leans the two quotes around mid.
pub fn mlp() -> ReferenceWorm {
    let mut a = Assembler::default();
    a.constant(8, SCRATCH)
        .load(Ld64, 9, 14, 80)
        .constant(7, 11)
        .alu(Sar, 9, 9, 7)
        .store(St8, 8, 9, 0)
        .load(Ld64, 9, 14, 1080)
        .constant(6, -128)
        .word(Clamp, 9, 9, 6, 127)
        .store(St8, 8, 9, 1)
        .load(Ld64, 9, 14, 72)
        .word(Clamp, 9, 9, 6, 127)
        .store(St8, 8, 9, 2);
    a.constant(1, SCRATCH)
        .constant(2, WEIGHTS)
        .constant(3, SCRATCH + 8)
        .constant(4, 1)
        .constant(5, 4)
        .constant(6, 3)
        .constant(7, 2)
        .call(1);
    a.constant(1, SCRATCH + 8)
        .constant(2, 4)
        .constant(3, 1)
        .call(2);
    a.constant(1, SCRATCH + 8)
        .constant(2, WEIGHTS + 12)
        .constant(3, SCRATCH + 16)
        .constant(4, 1)
        .constant(5, 2)
        .constant(6, 4)
        .constant(7, 2)
        .call(1);
    a.constant(1, SCRATCH + 16)
        .constant(2, 2)
        .constant(3, 4)
        .call(2);
    a.constant(2, SCRATCH + 24)
        .constant(3, 2)
        .constant(4, 0)
        .call(3);
    a.load(Ld16, 8, 2, 0)
        .load(Ld16, 9, 2, 2)
        .constant(7, 65535)
        .alu(And, 8, 8, 7)
        .alu(And, 9, 9, 7)
        .alu(Sub, 8, 8, 9)
        .constant(7, 16384)
        .alu(Div, 8, 8, 7)
        .load(Ld64, 10, 14, 64)
        .alu(Sadd, 10, 10, 8);
    requote(&mut a);
    let weights = [
        4i8, -2, 1, -4, 2, 1, 2, -4, -1, -2, 4, -1, 4, -4, 2, -2, -4, 4, -2, 2,
    ];
    finish(&mut a, weights.map(|w| w as u8).to_vec(), 0)
}
fn stump(feature_idx: u16, threshold: i32, low: i32, high: i32) -> [TreeNode; 3] {
    [
        TreeNode {
            feature_idx,
            threshold,
            left: 1,
            right: 2,
            ..Default::default()
        },
        TreeNode {
            flags: 1,
            leaf_value: low,
            ..Default::default()
        },
        TreeNode {
            flags: 1,
            leaf_value: high,
            ..Default::default()
        },
    ]
}
/// A two-tree additive ensemble on displayed imbalance and signed last-fill size.
/// A neutral score withdraws both quotes. A directional score quotes one side.
pub fn gbdt() -> ReferenceWorm {
    let mut a = Assembler::default();
    a.constant(1, SCRATCH)
        .load(Ld64, 8, 14, 80)
        .constant(7, 8)
        .alu(Sar, 8, 8, 7)
        .store(St32, 1, 8, 0);
    a.load(Ld64, 8, 14, 96)
        .load(Ld8u, 9, 14, 896)
        .if_nonzero(9, |a| {
            a.alu(Sub, 8, 14, 8);
        })
        .constant(7, i32::MIN.into())
        .word(Clamp, 8, 8, 7, i32::MAX)
        .store(St32, 1, 8, 4);
    a.constant(2, WEIGHTS)
        .constant(3, 1)
        .call(4)
        .alu(Mov, 8, 0, 0)
        .constant(2, WEIGHTS + 48)
        .call(4)
        .alu(Add, 8, 8, 0);
    cancel(&mut a, 1);
    cancel(&mut a, 2);
    a.load(Ld64, 10, 14, 64)
        .alu(CmpGt, 9, 8, 14)
        .if_nonzero(9, |a| place(a, Side::Bid, 1))
        .alu(CmpLt, 9, 8, 14)
        .if_nonzero(9, |a| place(a, Side::Ask, 2));
    let weights = stump(0, 0, -1, 1)
        .into_iter()
        .chain(stump(1, 0, -1, 1))
        .flat_map(|n| n.to_bytes())
        .collect();
    finish(&mut a, weights, 0)
}
/// The first tick seeds the EMA. Later ticks move it one quarter toward mid,
/// then subtract the funded inventory in lots to lean quotes away from exposure.
pub fn ema() -> ReferenceWorm {
    let mut a = Assembler::default();
    a.constant(1, STATE)
        .load(Ld64, 8, 1, 0)
        .load(Ld64, 9, 14, 64)
        .alu(CmpEq, 7, 8, 14)
        .if_nonzero(7, |a| {
            a.alu(Mov, 8, 9, 0);
        })
        .alu(Sub, 9, 9, 8)
        .constant(7, 4)
        .alu(Div, 9, 9, 7)
        .alu(Add, 8, 8, 9)
        .store(St64, 1, 8, 0)
        .load(Ld64, 9, 14, 1080)
        .alu(Ssub, 10, 8, 9);
    requote(&mut a);
    finish(&mut a, Vec::new(), 8)
}
