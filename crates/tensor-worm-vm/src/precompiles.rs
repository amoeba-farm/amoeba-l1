//! Shape validation is separate from execution so the VM can charge before checking pointers.
use crate::{
    abi::{Status, TreeNode},
    luts::{EXP2_LUT, LUT_ACT},
    memory::Memory,
};

pub(crate) fn cost(id: u8, r: &[i64; 16]) -> Result<u64, Status> {
    match id {
        1 if (1..=256).contains(&r[4])
            && (1..=256).contains(&r[5])
            && (1..=4096).contains(&r[6])
            && (0..=31).contains(&r[7]) =>
        {
            Ok(((r[4] * r[5] * r[6]) as u64).div_ceil(64))
        }
        2 if r[2] >= 0 && (0..=4).contains(&r[3]) => Ok((r[2] as u64).div_ceil(8).max(1)),
        3 if (1..=256).contains(&r[3]) && (0..=31).contains(&r[4]) => Ok(4 * r[3] as u64),
        4 if (1..=16).contains(&r[3]) => Ok(2 * r[3] as u64),
        _ => Err(Status::Argument),
    }
}
pub(crate) fn invoke(id: u8, r: &[i64; 16], mem: &mut Memory) -> Result<i64, Status> {
    match id {
        1 => matmul(r, mem),
        2 => activate(r, mem),
        3 => softmax(r, mem),
        4 => tree(r, mem),
        _ => unreachable!(),
    }
}
fn matmul(r: &[i64; 16], mem: &mut Memory) -> Result<i64, Status> {
    let (m, n, k) = (r[4] as usize, r[5] as usize, r[6] as usize);
    let a = mem.span(r[1], 0, (m * k) as u64, 1, false)?;
    let b = mem.span(r[2], 0, (n * k) as u64, 1, false)?;
    let c = mem.span(r[3], 0, (m * n) as u64, 1, true)?;
    if c.overlaps(&a) || c.overlaps(&b) {
        return Err(Status::Argument);
    }
    let mut result = Vec::with_capacity(m * n);
    for row in mem.get(&a).chunks_exact(k) {
        for column in mem.get(&b).chunks_exact(k) {
            let sum: i32 = row
                .iter()
                .zip(column)
                .map(|(&a, &b)| i32::from(a as i8) * i32::from(b as i8))
                .sum();
            result.push((sum >> r[7]).clamp(-128, 127) as u8);
        }
    }
    mem.get_mut(&c).copy_from_slice(&result);
    Ok(0)
}
fn activate(r: &[i64; 16], mem: &mut Memory) -> Result<i64, Status> {
    let vec = mem.span(r[1], 0, r[2] as u64, 1, true)?;
    for byte in mem.get_mut(&vec) {
        *byte = LUT_ACT[r[3] as usize][(*byte ^ 128) as usize];
    }
    Ok(0)
}
fn softmax(r: &[i64; 16], mem: &mut Memory) -> Result<i64, Status> {
    let len = r[3] as u64;
    let input = mem.span(r[1], 0, len, 1, false)?;
    let output = mem.span(r[2], 0, len * 2, 2, true)?;
    if input.overlaps(&output) {
        return Err(Status::Argument);
    }
    let xs = mem.get(&input);
    let high = xs.iter().map(|&x| x as i8).max().unwrap();
    let weights: Vec<u32> = xs
        .iter()
        .map(|&x| {
            let distance = (i32::from(high) - i32::from(x as i8)) >> r[4];
            u32::from(EXP2_LUT[distance as usize])
        })
        .collect();
    let sum: u32 = weights.iter().sum();
    for (w, slot) in weights
        .into_iter()
        .zip(mem.get_mut(&output).chunks_exact_mut(2))
    {
        slot.copy_from_slice(&((u64::from(w) * 65535 / u64::from(sum)) as u16).to_le_bytes());
    }
    Ok(0)
}
fn tree(r: &[i64; 16], mem: &Memory) -> Result<i64, Status> {
    mem.span(r[1], 0, 0, 4, false)?;
    mem.span(r[2], 0, 0, 4, false)?;
    let mut index = 0;
    for decisions in 0..=r[3] {
        let span = mem.span(r[2], 16 * index, 16, 4, false)?;
        let node = TreeNode::from_bytes(mem.get(&span)).unwrap();
        if node.flags == 1 {
            return Ok(node.leaf_value.into());
        }
        if node.flags != 0 || decisions == r[3] {
            return Err(Status::Argument);
        }
        let feature = mem.span(r[1], 4 * i64::from(node.feature_idx), 4, 4, false)?;
        let value = i32::from_le_bytes(mem.get(&feature).try_into().unwrap());
        index = i64::from(if value <= node.threshold {
            node.left
        } else {
            node.right
        });
    }
    unreachable!()
}
