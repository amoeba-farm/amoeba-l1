use crate::{
    abi::{OrderIntent, Status, Tier, Upload, WormContext},
    isa::Op,
    memory::Memory,
    precompiles,
    verifier::Program,
    Error,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Execution {
    pub status: Status,
    pub return_value: i64,
    pub units_used: u32,
    pub intents: Vec<OrderIntent>,
    pub state: Vec<u8>,
}
pub fn execute(image: &Upload, ctx: &WormContext, state: &[u8]) -> Result<Execution, Error> {
    if state.len() != image.header.state_len as usize {
        return Err("state length differs from header");
    }
    ctx.validate()?;
    Ok(run(
        &image.program,
        Tier::try_from(image.header.tier)?,
        image.header.worm_id,
        ctx,
        &image.weights,
        state,
    ))
}
pub(crate) fn run(
    program: &Program,
    tier: Tier,
    id: u64,
    ctx: &WormContext,
    weights: &[u8],
    state: &[u8],
) -> Execution {
    let context = ctx.to_bytes();
    let mut memory = Memory {
        context: &context,
        weights,
        state: state.to_vec(),
        scratch: vec![0; tier.scratch()],
    };
    let mut regs = [0; 16];
    regs[2] = id as i64;
    regs[3] = ctx.market.tick as i64;
    let mut used = 0;
    let mut intents = Vec::new();
    let result = interpret(
        program,
        &mut regs,
        &mut memory,
        tier.budget(),
        &mut used,
        &mut intents,
    );
    match result {
        Ok(value) => Execution {
            status: Status::Ok,
            return_value: value,
            units_used: used,
            intents,
            state: memory.state,
        },
        Err(status) => Execution {
            status,
            return_value: 0,
            units_used: used,
            intents: Vec::new(),
            state: state.to_vec(),
        },
    }
}
fn interpret(
    program: &Program,
    r: &mut [i64; 16],
    mem: &mut Memory,
    budget: u32,
    used: &mut u32,
    intents: &mut Vec<OrderIntent>,
) -> Result<i64, Status> {
    use Op::*;
    let mut loops: Vec<(usize, i32)> = Vec::new();
    let mut pc = 0;
    loop {
        let i = program.0[pc];
        pc += 1;
        let shape = match i.op {
            Precompile => precompiles::cost(i.aux, r),
            EmitOrder => Ok(8),
            Ld8 | Ld8u | Ld16 | Ld32 | Ld64 | St8 | St16 | St32 | St64 => Ok(2),
            _ => Ok(1),
        };
        let cost = shape.unwrap_or(1);
        if cost > u64::from(budget - *used) {
            return Err(Status::OutOfGas);
        }
        *used += cost as u32;
        shape?;
        let (a, b, d) = (r[i.a as usize], r[i.b as usize], i.dst as usize);
        let imm = i64::from(i.imm);
        let value = match i.op {
            Add => a.wrapping_add(b),
            Sub => a.wrapping_sub(b),
            Mul => a.wrapping_mul(b),
            Div => {
                if b == 0 {
                    0
                } else {
                    a.wrapping_div(b)
                }
            }
            Mod => {
                if b == 0 {
                    0
                } else {
                    a.wrapping_rem(b)
                }
            }
            And => a & b,
            Or => a | b,
            Xor => a ^ b,
            Shl => a.wrapping_shl(b as u32),
            ShrU => (a as u64).wrapping_shr(b as u32) as i64,
            Sar => a.wrapping_shr(b as u32),
            Sadd => a.saturating_add(b),
            Ssub => a.saturating_sub(b),
            Smul => a.saturating_mul(b),
            Q16Mul => ((i128::from(a) * i128::from(b)) >> 16)
                .clamp(i64::MIN.into(), i64::MAX.into()) as i64,
            Clamp => a.max(b).min(imm),
            Mov => a,
            Movi => imm,
            MoviHi => (imm << 32) | i64::from(r[d] as u32),
            CmpEq => (a == b).into(),
            CmpNe => (a != b).into(),
            CmpLt => (a < b).into(),
            CmpLe => (a <= b).into(),
            CmpGt => (a > b).into(),
            CmpGe => (a >= b).into(),
            Ld8 | Ld8u | Ld16 | Ld32 | Ld64 => {
                let width = match i.op {
                    Ld16 => 2,
                    Ld32 => 4,
                    Ld64 => 8,
                    _ => 1,
                };
                let span = mem.span(a, imm, width, width, false)?;
                let bytes = mem.get(&span);
                match i.op {
                    Ld8 => i64::from(bytes[0] as i8),
                    Ld8u => i64::from(bytes[0]),
                    Ld16 => i16::from_le_bytes(bytes.try_into().unwrap()).into(),
                    Ld32 => i32::from_le_bytes(bytes.try_into().unwrap()).into(),
                    _ => i64::from_le_bytes(bytes.try_into().unwrap()),
                }
            }
            St8 | St16 | St32 | St64 => {
                let width = 1 << (i.op as u8 - St8 as u8);
                let span = mem.span(a, imm, width, width, true)?;
                mem.get_mut(&span)
                    .copy_from_slice(&b.to_le_bytes()[..width as usize]);
                continue;
            }
            Jmp | Jz | Jnz => {
                if i.op == Jmp || (i.op == Jz) == (a == 0) {
                    pc += i.imm as usize;
                }
                continue;
            }
            LoopBegin => {
                loops.push((pc, i.imm));
                continue;
            }
            LoopEnd => {
                let (start, left) = loops.last_mut().unwrap();
                *left -= 1;
                if *left == 0 {
                    loops.pop();
                } else {
                    pc = *start;
                }
                continue;
            }
            EmitOrder => {
                if intents.len() == 8 {
                    return Err(Status::OutputFull);
                }
                let span = mem.span(a, 0, 48, 8, true)?;
                intents.push(OrderIntent::from_bytes(mem.get(&span)).unwrap());
                continue;
            }
            Precompile => {
                r[0] = precompiles::invoke(i.aux, r, mem)?;
                continue;
            }
            Halt => return Ok(r[0]),
        };
        r[d] = value;
    }
}
