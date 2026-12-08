use crate::{
    isa::{Instruction, Op},
    Error,
};
#[derive(Debug, Clone)]
pub struct Program(pub(crate) Vec<Instruction>);
impl Program {
    pub fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|i| i.encode()).collect()
    }
}
pub fn verify(bytes: &[u8]) -> Result<Program, Error> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(8) {
        return Err("invalid code length");
    }
    let mut words = Vec::with_capacity(bytes.len() / 8);
    let mut enclosing = Vec::with_capacity(words.capacity());
    let mut stack = Vec::new();
    for (pc, chunk) in bytes.chunks_exact(8).enumerate() {
        let raw = chunk.try_into().unwrap();
        let i = Instruction::decode(raw)?;
        if u64::from_le_bytes(raw) & !i.op.mask() != 0 {
            return Err("noncanonical operands");
        }
        // The innermost BEGIN uniquely identifies the entire lexical ancestry.
        enclosing.push(stack.last().copied());
        match i.op {
            Op::Precompile if !(1..=4).contains(&i.aux) => return Err("invalid precompile id"),
            Op::LoopBegin => {
                if i.imm < 1 || stack.len() == 4 {
                    return Err("invalid loop");
                }
                stack.push(pc);
            }
            Op::LoopEnd => {
                stack.pop().ok_or("unmatched END")?;
            }
            _ => {}
        }
        words.push(i);
    }
    if !stack.is_empty() || words.last().unwrap().op != Op::Halt {
        return Err("unterminated program");
    }
    for (pc, i) in words.iter().enumerate() {
        if matches!(i.op, Op::Jmp | Op::Jz | Op::Jnz) {
            let delta = usize::try_from(i.imm).map_err(|_| "backward branch")?;
            let target = (pc + 1).checked_add(delta).ok_or("invalid target")?;
            if enclosing.get(target) != Some(&enclosing[pc]) {
                return Err("invalid branch target");
            }
        }
    }
    Ok(Program(words))
}
