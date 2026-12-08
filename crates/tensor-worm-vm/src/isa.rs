//! Instruction encoding and assembler. Branch immediates count words from the next pc.
use crate::Error;
const D: u64 = 0xf00;
const A: u64 = 0xf000;
const B: u64 = 0xf0000;
const X: u64 = 0xff000000;
const I: u64 = 0xffffffff00000000;
macro_rules! opcodes {
    ($($op:ident=$code:literal ($mask:expr)),+ $(,)?) => {
        #[repr(u8)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Op { $($op=$code),+ }
        impl Op {
            pub(crate) fn mask(self)->u64 { (match self {$(Self::$op=>$mask),+})|0xff }
        }
        impl TryFrom<u8> for Op {
            type Error=Error;
            fn try_from(code:u8)->Result<Self,Error>{ match code { $($code=>Ok(Self::$op),)+ _=>Err("unknown opcode") } }
        }
    };
}
opcodes! {
    Add=0x01(D|A|B),Sub=0x02(D|A|B),Mul=0x03(D|A|B),Div=0x04(D|A|B),Mod=0x05(D|A|B),
    And=0x06(D|A|B),Or=0x07(D|A|B),Xor=0x08(D|A|B),Shl=0x09(D|A|B),ShrU=0x0a(D|A|B),Sar=0x0b(D|A|B),
    Sadd=0x0c(D|A|B),Ssub=0x0d(D|A|B),Smul=0x0e(D|A|B),Q16Mul=0x0f(D|A|B),Clamp=0x10(D|A|B|I),
    Mov=0x11(D|A),Movi=0x12(D|I),MoviHi=0x13(D|I),
    CmpEq=0x14(D|A|B),CmpNe=0x15(D|A|B),CmpLt=0x16(D|A|B),CmpLe=0x17(D|A|B),CmpGt=0x18(D|A|B),CmpGe=0x19(D|A|B),
    Ld8=0x20(D|A|I),Ld8u=0x21(D|A|I),Ld16=0x22(D|A|I),Ld32=0x23(D|A|I),Ld64=0x24(D|A|I),
    St8=0x25(A|B|I),St16=0x26(A|B|I),St32=0x27(A|B|I),St64=0x28(A|B|I),
    Jmp=0x30(I),Jz=0x31(A|I),Jnz=0x32(A|I),LoopBegin=0x33(I),LoopEnd=0x34(0),
    EmitOrder=0x40(A),Precompile=0x41(X),Halt=0x42(0),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Instruction {
    pub op: Op,
    pub dst: u8,
    pub a: u8,
    pub b: u8,
    pub flags: u8,
    pub aux: u8,
    pub imm: i32,
}
impl Instruction {
    pub fn encode(self) -> [u8; 8] {
        assert!([self.dst, self.a, self.b, self.flags]
            .into_iter()
            .all(|v| v < 16));
        let [i, j, k, l] = self.imm.to_le_bytes();
        [
            self.op as u8,
            self.dst | self.a << 4,
            self.b | self.flags << 4,
            self.aux,
            i,
            j,
            k,
            l,
        ]
    }
    pub fn decode(bytes: [u8; 8]) -> Result<Self, Error> {
        Ok(Self {
            op: Op::try_from(bytes[0])?,
            dst: bytes[1] & 15,
            a: bytes[1] >> 4,
            b: bytes[2] & 15,
            flags: bytes[2] >> 4,
            aux: bytes[3],
            imm: i32::from_le_bytes(bytes[4..].try_into().unwrap()),
        })
    }
}
#[derive(Default, Clone)]
pub struct Assembler(Vec<Instruction>);
impl Assembler {
    pub fn word(&mut self, op: Op, dst: u8, a: u8, b: u8, imm: i32) -> &mut Self {
        self.0.push(Instruction {
            op,
            dst,
            a,
            b,
            imm,
            aux: 0,
            flags: 0,
        });
        self
    }
    pub fn alu(&mut self, op: Op, dst: u8, a: u8, b: u8) -> &mut Self {
        self.word(op, dst, a, b, 0)
    }
    pub fn constant(&mut self, dst: u8, value: i64) -> &mut Self {
        self.word(Op::Movi, dst, 0, 0, value as i32);
        if i64::from(value as i32) != value {
            self.word(Op::MoviHi, dst, 0, 0, (value >> 32) as i32);
        }
        self
    }
    pub fn load(&mut self, op: Op, dst: u8, base: u8, offset: i32) -> &mut Self {
        self.word(op, dst, base, 0, offset)
    }
    pub fn store(&mut self, op: Op, base: u8, src: u8, offset: i32) -> &mut Self {
        self.word(op, 0, base, src, offset)
    }
    pub fn emit(&mut self, base: u8) -> &mut Self {
        self.word(Op::EmitOrder, 0, base, 0, 0)
    }
    pub fn call(&mut self, id: u8) -> &mut Self {
        self.0.push(Instruction {
            op: Op::Precompile,
            dst: 0,
            a: 0,
            b: 0,
            flags: 0,
            aux: id,
            imm: 0,
        });
        self
    }
    pub fn halt(&mut self) -> &mut Self {
        self.word(Op::Halt, 0, 0, 0, 0)
    }
    /// Run the body if the register is nonzero. Patch the forward displacement in words.
    pub fn if_nonzero(&mut self, reg: u8, body: impl FnOnce(&mut Self)) -> &mut Self {
        let at = self.0.len();
        self.word(Op::Jz, 0, reg, 0, 0);
        body(self);
        self.0[at].imm = (self.0.len() - at - 1).try_into().unwrap();
        self
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.0.iter().flat_map(|i| i.encode()).collect()
    }
}
