use crate::abi::Status;
use std::ops::Range;
pub(crate) struct Memory<'a> {
    pub context: &'a [u8],
    pub weights: &'a [u8],
    pub state: Vec<u8>,
    pub scratch: Vec<u8>,
}
#[derive(Clone)]
pub(crate) struct Span {
    region: u8,
    bytes: Range<usize>,
}
impl Span {
    pub fn overlaps(&self, other: &Self) -> bool {
        self.region == other.region
            && self.bytes.start.max(other.bytes.start) < self.bytes.end.min(other.bytes.end)
    }
}
impl Memory<'_> {
    fn region(&self, tag: u8) -> &[u8] {
        match tag {
            0 => self.context,
            1 => self.weights,
            2 => &self.state,
            _ => &self.scratch,
        }
    }
    pub fn span(
        &self,
        base: i64,
        delta: i64,
        n: u64,
        align: u64,
        write: bool,
    ) -> Result<Span, Status> {
        let addr = u32::try_from(base).map_err(|_| Status::MemOob)?;
        let tag = (addr >> 30) as u8;
        let offset = u64::from(addr & 0x3fff_ffff)
            .checked_add_signed(delta)
            .ok_or(Status::MemOob)?;
        let len = self.region(tag).len() as u64;
        if offset > len || n > len - offset || !offset.is_multiple_of(align) {
            return Err(Status::MemOob);
        }
        if write && tag < 2 {
            return Err(Status::MemRo);
        }
        Ok(Span {
            region: tag,
            bytes: offset as usize..(offset + n) as usize,
        })
    }
    pub fn get(&self, s: &Span) -> &[u8] {
        &self.region(s.region)[s.bytes.clone()]
    }
    pub fn get_mut(&mut self, s: &Span) -> &mut [u8] {
        let region = match s.region {
            2 => &mut self.state,
            3 => &mut self.scratch,
            _ => unreachable!(),
        };
        &mut region[s.bytes.clone()]
    }
}
