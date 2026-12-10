//! Ordered staging of WORM_UPLOAD_PART requests. A part grants no authority: it is
//! indexed by its request id, and only a later signed REGISTER or UPDATE_WEIGHTS that
//! names the chain's head id consumes it. Identical parts are idempotent; conflicting
//! bytes have different ids and never overwrite a part. A full store refuses new parts
//! (backpressure before ordering) and never evicts one.
use super::wire::{part_count, Part, PART_PAYLOAD_BYTES};
use crate::Hash;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Staged {
    /// A new part took a slot.
    Added,
    /// The identical part was already staged; nothing changed.
    Present,
    /// No free slot: refused, nothing changed.
    Full,
}

/// Why a chain walk found no complete object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Incomplete {
    MissingPart,
    WrongIndex,
    WrongObject,
    WrongLength,
    WrongOwner,
    /// The chain ends early or continues past its declared length.
    BadLink,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Staging {
    parts: BTreeMap<Hash, Part>,
    capacity: usize,
}
impl Staging {
    pub fn new(capacity: usize) -> Self {
        Self {
            parts: BTreeMap::new(),
            capacity,
        }
    }
    pub fn len(&self) -> usize {
        self.parts.len()
    }
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// The parts `owner` has staged.
    pub fn owned(&self, owner: u32) -> usize {
        self.parts.values().filter(|p| p.account == owner).count()
    }
    pub fn get(&self, id: &Hash) -> Option<&Part> {
        self.parts.get(id)
    }
    /// Staged ids in ascending byte order (the manifest's order).
    pub fn ids(&self) -> impl Iterator<Item = &Hash> {
        self.parts.keys()
    }
    pub fn stage(&mut self, part: Part) -> Staged {
        if self.parts.contains_key(&part.id) {
            return Staged::Present;
        }
        if self.parts.len() >= self.capacity {
            return Staged::Full;
        }
        self.parts.insert(part.id, part);
        Staged::Added
    }

    /// Walk the chain from `head`: exactly the declared number of parts, successive
    /// indices from 0, the same object type and length throughout, all at this chain,
    /// market and account, ending in a zero link. Returns the object bytes and the ids
    /// it used (in index order). Nothing changes.
    pub fn assemble(
        &self,
        head: &Hash,
        chain: &Hash,
        market: u32,
        account: u32,
        object: u32,
    ) -> Result<(Vec<u8>, Vec<Hash>), Incomplete> {
        let first = self.parts.get(head).ok_or(Incomplete::MissingPart)?;
        if first.object != object {
            return Err(Incomplete::WrongObject);
        }
        let len = first.total_len as usize;
        let count = part_count(len);
        let mut bytes = Vec::with_capacity(count * PART_PAYLOAD_BYTES);
        let mut ids = Vec::with_capacity(count);
        let mut id = *head;
        for index in 0..count {
            if index > 0 && id == [0; 32] {
                return Err(Incomplete::BadLink);
            }
            let part = self.parts.get(&id).ok_or(Incomplete::MissingPart)?;
            if part.chain != *chain || part.market != market || part.account != account {
                return Err(Incomplete::WrongOwner);
            }
            if part.object != object {
                return Err(Incomplete::WrongObject);
            }
            if part.total_len as usize != len {
                return Err(Incomplete::WrongLength);
            }
            if part.index as usize != index {
                return Err(Incomplete::WrongIndex);
            }
            bytes.extend_from_slice(&part.payload[..part.used()]);
            ids.push(id);
            id = part.next;
        }
        // parse_part already ties a zero link to the last index; a staged chain can still
        // not end where its length says only if that invariant is broken.
        if id != [0; 32] {
            return Err(Incomplete::BadLink);
        }
        Ok((bytes, ids))
    }

    /// Drop the parts an applied operation consumed.
    pub fn consume(&mut self, ids: &[Hash]) {
        for id in ids {
            self.parts.remove(id);
        }
    }
}
