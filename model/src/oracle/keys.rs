//! Where each record lives: BLAKE3 of the oracle's domain, the record's kind
//! and what identifies it (each part length-prefixed), as an address of the
//! the oracle list's record store. The keys are the model's own: nothing
//! here is a Solana address.
use std::sync::LazyLock;

use borsh::{BorshDeserialize, BorshSerialize};

use crate::Id;

/// Where a record lives in the oracle list's store.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    BorshSerialize,
    BorshDeserialize,
)]
pub struct Key(pub [u8; 32]);

impl AsRef<[u8]> for Key {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

const DOMAIN: &[u8] = b"ameba-chain/oracle/";

fn key(kind: &str, parts: &[&[u8]]) -> Key {
    // One call over the whole input (short inputs: one compression, and no
    // incremental hasher to set up); the same bytes as fed in pieces.
    let mut b = [0u8; 192];
    let mut n = 0;
    let mut put = |x: &[u8]| {
        b[n..n + x.len()].copy_from_slice(x);
        n += x.len();
    };
    put(DOMAIN);
    put(kind.as_bytes());
    for p in parts {
        put(&(p.len() as u32).to_le_bytes());
        put(p);
    }
    Key(*blake3::hash(&b[..n]).as_bytes())
}

static CONFIG: LazyLock<Key> = LazyLock::new(|| key("config", &[]));
static AGENDA_DAYS: LazyLock<Key> = LazyLock::new(|| key("agenda-days", &[]));

pub fn config() -> Key {
    *CONFIG
}

pub fn board(product: &[u8; 32]) -> Key {
    key("board", &[product])
}

/// A board's currency ([`crate::oracle::records::Currency`]); absent: USDC.
pub fn board_currency(product: &[u8; 32]) -> Key {
    key("board-currency", &[product])
}

pub fn head(product: &[u8; 32], head: u32) -> Key {
    key("head", &[product, &head.to_le_bytes()])
}

pub fn delegation(product: &[u8; 32], head: u32, owner: &Id) -> Key {
    key("delegation", &[product, &head.to_le_bytes(), &owner.0])
}

pub fn claim(product: &[u8; 32], head: u32, seq: u32) -> Key {
    key("claim", &[product, &head.to_le_bytes(), &seq.to_le_bytes()])
}

/// The period of `product` expiring at `expiry` (the oracle interface found
/// it at a Solana program address; here it is a key like any other).
pub fn period(product: &[u8; 32], expiry: u64) -> Key {
    key("period", &[product, &expiry.to_le_bytes()])
}

/// The contract on `period`.
pub fn contract(period: &Key) -> Key {
    key("contract", &[period.as_ref()])
}

/// A board's prize epoch: the calendar month `month` (`time::month_id`).
pub fn epoch(product: &[u8; 32], month: u32) -> Key {
    key("epoch", &[product, &month.to_le_bytes()])
}

pub fn object(commitment: &[u8; 32]) -> Key {
    key("object", &[commitment])
}

/// What falls due on day `day` (unix days).
pub fn agenda(day: u64) -> Key {
    key("agenda", &[&day.to_le_bytes()])
}

/// The days the agenda holds anything for.
pub fn agenda_days() -> Key {
    *AGENDA_DAYS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_call_hashes_the_same_bytes_as_the_pieces() {
        let owner = Id([3; 32]);
        let mut h = blake3::Hasher::new();
        h.update(DOMAIN);
        h.update(b"delegation");
        for p in [&[1u8; 32][..], &5u32.to_le_bytes(), &owner.0] {
            h.update(&(p.len() as u32).to_le_bytes());
            h.update(p);
        }
        assert_eq!(
            delegation(&[1; 32], 5, &owner),
            Key(*h.finalize().as_bytes())
        );
        assert_ne!(head(&[1; 32], 5), board(&[1; 32]));
    }
}
