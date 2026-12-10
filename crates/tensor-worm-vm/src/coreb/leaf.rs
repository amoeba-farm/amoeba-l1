//! The format B event leaves of a WORM_TICK event (the sink's `worm/worm_vm_auth.cuh`, its
//! `auth/record.cuh`; tensor-view `worm.rs`), pinned here byte for byte (changed 9 December:
//! the tick's fresh orders rest inside the TICK event, no slot rows).
//!
//! A TICK applied at position P whose tick placed n orders takes positions P ..= P + n, one
//! leaf each:
//!
//! ```text
//! head(p, status, filled, rested) = u64 p || u8 status || u8 0 || u16 0 || u32 0 (fills)
//!                                   || u32 filled || u32 rested || u64 0 (notional)
//! event_leaf(request, head)       = sha256(pad32("amoeba/tensor/event-leaf/b1") || request || head)
//!
//! TICK, at P:      event_leaf(sha256(pad32("amoeba/tensor/worm-vm-leaf/v2") || TICK request id
//!                                    || manifest head after the whole tick),
//!                             head(P, 2, 22, n))
//! placement j, at P + j (1 <= j <= n):
//!                  event_leaf(placement_request(P, j), head(P + j, 2, 22, j))
//! placement_request(P, j) = sha256(pad32("amoeba/tensor/worm-vm-place/v2") || u64 P || u32 j)
//! ```
//!
//! All integers little-endian; pad32 is the text zero-padded to 32 bytes. The TICK's leaf
//! binds the manifest head once, after every placement (the head commits to each placed
//! order through the worms' ownership indexes); a placement's leaf binds only the tick id
//! and its index, so the n leaves cost one short hash pair each and no manifest. The other
//! v2 rows (19-21) take `row_leaf` with their own code.
use crate::{hash, Hash};

/// The head status of a row that is not a trade (`auth.cuh` CONTROL_STATUS).
pub const CONTROL_STATUS: u8 = 2;
/// WORM_TICK, the kind every position of a tick event names in its head.
pub const KIND_TICK: u32 = 22;
pub const EVENT_LEAF_DOMAIN: &str = "amoeba/tensor/event-leaf/b1";
pub const ROW_LEAF_DOMAIN: &str = "amoeba/tensor/worm-vm-leaf/v2";
pub const PLACEMENT_DOMAIN: &str = "amoeba/tensor/worm-vm-place/v2";

pub fn pad32(text: &str) -> [u8; 32] {
    let mut d = [0u8; 32];
    d[..text.len()].copy_from_slice(text.as_bytes());
    d
}

/// tc::Outcome's first 32 bytes for a row without fills: position, status, reason 0, fills
/// 0, filled, rested, notional 0.
pub fn head(position: u64, status: u8, filled: u32, rested: u32) -> [u8; 32] {
    let mut h = [0u8; 32];
    h[..8].copy_from_slice(&position.to_le_bytes());
    h[8] = status;
    h[16..20].copy_from_slice(&filled.to_le_bytes());
    h[20..24].copy_from_slice(&rested.to_le_bytes());
    h
}

/// A format B event leaf with no fill records.
pub fn event_leaf(request: &Hash, head: &[u8; 32]) -> Hash {
    hash(&[&pad32(EVENT_LEAF_DOMAIN), request, head])
}

/// The leaf of an applied v2 row (kinds 19-22) at `position`: its request id bound to the
/// manifest head after the row (for a TICK: after the whole tick), `code` in `rested`.
pub fn row_leaf(manifest_head: &Hash, request: &Hash, position: u64, kind: u32, code: u32) -> Hash {
    let bound = hash(&[&pad32(ROW_LEAF_DOMAIN), request, manifest_head]);
    event_leaf(&bound, &head(position, CONTROL_STATUS, kind, code))
}

/// What placement `j` (from 1) of the tick at position `tick_id` binds in place of a
/// request id (its receipt's request too).
pub fn placement_request(tick_id: u64, j: u32) -> Hash {
    hash(&[
        &pad32(PLACEMENT_DOMAIN),
        &tick_id.to_le_bytes(),
        &j.to_le_bytes(),
    ])
}

/// The leaf at position `tick_id + j`: the tick's j-th placed order.
pub fn placement_leaf(tick_id: u64, j: u32) -> Hash {
    event_leaf(
        &placement_request(tick_id, j),
        &head(tick_id + u64::from(j), CONTROL_STATUS, KIND_TICK, j),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(h: &[u8]) -> String {
        h.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn placement_leaf_bytes_are_pinned() {
        // The preimages, byte by byte.
        let mut request = pad32(PLACEMENT_DOMAIN).to_vec();
        request.extend_from_slice(&[0x39, 0x30, 0, 0, 0, 0, 0, 0]); // tick id 12,345
        request.extend_from_slice(&[3, 0, 0, 0]); // j = 3
        assert_eq!(request.len(), 44);
        assert_eq!(hash(&[&request]), placement_request(12_345, 3));
        let mut h = [0u8; 32];
        h[..8].copy_from_slice(&12_348u64.to_le_bytes());
        h[8] = 2;
        h[16] = 22;
        h[20] = 3;
        assert_eq!(h, head(12_348, CONTROL_STATUS, KIND_TICK, 3));
        let leaf = hash(&[
            b"amoeba/tensor/event-leaf/b1\0\0\0\0\0",
            &placement_request(12_345, 3),
            &h,
        ]);
        assert_eq!(leaf, placement_leaf(12_345, 3));
        // The digests themselves (computed apart from this crate, with Python's hashlib).
        assert_eq!(
            hex(&placement_request(12_345, 3)),
            "0a4b83f389be7fddbf27a2bd8767d4d1e7a16c14d99996fff683163692436047"
        );
        assert_eq!(
            hex(&placement_leaf(12_345, 3)),
            "aed13a25488608328a42514ce18aed74c4cc36b7a8fefa88abac67fa33c0bbb8"
        );
        assert_eq!(
            hex(&placement_leaf(1, 1)),
            "e61e0236891edc2528384302d3faeb2501fa67a261c7f9b6d5a73fce7d82afe1"
        );
    }

    #[test]
    fn tick_leaf_bytes_are_pinned() {
        // A TICK at 12,345 that placed 3: its code (rested) is the count; manifest head
        // 00 01 .. 1f, request id aa x 32.
        let manifest: Hash = core::array::from_fn(|i| i as u8);
        assert_eq!(
            hex(&row_leaf(&manifest, &[0xaa; 32], 12_345, KIND_TICK, 3)),
            "e34b96d234aec2d77b240e5842d34d974e5bb8d5ae8c7884eec37c3e25fdc132"
        );
    }
}
