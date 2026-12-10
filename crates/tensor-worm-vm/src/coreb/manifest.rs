//! The canonical registry/ledger manifest of one market's v2 bank (plan, "State needed to
//! resume"): everything a verifier needs to resume or reactivate a worm that the active
//! subroot does not bind. Fixed little-endian fields, explicit counts, every list sorted
//! by its key, no padding bytes other than the zero fields named here. Code and weights
//! are bound through the headers' domain-separated hashes and travel as blobs.
//!
//! ```text
//! manifest  = "WVMMAN02" u32 version=1 u32 market chain[32] u64 last_tick
//!             u64 last_time_ms u64 epoch
//!             params: u64 min_slot_stake u64 notional_per_amba u32 levels_base u32 levels_step
//!                     u32 levels_max u32 fault_limit u64 epoch_ms
//!             u16 mark_tick u8 mark_present u8 0 u32 0
//!             tape: 8 x TradeEntry[24]
//!             u32 n_funds   { u32 owner u32 0 u64 available u64 unstaking u64 unlock_epoch }*
//!                                                                      ascending owner
//!             u32 n_allocs  { u32 sub_account u32 owner }*            ascending sub_account
//!             u32 n_worms   { header[152] u32 owner u32 sub_account
//!                             i64 basis_lots i128 basis_cost u32 faults
//!                             u32 n_orders { u32 client_id u8 side u8 flags u16 tick
//!                                            u64 position u32 remaining u32 0 }*  ascending client_id
//!                             u32 state_len state[state_len] }*      ascending worm_id
//!             u32 n_parts   { id[32] }*                               ascending id bytes
//!             u32 n_amba    { u32 owner u32 0 u64 received u64 sent }* ascending owner
//!             u32 0
//!             (n_amba was a reserved 0 until 9 December: a bank without bridged AMBA writes the same bytes)
//! chunk_k   = manifest[2048 k .. 2048 (k + 1)]                       (the last one shorter)
//! head      = sha256("amoeba/tensor/worm-manifest/v3"
//!                    || sha256("amoeba/tensor/worm-manifest-chunk/v3" || chunk_0) || ...
//!                    || sha256("amoeba/tensor/worm-manifest-chunk/v3" || chunk_(m-1))
//!                    || u64 manifest bytes)
//! ```
//! The head is hashed in chunks so that a tick on the walk's grid hashes them side by side
//! (9 December card run: the whole manifest of 80 worms, 29,968 bytes, hashed on one thread
//! was 2 of a tick's 2.7 ms; `bank.cuh` manifest_chunk).
//! Staged parts are bound by id: an id is the hash of the part's signed bytes. The last
//! two words are zero: they held the open slot group (next slot, pending placements) until
//! a tick's orders rested inside its own event (9 December); kept, so the carried form
//! (`carry.cuh`, `worm_vm_section.py`) reads as before.
use super::registry::Bank;
use crate::{hash, Hash};

pub const MAGIC: &[u8; 8] = b"WVMMAN02";
pub const DOMAIN: &[u8] = b"amoeba/tensor/worm-manifest/v3";
pub const CHUNK_DOMAIN: &[u8] = b"amoeba/tensor/worm-manifest-chunk/v3";
pub const CHUNK: usize = 2048;

pub fn encode(bank: &Bank) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&bank.market.to_le_bytes());
    b.extend_from_slice(&bank.chain);
    b.extend_from_slice(&bank.last_tick.to_le_bytes());
    b.extend_from_slice(&bank.last_time_ms.to_le_bytes());
    b.extend_from_slice(&bank.epoch.to_le_bytes());
    let p = &bank.params;
    b.extend_from_slice(&p.min_slot_stake.to_le_bytes());
    b.extend_from_slice(&p.notional_per_amba.to_le_bytes());
    for v in [p.levels_base, p.levels_step, p.levels_max, p.fault_limit] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&p.epoch_ms.to_le_bytes());
    b.extend_from_slice(&bank.mark.unwrap_or(0).to_le_bytes());
    b.push(u8::from(bank.mark.is_some()));
    b.push(0);
    b.extend_from_slice(&0u32.to_le_bytes());
    for t in &bank.tape {
        b.extend_from_slice(&t.to_bytes());
    }
    b.extend_from_slice(&(bank.funds.len() as u32).to_le_bytes());
    for (owner, f) in &bank.funds {
        b.extend_from_slice(&owner.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&f.available.to_le_bytes());
        b.extend_from_slice(&f.unstaking.to_le_bytes());
        b.extend_from_slice(&f.unlock_epoch.to_le_bytes());
    }
    b.extend_from_slice(&(bank.allocations.len() as u32).to_le_bytes());
    for (sub, owner) in &bank.allocations {
        b.extend_from_slice(&sub.to_le_bytes());
        b.extend_from_slice(&owner.to_le_bytes());
    }
    b.extend_from_slice(&(bank.worms.len() as u32).to_le_bytes());
    for w in bank.worms.values() {
        b.extend_from_slice(&w.header.to_bytes());
        b.extend_from_slice(&w.owner.to_le_bytes());
        b.extend_from_slice(&w.sub_account.to_le_bytes());
        b.extend_from_slice(&w.basis_lots.to_le_bytes());
        b.extend_from_slice(&(w.basis_cost as u128).to_le_bytes());
        b.extend_from_slice(&w.faults.to_le_bytes());
        b.extend_from_slice(&(w.orders.len() as u32).to_le_bytes());
        for (client, o) in &w.orders {
            b.extend_from_slice(&client.to_le_bytes());
            b.push(o.side);
            b.push(o.flags);
            b.extend_from_slice(&o.tick.to_le_bytes());
            b.extend_from_slice(&o.position.to_le_bytes());
            b.extend_from_slice(&o.remaining.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes());
        }
        b.extend_from_slice(&(w.state.len() as u32).to_le_bytes());
        b.extend_from_slice(&w.state);
    }
    let ids: Vec<&Hash> = bank.staging.ids().collect();
    b.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for id in ids {
        b.extend_from_slice(id);
    }
    // The owners' bridged AMBA in the first of the two words that were reserved: none writes 05d36d1c9's bytes.
    b.extend_from_slice(&(bank.amba.len() as u32).to_le_bytes());
    for (owner, a) in &bank.amba {
        b.extend_from_slice(&owner.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&a.received.to_le_bytes());
        b.extend_from_slice(&a.sent.to_le_bytes());
    }
    b.extend_from_slice(&0u32.to_le_bytes());
    b
}

pub fn head(bank: &Bank) -> Hash {
    head_of(&encode(bank))
}

/// The head of a manifest's bytes (module doc).
pub fn head_of(manifest: &[u8]) -> Hash {
    let parts: Vec<Hash> = manifest
        .chunks(CHUNK)
        .map(|c| hash(&[CHUNK_DOMAIN, c]))
        .collect();
    let len = (manifest.len() as u64).to_le_bytes();
    let mut all: Vec<&[u8]> = vec![DOMAIN];
    all.extend(parts.iter().map(|d| &d[..]));
    all.push(&len);
    hash(&all)
}

#[cfg(test)]
mod tests {
    use super::head_of;

    // The chunk edges, the same bytes (byte i = 7 i + 3) and values in carry_selftest.cu chunk_boundaries and
    // test_worm_vm_carry.py: one head on the host, the card and the Python reader.
    #[test]
    fn head_at_chunk_edges() {
        for (n, want) in [
            (
                1usize,
                "a209cd21ef9abbf9146f3459f0a34d1f9accbd98ab2a4febaf0bc2cdb4958cec",
            ),
            (
                2047,
                "7b55939506d01133c11e54df898adb78fd90ed698d3aab2b7bd535ae80b6c18e",
            ),
            (
                2048,
                "5a9f7307480801647a149dcfc9a7fd3c45faa56f43905dac819c89e142611a38",
            ),
            (
                2049,
                "e12a962b18c4167dfcb9ab87798baab673a14d63fa61f5c852f1eacc1b4f2b2f",
            ),
            (
                4096,
                "2c5b54f1dca12b599bf411a798e3e1ac03d64c9066725b1e0bd19804df7eed1e",
            ),
            (
                6000,
                "931723f0ce10bc76415febcc8f2741fdcafbb1c53d7f61bf132526cf42b82bab",
            ),
        ] {
            let bytes: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
            let got: String = head_of(&bytes).iter().map(|b| format!("{b:02x}")).collect();
            assert_eq!(got, want, "{n} bytes");
        }
    }
}
