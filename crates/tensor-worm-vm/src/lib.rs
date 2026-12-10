//! Offline executable specification for Worm VM v2.
#![forbid(unsafe_code)]
pub mod abi;
pub mod coreb;
pub mod examples;
pub mod isa;
pub mod luts;
pub mod precompiles;
pub mod tick;
pub mod verifier;
pub mod vm;

pub type Error = &'static str;
pub type Hash = [u8; 32];
pub fn hash(parts: &[&[u8]]) -> Hash {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    for bytes in parts {
        digest.update(bytes);
    }
    digest.finalize().into()
}
mod memory;
pub mod vectors;
