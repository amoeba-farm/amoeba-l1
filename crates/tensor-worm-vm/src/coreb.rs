//! The Core B embedding of Worm VM v2 (`docs/worm.md`, section 6;
//! Slices 1 and 2): the public request kinds 19-21, ordered staging of upload parts, the
//! funded registry with stake escrow and owner binding, the canonical manifest, and the
//! funded tick adapter on Core B's tick grid. This is the offline reference the CUDA
//! implementation (`kernels/worm_vm/coreb/`) is compared with byte for byte.
pub mod bundle;
pub mod fixtures;
pub mod leaf;
pub mod manifest;
pub mod market;
pub mod registry;
pub mod replay;
pub mod staging;
pub mod wire;
