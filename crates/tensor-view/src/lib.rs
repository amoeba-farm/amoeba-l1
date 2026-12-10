#![recursion_limit = "256"]
//! `tensor-view`: a read-only, client-side reader of the Amoeba L1's certified
//! history, after the fact. It reads journal archive files and the node's
//! stdout lines that are mirrored to this VM, re-derives books, fills and
//! balances by replaying the certified events for display, cross-checks that
//! replay against the chain's own reports, and serves the result over HTTP in
//! the shapes the dev website reads.
//!
//! It is not a validator, not a reference matcher and not part of the chain:
//! nothing it computes goes back to the chain, and it has no way in for
//! orders. See README.md.
pub mod api;
pub mod auth;
pub mod chain;
pub mod framing;
pub mod journal;
pub mod market;
pub mod mirror;
pub mod report;
pub mod server;
pub mod worm;
