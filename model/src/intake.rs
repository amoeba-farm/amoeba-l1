//! The index reporter's values into the lists, at the leader's clock (LIVE: the
//! production feed that replaces the test sequencer's fake prices).
//!
//! The reporter (`tests/testnet/cb/service/index_feed.py`) leaves one small
//! text file per market, replaced whole each time it fetches (the inbox):
//!
//! ```text
//! seq 1796300000123
//! RAMX 100000000 1796299990
//! ```
//!
//! `seq` grows with every write (the reporter's wall clock in ms); each
//! following line is a product's ticker, its value (a whole number at the
//! source's own scale: the reporter's is 6 decimals) and the source's own
//! time of it (unix seconds, 0 for none). A file without this market's
//! product is only a heartbeat.
//!
//! The leader's service takes each new file once ([`Intake::step`]). The value
//! enters the oracle the way any fetcher's does, through the rules unchanged:
//! a bonded Commit and its Reveal on the feed's source (the live genesis's
//! one head, [`crate::feed::Scenario::Live`]) by the fetcher account, at the
//! leader's clock (leader-stamped time, as every event). The claim stands
//! after the challenge window like any other and the head's value then moves
//! the contract's index. When the source has a claim in flight, or the value
//! is no newer than the one it holds (its source time and value), the file is
//! a Poke (the keeper's), so the
//! oracle's clock moves on and what falls due (a claim's finalization, the
//! listing, the close at expiry, the settlement) happens. The batch then
//! travels as every batch does: noted by each validator's service on the
//! chain, accepted at the quorum, applied by all.
use std::path::{Path, PathBuf};

use crate::feed::{fetcher, keeper};
use crate::oracle::calls::{commitment, Reveal};
use crate::oracle::records::{ClaimKind, HeadStatus, Lta};
use crate::oracle::Call;
use crate::order::{Digest32, Orderer, Submission};

/// The source the reporter's values go to (the live genesis posts one head).
pub const HEAD: u32 = 0;
/// The claim's bond: the live genesis's `claim_bond` (`feed::params`).
pub const BOND: u64 = 10;
/// Stamps of the intake's events: above every stamp the log's own ticks use.
const STAMP_BASE: u64 = 1 << 40;

/// One inbox file as read: its sequence and this product's value, if it names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observation {
    pub seq: u64,
    pub value: Option<u64>,
    /// The source's own time of the value (unix seconds), if it gave one.
    pub ts: Option<u64>,
}

/// The inbox file's text for `ticker`: None unless it carries a `seq` line.
pub fn parse(text: &str, ticker: &str) -> Option<Observation> {
    let mut seq = None;
    let mut value = None;
    let mut ts = None;
    for line in text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let mut f = line.split_whitespace();
        match (f.next(), f.next()) {
            (Some("seq"), Some(n)) => seq = n.parse().ok(),
            (Some(t), Some(v)) if t == ticker => {
                value = v.parse().ok().filter(|v: &u64| *v > 0);
                ts = f
                    .next()
                    .and_then(|t| t.parse().ok())
                    .filter(|t: &u64| *t > 0);
            }
            _ => {}
        }
    }
    Some(Observation {
        seq: seq?,
        value,
        ts,
    })
}

/// What one step did, for the status file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Took {
    /// A Commit and its Reveal of `value` on the source.
    Claim { value: u64, kind: ClaimKind },
    /// A Poke (in flight, unchanged, or no source yet).
    Poke,
}

/// The leader's intake for one market's product.
pub struct Intake {
    pub inbox: PathBuf,
    product: [u8; 32],
    ticker: String,
    /// The last file taken (kept across restarts in `seq_path`).
    pub seq: u64,
    seq_path: PathBuf,
    /// The Commit and Reveal ids of the claim in flight: no second claim until both are applied.
    inflight: Option<(Digest32, Digest32)>,
    last_clock: u64,
    /// The newest value fed, and what the last step did.
    pub fed: Option<u64>,
    pub took: Option<Took>,
    pub claims: u64,
    pub pokes: u64,
}

impl Intake {
    pub fn new(inbox: &Path, store: &Path, product: [u8; 32]) -> Self {
        let seq_path = store.join("inbox.seq");
        let seq = std::fs::read_to_string(&seq_path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        Self {
            inbox: inbox.to_path_buf(),
            product,
            ticker: crate::feed::ticker(&product),
            seq,
            seq_path,
            inflight: None,
            last_clock: 0,
            fed: None,
            took: None,
            claims: 0,
            pokes: 0,
        }
    }

    /// Reads the inbox; on a new file submits its events to the leader's orderer at `now_ms` (the leader's clock).
    pub fn step(&mut self, orderer: &mut Orderer, now_ms: u64) -> Option<Took> {
        let text = std::fs::read_to_string(&self.inbox).ok()?;
        let obs = parse(&text, &self.ticker)?;
        if obs.seq <= self.seq {
            return None;
        }
        self.seq = obs.seq;
        let tmp = self.seq_path.with_extension("tmp");
        if std::fs::write(&tmp, obs.seq.to_string()).is_ok() {
            let _ = std::fs::rename(&tmp, &self.seq_path);
        }
        Some(self.take(orderer, obs, now_ms))
    }

    /// The events for one observation (the inbox read apart: [`Intake::step`]).
    pub fn take(&mut self, orderer: &mut Orderer, obs: Observation, now_ms: u64) -> Took {
        let clock = now_ms.max(self.last_clock + 1);
        if let Some((c, r)) = self.inflight {
            if orderer.applied(&c) && orderer.applied(&r) {
                self.inflight = None;
            }
        }
        if obs.value.is_some() {
            self.fed = obs.value;
        }
        let head = orderer.service.lists.oracle_now().head(&self.product, HEAD);
        let stamp = STAMP_BASE + obs.seq.saturating_mul(4);
        // The source's own time of the value, never after the leader's clock (the claim's time); the leader's
        // clock when the source gave none.
        let source_ts = obs.ts.map_or(clock / 1000, |t| t.min(clock / 1000));
        let claim = match (obs.value, &head) {
            (Some(value), Some(h))
                if self.inflight.is_none()
                    && h.open_claims == 0
                    && (h.status == HeadStatus::Active
                        // A print moves a Live source only when it is the newer one (samples::latest). The same
                        // value at a newer source time prints too: a fresh print keeps the index (and the mark the
                        // card sees, pipe::Pipe::price_row) current; a source whose time stands still prints nothing.
                        || (h.status == HeadStatus::Live
                            && (source_ts, value) > (h.value_source_ts, h.value))) =>
            {
                Some((value, h.claim_seq, h.status))
            }
            _ => None,
        };
        let took = if let Some((value, seq, status)) = claim {
            let kind = if status == HeadStatus::Live {
                ClaimKind::Update
            } else {
                ClaimKind::Fill
            };
            let who = fetcher();
            let mut salt = [0u8; 32];
            salt[..8].copy_from_slice(&obs.seq.to_le_bytes());
            salt[8..12].copy_from_slice(&seq.to_le_bytes());
            salt[12..].copy_from_slice(&self.product[..20]);
            let reveal = Reveal {
                value,
                source_ts,
                origin: origin(&self.product),
                lta: Lta::default(),
                salt,
                evidence: Default::default(),
            };
            let commit = Submission::Oracle {
                stamp,
                signers: vec![who],
                call: Call::Commit {
                    product: self.product,
                    head: HEAD,
                    expected_seq: seq,
                    kind,
                    commit_hash: commitment(&self.product, HEAD, seq, &who, &reveal),
                    bond: BOND,
                },
            };
            let reveal = Submission::Oracle {
                stamp: stamp + 1,
                signers: vec![who],
                call: Call::Reveal {
                    product: self.product,
                    head: HEAD,
                    seq,
                    reveal,
                },
            };
            self.inflight = Some((commit.id(), reveal.id()));
            orderer.submit(clock, commit);
            // The reveal one second on: a node of its own, after the commit's.
            orderer.submit(clock + 1000, reveal);
            self.last_clock = clock + 1000;
            self.claims += 1;
            Took::Claim { value, kind }
        } else {
            orderer.submit(
                clock,
                Submission::Oracle {
                    stamp,
                    signers: vec![keeper()],
                    call: Call::Poke,
                },
            );
            self.last_clock = clock;
            self.pokes += 1;
            Took::Poke
        };
        self.took = Some(took);
        took
    }
}

/// The feed source's origin id (one origin: the reporter).
pub fn origin(product: &[u8; 32]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"amoeba/tensor/index-feed/origin/v1");
    h.update(product);
    h.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_inbox() {
        let o = |seq, value, ts| Some(Observation { seq, value, ts });
        let t = "seq 17\nRAMX 100000000\nNANDX 99 1796\n";
        assert_eq!(parse(t, "RAMX"), o(17, Some(100_000_000), None));
        assert_eq!(parse(t, "NANDX"), o(17, Some(99), Some(1796)));
        assert_eq!(parse(t, "BATX"), o(17, None, None));
        assert_eq!(parse("RAMX 5\n", "RAMX"), None);
        assert_eq!(parse("seq 3\nRAMX 0\n", "RAMX"), o(3, None, None));
    }
}
