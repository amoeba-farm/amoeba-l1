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

/// A keyed inbox line: the source's key, its value and the source's own time (each when given).
pub type KeyedLine = (String, Option<u64>, Option<u64>);

/// Every keyed line of an inbox file (`TICKER.KEY VALUE [TS]`, a board definition's sources): its sequence, then
/// (key, value, source time) per line, in the file's order. None unless it carries a `seq` line.
pub fn parse_keyed(text: &str) -> Option<(u64, Vec<KeyedLine>)> {
    let mut seq = None;
    let mut out = Vec::new();
    for line in text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let mut f = line.split_whitespace();
        match (f.next(), f.next()) {
            (Some("seq"), Some(n)) => seq = n.parse().ok(),
            (Some(k), Some(v)) if k.contains('.') => {
                let value = v.parse().ok().filter(|v: &u64| *v > 0);
                let ts = f
                    .next()
                    .and_then(|t| t.parse().ok())
                    .filter(|t: &u64| *t > 0);
                out.push((k.to_string(), value, ts));
            }
            _ => {}
        }
    }
    Some((seq?, out))
}

/// What one step did, for the status file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Took {
    /// A Commit and its Reveal of `value` on the source.
    Claim { value: u64, kind: ClaimKind },
    /// A Commit and its Reveal on each of `count` sources (more than one; a board definition's).
    Claims { count: u32 },
    /// A Poke (in flight, unchanged, or no source yet).
    Poke,
}

/// One source the intake feeds.
#[derive(Clone, Debug)]
pub struct Feed {
    /// The inbox's name for it: the ticker (the one-source live board), or `TICKER.KEY` (a board definition's).
    pub key: String,
    pub head: u32,
    /// The Commit and Reveal ids of its claim in flight: no second claim until both are applied.
    inflight: Option<(Digest32, Digest32)>,
    /// The newest value fed.
    pub fed: Option<u64>,
    pub fed_ts: Option<u64>,
    pub claims: u64,
}

/// The leader's intake for one market's product.
pub struct Intake {
    pub inbox: PathBuf,
    product: [u8; 32],
    /// The sources, by head; `keyed` when they are a board definition's (`TICKER.KEY` lines).
    pub feeds: Vec<Feed>,
    keyed: bool,
    /// The last file taken (kept across restarts in `seq_path`).
    pub seq: u64,
    seq_path: PathBuf,
    last_clock: u64,
    /// The newest value fed (the first source's), and what the last step did.
    pub fed: Option<u64>,
    pub took: Option<Took>,
    pub claims: u64,
    pub pokes: u64,
}

/// Stamps of a keyed intake's events: a file's at `KEYED_BASE + seq * KEYED_SPAN`, two per source and the poke.
const KEYED_BASE: u64 = 1 << 41;
const KEYED_SPAN: u64 = 512;

impl Intake {
    /// The one-source live board: the ticker's line feeds [`HEAD`].
    pub fn new(inbox: &Path, store: &Path, product: [u8; 32]) -> Self {
        let ticker = crate::feed::ticker(&product);
        Self::with_feeds(inbox, store, product, vec![(ticker, HEAD)], false)
    }

    /// A board definition's sources: `TICKER.KEY` feeds the definition's head for KEY.
    pub fn for_board(inbox: &Path, store: &Path, board: &crate::board::BoardDef) -> Self {
        let feeds = board
            .sources
            .iter()
            .enumerate()
            .map(|(h, s)| (format!("{}.{}", board.product, s.key), h as u32))
            .collect();
        Self::with_feeds(inbox, store, board.product_id(), feeds, true)
    }

    fn with_feeds(
        inbox: &Path,
        store: &Path,
        product: [u8; 32],
        feeds: Vec<(String, u32)>,
        keyed: bool,
    ) -> Self {
        assert!(
            (feeds.len() as u64) * 2 < KEYED_SPAN - 1,
            "a keyed intake's stamps hold its sources"
        );
        let seq_path = store.join("inbox.seq");
        let seq = std::fs::read_to_string(&seq_path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        Self {
            inbox: inbox.to_path_buf(),
            product,
            feeds: feeds
                .into_iter()
                .map(|(key, head)| Feed {
                    key,
                    head,
                    inflight: None,
                    fed: None,
                    fed_ts: None,
                    claims: 0,
                })
                .collect(),
            keyed,
            seq,
            seq_path,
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
        let (seq, values) = if self.keyed {
            let (seq, lines) = parse_keyed(&text)?;
            let values = lines
                .into_iter()
                .filter_map(|(k, v, ts)| {
                    let i = self.feeds.iter().position(|f| f.key == k)?;
                    Some((i, v, ts))
                })
                .collect();
            (seq, values)
        } else {
            let obs = parse(&text, &self.feeds[0].key)?;
            (obs.seq, vec![(0, obs.value, obs.ts)])
        };
        if seq <= self.seq {
            return None;
        }
        self.seq = seq;
        let tmp = self.seq_path.with_extension("tmp");
        if std::fs::write(&tmp, seq.to_string()).is_ok() {
            let _ = std::fs::rename(&tmp, &self.seq_path);
        }
        Some(self.take_values(orderer, seq, &values, now_ms))
    }

    /// The events for one observation of the first source (the inbox read apart: [`Intake::step`]).
    pub fn take(&mut self, orderer: &mut Orderer, obs: Observation, now_ms: u64) -> Took {
        self.take_values(orderer, obs.seq, &[(0, obs.value, obs.ts)], now_ms)
    }

    fn stamps(&self, seq: u64, i: usize) -> (u64, u64) {
        if self.keyed {
            let s = KEYED_BASE + seq.saturating_mul(KEYED_SPAN) + 2 * i as u64;
            (s, s + 1)
        } else {
            let s = STAMP_BASE + seq.saturating_mul(4);
            (s, s + 1)
        }
    }

    fn poke_stamp(&self, seq: u64) -> u64 {
        if self.keyed {
            KEYED_BASE + seq.saturating_mul(KEYED_SPAN) + KEYED_SPAN - 1
        } else {
            STAMP_BASE + seq.saturating_mul(4)
        }
    }

    /// The events for one file's values (feed index, value, source time): a Commit and its Reveal on each source
    /// whose value is new, else one Poke.
    pub fn take_values(
        &mut self,
        orderer: &mut Orderer,
        seq: u64,
        values: &[(usize, Option<u64>, Option<u64>)],
        now_ms: u64,
    ) -> Took {
        let clock = now_ms.max(self.last_clock + 1);
        for f in &mut self.feeds {
            if let Some((c, r)) = f.inflight {
                if orderer.applied(&c) && orderer.applied(&r) {
                    f.inflight = None;
                }
            }
        }
        // The source's own time of the value, never after the leader's clock (the claim's time); the leader's
        // clock when the source gave none.
        let source_ts_of = |ts: Option<u64>| ts.map_or(clock / 1000, |t| t.min(clock / 1000));
        let mut claimed: Vec<(u64, ClaimKind)> = Vec::new();
        for &(i, value, ts) in values {
            let Some(feed) = self.feeds.get(i) else {
                continue;
            };
            let head_no = feed.head;
            if value.is_some() {
                let f = &mut self.feeds[i];
                f.fed = value;
                f.fed_ts = ts;
            }
            let head = orderer
                .service
                .lists
                .oracle_now()
                .head(&self.product, head_no);
            let source_ts = source_ts_of(ts);
            let claim = match (value, &head) {
                (Some(value), Some(h))
                    if self.feeds[i].inflight.is_none()
                        && h.open_claims == 0
                        && (h.status == HeadStatus::Active
                            // A print moves a Live source only when it is the newer one (samples::latest). The same
                            // value at a newer source time prints too: a fresh print keeps the index (and the mark the
                            // card sees, pipe::Pipe::price_row) current; a source whose time stands still prints
                            // nothing.
                            || (h.status == HeadStatus::Live
                                && (source_ts, value) > (h.value_source_ts, h.value))) =>
                {
                    Some((value, h.claim_seq, h.status))
                }
                _ => None,
            };
            let Some((value, claim_seq, status)) = claim else {
                continue;
            };
            let kind = if status == HeadStatus::Live {
                ClaimKind::Update
            } else {
                ClaimKind::Fill
            };
            let who = fetcher();
            let mut salt = [0u8; 32];
            salt[..8].copy_from_slice(&seq.to_le_bytes());
            salt[8..12].copy_from_slice(&claim_seq.to_le_bytes());
            if self.keyed {
                salt[12..16].copy_from_slice(&head_no.to_le_bytes());
                salt[16..].copy_from_slice(&self.product[..16]);
            } else {
                salt[12..].copy_from_slice(&self.product[..20]);
            }
            let reveal = Reveal {
                value,
                source_ts,
                origin: if self.keyed {
                    origin_of(&self.product, &self.feeds[i].key)
                } else {
                    origin(&self.product)
                },
                lta: Lta::default(),
                salt,
                evidence: Default::default(),
            };
            let (commit_stamp, reveal_stamp) = self.stamps(seq, i);
            let commit = Submission::Oracle {
                stamp: commit_stamp,
                signers: vec![who],
                call: Call::Commit {
                    product: self.product,
                    head: head_no,
                    expected_seq: claim_seq,
                    kind,
                    commit_hash: commitment(&self.product, head_no, claim_seq, &who, &reveal),
                    bond: orderer
                        .service
                        .lists
                        .oracle_now()
                        .board(&self.product)
                        .map_or(BOND, |b| b.params.claim_bond),
                },
            };
            let reveal = Submission::Oracle {
                stamp: reveal_stamp,
                signers: vec![who],
                call: Call::Reveal {
                    product: self.product,
                    head: head_no,
                    seq: claim_seq,
                    reveal,
                },
            };
            self.feeds[i].inflight = Some((commit.id(), reveal.id()));
            self.feeds[i].claims += 1;
            orderer.submit(clock, commit);
            // The reveal one second on: a node of its own, after the commit's.
            orderer.submit(clock + 1000, reveal);
            claimed.push((value, kind));
        }
        if self.feeds.first().is_some_and(|f| f.fed.is_some()) {
            self.fed = self.feeds[0].fed;
        }
        let took = match claimed.as_slice() {
            [] => {
                orderer.submit(
                    clock,
                    Submission::Oracle {
                        stamp: self.poke_stamp(seq),
                        signers: vec![keeper()],
                        call: Call::Poke,
                    },
                );
                self.last_clock = clock;
                self.pokes += 1;
                Took::Poke
            }
            [(value, kind)] => {
                self.last_clock = clock + 1000;
                self.claims += 1;
                Took::Claim {
                    value: *value,
                    kind: *kind,
                }
            }
            many => {
                self.last_clock = clock + 1000;
                self.claims += many.len() as u64;
                Took::Claims {
                    count: many.len() as u32,
                }
            }
        };
        self.took = Some(took);
        took
    }
}

/// A board definition's source's origin id (each source its own origin).
pub fn origin_of(product: &[u8; 32], key: &str) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"amoeba/tensor/index-feed/origin/v1");
    h.update(product);
    h.update(key.as_bytes());
    h.finalize().into()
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

    #[test]
    fn parses_keyed_lines() {
        let t = "seq 9\nRAMX.R01 1030000000 1796600000\nRAMX.R02 0\nRAMX 5\n";
        assert_eq!(
            parse_keyed(t),
            Some((
                9,
                vec![
                    (
                        "RAMX.R01".to_string(),
                        Some(1_030_000_000),
                        Some(1_796_600_000)
                    ),
                    ("RAMX.R02".to_string(), None, None),
                ]
            ))
        );
        assert_eq!(parse_keyed("RAMX.R01 5\n"), None);
    }
}
