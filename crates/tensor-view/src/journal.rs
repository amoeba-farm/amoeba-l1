//! Journal records (kernels/protocol/journal.cuh) and the parts of their
//! payloads, `encode_command` (protocol/replica.cuh), this reader needs.
//!
//! record = header (152) | payload | footer (32)
//! header = domain[32] "amoeba/tensor/journal/v1" | genesis[32] | validator u32 @64
//!          | market u32 @68 | sequence u64 @72 | kind u32 @80 | length u32 @84
//!          | previous record hash[32] @88 | header digest[32] @120
//! footer = SHA-256("amoeba/tensor/journal-hash/v1" padded, header | payload)
use crate::framing::{u32_at, u64_at};
use sha2::{Digest, Sha256};

pub type Id = [u8; 32];
pub const HEADER_BODY: usize = 120;
pub const HEADER: usize = 152;
pub const FOOTER: usize = 32;
pub const NODE_BYTES: usize = 152;

pub fn domain(text: &str) -> [u8; 32] {
    let mut d = [0u8; 32];
    d[..text.len()].copy_from_slice(text.as_bytes());
    d
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn unhex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(text.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Command kinds (protocol/replica.cuh, `CommandKind`).
pub mod kind {
    pub const STORE_PREFIX: u32 = 1;
    pub const FOLLOW_PROPOSAL: u32 = 2;
    pub const PREPARE_CERTIFICATE: u32 = 3;
    pub const PRECOMMIT_CERTIFICATE: u32 = 4;
    pub const DECISION: u32 = 5;
    pub const TIMEOUT_CERTIFICATE: u32 = 6;
    pub const LOCAL_TIMEOUT: u32 = 7;
    pub const ANNOUNCE_VIEW: u32 = 8;
    pub const LEADER_PROPOSAL: u32 = 9;
    pub const HALT: u32 = 10;
    pub const STOP: u32 = 11;
    pub const RESTART: u32 = 12;
    pub const FALLBACK: u32 = 13;
    pub const HELD: u32 = 14;
    pub const CERTIFIED_HISTORY: u32 = 15;
    pub const CATCH_UP_NODE: u32 = 16;
    pub const CATCH_UP_COMMIT: u32 = 17;
    pub fn name(k: u32) -> &'static str {
        [
            "?",
            "STORE_PREFIX",
            "FOLLOW_PROPOSAL",
            "PREPARE_CERTIFICATE",
            "PRECOMMIT_CERTIFICATE",
            "DECISION",
            "TIMEOUT_CERTIFICATE",
            "LOCAL_TIMEOUT",
            "ANNOUNCE_VIEW",
            "LEADER_PROPOSAL",
            "HALT",
            "STOP",
            "RESTART",
            "FALLBACK",
            "HELD",
            "CERTIFIED_HISTORY",
            "CATCH_UP_NODE",
            "CATCH_UP_COMMIT",
        ]
        .get(k as usize)
        .copied()
        .unwrap_or("?")
    }
}

/// A certified-history node (protocol/committee.cuh), wire order of codec.cuh:
/// market u32 | view u64 | position u64 | parent | history | state | id | sunset u32.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    pub market: u32,
    pub view: u64,
    pub position: u64,
    pub parent: Id,
    pub history: Id,
    pub state: Id,
    pub id: Id,
    pub sunset: u32,
}

impl Node {
    pub fn decode(b: &[u8]) -> Option<Node> {
        if b.len() < NODE_BYTES {
            return None;
        }
        let id = |at: usize| -> Id { b[at..at + 32].try_into().unwrap() };
        Some(Node {
            market: u32_at(b, 0),
            view: u64_at(b, 4),
            position: u64_at(b, 12),
            parent: id(20),
            history: id(52),
            state: id(84),
            id: id(116),
            sunset: u32_at(b, 148),
        })
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(NODE_BYTES);
        v.extend_from_slice(&self.market.to_le_bytes());
        v.extend_from_slice(&self.view.to_le_bytes());
        v.extend_from_slice(&self.position.to_le_bytes());
        for x in [&self.parent, &self.history, &self.state, &self.id] {
            v.extend_from_slice(x);
        }
        v.extend_from_slice(&self.sunset.to_le_bytes());
        v
    }
    /// `node_id` of protocol/history.cuh.
    pub fn computed_id(&self, genesis: &Id) -> Id {
        let mut h = Sha256::new();
        h.update(domain("amoeba/tensor/prefix/v1"));
        h.update(genesis);
        h.update(self.market.to_le_bytes());
        h.update(self.view.to_le_bytes());
        h.update(self.position.to_le_bytes());
        h.update(self.parent);
        h.update(self.history);
        h.update(self.state);
        if self.sunset != 0 {
            h.update(domain("amoeba/tensor/sunset-node/v1"));
            h.update(self.sunset.to_le_bytes());
        }
        h.finalize().into()
    }
}

/// What a record says, as far as this reader needs it.
#[derive(Clone, Debug)]
pub enum Command {
    /// STORE_PREFIX, LEADER_PROPOSAL, CATCH_UP_NODE, CERTIFIED_HISTORY.
    Node { node: Node, events: Vec<Vec<u8>> },
    /// DECISION: the commit certificate's node.
    Decision { node: Id, view: u64 },
    /// FALLBACK: committed is reset to `root` (backward).
    Fallback { root: Node },
    /// CATCH_UP_COMMIT: the checkpoint nodes of its certificate (market, signer, node).
    CatchUpCommit { checkpoints: Vec<(u32, Node)> },
    /// Anything else (votes, timeouts, halts, ...): not read further.
    Other,
}

struct R<'a> {
    b: &'a [u8],
    at: usize,
}
impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|s| u32_at(s, 0))
    }
    fn node(&mut self) -> Option<Node> {
        Node::decode(self.take(NODE_BYTES)?)
    }
    /// Signature: signer u32 | length u32 | bytes.
    fn signature(&mut self) -> Option<()> {
        self.u32()?;
        let n = self.u32()? as usize;
        if !(2..=713).contains(&n) {
            return None;
        }
        self.take(n).map(|_| ())
    }
    /// Certificate: statement (market u32, phase u32, view u64, node, justify) | count | signatures.
    fn certificate(&mut self) -> Option<(u32, u64, Id)> {
        let st = self.take(80)?;
        let count = self.u32()?;
        for _ in 0..count {
            self.signature()?;
        }
        Some((u32_at(st, 4), u64_at(st, 8), st[16..48].try_into().unwrap()))
    }
}

/// Decode the parts of a payload this reader uses. `None`: it does not parse.
pub fn decode_command(payload: &[u8]) -> Option<Command> {
    let mut r = R { b: payload, at: 0 };
    let k = r.u32()?;
    Some(match k {
        kind::STORE_PREFIX
        | kind::LEADER_PROPOSAL
        | kind::CATCH_UP_NODE
        | kind::CERTIFIED_HISTORY => {
            let node = r.node()?;
            let count = r.u32()?;
            if count > 32 {
                return None; // HISTORY = 32 events a node (runtime/genesis.cuh)
            }
            let mut events = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let n = r.u32()? as usize;
                events.push(r.take(n)?.to_vec());
            }
            if k == kind::CATCH_UP_NODE && r.at != payload.len() {
                return None;
            }
            Command::Node { node, events }
        }
        kind::DECISION => {
            r.certificate()?; // the PREPARE certificate
            let (phase, view, node) = r.certificate()?; // the COMMIT certificate
            if phase != 3 {
                return None;
            }
            Command::Decision { node, view }
        }
        kind::FALLBACK => {
            if payload.len() < 4 + NODE_BYTES {
                return None;
            }
            Command::Fallback {
                root: Node::decode(&payload[payload.len() - NODE_BYTES..])?,
            }
        }
        kind::CATCH_UP_COMMIT => {
            let count = r.u32()?;
            let _headers = r.u32()?;
            let mut checkpoints = Vec::new();
            for _ in 0..count.min(64) {
                let _market = r.u32()?;
                let signer = r.u32()?;
                let node = r.node()?;
                r.take(32 + 8 + 32 + 32)?;
                r.signature()?;
                checkpoints.push((signer, node));
            }
            Command::CatchUpCommit { checkpoints }
        }
        _ => Command::Other,
    })
}

/// One record, checked.
#[derive(Clone, Debug)]
pub struct Record {
    pub sequence: u64,
    pub kind: u32,
    pub payload: Vec<u8>,
}

/// Reads one journal's records and checks their framing and hash chain.
pub struct JournalReader {
    pub market: u32,
    pub validator: u32,
    pub genesis: Option<Id>,
    pub sequence: u64,
    pub hash: Id,
    buf: Vec<u8>,
    pub records: u64,
    pub error: Option<String>,
}

impl JournalReader {
    pub fn new(market: u32, validator: u32, genesis: Option<Id>) -> Self {
        JournalReader {
            market,
            validator,
            genesis,
            sequence: 0,
            hash: [0; 32],
            buf: Vec::new(),
            records: 0,
            error: None,
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> Vec<Record> {
        let mut out = Vec::new();
        if self.error.is_some() {
            return out;
        }
        self.buf.extend_from_slice(bytes);
        let mut at = 0;
        while self.buf.len() - at >= HEADER {
            let b = &self.buf[at..];
            let head: Id = Sha256::new()
                .chain_update(domain("amoeba/tensor/journal-head/v1"))
                .chain_update(&b[..HEADER_BODY])
                .finalize()
                .into();
            let fail = |why: String| {
                format!(
                    "journal m{} v{} record {}: {why}",
                    self.market,
                    self.validator,
                    self.sequence + 1
                )
            };
            if head[..] != b[HEADER_BODY..HEADER] {
                self.error = Some(fail("header digest mismatch".into()));
                break;
            }
            if b[..32] != domain("amoeba/tensor/journal/v1") {
                self.error = Some(fail("wrong domain".into()));
                break;
            }
            let genesis: Id = b[32..64].try_into().unwrap();
            match self.genesis {
                Some(g) if g != genesis => {
                    self.error = Some(fail(format!(
                        "genesis {} differs from {}",
                        hex(&genesis),
                        hex(&g)
                    )));
                    break;
                }
                None => self.genesis = Some(genesis),
                _ => {}
            }
            if u32_at(b, 64) != self.validator || u32_at(b, 68) != self.market {
                self.error = Some(fail(format!(
                    "record names market {} validator {}, framed as market {} validator {}",
                    u32_at(b, 68),
                    u32_at(b, 64),
                    self.market,
                    self.validator
                )));
                break;
            }
            let sequence = u64_at(b, 72);
            if sequence != self.sequence + 1 || b[88..120] != self.hash {
                self.error = Some(fail(format!(
                    "hash chain broken (sequence {sequence}, previous hash {} expected {})",
                    hex(&b[88..120]),
                    hex(&self.hash)
                )));
                break;
            }
            let kind = u32_at(b, 80);
            let length = u32_at(b, 84) as usize;
            if kind == 0 {
                self.error = Some(fail("kind 0".into()));
                break;
            }
            let full = HEADER + length + FOOTER;
            if b.len() < full {
                break;
            }
            let id: Id = Sha256::new()
                .chain_update(domain("amoeba/tensor/journal-hash/v1"))
                .chain_update(&b[..HEADER + length])
                .finalize()
                .into();
            if id[..] != b[HEADER + length..full] {
                self.error = Some(fail("record hash (footer) mismatch".into()));
                break;
            }
            out.push(Record {
                sequence,
                kind,
                payload: b[HEADER..HEADER + length].to_vec(),
            });
            self.sequence = sequence;
            self.hash = id;
            self.records += 1;
            at += full;
        }
        self.buf.drain(..at);
        out
    }
}

/// Build a record as the GPU's `journal::stage` does (tests).
pub fn make_record(
    genesis: &Id,
    validator: u32,
    market: u32,
    sequence: u64,
    previous: &Id,
    kind: u32,
    payload: &[u8],
) -> (Vec<u8>, Id) {
    let mut b = vec![0u8; HEADER];
    b[..32].copy_from_slice(&domain("amoeba/tensor/journal/v1"));
    b[32..64].copy_from_slice(genesis);
    b[64..68].copy_from_slice(&validator.to_le_bytes());
    b[68..72].copy_from_slice(&market.to_le_bytes());
    b[72..80].copy_from_slice(&sequence.to_le_bytes());
    b[80..84].copy_from_slice(&kind.to_le_bytes());
    b[84..88].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    b[88..120].copy_from_slice(previous);
    let head: Id = Sha256::new()
        .chain_update(domain("amoeba/tensor/journal-head/v1"))
        .chain_update(&b[..HEADER_BODY])
        .finalize()
        .into();
    b[HEADER_BODY..HEADER].copy_from_slice(&head);
    b.extend_from_slice(payload);
    let id: Id = Sha256::new()
        .chain_update(domain("amoeba/tensor/journal-hash/v1"))
        .chain_update(&b)
        .finalize()
        .into();
    b.extend_from_slice(&id);
    (b, id)
}

/// Encode a node command as `encode_command` begins one (tests).
pub fn node_payload(kind: u32, node: &Node, events: &[Vec<u8>]) -> Vec<u8> {
    let mut v = kind.to_le_bytes().to_vec();
    v.extend_from_slice(&node.encode());
    v.extend_from_slice(&(events.len() as u32).to_le_bytes());
    for e in events {
        v.extend_from_slice(&(e.len() as u32).to_le_bytes());
        v.extend_from_slice(e);
    }
    v
}

/// A DECISION payload with unsigned certificates (tests).
pub fn decision_payload(market: u32, view: u64, node: &Id) -> Vec<u8> {
    let mut v = kind::DECISION.to_le_bytes().to_vec();
    for phase in [1u32, 3] {
        v.extend_from_slice(&market.to_le_bytes());
        v.extend_from_slice(&phase.to_le_bytes());
        v.extend_from_slice(&view.to_le_bytes());
        v.extend_from_slice(node);
        v.extend_from_slice(&[0u8; 32]);
        v.extend_from_slice(&1u32.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&64u32.to_le_bytes());
        v.extend_from_slice(&[7u8; 64]);
    }
    v.extend_from_slice(&0u32.to_le_bytes()); // no held certificate
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_chain_and_breaks_are_reported() {
        let g = [9u8; 32];
        let (a, ha) = make_record(&g, 1, 2, 1, &[0; 32], 5, b"hello");
        let (b, _) = make_record(&g, 1, 2, 2, &ha, 7, b"");
        let mut j = JournalReader::new(2, 1, None);
        let mut got = j.push(&a[..10]);
        got.extend(j.push(&[&a[10..], &b[..]].concat()));
        assert!(j.error.is_none(), "{:?}", j.error);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].payload, b"hello");
        // a record whose previous hash is wrong
        let (c, _) = make_record(&g, 1, 2, 2, &[1; 32], 7, b"");
        let mut j = JournalReader::new(2, 1, None);
        j.push(&a);
        j.push(&c);
        assert!(j.error.as_ref().unwrap().contains("hash chain"));
        // a flipped payload byte
        let mut d = a.clone();
        d[HEADER] ^= 1;
        let mut j = JournalReader::new(2, 1, None);
        assert!(j.push(&d).is_empty());
        assert!(j.error.as_ref().unwrap().contains("footer"));
        // framed under another journal
        let mut j = JournalReader::new(3, 1, None);
        j.push(&a);
        assert!(j.error.as_ref().unwrap().contains("framed as"));
    }

    #[test]
    fn node_and_decision_payloads_decode() {
        let node = Node {
            market: 1,
            view: 3,
            position: 2,
            parent: [1; 32],
            history: [2; 32],
            state: [3; 32],
            id: [4; 32],
            sunset: 0,
        };
        let p = node_payload(kind::STORE_PREFIX, &node, &[vec![1, 2, 3], vec![4]]);
        match decode_command(&p).unwrap() {
            Command::Node { node: n, events } => {
                assert_eq!(n, node);
                assert_eq!(events, vec![vec![1, 2, 3], vec![4]]);
            }
            other => panic!("{other:?}"),
        }
        match decode_command(&decision_payload(1, 5, &[8; 32])).unwrap() {
            Command::Decision { node, view } => assert_eq!((node, view), ([8; 32], 5)),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn node_id_follows_history_cuh() {
        // Independent of computed_id: the hash input written out by hand.
        let node = Node {
            market: 7,
            view: 2,
            position: 5,
            parent: [1; 32],
            history: [2; 32],
            state: [3; 32],
            id: [0; 32],
            sunset: 0,
        };
        let g = [5u8; 32];
        let mut input = b"amoeba/tensor/prefix/v1".to_vec();
        input.resize(32, 0);
        input.extend_from_slice(&g);
        input.extend_from_slice(&[7, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0]);
        input.extend_from_slice(&[1; 32]);
        input.extend_from_slice(&[2; 32]);
        input.extend_from_slice(&[3; 32]);
        let want: Id = Sha256::digest(&input).into();
        assert_eq!(node.computed_id(&g), want);
    }
}
