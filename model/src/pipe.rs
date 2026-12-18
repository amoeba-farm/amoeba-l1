//! The oracle and settlement beside the Core B term pipeline, on the processor
//! (`tensor/release/docs/oracle.md`).
//!
//! The pipeline's card orders ranges of signed market requests and executes
//! them after the decision; it never interprets an oracle batch. Everything
//! about the oracle (events, batches, both lists, the settled value, the payout
//! check) runs here. The card is touched in two ways only, both with records it
//! already executes, so no kernel changes:
//!
//! - **Notes.** A validator's service says "I hold batch D" by four ordinary
//!   signed cancels from its own note account, each carrying eight bytes of D
//!   in `target`. The account never rests an order, so the engine answers each
//!   with a market rejection (NOT_FOUND or NOT_OWNER): it takes a stream
//!   position and changes no book or collateral row. Their order in the
//!   committed stream is the lists' order.
//! - **Imports.** A close and a settle are the sink's existing import requests
//!   (kind 7, `settle/chain.cuh`), each in a range of its own, checked by every
//!   card against its own ring row (`settle::RingRow`) that this service posts.
//!
//! A batch is accepted at the committed position where the notes of distinct
//! validators holding it first reach the quorum weight. Each service applies
//! accepted batches in that order, fetching bytes it lacks from a validator
//! that noted them. Nothing here decides whether a card votes.
use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::collateral::{self, Account};
use crate::oracle::{live_value, PeriodStatus};
use crate::order::{sha256, Applied, Batch, Digest32, ListRow, Node, Orderer, Store};
use crate::service::{Genesis, Row, OP_ORACLE_OUT, OP_ORACLE_PRICE};
use crate::settle::{Terms, OP_CLOSE, OP_SETTLE};
use crate::user::CallNotes;
use crate::{Error, Res};

/// `auth_wire.cuh`: the request domain, header size and kinds.
pub const AUTH_DOMAIN: &[u8; 21] = b"amoeba/tensor/auth/v1";
pub const HEADER_BYTES: usize = 104;
pub const KIND_TRADE: u32 = 3;
pub const KIND_IMPORT: u32 = 7;
pub const KIND_CASH: u32 = 9;
/// `tc.cuh`: a cash request's withdraw op, and the reason a deposit gets without a faucet.
pub const OP_WITHDRAW: u8 = 9;
pub const UNKNOWN_OP: u8 = 4;
/// A signed TRADE envelope (header, 64-byte body, u16 signature length, Ed25519).
pub const TRADE_BYTES: usize = HEADER_BYTES + 64 + 2 + 64;
/// `settle/chain.cuh` IMPORT_BYTES: header, the row, a zero signature length.
pub const IMPORT_BYTES: usize = HEADER_BYTES + 64 + 2;
/// `tc.cuh`.
pub const VERSION: u8 = 0;
pub const OP_CANCEL: u8 = 2;
pub const BID: u8 = 0;
/// A digest goes in this many notes, eight bytes each.
pub const NOTE_PIECES: usize = 4;
/// PARAMETER, test value: note piece i cancels at (BID, NOTE_PRICE + i). Low
/// bids, so the engine's walk of that level is short.
pub const NOTE_PRICE: u32 = 0;
/// `core_b_funded_body.py` kept body: kind 2.
pub const KEPT_BODY_KIND: u32 = 2;

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

fn le64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

// ---- The pipeline's committed range bodies --------------------------------------------

/// The kept body of a range (`core_b_funded_body.py` `kept_body`, the bytes the
/// pipeline archives per range as `body-NNNN`): kind 2, count, `count` record
/// offsets, the identity index, then each record as u32 length and request.
pub fn kept_body(requests: &[Vec<u8>]) -> Vec<u8> {
    let count = requests.len() as u32;
    let head = 8 + 8 * requests.len();
    let mut offsets = Vec::new();
    let mut records = Vec::new();
    for r in requests {
        offsets.push((head + records.len()) as u32);
        records.extend((r.len() as u32).to_le_bytes());
        records.extend(r);
    }
    let mut out = Vec::new();
    out.extend(KEPT_BODY_KIND.to_le_bytes());
    out.extend(count.to_le_bytes());
    for o in offsets {
        out.extend(o.to_le_bytes());
    }
    for i in 0..count {
        out.extend(i.to_le_bytes());
    }
    out.extend(records);
    out
}

/// The requests of a kept body, in order (`requests_from_kept_body`).
pub fn requests_of(body: &[u8]) -> Res<Vec<Vec<u8>>> {
    if body.len() < 8 {
        return Err(Error("a kept body's header is cut short"));
    }
    let (kind, count) = (le32(body) as usize, le32(&body[4..]) as usize);
    let header = 8 + 8 * count;
    if kind != KEPT_BODY_KIND as usize || count == 0 || header > body.len() {
        return Err(Error("not a kept body"));
    }
    let mut offsets: Vec<usize> = (0..count)
        .map(|i| le32(&body[8 + 4 * i..]) as usize)
        .collect();
    offsets.push(body.len());
    if offsets[0] < header {
        return Err(Error("a kept body's record overlaps its index"));
    }
    let mut out = Vec::with_capacity(count);
    for w in offsets.windows(2) {
        let (start, end) = (w[0], w[1]);
        if start + 4 > end || end > body.len() || le32(&body[start..]) as usize != end - start - 4 {
            return Err(Error("a kept body's record offsets are wrong"));
        }
        out.push(body[start + 4..end].to_vec());
    }
    Ok(out)
}

/// The committed stream from range bodies in commit order (the bootstrap first):
/// every request with its stream position. Positions are consecutive across
/// ranges because every record takes one (a refused record halts the
/// pipeline's leader).
pub fn stream(bodies: &[Vec<u8>]) -> Res<Vec<(u64, Vec<u8>)>> {
    let mut out = Vec::new();
    for b in bodies {
        for r in requests_of(b)? {
            out.push((out.len() as u64 + 1, r));
        }
    }
    Ok(out)
}

// ---- Requests -------------------------------------------------------------------------

/// The fields of an auth header (`auth::parse`'s first checks only).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub genesis: [u8; 32],
    pub kind: u32,
    pub market: u32,
    pub account: u32,
    pub nonce: u64,
    pub session: u64,
    pub body: Vec<u8>,
}

pub fn parse(request: &[u8]) -> Option<Header> {
    if request.len() < HEADER_BYTES + 2
        || request[..21] != AUTH_DOMAIN[..]
        || request[21..32].iter().any(|&b| b != 0)
    {
        return None;
    }
    let body_len = le32(&request[96..]) as usize;
    if le32(&request[76..]) != 0
        || le32(&request[100..]) != 0
        || request.len() < HEADER_BYTES + body_len + 2
    {
        return None;
    }
    Some(Header {
        genesis: request[32..64].try_into().unwrap(),
        kind: le32(&request[64..]),
        market: le32(&request[68..]),
        account: le32(&request[72..]),
        nonce: le64(&request[80..]),
        session: le64(&request[88..]),
        body: request[HEADER_BYTES..HEADER_BYTES + body_len].to_vec(),
    })
}

/// A request: the auth header, the body, the signature's u16 length and bytes.
#[allow(clippy::too_many_arguments)]
pub fn request(
    genesis: &[u8; 32],
    kind: u32,
    market: u32,
    account: u32,
    nonce: u64,
    session: u64,
    body: &[u8],
    signature: &[u8],
) -> Vec<u8> {
    let mut r = vec![0u8; HEADER_BYTES];
    r[..21].copy_from_slice(AUTH_DOMAIN);
    r[32..64].copy_from_slice(genesis);
    r[64..68].copy_from_slice(&kind.to_le_bytes());
    r[68..72].copy_from_slice(&market.to_le_bytes());
    r[72..76].copy_from_slice(&account.to_le_bytes());
    r[80..88].copy_from_slice(&nonce.to_le_bytes());
    r[88..96].copy_from_slice(&session.to_le_bytes());
    r[96..100].copy_from_slice(&(body.len() as u32).to_le_bytes());
    r.extend(body);
    r.extend((signature.len() as u16).to_le_bytes());
    r.extend(signature);
    r
}

/// A trade body (`auth::trade_bytes`): the 64-byte transaction vector.
#[allow(clippy::too_many_arguments)]
pub fn trade_body(
    op: u8,
    side: u8,
    market: u32,
    account: u32,
    price: u32,
    qty: u32,
    nonce: u64,
    target: u64,
) -> [u8; 64] {
    trade_body_range(op, side, market, account, price, qty, 0, nonce, target)
}

/// `trade_body` with a range in `pad` (docs/markets.md, "Capped ranges": low 16 bits lo, high 16 bits T - hi;
/// 0 is the whole grid, today's order).
#[allow(clippy::too_many_arguments)]
pub fn trade_body_range(
    op: u8,
    side: u8,
    market: u32,
    account: u32,
    price: u32,
    qty: u32,
    pad: u32,
    nonce: u64,
    target: u64,
) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[0] = VERSION;
    b[1] = op;
    b[2] = side;
    b[4..8].copy_from_slice(&market.to_le_bytes());
    b[8..12].copy_from_slice(&account.to_le_bytes());
    b[12..16].copy_from_slice(&price.to_le_bytes());
    b[16..20].copy_from_slice(&qty.to_le_bytes());
    b[20..24].copy_from_slice(&pad.to_le_bytes());
    b[24..32].copy_from_slice(&nonce.to_le_bytes());
    b[32..40].copy_from_slice(&target.to_le_bytes());
    b
}

/// A trade's vector as the engine reads it: (op, side, price, qty, target).
pub fn trade_fields(h: &Header) -> Option<(u8, u8, u32, u32, u64)> {
    if h.kind != KIND_TRADE || h.body.len() != 64 {
        return None;
    }
    let b = &h.body;
    Some((b[1], b[2], le32(&b[12..]), le32(&b[16..]), le64(&b[32..])))
}

/// One validator's note account: a genesis root holding no collateral that
/// never places an order, its session, and the validator's voting weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoteKey {
    pub account: u32,
    pub session: u64,
    pub weight: u64,
    /// The note session's Ed25519 public key, fixed in the services' genesis: a service checks every
    /// note's signature itself when it reads the archive, and never relies on the card's admission.
    pub public: [u8; 32],
}

/// A note key as the binaries take it: "ACCOUNT:SESSION:WEIGHT:PUBLIC_HEX".
pub fn note_key_arg(text: &str) -> NoteKey {
    let f: Vec<&str> = text.split(':').collect();
    assert_eq!(f.len(), 4, "ACCOUNT:SESSION:WEIGHT:PUBLIC_HEX");
    let mut public = [0u8; 32];
    for (k, b) in public.iter_mut().enumerate() {
        *b = u8::from_str_radix(&f[3][2 * k..2 * k + 2], 16).expect("hex");
    }
    NoteKey {
        account: f[0].parse().expect("account"),
        session: f[1].parse().expect("session"),
        weight: f[2].parse().expect("weight"),
        public,
    }
}

/// Whether `request` (a note piece of `key`) carries `key`'s valid Ed25519 signature over its signed
/// part (header and body), as `auth::apply_with` checks a session request's.
pub fn note_signed(key: &NoteKey, request: &[u8]) -> bool {
    use ed25519_dalek::{Signature, Verifier, VerifyingKey};
    let signed = HEADER_BYTES + 64;
    if request.len() != TRADE_BYTES || request[signed] != 64 || request[signed + 1] != 0 {
        return false;
    }
    let Ok(public) = VerifyingKey::from_bytes(&key.public) else {
        return false;
    };
    let signature = Signature::from_bytes(request[signed + 2..signed + 66].try_into().unwrap());
    public.verify(&request[..signed], &signature).is_ok()
}

/// The four notes for `digest`: cancels at (BID, NOTE_PRICE + i), target =
/// digest bytes 8i..8i+8, session nonces `first_nonce + i`. `sign` signs the
/// signed part (header and body) with the note session's key.
pub fn notes(
    genesis: &[u8; 32],
    market: u32,
    key: &NoteKey,
    first_nonce: u64,
    digest: &Digest32,
    sign: &mut dyn FnMut(&[u8]) -> [u8; 64],
) -> Vec<Vec<u8>> {
    (0..NOTE_PIECES)
        .map(|i| {
            let nonce = first_nonce + i as u64;
            let target = le64(&digest[8 * i..]);
            let body = trade_body(
                OP_CANCEL,
                BID,
                market,
                key.account,
                NOTE_PRICE + i as u32,
                0,
                nonce,
                target,
            );
            let unsigned = request(
                genesis,
                KIND_TRADE,
                market,
                key.account,
                nonce,
                key.session,
                &body,
                &[],
            );
            let signature = sign(&unsigned[..HEADER_BYTES + 64]);
            request(
                genesis,
                KIND_TRADE,
                market,
                key.account,
                nonce,
                key.session,
                &body,
                &signature,
            )
        })
        .collect()
}

/// A note piece: (piece index, its eight bytes) when `h` is a cancel of the
/// note form (BID, NOTE_PRICE..NOTE_PRICE + 4, qty 0).
pub fn note_piece(h: &Header) -> Option<(usize, [u8; 8])> {
    let (op, side, price, qty, target) = trade_fields(h)?;
    if op != OP_CANCEL
        || side != BID
        || qty != 0
        || !(NOTE_PRICE..NOTE_PRICE + NOTE_PIECES as u32).contains(&price)
    {
        return None;
    }
    Some(((price - NOTE_PRICE) as usize, target.to_le_bytes()))
}

/// The sink's import request for a ring row (`settle::import_request`).
pub fn import_request(genesis: &[u8; 32], row: &Row) -> Vec<u8> {
    let mut b = [0u8; 64];
    b[0] = VERSION;
    b[1] = row.op;
    b[2] = if row.op == OP_SETTLE { row.source } else { 0 };
    b[4..8].copy_from_slice(&row.market.to_le_bytes());
    b[8..12].copy_from_slice(&row.account.to_le_bytes()); // an oracle payout's payee; 0 in every other import
    b[32..40].copy_from_slice(&row.n.to_le_bytes());
    if row.op != OP_CLOSE {
        b[40..48].copy_from_slice(&row.value.to_le_bytes());
    }
    request(genesis, KIND_IMPORT, row.market, 0, 0, 0, &b, &[])
}

/// The ring row an import request carries (`settle::parse_import`'s form:
/// close, settle, the oracle price (op 5: the worm guard's mark, a
/// TC_WORM_GUARD sink; [`Pipe::prices`]) and the oracle's payout (op 8, its payee:
/// tensor/release/docs/oracle.md section 8)).
pub fn import_row(request: &[u8]) -> Option<Row> {
    let h = parse(request)?;
    if request.len() != IMPORT_BYTES
        || h.kind != KIND_IMPORT
        || h.account != 0
        || h.nonce != 0
        || h.session != 0
    {
        return None;
    }
    let b = &h.body;
    if request[168] != 0
        || request[169] != 0
        || le32(&b[4..]) != h.market
        || !(b[1] == OP_CLOSE
            || b[1] == OP_SETTLE
            || b[1] == OP_ORACLE_PRICE
            || b[1] == OP_ORACLE_OUT)
        || ((b[1] == OP_ORACLE_PRICE || b[1] == OP_ORACLE_OUT) && b[2] != 0)
        || (b[1] != OP_ORACLE_OUT && le32(&b[8..]) != 0)
    {
        return None;
    }
    Some(Row {
        market: h.market,
        op: b[1],
        source: if b[1] == OP_SETTLE { b[2] } else { 0 },
        n: le64(&b[32..]),
        value: if b[1] == OP_CLOSE { 0 } else { le64(&b[40..]) },
        account: le32(&b[8..]),
        ..Default::default()
    })
}

/// Fetches an accepted batch's bytes from one of the validators that noted it
/// (`holders`); the caller checks nothing, the service checks the digest.
pub type Fetch<'a> = dyn FnMut(&Digest32, &[usize]) -> Option<Vec<u8>> + 'a;

// ---- The service --------------------------------------------------------------------

/// Everything the services beside one pipeline share.
#[derive(Clone, Debug)]
pub struct PipeGenesis {
    /// The chain's genesis id (every request carries it).
    pub chain: [u8; 32],
    /// The market the pipeline runs (notes and imports name it).
    pub market: u32,
    /// Validator i's note account; its weight is validator i's.
    pub notes: Vec<NoteKey>,
    /// The quorum weight (the card's: 7 of 1+2+3+4).
    pub quorum: u64,
    /// PARAMETER, test value: the note weight a batch needs before the leader
    /// submits the imports it produced. Total weight (every service has posted
    /// its ring row before the import can execute anywhere): the sink does not
    /// wait for a ring row after a decision (an absent row is a refusal there).
    pub import_weight: u64,
    /// PARAMETER, test value: how far ahead of this host's clock a batch's
    /// oracle node time may be for this service to note it (ms).
    pub tolerance_ms: u64,
}

/// Deliberately broken behaviour, for the tests that show each is caught.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Correct,
    /// Applies the accepted batches with the first two swapped.
    ReorderAccepted,
    /// Accepts a batch at its first note (no quorum).
    AcceptOnFirstNote,
    /// Notes a batch whatever its oracle times.
    IgnoreTime,
}

/// One validator's service.
#[derive(Clone)]
pub struct Pipe {
    pub g: PipeGenesis,
    /// Which validator this service sits beside.
    pub me: usize,
    pub orderer: Orderer,
    pub variant: Variant,
    /// Per validator: the note pieces of the digest it is sending.
    partial: Vec<(usize, Digest32)>,
    /// Digest -> validators that noted it (bit i), in committed order.
    noted: BTreeMap<Digest32, u64>,
    /// Accepted batches in acceptance order: (committed position, digest).
    pub accepted: Vec<(u64, Digest32)>,
    /// How many of `accepted` are applied (or skipped).
    next: usize,
    /// Accepted digests whose batch was not the next in sequence: skipped.
    pub skipped: Vec<Digest32>,
    /// Market rows derived when each accepted batch applied: (digest, rows).
    pub derived: Vec<(Digest32, Vec<Row>)>,
    /// Imports seen in the committed stream: (position, row).
    pub imports: Vec<(u64, Row)>,
    /// What this service posted to its card's ring, in order.
    pub ring: Vec<Row>,
    /// Digests this service noted.
    pub noted_by_me: BTreeSet<Digest32>,
    /// Next session nonce of this validator's note session.
    pub note_nonce: u64,
    /// Committed note pieces whose signature did not verify (ignored).
    pub forged: u64,
    /// LIVE, a TC_WORM_GUARD sink (the house worm's mark): the oracle price rows (op 5, [`Pipe::price_row`]) go
    /// to the ring and are imported like the close and the settle. Off: close and settle only, as before.
    pub prices: bool,
    /// What a price row's n starts from on this chain: n = `price_base` + the oracle position ([`Pipe::price_row`]).
    /// 0 (the default) numbers them from the chain's oracle position, as before. A re-anchored chain's opening
    /// carries the worm VM bank's mark index (settle/chain_auth.cuh `worm_vm_mark_n`), and the card refuses every
    /// price import at or below it (MARK_NOT_NEWER), so that chain's services take a base above it (the gateway's
    /// carried `mark_n` + 1). Every service of the chain must use the same base, for the life of the chain: the
    /// rows are compared byte for byte in each card's ring.
    pub price_base: u64,
    /// Users' call notes in the committed stream (`crate::user`): what backs a user's call in a batch.
    pub calls: CallNotes,
    /// Call notes completed since the service last took them: (position, account, digest). The leader's service
    /// fetches each call's bytes and submits it ([`crate::user::submission`]).
    pub new_calls: Vec<(u64, u32, Digest32)>,
    /// Deposits seen since the service last took them: (position, account, amount). The leader's service submits
    /// each one's CashIn ([`crate::user::deposit_submission`]).
    pub new_deposits: Vec<(u64, u32, u64)>,
    /// House revenue imports seen since the service last took them: (position, the credit owner's account, amount).
    /// The leader's service submits each one's HouseRevenue ([`crate::user::revenue_submission`]).
    pub new_revenue: Vec<(u64, u32, u64)>,
    /// Batches this service did not note because a submission in them was not backed.
    pub unbacked: u64,
}

impl Pipe {
    pub fn new(g: PipeGenesis, me: usize, log: &Genesis) -> Res<Self> {
        Self::with_store(g, me, log, Store::memory())
    }

    /// A service whose batches are kept in `store` (a directory on the production line: the host-to-host
    /// channel's holder, which the other services fetch from by digest).
    pub fn with_store(g: PipeGenesis, me: usize, log: &Genesis, store: Store) -> Res<Self> {
        let n = g.notes.len();
        let mut calls = CallNotes::default();
        calls.product = log.markets.first().map(|m| m.product);
        Ok(Self {
            g,
            me,
            orderer: Orderer::new(log, store)?,
            variant: Variant::Correct,
            partial: vec![(0, [0; 32]); n],
            noted: BTreeMap::new(),
            accepted: Vec::new(),
            next: 0,
            skipped: Vec::new(),
            derived: Vec::new(),
            imports: Vec::new(),
            ring: Vec::new(),
            noted_by_me: BTreeSet::new(),
            note_nonce: 0,
            forged: 0,
            prices: false,
            price_base: 0,
            calls,
            new_calls: Vec::new(),
            new_deposits: Vec::new(),
            new_revenue: Vec::new(),
            unbacked: 0,
        })
    }

    /// Whether rows of `op` go to the ring and are imported: close and settle; the oracle price with
    /// [`Pipe::prices`].
    pub fn ring_op(&self, op: u8) -> bool {
        op == OP_CLOSE
            || op == OP_SETTLE
            || op == OP_ORACLE_OUT
            || (self.prices && op == OP_ORACLE_PRICE)
    }

    /// The oracle price row (op 5) a batch gives, applied on `before` to give `after` (with [`Pipe::prices`]):
    /// while the market's period is Live and before its expiry, when the contract's live value changed or a
    /// source's print moved (a new print of the same value too: each fresh print is a fresh mark, and a new term,
    /// whose mark starts empty, gets one at the next print). n is [`Pipe::price_base`] plus the oracle position (it
    /// only grows), the value the contract's live value in the market's value units (the card takes its tick:
    /// `settle::oracle_tick`). A function of the applied batches and the chain's base only: every service derives
    /// the same rows. The model's own price row (`Service::derive`, on a change of value only) is not used here.
    pub fn price_row(&self, before: &Orderer, after: &Orderer) -> Option<Row> {
        let m = after.service.market(self.g.market)?;
        let lists = &after.service.lists;
        if lists.oracle_time() >= m.expiry {
            return None;
        }
        let o = lists.oracle_now();
        if o.period(&m.product, m.expiry)?.status != PeriodStatus::Live {
            return None;
        }
        let value = live_value(o, &m.product, m.expiry)?;
        let prints = |x: &Orderer| {
            let o = x.service.lists.oracle_now();
            (0u32..)
                .map_while(|h| o.head(&m.product, h))
                .map(|h| (h.value_claim_seq, h.value_source_ts, h.value, h.print_count))
                .collect::<Vec<_>>()
        };
        let was = live_value(before.service.lists.oracle_now(), &m.product, m.expiry);
        if was == Some(value) && prints(before) == prints(after) {
            return None;
        }
        Some(Row {
            market: m.market,
            op: OP_ORACLE_PRICE,
            source: 0,
            n: self.price_base.saturating_add(lists.oracle_pos() as u64),
            value,
            account: 0,
            ..Default::default()
        })
    }

    fn weight(&self, set: u64) -> u64 {
        self.g
            .notes
            .iter()
            .enumerate()
            .filter(|(i, _)| set >> i & 1 == 1)
            .map(|(_, k)| k.weight)
            .sum()
    }

    /// The note weight `digest` has in the committed stream so far.
    pub fn note_weight(&self, digest: &Digest32) -> u64 {
        self.weight(self.noted.get(digest).copied().unwrap_or(0))
    }

    /// The validators that noted `digest` (where to fetch its bytes).
    pub fn holders(&self, digest: &Digest32) -> Vec<usize> {
        let set = self.noted.get(digest).copied().unwrap_or(0);
        (0..self.g.notes.len())
            .filter(|i| set >> i & 1 == 1)
            .collect()
    }

    /// One committed request, in position order. Notes and imports are
    /// recorded; everything else is the market's and ignored.
    pub fn committed(&mut self, position: u64, request: &[u8]) {
        if let Some(row) = import_row(request) {
            if row.market == self.g.market {
                self.imports.push((position, row));
            }
            return;
        }
        let Some(h) = parse(request) else { return };
        if h.genesis != self.g.chain || h.market != self.g.market {
            return;
        }
        // An account's own collateral into the oracle (`OP_ORACLE_IN`, tensor/release/docs/oracle.md section 8): the feed carries
        // only those that applied. The leader's service submits its CashIn; every service checks it against this.
        // The house's revenue moved into the oracle (`OP_HOUSE_REVENUE`, an import the card checks against its own
        // state; docs/oracle.md): the feed carries only those that applied. The leader's
        // service submits its HouseRevenue; every service checks it against this.
        if let Some((account, amount)) = crate::user::revenue_of(&h) {
            self.calls.revenue.insert(position, (account, amount));
            self.new_revenue.push((position, account, amount));
            return;
        }
        if let Some((account, amount)) = crate::user::deposit_of(&h) {
            self.calls.deposits.insert(position, (account, amount));
            self.new_deposits.push((position, account, amount));
            return;
        }
        let Some(v) = self
            .g
            .notes
            .iter()
            .position(|k| k.account == h.account && k.session == h.session)
        else {
            // Not a validator's note: a user's call note piece, if it has the form. The feed carries only pieces the
            // chain admitted (their signature, session and nonce checked by the cards; the gateway relays no other).
            if let Some((account, digest)) = self.calls.piece(position, &h) {
                self.new_calls.push((position, account, digest));
            }
            return;
        };
        let Some((piece, bytes)) = note_piece(&h) else {
            return;
        };
        if !note_signed(&self.g.notes[v], request) {
            self.forged += 1; // not this validator's note: it counts for nothing
            return;
        }
        let (have, digest) = &mut self.partial[v];
        if piece == 0 {
            *have = 0;
        }
        if piece != *have {
            *have = 0; // out of turn: this validator's note is dropped
            return;
        }
        digest[8 * piece..8 * piece + 8].copy_from_slice(&bytes);
        *have += 1;
        if *have < NOTE_PIECES {
            return;
        }
        *have = 0;
        let d = *digest;
        let before = self.note_weight(&d);
        *self.noted.entry(d).or_insert(0) |= 1 << v;
        let after = self.note_weight(&d);
        let threshold = if self.variant == Variant::AcceptOnFirstNote {
            1
        } else {
            self.g.quorum
        };
        if before < threshold && after >= threshold && !self.accepted.iter().any(|(_, a)| *a == d) {
            self.accepted.push((position, d));
        }
    }

    /// Applies the accepted batches in order while their bytes are here or
    /// `fetch` gets them from a holder (checked by digest). Stops at a batch no
    /// holder gives: the oracle list waits; the card does not. Returns the
    /// market rows derived.
    pub fn apply_ready(&mut self, fetch: &mut Fetch) -> Vec<Row> {
        let mut out = Vec::new();
        while self.next < self.accepted.len() {
            let mut at = self.next;
            if self.variant == Variant::ReorderAccepted && self.accepted.len() >= 2 && at < 2 {
                at = 1 - at;
            }
            let d = self.accepted[at].1;
            if !self.orderer.store.holds(&d) {
                let holders = self.holders(&d);
                match fetch(&d, &holders) {
                    Some(bytes) if sha256(&bytes) == d => {
                        self.orderer.receive(&bytes);
                    }
                    _ => break,
                }
            }
            let bytes = self.orderer.store.get(&d).expect("held");
            self.next += 1;
            // The same decision at every service: they all hold these bytes.
            let row = match Batch::from_bytes(&bytes) {
                Some(b) if b.seq == self.orderer.seq + 1 && b.prev == self.orderer.last => {
                    ListRow::of(&bytes, b.seq, b.prev)
                }
                _ => {
                    self.skipped.push(d);
                    continue;
                }
            };
            let before = self.prices.then(|| self.orderer.clone());
            match self.orderer.certified(&row) {
                Ok(Applied::Rows(mut rows)) => {
                    if let Some(b) = before {
                        // The model's own price row (on a change of value) gives way to this one.
                        rows.retain(|r| r.op != OP_ORACLE_PRICE);
                        rows.extend(self.price_row(&b, &self.orderer));
                    }
                    self.derived.push((d, rows.clone()));
                    out.extend(rows);
                }
                _ => self.skipped.push(d),
            }
        }
        out
    }

    /// Whether this service notes `digest` now (host clock `now_ms`): it holds
    /// bytes that decode as the next batch on what it applied, within the
    /// bound, no oracle node stamped beyond its clock plus the tolerance. If
    /// so it posts the rows that batch produces to its ring first, then
    /// returns the four notes to submit. `sign` signs with its note session.
    pub fn note(
        &mut self,
        digest: &Digest32,
        now_ms: u64,
        sign: &mut dyn FnMut(&[u8]) -> [u8; 64],
    ) -> Option<Vec<Vec<u8>>> {
        if self.noted_by_me.contains(digest) {
            return None;
        }
        let bytes = self.orderer.store.get(digest)?;
        let batch = Batch::from_bytes(&bytes)?;
        let row = self.orderer.row_for(batch.seq, digest, true)?;
        if self.variant != Variant::IgnoreTime {
            let late = batch.nodes.iter().any(|n| match n {
                Node::Oracle { time, .. } => {
                    time.saturating_mul(1000) > now_ms.saturating_add(self.g.tolerance_ms)
                }
                Node::Stake { .. } => false,
            });
            if late {
                return None;
            }
        }
        // Every user's call in it backed by that user's call note in the committed stream (`crate::user`): a leader
        // can delay a user's call, never forge, alter or replay one.
        let backed = batch.nodes.iter().all(|n| {
            let events = match n {
                Node::Oracle { calls, .. } => calls,
                Node::Stake { events } => events,
            };
            events
                .iter()
                .all(|s| self.calls.backs(s, &self.g.chain, self.g.market))
        });
        if !backed {
            self.unbacked += 1;
            return None;
        }
        // The rows applying it gives, posted before the note is sent.
        let mut ahead = self.orderer.clone();
        if let Ok(Applied::Rows(rows)) = ahead.certified(&row) {
            let price = self
                .prices
                .then(|| self.price_row(&self.orderer, &ahead))
                .flatten();
            let rows: Vec<Row> = rows
                .into_iter()
                .filter(|r| r.op != OP_ORACLE_PRICE)
                .chain(price)
                .filter(|r| self.ring_op(r.op))
                .collect();
            self.ring.extend(rows);
        }
        self.noted_by_me.insert(*digest);
        let key = self.g.notes[self.me];
        let out = notes(
            &self.g.chain,
            self.g.market,
            &key,
            self.note_nonce,
            digest,
            sign,
        );
        self.note_nonce += NOTE_PIECES as u64;
        Some(out)
    }

    /// The imports due (for the service of the validator that submits them):
    /// close and settle rows of applied batches whose note weight reached
    /// `import_weight`, not yet in the committed stream.
    pub fn imports_due(&self) -> Vec<Row> {
        let mut out = Vec::new();
        for (d, rows) in &self.derived {
            if self.note_weight(d) < self.g.import_weight {
                continue;
            }
            for r in rows.iter().filter(|r| self.ring_op(r.op)) {
                if !self.imports.iter().any(|(_, x)| x == r) {
                    out.push(*r);
                }
            }
        }
        out
    }

    /// Whether the committed import `row` is one this service derived (so its
    /// card's ring holds it): a committed import it did not derive is refused
    /// by its card, and that is a divergence to report.
    pub fn agrees(&self, row: &Row) -> bool {
        self.derived.iter().any(|(_, rows)| rows.contains(row))
    }

    /// A fingerprint of the lists, the acceptance order and the rows, to compare services.
    pub fn fingerprint(&self) -> Digest32 {
        let mut h = Sha256::new();
        h.update(b"amoeba/tensor/oracle-pipe/v1");
        h.update(self.orderer.fingerprint());
        for (p, d) in &self.accepted[..self.next] {
            h.update(p.to_le_bytes());
            h.update(d);
        }
        h.finalize().into()
    }
}

// ---- Settlement, checked on the processor ---------------------------------------------

/// Every account's collateral after settlement at `value`, as a pure function
/// of the rows at the close (`collateral::Market` `Settle`): collateral +
/// net_lots × per_lot, net_lots 0.
pub fn payouts(rows: &[Account], terms: &Terms, value: u64) -> Vec<i128> {
    let s = i128::from(terms.per_lot(value));
    rows.iter()
        .map(|a| i128::from(a.collateral) + i128::from(a.net_lots) * s)
        .collect()
}

/// A service's check of its card's settlement: the rows after the settle
/// import equal [`payouts`] of the rows before it, every position is flat, no
/// payout is negative, and the market's cash is conserved.
pub fn check_settlement(
    before: &[Account],
    after: &[Account],
    terms: &Terms,
    value: u64,
) -> Res<()> {
    if before.len() != after.len() {
        return Err(Error("settlement: another account count"));
    }
    if before.iter().map(|a| i128::from(a.net_lots)).sum::<i128>() != 0 {
        return Err(Error("settlement: positions before do not net to zero"));
    }
    let expected = payouts(before, terms, value);
    let mut cash_after = 0i128;
    for (a, e) in after.iter().zip(&expected) {
        if a.net_lots != 0 {
            return Err(Error("settlement: a position left open"));
        }
        if *e < 0 {
            return Err(Error("settlement: a negative payout"));
        }
        if i128::from(a.collateral) != *e {
            return Err(Error("settlement: a payout differs from the rulebook"));
        }
        cash_after += i128::from(a.collateral);
    }
    let cash_before: i128 = before.iter().map(|a| i128::from(a.collateral)).sum();
    if cash_before != cash_after {
        return Err(Error("settlement: cash not conserved"));
    }
    Ok(())
}

// ---- A model of the card's side (tests and the scanner) --------------------------------

/// What the pipeline's sink does with each committed request, modelled on the
/// processor: trades on the funded ledger (`collateral::Market`), imports
/// checked against this validator's ring (`settle::ring_check`: the newest row
/// for (market, op, n); absent or different = refused). Not a validator path.
#[derive(Clone)]
pub struct CardModel {
    pub market: collateral::Market,
    pub market_id: u32,
    /// The rows its service posted, oldest first.
    pub ring: Vec<Row>,
    /// Refused records: (position, why). In the pipeline a refusal halts the leader.
    pub refused: Vec<(u64, &'static str)>,
    /// Every note's outcome reason (must be a rejection).
    pub note_reasons: Vec<u8>,
    /// The account rows just before each applied import: (row, rows before).
    pub before_import: Vec<(Row, Vec<Account>)>,
    /// Every trade and cash request's outcome: (position, kind, reason).
    pub outcomes: Vec<(u64, u32, u8)>,
}

impl CardModel {
    pub fn new(market: collateral::Market, market_id: u32) -> Self {
        Self {
            market,
            market_id,
            ring: Vec::new(),
            refused: Vec::new(),
            note_reasons: Vec::new(),
            before_import: Vec::new(),
            outcomes: Vec::new(),
        }
    }

    pub fn execute(&mut self, position: u64, request: &[u8], notes: &[NoteKey]) {
        if let Some(row) = import_row(request) {
            let newest = self
                .ring
                .iter()
                .rev()
                .find(|r| r.market == row.market && r.op == row.op && r.n == row.n);
            match newest {
                None => self
                    .refused
                    .push((position, "import: no ring row (IMPORT_WAITING)")),
                Some(r) if r != &row => self
                    .refused
                    .push((position, "import: another ring row (MALFORMED)")),
                Some(_) => {
                    self.before_import.push((row, self.market.accounts.clone()));
                    let e = if row.op == OP_CLOSE {
                        collateral::Event::Close
                    } else {
                        collateral::Event::Settle { value: row.value }
                    };
                    self.market.apply(&e);
                }
            }
            return;
        }
        let Some(h) = parse(request) else {
            self.refused.push((position, "malformed"));
            return;
        };
        if h.kind == KIND_CASH && h.body.len() == 64 {
            // Cash (`tc.cuh` do_cash, measured on the card, section 9): a withdraw is taken in every
            // phase; a deposit credits only on a faucet genesis (none here: UNKNOWN_OP while Open)
            // and is MARKET_CLOSED once the market is Closed or Final.
            let (op, amount) = (h.body[1], le64(&h.body[40..]));
            let reason = if op == OP_WITHDRAW {
                self.market
                    .apply(&collateral::Event::Withdraw {
                        account: h.account,
                        amount,
                    })
                    .reason
            } else {
                self.market.executed += 1;
                if self.market.phase == collateral::Phase::Open {
                    UNKNOWN_OP
                } else {
                    collateral::MARKET_CLOSED
                }
            };
            self.outcomes.push((position, h.kind, reason));
            return;
        }
        let Some((op, side, price, qty, target)) = trade_fields(&h) else {
            // Grants and other root requests take a position and touch no row here.
            self.market.executed += 1;
            return;
        };
        let e = if op == OP_CANCEL {
            collateral::Event::Cancel {
                account: h.account,
                side,
                price,
                target,
            }
        } else {
            collateral::Event::Limit {
                account: h.account,
                side,
                price,
                qty,
            }
        };
        let o = self.market.apply(&e);
        self.outcomes.push((position, h.kind, o.reason));
        if notes
            .iter()
            .any(|k| k.account == h.account && k.session == h.session)
        {
            self.note_reasons.push(o.reason);
        }
    }
}
