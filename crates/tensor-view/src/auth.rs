//! A port of the ordered admission rules of `kernels/protocol/auth.cuh`
//! (`apply_with`) and the request format of `auth_wire.cuh`, for re-deriving
//! after the fact what each certified event did. Display and cross-checking
//! only.
//!
//! Sessions are Ed25519 (`GRANT`, or `GRANT_KEYED` scheme 1) or Falcon-512
//! (`GRANT_KEYED` scheme 2, its 897-byte key sent first in two unsigned `KEY`
//! parts that wait in a pending table; tensor/release/docs/keys-and-identity.md §4.3).
//!
//! Roots may be paired (tensor/release/docs/keys-and-identity.md §4.4,
//! §4.5): a paired root's request carries an R
//! commitment in the header's reserved words, opens the account's backup
//! context (`AWAITING_BACKUP`, no root nonce used) and applies at the position
//! of the last of its twelve `SLH_PART` pieces. `ROOT_CHANGE` replaces an
//! account's root pair and revokes its sessions.
//!
//! NOT checked here: signatures (Falcon root signatures on grants and
//! revocations, Ed25519 and Falcon session signatures on trades, the SLH-DSA
//! backup signature's pieces) and the Ed25519 point validity of a granted
//! session key. The certified history was admitted by the validators' GPUs,
//! which check those; this reader takes them as given and says so. What it
//! does check is their form: a session signature's length against its
//! session's scheme (64 bytes for Ed25519, 2..=713 with det512's header byte 1
//! zero for Falcon), that a Falcon key's two parts join to the hash its grant
//! or root change names, a changed root's Falcon key encoding, and that piece
//! 0's R gives the R commitment its root request carried.
//!
//! Whether a root is paired: this reader has no genesis SLH section. Certified
//! history holds only admitted requests, so a root request with an R
//! commitment is a paired root's, and one without is a Falcon-only root's;
//! once the history has shown which (`State::paired`), the other form is
//! MALFORMED, as on the device (`paired != committed`).
//!
//! A market opened with Worm VM v2 (`State::open` with a `worm::Opening`) is
//! a funded Core B market of `market::ACCOUNTS` root slots that also takes
//! kinds 19-22 (`crate::worm`), in the sink's order: a request from a bound
//! sub-account is refused, REGISTER and a root CONTROL are root requests and a
//! hot CONTROL a session request (their signature, retry and nonce rules as
//! any other's), a TICK takes its position and its placements' after it (9
//! December: no slot rows; kind 23 parses as no request does), and a refused
//! v2 row takes no position. Without an opening the kinds are MALFORMED, as in
//! a build without `TC_WORM_VM`.
use crate::framing::{u32_at, u64_at};
use crate::journal::{domain, Id};
use crate::market::{Market, Outcome, Tx};
use crate::worm::{self, Opening, WormVm, WORM_CONTROL, WORM_REGISTER, WORM_TICK};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const HEADER_BYTES: usize = 104;
pub const MAX_BODY: usize = 64;
pub const MAX_SIGNATURE: usize = 713;
pub const MAX_REQUEST_BYTES: usize = HEADER_BYTES + MAX_BODY + 2 + MAX_SIGNATURE;
pub const ROOTS: u32 = 2;
pub const SESSIONS: usize = 8;
pub const RECEIPTS: usize = 32;
pub const NONCE_WINDOW: u64 = 64;

pub const GRANT: u32 = 1;
pub const REVOKE: u32 = 2;
pub const TRADE: u32 = 3;
/// One part of a Falcon key (auth_wire.cuh `KEY`): unsigned, session 0,
/// nonce = the part's index 0 or 1, body = sha256(key) || 449 key bytes.
pub const KEY: u32 = 11;
/// A root-signed grant that names its session's scheme (pq-accounts §2).
pub const GRANT_KEYED: u32 = 15;
/// One piece of a paired root's backup signature (auth_wire.cuh `SLH_PART`):
/// unsigned, header account = the account, nonce = the root request's nonce,
/// session = the piece's index (below `SLH_PIECES`), body = the root
/// request's id (32 bytes) then the piece (`slh_piece_bytes(index)` bytes).
pub const SLH_PART: u32 = 16;
/// A root-signed change of the account's root (pq-accounts §5): body
/// sha256(new Falcon key) || new SLH-DSA key (all zero: Falcon-only from
/// then on), the new Falcon key first in two `KEY` parts.
pub const ROOT_CHANGE: u32 = 17;
/// `OPEN` for a pair (auth_wire.cuh `OPEN_PAIR`): session 0, root nonce 0,
/// body sha256(Falcon key) || SLH-DSA key. Parsed; never applies here (both
/// roots are genesis keys: ACCOUNT_TAKEN).
pub const OPEN_PAIR: u32 = 18;

/// The backup signature's pieces and their sizes (crypto::slh_dsa::piece_bytes).
pub const SLH_PIECES: u64 = 12;
pub const SLH_KEY_BYTES: usize = 32;
pub const SLH_PART_MAX_BODY: usize = 32 + 736;
const _: () = assert!(HEADER_BYTES + SLH_PART_MAX_BODY + 2 <= MAX_REQUEST_BYTES);
pub fn slh_piece_bytes(piece: u64) -> usize {
    match piece {
        0 => 736,
        1..=6 => 720,
        7 => 640,
        _ => 624,
    }
}

/// The R commitment (auth_wire.cuh): sha256("amoeba-l1/slh-r/v1" || R)'s
/// first 8 bytes, R the first 16 bytes of `SLH_PART` piece 0, carried in the
/// header's reserved words (bytes 76..79 then 100..103) of a paired root's
/// request; both words zero in every other request.
pub const R_COMMIT_BYTES: usize = 8;
pub const SLH_R_BYTES: usize = 16;
const SLH_R_DOMAIN: &[u8; 18] = b"amoeba-l1/slh-r/v1";

/// The backup contexts (auth.cuh `TC_BACKUP_CONTEXTS`, `TC_BACKUP_WAYS`):
/// entries in buckets of `BACKUP_WAYS` by account.
pub const BACKUP_CONTEXTS: u32 = 1024;
pub const BACKUP_WAYS: u32 = 4;
pub const BACKUP_BUCKETS: u32 = BACKUP_CONTEXTS / BACKUP_WAYS;

/// Session schemes (pq-accounts §1): the byte 0 of a `GRANT_KEYED` body.
pub const SCHEME_ED25519: u8 = 0x01;
pub const SCHEME_FALCON: u8 = 0x02;
pub const DEPRECATED_SCHEMES: u32 = (1 << SCHEME_ED25519) | (1 << SCHEME_FALCON);

pub const FALCON_KEY_BYTES: usize = 897;
pub const KEY_HASH_BYTES: usize = 32;
pub const KEY_PART_BYTES: usize = 449;
pub const KEY_BODY_BYTES: usize = KEY_HASH_BYTES + KEY_PART_BYTES;
const _: () = assert!(2 * KEY_PART_BYTES == FALCON_KEY_BYTES + 1);
const _: () = assert!(HEADER_BYTES + KEY_BODY_BYTES + 2 <= MAX_REQUEST_BYTES);

/// The pending table of KEY parts (auth.cuh `TC_PENDING_KEYS`,
/// `TC_PENDING_WAYS`): entries in buckets of `PENDING_WAYS` by the slot a
/// part names.
pub const PENDING_KEYS: u32 = 4096;
pub const PENDING_WAYS: u32 = 4;
pub const PENDING_BUCKETS: u32 = PENDING_KEYS / PENDING_WAYS;

/// Control results (auth.cuh `ControlResult`).
pub const CONTROL_OK: u32 = 0;
pub const SESSION_NOT_FOUND: u32 = 1;
pub const NO_FREE_SLOT: u32 = 2;
pub const GRANT_BEFORE_REVOKE: u32 = 3;
/// A paired root's request opened its backup context, or an `SLH_PART` that
/// is not the last was accepted: a position, no root nonce, nothing else.
pub const AWAITING_BACKUP: u32 = 4;

/// Receipt categories (auth.cuh `Receipt.root`): a session request's, a root
/// request's, and a KEY part's, which no ring lookup ever matches; a backup
/// context's opening and its accepted pieces are kept under the same 2.
const RECEIPT_SESSION: u8 = 0;
const RECEIPT_ROOT: u8 = 1;
const RECEIPT_KEY: u8 = 2;
const RECEIPT_BACKUP: u8 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parsed {
    pub kind: u32,
    pub market: u32,
    pub account: u32,
    pub nonce: u64,
    pub session: u64,
    pub signed_len: usize,
    pub body: Vec<u8>,
    pub trade: Option<Tx>,
    /// The signature's length (0 for a KEY part or an SLH_PART).
    pub signature_len: usize,
    /// The signature's byte 1 (det512's header byte, zero in a Falcon
    /// signature); 0 when the signature is shorter than 2 bytes.
    pub signature_byte1: u8,
    /// The R commitment in the header's reserved words (bytes 76..79 then
    /// 100..103), when either is non-zero: a paired root's request.
    pub r_commit: Option<[u8; R_COMMIT_BYTES]>,
}

/// The kinds whose header may carry an R commitment (auth_wire.cuh
/// `r_commit_kind`: the root-signed ones; CASH too on the device, which this
/// reader does not parse; a root WORM_CONTROL's depends on its body, `parse`).
fn r_commit_kind(kind: u32) -> bool {
    matches!(
        kind,
        GRANT | REVOKE | GRANT_KEYED | ROOT_CHANGE | WORM_REGISTER
    )
}

/// The header's R commitment words, `None` when both are zero.
fn r_commitment(b: &[u8]) -> Option<[u8; R_COMMIT_BYTES]> {
    let mut c = [0u8; R_COMMIT_BYTES];
    c[..4].copy_from_slice(&b[76..80]);
    c[4..].copy_from_slice(&b[100..104]);
    c.iter().any(|&x| x != 0).then_some(c)
}

/// `auth::parse`: the request's format, without its signature. A trade's
/// signature may be 2..=713 bytes here; which lengths its session takes is
/// checked in `State::apply`, once the session (and so its scheme) is known.
pub fn parse(b: &[u8]) -> Option<Parsed> {
    if b.len() < HEADER_BYTES + 2 || b.len() > MAX_REQUEST_BYTES {
        return None;
    }
    if b[..32] != domain("amoeba/tensor/auth/v1") {
        return None;
    }
    let kind = u32_at(b, 64);
    let r_commit = r_commitment(b);
    let root_control =
        kind == WORM_CONTROL && b.len() >= HEADER_BYTES + 64 + 2 && b[HEADER_BYTES + 1] == 1;
    if r_commit.is_some() && !r_commit_kind(kind) && !root_control {
        return None;
    }
    if !(GRANT..=TRADE).contains(&kind)
        && !matches!(kind, KEY | GRANT_KEYED | SLH_PART | ROOT_CHANGE | OPEN_PAIR)
        && !worm::is_kind(kind)
    {
        return None;
    }
    let (market, account, nonce, session, body_len) = (
        u32_at(b, 68),
        u32_at(b, 72),
        u64_at(b, 80),
        u64_at(b, 88),
        u32_at(b, 96) as usize,
    );
    // (body_size_of: an SLH_PART's body follows its piece index; a piece
    // index past the last is no request.)
    let expected = match kind {
        GRANT => 32,
        REVOKE => 0,
        KEY => KEY_BODY_BYTES,
        SLH_PART if session < SLH_PIECES => 32 + slh_piece_bytes(session),
        SLH_PART => return None,
        worm::WORM_UPLOAD_PART => tensor_worm_vm::coreb::wire::PART_BODY_BYTES,
        _ => 64,
    };
    let granted = kind == GRANT || kind == GRANT_KEYED;
    if body_len != expected || (granted && session != nonce) {
        return None;
    }
    if (kind == KEY && (session != 0 || nonce > 1))
        || (kind == OPEN_PAIR && (session != 0 || nonce != 0))
    {
        return None;
    }
    let signed_len = HEADER_BYTES + body_len;
    if b.len() < signed_len + 2 {
        return None;
    }
    let sig_len = b[signed_len] as usize | (b[signed_len + 1] as usize) << 8;
    if sig_len > MAX_SIGNATURE || b.len() != signed_len + 2 + sig_len {
        return None;
    }
    // KEY, SLH_PART, an upload part and the leader's TICK are unsigned; every other kind is signed.
    let unsigned = matches!(kind, KEY | SLH_PART | worm::WORM_UPLOAD_PART | WORM_TICK);
    if (unsigned && sig_len != 0) || (!unsigned && sig_len < 2) {
        return None;
    }
    let body = b[HEADER_BYTES..signed_len].to_vec();
    // Part 1 holds key bytes 449..896 and a zero: anything else there is no key's part.
    if kind == KEY && nonce == 1 && body[KEY_BODY_BYTES - 1] != 0 {
        return None;
    }
    // A keyed grant: byte 0 the scheme (checked in `apply`: SchemeRefused),
    // bytes 1..31 zero, bytes 32..63 the key or its hash.
    if kind == GRANT_KEYED && body[1..32].iter().any(|&x| x != 0) {
        return None;
    }
    // v2 forms (auth_wire.cuh parse, TC_WORM_VM): REGISTER and a root CONTROL
    // sign with the root (session 0), a hot CONTROL (PAUSE only) names its
    // session; a TICK carries account 0, session 0 and a zero body but its
    // time.
    if kind == WORM_REGISTER && (body[36..].iter().any(|&x| x != 0) || session != 0) {
        return None;
    }
    if kind == WORM_CONTROL {
        let (op, authority) = (body[0], body[1]);
        let used = match op {
            2 => 32,
            3 => 10,
            4 => 9,
            _ => 0,
        };
        if body[2..8].iter().any(|&x| x != 0)
            || body[16 + used..].iter().any(|&x| x != 0)
            || op > 4
            || authority > 1
            || (op == 4 && body[24] > 1)
            || (authority == 0 && (op != 0 || session == 0 || r_commit.is_some()))
            || (authority == 1 && session != 0)
        {
            return None;
        }
    }
    if worm::leader_row(kind) && (body[8..].iter().any(|&x| x != 0) || account != 0 || session != 0)
    {
        return None;
    }
    let mut trade = None;
    if kind == TRADE {
        let t = Tx {
            version: body[0],
            op: body[1],
            side: body[2],
            flags: body[3],
            market: u32_at(&body, 4),
            account: u32_at(&body, 8),
            price: u32_at(&body, 12),
            qty: u32_at(&body, 16),
            pad: u32_at(&body, 20),
            nonce: u64_at(&body, 24),
            target: u64_at(&body, 32),
            reserved: [u64_at(&body, 40), u64_at(&body, 48), u64_at(&body, 56)],
        };
        if t.version != 0
            || t.flags != 0
            || t.pad != 0
            || t.reserved.iter().any(|&r| r != 0)
            || (t.op != 1 && t.op != 2)
            || t.market != market
            || t.account != account
            || t.nonce != nonce
        {
            return None;
        }
        trade = Some(t);
    }
    Some(Parsed {
        kind,
        market,
        account,
        nonce,
        session,
        signed_len,
        body,
        trade,
        signature_len: sig_len,
        signature_byte1: if sig_len >= 2 { b[signed_len + 3] } else { 0 },
        r_commit,
    })
}

/// The commitment to `r` (piece 0's first 16 bytes) a paired root's request
/// carries (auth_wire.cuh `r_commitment_of`).
pub fn r_commitment_of(r: &[u8]) -> [u8; R_COMMIT_BYTES] {
    let d = Sha256::new()
        .chain_update(SLH_R_DOMAIN)
        .chain_update(&r[..SLH_R_BYTES])
        .finalize();
    d[..R_COMMIT_BYTES].try_into().unwrap()
}

/// A Falcon-512 public key's encoding (falcon_verify.cuh: header byte 9,
/// then `modq_decode`: 512 coefficients of 14 bits, most significant bit
/// first, each below q = 12289, no bits left over). Its form only: nothing is
/// verified with it here.
fn falcon_key_form(key: &[u8]) -> bool {
    if key.len() != FALCON_KEY_BYTES || key[0] != 9 {
        return false;
    }
    let (mut acc, mut bits) = (0u32, 0u32);
    for &byte in &key[1..] {
        acc = (acc << 8) | byte as u32;
        bits += 8;
        if bits >= 14 {
            bits -= 14;
            if (acc >> bits) & 0x3FFF >= 12289 {
                return false;
            }
        }
    }
    acc & ((1u32 << bits) - 1) == 0
}

/// A session-signed request's signature against its session's scheme, as far
/// as a reader without signature checks goes (pq-accounts §2, "Session-signed
/// requests"): exactly 64 bytes for Ed25519; 2..=713 bytes with det512's
/// header byte (byte 1) zero for Falcon, checked as for roots. Anything else
/// is BAD_SIGNATURE.
fn session_signature_fits(scheme: u8, p: &Parsed) -> bool {
    match scheme {
        SCHEME_ED25519 => p.signature_len == 64,
        SCHEME_FALCON => (2..=MAX_SIGNATURE).contains(&p.signature_len) && p.signature_byte1 == 0,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Cursor {
    next: u64,
    exhausted: bool,
    revoked: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Window {
    pub top: u64,
    pub used: u64,
}

#[derive(PartialEq, Eq, Debug)]
enum NonceState {
    Free,
    Used,
    Dead,
}

impl Window {
    fn state(&self, n: u64) -> NonceState {
        if n == u64::MAX {
            return NonceState::Dead;
        }
        if self.top == 0 || n >= self.top {
            return NonceState::Free;
        }
        let below = self.top - 1 - n;
        if below == 0 {
            return NonceState::Used;
        }
        if below > NONCE_WINDOW {
            return NonceState::Dead;
        }
        if (self.used >> (below - 1)) & 1 == 1 {
            NonceState::Used
        } else {
            NonceState::Free
        }
    }
    fn use_(&mut self, n: u64) {
        if n == u64::MAX {
            return;
        }
        if self.top == 0 {
            self.top = n + 1;
            self.used = 0;
            return;
        }
        if n < self.top && (n + 1 == self.top || self.top - 1 - n > NONCE_WINDOW) {
            return;
        }
        if n >= self.top {
            let d = n - (self.top - 1);
            self.used = if d < NONCE_WINDOW {
                (self.used << d) | (1u64 << (d - 1))
            } else if d == NONCE_WINDOW {
                1u64 << (NONCE_WINDOW - 1)
            } else {
                0
            };
            self.top = n + 1;
            return;
        }
        self.used |= 1u64 << (self.top - 2 - n);
    }
}

#[derive(Clone, Debug)]
pub struct Session {
    pub account: u32,
    pub active: bool,
    pub id: u64,
    pub granted_at: u64,
    /// `SCHEME_ED25519` (every `GRANT`) or `SCHEME_FALCON`.
    pub scheme: u8,
    /// The Ed25519 key, or sha256 of the 897-byte Falcon key.
    pub key: [u8; 32],
    pub nonce: Window,
}

#[derive(Clone, Debug, Default)]
struct Receipt {
    used: bool,
    account: u32,
    /// `RECEIPT_SESSION`, `RECEIPT_ROOT` or `RECEIPT_KEY`.
    root: u8,
    session: u64,
    nonce: u64,
    request: Id,
    position: u64,
}

/// The KEY parts that arrived for one (key hash, slot) (auth.cuh
/// `PendingKey`). Kept with the state, not committed, dropped when its grant
/// installs the session or when its two parts do not join to its hash.
#[derive(Clone, Debug)]
struct PendingKey {
    /// The position of the entry's first part (never 0: a free entry is absent).
    at: u64,
    hash: [u8; 32],
    /// Key bytes 0..448 and 449..896 (part 1's last byte the zero pad).
    part: [Option<Box<[u8; KEY_PART_BYTES]>>; 2],
    /// The account slot the parts name (their header's account).
    slot: u32,
}

impl PendingKey {
    fn complete(&self) -> bool {
        self.part.iter().all(Option::is_some)
    }
    /// The 897 key bytes of a complete entry.
    fn key(&self) -> Vec<u8> {
        let [Some(a), Some(b)] = &self.part else {
            return Vec::new();
        };
        let mut key = a.to_vec();
        key.extend_from_slice(&b[..FALCON_KEY_BYTES - KEY_PART_BYTES]);
        key
    }
}

/// A paired root's request waiting for its backup signature's pieces
/// (auth.cuh `BackupContext`). Kept with the state, not committed; one an
/// account. The piecewise SLH-DSA state is not kept: pieces are taken as
/// verified here.
#[derive(Clone, Debug)]
struct BackupContext {
    /// The position it opened at (never 0: a free entry is absent).
    at: u64,
    /// Its request's root nonce.
    nonce: u64,
    account: u32,
    /// The pieces accepted so far.
    pieces: u64,
    /// The request's id: the backup signature's message.
    id: Id,
    r_commit: [u8; R_COMMIT_BYTES],
    /// The root request, applied when its last piece arrives.
    request: Parsed,
}

/// Why an event would not take a position (auth.cuh `Admission`, minus APPLIED).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    Malformed,
    WrongGenesis,
    WrongMarket,
    UnknownAccount,
    /// A session request whose signature's length (or Falcon header byte)
    /// does not fit its session's scheme; an `SLH_PART` piece 0 whose R does
    /// not give its root request's R commitment.
    BadSignature,
    UnknownSession,
    Retry,
    NonceConflict,
    RevokedSession,
    AlreadyExecuted,
    NonceGap,
    NonceExpired,
    CorruptState,
    PositionExhausted,
    /// A Falcon `GRANT_KEYED` or a `ROOT_CHANGE` whose key's two parts are
    /// not both pending for its account.
    KeyIncomplete,
    /// An `OPEN_PAIR` of an account slot that has a root (both here do).
    AccountTaken,
    /// A `GRANT_KEYED` naming a scheme the market does not accept (here: any
    /// but Ed25519 and Falcon; this reader has no genesis `session_schemes`).
    SchemeRefused,
    /// An `SLH_PART` with no open backup context for its account, naming
    /// another request, out of order, or whose context's nonce is no longer
    /// the account's next (auth.cuh BACKUP_REFUSED, 20).
    BackupRefused,
    /// Worm VM v2: a v2 rule refused the row (the device's WORM_REFUSED: no
    /// position, no nonce used); `control` is the reply's `cls << 8 | code`.
    WormRefused {
        control: u32,
    },
    /// Worm VM v2: a body or part the v2 layer finds malformed (MALFORMED,
    /// class 1 in `control`): no position.
    WormMalformed {
        control: u32,
    },
}

/// What one admitted event did.
#[derive(Clone, Debug)]
pub struct Applied {
    pub position: u64,
    /// The request. For a backup context's opening and for the last
    /// `SLH_PART`, the root request (its kind is the result's, as on the
    /// device); for the other pieces, the piece.
    pub parsed: Parsed,
    pub control: u32,
    /// Trades only.
    pub outcome: Option<Outcome>,
    /// The request id its receipt keeps (and its leaf binds): the piece's for
    /// an `SLH_PART`, the last piece's for a root request applied at it.
    pub request: Id,
    /// A v2 row's summary (a VM-on market).
    pub worm: Option<Box<worm::WormEvent>>,
}

/// One market's ordered state: the market, the root nonce cursors, the
/// sessions and the recent receipts that retries are answered from.
#[derive(Clone)]
pub struct State {
    pub genesis: Id,
    pub market: Market,
    /// One cursor per root slot: `ROOTS` on a legacy market, `market::ACCOUNTS`
    /// on a VM-on one.
    roots: Vec<Cursor>,
    pub sessions: Vec<Session>,
    receipts: Vec<Receipt>,
    receipt_count: usize,
    /// The pending table, sparse: entry index (bucket * PENDING_WAYS + way)
    /// to its entry; an absent index is a free entry.
    pending: BTreeMap<u32, PendingKey>,
    /// The backup contexts, sparse as `pending` (bucket * BACKUP_WAYS + way).
    backup: BTreeMap<u32, BackupContext>,
    /// Whether each account's root is paired, as far as the history has
    /// shown: `Some(true)` from a backup context's opening or a ROOT_CHANGE
    /// to a non-zero SLH half, `Some(false)` from a root request applied
    /// without an R commitment or a ROOT_CHANGE to a zero half, `None`
    /// before either (no genesis SLH section is read here).
    pub paired: Vec<Option<bool>>,
    /// Deprecated schemes bitmask (`1 << scheme_id`, `auth.cuh State::deprecated`).
    pub deprecated: u32,
    /// Worm VM v2's bank, tick parameters and history: a VM-on market only.
    pub worm: Option<Box<WormVm>>,
    /// Session slots: `SESSIONS` on a legacy market; on a VM-on market one per
    /// root slot (Core B's own count is a build parameter this reader lacks).
    session_slots: usize,
}

/// A request's id (`sha256("amoeba/tensor/request/v1" || signed bytes)`).
fn request_id(bytes: &[u8], p: &Parsed) -> Id {
    Sha256::new()
        .chain_update(domain("amoeba/tensor/request/v1"))
        .chain_update(&bytes[..p.signed_len])
        .finalize()
        .into()
}

impl State {
    pub fn new(genesis: Id, market: u32) -> State {
        State {
            genesis,
            market: Market::new(market),
            roots: vec![Cursor::default(); ROOTS as usize],
            sessions: Vec::new(),
            receipts: vec![Receipt::default(); RECEIPTS],
            receipt_count: 0,
            pending: BTreeMap::new(),
            backup: BTreeMap::new(),
            paired: vec![None; ROOTS as usize],
            deprecated: 0,
            worm: None,
            session_slots: SESSIONS,
        }
    }

    /// A market's state from its opening: the legacy model without one; with
    /// a v2 opening, a funded Core B market of `market::ACCOUNTS` root slots
    /// holding the opening's collateral rows and v2 bank (`WormVm::open`).
    pub fn open(genesis: Id, market: u32, opening: Option<&Opening>) -> Result<State, String> {
        let Some(o) = opening else {
            return Ok(State::new(genesis, market));
        };
        let slots = crate::market::ACCOUNTS as usize;
        let mut s = State::new(genesis, market);
        s.market = Market::funded(market);
        s.roots = vec![Cursor::default(); slots];
        s.paired = vec![None; slots];
        s.session_slots = slots;
        s.worm = Some(Box::new(WormVm::open(genesis, o, &mut s.market)?));
        Ok(s)
    }

    /// The root slots this state takes requests from.
    pub fn root_slots(&self) -> u32 {
        self.roots.len() as u32
    }

    pub fn scheme_deprecated(&self, scheme: u8) -> bool {
        scheme < 32 && ((self.deprecated >> scheme) & 1) != 0
    }

    pub fn scheme_deprecate(&mut self, scheme: u8) -> bool {
        if scheme >= 32 || ((DEPRECATED_SCHEMES >> scheme) & 1) == 0 {
            return false;
        }
        self.deprecated |= 1u32 << scheme;
        true
    }

    /// `backup_find`: the account's open backup context, if any.
    fn backup_find(&self, account: u32) -> Option<u32> {
        let bucket = (account % BACKUP_BUCKETS) * BACKUP_WAYS;
        (bucket..bucket + BACKUP_WAYS)
            .find(|i| self.backup.get(i).is_some_and(|c| c.account == account))
    }

    /// `backup_take`: a new context's entry, a free one of the account's
    /// bucket, else the one opened longest ago.
    fn backup_take(&self, account: u32) -> u32 {
        let bucket = (account % BACKUP_BUCKETS) * BACKUP_WAYS;
        let mut entry = bucket;
        for i in bucket..bucket + BACKUP_WAYS {
            match self.backup.get(&i) {
                None => return i,
                // (`entry` is a held way here: a free way returned above.)
                Some(c) if c.at < self.backup[&entry].at => entry = i,
                Some(_) => {}
            }
        }
        entry
    }

    /// `backup_open`: a paired root's request that passed every rule before
    /// its effects opens (or replaces) the account's backup context at its
    /// own position and is answered AWAITING_BACKUP; its root nonce is not
    /// used. An exact retry while its context is open is answered (Retry, no
    /// position). Its receipt matches no ring lookup.
    fn backup_open(&mut self, p: Parsed, id: Id) -> Result<Applied, Refused> {
        let open = self.backup_find(p.account);
        if let Some(i) = open {
            let c = &self.backup[&i];
            if c.nonce == p.nonce && c.id == id {
                return Err(Refused::Retry);
            }
        }
        let entry = open.unwrap_or_else(|| self.backup_take(p.account));
        self.market.executed += 1;
        let position = self.market.executed;
        self.backup.insert(
            entry,
            BackupContext {
                at: position,
                nonce: p.nonce,
                account: p.account,
                pieces: 0,
                id,
                r_commit: p.r_commit.unwrap_or_default(),
                request: p.clone(),
            },
        );
        self.paired[p.account as usize] = Some(true);
        self.keep_receipt(position, p.account, RECEIPT_BACKUP, 0, p.nonce, id);
        Ok(Applied {
            position,
            parsed: p,
            control: AWAITING_BACKUP,
            outcome: None,
            request: id,
            worm: None,
        })
    }

    /// `apply_slh_part`, after `apply`'s parse, genesis, market and account
    /// checks. BackupRefused (no position, nothing changed) without an open
    /// context of a paired account, for another request's id, another nonce
    /// or a nonce no longer the account's next, or a piece out of order;
    /// piece 0's R must give the context's R commitment (BadSignature). The
    /// piece's own check is not made here. A piece that is not the last takes
    /// a position (AWAITING_BACKUP); the last applies the root request in
    /// `apply_with`'s backup mode, at its own position, and frees the
    /// context; refused, the context stays at 11 pieces.
    fn apply_slh_part(&mut self, bytes: &[u8], p: Parsed) -> Result<Applied, Refused> {
        let piece_id = request_id(bytes, &p);
        if p.session + 1 == SLH_PIECES {
            for old in &self.receipts[..self.receipt_count] {
                if old.account == p.account
                    && old.root == RECEIPT_BACKUP
                    && old.nonce == p.nonce
                    && old.request == piece_id
                {
                    return Err(Refused::Retry);
                }
            }
        }
        let cursor = self.roots[p.account as usize];
        let Some(entry) = self.backup_find(p.account) else {
            return Err(Refused::BackupRefused);
        };
        let c = &self.backup[&entry];
        if self.paired[p.account as usize] != Some(true)
            || c.nonce != p.nonce
            || cursor.exhausted
            || cursor.next != c.nonce
            || c.id[..] != p.body[..32]
            || p.session != c.pieces
        {
            return Err(Refused::BackupRefused);
        }
        if p.session == 0 && r_commitment_of(&p.body[32..]) != c.r_commit {
            return Err(Refused::BadSignature);
        }
        // (crypto::slh_dsa::piece_check and pieces_done: not checked here.)
        if p.session + 1 == SLH_PIECES {
            let request = c.request.clone();
            return self.apply_with(request, piece_id, true);
        }
        if self.market.executed == u64::MAX {
            return Err(Refused::PositionExhausted);
        }
        self.market.executed += 1;
        let position = self.market.executed;
        self.backup.get_mut(&entry).unwrap().pieces += 1;
        self.keep_receipt(position, p.account, RECEIPT_BACKUP, 0, p.nonce, piece_id);
        Ok(Applied {
            position,
            parsed: p,
            control: AWAITING_BACKUP,
            outcome: None,
            request: piece_id,
            worm: None,
        })
    }

    /// ROOT_CHANGE's own refusals (apply_with, after the GRANT_KEYED ones):
    /// the new Falcon key's two parts pending for the account
    /// (KeyIncomplete), and a Falcon-512 key's encoding (Malformed). Returns
    /// the entry the change consumes.
    fn root_change_parts(&self, p: &Parsed) -> Result<u32, Refused> {
        let entry = match self.pending_entry(p.account, &p.body[..32]) {
            Some(i) if self.pending[&i].complete() => i,
            _ => return Err(Refused::KeyIncomplete),
        };
        if !falcon_key_form(&self.pending[&entry].key()) {
            return Err(Refused::Malformed);
        }
        Ok(entry)
    }

    /// `pending_entry`: the entry holding `named`'s parts for `slot`, if any.
    fn pending_entry(&self, slot: u32, named: &[u8]) -> Option<u32> {
        let bucket = (slot % PENDING_BUCKETS) * PENDING_WAYS;
        (bucket..bucket + PENDING_WAYS).find(|i| {
            self.pending
                .get(i)
                .is_some_and(|e| e.slot == slot && e.hash[..] == *named)
        })
    }

    /// `pending_part`: an applied KEY part at `position` into the pending
    /// table. A new (hash, slot) takes a free entry of the slot's bucket,
    /// else the one whose first part came longest ago; a part already there
    /// replaces nothing; when both parts are there they must join to the
    /// entry's hash, else the entry is dropped.
    fn pending_part(&mut self, slot: u32, body: &[u8], index: u64, position: u64) {
        let named: [u8; 32] = body[..KEY_HASH_BYTES].try_into().unwrap();
        let entry = match self.pending_entry(slot, &named) {
            Some(i) => i,
            None => {
                let bucket = (slot % PENDING_BUCKETS) * PENDING_WAYS;
                let mut entry = bucket;
                for i in bucket..bucket + PENDING_WAYS {
                    match self.pending.get(&i) {
                        None => {
                            entry = i;
                            break;
                        }
                        // (`entry` is a held way here: a free first way broke out above.)
                        Some(e) if e.at < self.pending[&entry].at => entry = i,
                        Some(_) => {}
                    }
                }
                self.pending.insert(
                    entry,
                    PendingKey {
                        at: position,
                        hash: named,
                        part: [None, None],
                        slot,
                    },
                );
                entry
            }
        };
        let e = self.pending.get_mut(&entry).unwrap();
        let i = index as usize;
        if e.part[i].is_none() {
            e.part[i] = Some(Box::new(body[KEY_HASH_BYTES..].try_into().unwrap()));
            if let [Some(a), Some(b)] = &e.part {
                let joined: [u8; 32] = Sha256::new()
                    .chain_update(&a[..])
                    .chain_update(&b[..FALCON_KEY_BYTES - KEY_PART_BYTES])
                    .finalize()
                    .into();
                if joined != e.hash {
                    self.pending.remove(&entry);
                }
            }
        }
    }

    /// `apply_key` for a KEY part, after `apply`'s parse, genesis, market and
    /// account checks: no receipt-ring lookup and no nonce; it takes a
    /// position, goes into the pending table, and its receipt is kept as
    /// `RECEIPT_KEY`, so a resent part is applied again (and changes nothing).
    fn apply_key_part(&mut self, bytes: &[u8], p: Parsed) -> Result<Applied, Refused> {
        let id = request_id(bytes, &p);
        if self.market.executed == u64::MAX {
            return Err(Refused::PositionExhausted);
        }
        self.market.executed += 1;
        let position = self.market.executed;
        self.pending_part(p.account, &p.body, p.nonce, position);
        self.keep_receipt(position, p.account, RECEIPT_KEY, 0, p.nonce, id);
        Ok(Applied {
            position,
            parsed: p,
            control: CONTROL_OK,
            outcome: None,
            request: id,
            worm: None,
        })
    }

    /// GRANT_KEYED's own refusals, in the order of the pinned sink's auth.cuh
    /// `apply_with` (6 December 2026): after the receipt ring and the root
    /// nonce checks, before the slot choice and the position; scheme 0x02 needs
    /// its parts (KeyIncomplete), any scheme but 0x01 and 0x02 is SchemeRefused
    /// (SCHEME_REFUSED, 19 on the device). Neither takes a position.
    /// This reader has no genesis `session_schemes`, so it accepts Ed25519
    /// and Falcon and refuses every other scheme byte. A Falcon grant needs
    /// both parts of the hash it names pending for its account; it returns
    /// that entry, which the grant consumes when it installs the session.
    fn keyed_grant(&self, p: &Parsed) -> Result<Option<u32>, Refused> {
        match p.body[0] {
            SCHEME_ED25519 => Ok(None),
            SCHEME_FALCON => match self.pending_entry(p.account, &p.body[32..64]) {
                Some(i) if self.pending[&i].complete() => {
                    if !falcon_key_form(&self.pending[&i].key()) {
                        return Err(Refused::Malformed);
                    }
                    Ok(Some(i))
                }
                _ => Err(Refused::KeyIncomplete),
            },
            _ => Err(Refused::SchemeRefused),
        }
    }

    fn keep_receipt(
        &mut self,
        position: u64,
        account: u32,
        root: u8,
        session: u64,
        nonce: u64,
        request: Id,
    ) {
        self.receipts[((position - 1) % RECEIPTS as u64) as usize] = Receipt {
            used: true,
            account,
            root,
            session,
            nonce,
            request,
            position,
        };
        if self.receipt_count < RECEIPTS {
            self.receipt_count += 1;
        }
        let _ = self.receipts[0].used;
        let _ = self.receipts[0].position;
    }

    /// `apply_with`, in its order of checks, signatures taken as checked
    /// (their form against the session's scheme excepted). On a VM-on market
    /// every applied row's event leaf becomes the history (`WormVm::recorded`).
    pub fn apply(&mut self, bytes: &[u8]) -> Result<Applied, Refused> {
        let mut a = self.apply_row(bytes)?;
        if let Some(w) = self.worm.as_deref_mut() {
            w.recorded(&mut a);
        }
        Ok(a)
    }

    fn apply_row(&mut self, bytes: &[u8]) -> Result<Applied, Refused> {
        let p = parse(bytes).ok_or(Refused::Malformed)?;
        // A build without TC_WORM_VM parses no v2 kind.
        if worm::is_kind(p.kind) && self.worm.is_none() {
            return Err(Refused::Malformed);
        }
        if bytes[32..64] != self.genesis {
            return Err(Refused::WrongGenesis);
        }
        if p.market != self.market.market {
            return Err(Refused::WrongMarket);
        }
        if p.account >= self.root_slots() {
            return Err(Refused::UnknownAccount);
        }
        if let Some(w) = self.worm.as_deref_mut() {
            // A worm's sub-account is the VM's alone; a leader row's account names no signer.
            if !worm::leader_row(p.kind) && w.bound(p.account) {
                return Err(Refused::WormRefused {
                    control: 2 << 8
                        | u32::from(tensor_worm_vm::coreb::bundle::refusal_code(
                            tensor_worm_vm::coreb::registry::Refusal::SubAccountBound,
                        )),
                });
            }
            if matches!(p.kind, worm::WORM_UPLOAD_PART | WORM_TICK) {
                return self.apply_worm_row(bytes, p);
            }
        }
        match p.kind {
            KEY => return self.apply_key_part(bytes, p),
            // apply_key: with Falcon deprecated, OPEN_PAIR is SCHEME_REFUSED; otherwise into a keyed slot: ACCOUNT_TAKEN.
            OPEN_PAIR => {
                return Err(if self.scheme_deprecated(SCHEME_FALCON) {
                    Refused::SchemeRefused
                } else {
                    Refused::AccountTaken
                });
            }
            SLH_PART => return self.apply_slh_part(bytes, p),
            _ => {}
        }
        let id = request_id(bytes, &p);
        self.apply_with(p, id, false)
    }

    /// An upload part or a TICK (`worm_vm_positioned`): the v2 effect, then
    /// the position and a receipt that no root or session retry matches; a
    /// TICK at P that placed n orders also takes P + 1 ..= P + n, each with its
    /// own such receipt (`auth/record.cuh worm_vm_placed`: account 0, its
    /// request the tick id and index's binding). Refused: no position.
    fn apply_worm_row(&mut self, bytes: &[u8], p: Parsed) -> Result<Applied, Refused> {
        if self.market.executed == u64::MAX {
            return Err(Refused::PositionExhausted);
        }
        let w = self.worm.as_deref_mut().ok_or(Refused::Malformed)?;
        let mut event = worm::WormEvent::default();
        let (code, position) = match p.kind {
            WORM_TICK => {
                let time_ms = u64_at(&p.body, 0);
                let (code, o) = w.tick(&mut self.market, time_ms)?;
                event.tick = Some(worm::TickSummary {
                    tick_id: o.position,
                    time_ms,
                    admitted: o.admitted,
                    tripped: o.tripped,
                    intents: o.intent_outcomes.len(),
                    clearing_tick: o.clearing_tick,
                    fills: o.fills,
                    placements: o.placements.len(),
                    dropped_crossing: o.dropped_crossing.len(),
                });
                (code, o.position)
            }
            _ => {
                let code = w.upload(bytes)?;
                self.market.executed += 1;
                (code, self.market.executed)
            }
        };
        let id = request_id(bytes, &p);
        self.keep_receipt(position, p.account, RECEIPT_KEY, 0, p.nonce, id);
        if p.kind == WORM_TICK {
            for j in 1..=code {
                let request = tensor_worm_vm::coreb::leaf::placement_request(position, j);
                self.keep_receipt(position + u64::from(j), 0, RECEIPT_KEY, 0, 0, request);
            }
        }
        // An applied v2 row's control is 0; its code rides in its leaf's `rested`.
        event.code = code;
        Ok(Applied {
            position,
            parsed: p,
            control: CONTROL_OK,
            outcome: None,
            request: id,
            worm: Some(Box::new(event)),
        })
    }

    /// The rest of `apply_with` for a root or session request whose id is
    /// `id`. `backup`: the root request of a backup context whose last piece
    /// arrived (no R commitment rule, no second context; the context is
    /// freed once it applied).
    fn apply_with(&mut self, p: Parsed, id: Id, backup: bool) -> Result<Applied, Refused> {
        // A WORM_CONTROL signed with the owner's hot session (authority byte 0: PAUSE) is a session request.
        let root = p.kind != TRADE && !(p.kind == WORM_CONTROL && p.body[1] == 0);
        let granted = p.kind == GRANT || p.kind == GRANT_KEYED;
        let session = self
            .sessions
            .iter()
            .position(|s| s.account == p.account && s.id == p.session);
        if root {
            if !backup
                && self.scheme_deprecated(SCHEME_FALCON)
                && (self.paired[p.account as usize] == Some(false)
                    || (self.paired[p.account as usize].is_none() && p.r_commit.is_none()))
            {
                return Err(Refused::SchemeRefused);
            }
        } else {
            // The device checks deprecation and signature right after finding the
            // session, before the receipt ring.
            let Some(i) = session else {
                return Err(Refused::UnknownSession);
            };
            if self.scheme_deprecated(self.sessions[i].scheme) {
                return Err(Refused::SchemeRefused);
            }
            if !session_signature_fits(self.sessions[i].scheme, &p) {
                return Err(Refused::BadSignature);
            }
        }
        let category = if root { RECEIPT_ROOT } else { RECEIPT_SESSION };
        for old in &self.receipts[..self.receipt_count] {
            if old.account == p.account
                && old.root == category
                && old.nonce == p.nonce
                && (root || old.session == p.session)
            {
                return Err(if old.request != id {
                    Refused::NonceConflict
                } else {
                    Refused::Retry
                });
            }
        }
        if !root && !self.sessions[session.unwrap()].active {
            return Err(Refused::RevokedSession);
        }
        if root {
            let c = self.roots[p.account as usize];
            if c.exhausted {
                return Err(Refused::CorruptState);
            }
            if p.nonce < c.next {
                return Err(Refused::AlreadyExecuted);
            }
            if p.nonce > c.next {
                return Err(Refused::NonceGap);
            }
            // The R commitment: `paired != committed` is MALFORMED, after the
            // ring and the nonce rules. Unknown pairing (no evidence yet)
            // takes the request's own form.
            let committed = p.r_commit.is_some();
            if !backup && self.paired[p.account as usize].is_some_and(|x| x != committed) {
                return Err(Refused::Malformed);
            }
        } else {
            match self.sessions[session.unwrap()].nonce.state(p.nonce) {
                NonceState::Used => return Err(Refused::AlreadyExecuted),
                NonceState::Dead => return Err(Refused::NonceExpired),
                NonceState::Free => {}
            }
        }
        // A grant of a deprecated session scheme is SCHEME_REFUSED (auth.cuh apply_with).
        if granted {
            let grant_scheme = if p.kind == GRANT_KEYED && p.body[0] == SCHEME_FALCON {
                SCHEME_FALCON
            } else {
                SCHEME_ED25519
            };
            if self.scheme_deprecated(grant_scheme) {
                return Err(Refused::SchemeRefused);
            }
        }
        // A keyed grant's scheme and Falcon key parts (no position on refusal).
        let falcon_entry = if p.kind == GRANT_KEYED {
            self.keyed_grant(&p)?
        } else {
            None
        };
        // (Ed25519 point validity of a granted key: not checked here.)
        let change_entry = if p.kind == ROOT_CHANGE {
            if self.scheme_deprecated(SCHEME_FALCON)
                && !p.body[32..32 + SLH_KEY_BYTES].iter().any(|&x| x != 0)
            {
                return Err(Refused::SchemeRefused);
            }
            Some(self.root_change_parts(&p)?)
        } else {
            None
        };
        let mut slot = Some(self.sessions.len());
        if granted && self.sessions.len() == self.session_slots {
            slot = None;
            for (i, s) in self.sessions.iter().enumerate() {
                if !s.active
                    && slot.is_none_or(|j: usize| s.granted_at < self.sessions[j].granted_at)
                {
                    slot = Some(i);
                }
            }
        }
        if self.market.executed == u64::MAX {
            return Err(Refused::PositionExhausted);
        }
        // A paired root's request (every rule above passed) opens its backup
        // context instead of applying; it applies at its last piece.
        if root && !backup && p.r_commit.is_some() {
            return self.backup_open(p, id);
        }
        let mut control = CONTROL_OK;
        let mut outcome = None;
        let mut worm_event = None;
        if let Some(tx) = p.trade {
            outcome = Some(self.market.apply(&tx));
        } else if p.kind == WORM_REGISTER || p.kind == WORM_CONTROL {
            // Every v2 rule before the first change (refused: no position, the
            // nonce unused); applied: the effects, then the position.
            // Applied: control 0, the code in the row's summary (its leaf's `rested`).
            let w = self.worm.as_deref_mut().ok_or(Refused::Malformed)?;
            let code = w.signed(&mut self.market, p.account, p.kind, &p.body)?;
            worm_event = Some(Box::new(worm::WormEvent {
                code,
                ..Default::default()
            }));
            self.market.executed += 1;
        } else {
            self.market.executed += 1;
            // As the device (auth.cuh apply_with, 6 December): a keyed grant
            // with a control result (GRANT_BEFORE_REVOKE, NO_FREE_SLOT)
            // installs nothing and leaves its Falcon key's pending entry in
            // place; only an installed session consumes it.
            if granted && p.nonce < self.roots[p.account as usize].revoked {
                control = GRANT_BEFORE_REVOKE;
            } else if granted && slot.is_none() {
                control = NO_FREE_SLOT;
            } else if granted {
                let (scheme, key) = if p.kind == GRANT {
                    (SCHEME_ED25519, &p.body[..32])
                } else {
                    (p.body[0], &p.body[32..64])
                };
                let added = Session {
                    account: p.account,
                    active: true,
                    id: p.nonce,
                    granted_at: self.market.executed,
                    scheme,
                    key: key.try_into().unwrap(),
                    nonce: Window::default(),
                };
                let i = slot.unwrap();
                if i == self.sessions.len() {
                    self.sessions.push(added);
                } else {
                    self.sessions[i] = added;
                }
                if let Some(entry) = falcon_entry {
                    self.pending.remove(&entry);
                }
            } else if let Some(entry) = change_entry {
                // The account's root is the new pair from here: every session
                // of the account revoked (dead for good), the revocation
                // watermark set, the parts consumed. Root nonces continue.
                for s in self.sessions.iter_mut().filter(|s| s.account == p.account) {
                    s.active = false;
                }
                self.roots[p.account as usize].revoked = p.nonce + 1;
                self.pending.remove(&entry);
            } else {
                match session {
                    Some(i) => self.sessions[i].active = false,
                    None => control = SESSION_NOT_FOUND,
                }
                self.roots[p.account as usize].revoked = p.nonce + 1;
            }
        }
        if root {
            let c = &mut self.roots[p.account as usize];
            if c.next == u64::MAX {
                c.exhausted = true;
            } else {
                c.next += 1;
            }
            // What this applied root request shows of the account's pairing:
            // a ROOT_CHANGE names its new half; otherwise a backup context's
            // request is a paired root's, any other (no R commitment: those
            // opened a context above) a Falcon-only root's.
            self.paired[p.account as usize] = Some(if p.kind == ROOT_CHANGE {
                p.body[32..32 + SLH_KEY_BYTES].iter().any(|&x| x != 0)
            } else {
                backup
            });
        } else if let Some(i) = session {
            self.sessions[i].nonce.use_(p.nonce);
        }
        let position = self.market.executed;
        let session_id = if root { 0 } else { p.session };
        let receipt_cat = if backup { RECEIPT_BACKUP } else { category };
        self.keep_receipt(position, p.account, receipt_cat, session_id, p.nonce, id);
        if backup {
            if let Some(done) = self.backup_find(p.account) {
                self.backup.remove(&done);
            }
        }
        Ok(Applied {
            position,
            parsed: p,
            control,
            outcome,
            request: id,
            worm: worm_event,
        })
    }
}

/// Build a request as `auth::begin`/`finish` do (tests and fixtures).
#[allow(clippy::too_many_arguments)]
pub fn request(
    genesis: &Id,
    kind: u32,
    market: u32,
    account: u32,
    nonce: u64,
    session: u64,
    body: &[u8],
    signature_len: usize,
) -> Vec<u8> {
    let mut b = vec![0u8; HEADER_BYTES];
    b[..32].copy_from_slice(&domain("amoeba/tensor/auth/v1"));
    b[32..64].copy_from_slice(genesis);
    b[64..68].copy_from_slice(&kind.to_le_bytes());
    b[68..72].copy_from_slice(&market.to_le_bytes());
    b[72..76].copy_from_slice(&account.to_le_bytes());
    b[80..88].copy_from_slice(&nonce.to_le_bytes());
    b[88..96].copy_from_slice(&session.to_le_bytes());
    b[96..100].copy_from_slice(&(body.len() as u32).to_le_bytes());
    b.extend_from_slice(body);
    b.extend_from_slice(&(signature_len as u16).to_le_bytes());
    b.extend(std::iter::repeat_n(0xAB, signature_len));
    b
}

/// A trade request's 64-byte body (`trade_bytes`).
pub fn trade_body(t: &Tx) -> Vec<u8> {
    let mut o = vec![t.version, t.op, t.side, t.flags];
    for w in [t.market, t.account, t.price, t.qty, t.pad] {
        o.extend_from_slice(&w.to_le_bytes());
    }
    for w in [
        t.nonce,
        t.target,
        t.reserved[0],
        t.reserved[1],
        t.reserved[2],
    ] {
        o.extend_from_slice(&w.to_le_bytes());
    }
    o
}

/// sha256 of a 897-byte Falcon public key: what a keyed grant and its KEY
/// parts name.
pub fn falcon_key_hash(key: &[u8]) -> [u8; 32] {
    assert_eq!(key.len(), FALCON_KEY_BYTES);
    Sha256::digest(key).into()
}

/// A KEY part's 481-byte body: sha256(key) || part `index`'s 449 key bytes
/// (part 0: bytes 0..448; part 1: bytes 449..896 and one zero byte). Sent
/// with `request(.., KEY, .., account, index, 0, &body, 0)`.
pub fn key_body(key: &[u8], index: u64) -> Vec<u8> {
    assert!(index <= 1);
    let mut o = falcon_key_hash(key).to_vec();
    let from = index as usize * KEY_PART_BYTES;
    o.extend_from_slice(&key[from..(from + KEY_PART_BYTES).min(FALCON_KEY_BYTES)]);
    o.resize(KEY_BODY_BYTES, 0);
    o
}

/// A `GRANT_KEYED` body: the scheme, 31 zero bytes, then the Ed25519 key or
/// sha256 of the Falcon key.
pub fn keyed_grant_body(scheme: u8, key: &[u8; 32]) -> Vec<u8> {
    let mut o = vec![0u8; 64];
    o[0] = scheme;
    o[32..].copy_from_slice(key);
    o
}

/// Put the commitment to `r` (the backup signature's first 16 bytes) into a
/// root request's header words, as a paired root's request carries it. The
/// words are signed bytes: done before the request's signature (and id).
pub fn commit_r(request: &mut [u8], r: &[u8]) {
    let c = r_commitment_of(r);
    request[76..80].copy_from_slice(&c[..4]);
    request[100..104].copy_from_slice(&c[4..]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::market::{ASK, BID, OP_LIMIT};
    const G: Id = [3; 32];

    fn grant(account: u32, nonce: u64) -> Vec<u8> {
        request(
            &G,
            GRANT,
            1,
            account,
            nonce,
            nonce,
            &[account as u8 + 1; 32],
            700,
        )
    }
    fn revoke(account: u32, nonce: u64, session: u64) -> Vec<u8> {
        request(&G, REVOKE, 1, account, nonce, session, &[], 700)
    }
    fn trade(account: u32, session: u64, nonce: u64, side: u8, price: u32) -> Vec<u8> {
        let t = Tx {
            op: OP_LIMIT,
            side,
            market: 1,
            account,
            price,
            qty: 1,
            nonce,
            ..Default::default()
        };
        request(&G, TRADE, 1, account, nonce, session, &trade_body(&t), 64)
    }

    #[test]
    fn grants_sessions_and_nonces() {
        let mut s = State::new(G, 1);
        assert_eq!(
            s.apply(&trade(0, 0, 1, ASK, 10)).unwrap_err(),
            Refused::UnknownSession
        );
        assert_eq!(s.apply(&grant(0, 1)).unwrap_err(), Refused::NonceGap); // roots start at 0
        let a = s.apply(&grant(0, 0)).unwrap();
        assert_eq!((a.position, a.control), (1, CONTROL_OK));
        assert_eq!(s.apply(&grant(0, 0)).unwrap_err(), Refused::Retry);
        let other = request(&G, GRANT, 1, 0, 0, 0, &[9; 32], 700);
        assert_eq!(s.apply(&other).unwrap_err(), Refused::NonceConflict);
        s.apply(&grant(1, 0)).unwrap();
        // session id = the grant's root nonce (0); trades take positions 3, 4
        let t = s.apply(&trade(0, 0, 5, ASK, 10)).unwrap();
        assert_eq!(t.position, 3);
        let t = s.apply(&trade(1, 0, 1, BID, 10)).unwrap();
        assert_eq!(t.outcome.unwrap().filled, 1);
        // a session nonce is used once; one below the window is dead
        assert_eq!(
            s.apply(&trade(0, 0, 5, ASK, 10)).unwrap_err(),
            Refused::Retry
        );
        s.apply(&trade(0, 0, 100, ASK, 11)).unwrap();
        assert_eq!(
            s.apply(&trade(0, 0, 6, ASK, 11)).unwrap_err(),
            Refused::NonceExpired
        );
        // inside the window, unused: fine
        s.apply(&trade(0, 0, 99, ASK, 11)).unwrap();
        // revoke: the session is dead
        let r = s.apply(&revoke(0, 1, 0)).unwrap();
        assert_eq!(r.control, CONTROL_OK);
        assert_eq!(
            s.apply(&trade(0, 0, 101, ASK, 11)).unwrap_err(),
            Refused::RevokedSession
        );
        let r = s.apply(&revoke(0, 2, 77)).unwrap();
        assert_eq!(r.control, SESSION_NOT_FOUND);
        assert_eq!(s.market.executed, 8);
    }

    #[test]
    fn no_free_slot_takes_a_position() {
        let mut s = State::new(G, 1);
        for n in 0..8 {
            s.apply(&grant(0, n)).unwrap();
        }
        let a = s.apply(&grant(0, 8)).unwrap();
        assert_eq!((a.control, a.position), (NO_FREE_SLOT, 9));
        // revoke session 3, then a grant takes its slot
        s.apply(&revoke(0, 9, 3)).unwrap();
        let a = s.apply(&grant(0, 10)).unwrap();
        assert_eq!(a.control, CONTROL_OK);
        assert!(s.sessions.iter().any(|x| x.id == 10 && x.active));
        assert!(!s.sessions.iter().any(|x| x.id == 3));
    }

    #[test]
    fn format_refusals() {
        let mut s = State::new(G, 1);
        // The reserved words (an R commitment) on a kind that takes none.
        // (A GRANT may carry one since the paired roots: paired_roots tests.)
        let mut bad = trade(0, 0, 1, ASK, 10);
        bad[76] = 1;
        assert_eq!(s.apply(&bad).unwrap_err(), Refused::Malformed);
        let wrong = request(&[4; 32], GRANT, 1, 0, 0, 0, &[1; 32], 700);
        assert_eq!(s.apply(&wrong).unwrap_err(), Refused::WrongGenesis);
        assert_eq!(
            s.apply(&request(&G, GRANT, 2, 0, 0, 0, &[1; 32], 700))
                .unwrap_err(),
            Refused::WrongMarket
        );
        assert_eq!(
            s.apply(&request(&G, GRANT, 1, 2, 0, 0, &[1; 32], 700))
                .unwrap_err(),
            Refused::UnknownAccount
        );
        assert_eq!(s.market.executed, 0);
    }

    // Falcon session keys (tensor/release/docs/keys-and-identity.md §4.3).

    fn junk_falcon_key(seed: u8) -> Vec<u8> {
        (0..FALCON_KEY_BYTES)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }
    fn falcon_key(seed: u8) -> Vec<u8> {
        falcon_root_key(u32::from(seed))
    }
    fn key_part(account: u32, key: &[u8], index: u64) -> Vec<u8> {
        request(&G, KEY, 1, account, index, 0, &key_body(key, index), 0)
    }
    fn keyed(account: u32, nonce: u64, scheme: u8, key: &[u8; 32]) -> Vec<u8> {
        let body = keyed_grant_body(scheme, key);
        request(&G, GRANT_KEYED, 1, account, nonce, nonce, &body, 700)
    }
    /// A trade with a `signature_len`-byte signature whose byte 1 is `byte1`
    /// (`request` fills signatures with 0xAB).
    fn signed_trade(
        account: u32,
        session: u64,
        nonce: u64,
        signature_len: usize,
        byte1: u8,
    ) -> Vec<u8> {
        let t = Tx {
            op: OP_LIMIT,
            side: ASK,
            market: 1,
            account,
            price: 10,
            qty: 1,
            nonce,
            ..Default::default()
        };
        let mut b = request(
            &G,
            TRADE,
            1,
            account,
            nonce,
            session,
            &trade_body(&t),
            signature_len,
        );
        if signature_len >= 2 {
            b[HEADER_BYTES + 64 + 2 + 1] = byte1;
        }
        b
    }
    /// A state with a Falcon session (id 0) for account 0, at position 3.
    fn falcon_session(key: &[u8]) -> State {
        let mut s = State::new(G, 1);
        s.apply(&key_part(0, key, 0)).unwrap();
        s.apply(&key_part(0, key, 1)).unwrap();
        s.apply(&keyed(0, 0, SCHEME_FALCON, &falcon_key_hash(key)))
            .unwrap();
        s
    }

    #[test]
    fn falcon_session_admitted_after_its_key_parts() {
        let mut s = State::new(G, 1);
        let key = falcon_key(5);
        let h = falcon_key_hash(&key);
        // KEY parts are unsigned, take positions and leave control OK.
        let a = s.apply(&key_part(0, &key, 0)).unwrap();
        assert_eq!((a.position, a.control, a.parsed.kind), (1, CONTROL_OK, KEY));
        assert!(a.outcome.is_none());
        let a = s.apply(&key_part(0, &key, 1)).unwrap();
        assert_eq!(a.position, 2);
        let entry = s.pending_entry(0, &h).unwrap();
        assert!(s.pending[&entry].complete());
        assert_eq!(s.pending[&entry].at, 1);
        // The grant installs a Falcon session keyed by the hash and consumes the entry.
        let g = s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap();
        assert_eq!((g.position, g.control), (3, CONTROL_OK));
        let session = s
            .sessions
            .iter()
            .find(|x| x.account == 0 && x.id == 0)
            .unwrap();
        assert_eq!(
            (session.scheme, session.key, session.active),
            (SCHEME_FALCON, h, true)
        );
        assert!(s.pending.is_empty());
        // A det512-sized signature (byte 1 zero) trades.
        let t = s.apply(&signed_trade(0, 0, 1, 666, 0)).unwrap();
        assert_eq!(t.position, 4);
        assert!(t.outcome.is_some());
        // The keyed grant used root nonce 0: the next root request is nonce 1.
        assert_eq!(s.apply(&grant(0, 2)).unwrap_err(), Refused::NonceGap);
        assert_eq!(s.apply(&grant(0, 1)).unwrap().position, 5);
    }

    #[test]
    fn keyed_grant_needs_both_parts_of_its_hash() {
        let mut s = State::new(G, 1);
        let key = falcon_key(9);
        let h = falcon_key_hash(&key);
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap_err(),
            Refused::KeyIncomplete
        );
        assert_eq!(s.market.executed, 0);
        s.apply(&key_part(0, &key, 0)).unwrap();
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap_err(),
            Refused::KeyIncomplete
        );
        s.apply(&key_part(0, &key, 1)).unwrap();
        // A grant naming another hash has no parts.
        let wrong = falcon_key_hash(&falcon_key(10));
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &wrong)).unwrap_err(),
            Refused::KeyIncomplete
        );
        // Parts sent for account 0 do not serve account 1.
        assert_eq!(
            s.apply(&keyed(1, 0, SCHEME_FALCON, &h)).unwrap_err(),
            Refused::KeyIncomplete
        );
        assert_eq!(s.market.executed, 2);
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap().position,
            3
        );
    }

    #[test]
    fn a_part_that_does_not_join_drops_the_entry() {
        let mut s = State::new(G, 1);
        let key = falcon_key(1);
        let h = falcon_key_hash(&key);
        s.apply(&key_part(0, &key, 0)).unwrap();
        // Part 1 of another key under this key's hash: both take positions,
        // then the joined bytes miss the hash and the entry is dropped.
        let mut junk = key_body(&falcon_key(2), 1);
        junk[..32].copy_from_slice(&h);
        let a = s.apply(&request(&G, KEY, 1, 0, 1, 0, &junk, 0)).unwrap();
        assert_eq!(a.position, 2);
        assert!(s.pending_entry(0, &h).is_none());
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap_err(),
            Refused::KeyIncomplete
        );
        // Sent again, the right parts join.
        s.apply(&key_part(0, &key, 0)).unwrap();
        s.apply(&key_part(0, &key, 1)).unwrap();
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap().position,
            5
        );
    }

    #[test]
    fn key_and_keyed_grant_formats() {
        let mut s = State::new(G, 1);
        let key = falcon_key(3);
        // Part 1's last body byte is the zero pad.
        let mut part1 = key_body(&key, 1);
        assert_eq!(part1[KEY_BODY_BYTES - 1], 0);
        part1[KEY_BODY_BYTES - 1] = 1;
        assert_eq!(
            s.apply(&request(&G, KEY, 1, 0, 1, 0, &part1, 0))
                .unwrap_err(),
            Refused::Malformed
        );
        // (Part 0 has no pad: its last byte is a key byte.)
        let mut part0 = key_body(&key, 0);
        part0[KEY_BODY_BYTES - 1] = 1;
        assert!(parse(&request(&G, KEY, 1, 0, 0, 0, &part0, 0)).is_some());
        // KEY: unsigned, session 0, part index 0 or 1.
        let body = key_body(&key, 0);
        for bad in [
            request(&G, KEY, 1, 0, 0, 0, &body, 2),
            request(&G, KEY, 1, 0, 0, 1, &body, 0),
            request(&G, KEY, 1, 0, 2, 0, &body, 0),
            request(&G, KEY, 1, 0, 0, 0, &body[..480], 0),
        ] {
            assert_eq!(s.apply(&bad).unwrap_err(), Refused::Malformed);
        }
        // GRANT_KEYED: bytes 1..31 zero, session = nonce, a root signature.
        let h = falcon_key_hash(&key);
        let mut body = keyed_grant_body(SCHEME_FALCON, &h);
        body[5] = 1;
        assert_eq!(
            s.apply(&request(&G, GRANT_KEYED, 1, 0, 0, 0, &body, 700))
                .unwrap_err(),
            Refused::Malformed
        );
        let body = keyed_grant_body(SCHEME_FALCON, &h);
        assert_eq!(
            s.apply(&request(&G, GRANT_KEYED, 1, 0, 0, 1, &body, 700))
                .unwrap_err(),
            Refused::Malformed
        );
        assert_eq!(
            s.apply(&request(&G, GRANT_KEYED, 1, 0, 0, 0, &body[..32], 700))
                .unwrap_err(),
            Refused::Malformed
        );
        // OPEN (kind 10) stays unread.
        assert_eq!(
            s.apply(&request(&G, 10, 1, 0, 0, 0, &h, 700)).unwrap_err(),
            Refused::Malformed
        );
        // A trade's signature: at most 713 bytes, at least 2.
        for len in [0, 1, MAX_SIGNATURE + 1] {
            assert_eq!(
                s.apply(&signed_trade(0, 0, 1, len, 0)).unwrap_err(),
                Refused::Malformed
            );
        }
        assert_eq!(s.market.executed, 0);
    }

    #[test]
    fn unaccepted_schemes_are_refused() {
        let mut s = State::new(G, 1);
        for scheme in [0x00, 0x03, 0x04, 0xFF] {
            assert_eq!(
                s.apply(&keyed(0, 0, scheme, &[7; 32])).unwrap_err(),
                Refused::SchemeRefused
            );
        }
        // No position, no root nonce used.
        assert_eq!(s.market.executed, 0);
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_ED25519, &[7; 32]))
                .unwrap()
                .position,
            1
        );
    }

    #[test]
    fn ed25519_keyed_grant_needs_no_parts() {
        let mut s = State::new(G, 1);
        let g = s.apply(&keyed(0, 0, SCHEME_ED25519, &[7; 32])).unwrap();
        assert_eq!((g.position, g.control), (1, CONTROL_OK));
        let session = &s.sessions[0];
        assert_eq!((session.scheme, session.key), (SCHEME_ED25519, [7; 32]));
        assert_eq!(
            s.apply(&signed_trade(0, 0, 1, 64, 0xAB)).unwrap().position,
            2
        );
        // Any other length is a bad signature, checked before the receipt
        // ring (so before Retry or NonceConflict).
        for (nonce, len) in [(2, 700), (2, 63), (1, 65), (1, 666)] {
            assert_eq!(
                s.apply(&signed_trade(0, 0, nonce, len, 0)).unwrap_err(),
                Refused::BadSignature
            );
        }
        // A GRANT (kind 1) session is Ed25519 too.
        s.apply(&grant(1, 0)).unwrap();
        assert_eq!(s.sessions[1].scheme, SCHEME_ED25519);
        assert_eq!(
            s.apply(&signed_trade(1, 0, 1, 700, 0)).unwrap_err(),
            Refused::BadSignature
        );
        assert_eq!(s.market.executed, 3);
    }

    #[test]
    fn falcon_session_signature_form() {
        let key = falcon_key(4);
        let mut s = falcon_session(&key);
        // det512's header byte (byte 1) must be zero.
        assert_eq!(
            s.apply(&signed_trade(0, 0, 1, 666, 0xAB)).unwrap_err(),
            Refused::BadSignature
        );
        // Longest det512 signature.
        assert_eq!(
            s.apply(&signed_trade(0, 0, 1, MAX_SIGNATURE, 0))
                .unwrap()
                .position,
            4
        );
        // A signature-free reader checks form only: 64 bytes with byte 1
        // zero fits a Falcon session here (the GPU's verification refuses it).
        assert_eq!(s.apply(&signed_trade(0, 0, 2, 64, 0)).unwrap().position, 5);
        // Past 713 bytes: no request at all.
        assert_eq!(
            s.apply(&signed_trade(0, 0, 3, MAX_SIGNATURE + 1, 0))
                .unwrap_err(),
            Refused::Malformed
        );
        // Revoked: the signature form is still checked first.
        s.apply(&revoke(0, 1, 0)).unwrap();
        assert_eq!(
            s.apply(&signed_trade(0, 0, 3, 666, 0xAB)).unwrap_err(),
            Refused::BadSignature
        );
        assert_eq!(
            s.apply(&signed_trade(0, 0, 3, 666, 0)).unwrap_err(),
            Refused::RevokedSession
        );
        assert_eq!(s.market.executed, 6);
    }

    #[test]
    fn a_resent_key_part_takes_a_position_and_changes_nothing() {
        let mut s = State::new(G, 1);
        let key = falcon_key(6);
        let h = falcon_key_hash(&key);
        assert_eq!(s.apply(&key_part(0, &key, 0)).unwrap().position, 1);
        // Not a Retry: a KEY's receipt matches no lookup.
        assert_eq!(s.apply(&key_part(0, &key, 0)).unwrap().position, 2);
        // A different part 0 under the same hash replaces nothing either.
        let mut other = key_body(&key, 0);
        other[40] ^= 0xFF;
        assert_eq!(
            s.apply(&request(&G, KEY, 1, 0, 0, 0, &other, 0))
                .unwrap()
                .position,
            3
        );
        let entry = s.pending_entry(0, &h).unwrap();
        assert_eq!(s.pending.len(), 1);
        assert_eq!(s.pending[&entry].at, 1);
        assert_eq!(
            s.pending[&entry].part[0].as_deref().unwrap()[..],
            key[..KEY_PART_BYTES]
        );
        assert!(s.pending[&entry].part[1].is_none());
        assert_eq!(s.apply(&key_part(0, &key, 1)).unwrap().position, 4);
        assert_eq!(s.apply(&key_part(0, &key, 1)).unwrap().position, 5);
        assert!(s.pending[&entry].complete());
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap().position,
            6
        );
        // KEY parts use no root nonce.
        assert_eq!(s.roots[0].next, 1);
    }

    #[test]
    fn a_retry_of_an_applied_keyed_grant_is_answered() {
        let key = falcon_key(8);
        let h = falcon_key_hash(&key);
        let mut s = falcon_session(&key);
        // The entry is gone, but the ring answers first.
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap_err(),
            Refused::Retry
        );
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_ED25519, &[1; 32])).unwrap_err(),
            Refused::NonceConflict
        );
        s.apply(&keyed(1, 0, SCHEME_ED25519, &[2; 32])).unwrap();
        assert_eq!(
            s.apply(&keyed(1, 0, SCHEME_ED25519, &[2; 32])).unwrap_err(),
            Refused::Retry
        );
        assert_eq!(s.market.executed, 4);
    }

    #[test]
    fn a_keyed_grant_without_a_free_slot_keeps_its_parts() {
        let mut s = State::new(G, 1);
        for n in 0..8 {
            s.apply(&grant(0, n)).unwrap();
        }
        let key = falcon_key(11);
        let h = falcon_key_hash(&key);
        s.apply(&key_part(0, &key, 0)).unwrap();
        s.apply(&key_part(0, &key, 1)).unwrap();
        let a = s.apply(&keyed(0, 8, SCHEME_FALCON, &h)).unwrap();
        assert_eq!((a.control, a.position), (NO_FREE_SLOT, 11));
        // (Assumed: a control result does not consume the parts.)
        assert!(s.pending_entry(0, &h).is_some());
        s.apply(&revoke(0, 9, 3)).unwrap();
        let a = s.apply(&keyed(0, 10, SCHEME_FALCON, &h)).unwrap();
        assert_eq!(a.control, CONTROL_OK);
        assert!(s.pending.is_empty());
        assert!(s
            .sessions
            .iter()
            .any(|x| x.id == 10 && x.active && x.scheme == SCHEME_FALCON));
    }

    #[test]
    fn the_pending_bucket_drops_the_oldest_first_part() {
        let mut s = State::new(G, 1);
        let keys: Vec<Vec<u8>> = (20..25).map(falcon_key).collect();
        let hashes: Vec<[u8; 32]> = keys.iter().map(|k| falcon_key_hash(k)).collect();
        // Slot 0's bucket holds four ways (entries 0..3); slot 1's is 4..7.
        for k in &keys[..4] {
            s.apply(&key_part(0, k, 0)).unwrap();
        }
        assert_eq!(s.pending.keys().copied().collect::<Vec<_>>(), [0, 1, 2, 3]);
        // A fifth hash takes the way whose first part came longest ago.
        s.apply(&key_part(0, &keys[4], 0)).unwrap();
        assert!(s.pending_entry(0, &hashes[0]).is_none());
        assert_eq!(s.pending_entry(0, &hashes[4]), Some(0));
        // Another slot's parts go to its own bucket.
        s.apply(&key_part(1, &keys[1], 0)).unwrap();
        assert_eq!(s.pending_entry(1, &hashes[1]), Some(4));
        assert_eq!(s.pending_entry(0, &hashes[1]), Some(1));
        // The dropped key's part 1 now starts over (and pushes out the next oldest).
        s.apply(&key_part(0, &keys[0], 1)).unwrap();
        assert_eq!(s.pending_entry(0, &hashes[0]), Some(1));
        assert!(s.pending_entry(0, &hashes[1]).is_none());
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &hashes[0]))
                .unwrap_err(),
            Refused::KeyIncomplete
        );
        s.apply(&key_part(0, &keys[2], 1)).unwrap();
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &hashes[2]))
                .unwrap()
                .position,
            9
        );
        assert_eq!(s.pending_entry(0, &hashes[2]), None);
    }

    // Paired roots and root change (tensor/release/docs/keys-and-identity.md
    // §4.4, §4.5).

    fn id_of(b: &[u8]) -> Id {
        request_id(b, &parse(b).unwrap())
    }
    /// A root request carrying the commitment to R = [r; 16].
    fn paired(mut b: Vec<u8>, r: u8) -> Vec<u8> {
        commit_r(&mut b, &[r; SLH_R_BYTES]);
        b
    }
    /// Piece `index` of `root`'s backup signature (piece 0's R = [r; 16]).
    fn piece(root: &[u8], index: u64, r: u8) -> Vec<u8> {
        let p = parse(root).unwrap();
        let mut bytes = vec![0x5A ^ index as u8; slh_piece_bytes(index)];
        if index == 0 {
            bytes[..SLH_R_BYTES].fill(r);
        }
        let mut body = id_of(root).to_vec();
        body.extend(bytes);
        request(&G, SLH_PART, 1, p.account, p.nonce, index, &body, 0)
    }
    /// A Falcon-512 public key's encoding: header byte 9, then 512
    /// coefficients below q in 14 bits each, most significant bit first.
    fn falcon_root_key(seed: u32) -> Vec<u8> {
        let mut key = vec![9u8];
        let (mut acc, mut bits) = (0u32, 0u32);
        for i in 0..512u32 {
            acc = (acc << 14) | ((i * 7919 + seed * 31) % 12289);
            bits += 14;
            while bits >= 8 {
                bits -= 8;
                key.push((acc >> bits) as u8);
            }
        }
        key
    }
    fn change(account: u32, nonce: u64, key: &[u8], slh: u8) -> Vec<u8> {
        let mut body = falcon_key_hash(key).to_vec();
        body.extend([slh; SLH_KEY_BYTES]);
        request(&G, ROOT_CHANGE, 1, account, nonce, 0, &body, 700)
    }

    #[test]
    fn r_commitment_known_answers() {
        // The host known answers of the build record ("R commitment").
        let seq: Vec<u8> = (0..16).collect();
        for (r, want) in [
            (vec![0u8; 16], "4386e5133c5f7677"),
            (seq, "f84688c75357e8af"),
            (vec![0xFF; 16], "6810f60c70300981"),
        ] {
            assert_eq!(crate::journal::hex(&r_commitment_of(&r)), want);
        }
        // In the header: bytes 76..79, then 100..103.
        let g = paired(grant(0, 0), 0);
        assert_eq!(g[76..80], [0x43, 0x86, 0xe5, 0x13]);
        assert_eq!(g[100..104], [0x3c, 0x5f, 0x76, 0x77]);
        assert_eq!(parse(&g).unwrap().r_commit, Some(r_commitment_of(&[0; 16])));
        assert_eq!(parse(&grant(0, 0)).unwrap().r_commit, None);
    }

    #[test]
    fn a_paired_grant_applies_at_its_last_piece() {
        let mut s = State::new(G, 1);
        let g = paired(grant(0, 0), 7);
        // The root request opens the context: a position, no root nonce.
        let a = s.apply(&g).unwrap();
        assert_eq!(
            (a.position, a.control, a.parsed.kind),
            (1, AWAITING_BACKUP, GRANT)
        );
        assert_eq!(s.paired[0], Some(true));
        assert_eq!(s.roots[0].next, 0);
        // Pieces 0..10 take a position each and change nothing else.
        for i in 0..11 {
            let a = s.apply(&piece(&g, i, 7)).unwrap();
            assert_eq!(
                (a.position, a.control, a.parsed.kind, a.parsed.session),
                (i + 2, AWAITING_BACKUP, SLH_PART, i)
            );
            assert_eq!(s.roots[0].next, 0);
            assert!(s.sessions.is_empty());
        }
        // Piece 11 applies the grant at its own position, with the grant's
        // result, and uses the root nonce; the context is freed.
        let a = s.apply(&piece(&g, 11, 7)).unwrap();
        assert_eq!(
            (a.position, a.control, a.parsed.kind, a.parsed.nonce),
            (13, CONTROL_OK, GRANT, 0)
        );
        assert_eq!(s.roots[0].next, 1);
        assert!(s.backup.is_empty());
        let session = &s.sessions[0];
        assert_eq!(
            (
                session.account,
                session.id,
                session.granted_at,
                session.active
            ),
            (0, 0, 13, true)
        );
        // The last piece's exact retry is answered from the ring (RECEIPT_BACKUP,
        // piece_id); the original root request's nonce is now used (ALREADY_EXECUTED).
        assert_eq!(s.apply(&g).unwrap_err(), Refused::AlreadyExecuted);
        assert_eq!(s.apply(&piece(&g, 11, 7)).unwrap_err(), Refused::Retry);
        assert_eq!(s.apply(&trade(0, 0, 1, ASK, 10)).unwrap().position, 14);
        // The paired account's next root request goes through a context too.
        let r = s.apply(&paired(revoke(0, 1, 0), 8)).unwrap();
        assert_eq!((r.position, r.control), (15, AWAITING_BACKUP));
        assert!(s.sessions[0].active);
        assert_eq!(s.market.executed, 15);
    }

    #[test]
    fn a_retry_while_open_is_answered_and_another_request_replaces_it() {
        let mut s = State::new(G, 1);
        let g = paired(grant(0, 0), 1);
        assert_eq!(s.apply(&g).unwrap().position, 1);
        assert_eq!(s.apply(&g).unwrap_err(), Refused::Retry);
        s.apply(&piece(&g, 0, 1)).unwrap();
        s.apply(&piece(&g, 1, 1)).unwrap();
        // Another request at the same nonce (another key, another R): a new
        // position, the context starts over.
        let other = paired(request(&G, GRANT, 1, 0, 0, 0, &[9; 32], 700), 2);
        let a = s.apply(&other).unwrap();
        assert_eq!((a.position, a.control), (4, AWAITING_BACKUP));
        assert_eq!(s.backup.len(), 1);
        assert_eq!(
            s.apply(&piece(&g, 2, 1)).unwrap_err(),
            Refused::BackupRefused
        );
        // Piece 0 must give the new request's R.
        assert_eq!(
            s.apply(&piece(&other, 0, 1)).unwrap_err(),
            Refused::BadSignature
        );
        assert_eq!(s.market.executed, 4);
        for i in 0..12 {
            assert_eq!(s.apply(&piece(&other, i, 2)).unwrap().position, 5 + i);
        }
        assert_eq!(s.sessions[0].key, [9; 32]);
        assert_eq!(s.roots[0].next, 1);
    }

    #[test]
    fn refused_pieces_take_no_position() {
        let mut s = State::new(G, 1);
        let g = paired(grant(0, 0), 3);
        // No context.
        assert_eq!(
            s.apply(&piece(&g, 0, 3)).unwrap_err(),
            Refused::BackupRefused
        );
        s.apply(&g).unwrap();
        // Out of order.
        assert_eq!(
            s.apply(&piece(&g, 1, 3)).unwrap_err(),
            Refused::BackupRefused
        );
        // Another request's id.
        let mut other = piece(&g, 0, 3);
        other[HEADER_BYTES] ^= 1;
        assert_eq!(s.apply(&other).unwrap_err(), Refused::BackupRefused);
        // Another nonce, another account.
        let first = piece(&g, 0, 3);
        let body = &first[HEADER_BYTES..HEADER_BYTES + 32 + 736];
        for (account, nonce) in [(0, 1), (1, 0)] {
            assert_eq!(
                s.apply(&request(&G, SLH_PART, 1, account, nonce, 0, body, 0))
                    .unwrap_err(),
                Refused::BackupRefused
            );
        }
        // Another R.
        assert_eq!(
            s.apply(&piece(&g, 0, 4)).unwrap_err(),
            Refused::BadSignature
        );
        assert_eq!(s.market.executed, 1);
        assert_eq!(s.apply(&piece(&g, 0, 3)).unwrap().position, 2);
        // Accepted once: sent again it is out of order.
        assert_eq!(
            s.apply(&piece(&g, 0, 3)).unwrap_err(),
            Refused::BackupRefused
        );
        assert_eq!(s.market.executed, 2);
    }

    #[test]
    fn the_r_commitment_must_match_the_root() {
        let mut s = State::new(G, 1);
        // Account 0 opened a context: paired. Without a commitment, a root
        // request is MALFORMED (after the nonce rules).
        s.apply(&paired(grant(0, 0), 4)).unwrap();
        assert_eq!(s.apply(&grant(0, 0)).unwrap_err(), Refused::Malformed);
        assert_eq!(s.apply(&grant(0, 1)).unwrap_err(), Refused::NonceGap);
        // Account 1 applied one without: Falcon-only, and one with a
        // commitment is MALFORMED.
        s.apply(&grant(1, 0)).unwrap();
        assert_eq!(s.paired[1], Some(false));
        assert_eq!(
            s.apply(&paired(grant(1, 1), 4)).unwrap_err(),
            Refused::Malformed
        );
        // The words on a TRADE, a KEY part or an SLH_PART: no request.
        let mut t = trade(1, 0, 1, ASK, 10);
        t[100] = 1;
        let mut k = key_part(1, &falcon_key(1), 0);
        commit_r(&mut k, &[1; SLH_R_BYTES]);
        let mut p = piece(&paired(grant(0, 0), 4), 0, 4);
        commit_r(&mut p, &[1; SLH_R_BYTES]);
        for bad in [t, k, p] {
            assert!(parse(&bad).is_none());
            assert_eq!(s.apply(&bad).unwrap_err(), Refused::Malformed);
        }
        // Every root-signed kind may carry them.
        let key = falcon_root_key(1);
        for b in [
            revoke(0, 0, 0),
            keyed(0, 0, SCHEME_ED25519, &[7; 32]),
            change(0, 0, &key, 1),
        ] {
            assert!(parse(&paired(b, 1)).is_some());
        }
        assert_eq!(s.market.executed, 2);
    }

    #[test]
    fn falcon_key_form_is_modq() {
        assert!(falcon_key_form(&falcon_root_key(1)));
        let mut key = falcon_root_key(1);
        key[0] = 10;
        assert!(!falcon_key_form(&key));
        // The first coefficient 0x3FFF, at or above q.
        let mut key = falcon_root_key(1);
        key[1] = 0xFF;
        key[2] = 0xFF;
        assert!(!falcon_key_form(&key));
        assert!(!falcon_key_form(&junk_falcon_key(9)));
    }

    #[test]
    fn root_change_needs_its_parts_and_revokes_every_session() {
        let mut s = State::new(G, 1);
        s.apply(&grant(0, 0)).unwrap();
        s.apply(&grant(0, 1)).unwrap();
        s.apply(&grant(1, 0)).unwrap();
        let key = falcon_root_key(1);
        assert_eq!(
            s.apply(&change(0, 2, &key, 6)).unwrap_err(),
            Refused::KeyIncomplete
        );
        s.apply(&key_part(0, &key, 0)).unwrap();
        assert_eq!(
            s.apply(&change(0, 2, &key, 6)).unwrap_err(),
            Refused::KeyIncomplete
        );
        s.apply(&key_part(0, &key, 1)).unwrap();
        // Parts sent for account 0 do not serve account 1.
        assert_eq!(
            s.apply(&change(1, 1, &key, 6)).unwrap_err(),
            Refused::KeyIncomplete
        );
        // Parts that join but are no Falcon-512 key: MALFORMED.
        let junk = junk_falcon_key(2);
        s.apply(&key_part(0, &junk, 0)).unwrap();
        s.apply(&key_part(0, &junk, 1)).unwrap();
        assert_eq!(
            s.apply(&change(0, 2, &junk, 6)).unwrap_err(),
            Refused::Malformed
        );
        assert_eq!(s.market.executed, 7);
        // Applied directly (a Falcon-only root): every session of account 0
        // revoked, the watermark set, the parts consumed, the nonce used.
        let a = s.apply(&change(0, 2, &key, 6)).unwrap();
        assert_eq!(
            (a.position, a.control, a.parsed.kind),
            (8, CONTROL_OK, ROOT_CHANGE)
        );
        assert!(s
            .sessions
            .iter()
            .filter(|x| x.account == 0)
            .all(|x| !x.active));
        assert!(s.sessions.iter().any(|x| x.account == 1 && x.active));
        assert_eq!((s.roots[0].next, s.roots[0].revoked), (3, 3));
        assert!(s.pending_entry(0, &falcon_key_hash(&key)).is_none());
        assert!(s.pending_entry(0, &falcon_key_hash(&junk)).is_some());
        assert_eq!(
            s.apply(&trade(0, 1, 1, ASK, 10)).unwrap_err(),
            Refused::RevokedSession
        );
        assert_eq!(s.apply(&change(0, 2, &key, 6)).unwrap_err(), Refused::Retry);
        // A non-zero SLH half: paired from here.
        assert_eq!(s.paired[0], Some(true));
        assert_eq!(s.apply(&grant(0, 3)).unwrap_err(), Refused::Malformed);
        let a = s.apply(&paired(grant(0, 3), 5)).unwrap();
        assert_eq!((a.position, a.control), (9, AWAITING_BACKUP));
    }

    #[test]
    fn a_paired_root_change_whose_last_piece_is_refused_keeps_its_context() {
        let mut s = State::new(G, 1);
        let g = paired(grant(0, 0), 1);
        s.apply(&g).unwrap();
        for i in 0..12 {
            s.apply(&piece(&g, i, 1)).unwrap();
        }
        let key = falcon_root_key(2);
        s.apply(&key_part(0, &key, 0)).unwrap();
        s.apply(&key_part(0, &key, 1)).unwrap();
        // Back to Falcon-only (a zero SLH half), through a context.
        let c = paired(change(0, 1, &key, 0), 9);
        assert_eq!(s.apply(&c).unwrap().position, 16);
        for i in 0..11 {
            s.apply(&piece(&c, i, 9)).unwrap();
        }
        // The parts pushed out of their bucket before the last piece: it is
        // refused (no position) and the context keeps its 11 pieces.
        for seed in 30..34 {
            s.apply(&key_part(0, &falcon_root_key(seed), 0)).unwrap();
        }
        assert!(s.pending_entry(0, &falcon_key_hash(&key)).is_none());
        assert_eq!(
            s.apply(&piece(&c, 11, 9)).unwrap_err(),
            Refused::KeyIncomplete
        );
        assert_eq!((s.market.executed, s.roots[0].next), (31, 1));
        assert_eq!(s.backup.values().next().unwrap().pieces, 11);
        // Sent again, the parts let the last piece apply the change.
        s.apply(&key_part(0, &key, 0)).unwrap();
        s.apply(&key_part(0, &key, 1)).unwrap();
        let a = s.apply(&piece(&c, 11, 9)).unwrap();
        assert_eq!(
            (a.position, a.control, a.parsed.kind),
            (34, CONTROL_OK, ROOT_CHANGE)
        );
        assert_eq!((s.roots[0].next, s.roots[0].revoked), (2, 2));
        assert!(!s.sessions[0].active);
        assert!(s.backup.is_empty());
        // Falcon-only from here: root requests apply directly.
        assert_eq!(s.paired[0], Some(false));
        assert_eq!(
            s.apply(&paired(grant(0, 2), 3)).unwrap_err(),
            Refused::Malformed
        );
        let a = s.apply(&grant(0, 2)).unwrap();
        assert_eq!((a.position, a.control), (35, CONTROL_OK));
    }

    #[test]
    fn open_pair_and_slh_part_formats() {
        let mut s = State::new(G, 1);
        let mut body = falcon_key_hash(&falcon_root_key(1)).to_vec();
        body.extend([7u8; SLH_KEY_BYTES]);
        // OPEN_PAIR: session 0, nonce 0, 64 bytes, signed. Both roots here
        // are genesis keys: ACCOUNT_TAKEN.
        let open = request(&G, OPEN_PAIR, 1, 0, 0, 0, &body, 700);
        assert_eq!(parse(&open).unwrap().kind, OPEN_PAIR);
        assert_eq!(s.apply(&open).unwrap_err(), Refused::AccountTaken);
        for bad in [
            request(&G, OPEN_PAIR, 1, 0, 1, 0, &body, 700),
            request(&G, OPEN_PAIR, 1, 0, 0, 1, &body, 700),
            request(&G, OPEN_PAIR, 1, 0, 0, 0, &body[..32], 700),
            request(&G, OPEN_PAIR, 1, 0, 0, 0, &body, 0),
        ] {
            assert_eq!(s.apply(&bad).unwrap_err(), Refused::Malformed);
        }
        // SLH_PART: its body follows its piece index; unsigned; index < 12.
        for (index, size) in [(0, 736), (1, 720), (6, 720), (7, 640), (8, 624), (11, 624)] {
            let mut body = vec![1u8; 32 + size];
            let b = request(&G, SLH_PART, 1, 0, 0, index, &body, 0);
            assert!(parse(&b).is_some());
            assert!(parse(&request(&G, SLH_PART, 1, 0, 0, index, &body, 2)).is_none());
            body.push(0);
            assert!(parse(&request(&G, SLH_PART, 1, 0, 0, index, &body, 0)).is_none());
        }
        let largest = request(&G, SLH_PART, 1, 0, 0, 0, &[1; 32 + 736], 0);
        assert!(largest.len() == 874 && largest.len() <= MAX_REQUEST_BYTES);
        assert_eq!(
            s.apply(&request(&G, SLH_PART, 1, 0, 0, 12, &[1; 32 + 624], 0))
                .unwrap_err(),
            Refused::Malformed
        );
        // ROOT_CHANGE: 64 bytes, signed.
        assert!(parse(&change(0, 0, &falcon_root_key(1), 0)).is_some());
        let mut unsigned = change(0, 0, &falcon_root_key(1), 0);
        unsigned.truncate(HEADER_BYTES + 64);
        unsigned.extend([0, 0]);
        assert!(parse(&unsigned).is_none());
        assert_eq!(s.market.executed, 0);
    }

    #[test]
    fn the_backup_bucket_takes_a_free_way_then_the_oldest() {
        let mut s = State::new(G, 1);
        let p = parse(&paired(grant(0, 0), 1)).unwrap();
        // Accounts 0, 256, 512 and 768 share bucket 0 (entries 0..3).
        for (n, (account, at)) in [(0u32, 5u64), (256, 3), (512, 9), (768, 7)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(s.backup_take(account), n as u32);
            s.backup.insert(
                n as u32,
                BackupContext {
                    at,
                    nonce: 0,
                    account,
                    pieces: 0,
                    id: [0; 32],
                    r_commit: [1; R_COMMIT_BYTES],
                    request: p.clone(),
                },
            );
        }
        assert_eq!(s.backup_find(512), Some(2));
        assert_eq!(s.backup_find(1024), None);
        // Account 1's bucket is the next one.
        assert_eq!(s.backup_take(1), 4);
        // A full bucket: the entry opened longest ago (at 3).
        assert_eq!(s.backup_take(1024), 1);
    }

    #[test]
    fn keyed_grant_rejects_malformed_falcon_key() {
        let mut s = State::new(G, 1);
        let junk = junk_falcon_key(7);
        let h = falcon_key_hash(&junk);
        s.apply(&key_part(0, &junk, 0)).unwrap();
        s.apply(&key_part(0, &junk, 1)).unwrap();
        assert_eq!(
            s.apply(&keyed(0, 0, SCHEME_FALCON, &h)).unwrap_err(),
            Refused::Malformed
        );
        assert_eq!(s.roots[0].next, 0);
        assert!(s.sessions.is_empty());
    }

    #[test]
    fn scheme_deprecation_matches_device_rules() {
        let mut s = State::new(G, 1);
        // Install an Ed25519 session and a Falcon session on paired account 0, and mark account 1 Falcon-only.
        let g0 = paired(grant(0, 0), 1);
        s.apply(&g0).unwrap();
        for i in 0..12 {
            s.apply(&piece(&g0, i, 1)).unwrap();
        }
        let fk = falcon_key(4);
        s.apply(&key_part(0, &fk, 0)).unwrap();
        s.apply(&key_part(0, &fk, 1)).unwrap();
        let g1 = paired(keyed(0, 1, SCHEME_FALCON, &falcon_key_hash(&fk)), 2);
        s.apply(&g1).unwrap();
        for i in 0..12 {
            s.apply(&piece(&g1, i, 2)).unwrap();
        }
        s.apply(&grant(1, 0)).unwrap(); // account 1 is now known Falcon-only
        assert!(!s.scheme_deprecate(0x03)); // SLH-DSA cannot be deprecated
        assert!(s.scheme_deprecate(SCHEME_ED25519));
        // Ed25519 grants and sessions refused; Falcon session still trades.
        assert_eq!(
            s.apply(&paired(grant(0, 2), 3)).unwrap_err(),
            Refused::SchemeRefused
        );
        assert_eq!(
            s.apply(&paired(keyed(0, 2, SCHEME_ED25519, &[5; 32]), 3))
                .unwrap_err(),
            Refused::SchemeRefused
        );
        assert_eq!(
            s.apply(&trade(0, 0, 1, ASK, 10)).unwrap_err(),
            Refused::SchemeRefused
        );
        assert!(s.apply(&signed_trade(0, 1, 1, 666, 0)).is_ok());

        // Deprecate Falcon: Falcon sessions, OPEN_PAIR, Falcon-only roots and ROOT_CHANGE to Falcon-only refused;
        // paired root requests still open and finish through SLH_PARTs.
        assert!(s.scheme_deprecate(SCHEME_FALCON));
        assert_eq!(
            s.apply(&signed_trade(0, 1, 2, 666, 0)).unwrap_err(),
            Refused::SchemeRefused
        );
        let mut open_body = falcon_key_hash(&fk).to_vec();
        open_body.extend([7u8; SLH_KEY_BYTES]);
        assert_eq!(
            s.apply(&request(&G, OPEN_PAIR, 1, 0, 0, 0, &open_body, 700))
                .unwrap_err(),
            Refused::SchemeRefused
        );
        assert_eq!(s.apply(&grant(1, 1)).unwrap_err(), Refused::SchemeRefused);
        // Paired account 0 cannot ROOT_CHANGE to a zero SLH half, but can to a non-zero SLH half.
        let new_root = falcon_root_key(9);
        s.apply(&key_part(0, &new_root, 0)).unwrap();
        s.apply(&key_part(0, &new_root, 1)).unwrap();
        assert_eq!(
            s.apply(&paired(change(0, 2, &new_root, 0), 3)).unwrap_err(),
            Refused::SchemeRefused
        );
        let rc = paired(change(0, 2, &new_root, 5), 3);
        assert_eq!(s.apply(&rc).unwrap().control, AWAITING_BACKUP);
        for i in 0..12 {
            s.apply(&piece(&rc, i, 3)).unwrap();
        }
        assert_eq!(s.roots[0].next, 3);
    }
}
