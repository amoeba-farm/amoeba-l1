//! Public request kinds 19-21 on Core B's authenticated request format
//! (`docs/worm.md`, section 6: the wire contract and admission).
//!
//! The 104-byte header is Core B's (`protocol/auth_wire.cuh` `begin`): the 32-byte domain
//! `amoeba/tensor/auth/v1` (zero padded), the signing chain id, kind, market and account
//! (LE u32), the first R-commitment word, nonce and session (LE u64), body length (LE u32)
//! and the second R-commitment word. A request id is
//! `sha256(pad32("amoeba/tensor/request/v1") || header || body)`, the id every Core B
//! receipt already uses.
use crate::{hash, Error, Hash};

pub const HEADER_BYTES: usize = 104;
pub const MAX_SIGNATURE_BYTES: usize = 713;
pub const MAX_REQUEST_BYTES: usize = HEADER_BYTES + 64 + 2 + MAX_SIGNATURE_BYTES;

pub const KIND_UPLOAD_PART: u32 = 19;
pub const KIND_REGISTER: u32 = 20;
pub const KIND_CONTROL: u32 = 21;

/// Part body: the next part's request id (all zero at the end), then the payload.
pub const PART_LINK_BYTES: usize = 32;
pub const PART_PAYLOAD_BYTES: usize = 736;
pub const PART_BODY_BYTES: usize = PART_LINK_BYTES + PART_PAYLOAD_BYTES;
/// An unsigned part datagram: header, body and a zero signature length.
pub const PART_REQUEST_BYTES: usize = HEADER_BYTES + PART_BODY_BYTES + 2;
pub const SIGNED_BODY_BYTES: usize = 64;

/// The two objects a part chain can carry (the session's high word).
pub const OBJECT_IMAGE: u32 = 1;
pub const OBJECT_WEIGHTS: u32 = 2;
pub const WORM_HEADER_BYTES: usize = 152;
/// The largest code + weights section (Tier 2).
pub const MAX_PAYLOAD: usize = 262_144;

const AUTH_DOMAIN: &[u8] = b"amoeba/tensor/auth/v1";
const REQUEST_DOMAIN: &[u8] = b"amoeba/tensor/request/v1";

fn pad32(text: &[u8]) -> [u8; 32] {
    let mut out = [0; 32];
    out[..text.len()].copy_from_slice(text);
    out
}

/// The largest logical length an object type can declare. Images carry at least one
/// instruction word; a weights object is its 32-byte hash then at most the Tier 2
/// budget less that word.
pub fn object_limit(object: u32) -> Option<(usize, usize)> {
    match object {
        OBJECT_IMAGE => Some((WORM_HEADER_BYTES + 8, WORM_HEADER_BYTES + MAX_PAYLOAD)),
        OBJECT_WEIGHTS => Some((32, 32 + MAX_PAYLOAD - 8)),
        _ => None,
    }
}
pub fn part_count(len: usize) -> usize {
    len.div_ceil(PART_PAYLOAD_BYTES)
}

/// The fixed fields every Core B request carries before its body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub chain: Hash,
    pub kind: u32,
    pub market: u32,
    pub account: u32,
    pub nonce: u64,
    pub session: u64,
    pub body_len: u32,
    /// R commitment (bytes 76..79 then 100..103), zero unless a paired root signs.
    pub r_commit: [u8; 8],
}
impl Header {
    pub fn to_bytes(&self) -> [u8; HEADER_BYTES] {
        let mut b = [0; HEADER_BYTES];
        b[..32].copy_from_slice(&pad32(AUTH_DOMAIN));
        b[32..64].copy_from_slice(&self.chain);
        b[64..68].copy_from_slice(&self.kind.to_le_bytes());
        b[68..72].copy_from_slice(&self.market.to_le_bytes());
        b[72..76].copy_from_slice(&self.account.to_le_bytes());
        b[76..80].copy_from_slice(&self.r_commit[..4]);
        b[80..88].copy_from_slice(&self.nonce.to_le_bytes());
        b[88..96].copy_from_slice(&self.session.to_le_bytes());
        b[96..100].copy_from_slice(&self.body_len.to_le_bytes());
        b[100..104].copy_from_slice(&self.r_commit[4..]);
        b
    }
    pub fn from_bytes(b: &[u8]) -> Result<Self, Error> {
        if b.len() < HEADER_BYTES || b[..32] != pad32(AUTH_DOMAIN) {
            return Err("bad request domain");
        }
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let mut r_commit = [0; 8];
        r_commit[..4].copy_from_slice(&b[76..80]);
        r_commit[4..].copy_from_slice(&b[100..104]);
        Ok(Self {
            chain: b[32..64].try_into().unwrap(),
            kind: u32_at(64),
            market: u32_at(68),
            account: u32_at(72),
            nonce: u64_at(80),
            session: u64_at(88),
            body_len: u32_at(96),
            r_commit,
        })
    }
}

pub fn request_id(signed: &[u8]) -> Hash {
    hash(&[&pad32(REQUEST_DOMAIN), signed])
}

/// A complete request: signed span (header and body), then the two-byte signature
/// length and the signature.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub header: Header,
    pub body: Vec<u8>,
    pub signature: Vec<u8>,
}
impl Request {
    pub fn signed(&self) -> Vec<u8> {
        [self.header.to_bytes().as_slice(), &self.body].concat()
    }
    pub fn id(&self) -> Hash {
        request_id(&self.signed())
    }
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = self.signed();
        out.extend_from_slice(&(self.signature.len() as u16).to_le_bytes());
        out.extend_from_slice(&self.signature);
        out
    }
}

/// One upload part as staged: its id and the fields a chain walk checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub id: Hash,
    pub chain: Hash,
    pub market: u32,
    pub account: u32,
    pub index: u32,
    pub object: u32,
    pub total_len: u32,
    pub next: Hash,
    pub payload: [u8; PART_PAYLOAD_BYTES],
}
impl Part {
    pub fn is_last(&self) -> bool {
        self.index as usize + 1 == part_count(self.total_len as usize)
    }
    /// Bytes of this part's payload that belong to the object.
    pub fn used(&self) -> usize {
        (self.total_len as usize - self.index as usize * PART_PAYLOAD_BYTES).min(PART_PAYLOAD_BYTES)
    }
}

/// Request-level rejections, before any state is read (Core B's MALFORMED).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Malformed {
    Length,
    Domain,
    Kind,
    BodyLength,
    Signature,
    RCommit,
    Session,
    Object,
    PartIndex,
    PartLink,
    PartPadding,
    Padding,
    Operation,
    Mode,
}

/// Parse an unsigned WORM_UPLOAD_PART datagram. Everything one part can show about
/// itself is checked here: a part that fails could never belong to a valid object.
pub fn parse_part(bytes: &[u8]) -> Result<Part, Malformed> {
    if bytes.len() != PART_REQUEST_BYTES {
        return Err(Malformed::Length);
    }
    let h = Header::from_bytes(bytes).map_err(|_| Malformed::Domain)?;
    if h.kind != KIND_UPLOAD_PART {
        return Err(Malformed::Kind);
    }
    if h.body_len as usize != PART_BODY_BYTES {
        return Err(Malformed::BodyLength);
    }
    if h.r_commit != [0; 8] {
        return Err(Malformed::RCommit);
    }
    let sig = &bytes[HEADER_BYTES + PART_BODY_BYTES..];
    if sig != [0, 0] {
        return Err(Malformed::Signature);
    }
    let total_len = h.session as u32;
    let object = (h.session >> 32) as u32;
    let (lo, hi) = object_limit(object).ok_or(Malformed::Object)?;
    if !(lo..=hi).contains(&(total_len as usize)) {
        return Err(Malformed::Object);
    }
    let count = part_count(total_len as usize) as u64;
    if h.nonce >= count {
        return Err(Malformed::PartIndex);
    }
    let body = &bytes[HEADER_BYTES..HEADER_BYTES + PART_BODY_BYTES];
    let next: Hash = body[..32].try_into().unwrap();
    let payload: [u8; PART_PAYLOAD_BYTES] = body[32..].try_into().unwrap();
    let part = Part {
        id: request_id(&bytes[..HEADER_BYTES + PART_BODY_BYTES]),
        chain: h.chain,
        market: h.market,
        account: h.account,
        index: h.nonce as u32,
        object,
        total_len,
        next,
        payload,
    };
    let last = part.is_last();
    if last != (next == [0; 32]) {
        return Err(Malformed::PartLink);
    }
    if payload[part.used()..].iter().any(|&b| b != 0) {
        return Err(Malformed::PartPadding);
    }
    Ok(part)
}

/// Split an object into its part chain. Each part links to the next one's id, so the
/// chain is built from its end; the returned requests are in index order and the
/// first one's id is the object's head id.
pub fn split(object: u32, bytes: &[u8], chain: Hash, market: u32, account: u32) -> Vec<Request> {
    let (lo, hi) = object_limit(object).expect("known object type");
    assert!((lo..=hi).contains(&bytes.len()), "object length");
    let count = part_count(bytes.len());
    let mut next = [0; 32];
    let mut parts = Vec::with_capacity(count);
    for index in (0..count).rev() {
        let start = index * PART_PAYLOAD_BYTES;
        let end = (start + PART_PAYLOAD_BYTES).min(bytes.len());
        let mut body = vec![0; PART_BODY_BYTES];
        body[..32].copy_from_slice(&next);
        body[32..32 + end - start].copy_from_slice(&bytes[start..end]);
        let request = Request {
            header: Header {
                chain,
                kind: KIND_UPLOAD_PART,
                market,
                account,
                nonce: index as u64,
                session: u64::from(object) << 32 | bytes.len() as u64,
                body_len: PART_BODY_BYTES as u32,
                r_commit: [0; 8],
            },
            body,
            signature: Vec::new(),
        };
        next = request.id();
        parts.push(request);
    }
    parts.reverse();
    parts
}

/// WORM_REGISTER's signed body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Register {
    pub head: Hash,
    pub sub_account: u32,
}
impl Register {
    pub fn to_bytes(&self) -> [u8; SIGNED_BODY_BYTES] {
        let mut b = [0; SIGNED_BODY_BYTES];
        b[..32].copy_from_slice(&self.head);
        b[32..36].copy_from_slice(&self.sub_account.to_le_bytes());
        b
    }
    pub fn from_bytes(b: &[u8]) -> Result<Self, Malformed> {
        if b.len() != SIGNED_BODY_BYTES {
            return Err(Malformed::BodyLength);
        }
        if b[36..].iter().any(|&x| x != 0) {
            return Err(Malformed::Padding);
        }
        Ok(Self {
            head: b[..32].try_into().unwrap(),
            sub_account: u32::from_le_bytes(b[32..36].try_into().unwrap()),
        })
    }
}

/// Who signs a WORM_CONTROL (body byte 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Authority {
    /// The owner's authorized hot (session) key.
    Hot = 0,
    /// The owner's current root.
    Root = 1,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operation {
    Pause,
    Resume,
    UpdateWeights {
        head: Hash,
    },
    UpdateLimits {
        max_position_notional: u64,
        max_drawdown_bps: u16,
    },
    StakeDelta {
        magnitude: u64,
        withdraw: bool,
    },
    /// Owner-level (worm_id 0; docs/worm.md): the signing sub-account allocates itself to
    /// `owner`, whose worms may then trade it.
    Allocate {
        owner: u32,
    },
    /// The signing sub-account leaves its allocation (no registered worm on it).
    Deallocate,
    /// The signing owner sends `amount` (> 0) of available AMBA back to Solana: `after` is the owner's sent once it
    /// applies, `destination` the Solana account the release pays.
    FundsOut {
        amount: u64,
        after: u64,
        destination: Hash,
    },
    /// A worm's (its owner's root): a stopped worm (stake 0, inactive, no orders) leaves the registry and its
    /// sub-account is free again.
    Retire,
}
impl Operation {
    /// The owner-level ops, not a worm's (worm_id 0).
    pub fn owner_level(&self) -> bool {
        matches!(
            self,
            Operation::Allocate { .. } | Operation::Deallocate | Operation::FundsOut { .. }
        )
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Control {
    pub authority: Authority,
    pub worm_id: u64,
    pub operation: Operation,
}
impl Control {
    pub fn to_bytes(&self) -> [u8; SIGNED_BODY_BYTES] {
        let mut b = [0; SIGNED_BODY_BYTES];
        b[1] = self.authority as u8;
        b[8..16].copy_from_slice(&self.worm_id.to_le_bytes());
        let arg = &mut b[16..];
        b[0] = match self.operation {
            Operation::Pause => 0,
            Operation::Resume => 1,
            Operation::UpdateWeights { head } => {
                arg[..32].copy_from_slice(&head);
                2
            }
            Operation::UpdateLimits {
                max_position_notional,
                max_drawdown_bps,
            } => {
                arg[..8].copy_from_slice(&max_position_notional.to_le_bytes());
                arg[8..10].copy_from_slice(&max_drawdown_bps.to_le_bytes());
                3
            }
            Operation::StakeDelta {
                magnitude,
                withdraw,
            } => {
                arg[..8].copy_from_slice(&magnitude.to_le_bytes());
                arg[8] = u8::from(withdraw);
                4
            }
            Operation::Allocate { owner } => {
                arg[..4].copy_from_slice(&owner.to_le_bytes());
                5
            }
            Operation::Deallocate => 6,
            Operation::FundsOut {
                amount,
                after,
                destination,
            } => {
                arg[..8].copy_from_slice(&amount.to_le_bytes());
                arg[8..16].copy_from_slice(&after.to_le_bytes());
                arg[16..48].copy_from_slice(&destination);
                7
            }
            Operation::Retire => 8,
        };
        b
    }
    /// Unknown operations and modes, disallowed pairs and nonzero padding are refused
    /// before the registry or any balance is read.
    pub fn from_bytes(b: &[u8]) -> Result<Self, Malformed> {
        if b.len() != SIGNED_BODY_BYTES {
            return Err(Malformed::BodyLength);
        }
        let authority = match b[1] {
            0 => Authority::Hot,
            1 => Authority::Root,
            _ => return Err(Malformed::Mode),
        };
        if b[2..8].iter().any(|&x| x != 0) {
            return Err(Malformed::Padding);
        }
        let arg = &b[16..];
        let (operation, used) = match b[0] {
            0 => (Operation::Pause, 0),
            1 => (Operation::Resume, 0),
            2 => (
                Operation::UpdateWeights {
                    head: arg[..32].try_into().unwrap(),
                },
                32,
            ),
            3 => (
                Operation::UpdateLimits {
                    max_position_notional: u64::from_le_bytes(arg[..8].try_into().unwrap()),
                    max_drawdown_bps: u16::from_le_bytes(arg[8..10].try_into().unwrap()),
                },
                10,
            ),
            4 => {
                if arg[8] > 1 {
                    return Err(Malformed::Operation);
                }
                (
                    Operation::StakeDelta {
                        magnitude: u64::from_le_bytes(arg[..8].try_into().unwrap()),
                        withdraw: arg[8] == 1,
                    },
                    9,
                )
            }
            5 => (
                Operation::Allocate {
                    owner: u32::from_le_bytes(arg[..4].try_into().unwrap()),
                },
                4,
            ),
            6 => (Operation::Deallocate, 0),
            7 => {
                let amount = u64::from_le_bytes(arg[..8].try_into().unwrap());
                if amount == 0 {
                    return Err(Malformed::Operation);
                }
                (
                    Operation::FundsOut {
                        amount,
                        after: u64::from_le_bytes(arg[8..16].try_into().unwrap()),
                        destination: arg[16..48].try_into().unwrap(),
                    },
                    48,
                )
            }
            8 => (Operation::Retire, 0),
            _ => return Err(Malformed::Operation),
        };
        if arg[used..].iter().any(|&x| x != 0) {
            return Err(Malformed::Padding);
        }
        // A hot session can stop trading; everything else needs the root.
        if authority == Authority::Hot && operation != Operation::Pause {
            return Err(Malformed::Mode);
        }
        let worm_id = u64::from_le_bytes(b[8..16].try_into().unwrap());
        // An owner-level op names no worm.
        if operation.owner_level() && worm_id != 0 {
            return Err(Malformed::Operation);
        }
        Ok(Self {
            authority,
            worm_id,
            operation,
        })
    }
}

#[allow(clippy::too_many_arguments)]
/// Build a signed REGISTER or CONTROL request (signature supplied by the caller; the
/// reference does not sign). Root requests use session 0 and the root's next nonce.
pub fn signed_request(
    kind: u32,
    chain: Hash,
    market: u32,
    account: u32,
    nonce: u64,
    session: u64,
    body: [u8; SIGNED_BODY_BYTES],
    signature: Vec<u8>,
) -> Request {
    Request {
        header: Header {
            chain,
            kind,
            market,
            account,
            nonce,
            session,
            body_len: SIGNED_BODY_BYTES as u32,
            r_commit: [0; 8],
        },
        body: body.to_vec(),
        signature,
    }
}

/// Request-level checks for REGISTER and CONTROL (signature verification excluded).
pub fn parse_signed(bytes: &[u8]) -> Result<(Header, Vec<u8>, Vec<u8>), Malformed> {
    if bytes.len() < HEADER_BYTES + SIGNED_BODY_BYTES + 2 || bytes.len() > MAX_REQUEST_BYTES {
        return Err(Malformed::Length);
    }
    let h = Header::from_bytes(bytes).map_err(|_| Malformed::Domain)?;
    if h.kind != KIND_REGISTER && h.kind != KIND_CONTROL {
        return Err(Malformed::Kind);
    }
    if h.body_len as usize != SIGNED_BODY_BYTES {
        return Err(Malformed::BodyLength);
    }
    let at = HEADER_BYTES + SIGNED_BODY_BYTES;
    let sig_len = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize;
    if !(2..=MAX_SIGNATURE_BYTES).contains(&sig_len) || bytes.len() != at + 2 + sig_len {
        return Err(Malformed::Signature);
    }
    let body = bytes[HEADER_BYTES..at].to_vec();
    let root = match h.kind {
        KIND_REGISTER => {
            Register::from_bytes(&body)?;
            true
        }
        _ => Control::from_bytes(&body)?.authority == Authority::Root,
    };
    // Root requests carry session 0; a hot control names its session.
    if root && h.session != 0 || !root && h.session == 0 {
        return Err(Malformed::Session);
    }
    // Only a root-signed request may carry the paired root's R commitment.
    if !root && h.r_commit != [0; 8] {
        return Err(Malformed::RCommit);
    }
    Ok((h, body, bytes[at + 2..].to_vec()))
}
