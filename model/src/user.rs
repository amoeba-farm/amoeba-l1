//! Users' own oracle and staking calls on the L1 (`tensor/release/docs/oracle.md` section 7).
//!
//! On Solana anyone could fill or update a source, challenge, post a head and delegate to it. Here the same calls
//! (the oracle list's and the staking list's, the rules unchanged) come from a market chain's own accounts:
//!
//! 1. The user's client encodes a [`UserRequest`]: this chain, this market, the user's account and one call. Its
//!    digest is SHA-256 of a domain and the bytes ([`request_digest`]).
//! 2. The user's session signs four ordinary requests carrying the digest, the **call note**: cancels at (BID,
//!    [`CALL_PRICE`] + i, qty 0), target = digest bytes 8i..8i+8, as the validators' own notes carry a batch's
//!    digest at prices 0..3 (`pipe::notes`). The card checks each piece's signature, session and nonce like any
//!    request; a cancel of nothing changes no book. The bytes go to the gateway, which keeps them by digest.
//! 3. Each validator's service reads the committed pieces (only those the chain admitted) and puts the call note
//!    together per (account, session), in piece order ([`CallNotes`]).
//! 4. The leader's service takes the call into its next batch as a [`Submission`] stamped [`USER_STAMP`] | the
//!    position of the note's last piece, signed by [`account_id`] of the sender ([`submission`]).
//! 5. A service notes a batch only when every submission naming a user account is backed: a call note from that
//!    account at that position whose digest is the call's ([`CallNotes::backs`]). A leader can delay a user's call;
//!    it cannot forge, alter or replay one (a submission's id holds its position: applied once, ever).
//!
//! What a user may ask is [`allowed`]: the calls any account may make (claims, challenges, heads, delegation,
//! rewards, the stakers' votes) and the staking list's own (stake, unstake, point, settle, collect, and AMBA back to
//! the credit pool: `ToPool`). The operator's,
//! the council's and the validators' events are not: their signers are not user accounts, and the model's own checks
//! refuse a user who names them anyway.
use std::collections::BTreeMap;

use borsh::{BorshDeserialize, BorshSerialize};
use sha2::{Digest, Sha256};

use crate::oracle::Call;
use crate::order::{Digest32, Submission};
use crate::pipe::{
    request, trade_body, trade_fields, Header, BID, HEADER_BYTES, KIND_CASH, KIND_IMPORT,
    KIND_TRADE, OP_CANCEL,
};
use crate::stake::Event;
use crate::Id;

/// A user account's id: these four bytes, its account number (u32 LE) and 24 zero bytes. Every other id the lists
/// use (test accounts, the reporter's fetcher and keeper, the stakers) is a SHA-256 output, which never has this form.
pub const MAGIC: [u8; 4] = *b"L1AC";
/// Call note piece i cancels at (BID, CALL_PRICE + i). Low bids (the engine's walk of that level is short), above
/// the validators' notes (`pipe::NOTE_PRICE`, 0..3).
pub const CALL_PRICE: u32 = 8;
pub const CALL_PIECES: usize = 4;
/// A user submission's stamp: this bit and the position of its call note's last piece.
pub const USER_STAMP: u64 = 1 << 62;
/// With [`USER_STAMP`]: AMBA from the credit pool, stamped with its `oracle_in` line's pool log position
/// ([`pool_submission`]), not a chain position.
pub const POOL_STAMP: u64 = 1 << 61;
/// The largest request bytes the gateway keeps (a Seal's bytes are the only long field).
pub const MAX_REQUEST_BYTES: usize = 4096;
pub const VERSION: u8 = 1;
const DOMAIN: &[u8] = b"amoeba/tensor/oracle-user-request/v1";
/// `tc.cuh` (TC_ORACLE_CASH): a cash request moving the account's collateral into the oracle
/// (tensor/release/docs/oracle.md section 8). The amount is its body's reserved[0].
pub const OP_ORACLE_IN: u8 = 11;
/// `settle/chain.cuh` (TC_CREDIT and TC_ORACLE_CASH): the house's revenue, an import (kind 7) of the settle ring's op
/// namespace that no ring row backs: the card checks its amount against its own state
/// (docs/oracle.md). Body: account = the credit owner, target n = oracle_in after it,
/// reserved[0] = the amount, which must be exactly the credit owner's revenue once the market is Final.
pub const OP_HOUSE_REVENUE: u8 = 9;

/// The id of market-chain account `account` in that chain's lists.
pub fn account_id(account: u32) -> Id {
    let mut b = [0u8; 32];
    b[..4].copy_from_slice(&MAGIC);
    b[4..8].copy_from_slice(&account.to_le_bytes());
    Id(b)
}

/// The account number an id names, if it is a user account's.
pub fn user_account(id: &Id) -> Option<u32> {
    (id.0[..4] == MAGIC && id.0[8..].iter().all(|&b| b == 0))
        .then(|| u32::from_le_bytes(id.0[4..8].try_into().unwrap()))
}

/// One call: the oracle list's or the staking list's. (A staking event is large, as the lists keep it: a model.)
#[allow(clippy::large_enum_variant)]
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub enum Body {
    Oracle(Call),
    Stake(Event),
}

/// What a user asks, bound to one chain, one market and the sending account.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct UserRequest {
    pub version: u8,
    pub chain: [u8; 32],
    pub market: u32,
    pub account: u32,
    pub body: Body,
}

impl UserRequest {
    pub fn to_bytes(&self) -> Vec<u8> {
        borsh::to_vec(self).expect("a request serializes")
    }

    /// Bytes that decode whole as a request of this version (nothing left over).
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let r = Self::try_from_slice(bytes).ok()?;
        (r.version == VERSION && bytes.len() <= MAX_REQUEST_BYTES).then_some(r)
    }
}

/// SHA-256 of the domain and the request's bytes: what the call note carries.
pub fn request_digest(bytes: &[u8]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(bytes);
    h.finalize().into()
}

/// Whether a user may ask this.
pub fn allowed(body: &Body) -> bool {
    match body {
        Body::Oracle(c) => !matches!(
            c,
            // A CashIn is backed by the account's own OP_ORACLE_IN on the chain, never by a call note (nor is a
            // FromPool: the pool's applied oracle_in line backs it).
            Call::CashIn { .. }
                // A HouseRevenue is backed by the chain's own OP_HOUSE_REVENUE import, never by a call note.
                | Call::HouseRevenue { .. }
                | Call::SetCouncil { .. }
                | Call::InitBoard { .. }
                | Call::SetBoardParams { .. }
                | Call::SetItem { .. }
                | Call::SetComponent { .. }
                | Call::CreateQuarterPeriod { .. }
                | Call::CreateWeeklyPeriod { .. }
                | Call::ListContract { .. }
                | Call::Rule { .. }
                | Call::SetRulingDeadline { .. }
                | Call::SetBoardCurrency { .. }
        ),
        Body::Stake(e) => matches!(
            e,
            Event::Stake { .. }
                | Event::Unstake { .. }
                | Event::Point { .. }
                | Event::Settle { .. }
                | Event::Collect { .. }
                | Event::ToPool { .. }
                | Event::DepositOracle { .. }
                | Event::CollectOracle { .. }
        ),
    }
}

/// The leader's submission for AMBA from the credit pool: the pool applied `account`'s move of `amount` into this
/// chain's staking list at pool log position `pool_position` (`credit::Event::OracleIn`, read by
/// `credit::PoolFeed`); its staking-list AMBA grows by that much.
pub fn pool_submission(pool_position: u64, account: u32, amount: u64) -> Submission {
    Submission::Stake {
        stamp: USER_STAMP | POOL_STAMP | pool_position,
        signer: account_id(account),
        event: Event::FromPool { amount },
    }
}

/// The submission a call note at `position` gives: signed by its account, stamped with the position.
pub fn submission(position: u64, request: &UserRequest) -> Submission {
    let stamp = USER_STAMP | position;
    let signer = account_id(request.account);
    match &request.body {
        Body::Oracle(call) => Submission::Oracle {
            stamp,
            signers: vec![signer],
            call: call.clone(),
        },
        Body::Stake(event) => Submission::Stake {
            stamp,
            signer,
            event: *event,
        },
    }
}

/// The leader's submission for a deposit: `account` moved `amount` of collateral into the oracle by the cash request
/// at `position` (`OP_ORACLE_IN`, applied); its oracle cash grows by that much.
pub fn deposit_submission(position: u64, account: u32, amount: u64) -> Submission {
    Submission::Oracle {
        stamp: USER_STAMP | position,
        signers: vec![account_id(account)],
        call: Call::CashIn { amount },
    }
}

/// A deposit: (account, amount) when `h` is a cash request moving collateral into the oracle.
pub fn deposit_of(h: &Header) -> Option<(u32, u64)> {
    if h.kind != KIND_CASH || h.body.len() != 64 || h.body[1] != OP_ORACLE_IN {
        return None;
    }
    let amount = u64::from_le_bytes(h.body[40..48].try_into().unwrap());
    (amount > 0).then_some((h.account, amount))
}

/// The house's revenue moved into the oracle: (the credit owner's account, amount) when `h` is an `OP_HOUSE_REVENUE`
/// import of its own market (the feed carries only those the chain applied).
pub fn revenue_of(h: &Header) -> Option<(u32, u64)> {
    if h.kind != KIND_IMPORT || h.body.len() != 64 || h.body[1] != OP_HOUSE_REVENUE {
        return None;
    }
    let b = &h.body;
    if u32::from_le_bytes(b[4..8].try_into().unwrap()) != h.market {
        return None;
    }
    let account = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let amount = u64::from_le_bytes(b[40..48].try_into().unwrap());
    (amount > 0).then_some((account, amount))
}

/// The leader's submission for the house's revenue: the chain moved `amount` of the credit owner `account`'s cash into
/// the oracle by the import at `position`; it funds `product`'s board (the market chain's own).
pub fn revenue_submission(
    position: u64,
    account: u32,
    product: [u8; 32],
    amount: u64,
) -> Submission {
    Submission::Oracle {
        stamp: USER_STAMP | position,
        signers: vec![account_id(account)],
        call: Call::HouseRevenue { product, amount },
    }
}

/// The four call note pieces for `digest` from `account`'s session `session`, at session nonces
/// `first_nonce + i`. `sign` signs each piece's signed part (header and body) with the session's key.
#[allow(clippy::too_many_arguments)]
pub fn call_pieces(
    genesis: &[u8; 32],
    market: u32,
    account: u32,
    session: u64,
    first_nonce: u64,
    digest: &Digest32,
    sign: &mut dyn FnMut(&[u8]) -> Vec<u8>,
) -> Vec<Vec<u8>> {
    (0..CALL_PIECES)
        .map(|i| {
            let nonce = first_nonce + i as u64;
            let target = u64::from_le_bytes(digest[8 * i..8 * i + 8].try_into().unwrap());
            let body = trade_body(
                OP_CANCEL,
                BID,
                market,
                account,
                CALL_PRICE + i as u32,
                0,
                nonce,
                target,
            );
            let unsigned = request(
                genesis,
                KIND_TRADE,
                market,
                account,
                nonce,
                session,
                &body,
                &[],
            );
            let signature = sign(&unsigned[..HEADER_BYTES + 64]);
            request(
                genesis, KIND_TRADE, market, account, nonce, session, &body, &signature,
            )
        })
        .collect()
}

/// A call note piece: (piece index, its eight bytes) when `h` is a cancel of the call note form.
pub fn call_piece(h: &Header) -> Option<(usize, [u8; 8])> {
    let (op, side, price, qty, target) = trade_fields(h)?;
    if op != OP_CANCEL
        || side != BID
        || qty != 0
        || !(CALL_PRICE..CALL_PRICE + CALL_PIECES as u32).contains(&price)
    {
        return None;
    }
    Some(((price - CALL_PRICE) as usize, target.to_le_bytes()))
}

/// The call notes of one market chain, read from its committed stream (admitted pieces only).
#[derive(Clone, Debug, Default)]
pub struct CallNotes {
    /// Per (account, session): the pieces so far of the note being sent.
    partial: BTreeMap<(u32, u64), (usize, Digest32)>,
    /// Every whole call note: the position of its last piece -> (account, digest).
    pub notes: BTreeMap<u64, (u32, Digest32)>,
    /// Pieces out of turn (the note they belonged to is dropped).
    pub dropped: u64,
    /// Every deposit applied on the chain: its position -> (account, amount) (`OP_ORACLE_IN`).
    pub deposits: BTreeMap<u64, (u32, u64)>,
    /// Every move of AMBA from the credit pool into this chain's staking list that the pool applied: its pool log
    /// position -> (account, amount) (`credit::PoolFeed`).
    pub pool_ins: BTreeMap<u64, (u32, u64)>,
    /// The market's board is locked (`board::BoardDef::locked`: the house's bootstrap quarter): a user's call backs
    /// nothing but moving its own money back out (a CashOut, a ToPool, a WithdrawAmba and its CollectOracle; a
    /// deposit's CashIn and a pool's FromPool still
    /// land), so nothing a user sent in is ever stuck.
    pub locked: bool,
    /// Every house revenue import applied on the chain: its position -> (the credit owner's account, amount)
    /// (`OP_HOUSE_REVENUE`).
    pub revenue: BTreeMap<u64, (u32, u64)>,
    /// The product of the chain's market (its log's genesis): the only board a HouseRevenue may fund. None: none may.
    pub product: Option<[u8; 32]>,
}

impl CallNotes {
    /// One committed piece (already known to be this chain's and market's). Returns the whole note it completes.
    pub fn piece(&mut self, position: u64, h: &Header) -> Option<(u32, Digest32)> {
        let (piece, bytes) = call_piece(h)?;
        let (have, digest) = self
            .partial
            .entry((h.account, h.session))
            .or_insert((0, [0; 32]));
        if piece == 0 {
            *have = 0;
        }
        if piece != *have {
            *have = 0;
            self.dropped += 1;
            return None;
        }
        digest[8 * piece..8 * piece + 8].copy_from_slice(&bytes);
        *have += 1;
        if *have < CALL_PIECES {
            return None;
        }
        *have = 0;
        let note = (h.account, *digest);
        self.partial.remove(&(h.account, h.session));
        self.notes.insert(position, note);
        Some(note)
    }

    /// Whether `s` may go in a batch on chain `chain`, market `market`: a submission naming a user account must be a
    /// user submission whose call note is in the stream (that account, that position, that call's digest); any
    /// other submission must name no user account.
    pub fn backs(&self, s: &Submission, chain: &[u8; 32], market: u32) -> bool {
        // A deposit's CashIn: that account's applied OP_ORACLE_IN of that amount at that position.
        if let Submission::Oracle {
            stamp,
            signers,
            call: Call::CashIn { amount },
        } = s
        {
            let position = stamp & !USER_STAMP;
            return stamp & USER_STAMP != 0
                && self
                    .deposits
                    .get(&position)
                    .is_some_and(|&(account, held)| {
                        held == *amount && signers.as_slice() == [account_id(account)]
                    });
        }
        // AMBA from the credit pool: that account's applied oracle_in line of that amount at that pool position. Never
        // otherwise (a FromPool would mint AMBA).
        if let Submission::Stake {
            stamp,
            signer,
            event: Event::FromPool { amount },
        } = s
        {
            let pooled = USER_STAMP | POOL_STAMP;
            return stamp & pooled == pooled
                && self
                    .pool_ins
                    .get(&(stamp & !pooled))
                    .is_some_and(|&(account, held)| {
                        held == *amount && *signer == account_id(account)
                    });
        }
        // The house's revenue: that import of that amount at that position, signed by its account, for this market's board.
        if let Submission::Oracle {
            stamp,
            signers,
            call: Call::HouseRevenue { product, amount },
        } = s
        {
            let position = stamp & !USER_STAMP;
            return stamp & USER_STAMP != 0
                // A locked board (the house's bootstrap) is not funded by the house's own revenue: its delegators are
                // the house's bootstrap sources. The revenue stays the house's oracle cash (no board: the zero
                // product), for the next quarter's open board.
                && Some(*product) == (if self.locked { Some([0; 32]) } else { self.product })
                && self.revenue.get(&position).is_some_and(|&(account, held)| {
                    held == *amount && signers.as_slice() == [account_id(account)]
                });
        }
        let (stamp, signers, body) = match s {
            Submission::Oracle {
                stamp,
                signers,
                call,
            } => (*stamp, signers.clone(), Body::Oracle(call.clone())),
            Submission::Stake {
                stamp,
                signer,
                event,
            } => (*stamp, vec![*signer], Body::Stake(*event)),
        };
        if stamp & USER_STAMP == 0 {
            return signers.iter().all(|id| user_account(id).is_none());
        }
        let Some((account, digest)) = self.notes.get(&(stamp & !USER_STAMP)) else {
            return false;
        };
        if signers != [account_id(*account)] || !allowed(&body) {
            return false;
        }
        if self.locked
            && !matches!(
                body,
                Body::Oracle(Call::CashOut { .. } | Call::WithdrawAmba { .. })
                    | Body::Stake(Event::ToPool { .. } | Event::CollectOracle { .. })
            )
        {
            return false;
        }
        let request = UserRequest {
            version: VERSION,
            chain: *chain,
            market,
            account: *account,
            body,
        };
        request_digest(&request.to_bytes()) == *digest
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipe::parse;

    fn poke(account: u32) -> UserRequest {
        UserRequest {
            version: VERSION,
            chain: [7; 32],
            market: 1,
            account,
            body: Body::Oracle(Call::Poke),
        }
    }

    fn pieces(r: &UserRequest, session: u64, nonce: u64) -> Vec<Vec<u8>> {
        let d = request_digest(&r.to_bytes());
        call_pieces(
            &r.chain,
            r.market,
            r.account,
            session,
            nonce,
            &d,
            &mut |_| vec![0; 64],
        )
    }

    #[test]
    fn ids_are_user_accounts_and_nothing_else_is() {
        assert_eq!(user_account(&account_id(42)), Some(42));
        assert_eq!(user_account(&crate::feed::account("fetcher")), None);
        let mut id = account_id(1);
        id.0[20] = 1;
        assert_eq!(user_account(&id), None);
    }

    #[test]
    fn a_call_note_backs_exactly_its_call() {
        let r = poke(5);
        let mut notes = CallNotes::default();
        let mut done = None;
        for (i, p) in pieces(&r, 9, 3).iter().enumerate() {
            done = notes.piece(100 + i as u64, &parse(p).unwrap());
        }
        assert_eq!(done, Some((5, request_digest(&r.to_bytes()))));
        let s = submission(103, &r);
        assert!(notes.backs(&s, &r.chain, 1));
        // Another position, another signer, another call, another chain or market: not backed.
        assert!(!notes.backs(&submission(102, &r), &r.chain, 1));
        assert!(!notes.backs(&submission(103, &poke(6)), &r.chain, 1));
        let other = UserRequest {
            body: Body::Oracle(Call::Fund {
                product: [1; 32],
                amount: 1,
            }),
            ..r.clone()
        };
        assert!(!notes.backs(&submission(103, &other), &r.chain, 1));
        assert!(!notes.backs(&s, &[8; 32], 1));
        assert!(!notes.backs(&s, &r.chain, 2));
        // A leader's own event naming a user account is refused; one naming none passes.
        let forged = Submission::Oracle {
            stamp: 5,
            signers: vec![account_id(5)],
            call: Call::Poke,
        };
        assert!(!notes.backs(&forged, &r.chain, 1));
        // A locked board's market backs no user call but a CashOut.
        let mut locked = notes.clone();
        locked.locked = true;
        assert!(!locked.backs(&s, &r.chain, 1));
        let own = Submission::Oracle {
            stamp: 5,
            signers: vec![crate::feed::account("keeper")],
            call: Call::Poke,
        };
        assert!(notes.backs(&own, &r.chain, 1));
    }

    #[test]
    fn pieces_out_of_turn_drop_the_note() {
        let r = poke(5);
        let p = pieces(&r, 9, 0);
        let mut notes = CallNotes::default();
        for i in [0, 2, 1, 3] {
            assert_eq!(notes.piece(i as u64, &parse(&p[i]).unwrap()), None);
        }
        assert!(notes.notes.is_empty());
        assert!(notes.dropped > 0);
        // Sent again in order, it goes through; another session's pieces in between do not disturb it.
        let q = pieces(&poke(5), 10, 0);
        notes.piece(10, &parse(&p[0]).unwrap());
        notes.piece(11, &parse(&q[0]).unwrap());
        notes.piece(12, &parse(&p[1]).unwrap());
        notes.piece(13, &parse(&p[2]).unwrap());
        assert!(notes.piece(14, &parse(&p[3]).unwrap()).is_some());
    }

    #[test]
    fn operator_council_and_validator_calls_are_not_users() {
        assert!(allowed(&Body::Oracle(Call::Poke)));
        assert!(!allowed(&Body::Oracle(Call::SetRulingDeadline {
            product: [0; 32],
            secs: 1
        })));
        assert!(allowed(&Body::Stake(Event::Stake { amount: 1 })));
        assert!(!allowed(&Body::Stake(Event::Configure)));
        assert!(!allowed(&Body::Stake(Event::SlashValidator {
            validator: Id([1; 32]),
            evidence: [0; 32]
        })));
        let mut notes = CallNotes::default();
        let r = UserRequest {
            body: Body::Stake(Event::Configure),
            ..poke(5)
        };
        for (i, p) in pieces(&r, 1, 0).iter().enumerate() {
            notes.piece(i as u64, &parse(p).unwrap());
        }
        assert!(!notes.backs(&submission(3, &r), &r.chain, 1));
    }

    #[test]
    fn requests_round_trip_and_refuse_other_versions() {
        let r = poke(1);
        assert_eq!(UserRequest::from_bytes(&r.to_bytes()), Some(r.clone()));
        let mut b = r.to_bytes();
        b[0] = 2;
        assert_eq!(UserRequest::from_bytes(&b), None);
        let mut long = r.to_bytes();
        long.push(0);
        assert_eq!(UserRequest::from_bytes(&long), None);
    }
}

#[cfg(test)]
mod cash_tests {
    use super::*;
    use crate::feed::{self, Config, Scenario};
    use crate::pipe::request;
    use crate::service::{Entry, Service, OP_ORACLE_OUT};

    fn cash_in_request(account: u32, amount: u64) -> Vec<u8> {
        let mut body = [0u8; 64];
        body[1] = OP_ORACLE_IN;
        body[4..8].copy_from_slice(&1u32.to_le_bytes());
        body[8..12].copy_from_slice(&account.to_le_bytes());
        body[40..48].copy_from_slice(&amount.to_le_bytes());
        request(&[7; 32], KIND_CASH, 1, account, 0, 0, &body, &[0; 64])
    }

    #[test]
    fn a_deposit_backs_exactly_its_cash_in_and_no_call_note_carries_one() {
        let mut notes = CallNotes::default();
        let h = crate::pipe::parse(&cash_in_request(5, 300)).unwrap();
        let (account, amount) = deposit_of(&h).unwrap();
        notes.deposits.insert(40, (account, amount));
        assert!(notes.backs(&deposit_submission(40, 5, 300), &[7; 32], 1));
        // Another amount, account or position, or no user stamp: not backed.
        assert!(!notes.backs(&deposit_submission(40, 5, 301), &[7; 32], 1));
        assert!(!notes.backs(&deposit_submission(40, 6, 300), &[7; 32], 1));
        assert!(!notes.backs(&deposit_submission(41, 5, 300), &[7; 32], 1));
        let unstamped = Submission::Oracle {
            stamp: 40,
            signers: vec![account_id(5)],
            call: Call::CashIn { amount: 300 },
        };
        assert!(!notes.backs(&unstamped, &[7; 32], 1));
        // A call note cannot carry a CashIn (it would mint oracle cash): not a user's call.
        assert!(!allowed(&Body::Oracle(Call::CashIn { amount: 1 })));
        assert!(allowed(&Body::Oracle(Call::CashOut { amount: 1 })));
    }

    fn revenue_import(market: u32, account: u32, n: u64, amount: u64) -> Vec<u8> {
        let mut body = [0u8; 64];
        body[1] = OP_HOUSE_REVENUE;
        body[4..8].copy_from_slice(&market.to_le_bytes());
        body[8..12].copy_from_slice(&account.to_le_bytes());
        body[32..40].copy_from_slice(&n.to_le_bytes());
        body[40..48].copy_from_slice(&amount.to_le_bytes());
        request(&[7; 32], KIND_IMPORT, market, 0, 0, 0, &body, &[])
    }

    #[test]
    fn a_revenue_import_backs_exactly_its_house_revenue() {
        let h = crate::pipe::parse(&revenue_import(1, 63, 900, 900)).unwrap();
        assert_eq!(revenue_of(&h), Some((63, 900)));
        // Another market in the body, nothing, or a deposit's form: not one.
        assert_eq!(
            revenue_of(
                &crate::pipe::parse(&revenue_import(2, 63, 900, 900))
                    .map(|mut h| {
                        h.market = 1;
                        h
                    })
                    .unwrap()
            ),
            None
        );
        assert_eq!(
            revenue_of(&crate::pipe::parse(&revenue_import(1, 63, 0, 0)).unwrap()),
            None
        );
        assert_eq!(
            revenue_of(&crate::pipe::parse(&cash_in_request(5, 300)).unwrap()),
            None
        );
        let product = [4; 32];
        let mut notes = CallNotes::default();
        notes.revenue.insert(40, (63, 900));
        let s = revenue_submission(40, 63, product, 900);
        // No product known: nothing may fund.
        assert!(!notes.backs(&s, &[7; 32], 1));
        notes.product = Some(product);
        assert!(notes.backs(&s, &[7; 32], 1));
        // Another amount, account, position, board, or no user stamp: not backed.
        assert!(!notes.backs(&revenue_submission(40, 63, product, 901), &[7; 32], 1));
        assert!(!notes.backs(&revenue_submission(40, 62, product, 900), &[7; 32], 1));
        assert!(!notes.backs(&revenue_submission(41, 63, product, 900), &[7; 32], 1));
        assert!(!notes.backs(&revenue_submission(40, 63, [5; 32], 900), &[7; 32], 1));
        // A locked board's market: the revenue funds no board (the zero product), so it stays the house's cash.
        let mut locked = notes.clone();
        locked.locked = true;
        assert!(!locked.backs(&s, &[7; 32], 1));
        assert!(locked.backs(&revenue_submission(40, 63, [0; 32], 900), &[7; 32], 1));
        let unstamped = Submission::Oracle {
            stamp: 40,
            signers: vec![account_id(63)],
            call: Call::HouseRevenue {
                product,
                amount: 900,
            },
        };
        assert!(!notes.backs(&unstamped, &[7; 32], 1));
        // A user's deposit at that position does not back it, nor the revenue a CashIn.
        notes.deposits.insert(41, (63, 900));
        assert!(!notes.backs(&revenue_submission(41, 63, product, 900), &[7; 32], 1));
        assert!(!notes.backs(&deposit_submission(40, 63, 900), &[7; 32], 1));
        // A call note cannot carry one (it would mint oracle cash).
        assert!(!allowed(&Body::Oracle(Call::HouseRevenue {
            product,
            amount: 1
        })));
    }

    #[test]
    fn cash_in_then_out_gives_ordered_payout_rows() {
        let roots = (0..4).map(feed::stand_in_root).collect();
        let mut cfg = Config::new(7, Scenario::Live, roots);
        cfg.market = 1;
        let g = feed::genesis(&cfg);
        let mut s = Service::new(&g).unwrap();
        let t = g.time + 10;
        let node = |calls: Vec<(Vec<Id>, Call)>| Entry::Oracle { time: t, calls };
        s.apply(&node(vec![(
            vec![account_id(3)],
            Call::CashIn { amount: 500 },
        )]))
        .unwrap();
        assert_eq!(s.lists.oracle_now().cash(&account_id(3)), 500);
        let rows = s
            .apply(&node(vec![
                (vec![account_id(3)], Call::CashOut { amount: 200 }),
                (vec![account_id(3)], Call::CashOut { amount: 301 }), // more than it has: refused
                (
                    vec![crate::feed::account("fetcher")],
                    Call::CashOut { amount: 1 },
                ), // no chain account
                (vec![account_id(3)], Call::CashOut { amount: 100 }),
            ]))
            .unwrap();
        let payouts: Vec<_> = rows.iter().filter(|r| r.op == OP_ORACLE_OUT).collect();
        assert_eq!(payouts.len(), 2);
        assert_eq!(
            (payouts[0].account, payouts[0].value, payouts[0].n),
            (3, 200, 200)
        );
        assert_eq!(
            (payouts[1].account, payouts[1].value, payouts[1].n),
            (3, 100, 300)
        );
        assert_eq!(s.lists.oracle_now().cash(&account_id(3)), 200);
        assert_eq!(s.lists.oracle_now().cash_moved(), (500, 300));
        // A payout row is emitted once: the next node gives none.
        let again = s
            .apply(&node(vec![(vec![account_id(3)], Call::Poke)]))
            .unwrap();
        assert!(again.iter().all(|r| r.op != OP_ORACLE_OUT));
        // Its import request names the payee and parses back to the same row.
        let req = crate::pipe::import_request(&[7; 32], payouts[0]);
        assert_eq!(crate::pipe::import_row(&req), Some(*payouts[0]));
    }
    #[test]
    fn a_pool_move_backs_exactly_its_from_pool_and_no_call_note_carries_one() {
        let mut notes = CallNotes::default();
        notes.pool_ins.insert(12, (5, 300));
        assert!(notes.backs(&pool_submission(12, 5, 300), &[7; 32], 1));
        // Another amount, account or pool position: not backed. Nor a chain-stamped or unstamped one.
        assert!(!notes.backs(&pool_submission(12, 5, 301), &[7; 32], 1));
        assert!(!notes.backs(&pool_submission(12, 6, 300), &[7; 32], 1));
        assert!(!notes.backs(&pool_submission(13, 5, 300), &[7; 32], 1));
        for stamp in [USER_STAMP | 12, 12, POOL_STAMP | 12] {
            let s = Submission::Stake {
                stamp,
                signer: account_id(5),
                event: Event::FromPool { amount: 300 },
            };
            assert!(!notes.backs(&s, &[7; 32], 1), "{stamp:x}");
        }
        // A deposit at chain position 12 does not back the pool's move 12, nor the other way round.
        let mut chain_only = CallNotes::default();
        chain_only.deposits.insert(12, (5, 300));
        assert!(!chain_only.backs(&pool_submission(12, 5, 300), &[7; 32], 1));
        assert!(!notes.backs(&deposit_submission(12, 5, 300), &[7; 32], 1));
        // A call note cannot carry a FromPool (it would mint AMBA); ToPool is a user's call.
        assert!(!allowed(&Body::Stake(Event::FromPool { amount: 1 })));
        assert!(allowed(&Body::Stake(Event::ToPool { amount: 1 })));
        let r = UserRequest {
            version: VERSION,
            chain: [7; 32],
            market: 1,
            account: 5,
            body: Body::Stake(Event::FromPool { amount: 300 }),
        };
        let mut noted = CallNotes::default();
        let d = request_digest(&r.to_bytes());
        for (i, p) in call_pieces(&r.chain, 1, 5, 9, 0, &d, &mut |_| vec![0; 64])
            .iter()
            .enumerate()
        {
            noted.piece(i as u64, &crate::pipe::parse(p).unwrap());
        }
        assert!(!noted.backs(&submission(3, &r), &r.chain, 1));
    }

    /// Pool AMBA in a chain's staking list backs a user's own source like any AMBA, and the rest goes back.
    #[test]
    fn pool_amba_is_staked_pointed_and_posts_a_head_then_goes_back() {
        use crate::stake::Target;
        use sha2::{Digest as _, Sha256};
        let roots = (0..4).map(feed::stand_in_root).collect();
        let mut cfg = Config::new(7, Scenario::Live, roots);
        cfg.market = 1;
        let g = feed::genesis(&cfg);
        let mut s = Service::new(&g).unwrap();
        let t = g.time + 10;
        let user = account_id(21);
        let amount = 100_000 * 1_000_000_000; // 100,000 AMBA in atoms
        let before = s.lists.stake_now().total().unwrap();
        s.apply(&Entry::Stake {
            events: vec![(user, Event::FromPool { amount: amount + 5 })],
        })
        .unwrap();
        assert_eq!(s.lists.stake_now().amba(&user), amount + 5);
        let spec_bytes = b"RAMX: account 21's source, backed by bridged AMBA (test)".to_vec();
        let spec: [u8; 32] = Sha256::digest(&spec_bytes).into();
        let product = cfg.product;
        let head = s.lists.oracle_now().board(&product).unwrap().head_count;
        let source = crate::Source {
            product,
            head,
            spec,
        };
        s.apply(&Entry::Stake {
            events: vec![
                (user, Event::Stake { amount }),
                (
                    user,
                    Event::Point {
                        target: Target::Source(source),
                        amount,
                    },
                ),
            ],
        })
        .unwrap();
        s.apply(&Entry::Oracle {
            time: t,
            calls: vec![
                (
                    vec![user],
                    Call::Seal {
                        kind: 2,
                        bytes: spec_bytes,
                    },
                ),
                (
                    vec![user],
                    Call::PostHead {
                        product,
                        expected_head: head,
                        component: 0,
                        access_class: 0,
                        amount,
                        spec,
                        name: "account 21 source".into(),
                    },
                ),
            ],
        })
        .unwrap();
        let h = s.lists.oracle_now().head(&product, head).expect("posted");
        assert_eq!((h.proposer, h.delegation), (user, amount));
        // The 5 atoms not staked go back to the pool: a payout, n = 5; the list's AMBA is the genesis's plus 100,000.
        s.apply(&Entry::Stake {
            events: vec![(user, Event::ToPool { amount: 5 })],
        })
        .unwrap();
        let st = s.lists.stake_now();
        assert_eq!(st.amba(&user), 0);
        assert_eq!(st.pool_moved(), (amount + 5, 5));
        assert_eq!(
            st.pool_payouts().last().map(|p| (p.account, p.amount, p.n)),
            Some((21, 5, 5))
        );
        assert_eq!(st.total().unwrap(), before + amount);
    }
}
