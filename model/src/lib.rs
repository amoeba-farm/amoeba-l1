//! The CPU reference model of the Amoeba L1's staking list and oracle list
//! (`tensor/release/docs/oracle.md`).
//!
//! This states the rules and tests them. It is a reference to check a later
//! implementation against. It is not an execution path: no validator runs
//! it, it takes no network input, and nothing falls back to it.
//!
//! - [`time`]: the time a node carries (specification §2).
//! - [`stake`]: the staking list (§3): AMBA and where each account points it.
//! - [`oracle`]: the oracle list (§4): Heads, re-hosted.
//! - [`settle`]: settling a market on the oracle list's value: the rulebook
//!   a later kernel must match, and its test vectors.
//! - [`levels`]: a market's state root with chunked price levels (format B,
//!   label v3; `tensor/release/docs/state-commitments.md`).
//! - [`collateral`]: the funded ledger of a market: the collateral check
//!   on every order, settlement paying out of collateral, deposits and
//!   withdrawals (`tensor/release/docs/markets.md`), and its vectors.
//! - [`credit`]: the stake pool that backs the house maker's credit
//!   (`tensor/release/docs/markets.md`, "Credit"): the staking list's
//!   `Target::Vault`, pledged, as its own rulebook, and the credit lines
//!   it sends each market's card.
//! - [`unified`]: the unified engine (one row an account, every market a
//!   section; the unified contract), the
//!   rulebook its engine core is checked against, and its hand vectors.
//! - [`user`]: users' own oracle and staking calls on the L1: the call note a
//!   user's session signs, and the rule that a batch takes only backed calls.
//! - [`lists`]: both lists by position, and how an event of one reads the
//!   other at a position it names (§2, §5).
//! - The two lists read each other only through [`StakeView`] and
//!   [`OracleView`], at a position the reading event names (§5). Everything
//!   read across is a total that only grows, so an old position can make an
//!   event do less and can never count anything twice.

pub mod board;
pub mod collateral;
pub mod credit;
pub mod feed;
pub mod intake;
pub mod levels;
pub mod lists;
pub mod oracle;
pub mod order;
pub mod pipe;
pub mod reference;
pub mod service;
pub mod settle;
pub mod stake;
pub mod time;
pub mod unified;
pub mod user;
pub mod user_json;
pub mod validators;
pub mod vote;

use borsh::{BorshDeserialize, BorshSerialize};

/// An account on the chain. How it derives from the account's Falcon root is
/// not modelled.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    BorshSerialize,
    BorshDeserialize,
)]
pub struct Id(pub [u8; 32]);

/// An oracle source as the staking list names it: its board, its number on
/// that board and its specification (paper §6.4: "a specification of what to
/// observe rather than a URL"). Stake pointed at a number under another
/// specification is never admitted as backing for the source that holds the
/// number.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    BorshSerialize,
    BorshDeserialize,
)]
pub struct Source {
    pub product: [u8; 32],
    pub head: u32,
    pub spec: [u8; 32],
}

/// What the oracle list has done with one account's stake pointed at one
/// source. Each total only grows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Backing {
    /// Stake the oracle list has taken as backing (or bounced), ever.
    pub admitted: u64,
    /// Of that, stake its cooldown and escrow have freed, or it bounced.
    pub released: u64,
    /// Of that, stake a lost challenge slashed. Held, never paid out.
    pub slashed: u64,
    /// Of that, proposer's stake taken to pay winning challengers.
    pub taken: u64,
}

/// What the oracle list reads of the staking list, at the position its event
/// names.
pub trait StakeView {
    /// AMBA `owner` has pointed at `source`, ever.
    fn pointed(&self, owner: &Id, source: &Source) -> u64;
    /// Every account's staked AMBA there: what a stake vote opened at that
    /// position counts (`vote`). None by default.
    fn snapshot(&self) -> vote::Snapshot {
        vote::Snapshot::default()
    }
    /// AMBA `owner` has sent from the staking list into the oracle's AMBA
    /// ledger ([`stake::Event::DepositOracle`]), ever: what an AMBA board's
    /// bonds and funding are paid from. None by default.
    fn oracle_sent(&self, _owner: &Id) -> u64 {
        0
    }
}

/// What the staking list reads of the oracle list, at the position its event
/// names.
pub trait OracleView {
    /// What the oracle list has done with `owner`'s stake pointed at
    /// `source` (all zero when it has done nothing).
    fn backing(&self, owner: &Id, source: &Source) -> Backing;
    /// AMBA the oracle list has awarded `account` as a winning challenger,
    /// ever.
    fn awarded(&self, account: &Id) -> u64;
    /// AMBA the oracle list has paid `owner` back out of its AMBA ledger
    /// ([`oracle::Call::WithdrawAmba`]), ever: what the staking list credits
    /// by [`stake::Event::CollectOracle`]. None by default.
    fn amba_returned(&self, _owner: &Id) -> u64 {
        0
    }
}

/// Why an event was rejected. A rejected event changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for Error {}

pub type Res<T> = Result<T, Error>;

pub(crate) fn add(a: u64, b: u64) -> Res<u64> {
    a.checked_add(b).ok_or(Error("overflow"))
}

pub(crate) fn sub(a: u64, b: u64) -> Res<u64> {
    a.checked_sub(b).ok_or(Error("underflow"))
}
