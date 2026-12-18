//! The stake pool that backs the house maker's credit on the L1
//! (`tensor/release/docs/markets.md`, "Credit"): the
//! staking list's [`crate::stake::Target::Vault`], pledged, stated as its own
//! rulebook with its own AMBA ledger. Solana's rules
//! (the Solana futures program's staked-AMBA maker credit) with §0's
//! utilization as the defaults ([`Params::SOLANA`]).
//!
//! - [`Pool`]: genesis, [`Pool::apply`] for one event of the pool's log, and
//!   the views: the price average and its freshness, the capacity, each
//!   market's target line, what is lent, the shares, every account's free
//!   AMBA and position, the set-asides and what each exit paid.
//! - [`Lines`]: when a market's line goes to its card (§3.4): at start, then
//!   whenever its target moves by more than 1% of the last line sent or
//!   falls to 0; `n` counts per market from 1.
//! - [`parse_line`] / [`LogLine::text`]: the pool log's text form (§4.1).
//! - [`Replay`]: the log through the pool and the lines to ring rows, a
//!   refusal record and the status JSON, as `tensor-credit-svc` runs it.
//! - The spot house (the unified contract,
//!   section 21): an
//!   [`Event::House`] line names a spot section of a unified chain as a pool
//!   market (listed with expiry `u64::MAX`: spot never expires), its house
//!   account (the market maker's row) and the target rule's settings. That
//!   market's lines go out as `HOUSE_LINE` rows ([`OP_HOUSE_LINE`], the house
//!   in `account`) instead of `CREDIT` rows, so its line is the equal share
//!   of the capacity as any market's and counts in what is lent; and every
//!   price sample the pool applies becomes a `HOUSE_TARGET` row
//!   ([`OP_HOUSE_TARGET`]) for each house market: `n` the samples counted,
//!   `value` the price, `account` step_bps, `price` band_bps, `nonce` the log
//!   line's time, `r1` window_s. Every validator's service derives the same
//!   rows from the same log. A log without the line has the same state, rows
//!   and fingerprint as before it existed.
//!
//! Arithmetic is exact (products in 128 or 256 bits) and rounds as §3 says:
//! the capacity, every share amount and every exit's AMBA down, a
//! shortfall's set-aside up. A refused event changes nothing.
//!
//! AMBA from the bridge's AMBA vault on Solana and back
//! (`tensor/release/docs/bridge.md`, section 5.2): [`Event::Carryover`] (the
//! staked part of the carryover claims, minted and staked at once),
//! [`Event::BridgeAmba`] (an account's bridge AMBA cash into its free balance)
//! and [`Event::WithdrawAmba`] (free AMBA back to its bridge AMBA cash). Each
//! id's [`Flow`] counts what came in and what went out; what goes out never
//! passes what came in. A log without these events has the same state, rows
//! and fingerprint as before they existed.
//!
//! AMBA deposited on Solana into the pool ([`Event::DepositAmba`], the
//! validators' bridge mode, where there is no gateway bridge cash): the free
//! part of the id's own AMBA ledger (`deposited - staked` of
//! `Ledger[AMBA][id]`, the id being its pool recipient) as the gateway read it,
//! into its free AMBA, as a total that only grows. It counts as come in for
//! [`Event::WithdrawAmba`]. A log without it has the same state, rows and
//! fingerprint as before it existed.
//!
//! AMBA to a market chain's staking list and back (the oracle's AMBA: it backs
//! oracle sources there, staked into the oracle itself, not into this pool):
//! [`Event::OracleIn`] (signed by the id: free AMBA leaves the pool for that
//! chain's staking list, where every validator's oracle service credits it,
//! [`PoolFeed`]) and [`Event::OracleOut`] (the list's AMBA payout, back to free
//! AMBA). Per market chain, what comes back never passes what went there, and
//! each payout's running total is the next one's. Staked shares reach a list
//! only through the pool's own unstake (its timer) to free AMBA. A log without
//! these events has the same state, rows and fingerprint as before they existed.
//!
//! **Ordering is not agreed by anything yet** (§1): the log comes from the
//! gateway's test sequencer. Four services given one log derive the same
//! rows and the same fingerprint.
use std::collections::BTreeMap;
use std::fmt::Write as _;

use borsh::BorshSerialize;

use crate::order::{hex, sha256, Digest32};
use crate::service::Row;
use crate::{add, sub, Error, Id, Res};

/// The credit import's op in the settle ring's namespace (§2.2): 3 close,
/// 4 settle, 5 oracle price, 6 list, 7 credit.
pub const OP_CREDIT: u8 = 7;
/// The spot house's imports (unified contract 21.3): its line and its
/// target.
pub const OP_HOUSE_LINE: u8 = 40;
pub const OP_HOUSE_TARGET: u8 = 41;
/// No credit owner (a unified LIST's `CREDIT_NONE`): never a house.
pub const CREDIT_NONE: u32 = u32::MAX;
/// A price is USDC atoms per whole AMBA times this (Solana's `PRICE_SCALE`).
pub const PRICE_SCALE: u128 = 1_000_000;
/// AMBA atoms in one AMBA (9 decimals).
pub const AMBA_ATOMS: u128 = 1_000_000_000;
pub const BPS: u128 = 10_000;
/// The capacity's divisor: `active_amba * avg * rate_bps` over this is USDC
/// atoms (§3.4).
const CAPACITY_DIV: u128 = AMBA_ATOMS * PRICE_SCALE * BPS;

/// The pool's genesis parameters (§3.1). A variant of the pool is another
/// genesis, not other code (§0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
pub struct Params {
    /// Share of the active AMBA's value counted as capacity.
    pub rate_bps: u64,
    /// The price average's window `W` (§3.3).
    pub twap_secs: u64,
    /// A price older than this gives no capacity; with `first_hour`, also
    /// how long the prices run before the pool lends.
    pub max_price_age: u64,
    pub first_hour: bool,
    /// No new credit from this long before a market's expiry; unstaking
    /// waits from then until the market settles.
    pub expiry_window: u64,
    /// The unstake timer.
    pub unbond_secs: u64,
    /// The test price and test AMBA events are accepted. Never on a real
    /// chain.
    pub test_price: bool,
    /// The price feed's samples (`price ... source=meteora`: the Meteora
    /// AMBA/SOL pool times Pyth's SOL/USD, read from Solana mainnet by the
    /// gateway's feeder) are accepted. Not in the derived Borsh form: the
    /// fingerprint carries it only when set, so a log without it keeps its
    /// fingerprint.
    #[borsh_skip]
    pub price_feed: bool,
}

impl Params {
    /// §0: the Solana program's utilization (100% rate, 1 h average and
    /// freshness, the first hour, a day's window, 7 days to unstake), no test
    /// events.
    pub const SOLANA: Params = Params {
        rate_bps: 10_000,
        twap_secs: 3_600,
        max_price_age: 3_600,
        first_hour: true,
        expiry_window: 86_400,
        unbond_secs: 604_800,
        test_price: false,
        price_feed: false,
    };
}

/// Everything the pool starts from (§3.1): the parameters, the markets as
/// `(market, expiry_s)` and test AMBA balances.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Genesis {
    pub params: Params,
    pub markets: Vec<(u32, u64)>,
    pub balances: Vec<(Id, u64)>,
    /// The carryover's staked entries (by decision of 3 Dec 2026, unclaimed
    /// stake counts as staked from genesis): `(Solana
    /// owner, staked atoms, unbond_ts)`, each staked at genesis under the
    /// owner's placeholder id ([`placeholder`]), unbonding from `unbond_ts`
    /// when it is above 0, until a claim moves it to an L1 account.
    pub stakes: Vec<([u8; 32], u64, u64)>,
}

/// The id a carryover owner's stake sits under until it is claimed:
/// `sha256("amoeba/carryover/owner/v1" || owner)`. No account's root key
/// hashes to it, so nobody can sign for it.
pub fn placeholder(owner: &[u8; 32]) -> Id {
    let mut bytes = b"amoeba/carryover/owner/v1".to_vec();
    bytes.extend_from_slice(owner);
    Id(sha256(&bytes))
}

/// What one id brought into the pool's ledger from the bridge's AMBA vault,
/// and what it took back out (carryover §4). All three only grow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, BorshSerialize)]
pub struct Flow {
    /// The staked part of its carryover claims: the Solana
    /// `Ledger[AMBA][id].staked` as last credited.
    pub carried: u64,
    /// Its bridge AMBA cash moved in (its moved-in total).
    pub bridged: u64,
    /// AMBA withdrawn back to its bridge AMBA cash.
    pub out: u64,
}

impl Flow {
    /// What came in, in all.
    pub fn came_in(&self) -> u128 {
        u128::from(self.carried) + u128::from(self.bridged)
    }
}

/// AMBA between the pool and a market chain's staking list (or one id's, over
/// every chain). Both only grow; `returned` never passes `sent` per chain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, BorshSerialize)]
pub struct OracleFlow {
    /// Free AMBA sent to the staking list ([`Event::OracleIn`]).
    pub sent: u64,
    /// AMBA the staking list paid back ([`Event::OracleOut`]).
    pub returned: u64,
}

/// One event of the pool's log (§3.2, §3.5, §3.6). The signer of the
/// staking events is `id`; the chain's outcomes are anyone's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// `amount` of `id`'s free AMBA into the pool.
    Stake { id: Id, amount: u64 },
    /// `shares` of `id`'s active shares (`None`: all of them, the log's
    /// `max`) start unbonding; the timer restarts for all of its unbonding
    /// shares.
    StartUnstake { id: Id, shares: Option<u128> },
    /// `id`'s unbonding shares are active again.
    CancelUnstake { id: Id },
    /// Pays `id`'s unbonding shares' AMBA, or waits (a refusal).
    Unstake { id: Id },
    /// TEST: a price sample (USDC atoms per AMBA times [`PRICE_SCALE`]).
    Price { price: u64 },
    /// TEST: AMBA into `id`'s free balance (the faucet's twin).
    TestAmba { id: Id, amount: u64 },
    /// A credit import's committed outcome: the market's line is now `lent`.
    Lent {
        market: u32,
        lent: u64,
        position: u64,
    },
    /// A settlement's committed outcome: shortfall `d`, the others' payouts
    /// `r`.
    Settled {
        market: u32,
        d: u64,
        r: u64,
        position: u64,
    },
    /// A committed withdraw in a short-settled market with recovery `x`.
    Exit {
        market: u32,
        id: Id,
        x: u64,
        position: u64,
    },
    /// Anyone's, from the Solana read (carryover §4): the staked part of the
    /// carryover claims to `id`, `Ledger[AMBA][id].staked`, is `total` (only
    /// grows; the rest of a claim is bridge AMBA cash). `total - carried[id]`
    /// is minted and staked at once, shares as [`Event::Stake`]; with
    /// `unbond_ts > 0` those shares are unbonding from `unbond_ts` (the Solana
    /// unstake's start). A total at or below `carried[id]` adds nothing (a
    /// refusal). `slot` is the Solana slot it was read at (the record only).
    /// With `owner`, the claim's Solana owner: if the genesis staked that
    /// owner's entry, its placeholder's shares (and its carried total) move to
    /// `id` instead of new ones being minted, keeping their timer; the
    /// increment must equal the entry's stake.
    Carryover {
        id: Id,
        total: u64,
        unbond_ts: u64,
        slot: u64,
        owner: Option<[u8; 32]>,
    },
    /// A price sample from the gateway's feeder (`price price=... source=meteora
    /// slot=...`): accepted only with the genesis flag `price_feed`. `slot` is
    /// the Solana slot it was read at (the record only).
    FeedPrice { price: u64, slot: u64 },
    /// Signed by `id` (carryover §4): its bridge AMBA cash moved in, as a total
    /// (only grows); `total - bridged[id]` into its free AMBA. A total at or
    /// below `bridged[id]` adds nothing (a refusal).
    BridgeAmba { id: Id, total: u64 },
    /// The gateway's, read from Solana (validators' bridge mode): the free part
    /// of `Ledger[AMBA][id]` (`deposited - staked`: the owner's own deposits to
    /// its pool recipient, and its carryover claims' rewards) is `total` (only
    /// grows); `total - deposited[id]` into its free AMBA. A total at or below
    /// `deposited[id]` adds nothing (a refusal). `slot`: the Solana slot it was
    /// read at (the record only). Not signed: like a carryover line, it is the
    /// gateway's reading of Solana; the validators check what leaves against
    /// their own reading (`driver/pool_exits.py`).
    DepositAmba { id: Id, total: u64, slot: u64 },
    /// Signed by `id` (carryover §4): `amount` of its free AMBA goes back to
    /// its bridge AMBA cash. A `destination` other than all zero bytes asks
    /// the gateway to withdraw it from there to that Solana token account (the
    /// bridge's own withdrawal and release; the pool does nothing with it).
    /// Refused beyond its free AMBA, or beyond what came in (carried and
    /// bridged) less what went out.
    WithdrawAmba {
        id: Id,
        amount: u64,
        destination: [u8; 32],
    },
    /// Signed by `id`: `amount` of its free AMBA goes to market `market`'s
    /// staking list on chain `chain`, for that chain's account `account`
    /// (`user::account_id`). Refused beyond its free AMBA, for a market the
    /// pool does not have, or when that (market, chain, account) moved AMBA
    /// for another id before. Every validator's oracle service of that chain
    /// reads the applied line and credits the account's staking-list AMBA
    /// ([`PoolFeed`], `user::pool_submission`).
    OracleIn {
        id: Id,
        market: u32,
        chain: [u8; 32],
        account: u32,
        amount: u64,
    },
    /// Anyone's (the gateway's, once every validator's oracle service of the
    /// chain shows it): the staking list of market `market` on chain `chain`
    /// paid `amount` of `account`'s AMBA back (`stake::Event::ToPool`), its
    /// payouts' running total now `n`. Into `id`'s free AMBA. Refused unless
    /// `n` is the chain's last total plus `amount`, if `n` passes what the pool
    /// sent that chain's list, or when that (market, chain, account) moved
    /// AMBA for another id.
    OracleOut {
        id: Id,
        market: u32,
        chain: [u8; 32],
        account: u32,
        n: u64,
        amount: u64,
    },
    /// Anyone's (the gateway's, for the operator's new market): market
    /// `market`, expiring at `expiry`, joins the pool after its genesis (the
    /// next quarter's contract is a market chain of its own:
    /// `docs/markets.md`). From this line it is in
    /// the equal split of the open markets as any genesis market. Refused for
    /// a market the pool has (a settled one stays, with its record) or an
    /// expiry not after the line's time.
    List { market: u32, expiry: u64 },
    /// Anyone's (the gateway's): listed market `market` takes no share of the
    /// equal split before log time `at` (unix seconds), its quarter's start: a
    /// quarter's contract listed ahead of its quarter (its board opens at the
    /// listing, its trading with the quarter) lends nothing while it cannot
    /// trade, and the markets that trade keep the whole split. Its line goes
    /// to 0 meanwhile, as an expiring market's does. The last such line for a
    /// market counts. Refused for a market the pool does not have or one
    /// already settled.
    Opens { market: u32, at: u64 },
    /// The next contract on a settled market chain, held out of the split until `at`.
    Relists { market: u32, at: u64, expiry: u64 },
    /// Anyone's (the gateway's, the operator's setting): from this line the
    /// markets' lines together lend `bps` of the capacity, not all of it. The
    /// rest is headroom: an unstake pays only while the AMBA that stays backs
    /// what is lent, so with lines at the whole capacity a small dip in the
    /// price average (lines move only past 1%) holds every unstake back. The
    /// last such line counts. Refused outside 1 to 10,000.
    LineShare { bps: u64 },
    /// Anyone's (the gateway's, for the operator's market maker; unified
    /// contract 21.9): market `market`, a unified chain's spot section, has
    /// its house: `account` (the maker's row; never [`CREDIT_NONE`]), its
    /// target moving by at most `step_bps` of itself a `window_s` seconds
    /// toward each sample, its breaker at `band_bps`. The market joins the
    /// pool with expiry `u64::MAX` if it is not there (a spot section never
    /// expires, so it is in the equal split while the price lends). A later
    /// line changes the settings for the samples after it, and sends the
    /// market's line again (its next `n`, at its target): the chain holds a
    /// house's line down while its breaker holds (contract 21.3), and a line
    /// otherwise goes out only on a 1% move, so the gateway restates the
    /// house once the breaker releases with the line below its target. Refused for a
    /// market the pool has with another expiry, another account than the
    /// market's house, a window of 0 or past `u32::MAX`, or a settled market.
    House {
        market: u32,
        account: u32,
        step_bps: u32,
        window_s: u64,
        band_bps: u32,
    },
}

/// A spot section's house (unified contract 21; [`Event::House`]): its
/// account, the target rule's settings, and the price samples counted since
/// its first line (the next `HOUSE_TARGET` row's `n` is one more).
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
pub struct House {
    pub account: u32,
    pub step_bps: u32,
    pub window_s: u64,
    pub band_bps: u32,
    pub samples: u64,
}

impl Event {
    /// The log's name for this kind of event.
    pub fn kind(&self) -> &'static str {
        match self {
            Event::Stake { .. } => "stake",
            Event::StartUnstake { .. } => "start_unstake",
            Event::CancelUnstake { .. } => "cancel_unstake",
            Event::Unstake { .. } => "unstake",
            Event::Price { .. } => "price",
            Event::TestAmba { .. } => "test_amba",
            Event::Lent { .. } => "lent",
            Event::Settled { .. } => "settled",
            Event::Exit { .. } => "exit",
            Event::Carryover { .. } => "carryover",
            Event::FeedPrice { .. } => "price",
            Event::BridgeAmba { .. } => "bridge_amba",
            Event::DepositAmba { .. } => "deposit_amba",
            Event::WithdrawAmba { .. } => "withdraw_amba",
            Event::OracleIn { .. } => "oracle_in",
            Event::OracleOut { .. } => "oracle_out",
            Event::List { .. } => "list",
            Event::Opens { .. } => "opens",
            Event::Relists { .. } => "relists",
            Event::LineShare { .. } => "line_share",
            Event::House { .. } => "house",
        }
    }
}

/// One staker's position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, BorshSerialize)]
pub struct Position {
    /// All its shares, unbonding included.
    pub shares: u128,
    /// Of those, the ones unbonding: they back no new capacity and still
    /// bear shortfalls.
    pub unbonding: u128,
    /// When its timer started (its last `StartUnstake`); 0 with nothing
    /// unbonding.
    pub unbond_ts: u64,
}

/// A settlement that came up short, and its AMBA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
pub struct Shortfall {
    /// The settlement's chain position.
    pub position: u64,
    pub d: u64,
    pub r: u64,
    /// The AMBA set aside for the market's creditors; `None` while it waits
    /// for a fresh price.
    pub amba_d: Option<u64>,
    /// Of that, what no exit has taken yet.
    pub left: u64,
}

/// The pool's record of one market.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
pub struct Market {
    pub expiry: u64,
    /// The latest `L'` the chain reported (`Lent`); 0 once settled.
    pub lent: u64,
    /// That report's chain position.
    pub lent_position: Option<u64>,
    /// The pool lends here (Solana's `CREDIT_COUNTED`): from the first
    /// `Lent` above 0 until the market's settlement is done.
    pub counted: bool,
    pub settled: bool,
    pub shortfall: Option<Shortfall>,
    /// Position of the current contract's settlement, including a full payout.
    /// Committed separately once the chain is reused, to preserve legacy fingerprints.
    #[borsh_skip]
    settled_position: Option<u64>,
}

impl Market {
    fn listed(expiry: u64) -> Self {
        Self {
            expiry,
            lent: 0,
            lent_position: None,
            counted: false,
            settled: false,
            shortfall: None,
            settled_position: None,
        }
    }

    /// Settled, with any shortfall's AMBA set aside.
    pub fn settlement_done(&self) -> bool {
        self.settled && self.shortfall.is_none_or(|s| s.amba_d.is_some())
    }

    /// Whether this market keeps `Unstake` waiting (Solana `w1`,
    /// `holds_unstaking`): the pool lends here, and it is within
    /// `window` of expiry or past it, not settled.
    pub fn holds_unstaking(&self, window: u64, now: u64) -> bool {
        self.counted && !self.settlement_done() && now >= self.expiry.saturating_sub(window)
    }
}

/// One exit, by its market and chain position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
pub struct ExitPaid {
    pub id: Id,
    pub x: u64,
    /// The AMBA it paid; `None` while the market's set-aside waits for a
    /// fresh price (it is paid then).
    pub paid: Option<u64>,
}

/// The price samples (§3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
pub struct Price {
    pub first_ts: u64,
    /// The last sample and its time.
    pub last: u64,
    pub last_ts: u64,
    /// The average at `last_ts`, where it starts toward `last`.
    pub start: u64,
}

impl Price {
    /// The average at `now` (Solana `twap_at`): linear from `start` toward
    /// `last` over `w` seconds, the step rounded toward zero.
    pub fn average(&self, now: u64, w: u64) -> u64 {
        let dt = now.saturating_sub(self.last_ts);
        if w == 0 || dt >= w {
            return self.last;
        }
        let (a, x) = (self.start, self.last);
        let step = |d: u64| (u128::from(d) * u128::from(dt) / u128::from(w)) as u64;
        if x >= a {
            a + step(x - a)
        } else {
            a - step(a - x)
        }
    }
}

/// Queued shortfalls and exits stay bound to their contract across a relist.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
struct Settlement {
    market: u32,
    // Legacy queues serialized just the market. Relisted pools also hash these positions.
    #[borsh_skip]
    position: u64,
}

/// The stake pool (§3).
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize)]
pub struct Pool {
    params: Params,
    markets: BTreeMap<u32, Market>,
    /// Free AMBA: the pool's own ledger.
    free: BTreeMap<Id, u64>,
    positions: BTreeMap<Id, Position>,
    /// AMBA in the pool (active and unbonding shares').
    amba: u64,
    shares: u128,
    unbonding: u128,
    /// The share epoch: each wipe-out's next stake starts one.
    epoch: u64,
    price: Option<Price>,
    /// Shortfalls waiting for a fresh price, in log order.
    waiting_settle: Vec<Settlement>,
    exits: BTreeMap<(u32, u64), ExitPaid>,
    /// Exits waiting for their market's set-aside, in log order.
    waiting_exits: Vec<(Settlement, u64)>,
    /// All AMBA ever created: the genesis balances and test AMBA.
    minted: u64,
    /// The last log position applied and its time (refused or not).
    pos: u64,
    now: u64,
    /// AMBA from the bridge's AMBA vault and back, per id (carryover §4).
    /// Not in the derived Borsh form: [`Replay::fingerprint`] appends it only
    /// when an id has one, so a log without these events has the fingerprint
    /// it had before they existed.
    #[borsh_skip]
    flows: BTreeMap<Id, Flow>,
    /// AMBA each id deposited on Solana into the pool ([`Event::DepositAmba`]):
    /// its ledger's free part as last credited. In the fingerprint only when
    /// there is some.
    #[borsh_skip]
    deposited: BTreeMap<Id, u64>,
    /// The genesis's carryover owners: owner -> (placeholder id, moved to a
    /// claimant yet). In the fingerprint only when there are some.
    #[borsh_skip]
    owners: BTreeMap<[u8; 32], (Id, bool)>,
    /// AMBA to and from each (market, chain)'s staking list. In the
    /// fingerprint only when there is some.
    #[borsh_skip]
    oracle: BTreeMap<(u32, [u8; 32]), OracleFlow>,
    /// The id each (market, chain, account) moves AMBA for: the first move's.
    #[borsh_skip]
    oracle_ids: BTreeMap<(u32, [u8; 32], u32), Id>,
    /// Each id's AMBA to and from staking lists, over every chain.
    #[borsh_skip]
    oracle_by_id: BTreeMap<Id, OracleFlow>,
    /// Each held market's opening time ([`Event::Opens`]). In the fingerprint
    /// only when there is one.
    #[borsh_skip]
    opens: BTreeMap<u32, u64>,
    /// Prior contracts by market and settlement position. Their reserved AMBA still backs
    /// exits from those settlements, even after another contract starts on the chain.
    #[borsh_skip]
    past: BTreeMap<(u32, u64), Market>,
    /// The spot houses by market ([`Event::House`]). In the fingerprint only
    /// when there is one.
    #[borsh_skip]
    houses: BTreeMap<u32, House>,
    /// The share of the capacity the lines lend ([`Event::LineShare`]); `None`
    /// is all of it. In the fingerprint only once set.
    #[borsh_skip]
    line_bps: Option<u64>,
}

/// `floor(a * b / c)` with the product in 256 bits; `None` when `c` is 0 or
/// the quotient passes `u128`.
pub fn mul_div(a: u128, b: u128, c: u128) -> Option<u128> {
    if c == 0 {
        return None;
    }
    const LO: u128 = u64::MAX as u128;
    let (a1, a0) = (a >> 64, a & LO);
    let (b1, b0) = (b >> 64, b & LO);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & LO) + (p10 & LO);
    let lo = (p00 & LO) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    if hi == 0 {
        return Some(lo / c);
    }
    if hi >= c {
        return None;
    }
    // Long division of (hi, lo) by c, one bit at a time; r < c throughout.
    let (mut r, mut q) = (hi, 0u128);
    for i in (0..128).rev() {
        let carry = r >> 127;
        r = (r << 1) | ((lo >> i) & 1);
        q <<= 1;
        if carry == 1 || r >= c {
            r = r.wrapping_sub(c);
            q |= 1;
        }
    }
    Some(q)
}

fn nonzero(amount: u64) -> Res<()> {
    if amount == 0 {
        return Err(Error("nothing to move"));
    }
    Ok(())
}

fn give(to: &mut BTreeMap<Id, u64>, id: Id, amount: u64) -> Res<()> {
    let have = to.entry(id).or_default();
    *have = add(*have, amount)?;
    Ok(())
}

impl Pool {
    /// The pool at genesis (log position `pos`, time `time`).
    pub fn genesis(pos: u64, time: u64, g: &Genesis) -> Res<Self> {
        let mut pool = Pool {
            params: g.params,
            markets: BTreeMap::new(),
            free: BTreeMap::new(),
            positions: BTreeMap::new(),
            amba: 0,
            shares: 0,
            unbonding: 0,
            epoch: 0,
            price: None,
            waiting_settle: Vec::new(),
            exits: BTreeMap::new(),
            waiting_exits: Vec::new(),
            minted: 0,
            pos,
            now: time,
            flows: BTreeMap::new(),
            deposited: BTreeMap::new(),
            owners: BTreeMap::new(),
            oracle: BTreeMap::new(),
            oracle_ids: BTreeMap::new(),
            oracle_by_id: BTreeMap::new(),
            opens: BTreeMap::new(),
            past: BTreeMap::new(),
            houses: BTreeMap::new(),
            line_bps: None,
        };
        for &(market, expiry) in &g.markets {
            let m = Market::listed(expiry);
            if pool.markets.insert(market, m).is_some() {
                return Err(Error("a market twice in the genesis"));
            }
        }
        for &(owner, staked, unbond_ts) in &g.stakes {
            let id = placeholder(&owner);
            if pool.owners.insert(owner, (id, false)).is_some() {
                return Err(Error("a carryover owner twice in the genesis"));
            }
            pool.carry(id, staked, unbond_ts)?;
        }
        for &(id, amount) in &g.balances {
            give(&mut pool.free, id, amount)?;
            pool.minted = add(pool.minted, amount)?;
        }
        Ok(pool)
    }

    /// Applies the event at log position `pos` (the last one's plus 1) and
    /// time `time` (never earlier). The position and time advance even when
    /// the event is refused; a refused event changes nothing else. A
    /// position out of order or a time going back is refused and moves
    /// nothing.
    pub fn apply(&mut self, pos: u64, time: u64, event: &Event) -> Res<()> {
        if self.pos.checked_add(1) != Some(pos) {
            return Err(Error("log position out of order"));
        }
        if time < self.now {
            return Err(Error("log time went back"));
        }
        self.pos = pos;
        self.now = time;
        let mut next = self.clone();
        next.run(event)?;
        *self = next;
        Ok(())
    }

    fn run(&mut self, event: &Event) -> Res<()> {
        match *event {
            Event::TestAmba { id, amount } => {
                if !self.params.test_price {
                    return Err(Error("test events are not accepted on this chain"));
                }
                nonzero(amount)?;
                self.minted = add(self.minted, amount)?;
                give(&mut self.free, id, amount)
            }
            Event::Price { price } | Event::FeedPrice { price, .. } => {
                if matches!(event, Event::Price { .. }) && !self.params.test_price {
                    return Err(Error("test events are not accepted on this chain"));
                }
                if matches!(event, Event::FeedPrice { .. }) && !self.params.price_feed {
                    return Err(Error("this chain takes no price feed"));
                }
                if price == 0 {
                    return Err(Error("a price must be above 0"));
                }
                self.post(price);
                // Every house's HOUSE_TARGET row for this sample (Replay).
                for h in self.houses.values_mut() {
                    h.samples += 1;
                }
                // A shortfall that waited for a fresh price is set aside now.
                for settlement in std::mem::take(&mut self.waiting_settle) {
                    self.set_aside(settlement)?;
                }
                Ok(())
            }
            Event::Stake { id, amount } => self.stake(id, amount),
            Event::StartUnstake { id, shares } => {
                let now = self.now;
                let p = self
                    .positions
                    .get_mut(&id)
                    .ok_or(Error("no active shares"))?;
                let active = p.shares - p.unbonding;
                let added = shares.map_or(active, |s| s.min(active));
                if added == 0 {
                    return Err(Error("no active shares"));
                }
                p.unbonding += added;
                p.unbond_ts = now;
                self.unbonding += added;
                Ok(())
            }
            Event::CancelUnstake { id } => {
                let p = self
                    .positions
                    .get_mut(&id)
                    .filter(|p| p.unbonding > 0)
                    .ok_or(Error("nothing unbonding"))?;
                self.unbonding -= p.unbonding;
                p.unbonding = 0;
                p.unbond_ts = 0;
                Ok(())
            }
            Event::Unstake { id } => self.unstake(id),
            Event::List { market, expiry } => {
                if self.markets.contains_key(&market) {
                    return Err(Error("the pool has this market"));
                }
                if expiry <= self.now {
                    return Err(Error("a listed market expires after its listing"));
                }
                self.markets.insert(market, Market::listed(expiry));
                Ok(())
            }
            Event::Relists { market, at, expiry } => {
                let m = *self.market(market)?;
                let position = m
                    .settled_position
                    .ok_or(Error("the market has not settled"))?;
                if at < self.now || expiry <= at || expiry <= m.expiry {
                    return Err(Error("invalid relisting times"));
                }
                self.past.insert((market, position), m);
                self.markets.insert(market, Market::listed(expiry));
                self.opens.insert(market, at);
                Ok(())
            }
            Event::House {
                market,
                account,
                step_bps,
                window_s,
                band_bps,
            } => {
                if account == CREDIT_NONE {
                    return Err(Error("a house is an account"));
                }
                if window_s == 0 || window_s > u64::from(u32::MAX) {
                    return Err(Error("a house's window is 1 to 2^32 - 1 seconds"));
                }
                match self.markets.get(&market) {
                    Some(m) if m.expiry != u64::MAX => {
                        return Err(Error(
                            "a house's market is a spot section (it never expires)",
                        ))
                    }
                    Some(m) if m.settled => return Err(Error("the market is settled")),
                    Some(_) => {}
                    None => {
                        self.markets.insert(market, Market::listed(u64::MAX));
                    }
                }
                let samples = match self.houses.get(&market) {
                    Some(h) if h.account != account => {
                        return Err(Error("the market has another house"))
                    }
                    Some(h) => h.samples,
                    None => 0,
                };
                self.houses.insert(
                    market,
                    House {
                        account,
                        step_bps,
                        window_s,
                        band_bps,
                        samples,
                    },
                );
                Ok(())
            }
            Event::LineShare { bps } => {
                if !(1..=BPS as u64).contains(&bps) {
                    return Err(Error("the line share is 1 to 10000 bps"));
                }
                self.line_bps = Some(bps);
                Ok(())
            }
            Event::Opens { market, at } => {
                match self.markets.get(&market) {
                    None => return Err(Error("the pool has no such market")),
                    Some(m) if m.settled => return Err(Error("the market is settled")),
                    Some(_) => {}
                }
                self.opens.insert(market, at);
                Ok(())
            }
            Event::Lent {
                market,
                lent,
                position,
            } => {
                self.check_new_outcome(market, position)?;
                let m = self.market_mut(market)?;
                if m.settled {
                    return Err(Error("the market has settled"));
                }
                if m.lent_position.is_some_and(|p| position <= p) {
                    return Err(Error("an outcome at or before one already read"));
                }
                m.lent = lent;
                m.lent_position = Some(position);
                m.counted |= lent > 0;
                Ok(())
            }
            Event::Settled {
                market,
                d,
                r,
                position,
            } => {
                let fresh = self.fresh();
                self.check_new_outcome(market, position)?;
                let m = self.market_mut(market)?;
                if m.settled {
                    return Err(Error("the market has settled already"));
                }
                m.settled = true;
                m.settled_position = Some(position);
                m.lent = 0;
                if d > 0 {
                    m.shortfall = Some(Shortfall {
                        position,
                        d,
                        r,
                        amba_d: None,
                        left: 0,
                    });
                    let settlement = Settlement { market, position };
                    if fresh {
                        self.set_aside(settlement)?;
                    } else {
                        self.waiting_settle.push(settlement);
                    }
                }
                Ok(())
            }
            Event::Carryover {
                id,
                total,
                unbond_ts,
                owner,
                ..
            } => match owner.and_then(|o| self.owners.get(&o).copied().map(|e| (o, e))) {
                Some((o, (p, moved))) => {
                    if moved {
                        return Err(Error("that owner's genesis stake moved already"));
                    }
                    self.claim_move(o, p, id, total)
                }
                None => self.carry(id, total, unbond_ts),
            },
            Event::BridgeAmba { id, total } => {
                let f = self.flows.get(&id).copied().unwrap_or_default();
                if total <= f.bridged {
                    return Err(Error("no new bridged AMBA (a resend or a lower total)"));
                }
                give(&mut self.free, id, total - f.bridged)?;
                self.flows.entry(id).or_default().bridged = total;
                Ok(())
            }
            Event::DepositAmba { id, total, .. } => {
                let had = self.deposited(&id);
                if total <= had {
                    return Err(Error("no new deposited AMBA (a resend or a lower total)"));
                }
                give(&mut self.free, id, total - had)?;
                self.deposited.insert(id, total);
                Ok(())
            }
            Event::WithdrawAmba { id, amount, .. } => {
                nonzero(amount)?;
                let have = self.free(&id);
                if amount > have {
                    return Err(Error("not that much free AMBA (unstake first)"));
                }
                let f = self.flows.get(&id).copied().unwrap_or_default();
                let came_in = f.came_in() + u128::from(self.deposited(&id));
                if u128::from(f.out) + u128::from(amount) > came_in {
                    return Err(Error("more than came in from the bridge's vault"));
                }
                self.free.insert(id, have - amount);
                self.flows.entry(id).or_default().out += amount;
                Ok(())
            }
            Event::OracleIn {
                id,
                market,
                chain,
                account,
                amount,
            } => {
                nonzero(amount)?;
                self.market(market)?;
                let have = self.free(&id);
                if amount > have {
                    return Err(Error("not that much free AMBA (unstake first)"));
                }
                self.bind(market, chain, account, id)?;
                let f = self.oracle.entry((market, chain)).or_default();
                f.sent = add(f.sent, amount)?;
                let g = self.oracle_by_id.entry(id).or_default();
                g.sent = add(g.sent, amount)?;
                self.free.insert(id, have - amount);
                Ok(())
            }
            Event::OracleOut {
                id,
                market,
                chain,
                account,
                n,
                amount,
            } => {
                nonzero(amount)?;
                let f = self
                    .oracle
                    .get(&(market, chain))
                    .copied()
                    .unwrap_or_default();
                if add(f.returned, amount)? != n {
                    return Err(Error(
                        "not the staking list's next AMBA payout (n is its running total)",
                    ));
                }
                if n > f.sent {
                    return Err(Error(
                        "more than the pool sent that market chain's staking list",
                    ));
                }
                self.bind(market, chain, account, id)?;
                self.oracle.entry((market, chain)).or_default().returned = n;
                let g = self.oracle_by_id.entry(id).or_default();
                g.returned = add(g.returned, amount)?;
                give(&mut self.free, id, amount)
            }
            Event::Exit {
                market,
                id,
                x,
                position,
            } => {
                let m = self.exit_contract(market, position)?;
                let shortfall = m
                    .shortfall
                    .ok_or(Error("the market settled with no shortfall"))?;
                let settlement = Settlement {
                    market,
                    position: shortfall.position,
                };
                let key = (market, position);
                if self.exits.contains_key(&key) {
                    return Err(Error("that exit's position was read already"));
                }
                self.exits.insert(key, ExitPaid { id, x, paid: None });
                if shortfall.amba_d.is_some() {
                    self.pay_exit(settlement, position)
                } else {
                    self.waiting_exits.push((settlement, position));
                    Ok(())
                }
            }
        }
    }

    fn stake(&mut self, id: Id, amount: u64) -> Res<()> {
        nonzero(amount)?;
        let have = self.free(&id);
        if amount > have {
            return Err(Error("not that much free AMBA"));
        }
        self.free.insert(id, have - amount);
        self.mint_shares(id, amount).map(|_| ())
    }

    /// Carryover §4: `total - carried[id]` minted and staked as a stake is
    /// (the same shares and epoch rule). With `unbond_ts > 0` the new shares
    /// are unbonding from `unbond_ts`. If the position already has unbonding
    /// shares, its timer becomes the later of the two starts (session choice:
    /// the later start never lets AMBA out before either timer would have; the
    /// earlier would shorten the newer Solana unstake's 7 days).
    fn carry(&mut self, id: Id, total: u64, unbond_ts: u64) -> Res<()> {
        let f = self.flows.get(&id).copied().unwrap_or_default();
        if total <= f.carried {
            return Err(Error("no new carried AMBA (a resend or a lower total)"));
        }
        let shares = self.mint_shares(id, total - f.carried)?;
        self.flows.entry(id).or_default().carried = total;
        if unbond_ts > 0 {
            let p = self.positions.get_mut(&id).expect("just minted");
            p.unbond_ts = if p.unbonding > 0 {
                p.unbond_ts.max(unbond_ts)
            } else {
                unbond_ts
            };
            p.unbonding += shares;
            self.unbonding += shares;
        }
        Ok(())
    }

    /// A claim of a genesis-staked owner (carryover §4.3): the placeholder's
    /// shares move to `id` (no AMBA minted, no share price touched), with its
    /// carried total; unbonding ones keep their timer (the later of two, as
    /// [`Pool::carry`]). Refused unless `total - carried[id]` is what the
    /// genesis staked for the owner.
    fn claim_move(&mut self, owner: [u8; 32], p: Id, id: Id, total: u64) -> Res<()> {
        let mine = self.flows.get(&id).copied().unwrap_or_default();
        let held = self.flows.get(&p).copied().unwrap_or_default();
        if total <= mine.carried {
            return Err(Error("no new carried AMBA (a resend or a lower total)"));
        }
        if total - mine.carried != held.carried {
            return Err(Error(
                "the claim's staked part is not its owner's genesis stake",
            ));
        }
        if id == p {
            return Err(Error("a claim to the placeholder itself"));
        }
        let from = self.positions.remove(&p).unwrap_or_default();
        if from.shares > 0 {
            let to = self.positions.entry(id).or_default();
            to.shares += from.shares;
            if from.unbonding > 0 {
                to.unbond_ts = if to.unbonding > 0 {
                    to.unbond_ts.max(from.unbond_ts)
                } else {
                    from.unbond_ts
                };
                to.unbonding += from.unbonding;
            }
        }
        self.flows.remove(&p);
        self.flows.entry(id).or_default().carried = total;
        self.owners.insert(owner, (p, true));
        Ok(())
    }

    /// The id (market, chain, account) moves AMBA for: set by its first move,
    /// and a later move for another id is refused (a protection: AMBA paid back
    /// from a staking list goes to the id that sent it there).
    fn bind(&mut self, market: u32, chain: [u8; 32], account: u32, id: Id) -> Res<()> {
        match self.oracle_ids.get(&(market, chain, account)) {
            Some(b) if *b != id => Err(Error(
                "that market chain's account moves AMBA for another id",
            )),
            Some(_) => Ok(()),
            None => {
                self.oracle_ids.insert((market, chain, account), id);
                Ok(())
            }
        }
    }

    /// `amount` AMBA into the pool for `id`: its shares (§3.2), returned.
    fn mint_shares(&mut self, id: Id, amount: u64) -> Res<u128> {
        nonzero(amount)?;
        // A shortfall took every atom while shares are out: a new epoch, the
        // old shares worth nothing.
        if self.amba == 0 && self.shares > 0 {
            self.epoch += 1;
            self.shares = 0;
            self.unbonding = 0;
            self.positions.clear();
        }
        let shares = if self.shares == 0 {
            u128::from(amount)
        } else {
            mul_div(u128::from(amount), self.shares, u128::from(self.amba))
                .ok_or(Error("overflow"))?
        };
        if shares == 0 {
            return Err(Error("too little AMBA for one share"));
        }
        self.amba = add(self.amba, amount)?;
        self.shares = self.shares.checked_add(shares).ok_or(Error("overflow"))?;
        let p = self.positions.entry(id).or_default();
        p.shares += shares;
        Ok(shares)
    }

    fn unstake(&mut self, id: Id) -> Res<()> {
        let p = self.position(&id);
        let unbonding = p.unbonding;
        if unbonding == 0 {
            return Err(Error("nothing unbonding"));
        }
        if self.now < p.unbond_ts.saturating_add(self.params.unbond_secs) {
            return Err(Error("waits: the unstake timer is not done"));
        }
        let (window, now) = (self.params.expiry_window, self.now);
        if self
            .markets
            .values()
            .chain(
                self.waiting_settle
                    .iter()
                    .filter_map(|s| self.past.get(&(s.market, s.position))),
            )
            .any(|m| m.holds_unstaking(window, now))
        {
            return Err(Error(
                "waits: a market the pool lends to is near expiry or past it unsettled",
            ));
        }
        let out = self.amba_of(unbonding);
        if out == 0 {
            return Err(Error("it would pay no AMBA"));
        }
        let left = self.amba - out;
        let allocated = self.allocated();
        if allocated > 0 && u128::from(self.capacity_of(left)) < allocated {
            return Err(Error("waits: what stays would not back the credit lent"));
        }
        self.amba = left;
        self.shares -= unbonding;
        self.unbonding -= unbonding;
        let p = self.positions.get_mut(&id).expect("a position unbonding");
        p.shares -= unbonding;
        p.unbonding = 0;
        p.unbond_ts = 0;
        if p.shares == 0 {
            self.positions.remove(&id);
        }
        give(&mut self.free, id, out)
    }

    fn post(&mut self, price: u64) {
        let now = self.now;
        let w = self.params.twap_secs;
        self.price = Some(match self.price {
            None => Price {
                first_ts: now,
                last: price,
                last_ts: now,
                start: price,
            },
            Some(p) => Price {
                first_ts: p.first_ts,
                last: price,
                last_ts: now,
                start: p.average(now, w),
            },
        });
    }

    /// A reused chain keeps its positions. An old settlement or lent receipt cannot
    /// be applied a second time against the next contract.
    fn check_new_outcome(&self, market: u32, position: u64) -> Res<()> {
        if self
            .past
            .range((market, position)..=(market, u64::MAX))
            .next()
            .is_some()
        {
            return Err(Error("an outcome at or before the previous settlement"));
        }
        Ok(())
    }

    fn exit_contract(&self, market: u32, position: u64) -> Res<&Market> {
        let current = self.market(market)?;
        // Preserve the original single-contract exit rule until the chain is reused.
        let mut past = self.past.range((market, 0)..=(market, u64::MAX));
        if current
            .settled_position
            .is_some_and(|at| at <= position || past.next().is_none())
        {
            return Ok(current);
        }
        self.past
            .range((market, 0)..=(market, position))
            .next_back()
            .map(|(_, m)| m)
            .ok_or(Error("the market has not settled"))
    }

    fn shortfall_mut(&mut self, settlement: Settlement) -> Res<&mut Shortfall> {
        let key = (settlement.market, settlement.position);
        self.past
            .get_mut(&key)
            .or_else(|| self.markets.get_mut(&settlement.market))
            .and_then(|m| m.shortfall.as_mut())
            .filter(|s| s.position == settlement.position)
            .ok_or(Error("no shortfall"))
    }

    /// Sets aside the market's shortfall in AMBA at the average:
    /// `min(amba, ceil(d * 10^9 * PRICE_SCALE / avg))`, from every share pro
    /// rata, then pays the exits that waited for it.
    fn set_aside(&mut self, settlement: Settlement) -> Res<()> {
        let avg = u128::from(self.average());
        let amba = self.amba;
        let s = self.shortfall_mut(settlement)?;
        if avg == 0 {
            return Err(Error("no price"));
        }
        let need = (u128::from(s.d) * AMBA_ATOMS * PRICE_SCALE).div_ceil(avg);
        let amba_d = need.min(u128::from(amba)) as u64;
        s.amba_d = Some(amba_d);
        s.left = amba_d;
        self.amba = sub(self.amba, amba_d)?;
        let (now, later): (Vec<_>, Vec<_>) = std::mem::take(&mut self.waiting_exits)
            .into_iter()
            .partition(|(s, _)| *s == settlement);
        self.waiting_exits = later;
        for (settlement, position) in now {
            self.pay_exit(settlement, position)?;
        }
        Ok(())
    }

    /// Pays an exit `min(left, floor(x * amba_d / d))` AMBA.
    fn pay_exit(&mut self, settlement: Settlement, position: u64) -> Res<()> {
        let key = (settlement.market, position);
        let e = self.exits[&key];
        let s = self.shortfall_mut(settlement)?;
        let amba_d = s.amba_d.ok_or(Error("not set aside"))?;
        let due = (u128::from(e.x) * u128::from(amba_d) / u128::from(s.d)) as u64;
        let pay = due.min(s.left);
        s.left -= pay;
        self.exits.get_mut(&key).expect("recorded").paid = Some(pay);
        give(&mut self.free, e.id, pay)
    }

    fn market(&self, market: u32) -> Res<&Market> {
        self.markets.get(&market).ok_or(Error("not a pool market"))
    }

    fn market_mut(&mut self, market: u32) -> Res<&mut Market> {
        self.markets
            .get_mut(&market)
            .ok_or(Error("not a pool market"))
    }

    // ----------------------------------------------------------------- views

    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The last log position applied, and its time: the pool's clock.
    pub fn pos(&self) -> u64 {
        self.pos
    }

    pub fn now(&self) -> u64 {
        self.now
    }

    pub fn price(&self) -> Option<&Price> {
        self.price.as_ref()
    }

    /// The price average now (0 before any sample).
    pub fn average(&self) -> u64 {
        self.price
            .map_or(0, |p| p.average(self.now, self.params.twap_secs))
    }

    /// The last sample is at most `max_price_age` old.
    pub fn fresh(&self) -> bool {
        self.price
            .is_some_and(|p| self.now.saturating_sub(p.last_ts) <= self.params.max_price_age)
    }

    /// The price backs credit now: fresh, and with `first_hour` the prices
    /// have run `max_price_age` from the first.
    pub fn lends(&self) -> bool {
        let first_hour_done = !self.params.first_hour
            || self
                .price
                .is_some_and(|p| self.now.saturating_sub(p.first_ts) >= self.params.max_price_age);
        self.fresh() && first_hour_done
    }

    /// The credit `atoms` of AMBA back now, in USDC atoms:
    /// `floor(atoms * avg * rate_bps / (10^9 * PRICE_SCALE * 10^4))`, 0 when
    /// the price doesn't lend. Past `u64` it counts as `u64::MAX`.
    pub fn capacity_of(&self, atoms: u64) -> u64 {
        if !self.lends() {
            return 0;
        }
        let value = u128::from(atoms) * u128::from(self.average());
        mul_div(value, u128::from(self.params.rate_bps), CAPACITY_DIV)
            .map_or(u64::MAX, |c| u64::try_from(c).unwrap_or(u64::MAX))
    }

    /// The pool's capacity: its active AMBA's.
    pub fn capacity(&self) -> u64 {
        self.capacity_of(self.active_amba())
    }

    pub fn amba(&self) -> u64 {
        self.amba
    }

    pub fn shares(&self) -> u128 {
        self.shares
    }

    pub fn active_shares(&self) -> u128 {
        self.shares - self.unbonding
    }

    pub fn unbonding_shares(&self) -> u128 {
        self.unbonding
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// AMBA `shares` of the pool hold, rounded down.
    pub fn amba_of(&self, shares: u128) -> u64 {
        if self.shares == 0 {
            return 0;
        }
        mul_div(shares, u128::from(self.amba), self.shares).expect("shares <= the pool's") as u64
    }

    /// `amba * active_shares / shares`, rounded down.
    pub fn active_amba(&self) -> u64 {
        self.amba_of(self.active_shares())
    }

    /// The markets open for new credit: before their window, not settled, and
    /// past any opening time ([`Event::Opens`]).
    pub fn open(&self) -> Vec<u32> {
        let w = self.params.expiry_window;
        self.markets
            .iter()
            .filter(|(id, m)| {
                !m.settled
                    && self.now < m.expiry.saturating_sub(w)
                    && self.opens.get(id).is_none_or(|&at| self.now >= at)
            })
            .map(|(id, _)| *id)
            .collect()
    }

    /// The capacity the lines lend: all of it, or its line share
    /// ([`Event::LineShare`]), rounded down.
    pub fn lendable(&self) -> u64 {
        let capacity = self.capacity();
        match self.line_bps {
            None => capacity,
            Some(bps) => mul_div(u128::from(capacity), u128::from(bps), BPS)
                .map_or(capacity, |v| u64::try_from(v).unwrap_or(capacity)),
        }
    }

    /// The line share in bps ([`Event::LineShare`]), `None` before one.
    pub fn line_bps(&self) -> Option<u64> {
        self.line_bps
    }

    /// Every market's target line now, in market order: the lendable
    /// capacity split equally over the open markets, rounded down; 0 for the
    /// others.
    pub fn targets(&self) -> Vec<(u32, u64)> {
        let open = self.open();
        let each = match open.len() {
            0 => 0,
            n => self.lendable() / n as u64,
        };
        self.markets
            .keys()
            .map(|id| (*id, if open.contains(id) { each } else { 0 }))
            .collect()
    }

    /// The spot houses by market ([`Event::House`]).
    pub fn houses(&self) -> &BTreeMap<u32, House> {
        &self.houses
    }

    /// The `HOUSE_TARGET` rows of the price sample just applied (unified
    /// contract 21.9): one a house market, in market order, `n` its samples
    /// counted, `value` the price, `nonce` the pool's time (the log line's).
    pub fn house_target_rows(&self, price: u64) -> Vec<Row> {
        self.houses
            .iter()
            .map(|(&market, h)| Row {
                market,
                op: OP_HOUSE_TARGET,
                source: 0,
                n: h.samples,
                value: price,
                account: h.step_bps,
                price: h.band_bps,
                nonce: self.now,
                r1: h.window_s,
            })
            .collect()
    }

    /// The sum of the latest `L'` each market reported.
    pub fn allocated(&self) -> u128 {
        self.markets.values().map(|m| u128::from(m.lent)).sum()
    }

    pub fn markets(&self) -> &BTreeMap<u32, Market> {
        &self.markets
    }

    pub fn free(&self, id: &Id) -> u64 {
        self.free.get(id).copied().unwrap_or(0)
    }

    pub fn position(&self, id: &Id) -> Position {
        self.positions.get(id).copied().unwrap_or_default()
    }

    /// Every account with free AMBA or a position.
    pub fn accounts(&self) -> Vec<Id> {
        let mut ids: Vec<Id> = self
            .free
            .keys()
            .chain(self.positions.keys())
            .chain(self.flows.keys())
            .copied()
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    /// Every exit by (market, chain position).
    pub fn exits(&self) -> &BTreeMap<(u32, u64), ExitPaid> {
        &self.exits
    }

    /// AMBA created: genesis balances and test AMBA.
    pub fn minted(&self) -> u64 {
        self.minted
    }

    /// One id's AMBA in from and out to the bridge's vault (carryover §4).
    pub fn flow(&self, id: &Id) -> Flow {
        self.flows.get(id).copied().unwrap_or_default()
    }

    pub fn flows(&self) -> &BTreeMap<Id, Flow> {
        &self.flows
    }

    /// AMBA `id` deposited on Solana into the pool, as last credited.
    pub fn deposited(&self, id: &Id) -> u64 {
        self.deposited.get(id).copied().unwrap_or(0)
    }

    /// AMBA deposited on Solana into the pool, every id's.
    pub fn deposited_total(&self) -> u128 {
        self.deposited.values().map(|a| u128::from(*a)).sum()
    }

    /// The genesis's carryover owners: owner -> (placeholder id, moved).
    pub fn owners(&self) -> &BTreeMap<[u8; 32], (Id, bool)> {
        &self.owners
    }

    /// The stake not yet claimed (carryover §4.3): (owners, shares, AMBA) of the
    /// placeholders whose owner has not claimed.
    pub fn unclaimed(&self) -> (u64, u128, u64) {
        let (n, shares) = self
            .owners
            .values()
            .filter(|(_, moved)| !moved)
            .fold((0, 0), |(n, s), (p, _)| {
                (n + 1, s + self.position(p).shares)
            });
        (n, shares, self.amba_of(shares))
    }

    /// The sums over every id: (carried, bridged, out).
    pub fn flow_totals(&self) -> (u128, u128, u128) {
        self.flows.values().fold((0, 0, 0), |t, f| {
            (
                t.0 + u128::from(f.carried),
                t.1 + u128::from(f.bridged),
                t.2 + u128::from(f.out),
            )
        })
    }

    /// All AMBA the ledger should hold: [`Pool::minted`] plus what came in
    /// from the bridge's vault, less what went back out, less what is in
    /// staking lists now (sent less returned). Always [`Pool::total`].
    pub fn supply(&self) -> u128 {
        let (c, b, o) = self.flow_totals();
        let (sent, returned) = self.oracle_totals();
        u128::from(self.minted) + c + b + self.deposited_total() + returned - o - sent
    }

    /// AMBA to and from each (market, chain)'s staking list.
    pub fn oracle_flows(&self) -> &BTreeMap<(u32, [u8; 32]), OracleFlow> {
        &self.oracle
    }

    /// One id's AMBA to and from staking lists, over every chain.
    pub fn oracle_of(&self, id: &Id) -> OracleFlow {
        self.oracle_by_id.get(id).copied().unwrap_or_default()
    }

    /// The sums over every market chain: (sent, returned).
    pub fn oracle_totals(&self) -> (u128, u128) {
        self.oracle.values().fold((0, 0), |t, f| {
            (t.0 + u128::from(f.sent), t.1 + u128::from(f.returned))
        })
    }

    /// All AMBA the ledger holds: free, in the pool, set aside and not yet
    /// paid. Always [`Pool::supply`] ([`Pool::minted`] while no AMBA came in
    /// from a vault).
    pub fn total(&self) -> u128 {
        let free: u128 = self.free.values().map(|a| u128::from(*a)).sum();
        let left: u128 = self
            .markets
            .values()
            .chain(self.past.values())
            .filter_map(|m| m.shortfall)
            .map(|s| u128::from(s.left))
            .sum();
        free + u128::from(self.amba) + left
    }
}

/// The last line sent to one market's card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize)]
pub struct Sent {
    pub n: u64,
    pub value: u64,
}

/// The lines sent (§3.4).
#[derive(Clone, Debug, Default, PartialEq, Eq, BorshSerialize)]
pub struct Lines {
    sent: BTreeMap<u32, Sent>,
}

/// Whether a target moved enough from the last line sent to send a new one:
/// by more than 1% of it, or down to 0.
pub fn moved(last: u64, target: u64) -> bool {
    (target == 0 && last > 0) || u128::from(target.abs_diff(last)) * 100 > u128::from(last)
}

/// A market's line row: `CREDIT`, or for a spot house's market
/// `HOUSE_LINE` naming the house (unified contract 21.3).
fn line_row(pool: &Pool, market: u32, s: Sent) -> Row {
    let (op, account) = match pool.houses.get(&market) {
        Some(h) => (OP_HOUSE_LINE, h.account),
        None => (OP_CREDIT, 0),
    };
    Row {
        market,
        op,
        source: 0,
        n: s.n,
        value: s.value,
        account,
        ..Row::default()
    }
}

impl Lines {
    /// At start: every market's line 1, its target at genesis.
    pub fn start(pool: &Pool) -> (Self, Vec<Row>) {
        let mut lines = Lines::default();
        let mut rows = Vec::new();
        for (market, value) in pool.targets() {
            let s = Sent { n: 1, value };
            lines.sent.insert(market, s);
            rows.push(line_row(pool, market, s));
        }
        (lines, rows)
    }

    /// The new lines the pool's targets call for now, in market order. A
    /// market listed after the genesis ([`Event::List`]) gets its line 1 on
    /// the line that listed it, as a genesis market at start.
    pub fn update(&mut self, pool: &Pool) -> Vec<Row> {
        let mut rows = Vec::new();
        for (market, value) in pool.targets() {
            let Some(s) = self.sent.get_mut(&market) else {
                let s = Sent { n: 1, value };
                self.sent.insert(market, s);
                rows.push(line_row(pool, market, s));
                continue;
            };
            if moved(s.value, value) {
                *s = Sent { n: s.n + 1, value };
                rows.push(line_row(pool, market, *s));
            }
        }
        rows
    }

    pub fn last(&self, market: u32) -> Option<Sent> {
        self.sent.get(&market).copied()
    }

    /// A market's line sent again at its target now (its next `n`), or
    /// nothing when none was sent yet (the next [`Lines::update`] sends line
    /// 1). A restated house line ([`Event::House`]).
    pub fn resend(&mut self, pool: &Pool, market: u32) -> Option<Row> {
        let value = pool.targets().into_iter().find(|(m, _)| *m == market)?.1;
        let s = self.sent.get_mut(&market)?;
        *s = Sent { n: s.n + 1, value };
        Some(line_row(pool, market, *s))
    }
}

// ------------------------------------------------------------ the log text

/// One line of the pool log: `<pos> <time_s> <kind> key=value ...` (§4.1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogLine {
    pub pos: u64,
    pub time: u64,
    pub record: Record,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Record {
    Genesis(Genesis),
    Event(Event),
}

fn digits(s: &str) -> Result<&str, String> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("not a decimal integer: {s:?}"));
    }
    Ok(s)
}

/// A decimal `u64`; `max` is `u64::MAX`.
fn num(s: &str) -> Result<u64, String> {
    if s == "max" {
        return Ok(u64::MAX);
    }
    digits(s)?
        .parse()
        .map_err(|_| format!("out of range: {s:?}"))
}

fn num32(s: &str) -> Result<u32, String> {
    digits(s)?
        .parse()
        .map_err(|_| format!("out of range: {s:?}"))
}

fn flag(s: &str) -> Result<bool, String> {
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("not 0 or 1: {s:?}")),
    }
}

/// 64 hex characters.
pub fn parse_id(s: &str) -> Result<Id, String> {
    if s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("not 64 hex characters: {s:?}"));
    }
    let mut out = [0u8; 32];
    for (k, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * k..2 * k + 2], 16).expect("hex");
    }
    Ok(Id(out))
}

const B58: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

/// A Solana address as base58 (Bitcoin's alphabet, leading zero bytes as `1`).
pub fn base58(bytes: &[u8; 32]) -> String {
    let zeros = bytes.iter().take_while(|b| **b == 0).count();
    // Base-58 digits, least significant first.
    let mut digits: Vec<u8> = Vec::new();
    for &b in bytes {
        let mut carry = u32::from(b);
        for d in digits.iter_mut() {
            carry += u32::from(*d) << 8;
            *d = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 {
            digits.push((carry % 58) as u8);
            carry /= 58;
        }
    }
    let mut out = "1".repeat(zeros);
    out.extend(digits.iter().rev().map(|d| B58[usize::from(*d)] as char));
    out
}

/// A Solana address: base58 of exactly 32 bytes, in its one canonical
/// spelling ([`base58`] of the bytes gives it back).
pub fn parse_address(s: &str) -> Result<[u8; 32], String> {
    let bad = || format!("not a Solana address (base58 of 32 bytes): {s:?}");
    if !(32..=44).contains(&s.len()) {
        return Err(bad());
    }
    let mut bytes: Vec<u8> = Vec::new(); // little-endian base-256
    for c in s.bytes() {
        let mut carry = B58.iter().position(|b| *b == c).ok_or_else(bad)? as u32;
        for b in bytes.iter_mut() {
            carry += u32::from(*b) * 58;
            *b = (carry & 0xff) as u8;
            carry >>= 8;
        }
        while carry > 0 {
            bytes.push((carry & 0xff) as u8);
            carry >>= 8;
        }
    }
    let zeros = s.bytes().take_while(|c| *c == b'1').count();
    bytes.extend(std::iter::repeat_n(0, zeros));
    if bytes.len() != 32 {
        return Err(bad());
    }
    let mut out = [0u8; 32];
    for (k, b) in bytes.iter().rev().enumerate() {
        out[k] = *b;
    }
    if base58(&out) != s {
        return Err(bad());
    }
    Ok(out)
}

/// The genesis's `stakes=<owner>:<atoms>:<unbond_ts>,...` (empty: none).
fn stakes(s: &str) -> Result<Vec<([u8; 32], u64, u64)>, String> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|item| {
            let parts: Vec<&str> = item.split(':').collect();
            if parts.len() != 3 {
                return Err(format!("not owner:atoms:unbond_ts: {item:?}"));
            }
            Ok((parse_address(parts[0])?, num(parts[1])?, num(parts[2])?))
        })
        .collect()
}

/// `a:b,a:b,...` (empty: none).
fn pairs<A, B>(
    s: &str,
    a: impl Fn(&str) -> Result<A, String>,
    b: impl Fn(&str) -> Result<B, String>,
) -> Result<Vec<(A, B)>, String> {
    if s.is_empty() {
        return Ok(Vec::new());
    }
    s.split(',')
        .map(|item| {
            let (x, y) = item
                .split_once(':')
                .ok_or_else(|| format!("not a:b: {item:?}"))?;
            Ok((a(x)?, b(y)?))
        })
        .collect()
}

/// Parses one log line (without its `\n`). Strict: single spaces, every key
/// its kind has and no other, each once, decimal integers (`max` is
/// `u64::MAX`; `start_unstake`'s `shares=max`, or that number, is all active
/// shares), ids of 64 hex characters, flags 0 or 1. The genesis may also
/// carry `balances=<id>:<atoms>,...` (§3.1's test balances; none without it).
pub fn parse_line(text: &str) -> Result<LogLine, String> {
    let tokens: Vec<&str> = text.split(' ').collect();
    if tokens.len() < 3 || tokens.iter().any(|t| t.is_empty()) {
        return Err(format!("not `<pos> <time> <kind> key=value ...`: {text:?}"));
    }
    let pos = num(tokens[0])?;
    let time = num(tokens[1])?;
    let kind = tokens[2];
    let mut kv: BTreeMap<&str, &str> = BTreeMap::new();
    for t in &tokens[3..] {
        let (k, v) = t
            .split_once('=')
            .ok_or_else(|| format!("not key=value: {t:?}"))?;
        if kv.insert(k, v).is_some() {
            return Err(format!("{k} twice"));
        }
    }
    let (required, optional): (&[&str], &[&str]) = match kind {
        "genesis" => (
            &[
                "rate_bps",
                "twap_secs",
                "max_price_age",
                "first_hour",
                "expiry_window",
                "unbond_secs",
                "test_price",
                "markets",
            ],
            &["balances", "stakes", "price_feed"],
        ),
        "stake" | "test_amba" => (&["id", "amount"], &[]),
        "start_unstake" => (&["id", "shares"], &[]),
        "cancel_unstake" | "unstake" => (&["id"], &[]),
        "price" => (&["price"], &["source", "slot"]),
        "lent" => (&["market", "lent", "position"], &[]),
        "settled" => (&["market", "d", "r", "position"], &[]),
        "exit" => (&["market", "id", "x", "position"], &[]),
        "carryover" => (&["id", "total", "unbond_ts", "slot"], &["owner"]),
        "bridge_amba" => (&["id", "total"], &[]),
        "deposit_amba" => (&["id", "total", "slot"], &[]),
        "withdraw_amba" => (&["id", "amount", "destination"], &[]),
        "oracle_in" => (&["id", "market", "chain", "account", "amount"], &[]),
        "oracle_out" => (&["id", "market", "chain", "account", "n", "amount"], &[]),
        "list" => (&["market", "expiry"], &[]),
        "opens" => (&["market", "at"], &[]),
        "relists" => (&["market", "at", "expiry"], &[]),
        "line_share" => (&["bps"], &[]),
        "house" => (
            &["market", "account", "step_bps", "window_s", "band_bps"],
            &[],
        ),
        _ => return Err(format!("not a pool event: {kind:?}")),
    };
    for k in required {
        if !kv.contains_key(k) {
            return Err(format!("{kind} needs {k}="));
        }
    }
    if let Some(k) = kv
        .keys()
        .find(|k| !required.contains(k) && !optional.contains(k))
    {
        return Err(format!("{kind} has no key {k:?}"));
    }
    let id = || parse_id(kv["id"]);
    let market = || num32(kv["market"]);
    let position = || num(kv["position"]);
    let record = match kind {
        "genesis" => Record::Genesis(Genesis {
            params: Params {
                rate_bps: num(kv["rate_bps"])?,
                twap_secs: num(kv["twap_secs"])?,
                max_price_age: num(kv["max_price_age"])?,
                first_hour: flag(kv["first_hour"])?,
                expiry_window: num(kv["expiry_window"])?,
                unbond_secs: num(kv["unbond_secs"])?,
                test_price: flag(kv["test_price"])?,
                price_feed: match kv.get("price_feed") {
                    None => false,
                    Some(&"meteora") => true,
                    Some(other) => return Err(format!("price_feed is meteora: {other:?}")),
                },
            },
            markets: pairs(kv["markets"], num32, num)?,
            balances: pairs(kv.get("balances").copied().unwrap_or(""), parse_id, num)?,
            stakes: stakes(kv.get("stakes").copied().unwrap_or(""))?,
        }),
        "stake" => Record::Event(Event::Stake {
            id: id()?,
            amount: num(kv["amount"])?,
        }),
        "test_amba" => Record::Event(Event::TestAmba {
            id: id()?,
            amount: num(kv["amount"])?,
        }),
        "start_unstake" => {
            let s = kv["shares"];
            let shares = if s == "max" {
                None
            } else {
                let n: u128 = digits(s)?
                    .parse()
                    .map_err(|_| format!("out of range: {s:?}"))?;
                (n != u128::from(u64::MAX)).then_some(n)
            };
            Record::Event(Event::StartUnstake { id: id()?, shares })
        }
        "cancel_unstake" => Record::Event(Event::CancelUnstake { id: id()? }),
        "unstake" => Record::Event(Event::Unstake { id: id()? }),
        "price" => match (kv.get("source"), kv.get("slot")) {
            (None, None) => Record::Event(Event::Price {
                price: num(kv["price"])?,
            }),
            (Some(&"meteora"), Some(slot)) => Record::Event(Event::FeedPrice {
                price: num(kv["price"])?,
                slot: num(slot)?,
            }),
            _ => return Err("a fed price is source=meteora slot=<n>".into()),
        },
        "lent" => Record::Event(Event::Lent {
            market: market()?,
            lent: num(kv["lent"])?,
            position: position()?,
        }),
        "settled" => Record::Event(Event::Settled {
            market: market()?,
            d: num(kv["d"])?,
            r: num(kv["r"])?,
            position: position()?,
        }),
        "exit" => Record::Event(Event::Exit {
            market: market()?,
            id: id()?,
            x: num(kv["x"])?,
            position: position()?,
        }),
        "carryover" => Record::Event(Event::Carryover {
            id: id()?,
            total: num(kv["total"])?,
            unbond_ts: num(kv["unbond_ts"])?,
            slot: num(kv["slot"])?,
            owner: kv.get("owner").map(|o| parse_address(o)).transpose()?,
        }),
        "bridge_amba" => Record::Event(Event::BridgeAmba {
            id: id()?,
            total: num(kv["total"])?,
        }),
        "deposit_amba" => Record::Event(Event::DepositAmba {
            id: id()?,
            total: num(kv["total"])?,
            slot: num(kv["slot"])?,
        }),
        "withdraw_amba" => Record::Event(Event::WithdrawAmba {
            id: id()?,
            amount: num(kv["amount"])?,
            destination: parse_address(kv["destination"])?,
        }),
        "oracle_in" => Record::Event(Event::OracleIn {
            id: id()?,
            market: market()?,
            chain: parse_id(kv["chain"])?.0,
            account: num32(kv["account"])?,
            amount: num(kv["amount"])?,
        }),
        "oracle_out" => Record::Event(Event::OracleOut {
            id: id()?,
            market: market()?,
            chain: parse_id(kv["chain"])?.0,
            account: num32(kv["account"])?,
            n: num(kv["n"])?,
            amount: num(kv["amount"])?,
        }),
        "list" => Record::Event(Event::List {
            market: market()?,
            expiry: num(kv["expiry"])?,
        }),
        "relists" => Record::Event(Event::Relists {
            market: market()?,
            at: num(kv["at"])?,
            expiry: num(kv["expiry"])?,
        }),
        "opens" => Record::Event(Event::Opens {
            market: market()?,
            at: num(kv["at"])?,
        }),
        "line_share" => Record::Event(Event::LineShare {
            bps: num(kv["bps"])?,
        }),
        "house" => Record::Event(Event::House {
            market: market()?,
            account: num32(kv["account"])?,
            step_bps: num32(kv["step_bps"])?,
            window_s: num(kv["window_s"])?,
            band_bps: num32(kv["band_bps"])?,
        }),
        _ => unreachable!("kinds matched above"),
    };
    Ok(LogLine { pos, time, record })
}

impl LogLine {
    /// The line's text, without its `\n` ([`parse_line`]'s inverse).
    pub fn text(&self) -> String {
        let head = format!("{} {}", self.pos, self.time);
        match &self.record {
            Record::Genesis(g) => {
                let p = &g.params;
                let markets: Vec<String> =
                    g.markets.iter().map(|(m, e)| format!("{m}:{e}")).collect();
                let mut s = format!(
                    "{head} genesis rate_bps={} twap_secs={} max_price_age={} first_hour={} \
                     expiry_window={} unbond_secs={} test_price={} markets={}",
                    p.rate_bps,
                    p.twap_secs,
                    p.max_price_age,
                    u8::from(p.first_hour),
                    p.expiry_window,
                    p.unbond_secs,
                    u8::from(p.test_price),
                    markets.join(",")
                );
                if !g.balances.is_empty() {
                    let b: Vec<String> = g
                        .balances
                        .iter()
                        .map(|(id, a)| format!("{}:{a}", hex(&id.0)))
                        .collect();
                    s += &format!(" balances={}", b.join(","));
                }
                if !g.stakes.is_empty() {
                    let b: Vec<String> = g
                        .stakes
                        .iter()
                        .map(|(o, a, t)| format!("{}:{a}:{t}", base58(o)))
                        .collect();
                    s += &format!(" stakes={}", b.join(","));
                }
                if p.price_feed {
                    s += " price_feed=meteora";
                }
                s
            }
            Record::Event(e) => {
                let k = e.kind();
                match *e {
                    Event::Stake { id, amount } | Event::TestAmba { id, amount } => {
                        format!("{head} {k} id={} amount={amount}", hex(&id.0))
                    }
                    Event::StartUnstake { id, shares } => format!(
                        "{head} {k} id={} shares={}",
                        hex(&id.0),
                        shares.map_or("max".to_string(), |s| s.to_string())
                    ),
                    Event::CancelUnstake { id } | Event::Unstake { id } => {
                        format!("{head} {k} id={}", hex(&id.0))
                    }
                    Event::Price { price } => format!("{head} {k} price={price}"),
                    Event::FeedPrice { price, slot } => {
                        format!("{head} {k} price={price} source=meteora slot={slot}")
                    }
                    Event::Lent {
                        market,
                        lent,
                        position,
                    } => format!("{head} {k} market={market} lent={lent} position={position}"),
                    Event::Settled {
                        market,
                        d,
                        r,
                        position,
                    } => format!("{head} {k} market={market} d={d} r={r} position={position}"),
                    Event::Exit {
                        market,
                        id,
                        x,
                        position,
                    } => format!(
                        "{head} {k} market={market} id={} x={x} position={position}",
                        hex(&id.0)
                    ),
                    Event::Carryover {
                        id,
                        total,
                        unbond_ts,
                        slot,
                        owner,
                    } => format!(
                        "{head} {k} id={} total={total} unbond_ts={unbond_ts} slot={slot}{}",
                        hex(&id.0),
                        owner.map_or(String::new(), |o| format!(" owner={}", base58(&o)))
                    ),
                    Event::BridgeAmba { id, total } => {
                        format!("{head} {k} id={} total={total}", hex(&id.0))
                    }
                    Event::DepositAmba { id, total, slot } => {
                        format!("{head} {k} id={} total={total} slot={slot}", hex(&id.0))
                    }
                    Event::WithdrawAmba {
                        id,
                        amount,
                        destination,
                    } => format!(
                        "{head} {k} id={} amount={amount} destination={}",
                        hex(&id.0),
                        base58(&destination)
                    ),
                    Event::OracleIn {
                        id,
                        market,
                        chain,
                        account,
                        amount,
                    } => format!(
                        "{head} {k} id={} market={market} chain={} account={account} amount={amount}",
                        hex(&id.0),
                        hex(&chain)
                    ),
                    Event::OracleOut {
                        id,
                        market,
                        chain,
                        account,
                        n,
                        amount,
                    } => format!(
                        "{head} {k} id={} market={market} chain={} account={account} n={n} amount={amount}",
                        hex(&id.0),
                        hex(&chain)
                    ),
                    Event::List { market, expiry } => {
                        format!("{head} {k} market={market} expiry={expiry}")
                    }
                    Event::Relists { market, at, expiry } => format!("{head} {k} market={market} at={at} expiry={expiry}"),
                    Event::Opens { market, at } => format!("{head} {k} market={market} at={at}"),
                    Event::LineShare { bps } => format!("{head} {k} bps={bps}"),
                    Event::House {
                        market,
                        account,
                        step_bps,
                        window_s,
                        band_bps,
                    } => format!(
                        "{head} {k} market={market} account={account} step_bps={step_bps} \
                         window_s={window_s} band_bps={band_bps}"
                    ),
                }
            }
        }
    }
}

// ----------------------------------------------------------------- replay

/// An event the pool refused, for the record. The log keeps it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub pos: u64,
    pub time: u64,
    pub kind: &'static str,
    pub reason: &'static str,
}

/// The pool log through the pool and the lines: what `tensor-credit-svc`
/// runs. Line 1 is the genesis at position 1; each later line's position is
/// the last one's plus 1 and its time never earlier. A line that breaks that
/// or can't be parsed stops the replay for good (no skipping).
#[derive(Clone, Debug, Default)]
pub struct Replay {
    state: Option<(Pool, Lines)>,
    /// Every ring row derived, in order.
    pub rows: Vec<Row>,
    pub refused: Vec<Refusal>,
    /// Why the replay stopped, if it did.
    pub stopped: Option<String>,
    /// Lines applied.
    pub lines: u64,
}

impl Replay {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pool(&self) -> Option<&Pool> {
        self.state.as_ref().map(|(p, _)| p)
    }

    pub fn sent(&self) -> Option<&Lines> {
        self.state.as_ref().map(|(_, l)| l)
    }

    /// Applies one line (without its `\n`) and returns the rows it adds. An
    /// error stops the replay: kept in [`Replay::stopped`], and every later
    /// line is refused with it.
    pub fn feed(&mut self, text: &str) -> Result<Vec<Row>, String> {
        if let Some(e) = &self.stopped {
            return Err(e.clone());
        }
        let out = self.feed_line(text);
        match &out {
            Ok(rows) => {
                self.lines += 1;
                self.rows.extend(rows);
            }
            Err(e) => self.stopped = Some(format!("line {}: {e}", self.lines + 1)),
        }
        out.map_err(|_| self.stopped.clone().expect("just set"))
    }

    fn feed_line(&mut self, text: &str) -> Result<Vec<Row>, String> {
        let line = parse_line(text)?;
        if line.pos != self.lines + 1 {
            return Err(format!(
                "position {} where {} is due",
                line.pos,
                self.lines + 1
            ));
        }
        match line.record {
            Record::Genesis(g) => {
                if self.state.is_some() {
                    return Err("a second genesis".into());
                }
                let pool = Pool::genesis(line.pos, line.time, &g).map_err(|e| e.0.to_string())?;
                let (lines, rows) = Lines::start(&pool);
                self.state = Some((pool, lines));
                Ok(rows)
            }
            Record::Event(event) => {
                let Some((pool, lines)) = self.state.as_mut() else {
                    return Err("line 1 must be the genesis".into());
                };
                if line.time < pool.now() {
                    return Err(format!("time {} before {}", line.time, pool.now()));
                }
                let mut rows = Vec::new();
                match pool.apply(line.pos, line.time, &event) {
                    Err(e) => self.refused.push(Refusal {
                        pos: line.pos,
                        time: line.time,
                        kind: event.kind(),
                        reason: e.0,
                    }),
                    // A sample the pool took: each spot house's HOUSE_TARGET row; a
                    // restated house: its line again.
                    Ok(()) => match event {
                        Event::Price { price } | Event::FeedPrice { price, .. } => {
                            rows = pool.house_target_rows(price);
                        }
                        Event::House { market, .. } => rows.extend(lines.resend(pool, market)),
                        _ => {}
                    },
                }
                rows.extend(lines.update(pool));
                Ok(rows)
            }
        }
    }

    /// Feeds every complete line (ending in `\n`) of `bytes`; returns the
    /// bytes consumed (complete lines applied) and whether it stopped. A
    /// partial last line is left for later.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> (usize, Result<(), String>) {
        let mut at = 0;
        while let Some(end) = bytes[at..].iter().position(|b| *b == b'\n') {
            let line = &bytes[at..at + end];
            let result = match std::str::from_utf8(line) {
                Ok(text) => self.feed(text).map(|_| ()),
                Err(_) => {
                    let e = format!("line {}: not UTF-8", self.lines + 1);
                    self.stopped = Some(e.clone());
                    Err(e)
                }
            };
            if let Err(e) = result {
                return (at, Err(e));
            }
            at += end + 1;
        }
        (at, Ok(()))
    }

    /// A hash of the pool and the lines sent (SHA-256 of their Borsh bytes):
    /// equal for services that applied the same lines.
    pub fn fingerprint(&self) -> Option<Digest32> {
        let (pool, lines) = self.state.as_ref()?;
        let mut bytes = Vec::new();
        (pool, lines)
            .serialize(&mut bytes)
            .expect("serialize into a Vec");
        // The flows (carryover §4), only once an id has one: a log
        // without them keeps its fingerprint.
        if !pool.flows.is_empty() {
            pool.flows
                .serialize(&mut bytes)
                .expect("serialize into a Vec");
        }
        // AMBA deposited on Solana into the pool, likewise only once some came.
        if !pool.deposited.is_empty() {
            bytes.extend_from_slice(b"deposited");
            pool.deposited
                .serialize(&mut bytes)
                .expect("serialize into a Vec");
        }
        // The genesis's carryover owners and the price feed, likewise only
        // when there are some.
        if !pool.owners.is_empty() {
            bytes.extend_from_slice(b"owners");
            pool.owners
                .serialize(&mut bytes)
                .expect("serialize into a Vec");
        }
        if pool.params.price_feed {
            bytes.extend_from_slice(b"price_feed=meteora");
        }
        // AMBA to and from staking lists, likewise only once there is some.
        if !pool.oracle.is_empty() {
            bytes.extend_from_slice(b"oracle");
            (&pool.oracle, &pool.oracle_ids, &pool.oracle_by_id)
                .serialize(&mut bytes)
                .expect("serialize into a Vec");
        }
        // The held markets' opening times, likewise only when there are some.
        if !pool.opens.is_empty() {
            bytes.extend_from_slice(b"opens");
            pool.opens
                .serialize(&mut bytes)
                .expect("serialize into a Vec");
        }
        if !pool.past.is_empty() {
            bytes.extend_from_slice(b"relists");
            let current: Vec<_> = pool
                .markets
                .iter()
                .map(|(id, m)| (id, m.settled_position))
                .collect();
            let waiting: Vec<_> = pool.waiting_settle.iter().map(|s| s.position).collect();
            let exits: Vec<_> = pool.waiting_exits.iter().map(|(s, _)| s.position).collect();
            (&pool.past, current, waiting, exits)
                .serialize(&mut bytes)
                .expect("serialize into a Vec");
        }
        // The line share, likewise only once set.
        if let Some(bps) = pool.line_bps {
            bytes.extend_from_slice(b"line_share");
            bps.serialize(&mut bytes).expect("serialize into a Vec");
        }
        // The spot houses, likewise only when there is one.
        if !pool.houses.is_empty() {
            bytes.extend_from_slice(b"houses");
            pool.houses
                .serialize(&mut bytes)
                .expect("serialize into a Vec");
        }
        Some(sha256(&bytes))
    }

    /// Every ring row as the ring takes them: 64 bytes each
    /// ([`Row::bytes`]), as `tensor-oracle-svc run` writes its rows.
    pub fn row_bytes(&self) -> Vec<u8> {
        self.rows.iter().flat_map(|r| r.bytes()).collect()
    }

    /// The status JSON: `head` (key, JSON value) pairs first, then the
    /// replay's keys (module documentation of `tensor-credit-svc`).
    pub fn status_json(&self, head: &[(&str, String)]) -> String {
        let mut s = String::from("{");
        for (k, v) in head {
            let _ = write!(s, "\"{k}\":{v},");
        }
        let (pos, time) = self.pool().map_or((0, 0), |p| (p.pos(), p.now()));
        let _ = write!(
            s,
            "\"pos\":{pos},\"time\":{time},\"lines\":{},\"stopped\":{},\"fingerprint\":{},\"ringRows\":{}",
            self.lines,
            self.stopped.as_deref().map_or("null".into(), json_str),
            self.fingerprint()
                .map_or("null".into(), |d| format!("\"{}\"", hex(&d))),
            self.rows.len()
        );
        let refused: Vec<String> = self
            .refused
            .iter()
            .map(|r| {
                format!(
                    "{{\"pos\":{},\"time\":{},\"kind\":\"{}\",\"reason\":{}}}",
                    r.pos,
                    r.time,
                    r.kind,
                    json_str(r.reason)
                )
            })
            .collect();
        let _ = write!(s, ",\"refused\":[{}]", refused.join(","));
        if let Some((pool, lines)) = &self.state {
            pool_json(&mut s, pool, lines);
        }
        s.push('}');
        s
    }
}

/// What a market chain's oracle service reads of the pool log: the AMBA moved
/// into its staking list. Each validator's service replays the whole log on
/// its own (the same rules as `tensor-credit-svc`) and takes only the
/// `oracle_in` lines for its market and chain that the pool applied: the pool
/// debited that free AMBA at that log position, once. A line that stops the
/// replay stops this reader too (it then sees nothing more).
#[derive(Clone, Debug, Default)]
pub struct PoolFeed {
    replay: Replay,
    /// Bytes of the log applied (whole lines).
    at: usize,
}

impl PoolFeed {
    pub fn new() -> Self {
        Self::default()
    }

    /// The log as it stands (`bytes`: the whole file; only what is past the
    /// lines already read is new). Returns the newly applied moves into
    /// (`market`, `chain`)'s staking list: (log position, account, amount).
    pub fn read(&mut self, bytes: &[u8], market: u32, chain: &[u8; 32]) -> Vec<(u64, u32, u64)> {
        let mut out = Vec::new();
        while self.replay.stopped.is_none() && self.at < bytes.len() {
            let Some(end) = bytes[self.at..].iter().position(|b| *b == b'\n') else {
                break; // a line being appended
            };
            let Ok(text) = std::str::from_utf8(&bytes[self.at..self.at + end]) else {
                self.replay.stopped = Some("not UTF-8".into());
                break;
            };
            let refused = self.replay.refused.len();
            if self.replay.feed(text).is_err() {
                break;
            }
            self.at += end + 1;
            if let Ok(LogLine {
                pos,
                record:
                    Record::Event(Event::OracleIn {
                        market: m,
                        chain: c,
                        account,
                        amount,
                        ..
                    }),
                ..
            }) = parse_line(text)
            {
                if m == market && c == *chain && self.replay.refused.len() == refused {
                    out.push((pos, account, amount));
                }
            }
        }
        out
    }

    /// The pool as read so far.
    pub fn pool(&self) -> Option<&Pool> {
        self.replay.pool()
    }

    /// Why the reading stopped, if it did.
    pub fn stopped(&self) -> Option<&str> {
        self.replay.stopped.as_deref()
    }
}

/// `text` as a JSON string.
pub fn json_str(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or("null".into(), |v| v.to_string())
}

fn pool_json(s: &mut String, pool: &Pool, lines: &Lines) {
    let p = pool.params();
    let _ = write!(
        s,
        ",\"params\":{{\"rateBps\":{},\"twapSecs\":{},\"maxPriceAge\":{},\"firstHour\":{},\"expiryWindow\":{},\
         \"unbondSecs\":{},\"testPrice\":{}}}",
        p.rate_bps,
        p.twap_secs,
        p.max_price_age,
        p.first_hour,
        p.expiry_window,
        p.unbond_secs,
        p.test_price
    );
    let price = pool.price();
    let _ = write!(
        s,
        ",\"price\":{{\"last\":{},\"lastTs\":{},\"firstTs\":{},\"average\":{},\"fresh\":{},\"lends\":{}}}",
        opt(price.map(|p| p.last)),
        opt(price.map(|p| p.last_ts)),
        opt(price.map(|p| p.first_ts)),
        pool.average(),
        pool.fresh(),
        pool.lends()
    );
    let _ = write!(
        s,
        ",\"pool\":{{\"amba\":{},\"shares\":{},\"activeShares\":{},\"unbondingShares\":{},\"activeAmba\":{},\
         \"epoch\":{}}}",
        pool.amba(),
        pool.shares(),
        pool.active_shares(),
        pool.unbonding_shares(),
        pool.active_amba(),
        pool.epoch()
    );
    let open = pool.open();
    let _ = write!(
        s,
        ",\"capacity\":{},\"lendable\":{},\"lineBps\":{},\"allocated\":{},\"open\":[{}]",
        pool.capacity(),
        pool.lendable(),
        opt(pool.line_bps()),
        pool.allocated(),
        open.iter()
            .map(|m| m.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );
    let targets: BTreeMap<u32, u64> = pool.targets().into_iter().collect();
    let markets: Vec<String> = pool
        .markets()
        .iter()
        .map(|(id, m)| {
            let line = lines
                .last(*id)
                .map_or("null".into(), |l| format!("{{\"n\":{},\"value\":{}}}", l.n, l.value));
            let shortfall = m.shortfall.map_or("null".into(), |f| {
                format!(
                    "{{\"position\":{},\"d\":{},\"r\":{},\"setAside\":{},\"left\":{},\"waiting\":{}}}",
                    f.position,
                    f.d,
                    f.r,
                    opt(f.amba_d),
                    f.left,
                    f.amba_d.is_none()
                )
            });
            format!(
                "{{\"market\":{id},\"expiry\":{},\"open\":{},\"target\":{},\"lent\":{},\"lentPosition\":{},\
                 \"counted\":{},\"settled\":{},\"line\":{line},\"shortfall\":{shortfall}}}",
                m.expiry,
                open.contains(id),
                targets[id],
                m.lent,
                opt(m.lent_position),
                m.counted,
                m.settled
            )
        })
        .collect();
    let _ = write!(s, ",\"markets\":[{}]", markets.join(","));
    let unbond_secs = p.unbond_secs;
    // A carryover placeholder names its Solana owner (unclaimed stake).
    let owner_of: BTreeMap<Id, [u8; 32]> = pool
        .owners()
        .iter()
        .filter(|(_, (_, moved))| !moved)
        .map(|(o, (id, _))| (*id, *o))
        .collect();
    let accounts: Vec<String> = pool
        .accounts()
        .iter()
        .map(|id| {
            let q = pool.position(id);
            let ends = (q.unbonding > 0).then(|| q.unbond_ts.saturating_add(unbond_secs));
            format!(
                "{{\"id\":\"{}\",\"free\":{},\"shares\":{},\"unbonding\":{},\"unbondTs\":{},\"unbondEnds\":{},\
                 \"value\":{}{}{}{}{}}}",
                hex(&id.0),
                pool.free(id),
                q.shares,
                q.unbonding,
                q.unbond_ts,
                opt(ends),
                pool.amba_of(q.shares),
                flow_json(pool.flows().get(id)),
                deposited_json(pool.deposited(id)),
                oracle_json(pool.oracle_by_id.get(id)),
                owner_of
                    .get(id)
                    .map_or(String::new(), |o| format!(",\"carryoverOwner\":\"{}\"", base58(o)))
            )
        })
        .collect();
    let _ = write!(s, ",\"accounts\":[{}]", accounts.join(","));
    let exits: Vec<String> = pool
        .exits()
        .iter()
        .map(|((market, position), e)| {
            format!(
                "{{\"market\":{market},\"position\":{position},\"id\":\"{}\",\"x\":{},\"paid\":{}}}",
                hex(&e.id.0),
                e.x,
                opt(e.paid)
            )
        })
        .collect();
    let _ = write!(
        s,
        ",\"exits\":[{}],\"minted\":{},\"totalAmba\":{}",
        exits.join(","),
        pool.minted(),
        pool.total()
    );
    if !pool.owners().is_empty() {
        let (n, shares, amba) = pool.unclaimed();
        let _ = write!(
            s,
            ",\"unclaimed\":{{\"owners\":{n},\"shares\":{shares},\"amba\":{amba}}}"
        );
    }
    if pool.params().price_feed {
        s.push_str(",\"priceFeed\":\"meteora\"");
    }
    // The spot houses (unified contract 21), only once there is one.
    if !pool.houses.is_empty() {
        let houses: Vec<String> = pool
            .houses
            .iter()
            .map(|(m, h)| {
                format!(
                    "{{\"market\":{m},\"account\":{},\"stepBps\":{},\"windowS\":{},\"bandBps\":{},\
                     \"samples\":{}}}",
                    h.account, h.step_bps, h.window_s, h.band_bps, h.samples
                )
            })
            .collect();
        let _ = write!(s, ",\"houses\":[{}]", houses.join(","));
    }
    // The bridge vault's AMBA (carryover §4), only once an id has some: a log
    // without it keeps its status as it was.
    if !pool.flows().is_empty() {
        let (c, b, o) = pool.flow_totals();
        let _ = write!(
            s,
            ",\"flows\":{{\"carried\":{c},\"bridged\":{b},\"out\":{o},\"supply\":{}}}",
            pool.supply()
        );
    }
    // AMBA deposited on Solana into the pool, only once some came.
    if !pool.deposited.is_empty() {
        let _ = write!(
            s,
            ",\"deposited\":{{\"total\":{},\"supply\":{}}}",
            pool.deposited_total(),
            pool.supply()
        );
    }
    // AMBA to and from staking lists, only once there is some.
    if !pool.oracle.is_empty() {
        let chains: Vec<String> = pool
            .oracle
            .iter()
            .map(|((m, c), f)| {
                format!(
                    "{{\"market\":{m},\"chain\":\"{}\",\"sent\":{},\"returned\":{}}}",
                    hex(c),
                    f.sent,
                    f.returned
                )
            })
            .collect();
        let _ = write!(
            s,
            ",\"oracle\":[{}],\"supply\":{}",
            chains.join(","),
            pool.supply()
        );
    }
}

/// An id's AMBA to and from staking lists as the status's account keys (none
/// without any).
fn oracle_json(f: Option<&OracleFlow>) -> String {
    f.map_or(String::new(), |f| {
        format!(",\"toOracle\":{},\"fromOracle\":{}", f.sent, f.returned)
    })
}

/// AMBA an account deposited on Solana into the pool, as the status's account
/// key (none without any).
fn deposited_json(a: u64) -> String {
    if a == 0 {
        String::new()
    } else {
        format!(",\"deposited\":{a}")
    }
}

/// An account's flows as the status's account keys (none without one).
fn flow_json(f: Option<&Flow>) -> String {
    f.map_or(String::new(), |f| {
        format!(
            ",\"carried\":{},\"bridged\":{},\"out\":{}",
            f.carried, f.bridged, f.out
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mul_div_is_exact_past_128_bits() {
        assert_eq!(mul_div(10, 7, 3), Some(23));
        // (2^127) * 6 / 4 = 3 * 2^127 / 2 ... = 1.5 * 2^127 = 3 * 2^126
        assert_eq!(mul_div(1 << 127, 6, 4), Some(3 << 126));
        // u128::MAX * u128::MAX / u128::MAX = u128::MAX
        assert_eq!(mul_div(u128::MAX, u128::MAX, u128::MAX), Some(u128::MAX));
        // (2^128 - 1) * 2 / 3: (2^129 - 2) / 3 = 226854911280625642308916404954512140970
        assert_eq!(
            mul_div(u128::MAX, 2, 3),
            Some(226_854_911_280_625_642_308_916_404_954_512_140_970)
        );
        assert_eq!(mul_div(u128::MAX, 2, 1), None);
        assert_eq!(mul_div(1, 1, 0), None);
    }
}
