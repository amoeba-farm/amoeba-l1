//! The test network's ordered log: the **test sequencer** and the **fake
//! price feed** (`tensor/release/docs/oracle.md`).
//!
//! TEST ONLY. The sequencer stands in for agreement on the lists' events,
//! which is not built (§1.2): it decides the order of every node and the
//! time each oracle node carries. The feed is fake, by the owner's leave
//! (17 November: "fake price info is fine for now"): seeded, deterministic
//! sources whose claims go through the oracle's own commit and reveal, a
//! rogue print challenged and ruled by the stakers, and the settlement
//! formed by the oracle's 7-day window or decided by the stakers' fallback.
//! Nothing here is bypassed: every value reaches a row through the rules.
//!
//! The default product is RAMX (only RAMX, NANDX and BATX exist); `Config::product` names another.
use sha2::{Digest, Sha256};

use crate::oracle::calls::{commitment, File, Reveal};
use crate::oracle::records::{ClaimKind, HeadStatus, Item, Lta, Params};
use crate::oracle::stakers::{next_quarter, AutoBoard, StakersParams};
use crate::oracle::{Call, PeriodKind};
use crate::reference;
use crate::service::{Entry, Genesis, Log, Market, Service};
use crate::stake::{Event, LockMode, Target};
use crate::validators::{validator_id, ValidatorParams, ROOT_BYTES};
use crate::vote::VoteParams;
use crate::{Error, Id, Res, Source};

/// 2026-12-01 00:00 UTC.
pub const T0: u64 = 1_796_083_200;
/// The card market the test runs use (`tests/runtime_kernel_gpu.py`: rows
/// for market 7).
pub const MARKET: u32 = 7;
/// The card terms the runner gives `tc_runtime_settle` by default.
pub const LO_VALUE: u64 = 700_000;
pub const VALUE_PER_TICK: u64 = 1_000;
pub const K: u64 = 1_000;
/// The first contract's base by default (1.000000 at value decimals 6). `Config::base` gives another: the service's
/// markets list at 100,000,000 (100, the Solana board's base), which the derived terms [0, 200,000, 2,000] put at
/// tick 500.
pub const BASE: u64 = 1_000_000;
pub const HEADS: u32 = 3;
const ROUND_SECS: u64 = 6 * 3_600;

/// RAMX's product id in the test network: its ticker, zero-padded.
pub fn ramx() -> [u8; 32] {
    let mut p = [0u8; 32];
    p[..4].copy_from_slice(b"RAMX");
    p
}

/// A test account by name.
pub fn account(name: &str) -> Id {
    Id(Sha256::digest(format!("amoeba/tensor/test-account/{name}").as_bytes()).into())
}

/// A product id from its ticker (RAMX, NANDX, BATX), zero-padded as [`ramx`].
pub fn product(ticker: &str) -> [u8; 32] {
    let mut p = [0u8; 32];
    p[..ticker.len()].copy_from_slice(ticker.as_bytes());
    p
}

/// The ticker of a product id (its bytes up to the first zero).
pub fn ticker(product: &[u8; 32]) -> String {
    let end = product.iter().position(|&b| b == 0).unwrap_or(32);
    String::from_utf8_lossy(&product[..end]).into_owned()
}

fn spec_bytes(product: &[u8; 32], head: u32) -> Vec<u8> {
    format!("{} test source {head}: a fake feed", ticker(product)).into_bytes()
}

fn live_spec_bytes(product: &[u8; 32], head: u32) -> Vec<u8> {
    format!(
        "{} index feed {head}: the value the index reporter fetched, at the leader's clock",
        ticker(product)
    )
    .into_bytes()
}

fn spec(product: &[u8; 32], head: u32) -> [u8; 32] {
    Sha256::digest(spec_bytes(product, head)).into()
}

fn spec_for(scenario: Scenario, product: &[u8; 32], head: u32) -> [u8; 32] {
    Sha256::digest(spec_bytes_for(scenario, product, head)).into()
}

fn spec_bytes_for(scenario: Scenario, product: &[u8; 32], head: u32) -> Vec<u8> {
    if scenario == Scenario::Live {
        live_spec_bytes(product, head)
    } else {
        spec_bytes(product, head)
    }
}

pub fn source(head: u32) -> Source {
    source_of(&ramx(), head)
}

pub fn source_of(product: &[u8; 32], head: u32) -> Source {
    Source {
        product: *product,
        head,
        spec: spec(product, head),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scenario {
    /// The oracle settles on its 7-day window.
    Oracle,
    /// The stakers decide a fallback value before the oracle's cutoff.
    Fallback,
    /// LIVE (production): the genesis and the sources' setup only, no fake
    /// prices. The values come later, at the leader's clock, from the index
    /// reporter (`tensor-oracle-svc run --inbox`): one source per product on
    /// the Spot channel, the board's one item on Spot 100% / Contract 0 /
    /// LTA 0 on an assumed basis (the mix the Solana mainnet RAMX and NANDX
    /// contracts listed with on 2026-11-13).
    Live,
}

/// The sources a scenario posts: [`HEADS`], or one (the reporter's) when live.
/// With a board definition ([`Config::board`]), its sources: [`heads_for`].
pub fn heads_of(scenario: Scenario) -> u32 {
    if scenario == Scenario::Live {
        1
    } else {
        HEADS
    }
}

/// The sources a configuration posts: its board definition's, else [`heads_of`].
pub fn heads_for(cfg: &Config) -> u32 {
    cfg.board
        .as_ref()
        .map_or(heads_of(cfg.scenario), |b| b.sources.len() as u32)
}

/// Source `h`'s spec under a configuration: its board definition's, else the scenario's.
fn spec_in(cfg: &Config, h: u32) -> [u8; 32] {
    match &cfg.board {
        Some(b) => b.sources[h as usize].spec_hash(),
        None => spec_for(cfg.scenario, &cfg.product, h),
    }
}

/// The fetcher account whose claims carry the fed values (bonds from its genesis cash).
pub fn fetcher() -> Id {
    account("fetcher")
}

/// The account whose pokes advance the oracle's clock.
pub fn keeper() -> Id {
    account("keeper")
}

/// Who holds the AMBA and how the validators are staked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// The fixtures' default: equal validators, 600k own + 400k delegated
    /// each, two stakers who vote. Every recorded value is under this.
    Equal,
    /// The reference profile (`crate::reference`): owner 20% locked, users
    /// 60%, misc 20%; `participation_bps` of each user's AMBA staked.
    Reference {
        lock: LockMode,
        participation_bps: u64,
    },
}

/// The market's terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarketTerms {
    /// The card's default: lo_value 700,000, value_per_tick 1,000, k 1,000.
    Card,
    /// What collateral requires: the settlement record's Q1 terms
    /// (`settle::Terms::derived`): lo_value 0, value_per_tick 200,000,
    /// k 2,000.
    Collateral,
    /// The given terms (lo_value, value_per_tick, k): the service gateway's market definition, which its
    /// sinks are opened with (`tests/testnet/cb/service/genesis.py` TERMS).
    Given(u64, u64, u64),
}

/// What the test network's validators are given.
#[derive(Clone, Debug)]
pub struct Config {
    pub seed: u64,
    pub scenario: Scenario,
    /// The test validators' Falcon roots, in their order.
    pub roots: Vec<[u8; ROOT_BYTES]>,
    /// Each validator's own and delegated bond.
    pub own: u64,
    pub delegated: u64,
    /// Validators (by index) that are never approved: for the refusal path.
    pub unapproved: Vec<usize>,
    /// Validators (by index) bonded one unit short of the minimum.
    pub short: Vec<usize>,
    pub profile: Profile,
    pub terms: MarketTerms,
    /// The reference profile under L1: how many of the first roots are the
    /// owner's validators, its stake split evenly across them (default 1).
    pub owner_validators: usize,
    /// The product the board, its sources and the market are for (default RAMX).
    pub product: [u8; 32],
    /// The card market the lists derive rows for (default [`MARKET`]).
    pub market: u32,
    /// The log's start (default [`T0`]).
    pub t0: u64,
    /// The market's expiry (default the quarter boundary after `t0`): its definition's, on the service.
    pub expiry: Option<u64>,
    /// Where the fake feed's level starts (default 500,000): the service starts it mid-grid of the card's terms.
    pub start_level: u64,
    /// The board's base (default [`BASE`]): the contract's value at its listing, which then moves with the sources'
    /// change since the listing.
    pub base: u64,
    /// TEST ONLY (stand-in runs of users' calls, `crate::user`): market-chain accounts 1..=N with this much oracle
    /// cash and this much AMBA in the genesis, (N, cash, amba). None in production: users fund their own.
    pub test_users: Option<(u32, u64, u64)>,
    /// LIVE: the board as a definition (`crate::board`, `tensor/model/boards/`): its items, components, parameters
    /// and sources instead of the one-item, one-source live board. Its product is [`Config::product`].
    pub board: Option<crate::board::BoardDef>,
}

impl Config {
    pub fn new(seed: u64, scenario: Scenario, roots: Vec<[u8; ROOT_BYTES]>) -> Self {
        Self {
            seed,
            scenario,
            roots,
            own: 600_000,
            delegated: 400_000,
            unapproved: vec![],
            short: vec![],
            profile: Profile::Equal,
            terms: MarketTerms::Card,
            owner_validators: 1,
            product: ramx(),
            market: MARKET,
            t0: T0,
            expiry: None,
            start_level: 500_000,
            base: BASE,
            test_users: None,
            board: None,
        }
    }

    /// The market expiry supplied by the gateway, or the initial expiry under its schedule.
    pub fn expiry(&self) -> u64 {
        self.expiry.unwrap_or_else(|| match &self.board {
            Some(b) if b.schedule == PeriodKind::Weekly => b.first_expiry(self.t0),
            _ => next_quarter(self.t0),
        })
    }
}

/// A stand-in root for model-only use: the kernels' first byte, then bytes
/// of `n`. Not a Falcon key.
pub fn stand_in_root(n: u8) -> [u8; ROOT_BYTES] {
    let mut r = [n.wrapping_add(1); ROOT_BYTES];
    r[0] = 9;
    r
}

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A whole number in `[-span, span]`.
    fn spread(&mut self, span: u64) -> i64 {
        (self.next() % (2 * span + 1)) as i64 - span as i64
    }
}

/// The test sequencer: builds the log node by node, running the rules
/// itself to see what its participants would see (claim numbers, case
/// numbers).
pub struct Sequencer {
    pub service: Service,
    pub log: Log,
    now: u64,
    product: [u8; 32],
}

impl Sequencer {
    fn new(genesis: Genesis, product: [u8; 32]) -> Res<Self> {
        Ok(Self {
            service: Service::new(&genesis)?,
            product,
            now: genesis.time,
            log: Log {
                genesis,
                entries: Vec::new(),
            },
        })
    }

    fn push(&mut self, e: Entry) -> Res<()> {
        let refused = self.service.refused.len();
        self.service.apply(&e)?;
        if let Some((_, i, err)) = self.service.refused.get(refused) {
            let _ = i;
            return Err(*err);
        }
        self.log.entries.push(e);
        Ok(())
    }

    fn stake(&mut self, events: Vec<(Id, Event)>) -> Res<()> {
        self.push(Entry::Stake { events })
    }

    /// An oracle node `secs` after the last.
    fn oracle(&mut self, secs: u64, calls: Vec<(Vec<Id>, Call)>) -> Res<()> {
        self.now += secs;
        let time = self.now;
        self.push(Entry::Oracle { time, calls })
    }

    fn poke_at(&mut self, time: u64) -> Res<()> {
        let secs = time.saturating_sub(self.now);
        self.oracle(secs, vec![(vec![account("keeper")], Call::Poke)])
    }

    fn head(&self, h: u32) -> Option<crate::oracle::records::Head> {
        self.service.lists.oracle_now().head(&self.product, h)
    }

    fn last_case(&self) -> u64 {
        self.service
            .lists
            .oracle_now()
            .stakers()
            .expect("stakers")
            .next
            - 1
    }
}

fn params(scenario: Scenario) -> Params {
    Params {
        min_delegators: 1,
        floor_post: 100,
        alpha_bps: 0,
        floor_activate: 100,
        beta_bps: 0,
        claim_bond: 10,
        challenge_bond: 10,
        challenge_window_secs: match scenario {
            Scenario::Oracle | Scenario::Live => 100,
            // The oracle's cutoff two hours after expiry, so the stakers'
            // value case (one hour) is decided first.
            Scenario::Fallback => 7_200,
        },
        challenge_extension_secs: 10,
        base_fill_prize: 5,
        base_update_prize: 2,
        prize_cut_bps: 1_000,
        min_settle_weight: 1,
        ..Params::default()
    }
}

/// The test network's genesis: balances, the validator and stake-vote test
/// parameters, cash, and the RAMX board with three components.
pub fn genesis(cfg: &Config) -> Genesis {
    let product = cfg.product;
    let expiry = cfg.expiry();
    let mut balances = vec![
        (account("staker-1"), 10_000_000),
        (account("staker-2"), 10_000_000),
    ];
    for i in 0..cfg.roots.len() {
        balances.push((account(&format!("validator-{i}")), 2_000_000));
        balances.push((account(&format!("delegator-{i}")), 2_000_000));
    }
    let heads = heads_for(cfg);
    for h in 0..heads {
        balances.push((account(&format!("proposer-{h}")), 10_000));
    }
    let (mut validators, mut lock) = (ValidatorParams::TEST, None);
    if let Profile::Reference { lock: mode, .. } = cfg.profile {
        balances = reference::balances();
        validators = reference::PARAMS;
        lock = Some(reference::lock(mode));
    }
    let (lo_value, value_per_tick, k) = match cfg.terms {
        MarketTerms::Card => (LO_VALUE, VALUE_PER_TICK, K),
        MarketTerms::Collateral => {
            let t = crate::settle::Terms::derived(product, expiry);
            (t.lo_value, t.value_per_tick, t.k)
        }
        MarketTerms::Given(lo, vpt, k) => (lo, vpt, k),
    };
    // A board definition makes up no money: a locked board's house claims carry no bond (`claimBond` 0) and an open
    // board has no house sources at all; USDC reaches the oracle list only through OP_ORACLE_IN. The built-in boards
    // (tests, the fake feed) keep their genesis cash for the house's bonds and the rogue print's challenge.
    let mut cash = vec![];
    if cfg.board.is_none() {
        cash.push((account("fetcher"), 1_000_000));
        cash.push((account("challenger"), 1_000_000));
        for h in 0..heads {
            let p = match cfg.profile {
                Profile::Equal => account(&format!("proposer-{h}")),
                Profile::Reference { .. } => reference::user(999 - h as usize),
            };
            cash.push((p, 1_000_000));
        }
    }
    if let Some((n, user_cash, user_amba)) = cfg.test_users {
        for a in 1..=n {
            let id = crate::user::account_id(a);
            cash.push((id, user_cash));
            balances.push((id, user_amba));
        }
    }
    let setup = if let Some(b) = &cfg.board {
        assert_eq!(
            b.product_id(),
            product,
            "the board definition is for the configuration's product"
        );
        assert_eq!(
            expiry,
            b.first_expiry(cfg.t0),
            "the market and board expiries must agree"
        );
        assert!(cfg.t0 < expiry, "the board starts before its expiry");
        let mut calls = b.setup();
        calls.push(match b.schedule {
            PeriodKind::Quarter => Call::CreateQuarterPeriod {
                product,
                planned_listing_ts: cfg.t0,
                expiry_ts: expiry,
            },
            PeriodKind::Weekly => Call::CreateWeeklyPeriod {
                product,
                planned_listing_ts: cfg.t0,
                expiry_ts: expiry,
            },
        });
        calls
    } else {
        default_setup(cfg, product, heads)
    };
    Genesis {
        time: cfg.t0,
        balances,
        validators,
        cash,
        stakers: StakersParams {
            vote: VoteParams::TEST,
            vote_secs: 3_600,
            boards: vec![AutoBoard {
                product,
                base: cfg.base,
                target: 1,
            }],
        },
        setup,
        markets: vec![Market {
            market: cfg.market,
            product,
            expiry,
            lo_value,
            value_per_tick,
            k,
        }],
        lock,
    }
}

/// The one-item board of the scenarios without a definition.
fn default_setup(cfg: &Config, product: [u8; 32], heads: u32) -> Vec<Call> {
    let mut setup = vec![Call::InitBoard {
        product,
        params: params(cfg.scenario),
        items: vec![Item {
            bucket_id: [1; 32],
            weight_bps: 10_000,
            mix: if cfg.scenario == Scenario::Live {
                [10_000, 0, 0]
            } else {
                [5_000, 3_000, 2_000]
            },
            basis: 1,
        }],
    }];
    for c in 0..3u8 {
        let bytes = format!("{} component {c}: a test sentence", ticker(&product)).into_bytes();
        let sentence = Sha256::digest(&bytes).into();
        setup.push(Call::Seal { kind: 2, bytes });
        setup.push(Call::SetComponent {
            product,
            index: c,
            sentence,
        });
    }
    for h in 0..heads {
        setup.push(Call::Seal {
            kind: 2,
            bytes: spec_bytes_for(cfg.scenario, &product, h),
        });
    }
    setup
}

/// The test network's log.
pub fn test_log(cfg: &Config) -> Res<Log> {
    let mut s = Sequencer::new(genesis(cfg), cfg.product)?;
    let expiry = cfg.expiry();
    let product = cfg.product;
    let (s1, s2) = (account("staker-1"), account("staker-2"));
    let fetcher = account("fetcher");
    let mut rng = Rng(cfg.seed);

    let proposer = |h: u32| match cfg.profile {
        Profile::Equal => account(&format!("proposer-{h}")),
        Profile::Reference { .. } => reference::user(999 - h as usize),
    };
    match cfg.profile {
        Profile::Equal => {
            // ---- validators qualify: stake, register, bond, approval, configure.
            s.stake(vec![
                (s1, Event::Stake { amount: 10_000_000 }),
                (s2, Event::Stake { amount: 10_000_000 }),
            ])?;
            for (i, root) in cfg.roots.iter().enumerate() {
                let (v, d) = (
                    account(&format!("validator-{i}")),
                    account(&format!("delegator-{i}")),
                );
                let validator = validator_id(root);
                let delegated = cfg.delegated - u64::from(cfg.short.contains(&i));
                s.stake(vec![
                    (v, Event::Stake { amount: cfg.own }),
                    (d, Event::Stake { amount: delegated }),
                    (
                        v,
                        Event::Register {
                            root: *root,
                            site: Sha256::digest(format!("test site {i}").as_bytes()).into(),
                        },
                    ),
                    (
                        v,
                        Event::Bond {
                            validator,
                            amount: cfg.own,
                        },
                    ),
                    (
                        d,
                        Event::Bond {
                            validator,
                            amount: delegated,
                        },
                    ),
                ])?;
                if !cfg.unapproved.contains(&i) {
                    s.stake(vec![
                        (
                            s1,
                            Event::Approve {
                                validator,
                                approve: true,
                            },
                        ),
                        (
                            s2,
                            Event::Approve {
                                validator,
                                approve: true,
                            },
                        ),
                    ])?;
                }
            }
            s.stake(vec![(account("keeper"), Event::Configure)])?;
        }
        // The reference profile: the committee derived from the owner's
        // distribution; approvals by the largest stakers that reach the
        // quorum. `unapproved` and `short` do not apply.
        Profile::Reference {
            lock,
            participation_bps,
        } => {
            let mut setup = reference::Setup::from_roots_split(
                lock,
                participation_bps,
                &cfg.roots,
                cfg.owner_validators,
            );
            setup.source_proposers = HEADS as usize;
            s.stake(setup.stakes())?;
            s.stake(setup.registrations())?;
            s.stake(setup.bonds())?;
            let approvals = setup.approvals(s.service.lists.stake_now())?;
            s.stake(approvals)?;
            s.stake(vec![(account("keeper"), Event::Configure)])?;
        }
    }
    // The stakers who vote on the oracle's cases: as few of the largest as
    // reach the quorum (in the Equal profile, the two stakers).
    let voters: Vec<Id> = match cfg.profile {
        Profile::Equal => vec![s1, s2],
        Profile::Reference { .. } => {
            reference::approvers(&s.service.lists.stake_now().snapshot()?, &VoteParams::TEST)
        }
    };

    // ---- the sources: staked, pointed, posted.
    let heads = heads_for(cfg);
    assert!(
        cfg.board.is_none() || cfg.scenario == Scenario::Live,
        "a board definition is live: its values come from the reporter"
    );
    let mut events = vec![];
    for h in 0..heads {
        let p = proposer(h);
        events.push((p, Event::Stake { amount: 1_000 }));
        events.push((
            p,
            Event::Point {
                target: Target::Source(Source {
                    product,
                    head: h,
                    spec: spec_in(cfg, h),
                }),
                amount: 1_000,
            },
        ));
    }
    // An open quarter's board has no house sources: nothing to stake or post (the users' heads come later).
    if !events.is_empty() {
        s.stake(events)?;
    }
    let posts: Vec<_> = (0..heads)
        .map(|h| {
            (
                vec![proposer(h)],
                Call::PostHead {
                    product,
                    expected_head: h,
                    component: cfg
                        .board
                        .as_ref()
                        .map_or(h as u8, |b| b.sources[h as usize].component()),
                    access_class: 0,
                    amount: 1_000,
                    spec: spec_in(cfg, h),
                    name: if let Some(b) = &cfg.board {
                        b.sources[h as usize].name.clone()
                    } else if cfg.scenario == Scenario::Live {
                        format!("{} index feed {h}", ticker(&product))
                    } else {
                        format!("{} test source {h}", ticker(&product))
                    },
                },
            )
        })
        .collect();
    if !posts.is_empty() {
        s.oracle(60, posts)?;
    }
    if cfg.scenario == Scenario::Live {
        // The values come live (the reporter, through the leader's inbox); so does the time (its pokes).
        return Ok(s.log);
    }

    // ---- the feed: a level that walks, each source near it, every six
    // hours; one rogue print, challenged and ruled by the stakers.
    let mut level: u64 = cfg.start_level;
    let rogue_round = 20;
    let mut round = 0u32;
    loop {
        let mut commits = vec![];
        let mut reveals = vec![];
        let time = s.now + if round == 0 { 60 } else { ROUND_SECS };
        if time >= expiry {
            break;
        }
        // About ±1% a round.
        level = (level as i64 + level as i64 * rng.spread(100) / 10_000) as u64;
        for h in 0..HEADS {
            let head = s.head(h).ok_or(Error("no head"))?;
            if head.open_claims > 0 {
                continue;
            }
            let kind = if head.status == HeadStatus::Live {
                ClaimKind::Update
            } else {
                ClaimKind::Fill
            };
            let mut value = (level as i64 + level as i64 * rng.spread(20) / 10_000) as u64;
            if round == rogue_round && h == 2 {
                value *= 3;
            }
            let reveal = Reveal {
                value,
                source_ts: time,
                origin: [10 + h as u8; 32],
                lta: Lta::default(),
                salt: rng.next().to_le_bytes().repeat(4).try_into().expect("32"),
                evidence: Default::default(),
            };
            let seq = head.claim_seq;
            commits.push((
                vec![fetcher],
                Call::Commit {
                    product,
                    head: h,
                    expected_seq: seq,
                    kind,
                    commit_hash: commitment(&product, h, seq, &fetcher, &reveal),
                    bond: 10,
                },
            ));
            reveals.push((
                vec![fetcher],
                Call::Reveal {
                    product,
                    head: h,
                    seq,
                    reveal,
                },
            ));
        }
        if commits.is_empty() {
            s.poke_at(time)?;
        } else {
            s.oracle(time - s.now, commits)?;
            s.oracle(1, reveals)?;
        }
        if round == rogue_round {
            let seq = s.head(2).ok_or(Error("no head"))?.claim_seq - 1;
            s.oracle(
                1,
                vec![(
                    vec![account("challenger")],
                    Call::ChallengeClaim {
                        product,
                        head: 2,
                        seq,
                        file: File {
                            bond: 10,
                            reason: 0,
                            alternative_value: 0,
                            alternative_source_ts: 0,
                            evidence: Default::default(),
                            reason_hash: [3; 32],
                        },
                    },
                )],
            )?;
            let case = s.last_case();
            s.oracle(
                1,
                voters
                    .iter()
                    .map(|v| (vec![*v], Call::Vote { case, yes: true }))
                    .collect(),
            )?;
        }
        round += 1;
    }

    // ---- expiry: the close; then the settlement.
    s.poke_at(expiry)?;
    match cfg.scenario {
        Scenario::Oracle | Scenario::Live => {
            let cutoff = expiry + params(cfg.scenario).challenge_window_secs;
            s.poke_at(cutoff + 1)?;
        }
        Scenario::Fallback => {
            s.oracle(
                1,
                vec![(
                    vec![voters[0]],
                    Call::OpenValueCase {
                        product,
                        expiry_ts: expiry,
                    },
                )],
            )?;
            let case = s.last_case();
            s.oracle(1, {
                let mut calls: Vec<(Vec<Id>, Call)> = voters
                    .iter()
                    .map(|v| {
                        (
                            vec![*v],
                            Call::VoteValue {
                                case,
                                // 1.012345 x the base (1,012,345 at the default base).
                                value: cfg.base / 1_000_000 * 1_012_345,
                            },
                        )
                    })
                    .collect();
                // A dissenting vote (the Equal profile's validator-0).
                if cfg.profile == Profile::Equal {
                    calls.push((
                        vec![account("validator-0")],
                        Call::VoteValue {
                            case,
                            value: cfg.base / 2 * 3,
                        },
                    ));
                }
                calls
            })?;
            s.poke_at(expiry + 1 + 3_600)?;
            let cutoff = expiry + params(cfg.scenario).challenge_window_secs;
            s.poke_at(cutoff + 1)?;
        }
    }
    Ok(s.log)
}
