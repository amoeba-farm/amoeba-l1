//! What can be asked of the oracle. A board is named by its product id, a
//! head by its board and number, a claim by its head and sequence; the
//! signer is whoever acts (the staker, the fetcher, the challenger, the
//! funder), the genesis-named operator for setup, three council seats for a
//! ruling or a change of seats.
use borsh::{BorshDeserialize, BorshSerialize};

use crate::{Id, StakeView};

use crate::oracle::records::{ClaimKind, Currency, Evidence, Item, Lta, Params, Ruling};
use crate::oracle::{Ctx, Error, Oracle, Res};

pub use crate::oracle::claims::commitment;

/// A contract item's quarter mix as listed.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListedMix {
    pub mix: [u16; 3],
    /// `MixBasis` code.
    pub basis: u8,
}

/// A claim's reveal: what it commits to.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct Reveal {
    pub value: u64,
    pub source_ts: u64,
    pub origin: [u8; 32],
    pub lta: Lta,
    pub salt: [u8; 32],
    pub evidence: Evidence,
}

/// A challenge as filed.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct File {
    pub bond: u64,
    /// `ChallengeReason` code.
    pub reason: u8,
    /// A claim challenge's alternative print (0 and 0: none).
    pub alternative_value: u64,
    pub alternative_source_ts: u64,
    pub evidence: Evidence,
    pub reason_hash: [u8; 32],
}

/// What a ruling rules on.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Claim(u32),
    Source,
}

#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub enum Call {
    // ---------------------------------------------- three council seats
    /// The council's five seats, signed by three of the current ones under
    /// `expected_epoch`, as a ruling is (owner decision 4; the old port took
    /// the chain's admin).
    SetCouncil {
        seats: Vec<Id>,
        expected_epoch: u64,
    },
    // ----------------------------------------------------- the operator
    /// A product's board with its items (each brings its three components).
    InitBoard {
        product: [u8; 32],
        params: Params,
        items: Vec<Item>,
    },
    SetBoardParams {
        product: [u8; 32],
        expected_version: u32,
        params: Params,
    },
    /// An item's weight, mix and basis, or a new item at the end.
    SetItem {
        product: [u8; 32],
        index: u8,
        item: Item,
    },
    /// A component's target sentence (a sealed object).
    SetComponent {
        product: [u8; 32],
        index: u8,
        sentence: [u8; 32],
    },
    /// A Forming period at a quarter boundary.
    CreateQuarterPeriod {
        product: [u8; 32],
        planned_listing_ts: u64,
        expiry_ts: u64,
    },
    /// A contract on the period: the board frozen into it, the period Live.
    ListContract {
        product: [u8; 32],
        expiry_ts: u64,
        base: u64,
        /// `SettlementTarget` code.
        target: u8,
        /// The listing terms (a sealed object carrying the mix commitment).
        terms: [u8; 32],
        mixes: Vec<ListedMix>,
    },
    // --------------------------------------------------------- anyone
    /// Bytes sealed as an object of `kind` (2: committed by their SHA-256).
    Seal {
        kind: u8,
        bytes: Vec<u8>,
    },
    /// Nothing: a node may exist only to carry time, so that what fell due
    /// is done ([`crate::oracle::OracleList::tick`], specification §2).
    Poke,
    /// The signer's stake pointed at the source `(product, head, spec)` in
    /// the staking list that no head can take as backing (there is no such
    /// head, its specification is another, or it takes no delegation):
    /// admitted and released at once, so the staking list gives it back and
    /// it can never be admitted later (specification §5.2).
    Bounce {
        product: [u8; 32],
        head: u32,
        spec: [u8; 32],
        amount: u64,
    },
    /// A new head, its proposer's first delegation `amount`, admitted from
    /// the stake pointed at it in the staking list.
    PostHead {
        product: [u8; 32],
        expected_head: u32,
        component: u8,
        access_class: u8,
        amount: u64,
        spec: [u8; 32],
        name: String,
    },
    /// `amount` more on the signer's delegation, admitted from the stake
    /// pointed at the head in the staking list.
    Delegate {
        product: [u8; 32],
        head: u32,
        amount: u64,
    },
    Undelegate {
        product: [u8; 32],
        head: u32,
        amount: u64,
    },
    /// Brings `owner`'s delegation up to date and releases what its cooldown
    /// and escrow free (anyone); the staking list returns it on `Settle`.
    Sync {
        product: [u8; 32],
        head: u32,
        owner: Id,
    },
    /// An Open head past its time to fill.
    Expire {
        product: [u8; 32],
        head: u32,
    },
    /// A claim's commitment with its bond.
    Commit {
        product: [u8; 32],
        head: u32,
        expected_seq: u32,
        kind: ClaimKind,
        commit_hash: [u8; 32],
        bond: u64,
    },
    Reveal {
        product: [u8; 32],
        head: u32,
        seq: u32,
        reveal: Reveal,
    },
    ChallengeClaim {
        product: [u8; 32],
        head: u32,
        seq: u32,
        file: File,
    },
    ChallengeSource {
        product: [u8; 32],
        head: u32,
        file: File,
    },
    /// Three council seats' ruling on `challenger`'s challenge.
    Rule {
        product: [u8; 32],
        head: u32,
        target: Target,
        challenger: Id,
        ruling: Ruling,
        expected_epoch: u64,
    },
    FinalizeClaim {
        product: [u8; 32],
        head: u32,
        seq: u32,
    },
    /// A commit never revealed: its bond back.
    RefundCommit {
        product: [u8; 32],
        head: u32,
        seq: u32,
    },
    FinalizeCase {
        product: [u8; 32],
        head: u32,
    },
    /// A contract past expiry and its challenge window settles, and its
    /// period with it.
    SettleContract {
        product: [u8; 32],
        expiry_ts: u64,
    },
    /// USDC to the board: prizes, then its delegators.
    Fund {
        product: [u8; 32],
        amount: u64,
    },
    ClaimRewards {
        product: [u8; 32],
        head: u32,
    },
    ClaimPrize {
        product: [u8; 32],
        head: u32,
        seq: u32,
    },
    /// The operator: the board's ruling deadline (seconds after a window,
    /// nonzero).
    SetRulingDeadline {
        product: [u8; 32],
        secs: u64,
    },
    /// Anyone: an ended month's prize money no prize can claim joins the
    /// current month's pool, once.
    RollOverPrizes {
        product: [u8; 32],
        month: u32,
    },
    // ------------------------- the stakers (`crate::oracle::stakers`)
    /// A staker's vote on a ruling or a proposal.
    Vote {
        case: u64,
        yes: bool,
    },
    /// A staker's value in a value case.
    VoteValue {
        case: u64,
        value: u64,
    },
    /// Anyone: a value case for a period past expiry and unsettled.
    OpenValueCase {
        product: [u8; 32],
        expiry_ts: u64,
    },
    /// Anyone: one of the operator's old choices, for the stakers to decide.
    Propose {
        decision: Decision,
    },
    // ------------------------- oracle cash (tensor/release/docs/oracle.md section 8)
    /// `amount` the signer's account moved from its collateral into the oracle on the chain (`OP_ORACLE_IN`): its
    /// oracle cash. Only the leader's service submits it, each backed by that request at its position
    /// (`crate::user::CallNotes::backs`); no user's call note may carry one.
    CashIn {
        amount: u64,
    },
    /// The signer's `amount` of oracle cash back to its collateral on the chain: the next `OP_ORACLE_OUT`.
    CashOut {
        amount: u64,
    },
    // ------------------------- the house's revenue (docs/oracle.md)
    /// The house maker's revenue on this market chain, which the chain moved from the credit owner's row into the
    /// oracle once its contract settled (import `OP_HOUSE_REVENUE`, `crate::user`): the signer's (the credit owner's
    /// account) oracle cash grows by `amount`, as a CashIn's, and the same amount funds `product`'s board, as a Fund
    /// (Heads spec section 4: the prize cut to this month's prize pool, the rest to the delegators of live sources).
    /// Only the leader's service submits it, backed by that import at its position (`crate::user::CallNotes::backs`);
    /// no user's call note may carry one.
    HouseRevenue {
        product: [u8; 32],
        amount: u64,
    },
    /// A Forming weekly period. Appended to preserve the existing Borsh tags.
    CreateWeeklyPeriod {
        product: [u8; 32],
        planned_listing_ts: u64,
        expiry_ts: u64,
    },
    // ------------------------- AMBA boards (`records::Currency`)
    /// The operator (at genesis, or a passed proposal): `product`'s board
    /// takes and pays AMBA, not USDC. Only on a board no money has touched.
    SetBoardCurrency {
        product: [u8; 32],
        currency: Currency,
    },
    /// The signer's `amount` of AMBA in the oracle's hands back to the
    /// staking list, where [`crate::stake::Event::CollectOracle`] credits it.
    WithdrawAmba {
        amount: u64,
    },
}

/// The operator's old human choices, now the stakers' (`Call::Propose`).
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    InitBoard {
        product: [u8; 32],
        params: Params,
        items: Vec<Item>,
    },
    SetBoardParams {
        product: [u8; 32],
        expected_version: u32,
        params: Params,
    },
    SetItem {
        product: [u8; 32],
        index: u8,
        item: Item,
    },
    SetComponent {
        product: [u8; 32],
        index: u8,
        sentence: [u8; 32],
    },
    SetRulingDeadline {
        product: [u8; 32],
        secs: u64,
    },
    SetBoardCurrency {
        product: [u8; 32],
        currency: Currency,
    },
}

impl Decision {
    /// The call it runs once passed.
    pub fn call(&self) -> Call {
        match self.clone() {
            Decision::InitBoard {
                product,
                params,
                items,
            } => Call::InitBoard {
                product,
                params,
                items,
            },
            Decision::SetBoardParams {
                product,
                expected_version,
                params,
            } => Call::SetBoardParams {
                product,
                expected_version,
                params,
            },
            Decision::SetItem {
                product,
                index,
                item,
            } => Call::SetItem {
                product,
                index,
                item,
            },
            Decision::SetComponent {
                product,
                index,
                sentence,
            } => Call::SetComponent {
                product,
                index,
                sentence,
            },
            Decision::SetRulingDeadline { product, secs } => {
                Call::SetRulingDeadline { product, secs }
            }
            Decision::SetBoardCurrency { product, currency } => {
                Call::SetBoardCurrency { product, currency }
            }
        }
    }
}

/// The calls the old port kept for the chain's admin are the operator's.
pub(crate) fn operator(o: &Oracle<'_>, ctx: &Ctx) -> Res<()> {
    if let Some(s) = &o.list.stakers {
        // No operator: a passed proposal, an automatic duty or genesis.
        return if s.authorised {
            Ok(())
        } else {
            Err(Error("there is no operator: the stakers decide"))
        };
    }
    if ctx.signer != o.list.operator() {
        return Err(Error("only the operator"));
    }
    Ok(())
}

pub(crate) fn run(o: &mut Oracle<'_>, ctx: &Ctx, call: &Call, stake: &dyn StakeView) -> Res<()> {
    use crate::oracle::{claims, contracts, delegation, rewards, setup, sources, stakers};
    let who = &ctx.signer;
    let by_stakers = o.list.stakers.is_some();
    if by_stakers && matches!(call, Call::SetCouncil { .. } | Call::Rule { .. }) {
        return Err(Error("no council seats: the stakers decide"));
    }
    // AMBA this signer sent from the staking list since its last call is the
    // oracle's to use now (an AMBA board's bonds and funding come from it).
    o.list.admit_amba(stake, who)?;
    match call {
        Call::Vote { case, yes } => stakers::vote(o, who, *case, *yes),
        Call::VoteValue { case, value } => stakers::vote_value(o, who, *case, *value),
        Call::OpenValueCase { product, expiry_ts } => {
            stakers::open_value(o, product, *expiry_ts, stake.snapshot())
        }
        Call::Propose { decision } => stakers::propose(o, decision, stake.snapshot()),
        Call::SetCouncil {
            seats,
            expected_epoch,
        } => {
            claims::council(o, &ctx.signers, *expected_epoch)?;
            setup::set_council(o, seats)
        }
        Call::Poke => Ok(()),
        Call::Bounce {
            product,
            head,
            spec,
            amount,
        } => delegation::bounce(o, who, product, *head, spec, *amount, stake),
        Call::InitBoard {
            product,
            params,
            items,
        } => {
            operator(o, ctx)?;
            setup::init_board(o, product, params, items)
        }
        Call::SetBoardParams {
            product,
            expected_version,
            params,
        } => {
            operator(o, ctx)?;
            setup::set_board_params(o, product, *expected_version, params)
        }
        Call::SetItem {
            product,
            index,
            item,
        } => {
            operator(o, ctx)?;
            setup::set_item(o, product, *index, item)
        }
        Call::SetComponent {
            product,
            index,
            sentence,
        } => {
            operator(o, ctx)?;
            setup::set_component(o, product, *index, sentence)
        }
        Call::CreateQuarterPeriod {
            product,
            planned_listing_ts,
            expiry_ts,
        } => {
            operator(o, ctx)?;
            contracts::create_quarter_period(o, product, *planned_listing_ts, *expiry_ts)
        }
        Call::CreateWeeklyPeriod {
            product,
            planned_listing_ts,
            expiry_ts,
        } => {
            operator(o, ctx)?;
            contracts::create_weekly_period(o, product, *planned_listing_ts, *expiry_ts)
        }
        Call::ListContract {
            product,
            expiry_ts,
            base,
            target,
            terms,
            mixes,
        } => {
            operator(o, ctx)?;
            contracts::list_contract(o, who, product, *expiry_ts, *base, *target, terms, mixes)
        }
        Call::Seal { kind, bytes } => setup::seal(o, who, *kind, bytes),
        Call::PostHead {
            product,
            expected_head,
            component,
            access_class,
            amount,
            spec,
            name,
        } => delegation::post_head(
            o,
            who,
            product,
            *expected_head,
            *component,
            *access_class,
            *amount,
            spec,
            name,
            stake,
        ),
        Call::Delegate {
            product,
            head,
            amount,
        } => delegation::delegate(o, who, product, *head, *amount, stake),
        Call::Undelegate {
            product,
            head,
            amount,
        } => delegation::undelegate(o, who, product, *head, *amount),
        Call::Sync {
            product,
            head,
            owner,
        } => delegation::sync(o, product, *head, owner),
        Call::Expire { product, head } => delegation::expire(o, product, *head),
        Call::Commit {
            product,
            head,
            expected_seq,
            kind,
            commit_hash,
            bond,
        } => claims::commit(
            o,
            who,
            product,
            *head,
            *expected_seq,
            *kind,
            commit_hash,
            *bond,
        ),
        Call::Reveal {
            product,
            head,
            seq,
            reveal,
        } => claims::reveal(o, who, product, *head, *seq, reveal),
        Call::ChallengeClaim {
            product,
            head,
            seq,
            file,
        } => {
            claims::challenge(o, who, product, *head, *seq, file)?;
            if by_stakers {
                stakers::open_ruling(
                    o,
                    product,
                    *head,
                    Target::Claim(*seq),
                    who,
                    stake.snapshot(),
                )?;
            }
            Ok(())
        }
        Call::ChallengeSource {
            product,
            head,
            file,
        } => {
            sources::challenge(o, who, product, *head, file)?;
            if by_stakers {
                stakers::open_ruling(o, product, *head, Target::Source, who, stake.snapshot())?;
            }
            Ok(())
        }
        Call::Rule {
            product,
            head,
            target,
            challenger,
            ruling,
            expected_epoch,
        } => claims::rule(
            o,
            &ctx.signers,
            product,
            *head,
            *target,
            challenger,
            *ruling,
            *expected_epoch,
        ),
        Call::FinalizeClaim { product, head, seq } => claims::finalize(o, product, *head, *seq),
        Call::RefundCommit { product, head, seq } => claims::refund(o, product, *head, *seq),
        Call::FinalizeCase { product, head } => sources::finalize(o, product, *head),
        Call::SettleContract { product, expiry_ts } => contracts::settle(o, product, *expiry_ts),
        Call::Fund { product, amount } => rewards::fund(o, who, product, *amount),
        Call::ClaimRewards { product, head } => rewards::claim_rewards(o, who, product, *head),
        Call::ClaimPrize { product, head, seq } => {
            rewards::claim_prize(o, who, product, *head, *seq)
        }
        Call::SetRulingDeadline { product, secs } => {
            operator(o, ctx)?;
            setup::set_ruling_deadline(o, product, *secs)
        }
        Call::RollOverPrizes { product, month } => rewards::roll_over_prizes(o, product, *month),
        Call::CashIn { amount } => o.list.take_in(who, *amount),
        Call::CashOut { amount } => o.list.pay_out(who, *amount),
        Call::HouseRevenue { product, amount } => rewards::house_revenue(o, who, product, *amount),
        Call::SetBoardCurrency { product, currency } => {
            operator(o, ctx)?;
            setup::set_board_currency(o, product, *currency)
        }
        Call::WithdrawAmba { amount } => o.list.return_amba(who, *amount),
    }
}
