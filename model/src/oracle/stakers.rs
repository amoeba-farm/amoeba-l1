//! The oracle list with no council seats and no operator
//! (`tensor/release/docs/oracle.md`, section 2).
//!
//! The council is the stakers, and the operator's role (a Solana-era
//! necessity) is done automatically by the chain itself.
//!
//! - A challenge opens a **ruling case**; stakers vote by their stake at the
//!   staking position the filing node names; at the case's close the
//!   decision applies Heads' ruling as three seats' `Rule` did.
//! - A period past expiry and unsettled may get a **value case**: the
//!   decided value is the stake-weighted median of the values voted.
//! - A human choice the operator made (boards, items, components,
//!   parameters, the ruling deadline) is a **proposal** case: passed, the
//!   call runs at the close with the authority the operator had.
//! - The operator's calendar duties are **automatic**: each board's next
//!   period is opened, and listed once the board can list, at the
//!   first node at or after their time.
//!
//! Every case is decided in node time, by [`super::OracleList::tick`], with
//! its close as the decision's time, before Heads' agenda.
use std::collections::BTreeMap;

use borsh::{BorshDeserialize, BorshSerialize};

use crate::oracle::calls::{Call, Decision, ListedMix, Target};
use crate::oracle::records::{Ruling, CASE_OPEN};
use crate::oracle::{claims, contracts, setup, Error, Oracle, PeriodKind, PeriodStatus, Res};
use crate::vote::{Snapshot, Tally, VoteParams};
use crate::Id;

/// A board whose calendar runs itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct AutoBoard {
    pub product: [u8; 32],
    /// The listing base. Quarters after the first use the previous settled value.
    pub base: u64,
    /// `SettlementTarget` code of its contracts.
    pub target: u8,
}

/// The owner's parameters. Test values only.
#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct StakersParams {
    pub vote: VoteParams,
    /// How long a case takes votes, in node time.
    pub vote_secs: u64,
    pub boards: Vec<AutoBoard>,
}

#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Subject {
    Ruling {
        product: [u8; 32],
        head: u32,
        target: Target,
        challenger: Id,
    },
    Value {
        product: [u8; 32],
        expiry: u64,
    },
    Proposal(Decision),
}

#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub enum Outcome {
    /// Won (a ruling: the challenger won) or passed.
    Yes,
    No,
    Value(u64),
    /// No side reached the quorum and threshold.
    Undecided,
    /// Decided, but the rules refused to carry it out at the close (the
    /// claim was resolved, the oracle settled first, the call failed).
    Void,
}

#[derive(Clone, Debug, PartialEq, Eq, BorshSerialize, BorshDeserialize)]
pub struct Case {
    pub subject: Subject,
    pub tally: Tally,
    pub opened: u64,
    pub close: u64,
    pub outcome: Option<Outcome>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stakers {
    pub params: StakersParams,
    pub cases: BTreeMap<u64, Case>,
    pub next: u64,
    /// The stakers' fallback values: (product, expiry) -> (value, the oracle
    /// position it was decided at).
    pub fallback: BTreeMap<([u8; 32], u64), (u64, u64)>,
    /// True only while a passed proposal or an automatic duty runs.
    pub authorised: bool,
}

impl Stakers {
    pub fn new(params: StakersParams) -> Res<Self> {
        if !params.vote.valid() || params.vote_secs == 0 {
            return Err(Error("invalid stake-vote parameters"));
        }
        Ok(Self {
            params,
            cases: BTreeMap::new(),
            next: 0,
            fallback: BTreeMap::new(),
            authorised: false,
        })
    }
}

fn stakers<'a>(o: &'a mut Oracle<'_>) -> Res<&'a mut Stakers> {
    o.list
        .stakers
        .as_mut()
        .ok_or(Error("this oracle list has a council of seats (legacy)"))
}

fn open(o: &mut Oracle<'_>, subject: Subject, snapshot: Snapshot, close: u64) -> Res<u64> {
    let opened = o.now;
    let s = stakers(o)?;
    let id = s.next;
    s.next += 1;
    s.cases.insert(
        id,
        Case {
            subject,
            tally: Tally::open(snapshot),
            opened,
            close,
            outcome: None,
        },
    );
    Ok(id)
}

/// After a challenge was filed: its ruling case, closing `vote_secs` later
/// and always before Heads' ruling deadline.
pub(crate) fn open_ruling(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    head: u32,
    target: Target,
    challenger: &Id,
    snapshot: Snapshot,
) -> Res<()> {
    let deadline = match target {
        Target::Claim(seq) => o.claim(product, head, seq)?.ruling_deadline_ts,
        Target::Source => {
            let h = o.head(product, head)?;
            if h.case.status != CASE_OPEN {
                return Err(Error("no open case"));
            }
            h.case.deadline_ts
        }
    };
    let vote_secs = stakers(o)?.params.vote_secs;
    let close = o
        .now
        .saturating_add(vote_secs)
        .min(deadline.saturating_sub(1));
    if close <= o.now {
        return Err(Error("no time left to vote"));
    }
    let subject = Subject::Ruling {
        product: *product,
        head,
        target,
        challenger: *challenger,
    };
    open(o, subject, snapshot, close).map(|_| ())
}

pub(crate) fn open_value(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    expiry: u64,
    snapshot: Snapshot,
) -> Res<()> {
    let period = o
        .list
        .period_at(&contracts::period_address(product, expiry))
        .ok_or(Error("no such period"))?;
    if o.now < expiry {
        return Err(Error("not expired"));
    }
    if period.status == PeriodStatus::Settled {
        return Err(Error("the oracle has settled the period"));
    }
    let s = stakers(o)?;
    if s.fallback.contains_key(&(*product, expiry)) {
        return Err(Error("a fallback value is decided"));
    }
    let pending = s.cases.values().any(|c| {
        c.outcome.is_none()
            && c.subject
                == Subject::Value {
                    product: *product,
                    expiry,
                }
    });
    if pending {
        return Err(Error("a value case is open"));
    }
    let vote_secs = s.params.vote_secs;
    let close = o.now.saturating_add(vote_secs);
    open(
        o,
        Subject::Value {
            product: *product,
            expiry,
        },
        snapshot,
        close,
    )
    .map(|_| ())
}

pub(crate) fn propose(o: &mut Oracle<'_>, decision: &Decision, snapshot: Snapshot) -> Res<()> {
    let vote_secs = stakers(o)?.params.vote_secs;
    let close = o.now.saturating_add(vote_secs);
    open(o, Subject::Proposal(decision.clone()), snapshot, close).map(|_| ())
}

fn open_case<'a>(o: &'a mut Oracle<'_>, case: u64) -> Res<&'a mut Case> {
    let now = o.now;
    let c: &mut Case = stakers(o)?
        .cases
        .get_mut(&case)
        .ok_or(Error("no such case"))?;
    if c.outcome.is_some() || now >= c.close {
        return Err(Error("the case is closed"));
    }
    Ok(c)
}

pub(crate) fn vote(o: &mut Oracle<'_>, who: &Id, case: u64, yes: bool) -> Res<()> {
    let c = open_case(o, case)?;
    if matches!(c.subject, Subject::Value { .. }) {
        return Err(Error("a value case takes values"));
    }
    c.tally.vote(who, yes)
}

pub(crate) fn vote_value(o: &mut Oracle<'_>, who: &Id, case: u64, value: u64) -> Res<()> {
    let c = open_case(o, case)?;
    if !matches!(c.subject, Subject::Value { .. }) {
        return Err(Error("not a value case"));
    }
    c.tally.vote_value(who, value)
}

/// Decides every case whose close is at or before `now`, in case order,
/// each at its close. A decision the rules refuse leaves the list as it
/// was and the case `Void`.
pub(crate) fn decide_due(o: &mut Oracle<'_>) -> Res<usize> {
    let Some(s) = o.list.stakers.as_ref() else {
        return Ok(0);
    };
    let now = o.now;
    let due: Vec<u64> = s
        .cases
        .iter()
        .filter(|(_, c)| c.outcome.is_none() && c.close <= now)
        .map(|(id, _)| *id)
        .collect();
    let params = s.params.vote;
    for id in &due {
        let case = o.list.stakers.as_ref().expect("checked").cases[id].clone();
        let mut next = o.list.clone();
        let outcome = {
            let mut at = Oracle {
                list: &mut next,
                now: case.close,
                height: o.height,
            };
            carry_out(&mut at, &case, &params)
        };
        let outcome = match outcome {
            Ok(outcome) => {
                *o.list = next;
                outcome
            }
            Err(_) => Outcome::Void,
        };
        let s = o.list.stakers.as_mut().expect("checked");
        s.authorised = false;
        s.cases.get_mut(id).expect("due").outcome = Some(outcome);
    }
    Ok(due.len())
}

fn carry_out(o: &mut Oracle<'_>, case: &Case, p: &VoteParams) -> Res<Outcome> {
    match &case.subject {
        Subject::Ruling {
            product,
            head,
            target,
            challenger,
        } => {
            let Some(won) = case.tally.decided(p) else {
                // Heads' path for an unruled challenge applies at its deadline.
                return Ok(Outcome::Undecided);
            };
            let ruling = if won { Ruling::Won } else { Ruling::Lost };
            claims::rule_as(o, 0, product, *head, *target, challenger, ruling)?;
            Ok(if won { Outcome::Yes } else { Outcome::No })
        }
        Subject::Value { product, expiry } => {
            let Some(value) = case.tally.median(p) else {
                return Ok(Outcome::Undecided);
            };
            let period = o
                .list
                .period_at(&contracts::period_address(product, *expiry))
                .ok_or(Error("no such period"))?;
            if period.status == PeriodStatus::Settled {
                return Err(Error("the oracle settled first"));
            }
            let height = o.height;
            stakers(o)?
                .fallback
                .insert((*product, *expiry), (value, height));
            Ok(Outcome::Value(value))
        }
        Subject::Proposal(decision) => match case.tally.decided(p) {
            None => Ok(Outcome::Undecided),
            Some(false) => Ok(Outcome::No),
            Some(true) => {
                authorised(o, &decision.call())?;
                Ok(Outcome::Yes)
            }
        },
    }
}

/// Runs an operator's call with the operator's authority: a passed
/// proposal, an automatic duty, or the genesis setup.
pub(crate) fn authorised(o: &mut Oracle<'_>, call: &Call) -> Res<()> {
    stakers(o)?.authorised = true;
    let ctx = crate::oracle::Ctx {
        now: o.now,
        height: o.height,
        signer: Id::default(),
        signers: vec![],
    };
    struct NoStake;
    impl crate::StakeView for NoStake {
        fn pointed(&self, _: &Id, _: &crate::Source) -> u64 {
            0
        }
    }
    let r = crate::oracle::calls::run(o, &ctx, call, &NoStake);
    stakers(o)?.authorised = false;
    r
}

/// The next quarter boundary strictly after `now`.
pub fn next_quarter(now: u64) -> u64 {
    use ameba_oracle_heads::time::{contract_quarter, quarter_start};
    let (year, quarter) = contract_quarter(now + 1);
    if quarter == 4 {
        quarter_start(year + 1, 1)
    } else {
        quarter_start(year, quarter + 1)
    }
}

/// Open the upcoming quarter, or the next weekly contract after settlement. Every
/// Forming period whose listing time has come is listed once the board can
/// list (tried again at each node until then).
pub(crate) fn calendar(o: &mut Oracle<'_>) -> Res<usize> {
    let Some(s) = o.list.stakers.as_ref() else {
        return Ok(0);
    };
    let boards = s.params.boards.clone();
    let mut done = 0;
    for b in &boards {
        if o.board(&b.product).is_err() {
            continue;
        }
        let latest = o.list.latest_period(&b.product);
        let create = match latest {
            Some(p) if p.kind() == PeriodKind::Weekly => {
                (p.status == PeriodStatus::Settled).then(|| Call::CreateWeeklyPeriod {
                    product: b.product,
                    planned_listing_ts: o.now,
                    expiry_ts: crate::time::next_weekly_expiry(p.expiry_ts),
                })
            }
            _ => {
                let expiry = next_quarter(o.now);
                // A board listed ahead of its quarter already has its later period.
                latest
                    .is_none_or(|p| p.expiry_ts < expiry)
                    .then_some(Call::CreateQuarterPeriod {
                        product: b.product,
                        planned_listing_ts: o.now,
                        expiry_ts: expiry,
                    })
            }
        };
        if create.is_some_and(|call| try_authorised(o, &call)) {
            done += 1;
        }
        let forming: Vec<(u64, u64)> = o
            .list
            .periods
            .values()
            .filter(|p| {
                p.product_id == b.product
                    && p.status == PeriodStatus::Forming
                    && p.effective_listing_ts == 0
                    && p.planned_listing_ts <= o.now
            })
            .map(|p| (p.expiry_ts, p.planned_listing_ts))
            .collect();
        for (expiry, _) in forming {
            if list_automatically(o, b, expiry) {
                done += 1;
            }
        }
    }
    Ok(done)
}

fn try_authorised(o: &mut Oracle<'_>, call: &Call) -> bool {
    let mut next = o.list.clone();
    let ok = {
        let mut at = Oracle {
            list: &mut next,
            now: o.now,
            height: o.height,
        };
        authorised(&mut at, call).is_ok()
    };
    if ok {
        *o.list = next;
    }
    ok
}

/// The listing's every input from the list: the board's items' mixes, the
/// sealed terms carrying their commitment, and the base for this listing.
fn list_automatically(o: &mut Oracle<'_>, b: &AutoBoard, expiry: u64) -> bool {
    let Ok(board) = o.board(&b.product) else {
        return false;
    };
    // A new weekly listing fixes its opening from the new week's reference print.
    // The gateway publishes that observation only once the signed successor opens.
    if PeriodKind::of_expiry(expiry) == PeriodKind::Weekly
        && o.list
            .period(&b.product, expiry.saturating_sub(crate::time::WEEK))
            .is_some()
        && board.live.iter().any(|l| {
            o.head(&b.product, l.head_id)
                .is_ok_and(|h| h.value_source_ts < expiry - crate::time::WEEK)
        })
    {
        return false;
    }
    let mixes: Vec<ListedMix> = board
        .items
        .iter()
        .map(|i| ListedMix {
            mix: i.mix,
            basis: i.basis,
        })
        .collect();
    let kind = PeriodKind::of_expiry(expiry);
    let start = kind.start(expiry);
    let listed: Vec<([u8; 32], ListedMix)> = board
        .items
        .iter()
        .zip(&mixes)
        .map(|(i, m)| (i.bucket_id, *m))
        .collect();
    let commitment = contracts::mix_commitment(&b.product, start, &listed);
    let hex: String = commitment.iter().map(|x| format!("{x:02x}")).collect();
    let terms = format!("{{\"mixCommitment\":\"{hex}\"}}").into_bytes();
    let terms_hash = setup::commitment(setup::SEALED, &terms).unwrap_or_default();
    let base = match kind {
        PeriodKind::Weekly => b.base, // Each week measures change from its new listing.
        PeriodKind::Quarter => o
            .list
            .periods
            .values()
            .filter(|p| p.product_id == b.product && p.status == PeriodStatus::Settled)
            .max_by_key(|p| p.expiry_ts)
            .map(|p| p.settlement_value)
            .unwrap_or(b.base),
    };
    let calls = [
        Call::Seal {
            kind: setup::SEALED,
            bytes: terms,
        },
        Call::ListContract {
            product: b.product,
            expiry_ts: expiry,
            base,
            target: b.target,
            terms: terms_hash,
            mixes,
        },
    ];
    let mut next = o.list.clone();
    let ok = {
        let mut at = Oracle {
            list: &mut next,
            now: o.now,
            height: o.height,
        };
        calls.iter().all(|c| authorised(&mut at, c).is_ok())
    };
    if ok {
        *o.list = next;
    }
    ok
}
