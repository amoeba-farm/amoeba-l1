//! Claims and their challenges, and the council's rulings.
//!
//! Anyone fills an Active head or updates a Live one: a claim is committed
//! with its bond, revealed at a later position of the oracle list (by its
//! reveal deadline, counted in positions as the old port counted blocks), and
//! stays open to bonded challenges until its window ends; a challenge in the
//! last `challenge_extension_secs` pushes the end out so it can be judged, but
//! never past the claim's ruling deadline, fixed by its first challenge.
//! Three council seats rule each challenge, before the deadline. Once the
//! window is over and every challenge ruled, or at the deadline on the
//! rulings it has, the claim resolves (`outcome::resolve_claim`) and every
//! party is paid in that step: an unruled challenge timed out and gets its
//! bond back, and a claim one timed out on stands for its bonds but prints
//! nothing (never vetted). A falling claim costs only its bond; claim
//! challenges never strike the source (source challenges do, [`crate::oracle::sources`]).
//! Claims reveal and finalize in any order: a print decides the contract
//! samples at and after its own source time ([`crate::oracle::samples`]).
use ameba_oracle_heads::outcome::{self, Challenge as Bonded};
use ameba_oracle_heads::{rewards, time};

use crate::oracle::agenda::{self, Task};
use crate::oracle::calls::{File, Reveal, Target};
use crate::oracle::records::{
    heads_backed, Board, Challenge, Claim, ClaimKind, ClaimStatus, Epoch, Head, HeadStatus, Print,
    Ruling, CASE_OPEN, DEFAULT_RULING_DEADLINE_SECS, MAX_LIVE, PRINTS,
};
use crate::oracle::rules as r;
use crate::oracle::samples;
use crate::oracle::setup::evidence;
use crate::oracle::{add, keys, Error, Oracle, Res};
use crate::Id;

/// Positions of the oracle list after its commit before a claim can reveal
/// (the old port counted blocks).
///
/// OPEN: the old port's blocks came at a steady pace; the oracle list's
/// positions come only when a node carries calls (specification §2.5), so
/// the same counts here can mean a different span of time. The numbers are
/// kept as they were; whether the reveal window should count positions,
/// node time, or the staking list's positions is for the owner.
pub const MIN_REVEAL_DELAY: u64 = 1;
/// Positions after that it has to reveal in.
pub const REVEAL_WINDOW: u64 = 150;

/// Domain of [`commitment`].
pub const COMMITMENT_DOMAIN: &[u8] = b"ameba-chain/oracle/claim-v1";

/// What a claim commits to: BLAKE3 of the domain, the head, the sequence,
/// the fetcher and the reveal (borsh, salt included).
pub fn commitment(
    product: &[u8; 32],
    head: u32,
    seq: u32,
    fetcher: &Id,
    reveal: &Reveal,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(COMMITMENT_DOMAIN);
    h.update(product);
    h.update(&head.to_le_bytes());
    h.update(&seq.to_le_bytes());
    h.update(&fetcher.0);
    h.update(&borsh::to_vec(reveal).unwrap_or_default());
    *h.finalize().as_bytes()
}

fn bad() -> Error {
    Error("not in a state for this")
}

pub(crate) fn challenge_bond_floor(bond: u64) -> u64 {
    bond.max(1)
}

/// A case's ruling deadline, fixed as it opens with its window ending at
/// `window_end`.
pub(crate) fn ruling_deadline(board: &Board, window_end: u64) -> Res<u64> {
    let secs = match board.ruling_deadline_secs {
        0 => DEFAULT_RULING_DEADLINE_SECS,
        secs => secs,
    };
    add(window_end, secs)
}

/// The late-challenge rule: less than `extension` left pushes the window's
/// end to `extension` after now, never past the case's `deadline`.
pub(crate) fn extend_window(window_end: u64, now: u64, extension: u64, deadline: u64) -> Res<u64> {
    Ok(window_end.max(add(now, extension)?).min(deadline))
}

pub(crate) fn file_valid(f: &File) -> bool {
    f.reason <= 3 && (f.alternative_value == 0) == (f.alternative_source_ts == 0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    expected_seq: u32,
    kind: ClaimKind,
    commit_hash: &[u8; 32],
    bond: u64,
) -> Res<()> {
    let board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    if expected_seq != head.claim_seq || bond != board.params.claim_bond || *commit_hash == [0; 32]
    {
        return Err(bad());
    }
    let open = match kind {
        ClaimKind::Fill => head.status == HeadStatus::Active && head.open_fill.is_none(),
        ClaimKind::Update => head.status == HeadStatus::Live,
    };
    if !open {
        return Err(Error("the head takes no claim of that kind now"));
    }
    let now = o.now;
    r::sync_head(&board, &mut head, now)?;
    o.list.take_funds(o.currency(product), who, bond)?;
    let seq = head.claim_seq;
    let claim = Claim {
        seq,
        kind,
        status: ClaimStatus::Committed,
        fetcher: *who,
        commit_hash: *commit_hash,
        commit_height: o.height,
        commit_ts: now,
        reveal_deadline_height: o.height.saturating_add(MIN_REVEAL_DELAY + REVEAL_WINDOW),
        bond,
        ..Claim::default()
    };
    head.claim_seq = seq.checked_add(1).ok_or(Error("overflow"))?;
    head.open_claims = head.open_claims.checked_add(1).ok_or(Error("overflow"))?;
    if kind == ClaimKind::Fill {
        head.open_fill = Some(seq);
    }
    o.put(keys::claim(product, head_id, seq), &claim)?;
    o.put(keys::head(product, head_id), &head)?;
    // A commit nobody reveals gets its bond back once its deadline passes.
    agenda::schedule(
        o,
        now.saturating_add(agenda::RETRY_SECS),
        Task::RefundCommit {
            product: *product,
            head: head_id,
            seq,
        },
    )
}

pub(crate) fn reveal(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    seq: u32,
    p: &Reveal,
) -> Res<()> {
    let board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    let mut claim = o.claim(product, head_id, seq)?;
    let now = o.now;
    let lta = head.channel() == ameba_oracle_heads::channels::Channel::Lta;
    let head_open = match claim.kind {
        ClaimKind::Fill => head.status == HeadStatus::Active,
        ClaimKind::Update => head.status == HeadStatus::Live,
    };
    if claim.status != ClaimStatus::Committed
        || claim.fetcher != *who
        || o.height < claim.commit_height.saturating_add(MIN_REVEAL_DELAY)
        || o.height > claim.reveal_deadline_height
        || !head_open
        || p.value == 0
        || p.source_ts == 0
        || p.source_ts > now
        // Observed by the commit: a claim committed before an expiry cannot
        // carry an observation from after it.
        || p.source_ts > claim.commit_ts
        || p.origin == [0; 32]
        || !p.lta.valid()
        || (!lta && !p.lta.is_none())
        // An LTA price counts from its effective date: its claim is a price
        // in effect at its source time.
        || (lta && !p.lta.terms().current_at(p.source_ts))
    {
        return Err(bad());
    }
    if commitment(product, head_id, seq, who, p) != claim.commit_hash {
        return Err(Error("the reveal doesn't match its commitment"));
    }
    evidence(o, &p.evidence)?;
    claim.status = ClaimStatus::Revealed;
    claim.value = p.value;
    claim.source_ts = p.source_ts;
    claim.origin = p.origin;
    claim.lta = p.lta;
    claim.evidence = p.evidence;
    claim.revealed_ts = now;
    claim.window_end_ts = add(now, board.params.challenge_window_secs)?;
    // Its place among the head's reveals: a slot that starts later waits for
    // it.
    r::sync_head(&board, &mut head, now)?;
    claim.reveal_index = head.reveals;
    head.reveals = head.reveals.checked_add(1).ok_or(Error("overflow"))?;
    samples::track(
        &board,
        &mut head,
        [false; crate::oracle::records::RING],
        &claim,
    )?;
    let end = claim.window_end_ts;
    o.put(keys::claim(product, head_id, seq), &claim)?;
    o.put(keys::head(product, head_id), &head)?;
    agenda::schedule(
        o,
        end,
        Task::FinalizeClaim {
            product: *product,
            head: head_id,
            seq,
        },
    )
}

pub(crate) fn challenge(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    seq: u32,
    f: &File,
) -> Res<()> {
    let board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    let mut claim = o.claim(product, head_id, seq)?;
    let now = o.now;
    if claim.status != ClaimStatus::Revealed
        || now >= claim.window_end_ts
        || f.bond < challenge_bond_floor(board.params.challenge_bond)
        || !file_valid(f)
    {
        return Err(bad());
    }
    if claim.challenges.iter().any(|c| c.challenger == *who) {
        return Err(Error("one challenge per challenger"));
    }
    evidence(o, &f.evidence)?;
    o.list.take_funds(o.currency(product), who, f.bond)?;
    let first = claim.challenges.is_empty();
    if first {
        claim.ruling_deadline_ts = ruling_deadline(&board, claim.window_end_ts)?;
    }
    // Unruled, the claim is admitted to no contract.
    r::sync_head(&board, &mut head, now)?;
    let before = samples::admissions(&board, &head, &claim);
    claim.challenges.push(new_challenge(who, f, now));
    let end = claim.window_end_ts;
    claim.window_end_ts = extend_window(
        end,
        now,
        board.params.challenge_extension_secs,
        claim.ruling_deadline_ts,
    )?;
    samples::track(&board, &mut head, before, &claim)?;
    let (extended, deadline) = (claim.window_end_ts, claim.ruling_deadline_ts);
    o.put(keys::claim(product, head_id, seq), &claim)?;
    o.put(keys::head(product, head_id), &head)?;
    let task = Task::FinalizeClaim {
        product: *product,
        head: head_id,
        seq,
    };
    if extended != end {
        agenda::schedule(o, extended, task.clone())?;
    }
    if first {
        // Unruled by then, it resolves on the rulings it has.
        agenda::schedule(o, deadline, task)?;
    }
    Ok(())
}

pub(crate) fn new_challenge(who: &Id, f: &File, now: u64) -> Challenge {
    Challenge {
        challenger: *who,
        reason: f.reason,
        bond: f.bond,
        alternative_value: f.alternative_value,
        alternative_source_ts: f.alternative_source_ts,
        evidence: f.evidence,
        reason_hash: f.reason_hash,
        opened_ts: now,
        ..Challenge::default()
    }
}

/// Three distinct council seats among `signers`, under `expected_epoch`.
pub(crate) fn council(o: &Oracle<'_>, signers: &[Id], expected_epoch: u64) -> Res<u64> {
    let config = o.config()?;
    let seats = config
        .council
        .iter()
        .filter(|s| signers.contains(s))
        .count();
    if seats < 3 || config.council_epoch != expected_epoch || expected_epoch == 0 {
        return Err(Error("a ruling takes three council seats"));
    }
    Ok(config.council_epoch)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rule(
    o: &mut Oracle<'_>,
    signers: &[Id],
    product: &[u8; 32],
    head_id: u32,
    target: Target,
    challenger: &Id,
    ruling: Ruling,
    expected_epoch: u64,
) -> Res<()> {
    let epoch = council(o, signers, expected_epoch)?;
    rule_as(o, epoch, product, head_id, target, challenger, ruling)
}

/// A ruling's effect, once whoever rules has been checked: three seats
/// (legacy, `epoch` theirs) or the stakers' decision (`epoch` 0,
/// [`crate::oracle::stakers`]).
pub(crate) fn rule_as(
    o: &mut Oracle<'_>,
    epoch: u64,
    product: &[u8; 32],
    head_id: u32,
    target: Target,
    challenger: &Id,
    ruling: Ruling,
) -> Res<()> {
    if ruling == Ruling::Pending {
        return Err(Error("a ruling is won or lost"));
    }
    let now = o.now;
    let set = |c: &mut Challenge| -> Res<()> {
        if c.ruling != Ruling::Pending {
            return Err(Error("already ruled"));
        }
        c.ruling = ruling;
        c.ruled_ts = now;
        c.ruled_epoch = epoch;
        Ok(())
    };
    match target {
        Target::Claim(seq) => {
            let mut claim = o.claim(product, head_id, seq)?;
            if claim.status != ClaimStatus::Revealed || now >= claim.ruling_deadline_ts {
                return Err(bad());
            }
            // The last ruling's time decides which contracts may admit it.
            let board = o.board(product)?;
            let mut head = o.head(product, head_id)?;
            r::sync_head(&board, &mut head, now)?;
            let before = samples::admissions(&board, &head, &claim);
            let c = claim
                .challenges
                .iter_mut()
                .find(|c| c.challenger == *challenger)
                .ok_or(Error("no such challenge"))?;
            set(c)?;
            samples::track(&board, &mut head, before, &claim)?;
            let end = claim.window_end_ts;
            o.put(keys::claim(product, head_id, seq), &claim)?;
            o.put(keys::head(product, head_id), &head)?;
            // Ruled after its window: it resolves next.
            agenda::schedule(
                o,
                end.max(now),
                Task::FinalizeClaim {
                    product: *product,
                    head: head_id,
                    seq,
                },
            )
        }
        Target::Source => {
            let mut head = o.head(product, head_id)?;
            if head.case.status != CASE_OPEN || now >= head.case.deadline_ts {
                return Err(bad());
            }
            let c = head
                .case
                .challenges
                .iter_mut()
                .find(|c| c.challenger == *challenger)
                .ok_or(Error("no such challenge"))?;
            set(c)?;
            let end = head.case.window_end_ts;
            o.put(keys::head(product, head_id), &head)?;
            agenda::schedule(
                o,
                end.max(now),
                Task::FinalizeCase {
                    product: *product,
                    head: head_id,
                },
            )
        }
    }
}

/// A standing claim prints (the head synced, the claim still `Revealed`): the
/// open contracts' samples first, then the display ring, and, when it is the
/// head's latest observation by source time and contents, its current value
/// and origin.
fn accept_print(board: &Board, head: &mut Head, claim: &Claim) -> Res<()> {
    samples::print(board, head, claim);
    if head.prints.len() >= PRINTS {
        head.prints.remove(0);
    }
    head.prints.push(Print {
        value: claim.value,
        source_ts: claim.source_ts,
        lta: claim.lta,
        claim_seq: claim.seq,
    });
    head.print_count = head.print_count.checked_add(1).ok_or(Error("overflow"))?;
    if !samples::latest(head, claim) {
        return Ok(());
    }
    head.value = claim.value;
    head.value_source_ts = claim.source_ts;
    head.value_claim_seq = claim.seq;
    head.origin = claim.origin;
    head.lta = claim.lta;
    Ok(())
}

/// Whether a claim can resolve now: revealed, its window over, every
/// challenge ruled or its ruling deadline reached.
pub(crate) fn ready(claim: &Claim, now: u64) -> bool {
    claim.status == ClaimStatus::Revealed
        && now >= claim.window_end_ts
        && (claim.ruled() || now >= claim.ruling_deadline_ts)
}

/// The ruled challenges as `outcome` takes them, with their places among
/// all of them (an unruled one timed out: its bond goes back).
pub(crate) fn bonded(challenges: &[Challenge]) -> (Vec<usize>, Vec<Bonded>) {
    challenges
        .iter()
        .enumerate()
        .filter(|(_, c)| c.ruling != Ruling::Pending)
        .map(|(i, c)| {
            (
                i,
                Bonded {
                    bond: c.bond,
                    won: c.ruling == Ruling::Won,
                },
            )
        })
        .unzip()
}

/// Every challenge that timed out unruled gets its bond back.
pub(crate) fn refund_unruled(
    o: &mut Oracle<'_>,
    product: &[u8; 32],
    challenges: &mut [Challenge],
) -> Res<()> {
    let currency = o.currency(product);
    for c in challenges
        .iter_mut()
        .filter(|c| c.ruling == Ruling::Pending)
    {
        o.list.give_funds(currency, &c.challenger, c.bond)?;
        c.paid_usdc = c.bond;
    }
    Ok(())
}

/// The board's prize epoch for `now`, made if missing.
pub(crate) fn epoch_at(o: &Oracle<'_>, product: &[u8; 32], now: u64) -> Res<(u32, Epoch)> {
    let month = time::month_id(now);
    let epoch = o.get(&keys::epoch(product, month))?.unwrap_or(Epoch {
        start_ts: time::month_start(month),
        end_ts: time::month_start(month + 1),
        ..Epoch::default()
    });
    Ok((month, epoch))
}

/// A claim resolves, in any order: standing, the fetcher takes its bond and
/// every losing challenge bond, its print lands and it earns prize points
/// (none if a challenge timed out: it stands for its bonds alone, or if the
/// board's live list is full for a fill); falling, each winning challenger
/// takes its bond and its share of the claim's, the losers' bonds are held
/// (the old port burned them).
/// Challenges that timed out unruled get their bonds back.
pub(crate) fn finalize(o: &mut Oracle<'_>, product: &[u8; 32], head_id: u32, seq: u32) -> Res<()> {
    let mut claim = o.claim(product, head_id, seq)?;
    let now = o.now;
    if !ready(&claim, now) {
        return Err(Error("the claim can't resolve yet"));
    }
    let mut board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    r::sync_head(&board, &mut head, now)?;
    let before = samples::admissions(&board, &head, &claim);
    head.finalized_reveals = head
        .finalized_reveals
        .checked_add(1)
        .ok_or(Error("overflow"))?;
    let params = board.params.rules();
    let ruled = claim.ruled();
    let (places, ruled_challenges) = bonded(&claim.challenges);
    let resolution = outcome::resolve_claim(claim.bond, &ruled_challenges);
    refund_unruled(o, product, &mut claim.challenges)?;
    let currency = o.currency(product);
    if !resolution.falls {
        o.list
            .give_funds(currency, &claim.fetcher, resolution.to_claimant)?;
        claim.to_claimant = resolution.to_claimant;
        // A full live list cannot take the head: the fill stands for its
        // bonds and the head stays Active for a later one.
        let room = board.live.len() < MAX_LIVE;
        // Activation can be followed by a withdrawal before the fill resolves.
        // A source must still meet the backing floor to become Live.
        let backed = heads_backed(
            head.delegation,
            head.delegators,
            params.floor_activate,
            params.min_delegators,
        );
        let day = (claim.source_ts / 86_400) as u32;
        let prize = match (claim.kind, head.status) {
            // A challenge timed out unruled: never vetted, nothing prints.
            _ if !ruled => 0,
            (ClaimKind::Fill, HeadStatus::Active) if room && backed => {
                accept_print(&board, &mut head, &claim)?;
                head.fill_value = claim.value;
                head.fill_source_ts = claim.source_ts;
                let prize_floor =
                    ((head.fill_source_ts.max(head.posted_ts) / 86_400) as u32).saturating_sub(1);
                head.last_prize_day = head.last_prize_day.max(prize_floor);
                r::make_head_live(&mut board, &mut head, now)?;
                rewards::fill_prize(&params, head.delegation)
            }
            (ClaimKind::Update, HeadStatus::Live) => {
                accept_print(&board, &mut head, &claim)?;
                r::update_live_print(&mut board, &mut head, now)?;
                // One update prize per head per UTC day of source time.
                let no_prize = head.evicted_ts != 0
                    || (claim.source_ts == head.fill_source_ts && claim.value == head.fill_value);
                if day > head.last_prize_day && !no_prize {
                    head.last_prize_day = day;
                    rewards::update_prize(&params, head.delegation)
                } else {
                    0
                }
            }
            // A source retired after a contract's cutoff stays eligible
            // there: its update still prints for it, with no prize.
            (ClaimKind::Update, HeadStatus::Retired) => {
                accept_print(&board, &mut head, &claim)?;
                0
            }
            // The head retired or expired while the claim was open, or no
            // live source fits: its bonds settle, but it prints nothing.
            _ => 0,
        };
        claim.status = ClaimStatus::Stood;
        claim.epoch = time::month_id(now);
        if prize > 0 {
            claim.prize_points = prize;
            let (month, mut epoch) = epoch_at(o, product, now)?;
            epoch.prize_points = add(epoch.prize_points, prize)?;
            epoch.claims = epoch.claims.checked_add(1).ok_or(Error("overflow"))?;
            o.put(keys::epoch(product, month), &epoch)?;
        }
    } else {
        claim.status = ClaimStatus::Fell;
        claim.bonds_held = resolution.burned;
        for (&i, paid) in places.iter().zip(&resolution.to_challengers) {
            if *paid > 0 {
                let c = &mut claim.challenges[i];
                o.list.give_funds(currency, &c.challenger, *paid)?;
                c.paid_usdc = *paid;
            }
        }
        if resolution.burned > 0 {
            o.list.hold_funds(currency, resolution.burned)?;
            board.cash_held = add(board.cash_held, resolution.burned)?;
        }
    }
    samples::track(&board, &mut head, before, &claim)?;
    r::close_claim(&mut head, seq, claim.kind == ClaimKind::Fill)?;
    claim.finalized_ts = now;
    o.put(keys::claim(product, head_id, seq), &claim)?;
    o.put(keys::head(product, head_id), &head)?;
    o.put(keys::board(product), &board)
}

/// A commit never revealed by its deadline: its bond goes back.
pub(crate) fn refund(o: &mut Oracle<'_>, product: &[u8; 32], head_id: u32, seq: u32) -> Res<()> {
    let mut claim = o.claim(product, head_id, seq)?;
    if claim.status != ClaimStatus::Committed || o.height <= claim.reveal_deadline_height {
        return Err(Error("the commit can still reveal"));
    }
    let board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    let now = o.now;
    r::sync_head(&board, &mut head, now)?;
    o.list
        .give_funds(o.currency(product), &claim.fetcher, claim.bond)?;
    claim.status = ClaimStatus::Expired;
    claim.finalized_ts = now;
    r::close_claim(&mut head, seq, claim.kind == ClaimKind::Fill)?;
    o.put(keys::claim(product, head_id, seq), &claim)?;
    o.put(keys::head(product, head_id), &head)
}
