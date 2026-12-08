//! The transitions every call shares (`tensor/release/docs/oracle.md` section 9), on decoded
//! records; the calls load, check who may act, and store.
//!
//! # Time
//!
//! A head and each of its delegations keep a live-gated running integral of
//! their weight-bearing amount: amount times the overlap of the time held with
//! the head's live interval `[live_ts, retired_ts)`. Every change of a
//! delegation's amount changes its head's `delegation` by the same amount at
//! the same time, so the head's integral is the sum of its delegations'.
//! Before anything changes an amount both are brought up to `now`
//! ([`sync_head`], [`sync_delegation`]), which also captures the integral at
//! each open contract's listing and freeze the first time it is touched after
//! them (the amount was constant since the last touch, so the value at the
//! boundary is exact).
//!
//! # Strikes
//!
//! A strike is recorded on the head with the case that caused it: its number
//! and the contract generations unsettled when it opened ([`record_strike`]).
//! Each delegation applies the strikes it has not applied yet on its next
//! [`sync_delegation`], to the parts of it exposed to that case, and the
//! slashed AMBA is returned as `burned` (the old port burned it; the oracle
//! list now adds it to the delegation's backing as slashed, held and never
//! paid out, owner decision 6). Exposure is ordered by case numbers and contract
//! generations, never by timestamps or slots. The proposer's part of a
//! falling source case is taken at resolution ([`slash_proposer`]).
//!
//! # Rewards
//!
//! The board's reward index grows with each funding over `live_delegation`.
//! Each live entry encodes its head's own index (`reward_offset`), which
//! advances only while the head earns; a retiring head freezes its index. A
//! delegation earns its weight over its head's index.
use ameba_oracle_heads::{channels, liability, rewards, thresholds, Params, BPS};

use crate::oracle::keys::Key;
use crate::oracle::records::{
    heads_backed, Board, Capture, Delegation, Head, HeadStatus, Live, Samples, Strike,
    CAPTURE_FREEZE, CAPTURE_JOINED, CAPTURE_LISTING, CAPTURE_MEMBER, HELD_MASKS, MAX_LIVE, RING,
    SLOT_ACCUMULATING, STRIKES,
};
use crate::oracle::{add, sub, Error, Res};

fn bad() -> Error {
    Error("not in a state for this")
}

fn overflow() -> Error {
    Error("overflow")
}

/// Seconds of `[from, to)` inside the live interval (`retired_ts` 0: still
/// live).
pub fn live_overlap(from: u64, to: u64, live_ts: u64, retired_ts: u64) -> u64 {
    if live_ts == 0 {
        return 0;
    }
    let start = from.max(live_ts);
    let end = if retired_ts == 0 {
        to
    } else {
        to.min(retired_ts)
    };
    end.saturating_sub(start)
}

pub fn integral_at(
    integral: u128,
    amount: u64,
    since: u64,
    at: u64,
    live_ts: u64,
    retired_ts: u64,
) -> Res<u128> {
    let held = u128::from(amount)
        .checked_mul(u128::from(live_overlap(since, at, live_ts, retired_ts)))
        .ok_or_else(overflow)?;
    integral.checked_add(held).ok_or_else(overflow)
}

/// The integral at a boundary `at` from one last synced at `since`: before
/// creation it was 0; a boundary between creation and the last sync was
/// captured already, so getting here then is a bug.
fn boundary_value(
    integral: u128,
    amount: u64,
    since: u64,
    created: u64,
    at: u64,
    live: (u64, u64),
) -> Res<u128> {
    if since <= at {
        integral_at(integral, amount, since, at, live.0, live.1)
    } else if created > at {
        Ok(0)
    } else {
        Err(bad())
    }
}

/// Captures for every open slot the boundaries passed since the last touch.
#[allow(clippy::too_many_arguments)]
fn capture(
    board: &Board,
    captures: &mut [Capture],
    integral: u128,
    amount: u64,
    since: u64,
    created: u64,
    live: (u64, u64),
    now: u64,
) -> Res<()> {
    for (slot, c) in board.slots.iter().zip(captures.iter_mut()) {
        if !slot.open() {
            continue;
        }
        if c.period != slot.period {
            *c = Capture {
                period: slot.period,
                ..Capture::default()
            };
        }
        for (flag, at) in [
            (CAPTURE_LISTING, slot.listing_ts),
            (CAPTURE_FREEZE, slot.freeze_ts),
        ] {
            if c.flags & flag == 0 && now >= at {
                let v = boundary_value(integral, amount, since, created, at, live)?;
                if flag == CAPTURE_LISTING {
                    c.listing = v;
                } else {
                    c.freeze = v;
                }
                c.flags |= flag;
            }
        }
    }
    Ok(())
}

/// Brings a head's integral up to `now`, capturing boundaries and starting
/// the samples of a contract new to its slot ([`crate::oracle::samples::restart`]).
/// Call before changing its delegation, its live interval, its claims or a
/// claim's admission.
pub fn sync_head(board: &Board, head: &mut Head, now: u64) -> Res<()> {
    if now < head.accrual.since_ts {
        return Err(bad());
    }
    if head.samples.len() != board.slots.len() {
        head.samples.resize(board.slots.len(), Samples::default());
    }
    for i in 0..board.slots.len() {
        if board.slots[i].open() && head.captures[i].period != board.slots[i].period {
            crate::oracle::samples::restart(board, head, i);
        } else if !board.slots[i].open() {
            head.samples[i].waiting = 0;
        }
    }
    let live = (head.live_ts, head.retired_ts);
    let (integral, amount, since, created) = (
        head.accrual.integral,
        head.delegation,
        head.accrual.since_ts,
        head.posted_ts,
    );
    capture(
        board,
        &mut head.captures,
        integral,
        amount,
        since,
        created,
        live,
        now,
    )?;
    for (i, c) in head.captures.iter_mut().enumerate() {
        if board.member(i, head.head_id) {
            c.flags |= CAPTURE_MEMBER;
        } else {
            c.flags &= !CAPTURE_MEMBER;
        }
    }
    head.accrual.integral = integral_at(integral, amount, since, now, live.0, live.1)?;
    head.accrual.since_ts = now;
    Ok(())
}

/// A claim closes: one fewer open; a fill frees the head for the next.
pub fn close_claim(head: &mut Head, seq: u32, fill: bool) -> Res<()> {
    head.open_claims = head.open_claims.checked_sub(1).ok_or_else(bad)?;
    if fill && head.open_fill == Some(seq) {
        head.open_fill = None;
    }
    Ok(())
}

pub fn sync_delegation_accrual(
    board: &Board,
    head: &Head,
    d: &mut Delegation,
    now: u64,
) -> Res<()> {
    if now < d.accrual.since_ts {
        return Err(bad());
    }
    let live = (head.live_ts, head.retired_ts);
    let (integral, amount, since, created) = (
        d.accrual.integral,
        d.weight(),
        d.accrual.since_ts,
        d.created_ts,
    );
    capture(
        board,
        &mut d.captures,
        integral,
        amount,
        since,
        created,
        live,
        now,
    )?;
    for (slot, c) in board.slots.iter().zip(d.captures.iter_mut()) {
        if c.period == slot.period {
            c.gen = slot.gen;
        }
    }
    d.accrual.integral = integral_at(integral, amount, since, now, live.0, live.1)?;
    d.accrual.since_ts = now;
    Ok(())
}

/// A head's integral over a contract's window: freeze less listing.
pub fn head_window_integral(
    head: &Head,
    slot: usize,
    period: &Key,
    listing_ts: u64,
    freeze_ts: u64,
) -> Res<u128> {
    let c = head.captures.get(slot).filter(|c| c.period == *period);
    let live = (head.live_ts, head.retired_ts);
    let at = |flag: u8, boundary: u64| -> Res<u128> {
        match c {
            Some(c) if c.flags & flag != 0 => Ok(if flag == CAPTURE_LISTING {
                c.listing
            } else {
                c.freeze
            }),
            _ => boundary_value(
                head.accrual.integral,
                head.delegation,
                head.accrual.since_ts,
                head.posted_ts,
                boundary,
                live,
            ),
        }
    };
    let listing = at(CAPTURE_LISTING, listing_ts)?;
    let freeze = at(CAPTURE_FREEZE, freeze_ts)?;
    Ok(freeze.saturating_sub(listing))
}

// ------------------------------------------------------------- live set

pub fn live_entry(board: &Board, head_id: u32) -> Option<usize> {
    board.live.iter().position(|l| l.head_id == head_id)
}

fn entry_reward_index(board: &Board, entry: usize) -> u128 {
    let l = &board.live[entry];
    if l.duplicate {
        l.reward_offset
    } else {
        board.reward_index.saturating_sub(l.reward_offset)
    }
}

/// Flips a live entry's duplicate flag, freezing or resuming its reward
/// index and its share of `live_delegation`.
pub fn set_duplicate(board: &mut Board, entry: usize, duplicate: bool) -> Res<()> {
    if board.live[entry].duplicate == duplicate {
        return Ok(());
    }
    let index = entry_reward_index(board, entry);
    let delegation = board.live[entry].delegation;
    if duplicate {
        board.live[entry].duplicate = true;
        board.live[entry].reward_offset = index;
        board.live_delegation = sub(board.live_delegation, delegation)?;
    } else {
        board.live[entry].duplicate = false;
        board.live[entry].reward_offset =
            board.reward_index.checked_sub(index).ok_or_else(overflow)?;
        board.live_delegation = add(board.live_delegation, delegation)?;
    }
    Ok(())
}

/// Past an open contract's freeze, the components' live origins then, once.
pub fn capture_freeze_origins(board: &mut Board, now: u64) {
    for i in 0..board.slots.len() {
        let slot = &board.slots[i];
        if slot.open() && slot.freeze_origins.is_none() && now >= slot.freeze_ts {
            let origins = (0..board.components.len())
                .map(|c| board.coverage(c as u8, slot.freeze_ts, Some(i)).1)
                .collect();
            board.slots[i].freeze_origins = Some(origins);
        }
    }
}

/// Marks a component's duplicates (`channels::duplicate_flags`) and counts
/// its distinct origins.
pub fn recompute_duplicates(board: &mut Board, component: u8, now: u64) -> Res<()> {
    capture_freeze_origins(board, now);
    let members: Vec<usize> = (0..board.live.len())
        .filter(|&i| board.live[i].component == component)
        .collect();
    let entries: Vec<_> = members
        .iter()
        .map(|&i| channels::OriginEntry {
            origin: board.live[i].origin,
            live_at: board.live[i].since_ts,
            head_id: board.live[i].head_id,
            counts: true,
        })
        .collect();
    let backed: Vec<_> = members.iter().map(|&i| board.live_backed(i)).collect();
    let (flags, origins) = channels::duplicates_and_origins(&entries, &backed);
    for (&i, &duplicate) in members.iter().zip(&flags) {
        set_duplicate(board, i, duplicate)?;
    }
    board.components[usize::from(component)].live_origins =
        u16::try_from(origins).map_err(|_| overflow())?;
    Ok(())
}

pub fn refresh_head_flags(board: &Board, head: &mut Head) {
    head.duplicate = head.status == HeadStatus::Live
        && live_entry(board, head.head_id).is_some_and(|e| board.live[e].duplicate);
}

fn counted(head: &Head) -> bool {
    matches!(
        head.status,
        HeadStatus::Open | HeadStatus::Active | HeadStatus::Live
    )
}

pub fn change_head_delegation(
    board: &mut Board,
    head: &mut Head,
    increase: u64,
    decrease: u64,
    now: u64,
) -> Res<()> {
    capture_freeze_origins(board, now);
    head.delegation = sub(add(head.delegation, increase)?, decrease)?;
    if counted(head) {
        board.total_delegation = sub(add(board.total_delegation, increase)?, decrease)?;
    }
    if heads_backed(
        head.delegation,
        head.delegators,
        board.params.floor_activate,
        board.params.min_delegators,
    ) {
        head.unbacked_since_ts = 0;
    } else if head.unbacked_since_ts == 0 {
        head.unbacked_since_ts = now;
    }
    if let Some(entry) = live_entry(board, head.head_id).filter(|_| head.status == HeadStatus::Live)
    {
        let backed = board.live_backed(entry);
        let l = &mut board.live[entry];
        l.delegation = sub(add(l.delegation, increase)?, decrease)?;
        l.delegators = head.delegators;
        if !l.duplicate {
            board.live_delegation = sub(add(board.live_delegation, increase)?, decrease)?;
        }
        if board.live_backed(entry) != backed {
            recompute_duplicates(board, head.component, now)?;
        }
    }
    Ok(())
}

/// An Active head's fill stood: it goes Live.
pub fn make_head_live(board: &mut Board, head: &mut Head, now: u64) -> Res<()> {
    if head.status != HeadStatus::Active || live_entry(board, head.head_id).is_some() {
        return Err(bad());
    }
    sync_head(board, head, now)?;
    if board.live.len() >= MAX_LIVE {
        return Err(Error("the board's live sources are full"));
    }
    capture_freeze_origins(board, now);
    board.live.push(Live {
        head_id: head.head_id,
        component: head.component,
        duplicate: false,
        since_ts: now,
        delegation: head.delegation,
        value: head.value,
        origin: head.origin,
        reward_offset: board.reward_index,
        delegators: head.delegators,
        reset_ts: head.lta.next_reset_ts,
    });
    board.live_delegation = add(board.live_delegation, head.delegation)?;
    let c = &mut board.components[usize::from(head.component)];
    c.live_sources = c.live_sources.checked_add(1).ok_or_else(overflow)?;
    head.status = HeadStatus::Live;
    head.live_ts = now;
    for (slot, c) in board.slots.iter_mut().zip(head.captures.iter_mut()) {
        // A member of every contract still accumulating: it must be recorded
        // at settlement, retired or not.
        if slot.status == SLOT_ACCUMULATING && now < slot.freeze_ts {
            slot.joined.push((head.head_id, head.component));
            c.flags |= CAPTURE_JOINED | CAPTURE_MEMBER;
        }
    }
    recompute_duplicates(board, head.component, now)?;
    refresh_head_flags(board, head);
    Ok(())
}

/// A Live head's update stood: its live entry takes the new print.
pub fn update_live_print(board: &mut Board, head: &mut Head, now: u64) -> Res<()> {
    let Some(entry) = live_entry(board, head.head_id) else {
        return Ok(());
    };
    capture_freeze_origins(board, now);
    board.live[entry].value = head.value;
    board.live[entry].reset_ts = head.lta.next_reset_ts;
    if board.live[entry].origin != head.origin {
        board.live[entry].origin = head.origin;
        recompute_duplicates(board, head.component, now)?;
    }
    refresh_head_flags(board, head);
    Ok(())
}

pub fn retire_head(board: &mut Board, head: &mut Head, now: u64) -> Res<()> {
    if matches!(head.status, HeadStatus::Retired | HeadStatus::Expired) {
        return Err(bad());
    }
    leave_live_list(board, head, now)?;
    leave_unfrozen_contracts(board, head, now);
    board.total_delegation = sub(board.total_delegation, head.delegation)?;
    head.status = HeadStatus::Retired;
    head.retired_ts = now;
    head.duplicate = false;
    Ok(())
}

/// An Open head past its time to fill.
pub fn expire_head(board: &mut Board, head: &mut Head, now: u64) -> Res<()> {
    if head.status == HeadStatus::Live {
        sync_head(board, head, now)?;
        let bound = (0..RING).any(|i| board.weighs_in(head, i, board.slots[i].gen))
            || head.unresolved_cases > 0;
        let Some(entry) = live_entry(board, head.head_id) else {
            return if bound {
                Err(bad())
            } else {
                retire_head(board, head, now)
            };
        };
        if board.live.len() < MAX_LIVE || board.live_backed(entry) {
            return Err(bad());
        }
        if !bound {
            return retire_head(board, head, now);
        }
        if head.unbacked_since_ts == 0 {
            head.unbacked_since_ts = now;
            return Ok(());
        }
        if now
            < head
                .unbacked_since_ts
                .saturating_add(board.params.cooldown_secs)
        {
            return Err(bad());
        }
        leave_live_list(board, head, now)?;
        leave_unfrozen_contracts(board, head, now);
        head.evicted_ts = now;
        return Ok(());
    }
    if head.status != HeadStatus::Open || now < head.expires_ts {
        return Err(bad());
    }
    sync_head(board, head, now)?;
    board.total_delegation = sub(board.total_delegation, head.delegation)?;
    head.status = HeadStatus::Expired;
    head.retired_ts = now;
    Ok(())
}

/// Independent live sources (not duplicates) and their delegations.
pub fn independent_live(board: &Board) -> Vec<u64> {
    board
        .live
        .iter()
        .filter(|l| !l.duplicate)
        .map(|l| l.delegation)
        .collect()
}

pub fn min_post(params: &Params, board: &Board) -> u64 {
    let n = board.live.iter().filter(|l| !l.duplicate).count();
    thresholds::min_post(
        params.floor_post,
        params.alpha_bps,
        board.total_delegation,
        n,
    )
}

pub fn activation_threshold(params: &Params, board: &Board) -> u64 {
    let mut delegations = independent_live(board);
    thresholds::activation_threshold(params.floor_activate, params.beta_bps, &mut delegations)
}

/// An Open head with enough delegation goes Active.
pub fn maybe_activate(params: &Params, board: &Board, head: &mut Head, now: u64) -> bool {
    if head.status != HeadStatus::Open || now >= head.expires_ts {
        return false;
    }
    let threshold = activation_threshold(params, board);
    if heads_backed(
        head.delegation,
        head.delegators,
        threshold,
        params.min_delegators,
    ) {
        head.status = HeadStatus::Active;
        head.active_ts = now;
        return true;
    }
    false
}

// ------------------------------------------------------- cases, strikes

pub fn open_case(head: &mut Head, now: u64) -> Res<u64> {
    if head.unresolved_cases == 0 {
        head.unresolved_since_ts = now;
    }
    head.unresolved_cases = head.unresolved_cases.checked_add(1).ok_or_else(overflow)?;
    Ok(now)
}

pub fn close_case(head: &mut Head) -> Res<()> {
    head.unresolved_cases = head.unresolved_cases.checked_sub(1).ok_or_else(bad)?;
    if head.unresolved_cases == 0 {
        head.unresolved_since_ts = 0;
    }
    Ok(())
}

/// A strike from a case opened at `opened_ts`; the last one retires the head.
pub fn record_strike(
    params: &Params,
    board: &mut Board,
    head: &mut Head,
    opened_ts: u64,
    now: u64,
) -> Res<bool> {
    if head.strikes.len() >= usize::from(params.max_strikes) {
        return Ok(false);
    }
    if head.strikes.len() >= STRIKES {
        return Err(Error("strikes full"));
    }
    head.strikes.push(Strike {
        opened_ts,
        ts: now,
        case: head.case.number,
        open_gens: head.case.open_gens,
    });
    if head.strikes.len() >= usize::from(params.max_strikes)
        && matches!(head.status, HeadStatus::Live | HeadStatus::Active)
    {
        retire_head(board, head, now)?;
        return Ok(true);
    }
    Ok(false)
}

/// The strikes `d` hasn't applied yet: what each slashes of the parts exposed
/// to its case. Returns (slashed, removed from weight); the first is named
/// `burned` as in the old port.
pub fn apply_pending_strikes(params: &Params, head: &Head, d: &mut Delegation) -> Res<(u64, u64)> {
    let (mut burned, mut removed) = (0u64, 0u64);
    for strike in head.strikes.iter().skip(usize::from(d.applied_strikes)) {
        if d.is_proposer {
            continue;
        }
        let case = strike.case;
        let rate = params.slash_rate_bps;
        let (on_active, on_fresh) = (d.active_since_case < case, d.fresh_since_case < case);
        for i in 0..RING {
            let older = d.weighed[i].min(d.active);
            let newer = d.weighed[i] - older;
            d.weighed[i] -= if on_active {
                liability::slash(older, rate)
            } else {
                0
            } + if on_fresh {
                liability::slash(newer, rate)
            } else {
                0
            };
        }
        for (amount, answers) in [(&mut d.active, on_active), (&mut d.fresh, on_fresh)] {
            if answers {
                let taken = liability::slash(*amount, rate);
                *amount -= taken;
                burned = add(burned, taken)?;
                removed = add(removed, taken)?;
            }
        }
        burned = add(burned, strike_held(d, case, &strike.open_gens, rate)?)?;
    }
    d.applied_strikes = head.strikes.len() as u8;
    if d.case_ref != 0 && (head.unresolved_cases == 0 || head.case.number != d.case_ref) {
        d.held_case_adjust = [0; HELD_MASKS];
        d.case_ref = 0;
    }
    settle_held(d);
    d.slashed_total = add(d.slashed_total, burned)?;
    Ok((burned, removed))
}

pub fn proposer_principal(d: &Delegation, head: &Head) -> u64 {
    let gens = &head.case.open_gens;
    (0..HELD_MASKS)
        .map(|m| d.held_answering(m, head.case.number, gens))
        .fold(d.weight(), u64::saturating_add)
}

/// Takes `amount` of the proposer's delegation: active, fresh, then held.
/// Returns what it actually took: the winners are awarded that and never
/// more (principal already released backs nothing).
pub fn slash_proposer(
    board: &mut Board,
    head: &mut Head,
    d: &mut Delegation,
    amount: u64,
    now: u64,
) -> Res<u64> {
    if !d.is_proposer || amount > proposer_principal(d, head) {
        return Err(bad());
    }
    let before = d.weight();
    let mut left = amount;
    let from_active = left.min(d.active);
    d.active -= from_active;
    left -= from_active;
    let from_fresh = left.min(d.fresh);
    d.fresh -= from_fresh;
    left -= from_fresh;
    // Then off the held principal answering the case, each part in proportion, and out of what
    // is held.
    let gens = head.case.open_gens;
    let (off, from_held) = take_held(d, head.case.number, &gens, BPS as u16, left)?;
    let taken = from_active + from_fresh + from_held;
    if left > off {
        return Err(bad());
    }
    // What stays delegated keeps all it weighed in.
    for i in 0..RING {
        d.weighed[i] = d.weighed[i].min(d.weight());
    }
    settle_held(d);
    d.proposer_slashed = add(d.proposer_slashed, taken)?;
    after_weight_change(board, head, d, before, now)?;
    Ok(taken)
}

fn after_weight_change(
    board: &mut Board,
    head: &mut Head,
    d: &mut Delegation,
    before: u64,
    now: u64,
) -> Res<()> {
    let after = d.weight();
    let share = board.params.floor_activate / u64::from(board.params.min_delegators.max(1));
    let counted = before > 0 && !d.dust;
    d.dust = board.params.min_delegators >= 2 && after > 0 && after < share;
    match (counted, after > 0 && !d.dust) {
        (true, false) => head.delegators = head.delegators.saturating_sub(1),
        // Needing one delegator, backing never reads the count (`heads_backed`): it saturates, so
        // no number of delegations exhausts it (round 18 review, N1).
        (false, true) if board.params.min_delegators < 2 => {
            head.delegators = head.delegators.saturating_add(1);
        }
        (false, true) => {
            head.delegators = head.delegators.checked_add(1).ok_or_else(overflow)?;
        }
        _ => {}
    }
    if after >= before {
        change_head_delegation(board, head, after - before, 0, now)
    } else {
        change_head_delegation(board, head, 0, before - after, now)
    }
}

// --------------------------------------------------------------- rewards

pub fn head_reward_index(board: &Board, head: &Head) -> u128 {
    match live_entry(board, head.head_id) {
        Some(entry) if head.status == HeadStatus::Live => entry_reward_index(board, entry),
        _ => head.reward_index_frozen,
    }
}

pub fn accrue_rewards(board: &Board, head: &Head, d: &mut Delegation) -> Res<()> {
    let index = head_reward_index(board, head);
    let earned = rewards::earned(d.weight(), d.reward_index, index);
    d.rewards_accrued = add(d.rewards_accrued, earned)?;
    d.reward_index = index;
    Ok(())
}

// ------------------------------------------------------------ delegation

/// Brings a delegation and its head up to `now`: captures, accruals,
/// rewards, pending strikes, the cooldown of a retired or expired head's
/// delegations, and the merge of a fresh tranche no case can strike any more.
/// Returns the AMBA its strikes slashed (the old port burned it).
pub fn sync_delegation(
    params: &Params,
    board: &mut Board,
    head: &mut Head,
    d: &mut Delegation,
    now: u64,
) -> Res<u64> {
    // The proposer's delegation is the one its proposer owns, however it was
    // made.
    d.is_proposer = d.owner == head.proposer;
    sync_head(board, head, now)?;
    let since = d.accrual.since_ts;
    sync_delegation_accrual(board, head, d, now)?;
    accrue_rewards(board, head, d)?;
    let before = d.weight();
    let (burned, _) = apply_pending_strikes(params, head, d)?;
    after_weight_change(board, head, d, before, now)?;
    normalize_held(board, head, d)?;
    weigh(board, head, d, since, now);
    if matches!(head.status, HeadStatus::Retired | HeadStatus::Expired) && d.weight() > 0 {
        let cooldown_end = head
            .retired_ts
            .checked_add(params.cooldown_secs)
            .ok_or_else(overflow)?;
        cool(
            board,
            head,
            d,
            d.weight(),
            head.retired_ts,
            cooldown_end,
            now,
        )?;
    }
    merge_fresh(head, d);
    if d.held_exempt > 0 && (head.unresolved_cases == 0 || head.case.number > d.held_exempt_case) {
        // No case it is exempt from remains: it is held like the rest.
        d.held_exempt = 0;
        d.held_exempt_case = 0;
    }
    Ok(burned)
}

fn merge_fresh(head: &Head, d: &mut Delegation) {
    // Still exempt from the open case, the one it was added during.
    if d.fresh == 0 || (head.unresolved_cases != 0 && head.case.number <= d.fresh_since_case) {
        return;
    }
    if d.active == 0 {
        d.active_since_ts = d.fresh_since_ts;
        d.active_since_case = d.fresh_since_case;
    }
    d.active += d.fresh;
    d.fresh = 0;
    d.fresh_since_ts = 0;
}

/// `amount` more on the delegation: fresh while a case is open, else active.
pub fn add_delegation(
    board: &mut Board,
    head: &mut Head,
    d: &mut Delegation,
    amount: u64,
    now: u64,
) -> Res<()> {
    let before = d.weight();
    if head.unresolved_cases > 0 {
        if d.fresh == 0 {
            d.fresh_since_ts = now;
            d.fresh_since_case = head.case.number;
        }
        d.fresh = add(d.fresh, amount)?;
    } else {
        if d.active == 0 {
            d.active_since_ts = now;
            d.active_since_case = head.case.number;
        }
        d.active = add(d.active, amount)?;
    }
    after_weight_change(board, head, d, before, now)
}

/// `amount` of the delegation leaves its weight into held, cooling down until
/// `cooldown_end`.
fn cool(
    board: &mut Board,
    head: &mut Head,
    d: &mut Delegation,
    amount: u64,
    exit_ts: u64,
    cooldown_end: u64,
    now: u64,
) -> Res<()> {
    let before = d.weight();
    let from_fresh = amount.min(d.fresh);
    // Positions in what leaves, newest first: position p weighed in slot i from `cut[i]` on.
    let cut: [u64; RING] = core::array::from_fn(|i| {
        if d.held_gens[i] != 0 && d.weighed[i] > 0 {
            (before - d.weighed[i]).min(amount)
        } else {
            amount
        }
    });
    let mut points = [0u64; RING + 3];
    points[..RING].copy_from_slice(&cut);
    points[RING..].copy_from_slice(&[0, from_fresh, amount]);
    points.sort_unstable();
    let open = head.unresolved_cases > 0;
    let gens = head.case.open_gens;
    for w in points.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        if lo == hi {
            continue;
        }
        let m = (0..RING)
            .filter(|&i| cut[i] <= lo)
            .fold(0usize, |m, i| m | 1 << i);
        d.held_exposed[m] = add(d.held_exposed[m], hi - lo)?;
        if open {
            // Positions below `from_fresh` came from `fresh` (none exempt for the proposer).
            let fresh = if d.is_proposer {
                0
            } else {
                from_fresh.min(hi).saturating_sub(lo)
            };
            let adjust = if d.mask_meets(m, &gens) {
                fresh
            } else {
                hi - lo - fresh
            };
            d.held_case_adjust[m] = add(d.held_case_adjust[m], adjust)?;
            d.case_ref = head.case.number;
        }
    }
    for i in 0..RING {
        d.weighed[i] = d.weighed[i].min(before - amount);
    }
    cooled(d, now);
    add_cooling(d, amount, cooldown_end)?;
    d.held = add(d.held, amount)?;
    d.held_principal = add(d.held_principal, amount)?;
    d.cooldown_end_ts = d.cooldown_end_ts.max(cooldown_end);
    d.exit_case = d.exit_case.max(head.case.number);
    d.fresh -= from_fresh;
    if d.fresh == 0 {
        d.fresh_since_ts = 0;
    }
    d.active = sub(d.active, amount - from_fresh)?;
    if d.active == 0 {
        d.active_since_ts = 0;
    }
    d.exit_ts = d.exit_ts.max(exit_ts);
    after_weight_change(board, head, d, before, now)
}

pub fn undelegate(
    params: &Params,
    board: &mut Board,
    head: &mut Head,
    d: &mut Delegation,
    amount: u64,
    now: u64,
) -> Res<()> {
    if amount == 0 || amount > d.weight() {
        return Err(Error("not that much delegated"));
    }
    let cooldown_end = now.checked_add(params.cooldown_secs).ok_or_else(overflow)?;
    cool(board, head, d, amount, now, cooldown_end, now)
}

/// Whether the delegation could still be struck: it held weight inside an
/// open contract's window, or what it holds answers for a still unresolved
/// case (opened before it left, or while it was kept for a contract).
pub fn exposed(board: &Board, head: &Head, d: &Delegation) -> bool {
    let contracts = (0..RING).any(|i| {
        board.weighs_in(head, i, board.slots[i].gen)
            && d.captures[i].period == board.slots[i].period
            && contributed(d, i)
    });
    contracts || (d.held > 0 && d.held_exposure(board, head) > 0)
}

/// Whether the delegation's captures in slot `i` show weight it contributed
/// to that slot's contract (the window started and its integral grew since).
fn contributed(d: &Delegation, i: usize) -> bool {
    let c = &d.captures[i];
    if c.period == Key::default() || c.flags & CAPTURE_LISTING == 0 {
        return false;
    }
    let end = if c.flags & CAPTURE_FREEZE != 0 {
        c.freeze
    } else {
        d.accrual.integral
    };
    end > c.listing
}

pub fn required_escrow(params: &Params, board: &Board, head: &Head, d: &Delegation) -> u64 {
    let exposed = d.held_exposure(board, head);
    let left = params.max_strikes.saturating_sub(head.strikes.len() as u8);
    let needed = if d.is_proposer {
        liability::proposer_escrow_required(
            exposed,
            params.slash_rate_bps,
            left,
            params.proposer_slash_bps,
        )
    } else {
        liability::escrow_required(exposed, params.slash_rate_bps, left)
    };
    needed.min(d.held)
}

/// What of the held part may go back to the stake now.
pub fn releasable(params: &Params, board: &Board, head: &Head, d: &Delegation, now: u64) -> u64 {
    let cooling = d
        .cooling
        .iter()
        .filter(|&&(end, _)| end > now)
        .map(|&(_, amount)| amount)
        .sum::<u64>();
    d.held - required_escrow(params, board, head, d).max(cooling.min(d.held))
}

pub fn release(d: &mut Delegation, amount: u64) -> Res<u64> {
    d.held = sub(d.held, amount)?;
    settle_held(d);
    Ok(amount)
}

/// Nothing left in it: the record can go.
pub fn closable(board: &Board, head: &Head, d: &Delegation) -> bool {
    d.weight() == 0 && d.held == 0 && d.rewards_accrued == 0 && !exposed(board, head, d)
}

/// Empty captures for a new head or delegation.
pub fn fresh_captures() -> Vec<Capture> {
    vec![Capture::default(); RING]
}

/// Empty samples for a new head.
pub fn fresh_samples() -> Vec<Samples> {
    vec![Samples::default(); RING]
}
pub fn settle_held(d: &mut Delegation) {
    if d.held == 0 {
        d.held_principal = 0;
        d.held_exposed = [0; HELD_MASKS];
        d.held_case_adjust = [0; HELD_MASKS];
        d.case_ref = 0;
        d.cooling.clear();
        d.held_exempt = 0;
        d.held_exempt_case = 0;
    }
}

pub fn normalize_held(board: &Board, head: &Head, d: &mut Delegation) -> Res<()> {
    let open = head.unresolved_cases > 0;
    let gens = head.case.open_gens;
    for i in 0..RING {
        if d.held_gens[i] == 0 || board.weighs_in(head, i, d.held_gens[i]) {
            continue;
        }
        let bit = 1 << i;
        for m in (0..HELD_MASKS).filter(|m| m & bit != 0) {
            let into = m & !bit;
            let mut adjust = d.held_case_adjust[m];
            if open && d.mask_meets(m, &gens) && !d.mask_meets(into, &gens) {
                adjust = d.held_answering(m, head.case.number, &gens);
                d.case_ref = head.case.number;
            }
            d.held_exposed[into] = add(d.held_exposed[into], d.held_exposed[m])?;
            d.held_case_adjust[into] = add(d.held_case_adjust[into], adjust)?;
            d.held_exposed[m] = 0;
            d.held_case_adjust[m] = 0;
        }
        d.held_gens[i] = 0;
        d.weighed[i] = 0;
    }
    Ok(())
}

fn weigh(board: &Board, head: &Head, d: &mut Delegation, since: u64, now: u64) {
    let live_end = if head.retired_ts == 0 {
        u64::MAX
    } else {
        head.retired_ts
    };
    for i in 0..RING {
        let gen = board.slots[i].gen;
        if !board.weighs_in(head, i, gen) {
            continue;
        }
        d.held_gens[i] = gen;
        let start = since.max(board.slots[i].listing_ts).max(head.live_ts);
        let end = now.min(board.slots[i].freeze_ts).min(live_end);
        if head.live_ts != 0 && start < end {
            d.weighed[i] = d.weight();
        }
    }
}

fn spread(parts: &[u64; HELD_MASKS], total: u64, base: u64) -> [u64; HELD_MASKS] {
    let mut out = [0u64; HELD_MASKS];
    if base == 0 {
        return out;
    }
    let mut left = total;
    for m in 0..HELD_MASKS {
        out[m] = (u128::from(total) * u128::from(parts[m]) / u128::from(base)) as u64;
        left -= out[m];
    }
    for m in 0..HELD_MASKS {
        if left > 0 && out[m] < parts[m] {
            out[m] += 1;
            left -= 1;
        }
    }
    out
}

fn strike_held(d: &mut Delegation, case: u32, gens: &[u32], rate: u16) -> Res<u64> {
    Ok(take_held(d, case, gens, rate, u64::MAX)?.1)
}

fn take_held(d: &mut Delegation, case: u32, gens: &[u32], rate: u16, cap: u64) -> Res<(u64, u64)> {
    let parts: [u64; HELD_MASKS] = core::array::from_fn(|m| d.held_answering(m, case, gens));
    let base = parts.iter().sum::<u64>();
    let struck = liability::slash(base, rate).min(cap);
    let cut = spread(&parts, struck, base);
    let by_number = d.case_ref == case;
    for (m, &off) in cut.iter().enumerate() {
        d.held_exposed[m] -= off;
        if by_number && !d.mask_meets(m, gens) {
            d.held_case_adjust[m] -= off;
        }
    }
    d.held_principal = sub(d.held_principal, struck)?;
    let burned = struck.min(d.held);
    d.held -= burned;
    Ok((struck, burned))
}

fn cooled(d: &mut Delegation, now: u64) {
    d.cooling.retain(|&(end, _)| end > now);
}

pub fn add_cooling(d: &mut Delegation, amount: u64, end: u64) -> Res<()> {
    if let Some((_, held)) = d.cooling.iter_mut().find(|(at, _)| *at == end) {
        *held = add(*held, amount)?;
    } else {
        d.cooling.push((end, amount));
    }
    Ok(())
}

fn leave_live_list(board: &mut Board, head: &mut Head, now: u64) -> Res<()> {
    sync_head(board, head, now)?;
    capture_freeze_origins(board, now);
    let Some(entry) = live_entry(board, head.head_id).filter(|_| head.status == HeadStatus::Live)
    else {
        return Ok(());
    };
    head.reward_index_frozen = entry_reward_index(board, entry);
    if !board.live[entry].duplicate {
        board.live_delegation = sub(board.live_delegation, board.live[entry].delegation)?;
    }
    board.live.swap_remove(entry);
    board.components[usize::from(head.component)].live_sources -= 1;
    head.duplicate = false;
    recompute_duplicates(board, head.component, now)
}

fn leave_unfrozen_contracts(board: &mut Board, head: &mut Head, now: u64) {
    for (slot, c) in board.slots.iter_mut().zip(head.captures.iter_mut()) {
        if slot.status == SLOT_ACCUMULATING && now < slot.freeze_ts {
            let joined = slot.joined.iter().any(|&(id, _)| id == head.head_id);
            if joined {
                slot.joined.retain(|&(id, _)| id != head.head_id);
                c.flags &= !(CAPTURE_JOINED | CAPTURE_MEMBER);
            }
        }
    }
}
