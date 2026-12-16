//! Source challenges: disputes of the source itself (it does not exist,
//! cannot be filled, or publishes fabricated numbers). A head holds one case
//! at a time: the first challenge opens it, its window and its ruling
//! deadline; later ones join it (a late one extends the window, never past
//! the deadline), and the case resolves once (`outcome::resolve_source`) when
//! the window ended with every challenge ruled, or at the deadline on the
//! rulings it has (each unruled challenge timing out, its bond back). A
//! falling case takes `proposer_slash_bps` of the proposer's delegation for
//! the winners, who share what it actually took and get their bonds back; the
//! losers' bonds are held (the old port burned them), and the source takes a
//! strike. A standing case pays every losing bond to the proposer.
//!
//! What the slash takes is recorded as the proposer's backing `taken` and
//! each winner's `awarded`; the staking list pays the winners on `Collect`
//! (the old port put it in their free stake at once).
use ameba_oracle_heads::outcome;

use crate::Id;

use crate::oracle::agenda::{self, Task};
use crate::oracle::calls::File;
use crate::oracle::claims::{
    bonded, challenge_bond_floor, extend_window, file_valid, new_challenge, refund_unruled,
    ruling_deadline,
};
use crate::oracle::delegation::{slash_struck, take_for_winners};
use crate::oracle::records::{
    Case, Delegation, HeadStatus, Ruling, CASE_FELL, CASE_OPEN, CASE_STOOD,
};
use crate::oracle::rules as r;
use crate::oracle::setup::evidence;
use crate::oracle::{add, keys, Error, Oracle, Res};

pub(crate) fn challenge(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    f: &File,
) -> Res<()> {
    let board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    let now = o.now;
    if !matches!(head.status, HeadStatus::Active | HeadStatus::Live)
        || f.bond < challenge_bond_floor(board.params.challenge_bond)
        || !file_valid(f)
        || f.alternative_value != 0
    {
        return Err(Error("not a source challenge this head takes"));
    }
    evidence(o, &f.evidence)?;
    if head.case.status == CASE_OPEN {
        if now >= head.case.window_end_ts {
            return Err(Error("the case's window is over"));
        }
        if head.case.challenges.iter().any(|c| c.challenger == *who) {
            return Err(Error("one challenge per challenger"));
        }
        head.case.window_end_ts = extend_window(
            head.case.window_end_ts,
            now,
            board.params.challenge_extension_secs,
            head.case.deadline_ts,
        )?;
    } else {
        let number = head.case.number.checked_add(1).ok_or(Error("overflow"))?;
        r::sync_head(&board, &mut head, now)?;
        let opened = r::open_case(&mut head, now)?;
        let window_end_ts = add(now, board.params.challenge_window_secs)?;
        head.case = Case {
            number,
            status: CASE_OPEN,
            opened_ts: opened,
            window_end_ts,
            challenges: Vec::new(),
            proposer_slashed: 0,
            deadline_ts: ruling_deadline(&board, window_end_ts)?,
            // The contracts unsettled now, by generation: escrow kept for one
            // answers for the case.
            open_gens: core::array::from_fn(|i| {
                let slot = &board.slots[i];
                if board.weighs_in(&head, i, slot.gen) {
                    slot.gen
                } else {
                    0
                }
            }),
        };
        agenda::schedule(
            o,
            head.case.deadline_ts,
            Task::FinalizeCase {
                product: *product,
                head: head_id,
            },
        )?;
    }
    o.list.take_funds(o.currency(product), who, f.bond)?;
    head.case.challenges.push(new_challenge(who, f, now));
    let end = head.case.window_end_ts;
    o.put(keys::head(product, head_id), &head)?;
    agenda::schedule(
        o,
        end,
        Task::FinalizeCase {
            product: *product,
            head: head_id,
        },
    )
}

/// Whether the head's case can resolve now: its window over, every challenge
/// ruled or its deadline reached.
pub(crate) fn ready(case: &Case, now: u64) -> bool {
    case.status == CASE_OPEN
        && now >= case.window_end_ts
        && (case.challenges.iter().all(|c| c.ruling != Ruling::Pending) || now >= case.deadline_ts)
}

pub(crate) fn finalize(o: &mut Oracle<'_>, product: &[u8; 32], head_id: u32) -> Res<()> {
    let mut head = o.head(product, head_id)?;
    let now = o.now;
    if !ready(&head.case, now) {
        return Err(Error("the case can't resolve yet"));
    }
    let mut board = o.board(product)?;
    let params = board.params.rules();
    let (places, challenges) = bonded(&head.case.challenges);
    refund_unruled(o, product, &mut head.case.challenges)?;
    let currency = o.currency(product);
    let proposer = head.proposer;
    if !challenges.iter().any(|c| c.won) {
        let resolution = outcome::resolve_source(&challenges, 0, params.proposer_slash_bps);
        o.list
            .give_funds(currency, &proposer, resolution.to_proposer)?;
        head.case.status = CASE_STOOD;
    } else {
        let dkey = keys::delegation(product, head_id, &proposer);
        let mut d: Option<Delegation> = o.get(&dkey)?;
        let mut burned = 0;
        if let Some(d) = d.as_mut() {
            burned = r::sync_delegation(&params, &mut board, &mut head, d, now)?;
        }
        let principal = d.as_ref().map_or(0, |d| r::proposer_principal(d, &head));
        let resolution = outcome::resolve_source(&challenges, principal, params.proposer_slash_bps);
        let mut taken = 0;
        if let Some(d) = d.as_mut() {
            if resolution.proposer_slashed > 0 {
                taken =
                    r::slash_proposer(&mut board, &mut head, d, resolution.proposer_slashed, now)?;
            }
        }
        // Winners: their bonds back, and their share of what the slash took
        // awarded (the staking list pays it).
        let winning: Vec<u64> = challenges
            .iter()
            .map(|c| if c.won { c.bond } else { 0 })
            .collect();
        let amba_shares = outcome::pro_rata(taken, &winning);
        let paid = resolution.bonds_to_challengers.iter().zip(&amba_shares);
        let mut awards: Vec<(Id, u64)> = Vec::new();
        for (&i, (usdc, amba)) in places.iter().zip(paid) {
            let c = &mut head.case.challenges[i];
            if *usdc > 0 {
                o.list.give_funds(currency, &c.challenger, *usdc)?;
                c.paid_usdc = *usdc;
            }
            if *amba > 0 {
                c.paid_amba = *amba;
                awards.push((c.challenger, *amba));
            }
        }
        take_for_winners(o, &proposer, &head, taken, &awards)?;
        if resolution.burned > 0 {
            o.list.hold_funds(currency, resolution.burned)?;
            board.cash_held = add(board.cash_held, resolution.burned)?;
        }
        head.case.proposer_slashed = taken;
        head.case.status = CASE_FELL;
        let opened = head.case.opened_ts;
        r::record_strike(&params, &mut board, &mut head, opened, now)?;
        if let Some(mut d) = d {
            d.applied_strikes = head.strikes.len() as u8;
            o.put(dkey, &d)?;
        }
        slash_struck(o, &proposer, &head, burned)?;
    }
    r::close_case(&mut head)?;
    o.put(keys::head(product, head_id), &head)?;
    o.put(keys::board(product), &board)
}
