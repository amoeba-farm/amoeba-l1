//! Heads and delegation, on stake pointed at them in the staking list.
//!
//! The old port kept a stake ledger and took AMBA into custody (`Stake`,
//! `Unstake`). The oracle list keeps no AMBA (owner decision 5): a delegation
//! admits stake its owner pointed at the head's source in the staking list,
//! at most what is pointed there less what was admitted already, and every
//! place the old port moved AMBA is now a total of the owner's [`Backing`]
//! for that source: what its cooldown and escrow free is `released`, what a
//! strike slashed is `slashed` (the old port burned it). The staking list
//! carries those out.
use crate::oracle::agenda::{self, Task};
use crate::oracle::records::{Delegation, Head, HeadStatus, NAME_MAX};
use crate::oracle::rules as r;
use crate::oracle::setup::SEALED;
use crate::oracle::{add, keys, sub, Error, Oracle, Res};
use crate::{Id, Source, StakeView};

/// The source a head stands for in the staking list: its board, its number
/// and its specification.
pub(crate) fn source_of(head: &Head) -> Source {
    Source {
        product: head.product_id,
        head: head.head_id,
        spec: head.spec,
    }
}

/// AMBA a sync's strikes slashed from `owner`'s delegation to `head`. The old
/// port burned it; it is held and never paid out (owner decision 6).
pub(crate) fn slash_struck(o: &mut Oracle<'_>, owner: &Id, head: &Head, burned: u64) -> Res<()> {
    if burned == 0 {
        return Ok(());
    }
    let b = o.list.backing_mut(owner, &source_of(head));
    b.slashed = add(b.slashed, burned)?;
    Ok(())
}

/// Stake `owner` pointed at `source` in the staking list (at the position
/// the node names) that the oracle list has not admitted yet. An older
/// position can only show less.
fn unadmitted(o: &Oracle<'_>, stake: &dyn StakeView, owner: &Id, source: &Source) -> u64 {
    let admitted = crate::OracleView::backing(&*o.list, owner, source).admitted;
    stake.pointed(owner, source).saturating_sub(admitted)
}

fn admit(o: &mut Oracle<'_>, owner: &Id, source: &Source, amount: u64) -> Res<()> {
    let b = o.list.backing_mut(owner, source);
    b.admitted = add(b.admitted, amount)?;
    Ok(())
}

/// `owner`'s delegation to the head, or a new one (and whether it is new).
fn delegation_or_new(
    o: &Oracle<'_>,
    product: &[u8; 32],
    head: u32,
    owner: &Id,
    is_proposer: bool,
) -> Res<(Delegation, bool)> {
    Ok(match o.get(&keys::delegation(product, head, owner))? {
        Some(d) => (d, false),
        None => (
            Delegation {
                owner: *owner,
                is_proposer,
                accrual: crate::oracle::records::Accrual {
                    since_ts: o.now,
                    integral: 0,
                },
                captures: r::fresh_captures(),
                created_ts: o.now,
                ..Delegation::default()
            },
            true,
        ),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn post_head(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    expected_head: u32,
    component: u8,
    access_class: u8,
    amount: u64,
    spec: &[u8; 32],
    name: &str,
    stake: &dyn StakeView,
) -> Res<()> {
    let mut board = o.board(product)?;
    let c = usize::from(component);
    if expected_head != board.head_count
        || c >= board.components.len()
        || board.components[c].sentence == [0; 32]
        || name.is_empty()
        || name.len() > NAME_MAX
        || access_class > 3
    {
        return Err(Error("not a head this board takes"));
    }
    o.sealed(SEALED, spec)?;
    let p = board.params.rules();
    let source = Source {
        product: *product,
        head: expected_head,
        spec: *spec,
    };
    // Where the old port checked the proposer's free stake.
    if amount < r::min_post(&p, &board) || amount > unadmitted(o, stake, who, &source) {
        return Err(Error("not enough stake to post"));
    }
    let now = o.now;
    let mut head = Head {
        product_id: *product,
        head_id: expected_head,
        component,
        channel: board.components[c].channel,
        access_class,
        status: HeadStatus::Open,
        name: name.to_string(),
        spec: *spec,
        proposer: *who,
        accrual: crate::oracle::records::Accrual {
            since_ts: now,
            integral: 0,
        },
        posted_ts: now,
        expires_ts: add(now, p.head_ttl_secs)?,
        captures: r::fresh_captures(),
        samples: r::fresh_samples(),
        ..Head::default()
    };
    let (mut d, _) = delegation_or_new(o, product, expected_head, who, true)?;
    let burned = r::sync_delegation(&p, &mut board, &mut head, &mut d, now)?;
    r::add_delegation(&mut board, &mut head, &mut d, amount, now)?;
    admit(o, who, &source, amount)?;
    board.head_count = board.head_count.checked_add(1).ok_or(Error("overflow"))?;
    r::maybe_activate(&p, &board, &mut head, now);
    let expires = head.expires_ts;
    o.put(keys::board(product), &board)?;
    o.put(keys::head(product, expected_head), &head)?;
    o.put(keys::delegation(product, expected_head, who), &d)?;
    slash_struck(o, who, &head, burned)?;
    if head.status == HeadStatus::Open {
        agenda::schedule(
            o,
            expires,
            Task::Expire {
                product: *product,
                head: expected_head,
            },
        )?;
    }
    Ok(())
}

fn accepts_delegation(head: &Head, now: u64) -> bool {
    match head.status {
        HeadStatus::Open => now < head.expires_ts,
        HeadStatus::Active | HeadStatus::Live => true,
        HeadStatus::Retired | HeadStatus::Expired => false,
    }
}

pub(crate) fn delegate(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    amount: u64,
    stake: &dyn StakeView,
) -> Res<()> {
    if amount == 0 {
        return Err(Error("nothing to delegate"));
    }
    let mut board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    let now = o.now;
    if !accepts_delegation(&head, now) {
        return Err(Error("the head takes no delegation"));
    }
    let source = source_of(&head);
    // Where the old port checked the delegator's free stake.
    if amount > unadmitted(o, stake, who, &source) {
        return Err(Error("not that much stake pointed at the head"));
    }
    let (mut d, _) = delegation_or_new(o, product, head_id, who, *who == head.proposer)?;
    let p = board.params.rules();
    let burned = r::sync_delegation(&p, &mut board, &mut head, &mut d, now)?;
    r::add_delegation(&mut board, &mut head, &mut d, amount, now)?;
    admit(o, who, &source, amount)?;
    r::maybe_activate(&p, &board, &mut head, now);
    o.put(keys::board(product), &board)?;
    o.put(keys::head(product, head_id), &head)?;
    o.put(keys::delegation(product, head_id, who), &d)?;
    slash_struck(o, who, &head, burned)
}

/// Stake pointed at a source no head takes as backing goes back at once
/// (specification §5.2): there is no such head, the head's specification is
/// another, or the head takes no delegation. It counts as admitted and
/// released in one step, so the staking list returns it and it can never be
/// admitted later.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bounce(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    spec: &[u8; 32],
    amount: u64,
    stake: &dyn StakeView,
) -> Res<()> {
    if amount == 0 {
        return Err(Error("nothing to bounce"));
    }
    let takes = match o.get::<Head>(&keys::head(product, head_id))? {
        Some(head) => head.spec == *spec && accepts_delegation(&head, o.now),
        None => false,
    };
    if takes {
        return Err(Error("the head takes that stake as backing"));
    }
    let source = Source {
        product: *product,
        head: head_id,
        spec: *spec,
    };
    if amount > unadmitted(o, stake, who, &source) {
        return Err(Error("not that much stake pointed there"));
    }
    admit(o, who, &source, amount)?;
    let b = o.list.backing_mut(who, &source);
    b.released = add(b.released, amount)?;
    Ok(())
}

pub(crate) fn undelegate(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    amount: u64,
) -> Res<()> {
    if amount == 0 {
        return Err(Error("nothing to undelegate"));
    }
    let mut board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    let key = keys::delegation(product, head_id, who);
    let mut d: Delegation = o.load(&key, "no such delegation")?;
    let now = o.now;
    let p = board.params.rules();
    let burned = r::sync_delegation(&p, &mut board, &mut head, &mut d, now)?;
    r::undelegate(&p, &mut board, &mut head, &mut d, amount, now)?;
    o.put(keys::board(product), &board)?;
    o.put(keys::head(product, head_id), &head)?;
    o.put(key, &d)?;
    slash_struck(o, who, &head, burned)
}

/// Brings `owner`'s delegation up to date; what its cooldown and escrow free
/// is released (the staking list returns it on `Settle`), and an empty one
/// goes.
pub(crate) fn sync(o: &mut Oracle<'_>, product: &[u8; 32], head_id: u32, owner: &Id) -> Res<()> {
    let mut board = o.board(product)?;
    let mut head = o.head(product, head_id)?;
    let key = keys::delegation(product, head_id, owner);
    let mut d: Delegation = o.load(&key, "no such delegation")?;
    let now = o.now;
    let p = board.params.rules();
    let burned = r::sync_delegation(&p, &mut board, &mut head, &mut d, now)?;
    let released = r::releasable(&p, &board, &head, &d, now);
    if released > 0 {
        r::release(&mut d, released)?;
        let b = o.list.backing_mut(owner, &source_of(&head));
        b.released = add(b.released, released)?;
    }
    let close = r::closable(&board, &head, &d);
    o.put(keys::board(product), &board)?;
    o.put(keys::head(product, head_id), &head)?;
    if close {
        o.list.remove_record(&key);
    } else {
        o.put(key, &d)?;
    }
    slash_struck(o, owner, &head, burned)
}

pub(crate) fn expire(o: &mut Oracle<'_>, product: &[u8; 32], head_id: u32) -> Res<()> {
    let mut head = o.head(product, head_id)?;
    let mut board = o.board(product)?;
    r::expire_head(&mut board, &mut head, o.now)?;
    o.put(keys::board(product), &board)?;
    o.put(keys::head(product, head_id), &head)
}

/// What a fallen source case took from the proposer's delegation for its
/// winning challengers: each winner is awarded its share, and the proposer's
/// backing records that much as taken. Awards always add up to what was
/// taken; anything the shares leave over (the old port left it in custody,
/// owned by no one) is held as slashed, never paid out.
pub(crate) fn take_for_winners(
    o: &mut Oracle<'_>,
    proposer: &Id,
    head: &Head,
    taken: u64,
    awards: &[(Id, u64)],
) -> Res<()> {
    let mut awarded = 0u64;
    for (who, amba) in awards {
        o.list.award(who, *amba)?;
        awarded = add(awarded, *amba)?;
    }
    let left = sub(taken, awarded)?;
    let b = o.list.backing_mut(proposer, &source_of(head));
    b.taken = add(b.taken, awarded)?;
    b.slashed = add(b.slashed, left)?;
    Ok(())
}
