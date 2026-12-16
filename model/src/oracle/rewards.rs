//! Money in and out of a board: funding (prizes, then delegators), the
//! delegators' rewards and a standing claim's prize.
use ameba_oracle_heads::rewards;

use crate::oracle::claims::epoch_at;
use crate::oracle::records::{ClaimStatus, Currency, Delegation, Epoch};
use crate::oracle::rules as r;
use crate::oracle::{add, keys, Error, Oracle, Res};
use crate::Id;

/// `amount` of the board's currency into the board: the prize cut to this month's prize pool,
/// the rest over the live delegation (held in reserve while nothing earns).
pub(crate) fn fund(o: &mut Oracle<'_>, who: &Id, product: &[u8; 32], amount: u64) -> Res<()> {
    if amount == 0 {
        return Err(Error("nothing to fund"));
    }
    let mut board = o.board(product)?;
    o.list.take_funds(o.currency(product), who, amount)?;
    let now = o.now;
    let (month, mut epoch) = epoch_at(o, product, now)?;
    let (prizes, share) = rewards::split_inflow(amount, board.params.prize_cut_bps);
    epoch.prize_pool = add(epoch.prize_pool, prizes)?;
    board.prize_funded = add(board.prize_funded, prizes)?;
    board.delegator_funded = add(board.delegator_funded, share)?;
    let pool = add(share, board.reserve)?;
    match rewards::index_after(board.reward_index, pool, board.live_delegation) {
        Some(index) => {
            board.reward_index = index;
            board.reserve = 0;
        }
        None => board.reserve = pool,
    }
    o.put(keys::board(product), &board)?;
    o.put(keys::epoch(product, month), &epoch)
}

/// The house's revenue (`Call::HouseRevenue`): `amount` the chain moved from the credit owner's row into the oracle is
/// `who`'s oracle cash (a CashIn's effect), then funds `product`'s board exactly as `Fund` does. A board that cannot
/// take it (none for `product`) leaves the cash with `who` and nothing else changed: the chain's oracle_in and the
/// oracle's cash moved in stay equal either way. An AMBA board takes no USDC: the revenue stays `who`'s cash.
pub(crate) fn house_revenue(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    amount: u64,
) -> Res<()> {
    o.list.take_in(who, amount)?;
    if o.currency(product) != Currency::Usdc {
        return Ok(());
    }
    let kept = o.list.clone();
    if fund(o, who, product, amount).is_err() {
        *o.list = kept;
    }
    Ok(())
}

pub(crate) fn claim_rewards(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
) -> Res<()> {
    let mut board = o.board(product)?;
    let head = o.head(product, head_id)?;
    let key = keys::delegation(product, head_id, who);
    let mut d: Delegation = o.load(&key, "no such delegation")?;
    r::accrue_rewards(&board, &head, &mut d)?;
    let amount = d.rewards_accrued;
    if amount == 0 {
        return Err(Error("no rewards"));
    }
    d.rewards_accrued = 0;
    d.rewards_claimed = add(d.rewards_claimed, amount)?;
    board.delegator_paid = add(board.delegator_paid, amount)?;
    o.put(keys::board(product), &board)?;
    o.put(key, &d)?;
    o.list.give_funds(o.currency(product), who, amount)
}

/// Once a month ended, its prize money that no prize can claim
/// (`rewards::prize_surplus`) joins the current month's pool. Every prize
/// earned stays payable exactly as before, so it happens once (afterwards
/// there is no surplus).
pub(crate) fn roll_over_prizes(o: &mut Oracle<'_>, product: &[u8; 32], month: u32) -> Res<()> {
    o.board(product)?;
    let ekey = keys::epoch(product, month);
    let mut ended: Epoch = o.load(&ekey, "no such epoch")?;
    let now = o.now;
    let surplus = rewards::prize_surplus(
        ended.prize_pool,
        ended.prize_points,
        ended.prize_paid,
        ended.claims == ended.claims_paid,
    );
    if now < ended.end_ts || surplus == 0 {
        return Err(Error("no prize money to roll over"));
    }
    let (current, mut epoch) = epoch_at(o, product, now)?;
    ended.prize_pool -= surplus;
    ended.rolled_out = add(ended.rolled_out, surplus)?;
    epoch.prize_pool = add(epoch.prize_pool, surplus)?;
    epoch.rolled_in = add(epoch.rolled_in, surplus)?;
    o.put(ekey, &ended)?;
    o.put(keys::epoch(product, current), &epoch)
}

/// A standing claim's share of its month's prize pool, once the month is
/// over.
pub(crate) fn claim_prize(
    o: &mut Oracle<'_>,
    who: &Id,
    product: &[u8; 32],
    head_id: u32,
    seq: u32,
) -> Res<()> {
    let mut board = o.board(product)?;
    let mut claim = o.claim(product, head_id, seq)?;
    let ekey = keys::epoch(product, claim.epoch);
    let mut epoch: Epoch = o.load(&ekey, "no such epoch")?;
    if claim.fetcher != *who
        || claim.status != ClaimStatus::Stood
        || claim.prize_claimed
        || claim.prize_points == 0
        || o.now < epoch.end_ts
    {
        return Err(Error("no prize to claim"));
    }
    let payout = rewards::prize_payout(claim.prize_points, epoch.prize_points, epoch.prize_pool);
    epoch.prize_paid = add(epoch.prize_paid, payout)?;
    if epoch.prize_paid > epoch.prize_pool {
        return Err(Error("the prize pool is spent"));
    }
    epoch.claims_paid = epoch.claims_paid.checked_add(1).ok_or(Error("overflow"))?;
    board.prize_paid = add(board.prize_paid, payout)?;
    claim.prize_paid = payout;
    claim.prize_claimed = true;
    o.put(keys::claim(product, head_id, seq), &claim)?;
    o.put(ekey, &epoch)?;
    o.put(keys::board(product), &board)?;
    o.list.give_funds(o.currency(product), who, payout)
}
