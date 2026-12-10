use super::*;

/// Returns whether this intent passed validation, including canonical NONE.
#[allow(clippy::too_many_arguments)]
pub(super) fn stage(
    book: &mut Vec<Order>,
    market: &MarketSnapshot,
    h: &WormHeader,
    view: &WormAccountView,
    initial_margin_bps: u16,
    idx: u32,
    i: &OrderIntent,
    embedding: &dyn Embedding,
) -> bool {
    let (Ok(action), Ok(side)) = (Action::try_from(i.action), Side::try_from(i.side)) else {
        return false;
    };
    if i._pad != 0
        || i.reserved != 0
        || i.reserved_tail != [0; 8]
        || i.flags & !7 != 0
        || i.flags & 3 == 3
    {
        return false;
    }
    let account = Account::Worm(h.worm_id);
    let find = |id| book.iter().position(|o| o.account == account && o.id == id);
    let (id, replace) = match action {
        Action::None => return *i == OrderIntent::default(),
        Action::Cancel => {
            if i.side == 0 && i.flags == 0 && i.client_order_id == 0 && i.price == 0 && i.size == 0
            {
                if let Some(index) = find(i.target_order_id) {
                    book.remove(index);
                    return true;
                }
            }
            return false;
        }
        Action::Place => {
            let id = u64::from(i.client_order_id);
            if i.target_order_id != 0 || find(id).is_some() {
                return false;
            }
            (id, None)
        }
        Action::Modify => {
            let Some(index) = find(i.target_order_id) else {
                return false;
            };
            if book[index].side != side || book[index].client_id != i.client_order_id {
                return false;
            }
            (i.target_order_id, Some(index))
        }
    };
    if i.price <= 0 || i.size <= 0 {
        return false;
    }
    let mut quantity = i128::from(i.size);
    let mut level = BookLevel {
        size: i.size,
        order_count: 1,
        ..Default::default()
    };
    for (index, order) in book.iter().enumerate() {
        if Some(index) == replace || order.side != side {
            continue;
        }
        if order.price == i.price && level.add_order(order.size).is_err() {
            return false;
        }
        if order.account == account {
            quantity += i128::from(order.size);
        }
    }
    let l = i128::from(view.position_lots);
    let projected = match side {
        Side::Bid => l + quantity,
        Side::Ask => l - quantity,
    };
    let price = i.price.max(market.oracle_mark_price) as u64;
    if projected.unsigned_abs() > u128::from(h.max_position_notional / price) {
        return false;
    }
    if i.flags & REDUCE_ONLY != 0
        && !match side {
            Side::Bid => l < 0 && projected <= 0,
            Side::Ask => l > 0 && projected >= 0,
        }
    {
        return false;
    }
    if projected.unsigned_abs() > l.unsigned_abs()
        || (l < 0 && projected > 0)
        || (l > 0 && projected < 0)
    {
        // The notional check above bounds this first product by u64::MAX.
        let notional = projected.unsigned_abs() * u128::from(price);
        if view.collateral <= 0
            || notional * u128::from(initial_margin_bps) > view.collateral as u128 * 10_000
        {
            return false;
        }
    }
    let fresh = Order {
        account,
        id,
        client_id: i.client_order_id,
        side,
        flags: i.flags,
        price: i.price,
        size: i.size,
        priority: Priority::Fresh(tie_key(&market.block_hash, h.worm_id, idx), h.worm_id, idx),
    };
    if !embedding.admit(book, replace, &fresh) {
        return false;
    }
    if let Some(index) = replace {
        book[index] = fresh;
    } else {
        book.push(fresh);
    }
    true
}

#[derive(Clone)]
pub(super) struct Batch {
    pub book: Vec<Order>,
    pub positions: BTreeMap<Account, i64>,
    pub fills: Vec<Fill>,
    pub fresh: Vec<(Account, u64)>,
    volume: u128,
}
fn offer(o: &Order, pos: i64) -> i64 {
    let pos = i128::from(pos);
    let (headroom, reducible) = match o.side {
        Side::Bid => (i128::from(i64::MAX) - pos, -pos),
        Side::Ask => (pos - i128::from(i64::MIN), pos),
    };
    let mut size = i128::from(o.size).min(headroom);
    if o.flags & REDUCE_ONLY != 0 {
        size = size.min(reducible.max(0));
    }
    size as i64
}
impl Batch {
    fn queue(&self, side: Side) -> Vec<usize> {
        let mut indices: Vec<_> = self
            .book
            .iter()
            .enumerate()
            .filter(|(_, o)| o.side == side)
            .map(|(i, _)| i)
            .collect();
        indices.sort_unstable_by(|&i, &j| {
            let (a, b) = (&self.book[i], &self.book[j]);
            (match side {
                Side::Bid => b.price.cmp(&a.price),
                Side::Ask => a.price.cmp(&b.price),
            })
            .then(a.priority.cmp(&b.priority))
        });
        indices
    }

    fn winning_trial(&self, mark: i64) -> Option<(i64, Self)> {
        let (bids, asks) = (self.queue(Side::Bid), self.queue(Side::Ask));
        let crossing_prices = self.book[*asks.first()?].price..=self.book[*bids.first()?].price;
        if crossing_prices.is_empty() {
            return None;
        }
        let candidates: BTreeSet<_> = self
            .book
            .iter()
            .map(|o| o.price)
            .chain([mark])
            .filter(|p| crossing_prices.contains(p))
            .collect();
        candidates
            .into_iter()
            .map(|p| (p, self.trial(p, &bids, &asks)))
            .filter(|(_, trial)| trial.volume > 0)
            .max_by_key(|(p, trial)| {
                (
                    trial.volume,
                    std::cmp::Reverse(p.abs_diff(mark)),
                    std::cmp::Reverse(*p),
                )
            })
    }

    fn trial(&self, p: i64, bids: &[usize], asks: &[usize]) -> Self {
        let mut batch = self.clone();
        let (mut b, mut a) = (0, 0);
        while b < bids.len() && a < asks.len() {
            let (bi, ai) = (bids[b], asks[a]);
            let (bid, ask) = (&batch.book[bi], &batch.book[ai]);
            if bid.price < p || ask.price > p {
                break;
            }
            let (buyer, seller) = (bid.account, ask.account);
            let bid_size = offer(bid, batch.positions[&buyer]);
            let ask_size = offer(ask, batch.positions[&seller]);
            let bid_younger = bid.priority > ask.priority;
            let cancel = if bid_size == 0 {
                Some(bi)
            } else if ask_size == 0 {
                Some(ai)
            } else if buyer == seller {
                Some(if bid_younger { bi } else { ai })
            } else {
                None
            };
            if let Some(i) = cancel {
                batch.book[i].size = 0;
            } else {
                let size = bid_size.min(ask_size);
                let side = if bid_younger { Side::Bid } else { Side::Ask };
                batch.fills.push(Fill {
                    buyer,
                    bid_id: bid.id,
                    seller,
                    ask_id: ask.id,
                    trade: TradeEntry {
                        price: p,
                        size,
                        side: side as u8,
                        _pad: [0; 7],
                    },
                });
                batch.volume += size as u128;
                *batch.positions.get_mut(&buyer).unwrap() += size;
                *batch.positions.get_mut(&seller).unwrap() -= size;
                batch.book[bi].size -= size;
                batch.book[ai].size -= size;
            }
            b += usize::from(batch.book[bi].size == 0);
            a += usize::from(batch.book[ai].size == 0);
        }
        batch
    }
}

pub(super) fn clear(
    book: Vec<Order>,
    positions: BTreeMap<Account, i64>,
    mark: i64,
    outcomes: &mut [IntentOutcome],
) -> (Option<i64>, Batch) {
    let (mut deferred, book): (Vec<_>, Vec<_>) = book
        .into_iter()
        .partition(|o| matches!(o.priority, Priority::Fresh(..)) && o.flags & POST_ONLY != 0);
    let opening = Batch {
        book,
        positions,
        fills: Vec::new(),
        fresh: Vec::new(),
        volume: 0,
    };
    let (price, mut batch) = match opening.winning_trial(mark) {
        Some((price, trial)) => (Some(price), trial),
        None => (None, opening),
    };
    batch.book.retain(|o| o.size > 0 && o.flags & IOC == 0);
    deferred.sort_unstable_by_key(|o| o.priority);
    for order in deferred {
        let crosses = batch.book.iter().any(|o| {
            o.side != order.side
                && match order.side {
                    Side::Bid => o.price <= order.price,
                    Side::Ask => o.price >= order.price,
                }
        });
        let Priority::Fresh(_, id, idx) = order.priority else {
            unreachable!("only fresh orders are deferred")
        };
        let slot = outcomes
            .binary_search_by_key(&(id, idx), |o| (o.worm_id, o.intent_idx))
            .expect("every staged intent has an outcome");
        outcomes[slot].disposition = if crosses {
            Disposition::DeferredPostOnlyDropped
        } else {
            batch.book.push(order);
            Disposition::DeferredPostOnlyInserted
        };
    }
    batch.book.sort_unstable_by_key(|o| o.priority);
    batch.fresh = batch
        .book
        .iter()
        .filter(|o| matches!(o.priority, Priority::Fresh(..)))
        .map(|o| (o.account, o.id))
        .collect();
    for (i, o) in batch.book.iter_mut().enumerate() {
        o.priority = Priority::Opening(i as u64);
    }
    (price, batch)
}
