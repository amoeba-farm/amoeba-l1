//! The shapes the dev website already reads (web/src/lib/futures/types.ts,
//! api/API.md), filled from the replayed certified history. View conventions
//! (the chain itself has no units, names or expiry):
//!
//! * a limit order at price p is the site's full-range claim: lo 0, hi = grid
//!   = 1023, entryValue p, stepValue 1, valueDecimals 0, k 10000 (one tick x
//!   one lot shows as $0.01), lotUsdPerPoint 0.01;
//! * markets are `l1-<id>` for the newest genesis, `l1-<genesis8>-<id>` for
//!   earlier ones; the newest market's trades and candles continue the same
//!   market id's history from earlier geneses, each trade labelled with its
//!   genesis;
//! * accounts are `l1-account-0` and `l1-account-1` (any slot of a Worm VM
//!   v2 market, whose rows are collateral in quote atoms);
//! * a VM-on market's v2 state is `/v1/markets/:m/worms` (`worms`).
use crate::chain::{Fill, MarketChain};
use crate::journal::hex;
use crate::market::{Resting, BID};
use crate::mirror::{now_ms, GenesisDir, Mirror};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub const GRID: u32 = 1023;
pub const K: u64 = 10_000;
/// Display-only expiry: the chain has none. 2100-01-01T00:00:00Z.
pub const EXPIRY_TS: u64 = 4_102_444_800;
pub const ACCOUNT_PREFIX: &str = "l1-account-";

pub struct Names {
    pub symbols: BTreeMap<u32, String>,
}

impl Names {
    pub fn symbol(&self, id: u32) -> Option<&str> {
        self.symbols.get(&id).map(String::as_str)
    }
}

pub fn product_id(symbol: &str) -> String {
    let mut b = symbol.as_bytes().to_vec();
    b.resize(32, 0);
    hex(&b)
}

fn short(g: &GenesisDir) -> String {
    let h = g.chain.id_hex();
    let h = if h.is_empty() { g.name.clone() } else { h };
    h.chars().take(8).collect()
}

pub fn market_key(mirror: &Mirror, gi: usize, id: u32) -> String {
    if gi + 1 == mirror.geneses.len() {
        format!("l1-{id}")
    } else {
        format!("l1-{}-{id}", short(&mirror.geneses[gi]))
    }
}

/// `:market` → (genesis index, market id): `l1-<id>`, `l1-<genesis8>-<id>`, a symbol or a label.
pub fn resolve(mirror: &Mirror, names: &Names, key: &str) -> Option<(usize, u32)> {
    let newest = mirror.geneses.len().checked_sub(1)?;
    let listed = |gi: usize, id: u32| {
        mirror.geneses[gi].chain.markets.contains_key(&id) && names.symbol(id).is_some()
    };
    if let Some(rest) = key.strip_prefix("l1-") {
        if let Ok(id) = rest.parse::<u32>() {
            return listed(newest, id).then_some((newest, id));
        }
        let (g8, id) = rest.split_once('-')?;
        let id = id.parse::<u32>().ok()?;
        let gi = mirror.geneses.iter().position(|g| short(g) == g8)?;
        return listed(gi, id).then_some((gi, id));
    }
    let upper = key.to_uppercase();
    for (gi, g) in mirror.geneses.iter().enumerate().rev() {
        for &id in g.chain.markets.keys() {
            if let Some(sym) = names.symbol(id) {
                if gi == newest && (sym == upper || label(sym).to_uppercase() == upper) {
                    return Some((gi, id));
                }
                if label_at(sym, g).to_uppercase() == upper {
                    return Some((gi, id));
                }
            }
        }
    }
    None
}

fn label(symbol: &str) -> String {
    format!("{symbol} L1")
}
fn label_at(symbol: &str, g: &GenesisDir) -> String {
    format!("{symbol} L1 {}", short(g))
}

fn owner(account: u32) -> String {
    format!("{ACCOUNT_PREFIX}{account}")
}

pub fn decimal(numerator: i128, denominator: i128) -> String {
    // 4 decimals, rounded half away from zero, no trailing zeros.
    let scaled = (numerator * 10_000 * 2 + denominator.signum() * numerator.signum() * denominator)
        / (2 * denominator);
    let neg = scaled < 0;
    let a = scaled.unsigned_abs();
    let (int, frac) = (a / 10_000, a % 10_000);
    let mut s = format!("{}{int}", if neg { "-" } else { "" });
    if frac != 0 {
        let f = format!("{frac:04}");
        s.push('.');
        s.push_str(f.trim_end_matches('0'));
    }
    s
}

/// Every fill this market id shows: earlier geneses' committed fills, then
/// the given genesis's committed and tentative ones; oldest first.
pub fn fills_for(mirror: &Mirror, gi: usize, id: u32, merged: bool) -> Vec<(usize, &Fill)> {
    let mut out = Vec::new();
    let newest = gi + 1 == mirror.geneses.len();
    let from = if merged && newest { 0 } else { gi };
    for (i, g) in mirror.geneses.iter().enumerate().take(gi + 1).skip(from) {
        if let Some(m) = g.chain.markets.get(&id) {
            out.extend(m.fills.iter().map(|f| (i, f)));
            if i == gi && newest {
                out.extend(m.tentative_fills.iter().map(|f| (i, f)));
            }
        }
    }
    out
}

pub fn signature(mirror: &Mirror, gi: usize, id: u32, f: &Fill) -> String {
    format!(
        "{}-m{}-p{}-f{}",
        short(&mirror.geneses[gi]),
        id,
        f.taker_position,
        f.n
    )
}

pub fn trade_json(mirror: &Mirror, gi: usize, id: u32, f: &Fill, key: &str) -> Value {
    let g = &mirror.geneses[gi];
    json!({
        "signature": signature(mirror, gi, id, f),
        "eventIndex": f.n,
        "slot": f.taker_position,
        "ts": f.ms / 1000,
        "tsMs": f.ms,
        "side": if f.taker_side == BID { "buy" } else { "sell" },
        "lo": 0, "hi": GRID, "loValue": "0", "hiValue": GRID.to_string(),
        "lots": f.qty,
        "premium": (u64::from(f.qty) * u64::from(f.price) * K).to_string(),
        "entryValue": f.price.to_string(),
        "sources": "orders",
        "taker": owner(f.taker_account),
        "maker": owner(f.maker_account),
        "makerSlot": f.maker_position,
        "batch": f.batch,
        "final": f.final_,
        "genesis": g.chain.id_hex(),
        "market": key,
    })
}

fn order_json(r: &Resting, ms: Option<u64>) -> Value {
    json!({
        "slot": r.position, "seq": r.position.to_string(), "owner": owner(r.account),
        "side": if r.side == BID { "long" } else { "short" },
        "lo": 0, "hi": GRID, "loValue": "0", "hiValue": GRID.to_string(),
        "lots": r.remaining, "placedLots": r.placed,
        "price": (u64::from(r.price) * K).to_string(), "entryValue": r.price.to_string(),
        "escrow": "0", "close": null, "claim": null,
        "placedTs": ms.map(|m| m / 1000),
    })
}

fn source_json(r: &Resting, full: bool) -> Value {
    let mut v = json!({
        "source": {"kind": "order", "slot": r.position},
        "side": if r.side == BID { "long" } else { "short" },
        "lo": 0, "hi": GRID, "loValue": "0", "hiValue": GRID.to_string(),
        "lots": r.remaining, "entryValue": r.price.to_string(),
    });
    if full {
        v["source"]["seq"] = json!(r.position.to_string());
        v["owner"] = json!(owner(r.account));
        v["price"] = json!((u64::from(r.price) * K).to_string());
    }
    v
}

/// The market's resting orders: committed state, or the tentative one.
fn resting(m: &MarketChain, tentative: bool) -> (Vec<Resting>, u64) {
    match (&m.tentative_state, tentative) {
        (Some(s), true) => (s.market.resting(), s.market.executed),
        _ => (m.state.market.resting(), m.state.market.executed),
    }
}

fn placed_ms(m: &MarketChain, position: u64) -> Option<u64> {
    let i = m.events.partition_point(|e| e.position < position);
    m.events
        .get(i)
        .filter(|e| e.position == position)
        .map(|e| e.ms)
        .or_else(|| {
            m.tentative_events
                .iter()
                .find(|e| e.position == position)
                .map(|e| e.ms)
        })
}

pub fn book(mirror: &Mirror, gi: usize, id: u32, key: &str, tentative: bool) -> Value {
    let m = &mirror.geneses[gi].chain.markets[&id];
    let (rest, slot) = resting(m, tentative);
    let mut orders: Vec<&Resting> = rest.iter().collect();
    orders.sort_by_key(|r| r.position);
    json!({
        "market": key, "slot": slot, "final": !tentative || m.tentative_state.is_none(),
        "orders": orders.iter().map(|r| order_json(r, placed_ms(m, r.position))).collect::<Vec<_>>(),
        "ladders": [],
        "sources": rest.iter().map(|r| source_json(r, true)).collect::<Vec<_>>(),
    })
}

pub fn book_event(mirror: &Mirror, gi: usize, id: u32, key: &str) -> Value {
    let m = &mirror.geneses[gi].chain.markets[&id];
    let (rest, slot) = resting(m, false);
    json!({"market": key, "slot": slot, "sources": rest.iter().map(|r| source_json(r, false)).collect::<Vec<_>>()})
}

pub fn depth(
    mirror: &Mirror,
    gi: usize,
    id: u32,
    lo: Option<u32>,
    hi: Option<u32>,
) -> Result<Value, String> {
    let (lo, hi) = (lo.unwrap_or(0), hi.unwrap_or(GRID));
    if lo >= hi || hi > GRID {
        return Err("0 <= lo < hi <= grid".into());
    }
    let m = &mirror.geneses[gi].chain.markets[&id];
    let (rest, _) = resting(m, false);
    let mut asks: BTreeMap<u32, u64> = BTreeMap::new();
    let mut bids: BTreeMap<u32, u64> = BTreeMap::new();
    // Every order is the full-range claim: only that shape has depth.
    if lo == 0 && hi == GRID {
        for r in &rest {
            *(if r.side == BID { &mut bids } else { &mut asks })
                .entry(r.price)
                .or_default() += u64::from(r.remaining);
        }
    }
    let levels = |it: Vec<(u32, u64)>| {
        let mut cum = 0;
        it.into_iter()
            .map(|(p, lots)| {
                cum += lots;
                json!({"premium": (u64::from(p) * K).to_string(), "entryValue": p.to_string(), "lots": lots, "cumulativeLots": cum})
            })
            .collect::<Vec<_>>()
    };
    Ok(json!({
        "lo": lo, "hi": hi, "loValue": lo.to_string(), "hiValue": hi.to_string(),
        "asks": levels(asks.into_iter().collect()),
        "bids": levels(bids.into_iter().rev().collect()),
    }))
}

pub fn market_view(mirror: &Mirror, names: &Names, gi: usize, id: u32) -> Value {
    let g = &mirror.geneses[gi];
    let m = &g.chain.markets[&id];
    let newest = gi + 1 == mirror.geneses.len();
    let key = market_key(mirror, gi, id);
    let symbol = names.symbol(id).unwrap_or("L1");
    let fills: Vec<(usize, &Fill)> = fills_for(mirror, gi, id, true)
        .into_iter()
        .filter(|(_, f)| f.final_)
        .collect();
    let now = now_ms();
    let day_ago = now.saturating_sub(86_400_000);
    let last = fills.last().map(|(_, f)| f);
    let volume24: u64 = fills
        .iter()
        .filter(|(_, f)| f.ms >= day_ago)
        .map(|(_, f)| u64::from(f.qty))
        .sum();
    let change24 = last.map(|l| {
        let before = fills
            .iter()
            .rev()
            .find(|(_, f)| f.ms < day_ago)
            .or_else(|| fills.iter().find(|(_, f)| f.ms >= day_ago));
        let base = before.map(|(_, f)| f.price).unwrap_or(l.price);
        (i64::from(l.price) - i64::from(base)).to_string()
    });
    let claims_open = m
        .state
        .market
        .accounts
        .iter()
        .filter(|b| b.net_lots != 0)
        .count();
    let start_s = if g.first_ms == u64::MAX {
        0
    } else {
        g.first_ms / 1000
    };
    json!({
        "market": key,
        "symbol": symbol,
        "productId": product_id(symbol),
        "expiryTs": EXPIRY_TS,
        "label": if newest { label(symbol) } else { label_at(symbol, g) },
        "status": if newest { "open" } else { "settled" },
        "tradable": newest,
        "closed": !newest,
        "retired": !newest,
        "period": format!("l1-{}", short(g)),
        "periodState": {"status": if newest { "live" } else { "settled" }, "plannedListingTs": start_s, "effectiveListingTs": start_s,
                        "expiryTs": EXPIRY_TS, "valueDecimals": 0, "settlementValue": null},
        "vault": "",
        "grid": GRID, "k": K.to_string(), "stepValue": "1", "valueDecimals": 0, "lotUsdPerPoint": "0.01",
        "referenceValue": null,
        "index": null,
        "lastEntryValue": last.map(|f| f.price.to_string()),
        "lastTradeTs": last.map(|f| f.ms / 1000),
        "settlementValue": null,
        "trades": fills.len(),
        "volumeLots": fills.iter().map(|(_, f)| u64::from(f.qty)).sum::<u64>(),
        "volumePremium": fills.iter().map(|(_, f)| u64::from(f.qty) * u64::from(f.price) * K).sum::<u64>().to_string(),
        "backing": "0", "reserved": "0", "custody": "0",
        "claimsOpen": claims_open,
        "volume24hLots": volume24,
        "change24hValue": change24,
        "suggestion": {"sigmaValue": "0", "lowValue": "0", "highValue": GRID.to_string(), "lo": 0, "hi": GRID,
                       "centerValue": last.map(|f| f.price.to_string()).unwrap_or_else(|| "0".into()), "vol": "0", "source": "l1-full-range"},
        "maker": null, "pool": null, "credit": null,
        "slot": m.state.market.executed,
        "chainTime": now / 1000,
        "l1": {
            "viewOnly": true, "genesis": g.chain.id_hex(), "marketId": id,
            "committedPosition": m.head_position(), "tentativePosition": m.tentative_state.as_ref().map(|s| s.market.executed),
            "liveOrders": m.state.market.live,
            "verified": m.replay_error.is_none() && m.issue_count == 0 && g.chain.log.error.is_none() && g.errors.is_empty()
                && g.reports.counts.get(&id).is_none_or(|c| c.mismatched == 0),
        },
    })
}

/// The listed markets: the newest genesis's, then (with `all`) earlier ones.
pub fn markets(mirror: &Mirror, names: &Names, all: bool) -> Value {
    let mut out = Vec::new();
    for (gi, g) in mirror.geneses.iter().enumerate().rev() {
        if gi + 1 != mirror.geneses.len() && !all {
            break;
        }
        for &id in g.chain.markets.keys() {
            if names.symbol(id).is_some() {
                out.push(market_view(mirror, names, gi, id));
            }
        }
    }
    json!({ "markets": out })
}

pub fn trades(mirror: &Mirror, gi: usize, id: u32, limit: usize, before: Option<&str>) -> Value {
    let key = market_key(mirror, gi, id);
    let all = fills_for(mirror, gi, id, true);
    let start = match before {
        Some(sig) => all
            .iter()
            .rev()
            .position(|(i, f)| signature(mirror, *i, id, f) == sig)
            .map(|i| i + 1)
            .unwrap_or(all.len()),
        None => 0,
    };
    let out: Vec<Value> = all
        .iter()
        .rev()
        .skip(start)
        .take(limit)
        .map(|(i, f)| trade_json(mirror, *i, id, f, &key))
        .collect();
    json!({ "trades": out })
}

pub fn candles(
    mirror: &Mirror,
    gi: usize,
    id: u32,
    resolution: u64,
    from: Option<u64>,
    to: Option<u64>,
) -> Value {
    let to = to.unwrap_or(now_ms() / 1000);
    let from = from.unwrap_or(to.saturating_sub(500 * resolution));
    let mut buckets: BTreeMap<u64, (u32, u32, u32, u32, u64)> = BTreeMap::new();
    for (_, f) in fills_for(mirror, gi, id, true) {
        let t = f.ms / 1000;
        if !f.final_ || t < from || t > to {
            continue;
        }
        let b = t / resolution * resolution;
        let e = buckets
            .entry(b)
            .or_insert((f.price, f.price, f.price, f.price, 0));
        e.1 = e.1.max(f.price);
        e.2 = e.2.min(f.price);
        e.3 = f.price;
        e.4 += u64::from(f.qty);
    }
    json!({
        "resolution": resolution,
        "candles": buckets.into_iter().map(|(t, (o, h, l, c, v))| json!({"t": t, "o": o, "h": h, "l": l, "c": c, "v": v})).collect::<Vec<_>>(),
    })
}

pub fn index(mirror: &Mirror, names: &Names, gi: usize, id: u32) -> Value {
    json!({"market": market_key(mirror, gi, id), "symbol": names.symbol(id), "expiryTs": EXPIRY_TS, "month": null, "points": []})
}

pub fn account(mirror: &Mirror, names: &Names, who: &str) -> Value {
    let mut markets = Vec::new();
    let account = who
        .strip_prefix(ACCOUNT_PREFIX)
        .and_then(|n| n.parse::<u32>().ok())
        .filter(|&a| a < crate::market::ACCOUNTS);
    if let (Some(a), Some(gi)) = (account, mirror.geneses.len().checked_sub(1)) {
        let g = &mirror.geneses[gi];
        for (&id, m) in &g.chain.markets {
            let Some(symbol) = names.symbol(id) else {
                continue;
            };
            if a >= m.state.root_slots() {
                continue;
            }
            let b = m.state.market.accounts[a as usize];
            let rest: Vec<Resting> = m
                .state
                .market
                .resting()
                .into_iter()
                .filter(|r| r.account == a)
                .collect();
            if b.net_lots == 0 && b.cash_ticks == 0 && rest.is_empty() {
                continue;
            }
            let lots = b.net_lots.unsigned_abs();
            let mut claims = Vec::new();
            if lots != 0 {
                let long = b.net_lots > 0;
                let cash = i128::from(b.cash_ticks);
                // Entry from cash per lot where the signs say it is an average price paid/received.
                let meaningful = if long { cash <= 0 } else { cash >= 0 };
                let entry = if meaningful {
                    decimal(cash.abs(), i128::from(lots))
                } else {
                    "0".to_string()
                };
                claims.push(json!({
                    "slot": a, "seq": "0", "side": if long { "long" } else { "short" },
                    "lo": 0, "hi": GRID, "loValue": "0", "hiValue": GRID.to_string(),
                    "lots": lots, "cost": "0", "reserved": "0", "entryValue": entry,
                    "entryMeaningful": meaningful,
                    // No collateral, cap or settlement on this chain: no cost or payout figures.
                    "openedTs": null, "maxPayout": "0",
                    "payoutAtIndex": null, "pnlAtIndex": null, "exit": null,
                }));
            }
            markets.push(json!({
                "market": market_key(mirror, gi, id), "symbol": symbol, "label": label(symbol), "expiryTs": EXPIRY_TS,
                "status": "open", "tradable": true, "retired": false, "markValue": null,
                "trader": {"slot": a, "free": (i128::from(b.cash_ticks) * i128::from(K as u32)).to_string(), "reserved": "0", "paidOut": "0"},
                "orders": rest.iter().map(|r| order_json(r, placed_ms(m, r.position))).collect::<Vec<_>>(),
                "claims": claims, "ladder": null, "lp": null,
                "l1": if m.state.market.funded {
                    json!({"netLots": b.net_lots, "collateral": b.cash_ticks, "committedPosition": m.head_position()})
                } else {
                    json!({"netLots": b.net_lots, "cashTicks": b.cash_ticks, "committedPosition": m.head_position()})
                },
            }));
        }
    }
    json!({"owner": who, "usdc": "0", "usdcAta": "", "usdcAtaExists": false, "markets": markets})
}

/// `GET /v1/markets/:m/worms`: a VM-on market's Worm VM v2 state at its
/// committed position (the bank: worms with owner, sub-account, stake and
/// status; owners' funds; manifest head and active subroot, comparable with
/// the validators' `worm vm watch` lines), and its ticks, newest first, each
/// with the manifest head and subroot after it. `vm: false` on any other.
pub fn worms(mirror: &Mirror, gi: usize, id: u32, key: &str, limit: usize) -> Value {
    let m = &mirror.geneses[gi].chain.markets[&id];
    let Some(w) = m.state.worm.as_deref() else {
        return json!({"market": key, "vm": false});
    };
    let b = &w.bank;
    let worms: Vec<Value> = b
        .worms
        .values()
        .map(|x| {
            let h = &x.header;
            json!({
                "wormId": h.worm_id.to_string(), "owner": x.owner, "subAccount": x.sub_account,
                "stake": h.staked_amba.to_string(), "tier": h.tier,
                "status": crate::worm::status(h.active, h.staked_amba),
                "maxPositionNotional": h.max_position_notional.to_string(), "maxDrawdownBps": h.max_drawdown_bps,
                "faults": x.faults, "orders": x.orders.len(),
                "row": {"netLots": m.state.market.row(x.sub_account).net_lots,
                        "collateral": m.state.market.row(x.sub_account).collateral.to_string()},
            })
        })
        .collect();
    let funds: Vec<Value> = b
        .funds
        .iter()
        .map(|(o, f)| {
            json!({"owner": o, "available": f.available.to_string(),
                             "unstaking": f.unstaking.to_string(), "unlockEpoch": f.unlock_epoch})
        })
        .collect();
    let ticks: Vec<Value> = m
        .events
        .iter()
        .rev()
        .filter_map(|e| {
            let v = e.worm.as_deref()?;
            let t = v.tick.as_ref()?;
            Some(json!({
                "position": e.position, "timeMs": t.time_ms, "admitted": t.admitted.len(),
                "tripped": t.tripped.iter().map(|x| x.to_string()).collect::<Vec<_>>(),
                "intents": t.intents, "clearingTick": t.clearing_tick, "fills": t.fills.len(),
                "placements": t.placements, "droppedCrossing": t.dropped_crossing,
                "activeAfter": v.active, "manifestHead": hex(&v.head),
                "subroot": v.subroot.map(|r| hex(&r)),
            }))
        })
        .take(limit)
        .collect();
    let encoded = tensor_worm_vm::coreb::manifest::encode(b);
    json!({
        "market": key, "vm": true, "position": m.state.market.executed,
        "activeCount": b.active_count(),
        "manifestHead": hex(&tensor_worm_vm::coreb::manifest::head_of(&encoded)),
        "manifestLength": encoded.len(),
        "subroot": crate::worm::subroot(b).map(|r| hex(&r)),
        "mark": b.mark, "lastTick": b.last_tick, "epoch": b.epoch, "stagedParts": b.staging.len(),
        "rowsNotApplied": m.worm_refused,
        "worms": worms, "funds": funds, "ticks": ticks,
    })
}

pub const VERIFIED: &[&str] = &[
    "journal log framing: group header and body CRC-32C, entry CRC-32C, group sequence, per-journal offsets",
    "each journal's record hash chain: header digest, footer hash, sequence and previous-record hash, genesis, market and validator",
    "node ids recomputed from their headers (node_id, protocol/history.cuh)",
    "every certified event of the committed chain re-applied in order by a port of the ordered admission rules (auth.cuh) and market rules (tc.cuh): each must be admitted, and node positions must follow",
    "replayed balances, live-order count and node id at the observer's committed position against every runtime-start/progress/stop line of stdout.jsonl",
];
pub const NOT_VERIFIED: &[&str] = &[
    "certificate signatures: neither the Falcon nor the Ed25519 (hot-key) signatures of DECISION certificates, nor checkpoint certificates, are checked; the committed node is taken from the validators' own DECISION records",
    "request signatures: Falcon root signatures on grants/revocations and Ed25519 session signatures on trades are taken as checked by the GPU; so is a granted session key's Ed25519 point validity",
    "state roots and history roots (commitment format 2): node.state and node.history are not recomputed",
    "a CATCH_UP_COMMIT's covered node is approximated (highest checkpoint at or below which quorum weight checkpointed), without signature checks",
    "tentative events: shown only along one unambiguous path of stored nodes extending the committed node; they may never be committed",
];
/// What "verified" means here, and nothing more.
pub const BASIS: &str = "committed = the validators' own DECISION records (signatures not checked); journal framing and record hash chains checked; replay cross-checked against the chain's reported balances, live orders and node ids. This is not a verification of finality.";

pub fn status(mirror: &Mirror, names: &Names) -> Value {
    let now = now_ms();
    let Some(g) = mirror.newest() else {
        return json!({"viewOnly": true, "genesis": null, "markets": [], "mirror": {"path": mirror.root, "geneses": 0}});
    };
    let gi = mirror.geneses.len() - 1;
    let last = mirror.last_change_ms();
    let markets: Vec<Value> = g
        .chain
        .markets
        .iter()
        .map(|(&id, m)| {
            let latest = g.reports.latest.get(&id);
            let rep = latest.map(|(_, v, _)| v);
            let counts = g.reports.counts.get(&id).cloned().unwrap_or_default();
            let validators: Vec<Value> = m
                .validators
                .iter()
                .map(|(&v, t)| {
                    let reported = rep.and_then(|r| r["validators"].get(v as usize)).cloned();
                    let pick = |k: &str| reported.as_ref().map(|r| r[k].clone()).unwrap_or(Value::Null);
                    json!({
                        "index": v,
                        "committed": pick("committed"), "executed": pick("executed"), "view": pick("view"),
                        "journalSequence": pick("journal_sequence"), "state": pick("state"), "node": pick("node"), "error": pick("error"),
                        "journal": {
                            "records": t.journal.as_ref().map(|j| j.records), "lastSequence": t.journal.as_ref().map(|j| j.sequence),
                            "error": t.journal.as_ref().and_then(|j| j.error.clone()),
                            "committedPosition": t.committed.and_then(|c| m.nodes.get(&c)).map(|n| n.node.position),
                            "committedNode": t.committed.map(|c| hex(&c)),
                            "decisions": t.decisions, "fallbacks": t.fallbacks, "catchUpCommits": t.catch_up_commits,
                            "recordKinds": t.kinds.iter().map(|(k, n)| (crate::chain::journal_kind_name(*k).to_string(), json!(n))).collect::<serde_json::Map<_, _>>(),
                        },
                    })
                })
                .collect();
            json!({
                "id": id, "symbol": names.symbol(id), "market": names.symbol(id).map(|_| market_key(mirror, gi, id)),
                "committed": {"position": m.head_position(), "node": m.chain.last().map(|c| hex(c)), "nodes": m.chain.len(),
                              "events": m.events.len(), "fills": m.fills.len(), "receivedMs": m.head_ms},
                "tentative": {"nodes": m.tentative_nodes, "position": m.tentative_state.as_ref().map(|s| s.market.executed),
                              "events": m.tentative_events.len(), "fills": m.tentative_fills.len()},
                "liveOrders": m.state.market.live,
                "accounts": (0..2).map(|a| { let b = m.state.market.accounts[a]; json!([b.net_lots, b.cash_ticks]) }).collect::<Vec<_>>(),
                "observer": rep.map(|r| json!({
                    "clientCommitted": r["client_committed"], "clientNode": r["client_node"], "finalDecisions": r["final_decisions"],
                    "tentativeReceipts": r["tentative_receipts"], "liveOrders": r["live_orders"], "accounts": r["accounts"],
                    "verifiedRequests": r["verified_requests"], "error": r["error"],
                    "line": latest.map(|l| l.0.clone()), "lineReceivedMs": latest.map(|l| l.2),
                })),
                "validators": validators,
                "replay": {"error": m.replay_error, "nodesStored": m.nodes.len(), "nodeIdsChecked": m.nodes_checked,
                           "nodeIdMismatches": m.node_id_mismatches, "conflicts": m.conflicts, "rebuilds": m.rebuilds,
                           "issues": m.issues, "issueCount": m.issue_count},
                "crossCheck": {"checked": counts.checked, "matched": counts.matched, "mismatched": counts.mismatched,
                               "pending": counts.pending, "skippedNoObserverNode": counts.skipped},
                "verified": m.replay_error.is_none() && counts.mismatched == 0 && m.issue_count == 0
                    && g.chain.log.error.is_none() && g.errors.is_empty(),
            })
        })
        .collect();
    let totals = g.reports.totals();
    let age = if last == 0 {
        None
    } else {
        Some((now.saturating_sub(last)) as f64 / 1000.0)
    };
    json!({
        "viewOnly": true,
        "reader": "tensor-view: a client-side reader of the L1's certified history, after the fact. It reads mirrored journal archives and the node's stdout; it is not a validator and not part of the chain, and it does not order, match, sign or vote.",
        "genesis": g.chain.id_hex(),
        "profile": g.profile(),
        "backend": g.reports.backend,
        "earlierGeneses": mirror.geneses[..gi].iter().map(|e| json!({"genesis": e.chain.id_hex(), "key": short(e), "firstMs": e.first_ms, "lastChangeMs": e.last_change_ms,
            "markets": e.chain.markets.iter().map(|(&id, m)| json!({"id": id, "committedPosition": m.head_position(), "fills": m.fills.len()})).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "mirror": {
            "path": g.path, "archiveFiles": g.archive_files, "archiveBytes": g.archive_bytes,
            "logGroups": g.chain.log.groups, "logEntries": g.chain.log.entries, "logError": g.chain.log.error, "logPendingBytes": g.chain.log.pending(),
            "stdoutLines": g.reports.lines, "stdoutBadLines": g.reports.bad_lines, "runtimeStarts": g.reports.starts, "runtimeStops": g.reports.stops,
            "lastLine": g.reports.last_kind, "lastLineMs": g.reports.last_line_ms,
            "lastArchiveArrivalMs": g.last_arrival_ms,
            "lastChangeMs": last, "ageSeconds": age,
            "staleHint": age.is_some_and(|a| a > 10.0),
            "errors": g.errors,
        },
        "crossCheck": {"checked": totals.checked, "matched": totals.matched, "mismatched": totals.mismatched, "pending": totals.pending,
                       "skippedNoObserverNode": totals.skipped, "firstMismatch": g.reports.first_mismatch},
        "verified": VERIFIED,
        "notVerified": NOT_VERIFIED,
        "basis": BASIS,
        "conventions": {
            "order": "a limit order at price p shows as the full-range claim lo 0, hi 1023, entryValue p; k 10000 atoms (one tick x one lot = $0.01)",
            "markets": "l1-<id> for the newest genesis; l1-<genesis8>-<id> for earlier ones (listed with ?all=1 as closed); the newest market's trades and candles include earlier geneses' fills of the same market id",
            "times": "ts: arrival on this VM of the archive file that carried the event's node (unix seconds; tsMs in ms)",
            "expiryTs": EXPIRY_TS,
            "accounts": ["l1-account-0", "l1-account-1"],
        },
        "markets": markets,
        "nowMs": now,
    })
}

pub fn config(mirror: &Mirror, names: &Names) -> Value {
    let g = mirror.newest();
    let markets: Vec<Value> = g
        .map(|g| {
            g.chain
                .markets
                .keys()
                .filter_map(|&id| {
                    names
                        .symbol(id)
                        .map(|s| json!({"id": format!("l1-{id}"), "marketId": id, "symbol": s}))
                })
                .collect()
        })
        .unwrap_or_default();
    json!({
        "cluster": "amoeba-l1",
        "rpcUrl": null,
        "programs": {"oracle": "", "futures": null},
        "usdcMint": "",
        "usdcDecimals": 6,
        "sponsor": "",
        "l1": {
            "viewOnly": true,
            "genesis": g.map(|g| g.chain.id_hex()),
            "profile": g.and_then(|g| g.profile()),
            "backend": g.and_then(|g| g.reports.backend.clone()).unwrap_or_else(|| "gpunetio-sim".into()),
            "markets": markets,
            "accounts": ["l1-account-0", "l1-account-1"],
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals() {
        assert_eq!(decimal(30, 3), "10");
        assert_eq!(decimal(10, 3), "3.3333");
        assert_eq!(decimal(20, 3), "6.6667");
        assert_eq!(decimal(-25, 10), "-2.5");
        assert_eq!(decimal(0, 7), "0");
        assert_eq!(product_id("RAMX"), "52414d58".to_string() + &"0".repeat(56));
    }
}
