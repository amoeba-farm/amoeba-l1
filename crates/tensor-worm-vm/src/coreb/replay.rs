//! A unified chain's worm bank on the host, for the service gateway's replay (`tensor-worm-vm
//! coreb-replay`; docs/worm.md 6.8). The gateway replays every row
//! of the chain in position order (service_unified.py UnifiedMarket); the engine's worm
//! (`tc/unified_worm.cuh`) changes the spot section's book and rows at every TICK, which the
//! gateway cannot predict without the VM. This module holds the bank (this crate's own
//! `Bank`, the reference the CUDA is compared with byte for byte) and applies to it what the
//! chain applied, in its order, one JSON object a line in and one out:
//!
//! - `open`: the term's bank, fresh (`market;units[;params]`'s words: no funds, no
//!   allocations) or carried (the section's manifest bytes and blobs, `worm_vm_section.decode`:
//!   the manifest decoded here, re-encoded and compared, code and weights matched by hash as
//!   `carry.cuh` install_section does);
//! - `upload`, `register`, `control`: rows 19-21 the chain applied (the gateway's row; a
//!   refusal here where the chain applied is the reply `{"ok": false}`);
//! - `funds`: STAKE and UNSTAKE (`tc/unified.cuh` do_stake: an owner's available funds);
//! - `gone`, `retick`: the engine removing a worm's order outside a TICK (HOUSE_TARGET, ROLL)
//!   and a ROLL's new grid (`unified_worm.cuh` worm_order_gone, worm_retick);
//! - `tick`: the leader's TICK (`worm_tick`): the section's book and the views of its accounts
//!   in, the changed orders, rows, fills and placements out (`market::apply_tick`);
//! - `mark`: the section's grid and mark after the opening, a HOUSE_TARGET or a ROLL
//!   (`worm_mark_refresh`: the bank's mark is in its manifest);
//! - `held`, `head`: what the rows hold back for the bank, and the manifest head.
//!
//! Every event that reads the market takes the section's grid (`grid`: lo, step, lot) and the
//! bank's mark (`mark`: the grid's tick nearest the section's sample, `worm_mark_refresh`; null
//! when absent), so the kind and mark are the engine's at that position.
use super::{
    manifest,
    market::{self as cb, basis_fill, CbMarket, CbOrder, House, TickInput, BID},
    registry::{
        blob_charge, Bank, Bridged, Funded, Kind, Owned, OwnerFunds, StakeParams, Worm, TEST_STAKE,
    },
    staging::Staged,
    wire,
};
use crate::{
    abi::{TradeEntry, WormHeader},
    Hash,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};

/// The engine's capacities (coreb common.cuh with the unified profile: TC_WORM_VM_PARTS, TC_WORM_VM_WORMS).
pub const STAGING: usize = 1024;
pub const REGISTRY: usize = 80;
pub const MARGIN_BPS: u16 = 10_000;

pub struct Replay {
    bank: Option<Bank>,
    units: u64,
}

fn unhex(v: &Value) -> Result<Vec<u8>, String> {
    let s = v.as_str().ok_or("expected a hex string")?;
    if s.len() % 2 != 0 {
        return Err("odd hex".into());
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn u(v: &Value, k: &str) -> Result<u64, String> {
    v[k].as_u64()
        .ok_or_else(|| format!("{k}: expected an unsigned integer"))
}
fn i(v: &Value, k: &str) -> Result<i64, String> {
    v[k].as_i64()
        .ok_or_else(|| format!("{k}: expected an integer"))
}
fn hash32(v: &Value) -> Result<Hash, String> {
    unhex(v)?
        .try_into()
        .map_err(|_| "expected 32 bytes".to_string())
}

/// A carried manifest's bytes back into a bank (manifest.rs encode, inverted).
pub fn decode_manifest(m: &[u8]) -> Result<Bank, String> {
    struct R<'a>(&'a [u8], usize);
    impl R<'_> {
        fn take(&mut self, n: usize) -> Result<&[u8], String> {
            let s = self.0.get(self.1..self.1 + n).ok_or("manifest: short")?;
            self.1 += n;
            Ok(s)
        }
        fn u8(&mut self) -> Result<u8, String> {
            Ok(self.take(1)?[0])
        }
        fn u16(&mut self) -> Result<u16, String> {
            Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
        }
        fn u32(&mut self) -> Result<u32, String> {
            Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
        }
        fn u64(&mut self) -> Result<u64, String> {
            Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
        }
        fn h(&mut self) -> Result<Hash, String> {
            Ok(self.take(32)?.try_into().unwrap())
        }
    }
    let mut r = R(m, 0);
    if r.take(8)? != manifest::MAGIC || r.u32()? != 1 {
        return Err("manifest: magic or version".into());
    }
    let market = r.u32()?;
    let chain = r.h()?;
    let mut b = Bank::new(chain, market, STAGING, REGISTRY);
    b.last_tick = r.u64()?;
    b.last_time_ms = r.u64()?;
    b.epoch = r.u64()?;
    let min_slot_stake = r.u64()?;
    let notional_per_amba = r.u64()?;
    let (levels_base, levels_step, levels_max, fault_limit) =
        (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
    let epoch_ms = r.u64()?;
    b.params = StakeParams {
        min_slot_stake,
        notional_per_amba,
        levels_base,
        levels_step,
        levels_max,
        epoch_ms,
        fault_limit,
    };
    let mark = r.u16()?;
    let present = r.u8()?;
    r.take(5)?;
    b.mark = (present != 0).then_some(mark);
    for t in b.tape.iter_mut() {
        *t = TradeEntry::from_bytes(r.take(24)?).map_err(str::to_string)?;
    }
    for _ in 0..r.u32()? {
        let owner = r.u32()?;
        r.u32()?;
        let f = OwnerFunds {
            available: r.u64()?,
            unstaking: r.u64()?,
            unlock_epoch: r.u64()?,
        };
        b.funds.insert(owner, f);
    }
    for _ in 0..r.u32()? {
        let sub = r.u32()?;
        b.allocations.insert(sub, r.u32()?);
    }
    for _ in 0..r.u32()? {
        let header = WormHeader::from_bytes(r.take(152)?).map_err(str::to_string)?;
        let owner = r.u32()?;
        let sub_account = r.u32()?;
        let basis_lots = r.u64()? as i64;
        let lo = r.u64()? as u128;
        let hi = r.u64()? as u128;
        let basis_cost = (hi << 64 | lo) as i128;
        let faults = r.u32()?;
        let mut orders = BTreeMap::new();
        for _ in 0..r.u32()? {
            let client = r.u32()?;
            let (side, flags, tick) = (r.u8()?, r.u8()?, r.u16()?);
            let (position, remaining) = (r.u64()?, r.u32()?);
            r.u32()?;
            orders.insert(
                client,
                Owned {
                    side,
                    flags,
                    tick,
                    position,
                    remaining,
                },
            );
        }
        let n = r.u32()? as usize;
        let state = r.take(n)?.to_vec();
        b.worms.insert(
            header.worm_id,
            Worm {
                header,
                owner,
                sub_account,
                code: Vec::new(),
                weights: Vec::new(),
                state,
                orders,
                basis_lots,
                basis_cost,
                faults,
            },
        );
    }
    if r.u32()? != 0 {
        return Err("manifest: a carried bank holds no staged parts".into());
    }
    for _ in 0..r.u32()? {
        let owner = r.u32()?;
        r.u32()?;
        b.amba.insert(
            owner,
            Bridged {
                received: r.u64()?,
                sent: r.u64()?,
            },
        );
    }
    if r.u32()? != 0 || r.1 != m.len() {
        return Err("manifest: trailing bytes".into());
    }
    if manifest::encode(&b) != m {
        return Err("manifest: re-encoded differently".into());
    }
    Ok(b)
}

impl Default for Replay {
    fn default() -> Self {
        Self::new()
    }
}

impl Replay {
    pub fn new() -> Self {
        Self {
            bank: None,
            units: 0,
        }
    }
    fn bank(&mut self) -> Result<&mut Bank, String> {
        self.bank.as_mut().ok_or_else(|| "no bank open".to_string())
    }
    /// The section's grid and the bank's mark at this position (`grid` [lo, step, lot], `mark`).
    fn market_words(&mut self, v: &Value) -> Result<(), String> {
        let g = v["grid"].as_array().ok_or("grid: [lo, step, lot]")?;
        let w: Vec<i64> = g
            .iter()
            .map(|x| x.as_i64().ok_or("grid"))
            .collect::<Result<_, _>>()?;
        if w.len() != 3 || w[1] <= 0 || w[2] <= 0 {
            return Err("grid: [lo, step, lot]".into());
        }
        let mark = match &v["mark"] {
            Value::Null => None,
            m => Some(m.as_u64().ok_or("mark")? as u16),
        };
        let b = self.bank()?;
        b.kind = Kind::Spot {
            lo: w[0],
            step: w[1],
            lot: w[2],
        };
        b.mark = mark;
        Ok(())
    }
    fn head(&self) -> String {
        self.bank
            .as_ref()
            .map_or_else(String::new, |b| hex(&manifest::head(b)))
    }

    /// One request line's reply.
    pub fn handle(&mut self, v: &Value) -> Value {
        match self.apply(v) {
            Ok(mut out) => {
                out["ok"] = json!(true);
                out
            }
            Err(e) => json!({"ok": false, "error": e}),
        }
    }

    fn apply(&mut self, v: &Value) -> Result<Value, String> {
        let op = v["op"].as_str().ok_or("op")?;
        match op {
            "open" => {
                let chain = hash32(&v["chain"])?;
                let market = u(v, "market")? as u32;
                self.units = u(v, "units")?;
                let mut b = if v["manifest"].is_null() {
                    let mut b = Bank::new(chain, market, STAGING, REGISTRY);
                    b.params = match v["params"].as_array() {
                        None => TEST_STAKE,
                        Some(p) if p.len() == 7 => {
                            let p: Vec<u64> = p
                                .iter()
                                .map(|x| x.as_u64().ok_or("params"))
                                .collect::<Result<_, _>>()?;
                            StakeParams {
                                min_slot_stake: p[0],
                                notional_per_amba: p[1],
                                levels_base: p[2] as u32,
                                levels_step: p[3] as u32,
                                levels_max: p[4] as u32,
                                epoch_ms: p[5],
                                fault_limit: p[6] as u32,
                            }
                        }
                        _ => return Err("params: 7 integers".into()),
                    };
                    b
                } else {
                    let mut b = decode_manifest(&unhex(&v["manifest"])?)?;
                    if b.market != market {
                        return Err(format!("manifest: market {}, not {market}", b.market));
                    }
                    let mut blobs: BTreeMap<(u64, Hash), Vec<u8>> = BTreeMap::new();
                    for x in v["blobs"].as_array().ok_or("blobs")? {
                        let kind = x[0].as_u64().ok_or("blob kind")?;
                        let data = unhex(&x[1])?;
                        let h = if kind == 1 {
                            crate::abi::code_hash(&data)
                        } else {
                            crate::abi::weights_hash(&data)
                        };
                        blobs.insert((kind, h), data);
                    }
                    for w in b.worms.values_mut() {
                        w.code = blobs
                            .get(&(1, w.header.bytecode_hash))
                            .ok_or("a worm's code is not carried")?
                            .clone();
                        w.weights = blobs
                            .get(&(2, w.header.weights_hash))
                            .ok_or("a worm's weights are not carried")?
                            .clone();
                    }
                    b.state_used = b.worms.values().map(|w| w.state.len() as u64).sum();
                    b.blob_term = blobs.values().map(|d| blob_charge(d.len())).sum();
                    b.chain = chain;
                    b
                };
                b.kind = Kind::Spot {
                    lo: 0,
                    step: 1,
                    lot: 1,
                };
                self.bank = Some(b);
                Ok(json!({"head": self.head()}))
            }
            "upload" => {
                let bytes = unhex(&v["bytes"])?;
                let part = wire::parse_part(&bytes).map_err(|e| format!("malformed {e:?}"))?;
                let code = match self.bank()?.upload(part) {
                    Ok(Staged::Added) => 0,
                    Ok(Staged::Present) => 1,
                    Ok(Staged::Full) => return Err("staging full".into()),
                    Err(r) => return Err(format!("refused {r:?}")),
                };
                Ok(json!({"code": code, "head": self.head()}))
            }
            "register" => {
                self.market_words(v)?;
                let body = unhex(&v["body"])?;
                let r =
                    wire::Register::from_bytes(&body).map_err(|e| format!("malformed {e:?}"))?;
                let row = v["row"].as_array().ok_or("row")?;
                let row = Funded {
                    net_lots: row[0].as_i64().ok_or("row")?,
                    collateral: row[1].as_i64().ok_or("row")?,
                };
                let signer = u(v, "signer")? as u32;
                let live = u(v, "live")? as u32;
                let parts = match self.bank()?.register(signer, &r, row, live) {
                    Ok(super::registry::Applied::Registered { parts, .. }) => parts,
                    Ok(other) => return Err(format!("register applied as {other:?}")),
                    Err(e) => return Err(format!("refused {e:?}")),
                };
                Ok(json!({"parts": parts, "head": self.head()}))
            }
            "control" => {
                self.market_words(v)?;
                let body = unhex(&v["body"])?;
                let c = wire::Control::from_bytes(&body).map_err(|e| format!("malformed {e:?}"))?;
                let signer = u(v, "signer")? as u32;
                let applied = self
                    .bank()?
                    .control(signer, &c)
                    .map_err(|e| format!("refused {e:?}"))?;
                use super::registry::Applied as A;
                let cancel = match applied {
                    A::Paused { .. } | A::Unstaked { staked: 0, .. } => {
                        Some(self.bank()?.worms[&c.worm_id].sub_account)
                    }
                    _ => None,
                };
                Ok(json!({"cancel": cancel, "head": self.head()}))
            }
            "funds" => {
                let owner = u(v, "owner")? as u32;
                let available = u(v, "available")?;
                self.bank()?.set_funds(owner, available);
                Ok(json!({"head": self.head()}))
            }
            "gone" => {
                // unified_worm.cuh worm_order_gone: the entry naming `position` leaves the index; what a LIMIT took
                // of it since the last tick settles into the basis at `cost` first.
                let account = u(v, "account")? as u32;
                let position = u(v, "position")?;
                let remaining = u(v, "remaining")? as u32;
                let side = u(v, "side")? as u8;
                let cost = i(v, "cost")?;
                let b = self.bank()?;
                if let Some(w) = b.worms.values_mut().find(|w| w.sub_account == account) {
                    if let Some((&client, o)) =
                        w.orders.iter().find(|(_, o)| o.position == position)
                    {
                        let had = o.remaining;
                        if had > remaining {
                            let lots = i64::from(had - remaining);
                            basis_fill(w, if side == BID { lots } else { -lots }, cost);
                        }
                        w.orders.remove(&client);
                    }
                }
                Ok(json!({}))
            }
            "retick" => {
                // unified_worm.cuh worm_retick: every entry to its cost's tick on the new grid; an entry whose cost the
                // new grid lacks was taken whole since the last tick: settled at the old cost, removed.
                let f = v["from"].as_array().ok_or("from")?;
                let t = v["to"].as_array().ok_or("to")?;
                let (flo, fstep) = (f[0].as_u64().ok_or("from")?, f[1].as_u64().ok_or("from")?);
                let (tlo, tstep) = (t[0].as_u64().ok_or("to")?, t[1].as_u64().ok_or("to")?);
                let moved = |tick: u16| -> Option<u16> {
                    let cost = flo + u64::from(tick) * fstep;
                    if cost < tlo || (cost - tlo) % tstep != 0 {
                        return None;
                    }
                    let q = (cost - tlo) / tstep;
                    (q < 1024).then_some(q as u16)
                };
                let b = self.bank()?;
                for w in b.worms.values_mut() {
                    let clients: Vec<u32> = w.orders.keys().copied().collect();
                    for client in clients {
                        let o = w.orders[&client];
                        if let Some(q) = moved(o.tick) {
                            w.orders.get_mut(&client).unwrap().tick = q;
                        } else {
                            let lots = i64::from(o.remaining);
                            basis_fill(
                                w,
                                if o.side == BID { lots } else { -lots },
                                (flo + u64::from(o.tick) * fstep) as i64,
                            );
                            w.orders.remove(&client);
                        }
                    }
                }
                Ok(json!({}))
            }
            "tick" => self.tick(v),
            "mark" => {
                // worm_mark_refresh: the opening, HOUSE_TARGET and ROLL write the section's grid and mark into the bank.
                self.market_words(v)?;
                Ok(json!({"head": self.head()}))
            }
            "held" => {
                let b = self.bank()?;
                let mut held: BTreeMap<u32, u128> = BTreeMap::new();
                for (o, f) in &b.funds {
                    *held.entry(*o).or_default() +=
                        u128::from(f.available) + u128::from(f.unstaking);
                }
                for w in b.worms.values() {
                    *held.entry(w.owner).or_default() += u128::from(w.header.staked_amba);
                }
                let held: Vec<Value> = held.iter().map(|(o, h)| json!([o, *h as u64])).collect();
                let bound: Vec<u32> = b.worms.values().map(|w| w.sub_account).collect();
                Ok(
                    json!({"held": held, "bound": bound, "active": b.active_count(), "head": self.head()}),
                )
            }
            "head" => {
                Ok(json!({"head": self.head(), "manifest": hex(&manifest::encode(self.bank()?))}))
            }
            _ => Err(format!("unknown op {op}")),
        }
    }

    fn tick(&mut self, v: &Value) -> Result<Value, String> {
        self.market_words(v)?;
        let mut book = Vec::new();
        for o in v["book"].as_array().ok_or("book")? {
            let o = o.as_array().ok_or("book entry")?;
            let n = |k: usize| o.get(k).and_then(Value::as_u64).ok_or("book entry");
            book.push(CbOrder {
                position: n(0)?,
                account: n(1)? as u32,
                side: n(2)? as u8,
                tick: n(3)? as u16,
                remaining: n(4)? as u32,
            });
        }
        let mut accounts = BTreeMap::new();
        for r in v["rows"].as_array().ok_or("rows")? {
            let r = r.as_array().ok_or("row")?;
            accounts.insert(
                r[0].as_u64().ok_or("row")? as u32,
                Funded {
                    net_lots: r[1].as_i64().ok_or("row")?,
                    collateral: r[2].as_i64().ok_or("row")?,
                },
            );
        }
        let house = match v["house"].as_array() {
            Some(h) => Some(House {
                account: h[0].as_u64().ok_or("house")? as u32,
                bid_max: h[1].as_i64().ok_or("house")?,
                ask_min: h[2].as_i64().ok_or("house")?,
            }),
            None => None,
        };
        let before = CbMarket {
            market: self.bank()?.market,
            executed: u(v, "executed")?,
            accounts,
            book,
            order_capacity: u(v, "capacity")? as usize,
            house,
        };
        let input = TickInput {
            tick_id: before.executed + 1,
            block_hash: hash32(&v["hash"])?,
            max_tick_compute_units: self.units,
            initial_margin_bps: MARGIN_BPS,
            time_ms: u(v, "time_ms")?,
        };
        let mut after = before.clone();
        let o = match cb::apply_tick(self.bank()?, &mut after, &input) {
            Ok(o) => o,
            Err(t) => {
                return Ok(
                    json!({"refused": super::bundle::tick_refusal_code(t), "head": self.head()}),
                );
            }
        };
        let was: BTreeMap<u64, &CbOrder> = before.book.iter().map(|c| (c.position, c)).collect();
        let now: BTreeMap<u64, &CbOrder> = after.book.iter().map(|c| (c.position, c)).collect();
        let mut changes = Vec::new();
        for (p, c) in &was {
            let rem = now.get(p).map_or(0, |n| n.remaining);
            if rem != c.remaining {
                changes.push(json!([p, c.side, c.tick, c.account, c.remaining, rem]));
            }
        }
        let mut rows = Vec::new();
        for (a, f) in &after.accounts {
            let b = before.accounts.get(a).copied().unwrap_or_default();
            if *f != b {
                rows.push(json!([
                    a,
                    f.net_lots - b.net_lots,
                    f.collateral - b.collateral
                ]));
            }
        }
        let bank = self.bank()?;
        let placements: Vec<Value> = o
            .placements
            .iter()
            .map(|p| {
                let sub = bank.worms.get(&p.worm_id).map(|w| w.sub_account);
                json!([
                    p.worm_id,
                    p.client_id,
                    p.side,
                    p.flags,
                    p.tick,
                    p.size,
                    p.position,
                    sub
                ])
            })
            .collect();
        Ok(json!({
            "position": o.position, "clearing": o.clearing_tick, "fills": o.fills, "placements": placements,
            "tripped": o.tripped, "changes": changes, "rows": rows, "executed": after.executed, "head": self.head(),
        }))
    }
}

/// `tensor-worm-vm coreb-replay`: one JSON object a line in, one out, until the input ends.
pub fn serve(input: impl BufRead, mut output: impl Write) -> io::Result<()> {
    let mut r = Replay::new();
    for line in input.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let out = match serde_json::from_str::<Value>(&line) {
            Ok(v) => r.handle(&v),
            Err(e) => json!({"ok": false, "error": format!("json: {e}")}),
        };
        serde_json::to_writer(&mut output, &out)?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_round_trip() {
        let mut b = Bank::new([7; 32], 5, STAGING, REGISTRY);
        b.set_funds(3, 10);
        b.allocations.insert(9, 3);
        b.mark = Some(512);
        let m = manifest::encode(&b);
        let d = decode_manifest(&m).unwrap();
        assert_eq!(manifest::encode(&d), m);
    }
}
