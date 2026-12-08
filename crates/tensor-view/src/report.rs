//! The node's stdout JSON lines (`runtime-start`, `runtime-progress`,
//! `runtime-stop`; tensor-node/src/runtime.rs) and the cross-check of this
//! reader's replay against them: at each line's `client_committed` position
//! (the observer client's verified committed node), the replayed balances,
//! live-order count and node id must equal the line's `accounts`,
//! `live_orders` and `client_node`.
use crate::chain::GenesisChain;
use crate::journal::hex;
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Check {
    pub line: u64,
    pub kind: String,
    pub lease: Option<u64>,
    pub market: u32,
    pub position: u64,
    pub node: String,
    pub accounts: [(i64, i64); 2],
    pub live: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub checked: u64,
    pub matched: u64,
    pub mismatched: u64,
    pub pending: u64,
    /// Lines whose observer had no committed node (u64::MAX).
    pub skipped: u64,
}

#[derive(Default)]
pub struct Reports {
    pub lines: u64,
    pub bad_lines: u64,
    partial: Vec<u8>,
    /// The newest report of each market and the kind/ms of its line.
    pub latest: BTreeMap<u32, (String, Value, u64)>,
    pub last_kind: Option<String>,
    pub last_line_ms: u64,
    pub backend: Option<String>,
    pub starts: u64,
    pub stops: u64,
    pending: Vec<Check>,
    pub counts: BTreeMap<u32, Counts>,
    pub first_mismatch: Option<String>,
    pub other_genesis: u64,
}

fn accounts_of(v: &Value) -> Option<[(i64, i64); 2]> {
    let a = v.as_array()?;
    let pair = |i: usize| -> Option<(i64, i64)> {
        let p = a.get(i)?.as_array()?;
        Some((p.first()?.as_i64()?, p.get(1)?.as_i64()?))
    };
    Some([pair(0)?, pair(1)?])
}

impl Reports {
    /// Bytes appended to stdout.jsonl, received at `ms`.
    pub fn push(&mut self, bytes: &[u8], ms: u64, genesis: &str) {
        self.partial.extend_from_slice(bytes);
        while let Some(end) = self.partial.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.partial.drain(..=end).collect();
            self.line(&line[..line.len() - 1], ms, genesis);
        }
    }

    fn line(&mut self, bytes: &[u8], ms: u64, genesis: &str) {
        if bytes.iter().all(|b| b.is_ascii_whitespace()) {
            return;
        }
        self.lines += 1;
        let Ok(v) = serde_json::from_slice::<Value>(bytes) else {
            self.bad_lines += 1;
            return;
        };
        let kind = v["kind"].as_str().unwrap_or("").to_string();
        if !kind.starts_with("runtime-") {
            return;
        }
        self.last_kind = Some(kind.clone());
        self.last_line_ms = ms;
        match kind.as_str() {
            "runtime-start" => {
                self.starts += 1;
                if let Some(b) = v["backend"].as_str() {
                    self.backend = Some(b.to_string());
                }
            }
            "runtime-stop" => self.stops += 1,
            _ => {}
        }
        let lease = v["lease"].as_u64();
        for m in v["markets"].as_array().cloned().unwrap_or_default() {
            let Some(market) = m["market"].as_u64().map(|x| x as u32) else {
                continue;
            };
            if !genesis.is_empty() && m["genesis"].as_str().is_some_and(|g| g != genesis) {
                self.other_genesis += 1;
                continue;
            }
            self.latest.insert(market, (kind.clone(), m.clone(), ms));
            let (Some(position), Some(accounts), Some(live)) = (
                m["client_committed"].as_u64(),
                accounts_of(&m["accounts"]),
                m["live_orders"].as_u64(),
            ) else {
                continue;
            };
            self.pending.push(Check {
                line: self.lines,
                kind: kind.clone(),
                lease,
                market,
                position,
                node: m["client_node"].as_str().unwrap_or("").to_string(),
                accounts,
                live,
            });
        }
    }

    /// Check every line whose position the replay has reached.
    pub fn resolve(&mut self, chain: &GenesisChain) {
        let mut still = Vec::new();
        for c in std::mem::take(&mut self.pending) {
            let counts = self.counts.entry(c.market).or_default();
            if c.position == u64::MAX {
                counts.skipped += 1;
                continue;
            }
            let Some(m) = chain.markets.get(&c.market) else {
                still.push(c);
                continue;
            };
            let verdict = match m.snapshots.get(&c.position) {
                Some(s) => {
                    let node_ok = c.position == 0 || hex(&s.node) == c.node;
                    if node_ok && s.accounts == c.accounts && u64::from(s.live) == c.live {
                        Ok(())
                    } else {
                        Err(format!(
                            "stdout line {} ({}{}), market {}, position {}: chain says node {} accounts {:?} live {}; replay has node {} accounts {:?} live {}",
                            c.line,
                            c.kind,
                            c.lease.map(|l| format!(" lease {l}")).unwrap_or_default(),
                            c.market,
                            c.position,
                            c.node,
                            c.accounts,
                            c.live,
                            hex(&s.node),
                            s.accounts,
                            s.live
                        ))
                    }
                }
                None if c.position > m.head_position() => {
                    still.push(c);
                    continue;
                }
                None => Err(format!(
                    "stdout line {} ({}), market {}: position {} is not a node boundary of the replayed committed chain (head {})",
                    c.line,
                    c.kind,
                    c.market,
                    c.position,
                    m.head_position()
                )),
            };
            counts.checked += 1;
            match verdict {
                Ok(()) => counts.matched += 1,
                Err(text) => {
                    counts.mismatched += 1;
                    if self.first_mismatch.is_none() {
                        eprintln!("tensor-view: CROSS-CHECK MISMATCH: {text}");
                        self.first_mismatch = Some(text);
                    }
                }
            }
        }
        for c in self.counts.values_mut() {
            c.pending = 0;
        }
        for c in &still {
            self.counts.entry(c.market).or_default().pending += 1;
        }
        self.pending = still;
    }

    pub fn totals(&self) -> Counts {
        let mut t = Counts::default();
        for c in self.counts.values() {
            t.checked += c.checked;
            t.matched += c.matched;
            t.mismatched += c.mismatched;
            t.pending += c.pending;
            t.skipped += c.skipped;
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::tests::sample_log;
    use crate::chain::GenesisChain;

    #[test]
    fn lines_cross_check_against_the_replay() {
        let (log, nodes) = sample_log(3);
        let mut g = GenesisChain::new(None, vec![]);
        g.push(&log, 1);
        g.refresh();
        let gid = g.id_hex();
        let good = format!(
            "{{\"kind\":\"runtime-progress\",\"lease\":100,\"markets\":[{{\"market\":1,\"genesis\":\"{gid}\",\"client_committed\":6,\"client_node\":\"{}\",\"accounts\":[[-1,10],[1,-10]],\"live_orders\":0}}]}}\n",
            hex(&nodes[0].id)
        );
        let bad = format!(
            "{{\"kind\":\"runtime-stop\",\"markets\":[{{\"market\":1,\"genesis\":\"{gid}\",\"client_committed\":8,\"client_node\":\"{}\",\"accounts\":[[-3,30],[3,-30]],\"live_orders\":0}}]}}\n",
            hex(&nodes[1].id)
        );
        let ahead = format!(
            "{{\"kind\":\"runtime-progress\",\"markets\":[{{\"market\":1,\"genesis\":\"{gid}\",\"client_committed\":99,\"client_node\":\"\",\"accounts\":[[0,0],[0,0]],\"live_orders\":0}}]}}\n{{\"kind\":\"runtime-progress\",\"markets\":[{{\"market\":1,\"genesis\":\"{gid}\",\"client_committed\":18446744073709551615,\"accounts\":[[0,0],[0,0]],\"live_orders\":0}}]}}\n"
        );
        let mut r = Reports::default();
        let all = format!("{good}{bad}{ahead}");
        r.push(&all.as_bytes()[..20], 5, &gid);
        r.push(&all.as_bytes()[20..], 5, &gid);
        r.resolve(&g);
        let c = &r.counts[&1];
        // round 0 ends at position 4 (2 grants + 2 trades), not 6: the first line is not a node boundary
        assert_eq!(
            (c.checked, c.matched, c.mismatched, c.pending, c.skipped),
            (2, 0, 2, 1, 1)
        );
        let mut r = Reports::default();
        let fixed = good.replace("\"client_committed\":6", "\"client_committed\":4");
        r.push(fixed.as_bytes(), 5, &gid);
        r.resolve(&g);
        assert_eq!(r.counts[&1].matched, 1, "{:?}", r.first_mismatch);
    }
}
