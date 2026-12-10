//! One genesis's journals, read after the fact: the nodes the validators
//! stored, what each journal says is committed, the committed chain those
//! decisions name, and a replay of its certified events (auth + market ports)
//! for display. Tentative events are those of stored nodes that extend the
//! committed node along a single path; they are shown, marked not final.
//!
//! A market with a Worm VM v2 opening (`crate::worm::Opening`) replays as a
//! funded Core B market with kinds 19-22. There a row that is not applied
//! (a refused v2 row, a kind-23 row, a TICK with nothing to do) takes no
//! position, as on the chain: it is counted (`worm_refused`) and the replay
//! goes on; an applied TICK takes its placements' positions after its own.
//! The node's position must still be where the replay ends.
use crate::auth::{Refused, State};
use crate::framing::{Entry, LogReader};
use crate::journal::{decode_command, hex, kind, Command, Id, JournalReader, Node};
use crate::market::{reason, Tx, BID};
use crate::worm::{Opening, WormEvent};
use std::collections::{BTreeMap, HashMap};

/// One certified (or tentative) event, as replayed.
#[derive(Clone, Debug)]
pub struct Event {
    pub position: u64,
    pub node: Id,
    pub kind: u32,
    pub account: u32,
    pub nonce: u64,
    pub session: u64,
    pub trade: Option<Tx>,
    pub control: u32,
    pub rejected: bool,
    pub reason: u8,
    pub filled: u32,
    pub rested: u32,
    pub ms: u64,
    pub final_: bool,
    /// A v2 row's summary (VM-on markets).
    pub worm: Option<Box<WormEvent>>,
}

#[derive(Clone, Debug)]
pub struct Fill {
    pub taker_position: u64,
    /// Index of this fill within its event.
    pub n: u32,
    pub taker_account: u32,
    /// The taker's side (0 bid = buy, 1 ask = sell).
    pub taker_side: u8,
    pub maker_account: u32,
    pub maker_position: u64,
    pub price: u32,
    pub qty: u32,
    pub ms: u64,
    pub final_: bool,
    /// A v2 tick's batch fill at its clearing tick: `taker` is the buyer,
    /// `maker` the seller, `maker_position` 0 (no resting maker order).
    pub batch: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub node: Id,
    pub accounts: [(i64, i64); 2],
    pub live: u32,
}

pub struct NodeRec {
    pub node: Node,
    pub events: Vec<Vec<u8>>,
    pub ms: u64,
}

#[derive(Default)]
pub struct ValidatorTrack {
    pub journal: Option<JournalReader>,
    pub committed: Option<Id>,
    pub kinds: BTreeMap<u32, u64>,
    pub decisions: u64,
    pub fallbacks: u64,
    pub catch_up_commits: u64,
    pub last_ms: u64,
}

pub struct MarketChain {
    pub id: u32,
    pub genesis: Id,
    pub nodes: HashMap<Id, NodeRec>,
    children: HashMap<Id, Vec<Id>>,
    pub validators: BTreeMap<u32, ValidatorTrack>,
    pub chain: Vec<Id>,
    on_chain: HashMap<Id, usize>,
    pub state: State,
    pub events: Vec<Event>,
    pub fills: Vec<Fill>,
    pub snapshots: BTreeMap<u64, Snapshot>,
    pub tentative_nodes: usize,
    pub tentative_events: Vec<Event>,
    pub tentative_fills: Vec<Fill>,
    pub tentative_state: Option<State>,
    pub node_id_mismatches: u64,
    pub nodes_checked: u64,
    pub conflicts: u64,
    pub rebuilds: u64,
    pub replay_error: Option<String>,
    pub issues: Vec<String>,
    pub issue_count: u64,
    pub head_ms: u64,
    /// Bumped whenever anything shown changes.
    pub version: u64,
    quorum: (Vec<u64>, u64),
    /// The market's Worm VM v2 opening (none: a legacy market).
    pub opening: Option<Opening>,
    /// Committed rows that took no position (VM-on markets).
    pub worm_refused: u64,
}

const KEPT_ISSUES: usize = 20;

impl MarketChain {
    pub fn new(genesis: Id, id: u32, weights: Vec<u64>) -> MarketChain {
        MarketChain::with_opening(genesis, id, weights, None)
    }

    pub fn with_opening(
        genesis: Id,
        id: u32,
        weights: Vec<u64>,
        opening: Option<Opening>,
    ) -> MarketChain {
        let total: u64 = weights.iter().sum();
        let quorum = if total == 0 { 3 } else { total * 2 / 3 + 1 };
        let mut m = MarketChain {
            id,
            genesis,
            nodes: HashMap::new(),
            children: HashMap::new(),
            validators: BTreeMap::new(),
            chain: Vec::new(),
            on_chain: HashMap::new(),
            state: State::new(genesis, id),
            events: Vec::new(),
            fills: Vec::new(),
            snapshots: BTreeMap::new(),
            tentative_nodes: 0,
            tentative_events: Vec::new(),
            tentative_fills: Vec::new(),
            tentative_state: None,
            node_id_mismatches: 0,
            nodes_checked: 0,
            conflicts: 0,
            rebuilds: 0,
            replay_error: None,
            issues: Vec::new(),
            issue_count: 0,
            head_ms: 0,
            version: 0,
            quorum: (weights, quorum),
            opening,
            worm_refused: 0,
        };
        m.state = m.opened_state();
        m.snapshots.insert(
            0,
            Snapshot {
                node: [0; 32],
                accounts: [(0, 0); 2],
                live: 0,
            },
        );
        m
    }

    /// The state the market opens with; a bad opening is a replay error (and
    /// the legacy model, which then replays nothing).
    fn opened_state(&mut self) -> State {
        match State::open(self.genesis, self.id, self.opening.as_ref()) {
            Ok(s) => s,
            Err(e) => {
                self.replay_error = Some(format!("m{}: {e}", self.id));
                State::new(self.genesis, self.id)
            }
        }
    }

    fn issue(&mut self, text: String) {
        self.issue_count += 1;
        if self.issues.len() < KEPT_ISSUES {
            eprintln!("tensor-view: {text}");
            self.issues.push(text);
        }
    }

    pub fn head_position(&self) -> u64 {
        self.chain
            .last()
            .map(|id| self.nodes[id].node.position)
            .unwrap_or(0)
    }

    /// One log entry of one of this market's journals.
    pub fn ingest(&mut self, entry: &Entry, ms: u64) {
        let genesis = self.genesis;
        let track = self.validators.entry(entry.validator).or_default();
        let journal = track.journal.get_or_insert_with(|| {
            JournalReader::new(entry.market, entry.validator, Some(genesis))
        });
        let had_error = journal.error.is_some();
        let records = journal.push(&entry.record);
        if !had_error {
            if let Some(e) = journal.error.clone() {
                self.issue(e);
            }
        }
        for r in records {
            let track = self.validators.get_mut(&entry.validator).unwrap();
            *track.kinds.entry(r.kind).or_default() += 1;
            track.last_ms = ms;
            let decoded = decode_command(&r.payload);
            let cmd = match decoded {
                Some(c) => c,
                None => {
                    self.issue(format!(
                        "m{} v{} record {} ({}): payload does not decode",
                        self.id,
                        entry.validator,
                        r.sequence,
                        kind::name(r.kind)
                    ));
                    continue;
                }
            };
            match cmd {
                Command::Node { node, events } => {
                    if node.market != self.id {
                        self.issue(format!(
                            "m{} record {}: node of market {}",
                            self.id, r.sequence, node.market
                        ));
                        continue;
                    }
                    if !self.nodes.contains_key(&node.id) {
                        self.nodes_checked += 1;
                        if node.computed_id(&self.genesis) != node.id {
                            self.node_id_mismatches += 1;
                            self.issue(format!(
                                "m{}: node {} id does not match its header",
                                self.id,
                                hex(&node.id)
                            ));
                            continue;
                        }
                        self.children.entry(node.parent).or_default().push(node.id);
                        self.nodes.insert(node.id, NodeRec { node, events, ms });
                        self.version += 1;
                    } else if self.nodes[&node.id].events != events {
                        self.issue(format!(
                            "m{}: node {} stored twice with different events",
                            self.id,
                            hex(&node.id)
                        ));
                    }
                }
                Command::Decision { node, .. } => {
                    let track = self.validators.get_mut(&entry.validator).unwrap();
                    track.decisions += 1;
                    track.committed = Some(node);
                }
                Command::Fallback { root } => {
                    let track = self.validators.get_mut(&entry.validator).unwrap();
                    track.fallbacks += 1;
                    track.committed = Some(root.id);
                }
                Command::CatchUpCommit { checkpoints } => {
                    if let Some(m) = self.covered(&checkpoints) {
                        let current = self.validators[&entry.validator]
                            .committed
                            .and_then(|c| self.nodes.get(&c))
                            .map(|n| n.node.position);
                        let track = self.validators.get_mut(&entry.validator).unwrap();
                        track.catch_up_commits += 1;
                        if current.is_none_or(|p| m.position > p) {
                            track.committed = Some(m.id);
                        }
                    }
                }
                Command::Other => {}
            }
        }
    }

    /// The node a checkpoint certificate commits (`verify_checkpoint_certificate`),
    /// approximated without signature checks: the highest checkpointed node
    /// that checkpoints of quorum weight are at or above (the committed chain
    /// is one chain).
    fn covered(&self, checkpoints: &[(u32, Node)]) -> Option<Node> {
        let (weights, quorum) = &self.quorum;
        let weight = |signer: u32| weights.get(signer as usize).copied().unwrap_or(1);
        let mut best: Option<Node> = None;
        for (_, n) in checkpoints {
            let w: u64 = checkpoints
                .iter()
                .filter(|(_, k)| k.position >= n.position)
                .map(|(s, _)| weight(*s))
                .sum();
            if w >= *quorum && best.as_ref().is_none_or(|b| n.position > b.position) {
                best = Some(n.clone());
            }
        }
        best
    }

    /// Recompute the committed chain, replay what it gained, and the tentative tail.
    pub fn refresh(&mut self) {
        let before = (
            self.chain.len(),
            self.tentative_events.len(),
            self.tentative_nodes,
        );
        // The committed head: the highest committed node any journal names that we hold.
        let mut head: Option<Id> = None;
        for t in self.validators.values() {
            if let Some(c) = t.committed {
                if let Some(n) = self.nodes.get(&c) {
                    if head.is_none_or(|h| n.node.position > self.nodes[&h].node.position) {
                        head = Some(c);
                    }
                }
            }
        }
        if let Some(head) = head {
            // Walk back to the chain we have, or to the first node.
            let mut path = Vec::new();
            let mut at = head;
            let mut joined = None;
            loop {
                if let Some(&i) = self.on_chain.get(&at) {
                    joined = Some(i);
                    break;
                }
                let Some(rec) = self.nodes.get(&at) else {
                    break;
                };
                path.push(at);
                at = rec.node.parent;
            }
            path.reverse();
            let complete = match joined {
                Some(_) => true,
                None => path.first().is_some_and(|f| {
                    let r = &self.nodes[f];
                    r.node.position == r.events.len() as u64
                }),
            };
            if complete && !path.is_empty() {
                let extends = match joined {
                    Some(i) => i + 1 == self.chain.len(),
                    None => self.chain.is_empty(),
                };
                if !extends {
                    // The head no longer extends what was replayed (a FALLBACK,
                    // or conflicting decisions): replay again from the start.
                    self.rebuilds += 1;
                    let mut full = match joined {
                        Some(i) => self.chain[..=i].to_vec(),
                        None => Vec::new(),
                    };
                    full.extend(path);
                    self.issue(format!("m{}: committed head moved off the replayed chain; replaying from the start", self.id));
                    self.reset();
                    path = full;
                }
                for id in path {
                    if self.replay_error.is_some() {
                        break;
                    }
                    self.replay_node(id);
                }
            }
            // Every journal's committed node should be on the chain (or not held yet / ahead of it).
            let mut conflicts = 0;
            for t in self.validators.values() {
                if let Some(c) = t.committed {
                    if let Some(n) = self.nodes.get(&c) {
                        if !self.on_chain.contains_key(&c)
                            && n.node.position <= self.head_position()
                        {
                            conflicts += 1;
                        }
                    }
                }
            }
            if conflicts != self.conflicts {
                self.conflicts = conflicts;
                if conflicts > 0 {
                    self.issue(format!(
                        "m{}: {conflicts} journal(s) name a committed node off the chain",
                        self.id
                    ));
                }
            }
        }
        self.refresh_tentative();
        if before
            != (
                self.chain.len(),
                self.tentative_events.len(),
                self.tentative_nodes,
            )
        {
            self.version += 1;
        }
    }

    fn reset(&mut self) {
        self.chain.clear();
        self.on_chain.clear();
        self.replay_error = None;
        self.worm_refused = 0;
        self.state = self.opened_state();
        self.events.clear();
        self.fills.clear();
        self.snapshots.clear();
        self.snapshots.insert(
            0,
            Snapshot {
                node: [0; 32],
                accounts: [(0, 0); 2],
                live: 0,
            },
        );
    }

    fn replay_node(&mut self, id: Id) {
        let rec = &self.nodes[&id];
        let (node, ms) = (rec.node.clone(), rec.ms);
        let raw = rec.events.clone();
        // Every row takes a position on a legacy market; on a VM-on market
        // one that is not applied takes none, so the node can hold more.
        let vm = self.state.worm.is_some();
        let most = self.state.market.executed + raw.len() as u64;
        if node.position > most
            || (!vm && node.position != most)
            || node.position < self.state.market.executed
        {
            self.replay_error = Some(format!(
                "m{}: node {} at position {} with {} events does not follow position {}",
                self.id,
                hex(&id),
                node.position,
                raw.len(),
                self.state.market.executed
            ));
            return;
        }
        let mut state = self.state.clone();
        let (mut events, mut fills) = (Vec::new(), Vec::new());
        let refused = match replay_events(&mut state, &raw, id, ms, true, &mut events, &mut fills) {
            Ok(n) if state.market.executed == node.position => n,
            Ok(_) => {
                self.replay_error = Some(format!(
                    "m{}: node {} at position {}: its events end the replay at position {}",
                    self.id,
                    hex(&id),
                    node.position,
                    state.market.executed
                ));
                let text = self.replay_error.clone().unwrap();
                self.issue(text);
                return;
            }
            Err(e) => {
                self.replay_error = Some(format!("m{}: node {}: {e}", self.id, hex(&id)));
                let text = self.replay_error.clone().unwrap();
                self.issue(text);
                return;
            }
        };
        self.worm_refused += refused;
        self.state = state;
        self.events.extend(events);
        self.fills.extend(fills);
        self.on_chain.insert(id, self.chain.len());
        self.chain.push(id);
        self.head_ms = ms;
        let a = &self.state.market.accounts;
        self.snapshots.insert(
            node.position,
            Snapshot {
                node: id,
                accounts: [
                    (a[0].net_lots, a[0].cash_ticks),
                    (a[1].net_lots, a[1].cash_ticks),
                ],
                live: self.state.market.live,
            },
        );
    }

    fn refresh_tentative(&mut self) {
        // Follow stored descendants of the committed head while the deepest
        // path is unique; stop where branches tie.
        let start = self.chain.last().copied();
        let mut path = Vec::new();
        let mut at = start;
        loop {
            let kids: Vec<Id> = match at {
                Some(a) => self.children.get(&a).cloned().unwrap_or_default(),
                None => self
                    .nodes
                    .values()
                    .filter(|r| {
                        r.node.position == r.events.len() as u64
                            && !self.nodes.contains_key(&r.node.parent)
                    })
                    .map(|r| r.node.id)
                    .collect(),
            };
            let depths: Vec<(u64, Id)> = kids.iter().map(|k| (self.depth(k), *k)).collect();
            let Some(max) = depths.iter().map(|d| d.0).max() else {
                break;
            };
            let best: Vec<&(u64, Id)> = depths.iter().filter(|d| d.0 == max).collect();
            if best.len() != 1 {
                break;
            }
            path.push(best[0].1);
            at = Some(best[0].1);
        }
        self.tentative_events.clear();
        self.tentative_fills.clear();
        self.tentative_nodes = 0;
        self.tentative_state = None;
        if path.is_empty() || self.replay_error.is_some() {
            return;
        }
        let mut state = self.state.clone();
        let vm = state.worm.is_some();
        for id in path {
            let rec = &self.nodes[&id];
            let most = state.market.executed + rec.events.len() as u64;
            if rec.node.position > most || (!vm && rec.node.position != most) {
                break;
            }
            let (mut ev, mut fi) = (Vec::new(), Vec::new());
            let mut next = state.clone();
            if replay_events(&mut next, &rec.events, id, rec.ms, false, &mut ev, &mut fi).is_err()
                || next.market.executed != rec.node.position
            {
                break;
            }
            state = next;
            self.tentative_events.extend(ev);
            self.tentative_fills.extend(fi);
            self.tentative_nodes += 1;
        }
        if self.tentative_nodes > 0 {
            self.tentative_state = Some(state);
        }
    }

    fn depth(&self, id: &Id) -> u64 {
        let mut d = 0;
        let mut frontier = vec![*id];
        while !frontier.is_empty() {
            d += 1;
            frontier = frontier
                .iter()
                .flat_map(|f| self.children.get(f).cloned().unwrap_or_default())
                .collect();
        }
        d
    }
}

fn refused(r: Refused) -> String {
    format!("{r:?}")
}

/// Replay a node's events in order. On a legacy market every event of a
/// certified node was APPLIED on the GPU; a refusal here is reported, never
/// skipped. On a VM-on market a row that is not applied takes no position, as
/// on the chain: counted (the result) and skipped; a refusal that only a
/// broken replay gives (CORRUPT_STATE, POSITION_EXHAUSTED) is still an error.
pub fn replay_events(
    state: &mut State,
    raw: &[Vec<u8>],
    node: Id,
    ms: u64,
    final_: bool,
    events: &mut Vec<Event>,
    fills: &mut Vec<Fill>,
) -> Result<u64, String> {
    let mut not_applied = 0;
    for (i, bytes) in raw.iter().enumerate() {
        let a = match state.apply(bytes) {
            Ok(a) => a,
            Err(r)
                if state.worm.is_some()
                    && !matches!(r, Refused::CorruptState | Refused::PositionExhausted) =>
            {
                not_applied += 1;
                continue;
            }
            Err(r) => {
                return Err(format!(
                    "event {i} refused by the replay ({}); certified history must apply",
                    refused(r)
                ))
            }
        };
        let o = a.outcome.clone().unwrap_or_default();
        events.push(Event {
            position: a.position,
            node,
            kind: a.parsed.kind,
            account: a.parsed.account,
            nonce: a.parsed.nonce,
            session: a.parsed.session,
            trade: a.parsed.trade,
            control: a.control,
            rejected: o.rejected,
            reason: if a.outcome.is_some() {
                o.reason
            } else {
                reason::OK
            },
            filled: o.filled,
            // An applied v2 row's code (its leaf's `rested`).
            rested: a.worm.as_ref().map_or(o.rested, |w| w.code),
            ms,
            final_,
            worm: a.worm.clone(),
        });
        // A tick's batch fills, at its clearing tick.
        if let Some(t) = a.worm.as_ref().and_then(|w| w.tick.as_ref()) {
            for (n, &(buyer, seller, lots)) in t.fills.iter().enumerate() {
                fills.push(Fill {
                    taker_position: a.position,
                    n: n as u32,
                    taker_account: buyer,
                    taker_side: BID,
                    maker_account: seller,
                    maker_position: 0,
                    price: u32::from(t.clearing_tick.unwrap_or(0)),
                    qty: lots,
                    ms,
                    final_,
                    batch: true,
                });
            }
        }
        if let (Some(t), Some(out)) = (a.parsed.trade, a.outcome) {
            for (n, f) in out.fills.iter().enumerate() {
                fills.push(Fill {
                    taker_position: a.position,
                    n: n as u32,
                    taker_account: t.account,
                    taker_side: t.side,
                    maker_account: f.maker_account,
                    maker_position: f.maker_position,
                    price: f.price,
                    qty: f.qty,
                    ms,
                    final_,
                    batch: false,
                });
            }
        }
    }
    Ok(not_applied)
}

/// One genesis: the log and every market in it.
pub struct GenesisChain {
    pub genesis: Option<Id>,
    pub log: LogReader,
    pub markets: BTreeMap<u32, MarketChain>,
    weights: Vec<u64>,
    pub log_error_reported: bool,
    /// Worm VM v2 openings by market id (the `--worm-vm-open` input).
    pub openings: BTreeMap<u32, Opening>,
}

impl GenesisChain {
    pub fn new(genesis: Option<Id>, weights: Vec<u64>) -> GenesisChain {
        GenesisChain {
            genesis,
            log: LogReader::default(),
            markets: BTreeMap::new(),
            weights,
            log_error_reported: false,
            openings: BTreeMap::new(),
        }
    }

    pub fn with_openings(mut self, openings: BTreeMap<u32, Opening>) -> GenesisChain {
        self.openings = openings;
        self
    }

    fn market(&self, genesis: Id, id: u32) -> MarketChain {
        MarketChain::with_opening(
            genesis,
            id,
            self.weights.clone(),
            self.openings.get(&id).cloned(),
        )
    }

    /// Log bytes that arrived at `ms` (unix milliseconds).
    pub fn push(&mut self, bytes: &[u8], ms: u64) {
        let entries = self.log.push(bytes);
        if let (Some(e), false) = (&self.log.error, self.log_error_reported) {
            eprintln!("tensor-view: journal log: {e}");
            self.log_error_reported = true;
        }
        for e in entries {
            if self.genesis.is_none() && e.record.len() >= 64 {
                let g: Id = e.record[32..64].try_into().unwrap();
                self.genesis = Some(g);
                // Markets declared from genesis.json before any record named the chain.
                let ids: Vec<u32> = self
                    .markets
                    .values()
                    .filter(|m| m.validators.is_empty())
                    .map(|m| m.id)
                    .collect();
                for id in ids {
                    let m = self.market(g, id);
                    self.markets.insert(id, m);
                }
            }
            let genesis = self.genesis.unwrap_or([0; 32]);
            if !self.markets.contains_key(&e.market) {
                let m = self.market(genesis, e.market);
                self.markets.insert(e.market, m);
            }
            self.markets.get_mut(&e.market).unwrap().ingest(&e, ms);
        }
    }

    /// The markets genesis.json lists, shown (empty) before their first record.
    pub fn declare(&mut self, ids: &[u32]) {
        let genesis = self.genesis.unwrap_or([0; 32]);
        for &id in ids {
            if !self.markets.contains_key(&id) {
                let m = self.market(genesis, id);
                self.markets.insert(id, m);
            }
        }
    }

    pub fn refresh(&mut self) {
        for m in self.markets.values_mut() {
            m.refresh();
        }
    }

    pub fn id_hex(&self) -> String {
        self.genesis.map(|g| hex(&g)).unwrap_or_default()
    }
}

/// For tests and the sample check: records of a whole journal set framed as a log.
pub fn journal_kind_name(k: u32) -> &'static str {
    kind::name(k)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::auth::{request, trade_body, GRANT, TRADE};
    use crate::framing::frame_group;
    use crate::journal::{decision_payload, make_record, node_payload};
    use crate::market::{ASK, BID, OP_LIMIT};

    pub const G: Id = [7; 32];

    pub fn demo_events(round: u64) -> Vec<Vec<u8>> {
        demo_events_for(&G, round)
    }

    pub fn demo_events_for(g: &Id, round: u64) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        if round == 0 {
            out.push(request(g, GRANT, 1, 0, 0, 0, &[1; 32], 700));
            out.push(request(g, GRANT, 1, 1, 0, 0, &[2; 32], 700));
        }
        for (account, side) in [(0u32, ASK), (1, BID)] {
            let t = Tx {
                op: OP_LIMIT,
                side,
                market: 1,
                account,
                price: 10,
                qty: 1,
                nonce: round + 1,
                ..Default::default()
            };
            out.push(request(
                g,
                TRADE,
                1,
                account,
                round + 1,
                0,
                &trade_body(&t),
                64,
            ));
        }
        out
    }

    pub fn make_node(parent: &Node, view: u64, count: u64) -> Node {
        make_node_for(&G, parent, view, count)
    }

    pub fn make_node_for(g: &Id, parent: &Node, view: u64, count: u64) -> Node {
        let mut n = Node {
            market: 1,
            view,
            position: parent.position + count,
            parent: parent.id,
            history: [view as u8; 32],
            state: [0; 32],
            id: [0; 32],
            sunset: 0,
        };
        n.id = n.computed_id(g);
        n
    }

    /// Two validators' journals: node k stored by both, decided by validator 0.
    pub fn sample_log(rounds: u64) -> (Vec<u8>, Vec<Node>) {
        sample_log_for(&G, rounds)
    }

    pub fn sample_log_for(g: &Id, rounds: u64) -> (Vec<u8>, Vec<Node>) {
        let genesis_node = Node {
            market: 1,
            view: 0,
            position: 0,
            parent: [0; 32],
            history: [0; 32],
            state: [0; 32],
            id: [0xEE; 32],
            sunset: 0,
        };
        let mut prev = genesis_node;
        let mut nodes = Vec::new();
        let mut log = Vec::new();
        let mut hashes = [[0u8; 32]; 2];
        let mut seqs = [0u64; 2];
        let mut offsets = [0u64; 2];
        let mut group = 0;
        for r in 0..rounds {
            let ev = demo_events_for(g, r);
            let node = make_node_for(g, &prev, r + 1, ev.len() as u64);
            let mut entries: Vec<(u32, u32, u64, Vec<u8>)> = Vec::new();
            for v in 0..2u32 {
                seqs[v as usize] += 1;
                let (rec, h) = make_record(
                    g,
                    v,
                    1,
                    seqs[v as usize],
                    &hashes[v as usize],
                    1,
                    &node_payload(1, &node, &ev),
                );
                hashes[v as usize] = h;
                entries.push((1, v, offsets[v as usize], rec.clone()));
                offsets[v as usize] += rec.len() as u64;
            }
            seqs[0] += 1;
            let (rec, h) = make_record(
                g,
                0,
                1,
                seqs[0],
                &hashes[0],
                5,
                &decision_payload(1, r + 1, &node.id),
            );
            hashes[0] = h;
            entries.push((1, 0, offsets[0], rec.clone()));
            offsets[0] += rec.len() as u64;
            group += 1;
            let borrowed: Vec<(u32, u32, u64, &[u8])> = entries
                .iter()
                .map(|(a, b, c, d)| (*a, *b, *c, d.as_slice()))
                .collect();
            log.extend(frame_group(group, &borrowed));
            nodes.push(node.clone());
            prev = node;
        }
        (log, nodes)
    }

    #[test]
    fn demo_rounds_replay_to_the_expected_balances() {
        let (log, nodes) = sample_log(5);
        let mut g = GenesisChain::new(None, vec![]);
        g.push(&log, 1000);
        g.refresh();
        let m = &g.markets[&1];
        assert!(m.replay_error.is_none(), "{:?}", m.replay_error);
        assert_eq!(m.issues, Vec::<String>::new());
        assert_eq!(m.chain.len(), 5);
        // 2 grants + 2 trades a round: 12 positions
        assert_eq!(m.head_position(), 12);
        assert_eq!(m.fills.len(), 5);
        assert!(m.fills.iter().all(|f| f.price == 10
            && f.qty == 1
            && f.maker_account == 0
            && f.taker_account == 1
            && f.taker_side == BID));
        let s = &m.snapshots[&12];
        assert_eq!(s.accounts, [(-5, 50), (5, -50)]);
        assert_eq!(s.live, 0);
        assert_eq!(s.node, nodes[4].id);
        // the first round: grants at 1, 2; the ask rests at 3, the bid fills it at 4
        assert_eq!(m.fills[0].maker_position, 3);
        assert_eq!(m.fills[0].taker_position, 4);
        assert_eq!(m.snapshots[&4].accounts, [(-1, 10), (1, -10)]);
    }

    #[test]
    fn undecided_nodes_are_tentative() {
        // Decide only up to round 3 by cutting the last decision out: build 4
        // rounds, then feed a 5th node with no decision.
        let (log, nodes) = sample_log(4);
        let mut g = GenesisChain::new(None, vec![]);
        g.push(&log, 1000);
        g.refresh();
        let last = nodes.last().unwrap();
        let ev = demo_events(4);
        let extra = make_node(last, 9, ev.len() as u64);
        let m = g.markets.get_mut(&1).unwrap();
        let rec = NodeRec {
            node: extra.clone(),
            events: ev,
            ms: 2000,
        };
        m.children.entry(extra.parent).or_default().push(extra.id);
        m.nodes.insert(extra.id, rec);
        m.refresh();
        assert_eq!(m.head_position(), 10);
        assert_eq!(m.tentative_nodes, 1);
        assert_eq!(m.tentative_fills.len(), 1);
        assert!(!m.tentative_fills[0].final_);
        assert_eq!(m.tentative_state.as_ref().unwrap().market.executed, 12);
    }
}
