"""Directed scenarios: each builds a schedule by rule (fair delivery plus named
faults), records it as a replayable trace, and states what must be observed.
They are the executable form of the report's scenario list."""
from .checker import Violation
from .explore import GST, build, finish, replay
from .model import Config


class Driver:
    """Fair delivery with hooks. Every action taken is recorded, so the
    resulting trace replays through explore.replay."""

    def __init__(self, cfg, disabled=()):
        self.cfg = cfg
        self.w, self.chk = build(cfg, disabled)
        self.trace = []
        self.drop = lambda msg: False
        self.down = set()

    def act(self, a):
        self.trace.append(a)
        return self.w.step(a)

    def request(self, rid, m=0, dsts=None):
        if dsts is None:
            self.act(("q", rid, m))
        else:
            self.act(("q", rid, m, list(dsts)))

    def crash(self, vid):
        self.act(("c", vid, 0))
        self.down.add(vid)

    def run(self, until=lambda w: False, budget=3000, timers=True):
        w = self.w
        for _ in range(budget):
            if until(w):
                return True
            moved = False
            for v in w.vals:
                if v.crashed:
                    continue
                if any(r.staged for r in v.reps if r.m not in v.withheld):
                    if self.act(("f", v.vid)):
                        moved = True
                    else:
                        self.trace.pop()
                for r in v.reps:
                    if w.can_execute(r):
                        self.act(("e", v.vid, r.m))
                        moved = True
            if moved:
                continue
            if w.net:
                msg = w.net[0]
                if msg[3] != "DEC":
                    self.retx = 0
                if self.drop(msg):
                    self.act(("x", msg[0]))
                else:
                    self.act(("d", msg[0]))
                continue
            if not timers:
                return until(w)
            fired = False
            for v in w.vals:
                if v.crashed:
                    continue
                for r in v.reps:
                    if r.m not in v.withheld and w.work_pending(r):
                        self.act(("t", v.vid, r.m))
                        fired = True
            self.retx = getattr(self, "retx", 0) + 1
            if self.retx > 3 and not fired:
                return until(w)
            if fired and self.retx % 2:
                continue
            for v in w.vals:
                if not v.crashed:
                    for r in v.reps:
                        if r.m not in v.withheld and not w.work_pending(r):
                            self.act(("p", v.vid, r.m))
            if not w.net:
                return until(w)
        return until(w)


def committed(w, vid, m=0):
    return w.vals[vid].reps[m].d["committed"]


def all_committed(w, rids, m=0, who=None):
    for v in w.vals:
        if v.crashed or (who is not None and v.vid not in who) or w.cfg.byz.get(v.vid):
            continue
        if not set(rids) <= w.chain_events(v.reps[m].d["committed"]):
            return False
    return True


# ---------------------------------------------------------------------------
# Each scenario returns dict(name, trace, cfg, outcome, expect, ok)

def sc_crash_mid_broadcast(pacemaker="literal"):
    """The stable leader v0 sends its proposal to one validator only and
    crashes. The three survivors hold different highest QCs."""
    cfg = Config(pacemaker=pacemaker, pm_clamp=True)
    d = Driver(cfg)
    for i in range(4):
        d.request("r%d" % i)
    d.run(lambda w: all_committed(w, ["r0", "r1"]), timers=False)
    d.request("r4")
    d.request("r5")
    w = d.w
    # let v0 propose the next node, then deliver it to v3 only
    state = {}

    def drop(msg):
        key, src, dst, kind, m, payload = msg
        if kind == "PROP" and src == 0 and dst in (1, 2) and "r5" in w.nodes[payload[0]].events:
            state["cut"] = True
            return True
        return False
    d.drop = drop
    d.run(lambda w: state.get("cut") and not any(
        m[3] == "PROP" and m[1] == 0 for m in w.net), timers=False, budget=400)
    d.crash(0)
    d.drop = lambda msg: msg[2] == 0 or msg[1] == 0
    try:
        d.run(lambda w: all_committed(w, ["r4", "r5"], who={1, 2, 3}), budget=1500)
        ok = all_committed(d.w, ["r4", "r5"], who={1, 2, 3})
        why = "" if ok else "stalled: requests r4, r5 never commit at v1..v3"
    except Violation as e:
        ok, why = False, str(e)
    highs = {v.vid: v.reps[0].high.view for v in d.w.vals if not v.crashed}
    views = {v.vid: v.reps[0].view for v in d.w.vals if not v.crashed}
    return dict(name="crash-mid-broadcast", cfg=cfg, trace=d.trace, ok=ok,
                outcome=f"{why}; highest QC views {highs}; current views {views}",
                expect="the three survivors (3 of 4 weight) commit r4 and r5")


def sc_hijack(pacemaker="literal"):
    """v1 is Byzantine. When it accepts v0's node in view v, it proposes in
    view v+1 on the certificate of view v-1: the term formula names it the
    leader for that parent, and no timeout certificate is needed."""
    cfg = Config(pacemaker=pacemaker, pm_clamp=True, byz={1: {"stale"}})
    d = Driver(cfg)
    for i in range(6):
        d.request("r%d" % i)
    try:
        d.run(lambda w: all_committed(w, ["r%d" % i for i in range(6)]), budget=2000)
        ok, why = True, ""
    except Violation as e:
        ok, why = False, str(e)
    terms = sorted({(n.view, n.term, n.proposer) for n in d.w.nodes.values() if n.view and n.id in d.chk.certified})
    return dict(name="stale-certificate-hijack", cfg=cfg, trace=d.trace, ok=ok,
                outcome=why or f"certified (view, term, proposer): {terms}",
                expect="v0 stays leader: no node by v1 is certified without a timeout certificate (P8)")


def sc_spinning_leader(pacemaker="literal"):
    """v0 is a Byzantine stable leader that proposes only empty nodes."""
    cfg = Config(pacemaker=pacemaker, pm_clamp=True, byz={0: {"stall"}})
    d = Driver(cfg)
    for i in range(3):
        d.request("r%d" % i)
    ok = d.run(lambda w: all_committed(w, ["r0", "r1", "r2"]), budget=3000)
    n_empty = sum(1 for n in d.w.nodes.values() if n.view and not n.events)
    return dict(name="spinning-leader", cfg=cfg, trace=d.trace, ok=ok,
                outcome=("requests committed" if ok else "requests never commit") + f"; {n_empty} empty nodes made",
                expect="the honest validators replace v0 and commit r0..r2")


def sc_quiet(readings, variant=None):
    cfg = Config(pm_clamp=True, readings=readings, variants={variant} if variant else set())
    d = Driver(cfg)
    for i in range(3):
        d.request("r%d" % i)
    d.run(lambda w: False, budget=3000)
    ok = all_committed(d.w, ["r0", "r1", "r2"])
    last = max((n for n in d.w.nodes.values() if n.events), key=lambda n: n.view)
    empties = sorted(n.view for n in d.w.nodes.values() if n.view > last.view and not n.events)
    timeouts = sum(1 for s in d.chk.sends if s[2] == "TIMEOUT")
    return dict(name="quiet-market" + (f"-{variant}" if variant else ""), cfg=cfg, trace=d.trace,
                ok=ok and len(empties) == 2 and timeouts == 0,
                outcome=f"last event node view {last.view}; empty nodes after it at views {empties}; "
                        f"timeouts sent {timeouts}",
                expect="two empty nodes, a decision broadcast, then nothing")


def sc_lagging_pm(clamp=False):
    """v3 is down while the others commit and checkpoint; it restarts and the
    checkpoints reach it before any proposal or decision does."""
    cfg = Config(pm_clamp=clamp)
    d = Driver(cfg)
    d.crash(3)
    for i in range(3):
        d.request("r%d" % i)
    try:
        d.run(lambda w: all_committed(w, ["r0", "r1", "r2"], who={0, 1, 2}), budget=2000, timers=False)
        d.run(lambda w: False, budget=100, timers=False)
        d.act(("r", 3))
        for v in (0, 1, 2):
            d.act(("k", v, 0))
        d.run(lambda w: False, budget=60, timers=False)
        ok, why = True, "no violation"
    except Violation as e:
        ok, why = False, str(e)
    return dict(name="pm-ahead-of-cm" + ("-clamped" if clamp else ""), cfg=cfg, trace=d.trace, ok=ok, outcome=why,
                expect="Pm <= Cm <= Em at every validator (section 2.7, 4.4)")


def sc_sunset_failed_view(rule):
    """The sunset is ordered at node b_s; view s+2 fails (its proposal is lost
    and its timeout certified), so b_s commits only later than s+3."""
    cfg = Config(pm_clamp=True, sunset_rid="SUNSET", sunset_rule=rule, pacemaker="fixed")
    d = Driver(cfg)
    d.request("r0")
    d.run(lambda w: all_committed(w, ["r0"]), timers=False)
    d.request("SUNSET")
    w = d.w
    st = {}

    def find_s():
        for n in w.nodes.values():
            if "SUNSET" in n.events:
                return n
    def drop(msg):
        s = find_s()
        if s is None:
            return False
        if msg[3] == "PROP" and w.nodes[msg[5][0]].view == s.view + 2 and not st.get("done"):
            st["dropped"] = st.get("dropped", 0) + 1
            if st["dropped"] >= 3:
                st["done"] = True
            return msg[2] != msg[1]
        return False
    d.drop = drop
    d.request("r1")
    d.request("r2")
    try:
        d.run(lambda w: all_committed(w, ["SUNSET", "r1", "r2"]) and not w.net, budget=3000)
        ok, why = True, ""
    except Violation as e:
        ok, why = False, str(e)
    s = find_s()
    fast_after = sorted({(vid, view) for vid, m, view in d.chk.fast_votes if s and view >= s.view + 3})
    sw = {v.vid: v.reps[0].switch for v in w.vals}
    return dict(name=f"sunset-failed-view-{rule}", cfg=cfg, trace=d.trace, ok=ok and (rule != "literal" or not fast_after),
                outcome=(why + "; " if why else "") + f"b_s view {s.view if s else None}; switch views {sw}; "
                        f"honest fast votes at views >= s+3: {fast_after[:8]}",
                expect="votes from view s+3 on are Falcon (4.6); no fast QC at or after the switch (S2)")


def sc_isolation(variant=None):
    """Two markets; validator v0's acknowledgements for market 1 are withheld."""
    cfg = Config(pm_clamp=True, markets=2, variants={variant} if variant else set(), pacemaker="fixed")
    d = Driver(cfg)
    d.act(("w", 0, 1, 1))
    for i in range(3):
        d.request("a%d" % i, 0)
        d.request("b%d" % i, 1)
    d.run(lambda w: False, budget=3000)
    ok0 = all_committed(d.w, ["a0", "a1", "a2"], m=0)
    ok1 = all_committed(d.w, ["b0", "b1", "b2"], m=1, who={1, 2, 3})
    return dict(name="market-isolation" + (f"-{variant}" if variant else ""), cfg=cfg, trace=d.trace,
                ok=ok0 and ok1, outcome=f"market 0 committed everywhere: {ok0}; market 1 at v1..v3: {ok1}",
                expect="market 0 finalizes at v0 although v0's market-1 acknowledgements are withheld")


def sc_halt_withheld(rule):
    """An adversary that forges Ed25519 shows two branches; honest checkpoints
    diverge; validator v0 sees the evidence in market 1, whose acknowledgements
    are withheld at v0. Does v0 stop fast-key signing in market 0?"""
    cfg = Config(pm_clamp=True, markets=2, halt_rule=rule, pacemaker="fixed")
    cfg.injected = True          # forged messages are injected: reproduce with --scenario
    d = Driver(cfg)
    w = d.w
    for i in range(2):
        d.request("a%d" % i, 0)
        d.request("b%d" % i, 1)
    d.run(lambda w: all_committed(w, ["a0", "a1"], 0) and all_committed(w, ["b0", "b1"], 1), timers=False)
    # forged divergent commits in market 1: v0, v1 see branch A, v2, v3 branch B
    r = w.vals[0].reps[1]
    base = r.committed
    bq = r.qcs.get(base) or r.high
    top = max(v.reps[1].view for v in w.vals) + 1
    for tag, group in (("A", (0, 1)), ("B", (2, 3))):
        parent, pq = r.high.node, r.high
        for k in range(4):
            view = top + k
            lead = w.leader_of_child(parent, view, 0)
            x = w._mk(1, 0, view, parent, (f"{tag}{k}",), lead, False)
            w.justify_of[x] = pq
            for g in group:
                w.net.append((f"PROP:{lead}>{g}:m1:{view}:{x}:forged", lead, g, "PROP", 1, (x, pq, None, lead)))
            pq = w.forge(1, x, view)
            parent = x
    d.drop = lambda msg: msg[3] == "VOTE" and msg[4] == 1
    d.run(lambda w: False, budget=400, timers=False)
    d.drop = lambda msg: False
    d.act(("w", 0, 1, 1))                     # v0's market-1 acknowledgements withheld from now on
    for v in range(4):
        d.act(("k", v, 1))
    d.run(lambda w: False, budget=400, timers=False)
    mark = len(d.chk.fast_votes)
    d.request("a9", 0)
    d.run(lambda w: False, budget=1500)
    after = [fv for fv in d.chk.fast_votes[mark:] if fv[0] == 0 and fv[1] == 0]
    ev = w.vals[0].reps[1].halt_evidence
    halted0 = w.vals[0].reps[0].halted
    ok = not (ev and after)
    return dict(name=f"halt-with-withheld-market-{rule}", cfg=cfg, trace=d.trace, ok=ok,
                outcome=f"v0 holds halt evidence: {ev}; v0 market 0 halted: {halted0}; "
                        f"v0 fast votes in market 0 after the evidence: {len(after)}",
                expect="on halt evidence a validator stops fast-key signing in every market (2.11 step 1)")


def sc_fallback():
    """Forged branches, diverging checkpoints, halt, fallback to F, the Falcon
    regime commits new requests."""
    cfg = Config(pm_clamp=True, pacemaker="fixed", halt_rule="fixed")
    cfg.injected = True
    d = Driver(cfg)
    w = d.w
    for i in range(2):
        d.request("a%d" % i)
    d.run(lambda w: all_committed(w, ["a0", "a1"]), timers=False)
    for v in range(4):
        d.act(("k", v, 0))
    d.run(lambda w: False, budget=200, timers=False)
    r = w.vals[0].reps[0]
    top = max(v.reps[0].view for v in w.vals) + 1
    for tag, group in (("A", (0, 1)), ("B", (2, 3))):
        parent, pq = r.high.node, r.high
        for k in range(4):
            view = top + k
            lead = w.leader_of_child(parent, view, 0)
            x = w._mk(0, 0, view, parent, (f"{tag}{k}",), lead, False)
            w.justify_of[x] = pq
            for g in group:
                w.net.append((f"PROP:{lead}>{g}:m0:{view}:{x}:forged", lead, g, "PROP", 0, (x, pq, None, lead)))
            pq = w.forge(0, x, view)
            parent = x
    d.drop = lambda msg: msg[3] == "VOTE"
    d.run(lambda w: False, budget=400, timers=False)
    d.drop = lambda msg: False
    for v in range(4):
        d.act(("k", v, 0))
    try:
        d.run(lambda w: False, budget=400, timers=False)
        d.request("c0")
        d.request("c1")
        d.run(lambda w: all_committed(w, ["c0", "c1"]), budget=3000)
        ok = all_committed(w, ["c0", "c1"])
        why = "" if ok else "the Falcon-only regime did not commit c0, c1"
    except Violation as e:
        ok, why = False, str(e)
    regimes = {v.vid: (v.reps[0].regime, v.reps[0].fallbacks, v.reps[0].cm()) for v in w.vals}
    return dict(name="halt-fallback-falcon-regime", cfg=cfg, trace=d.trace, ok=ok,
                outcome=(why + "; " if why else "") + f"(regime, fallbacks, Cm) per validator {regimes}",
                expect="every validator falls back to F once (journaled), Cm moves back only then, the regime commits c0, c1")


def sc_tenure(variant=None, tenure=3):
    cfg = Config(pm_clamp=True, tenure=tenure, variants={variant} if variant else set())
    d = Driver(cfg)
    for i in range(10):
        d.request("r%d" % i)
    try:
        d.run(lambda w: all_committed(w, ["r%d" % i for i in range(10)]), budget=3000)
        ok, why = True, ""
    except Violation as e:
        ok, why = False, str(e)
    chain = []
    n = d.w.nodes[d.w.vals[0].reps[0].d["committed"]]
    while n.parent:
        chain.append((n.view, n.position, n.term, n.proposer))
        n = d.w.nodes[n.parent]
    return dict(name="tenure-handoff" + (f"-{variant}" if variant else ""), cfg=cfg, trace=d.trace, ok=ok,
                outcome=why or f"committed chain (view, position, term, proposer): {list(reversed(chain))}",
                expect=f"each term ends at the first node at or past tenure_start + {tenure}")


def sc_byz_stale_fork(variant=None):
    """v0 is the stable leader and turns Byzantine after three direct rounds
    b1, b2, b3. It shows the proposal of view 4 (justify QC(b3)) to v1 only,
    then proposes on an older certificate in a view whose term formula names
    it leader, and extends that branch with v2 and v3. Under the spec's rules
    v1 has committed b1 and the new branch extends b1. With `two_chain`, v1
    commits b2 and the new branch (from b1) conflicts. With `lock_lower`, the
    new branch starts from genesis, one view below v2's and v3's lock on b1.
    Literal pacemaker: no timeout certificate is needed to skip views."""
    cfg = Config(pm_clamp=True, H=1, variants={variant} if variant else set())
    cfg.injected = True
    d = Driver(cfg, disabled=("P8 replaced",))   # the skip itself is finding F2; here we look past it
    w = d.w
    for i in range(3):
        d.request("r%d" % i)

    def drop(msg):
        key, src, dst, kind, m, payload = msg
        return kind == "PROP" and src == 0 and dst in (2, 3) and w.nodes[payload[0]].view == 4
    d.drop = drop
    d.run(lambda w: any(n.view == 4 for n in w.nodes.values()), timers=False, budget=500)
    cfg.byz[0] = {"mute", "withhold"}
    d.drop = lambda msg: msg[1] == 0 and msg[3] == "PROP" and msg[2] in (2, 3) and w.nodes[msg[5][0]].view == 4
    d.run(lambda w: False, timers=False, budget=300)
    v0 = w.vals[0].reps[0]
    chain = {}
    for n in w.nodes.values():
        if n.view in (1, 2, 3) and n.id in v0.qcs:
            chain[n.view] = n.id
    if variant == "lock_lower":
        parent_qc, first = w.genesis_qc[0], 5        # term 0 + (5-0-1) = 4 -> v0
    else:
        parent_qc, first = v0.qcs[chain[1]], 6       # term 0 + (6-1-1) = 4 -> v0
    out = {}
    try:
        for k in range(4):
            view = first + k
            x = w._mk(0, 0, view, parent_qc.node, ("byz%d" % k,), 0, False)
            w.justify_of[x] = parent_qc
            w.signed.add((0, 0, view, x, 0, "fast"))
            for dst in (2, 3):
                d.act(("q", "_", 0, [])) if False else None
                w.net.append((f"PROP:0>{dst}:m0:{view}:{x}:byz", 0, dst, "PROP", 0, (x, parent_qc, None, 0)))
            w.net.append((f"VOTE:0>0:m0:{view}:{x}:byz", 0, 0, "VOTE", 0, (0, 0, view, x, 0, "fast")))
            d.run(lambda w: False, timers=False, budget=200)
            if x not in v0.qcs:
                out["stopped"] = f"no certificate for the Byzantine node of view {view}"
                break
            parent_qc = v0.qcs[x]
        ok, why = True, out.get("stopped", "the Byzantine branch was certified and extended; no conflict")
    except Violation as e:
        ok, why = False, str(e)
    cms = {v.vid: v.reps[0].d["committed"] for v in w.vals}
    return dict(name="byz-stale-fork" + (f"-{variant}" if variant else ""), cfg=cfg, trace=None, ok=ok,
                outcome=f"{why}; durable committed {cms}",
                expect="no two conflicting commits (P1)")


def sc_quiet_after_gap():
    """As the quiet market, but the first empty node's proposal is lost and
    its view times out."""
    cfg = Config(pm_clamp=True, pacemaker="fixed")
    d = Driver(cfg)
    w = d.w
    for i in range(3):
        d.request("r%d" % i)
    st = {}

    def drop(msg):
        if msg[3] != "PROP":
            return False
        n = w.nodes[msg[5][0]]
        if not n.events and not st.get("first"):
            st["first"] = n.view
        return st.get("first") == n.view and msg[2] != msg[1]
    d.drop = drop
    d.run(lambda w: False, budget=3000)
    ok = all_committed(w, ["r0", "r1", "r2"])
    last = max((n for n in w.nodes.values() if n.events and n.id in d.chk.certified), key=lambda n: n.view)
    cert = sorted(n.view for n in w.nodes.values() if n.view > last.view and not n.events and n.id in d.chk.certified)
    lost = st.get("first")
    after = [v for v in cert if v > lost]
    return dict(name="quiet-market-after-gap", cfg=cfg, trace=d.trace, ok=ok and len(after) == 2,
                outcome=f"last event node view {last.view}; lost empty node view {lost}; "
                        f"certified empty nodes after the gap at views {after}",
                expect="4.5: 'each failed view restarts the count of two direct empty rounds after the gap'")


ALL = [
    ("crash-mid-broadcast literal", lambda: sc_crash_mid_broadcast("literal")),
    ("crash-mid-broadcast fixed", lambda: sc_crash_mid_broadcast("fixed")),
    ("hijack literal", lambda: sc_hijack("literal")),
    ("hijack fixed", lambda: sc_hijack("fixed")),
    ("spinning literal", lambda: sc_spinning_leader("literal")),
    ("spinning fixed", lambda: sc_spinning_leader("fixed")),
    ("quiet, commit only on a proposal", lambda: sc_quiet(set())),
    ("quiet, leader applies its QC", lambda: sc_quiet({"qc_commit"})),
    ("quiet after a failed view", sc_quiet_after_gap),
    ("quiet, no decision broadcast", lambda: sc_quiet({"qc_commit"}, "no_decision")),
    ("Pm ahead of Cm", sc_lagging_pm),
    ("Pm clamped to Cm", lambda: sc_lagging_pm(True)),
    ("sunset literal s+3", lambda: sc_sunset_failed_view("literal")),
    ("sunset fixed", lambda: sc_sunset_failed_view("fixed")),
    ("isolation", lambda: sc_isolation()),
    ("isolation shared_ack", lambda: sc_isolation("shared_ack")),
    ("halt withheld literal", lambda: sc_halt_withheld("literal")),
    ("halt withheld fixed", lambda: sc_halt_withheld("fixed")),
    ("fallback", sc_fallback),
    ("byz stale fork", lambda: sc_byz_stale_fork()),
    ("byz stale fork two_chain", lambda: sc_byz_stale_fork("two_chain")),
    ("byz stale fork lock_lower", lambda: sc_byz_stale_fork("lock_lower")),
    ("tenure", lambda: sc_tenure()),
    ("tenure delay_handoff", lambda: sc_tenure("delay_handoff")),
]

# Scenarios that demonstrate a fault of the specification as written (or a
# broken variant): they are expected to fail. Everything else must pass.
EXPECTED_FAIL = {
    "crash-mid-broadcast literal",
    "hijack literal",
    "spinning literal",
    "quiet, commit only on a proposal",
    "Pm ahead of Cm",
    "quiet, no decision broadcast",
    "quiet after a failed view",
    "sunset literal s+3",
    "isolation shared_ack",
    "halt withheld literal",
    "tenure delay_handoff",
    "byz stale fork two_chain",
    "byz stale fork lock_lower",
}
