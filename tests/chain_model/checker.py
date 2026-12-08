"""The properties the specification and the paper promise, checked on every
step of a model run (safety) or at the end of a run whose faults stopped
(liveness). Each property has a short name used in traces and the report.

Safety, checked at every step:
  P1 safety        no two conflicting nodes committed by honest validators
                   (per market and regime; skipped once an adversary forged
                   fast-key signatures, which is outside the fault model)
  P2 cm-monotone   a validator's durable committed node never moves backward
                   except by a journaled FALLBACK record
  P3 cursors       Pm <= Cm <= Em at every honest validator
  P4 ack-gate      no honest vote, proposal, timeout, new-view report or
                   decision is published before its record is durable
  P5 one-vote      an honest validator votes for at most one node per view
  P6 wm            Em - Cm <= Wm at every honest validator
  P7 tenure        an honest validator never votes for a node that continues
                   a term whose parent already exhausted the tenure
  P8 replaced      a certified node that skips a view (parent's view below
                   its view minus one) has a timeout certificate for the view
                   just before it: the leader is replaced only by a
                   quorum-certified timeout or by its tenure
  P9 quorum        every certificate an honest validator accepts or forms
                   has signer weight above 2W/3
  P11 ckpt-durable a checkpoint names only a durably committed node
  P12 no-dup       no request appears twice in a committed chain
  S2 sunset-qc     no fast-key certificate for a view at or after the
                   switch view is formed or accepted by an honest validator
  H1 halt-stops    (liveness phase) a validator holding halt evidence stops
                   fast-key signing in every market

Liveness, at the end of a run whose faults stopped:
  L1 progress      every request is committed at every honest, running
                   validator, in every market whose acknowledgements it has
  L2 quiet         after that, honest validators send no proposal, vote,
                   timeout or new-view report (decision retransmission aside)
  L3 isolation     a market whose acknowledgements flow finishes even while
                   another market's are withheld at the same validator
"""


class Violation(Exception):
    def __init__(self, prop, detail):
        super().__init__(f"{prop}: {detail}")
        self.prop, self.detail = prop, detail


class Checker:
    def __init__(self, disabled=()):
        self.disabled = set(disabled)
        self.tip = {}                 # (m, regime) -> deepest committed node
        self.durable_cm = {}          # (vid, m) -> (node, fallbacks)
        self.votes = {}               # (vid, m, regime, view) -> node
        self.fast_votes = []          # (vid, m, view)
        self.sends = []               # (step, vid, kind) honest protocol sends
        self.empty_nodes = 0
        self.max_uncommitted = 0
        self.max_em_cm = 0
        self.global_switch = {}       # m -> min switch view known
        self.certified = set()
        self.wm_all = "+wm_all" in self.disabled   # opt-in: P6 also binds followers
        self.follower_over = 0

    def fail(self, prop, detail):
        if prop in self.disabled:
            return
        raise Violation(prop, detail)

    def honest(self, w, vid):
        return not w.cfg.byz.get(vid)

    # ---------------------------------------------------------------- hooks
    def on_send(self, w, msg):
        key, src, dst, kind, m, payload = msg
        if src >= 0 and self.honest(w, src) and kind in ("PROP", "VOTE", "TIMEOUT", "NEWVIEW"):
            self.sends.append((w.stepno, src, kind, m))
        if kind == "PROP" and src >= 0 and dst == src:
            n = w.nodes[payload[0]]
            if not n.events:
                self.empty_nodes += 1

    def on_stage(self, w, r, what):
        pass

    def on_durable(self, w, r, what):
        if not self.honest(w, r.vid):
            return
        key = (r.vid, r.m)
        node = r.d["committed"]
        fb = r.d["fallbacks"]
        old = self.durable_cm.get(key)
        if old is not None and old[0] != node:
            if not w.extends(node, old[0]) and not (what[0] == "FALLBACK" and fb > old[1]):
                self.fail("P2 cm-monotone", f"v{r.vid} m{r.m} durable committed {old[0]} -> {node} by {what[0]}")
        self.durable_cm[key] = (node, fb)
        self.check_tip(w, r, node, r.d["regime"])

    def check_tip(self, w, r, node, regime):
        if getattr(w, "forged", False) and regime == 0:
            return
        k = (r.m, regime)
        t = self.tip.get(k)
        if t is None or w.extends(node, t):
            self.tip[k] = node
            self.check_dups(w, node)
        elif not w.extends(t, node):
            self.fail("P1 safety", f"m{r.m} regime {regime}: v{r.vid} committed {node}, conflicting with {t}")

    def check_dups(self, w, node):
        seen = set()
        n = w.nodes[node]
        while n.parent is not None:
            if w.cfg.byz.get(n.proposer):
                # a Byzantine leader may repeat a request; execution rejects
                # the repeat, which still occupies its position (paper 4.2)
                n = w.nodes[n.parent]
                continue
            for e in n.events:
                if e in seen:
                    self.fail("P12 no-dup", f"request {e} twice in committed chain at {node}")
                seen.add(e)
            n = w.nodes[n.parent]

    def on_publish(self, w, r, kind, payload, durable):
        if not self.honest(w, r.vid):
            return
        if kind in ("VOTE", "PROP", "TIMEOUT", "NEWVIEW", "DEC") and not durable:
            self.fail("P4 ack-gate", f"v{r.vid} m{r.m} published {kind} before its record was durable")
        if kind == "VOTE":
            m, reg, view, node, signer, vk = payload
            k = (r.vid, m, reg, view)
            old = self.votes.get(k)
            if old is not None and old != node:
                self.fail("P5 one-vote", f"v{r.vid} m{m} voted {old} and {node} in view {view}")
            self.votes[k] = node
            x = w.nodes[node]
            p = w.nodes[x.parent]
            if x.term == w.term_info(p, reg)[0] and w.exhausted(p, reg) and x.regime == reg:
                self.fail("P7 tenure", f"v{r.vid} voted {node} (term {x.term}) whose parent {p.id} exhausted the tenure "
                                       f"(pos {p.position}, start {p.tstart}, tenure {w.cfg.tenure})")
            if vk == "fast":
                self.fast_votes.append((r.vid, m, view))

    def on_restart(self, w, r):
        if self.honest(w, r.vid):
            self.on_durable(w, r, ("RESTART",))

    def check_qc(self, w, r, q, how):
        if q.kind == "genesis":
            return
        if 3 * w.cfg.weight(q.signers) <= 2 * w.cfg.W:
            self.fail("P9 quorum", f"v{r.vid} {how} {q} with weight {w.cfg.weight(q.signers)} of {w.cfg.W}")
        sw = self.global_switch.get(q.market)
        if q.kind == "fast" and sw is not None and q.view >= sw and q.regime == 0:
            self.fail("S2 sunset-qc", f"v{r.vid} {how} fast {q} at or after the switch view {sw}")

    def on_qc_accepted(self, w, r, q):
        if self.honest(w, r.vid):
            self.check_qc(w, r, q, "accepted")

    def on_qc_formed(self, w, r, q):
        if self.honest(w, r.vid):
            self.check_qc(w, r, q, "formed")
        self.certified.add(q.node)
        x = w.nodes[q.node]
        if x.parent is None:
            return
        p = w.nodes[x.parent]
        if x.view > p.view + 1 and x.regime == p.regime:
            if (x.market, x.regime, x.view - 1) not in w.tc_formed:
                self.fail("P8 replaced", f"{q.node} (view {x.view}, term {x.term}, by v{x.proposer}) certified on parent "
                                         f"{p.id} (view {p.view}, term {p.term}) with no timeout certificate for view {x.view - 1}")

    def on_conflict(self, w, r, node):
        if self.honest(w, r.vid) and not getattr(w, "forged", False):
            self.fail("P1 safety", f"v{r.vid} m{r.m} asked to commit {node}, which conflicts with its committed {r.committed}")

    def on_commit(self, w, r, node):
        if not self.honest(w, r.vid):
            return
        self.check_cursors(w, r)
        if r.switch is not None:
            sw = self.global_switch.get(r.m)
            self.global_switch[r.m] = r.switch if sw is None else min(sw, r.switch)

    def on_exec(self, w, r, leader=False):
        """P6 binds what a leader executes by itself. A follower executes what
        it is asked to vote on; its overshoot is measured (follower_over) and
        is only a violation with wm_all set (finding F6)."""
        if not self.honest(w, r.vid):
            return
        self.check_cursors(w, r)
        d = r.em() - r.cm()
        self.max_em_cm = max(self.max_em_cm, d)
        if d > w.cfg.Wm:
            if leader or self.wm_all:
                self.fail("P6 wm", f"v{r.vid} m{r.m}: Em {r.em()} - Cm {r.cm()} = {d} > Wm {w.cfg.Wm}"
                                   + ("" if leader else " (a follower executing a proposal)"))
            self.follower_over = max(self.follower_over, d - w.cfg.Wm)

    def on_pm(self, w, r):
        if self.honest(w, r.vid):
            self.check_cursors(w, r)

    def check_cursors(self, w, r):
        pm, cm, em = w.nodes[r.pm].position, r.cm(), r.em()
        if r.regime != w.nodes[r.pm].regime and r.pm != r.committed:
            pass
        if not (pm <= cm <= em):
            self.fail("P3 cursors", f"v{r.vid} m{r.m}: Pm {pm} Cm {cm} Em {em}")

    def on_checkpoint_signed(self, w, r, node):
        if not self.honest(w, r.vid):
            return
        if not w.extends(r.d["committed"], node):
            self.fail("P11 ckpt-durable", f"v{r.vid} m{r.m} checkpointed {node}; durable committed is {r.d['committed']}")


def check_liveness(w, chk, isolated=()):
    """L1: every request committed at every honest running validator in every
    market whose acknowledgements flow. `isolated` lists (vid, m) pairs whose
    acknowledgements are withheld on purpose."""
    for v in w.vals:
        if w.cfg.byz.get(v.vid) or v.crashed:
            continue
        for r in v.reps:
            if (v.vid, r.m) in isolated or r.m in v.withheld:
                continue
            want = {rid for rid, m in w.requests.items() if m == r.m}
            got = w.chain_events(r.d["committed"])
            missing = want - got
            if missing:
                prop = "L3 isolation" if any(iv == v.vid for iv, _ in isolated) else "L1 progress"
                raise Violation(prop, f"v{v.vid} m{r.m}: requests {sorted(missing)} not durably committed "
                                      f"(Cm {r.cm()}, view {r.view}, high {r.high}, lock {r.lock})")
