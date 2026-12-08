"""Executable model of chained voting (vote-signing draft, section 4).

A MODEL OF THE PROTOCOL'S RULES, RUN ON THE VM. It is not a CPU path of the
chain and never stands in for one: signatures are abstract (who signed what),
execution is a list of request ids, and nothing here is ever fed to or read
from the GPU build.

One `World` holds validators, the network, a node registry and the checker's
observation hooks. `World.step(action)` applies one scheduler action; the
explorer (explore.py) chooses actions, the checker (checker.py) watches.

Reading choices are named in `Config.pacemaker`:
  "literal"  the specification as written (section 4.1, 4.2, 4.4, 4.5): a
             timeout carries only its view; the highest certificate moves only
             when a proposal is accepted; after a timeout certificate each
             validator computes the next leader from its own highest QC and
             sends it a new-view report; the leader proposes on a quorum of
             reports; any proposal whose leader check passes is voted for.
  "fixed"    the wording the report proposes: timeouts carry the signer's
             highest QC and receivers adopt it; a timeout certificate names the
             highest QC among its signers; the leader after a timeout is
             computed from that QC; a proposal whose justify is not from the
             view just before it must carry the timeout certificate of that
             view and justify with the certificate's QC; followers refuse an
             empty node unless its chain holds uncommitted events.
"""
import hashlib

GENESIS_VIEW = 0


def h8(*parts):
    return hashlib.blake2s(repr(parts).encode(), digest_size=4).hexdigest()


class Node:
    __slots__ = ("id", "market", "regime", "view", "parent", "position", "events",
                 "term", "tstart", "proposer", "keep")

    def __repr__(self):
        return f"N({self.id} m{self.market} v{self.view} pos{self.position} t{self.term} ev{len(self.events)})"


class QC:
    """A certificate as a set of signers over (market, regime, view, node, kind)."""
    __slots__ = ("market", "regime", "view", "node", "signers", "kind")

    def __init__(self, market, regime, view, node, signers, kind):
        self.market, self.regime, self.view, self.node = market, regime, view, node
        self.signers, self.kind = frozenset(signers), kind

    def stmt(self):
        return (self.market, self.regime, self.view, self.node, self.kind)

    def key(self):
        return f"{self.view}:{self.node}:{self.kind}:{''.join(str(s) for s in sorted(self.signers))}"

    def __repr__(self):
        return f"QC(v{self.view} {self.node} {self.kind} {sorted(self.signers)})"


class TC:
    __slots__ = ("market", "regime", "view", "signers", "high")

    def __init__(self, market, regime, view, signers, high):
        self.market, self.regime, self.view = market, regime, view
        self.signers, self.high = frozenset(signers), high

    def key(self):
        hk = self.high.key() if self.high else "-"
        return f"T{self.view}:{''.join(str(s) for s in sorted(self.signers))}:{hk}"


class Config:
    def __init__(self, **kw):
        self.weights = [1, 1, 1, 1]
        self.byz = {}                  # validator -> set of strategies
        self.markets = 1
        self.H = 2                     # events per node (prototype 32)
        self.Wm = 8                    # speculative bound (prototype 128 = 4*H)
        self.tenure = 1 << 20          # TENURE_POSITIONS
        self.schedule = None           # list of validators; default range(N)
        self.pacemaker = "literal"
        self.variants = set()
        self.pm_clamp = False          # Pm clamped to Cm (proposed wording)
        self.sunset_rid = None         # request id that orders the sunset
        self.sunset_rule = "literal"   # "literal": switch at s+3; "fixed": completing proposal
        self.halt_rule = "literal"     # "literal": stop after HALT ack; "fixed": stop on evidence
        self.readings = {"qc_commit"}  # see README, "Readings"
        self.request_timer = False     # starvation timer (proposed, fixed mode)
        self.starve_k = 3
        for k, v in kw.items():
            if not hasattr(self, k):
                raise KeyError(k)
            setattr(self, k, v)
        if self.schedule is None:
            self.schedule = list(range(len(self.weights)))
        self.W = sum(self.weights)

    def quorum_ok(self, signers):
        if "heads_quorum" in self.variants:
            return 3 * len(signers) > 2 * len(self.weights)
        return 3 * sum(self.weights[s] for s in signers) > 2 * self.W

    def weight(self, signers):
        return sum(self.weights[s] for s in signers)


class Rep:
    """One validator's replica of one market: volatile state plus journal."""

    def __init__(self, w, vid, m):
        self.w, self.vid, self.m = w, vid, m
        g = w.genesis[m]
        gq = w.genesis_qc[m]
        # durable snapshot
        self.d = dict(view=1, voted={}, high=gq, lock=gq, committed=g, proposed={},
                      timeout_sent=set(), regime=0, halted=False, fallbacks=0,
                      ckpt=g, sunset=None, switch=None, last_dec=None, high_tc=None)
        self.records = 0
        self.staged = []               # list of (snapshot, outbox)
        self.reset_volatile()

    # ------------------------------------------------------------------ state
    def reset_volatile(self):
        d = self.d
        self.view = d["view"]
        self.voted = dict(d["voted"])
        self.high = d["high"]
        self.lock = d["lock"]
        self.committed = d["committed"]
        self.proposed = dict(d["proposed"])
        self.timeout_sent = set(d["timeout_sent"])
        self.regime = d["regime"]
        self.halted = d["halted"]
        self.fallbacks = d["fallbacks"]
        self.ckpt = d["ckpt"]
        self.sunset = d["sunset"]
        self.switch = d["switch"]
        self.last_dec = d["last_dec"]
        self.votes_in = {}
        self.timeouts_in = {}
        self.newviews = {}
        self.tcs = {}
        self.qcs = {}                  # node -> QC known
        self.qc_by_view = {}           # view -> QC (for the sunset rule)
        self.ckpts_in = {}             # signer -> node
        self.pm = self.w.genesis[self.m]
        self.pending = None            # (view, parent_qc, tc) the leader may propose
        self.tail = []
        self.tail_base = None
        self.decision_sent = None
        self.starve = 0
        self.halt_evidence = False
        # executed tip: the newest node voted for or proposed, else committed
        tip = self.committed
        best = -1
        for v, nid in self.voted.items():
            if v > best and self.w.extends(nid, self.committed):
                best, tip = v, nid
        self.exec_tip = tip
        self.qcs[self.high.node] = self.high
        self.qcs[self.lock.node] = self.lock
        if self.w.cfg.pacemaker == "fixed":
            self.view = max(self.view, self.high.view + 1)
            if d["high_tc"] is not None:
                self.tcs[d["high_tc"].view] = d["high_tc"]
                self.view = max(self.view, d["high_tc"].view + 1)

    def snapshot(self):
        return dict(view=self.view, voted=dict(self.voted), high=self.high, lock=self.lock,
                    committed=self.committed, proposed=dict(self.proposed),
                    timeout_sent=set(self.timeout_sent), regime=self.regime,
                    halted=self.halted, fallbacks=self.fallbacks, ckpt=self.ckpt,
                    sunset=self.sunset, switch=self.switch, last_dec=self.last_dec,
                    high_tc=(self.tcs[max(self.tcs)] if self.tcs and self.w.cfg.pacemaker == "fixed" else None))

    @property
    def byz(self):
        return self.w.cfg.byz.get(self.vid, set())

    def em(self):
        return self.w.nodes[self.exec_tip].position + len(self.tail)

    def cm(self):
        return self.w.nodes[self.committed].position

    def vote_kind(self, view):
        if self.regime > 0:
            return "falcon"
        if self.switch is not None and view >= self.switch:
            return "falcon"
        return "fast"


class Validator:
    def __init__(self, w, vid):
        self.vid = vid
        self.crashed = False
        self.reps = [Rep(w, vid, m) for m in range(w.cfg.markets)]
        self.withheld = set()          # markets whose acks are withheld
        self.pool = [set() for _ in range(w.cfg.markets)]


class World:
    def __init__(self, cfg, observer=None):
        self.cfg = cfg
        self.N = len(cfg.weights)
        self.nodes = {}
        self.content = {}
        self.genesis, self.genesis_qc = [], []
        self.signed = set()            # (market, regime, view, node, signer, kind)
        self.tc_formed = set()         # (market, regime, view)
        self.regime_root = {}          # (market, regime) -> node id
        for m in range(cfg.markets):
            g = self._mk(m, 0, GENESIS_VIEW, None, (), None, False, genesis=True)
            self.genesis.append(g)
            self.genesis_qc.append(QC(m, 0, 0, g, (), "genesis"))
            self.regime_root[(m, 0)] = g
        self.net = []                  # in-flight messages
        self.justify_of = {}           # node -> the QC its proposal carried
        self.obs = observer
        self.vals = [Validator(self, i) for i in range(self.N)]
        for m in range(cfg.markets):
            lead = self.leader_of_child(self.genesis[m], 1, 0)
            self.vals[lead].reps[m].pending = (1, self.genesis_qc[m], None)
        self.requests = {}             # rid -> market
        self.stepno = 0
        self.log = None                # list for narration, when replaying

    # ---------------------------------------------------------------- nodes
    def _mk(self, m, regime, view, parent, events, proposer, keep, genesis=False):
        key = (m, regime, view, parent, tuple(events), keep)
        if key in self.content:
            return self.content[key]
        n = Node()
        n.id = "g%d" % m if genesis else h8(key)
        n.market, n.regime, n.view, n.parent, n.events = m, regime, view, parent, tuple(events)
        n.keep, n.proposer = keep, proposer
        if genesis:
            n.position, n.term, n.tstart = 0, 0, 0
        else:
            p = self.nodes[parent]
            n.position = p.position + len(events)
            pterm, ptstart = self.term_info(p, regime)
            t = self.child_term(p, view, regime)
            if keep and self.exhausted(p, regime) and view == p.view + 1:
                t = pterm          # broken variant: the leader keeps its tenure
            n.term = t
            n.tstart = ptstart if t == pterm else p.position
        self.nodes[n.id] = n
        self.content[key] = n.id
        return n.id

    def term_info(self, p, regime):
        if self.regime_root.get((p.market, regime)) == p.id and regime > 0:
            return 0, p.position
        return p.term, p.tstart

    def exhausted(self, p, regime):
        t, ts = self.term_info(p, regime)
        return p.position - ts >= self.cfg.tenure

    def child_term(self, p, view, regime):
        """Section 4.2: term(x) = term(p) + (x.view - p.view - 1) + exhausted(p)."""
        t, _ = self.term_info(p, regime)
        return t + (view - p.view - 1) + (1 if self.exhausted(p, regime) else 0)

    def leader_of_child(self, pid, view, regime):
        p = self.nodes[pid]
        s = self.cfg.schedule
        return s[self.child_term(p, view, regime) % len(s)]

    def leader_of_node(self, nid):
        s = self.cfg.schedule
        return s[self.nodes[nid].term % len(s)]

    def extends(self, a, b):
        """True if node a is b or a descendant of b."""
        nodes = self.nodes
        nb = nodes[b]
        n = nodes[a]
        while n.position >= nb.position and n.view >= nb.view:
            if n.id == b:
                return True
            if n.parent is None:
                return False
            n = nodes[n.parent]
        return False

    def comparable(self, a, b):
        return self.extends(a, b) or self.extends(b, a)

    def chain_events(self, nid, stop=None):
        out = set()
        n = self.nodes[nid]
        while n is not None and n.id != stop:
            out.update(n.events)
            n = self.nodes[n.parent] if n.parent else None
        return out

    # ----------------------------------------------------------- certificates
    def qc_valid(self, q):
        if q.kind == "genesis":
            root = self.regime_root.get((q.market, q.regime))
            return q.node == root and not q.signers
        if not self.cfg.quorum_ok(q.signers):
            return False
        for s in q.signers:
            if (q.market, q.regime, q.view, q.node, s, q.kind) not in self.signed:
                return False
        return q.node in self.nodes

    # --------------------------------------------------------------- network
    def send(self, src, dst, kind, m, payload, key):
        if self.cfg.byz.get(src) and "silent" in self.cfg.byz[src]:
            return
        msg = (f"{kind}:{src}>{dst}:m{m}:{key}", src, dst, kind, m, payload)
        self.net.append(msg)
        if self.obs:
            self.obs.on_send(self, msg)

    def bcast(self, src, kind, m, payload, key, include_self=True):
        for d in range(self.N):
            if d != src or include_self:
                self.send(src, d, kind, m, payload, key)

    def narrate(self, text):
        if self.log is not None:
            self.log.append(f"[{self.stepno}] {text}")

    # ----------------------------------------------------------------- steps
    def enabled(self, faults=True):
        """Actions the random scheduler may take."""
        acts = []
        for msg in self.net:
            acts.append(("d", msg[0]))
            if faults:
                acts.append(("x", msg[0]))
        for v in self.vals:
            if v.crashed:
                acts.append(("r", v.vid))
                continue
            for r in v.reps:
                if r.staged and r.m not in v.withheld:
                    acts.append(("f", v.vid))
                    break
            for r in v.reps:
                if self.work_pending(r):
                    acts.append(("t", v.vid, r.m))
                if r.committed != r.ckpt:
                    acts.append(("k", v.vid, r.m))
                if self.can_execute(r):
                    acts.append(("e", v.vid, r.m))
            if faults:
                acts.append(("c", v.vid, len([1 for r in v.reps for _ in r.staged])))
        return acts

    def step(self, a):
        self.stepno += 1
        k = a[0]
        if k == "d" or k == "x" or k == "u":
            for i, msg in enumerate(self.net):
                if msg[0] == a[1]:
                    if k != "u":
                        del self.net[i]
                    if k != "x":
                        self.deliver(msg)
                    else:
                        self.narrate(f"drop {msg[0]}")
                    return True
            return False
        if k == "q":                       # a client request, sent to all
            _, rid, m = a[:3]
            dsts = a[3] if len(a) > 3 else range(self.N)
            self.requests[rid] = m
            for d in dsts:
                self.net.append((f"REQ:c>{d}:m{m}:{rid}", -1, d, "REQ", m, rid))
            return True
        v = self.vals[a[1]]
        if k == "r":
            if not v.crashed:
                return False
            self.restart(v)
            return True
        if v.crashed:
            return False
        if k == "f":
            return self.flush(v)
        if k == "t":
            return self.timer(v.reps[a[2]])
        if k == "k":
            return self.checkpoint(v.reps[a[2]])
        if k == "e":
            return self.execute(v.reps[a[2]], 1)
        if k == "c":
            self.crash(v, a[2])
            return True
        if k == "w":
            if a[3]:
                v.withheld.add(a[2])
            else:
                v.withheld.discard(a[2])
            return True
        if k == "p":                       # retransmit decision / timeout (GST helper)
            return self.retransmit(v.reps[a[2]])
        if k == "z":                       # a byzantine checkpoint on a node off the chain
            r = v.reps[a[2]]
            fake = self._mk(r.m, 0, 10 ** 6, self.genesis[r.m], ("fake%d" % v.vid,), v.vid, False)
            self.bcast(v.vid, "CKPT", r.m, (v.vid, fake, 0), f"{fake}:{v.vid}")
            return True
        raise ValueError(a)

    # --------------------------------------------------------------- journal
    def stage(self, r, outbox, what):
        """Stage a record; its outbox is published only on the acknowledgement."""
        r.commit_dirty = False
        r.staged.append((r.snapshot(), outbox, what))
        if self.obs:
            self.obs.on_stage(self, r, what)
        if "send_before_ack" in self.cfg.variants or r.byz:
            for o in outbox:
                self.publish(r, o, durable=bool(r.byz))
            r.staged[-1] = (r.staged[-1][0], [], what)
            if r.byz:
                self.ack(r, r.staged.pop())

    def flush(self, v):
        """One physical write; one acknowledgement per market (section 4.4)."""
        did = False
        if "shared_ack" in self.cfg.variants:
            # broken: the write is acknowledged only when every market's part is
            if any(r.staged and r.m in v.withheld for r in v.reps):
                return False
        for r in v.reps:
            if r.m in v.withheld:
                continue
            while r.staged:
                self.ack(r, r.staged.pop(0))
                did = True
        return did

    def ack(self, r, rec):
        snap, outbox, what = rec
        r.d = snap
        r.records += 1
        if self.obs:
            self.obs.on_durable(self, r, what)
        for o in outbox:
            self.publish(r, o, durable=True)
        if what[0] == "HALT":
            self.halt_all(self.vals[r.vid])

    # ------------------------------------------------------ halt and fallback
    def halt_all(self, v):
        """Section 2.11 step 1 (after the HALT acknowledgement) and step 3."""
        for rr in v.reps:
            if rr.regime > 0:
                continue
            rr.halted = True
            self.fallback(rr)

    def fallback(self, r):
        F = r.pm
        reg = r.regime + 1
        self.regime_root.setdefault((r.m, reg), F)
        F = self.regime_root[(r.m, reg)]
        top = max([r.view] + list(r.voted) + list(r.proposed) + list(r.timeout_sent))
        r.regime = reg
        root_qc = QC(r.m, reg, 0, F, (), "genesis")
        r.committed = F
        r.lock = r.high = root_qc
        r.qcs = {F: root_qc}
        r.qc_by_view = {}
        r.fallbacks += 1
        r.view = top + 1
        r.base_view = top
        r.pending = None
        r.votes_in, r.timeouts_in, r.newviews = {}, {}, {}
        self.drop_tail(r)
        r.exec_tip = F
        r.ckpts_in = {}
        r.ckpt = F
        r.decision_sent = None
        self.narrate(f"v{r.vid} m{r.m}: FALLBACK to {F}, regime {reg}, views from {top + 1}")
        self.stage(r, [], ("FALLBACK", F))
        # the first Falcon-only node has F as parent and a view above every
        # view used; the leader for it is computed from F as genesis
        nv = r.view
        self.fallback_views = getattr(self, "fallback_views", {})
        key = (r.m, reg)
        self.fallback_views[key] = max(self.fallback_views.get(key, 0), nv)
        r.pending = None
        self.regime_start(r)

    def regime_start(self, r):
        key = (r.m, r.regime)
        nv = self.fallback_views[key]
        root = self.regime_root[key]
        lead = self.leader_of_child(root, nv, r.regime)
        if lead == r.vid:
            r.pending = (nv, QC(r.m, r.regime, 0, root, (), "genesis"), None)
            self.try_propose(r)

    def forge(self, m, node, view, kind="fast"):
        """An adversary that can forge Ed25519 (section 2.10): signatures of
        every validator on (view, node) under the fast key."""
        self.forged = True
        for s in range(self.N):
            self.signed.add((m, 0, view, node, s, kind))
        return QC(m, 0, view, node, range(self.N), kind)

    def publish(self, r, o, durable):
        kind, dst, payload, key = o
        if self.obs:
            self.obs.on_publish(self, r, kind, payload, durable)
        if kind == "VOTE":
            m, reg, view, node, signer, vk = payload
            self.signed.add((m, reg, view, node, signer, vk))
        if dst is None:
            self.bcast(r.vid, kind, r.m, payload, key)
        else:
            self.send(r.vid, dst, kind, r.m, payload, key)

    def crash(self, v, keep):
        """Crash: volatile state is lost; of the staged, unacknowledged records,
        the first `keep` reached the disk anyway (an adversarial choice)."""
        v.crashed = True
        n = 0
        for r in v.reps:
            for rec in r.staged:
                if n < keep:
                    r.d = rec[0]          # durable, but never acknowledged
                    r.records += 1
                    if self.obs:
                        self.obs.on_durable(self, r, rec[2])
                n += 1
            r.staged = []
        self.narrate(f"crash v{v.vid} keep={keep}")

    def restart(self, v):
        """Replay the journal; resume_output re-sends the journaled votes."""
        v.crashed = False
        for r in v.reps:
            r.reset_volatile()
            if self.obs:
                self.obs.on_restart(self, r)
            # resume_output: re-send the newest journaled vote, byte-identical
            if r.voted and not r.byz:
                view = max(r.voted)
                node = r.voted[view]
                kind = r.vote_kind(view)
                dst = self.vote_target(r, node)
                self.publish(r, ("VOTE", dst, (r.m, r.regime, view, node, r.vid, kind),
                                 f"{view}:{node}:{r.vid}:{kind}"), durable=True)
        self.narrate(f"restart v{v.vid}")

    # ------------------------------------------------------------ delivering
    def deliver(self, msg):
        key, src, dst, kind, m, payload = msg
        v = self.vals[dst]
        if v.crashed:
            return
        r = v.reps[m]
        self.narrate(f"deliver {key}")
        if kind == "REQ":
            v.pool[m].add(payload)
            if r.pending is not None:
                self.try_propose(r)
            return
        if r.halted and kind in ("PROP", "VOTE", "TIMEOUT", "TC", "NEWVIEW", "DEC") and r.regime == 0:
            return
        if kind == "PROP":
            self.on_proposal(r, payload)
        elif kind == "VOTE":
            self.on_vote(r, payload)
        elif kind == "TIMEOUT":
            self.on_timeout(r, payload)
        elif kind == "TC":
            self.on_tc(r, payload)
        elif kind == "NEWVIEW":
            self.on_newview(r, payload)
        elif kind == "DEC":
            self.on_decision(r, payload)
        elif kind == "CKPT":
            self.on_checkpoint(r, payload)
        self.journal_commit(r, ("DECISION", kind))

    # --------------------------------------------------------- proposal path
    def proposal_ok(self, r, x, justify, tc):
        """The safe-node rule of section 4.1 plus the leader check of 4.2."""
        n = self.nodes.get(x)
        if n is None or justify is None or not self.qc_valid(justify):
            return "bad"
        if self.obs:
            self.obs.on_qc_accepted(self, r, justify)
        if n.regime != r.regime or justify.regime != r.regime:
            return "regime"
        if justify.node != n.parent or justify.view >= n.view:
            return "parent"
        lead = self.leader_of_node(x)
        if n.proposer != lead:
            return "leader"
        if not self.sunset_qc_ok(r, justify):
            return "sunset"
        if self.cfg.pacemaker == "fixed":
            if justify.view != n.view - 1:
                if tc is None or tc.view != n.view - 1 or not self.tc_valid(tc):
                    return "no-tc"
                if tc.high is None or tc.high.node != justify.node:
                    return "tc-high"
            if not n.events and not r.byz and not self.chain_has_uncommitted_events(r, n.parent):
                return "spin"
        byzvote = "vote_any" in r.byz
        if not byzvote:
            if n.view in r.voted or n.view <= max(r.voted, default=0):
                return "voted"
            if n.view < r.view:
                return "old-view"
            if not self.extends(x, r.committed):
                return "committed"
            if "lock_lower" in self.cfg.variants:
                ok = self.extends(x, r.lock.node) or justify.view >= r.lock.view - 1
            else:
                ok = self.extends(x, r.lock.node) or justify.view > r.lock.view
            if not ok:
                return "lock"
            if self.cfg.request_timer and r.view in r.timeout_sent and n.view <= max(r.timeout_sent):
                return "timed-out"
        return "ok"

    def chain_has_uncommitted_events(self, r, pid):
        n = self.nodes[pid]
        c = self.nodes[r.committed]
        while n.id != c.id and n.position > c.position:
            if n.events:
                return True
            n = self.nodes[n.parent]
        return False

    def on_proposal(self, r, payload):
        x, justify, tc, proposer = payload
        n = self.nodes[x]
        if n.market != r.m:
            return
        verdict = self.proposal_ok(r, x, justify, tc)
        self.narrate(f"v{r.vid} proposal {x} v{n.view} from v{proposer}: {verdict}")
        if self.cfg.pacemaker == "fixed" and verdict not in ("bad",):
            self.adopt_high(r, justify)
            if tc is not None and self.tc_valid(tc):
                self.note_tc(r, tc)
        if verdict != "ok":
            return
        if "withhold" in r.byz and "vote_any" not in r.byz:
            pass
        # highest certificate, lock, commit (section 4.1)
        self.apply_chain(r, justify, n.view)
        if r.halted and r.regime == 0:
            return
        # execute x (fetching and executing any missing ancestors)
        if self.cfg.request_timer:
            pend = self.pending_requests(r)
            mine = set(n.events)
            if pend and not (pend & mine):
                r.starve += 1
            else:
                r.starve = 0
        self.execute_to(r, x)
        r.view = max(r.view, n.view + (1 if self.cfg.pacemaker == "literal" else 0))
        if "withhold" in r.byz:
            return
        r.voted[n.view] = x
        kind = r.vote_kind(n.view)
        dst = self.vote_target(r, x)
        out = [("VOTE", dst, (r.m, r.regime, n.view, x, r.vid, kind), f"{n.view}:{x}:{r.vid}:{kind}")]
        if "stale" in r.byz:
            self.byz_hijack(r, n)
        self.stage(r, out, ("FOLLOW_PROPOSAL", n.view, x))

    def vote_target(self, r, x):
        n = self.nodes[x]
        if "delay_handoff" in self.cfg.variants:
            return self.cfg.schedule[n.term % len(self.cfg.schedule)]
        return self.leader_of_child(x, n.view + 1, n.regime)

    def apply_chain(self, r, qy, view_of_x):
        """Highest QC, lock and commit rules for justify QC(y)."""
        nodes = self.nodes
        if qy.view > r.high.view:
            r.high = qy
        r.qcs[qy.node] = qy
        r.qc_by_view.setdefault(qy.view, qy)
        y = nodes[qy.node]
        if y.parent is None:
            return
        z = nodes[y.parent]
        if z.id not in r.qcs and y.id in self.justify_of:
            # y's proposal carries QC(z); a follower that missed it fetches it with y
            r.qcs[z.id] = self.justify_of[y.id]
        if y.view == z.view + 1 and z.id in r.qcs:
            qz = r.qcs[z.id]
            if "lock_lower" in self.cfg.variants or qz.view > r.lock.view:
                r.lock = qz
            if z.parent is None:
                return
            w = nodes[z.parent]
            if z.view == w.view + 1 or ("two_chain" in self.cfg.variants):
                target = w.id
                if "two_chain" in self.cfg.variants:
                    target = z.id
                if self.extends(target, r.committed):
                    r.last_dec = (r.qcs.get(w.id), qz, qy)
                self.commit(r, target, completing_view=view_of_x)
        elif "two_chain" in self.cfg.variants and y.view == z.view + 1:
            pass

    def commit(self, r, w, completing_view):
        if self.extends(r.committed, w):
            return
        if not self.extends(w, r.committed):
            if self.obs:
                self.obs.on_conflict(self, r, w)
            return
        old = r.committed
        r.committed = w
        self.execute_to(r, w, keep_tip=True)
        if self.cfg.sunset_rid is not None and r.sunset is None:
            ev = self.chain_events(w, stop=old)
            if self.cfg.sunset_rid in ev:
                s = w
                while self.cfg.sunset_rid not in self.nodes[s].events:
                    s = self.nodes[s].parent
                r.sunset = s
                if self.cfg.sunset_rule == "literal":
                    r.switch = self.nodes[s].view + 3
                else:
                    r.switch = completing_view
                self.narrate(f"v{r.vid} commits sunset at {s}; switch view {r.switch}")
        if self.obs:
            self.obs.on_commit(self, r, w)
        r.commit_dirty = True

    def journal_commit(self, r, what):
        """A commit made in memory is journaled before anything acts on it
        (C14: the DECISION gate is the record whose evaluation committed)."""
        if getattr(r, "commit_dirty", False):
            r.commit_dirty = False
            self.stage(r, [], what)

    def execute_to(self, r, x, keep_tip=False):
        """Execute along x's branch (rolling back anything not on it)."""
        if keep_tip and self.extends(r.exec_tip, x):
            return
        if r.tail and r.tail_base != x and not (keep_tip and self.extends(r.tail_base or x, x)):
            self.drop_tail(r)
        r.exec_tip = x
        if self.obs:
            self.obs.on_exec(self, r)

    def drop_tail(self, r):
        r.tail = []
        r.tail_base = None

    def pending_requests(self, r):
        pool = self.vals[r.vid].pool[r.m]
        if not pool:
            return set()
        return pool - self.chain_events(r.exec_tip) - set(r.tail)

    def can_execute(self, r):
        if r.halted and r.regime == 0:
            return False
        base = r.tail_base
        if base is None:
            return False
        if r.em() - r.cm() >= self.cfg.Wm and "no_wm" not in self.cfg.variants:
            return False
        return bool(self.pending_requests(r))

    def execute(self, r, count):
        """The leader executes ready requests into its open window."""
        did = False
        while count and self.can_execute(r):
            rid = min(self.pending_requests(r))
            r.tail.append(rid)
            count -= 1
            did = True
            if self.obs:
                self.obs.on_exec(self, r, leader=True)
        return did

    # ------------------------------------------------------------- the votes
    def on_vote(self, r, payload):
        m, reg, view, node, signer, kind = payload
        if reg != r.regime or (m, reg, view, node, signer, kind) not in self.signed:
            return
        key = (view, node, kind)
        s = r.votes_in.setdefault(key, set())
        s.add(signer)
        if not self.cfg.quorum_ok(s) or node not in self.nodes:
            return
        if node in r.qcs and r.qcs[node].view == view and r.qcs[node].kind == kind and r.qcs[node].signers >= s:
            return
        q = QC(m, reg, view, node, s, kind)
        if self.obs:
            self.obs.on_qc_formed(self, r, q)
        r.qcs[node] = q
        if not self.sunset_qc_ok(r, q):
            return
        if view > r.high.view:
            r.high = q
        n = self.nodes[node]
        if "qc_commit" in self.cfg.readings:
            # the leader of the next view applies the rules to the QC it holds
            # (section 4.5's table: "the leader of view v+3 holds the direct
            # chain, so b_v is committed")
            self.apply_chain(r, q, view + 1)
            self.journal_commit(r, ("DECISION", view, node))
        if self.leader_of_child(node, view + 1, reg) == r.vid or (
                "delay_handoff" in self.cfg.variants and self.leader_of_node(node) == r.vid):
            r.pending = (view + 1, q, None)
            self.try_propose(r)

    # --------------------------------------------------------- the proposals
    def proposal_rule(self, r, parent):
        """Section 4.5: propose only with new events or an undecided node holding some."""
        if r.tail or self.pending_requests_on(r, parent):
            return True
        return self.chain_has_uncommitted_events(r, parent)

    def pending_requests_on(self, r, parent):
        if "mute" in r.byz:
            return set()
        if r.em() - r.cm() >= self.cfg.Wm and "no_wm" not in self.cfg.variants and r.tail_base == parent:
            return set()
        pool = self.vals[r.vid].pool[r.m]
        if not pool:
            return set()
        return pool - self.chain_events(parent)

    def try_propose(self, r):
        if r.pending is None or self.vals[r.vid].crashed:
            return
        view, pq, tc = r.pending
        if r.halted and r.regime == 0:
            return
        if view in r.proposed or "mute" in r.byz:
            return
        parent = pq.node
        if r.voted and max(r.voted) >= view and "vote_any" not in r.byz:
            return
        if self.cfg.sunset_rid is not None and not self.sunset_qc_ok(r, pq):
            return
        if "stall" in r.byz:
            events = []
        else:
            if not self.proposal_rule(r, parent):
                self.maybe_decide(r, pq)
                return
            # the leader executes up to the bound, then cuts at most H events
            if r.tail_base != parent:
                self.drop_tail(r)
                r.tail_base = parent
                r.exec_tip = parent if self.extends(parent, r.committed) else r.exec_tip
            self.execute(r, 10 ** 6)
            events = r.tail[:self.cfg.H]
        keep = "delay_handoff" in self.cfg.variants
        x = self._mk(r.m, r.regime, view, parent, events, r.vid, keep)
        r.tail = r.tail[len(events):]
        r.proposed[view] = x
        r.pending = None
        self.justify_of.setdefault(x, pq)
        n = self.nodes[x]
        self.narrate(f"v{r.vid} proposes {x} v{view} parent {parent} events {list(events)}")
        payload = (x, pq, tc, r.vid)
        outs = []
        if "equiv_prop" in r.byz:
            alt = self._mk(r.m, r.regime, view, parent, tuple(reversed(events)) if len(events) > 1 else (), r.vid, keep)
            if alt == x:
                alt = self._mk(r.m, r.regime, view, parent, ("z%d" % view,), r.vid, keep)
            half = self.N // 2
            for d in range(self.N):
                pick = x if d < half else alt
                outs.append(("PROP", d, (pick, pq, tc, r.vid), f"{view}:{pick}"))
        else:
            outs.append(("PROP", None, payload, f"{view}:{x}"))
        # the leader follows its own proposal: the record carries both
        verdict = self.proposal_ok(r, x, pq, tc)
        if verdict == "ok":
            self.apply_chain(r, pq, view)
            self.execute_to(r, x)
            r.view = max(r.view, view + (1 if self.cfg.pacemaker == "literal" else 0))
            if "withhold" not in r.byz:
                r.voted[view] = x
                kind = r.vote_kind(view)
                outs.append(("VOTE", self.vote_target(r, x), (r.m, r.regime, view, x, r.vid, kind),
                             f"{view}:{x}:{r.vid}:{kind}"))
            if self.leader_of_child(x, view + 1, r.regime) == r.vid or (
                    "delay_handoff" in self.cfg.variants):
                r.tail_base = x
            else:
                self.drop_tail(r)
        if "equiv_prop" in r.byz:
            for d in range(self.N):
                if d >= self.N // 2:
                    pass
            self.signed.add((r.m, r.regime, view, alt, r.vid, r.vote_kind(view)))
        self.stage(r, outs, ("PROPOSE", view, x))

    def maybe_decide(self, r, qy):
        """Quiet market: the leader holding a direct three-chain broadcasts the
        decision instead of proposing (section 4.5)."""
        nodes = self.nodes
        y = nodes[qy.node]
        if y.parent is None:
            return
        z = nodes[y.parent]
        if z.parent is None or y.view != z.view + 1 or z.id not in r.qcs:
            return
        w = nodes[z.parent]
        if z.view != w.view + 1 or w.id not in r.qcs:
            return
        if self.extends(r.committed, w.id) and r.decision_sent == qy.node:
            return
        dec = (r.qcs[w.id], r.qcs[z.id], qy)
        if "no_decision" in self.cfg.variants:
            return
        r.decision_sent = qy.node
        r.last_decision = dec
        self.narrate(f"v{r.vid} quiet: decision for {w.id} via {qy.node}")
        self.apply_chain(r, qy, qy.view + 1)
        self.stage(r, [("DEC", None, dec, f"{qy.view}:{qy.node}")], ("DECISION", qy.view, w.id))

    def on_decision(self, r, dec):
        qw, qz, qy = dec
        nodes = self.nodes
        dec = tuple(q for q in dec if q is not None)
        for q in dec:
            if not self.qc_valid(q):
                return
        y, z = nodes[qy.node], nodes[qz.node]
        w = nodes[z.parent] if z.parent else None
        if w is None or y.parent != z.id or y.view != z.view + 1 or z.view != w.view + 1:
            return
        if qw is not None and qw.node != w.id:
            return
        for q in dec:
            if self.obs:
                self.obs.on_qc_accepted(self, r, q)
            if not self.sunset_qc_ok(r, q):
                return
        before = r.committed
        if qw is not None:
            r.qcs[w.id] = qw
        r.qcs[z.id] = qz
        if self.cfg.pacemaker == "fixed":
            self.adopt_high(r, qy)
        self.apply_chain(r, qy, qy.view + 1)
        r.commit_dirty = True if r.committed != before else getattr(r, "commit_dirty", False)
        self.journal_commit(r, ("DECISION", qy.view, w.id))

    # ------------------------------------------------------------- pacemaker
    def work_pending(self, r):
        if r.halted and r.regime == 0:
            return False
        if self.pending_requests_committed(r):
            return True
        return False

    def pending_requests_committed(self, r):
        pool = self.vals[r.vid].pool[r.m]
        if not pool:
            return False
        return bool(pool - self.chain_events(r.committed))

    def timer(self, r):
        if not self.work_pending(r):
            return False
        v = r.view
        hq = r.high if self.cfg.pacemaker == "fixed" else None
        ht = None
        if self.cfg.pacemaker == "fixed" and r.tcs:
            ht = r.tcs[max(r.tcs)]
        r.timeout_sent.add(v)
        self.narrate(f"v{r.vid} times out view {v}")
        self.stage(r, [("TIMEOUT", None, (r.m, r.regime, v, r.vid, hq, ht), f"{v}:{r.vid}")], ("TIMEOUT", v))
        return True

    def retransmit(self, r):
        """An idle validator keeps retransmitting the last decision (4.5)."""
        if r.last_dec is None:
            return False
        self.bcast(r.vid, "DEC", r.m, r.last_dec, f"{r.last_dec[2].view}:{r.last_dec[2].node}:re", include_self=False)
        return True

    def on_timeout(self, r, payload):
        m, reg, view, signer, hq, ht = payload
        if reg != r.regime:
            return
        if self.cfg.pacemaker == "fixed" and hq is not None:
            self.adopt_high(r, hq)
        if self.cfg.pacemaker == "fixed" and ht is not None and ht.view >= r.view - 1 and ht.view not in r.tcs:
            self.on_tc(r, ht)
        s = r.timeouts_in.setdefault(view, {})
        s[signer] = hq
        if self.cfg.quorum_ok(set(s)) and view not in r.tcs:
            high = None
            if self.cfg.pacemaker == "fixed":
                for q in s.values():
                    if q is not None and (high is None or q.view > high.view):
                        high = q
            tc = TC(m, reg, view, set(s), high)
            self.tc_formed.add((m, reg, view))
            self.bcast(r.vid, "TC", m, tc, tc.key())
            self.on_tc(r, tc)

    def tc_valid(self, tc):
        return (tc.market, tc.regime, tc.view) in self.tc_formed and self.cfg.quorum_ok(tc.signers)

    def note_tc(self, r, tc):
        r.tcs.setdefault(tc.view, tc)

    def adopt_high(self, r, q):
        if q is not None and q.regime == r.regime and q.view > r.high.view and self.qc_valid(q):
            if self.sunset_qc_ok(r, q):
                r.high = q
                r.qcs[q.node] = q
                if r.view <= q.view:
                    r.view = q.view + 1

    def on_tc(self, r, tc):
        if tc.regime != r.regime or not self.tc_valid(tc):
            return
        self.note_tc(r, tc)
        if tc.view < r.view and self.cfg.pacemaker == "literal":
            return
        if tc.view + 1 <= r.view and self.cfg.pacemaker == "fixed" and r.pending and r.pending[0] == tc.view + 1:
            return
        r.view = max(r.view, tc.view + 1)
        self.drop_tail(r)
        nv = tc.view + 1
        if self.cfg.pacemaker == "literal":
            lead = self.leader_of_child(r.high.node, nv, r.regime)
            self.narrate(f"v{r.vid} TC({tc.view}): new-view to v{lead} with {r.high}")
            self.stage(r, [("NEWVIEW", lead, (r.m, r.regime, nv, r.vid, r.high), f"{nv}:{r.vid}")], ("NEWVIEW", nv))
        else:
            if tc.high is not None:
                self.adopt_high(r, tc.high)
            base = tc.high or self.genesis_qc[r.m]
            lead = self.leader_of_child(base.node, nv, r.regime)
            self.narrate(f"v{r.vid} TC({tc.view}) high {base}: leader v{lead}")
            if lead == r.vid:
                r.pending = (nv, base, tc)
                self.try_propose(r)

    def on_newview(self, r, payload):
        m, reg, view, signer, hq = payload
        if reg != r.regime or not self.qc_valid(hq):
            return
        s = r.newviews.setdefault(view, {})
        s[signer] = hq
        if not self.cfg.quorum_ok(set(s)) or view in r.proposed:
            return
        high = max(s.values(), key=lambda q: q.view)
        if self.leader_of_child(high.node, view, reg) != r.vid:
            self.narrate(f"v{r.vid} holds new-view quorum for {view} but the highest QC names another leader")
            return
        r.pending = (view, high, None)
        self.try_propose(r)

    # ----------------------------------------------------------- checkpoints
    def checkpoint(self, r):
        """Section 2.5/2.6: sign over the durably committed node if newer."""
        node = r.d["committed"] if "ckpt_volatile" not in self.cfg.variants else r.committed
        if node == r.ckpt or not self.extends(node, r.ckpt):
            return False
        r.ckpt = node
        if self.obs:
            self.obs.on_checkpoint_signed(self, r, node)
        self.bcast(r.vid, "CKPT", r.m, (r.vid, node, r.regime), f"{node}:{r.vid}")
        return True

    def on_checkpoint(self, r, payload):
        signer, node, reg = payload
        old = r.ckpts_in.get(signer)
        if old is None or self.nodes[node].position >= self.nodes[old].position:
            r.ckpts_in[signer] = node
        self.compute_pm(r)
        self.check_halt(r)

    def compute_pm(self, r):
        items = sorted(r.ckpts_in.items(), key=lambda kv: -self.nodes[kv[1]].position)
        acc = set()
        for i, (s, node) in enumerate(items):
            acc.add(s)
            if self.cfg.quorum_ok(acc):
                cand = node
                if all(self.extends(n2, cand) for _, n2 in items[:i + 1]):
                    if self.nodes[cand].position > self.nodes[r.pm].position:
                        if self.cfg.pm_clamp and not self.extends(r.committed, cand):
                            return
                        r.pm = cand
                        if self.obs:
                            self.obs.on_pm(self, r)
                return

    def check_halt(self, r):
        if r.halted or r.regime > 0:
            return
        bad = {s for s, n in r.ckpts_in.items() if not self.comparable(n, r.committed)}
        if 3 * self.cfg.weight(bad) <= self.W_():
            return
        r.halt_evidence = True
        self.narrate(f"v{r.vid} m{r.m}: halt evidence")
        v = self.vals[r.vid]
        if self.cfg.halt_rule == "fixed":
            for rr in v.reps:
                rr.halted = True
        else:
            r.halted = True
        self.stage(r, [], ("HALT",))
        self.halt_pending = getattr(self, "halt_pending", set()) | {(r.vid, r.m)}

    def W_(self):
        return self.cfg.W

    # ------------------------------------------------------------- byzantine
    def byz_hijack(self, r, n):
        """A validator that proposes on a stale certificate whenever the term
        formula names it leader of the next view for an older parent."""
        nv = n.view + 1
        cands = []
        p = n.parent
        for _ in range(2):
            if p is None:
                break
            cands.append(p)
            p = self.nodes[p].parent
        for pid in cands:
            if pid in r.qcs and self.leader_of_child(pid, nv, r.regime) == r.vid and nv not in r.proposed:
                q = r.qcs[pid]
                events = sorted(self.pending_requests_on(r, pid))[:self.cfg.H]
                x = self._mk(r.m, r.regime, nv, pid, events, r.vid, False)
                r.proposed[nv] = x
                self.justify_of.setdefault(x, q)
                self.narrate(f"BYZ v{r.vid} hijacks view {nv} on stale {pid}: {x}")
                self.bcast(r.vid, "PROP", r.m, (x, q, None, r.vid), f"{nv}:{x}")
                self.signed.add((r.m, r.regime, nv, x, r.vid, r.vote_kind(nv)))
                self.send(r.vid, self.vote_target(r, x), "VOTE", r.m,
                          (r.m, r.regime, nv, x, r.vid, r.vote_kind(nv)), f"{nv}:{x}:{r.vid}")
                return

    # ---------------------------------------------------------------- sunset
    def sunset_qc_ok(self, r, q):
        if r.switch is None or q.kind != "fast":
            return True
        if q.view >= r.switch:
            return False
        held = r.qc_by_view.get(q.view)
        if self.cfg.sunset_rule == "literal":
            return held is not None and held.node == q.node
        return held is None or held.node == q.node
