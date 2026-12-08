"""Explorer: seeded random schedules, a bounded exhaustive search, trace
minimisation and replay. A trace is a JSON list of actions plus the
configuration; replaying it is deterministic."""
import json
import pickle
import random

from .checker import Checker, Violation, check_liveness
from .model import Config, World

GST = ("gst",)


def build(cfg, disabled=()):
    chk = Checker(disabled)
    w = World(cfg, chk)
    return w, chk


# ------------------------------------------------------------------ GST phase
def drive_gst(w, chk, budget=4000, isolated=(), restart=True):
    """After the faults stop: crashed validators restart, clients retransmit
    every request to everyone, messages are delivered in order, flushes are
    acknowledged (except where withheld on purpose), and view timers fire only
    when the network has gone quiet, the model's version of timeouts longer
    than any message delay. Returns the number of steps used."""
    cfg = w.cfg
    if restart:
        for v in w.vals:
            if v.crashed:
                w.step(("r", v.vid))
    for v in w.vals:
        for (iv, m) in isolated:
            if iv == v.vid:
                v.withheld.add(m)
        for m in range(cfg.markets):
            if (v.vid, m) not in isolated:
                v.withheld.discard(m)
    for rid, m in sorted(w.requests.items()):
        for d in range(w.N):
            if rid not in w.vals[d].pool[m]:
                w.net.append((f"REQ:c>{d}:m{m}:{rid}", -1, d, "REQ", m, rid))
    steps = 0
    quiet_rounds = 0
    while steps < budget:
        steps += 1
        progressed = False
        for v in w.vals:
            if v.crashed:
                continue
            if any(r.staged for r in v.reps if r.m not in v.withheld):
                if w.step(("f", v.vid)):
                    progressed = True
        for v in w.vals:
            if v.crashed:
                continue
            for r in v.reps:
                if w.can_execute(r):
                    w.step(("e", v.vid, r.m))
                if r.pending is not None:
                    w.try_propose(r)
                if cfg.request_timer and r.starve >= cfg.starve_k and w.work_pending(r):
                    r.starve = 0
                    w.step(("t", v.vid, r.m))
                    progressed = True
        if progressed:
            continue
        if w.net:
            w.step(("d", w.net[0][0]))
            quiet_rounds = 0
            continue
        fired = False
        for v in w.vals:
            if v.crashed:
                continue
            for r in v.reps:
                if r.m in v.withheld:
                    continue
                if w.work_pending(r):
                    w.step(("t", v.vid, r.m))
                    fired = True
        if not fired:
            break
        # whoever is idle keeps retransmitting its last decision (4.5)
        for v in w.vals:
            if v.crashed:
                continue
            for r in v.reps:
                if r.m not in v.withheld and not w.work_pending(r):
                    w.step(("p", v.vid, r.m))
        quiet_rounds += 1
    else:
        pass
    return steps


def finish(w, chk, budget=4000, isolated=()):
    """GST phase, then L1/L3, then a quiet window for L2."""
    used = drive_gst(w, chk, budget, isolated)
    check_liveness(w, chk, isolated)
    mark = len(chk.sends)
    drive_gst(w, chk, 200, isolated, restart=False)
    extra = [s for s in chk.sends[mark:] if not any(s[1] == iv and s[3] == im for iv, im in isolated)]
    if extra:
        raise Violation("L2 quiet", f"{len(extra)} protocol messages after the market finished, first {extra[0]}")
    if used >= budget:
        raise Violation("L2 quiet", f"GST phase did not settle in {budget} steps")
    return used


# ------------------------------------------------------------- random phase
def random_actions(w, rng, nreq, fault_level=1.0):
    acts = w.enabled(faults=True)
    out = []
    for a in acts:
        k = a[0]
        if k == "d":
            out.append((a, 10.0))
        elif k == "x":
            out.append((a, 0.6 * fault_level))
        elif k == "c":
            out.append((a, 0.05 * fault_level))
        elif k == "r":
            out.append((a, 0.5))
        elif k == "f":
            out.append((a, 3.0))
        elif k == "t":
            out.append((a, 0.3))
        elif k == "k":
            out.append((a, 0.5))
        elif k == "e":
            out.append((a, 1.0))
    if w.net:
        msg = w.net[rng.randrange(len(w.net))]
        out.append((("u", msg[0]), 0.3 * fault_level))
    if len(w.requests) < nreq:
        out.append((("q", "r%d" % len(w.requests), rng.randrange(w.cfg.markets)), 1.5))
    if w.cfg.markets > 1:
        v = rng.randrange(w.N)
        m = rng.randrange(w.cfg.markets)
        out.append((("w", v, m, int(m not in w.vals[v].withheld)), 0.1 * fault_level))
    return out


def pick(rng, weighted):
    total = sum(wt for _, wt in weighted)
    x = rng.random() * total
    for a, wt in weighted:
        x -= wt
        if x <= 0:
            return a
    return weighted[-1][0]


def run_random(cfg, seed, steps=300, nreq=6, gst_budget=4000, disabled=(), fault_level=1.0,
               isolated=(), byz_crash=True):
    rng = random.Random(seed)
    w, chk = build(cfg, disabled)
    trace = []
    try:
        for _ in range(steps):
            cand = random_actions(w, rng, nreq, fault_level)
            if not cand:
                break
            a = pick(rng, cand)
            if a[0] == "c" and a[1] in cfg.byz and not byz_crash:
                continue
            if a[0] == "c":
                staged = sum(len(r.staged) for r in w.vals[a[1]].reps)
                a = ("c", a[1], rng.randint(0, staged))
            trace.append(a)
            w.step(a)
        while len(w.requests) < nreq:
            a = ("q", "r%d" % len(w.requests), len(w.requests) % cfg.markets)
            trace.append(a)
            w.step(a)
        trace.append(GST)
        finish(w, chk, gst_budget, isolated)
        return None, trace, w, chk
    except Violation as e:
        return e, trace, w, chk


def replay(cfg, trace, disabled=(), narrate=False, gst_budget=4000, isolated=()):
    w, chk = build(cfg, disabled)
    if narrate:
        w.log = []
    try:
        for a in trace:
            a = tuple(a)
            if a == GST:
                finish(w, chk, gst_budget, isolated)
                break
            w.step(a)
        return None, w, chk
    except Violation as e:
        return e, w, chk


def same_failure(cfg, trace, prop, disabled=(), gst_budget=4000, isolated=()):
    e, _, _ = replay(cfg, trace, disabled, gst_budget=gst_budget, isolated=isolated)
    return e is not None and e.prop == prop


def minimize(cfg, trace, prop, disabled=(), gst_budget=4000, isolated=(), limit=400):
    """Delta debugging: drop chunks of actions while the same property fails."""
    trace = [tuple(a) for a in trace]
    tail = [GST] if trace and trace[-1] == GST else []
    body = trace[:-1] if tail else trace
    n = 2
    tries = 0
    while len(body) >= 1 and tries < limit:
        chunk = max(1, len(body) // n)
        reduced = False
        i = 0
        while i < len(body) and tries < limit:
            cand = body[:i] + body[i + chunk:]
            tries += 1
            if same_failure(cfg, cand + tail, prop, disabled, gst_budget, isolated):
                body = cand
                reduced = True
            else:
                i += chunk
        if not reduced:
            if chunk == 1:
                break
            n = min(len(body), n * 2)
    return body + tail


def save_trace(path, cfg, trace, prop, detail, extra=None):
    data = {
        "property": prop,
        "detail": detail,
        "config": {k: (sorted(v) if isinstance(v, set) else
                       ({str(a): sorted(b) for a, b in v.items()} if k == "byz" else v))
                   for k, v in vars(cfg).items() if k != "W"},
        "trace": [list(a) for a in trace],
    }
    if extra:
        data.update(extra)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def load_trace(path):
    with open(path) as f:
        data = json.load(f)
    c = dict(data["config"])
    c["byz"] = {int(k): set(v) for k, v in c["byz"].items()}
    c["variants"] = set(c["variants"])
    cfg = Config(**c)
    return cfg, [tuple(a) for a in data["trace"]], data


# -------------------------------------------------------------- exhaustive
def state_key(w):
    parts = []
    for v in w.vals:
        parts.append((v.crashed, tuple(sorted(v.withheld)), tuple(tuple(sorted(p)) for p in v.pool)))
        for r in v.reps:
            parts.append((
                r.view, tuple(sorted(r.voted.items())), r.high.key(), r.lock.key(), r.committed,
                tuple(sorted(r.proposed.items())), tuple(sorted(r.timeout_sent)), tuple(r.tail), r.tail_base,
                r.exec_tip, tuple(s[2] for s in r.staged), r.d["committed"], tuple(sorted(r.d["voted"].items())),
                tuple(sorted((k, tuple(sorted(s))) for k, s in r.votes_in.items())),
                tuple(sorted((k, tuple(sorted(s))) for k, s in r.timeouts_in.items())),
                tuple(sorted(r.tcs)), r.pending and (r.pending[0], r.pending[1].key()),
                tuple(sorted(r.ckpts_in.items())), r.ckpt, r.pm, r.regime))
    parts.append(tuple(sorted(m[0] for m in w.net)))
    return hash(tuple(parts))


def exhaustive(cfg, depth, setup=(), max_drops=1, max_crashes=1, liveness=True, disabled=(),
               max_states=200000, gst_budget=3000):
    """Depth-first search over every schedule of `depth` actions after `setup`,
    with deduplicated states. Actions: deliver any in-flight message, drop one
    (at most max_drops in all), fire a view timer, flush, crash (at most
    max_crashes) with any number of staged records reaching the disk, restart.
    At each leaf the faults stop and liveness is checked."""
    w0, chk0 = build(cfg, disabled)
    for a in setup:
        w0.step(tuple(a))
    seen = set()
    stats = {"states": 0, "leaves": 0, "liveness_checked": 0}
    stack = [(pickle.dumps((w0, chk0)), list(setup), 0, 0, 0)]
    while stack:
        blob, trace, d, drops, crashes = stack.pop()
        w, chk = pickle.loads(blob)
        k = state_key(w)
        if k in seen:
            continue
        seen.add(k)
        stats["states"] += 1
        if stats["states"] > max_states:
            stats["truncated"] = True
            break
        acts = []
        names = set()
        for msg in w.net:
            if msg[0] in names:
                continue
            names.add(msg[0])
            acts.append(("d", msg[0]))
            if drops < max_drops:
                acts.append(("x", msg[0]))
        for v in w.vals:
            if v.crashed:
                acts.append(("r", v.vid))
                continue
            if any(r.staged for r in v.reps):
                acts.append(("f", v.vid))
            for r in v.reps:
                if w.work_pending(r):
                    acts.append(("t", v.vid, r.m))
            if crashes < max_crashes and not cfg.byz.get(v.vid):
                n = sum(len(r.staged) for r in v.reps)
                for keep in range(n + 1):
                    acts.append(("c", v.vid, keep))
        if d >= depth or not acts:
            stats["leaves"] += 1
            if liveness:
                stats["liveness_checked"] += 1
                w2, chk2 = pickle.loads(blob)
                try:
                    finish(w2, chk2, gst_budget)
                except Violation as e:
                    return e, trace + [GST], stats
            continue
        for a in acts:
            w2, chk2 = pickle.loads(blob)
            try:
                w2.step(a)
            except Violation as e:
                return e, trace + [a], stats
            nd = drops + (a[0] == "x")
            nc = crashes + (a[0] == "c")
            stack.append((pickle.dumps((w2, chk2)), trace + [a], d + 1, nd, nc))
    return None, None, stats
