"""TEST: a load client for an any-client leader (docs/transactions.md): many processes, each with
its own UDP sockets and its own accounts, send signed requests straight to a market's leader (TC/api-order/v1, as
l1_client.py does) at a paced rate and time each one: send to its committed reply (TC/api-result/v2) and to its
range's result certificate (TC/api-cert/v1, checked with the term's hot keys and weights, service.py
verify_certificate). Requests are signed with public recipe keys (genesis.py session_seed / fixture root_key under
the service namespace): TEST ONLY, never a real account.

Traffic (after traffic/gen_100k_vectors.py's steady and onboarding vectors, signed for the service's chain id):
  - onboarding: each account's session 0 granted by its recipe root (root nonce 0; Falcon, pre-signed in a pool
    before the clock starts), the account trading from right after its grant;
  - makers (the first --makers accounts): limits 1-6 ticks off a slowly moving mid, cancels of their own resting
    orders (by the position their reply named);
  - takers: half Zipf-hot, half uniform over the rest; 60% crossing the best quotes, 40% resting; a taker with
    resting orders cancels some;
  - faults: --bad-share of requests with a corrupted signature (BAD_SIGNATURE, no position), --conflict-share reusing
    a nonce already used (ALREADY_EXECUTED).
A phase named `rest` fills the book instead: every account (maker or taker) places limits that do not cross the
center, 1 to REST_DEPTH ticks below 512 for bids and above it for asks, 2-16 lots, and cancels nothing (the deep
book of docs/runtime.md). A phase named `sweep` trades
through it: takers' limits 1-12 ticks through the center for 20-80 lots, each walking several orders and levels.
Session nonces start at (unix seconds << 24) each run, so runs on one state need no nonce bookkeeping (the window
moves up, auth.cuh window_use).

Lost replies: a request with no reply after --probe-after s is asked for again by range (TC/api-repair/v1 from its
own socket, the proof a row of that socket's), and sent again after --resend-after s (a placed copy is refused on
its nonce). The report counts replies that came first time, after a probe, after a resend, and none.

  load_client.py --term-dir STATE/markets/RAMX/terms/00001 --accounts 1000:99999 --procs 16 \\
      --phase grant:30:2000:3000 --phase steady:20:50000 --out run.json
--phase NAME:SECONDS:TRADES_PER_S[:GRANTS_PER_S[:REPLAYS_PER_S]] (in order). REPLAYS_PER_S: the grant replay attack
(service-mode doc, "Refused controls"): already executed session-0 grants of granted accounts (the same pre-signed
bytes, anyone could copy them off the wire) sent again and again, each to be refused (ALREADY_EXECUTED, or RETRY
while its receipt is in the ring), never applied. Without a grant phase every account is taken as
granted already (--granted). Prints one JSON summary (also --out).

--session-scheme falcon (TEST; docs/keys-and-identity.md): every account's session 0 is a Falcon-512
key derived from its recipe seed (fixture.falcon_session_key), kept in --key-cache (default the state's key-cache;
derived for every account before the clock starts, keygen being tens of ms). Its grant is two KEY parts (kind 'k'),
then, once both are answered, its GRANT_KEYED 0x02 (pre-signed and cached as the Ed25519 grants are, per scheme); its
trades carry det512 signatures (about 6 ms each on the VM's CPU, so a process signs at most about 150 a second:
offered rates above that are not reached). The default, ed25519, sends the same bytes as before. An account a
bootstrap granted holds an Ed25519 session 0 already: grant and trade on a new session with --session 1.

It fails fast and is bounded in time (unified card run 12102011: every worker died of a TypeError at its first trade
and the main process waited for their results until the spend watchdog stopped the machine, two hours later). A worker that
raises sends its traceback and exits; one that dies (a signal, the OOM killer) is seen by its exit code; either way the
main process prints why, stops the other workers and exits 3 within a second or so. --prep-deadline (default 600 s)
bounds the preparation (Falcon keys, the presigned grants), --deadline the rest (default: the 3 s start, the phases,
the drain and a margin of 60 s and a tenth of the phases); past either, exit 4. The workers die with the main process
(PR_SET_PDEATHSIG), so a client killed from outside leaves none sending. Exit 0: every request answered; 1: the summary
was written, but some went unanswered or a foreign reply came (a measurement, not a crash); 3: a worker failed; 4: a
deadline passed. TEST: LOAD_CLIENT_TEST_FAIL=INDEX[:AFTER_S] makes worker INDEX raise AFTER_S (default 1) seconds into
its first phase (service/test_load_client.py).
"""
import argparse
from array import array
from collections import deque
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import select
import signal
import socket
import struct
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import service as S  # noqa: E402
import genesis as G  # noqa: E402
import fixture as F  # noqa: E402
from l1_client import rows_of  # noqa: E402

KIND = {'g': 'grant', 'l': 'limit', 'c': 'cancel', 'b': 'bad-signature', 'n': 'nonce-conflict', 'r': 'grant-replay',
        'k': 'key-part'}


REST_CENTER, REST_DEPTH = 512, 120


def mid_at(t):
    """The market's reference price at run time t (shared by every process): a slow swing around 512."""
    return 512 + int(round(6 * math.sin(t / 9.0) + 3 * math.sin(t / 2.3)))


def session_key(scheme, a, falcon=None, key_cache=None, session=G.SESSION):
    """TEST: account a's recipe key of session `session` (genesis.py session_seed) of the scheme
    (fixture.session_key)."""
    return F.session_key(scheme, G.session_seed(a, session), session, falcon, key_cache)


def _session_job(job):
    scheme, accounts, falcon_path, key_cache, session = job
    falcon = F.Falcon(falcon_path)
    for a in accounts:
        session_key(scheme, a, falcon, key_cache, session)
    return len(accounts)


def prepare_session_keys(scheme, accounts, key_cache, procs, session=G.SESSION):
    """Derive (or find) every account's Falcon session key in the key cache before the clock starts."""
    chunk = max(16, len(accounts) // (procs * 8))
    jobs = [(scheme, accounts[i:i + chunk], G.falcon_path(), key_cache, session)
            for i in range(0, len(accounts), chunk)]
    with mp.get_context('fork').Pool(procs) as pool:
        return sum(pool.imap_unordered(_session_job, jobs))


def _grant_job(job):
    market, chain, accounts, falcon_path, scheme, key_cache, session = job
    falcon = F.Falcon(falcon_path)
    out = []
    for a in accounts:
        private = F.root_key(falcon, a, G.NAMESPACE)[0]
        key = session_key(scheme, a, falcon, key_cache, session)
        out.append((a, F.session_grant(chain, a, session, key, lambda m: falcon.sign(private, m), market)))
    return out


def presign_grants(market, chain, accounts, cache, procs, scheme='ed25519', key_cache=None, session=G.SESSION):
    """Each account's grant of session `session` (that root nonce; 0 by default), Falcon-signed by its recipe root,
    cached per chain, scheme and session: {account: [requests]} (one GRANT; a Falcon session's KEY parts and
    GRANT_KEYED, in order)."""
    tag = chain.hex()[:16] if scheme == 'ed25519' else f'{scheme}-{chain.hex()[:16]}'
    tag += f'-s{session}' if session != G.SESSION else ''
    path = cache / f'grants-{tag}-{accounts[0]}-{accounts[-1]}.bin'
    for have in sorted(cache.glob(f'grants-{tag}-*.bin')) if cache.exists() else []:
        raw, out, at = have.read_bytes(), {}, 0
        while at < len(raw):
            a, n = struct.unpack_from('<IH', raw, at)
            out.setdefault(a, []).append(raw[at + 6:at + 6 + n])
            at += 6 + n
        if all(a in out for a in accounts):
            return {a: out[a] for a in accounts}
    chunk = max(16, len(accounts) // (procs * 8))
    jobs = [(market, chain, accounts[i:i + chunk], G.falcon_path(), scheme, key_cache, session)
            for i in range(0, len(accounts), chunk)]
    out = {}
    with mp.get_context('fork').Pool(procs) as pool:
        for part in pool.imap_unordered(_grant_job, jobs):
            out.update(part)
    blob = b''.join(struct.pack('<IH', a, len(r)) + r for a, rs in sorted(out.items()) for r in rs)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return out


class Worker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = random.Random(f'load/{cfg["seed"]}/{cfg["index"]}')
        self.market, self.chain = cfg['market'], cfg['chain']
        self.leader = tuple(cfg['leader'])
        self.socks = []
        for _ in range(cfg['sockets']):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 32 << 20)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
            s.bind(('127.0.0.1', 0))
            s.setblocking(False)
            self.socks.append(s)
        self.fileno = {s.fileno(): n for n, s in enumerate(self.socks)}
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        self.keys = [Ed25519PublicKey.from_public_bytes(k) for k in cfg['hot_keys']] if cfg['hot_keys'] else None
        self.weights = cfg['weights']
        self.genesis = cfg['genesis']
        self.opened_at = cfg['opened_at']
        self.makers = list(cfg['makers'])
        self.takers = list(cfg['takers'])
        self.grants = deque(cfg['grants'])          # (account, [signed grant requests]) still to send
        self.keyed = deque()                        # (account, GRANT_KEYED, its KEY parts' records) awaiting replies
        self.scheme = cfg.get('scheme', 'ed25519')
        self.session_id = cfg.get('session', G.SESSION)   # the session number (not session(): the keys)
        self.falcon = F.Falcon(cfg['falcon_path']) if self.scheme != 'ed25519' else None
        self.replays = deque(cfg.get('replays') or [])  # (account, executed grant) to send again (the attack)
        granted = set(cfg['granted'])
        self.live_makers = [a for a in self.makers if a in granted]
        self.live_takers = [a for a in self.takers if a in granted]
        self.keys_of = {}
        self.nonce = {}
        self.base = int(time.time()) << 24
        self.own = {}                               # account -> deque of (position, side, price) resting
        self.requests = {}                          # identity -> record (list)
        self.pending = {}                           # the records with no reply yet
        self.await_cert = {}                        # applied records whose range's certificate has not come
        self.held = {}                              # (socket, range) -> (row, identity)
        self.widths = {}
        self.certs = {}                             # (socket, range) -> (t, cert or None)
        self.latest = 0                             # the highest range seen (any socket)
        self.next_socket = 0
        self.cert_refused = 0
        self.foreign = 0
        self.datagrams = 0
        self.cert_datagrams = 0
        self.probes = 0
        self.draining = False

    def session(self, a):
        k = self.keys_of.get(a)
        if k is None:
            k = self.keys_of[a] = session_key(self.scheme, a, self.falcon, self.cfg.get('key_cache'), self.session_id)
            self.nonce[a] = self.base
        return k

    def next_nonce(self, a):
        n = self.nonce[a]
        self.nonce[a] = n + 1
        return n

    def trade(self, a, op, side, price, qty, target=0, fault=None):
        key = self.session(a)
        if fault == 'n' and self.nonce[a] > self.base:
            nonce = self.nonce[a] - 1                # a nonce this session already used: ALREADY_EXECUTED
        else:
            nonce = self.next_nonce(a)
        signed = S.trade_signed(self.market, self.chain, a, self.session_id, nonce, op, side, price, qty, target)
        sig = key.sign(signed)
        if fault == 'b':     # an Ed25519 signature's first byte; a det512 one's past its header and salt version
            i = 0 if len(sig) == 64 else 2
            sig = sig[:i] + bytes([sig[i] ^ 1]) + sig[i + 1:]
        return F.finish(signed, sig)

    def pick(self, t, phase=''):
        """The next request: (kind, account, request bytes)."""
        rng = self.rng
        mid = mid_at(t)
        r = rng.random()
        if r < self.cfg['bad_share'] + self.cfg['conflict_share'] and self.live_takers:
            a = self.live_takers[rng.randrange(len(self.live_takers))]
            self.session(a)
            fault = 'b' if r < self.cfg['bad_share'] else 'n'
            return fault, a, self.trade(a, F.OP_LIMIT, rng.randrange(2), mid + (2 if fault == 'b' else 1), 3,
                                        fault=fault)
        if phase in ('rest', 'sweep'):
            pool = self.live_takers + self.live_makers if phase == 'rest' else self.live_takers or self.live_makers
            a = pool[rng.randrange(len(pool))]
            self.session(a)
            side = rng.randrange(2)
            if phase == 'rest':
                off = 1 + rng.randrange(REST_DEPTH)
                price, qty = (REST_CENTER - off if side == 0 else REST_CENTER + off), rng.randint(2, 16)
            else:
                through = 1 + rng.randrange(12)
                price, qty = (REST_CENTER + through if side == 0 else REST_CENTER - through), rng.randint(20, 80)
            return 'l', a, self.trade(a, F.OP_LIMIT, side, price, qty)
        if self.live_makers and (rng.random() < 0.45 or not self.live_takers):
            a = self.live_makers[rng.randrange(len(self.live_makers))]
            own = self.own.get(a)
            if own and (len(own) > 6 or rng.random() < 0.42):
                pos, side, price = own.popleft()
                return 'c', a, self.trade(a, F.OP_CANCEL, side, price, 0, target=pos)
            side = rng.randrange(2)
            off = 1 + rng.randrange(6)
            price = max(2, min(1021, mid - off if side == 0 else mid + off))
            return 'l', a, self.trade(a, F.OP_LIMIT, side, price, rng.randint(4, 24))
        n = len(self.live_takers)
        a = self.live_takers[int((rng.random() ** 2.2) * n)] if rng.random() < 0.5 else \
            self.live_takers[rng.randrange(n)]
        own = self.own.get(a)
        if own and (len(own) > 2 or self._resting > self.cfg['resting_cap']) and rng.random() < 0.5:
            pos, side, price = own.popleft()
            return 'c', a, self.trade(a, F.OP_CANCEL, side, price, 0, target=pos)
        side = rng.randrange(2)
        if rng.random() < 0.60:
            depth = rng.randrange(3)
            price = mid + 1 + depth if side == 0 else mid - 1 - depth
            qty = rng.randint(5, 18)
        else:
            off = 1 + rng.randrange(10)
            price = mid - off if side == 0 else mid + off
            qty = rng.randint(2, 16)
        return 'l', a, self.trade(a, F.OP_LIMIT, side, max(2, min(1021, price)), qty)

    def send(self, kind, a, request, phase, now):
        identity, datagram = S.submission(request)
        n = self.next_socket
        self.next_socket = (n + 1) % len(self.socks)
        try:
            self.socks[n].sendto(datagram, self.leader)
        except (BlockingIOError, OSError):
            self.send_errors += 1
        # record: t_send, socket, phase, kind, account, t_reply, t_cert, admission, status, range, k_at_send,
        #         attempts, probed_at, request, how (0 direct, 1 after a probe, 2 after a resend), rested, position
        rec = [now, n, phase, kind, a, None, None, None, None, None, self.latest, 1, None, request, 0, 0, None]
        self.requests[identity] = rec
        self.pending[identity] = rec
        return rec

    def receive(self, now):
        got = 0
        for n, s in enumerate(self.socks):
            while True:
                try:
                    data = s.recv(65535)
                except (BlockingIOError, InterruptedError):
                    break
                got += 1
                self.take(n, data, now)
        return got

    def take(self, n, data, now):
        if data[S.FRAME_HEADER:S.FRAME_HEADER + 16] == S.CERT_TAG:
            self.cert_datagrams += 1
            payload = data[S.FRAME_HEADER:]
            if len(payload) < 20:
                return
            k = struct.unpack_from('<I', payload, 16)[0]
            if (n, k) in self.certs and self.certs[(n, k)][1] is not None:
                return
            cert = True
            if self.keys is not None:
                cert, reason = S.verify_certificate(payload, self.market, self.chain, self.genesis, self.keys,
                                                    self.weights)
                if cert is None:
                    self.cert_refused += 1
            self.certs[(n, k)] = (now, cert)
            return
        rows = rows_of(data)
        if not rows:
            return
        self.datagrams += 1
        k0 = rows[0][0]
        width = struct.unpack_from('<I', data, S.FRAME_HEADER + 28)[0]
        if width:
            self.widths[k0] = width
        if k0 > self.latest:
            self.latest = k0
        for k, row, identity, admission, position, outcome, *_ in rows:     # rows_of also gives the raw row
            rec = self.requests.get(identity)
            if rec is None or rec[1] != n:
                self.foreign += 1
                continue
            self.held.setdefault((n, k), (row, identity))
            if rec[5] is not None and not (rec[7] != 0 and admission == 0):
                continue
            if rec[11] > 1 and admission in (S.RETRY, S.ALREADY_EXECUTED) and rec[3] not in 'nr':
                rec[14] = 2
                if rec[5] is None:
                    rec[5], rec[7], rec[9] = now, admission, k   # placed earlier, its own row lost: count it
                    self.pending.pop(identity, None)
                continue
            rec[5], rec[7], rec[8], rec[9] = now, admission, outcome['status'], k
            self.pending.pop(identity, None)
            if rec[12] is not None and rec[14] == 0:
                rec[14] = 1
            if admission == 0:
                rec[16] = position
                if (n, k) not in self.certs:
                    self.await_cert[identity] = rec
                if rec[3] == 'l' and outcome['rested']:
                    request = rec[13]       # header 104 bytes, then trade_bytes: side at +2, price at +12
                    self.own.setdefault(rec[4], deque()).append((position, request[106],
                                                                 struct.unpack_from('<I', request, 116)[0]))
                    self._resting += 1
                elif rec[3] == 'c':
                    self._resting = max(0, self._resting - 1)

    def maintain(self, now):
        cfg = self.cfg
        probe_ranges = {}
        for identity, rec in list(self.await_cert.items()):
            if (rec[1], rec[9]) in self.certs:
                del self.await_cert[identity]
            elif now - rec[5] > cfg['probe_after'] and (rec[12] is None or now - rec[12] > 0.5):
                probe_ranges.setdefault(rec[1], set()).add(rec[9])
                rec[12] = now
        for identity, rec in self.pending.items():
            age = now - rec[0]
            moved = self.draining or self.latest > rec[10] + 4    # later ranges answered: not just a slow chain
            if not moved:
                continue
            if age > cfg['resend_after'] * rec[11] and rec[11] <= cfg['resends']:
                identity_, datagram = S.submission(rec[13])
                self.socks[rec[1]].sendto(datagram, self.leader)
                rec[11] += 1
            elif age > cfg['probe_after'] and (rec[12] is None or now - rec[12] > 0.5):
                probe_ranges.setdefault(rec[1], set()).update(range(max(0, rec[10] - 1), rec[10] + 5))
                rec[12] = now
        for n, ks in probe_ranges.items():
            for k in sorted(ks)[:4]:        # at most 4 ranges a socket a turn (the oldest)
                back = next((d for d in range(0, min(k, 255) + 1) if (n, k - d) in self.held), None)
                if back is None:
                    continue
                row, identity = self.held[(n, k - back)]
                frames = (self.widths[k] + S.REPLY_ROWS - 1) // S.REPLY_ROWS if k in self.widths else 8192 // S.REPLY_ROWS + 1
                for word in range(0, frames, 32):
                    try:
                        self.socks[n].sendto(S.repair_probe(k, word | row << 10 | back << 24, 0xffffffff, 0, identity),
                                             self.leader)
                    except (BlockingIOError, OSError):
                        pass
                    self.probes += 1

    def run(self):
        cfg = self.cfg
        self._resting = 0
        self.send_errors = 0
        start = cfg['start']
        while time.monotonic() < start:
            time.sleep(0.001)
        last_maintain = time.monotonic()
        at = start
        sent_by_phase = []
        stopped = None
        fail_at = start + cfg['test_fail'] if cfg.get('test_fail') is not None else None
        for p, (name, seconds, trade_rate, grant_rate, replay_rate) in enumerate(cfg['phases']):
            end = at + seconds
            sent_t = sent_g = sent_r = 0
            k_first = self.latest
            while stopped is None:
                now = time.monotonic()
                if fail_at is not None and now >= fail_at:
                    raise RuntimeError(f'TEST: LOAD_CLIENT_TEST_FAIL: worker {cfg["index"]} fails on purpose')
                if now >= end:
                    break
                if self.latest >= cfg['max_range']:
                    stopped = now      # the term's ranges are nearly used: stop sending (the gateway ends it)
                    break
                el = now - at
                due_g = min(len(self.grants), int(el * grant_rate) - sent_g) if grant_rate else 0
                due_t = int(el * trade_rate) - sent_t if (self.live_makers or self.live_takers) else 0
                due_r = int(el * replay_rate) - sent_r if replay_rate and self.replays else 0
                budget = 64
                while due_r > 0 and budget:
                    a, request = self.replays[0]
                    self.replays.rotate(-1)
                    self.send('r', a, request, p, now)
                    sent_r += 1
                    due_r -= 1
                    budget -= 1
                while self.keyed and all(r[5] is not None for r in self.keyed[0][2]) and budget:
                    a, request, _ = self.keyed.popleft()     # both KEY parts answered: the GRANT_KEYED
                    self.send('g', a, request, p, now)
                    (self.live_makers if a in self.maker_set else self.live_takers).append(a)
                    budget -= 1
                while due_g > 0 and budget:
                    a, requests = self.grants.popleft()
                    if len(requests) > 1:       # a Falcon session: its KEY parts now, its grant once they are in
                        parts = [self.send('k', a, r, p, now) for r in requests[:-1]]
                        self.keyed.append((a, requests[-1], parts))
                    else:
                        self.send('g', a, requests[0], p, now)
                        (self.live_makers if a in self.maker_set else self.live_takers).append(a)
                    sent_g += 1
                    due_g -= 1
                    budget -= 1
                while due_t > 0 and budget:
                    kind, a, request = self.pick(now - start, name)
                    self.send(kind, a, request, p, now)
                    sent_t += 1
                    due_t -= 1
                    budget -= 1
                got = self.receive(now)
                if now - last_maintain > 0.25:
                    self.maintain(now)
                    last_maintain = now
                if budget == 64 and not got:
                    select.select(self.socks, [], [], 0.0005)
            sent_by_phase.append(dict(trades=sent_t, grants=sent_g, replays=sent_r, ranges=[k_first, self.latest],
                                      stopped=stopped))
            at = end
        # drain: every request answered (or given up) and every certificate in
        deadline = time.monotonic() + cfg['drain']
        self.draining = True
        while time.monotonic() < deadline:
            now = time.monotonic()
            self.receive(now)
            while self.keyed and all(r[5] is not None for r in self.keyed[0][2]):
                a, request, _ = self.keyed.popleft()         # a Falcon grant whose KEY parts came in late
                self.send('g', a, request, len(self.cfg['phases']) - 1, now)
            if now - last_maintain > 0.25:
                self.maintain(now)
                last_maintain = now
                if not self.pending and not self.await_cert:
                    break
            select.select(self.socks, [], [], 0.002)
        return self.report(sent_by_phase)

    def report(self, sent_by_phase):
        phases = []
        for p, (name, seconds, trade_rate, grant_rate, replay_rate) in enumerate(self.cfg['phases']):
            recs = [r for r in self.requests.values() if r[2] == p]
            lat = {k: array('f') for k in ('applied', 'grant', 'refused', 'cert')}
            counts = dict(sent=len(recs), applied=0, refused=0, unanswered=0, direct=0, after_probe=0,
                          after_resend=0, certified=0, uncertified=0, by_kind={}, admissions={}, applied_at=array('d'))
            for r in recs:
                kd = counts['by_kind'].setdefault(KIND[r[3]], [0, 0])
                kd[0] += 1
                if r[5] is None:
                    counts['unanswered'] += 1
                    continue
                counts[('direct', 'after_probe', 'after_resend')[r[14]]] += 1
                ms = (r[5] - r[0]) * 1000
                if r[7] == 0:
                    kd[1] += 1
                    counts['applied'] += 1
                    counts['applied_at'].append(r[5])
                    lat['grant' if r[3] in 'gk' else 'applied'].append(ms)     # a KEY part counts with grants
                    c = self.certs.get((r[1], r[9]))
                    if c and c[1] is not None and (c[1] is True or r[16] is None or
                                                   r[16] - self.opened_at <= c[1]['position']):
                        counts['certified'] += 1
                        lat['cert'].append((c[0] - r[0]) * 1000)
                    else:
                        counts['uncertified'] += 1
                else:
                    counts['refused'] += 1
                    counts['admissions'][str(r[7])] = counts['admissions'].get(str(r[7]), 0) + 1
                    lat['refused'].append(ms)
            phases.append(dict(name=name, counts=counts, lat=lat, sent=sent_by_phase[p]))
        return dict(index=self.cfg['index'], phases=phases, foreign=self.foreign, datagrams=self.datagrams,
                    cert_datagrams=self.cert_datagrams, cert_refused=self.cert_refused, probes=self.probes,
                    send_errors=self.send_errors, resting=self._resting)


def die_with_parent(parent):
    """A worker dies with the main process (PR_SET_PDEATHSIG): a client killed from outside leaves no worker sending."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)      # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass
    if os.getppid() != parent:          # the main process died before the line above
        os._exit(1)


def worker_main(cfg, out, parent):
    """One worker: ('ok', index, report) on the queue, or ('error', index, traceback) and exit 1."""
    die_with_parent(parent)
    try:
        w = Worker(cfg)
        w.maker_set = set(cfg['makers'])
        out.put(('ok', cfg['index'], w.run()))
    except BaseException:
        out.put(('error', cfg['index'], traceback.format_exc()))
        sys.exit(1)


class Deadline(Exception):
    """--prep-deadline or --deadline passed."""


class WorkerFailed(Exception):
    """A worker raised (its traceback) or died (its exit code)."""


DEADLINE = dict(what='--prep-deadline', seconds=None)     # the bound the alarm now stands for


def on_alarm(signum, frame):
    raise Deadline(f"{DEADLINE['what']} ({DEADLINE['seconds']} s) passed")


def on_term(signum, frame):
    raise SystemExit(128 + signum)


def collect(workers, out):
    """Every worker's report, in index order; WorkerFailed at once when one raises or dies."""
    results = {}
    quiet_since = {}
    while len(results) < len(workers):
        try:
            kind, index, value = out.get(timeout=0.25)
        except queue.Empty:
            now = time.monotonic()
            for i, w in enumerate(workers):
                if i in results or w.exitcode is None:
                    continue
                if w.exitcode != 0:
                    # Its own traceback may be on its way (it puts it, then exits 1): a moment for it.
                    try:
                        kind, index, value = out.get(timeout=1.0)
                        if kind == 'error':
                            raise WorkerFailed(f'worker {index} failed:\n{value}')
                        results[index] = value
                    except queue.Empty:
                        pass
                    raise WorkerFailed(f'worker {i} died (exit code {w.exitcode}, a negative one its signal) '
                                       'without a report')
                # exit 0: its report is in the queue's pipe; give up on it only after 10 s.
                if now - quiet_since.setdefault(i, now) > 10:
                    raise WorkerFailed(f'worker {i} exited 0 but its report never came')
            continue
        if kind == 'error':
            raise WorkerFailed(f'worker {index} failed:\n{value}')
        results[index] = value
    return [results[i] for i in range(len(workers))]


def stop_workers(workers):
    for w in workers:
        if w.is_alive():
            w.terminate()
    t = time.monotonic() + 5
    for w in workers:
        w.join(max(0.1, t - time.monotonic()))
        if w.is_alive():
            w.kill()
            w.join(1)


def percentiles(values):
    if not values:
        return None
    v = sorted(values)
    q = lambda p: round(v[min(len(v) - 1, int(p * len(v)))], 2)  # noqa: E731
    return dict(n=len(v), p50=q(0.50), p90=q(0.90), p99=q(0.99), p999=q(0.999), max=round(v[-1], 2))


def udp_counters():
    try:
        lines = Path('/proc/net/snmp').read_text().splitlines()
        heads = [l.split() for l in lines if l.startswith('Udp:')]
        return dict(zip(heads[0][1:], map(int, heads[1][1:])))
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--term-dir', type=Path, required=True)
    ap.add_argument('--accounts', default='1000:99999', help='FIRST:END (END excluded)')
    ap.add_argument('--makers', type=int, default=256)
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--sockets', type=int, default=2, help='sockets (clients) per process')
    ap.add_argument('--phase', action='append', required=True, help='NAME:SECONDS:TRADES_PER_S[:GRANTS_PER_S]')
    ap.add_argument('--granted', action='store_true', help='every account already has session 0 (no grant phase)')
    ap.add_argument('--grant-from', type=int,
                    help='with a grant phase: accounts below this one already have session 0 (default: none do)')
    ap.add_argument('--bad-share', type=float, default=0.02)
    ap.add_argument('--conflict-share', type=float, default=0.002)
    ap.add_argument('--resting-cap', type=int, default=200, help="per process: above it takers cancel more")
    ap.add_argument('--probe-after', type=float, default=1.0)
    ap.add_argument('--resend-after', type=float, default=3.0)
    ap.add_argument('--resends', type=int, default=2)
    ap.add_argument('--drain', type=float, default=12.0)
    ap.add_argument('--max-range', type=int, default=1 << 30,
                    help="stop sending once a reply names this range (keep the term's last ranges for its end)")
    ap.add_argument('--warmup', type=float, default=2.0, help='seconds of each phase left out of its rate')
    ap.add_argument('--grant-cache', type=Path, default=None)
    ap.add_argument('--session-scheme', choices=sorted(F.SCHEMES), default='ed25519',
                    help='TEST: the scheme of every session 0 (falcon: KEY parts + GRANT_KEYED, det512 trades)')
    ap.add_argument('--session', type=int, default=G.SESSION, metavar='N',
                    help='the session id every account trades on and a grant phase grants (its root nonce; '
                         'default 0)')
    ap.add_argument('--key-cache', type=Path, default=None,
                    help="Falcon session keys (default: the state's key-cache, beside the root keys)")
    ap.add_argument('--seed', default='1')
    ap.add_argument('--no-certificates', action='store_true')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--prep-deadline', type=float, default=600.0,
                    help='seconds the preparation (keys, presigned grants) may take, else exit 4')
    ap.add_argument('--deadline', type=float, default=None,
                    help='seconds from the end of the preparation to the summary, else exit 4 (default: the 3 s '
                         'start, the phases, --drain and a margin: 60 s and a tenth of the phases)')
    args = ap.parse_args()
    signal.signal(signal.SIGALRM, on_alarm)
    signal.signal(signal.SIGTERM, on_term)
    DEADLINE.update(what='--prep-deadline', seconds=args.prep_deadline)
    signal.setitimer(signal.ITIMER_REAL, args.prep_deadline)
    try:
        return run(args)
    except Deadline as passed:
        print(json.dumps(dict(event='load-client-failed', why=str(passed))), flush=True)
        print(f'load_client.py: {passed}: stopped', file=sys.stderr, flush=True)
        return 4
    except WorkerFailed as failed:
        print(json.dumps(dict(event='load-client-failed', why=str(failed).splitlines()[0])), flush=True)
        print(f'load_client.py: {failed}', file=sys.stderr, flush=True)
        return 3
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def run(args):
    manifest = json.loads((args.term_dir / 'genesis/manifest.json').read_text())
    chain = bytes.fromhex(manifest.get(S.CHAIN_ID_FIELD) or manifest['genesis'])
    genesis = bytes.fromhex(manifest['genesis'])
    market = manifest['market']
    leader = ['127.0.0.1', json.loads((args.term_dir / 'run/public-0.json').read_text())['body_port']]
    hot, weights = None, None
    if not args.no_certificates:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        keys, weights = S.certificate_keys((args.term_dir / 'genesis/authority.bin').read_bytes(),
                                           manifest.get('accounts') or len(manifest['collateral']), genesis,
                                           F.Falcon(G.falcon_path()))
        hot = [k.public_bytes(Encoding.Raw, PublicFormat.Raw) for k in keys]
    first, end = (int(x) for x in args.accounts.split(':'))
    accounts = list(range(first, end))
    phases = []
    for spec in args.phase:
        parts = spec.split(':')
        phases.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3]) if len(parts) > 3 else 0.0,
                       float(parts[4]) if len(parts) > 4 else 0.0))
    grant_phase = any(p[3] for p in phases)
    replay = any(p[4] for p in phases)
    t_prep = time.monotonic()
    key_cache = None
    if args.session_scheme != 'ed25519':
        key_cache = args.key_cache or args.term_dir.parents[3] / 'key-cache'
        prepare_session_keys(args.session_scheme, accounts, key_cache, max(1, (os.cpu_count() or 8) // 2),
                             args.session)
    grants = {}
    if grant_phase or replay:
        grants = presign_grants(market, chain, accounts, args.grant_cache or args.term_dir.parents[3] / 'load-cache',
                                max(1, (os.cpu_count() or 8) // 2), args.session_scheme, key_cache, args.session)
    prep_s = time.monotonic() - t_prep
    makers = set(accounts[:args.makers])
    grant_from = first if args.grant_from is None else args.grant_from
    if args.out:
        args.out.with_suffix('.started').unlink(missing_ok=True)
    shuffled = accounts[:]
    random.Random(f'load-order/{args.seed}').shuffle(shuffled)   # grants land across the whole account range
    cfgs = []
    procs = args.procs
    run_s = sum(p[1] for p in phases)
    deadline = args.deadline if args.deadline is not None else 3.0 + run_s + args.drain + 60.0 + 0.1 * run_s
    DEADLINE.update(what='--deadline', seconds=round(deadline, 1))
    signal.setitimer(signal.ITIMER_REAL, deadline)      # the preparation's bound is spent: the run's now
    test_fail = {}
    if os.environ.get('LOAD_CLIENT_TEST_FAIL'):
        index, _, after = os.environ['LOAD_CLIENT_TEST_FAIL'].partition(':')
        test_fail[int(index)] = float(after or 1.0)
    start = time.monotonic() + 3.0
    for i in range(procs):
        mine = [a for a in shuffled if a % procs == i]
        granted = [a for a in mine if a < grant_from] if grant_phase else mine
        cfgs.append(dict(index=i, seed=args.seed, market=market, chain=chain, genesis=genesis, leader=leader,
                         hot_keys=hot, weights=weights, opened_at=manifest.get('executed') or 0,
                         makers=[a for a in mine if a in makers], takers=[a for a in mine if a not in makers],
                         grants=[(a, grants[a]) for a in mine if a >= grant_from] if grant_phase else [],
                         granted=granted, replays=[(a, grants[a][-1]) for a in granted] if replay else [],
                         scheme=args.session_scheme, key_cache=key_cache, session=args.session,
                         falcon_path=G.falcon_path() if args.session_scheme != 'ed25519' else None,
                         sockets=args.sockets,
                         phases=[(n, s, t / procs, g / procs, r / procs) for n, s, t, g, r in phases],
                         bad_share=args.bad_share, conflict_share=args.conflict_share,
                         resting_cap=args.resting_cap, probe_after=args.probe_after,
                         resend_after=args.resend_after, resends=args.resends, drain=args.drain, start=start,
                         max_range=args.max_range, test_fail=test_fail.get(i)))
    udp0 = udp_counters()
    ctx = mp.get_context('fork')
    out = ctx.Queue()
    workers = [ctx.Process(target=worker_main, args=(cfg, out, os.getpid())) for cfg in cfgs]
    try:
        for w in workers:
            w.start()
        if args.out:
            args.out.with_suffix('.started').write_text(str(time.time() + max(0.0, start - time.monotonic())) + '\n')
        results = collect(workers, out)
        for w in workers:
            w.join(10)
    finally:
        stop_workers(workers)       # none left when a worker failed, a deadline passed or a signal came
    udp1 = udp_counters()

    summary = dict(term_dir=str(args.term_dir), chain=chain.hex(), market=market, leader=leader, procs=procs,
                   sockets=args.sockets, clients=procs * args.sockets, accounts=[first, end], makers=args.makers,
                   session_scheme=args.session_scheme,
                   grant_presign_s=round(prep_s, 1), phases=[],
                   foreign=sum(r['foreign'] for r in results), reply_datagrams=sum(r['datagrams'] for r in results),
                   cert_datagrams=sum(r['cert_datagrams'] for r in results),
                   cert_refused=sum(r['cert_refused'] for r in results), probes=sum(r['probes'] for r in results),
                   send_errors=sum(r['send_errors'] for r in results),
                   udp={k: udp1.get(k, 0) - udp0.get(k, 0) for k in udp1})
    at = start
    for p, (name, seconds, trade_rate, grant_rate, replay_rate) in enumerate(phases):
        merged = dict(applied=[], grant=[], refused=[], cert=[])
        counts = {}
        applied_at = []
        by_kind, admissions = {}, {}
        sent = dict(trades=0, grants=0, replays=0)
        ranges = [min(r['phases'][p]['sent']['ranges'][0] for r in results),
                  max(r['phases'][p]['sent']['ranges'][1] for r in results)]
        stops = [r['phases'][p]['sent']['stopped'] for r in results if r['phases'][p]['sent']['stopped']]
        for r in results:
            ph = r['phases'][p]
            for k in merged:
                merged[k].extend(ph['lat'][k])
            for k, v in ph['counts'].items():
                if k == 'applied_at':
                    applied_at.extend(v)
                elif k == 'by_kind':
                    for kk, (s_, a_) in v.items():
                        x = by_kind.setdefault(kk, [0, 0])
                        x[0] += s_
                        x[1] += a_
                elif k == 'admissions':
                    for kk, n in v.items():
                        admissions[kk] = admissions.get(kk, 0) + n
                else:
                    counts[k] = counts.get(k, 0) + v
            for k in sent:
                sent[k] += ph['sent'][k]
        until = min([at + seconds] + stops)
        window = (at + args.warmup, until)
        in_window = sum(1 for t in applied_at if window[0] <= t < window[1])
        summary['phases'].append(dict(
            name=name, seconds=seconds, ran_s=round(until - at, 2), offered_trades_per_s=trade_rate,
            offered_grants_per_s=grant_rate, offered_replays_per_s=replay_rate, ranges=ranges, stopped_early=bool(stops),
            sent=sent, sent_per_s=round((sent['trades'] + sent['grants'] + sent['replays']) / max(0.001, until - at)),
            committed_per_s=round(in_window / (window[1] - window[0])) if window[1] > window[0] else None,
            counts=counts, by_kind=by_kind, admissions=admissions,
            latency_ms=dict(applied=percentiles(merged['applied']), grant=percentiles(merged['grant']),
                            refused=percentiles(merged['refused']), certificate=percentiles(merged['cert']))))
        at += seconds
    text = json.dumps(summary)
    print(text)
    if args.out:
        args.out.write_text(text + '\n')
    bad = any(ph['counts'].get('unanswered') for ph in summary['phases']) or summary['foreign']
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
