"""Gateway admission limits: per-term budgets kept below the chain's fixed-size per-term storage, and per-account caps on
tables every account shares: a second line beside the chain's own refusals at these sizes (no consensus or bundle
change here).

The budgets (each pool's size from the build the market runs, profiles/<--profile>.json, else the kernels' defaults):

- Falcon session keys (auth/falcon_scratch.cuh TC_FALCON_KEY_POOL, at most twice the session slots): an entry for every
  Falcon session the opening carries (revoked ones too) and for every Falcon GRANT_KEYED that installs;
- opened keys (auth/state.cuh TC_OPENED_KEY_POOL): an entry for every OPEN and OPEN_PAIR of the term;
- root changes (auth/state.cuh TC_ROOT_CHANGE_POOL): an entry for each (account, way) a ROOT_CHANGE writes;
- the Worm VM blob arena (worm/worm_vm_auth.cuh TC_WORM_VM_BLOB_BYTES), one a term: the carried bank's blobs at the
  opening, then every REGISTER image and UPDATE_WEIGHTS object a walk applies (`worm_blob_walks`: a discarded
  speculative walk's appends stay);
- the Worm VM state arena (auth.cuh TC_WORM_VM_STATE_BYTES): the carried worms' state, then every REGISTER's state,
  kept for the term after a RETIRE.

A client's request (the relay, POST /v1/l1/submit) that would take a budget past its limit is refused here and never
sent: HTTP 429 for a market-wide budget, 409 for the account's own. What a budget holds is counted from what the chain
applied (the replay: service_market.Authority.limits, WormVm.blob_ops; rebuilt from the term's opening and ledger after
a restart), the requests of the term in flight here, and a paired root's requests waiting in their backup contexts. Two
more caps keep one account from taking a shared table for everyone: the Worm VM upload staging (parts per owner) and
the session table (Ed25519 sessions per account). The gateway's own requests are counted, never refused.

A full budget that a term end resets (opens, root changes, worm blob and state arenas, registrations) asks for this
market's rollover (as POST /v1/l1/admin/rollover does), at most once every `rollover_every_s`; so does the worm blob
arena once the applied rows take it past `worm_rollover_bytes`. Both are logged (gateway-limit, gateway-limit-rollover).

These limits hold only for requests that come through this gateway: with open clients (TC_TERM_OPEN_CLIENTS=1) a client
that reaches the leader's API port directly passes none of them, so that port must be reachable from this host alone.

Every cap is a setting: L1SVC_GUARD_<NAME> (the names in `caps`); L1SVC_GUARD=0 refuses nothing (it still counts).
"""
import json
import os
from pathlib import Path
import struct
import time

import fixture as F
from service_wire import OPEN, WORM_CONTROL, WORM_REGISTER, WORM_UPLOAD_PART

HERE = Path(__file__).resolve().parent
AUTH = F.pad32('amoeba/tensor/auth/v1')
# The chain's sizes when the build names none (pinned/build.sh; the kernels' defaults).
FALCON_KEY_POOL, OPENED_KEY_POOL, ROOT_CHANGE_POOL = 4096, 4096, 2048
SESSION_SLOTS, ROOT_CHANGE_SLOTS = 64, 64          # TC_FALCON_SESSION_SLOTS, TC_ROOT_CHANGE_SLOTS without traffic sizes
WORM_BLOB_BYTES, WORM_STATE_BYTES = 32 << 20, 80 * 16384
WORM_STATE_MAX = 16384                             # coreb common.cuh tier_state_limit (tier 2)
WORM_HEADER, WORM_PAYLOAD_MAX = 152, 262144        # abi.rs WormHeader; coreb MAX_PAYLOAD (an image's code and weights)
OBJECT_IMAGE = 1
UPDATE_WEIGHTS = 2
HEADS_KEPT = 4096
# Budgets a term end resets: a full one asks for the market's rollover.
TERM_BUDGETS = ('opens', 'root-changes', 'worm-registers', 'worm-blob-arena', 'worm-state-arena')


class Refused(Exception):
    """A client's request over a limit: its HTTP status and body."""

    def __init__(self, status, limit, reason, used, cap, **more):
        super().__init__(reason)
        self.status, self.limit = status, limit
        self.body = dict(error=reason, code='gateway-limit', limit=limit, used=used, cap=cap, **more)


def pools(build):
    """The chain's pool sizes from a profile's build switches (kernel defaults for what it does not name), each capped
    at its logical slot count as the kernels cap it."""
    def num(name, default):
        return int(build.get(name) or default)
    sessions = num('TC_TRAFFIC_SESSIONS', SESSION_SLOTS)
    roots = num('TC_TRAFFIC_ROOTS', 0)
    opened = num('TC_OPENED_KEY_POOL', OPENED_KEY_POOL)
    return dict(falcon=min(num('TC_FALCON_KEY_POOL', FALCON_KEY_POOL), 2 * sessions),
                opened=min(opened, roots) if roots else opened,
                changed=min(num('TC_ROOT_CHANGE_POOL', ROOT_CHANGE_POOL), 2 * (roots or ROOT_CHANGE_SLOTS)),
                blob=num('TC_WORM_VM_BLOB_BYTES', WORM_BLOB_BYTES), state=num('TC_WORM_VM_STATE_BYTES', WORM_STATE_BYTES))


def caps(p, env=None):
    """The limits for pools `p`, each L1SVC_GUARD_<NAME> in the environment overriding its default. The pool budgets
    are never above their pool."""
    env = os.environ if env is None else env
    c = dict(
        falcon_pool=p['falcon'] * 3000 // 4096,        # Falcon key entries this term (carried sessions counted)
        falcon_sessions_per_account=8,                 # live Falcon sessions of one account (a passkey reuses its own)
        falcon_grants_per_account=8,                   # Falcon grants of one account this term (grant/revoke cycles)
        ed25519_sessions_per_account=64,               # live Ed25519 sessions of one account (one a browser)
        ed25519_grants_per_account=64,                 # Ed25519 grants of one account this term
        opens=p['opened'] * 3000 // 4096,              # OPENs and OPEN_PAIRs this term
        root_changes=p['changed'] * 1500 // 2048,      # ROOT_CHANGEs this term
        root_changes_per_account=1,                    # ROOT_CHANGEs of one account this term (2 take both ways)
        worm_blob_bytes=p['blob'] * 3 // 4,            # blob arena bytes this term, as charged below
        worm_blob_walks=2,                             # appends charged per REGISTER / UPDATE_WEIGHTS (speculation)
        worm_blob_ops_per_owner=4,                     # REGISTER + UPDATE_WEIGHTS of one owner this term
        worm_rollover_bytes=p['blob'] * 5 // 8,        # blob arena bytes this term that ask for the next term
        worm_state_bytes=p['state'] - 4 * WORM_STATE_MAX,   # state arena bytes this term
        worm_registers=40,                             # REGISTERs this term
        worm_parts_per_owner=400,                      # upload parts naming one owner this term (one largest image)
        rollover_every_s=600,                          # at most one rollover asked for in this long
    )
    for name in c:
        value = env.get('L1SVC_GUARD_' + name.upper())
        if value:
            c[name] = int(value)
    for name, pool in (('falcon_pool', 'falcon'), ('opens', 'opened'), ('root_changes', 'changed'),
                       ('worm_blob_bytes', 'blob'), ('worm_state_bytes', 'state')):
        c[name] = min(c[name], p[pool])
    return c


def classify(request):
    """(what, account, extra) of a request a limit counts, else None. `extra`: a head part's (request id, object,
    length, state length or None); a REGISTER's or UPDATE_WEIGHTS's head id."""
    if len(request) < F.HEADER_BYTES + 1 or request[:32] != AUTH:
        return None
    kind, _, account = struct.unpack_from('<III', request, 64)
    body = F.HEADER_BYTES
    if kind == F.GRANT:
        return 'ed25519-grant', account, None
    if kind == F.GRANT_KEYED:
        return ('falcon-grant' if request[body] == F.SCHEME_FALCON else 'ed25519-grant'), account, None
    if kind in (OPEN, F.OPEN_PAIR):
        return 'open', account, None
    if kind == F.ROOT_CHANGE:
        return 'root-change', account, None
    if kind == WORM_UPLOAD_PART:
        nonce, session, body_len = struct.unpack_from('<QQI', request, 80)
        head = None
        if nonce == 0:
            at = body + 32
            state = (struct.unpack_from('<I', request, at + 132)[0]
                     if session >> 32 == OBJECT_IMAGE and len(request) >= at + WORM_HEADER else None)
            head = (F.request_id(request[:body + body_len]), session >> 32, session & 0xffffffff, state)
        return 'worm-part', account, head
    if kind == WORM_REGISTER and len(request) >= body + 32:
        return 'worm-register', account, bytes(request[body:body + 32])
    if kind == WORM_CONTROL and len(request) >= body + 48 and request[body] == UPDATE_WEIGHTS:
        return 'worm-weights', account, bytes(request[body + 16:body + 48])
    return None


def align8(n):
    return (n + 7) & ~7


def profile_build(c):
    """The build switches of the profile this market runs under (service.py --profile; a spot market its -spot one, a
    unified chain its -unified one)."""
    name = getattr(c.hub, 'profile', None)
    kind = '-unified' if getattr(c, 'unified', False) else '-spot' if getattr(c, 'spot', False) else None
    for candidate in ([f'{name}{kind}'] if name and kind else []) + ([name] if name else []):
        path = HERE / 'profiles' / f'{candidate}.json'
        if path.exists():
            return json.loads(path.read_text()).get('build') or {}
    return {}


def chain_of(c):
    """The chain whose budgets a market takes: a unified chain's LISTed section (service_unified.SectionChain) takes
    its chain's (the key pools are the chain's), any other market its own."""
    return c.__dict__['chain'] if getattr(c, 'unified', False) and 'chain' in c.__dict__ else c


def guard_of(c):
    """The market's guard (its chain's: chain_of), made on first use. Hub lock held."""
    c = chain_of(c)
    g = c.__dict__.get('guard')
    if g is None:
        g = c.__dict__['guard'] = Guard(pools(profile_build(c)))
        c.log('gateway-limits', on=g.on, caps=g.caps, pools=g.pools)
    return g


class Guard:
    def __init__(self, pool_sizes, env=None):
        env = os.environ if env is None else env
        self.pools = pool_sizes
        self.caps = caps(pool_sizes, env)
        self.on = env.get('L1SVC_GUARD', '1') != '0'
        self.term = None
        self.rollover_at = None     # when this guard last asked for the market's rollover (monotonic)
        self.rollovers = 0
        self.bind(None)

    def bind(self, term):
        """This term's in-flight requests, relayed heads, refusals and opening; a new term starts them over."""
        if term is self.term and hasattr(self, 'inflight'):
            return
        self.term = term
        self.inflight = {}          # identity -> (Pending, what, account, extra)
        self.heads = {}             # a head part this gateway relayed: request id -> (object, length, state length)
        self.refused = {}           # limit -> count
        self.opening = None         # (blob bytes, state bytes) the term's carried bank takes when it opens

    # -- counting --
    def worm_opening(self, term):
        """What the term's carried v2 bank (the manifest's `worm_vm`) takes of the arenas when the term opens: its
        section's size bounds the blobs (with the static check's scratch), its worms' state lengths the state (the
        section's size when it cannot be read)."""
        if self.opening is None:
            section = term.manifest.get('worm_vm')
            blob = state = 0
            if section:
                size = len(section) // 2
                blob, state = size * 3 // 2, size
                try:
                    import worm_vm_section as WVS       # pinned/bundle/driver
                    state = sum(w['state_len'] for w in
                                WVS.decode(bytes.fromhex(section), term.manifest.get('market'))['parsed']['worms'])
                except Exception:      # noqa: BLE001 (an unreadable section: its size stands for its state)
                    pass
            self.opening = (blob, state)
        return self.opening

    def charge(self, what, length):
        """Arena bytes an applied REGISTER ('register') or UPDATE_WEIGHTS ('weights') keeps, per walk times the
        walks; a length this gateway does not know is the largest."""
        if length is None:
            length = WORM_HEADER + WORM_PAYLOAD_MAX if what == 'register' else 32 + WORM_PAYLOAD_MAX
        return self.caps['worm_blob_walks'] * (align8(length) + 8)

    @staticmethod
    def scratch(length):
        """The verifier's scratch a REGISTER needs past its image (bank.cuh register_worm), never kept."""
        return 4 * ((WORM_HEADER + WORM_PAYLOAD_MAX if length is None else length) // 8 + 1) + 8

    def head_of(self, vm, head):
        """(object length, state length) of the object head part `head` names, as far as this gateway knows it."""
        if vm is not None and head in vm.head_len:
            header = vm.heads.get(head)
            return vm.head_len[head][1], struct.unpack_from('<I', header, 132)[0] if header is not None else None
        known = self.heads.get(head)
        return (known[1], known[2]) if known else (None, None)

    def usage(self, term):
        """What each budget holds now: applied (the replay), in flight here, waiting in a backup context."""
        a = term.market.authority
        vm = term.market.worm_vm
        for identity, e in list(self.inflight.items()):
            pend = e[0]
            if pend.done.is_set() and pend.reply is not None and not pend.dropped:
                del self.inflight[identity]      # answered: applied (the replay holds it) or refused (nothing taken)
        rows = [e[1:] for e in self.inflight.values()]
        rows += [r for r in (classify(ctx['signed']) for bucket in a.backup.values() for ctx in bucket) if r]
        u = dict(pending={}, totals={}, open_slots=set(),
                 falcon=a.limits['falcon_carried'] + a.limits['falcon_installed'], opens=a.limits['opens'],
                 root_changes=a.limits['root_changes'], registers=0, ops={},
                 parts=dict(vm.owner_parts) if vm is not None else {})
        blob, state = self.worm_opening(term)
        applied_blob = 0
        for what, owner, length, state_len in (vm.blob_ops if vm is not None else ()):
            applied_blob += self.charge(what, length)
            u['ops'][owner] = u['ops'].get(owner, 0) + 1
            if what == 'register':
                state += WORM_STATE_MAX if state_len is None else state_len
                u['registers'] += 1
        blob += applied_blob
        for what, account, extra in rows:
            u['pending'][(what, account)] = u['pending'].get((what, account), 0) + 1
            u['totals'][what] = u['totals'].get(what, 0) + 1
            if what == 'open' and account not in a.opened_init:
                u['open_slots'].add(account)
            elif what in ('worm-register', 'worm-weights'):
                length, state_len = self.head_of(vm, extra)
                blob += self.charge('register' if what == 'worm-register' else 'weights', length)
                u['ops'][account] = u['ops'].get(account, 0) + 1
                if what == 'worm-register':
                    state += WORM_STATE_MAX if state_len is None else state_len
                    u['registers'] += 1
            elif what == 'worm-part':
                u['parts'][account] = u['parts'].get(account, 0) + 1
        u.update(blob=blob, state=state, applied_blob=applied_blob)
        return u

    # -- admission --
    def check(self, term, what, account, extra):
        """None, or the Refused for a client's request `what` of `account`."""
        a, cap = term.market.authority, self.caps
        u = self.usage(term)
        mine = u['pending'].get((what, account), 0)
        live = a.live.get(account, [0, 0])
        grants = a.term_grants.get(account, [0, 0])

        def over(used, limit, status, name, reason):
            return Refused(status, name, reason, used, cap[limit], account=account) if used >= cap[limit] else None

        if what == 'falcon-grant':
            return (over(u['falcon'] + u['totals'].get(what, 0), 'falcon_pool', 429, 'falcon-session-pool',
                         'this market takes no more Falcon sessions this term; try again after the next term')
                    or over(live[1] + mine, 'falcon_sessions_per_account', 409, 'falcon-sessions-per-account',
                            "this account holds its most live Falcon sessions: use one, or revoke one first")
                    or over(grants[1] + mine, 'falcon_grants_per_account', 429, 'falcon-grants-per-account',
                            'this account granted its most Falcon sessions this term; try again after the next term'))
        if what == 'ed25519-grant':
            return (over(live[0] + mine, 'ed25519_sessions_per_account', 409, 'ed25519-sessions-per-account',
                         'this account holds its most live sessions: revoke one first')
                    or over(grants[0] + mine, 'ed25519_grants_per_account', 429, 'ed25519-grants-per-account',
                            'this account granted its most sessions this term; try again after the next term'))
        if what == 'open':
            if account in a.opened_init or account in u['open_slots']:
                return None          # no new entry: the chain refuses a second OPEN of the slot
            return over(u['opens'] + len(u['open_slots']), 'opens', 429, 'opens',
                        'this market opens no more accounts this term; try again after the next term')
        if what == 'root-change':
            return (over(a.term_changes.get(account, 0) + mine, 'root_changes_per_account', 409,
                         'root-changes-per-account', 'this account already changed its root this term; '
                         'try again after the next term')
                    or over(u['root_changes'] + u['totals'].get(what, 0), 'root_changes', 429, 'root-changes',
                            'this market takes no more root changes this term; try again after the next term'))
        if what == 'worm-part':
            return over(u['parts'].get(account, 0), 'worm_parts_per_owner', 429, 'worm-parts-per-owner',
                        "this owner's upload parts this term are at their limit; try again after the next term")
        if what in ('worm-register', 'worm-weights'):
            vm = term.market.worm_vm
            length, state_len = self.head_of(vm, extra)
            register = what == 'worm-register'
            need = self.charge('register' if register else 'weights', length) + (self.scratch(length) if register else 0)
            refusal = over(u['ops'].get(account, 0), 'worm_blob_ops_per_owner', 429, 'worm-blob-ops-per-owner',
                           "this owner's worm registrations and weight updates this term are at their limit")
            if refusal is None and register:
                refusal = over(u['registers'], 'worm_registers', 429, 'worm-registers',
                               'this market registers no more worms this term; try again after the next term')
            if refusal is None and u['blob'] + need > cap['worm_blob_bytes']:
                refusal = Refused(429, 'worm-blob-arena', "this market's worm code storage is full for this term; "
                                  'try again after the next term', u['blob'], cap['worm_blob_bytes'], account=account)
            state_need = WORM_STATE_MAX if state_len is None else state_len
            if refusal is None and register and u['state'] + state_need > cap['worm_state_bytes']:
                refusal = Refused(429, 'worm-state-arena', "this market's worm state storage is full for this term; "
                                  'try again after the next term', u['state'], cap['worm_state_bytes'], account=account)
            return refusal
        return None

    def admit(self, c, pend, client):
        """A request on its way to the leader (ChainLink._submit, hub lock held): counted in flight; a client's
        (`client`) refused first when it would take a budget past its limit (Refused). A fault here never stops
        the gateway's own requests (logged); a client's request then fails (the relay's 500)."""
        try:
            self.admit_locked(c, pend, client)
        except Refused:
            raise
        except Exception as error:      # noqa: BLE001
            c.log('gateway-limit-error', error=repr(error), client=client)
            if client:
                raise

    def admit_locked(self, c, pend, client):
        term = c.term
        if term is None:
            return
        e = classify(pend.request)
        if e is None:
            return
        self.bind(term)
        what, account, extra = e
        if client and self.on:
            refusal = self.check(term, what, account, extra)
            if refusal is not None:
                self.refused[refusal.limit] = self.refused.get(refusal.limit, 0) + 1
                c.log('gateway-limit', limit=refusal.limit, account=account, used=refusal.body['used'],
                      cap=refusal.body['cap'], term=term.number)
                if refusal.limit in TERM_BUDGETS:
                    self.want_rollover(c, term, refusal.limit, refusal.body['used'])
                raise refusal
        self.inflight[pend.identity] = (pend, what, account, extra)
        if what == 'worm-part' and extra is not None:
            self.heads[extra[0]] = extra[1:]
            while len(self.heads) > HEADS_KEPT:
                self.heads.pop(next(iter(self.heads)))

    # -- the next term --
    def want_rollover(self, c, term, why, used):
        """Ask for the market's rollover (the admin route's rollover_wanted), at most once every rollover_every_s."""
        now = time.monotonic()
        if not self.on or (self.rollover_at is not None and now - self.rollover_at < self.caps['rollover_every_s']):
            return False
        self.rollover_at = now
        self.rollovers += 1
        c.log('gateway-limit-rollover', why=why, used=used, term=term.number)
        c.rollover_wanted.set()
        return True

    def after_worm_row(self, c, term):
        """An applied REGISTER or CONTROL (ChainLink.commit, hub lock held): past worm_rollover_bytes of blob arena
        this term (applied rows' only, with the opening), the next term is asked for."""
        self.bind(term)
        vm = term.market.worm_vm
        if vm is None or not vm.blob_ops:
            return False
        used = self.worm_opening(term)[0] + sum(self.charge(what, length) for what, _, length, _ in vm.blob_ops)
        if used >= self.caps['worm_rollover_bytes']:
            return self.want_rollover(c, term, 'worm-blob-bytes', used)
        return False

    def view(self, c):
        """GET /v1/l1/status markets[] `gatewayLimits`: each budget's use and cap (market-wide numbers only; a unified
        chain's section shows its chain's)."""
        c = chain_of(c)
        with c.hub.lock:
            term = c.term
            return self.view_locked(term) if term is not None else None

    def view_locked(self, term):
        self.bind(term)
        u = self.usage(term)
        cap = self.caps
        return {"on": self.on,
                "falconSessionPool": {"used": u['falcon'] + u['totals'].get('falcon-grant', 0), "cap": cap['falcon_pool'],
                                      "chainPool": self.pools['falcon']},
                "opens": {"used": u['opens'] + len(u['open_slots']), "cap": cap['opens'], "chainPool": self.pools['opened']},
                "rootChanges": {"used": u['root_changes'] + u['totals'].get('root-change', 0), "cap": cap['root_changes'],
                                "chainPool": self.pools['changed']},
                "wormBlobBytes": {"used": u['blob'], "cap": cap['worm_blob_bytes'], "chainPool": self.pools['blob'],
                                  "rolloverAt": cap['worm_rollover_bytes']},
                "wormStateBytes": {"used": u['state'], "cap": cap['worm_state_bytes'], "chainPool": self.pools['state']},
                "wormRegisters": {"used": u['registers'], "cap": cap['worm_registers']},
                "refused": dict(self.refused), "rolloversAsked": self.rollovers}
