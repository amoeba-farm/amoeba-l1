"""One market's gateway side, the first half of service.Chain's methods (service.py composes Chain from ChainLink and
ChainTerms): the gateway's own keys and requests (legacy signing only), the datagram link to the market's leader
(send, receiver, on_datagram), the per-range reply ring, result certificates and row proofs (on_certificate,
on_proof), committing and replaying replies in chain position order (commit), repair (repairer) and submit.

The methods are Chain's, moved here unchanged: they run with `self` a service.Chain.
"""
import collections
import hashlib
import heapq
import itertools
import json
import os
import random
import re
import socket
import struct
import threading
import time
import traceback

from service_wire import (
    ALREADY_EXECUTED, APPLIED, BUSY, BUSY_RETRY_S, BUSY_TAG, cash_signed, CERT_TAG, chain_outcome, COMPACT_HEADER,
    COMPACT_REPLY_TAG, COMPACT_ROW, FRAME_HEADER, KEY_PART, OP_DEPOSIT, OP_WITHDRAW, OPEN, OPEN_REFUSED_NOT_TAKEN,
    ORPHAN_KEEP_S, OUTCOME_FIELDS, OVERTAKEN_S, PENDING_KEYS, REPAIR_AFTER_S, repair_probe, REPLY_ROWS,
    REPLY_WAIT_S, RESEND_AFTER_S, RESENDS, resendable, RETRY, RING_KEEP_RANGES, RING_KEEP_S, RING_PRUNE_PLACED,
    ROLLOVER_MARGIN,
    submission, trade_signed, UNPLACED_RANGES, UNPLACED_S, verify_certificate, leader_row_record, LEADER_ROW_WHAT,
    WORM_REFUSED, WORM_VM_KINDS, WORM_VM_LEADER_KINDS
)
from service_market import Pending, WormVm
from service_guard import guard_of
import fixture as F
import genesis as G
import bridge_validators as BV  # pinned/bundle/driver: the bridge run by the validators
import bridge as B  # this folder: the bridge; its state files' save_json
import row_proofs as RP  # this folder: a reply row against its range's certified receipt root

# The rows the replay applied, kept per term by position for a late second reply of the same row (commit): at most this
# many, oldest out.
APPLIED_KEEP = 4096
HEAL_RETRY_S = 5.0          # the replay heal's tries (heal_check): a newer certified checkpoint comes every second or so
EVENT_LEAVES_KEEP = 4096     # proven rows' event leaves kept for the next TICK's parent (worm_replay_check)



def due_resends(pending, now):
    """The requests without any reply the repairer sends again (RESEND_AFTER_S, at most RESENDS times): never a grant or
    a worm row, and a KEY part only when it was never sent (resendable: the card applies a copy again)."""
    return [q for q in pending.values() if q.reply is None and q.what not in (
                'grant', 'worm-place', 'worm-vote', *LEADER_ROW_WHAT.values())
            and now - q.sent > RESEND_AFTER_S and q.attempts <= RESENDS
            and (resendable(q.request) or not q.attempts)]

class ChainLink:
    """service.Chain's keys, requests and gateway link (the module docstring)."""

    def log(self, event_name, **fields):
        self.hub.log(event_name, market=self.symbol, **fields)

    def opened_key(self, account):
        """The Falcon key an OPEN installed in `account` on this chain (this term's, or an earlier term's, carried as
        a genesis root), else the one any market bound it to, else None."""
        a = self.term.market.authority if self.term else None
        if a is not None and (account in a.opened_init or account in a.opened or account in a.genesis_opened):
            return a.opened_init.get(account) or a.opened.get(account) or a.genesis_opened[account]
        return self.genesis_key(account) if getattr(self.hub, 'shared', None) else self.hub.opened.get(account)

    def genesis_key(self, account):
        """The slot's Falcon key in this term's genesis (a recipe root, or an earlier term's OPEN or ROOT_CHANGE carried
        into it), else None (a keyless slot, or no term)."""
        term = self.term
        if term is None:
            return None
        keys = getattr(term, 'genesis_root_keys', None)
        if keys is None:
            authority = (term.run_dir.parent / 'genesis' / 'authority.bin').read_bytes()
            markets = struct.unpack_from('<I', authority, 72)[0]
            keys = term.genesis_root_keys = (authority, 76 + 4 * markets)
        authority, at = keys
        key = authority[at + account * F.FALCON_PUBLIC:at + (account + 1) * F.FALCON_PUBLIC]
        return bytes(key) if len(key) == F.FALCON_PUBLIC and any(key) else None

    def root_key(self, account):
        """The account's Falcon root key now, the one its root signatures verify with: a ROOT_CHANGE's or an OPEN's of
        this term, else its genesis key, else the one any market bound it to, else None. (Its bridge recipient is not
        this key's after a ROOT_CHANGE: bridge_recipient.)"""
        a = self.term.market.authority if self.term else None
        moved = a.root_public(account) if a is not None else None
        return moved or self.genesis_key(account) or (None if getattr(self.hub,'shared',None) else self.hub.opened.get(account))

    def bridge_recipient(self, account):
        """The account's immutable 32-byte bridge recipient (docs/keys-and-identity.md; core_b_live_sink.cu
        bridge_recipient_of): carried from an earlier term's ROOT_CHANGE, else its first key's: the key an OPEN
        installed this term (opened_init, kept through a ROOT_CHANGE), else its genesis key, else the one any market
        bound it to. None: no key known."""
        term = self.term
        if term is None:
            return None
        pinned = (term.manifest.get('bridge_recipients') or {}).get(str(account))
        if pinned:
            return bytes.fromhex(pinned)
        a = term.market.authority
        first = a.opened_init.get(account) or self.genesis_key(account)
        if first is None and not getattr(self.hub, 'shared', None):
            first = self.hub.opened.get(account)
        if first is None:
            first = self.funding.get(account)      # a keyless slot an opening deposit funded: that key's
        return BV.recipient(term.chain, first) if first is not None else None

    def first_key_is(self, account, public):
        """Whether `public` is `account`'s first key on this chain: the one its immutable bridge recipient names (an
        OPEN's here, else its genesis key, kept through a ROOT_CHANGE; a slot keyless here: the one any market bound it
        to). A stake id is a first key (credit_gateway.account_key); only a chain where it is the slot's first key may
        authorize for that id (security finding 20). False between terms.

        A pinned recipient names the chain id it was pinned under: a ROOT_CHANGE's, the chain's then; a re-anchor's
        (service_market.reanchor_recipients), the OLD chain's. So a re-anchored chain's slots (production's RAMX and
        NANDX since 8 December) match only under one of the ids this market ran under (past_chain_ids), never under
        the running term's: checking that one alone refused every stake route of theirs."""
        term = self.term
        first = self.bridge_recipient(account) if term is not None and public is not None else None
        if first is None:
            return False
        if first == BV.recipient(term.chain, public):
            return True
        # A key kept with this very recipient (first-keys.json: kept only once checked, at its OPEN or ROOT_CHANGE
        # commit or by first_key) is the slot's first key: the chain id its pin names may have been archived since.
        if self.first_keys().get(account) == (public, first):
            return True
        if not (term.manifest.get('bridge_recipients') or {}).get(str(account)):
            return False
        return any(first == BV.recipient(chain, public) for chain in self.past_chain_ids() if chain != term.chain)

    def past_chain_ids(self):
        """Every chain id this market's terms ran under (a re-anchor gives the chain a new one), read from its term
        folders: each term's bridge-config.json chainId, else its genesis manifest's chain_id (the head of the file;
        manifests are megabytes), else its genesis id, and every id chain-ids.json kept: the archive (archive_terms.sh)
        deletes old term folders, and a pin made under a chain id only they named would match nothing again (19 December:
        a staker's exit refused). Kept; read again when the running term's id is new."""
        held = self.__dict__.get('_past_chain_ids')
        term = self.term
        if held is not None and (term is None or term.chain in held):
            return held
        held = set()
        root = getattr(self, 'root', None)
        ledger = root / 'chain-ids.json' if root is not None else None
        try:
            kept = {bytes.fromhex(c) for c in json.loads(ledger.read_text())} if ledger is not None else set()
        except (OSError, ValueError, TypeError):
            kept = set()
        held |= kept
        for directory in (sorted((root / 'terms').glob('[0-9]*')) if root is not None else ()):
            try:
                held.add(bytes.fromhex(json.loads((directory / 'bridge-config.json').read_text())['chainId']))
                continue
            except (OSError, ValueError, KeyError, TypeError):
                pass
            try:
                with open(directory / 'genesis' / 'manifest.json', 'rb') as f:
                    head = f.read(4096)
            except OSError:
                continue
            found = re.search(rb'"chain_id": "([0-9a-f]{64})"', head) or re.search(rb'"genesis": "([0-9a-f]{64})"', head)
            if found:
                held.add(bytes.fromhex(found.group(1).decode()))
        if term is not None:
            held.add(term.chain)
        if ledger is not None and held != kept:
            B.save_json(ledger, sorted(c.hex() for c in held))
        self.__dict__['_past_chain_ids'] = held
        return held

    def first_keys(self):
        """The slots' first keys on this chain as kept in first-keys.json: {account: (key, its bridge recipient)}."""
        held = self.__dict__.get('_first_keys')
        if held is None:
            root = getattr(self, 'root', None)
            raw = B.load_state(root / 'first-keys.json', {}) if root is not None else {}
            held = self.__dict__['_first_keys'] = {int(a): (bytes.fromhex(v['key']), bytes.fromhex(v['recipient']))
                                                   for a, v in raw.items()}
        return held

    def first_key(self, account):
        """Slot `account`'s first key on this chain, or None: the key its immutable bridge recipient names (its first
        OPEN's here, else its genesis key), kept through a ROOT_CHANGE and every later term. With shared USDC a stake id
        is this key's (credit_gateway.account_key): each market hands out its own slots, so a slot number names
        different owners on different markets and only the market's own first key is its owner's.

        Found among what may hold it (this term's OPEN, the genesis key, an opening deposit's key, the key any market
        bound the slot to before shared USDC: hub.opened), each checked against the slot's recipient (first_key_is),
        and then kept with that recipient in first-keys.json (beside the market's terms: a market started afresh
        moves it aside with them), since after a ROOT_CHANGE the next term's genesis names only the changed key. A kept
        key counts while its recipient is still the slot's; between terms (nothing to check against) as kept."""
        held = self.first_keys().get(account)
        term = self.term
        if term is None:
            return held[0] if held else None
        recipient = self.bridge_recipient(account)
        if recipient is None:
            return None
        if held is not None and held[1] == recipient:
            return held[0]
        a = term.market.authority
        candidates = (a.opened_init.get(account), self.genesis_key(account), getattr(self, 'funding', {}).get(account),
                      getattr(self.hub, 'opened', {}).get(account))
        key = next((k for k in candidates if k is not None and self.first_key_is(account, k)), None)
        if key is not None and a.keyed(account):
            self.keep_first_key(account, key, recipient)
        return key

    def keep_first_key(self, account, key, recipient):
        """Keeps `key` as slot `account`'s first key (first-keys.json, synced), once."""
        with self.hub.lock:
            held = self.first_keys()
            if held.get(account) == (key, recipient):
                return
            held[account] = (key, recipient)
            if getattr(self, 'root', None) is not None:
                B.save_json(self.root / 'first-keys.json',
                            {str(a): dict(key=k.hex(), recipient=r.hex()) for a, (k, r) in sorted(held.items())})
        self.log('first-key-kept', account=account, root=hashlib.sha256(key).hexdigest()[:16])

    def remember_first_key(self, account):
        """At a committed OPEN or ROOT_CHANGE (Chain.commit): the slot's first key kept while this term still names
        it. Never fails the commit."""
        try:
            self.first_key(account)
        except Exception as error:      # noqa: BLE001
            self.log('first-key-error', account=account, error=repr(error)[:300])

    def fund(self, account, public):
        """An opening deposit credited keyless slot `account` for the key `public` (Authority.fund): kept, and the
        key's root named to its slot (Hub.reserve), so free-account hands the key that slot for its OPEN."""
        if self.funding.get(account) != public:
            self.funding[account] = public
            B.save_json(self.root / 'funding.json', {str(a): k.hex() for a, k in self.funding.items()})
            if self.term is not None:
                self.term.__dict__.pop('shared_authorities', None)      # the slot has a recipient now
        self.hub.reserve(account, public)

    # -- keys and requests (the gateway's TEST keys: legacy signing only) --
    def key_of(self, account, session=G.SESSION, scheme='ed25519'):
        """The gateway's TEST key (fixture.SessionKey) of the account's session `session` in `scheme`: Ed25519 from
        session_seed, or the Falcon-512 key derived from it (kept in the key cache; a market whose genesis deprecates
        Ed25519 grants only Falcon sessions)."""
        if (account, session, scheme) not in self.keys:
            with self.falcon_lock:
                falcon = self.shared_falcon() if scheme == 'falcon' else None
                self.keys[(account, session, scheme)] = F.session_key(scheme, G.session_seed(account, session), session,
                                                                      falcon, self.key_cache)
        return self.keys[(account, session, scheme)]

    def session_scheme(self):
        """The scheme of the sessions this gateway grants: Falcon when the market deprecates Ed25519
        (docs/keys-and-identity.md), else Ed25519 as before."""
        a = self.term.market.authority if self.term else None
        return 'falcon' if a is not None and a.deprecated >> F.SCHEME_ED25519 & 1 else 'ed25519'

    @staticmethod
    def scheme_of(v):
        return 'falcon' if v.get('scheme') == F.SCHEME_FALCON else 'ed25519'

    def gateway_session(self, account):
        """The id of the account's active session whose key is the gateway's TEST key for it (granted at that root
        nonce), carried from an earlier term or granted in this one; None when it has none (always for a slot that
        opens on the chain: its keys are its owner's)."""
        if G.KEYLESS_FROM is not None and account >= G.KEYLESS_FROM:
            return None
        authority = self.term.market.authority
        for v in authority.sessions:
            if v['account'] == account and v['active']:
                if authority.deprecated >> F.SCHEMES[self.scheme_of(v)] & 1:
                    continue           # a session of a deprecated scheme signs nothing any more: a new grant replaces it
                if self.key_of(account, v['id'], self.scheme_of(v)).field.hex() == v['key']:
                    return v['id']
        return None

    def trade(self, account, op, side, price, qty, target=0, pad=0):
        """A trade on the account's gateway session; its nonce continues the session's carried window."""
        session = self.gateway_session(account)
        session = G.SESSION if session is None else session
        nonce = self.nonces.get(account)
        if nonce is None:
            v = self.term.market.authority.find(account, session)
            nonce = v['top'] if v else 0
        self.nonces[account] = nonce + 1
        signed = trade_signed(self.market_id, self.term.chain, account, session, nonce, op, side, price, qty, target, pad)
        v = self.term.market.authority.find(account, session)
        return F.finish(signed, self.key_of(account, session, self.scheme_of(v or {})).sign(signed))

    def shared_falcon(self):
        """The Falcon reference library (one instance a chain; callers hold falcon_lock to sign)."""
        if self.falcon is None:
            self.falcon = F.Falcon(G.falcon_path())
        return self.falcon

    def root_sign(self, account, message):
        with self.falcon_lock:
            if self.falcon is None:
                self.falcon = F.Falcon(G.falcon_path())
            if account not in self.roots:
                self.roots[account] = (self.key_cache / f'root-{account:05}.key').read_bytes()
            return self.falcon.sign(self.roots[account], message)

    def root_nonce(self, account):
        """The account's next root nonce: its carried cursor as this term's committed requests left it, plus its
        root-signed requests in flight (grants and cash requests)."""
        in_flight = sum(1 for q in self.pending.values() if q.account == account and q.reply is None
                        and (q.what.startswith('cash') or q.what == 'session'))
        return self.term.market.authority.cursor(account)[0] + in_flight

    def grant(self, account):
        """A session grant for the account at its next root nonce (the session id), signed by its root: the requests in
        order (one GRANT; with Ed25519 deprecated, a Falcon session's two KEY parts, then its GRANT_KEYED)."""
        nonce = self.root_nonce(account)
        key = self.key_of(account, nonce, self.session_scheme())
        return F.session_grant(self.term.chain, account, nonce, key, lambda m: self.root_sign(account, m),
                               self.market_id)

    def in_use(self, opening=None):
        """Accounts in use: the claimed ones, the bridge's, and any whose opening state is not the starting
        allocation (a position, counters, a resting order). The next term's bootstrap grants those of them with no
        carried session (corpus_for)."""
        with self.hub.lock:
            out = set(self.hub.accounts.values())
            if self.hub.bridge:
                out |= {int(a) for a in self.hub.bridge.state['accounts']}
        if opening:
            zeros = [0] * G.ACCOUNTS
            rows = zip(opening.get('net') or zeros, opening['collateral'], opening.get('sent') or zeros,
                       opening.get('received') or zeros)
            out |= {a for a, (net, collateral, sent, received) in enumerate(rows)
                    if net or sent or received or collateral != self.allocation}
            out |= {r['account'] for r in opening.get('resting', [])}
            spot = opening.get('spot') or {}
            out |= {a for a, row in enumerate(zip(*(spot.get(k) or () for k in ('base', 'baseReceived', 'baseSent'))))
                    if any(row)}
        return sorted(a for a in out if 0 <= a < G.ACCOUNTS)

    def ensure_session(self, account):
        """Before an account's request: its session grant, when it has no gateway session yet (none carried from an
        earlier term, none granted by this term's bootstrap). Returns once the grant committed. A carried session
        needs no grant (docs/runtime.md)."""
        with self.hub.lock:
            term = self.term
            if term is None or account is None or self.gateway_session(account) is not None or (
                    G.KEYLESS_FROM is not None and account >= G.KEYLESS_FROM):
                return
            event = term.granting.get(account)
            mine = event is None
            if mine:
                event = term.granting[account] = threading.Event()
        if not mine:
            event.wait(REPLY_WAIT_S * 2)
            return
        try:
            *parts, request = self.grant(account)
            for part in parts:                 # a Falcon session's KEY parts first, each answered
                self._submit(None, part, 'key', REPLY_WAIT_S * 2)
            pend = self._submit(account, request, 'session', REPLY_WAIT_S * 2)
            if pend.reply and pend.reply['admission'] == APPLIED:
                self.log('session-granted', account=account, position=pend.reply['position'])
        finally:
            with self.hub.lock:
                term.granting.pop(account, None)
            event.set()

    def cash(self, account, kind, amount, destination=None, asset=0):
        """A root-signed deposit (`amount` = the account's total moved into this market) or withdraw (to the
        32-byte `destination` it commits to, or to cash). Its root nonce continues the account's carried cursor
        (root_nonce). `asset`: a spot market's (its side: 0 USDC, 1 AMBA); a futures market's is 0."""
        nonce = self.root_nonce(account)
        signed = cash_signed(self.market_id, self.term.chain, account, nonce,
                             OP_DEPOSIT if kind == 'deposit' else OP_WITHDRAW, amount, destination, asset)
        return F.finish(signed, self.root_sign(account, signed))

    def worm_stake(self, account, op, amount):
        """TEST (--legacy-signing: the gateway holds the roots): a root-signed CASH 15 STAKE or 16 UNSTAKE of `amount`
        AMBA (side 1) on a unified chain with the engine's worm (docs/worm.md 6.8)."""
        nonce = self.root_nonce(account)
        signed = cash_signed(self.market_id, self.term.chain, account, nonce, op, amount, None, 1)
        return F.finish(signed, self.root_sign(account, signed))

    def move(self, account, dest, amount, asset=0, tag=0, market=None):
        """A root-signed MOVE (a unified chain's CASH op 14) of `amount` of `asset` to slot `dest` (open tag `tag`), in
        the section `market` names (the chain's own by default: a row op, the section only takes the position)."""
        from service_wire import move_signed
        nonce = self.root_nonce(account)
        signed = move_signed(self.market_id if market is None else market, self.term.chain, account, nonce, dest, amount,
                             asset, tag)
        return F.finish(signed, self.root_sign(account, signed))

    def counters(self, account, asset='USDC'):
        """(received, sent) of the account's `asset` in this market: the open term's replay, else the last term's end
        (USDC only: a spot market's AMBA counters come from its open term)."""
        if self.term:
            return self.term.market.counters(account, asset)
        if asset != 'USDC':
            return 0, 0
        if self.last_counters:
            return self.last_counters[0][account], self.last_counters[1][account]
        return 0, 0

    def amba_counters(self, account):
        """(received, sent) of the account's bridged AMBA in this market's worm VM v2 bank (bank.cuh amba[owner]: worm
        stake from bridged AMBA, docs/worm.md): what kind-23 WORM_FUNDs credited and FUNDS_OUT
        sent back, as the replies show the bank (service_market.WormVm `amba`: owner -> {received, sent}). (0, 0) for
        none, a market with no v2 bank, or between terms."""
        if self.term is not None and getattr(self.term.market, 'spot', False):
            return self.term.market.counters(account, 'AMBA')     # a spot market's base side (service_spot.py)
        vm = self.term.market.worm_vm if self.term else None
        row = (getattr(vm, 'amba', None) or {}).get(account)
        if not row:
            return 0, 0
        return (int(row['received']), int(row['sent'])) if isinstance(row, dict) else (int(row[0]), int(row[1]))

    def reset_queues(self):
        """The reply queues (bounded work a reply, so a flood of relayed requests cannot stall the hub lock): applied
        replies not yet committed, by position and by arrival, and our sent requests by first send. Entries are
        dropped lazily once committed, answered or gone from `pending`."""
        self.ready_by_position, self.ready_by_arrival, self.unanswered = [], [], []
        self.queue_seq = itertools.count()
        # Rows of this gateway's whose chain position is known but which are not in the reply queues yet: a reply
        # held for its certificate or proof (hold), or one that came before its request was registered (an orphan,
        # on_datagram). The replay never skips past one as another client's (commit, own_floor).
        self.barriers = []
        # Rows registered without being sent (adopt: the house worm's), not yet answered: identity -> Pending.
        self.adopted = {}
        self.worm_answered = {}    # house worm slot -> (the highest section seq with a reply row, when it came)
        self.worm_placed = set()   # (slot, seq) of house worm sections a reply row of which came
        self.worm_overtaken = {}   # (slot, seq) of a section without any reply row -> when a newer one's was first seen
        self.worm_dropped = {}     # identity -> (Pending, when): rows drop_overtaken dropped, until ORPHAN_KEEP_S
        self.worm_registered = {}  # (slot, seq) -> dict(range, at[, past, far]): when a section was registered (adopt)

    # -- link --
    # TEST ONLY (L1SVC_TEST_LINK_LOSS=p, unset in service): drop a seeded fraction p of the request datagrams this
    # gateway sends and of the reply datagrams it receives, so card runs exercise resends and reply repair (e.g. of
    # ranges whose ring slot was already reused, docs/runtime.md).
    LINK_LOSS = float(os.environ.get('L1SVC_TEST_LINK_LOSS', '0') or 0)
    link_rng = random.Random(7)

    def lost(self):
        return self.LINK_LOSS and self.link_rng.random() < self.LINK_LOSS

    def send(self, p):
        _, datagram = submission(p.request)
        p.sent = time.monotonic()
        if p.first_sent is None:
            p.first_sent = p.sent
            with self.hub.lock:
                heapq.heappush(self.unanswered, (p.first_sent, next(self.queue_seq), p))
        term = self.term
        if term is None or term.leader is None:
            # A term starting (its leader's port not known yet): not sent, nor counted as an attempt; the repairer sends
            # it once the leader is up (an oracle pump's note at a term's start raised TypeError here, the port None).
            return
        p.attempts += 1
        if self.lost():
            return
        self.sock.sendto(datagram, ('127.0.0.1', term.leader))

    def receiver(self):
        """The chain's datagrams (replies, certificates, row proofs, busy notes), in arrival order. A drain thread only
        reads the socket into `inbox`; this thread handles them (on_datagram, under the hub lock). Handled in the
        reading thread, every hub-lock wait (another chain's commit, a slow view route) stopped the read, and the socket's
        buffer (the kernel's rmem_max: 416 KB on the 4060 Ti box, a few hundred datagrams) overflowed: 17 December, half
        of all datagrams dropped (RcvbufErrors), replies lost, a request dropped unanswered after the chain applied it,
        and AMBA's replay stopped at that position for the rest of its term (shared USDC skips no gap)."""
        inbox, ready = collections.deque(), threading.Event()
        stop = self.hub.replies_stop
        self.sock.settimeout(0.5)

        def drain():
            while not stop.is_set():
                try:
                    data, _ = self.sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except OSError:
                    break
                inbox.append(data)
                ready.set()
            stop_drain.set()
            ready.set()
        stop_drain = threading.Event()
        threading.Thread(target=drain, daemon=True, name=f'rx-drain-{getattr(self, "symbol", "")}').start()
        while not stop.is_set():
            ready.wait(0.5)
            ready.clear()
            while inbox:
                data = inbox.popleft()
                if self.lost():
                    continue
                try:
                    self.on_datagram(data)
                except Exception:
                    self.log('reply-error', trace=traceback.format_exc(limit=3))
            if stop_drain.is_set() and not inbox:
                return

    def on_datagram(self, data):
        if data[FRAME_HEADER:FRAME_HEADER + 16] == CERT_TAG:
            return self.on_certificate(data[FRAME_HEADER:])
        if data[FRAME_HEADER:FRAME_HEADER + 16] in RP.PROOF_TAGS:
            return self.on_proof(data[FRAME_HEADER:])
        if data[FRAME_HEADER:FRAME_HEADER + 16] == BUSY_TAG:
            return self.on_busy(data[FRAME_HEADER:])
        if len(data) < FRAME_HEADER + COMPACT_HEADER or data[FRAME_HEADER:FRAME_HEADER + 16] != COMPACT_REPLY_TAG:
            return
        p = data[FRAME_HEADER:]
        k, first, count, width = struct.unpack_from('<IIII', p, 16)
        if not count or len(p) != COMPACT_HEADER + count * COMPACT_ROW:
            return
        now_ms, now = int(time.time() * 1000), time.monotonic()
        replies = []
        with self.hub.lock:
            term = self.term
            if term is None:
                return
            r = term.ranges.get(k)
            if r is None:
                r = term.ranges[k] = dict(width=width, rows=set(), ids={}, at=now)
            term.highest_range = max(term.highest_range, k)
            if term.ring and term.highest_range >= term.ring_pruned + RING_KEEP_RANGES:
                self.prune_ring(term, now)
            for i in range(count):
                row = p[COMPACT_HEADER + i * COMPACT_ROW:COMPACT_HEADER + (i + 1) * COMPACT_ROW]
                identity, (position,), admission = row[:32], struct.unpack_from('<Q', row, 32), row[40]
                r['rows'].add(first + i)
                r['ids'][first + i] = identity
                pend = self.pending.get(identity)
                if pend is None and admission == APPLIED and row[41] in WORM_VM_LEADER_KINDS:
                    # Worm VM v2: the leader's TICK row, whose client is the operator (this gateway's socket):
                    # registered here from its reply, so the replay takes its positions (Market.leader_row: its own
                    # and its placements', 1 + its rested).
                    pend = self.leader_pending(term, identity, row, position, now)
                    if pend is None:
                        continue
                if pend is None and identity in self.worm_dropped:
                    # A section taken as never placed was placed after all (its replies lost longer than OVERTAKEN_S):
                    # registered again, in time unless the replay passed its position (replay_fault counts that).
                    pend = self.worm_dropped.pop(identity)[0]
                    pend.done.clear()
                    pend.sent = now
                    self.pending[identity] = self.adopted[identity] = pend
                    self.log('worm-placed-late', slot=pend.worm[0], seq=pend.worm[1], position=position)
                if pend is None:
                    if self.house is not None:
                        # A row the gateway did not send and has not registered yet (a worm row delivered on a
                        # follower's vote, registered from its log moments later): kept briefly for adopt(). Its
                        # position holds this gateway's row, so the replay must not skip it as another client's.
                        orphans = self.__dict__.setdefault('orphan_replies', {})
                        if identity in orphans:
                            continue           # a repaired copy of a row already kept
                        if len(orphans) > 4096:
                            orphans.pop(next(iter(orphans)))
                        orphan = orphans[identity] = dict(range=k, row=first + i, admission=admission,
                                                          position=position if admission == APPLIED else None,
                                                          ms=now_ms, at=now, chain=chain_outcome(row), raw=bytes(row))
                        if admission == APPLIED:
                            heapq.heappush(self.barriers, (position, next(self.queue_seq), ('orphan', identity, orphan)))
                    continue
                if pend.reply is not None:
                    continue
                if pend.attempts > 1 and admission in (RETRY, ALREADY_EXECUTED):
                    # A copy sent again found the request already applied: its own row (and position) is in an
                    # earlier range, which the repairer asks for; this one is not the request's reply.
                    continue
                reply = dict(range=k, row=first + i, admission=admission,
                             position=position if admission == APPLIED else None, ms=now_ms, at=now,
                             chain=chain_outcome(row), raw=bytes(row))
                self.note_reply(pend, reply, now)
                verdict = self.release(term, pend, reply)
                if verdict == 'wait':
                    # Not committed until the range's certificate (and the row's proof) is here (on_certificate and
                    # on_proof release it).
                    self.hold(term, pend, reply)
                    continue
                if verdict != 'ok':
                    continue
                pend.reply = reply
                replies.append(pend)
        self.commit(replies)

    def leader_pending(self, term, identity, row, position, now):
        """A Pending for a leader row whose applied reply came (Worm VM v2: WORM_TICK; this gateway never sent it and
        never has its bytes: the TICK's leader-stamped time and its number are in no reply). Its request is the ledger's
        stand-in (service_wire.leader_row_record: the row's identity, kind and code, the orders it placed), which the
        replay applies (Market.leader_row: positions P .. P + code) and a restart's replay reads back from the ledger.
        None when the replay is past its position already (a repaired copy of a row it applied, or one it passed). Hub
        lock held."""
        if position <= term.market.position:
            return None
        kind, code = row[41], struct.unpack_from('<I', row, 56)[0]
        pend = self.make_pending(identity, leader_row_record(identity, kind, self.market_id, code), None,
                                 LEADER_ROW_WHAT[kind])
        pend.sent = now
        self.pending[identity] = pend
        return pend

    def worm_replay_check(self, term, q, position, outcome):
        """The engine's worm beside the replay (service_unified.UnifiedMarket.rust): an applied v2 row's manifest head
        after it, the bank's, must be the one the row's proof carries (the chain's), and a PAUSE's cancellations the
        chain's count; a TICK's end leaf is kept for the next TICK's parent. The first time the bank is off, logged
        once with why. Hub lock held."""
        m = term.market
        if getattr(m, 'worm_replay_error', 'n/a') == 'n/a':
            return
        if outcome['kind'] == 'vm-tick' and getattr(m, 'tick_end', None) is not None:
            leaves = term.__dict__.setdefault('event_leaves', {})
            leaves[m.tick_end[0]] = m.tick_end[1]
        proven = (q.reply.get('proof') or {}).get('manifestHead')
        if outcome.get('manifest_head') and proven and outcome['manifest_head'] != proven:
            m.worm_off(f'position {position}: {outcome["kind"]}: the manifest head differs from the proven one')
        if outcome.get('cancelled') is not None and outcome['cancelled'] != q.reply['chain']['rested']:
            m.worm_off(f'position {position}: a PAUSE cancelled {outcome["cancelled"]} orders here, '
                       f'{q.reply["chain"]["rested"]} on the chain')
        if m.worm_replay_error is not None and not term.__dict__.get('worm_replay_logged'):
            term.worm_replay_logged = True
            self.log('worm-replay-off', term=term.number, position=position, reason=m.worm_replay_error)
        elif outcome['kind'] == 'vm-tick' and outcome.get('replayed') and not term.__dict__.get('worm_replay_first'):
            term.worm_replay_first = position
            self.log('worm-replay-tick', term=term.number, position=position)

    def worm_vm_model(self, term):
        """The term's v2 bank as the replies show it (service_market.WormVm), opened before the term's first row as
        the validators open theirs: from the bank its opening carries (the manifest's `worm_vm`), else from this
        market's TC_TERM_WORM_VM_OPEN (Chain.worm_vm_spec); None on a market with neither and no v2 row. A carried
        section this gateway cannot read leaves an empty view (`carryError`), never a stop. Hub lock held."""
        m = term.market
        if m.worm_vm is not None:
            return m.worm_vm
        carried, spec = term.manifest.get('worm_vm'), getattr(self, 'worm_vm_spec', None)
        if carried:
            try:
                m.worm_vm = WormVm.from_carried(carried, self.market_id)
            except (ImportError, ValueError, KeyError, TypeError, struct.error) as error:
                m.worm_vm = WormVm()
                m.worm_vm.carry_error = str(error) or type(error).__name__
                self.log('worm-vm-carried-unread', term=term.number, error=m.worm_vm.carry_error)
        elif spec and getattr(self, 'unified', False):
            # A unified chain's fresh engine bank (TC_TERM_UNIFIED_WORM_VM_OPEN; worm_vm_host.open_unified_bank).
            m.worm_vm = WormVm.unified(spec)
            if getattr(m, 'book', None) is not None and getattr(m.book, 'worm_held', 0) is None:
                m.book.worm_held = m.worm_vm.held()
        elif spec:
            m.worm_vm = WormVm(spec)
        return m.worm_vm

    def prune_ring(self, term, now):
        """The range ring: drop the reply state of old ranges (their rows, certificates, row proof parts), so the
        gateway's memory stays flat over a term of weeks. A range goes once it is RING_KEEP_RANGES behind the highest
        AND older than RING_KEEP_S, and never while it holds a held row (a held row whose certificate or proof parts
        went could never be released: it stayed a barrier for good; review of 1 December). Such a row goes with the
        30 s unanswered drop (drop_held), and its range at the next prune. Runs once every RING_KEEP_RANGES ranges.
        Hub lock held."""
        term.ring_pruned = term.highest_range
        floor = term.highest_range - RING_KEEP_RANGES
        held = {k for k, rows in term.held.items() if rows}
        gone = {j for j, r in term.ranges.items() if j < floor and j not in held and now - r.get('at', now) >= RING_KEEP_S}
        kept = sorted(j for j in held if j < floor)
        if kept:
            self.log('ring-kept-held', term=term.number, floor=floor, ranges=kept[:8], count=len(kept))
        for j in gone:
            del term.ranges[j]
        # The certificates and row proof parts of ranges no longer kept go with them (decisions 3 and the row proofs).
        keep = lambda j: j >= floor or j in term.ranges or j in held   # noqa: E731
        for j in [j for j in term.certs if not keep(j)]:
            del term.certs[j]
        term.proof_parts = {key: v for key, v in term.proof_parts.items() if keep(key[0])}
        term.proof_refused_rows = {key for key in term.proof_refused_rows if keep(key[0])}

    def hold(self, term, pend, reply):
        """A reply row that waits for its range's certificate or its proof (release said 'wait'). An applied one's
        position is known from here on: a barrier the replay does not skip past (own_floor)."""
        term.held.setdefault(reply['range'], {})[pend.identity] = (pend, reply)
        if reply['admission'] == APPLIED:
            pend.held_at = reply['position']
            heapq.heappush(self.barriers, (reply['position'], next(self.queue_seq), ('held', pend, reply)))

    def note_reply(self, pend, reply, now):
        """A reply row of a house worm section's came (any admission): the section was placed (its rows go in whole),
        and the leader places a slot's sections in their seq order, so an older section of the slot still without
        any reply row was placed before it or never (drop_overtaken)."""
        if pend.worm is None:
            return
        slot, seq, _ = pend.worm
        self.worm_placed.add((slot, seq))
        if seq > self.worm_answered.get(slot, (0, 0.0))[0]:
            self.worm_answered[slot] = (seq, now)

    def barrier_live(self, term, what):
        if what[0] == 'held':
            _, pend, reply = what
            # Held, or released and not yet in the reply queues (a commit of another row comes first).
            return (not pend.queued and not pend.done.is_set() and self.pending.get(pend.identity) is pend
                    and (pend.reply is reply
                         or term.held.get(reply['range'], {}).get(pend.identity, (None, None))[1] is reply))
        _, identity, orphan = what
        return (self.__dict__.get('orphan_replies', {}).get(identity) is orphan
                and time.monotonic() - orphan['at'] < ORPHAN_KEEP_S)

    def own_floor(self, term):
        """The lowest chain position past the replay's that holds a row of this gateway's not yet in the reply
        queues (a held reply, an orphan), or None. Hub lock held."""
        while self.barriers:
            position, _, what = self.barriers[0]
            if position > term.market.position and self.barrier_live(term, what):
                return position
            heapq.heappop(self.barriers)
        return None

    def adopted_waiting(self, now):
        """Whether a row registered without being sent (adopt) still has no reply row. Its position is unknown and
        may lie anywhere after the replay's, so no position may be skipped as another client's meanwhile. Hub lock."""
        self.drop_overtaken(now)
        for identity, p in list(self.adopted.items()):
            if p.queued or p.done.is_set() or p.held_at is not None or self.pending.get(identity) is not p:
                del self.adopted[identity]     # answered (queued, held: a barrier, refused) or gone
                continue
            return True                        # no reply row yet (or one released, not yet queued: commit is next)
        return False

    def drop_overtaken(self, now):
        """House worm rows of a section the leader never placed, still without any reply row: dropped (they hold no
        position), so they no longer hold every skip (adopted_waiting). Never placed: a newer section of its slot
        overtook it OVERTAKEN_S ago (the leader skips a held section a newer one of its slot supersedes;
        core_b_external_api_receive.cuh worm_vote::drain), or, with no newer section (the slot's last one, or one the
        leader refused), ranges went by that would have held it (UNPLACED_RANGES, UNPLACED_S: the constants' note). A
        section one row of which came was placed whole: its other rows' replies are only late (the repairer asks for
        them). Hub lock held."""
        gone = {}
        term = self.term
        for identity, p in list(self.adopted.items()):
            if p.queued or p.done.is_set() or p.held_at is not None or self.pending.get(identity) is not p:
                del self.adopted[identity]     # answered or gone (as adopted_waiting)
                continue
            if p.worm is None or p.reply is not None or p.worm[:2] in self.worm_placed:
                continue
            section = p.worm[:2]
            if self.worm_answered.get(p.worm[0], (0, now))[0] > p.worm[1]:
                since = self.worm_overtaken.setdefault(section, now)
                why = 'overtaken' if now - since >= OVERTAKEN_S else None
            else:
                why = self.unplaced(section, term, now)
            if why is not None:
                del self.pending[identity]
                del self.adopted[identity]
                self.worm_dropped[identity] = (p, now)
                p.done.set()
                gone.setdefault(section, [why, 0])[1] += 1
        for (slot, seq), (why, rows) in gone.items():
            self.log('worm-unplaced', slot=slot, seq=seq, rows=rows, why=why,
                     overtaken_by=self.worm_answered.get(slot, (None,))[0])
        if len(self.worm_placed) + len(self.worm_overtaken) + len(self.worm_registered) > 256:
            live = {p.worm[:2] for p in self.adopted.values() if p.worm is not None}   # only registered rows matter
            self.worm_placed &= live
            self.worm_overtaken = {key: at for key, at in self.worm_overtaken.items() if key in live}
            self.worm_registered = {key: v for key, v in self.worm_registered.items() if key in live}

    def unplaced(self, section, term, now):
        """'unplaced' once a section with no reply row and no newer section was never placed by the ranges that went by
        since its registration (UNPLACED_RANGES, UNPLACED_S), else None. Hub lock held."""
        reg = self.worm_registered.get(section)
        if reg is None or term is None:
            return None
        if term.highest_range > reg['range']:
            reg.setdefault('past', now)
        if term.highest_range >= reg['range'] + UNPLACED_RANGES:
            reg.setdefault('far', now)
        if 'far' in reg and now - reg['far'] >= OVERTAKEN_S:
            return 'unplaced'
        if 'past' in reg and now - reg['past'] >= OVERTAKEN_S and now - reg['at'] >= UNPLACED_S:
            return 'unplaced'
        return None

    def release(self, term, pend, reply):
        """Whether a reply row counts as committed now: 'ok', 'wait' (its certificate or its proof is not here yet) or
        'refused'. A row counts with its range's certificate (certified_row) and, with row proofs, an applied row only
        with a proof that puts it, as it came, in the certificate's receipt root (row_proofs.verify_row)."""
        k = reply['range']
        if self.certificates and k not in term.certs:
            return 'wait'
        if not self.certified_row(term, reply):
            return 'refused'
        if not self.row_proofs or reply['admission'] != APPLIED:
            return 'ok'
        key = (k, reply['row'])
        if key in term.proof_refused_rows:
            return 'refused'
        parts = term.proof_parts.get(key)
        proof = parts.proof() if parts else None
        kind = reply['raw'][41]
        leader = pend.what in LEADER_ROW_WHAT.values()
        if leader and proof is None and RP.WORM_VM_PROVEN:
            # A leader row (the TICK): the leader's sink proves it to its client, the operator (this gateway's socket),
            # in a TC/api-proof/v3 batch carrying its bytes' two leader fields; it waits for that proof as any row does.
            return 'wait'
        if leader and (proof is None or proof.get('group') is None):
            # A leader row: certified (its position lies inside its range's certified anchor), and with no proof that
            # carries its bytes' two leader fields (TC/api-proof/v3) it cannot be proven here; it only takes its
            # position (the replay cannot run the VM). See the slices record, "Slice 3 (gateway and proofs)".
            term.vm_unproven += 1
            reply['proof'] = None
            return 'ok'
        if proof is None:
            if kind in WORM_VM_KINDS and not struct.unpack_from('<I', reply['raw'], 44)[0] and not RP.WORM_VM_PROVEN:
                # An applied v2 row of an account (control 0; a paired root's opening, AWAITING_BACKUP, is a control
                # leaf the sink proves as before): the leader's sink builds no proof of it yet (its leaf binds the
                # manifest head after it, which neither the reply nor today's proofs carry): released on its
                # certificate, counted unproven.
                term.vm_unproven += 1
                reply['proof'] = None
                return 'ok'
            return 'wait'
        request = pend.request
        if leader:
            request = RP.leader_row_request(term.chain, self.market_id, kind, proof['group'], proof['time'])
        ok, why = RP.verify_row(request, reply['raw'], proof, bytes.fromhex(term.certs[k]['receiptRoot']),
                                getattr(self, 'spot', False), getattr(self, 'unified', False))
        if not ok:
            term.proof_refused[why] = term.proof_refused.get(why, 0) + 1
            term.proof_refused_rows.add(key)
            term.proof_last_refusal = dict(reason=why, range=k, row=reply['row'], position=reply['position'],
                                           ms=int(time.time() * 1000))
            term.error = term.error or f'range {k} row {reply["row"]}: reply row refused ({why})'
            self.log('proof-refused', term=term.number, range=k, row=reply['row'], position=reply['position'],
                     reason=why)
            return 'refused'
        if getattr(self.hub, 'shared', None):
            # The range's last leaf: its last row's, or, after an applied TICK at P whose tick placed n orders, its last
            # placement's (P + n, no row of its own: the replay's position after the TICK).
            placed = RP.tick_placements(reply['raw'])
            if proof['leaf'] + 1 + placed == proof['leaves']:
                term.cut_position = max(getattr(term, 'cut_position', 0), reply['position'] + placed)
        term.proven += 1
        term.proven_positions[reply['position']] = reply['raw'][:32]
        if getattr(self, 'unified', False) and (term.market.worm_vm is not None or getattr(self, 'worm_vm_spec', None)):
            # The engine's worm beside the replay (worm_replay.py): a TICK runs on the parent hash the chain gave it,
            # the event leaf of the row before it (auth/record.cuh history). This gateway knows the leaves of the rows
            # it proved: kept by position for the next TICK's stand-in (commit); a TICK's own proof gives its time
            # and the manifest head after it.
            event, _ = RP.proven_event(request, reply['raw'], proof, getattr(self, 'spot', False), True)
            leaves = term.__dict__.setdefault('event_leaves', {})
            if event is not None:
                leaves[reply['position']] = event
                if len(leaves) > EVENT_LEAVES_KEEP:
                    leaves.pop(next(iter(leaves)))
            if leader and event is not None:
                pend.tick_proof = dict(time=proof['time'], head=proof['head'], leaf=event)
        reply['proof'] = dict(leaf=proof['leaf'], leaves=proof['leaves'], fills=proof['fills'],
                              arrival=proof['arrival'], slot=proof['slot'])
        if proof.get('head') is not None:
            reply['proof']['manifestHead'] = proof['head'].hex()     # a v2 row's: the bank's after it, proven
        if self.args.record_row_proofs and term.proven <= self.args.record_row_proofs:
            with (term.directory / 'row-proofs.jsonl').open('a') as f:
                f.write(json.dumps(dict(request=pend.request.hex(), row=reply['raw'].hex(),
                                        parts=[p.hex() for p in parts.raw()], receiptRoot=term.certs[k]['receiptRoot'],
                                        range=k)) + '\n')
        return 'ok'

    def on_busy(self, payload):
        """TC/api-busy/v1: the leader dropped the request (no room in the open range yet); send it again soon (the
        repairer's resend, BUSY_RETRY_S after the refusal, not RESEND_AFTER_S after the send)."""
        if len(payload) < 64 or struct.unpack_from('<I', payload, 16)[0] != BUSY:
            return
        with self.hub.lock:
            q = self.pending.get(payload[24:56])
            term = self.term
            if term is not None:
                term.busy += 1
            if q is None or q.reply is not None:
                return
            q.sent = min(q.sent, time.monotonic() - RESEND_AFTER_S + BUSY_RETRY_S)

    def on_proof(self, payload):
        """A proof datagram: one row's TC/api-proof/v1 part, or a TC/api-proof/v2 batch of rows (row_proofs.py)."""
        items = RP.parse_any(payload)
        replies = []
        with self.hub.lock:
            term = self.term
            if term is None or not self.row_proofs:
                return
            if not items:
                term.proof_refused['malformed part'] = term.proof_refused.get('malformed part', 0) + 1
                return
            k, ready = items[0][0], set()
            for _, row, part in items:
                parts = term.proof_parts.setdefault((k, row), RP.Parts())
                parts.add(part, payload)
                if parts.proof() is not None:
                    ready.add(row)
            if not ready:
                return
            held = term.held.get(k, {})
            for identity, (pend, reply) in list(held.items()):
                if reply['row'] not in ready:
                    continue
                verdict = self.release(term, pend, reply)
                if verdict == 'wait':
                    continue
                del held[identity]
                if verdict == 'ok' and pend.reply is None and self.pending.get(pend.identity) is pend:
                    pend.reply = reply
                    replies.append(pend)
        self.commit(replies)

    def proven_withdraw(self, position, request):
        """Row proofs: whether `request` is the proven applied row at chain `position` in the open term, or (a paired
        root's) the request its proven last SLH_PART applied there: that row is the piece's, the replay knows which
        request it applied (Market.backup_applied)."""
        term = self.term
        if not self.row_proofs:
            return True
        proven = term.proven_positions.get(position) if term is not None else None
        if proven is None:
            return False
        if proven == hashlib.sha256(request).digest():
            return True
        signed = term.market.backup_applied.get(position)
        return signed is not None and len(request) >= F.HEADER_BYTES and \
            signed == request[:F.HEADER_BYTES + struct.unpack_from('<I', request, 96)[0]]

    def certified_row(self, term, reply):
        """A row a certificate covers: an applied row cannot lie past its range's certified anchor. The anchor counts
        the term's ordered requests; a row's position is the chain's, which continues from the term's opening
        (docs/runtime.md), so the row's place in the term is its position less that."""
        cert = term.certs.get(reply['range'])
        if not self.certificates or cert is None:
            return True
        reply['certificate'] = cert
        opened_at = term.manifest.get('executed') or 0
        if reply['position'] is not None and reply['position'] - opened_at > cert['position']:
            term.cert_refused['row past its certificate'] = term.cert_refused.get('row past its certificate', 0) + 1
            term.error = term.error or f'range {reply["range"]}: row position {reply["position"]} past the certificate'
            self.log('certificate-row', range=reply['range'], position=reply['position'], certified=cert['position'])
            return False
        return True

    def on_certificate(self, payload):
        with self.hub.lock:
            term = self.term
            if term is None or term.cert_keys is None:
                return
            cert, reason = verify_certificate(payload, self.market_id, term.chain_id, term.genesis, term.cert_keys,
                                              term.cert_weights)
            if cert is None:
                term.cert_refused[reason] = term.cert_refused.get(reason, 0) + 1
                if term.cert_last_refusal is None or term.cert_last_refusal['reason'] != reason:
                    self.log('certificate-refused', term=term.number, reason=reason,
                             range=struct.unpack_from('<I', payload, 16)[0] if len(payload) >= 20 else None)
                term.cert_last_refusal = dict(reason=reason, ms=int(time.time() * 1000))
                return
            k = cert['range']
            if k in term.certs:
                return
            term.certs[k] = cert
            for signer in cert['signers']:
                term.cert_signed[signer] += 1
            replies = []
            held = term.held.get(k, {})
            for identity, (pend, reply) in list(held.items()):
                verdict = self.release(term, pend, reply)
                if verdict == 'wait':
                    continue           # its proof is still on the way
                del held[identity]
                if verdict == 'ok' and pend.reply is None and self.pending.get(pend.identity) is pend:
                    pend.reply = reply
                    replies.append(pend)
            if not held:
                term.held.pop(k, None)
        self.commit(replies)

    def commit(self, pends=()):
        """Apply replies in position order: a reply may arrive before an earlier position's. Each reply is queued once
        (heaps by position and by arrival), so a reply costs O(log n) under the lock, not a sort of every pending.
        `pends`: the replies just released (a Pending or a list), all queued before any is applied: one released but
        not yet queued held no place, and the positions of a datagram's or a certificate's later rows were skipped
        as other clients' while its first was applied. With open clients, the positions before the first queued
        reply are skipped as other clients' only when none can hold a row of this gateway's: no row of ours with a
        known position is there (held for its certificate or proof, or an orphan: own_floor) and every row of ours
        without a reply came after (others_before). None: only go on with what is queued (the repairer, after
        something that held the replay went)."""
        pends = [pends] if isinstance(pends, Pending) else list(pends)
        with self.hub.lock:
            term = self.term
            if term is None:
                return
            self.worm_vm_model(term)
            for pend in pends:
                if pend.reply and pend.reply['admission'] == APPLIED and not pend.done.is_set() and not pend.queued:
                    pend.queued = True
                    n = next(self.queue_seq)
                    heapq.heappush(self.ready_by_position, (pend.reply['position'], n, pend))
                    heapq.heappush(self.ready_by_arrival, (pend.reply['at'], n, pend))
            while self.ready_by_position:
                q = self.ready_by_position[0][2]
                if q.done.is_set() or self.pending.get(q.identity) is not q:
                    heapq.heappop(self.ready_by_position)
                    continue
                position = q.reply['position']
                self.pass_dropped(term)
                if position <= term.market.position:
                    heapq.heappop(self.ready_by_position)
                    applied = term.__dict__.get('applied_rows', {}).get(position)
                    if applied is not None and applied[0] == q.identity:
                        # The same certified row the replay already applied at this position, under another Pending:
                        # the public archive's (SharedUsdc.import_range read it before this gateway registered it, as
                        # a house worm row adopted from its log afterwards), or an earlier copy of identical bytes (the
                        # relay sends a transfer certificate again until it is credited). Applied once, with every
                        # effect then; this is a second reply of that row, with its outcome.
                        q.reply['outcome'] = applied[1]
                        q.done.set()
                        del self.pending[q.identity]
                        continue
                    # A row of ours at a position the replay has passed: it was skipped as another client's. Never
                    # applied out of order (nor the replay moved back): counted, and its reply still released (its
                    # certificate and proof were checked).
                    if q.what in LEADER_ROW_WHAT.values():
                        # A leader row the replay passed as another client's (its reply came late): the replay could
                        # only have taken its positions. Counted, never a mismatch.
                        term.vm_passed += 1
                        term.market.vm().leader_row(position, q.request[64], struct.unpack_from('<I', q.request, 76)[0])
                        q.done.set()
                        del self.pending[q.identity]
                        continue
                    self.replay_fault(term, q, f'passed at {term.market.position}')
                    continue
                if position != term.market.position + 1:
                    # Shared USDC fills another client's positions from the validators' public archive (SharedUsdc
                    # .read_archives) and never skips one; a chain it does not archive (held out of the transfers,
                    # --transfer-hold: production's AMBA) skips them as an open-client chain does. Skipped nowhere,
                    # one row sent straight to AMBA's leader stopped its replay for the rest of the term (17 December).
                    archived = getattr(self.hub, 'shared', None) and getattr(term.market, 'transfer', None)
                    if not self.open_clients or archived:
                        break
                    floor = self.own_floor(term)
                    if floor is not None and floor < position:
                        break          # a row of ours lies before it: wait for its release
                    if not self.others_before():
                        break
                    term.foreign += position - 1 - term.market.position
                    term.market.skip_to(position - 1)
                heapq.heappop(self.ready_by_position)
                if q.what in LEADER_ROW_WHAT.values() and getattr(q, 'tick_proof', None) is not None and \
                        len(q.request) == 80:
                    # The TICK's stand-in with what the bank beside the replay runs it on (service_wire.leader_row_tick):
                    # its proof's time and head, its parent (the leaf of the row before it, when this gateway proved it),
                    # the chain's fills, lots and clearing tick to check the answer against. Ledgered so, a restart's
                    # replay runs it the same.
                    kind, market_id, _, code = struct.unpack_from('<IIII', q.request, 64)
                    chain = q.reply['chain']
                    q.request = leader_row_record(q.identity, kind, market_id, code, tick=dict(
                        q.tick_proof, parent=term.__dict__.get('event_leaves', {}).get(position - 1),
                        fills=chain['fills'], filled=chain['filled'], notional=chain['notional']))
                try:
                    ms = q.reply['ms']
                    if getattr(self, 'spot', False) and getattr(self.hub, 'spot_clock', {}).get('clock', 'host') != 'host':
                        import oracle_gateway as OG
                        ms = 1000 * OG.log_time(self.hub.spot_clock, ms / 1000)
                    outcome = term.market.apply(position, q.request, ms)
                except Exception as error:
                    # The chain applied (and certified, and proved) a row the replay refuses: a mismatch, never a
                    # wedge (a reply popped and never released stalled every later one).
                    term.market.align(position)
                    self.replay_fault(term, q, str(error))
                    continue
                q.reply['outcome'] = outcome
                self.worm_replay_check(term, q, position, outcome)
                if outcome['kind'] in ('vm-register', 'vm-control'):
                    guard_of(self).after_worm_row(self, term)     # a blob arena near full asks for the next term
                term.applied_range = q.reply['range']
                done = term.__dict__.setdefault('applied_rows', {})     # for a second reply of this row (above)
                done[position] = (q.identity, outcome)
                if len(done) > APPLIED_KEEP:
                    done.pop(next(iter(done)))
                if outcome['kind'] in ('open', 'root-change'):
                    account = struct.unpack_from('<I', q.request, 72)[0]
                    if getattr(self.hub,'shared',None):
                        # Shared USDC never binds a slot number across markets (Hub.bind: one key per number, one
                        # number per owner, which each market's own free slots break): the slot's first key is kept
                        # per market instead, the stake id's (first_key).
                        term.__dict__.pop('shared_authorities',None)
                        self.remember_first_key(account)
                    elif outcome['kind'] == 'open':
                        self.hub.bind(account, term.market.authority.opened[account])
                elif (outcome['kind'] == 'bridge-in' and BV.deposit_key_hash(q.request) is not None) or (
                        outcome['kind'] == 'bridge-in-amba' and BV.fund_key_hash(q.request) is not None):
                    # An opening deposit (bridge_chain.cuh; a spot market's AMBA one too, service_spot.py): the slot is
                    # funded for the key its pending pair holds.
                    account = struct.unpack_from('<I', q.request, 72)[0]
                    key = term.market.authority.joined(q.request[F.HEADER_BYTES + 8:F.HEADER_BYTES + 40], account)
                    if key is not None and term.market.authority.funded_for(account):
                        self.fund(account, key)
                chain = q.reply['chain']
                control = outcome['kind'] in ('grant', 'revoke', 'key', 'open', 'backup', 'slh-part', 'root-change')
                v2 = outcome['kind'].startswith('vm-')
                section_only = False
                if v2 and 'section_position' in outcome:
                    # A unified chain's applied v2 row (the engine's worm, stage 3: tc/unified_worm.cuh worm_close): the
                    # engine's status (0), its code in rested as below, its section position in control (contract
                    # 14.1's form: core_b_external_api.cuh capture_fields).
                    outcome['code'] = chain['rested']
                    differs = (chain['status'] != 0 or chain['kind'] != outcome['wire_kind'] or
                               chain['control'] != outcome['section_position'] & 0xFFFFFFFF)
                    section_only = differs and chain['status'] == 0 and chain['kind'] == outcome['wire_kind']
                elif v2:
                    # An applied v2 row (worm_vm_auth.cuh worm_vm_leaf): control 0, the head's status 2, filled = its
                    # kind, its code in rested (a part staged 0 or already 1, REGISTER's parts, the orders a PAUSE or a
                    # whole withdrawal cancelled, the orders a TICK placed): the chain's, kept.
                    outcome['code'] = chain['rested']
                    differs = (chain['control'] != 0 or chain['status'] != RP.CONTROL_STATUS
                               or chain['filled'] != outcome['wire_kind'] or chain['kind'] != outcome['wire_kind'])
                else:
                    differs = (chain['control'] != outcome['control'] if control else
                               any(chain[f] != outcome[f] for f in OUTCOME_FIELDS))
                    if not control and not differs and chain['kind'] in RP.UNIFIED_SECTION_KINDS and \
                            'section_position' in outcome:
                        # A unified chain (contract 14.1, 20.5): a TRADE, CASH, IMPORT or deposit (kinds 12, 23) row's
                        # control is its outcome's section position's low 32 bits (the compact row carries no pad).
                        differs = chain['control'] != outcome['section_position'] & 0xFFFFFFFF
                        section_only = differs
                if section_only and getattr(term.market, 'resync_section', None) is not None:
                    # Rows of other clients skipped (skip_to) took this section's positions: caught up, not a mismatch.
                    before = outcome['section_position']
                    if term.market.resync_section(outcome, chain['control']):
                        differs = False
                        self.log('section-resync', position=position, section=outcome.get('section'),
                                 replay=before, chain=outcome['section_position'])
                vm = term.market.worm_vm
                if differs and not v2 and vm is not None and vm.book_from is not None and position > vm.book_from:
                    # After the first applied TICK the replay's book lacks the worms' orders and the ticks'
                    # fills (the VM's, which it does not run): a difference here is the replay's, counted apart.
                    term.vm_mismatches += 1
                    if term.vm_first_mismatch is None:
                        term.vm_first_mismatch = f'position {position}: chain {chain} replay {outcome}'
                        self.log('outcome-mismatch-after-worm-vm', position=position, chain=chain, replay=outcome,
                                 book_from=vm.book_from)
                    # The client is answered with what the chain did (certified, its row proven), not the replay's
                    # guess (spot worm card run 3, 16 December: a buy the chain filled against the worm's ask was
                    # answered "rested", the replay's book holding no worm order). `outcome` itself (the replay's)
                    # still goes to the hooks below.
                    answer = dict(outcome, **{f: chain[f] for f in OUTCOME_FIELDS}, replay='differs')
                    if 'section_position' in outcome and chain['kind'] in RP.UNIFIED_SECTION_KINDS:
                        answer['section_position'] = chain['control']    # its low 32 bits (contract 14.1)
                    q.reply['outcome'] = answer
                    done[position] = (q.identity, answer)
                elif differs:
                    term.mismatches += 1
                    term.error = term.error or f'position {position}: chain {chain} replay {outcome}'
                    self.log('outcome-mismatch', position=position, chain=chain, replay=outcome)
                elif outcome['kind'] == 'transfer-out' and outcome['status'] == 0 and not (term.foreign or term.mismatches):
                    try:
                        self.hub.shared.record_debit(term.market.last_transfer[1],position)
                    except ValueError as error:
                        term.mismatches += 1
                        term.error = str(error)
                        self.log('transfer-fact-mismatch', position=position, reason=str(error))
                term.ledger.write(json.dumps(dict(position=position, range=q.reply['range'],
                                                  ms=ms, request=q.request.hex(), what=q.what)) + '\n')
                if q.what in LEADER_ROW_WHAT.values():
                    q.done.set()                 # a leader row: nothing of the oracle's, the pool's or an account's
                    del self.pending[q.identity]
                    continue
                if getattr(self, 'weekly', False) and outcome['kind'] == 'settle' and outcome['status'] == 0:
                    import oracle_gateway as OG
                    path = self.root / f"week-{term.manifest['relist']['week_number']}-settled.json"
                    OG.durable_replace(path, json.dumps(OG.log_time(self.oracle.d)).encode(), 0o644)
                if self.oracle is not None:
                    self.oracle.committed(position, q.request, outcome)
                if self.hub.credit is not None:
                    self.hub.credit.committed(self, position, q.request, chain, outcome)
                q.done.set()
                del self.pending[q.identity]
            # Barriers whose row was applied, released or passed go (closed clients never ask own_floor, and the heap
            # grew without bound: review of 1 December, finding 5).
            self.own_floor(term)
            if getattr(self, 'sections', None) is not None:
                self.sections.committed(term.market)      # a unified chain's in-term ROLLs (service_unified.SectionFeed)
            for pend in pends:
                if pend.reply['admission'] == APPLIED:
                    continue
                if getattr(self.hub,'shared',None):
                    self.hub.shared.admission_refusal(pend.request,pend.reply['admission'])
                pend.done.set()
                self.pending.pop(pend.identity, None)
                if pend.what == 'relay-open' and pend.reply['admission'] not in OPEN_REFUSED_NOT_TAKEN:
                    self.open_refused.add(pend.account)
                if pend.reply['admission'] == WORM_REFUSED:
                    # A v2 rule refused it (no position, no nonce used): its class and code, for the market's view.
                    term.market.vm().refused(pend.reply['chain']['control'])
                self.log('refused', account=pend.account, admission=pend.reply['admission'], what=pend.what)
            if term.ring:
                # No automatic rollover: the ring never runs out of ranges. Placement times are kept only for
                # orders still resting.
                if term.market.applied >= term.prune_at:
                    term.prune_at = term.market.applied + RING_PRUNE_PLACED
                    resting = {r['position'] for r in term.market.resting()}
                    term.market.placed = {p: ms for p, ms in term.market.placed.items() if p in resting}
            elif term.highest_range >= (term.total_ranges or 1 << 30) - ROLLOVER_MARGIN:
                self.rollover_wanted.set()
        self.hub.bump()

    def replay_fault(self, term, q, why):
        """A committed row the replay could not apply in order (commit): counted as a mismatch, logged, and its reply
        released, so it never holds the replies after it. An OPEN among them still binds its slot from the chain's
        outcome (bind_from_chain). Hub lock held."""
        term.mismatches += 1
        term.error = term.error or f'position {q.reply["position"]}: the replay refuses the chain\'s row ({why})'
        self.log('replay-refused', position=q.reply['position'], what=q.what, error=why)
        q.reply['outcome'] = None
        self.bind_from_chain(q)
        if self.oracle is not None:
            # Certified and proven: an oracle note or import the chain committed reaches the services' feed although the
            # replay refused or passed it (the feed is the chain's stream, not the replay's).
            self.oracle.committed(q.reply['position'], q.request, None)
        if self.hub.credit is not None:
            # A credit import or a withdraw's recovery the chain committed reaches the pool log from the chain's own
            # outcome (a short settlement's R needs the replay: credit_gateway.committed refuses it without one).
            self.hub.credit.committed(self, q.reply['position'], q.request, q.reply.get('chain'), None)
        q.done.set()
        del self.pending[q.identity]

    def drop_held(self, term, q, why):
        """An applied row of ours, held for its certificate or proof, that will not be released (unanswered 30 s): the
        chain committed it at q.held_at, which the replay can now never apply. Counted a mismatch (replay-refused) and
        its position passed by the replay (term.dropped), so it never waits on it. It was dropped as another client's
        unanswered request: its barrier died, the replay skipped it, a later proof was ignored and nothing was counted
        (review of 1 December, finding 3). Hub lock held; the caller took it from pending."""
        for k in [k for k, rows in term.held.items() if q.identity in rows]:
            del term.held[k][q.identity]
            if not term.held[k]:
                del term.held[k]
        if q.held_at > term.market.position:
            term.dropped.add(q.held_at)
        q.dropped = True       # never released: the oracle's pump sends it again (oracle_gateway.submit_one)
        term.mismatches += 1
        term.error = term.error or f'position {q.held_at}: an applied row of ours was never released ({why})'
        self.log('replay-refused', position=q.held_at, what=q.what, error=why)

    def pass_dropped(self, term):
        """The replay passes the positions of dropped held rows (drop_held) as it reaches them. Hub lock held."""
        if not term.dropped:
            return
        while term.market.position + 1 in term.dropped:
            term.dropped.discard(term.market.position + 1)
            term.market.align(term.market.position + 1)
        term.dropped = {x for x in term.dropped if x > term.market.position}

    def note_key(self, request):
        """A KEY part this gateway relayed: kept (by the key's sha256, at most PENDING_KEYS keys) so that an OPEN the
        chain applies binds its slot even when the replay misses a part (bind_from_chain). Hub lock held."""
        body = request[F.HEADER_BYTES:F.HEADER_BYTES + 32 + KEY_PART]
        index = struct.unpack_from('<Q', request, 80)[0]
        keys = self.__dict__.setdefault('relayed_keys', {})
        parts = keys.setdefault(body[:32], [None, None])
        parts[index] = body[32:]
        while len(keys) > PENDING_KEYS:
            keys.pop(next(iter(keys)))

    def bind_from_chain(self, q):
        """An OPEN the chain applied (its certified, proven reply row: admitted) binds its slot to the key its body
        names, whatever the replay made of it: a KEY row the replay missed left the OPEN replay-refused, hub.bind never
        ran and the account stayed unknown for good (review of 1 December, finding 3). The key: the two KEY parts
        this gateway relayed for it, joined and checked against the OPEN's sha256. Hub lock held."""
        if (q.reply is None or q.reply['admission'] != APPLIED or len(q.request) < F.HEADER_BYTES + 32
                or struct.unpack_from('<I', q.request, 64)[0] != OPEN):
            return
        account = struct.unpack_from('<I', q.request, 72)[0]
        named = q.request[F.HEADER_BYTES:F.HEADER_BYTES + 32]
        parts = self.__dict__.get('relayed_keys', {}).get(named)
        public = (parts[0] + parts[1])[:F.FALCON_PUBLIC] if parts and None not in parts else None
        if public is None or hashlib.sha256(public).digest() != named:
            self.log('open-unbound', account=account, root=named.hex(), why='its KEY parts were not relayed here')
            return
        self.log('open-bound-from-chain', account=account, root=named.hex())
        if not getattr(self.hub,'shared',None):
            self.hub.bind(account, public)

    def commit_state(self):
        """Read only, for the status route: the replay's position, the replies queued behind it (count, the first
        position, its age), the oldest request of ours still with no reply (its what, account, age, attempts), the
        lowest position a row of ours holds past the replay (own_floor's heap top, unchecked), and whether rows were
        adopted. Hub lock held (the status route's)."""
        now = time.monotonic()
        term = self.term
        queued = [(e[0], e[2]) for e in self.ready_by_position if not e[2].done.is_set()]
        first = min(queued, key=lambda e: e[0]) if queued else None
        waiting = [q for q in self.pending.values() if q.reply is None and q.sent]
        oldest = min(waiting, key=lambda q: q.first_sent or q.sent) if waiting else None
        return dict(replay=term.market.position if term else None, queued=len(queued),
                    firstQueued=first[0] if first else None,
                    firstQueuedWhat=first[1].what if first else None,
                    firstQueuedAgeS=round(now - first[1].reply['at'], 1) if first and first[1].reply else None,
                    noReply=len(waiting),
                    oldestNoReply=(dict(what=oldest.what, account=oldest.account,
                                        ageS=round(now - (oldest.first_sent or oldest.sent), 1),
                                        attempts=oldest.attempts) if oldest else None),
                    barrier=self.barriers[0][0] if self.barriers else None,
                    adopted=len(self.adopted), openClients=self.open_clients,
                    archived=bool(getattr(self.hub, 'shared', None) and term is not None and
                                  getattr(term.market, 'transfer', None)),
                    healFrom=getattr(term.market, 'heal_from', None) if term else None,
                    healed=getattr(term.market, 'healed', 0) if term else 0)

    def others_before(self):
        """Open clients: whether the positions before the first queued reply (in position order) are all other
        clients'. They are when every request of ours still unanswered was first sent after a reply at one of the
        queued (later) positions came: the leader placed it after that reply left, so after them. Both sides are
        heap tops (the earliest queued reply, the earliest first send still unanswered). A row of ours registered
        without being sent (adopt: the house worm's) has no send time, so while one has no reply row, no gap is."""
        if self.adopted and self.adopted_waiting(time.monotonic()):
            return False

        def live(heap, test):
            while heap and not test(heap[0][2]):
                heapq.heappop(heap)
            return heap[0] if heap else None
        earliest = live(self.ready_by_arrival, lambda q: not q.done.is_set() and self.pending.get(q.identity) is q)
        if earliest is None:
            return False
        # Unanswered: not yet in the reply queues. A reply already set but not yet queued (another thread's commit
        # comes before it) is still unanswered here, else its position was skipped as another client's.
        oldest = live(self.unanswered, lambda q: not q.queued and not q.done.is_set()
                      and self.pending.get(q.identity) is q)
        return oldest is None or oldest[0] > earliest[0]

    def heal_check(self, term, now):
        """Hub lock held (the repairer): a heal (heal_term) for a unified replay that skipped rows, one at a time, at
        most every HEAL_RETRY_S."""
        if not getattr(term.market, 'heal_from', 0) or not hasattr(term.market, 'heal_with'):
            return
        if self.__dict__.get('heal_busy') or now < self.__dict__.get('heal_next', 0.0):
            return
        self.heal_busy, self.heal_next = True, now + HEAL_RETRY_S

        def run():
            try:
                self.heal_term(term)
            except Exception:       # noqa: BLE001
                self.log('replay-heal-error', trace=traceback.format_exc(limit=4))
            finally:
                self.heal_busy = False
        threading.Thread(target=run, daemon=True, name=f'heal-{getattr(self, "symbol", "")}').start()

    def heal_term(self, term):
        """A unified replay that skipped rows (open clients on a chain no archive covers: production's AMBA) rebuilt from
        the newest certified checkpoint at or past the last skip: its state as it stands (unified_state.next_opening, the
        opening --recover-checkpoint takes), then this term's ledger rows after it, then swapped in under the hub lock
        (UnifiedMarket.heal_with). A skipped row may have been this gateway's own whose reply was lost: the book then
        drifted from the chain's (17 December: an AMBA house import at 50659; the maker's next orders took ids one off,
        its cancel of one was NOT_FOUND on the chain and its stale quotes stayed in the gateway's book)."""
        import service_state as SS
        import unified_state as US
        from service_market import Market, carried_roots
        from service_wire import config_weights
        manifest, directory = term.manifest, term.directory
        roots = manifest.get('accounts') or len(manifest['collateral'])
        weights = config_weights((directory / 'genesis' / 'authority.bin').read_bytes(), roots)
        v = self.checkpoint_state(directory, manifest, term.run_dir, weights)
        if not v or v.get('status') != 'recovered':
            return
        header, raw = SS.load_raw_checkpoint(term.run_dir / SS.CHECKPOINTS / v['checkpoint'], v['validators'][0],
                                             bytes.fromhex(manifest['genesis']))
        parsed = SS.parse(raw, header['accounts'], roots, market=manifest['market'])
        at = int(parsed['executed'])
        with self.hub.lock:
            if self.term is not term:
                return
            want, upto = term.market.heal_from, term.market.position
            symbols, mark = dict(term.market.symbols), term.market.previous_mark
        if at < want or at > upto:
            return                  # no certified checkpoint past the skip yet, or one the replay has not reached
        fields = US.next_opening(parsed, symbols)
        fresh = Market.of(dict(manifest, **fields, **carried_roots(manifest, parsed)), mark)
        if fresh.position != at:
            raise ValueError(f'a checkpoint at {at} opened at {fresh.position}')
        ledger = directory / 'ledger.jsonl'

        def catch_up(upto):
            for line in ledger.read_text().splitlines():
                row = json.loads(line)
                p = row['position']
                if p <= fresh.position:
                    continue
                if p > upto:
                    break
                if p > fresh.position + 1:
                    fresh.skip_to(p - 1)
                fresh.apply(p, bytes.fromhex(row['request']), row['ms'])
        catch_up(upto)
        with self.hub.lock:
            if self.term is not term:
                return
            live = term.market.position
            catch_up(live)
            if fresh.position < live:
                fresh.skip_to(live)
            before = {(r['side'], r['price'], r['position'], r['account']) for r in term.market.resting()}
            after = {(r['side'], r['price'], r['position'], r['account']) for r in fresh.resting()}
            term.market.heal_with(fresh)
        self.log('replay-healed', checkpoint=v['checkpoint'], at=at, position=live, skippedTo=want,
                 ordersGone=len(before - after), ordersNew=len(after - before), stillSkipped=fresh.__dict__.get('heal_from', 0))

    def repairer(self):
        """Ask again for replies that did not come: by range when one of its rows is held, otherwise
        through the previous range (the leader's close-mode probe, core_b_external_api_source.cuh)."""
        while not self.hub.replies_stop.wait(REPAIR_AFTER_S):
            if self.ready_by_position:
                # Replies queued behind a gap: what held them (a dropped row, an expired orphan, a section never
                # placed) may have gone since the last reply came, which is when commit last ran.
                self.commit()
            with self.hub.lock:
                term = self.term
                if term is None or term.leader is None:
                    continue
                now = time.monotonic()
                self.heal_check(term, now)
                # q.sent is 0 until its first send: a request just queued (the bootstrap queues each grant before
                # it sends it) is not unanswered. Dropping one stalled every later position's commit.
                for q in [q for q in self.pending.values() if q.reply is None and q.sent and now - q.sent > 30]:
                    del self.pending[q.identity]
                    q.done.set()
                    if q.held_at is not None:
                        self.drop_held(term, q, 'held 30 s for its certificate or proof')
                    else:
                        self.log('unanswered', account=q.account, what=q.what)
                if self.adopted:
                    self.drop_overtaken(now)
                for identity in [i for i, (_, at) in self.worm_dropped.items() if now - at >= ORPHAN_KEEP_S]:
                    del self.worm_dropped[identity]
                orphans = self.__dict__.get('orphan_replies')
                for identity in [i for i, o in (orphans or {}).items() if now - o['at'] >= ORPHAN_KEEP_S]:
                    o = orphans.pop(identity)
                    if o['position'] is not None and o['position'] > term.market.position:
                        # A row of ours (its position holds the replay meanwhile) whose request never came.
                        self.log('orphan-expired', position=o['position'], range=o['range'])
                resend = due_resends(self.pending, now)
                waiting = [q for q in self.pending.values() if q.reply is None and now - q.sent > REPAIR_AFTER_S]
                if not waiting:
                    continue
                uncertified = [k for k, r in term.ranges.items()
                               if self.certificates and k not in term.certs and r['ids']]
                # Row proofs: held rows of certified ranges whose proof has not come (lost on the wire): ask for each
                # one's frame again (the leader's repair sends the frame's proofs with it).
                unproven = [(k, reply['row'], identity) for k, held in term.held.items() if k in term.certs
                            for identity, (_, reply) in held.items()] if self.row_proofs else []
                floor = min([k for k, r in term.ranges.items() if len(r['rows']) < r['width']] + uncertified +
                            [k for k, _, _ in unproven], default=term.highest_range + 1)
                probes = []
                for k, r in sorted(term.ranges.items()):
                    if len(r['rows']) >= r['width'] or not r['ids']:
                        continue
                    frames = (r['width'] + REPLY_ROWS - 1) // REPLY_ROWS
                    have = {row // REPLY_ROWS for row in r['rows']}
                    missing = [f for f in range(frames) if f not in have]
                    if missing:
                        row, identity = next(iter(r['ids'].items()))
                        start = missing[0] // 32 * 32
                        mask = sum(1 << (f - start) for f in missing if start <= f < start + 32)
                        probes.append(repair_probe(k, start | row << 10, mask, floor, identity))
                # Rows without their range's certificate: ask for the range's first frame again, which the
                # leader sends after the certificate (core_b_external_api_source.cuh transmit_repair). With open
                # clients the range is never whole here (other clients' rows) and its frames may each hold a row of
                # ours (none missing above): ask for the frame of one of our rows, or the lost certificate held those
                # rows, and every later one, for good.
                for k in uncertified:
                    r = term.ranges[k]
                    if len(r['rows']) >= r['width']:
                        row, identity = next(iter(r['ids'].items()))
                        probes.append(repair_probe(k, row << 10, 1, floor, identity))
                    elif self.open_clients:
                        row, identity = next(iter(r['ids'].items()))
                        f = row // REPLY_ROWS
                        start = f // 32 * 32
                        probes.append(repair_probe(k, start | row << 10, 1 << (f - start), floor, identity))
                for k, row, identity in unproven:
                    f = row // REPLY_ROWS
                    start = f // 32 * 32
                    probes.append(repair_probe(k, start | row << 10, 1 << (f - start), floor, identity))
                # Open clients: a frame counts as come once one run of our rows in it came, so a lost run beside
                # another client's rows is never asked for above. A house worm row with no reply holds every skip
                # (adopted_waiting) and nothing tells its range: once a second, ask again for every frame of the
                # ranges from the replay's on (the leader answers only our rows of them).
                if (self.open_clients and now >= term.sweep_at
                        and any(q.worm is not None and now - q.sent > 2 * REPAIR_AFTER_S for q in waiting)):
                    term.sweep_at = now + 1.0
                    for k, r in sorted(term.ranges.items()):
                        if k < term.applied_range or not r['ids']:
                            continue
                        row, identity = next(iter(r['ids'].items()))
                        frames = (r['width'] + REPLY_ROWS - 1) // REPLY_ROWS
                        for start in range(0, frames, 32):
                            probes.append(repair_probe(k, start | row << 10, (1 << min(32, frames - start)) - 1,
                                                       floor, identity))
                # Range 0 (the bootstrap) none of whose replies came: no range before it to ask through, so ask
                # for it by its first row, which is one of the bootstrap's own requests (a term's range 0 may hold
                # one request only, and a lost reply then left the bootstrap unanswered).
                if 0 not in term.ranges:
                    for q in waiting:
                        if q.what == 'grant':
                            probes.append(repair_probe(0, 0, 0xffffffff, 0, q.identity))
                # A range none of whose replies came is unknown here: ask for its first word of frames
                # through a row of the range before it (the leader clips the mask to the range's frames).
                # With open clients the nearest range holding a row of ours may lie further back (other clients'
                # ranges between): an open leader takes the distance, up to 255, in bits 24-31. Other clients' ranges
                # also put ours further ahead than one past the highest seen: look 32 ahead (a probe of a range the
                # leader has not released is refused). On the range ring only the last ranges are kept here.
                lowest = max(1, term.highest_range - RING_KEEP_RANGES) if term.ring else 1
                for k in range(lowest, term.highest_range + (33 if self.open_clients else 2)):
                    if k in term.ranges:
                        continue
                    back = next((d for d in range(1, min(k, 255 if self.open_clients else 1) + 1)
                                 if term.ranges.get(k - d, {}).get('ids')), None)
                    if back is None:
                        continue
                    row, identity = next(iter(term.ranges[k - back]['ids'].items()))
                    probes.append(repair_probe(k, row << 10 | back << 24, 0xffffffff, min(floor, k), identity))
            for datagram in probes:
                self.sock.sendto(datagram, ('127.0.0.1', term.leader))
            for q in resend:
                self.send(q)

    @staticmethod
    def make_pending(identity, request, account, what):
        return Pending(identity, request, account, what)

    def adopt(self, pends):
        """Register rows this gateway did not send (one house worm section's, in chain order; hub lock held by the
        caller's caller: call without it). All are registered before any is committed: the replay must not skip a
        later row of the group as another client's while committing an earlier one. A reply that came first is taken
        from the orphans; the replay then continues in position order. Until a row's reply comes, no position is
        skipped as another client's (adopted_waiting): nothing bounds where it lies."""
        released = []
        with self.hub.lock:
            fresh = [p for p in pends if p.identity not in self.pending]   # (the same row twice in the log: once)
            term = self.term
            for pend in fresh:
                self.pending[pend.identity] = pend
                self.adopted[pend.identity] = pend
                if pend.worm is not None:
                    self.worm_registered.setdefault(pend.worm[:2], dict(
                        range=term.highest_range if term is not None else -1, at=time.monotonic()))
            for pend in fresh:
                early = self.__dict__.get('orphan_replies', {}).pop(pend.identity, None)
                if early is None or term is None:
                    continue
                self.note_reply(pend, early, time.monotonic())
                # As on_datagram: committed only with its range's certificate (and, with row proofs, its proof).
                verdict = self.release(term, pend, early)
                if verdict == 'wait':
                    self.hold(term, pend, early)
                elif verdict == 'ok':
                    pend.reply = early
                    released.append(pend)
        self.commit(released)

    def submit(self, account, request, what, wait=REPLY_WAIT_S):
        self.ensure_session(account)
        return self._submit(account, request, what, wait)

    def _submit(self, account, request, what, wait=REPLY_WAIT_S, client=False):
        """`client`: a client's request (the relay), refused (service_guard.Refused) when it would take one of the
        chain's per-term budgets past its gateway limit; every request is counted in flight."""
        pend = Pending(hashlib.sha256(request).digest(), request, account, what)
        with self.hub.lock:
            # The same bytes still in flight (no reply yet, or its reply held for its certificate or proof): waited on
            # again, never replaced. A replacement orphaned the held reply: the barrier at its position died
            # (barrier_live), the replay skipped it as another client's, and its proof released nothing, while the
            # copies sent again got no reply (the leader drops a placed import's copy). Found on the cards, 2 December
            # (docs/markets.md): the settle import, past the oracle pump's 3 s wait.
            # A dropped or unanswered one (done) is replaced as before.
            existing = self.pending.get(pend.identity)
            if existing is not None and not existing.done.is_set():
                pend = existing
            else:
                guard_of(self).admit(self, pend, client)
                self.pending[pend.identity] = pend
        if pend.held_at is None:
            self.send(pend)
        pend.done.wait(wait)
        return pend

