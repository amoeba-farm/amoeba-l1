"""The reader's side (service.py; docs/transactions.md, docs/keys-and-identity.md): the admission codes, the chain's
authority as the card keeps it (Authority), a market's replayed book (Market), what a term's end carries into the
next genesis (carried_roots, reanchor_recipients, credit_of, oracle_of), one term (Term), a request in flight
(Pending) and what the markets share (Hub).

Part of service.py, which imports every name here and re-exports it (`import service` keeps working).
"""
from bisect import insort
import hashlib
import json
import os
import struct
import threading
import time

from service_wire import (
    ALREADY_EXECUTED, AWAITING_BACKUP, BACKUP_CONTEXTS, BACKUP_WAYS, CHAIN_ID_FIELD, CONTROL_OK,
    GRANT_BEFORE_REVOKE, KEY, KEY_PART, NO_FREE_SLOT, NONCE_EXPIRED, NONCE_GAP, NONCE_WINDOW, OP_DEPOSIT,
    OP_ORACLE_IN, OP_WITHDRAW, OPEN, PENDING_KEYS, PENDING_WAYS, REVOKED_SESSION, RING_PRUNE_PLACED, ROOT_KINDS,
    SESSION_NOT_FOUND, UNKNOWN_OP, UNKNOWN_SESSION, VALIDATORS, WORM_KINDS
)
import fixture as F
import genesis as G
from oracle import Book
import bridge_validators as BV  # pinned/bundle/driver: the bridge run by the validators
import service_state as SS  # pinned/bundle/driver: the validators' state exports
import commitment_v2_model as CM  # pinned/bundle/driver: the opened root, auth.cuh opened_step
import oracle_gateway as OG  # this folder: the oracle services beside the validators, settlement


# ---- the reader's market --------------------------------------------------------------------------------------
class Authority:
    """The chain's authority as the card keeps it (auth.cuh apply_with), for the replay's cross-check, the gateway's
    own nonces and the stand-in chain: every root's cursor [next, exhausted, revoked] (root nonces consecutive:
    grants, revokes, cash requests), the session table in slot order (account, active, id = the grant's root nonce,
    granted_at = its position, key, nonce window top/used), carried from term to term with the chain's state
    (docs/state-commitments.md)."""

    def __init__(self, roots, cursors=None, sessions=None, capacity=None, keyless_from=None, opened=None,
                 root_slh=None, deprecated=0):
        self.roots, self.capacity = roots, capacity
        self.cursors = {int(a): list(row) for a, row in (cursors or {}).items()}
        self.sessions = [dict(v) for v in sessions or []]
        # Slots with a key in this term's genesis: the recipe roots below keyless_from, and the slots opened in
        # earlier terms; `opened`: the keys OPEN installed in this term ({account: key bytes}); `pending`: the
        # KEY parts on their way (auth.cuh PendingKey: at, hash, parts, have, slot), PENDING_KEYS of them in buckets
        # of PENDING_WAYS by slot ({bucket: [entries]}); `opened_root`: what the state root binds of this term's OPENs
        # (auth.cuh opened_step, in the order they applied).
        self.keyless_from = keyless_from
        self.genesis_opened = {int(a): bytes.fromhex(k) for a, k in (opened or {}).items()}
        self.opened = {}
        self.opened_root = bytes(32)
        self.pending = {}
        # Paired roots (docs/keys-and-identity.md): `genesis_slh` the genesis roots' SLH-DSA halves (the SLH
        # section: {account: 32 bytes}); this term's OPEN_PAIR halves (`opened_slh`), ROOT_CHANGE keys and halves
        # (`changed`, `changed_slh`: zero for a Falcon-only root); the backup contexts (auth.cuh BackupContext, in
        # buckets of BACKUP_WAYS by account), dropped with the term (a new Authority each term).
        self.genesis_slh = {int(a): bytes.fromhex(h) for a, h in (root_slh or {}).items()}
        self.opened_slh, self.changed, self.changed_slh = {}, {}, {}
        # Original opening Falcon keys for slots opened in this term (preserved even if ROOT_CHANGE runs later in
        # the same term, so their immutable bridge recipient stays bound to the initial key).
        self.opened_init = {}
        self.backup = {}
        # The market's deprecated schemes (bit 1 << scheme id; docs/keys-and-identity.md).
        self.deprecated = int(deprecated or 0)

    def genesis_keyed(self, account):
        return self.keyless_from is None or account < self.keyless_from or account in self.genesis_opened

    def keyed(self, account):
        """auth.cuh root_keyed: a key at genesis, or a moved cursor (only an OPEN moves a keyless slot's)."""
        c = self.cursor(account)
        return self.genesis_keyed(account) or bool(c[0] or c[1])

    def bucket(self, slot):
        return self.pending.setdefault(slot % (PENDING_KEYS // PENDING_WAYS), [])

    def entry(self, named, slot):
        return next((e for e in self.bucket(slot) if e['hash'] == named and e['slot'] == slot), None)

    def key_part(self, index, named, slot, part, position):
        """An applied KEY part (auth.cuh apply_key): kept under its key hash and the slot it names."""
        e = self.entry(named, slot)
        if e is None:
            e = dict(at=position, hash=named, slot=slot, parts=[None, None])
            bucket = self.bucket(slot)
            if len(bucket) < PENDING_WAYS:
                bucket.append(e)
            else:
                bucket[min(range(len(bucket)), key=lambda i: bucket[i]['at'])] = e
        if e['parts'][index] is None:
            e['parts'][index] = part
            if all(e['parts']) and hashlib.sha256((e['parts'][0] + e['parts'][1])[:897]).digest() != named:
                self.bucket(slot).remove(e)

    def joined(self, named, slot):
        """The key both parts of `named` pending for `slot` join to, or None (KEY_INCOMPLETE)."""
        e = self.entry(named, slot)
        return (e['parts'][0] + e['parts'][1])[:897] if e and all(e['parts']) else None

    def open(self, account, named, slh=None):
        """An applied OPEN (or OPEN_PAIR, with its SLH-DSA half `slh`): the key installed, the cursor at 1, the opened
        root moved (an OPEN_PAIR's pair step), the parts dropped."""
        if self.joined(named, account) is None:
            # The chain admits an OPEN only with both KEY parts pending (KEY_INCOMPLETE otherwise): a replay without
            # them missed a KEY row. Refused before anything changes (it was list.remove on a missing entry).
            raise RuntimeError(f'an OPEN of slot {account} whose KEY parts the replay does not hold')
        self.opened[account] = self.joined(named, account)
        self.opened_init[account] = self.opened[account]
        if slh is not None:
            self.opened_slh[account] = slh
            self.opened_root = pair_step(self.opened_root, False, account, named, slh)
        else:
            self.opened_root = CM.opened_step(self.opened_root, account, named)
        self.bucket(account).remove(self.entry(named, account))
        self.consume(account)
        self.cursor(account)[2] = 0         # the funding tag (auth.cuh open_funded): no revocation from here on

    def fund(self, account, named):
        """An opening deposit that credited keyless slot `account` (bridge_chain.cuh): the slot is bound to the key
        whose sha256 is `named` (its cursor's third word holds BV.funding_tag; auth.cuh open_funded)."""
        self.cursor(account)[2] = BV.funding_tag(named)

    def funded_for(self, account):
        """The funding tag of keyless slot `account` (0: no opening deposit or opening transfer funded it)."""
        return 0 if self.keyed(account) else self.cursor(account)[2]

    def open_funded(self, account, named, received=None, faucet=False):
        """auth.cuh open_funded: whether an OPEN (or OPEN_PAIR) of keyless slot `account` with the key whose sha256 is
        `named` may apply: a funding event bound the slot to that key (its funding word nonzero and the key's
        funding_tag: an opening deposit that credited it, or an opening transfer's credit, the shared-USDC spec
        section 10); else UNFUNDED. `received` (the slot's Solana inbound total) no longer counts: a slot funded by
        transfer keeps it 0. A test faucet's chain (`faucet`: the build's TC_TEST_FAUCET and the genesis flag) opens
        unfunded."""
        tag = self.funded_for(account)
        return bool(faucet) or (tag != 0 and tag == BV.funding_tag(named))

    def transfer_slot(self, requested, tag, collateral):
        """The slot a transfer credit with open tag `tag` credits (BV.transfer_slot over this authority and the
        market's `collateral(slot)`), None when no slot qualifies (the card refuses it ACCOUNT_TAKEN, no position)."""
        return BV.transfer_slot(requested, tag, self.roots, self.keyed, self.funded_for, collateral)

    def open_target(self, account, collateral):
        """A slot an opening transfer may bind for a key that has none yet (bridge_chain.cuh open_target with a fresh
        tag), so free-account's hint: keyless, bound to no key's funding, and empty (`collateral`, its row's)."""
        return not self.keyed(account) and not self.funded_for(account) and not collateral

    def bind(self, account, tag):
        """An applied opening transfer credited keyless slot `account`: its funding word is the OUT's open tag."""
        self.cursor(account)[2] = tag

    def root_public(self, account):
        """The account's Falcon root key this term, when it moved this term (a ROOT_CHANGE, an OPEN); None: the
        genesis key (the authority's)."""
        return self.changed.get(account) or self.opened.get(account)

    def slh(self, account):
        """The account's SLH-DSA half (32 bytes), or None for a Falcon-only root: a ROOT_CHANGE's this term, else an
        OPEN_PAIR's, else the genesis one."""
        half = self.changed_slh[account] if account in self.changed else (
            self.opened_slh.get(account) if account in self.opened else self.genesis_slh.get(account))
        return half if half and any(half) else None

    def change(self, account, nonce, named, slh):
        """An applied ROOT_CHANGE (auth.cuh apply_with): the slot's root is the new pair (its Falcon key the joined KEY
        parts of `named`, its half `slh`, zero for Falcon-only), the opened root takes the change record, every session
        of the account is revoked, the watermark set, the parts consumed, the root nonce used."""
        key = self.joined(named, account)
        if key is None:
            raise RuntimeError(f'a ROOT_CHANGE of slot {account} whose KEY parts the replay does not hold')
        self.opened.pop(account, None)       # the export names a slot once: its changed key (service_state)
        self.opened_slh.pop(account, None)
        self.changed[account], self.changed_slh[account] = key, slh
        self.opened_root = pair_step(self.opened_root, True, account, named, slh)
        for v in self.sessions:
            if v['account'] == account:
                v['active'] = 0
        self.cursor(account)[2] = nonce + 1
        self.bucket(account).remove(self.entry(named, account))
        self.consume(account)
        return CONTROL_OK

    # -- backup contexts (auth.cuh backup_find / backup_take / backup_open) --
    def backup_bucket(self, account):
        return self.backup.setdefault(account % (BACKUP_CONTEXTS // BACKUP_WAYS), [])

    def backup_find(self, account):
        return next((c for c in self.backup_bucket(account) if c['account'] == account), None)

    def backup_open(self, account, nonce, request, position):
        """A paired root's request opened (or replaced) the account's context at `position`: it keeps the request (its
        signed bytes), its id and R commitment; no root nonce is used."""
        signed = request[:F.HEADER_BYTES + struct.unpack_from('<I', request, 96)[0]]
        c = dict(at=position, account=account, nonce=nonce, id=F.request_id(signed), signed=signed,
                 commitment=signed[76:80] + signed[100:104], pieces=0)
        bucket = self.backup_bucket(account)
        old = self.backup_find(account)
        if old is not None:
            bucket[bucket.index(old)] = c
        elif len(bucket) < BACKUP_WAYS:
            bucket.append(c)
        else:      # a full bucket: the context opened longest ago makes way
            bucket[min(range(len(bucket)), key=lambda i: bucket[i]['at'])] = c
        return c

    def backup_done(self, account):
        c = self.backup_find(account)
        if c is not None:
            self.backup_bucket(account).remove(c)
        return c

    def cursor(self, account):
        return self.cursors.setdefault(account, [0, 0, 0])

    def find(self, account, session):
        return next((v for v in self.sessions if v['account'] == account and v['id'] == session), None)

    @staticmethod
    def window(v, n):
        """'free', 'used' or 'dead' (auth.cuh window_state)."""
        top, used = v['top'], v['used']
        if n == (1 << 64) - 1:
            return 'dead'
        if not top or n >= top:
            return 'free'
        below = top - 1 - n
        if not below:
            return 'used'
        if below > NONCE_WINDOW:
            return 'dead'
        return 'used' if used >> (below - 1) & 1 else 'free'

    @staticmethod
    def use(v, n):
        """auth.cuh window_use (n is free in v)."""
        top = v['top']
        if not top:
            v['top'], v['used'] = n + 1, 0
        elif n >= top:
            d = n - (top - 1)
            v['used'] = ((v['used'] << d) | 1 << (d - 1)) & (1 << 64) - 1 if d < NONCE_WINDOW else (
                1 << (NONCE_WINDOW - 1) if d == NONCE_WINDOW else 0)
            v['top'] = n + 1
        elif n + 1 != top and top - 1 - n <= NONCE_WINDOW:
            v['used'] |= 1 << (top - 2 - n)

    def root_admission(self, account, nonce):
        """A root-signed request's nonce against the account's cursor: None (it is the next) or the refusal."""
        c = self.cursor(account)
        return ALREADY_EXECUTED if nonce < c[0] else NONCE_GAP if nonce > c[0] else None

    def session_admission(self, account, session, nonce):
        v = self.find(account, session)
        if v is None:
            return UNKNOWN_SESSION
        if not v['active']:
            return REVOKED_SESSION
        state = self.window(v, nonce)
        return ALREADY_EXECUTED if state == 'used' else NONCE_EXPIRED if state == 'dead' else None

    def consume(self, account):
        c = self.cursor(account)
        if c[0] == (1 << 64) - 1:
            c[1] = 1
        else:
            c[0] += 1

    def grant(self, account, nonce, key, position, scheme=F.SCHEME_ED25519):
        """An applied grant (root nonce `nonce`, session id = nonce): its control result. `key`: the Ed25519 key, or
        for a GRANT_KEYED 0x02 (docs/keys-and-identity.md) sha256 of the Falcon key, whose two KEY
        parts the chain held for the account (the session keeps the key, service_state's `falcon_key`, and the parts
        are consumed when it installs; a control result keeps them, auth.cuh apply_with), and the way of the card's key
        table it is in (`way`)."""
        c = self.cursor(account)
        joined = None
        if scheme == F.SCHEME_FALCON:
            joined = self.joined(key, account)
            if joined is None:
                raise RuntimeError(f'a GRANT_KEYED of slot {account} whose KEY parts the replay does not hold')
        elif scheme != F.SCHEME_ED25519:
            raise RuntimeError(f'the chain applied a grant of scheme {scheme} (SCHEME_REFUSED takes no position)')
        slot = len(self.sessions)
        if self.capacity is not None and slot >= self.capacity:
            revoked = [i for i, v in enumerate(self.sessions) if not v['active']]
            slot = min(revoked, key=lambda i: self.sessions[i]['granted_at']) if revoked else None
        if nonce < c[2]:
            control = GRANT_BEFORE_REVOKE
        elif slot is None:
            control = NO_FREE_SLOT
        else:
            control = CONTROL_OK
            v = dict(account=account, active=1, id=nonce, granted_at=position, key=key.hex(), top=0, used=0)
            if joined is not None:
                # Its key's way in the card's table (auth.cuh apply_with, service_state): the one the session it
                # replaces in this slot does not use; 0 for a new slot or one an Ed25519 session held.
                old = self.sessions[slot] if slot < len(self.sessions) else {}
                way = 1 - old.get('way', 0) if old.get('scheme') == F.SCHEME_FALCON else 0
                v.update(scheme=F.SCHEME_FALCON, way=way, falcon_key=joined.hex())
                self.bucket(account).remove(self.entry(key, account))
            if slot == len(self.sessions):
                self.sessions.append(v)
            else:
                self.sessions[slot] = v
        self.consume(account)
        return control

    def revoke(self, account, nonce, session):
        v = self.find(account, session)
        if v is not None:
            v['active'] = 0
        self.cursor(account)[2] = nonce + 1
        self.consume(account)
        return CONTROL_OK if v is not None else SESSION_NOT_FOUND

    def sparse_cursors(self):
        return {str(a): list(row) for a, row in sorted(self.cursors.items()) if any(row)}

    def opened_hex(self):
        return {str(a): k.hex() for a, k in sorted(self.opened.items())}

    def moved_slh_hex(self):
        """The non-zero SLH halves of the slots this term moved (service_state root_slh)."""
        halves = {a: self.opened_slh.get(a) for a in self.opened}
        halves.update(self.changed_slh)
        return {str(a): h.hex() for a, h in sorted(halves.items()) if h and any(h)}

    def words(self, settlement=None, credit=None, oracle=None):
        # A TC_CREDIT market's line after the settlement record (service_state format v5); none: format v4 as before.
        # A TC_ORACLE_CASH market's two oracle totals after the line (format v6).
        moved = {}
        if self.changed or self.opened_slh:      # paired roots and root changes (else the words are as before)
            moved = dict(changed={str(a): k.hex() for a, k in sorted(self.changed.items())},
                         root_slh=self.moved_slh_hex())
            init_keys = {str(a): self.opened_init[a].hex() for a in sorted(self.changed) if a in self.opened_init}
            if init_keys:
                moved['opened_init'] = init_keys
        if self.deprecated:          # the market's deprecated schemes follow the opened root (service_state)
            moved['deprecated'] = self.deprecated
        return SS.authority_words(self.sparse_cursors(), self.sessions, self.roots, self.opened_hex(),
                                  self.opened_root.hex() if any(self.opened_root) else None, settlement,
                                  **({} if credit is None else {'credit': credit}),
                                  **({} if oracle is None else {'oracle': oracle}), **moved)


def pair_step(root, change, account, named, slh):
    """auth.cuh pair_step: an OPEN_PAIR or a ROOT_CHANGE into the opened root, sha256(domain || root || account (u32 LE)
    || sha256(Falcon key) || SLH key), domain "amoeba/tensor/opened-pair/v1" or "amoeba/tensor/root-change/v1"."""
    domain = F.pad32('amoeba/tensor/root-change/v1' if change else 'amoeba/tensor/opened-pair/v1')
    return hashlib.sha256(domain + root + struct.pack('<I', account) + named + slh).digest()


class Market:
    """oracle.Book in chain position order, with times, fills and the resting book for display, and the authority
    (Authority). A term continues the chain's positions from `executed`, with the resting orders (each at its own
    position) and the authority it opens with: the chain's committed state, which the sink loads as it is."""

    def __init__(self, collateral, net=None, mark=None, received=None, sent=None, faucet=False, executed=0,
                 resting=None, cursors=None, sessions=None, keyless_from=None, opened=None, settlement=None,
                 credit=None, root_slh=None, deprecated=0, oracle=None, terms=None, transfer=None, market_id=None):
        self.previous_mark = mark
        # The term's terms (its manifest's: the chain's, genesis.py opening_terms); genesis.TERMS without one.
        self.terms = list(terms or G.TERMS)
        lo, vpt, k = self.terms
        self.book = Book(k, vpt, lo, accounts=len(collateral), capacity=SS.market_orders(len(collateral)))
        zeros = [0] * len(collateral)
        for account, row in enumerate(zip(net or zeros, collateral, sent or zeros, received or zeros)):
            self.book.rows[account][:] = row          # net, collateral, sent, received (oracle.Book rows)
        self.book.total = sum(collateral)
        for o in sorted(resting or [], key=lambda o: o['position']):
            level = self.book.levels.get((o['side'], o['price']))
            if level is None:
                level = self.book.levels[(o['side'], o['price'])] = []
                insort(self.book.prices[o['side']], o['price'])
            level.append([o['position'], o['account'], o['remaining']])
            self.book.orders += 1
            self.book.agg[o['account']][2 * o['side']] += o['remaining']
            self.book.agg[o['account']][2 * o['side'] + 1] += o['remaining'] * o['price']
        self.authority = Authority(len(collateral), cursors, sessions, keyless_from=keyless_from, opened=opened,
                                   root_slh=root_slh, deprecated=deprecated)
        self.faucet = faucet
        self.opening = list(collateral)
        self.position = self.book.pos = int(executed or 0)
        # A paired root's request applied at its last piece's position: position -> the request's signed bytes (the
        # row there, so its proof, is the piece's; Chain.proven_withdraw).
        self.backup_applied = {}
        self.fills = []            # dicts, oldest first
        self.placed = {}           # order position -> ms
        self.applied = 0
        # The market's settlement record (service_state.SETTLE_FIELDS; None: Open), carried in the opening as the
        # sink carries it, and moved by a close or settle import (oracle_gateway.apply_import).
        self.settlement = settlement
        if settlement:
            self.book.phase, self.book.s = settlement['phase'], settlement['s']
        # A TC_CREDIT market's line (docs/markets.md; genesis.CREDIT_FIELDS), carried in the
        # opening: None for a market without one (its opening hashes as before).
        self.credit = dict(credit) if credit else None
        if credit:
            book = self.book
            book.credit_owner, book.credit_limit, book.short_d, book.short_r = (int(credit[k]) for k in G.CREDIT_FIELDS)
        # A TC_ORACLE_CASH market's two totals (docs/oracle.md), carried in the opening after
        # the credit line: None for a market without them (its opening hashes as before).
        self.oracle_cash = oracle is not None
        if oracle is not None:
            self.book.oracle_in, self.book.oracle_out = int(oracle['oracle_in']), int(oracle['oracle_out'])

        self.transfer = None
        if transfer is not None:
            SS.encode_transfer(transfer, market_id, len(collateral), collateral, self.book.phase == 2 and self.book.short_d)
            self.market_id = market_id
            registry = BV.parse_group(bytes.fromhex(transfer['group']))
            self.home = registry['home']
            self.peers = {m: (r, c) for m, r, c in registry['peers']}
            self.lanes = {lane['marketId']: dict(lane) for lane in transfer['lanes']}
            self.book.par = {row['account']: int(row['atoms']) for row in transfer['par']}
            self.transfer = dict(transfer, lanes=list(self.lanes.values()))

    def move(self, request, inbound):
        book = self.book
        if inbound:
            _, _, requested, source, seq, amount, _, _, tag = BV.parse_transfer_request(request)
            lane = self.lanes[source]
            if seq != int(lane['inSeq']) + 1:
                raise ValueError('committed transfer credit has another sequence')
            # An opening transfer (T != 0; the shared-USDC spec, section 10) credits the requested slot only
            # when it is keyless and unbound or bound to T, else the next such slot; the chain gives one no slot takes
            # no position (ACCOUNT_TAKEN), so a committed one always has its slot.
            account = self.authority.transfer_slot(requested, tag, lambda a: book.rows[a][1])
            if account is None:
                raise RuntimeError(f'the chain applied an opening transfer credit (seq {seq}) no slot can take')
            out = book.apply(('transfer_in', account, amount))
            if not out[0]:
                lane.update(inSeq=str(seq), inFrom=str(int(lane['inFrom']) + amount))
                if tag:
                    self.authority.bind(account, tag)
        else:
            debit = BV.parse_transfer_out(request)
            account, dest, da, amount, tag = (debit[k] for k in ('account', 'dest_market', 'dest_account', 'amount',
                                                                 'tag'))
            self.authority.consume(account)
            peer = self.peers.get(dest)
            reason = 0
            if not peer or dest == self.market_id or debit['dest_chain'] != peer[1]:
                reason = 3
            elif da >= peer[0]:
                reason = 5
            elif not amount or (tag and amount < BV.OPEN_TRANSFER_MIN):   # an opening transfer: at least 1 USDC
                reason = 8
            elif int(self.lanes[dest]['outSeq']) == (1 << 64) - 1:
                reason = 12
            if reason:
                book.fills = []
                book.pos += 1
                out = (1, reason, 0, 0, 0, 0)
            else:
                out = book.apply(('transfer_out', account, amount))
                if not out[0]:
                    lane = self.lanes[dest]
                    seq, after = int(lane['outSeq']) + 1, int(lane['outTo']) + amount
                    fact = BV.transfer_fact(self.peers[self.market_id][1], peer[1], self.market_id, dest,
                                            account, da, seq, amount, after, BV.request_id(request), tag)
                    previous = bytes.fromhex(lane['outTip'])
                    self.last_transfer = (previous, fact)
                    tip = BV.sha(BV.XFER_LINK + previous + fact)
                    lane.update(outSeq=str(seq), outTo=str(after), outTip=tip.hex())
        return dict(kind='transfer-in' if inbound else 'transfer-out', wire_kind=13 if inbound else F.CASH,
                    **dict(zip(('status', 'reason', 'fills', 'filled', 'rested', 'notional'), out)))

    def skip_to(self, position):
        """Open clients: positions up to `position` hold other clients' requests, which this gateway never sees
        (docs/transactions.md); the replay goes on without them."""
        self.book.pos += position - self.position
        self.position = position

    def align(self, position):
        """After a row the replay refused although the chain applied it (Chain.commit counts it a mismatch): the
        replay goes on at the chain's next position."""
        self.position = self.book.pos = position

    @classmethod
    def of(cls, manifest, mark=None):
        # A manifest from before the carried state (no 'executed') lists resting orders the gateway placed again
        # (its ledger holds them): none rests at its opening.
        carried = 'executed' in manifest
        return cls(manifest['collateral'], manifest.get('net'), mark, manifest.get('received'), manifest.get('sent'),
                   bool(manifest.get('test_faucet')), manifest.get('executed') or 0,
                   manifest.get('resting') if carried else None,
                   manifest.get('cursors'), manifest.get('sessions'), manifest.get('keyless_from'),
                   manifest.get('opened'), manifest.get('settlement'), credit_of(manifest),
                   genesis_slh(manifest), manifest.get('deprecated') or 0, oracle_of(manifest), manifest.get('terms'),
                   manifest.get('marketTransfer'), manifest.get('market'))

    def apply(self, position, request, ms, backup=False):
        """One applied request at its chain position. Returns the outcome dict. A paired root's request opens its
        backup context (an AWAITING_BACKUP control at its position, docs/keys-and-identity.md); its pieces take
        positions; the last piece applies the request (`backup`) at the last piece's position."""
        if position != self.position + 1:
            raise RuntimeError(f'chain position {position} after {self.position}: a committed request is missing')
        kind, _, account, _, nonce, session = struct.unpack_from('<IIIIQQ', request, 64)
        self.position = position
        self.applied += 1
        book = self.book
        if kind in (KEY, OPEN, F.OPEN_PAIR):
            book.pos += 1
            book.fills = []
            named = request[F.HEADER_BYTES:F.HEADER_BYTES + 32]
            if kind == KEY:
                self.authority.key_part(nonce, named, account,
                                        request[F.HEADER_BYTES + 32:F.HEADER_BYTES + 32 + KEY_PART], position)
            else:
                self.authority.open(account, named, request[F.HEADER_BYTES + 32:F.HEADER_BYTES + 64]
                                    if kind == F.OPEN_PAIR else None)
            return dict(kind='key' if kind == KEY else 'open', control=CONTROL_OK,
                        **({'wire_kind': kind} if kind == F.OPEN_PAIR else {}))
        if kind == F.SLH_PART:
            c = self.authority.backup_find(account)
            if c is None or c['nonce'] != nonce or c['pieces'] != session or c['id'] != request[104:136]:
                raise RuntimeError(f'position {position}: an SLH_PART the replay holds no context for (account '
                                   f'{account}, piece {session})')
            if session + 1 < F.SLH_PIECES:
                c['pieces'] += 1
                book.pos += 1
                book.fills = []
                return dict(kind='slh-part', control=AWAITING_BACKUP, wire_kind=F.SLH_PART)
            # The last piece: the context's request applies here (its Falcon signature was checked when it opened).
            self.position -= 1
            self.applied -= 1
            self.backup_applied[position] = c['signed']
            out = self.apply(position, c['signed'] + b'\2\0\0\0', ms, backup=True)
            self.authority.backup_done(account)
            return out
        if kind in ROOT_KINDS and not backup and self.authority.slh(account) is not None:
            book.pos += 1
            book.fills = []
            self.authority.backup_open(account, nonce, request, position)
            return dict(kind='backup', control=AWAITING_BACKUP, wire_kind=kind)
        if kind == F.ROOT_CHANGE:
            book.pos += 1
            book.fills = []
            control = self.authority.change(account, nonce, request[F.HEADER_BYTES:F.HEADER_BYTES + 32],
                                            request[F.HEADER_BYTES + 32:F.HEADER_BYTES + 64])
            return dict(kind='root-change', control=control, wire_kind=kind)
        if kind in (F.GRANT, F.GRANT_KEYED, F.REVOKE):
            book.pos += 1
            book.fills = []
            if kind == F.GRANT:
                control = self.authority.grant(account, nonce, request[F.HEADER_BYTES:F.HEADER_BYTES + 32], position)
            elif kind == F.GRANT_KEYED:     # scheme byte, 31 zeros, the key (Ed25519) or its hash (Falcon)
                control = self.authority.grant(account, nonce, request[F.HEADER_BYTES + 32:F.HEADER_BYTES + 64],
                                               position, request[F.HEADER_BYTES])
            else:
                control = self.authority.revoke(account, nonce, session)
            out = dict(kind='revoke' if kind == F.REVOKE else 'grant', control=control)
            return dict(out, wire_kind=kind) if kind == F.GRANT_KEYED else out    # its reply row's kind byte, 15
        if self.transfer is not None:
            if kind == BV.TRANSFER_KIND and request[:32] == BV.XFER_REQUEST:
                return self.move(request, True)
            if kind == F.CASH and request[105] == 12:
                return self.move(request, False)
        if kind == BV.DEPOSIT_KIND:
            # A deposit the validators observed (kind 12, bridge_chain.cuh): the chain checked the quorum; the
            # market credits total - received, as a deposit, with or without the faucet.
            _, _, account, total, _ = BV.parse_deposit(request)
            home = self.transfer is not None and self.home == self.market_id
            out = book.apply(('home_deposit' if home else 'deposit', account, total))
            if book.pos != position:
                raise RuntimeError(f'reader position {book.pos} differs from the chain position {position}')
            named = BV.deposit_key_hash(request)
            if named is not None and book.rows[account][3]:
                self.authority.fund(account, named)     # an opening deposit binds the keyless slot to its key
            status, reason, fills, filled, rested, notional = out
            return dict(kind='bridge-in', status=status, reason=reason, fills=fills, filled=filled, rested=rested,
                        notional=notional)
        if kind == OG.IMPORT_KIND:
            # A close or settle import (kind 7) the chain applied: its card's ring held the row (oracle_gateway.py).
            return OG.apply_import(self, position, request)
        if kind in WORM_KINDS and request[:32] == BV.AUTH_DOMAIN and getattr(self, 'worm', None) is not None:
            # A worm event (TC_WORM_GUARD; traffic/worm_events.py is its independent statement).
            import worm_events as W
            table, genesis, market_id = self.worm
            book.pos = position - 1
            admission, head = W.apply(book, table, genesis, market_id, request)
            if admission != W.APPLIED:
                raise RuntimeError(f'the chain applied a worm event at {position} the replay refuses ({admission})')
            book.fills = []
            _, status, fills, filled, rested, notional = head
            counts = self.__dict__.setdefault('worm_counts', {})
            names = {4: 'placed', 5: 'omitted', 6: 'planned', 7: 'unchanged', 8: 'withdrawn'}
            key = f"{'section' if kind == WORM_KINDS[0] else 'quote'}-{names.get(status, status)}"
            counts[key] = counts.get(key, 0) + 1
            return dict(kind='worm' if kind == WORM_KINDS[0] else 'worm-place', status=status, reason=0, fills=fills,
                        filled=filled, rested=rested, notional=notional)
        if kind not in (F.TRADE, F.CASH):
            raise RuntimeError(f'request kind {kind} is not one this reader knows')
        if kind == F.CASH:
            self.authority.consume(account)
        else:
            v = self.authority.find(account, session)
            if v is not None:      # (always, on the chain; a ledger from before the carried state may lack grants)
                self.authority.use(v, nonce)
        _, op, side, _, _, account, price, qty, _, _, target, amount, r1, r2 = F.TRADE_BODY.unpack_from(
            request, F.HEADER_BYTES)
        if kind == F.CASH:
            if (r1 or r2) and op != OP_WITHDRAW:
                # auth_wire.cuh parse: only a withdraw carries a destination commitment (reserved[1..2])
                raise RuntimeError(f'position {position}: a cash op {op} with reserved[1..2] is not one the chain admits')
            if op == OP_DEPOSIT and not self.faucet:
                book.pos += 1
                book.fills = []
                out = [1, UNKNOWN_OP, 0, 0, 0, 0]     # do_cash: no faucet, no deposit
            elif op in (OP_DEPOSIT, OP_WITHDRAW):
                out = book.apply(('deposit' if op == OP_DEPOSIT else 'withdraw', account, amount))
            elif op == OP_ORACLE_IN and self.oracle_cash:
                out = book.apply(('oracle_in', account, amount))   # into the oracle (docs/oracle.md)
            else:
                raise RuntimeError(f'cash op {op} is not one this reader knows')
            if book.pos != position:
                raise RuntimeError(f'reader position {book.pos} differs from the chain position {position}')
            status, reason, fills, filled, rested, notional = out
            return dict(kind={OP_DEPOSIT: 'deposit', OP_ORACLE_IN: 'oracle-in', OP_WITHDRAW: 'withdraw'}[op], status=status,
                        reason=reason, fills=fills,
                        filled=filled, rested=rested, notional=notional)
        if op == F.OP_LIMIT:
            out = book.apply(('limit', account, side, price, qty))
        elif op == F.OP_CANCEL:
            out = book.apply(('cancel', account, side, price, target))
        else:
            raise RuntimeError(f'trade op {op} is not one this reader knows')
        if book.pos != position:
            raise RuntimeError(f'reader position {book.pos} differs from the chain position {position}')
        for n, (maker_position, maker, fill_price, take) in enumerate(book.fills):
            self.fills.append(dict(n=n, taker_position=position, maker_position=maker_position, taker=account,
                                   maker=maker, side=side, price=fill_price, qty=take, ms=ms))
        if op == F.OP_LIMIT and out[0] == 0 and out[4]:
            self.placed[position] = ms
        status, reason, fills, filled, rested, notional = out
        return dict(kind='limit' if op == F.OP_LIMIT else 'cancel', status=status, reason=reason, fills=fills,
                    filled=filled, rested=rested, notional=notional)

    def resting(self):
        out = []
        for (side, price), level in self.book.levels.items():
            for position, account, remaining in level:
                out.append(dict(position=position, account=account, side=side, price=price, remaining=remaining))
        out.sort(key=lambda r: r['position'])
        return out

    def mark(self):
        return self.fills[-1]['price'] if self.fills else self.previous_mark

    def state_words(self, accounts):
        """The replay's state in the validators' export layout (service_state.py), `accounts` market rows; a TC_CREDIT
        market's export carries its line (format v5, after the settlement record)."""
        words = SS.replay_words(self.book.state_words(), accounts,
                                self.authority.words(self.settlement, self.credit_words(), self.oracle_totals))
        if self.transfer is None:
            return words
        self.transfer['par'] = [dict(account=a, atoms=str(v)) for a, v in sorted(self.book.par.items())]
        collateral = [row[1] for row in self.book.rows]
        return words + SS.encode_transfer(self.transfer, self.market_id, len(collateral), collateral,
                                          self.book.phase == 2 and self.book.short_d)

    @property
    def oracle_totals(self):
        """The oracle's two totals as the export carries them (service_state.authority_words `oracle`, format v6), None
        for a market without oracle cash."""
        if not self.oracle_cash:
            return None
        return dict(oracle_in=self.book.oracle_in, oracle_out=self.book.oracle_out)

    def credit_words(self):
        """The line as the export carries it (service_state.authority_words `credit`, format v5), None without one."""
        if self.credit is None:
            return None
        b = self.book
        return dict(credit_owner=None if b.credit_owner == G.NO_CREDIT_OWNER else b.credit_owner,
                    credit_limit=b.credit_limit, short_d=b.short_d, short_r=b.short_r)


def deprecated_from(schemes, term):
    """The deprecated-scheme set (bit 1 << id) the gateway's genesis for `term` takes: --deprecate's schemes, and (TEST:
    L1SVC_TEST_DEPRECATE="SCHEME[,SCHEME]@TERM") schemes first deprecated by the genesis of a later term, so a host test
    can carry a session into a term whose genesis deprecates its scheme. For a term after a chain's first, the service
    asks the term before's validators for it (request_deprecation, certified by their identity keys), as an operator
    does with POST /v1/l1/admin/deprecate (docs/keys-and-identity.md)."""
    out = sum(1 << F.SCHEMES[s] for s in set(schemes))
    test = os.environ.get('L1SVC_TEST_DEPRECATE', '')
    if test:
        names, _, first = test.partition('@')
        if term >= int(first or 1):
            out |= sum(1 << F.SCHEMES[s] for s in names.split(',') if s)
    return out


def carried_roots(manifest, chain, authority=None, chain_id=None):
    """The roots a term's end carries into the next genesis (docs/keys-and-identity.md): `opened` (keyless slots
    that have a key), `changed` (keyed slots whose ROOT_CHANGE replaced their genesis key), `root_slh` (every paired
    root's SLH-DSA half), and `bridge_recipients` (immutable 32-byte Solana bridge recipients for every slot that ever
    ran ROOT_CHANGE), the term's own moves (service_state.parse) over its genesis's. A slot a ROOT_CHANGE moved keeps
    only the half that change named (none: Falcon-only from then on)."""
    keyless_from = manifest.get('keyless_from')
    opened, changed = dict(manifest.get('opened') or {}), dict(manifest.get('changed') or {})
    halves = dict(manifest.get('root_slh') or {})
    moved_slh = chain.get('root_slh') or {}
    for a, key in (chain.get('opened') or {}).items():
        opened[a] = key
        halves.pop(a, None)
        if a in moved_slh:
            halves[a] = moved_slh[a]
    for a, key in (chain.get('changed') or {}).items():
        (opened if keyless_from is not None and int(a) >= keyless_from else changed)[a] = key
        halves.pop(a, None)
        if a in moved_slh:
            halves[a] = moved_slh[a]
    bridge_recipients = (SS.carried_bridge_recipients(manifest, chain, authority, chain_id)
                         if chain_id is not None else dict(manifest.get('bridge_recipients') or {}))
    return dict(opened=opened, **({'changed': changed} if changed else {}), **({'root_slh': halves} if halves else {}),
                **({'bridge_recipients': bridge_recipients} if bridge_recipients else {}))


def genesis_slh(manifest):
    """The genesis roots' SLH-DSA halves {account: hex} a term opens with: its opening's `root_slh` (genesis.py puts them in
    the description's SLH section; docs/keys-and-identity.md); none for a Falcon-only genesis."""
    return dict(manifest.get('root_slh') or {})


def credit_of(state):
    """A TC_CREDIT market's four credit words from an opening, a manifest, an end record or a parsed export (the
    manifest keys of genesis.CREDIT_FIELDS, or a parsed export's `credit` dict), or None for a market without them."""
    state = state or {}
    source = state.get('credit') if isinstance(state.get('credit'), dict) else state
    if 'credit_owner' not in source:
        return None
    # service_state.parse names no owner None (the card's CREDIT_NONE); the opening carries the word itself.
    owner = source['credit_owner']
    return dict({k: int(source.get(k) or 0) for k in G.CREDIT_FIELDS},
                credit_owner=G.NO_CREDIT_OWNER if owner is None else int(owner))


def reanchor_recipients(last, end, chain=None):
    """The bridge recipients a re-anchored chain must keep (docs/bridge.md), {str(account): hex}: the end's carried
    ones (ROOT_CHANGE's, immutable) and, for every other keyed account
    that moved money through the bridge (sent or received) or opened on the chain, sha256(domain || the OLD chain id ||
    its key now), as the card derived it until the re-anchor. Its key: the slot's opened key, else its genesis key in
    the last term's authority (a ROOT_CHANGE's slot is pinned already). `chain` (hex): the chain id the new pins name
    instead of the end's (the operator's --reanchor-bridge-chain-of: a chain re-anchored before pins were kept)."""
    pins = dict(end.get('bridge_recipients') or {})
    old_chain = chain or end.get('chain')
    if not old_chain:
        return pins
    chain_id = bytes.fromhex(old_chain)
    opened = {str(a): bytes.fromhex(k) for a, k in (end.get('opened') or {}).items()}
    rows = list(zip(end.get('received') or [], end.get('sent') or []))
    used = {str(a) for a, (r, s_) in enumerate(rows) if r or s_}
    want = sorted((used | set(opened)) - set(pins), key=int)
    genesis_keys = None
    for a in want:
        key = opened.get(a)
        if key is None:
            if genesis_keys is None:
                manifest = json.loads((last / 'genesis' / 'manifest.json').read_text())
                authority = last / 'genesis' / 'authority.bin'
                genesis_keys = (SS.authority_root_keys(authority.read_bytes(),
                                                       manifest.get('accounts') or len(end['collateral']))
                                if authority.exists() else [])
            key = genesis_keys[int(a)] if int(a) < len(genesis_keys) else None
        if key is None or len(key) != F.FALCON_PUBLIC or key[0] != 9:
            continue                      # a keyless slot: no key, no recipient (its counters came from a test faucet)
        pins[a] = SS.bridge_recipient(chain_id, key).hex()
    return dict(sorted(pins.items(), key=lambda kv: int(kv[0])))


def oracle_of(state):
    """A TC_ORACLE_CASH market's two totals (docs/oracle.md) from an opening, a manifest, an end record
    or a parsed export (top-level oracle_in / oracle_out, or a parsed export's `oracle` dict), or None without them."""
    state = state or {}
    source = state.get('oracle') if isinstance(state.get('oracle'), dict) else state
    if 'oracle_in' not in source:
        return None
    return dict(oracle_in=int(source['oracle_in'] or 0), oracle_out=int(source.get('oracle_out') or 0))



# ---- one term ---------------------------------------------------------------------------------------------------
class Term:
    def __init__(self, number, directory, manifest, mark=None):
        self.number, self.directory, self.manifest = number, directory, manifest
        self.genesis = bytes.fromhex(manifest['genesis'])
        # The chain id every request of this term signs (docs/runtime.md): term 1's genesis.
        self.chain = bytes.fromhex(manifest.get('chain_id') or manifest['genesis'])
        self.market = Market.of(manifest, mark)
        self.ledger = (directory / 'ledger.jsonl').open('a', buffering=1)
        self.ranges = {}           # k -> dict(width, rows: set of row indices, ids: {row: identity})
        self.highest_range = -1
        # Result certificates (decision 3): the chain id (CHAIN_ID_FIELD, else the genesis id), the validators'
        # hot keys (start_term), each range's verified certificate, and reply rows held until it comes.
        self.chain_id = bytes.fromhex(manifest.get(CHAIN_ID_FIELD) or manifest['genesis'])
        self.cert_keys = self.cert_weights = None
        self.certs = {}            # k -> verify_certificate's dict
        self.held = {}             # k -> [(pending, reply)] waiting for the range's certificate
        self.cert_refused = {}     # reason -> count
        self.cert_signed = [0] * VALIDATORS   # certified ranges each validator signed
        self.cert_last_refusal = None
        # Row proofs: the parts that came per (k, row), rows proven, refusals by reason (a row counted once), and the
        # chain positions of proven applied rows with their request's SHA-256 (the bridge pays out only those).
        self.proof_parts = {}
        self.busy = 0             # TC/api-busy/v1 refusals (the range ring's drops) this term
        self.proven = 0
        self.proof_refused = {}
        self.proof_refused_rows = set()
        self.proof_last_refusal = None
        self.proven_positions = {}
        self.started_ms = int(time.time() * 1000)
        self.open = False
        self.proc = None
        self.run_dir = directory / 'run'
        self.leader = None
        self.mismatches = 0
        self.foreign = 0            # open clients: positions of other clients' requests the replay skipped
        self.applied_range = 0      # the range of the replay's last applied row
        self.sweep_at = 0.0         # the repairer's next whole-range sweep (open clients, house worm rows waiting)
        self.total_ranges = None
        self.ring = 0              # R with the range ring (no range capacity, no automatic rollover)
        self.absent = []           # validators sitting this term out (genesis.py holder_authority: no hot-key grant)
        self.rejoin = None         # the validators whose holder came back, once the next set names them (rejoin_ready)
        self.prune_at = RING_PRUNE_PLACED
        self.ring_pruned = -1      # the highest range at the last prune of the per-range reply state (Chain.prune_ring)
        # Chain positions of applied rows of ours the replay will never get (held rows dropped unanswered: drop_held),
        # counted mismatches: the replay passes them (commit), never waits on them.
        self.dropped = set()
        self.error = None
        self.granting = {}         # account -> Event while its grant is on the way


class StateMismatch(Exception):
    """No next term opens from this term's end: the validators' states differ (state['halt'] 'state-mismatch'), or
    no consensus quorum of them left an identical committed state ('state-lost')."""

    def __init__(self, message, state):
        super().__init__(message)
        self.state = state


class Pending:
    __slots__ = ('identity', 'request', 'sent', 'first_sent', 'done', 'reply', 'account', 'what', 'attempts', 'queued',
                 'held_at', 'worm', 'dropped')

    def __init__(self, identity, request, account, what):
        self.identity, self.request, self.account, self.what = identity, request, account, what
        # `sent` from the start: a request enters `pending` before send() stamps it, and the repairer, between the two,
        # took a sent of 0.0 for 30 s unanswered (monotonic time is the host's uptime) and dropped it with no reply,
        # which failed a term's bootstrap ("bootstrap grant without a committed reply", unanswered with 0 attempts).
        self.sent, self.first_sent, self.done, self.reply, self.attempts = (time.monotonic(), None, threading.Event(),
                                                                            None, 0)
        # In the reply queues (Chain.commit): only then does a request count as answered for others_before (a reply
        # is set under the hub lock but queued after the lock is let go; in between it was neither).
        self.queued = False
        # The chain position of its reply row once that came, while the reply is held for its certificate or proof.
        self.held_at = None
        # A house worm row (house_worm.OnChain): (slot, section seq, kind), its section's; None for any other.
        self.worm = None
        # Chain.drop_held: an applied row held for its certificate or proof that was dropped unanswered (`done` set,
        # never released): a caller that needs the row committed (the oracle's notes and imports,
        # oracle_gateway.submit_one) sends it again, whatever `reply` holds.
        self.dropped = False


def root_owner(public):
    """The owner an opened account is filed under in accounts.json: its root public key's sha256."""
    return 'root:' + hashlib.sha256(public).hexdigest()


class Hub:
    """What the markets share: the account map, the lock, the change signal, the log."""
    profile = None             # the named --profile (its TEST routes are off)

    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.version = 0
        self.events = []
        path = root / 'accounts.json'
        self.accounts = json.loads(path.read_text()) if path.exists() else {}     # owner -> account
        # Accounts opened on a chain (KEY, OPEN): account -> the Falcon root public key its OPEN installed. Its owner
        # in `accounts` is root:<sha256 of that key>, so the bridge routes take it and the wallet finds it again.
        path = root / 'opened.json'
        self.opened = {int(a): bytes.fromhex(v) for a, v in json.loads(path.read_text()).items()} if path.exists() else {}
        self.stop = threading.Event()
        self.chains = []
        self.bridge = None
        self.credit = None         # the staked-AMBA credit pool (credit_gateway.CreditPool; --credit)
        self.mark = None           # the oracle mark's feed (mark_feed.MarkFeed; --mark)
        # Whether the gateway signs for accounts with its TEST keys (the old routes /v1/l1/account, orders, cancel and
        # the bridge's unsigned moves). Production runs without (--no-legacy-signing): every request comes signed by
        # its account, through /v1/l1/submit.
        self.legacy_signing = True

    def log(self, event_name, **fields):
        line = dict(ms=int(time.time() * 1000), event=event_name, **fields)
        print(json.dumps(line), flush=True)
        with self.lock:
            self.events.append(line)
            del self.events[:-300]

    def bump(self):
        with self.changed:
            self.version += 1
            self.changed.notify_all()

    def account_for(self, owner):
        with self.lock:
            if owner not in self.accounts:
                used = set(self.accounts.values())
                # Recipe slots only (below the keyless ones), not the service's own (genesis.service_account: a
                # bootstrap with no other grant).
                keyed = G.KEYLESS_FROM or G.ACCOUNTS
                free = next((a for a in range(keyed) if a not in used and a != G.service_account(G.KEYLESS_FROM)), None)
                if free is None:
                    raise ValueError('every chain account is taken')
                self.accounts[owner] = free
                self.save('accounts', self.accounts)
            return self.accounts[owner]

    def save(self, name, value):
        draft = self.root / f'{name}.tmp'
        draft.write_text(json.dumps(value))
        draft.replace(self.root / f'{name}.json')

    def bind(self, account, public):
        """An OPEN committed: `account` belongs to the root key `public` (owner root:<sha256(public)>). The first OPEN
        of a slot on any market binds it; one on another market with another key is logged and kept apart."""
        with self.lock:
            if self.opened.get(account, public) != public:
                self.log('open-conflict', account=account, root=hashlib.sha256(public).hexdigest())
                return
            if account in self.opened:
                return
            self.opened[account] = public
            self.accounts[root_owner(public)] = account
            self.save('opened', {str(a): k.hex() for a, k in self.opened.items()})
            self.save('accounts', self.accounts)

    def reserve(self, account, public):
        """An opening deposit funded keyless slot `account` for the root key `public` (Chain.fund): the root's owner
        names that slot (free-account hands it out for the OPEN), unless the owner names a slot already."""
        with self.lock:
            if self.accounts.setdefault(root_owner(public), account) == account:
                self.save('accounts', self.accounts)

    def chain(self, key):
        key = str(key or '').upper()
        for c in self.chains:
            if key in (c.key.upper(), c.symbol, f'{c.symbol} L1', str(c.market_id)):
                return c
        return None
