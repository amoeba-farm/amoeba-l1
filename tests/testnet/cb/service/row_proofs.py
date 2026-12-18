"""Row proofs (docs/receipts.md; the card's side is pinned/sink/tests/core_b_row_proofs.cuh):
check a compact reply row (TC/api-result/v2) against its range's certified receipt root.

The receipt root a result certificate signs is the RFC 6962 tree (merkle-node/v2) over one receipt leaf per applied
request of the range, in position order (core_b_exec.cuh exec_walk), each
    receipt_leaf(event_leaf(request id, fills, outcome head), arrival, ring slot)      (format_b_model.py)
with request id = H("amoeba/tensor/request/v1" || the request's header and body) and the outcome head built from the
row's own fields. The leader sends, per applied row, the fills, the arrival number and ring slot and what places the
row's leaf under the root: batched (TC/api-proof/v2: one client's rows of a window of 256 rows a datagram, each with
its receipt leaf, and one multi-proof for them all; each datagram stands alone), or, for a row too big for a batch,
its own audit path (TC/api-proof/v1, one or more parts, the format before 30 November); a row counts only when they
hash, with the client's own request and the row as it came, to the root. Plain hashlib and struct, through format_b_model / commitment_v2_model (the rulebook the card
is checked against); pinned to the card byte for byte by row_proof_vectors.json (recorded on the cards,
test_row_proofs.py).

Worm VM v2 rows (kinds 19-23, TC_WORM_VM; worm/worm_vm_auth.cuh worm_vm_leaf_at): an applied one's event leaf binds,
in place of its request id, H(pad32("amoeba/tensor/worm-vm-leaf/v2") || request id || the bank's manifest head after the
row), with the control head (status 2, filled = kind, rested = its code; control 0). Neither the reply nor a v1/v2
proof carries that head, so the leader's sink keeps each v2 leaf's head by position (worm/worm_vm_proof.cuh) and proves
such a row in a TC/api-proof/v3 batch: the v2 batch with V3_EXTRA = 48 more bytes after each entry's receipt leaf: the
manifest head after the row, and for the leader's TICK row (whose client, the operator, never had its bytes) its number
and leader-stamped time, from which leader_row_request rebuilds the row (its sha256 must be the reply's identity); 0 and
0 for any other row. A client's v2 rows are batched apart from its other rows (core_b_row_proofs.cuh). The consensus
leaf bytes do not change. WORM_FUND (23, a bridged AMBA deposit the gateway relays from the validators' observations,
as kind 12) is an applied v2 row like the others; its request bytes are the relayed ones (the archive's kept body).
docs/worm.md.

A TICK's placements (9 December; no slot rows): an applied TICK at P whose tick placed n orders (its reply's rested)
takes positions P .. P + n; position P + j (1 <= j <= n) has no row of its own, and its leaf in the tree is
receipt_leaf(placement_leaf(P, j), the TICK row's arrival and ring slot), with
    placement_leaf(P, j) = event_leaf(sha256(pad32("amoeba/tensor/worm-vm-place/v2") || u64 P || u32 j), no fills,
                                      head(P + j, status 2, 0, 0, filled 22, rested j, 0))
(tensor-worm-vm coreb/leaf.rs pins it). So the rows after a TICK sit n leaves further on (placement_receipts).
"""
import hashlib
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pinned/bundle/driver'))
from commitment_v2_model import domain, inclusion_path, inclusion_tree, node, sha, tree_hash  # noqa: E402
from format_b_model import LEAF_B, event_leaf, outcome_head, receipt_leaf  # noqa: E402

PROOF_TAG = b'TC/api-proof/v1\0'
BATCH_TAG = b'TC/api-proof/v2\0'
V3_TAG = b'TC/api-proof/v3\0'        # Worm VM v2 rows: the v2 batch plus V3_EXTRA after each entry
PROOF_TAGS = (PROOF_TAG, BATCH_TAG, V3_TAG)
V3_EXTRA = 48                          # manifest head 32, group number u64, TICK time u64 (both 0 for an account's row)
HEAD, FILL, HASH, PAYLOAD = 64, 24, 32, 1200
BATCH_HEAD, ENTRY, WINDOW, BATCH_ROWS = 32, 56, 256, 64      # core_b_row_proofs.cuh
REQUEST_DOMAIN = domain('amoeba/tensor/request/v1')
AUTH_HEADER = 104
COMPACT_ROW = 68
APPLIED = 0
CONTROL_STATUS = 2      # auth.cuh control_leaf
AWAITING_BACKUP = 4     # a paired root's request opened its backup context: a control leaf, whatever its kind
# Worm VM v2 (auth_wire.cuh, TC_WORM_VM): parts, REGISTER, CONTROL, the leader's TICK row and WORM_FUND (23 since
# 9 December: a bridged AMBA deposit; the slot rows that were kind 23 until that day are gone).
WORM_VM_KINDS = (19, 20, 21, 22, 23)
WORM_TICK, WORM_FUND = 22, 23
WORM_VM_LEAF = domain('amoeba/tensor/worm-vm-leaf/v2')
WORM_VM_PLACE = domain('amoeba/tensor/worm-vm-place/v2')
# Whether the leader's sink proves v2 rows (TC/api-proof/v3; since 9 December, worm/worm_vm_proof.cuh): the gateway
# waits for each one's proof as for any applied row (service_link.ChainLink.release). False: a certified v2 row went
# unproven (the sink before it).
WORM_VM_PROVEN = True
FIELDS = ('k', 'row', 'part', 'parts', 'leaf', 'leaves', 'slot', 'arrival', 'fills', 'fill_first', 'fill_count', 'depth')


def request_id(request):
    """auth.cuh apply_with's request id: the domain, then the signed bytes (header and body)."""
    body = struct.unpack_from('<I', request, 96)[0]
    return sha(REQUEST_DOMAIN + request[:AUTH_HEADER + body])


def row_head(row, section=False):
    """The outcome head a compact reply row carries: identity 32, position u64, admission, kind, status, reason,
    control u32, fills, filled, rested u32, notional u64 (service.chain_outcome). `section`: a unified chain's TRADE,
    CASH, IMPORT or deposit (kinds 12, 23) row, whose head binds the outcome's section position (contract 14.1, 14.9,
    20.5: control | pad << 32; the compact row carries control, the low 32 bits), not the chain's."""
    position = struct.unpack_from('<I' if section else '<Q', row, 44 if section else 32)[0]
    status, reason = row[42], row[43]
    fills, filled, rested, notional = struct.unpack_from('<IIIQ', row, 48)
    return outcome_head(position, status, reason, fills, filled, rested, notional)


def parse_part(payload):
    """One TC/api-proof/v1 datagram payload: a dict (FIELDS, fill_records, path) or None when malformed."""
    if len(payload) < HEAD or payload[:16] != PROOF_TAG:
        return None
    k, row, part, parts, leaf, leaves, slot, arrival, fills, fill_first, fill_count, depth = struct.unpack_from(
        '<IIHHIIIQIIII', payload, 16)
    if len(payload) != HEAD + fill_count * FILL + depth * HASH or not parts or part >= parts or leaf >= leaves:
        return None
    if fill_first + fill_count > fills or (part and depth) or depth > 64:
        return None
    out = dict(zip(FIELDS, (k, row, part, parts, leaf, leaves, slot, arrival, fills, fill_first, fill_count, depth)))
    at = HEAD
    out['fill_records'] = [payload[at + i * FILL:at + (i + 1) * FILL] for i in range(fill_count)]
    at += fill_count * FILL
    out['path'] = [payload[at + i * HASH:at + (i + 1) * HASH] for i in range(depth)]
    return out


# ---- batches (TC/api-proof/v2) -----------------------------------------------------------------------------------

def level_widths(leaves):
    """The tree's level widths from the leaves up to the root's level (excluded): ((m - 1) >> l) + 1 while > 1."""
    out, width = [], leaves
    while width > 1:
        out.append(width)
        width = (width + 1) // 2
    return out


def multiproof_root(leaves, known, nodes, target=None, path=None):
    """The root that `known` ([(leaf index, leaf hash)], indices rising) and the multi-proof `nodes` rebuild in a tree
    of `leaves` leaves (RFC 6962 shape: level by level, a node with no sibling goes up as it is), or None when the
    nodes do not fit (too few or too many). The verifier's order, which the card writes them in."""
    if not known or leaves < 1 or any(b[0] <= a[0] for a, b in zip(known, known[1:])) or known[-1][0] >= leaves:
        return None
    cur, at = list(known), 0
    for width in level_widths(leaves):
        up, a = [], 0
        while a < len(cur):
            i, h = cur[a]
            paired = not i & 1 and a + 1 < len(cur) and cur[a + 1][0] == i + 1
            if target is not None and (target >> 1) == (i >> 1) and (target ^ 1) < width:
                if paired:
                    path.append(cur[a+1][1] if target == i else h)
                elif at < len(nodes):
                    path.append(nodes[at])
            if paired:
                value, a = node(h, cur[a + 1][1]), a + 2
            else:
                if not i & 1 and i + 1 >= width:
                    value = h
                else:
                    if at >= len(nodes):
                        return None
                    value = node(h, nodes[at]) if not i & 1 else node(nodes[at], h)
                    at += 1
                a += 1
            up.append((i >> 1, value))
        cur = up
        if target is not None:
            target >>= 1
    return cur[0][1] if at == len(nodes) and len(cur) == 1 else None


def multiproof_nodes(levels, indices):
    """The multi-proof of leaves `indices` (rising) from the tree's levels (tree_levels), in the verifier's order."""
    out, cur = [], list(indices)
    for l, width in enumerate(level_widths(len(levels[0]))):
        up, a = [], 0
        while a < len(cur):
            i = cur[a]
            if not i & 1 and a + 1 < len(cur) and cur[a + 1] == i + 1:
                a += 2
            else:
                if i & 1:
                    out.append(levels[l][i - 1])
                elif i + 1 < width:
                    out.append(levels[l][i + 1])
                a += 1
            up.append(i >> 1)
        cur = up
    return out


def tree_levels(leaves):
    """Every level of the RFC 6962 tree over `leaves` (a last node with no sibling goes up as it is), the root last."""
    levels = [list(leaves)]
    while len(levels[-1]) > 1:
        lv = levels[-1]
        levels.append([node(lv[i], lv[i + 1]) if i + 1 < len(lv) else lv[i] for i in range(0, len(lv), 2)])
    return levels


def solo_nodes(leaves, t):
    """How many nodes one leaf's multi-proof takes (core_b_live_sink.cu proof_solo_nodes)."""
    return sum(1 for l, w in enumerate(level_widths(leaves)) if ((t >> l) ^ 1) < w)


def added_nodes(leaves, u, t):
    """How many more nodes a batch whose highest leaf is u < t takes with t (proof_added_nodes)."""
    meet = (u ^ t).bit_length()
    widths = level_widths(leaves)
    return sum(1 for l in range(meet - 1) if ((t >> l) ^ 1) < widths[l]) - 1


class Batch:
    """One TC/api-proof/v2 datagram's leaves and multi-proof; the root they rebuild, once."""
    __slots__ = ('leaves', 'known', 'nodes', '_root')

    def __init__(self, leaves, known, nodes):
        self.leaves, self.known, self.nodes, self._root = leaves, known, nodes, False

    def root(self):
        if self._root is False:
            self._root = multiproof_root(self.leaves, self.known, self.nodes)
        return self._root


def parse_batch(payload):
    """One TC/api-proof/v2 (or v3) datagram payload: [proof dict for each row] (verify_row's), or None when
    malformed. A v3 entry is followed by V3_EXTRA bytes: `head` (the manifest head after a v2 row), `group` and `time`
    (a leader row's group number and TICK time, 0 for an account's row)."""
    if len(payload) < BATCH_HEAD or payload[:16] not in (BATCH_TAG, V3_TAG):
        return None
    extra = V3_EXTRA if payload[:16] == V3_TAG else 0
    k, leaves, rows, nodes, zero = struct.unpack_from('<IIHHI', payload, 16)
    if not rows or zero or rows > BATCH_ROWS:
        return None
    at, out = BATCH_HEAD, []
    for _ in range(rows):
        if at + ENTRY + extra > len(payload):
            return None
        row, leaf, slot, fills, arrival = struct.unpack_from('<IIIIQ', payload, at)
        leaf_hash = payload[at + 24:at + 56]
        at += ENTRY
        head = group = time_ms = None
        if extra:
            head, (group, time_ms) = payload[at:at + 32], struct.unpack_from('<QQ', payload, at + 32)
            at += extra
        if fills > (len(payload) - at) // FILL:
            return None
        records = [payload[at + i * FILL:at + (i + 1) * FILL] for i in range(fills)]
        at += fills * FILL
        out.append(dict(k=k, row=row, part=0, parts=1, leaf=leaf, leaves=leaves, slot=slot, arrival=arrival,
                        fills=fills, fill_first=0, fill_count=fills, depth=0, fill_records=records,
                        leaf_hash=leaf_hash, bad=None, head=head, group=group, time=time_ms))
    if len(payload) != at + nodes * HASH:
        return None
    if any(b['leaf'] <= a['leaf'] for a, b in zip(out, out[1:])) or out[-1]['leaf'] >= leaves:
        return None
    if len({p['row'] for p in out}) != len(out):
        return None
    batch = Batch(leaves, [(p['leaf'], p['leaf_hash']) for p in out],
                  [payload[at + i * HASH:at + (i + 1) * HASH] for i in range(nodes)])
    for p in out:
        p['batch'] = batch
    return out


def parse_any(payload):
    """A proof datagram of either format: [(k, row, part)] to add to each row's Parts, or None when malformed."""
    if payload[:16] in (BATCH_TAG, V3_TAG):
        rows = parse_batch(payload)
        return rows and [(p['k'], p['row'], p) for p in rows]
    p = parse_part(payload)
    return p and [(p['k'], p['row'], p)]


class Parts:
    """A row's proof as it comes: its TC/api-proof/v1 parts (any order, repeats; `proof()` once all are here and
    agree), or its entry of a TC/api-proof/v2 batch (complete as it comes)."""
    __slots__ = ('got', 'payloads', 'batched', 'batch_payload')

    def __init__(self):
        self.got, self.payloads, self.batched, self.batch_payload = {}, {}, None, None

    def add(self, p, payload=None):
        if p.get('batch') is not None:
            if self.batched is None:
                self.batched, self.batch_payload = p, payload
            return
        if p['part'] not in self.got:
            self.got[p['part']], self.payloads[p['part']] = p, payload

    def raw(self):
        if self.batched is not None:
            return [self.batch_payload]
        return [self.payloads[i] for i in sorted(self.payloads)]

    def proof(self):
        if self.batched is not None:
            return self.batched
        if not self.got:
            return None
        first = self.got.get(0)
        if first is None or len(self.got) != first['parts']:
            return None
        same = ('k', 'row', 'parts', 'leaf', 'leaves', 'slot', 'arrival', 'fills')
        if any(any(p[f] != first[f] for f in same) for p in self.got.values()):
            return dict(first, fill_records=None, path=first['path'], bad='parts disagree')
        fills, at = [], 0
        for i in range(first['parts']):
            p = self.got[i]
            if p['fill_first'] != at:
                return dict(first, fill_records=None, bad='parts disagree')
            fills += p['fill_records']
            at += p['fill_count']
        if at != first['fills']:
            return dict(first, fill_records=None, bad='parts disagree')
        return dict(first, fill_records=fills, bad=None)


# Request kinds whose outcome head may carry an amount in `fills` (docs/markets.md: a settlement's
# shortfall D, section 2.5; a withdraw's recovery x after it, section 2.6). They never have fill records: the card
# hashes their head alone (settle/chain.cuh finish_credit_event), so the head's fills is no record count there.
AMOUNT_KINDS = (7, 9)
# A paired root's last SLH_PART (kind 16, session = its piece index 11) applies the root request its context holds and
# answers with that request's result, under the piece's own id (pinned/sink auth.cuh apply_slh_part;
# docs/keys-and-identity.md): its reply row's kind is the root request's, one of these.
SLH_PART, SLH_LAST_PIECE, ROOT_SIGNED_KINDS = 16, 11, (1, 2, 9, 15, 17, 20, 21)   # 20, 21: REGISTER, a root CONTROL


def reply_kind(request, row):
    """The kind `request`'s applied reply row carries: the request's own, but the root request's (the row's, a
    root-signed kind) for a paired root's last SLH_PART. Bound through the head: a control event's head has filled = its
    kind; a CASH's head is its amounts' (its kind then rests on the piece's context, as a trade's on its request)."""
    kind = struct.unpack_from('<I', request, 64)[0]
    if kind == SLH_PART and len(request) >= 96 and struct.unpack_from('<Q', request, 88)[0] == SLH_LAST_PIECE and \
            len(row) > 41 and row[41] in ROOT_SIGNED_KINDS:
        return row[41]
    return kind


def worm_vm_bound(request_hash, manifest):
    """worm_vm_auth.cuh worm_vm_leaf: what a v2 row's event leaf binds in place of its request id."""
    return sha(WORM_VM_LEAF + request_hash + manifest)


def worm_vm_leaf_row(kind, row):
    """Whether an applied reply row of `kind` carries a v2 leaf (control 0); a paired root's REGISTER or root CONTROL
    that only opened its backup context (control AWAITING_BACKUP) has a control leaf, as any root kind's."""
    return kind in WORM_VM_KINDS and struct.unpack_from('<I', row, 44)[0] != AWAITING_BACKUP


def event_of(request, fills, head, kind=None, manifest=None):
    """The event leaf of `request`'s outcome: format_b_model.event_leaf, except that an AMOUNT_KINDS request (no fill
    records) binds its head as it is, whatever its fills field holds, and that a v2 row (`manifest`: the bank's manifest
    head after it) binds worm_vm_bound in place of its request id. `kind`: the outcome's kind (reply_kind), when it is
    not the request's own."""
    kind = struct.unpack_from('<I', request, 64)[0] if kind is None else kind
    if manifest is not None:
        return event_leaf(worm_vm_bound(request_id(request), manifest), fills, head)
    if kind in AMOUNT_KINDS and not fills and struct.unpack_from('<I', head, 12)[0]:
        return hashlib.sha256(LEAF_B + request_id(request) + head).digest()
    return event_leaf(request_id(request), fills, head)


def leader_row_request(chain, market, kind, group, time_ms):
    """The leader's WORM_TICK row (core_b_external_api_receive.cuh worm_vm_row_write): unsigned, account 0, nonce the
    tick's number, session 0, a 64-byte body (the leader-stamped time, LE u64 ms, then zeros), signature length 0:
    170 bytes. ValueError for any other kind (no other leader row since 9 December)."""
    if kind != WORM_TICK:
        raise ValueError(f'kind {kind} is no leader row')
    body = struct.pack('<Q', time_ms) + bytes(56)
    return (domain('amoeba/tensor/auth/v1') + chain + struct.pack('<IIII', kind, market, 0, 0) +
            struct.pack('<QQII', group, 0, 64, 0) + body + b'\0\0')


def placement_request(tick, j):
    """What placement j (from 1) of the TICK at position `tick` binds in place of a request id (its receipt's request
    too): sha256(pad32("amoeba/tensor/worm-vm-place/v2") || u64 tick || u32 j)."""
    return sha(WORM_VM_PLACE + struct.pack('<QI', tick, j))


def placement_leaf(tick, j):
    """The event leaf at position tick + j: the TICK's j-th placed order (auth/record.cuh worm_vm_placed, coreb
    placement_leaf, tensor-worm-vm coreb/leaf.rs)."""
    return event_leaf(placement_request(tick, j), [], outcome_head(tick + j, CONTROL_STATUS, 0, 0, WORM_TICK, j, 0))


def tick_placements(row):
    """How many placed orders rest inside an applied reply row's event after its own position: an applied TICK's code
    (its rested: positions P + 1 .. P + n, no rows of their own), 0 for any other row."""
    if len(row) != COMPACT_ROW or row[40] != APPLIED or row[41] != WORM_TICK or struct.unpack_from('<I', row, 44)[0]:
        return 0
    return struct.unpack_from('<I', row, 56)[0]


def tick_fields(request):
    """A TICK row's two leader fields from its bytes (worm_vm_row_write): (number: the header's nonce, time: the body's
    first 8 bytes), as its TC/api-proof/v3 entry carries them."""
    return struct.unpack_from('<Q', request, 80)[0], struct.unpack_from('<Q', request, 104)[0]


def placement_receipts(tick, n, arrival, slot):
    """The receipt leaves of a TICK's n placements (positions tick + 1 .. tick + n), each with the TICK row's arrival
    number and ring slot (core_b_exec/walk.cuh exec_walk; row_proofs_build.cuh)."""
    return [receipt_leaf(placement_leaf(tick, j), arrival, slot) for j in range(1, n + 1)]


# tensor-worm-vm coreb/leaf.rs placement_leaf_bytes_are_pinned (and Python's hashlib apart from it).
PLACEMENT_VECTORS = (
    ('request', 12345, 3, '0a4b83f389be7fddbf27a2bd8767d4d1e7a16c14d99996fff683163692436047'),
    ('leaf', 12345, 3, 'aed13a25488608328a42514ce18aed74c4cc36b7a8fefa88abac67fa33c0bbb8'),
    ('leaf', 1, 1, 'e61e0236891edc2528384302d3faeb2501fa67a261c7f9b6d5a73fce7d82afe1'),
)


# A unified chain's rows whose event leaf the engine forms over its outcome's position (tc/unified.cuh apply_request and
# apply_import: the section's, 0 for none; auth/record.cuh keeps it as the row's leaf): TRADE, CASH, IMPORT and the bridge
# deposits, kinds 12 and 23 (BRIDGE_IN on the first live section, bridge_chain.cuh). Every other kind's leaf is a control
# leaf over the chain's position (auth/record.cuh control_leaf). What the stand-in's card forms its leaves from
# (fake_chain.card_leaves).
UNIFIED_ENGINE_KINDS = (3, 9, 7, 12, 23)
# A unified chain's rows whose reply carries that section position in control | pad << 32 (core_b_external_api.cuh
# capture_fields, contract 14.1), so their head binds it: the same kinds. The deposits joined TRADE, CASH and IMPORT in
# contract 20.5 (card run 12102334): before, a deposit's reply carried control 0 and its proof could not be checked.
UNIFIED_SECTION_KINDS = UNIFIED_ENGINE_KINDS
# With the engine's worm (TC_UNIFIED_WORM_VM; docs/worm.md 6.8, stage 3) an applied v2 row
# (kinds 19-22; a paired root's AWAITING_BACKUP opening is a control row, status CONTROL_STATUS) is the engine's event:
# its leaf is the unified event leaf over its bound request (worm_vm_bound: the request id and the manifest head after
# it) and its head as it is (no fill records: a TICK's head counts its batch's fills), over the bank section's position,
# which its reply carries in control | pad << 32 as the rows above do (core_b_external_api.cuh capture_fields); its head's
# status is the engine's (0). unified_worm_leaf is that leaf (tc/unified_worm.cuh worm_close).
UNIFIED_WORM_KINDS = (19, 20, 21, 22)


def unified_worm_row(kind, row):
    """Whether an applied unified reply row of `kind` is an engine v2 event (not a paired root's backup opening)."""
    return kind in UNIFIED_WORM_KINDS and len(row) > 42 and row[42] != CONTROL_STATUS


def unified_worm_leaf(request, head, manifest):
    """The engine's event leaf of a unified v2 row: H(event-leaf/b1 || worm_vm_bound(request id, manifest) || head)."""
    return hashlib.sha256(LEAF_B + worm_vm_bound(request_id(request), manifest) + head).digest()


def proven_leaf(request, row, proof, spot=False, unified=False):
    """(receipt leaf, None): the leaf the applied compact `row` answering `request` hashes to with what `proof` adds
    (its fills, arrival and ring slot; a v2 row's manifest head), the one verify_row places under the root; or (None,
    reason) when the row and the proof do not make one."""
    event, why = proven_event(request, row, proof, spot, unified)
    if event is None:
        return None, why
    return receipt_leaf(event, proof['arrival'], proof['slot']), None


def proven_event(request, row, proof, spot=False, unified=False):
    """(event leaf, None): the row's event leaf (auth/record.cuh: the state's history after it, a TICK's parent hash
    when it is the row before one; worm_replay.py), the one proven_leaf puts in a receipt; or (None, reason)."""
    if proof is None:
        return None, 'no proof'
    if proof.get('bad'):
        return None, proof['bad']
    if len(row) != COMPACT_ROW or row[40] != APPLIED:
        return None, 'not an applied row'
    if row[:32] != hashlib.sha256(request).digest():
        return None, "another request's row"
    # The head binds the outcome; the row's kind and control bytes are bound through it: the kind is the request's,
    # and an event that is not a trade (status CONTROL_STATUS) has head filled = kind and rested = control. An applied
    # v2 row's control is 0 and its code is in rested (its head is a control head all the same).
    kind, control = reply_kind(request, row), struct.unpack_from('<I', row, 44)[0]
    filled, rested = struct.unpack_from('<II', row, 52)
    if unified and unified_worm_row(kind, row):
        # The engine's v2 event (stage 3): the section position in control, the head as it is, the manifest head the
        # proof carries (TC/api-proof/v3), no fill records.
        if row[41] != kind:
            return None, 'kind or control differs from the head'
        manifest = proof.get('head')
        if manifest is None or len(manifest) != 32:
            return None, "no manifest head (a v2 row's proof carries it: TC/api-proof/v3)"
        if proof['fill_records']:
            return None, 'fill count differs'
        return unified_worm_leaf(request, row_head(row, True), manifest), None
    section = unified and kind in UNIFIED_SECTION_KINDS
    # A spot market's kind 23 is its AMBA deposit (service_spot.py; TC_SPOT has no v2 bank): an amount row, no v2 leaf.
    v2 = not spot and worm_vm_leaf_row(kind, row)
    if row[41] != kind or (v2 and (row[42] != CONTROL_STATUS or control or filled != kind)) or (
            not v2 and not section and row[42] == CONTROL_STATUS and (filled != kind or rested != control)):
        return None, 'kind or control differs from the head'
    manifest = None
    if v2:
        manifest = proof.get('head')
        if manifest is None or len(manifest) != 32:
            return None, "no manifest head (a v2 row's proof carries it: TC/api-proof/v3)"
    head = row_head(row, section)
    if kind in AMOUNT_KINDS:
        if proof['fill_records']:
            return None, 'fill count differs'
    elif struct.unpack_from('<I', head, 12)[0] != len(proof['fill_records']):
        return None, 'fill count differs'
    try:
        return event_of(request, proof['fill_records'], head, kind, manifest), None
    except (ValueError, AssertionError, struct.error):
        return None, 'malformed'


def verify_row(request, row, proof, receipt_root, spot=False, unified=False):
    """(True, None) when the applied compact `row` answering `request` is the leaf `proof` places in the tree whose
    root is `receipt_root` (the certified range's), else (False, reason). `spot`: the row is a spot market's (its kind
    23 an amount row)."""
    leaf, why = proven_leaf(request, row, proof, spot, unified)
    if leaf is None:
        return False, why
    if proof.get('batch') is not None:
        if leaf != proof['leaf_hash']:
            return False, 'not in the certified receipt root'
        if proof['batch'].root() != receipt_root:
            return False, 'not in the certified receipt root'
        return True, None
    if inclusion_tree(leaf, proof['leaf'], proof['leaves'], proof['path']) != receipt_root:
        return False, 'not in the certified receipt root'
    return True, None


# ---- the stand-in chain's side (fake_chain.py): the same leaves, tree and datagrams ---------------------------------

def fill_record(maker_position, maker_account, price, qty):
    return struct.pack('<QIIII', maker_position, maker_account, price, qty, 0)


def leaf_of(request, row, fills, arrival, slot, manifest=None, unified=False):
    kind = reply_kind(request, row)
    head = row_head(row, unified and kind in UNIFIED_SECTION_KINDS)
    return receipt_leaf(event_of(request, fills, head, kind, manifest), arrival, slot)


def leaf_at(request, row, fills, arrival, slot, position):
    """leaf_of's receipt leaf with its head over `position` in place of the row's: the card's side, the leaf the engine
    formed or the one the leader's proof builder remakes, each over the position it binds (fake_chain.card_leaves)."""
    return leaf_of(request, row[:32] + struct.pack('<Q', position) + row[40:], fills, arrival, slot)


def encode_parts(k, row_index, leaf, leaves, slot, arrival, fills, path):
    """The leader's datagram payloads for one row (core_b_live_sink.cu build_row_proofs' layout)."""
    depth = len(path)
    first = (PAYLOAD - HEAD - depth * HASH) // FILL
    more = (PAYLOAD - HEAD) // FILL
    chunks = [fills[:first]] + [fills[i:i + more] for i in range(first, len(fills), more)]
    out, at = [], 0
    for n, chunk in enumerate(chunks):
        d = depth if n == 0 else 0
        out.append(PROOF_TAG + struct.pack('<IIHHIIIQIIII', k, row_index, n, len(chunks), leaf, leaves, slot, arrival,
                                           len(fills), at, len(chunk), d) + b''.join(chunk) + b''.join(path[:d]))
        at += len(chunk)
    return out


def range_proofs(k, rows):
    """rows: [(row index, request, compact row, fills, arrival, slot)] of a range's applied rows in position order.
    Returns (receipt root, {row index: [payloads]}) in the per-row format (TC/api-proof/v1)."""
    leaves = [leaf_of(request, row, fills, arrival, slot) for _, request, row, fills, arrival, slot in rows]
    proofs = {}
    for t, (index, _, _, fills, arrival, slot) in enumerate(rows):
        proofs[index] = encode_parts(k, index, t, len(leaves), slot, arrival, fills, inclusion_path(t, leaves))
    return tree_hash(leaves), proofs


def encode_batch(k, levels, entries, extras=None):
    """One TC/api-proof/v2 datagram: entries [(row index, leaf index, slot, arrival, fills)], leaf indices rising. With
    `extras` ({row index: (manifest head, group, time)}: Worm VM v2 rows) TC/api-proof/v3."""
    leaves = len(levels[0])
    nodes = multiproof_nodes(levels, [t for _, t, *_ in entries])
    out = (BATCH_TAG if extras is None else V3_TAG) + struct.pack('<IIHHI', k, leaves, len(entries), len(nodes), 0)
    for index, t, slot, arrival, fills in entries:
        out += struct.pack('<IIIIQ', index, t, slot, len(fills), arrival) + levels[0][t]
        if extras is not None:
            head, group, time_ms = extras[index]
            out += head + struct.pack('<QQ', group, time_ms)
        out += b''.join(fills)
    return out + b''.join(nodes)


def range_batches(k, rows, clients=None, heads=None, unified=False, leaves_of=None, unproven=()):
    """The card's batching (core_b_live_sink.cu build_row_proofs), byte for byte: rows as range_proofs takes them,
    `clients` {row index: client} (None: one client). Returns (receipt root, [(first row, last row, [row indices],
    payload)]) in the card's part order: by window, then by each client's first row in it, then in row order; a row
    whose entry and proof would not fit one datagram alone goes as its v1 parts (each its own item). `heads` {row
    index: manifest head} (TC_WORM_VM): the applied v2 rows the sink holds the head of, each proven in a TC/api-proof/v3
    batch apart from its client's other rows (a TICK's entry with its number and time from its bytes); a TICK's
    placements' receipts follow its own leaf in the tree (row_proofs_build.cuh). `unified`: a unified chain's rows (a
    TRADE, CASH, IMPORT or deposit head binds its section position: contract 14.9, 20.5). `leaves_of` {row index: receipt leaf}: the
    leaf the chain's engine formed for a row where it is not the one leaf_of makes (the tree is over the engine's
    leaves); `unproven`: rows the builder proves nothing of, their leaves in the tree and no entry or part for them (the
    card's unproven_rows: a row whose leaf its builder did not remake)."""
    heads = heads or {}
    leaves_of = leaves_of or {}
    leaves, info, extras = [], {}, {}
    for index, request, row, fills, arrival, slot in rows:
        info[index] = (len(leaves), fills, arrival, slot)
        leaves.append(leaves_of.get(index) or leaf_of(request, row, fills, arrival, slot, heads.get(index), unified))
        if index in heads:
            extras[index] = (heads[index], *(tick_fields(request) if row[41] == WORM_TICK else (0, 0)))
        placed = tick_placements(row)
        if placed:
            leaves += placement_receipts(struct.unpack_from('<Q', row, 32)[0], placed, arrival, slot)
    m = len(leaves)
    if not m:
        return tree_hash(leaves), []
    levels = tree_levels(leaves)
    client = (lambda i: clients.get(i)) if clients is not None else (lambda i: None)
    extra = lambda i: V3_EXTRA if i in extras else 0      # noqa: E731
    batched = {i for i, (t, fills, _, _) in info.items()
               if BATCH_HEAD + ENTRY + extra(i) + len(fills) * FILL + solo_nodes(m, t) * HASH <= PAYLOAD}
    firsts, chains = [], {}
    for i in sorted(info):
        if i in unproven:
            continue
        if i not in batched:
            if i not in extras:            # (a v2 row too big for a batch goes unproven: v1 parts carry no head)
                firsts.append(i)
            continue
        key = (i // WINDOW, client(i), i in extras)
        if key not in chains:
            chains[key] = []
            firsts.append(i)
        chains[key].append(i)
    out = []
    for h in firsts:
        if h not in batched:
            t, fills, arrival, slot = info[h]
            for payload in encode_parts(k, h, t, m, slot, arrival, fills, inclusion_path(t, leaves)):
                out.append((h, h, [h], payload))
            continue
        part, size, nodes, last = [], BATCH_HEAD, 0, 0

        def close():
            entries = [(i, info[i][0], info[i][3], info[i][2], info[i][1]) for i in part]
            out.append((part[0], part[-1], list(part),
                        encode_batch(k, levels, entries, {i: extras[i] for i in part} if part[0] in extras else None)))
        for i in chains[(h // WINDOW, client(h), h in extras)]:
            t, fills = info[i][0], info[i][1]
            e = ENTRY + extra(i) + len(fills) * FILL
            more = nodes + added_nodes(m, last, t) if part and t > last else 0
            if part and (t <= last or len(part) == BATCH_ROWS or size + e + more * HASH > PAYLOAD):
                close()
                part, size = [], BATCH_HEAD
            if not part:
                more = solo_nodes(m, t)
            part.append(i)
            size += e
            nodes, last = more, t
        if part:
            close()
    return tree_hash(leaves), out


def check_vectors(path=HERE / 'row_proof_vectors.json'):
    """Every recorded row verifies with its proof against its certified receipt root, and with any one byte of its
    row, of its request's signed part or of a proof's fills or path changed it does not. Returns (rows, failures)."""
    import json
    data = json.loads(Path(path).read_text())
    failures = []
    for n, v in enumerate(data['rows']):
        request, row, root = bytes.fromhex(v['request']), bytes.fromhex(v['row']), bytes.fromhex(v['receiptRoot'])
        payloads = [bytes.fromhex(x) for x in v['parts']]

        def proof_of(payloads):
            parts = Parts()
            for p in payloads:
                parsed = parse_part(p)
                if parsed is None:
                    return None
                parts.add(parsed, p)
            return parts.proof()
        if not verify_row(request, row, proof_of(payloads), root)[0]:
            failures.append((n, 'does not verify'))
            continue
        for at in range(32, COMPACT_ROW):
            if at in (44, 45, 46, 47) and row[42] != CONTROL_STATUS:
                continue                            # a trade's control word is not in its head (nor read)
            bad = bytearray(row)
            bad[at] ^= 1
            if verify_row(request, bytes(bad), proof_of(payloads), root)[0]:
                failures.append((n, f'row byte {at} changed still verifies'))
        for at in range(HEAD, len(payloads[0])):
            bad = bytearray(payloads[0])
            bad[at] ^= 1
            if verify_row(request, row, proof_of([bytes(bad)] + payloads[1:]), root)[0]:
                failures.append((n, f'proof byte {at} changed still verifies'))
    return len(data['rows']), failures


def check_batching(seed=7, trees=300):
    """The multi-proof rules against the plain tree: for random widths and leaf sets, the nodes the levels give
    rebuild the root, their count is what the card's incremental count says, and a changed node or leaf does not
    rebuild it; range_batches' datagrams parse and every row verifies. Returns failures."""
    import random
    rng = random.Random(seed)
    failures = []
    for n in range(trees):
        m = rng.choice([1, 2, 3, 5, 7, 8, 9, 31, 64, 100, 257, 1000, 8191, 8192]) if n % 3 else rng.randint(1, 300)
        leaves = [sha(b'leaf %d %d' % (n, i)) for i in range(m)]
        levels = tree_levels(leaves)
        if levels[-1][0] != tree_hash(leaves):
            failures.append((m, 'levels differ from tree_hash'))
            continue
        picks = sorted(rng.sample(range(m), min(m, rng.randint(1, 20))))
        if n % 4 == 0:
            a = rng.randrange(m)
            picks = list(range(a, min(m, a + rng.randint(1, 20))))
        nodes = multiproof_nodes(levels, picks)
        count = solo_nodes(m, picks[0]) + sum(added_nodes(m, u, t) for u, t in zip(picks, picks[1:]))
        if count != len(nodes):
            failures.append((m, picks[:4], 'count', count, len(nodes)))
        known = [(t, leaves[t]) for t in picks]
        if multiproof_root(m, known, nodes) != levels[-1][0]:
            failures.append((m, picks[:4], 'does not rebuild the root'))
        if nodes:
            bad = list(nodes)
            j = rng.randrange(len(bad))
            bad[j] = bytes([bad[j][0] ^ 1]) + bad[j][1:]
            if multiproof_root(m, known, bad) == levels[-1][0]:
                failures.append((m, 'changed node rebuilds'))
            if multiproof_root(m, known, nodes[:-1]) is not None or multiproof_root(m, known, nodes + [nodes[0]]):
                failures.append((m, 'wrong node count accepted'))
        j = rng.randrange(len(known))
        bad = list(known)
        bad[j] = (bad[j][0], sha(b'other'))
        if multiproof_root(m, bad, nodes) == levels[-1][0]:
            failures.append((m, 'changed leaf rebuilds'))
    # Whole ranges through range_batches, parse_any and verify_row (two clients interleaved, some rows with many fills).
    for n in range(12):
        count = rng.randint(1, 900)
        rows, clients, requests = [], {}, {}
        for i in range(count):
            body = rng.randbytes(rng.randint(0, 40))
            request = (bytes(64) + struct.pack('<I', 3) + bytes(28) + struct.pack('<I', len(body)) + bytes(4) + body)
            nf = rng.choice([0, 0, 0, 1, 2, 3, 40]) if n % 2 else rng.choice([0, 1])
            fills = [fill_record(rng.randint(1, 1 << 40), rng.randint(0, 99999), rng.randint(1, 9999),
                                 rng.randint(1, 99)) for _ in range(nf)]
            row = (hashlib.sha256(request).digest() + struct.pack('<Q', 1000 + i) + bytes([APPLIED, 3, 0, 0]) +
                   struct.pack('<IIIIQ', 0, nf, 0, 0, 0))
            rows.append((i, request, row, fills, 5000 + i, i + 1))
            clients[i] = rng.choice('ab') if n % 3 else 'a'
            requests[i] = (request, row)
        root, parts = range_batches(9, rows, clients)
        got = {}
        for first, last, members, payload in parts:
            if len(payload) > PAYLOAD:
                failures.append((count, 'datagram over 1200 bytes'))
            items = parse_any(payload)
            if not items or sorted(r for _, r, _ in items) != sorted(set(members)) and payload[:16] == BATCH_TAG:
                failures.append((count, 'batch does not parse'))
                continue
            if len({clients[r] for r in members}) != 1:
                failures.append((count, 'batch mixes clients'))
            for k, r, item in items:
                got.setdefault(r, Parts()).add(item, payload)
        for i, (request, row) in requests.items():
            ok, why = verify_row(request, row, got[i].proof() if i in got else None, root)
            if not ok:
                failures.append((count, i, why))
                break
            bad = bytearray(row)
            bad[60] ^= 1
            if verify_row(request, bytes(bad), got[i].proof(), root)[0]:
                failures.append((count, i, 'changed row verifies'))
    return failures


def check_amounts():
    """AMOUNT_KINDS (docs/markets.md): a settle import with D and a withdraw with x
    in the head's fills (low) and filled (high), no fill records, each verify against their range's root; a changed
    amount does not, nor the same row with a fill record; a trade's head still needs its fills' count. Returns
    failures."""
    failures = []
    cases = ((7, 2_343_700, 0, []), (9, 1_316_134_912, 2328, []), (3, 1, 0, [fill_record(5, 2, 300, 4)]))
    for kind, low, high, fills in cases:
        body = bytes(64)
        request = bytes(64) + struct.pack('<I', kind) + bytes(28) + struct.pack('<I', len(body)) + bytes(4) + body
        row = (hashlib.sha256(request).digest() + struct.pack('<Q', 77) + bytes([APPLIED, kind, 0, 0]) +
               struct.pack('<IIIIQ', 0, low, high, 0, 5))
        root, parts = range_batches(4, [(0, request, row, fills, 7, 1)], {0: 'a'})
        got = Parts()
        for _, _, _, payload in parts:
            for _, _, item in parse_any(payload):
                got.add(item, payload)
        ok, why = verify_row(request, row, got.proof(), root)
        if not ok:
            failures.append((kind, why))
        bad = bytearray(row)
        bad[48] ^= 1
        if verify_row(request, bytes(bad), got.proof(), root)[0]:
            failures.append((kind, 'a changed amount verifies'))
        if kind != 3 and verify_row(request, row, dict(got.proof(), fill_records=[fill_record(1, 1, 1, 1)]), root)[0]:
            failures.append((kind, 'a fill record with an amount verifies'))
    return failures


def check_worm_vm():
    """Worm VM v2 rows (TC/api-proof/v3; tensor-view worm.rs worm_leaf is the same leaf): one range holding a trade, an
    upload part, a REGISTER, a paired root's REGISTER opening its backup context (a control leaf) and its last SLH
    piece applying it (a v2 leaf under the piece's id), a hot PAUSE, the leader's TICK (rebuilt from its number and
    time) whose tick placed three orders, their three placement leaves (positions after the TICK's, no rows), then a
    part, a trade and a WORM_FUND (kind 23, a relayed AMBA deposit: its id over header and body, its observations after
    them) after them. Every row verifies against the range's root; a v2 row's proof without its manifest head, with
    another head, another code or a nonzero control, or a TICK rebuilt with another time or number, does not; the
    placement leaves are the pinned ones (PLACEMENT_VECTORS). The same range batched as the card batches it
    (range_batches with the heads: v2 rows in TC/api-proof/v3 datagrams apart from each client's other rows, a TICK's
    number and time from its bytes) parses and verifies row by row. Returns failures."""
    failures = []
    for what, tick_id, j, want in PLACEMENT_VECTORS:
        got = (placement_request if what == 'request' else placement_leaf)(tick_id, j).hex()
        if got != want:
            failures.append((f'placement {what} ({tick_id}, {j})', got))
    chain, market = sha(b'TEST chain'), 1
    auth = domain('amoeba/tensor/auth/v1')

    def request(kind, account, nonce, session, body, signature=b''):
        return (auth + chain + struct.pack('<IIII', kind, market, account, 0) +
                struct.pack('<QQII', nonce, session, len(body), 0) + body + struct.pack('<H', len(signature)) + signature)

    def reply(req, position, kind, status=CONTROL_STATUS, control=0, fills=0, filled=None, rested=0, notional=0):
        filled = kind if filled is None and status == CONTROL_STATUS else filled or 0
        return (hashlib.sha256(req).digest() + struct.pack('<Q', position) + bytes([APPLIED, kind, status, 0]) +
                struct.pack('<IIIIQ', control, fills, filled, rested, notional))
    signature = bytes(range(200)) * 3
    trade = request(3, 41, 1, 0, bytes(64), bytes(64))
    part = request(19, 10, 0, 6000 | 1 << 32, bytes(32) + bytes(range(256)) * 2 + bytes(224))
    register = request(20, 10, 1, 0, sha(b'TEST head') + struct.pack('<I', 20) + bytes(28), signature)
    paired = request(20, 11, 2, 0, sha(b'TEST head 2') + struct.pack('<I', 21) + bytes(28), signature)
    paired = paired[:76] + b'\1\2\3\4' + paired[80:100] + b'\5\6\7\x08' + paired[104:]     # its R commitment
    piece = request(16, 11, 2, 11, request_id(paired) + bytes(624))
    pause = request(21, 10, 7, 3, bytes([0, 0]) + bytes(6) + struct.pack('<Q', 99) + bytes(48), bytes(64))
    tick = leader_row_request(chain, market, WORM_TICK, 7, 1_765_000_000_123)
    placed = 3      # the TICK's code: its orders rest at 1008, 1009, 1010
    part2 = request(19, 10, 1, 6000 | 1 << 32, sha(b'TEST next') + bytes(range(256)) * 2 + bytes(224))
    trade2 = request(3, 42, 1, 0, bytes(range(64)), bytes(64))
    observed = b''.join(bytes([s]) + struct.pack('<Q', 5_000_000_000) + sha(b'TEST observation %d' % s) * 2
                        for s in (0, 1, 3))
    fund = (auth + chain + struct.pack('<IIII', WORM_FUND, market, 12, 0) + struct.pack('<QQII', 0, 0, 64, 0) +
            struct.pack('<Q', 5_000_000_000) + bytes(56) + struct.pack('<H', len(observed)) + observed)
    fill = [fill_record(1000, 42, 305, 2)]
    heads = {i: sha(b'TEST manifest %d' % i) for i in range(10)}
    # (row index, request, compact row, fills, manifest head or None, (number, time) of the TICK); positions 1001 ..
    rows = [
        (0, trade, reply(trade, 1001, 3, status=0, fills=1, filled=2, rested=0, notional=610), fill, None, None),
        (1, part, reply(part, 1002, 19), [], heads[1], (0, 0)),
        (2, register, reply(register, 1003, 20, rested=9), [], heads[2], (0, 0)),
        (3, paired, reply(paired, 1004, 20, control=AWAITING_BACKUP, rested=AWAITING_BACKUP), [], None, None),
        (4, piece, reply(piece, 1005, 20, rested=3), [], heads[4], (0, 0)),
        (5, pause, reply(pause, 1006, 21, rested=2), [], heads[5], (0, 0)),
        (6, tick, reply(tick, 1007, 22, rested=placed), [], heads[6], (7, 1_765_000_000_123)),
        (7, part2, reply(part2, 1007 + placed + 1, 19), [], heads[7], (0, 0)),
        (8, trade2, reply(trade2, 1007 + placed + 2, 3, status=0, rested=1), [], None, None),
        (9, fund, reply(fund, 1007 + placed + 3, WORM_FUND), [], heads[9], (0, 0)),
    ]
    # The tree: one leaf a position; the TICK's placements after its own leaf, with its arrival and ring slot.
    leaves, at = [], {}
    for i, req, row, fills, head, _ in rows:
        at[i] = len(leaves)
        leaves.append(leaf_of(req, row, fills, 5000 + i, i + 1, head))
        if row[41] == WORM_TICK:
            leaves += placement_receipts(struct.unpack_from('<Q', row, 32)[0], placed, 5000 + i, i + 1)
    if len(leaves) != len(rows) + placed or at[7] != 7 + placed:
        failures.append(('tree', 'the placements are not between the TICK and the next row'))
    root, levels = tree_hash(leaves), tree_levels(leaves)
    plain = [(i, at[i], i + 1, 5000 + i, fills) for i, _, _, fills, head, _ in rows if head is None]
    v2 = [(i, at[i], i + 1, 5000 + i, fills) for i, _, _, fills, head, _ in rows if head is not None]
    extras = {i: (head, *leader) for i, _, _, _, head, leader in rows if head is not None}
    proofs = {}
    for payload in (encode_batch(3, levels, plain), encode_batch(3, levels, v2, extras)):
        for _, r, item in parse_any(payload) or []:
            proofs.setdefault(r, Parts()).add(item, payload)

    def rebuilt(i, req, row, proof, time_shift=0, group_shift=0):
        if row[41] == WORM_TICK:
            return leader_row_request(chain, market, WORM_TICK, proof['group'] + group_shift,
                                      proof['time'] + time_shift)
        return req
    for i, req, row, _, head, _ in rows:
        proof = proofs[i].proof() if i in proofs else None
        ok, why = verify_row(rebuilt(i, req, row, proof), row, proof, root)
        if not ok:
            failures.append((i, 'does not verify', why))
            continue
        if head is None:
            continue
        bad = dict(proof, head=sha(b'another head'))
        if verify_row(rebuilt(i, req, row, proof), row, bad, root)[0]:
            failures.append((i, 'another manifest head verifies'))
        if verify_row(rebuilt(i, req, row, proof), row, dict(proof, head=None), root)[1] != \
                "no manifest head (a v2 row's proof carries it: TC/api-proof/v3)":
            failures.append((i, 'a proof without the manifest head is not refused for it'))
        for byte, what in ((56, 'code'), (44, 'control')):
            changed = bytearray(row)
            changed[byte] ^= 1
            if verify_row(rebuilt(i, req, bytes(changed), proof), bytes(changed), proof, root)[0]:
                failures.append((i, f'another {what} verifies'))
        if row[41] == WORM_TICK:
            if verify_row(rebuilt(i, req, row, proof, time_shift=1), row, proof, root)[0]:
                failures.append((i, 'a TICK rebuilt with another time verifies'))
            if verify_row(rebuilt(i, req, row, proof, group_shift=1), row, proof, root)[0]:
                failures.append((i, 'a TICK rebuilt with another number verifies'))
    # Without its placements' leaves the tree is another: the rows after the TICK sit `placed` leaves further on.
    if tree_hash([x for t, x in enumerate(leaves) if not at[6] < t <= at[6] + placed]) == root:
        failures.append(('tree', 'the placements change nothing'))
    try:
        leader_row_request(chain, market, 23, 7, 0)
        failures.append((7, 'a kind 23 leader row is built'))
    except ValueError:
        pass
    # The paired REGISTER's opening is a control leaf: taken as a v2 row (control 0) it does not verify.
    opening = bytearray(rows[3][2])
    opening[44:48] = bytes(4)
    if verify_row(paired, bytes(opening), dict(proofs[3].proof(), head=heads[3]), root)[0]:
        failures.append((3, 'the opening read as a v2 row verifies'))
    # The v2 leaf is the one tensor-view's worm.rs worm_leaf and worm_vm_auth.cuh worm_vm_leaf form.
    expect = sha(LEAF_B + sha(WORM_VM_LEAF + request_id(register) + heads[2]) +
                 struct.pack('<QBBHIIIQ', 1003, CONTROL_STATUS, 0, 0, 0, 20, 9, 0))
    if receipt_leaf(expect, 5002, 3) != leaves[2]:
        failures.append((2, 'the v2 leaf is not worm_leaf'))
    # WORM_FUND's request id covers its header and body (the kind-12 form), not the observations after them.
    if request_id(fund) != sha(REQUEST_DOMAIN + fund[:AUTH_HEADER + 64]) or tick_placements(rows[9][2]) != 0 or \
            tick_placements(rows[6][2]) != placed or tick_fields(tick) != (7, 1_765_000_000_123):
        failures.append(('fund', 'request id, placements or tick fields'))
    # The card's batching of the same range (row_proofs_build.cuh): two clients, the operator's TICK among them.
    clients = {i: 'operator' if i == 6 else 'a' if i % 2 else 'b' for i, *_ in rows}
    heads_of = {i: head for i, _, _, _, head, _ in rows if head is not None}
    whole = [(i, req, row, fills, 5000 + i, i + 1) for i, req, row, fills, _, _ in rows]
    root2, datagrams = range_batches(3, whole, clients, heads_of)
    if root2 != root:
        failures.append(('batches', 'range_batches builds another tree'))
    proofs2 = {}
    for first, last, members, payload in datagrams:
        v3 = payload[:16] == V3_TAG
        if len(payload) > PAYLOAD or any((m in heads_of) != v3 for m in members) or \
                len({clients[m] for m in members}) != 1:
            failures.append(('batches', members, 'a datagram mixes clients or formats, or is too long'))
        for _, r, item in parse_any(payload) or []:
            proofs2.setdefault(r, Parts()).add(item, payload)
    for i, req, row, _, head, _ in rows:
        proof = proofs2[i].proof() if i in proofs2 else None
        ok, why = verify_row(rebuilt(i, req, row, proof), row, proof, root)
        if not ok:
            failures.append((i, 'batched: does not verify', why))
        elif head is not None and (proof['head'] != head or (proof['group'], proof['time']) !=
                                   (tick_fields(req) if row[41] == WORM_TICK else (0, 0))):
            failures.append((i, 'batched: another head or leader fields'))
    return failures


if __name__ == '__main__':
    worm_vm = check_worm_vm()
    print(f'row proofs of Worm VM v2 rows (TC/api-proof/v3): {len(worm_vm)} failures', worm_vm[:5])
    amounts = check_amounts()
    print(f'row proofs of amount rows (a settle with D, a withdraw with x): {len(amounts)} failures', amounts[:5])
    batching = check_batching()
    print(f'row proof batching (TC/api-proof/v2) self-check: {len(batching)} failures', batching[:5])
    rows, failures = check_vectors(*sys.argv[1:2])
    print(f'row proof vectors: {rows} rows recorded on the cards, {len(failures)} failures', failures[:5])
    sys.exit(1 if failures or batching or amounts or worm_vm or not rows else 0)
