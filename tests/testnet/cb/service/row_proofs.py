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
PROOF_TAGS = (PROOF_TAG, BATCH_TAG)
HEAD, FILL, HASH, PAYLOAD = 64, 24, 32, 1200
BATCH_HEAD, ENTRY, WINDOW, BATCH_ROWS = 32, 56, 256, 64      # core_b_row_proofs.cuh
REQUEST_DOMAIN = domain('amoeba/tensor/request/v1')
AUTH_HEADER = 104
COMPACT_ROW = 68
APPLIED = 0
CONTROL_STATUS = 2      # auth.cuh control_leaf
FIELDS = ('k', 'row', 'part', 'parts', 'leaf', 'leaves', 'slot', 'arrival', 'fills', 'fill_first', 'fill_count', 'depth')


def request_id(request):
    """auth.cuh apply_with's request id: the domain, then the signed bytes (header and body)."""
    body = struct.unpack_from('<I', request, 96)[0]
    return sha(REQUEST_DOMAIN + request[:AUTH_HEADER + body])


def row_head(row):
    """The outcome head a compact reply row carries: identity 32, position u64, admission, kind, status, reason,
    control u32, fills, filled, rested u32, notional u64 (service.chain_outcome)."""
    position = struct.unpack_from('<Q', row, 32)[0]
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
    """One TC/api-proof/v2 datagram payload: [proof dict for each row] (verify_row's), or None when malformed."""
    if len(payload) < BATCH_HEAD or payload[:16] != BATCH_TAG:
        return None
    k, leaves, rows, nodes, zero = struct.unpack_from('<IIHHI', payload, 16)
    if not rows or zero or rows > BATCH_ROWS:
        return None
    at, out = BATCH_HEAD, []
    for _ in range(rows):
        if at + ENTRY > len(payload):
            return None
        row, leaf, slot, fills, arrival = struct.unpack_from('<IIIIQ', payload, at)
        leaf_hash = payload[at + 24:at + 56]
        at += ENTRY
        if fills > (len(payload) - at) // FILL:
            return None
        records = [payload[at + i * FILL:at + (i + 1) * FILL] for i in range(fills)]
        at += fills * FILL
        out.append(dict(k=k, row=row, part=0, parts=1, leaf=leaf, leaves=leaves, slot=slot, arrival=arrival,
                        fills=fills, fill_first=0, fill_count=fills, depth=0, fill_records=records,
                        leaf_hash=leaf_hash, bad=None))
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
    if payload[:16] == BATCH_TAG:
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
SLH_PART, SLH_LAST_PIECE, ROOT_SIGNED_KINDS = 16, 11, (1, 2, 9, 15, 17)


def reply_kind(request, row):
    """The kind `request`'s applied reply row carries: the request's own, but the root request's (the row's, a
    root-signed kind) for a paired root's last SLH_PART. Bound through the head: a control event's head has filled = its
    kind; a CASH's head is its amounts' (its kind then rests on the piece's context, as a trade's on its request)."""
    kind = struct.unpack_from('<I', request, 64)[0]
    if kind == SLH_PART and len(request) >= 96 and struct.unpack_from('<Q', request, 88)[0] == SLH_LAST_PIECE and \
            len(row) > 41 and row[41] in ROOT_SIGNED_KINDS:
        return row[41]
    return kind


def event_of(request, fills, head, kind=None):
    """The event leaf of `request`'s outcome: format_b_model.event_leaf, except that an AMOUNT_KINDS request (no fill
    records) binds its head as it is, whatever its fills field holds. `kind`: the outcome's kind (reply_kind), when it
    is not the request's own."""
    kind = struct.unpack_from('<I', request, 64)[0] if kind is None else kind
    if kind in AMOUNT_KINDS and not fills and struct.unpack_from('<I', head, 12)[0]:
        return hashlib.sha256(LEAF_B + request_id(request) + head).digest()
    return event_leaf(request_id(request), fills, head)


def verify_row(request, row, proof, receipt_root):
    """(True, None) when the applied compact `row` answering `request` is the leaf `proof` places in the tree whose
    root is `receipt_root` (the certified range's), else (False, reason)."""
    if proof is None:
        return False, 'no proof'
    if proof.get('bad'):
        return False, proof['bad']
    if len(row) != COMPACT_ROW or row[40] != APPLIED:
        return False, 'not an applied row'
    if row[:32] != hashlib.sha256(request).digest():
        return False, "another request's row"
    # The head binds the outcome; the row's kind and control bytes are bound through it: the kind is the request's,
    # and an event that is not a trade (status CONTROL_STATUS) has head filled = kind and rested = control.
    kind, control = reply_kind(request, row), struct.unpack_from('<I', row, 44)[0]
    filled, rested = struct.unpack_from('<II', row, 52)
    if row[41] != kind or (row[42] == CONTROL_STATUS and (filled != kind or rested != control)):
        return False, 'kind or control differs from the head'
    head = row_head(row)
    if kind in AMOUNT_KINDS:
        if proof['fill_records']:
            return False, 'fill count differs'
    elif struct.unpack_from('<I', head, 12)[0] != len(proof['fill_records']):
        return False, 'fill count differs'
    try:
        event = event_of(request, proof['fill_records'], head, kind)
    except (ValueError, AssertionError, struct.error):
        return False, 'malformed'
    leaf = receipt_leaf(event, proof['arrival'], proof['slot'])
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


def leaf_of(request, row, fills, arrival, slot):
    return receipt_leaf(event_of(request, fills, row_head(row), reply_kind(request, row)), arrival, slot)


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


def encode_batch(k, levels, entries):
    """One TC/api-proof/v2 datagram: entries [(row index, leaf index, slot, arrival, fills)], leaf indices rising."""
    leaves = len(levels[0])
    nodes = multiproof_nodes(levels, [t for _, t, *_ in entries])
    out = BATCH_TAG + struct.pack('<IIHHI', k, leaves, len(entries), len(nodes), 0)
    for index, t, slot, arrival, fills in entries:
        out += struct.pack('<IIIIQ', index, t, slot, len(fills), arrival) + levels[0][t] + b''.join(fills)
    return out + b''.join(nodes)


def range_batches(k, rows, clients=None):
    """The card's batching (core_b_live_sink.cu build_row_proofs), byte for byte: rows as range_proofs takes them,
    `clients` {row index: client} (None: one client). Returns (receipt root, [(first row, last row, [row indices],
    payload)]) in the card's part order: by window, then by each client's first row in it, then in row order; a row
    whose entry and proof would not fit one datagram alone goes as its v1 parts (each its own item)."""
    leaves = [leaf_of(request, row, fills, arrival, slot) for _, request, row, fills, arrival, slot in rows]
    m = len(leaves)
    if not m:
        return tree_hash(leaves), []
    levels = tree_levels(leaves)
    info = {index: (t, fills, arrival, slot) for t, (index, _, _, fills, arrival, slot) in enumerate(rows)}
    client = (lambda i: clients.get(i)) if clients is not None else (lambda i: None)
    batched = {i for i, (t, fills, _, _) in info.items()
               if BATCH_HEAD + ENTRY + len(fills) * FILL + solo_nodes(m, t) * HASH <= PAYLOAD}
    heads, chains = [], {}
    for i in sorted(info):
        if i not in batched:
            heads.append(i)
            continue
        key = (i // WINDOW, client(i))
        if key not in chains:
            chains[key] = []
            heads.append(i)
        chains[key].append(i)
    out = []
    for h in heads:
        if h not in batched:
            t, fills, arrival, slot = info[h]
            for payload in encode_parts(k, h, t, m, slot, arrival, fills, inclusion_path(t, leaves)):
                out.append((h, h, [h], payload))
            continue
        part, size, nodes, last = [], BATCH_HEAD, 0, 0

        def close():
            entries = [(i, info[i][0], info[i][3], info[i][2], info[i][1]) for i in part]
            out.append((part[0], part[-1], list(part), encode_batch(k, levels, entries)))
        for i in chains[(h // WINDOW, client(h))]:
            t, fills = info[i][0], info[i][1]
            e = ENTRY + len(fills) * FILL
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


if __name__ == '__main__':
    amounts = check_amounts()
    print(f'row proofs of amount rows (a settle with D, a withdraw with x): {len(amounts)} failures', amounts[:5])
    batching = check_batching()
    print(f'row proof batching (TC/api-proof/v2) self-check: {len(batching)} failures', batching[:5])
    rows, failures = check_vectors(*sys.argv[1:2])
    print(f'row proof vectors: {rows} rows recorded on the cards, {len(failures)} failures', failures[:5])
    sys.exit(1 if failures or batching or amounts or not rows else 0)
