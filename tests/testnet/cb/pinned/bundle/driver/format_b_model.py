#!/usr/bin/env python3
"""Independent model of commitment format B (docs/state-commitments.md).

The decision of 16 November 2026: no running market digest; each event has
a leaf (request hash, fills, outcome head with its arrival position); each node
commits to a tree over its own events, binding the first position and the count;
the node id, which binds its parent, is the only chain. The leader's early receipt
binds market, view, position, request hash, outcome head and fills, signed.

Plain hashlib and struct, and RFC 8032 Ed25519 written here from the RFC's
reference code (section 6). It never decides what a market does (the market's
outcomes come from tests/cancel_scan_model.py, written from the rules) and never
consumes a hash the GPU produced. It is the rulebook later slices are checked
against.

    python3 tests/format_b_model.py            check tests/format_b_vectors.json and run the tests
    python3 tests/format_b_model.py --write    rewrite the vectors (the recorded command)
"""
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cancel_scan_model as csm  # noqa: E402
from commitment_v2_model import EMPTY, domain, inclusion_path, inclusion_tree, sha, tree_hash  # noqa: E402

VECTORS = HERE / "format_b_vectors.json"

# ---- Domains -------------------------------------------------------------------
# The runtime's (b1) and the batched fixture's (tests/batched_node.cu FORMAT_LEAF_DOMAIN,
# a TC_CONST char[32] "amoeba/tensor/event-leaf/x", zero padded like domain()).
LEAF_B = domain("amoeba/tensor/event-leaf/b1")
LEAF_FIXTURE = domain("amoeba/tensor/event-leaf/x")
PLACEMENT_B = domain("amoeba/tensor/placement-leaf/b1")
NODE_EVENTS_B = domain("amoeba/tensor/node-events/b1")
NODE_ID_B = domain("amoeba/tensor/prefix/b1")
SUNSET_MARK = domain("amoeba/tensor/sunset-node/v1")
SLOT_NODE = domain("amoeba/tensor/slot-node/v1")
RECEIPT_LEAF_B = domain("amoeba/tensor/receipt-leaf/b1")
EARLY_RECEIPT_B = domain("amoeba/tensor/early-receipt/b1")

ACCEPTED, REJECTED = 0, 1


# ---- Leaves --------------------------------------------------------------------

def outcome_head(position, status, reason, fills, filled, rested, notional):
    """tc::Outcome's first 32 bytes: position u64, status u8, reason u8, pad u16,
    fills u32, filled u32, rested u32, notional u64."""
    return struct.pack("<QBBHIIIQ", position, status, reason, 0, fills, filled, rested, notional)


def head_fields(head):
    position, status, reason, pad, fills, filled, rested, notional = struct.unpack("<QBBHIIIQ", head)
    return dict(position=position, status=status, reason=reason, pad=pad, fills=fills, filled=filled,
                rested=rested, notional=notional)


def fill_bytes(maker_position, maker_account, price, qty):
    """tc::FillRecord, 24 bytes."""
    return struct.pack("<QIIII", maker_position, maker_account, price, qty, 0)


def event_leaf(request_hash, fills, head, leaf_domain=LEAF_B):
    """H(D || request hash || fills in order || outcome head). The head's fill count
    must be the number of fills given: the leaf binds both."""
    assert len(request_hash) == 32 and len(head) == 32
    assert all(len(f) == 24 for f in fills)
    if head_fields(head)["fills"] != len(fills):
        raise ValueError("outcome head's fill count differs from the fills")
    return sha(leaf_domain + request_hash + b"".join(fills) + head)


def fixture_leaf(order64, fills, head):
    """The batched fixture's form (tests/batched_node.cu format_leaf): the request
    hash is SHA-256 of the 64-byte order, the domain is event-leaf/x."""
    assert len(order64) == 64
    return event_leaf(sha(order64), fills, head, LEAF_FIXTURE)


def placement_leaf(record_hash, head):
    """A maker-slot placement point (or slot record) at its own stream position (plan I15, D3)."""
    assert len(record_hash) == 32 and len(head) == 32
    return sha(PLACEMENT_B + record_hash + head)


# ---- Node --------------------------------------------------------------------

def node_events_root(genesis, market, first, count, tree):
    return sha(NODE_EVENTS_B + genesis + struct.pack("<IQQ", market, first, count) + tree)


class Node:
    __slots__ = ("market", "view", "first", "count", "parent", "events", "state", "sunset", "slots", "id")

    def __init__(self, genesis, market, view, first, leaves, parent, state, sunset=0, slots=None):
        self.market, self.view, self.first, self.count = market, view, first, len(leaves)
        self.parent, self.state, self.sunset, self.slots = parent, state, sunset, slots
        self.events = node_events_root(genesis, market, first, len(leaves), tree_hash(leaves))
        self.id = node_id(genesis, self)

    @property
    def position(self):
        return self.first + self.count - 1


def node_id(genesis, node):
    """protocol/history.cuh node_id's field order, with the b1 domain and the node's
    event root in the history field."""
    data = NODE_ID_B + genesis + struct.pack("<IQQ", node.market, node.view, node.position)
    data += node.parent + node.events + node.state
    if node.sunset:
        data += SUNSET_MARK + struct.pack("<I", node.sunset)
    if node.slots is not None:
        data += SLOT_NODE + node.slots
    return sha(data)


def node_id_valid(genesis, node, parent_position):
    """What a voter checks of a node's header besides its events and state: first
    follows the parent, the id is the hash of the fields."""
    return node.first == parent_position + 1 and node.count >= 0 and node.id == node_id(genesis, node)


# ---- Ed25519, RFC 8032 section 6 (reference code, transcribed) ----------------

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493


def _inv(x):
    return pow(x, _P - 2, _P)


_D = -121665 * _inv(121666) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _add(a, b):
    x1, y1, z1, t1 = a
    x2, y2, z2, t2 = b
    A, B = (y1 - x1) * (y2 - x2) % _P, (y1 + x1) * (y2 + x2) % _P
    C, Dd = t1 * 2 * _D * t2 % _P, z1 * 2 * z2 % _P
    E, F, G, H = B - A, Dd - C, Dd + C, B + A
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _mul(s, p):
    q = (0, 1, 1, 0)
    while s > 0:
        if s & 1:
            q = _add(q, p)
        p = _add(p, p)
        s >>= 1
    return q


def _equal(a, b):
    x1, y1, z1, _ = a
    x2, y2, z2, _ = b
    return (x1 * z2 - x2 * z1) % _P == 0 and (y1 * z2 - y2 * z1) % _P == 0


def _recover_x(y, sign):
    if y >= _P:
        return None
    x2 = (y * y - 1) * _inv(_D * y * y + 1)
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = x * _I % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


_GY = 4 * _inv(5) % _P
_G = (_recover_x(_GY, 0), _GY, 1, _recover_x(_GY, 0) * _GY % _P)


def _compress(p):
    x, y, z, _ = p
    zi = _inv(z)
    x, y = x * zi % _P, y * zi % _P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _decompress(s):
    if len(s) != 32:
        return None
    y = int.from_bytes(s, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    return None if x is None else (x, y, 1, x * y % _P)


def _h(m):
    return hashlib.sha512(m).digest()


def _expand(secret):
    h = _h(secret)
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def ed25519_public(secret):
    a, _ = _expand(secret)
    return _compress(_mul(a, _G))


def ed25519_sign(secret, message):
    a, prefix = _expand(secret)
    A = _compress(_mul(a, _G))
    r = int.from_bytes(_h(prefix + message), "little") % _L
    R = _compress(_mul(r, _G))
    k = int.from_bytes(_h(R + A + message), "little") % _L
    return R + int.to_bytes((r + k * a) % _L, 32, "little")


def ed25519_verify(public, message, signature):
    if len(public) != 32 or len(signature) != 64:
        return False
    A, R = _decompress(public), _decompress(signature[:32])
    if A is None or R is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    k = int.from_bytes(_h(signature[:32] + public + message), "little") % _L
    return _equal(_mul(s, _G), _add(R, _mul(k, A)))


# ---- Early receipt (plan I5) ---------------------------------------------------

def receipt_leaf(leaf, arrival, ring_slot):
    """The step tree's leaf: the event leaf plus the arrival fields the ordering audit reads."""
    return sha(RECEIPT_LEAF_B + leaf + struct.pack("<QI", arrival, ring_slot))


def step_head(genesis, market, leader, view, first, count, step_tree, log_size, log_root, signed_before):
    """The bytes the leader signs once a step (with its granted hot key)."""
    return (EARLY_RECEIPT_B + genesis + struct.pack("<IIQQQ", market, leader, view, first, count) + step_tree +
            struct.pack("<Q", log_size) + log_root + signed_before)


def parse_step_head(head):
    assert len(head) == 32 + 32 + 32 + 32 + 8 + 32 + 32
    market, leader, view, first, count = struct.unpack_from("<IIQQQ", head, 64)
    at = 64 + 32
    return dict(genesis=head[32:64], market=market, leader=leader, view=view, first=first, count=count,
                step_tree=head[at:at + 32], log_size=struct.unpack_from("<Q", head, at + 32)[0],
                log_root=head[at + 40:at + 72], signed_before=head[at + 72:at + 104])


class Receipt:
    """One order's early receipt: the signed step head, the order's own fields, its index and path."""
    __slots__ = ("head", "signature", "request_hash", "fills", "outcome", "arrival", "ring_slot", "index", "path")

    def __init__(self, head, signature, request_hash, fills, outcome, arrival, ring_slot, index, path):
        self.head, self.signature = head, signature
        self.request_hash, self.fills, self.outcome = request_hash, list(fills), outcome
        self.arrival, self.ring_slot, self.index, self.path = arrival, ring_slot, index, list(path)

    @property
    def fields(self):
        return parse_step_head(self.head)

    @property
    def position(self):
        return self.fields["first"] + self.index


def make_step_receipts(secret, genesis, market, leader, view, first, entries, log_size, log_root, signed_before):
    """entries: (request_hash, fills, outcome head, arrival, ring slot) in stream order from `first`."""
    leaves = []
    for k, (request, fills, head, arrival, slot) in enumerate(entries):
        assert head_fields(head)["position"] == first + k, "a step's positions are consecutive"
        leaves.append(receipt_leaf(event_leaf(request, fills, head), arrival, slot))
    head = step_head(genesis, market, leader, view, first, len(entries), tree_hash(leaves), log_size, log_root,
                     signed_before)
    signature = ed25519_sign(secret, head)
    return [Receipt(head, signature, e[0], e[1], e[2], e[3], e[4], k, inclusion_path(k, leaves))
            for k, e in enumerate(entries)]


def verify_receipt(receipt, leader_key, genesis):
    """A client's check. Returns the event leaf the leader stated, or None."""
    try:
        f = receipt.fields
        leaf = event_leaf(receipt.request_hash, receipt.fills, receipt.outcome)
    except (AssertionError, ValueError, struct.error):
        return None
    if f["genesis"] != genesis or not f["count"] or receipt.index >= f["count"]:
        return None
    if head_fields(receipt.outcome)["position"] != f["first"] + receipt.index:
        return None
    tree = inclusion_tree(receipt_leaf(leaf, receipt.arrival, receipt.ring_slot), receipt.index, f["count"],
                          receipt.path)
    if tree is None or tree != f["step_tree"]:
        return None
    if not ed25519_verify(leader_key, receipt.head, receipt.signature):
        return None
    return leaf


# ---- Certificates (a stand-in quorum for the model) ----------------------------
# The runtime's votes and certificates are unchanged by format B (plan I9): they
# sign statements naming the node id. The model needs only "this node id is
# certified": a set of signatures over the id by keys with > 2/3 of the weight.
MODEL_VOTE = domain("amoeba/tensor/model-vote/b1")


def model_certificate(secrets, node_id_bytes):
    return [(k, ed25519_sign(s, MODEL_VOTE + node_id_bytes)) for k, s in enumerate(secrets)]


def model_certified(keys, weights):
    total = sum(weights)

    def check(node_id_bytes, certificate):
        seen, weight = set(), 0
        for k, signature in certificate:
            if k in seen or k >= len(keys):
                return False
            if ed25519_verify(keys[k], MODEL_VOTE + node_id_bytes, signature):
                seen.add(k)
                weight += weights[k]
        return 3 * weight > 2 * total
    return check


# ---- Proofs that a leader lied (plan I5, D2, D12) -------------------------------

def check_lying_leader(receipt, leader_key, genesis, node, certificate, certified, node_leaf, path,
                       parent_position=None, id_of=None):
    """True when the pair is a proof: the leader signed receipt (market, view, p, L),
    and a certified node of the same market and view covers p with a leaf L' != L
    at index p - first. node_leaf is L' and path its inclusion path under the node's tree.
    id_of: the node id rule (default node_id, b1; under agreed node time the b1t id,
    node_time_model.node_id_b1t, which binds the node's time)."""
    leaf = verify_receipt(receipt, leader_key, genesis)
    if leaf is None:
        return False
    f = receipt.fields
    if node.market != f["market"] or node.view != f["view"]:
        return False
    if node.id != (id_of or node_id)(genesis, node) or not certified(node.id, certificate):
        return False
    if parent_position is not None and node.first != parent_position + 1:
        return False
    p = receipt.position
    if not node.count or not node.first <= p <= node.position:
        return False
    tree = inclusion_tree(node_leaf, p - node.first, node.count, path)
    if tree is None or node_events_root(genesis, node.market, node.first, node.count, tree) != node.events:
        return False
    return node_leaf != leaf


def check_receipt_pair(first, second, leader_key, genesis):
    """Two receipts signed by one leader for the same (market, view, position) with
    different event leaves are a proof on their own."""
    a, b = verify_receipt(first, leader_key, genesis), verify_receipt(second, leader_key, genesis)
    if a is None or b is None:
        return False
    fa, fb = first.fields, second.fields
    if (fa["market"], fa["view"], first.position) != (fb["market"], fb["view"], second.position):
        return False
    return a != b


# ---- Leaves of a market's events, from the independent book model ------------------

def book_leaves(book, events, first, form="fixture"):
    """Apply events from position `first` on the cancel_scan_model book; return each
    event's (head, fills, leaf). form: "fixture" (the batched fixture's leaf) or "b1"
    (the runtime's leaf, request hash = SHA-256 of the order row as a stand-in)."""
    out = []
    for k, tx in enumerate(events):
        o, fills = book.apply(tx, first + k)
        head = o.head()
        packed = [csm.pack_fill(f) for f in fills]
        leaf = fixture_leaf(tx.pack(), packed, head) if form == "fixture" else event_leaf(sha(tx.pack()), packed, head)
        out.append((head, packed, leaf))
    return out


def load(seed, count, accounts=16):
    """A deterministic mixed load against an empty book: limits near 500 on both
    sides, some marketable, cancels of the sender's own resting orders, a few rejects."""
    r = random.Random(seed)
    model = csm.Book()
    events, mine = [], {}
    for k in range(count):
        position = k + 1
        account = r.randrange(accounts)
        roll = r.random()
        live = [p for p in mine.get(account, []) if any(o[0] == p for line in model.levels.values() for o in line)]
        if roll < 0.2 and live:
            target = r.choice(live)
            side, price = next((s, pr) for (s, pr), line in model.levels.items() for o in line if o[0] == target)
            tx = csm.cancel(side, price, target, account)
        elif roll < 0.25:
            tx = csm.limit(csm.BID, 0, 0, account)  # zero quantity: a reject
        else:
            side = r.randrange(2)
            price = 500 + (r.randrange(-6, 4) if side == csm.BID else r.randrange(-3, 7))
            tx = csm.limit(side, price, r.randrange(1, 6), account)
        out, _ = model.apply(tx, position)
        if tx.op == csm.OP_LIMIT and out.rested:
            mine.setdefault(account, []).append(position)
        events.append(tx)
    return events


def unpack_tx(row):
    f = struct.unpack("<BBBBIIIIIQQQQQ", row)
    return csm.Tx(f[1], f[2], f[6], f[7], f[5], f[10], f[9], f[4], f[0], f[3], f[8], f[11:14])


# ---- Vectors -------------------------------------------------------------------

GENESIS = bytes([0xA5]) * 32
LEADER_SECRET = bytes([0x11]) * 32
VALIDATOR_SECRETS = [bytes([0x21 + k]) * 32 for k in range(4)]


# ---- A step's receipts in pieces (S5b, 18 November) ------------------------------
# One message a step stops fitting a transport frame at a few hundred leaves. The
# step's receipts then travel in PIECES: piece j of a step of L leaves holds leaves
# [jP, min((j+1)P, L)) for P a power of two. In the RFC 6962 shape each such range
# is a node of the step tree, and the tree over the pieces' roots (as leaves) IS the
# step tree; so a piece carries the signed head, its first index, the sibling hashes
# from its root up, and its leaves, and is checked alone. A leaf's whole path is its
# path inside the piece, then the piece's path.

def piece_ranges(count, piece):
    assert piece and not piece & (piece - 1), "a piece is a power of two of leaves"
    return [(first, min(piece, count - first)) for first in range(0, count, piece)]


def make_pieces(leaves, piece):
    """The pieces of a step whose receipt leaves are `leaves`: (first, leaves, path)."""
    ranges = piece_ranges(len(leaves), piece)
    roots = [tree_hash(leaves[f:f + n]) for f, n in ranges]
    return [(f, leaves[f:f + n], inclusion_path(j, roots)) for j, (f, n) in enumerate(ranges)]


def verify_piece(head, signature, first, piece_leaves, path, piece, leader_key, genesis):
    """Anyone's check of one piece alone: its shape, its root under the signed step
    tree at its own place, the signature. Returns True or False."""
    try:
        f = parse_step_head(head)
    except (AssertionError, struct.error):
        return False
    count = f["count"]
    if f["genesis"] != genesis or not count or first % piece or first >= count:
        return False
    if len(piece_leaves) != min(piece, count - first):
        return False
    pieces = (count + piece - 1) // piece
    tree = inclusion_tree(tree_hash(piece_leaves), first // piece, pieces, path)
    if tree is None or tree != f["step_tree"]:
        return False
    return ed25519_verify(leader_key, head, signature)


def examples():
    v = {}
    # Node 1, positions 1..3: two asks at 100 (3 lots from account 1, 4 from 2), then
    # account 3 buys 5 at 101 (the states of tests/commitment_v2_model.py's examples).
    book = csm.Book()
    events1 = [csm.limit(csm.ASK, 100, 3, 1), csm.limit(csm.ASK, 100, 4, 2), csm.limit(csm.BID, 101, 5, 3)]
    rows1 = book_leaves(book, events1, 1, form="b1")
    # Node 2, positions 4..8: a cancel of account 2's remaining order (position 2),
    # a cancel by the wrong owner, a zero-quantity reject, and two resting bids.
    events2 = [csm.cancel(csm.ASK, 100, 2, 1), csm.cancel(csm.ASK, 100, 2, 2), csm.limit(csm.BID, 0, 0, 4),
               csm.limit(csm.BID, 99, 2, 4), csm.limit(csm.BID, 98, 1, 5)]
    rows2 = book_leaves(book, events2, 4, form="b1")
    leaves1, leaves2 = [r[2] for r in rows1], [r[2] for r in rows2]
    for k, (head, fills, leaf) in enumerate(rows1 + rows2):
        v[f"leaf_{k + 1}"] = dict(head=head.hex(), fills=[f.hex() for f in fills], leaf=leaf.hex())
    zero_state = bytes(32)
    parent0 = sha(domain("amoeba/tensor/model-genesis/b1") + GENESIS)
    node1 = Node(GENESIS, 0, 1, 1, leaves1, parent0, sha(b"state after 3"))
    node2 = Node(GENESIS, 0, 2, 4, leaves2, node1.id, sha(b"state after 8"))
    node2s = Node(GENESIS, 0, 2, 4, leaves2, node1.id, sha(b"state after 8"), slots=bytes([0x5C]) * 32)
    empty = Node(GENESIS, 0, 3, 9, [], node2.id, zero_state)
    v["node_1"] = dict(first=1, count=3, tree=tree_hash(leaves1).hex(), events=node1.events.hex(), id=node1.id.hex())
    v["node_2"] = dict(first=4, count=5, tree=tree_hash(leaves2).hex(), events=node2.events.hex(), id=node2.id.hex(),
                       id_with_slots=node2s.id.hex(), path_of_position_6=[h.hex() for h in inclusion_path(2, leaves2)])
    v["node_empty"] = dict(first=9, count=0, tree=EMPTY.hex(), events=empty.events.hex(), id=empty.id.hex())
    v["placement_leaf"] = placement_leaf(bytes([0x77]) * 32, outcome_head(9, 0, 0, 0, 0, 0, 0)).hex()
    # The early receipts of node 2's events as one step of view 2, leader 1.
    entries = [(sha(tx.pack()), fills, head, 100 + k, 7 + k) for k, (tx, (head, fills, _)) in
               enumerate(zip(events2, rows2))]
    receipts = make_step_receipts(LEADER_SECRET, GENESIS, 0, 1, 2, 4, entries, 105, bytes([0x33]) * 32,
                                  bytes([0x44]) * 32)
    r = receipts[2]
    v["receipt_position_6"] = dict(leader_key=ed25519_public(LEADER_SECRET).hex(), head=r.head.hex(),
                                   signature=r.signature.hex(), request_hash=r.request_hash.hex(),
                                   outcome=r.outcome.hex(), arrival=r.arrival, ring_slot=r.ring_slot,
                                   index=r.index, path=[h.hex() for h in r.path],
                                   receipt_leaf=receipt_leaf(leaves2[2], r.arrival, r.ring_slot).hex())
    # The batched fixture's form over a deterministic 64-event load from an empty book.
    fixture_events = load(20261116, 64)
    rows = book_leaves(csm.Book(), fixture_events, 1, form="fixture")
    v["fixture_64"] = dict(seed=20261116, count=64, events=[tx.pack().hex() for tx in fixture_events],
                           leaves=[r[2].hex() for r in rows], tree=tree_hash([r[2] for r in rows]).hex(),
                           fills=sum(len(r[1]) for r in rows))
    # S5b pieces: an 11-leaf step tree in pieces of 4 (three pieces, the last of 3),
    # and node 2's signed step (5 receipts) in pieces of 2 (the last of 1).
    leaves11 = [receipt_leaf(sha(struct.pack("<Q", k)), 200 + k, k) for k in range(11)]
    v["piece_11_of_4"] = dict(leaves=[h.hex() for h in leaves11], tree=tree_hash(leaves11).hex(), piece=4,
                              pieces=[dict(first=f, count=len(pl), root=tree_hash(pl).hex(), path=[h.hex() for h in pp])
                                      for f, pl, pp in make_pieces(leaves11, 4)])
    step_leaves = [receipt_leaf(event_leaf(r.request_hash, r.fills, r.outcome), r.arrival, r.ring_slot) for r in receipts]
    v["piece_step_node_2_of_2"] = dict(head=receipts[0].head.hex(), signature=receipts[0].signature.hex(), piece=2,
                                       leaves=[h.hex() for h in step_leaves],
                                       pieces=[dict(first=f, count=len(pl), path=[h.hex() for h in pp])
                                               for f, pl, pp in make_pieces(step_leaves, 2)])
    return v, dict(book=book, events2=events2, rows2=rows2, node1=node1, node2=node2, receipts=receipts,
                   leaves2=leaves2, parent0=parent0, leaves11=leaves11, step_leaves=step_leaves)


# ---- Tests ---------------------------------------------------------------------

def tests():
    v, x = examples()
    leader_key = ed25519_public(LEADER_SECRET)
    keys = [ed25519_public(s) for s in VALIDATOR_SECRETS]
    certified = model_certified(keys, [1, 1, 1, 1])
    node2, leaves2, receipts = x["node2"], x["leaves2"], x["receipts"]
    cert = model_certificate(VALIDATOR_SECRETS[:3], node2.id)
    count = 0

    def ok(condition, what):
        nonlocal count
        if not condition:
            raise AssertionError(what)
        count += 1

    # RFC 8032 test 1 (section 7.1): the transcribed Ed25519 is the RFC's.
    secret1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    ok(ed25519_public(secret1).hex() == "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
       "RFC 8032 test 1 public key")
    ok(ed25519_sign(secret1, b"").hex() == "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
       "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b", "RFC 8032 test 1 signature")

    # Leaves are independent: a leaf depends on its own event only.
    ok(node2.count == 5 and node2.position == 8, "node 2 covers 4..8")
    ok(node_id_valid(GENESIS, node2, 3) and not node_id_valid(GENESIS, node2, 4), "first follows the parent")
    # The fixture's leaf layout: the fills in the head must match the fills given.
    head, fills, _ = x["rows2"][0]
    try:
        event_leaf(sha(b"x"), fills + [fill_bytes(1, 1, 1, 1)], head)
        ok(False, "fill count mismatch accepted")
    except ValueError:
        ok(True, "")
    # Every field of the leaf matters.
    h3 = bytes.fromhex(v["leaf_3"]["head"])
    f3 = [bytes.fromhex(f) for f in v["leaf_3"]["fills"]]
    base = event_leaf(sha(b"request 3"), f3, h3)
    ok(event_leaf(sha(b"other"), f3, h3) != base, "request hash bound")
    swapped = [f3[1], f3[0]]
    ok(event_leaf(sha(b"request 3"), swapped, h3) != base, "fill order bound")
    same_totals = [fill_bytes(1, 1, 100, 2), fill_bytes(2, 2, 100, 3)]  # 5 lots, notional 500, other makers
    ok(event_leaf(sha(b"r"), same_totals, h3) != event_leaf(sha(b"r"), f3, h3), "fills bound beyond totals")
    ok(len(f3) == 2 and head_fields(h3)["filled"] == 5 and head_fields(h3)["notional"] == 500, "the third event")
    # The node root binds first and count: a shifted node is a different root.
    tree2 = tree_hash(leaves2)
    ok(node_events_root(GENESIS, 0, 5, 5, tree2) != node2.events, "first bound")
    ok(node_events_root(GENESIS, 0, 4, 6, tree2) != node2.events, "count bound")
    ok(node_events_root(GENESIS, 1, 4, 5, tree2) != node2.events, "market bound")
    ok(node_events_root(bytes(32), 0, 4, 5, tree2) != node2.events, "genesis bound")
    # The node id binds the parent, the events and the state, and the slot section.
    ok(Node(GENESIS, 0, 2, 4, leaves2, bytes(32), node2.state).id != node2.id, "parent bound")
    ok(Node(GENESIS, 0, 2, 4, leaves2, node2.parent, bytes(32)).id != node2.id, "state bound")
    ok(Node(GENESIS, 0, 3, 4, leaves2, node2.parent, node2.state).id != node2.id, "view bound")
    ok(Node(GENESIS, 0, 2, 4, leaves2[:4] + [leaves2[3]], node2.parent, node2.state).id != node2.id, "a leaf bound")

    # Every receipt verifies; its leaf is the node's leaf at its position.
    for k, r in enumerate(receipts):
        ok(verify_receipt(r, leader_key, GENESIS) == leaves2[k], f"receipt {k} verifies")
        ok(r.position == 4 + k, "receipt position")
    r = receipts[2]
    other_key = ed25519_public(bytes([0x99]) * 32)
    ok(verify_receipt(r, other_key, GENESIS) is None, "another key")
    ok(verify_receipt(r, leader_key, bytes(32)) is None, "another genesis")
    bad = Receipt(r.head, r.signature, r.request_hash, r.fills, r.outcome, r.arrival + 1, r.ring_slot, r.index, r.path)
    ok(verify_receipt(bad, leader_key, GENESIS) is None, "arrival number bound")
    bad = Receipt(r.head, r.signature, r.request_hash, r.fills, r.outcome, r.arrival, r.ring_slot, r.index + 1, r.path)
    ok(verify_receipt(bad, leader_key, GENESIS) is None, "index bound")
    shifted = outcome_head(**{**{k: v_ for k, v_ in head_fields(r.outcome).items() if k != "pad"}, "position": 7})
    bad = Receipt(r.head, r.signature, r.request_hash, r.fills, shifted, r.arrival, r.ring_slot, r.index, r.path)
    ok(verify_receipt(bad, leader_key, GENESIS) is None, "head position must be first + index")
    sig = bytearray(r.signature)
    sig[5] ^= 1
    bad = Receipt(r.head, bytes(sig), r.request_hash, r.fills, r.outcome, r.arrival, r.ring_slot, r.index, r.path)
    ok(verify_receipt(bad, leader_key, GENESIS) is None, "signature checked")

    # The certificate stand-in: 3 of 4 certify, 2 of 4 do not, duplicates do not count.
    ok(certified(node2.id, cert), "3 of 4 certify")
    ok(not certified(node2.id, cert[:2]), "2 of 4 do not")
    ok(not certified(node2.id, cert[:2] + [cert[0]]), "a repeated vote counts once")

    # Lying leader: the leader's receipt says L at position 6; the certified node has L.
    path6 = inclusion_path(2, leaves2)
    ok(not check_lying_leader(r, leader_key, GENESIS, node2, cert, certified, leaves2[2], path6, 3),
       "an honest leader is not proved lying")
    # The leader lied: it receipted a different outcome for position 6 in this view.
    lie_head = outcome_head(6, REJECTED, 9, 0, 0, 0, 0)
    entries = [(sha(tx.pack()), fl, hd, 100 + k, 7 + k) for k, (tx, (hd, fl, _)) in
               enumerate(zip(x["events2"], x["rows2"]))]
    entries[2] = (entries[2][0], [], lie_head, entries[2][3], entries[2][4])
    lies = make_step_receipts(LEADER_SECRET, GENESIS, 0, 1, 2, 4, entries, 105, bytes([0x33]) * 32, bytes([0x44]) * 32)
    lie = lies[2]
    ok(verify_receipt(lie, leader_key, GENESIS) is not None, "the lie is a valid receipt")
    ok(check_lying_leader(lie, leader_key, GENESIS, node2, cert, certified, leaves2[2], path6, 3),
       "receipt + certified node + path prove the lie")
    ok(not check_lying_leader(lie, leader_key, GENESIS, node2, cert[:2], certified, leaves2[2], path6, 3),
       "an uncertified node proves nothing")
    ok(not check_lying_leader(lie, leader_key, GENESIS, node2, cert, certified, leaves2[3], path6, 3),
       "a leaf off its path proves nothing")
    ok(not check_lying_leader(lie, leader_key, GENESIS, node2, cert, certified, leaves2[3],
                              inclusion_path(3, leaves2), 3), "another position's leaf proves nothing")
    later = Node(GENESIS, 0, 3, 4, leaves2, node2.parent, node2.state)
    ok(not check_lying_leader(lie, leader_key, GENESIS, later, model_certificate(VALIDATOR_SECRETS[:3], later.id),
                              certified, leaves2[2], path6, 3), "a node of another view proves nothing (D2)")
    # A node that does not bind first: the same tree claimed one position later.
    fake = Node(GENESIS, 0, 2, 5, leaves2, node2.parent, node2.state)
    ok(not check_lying_leader(lie, leader_key, GENESIS, fake, model_certificate(VALIDATOR_SECRETS[:3], fake.id),
                              certified, leaves2[1], inclusion_path(1, leaves2), 3),
       "a node whose first does not follow its parent proves nothing")
    # Two receipts, one leader, same (market, view, position), different leaves.
    ok(check_receipt_pair(r, lie, leader_key, GENESIS), "a pair of receipts is a proof alone")
    ok(not check_receipt_pair(r, receipts[2], leader_key, GENESIS), "the same receipt twice is not")
    ok(not check_receipt_pair(r, receipts[3], leader_key, GENESIS), "different positions are not")
    other_view = make_step_receipts(LEADER_SECRET, GENESIS, 0, 1, 5, 4, entries, 105, bytes([0x33]) * 32,
                                    bytes([0x44]) * 32)
    ok(not check_receipt_pair(r, other_view[2], leader_key, GENESIS), "different views are not (D12)")

    # The fixture form over the 64-event load: the leaves are those of an
    # independent replay, and the load is not trivial.
    fx = v["fixture_64"]
    ok(fx["fills"] > 8, "the load trades")
    again = book_leaves(csm.Book(), [csm.Tx.__new__(csm.Tx) for _ in range(0)], 1)
    ok(again == [] and [bytes.fromhex(h) for h in fx["leaves"]] ==
       [r[2] for r in book_leaves(csm.Book(), [unpack_tx(bytes.fromhex(e)) for e in fx["events"]], 1)],
       "the fixture vectors replay from their own event rows")
    return count


# ---- Slice S4: the runtime's format-B bytes beyond S0 -------------------------
# docs/state-commitments.md. The market root and the state root lose
# the digest and the history (plan I4, D7); a non-trade event's leaf is the event
# leaf over a control head; the kept trees' version tag (never committed) has a
# rule of its own. Checked against the device by tests/format_b_runtime_gpu.py.

MARKET_STATE_B = domain("amoeba/tensor/market-state/b1")
AUTH_STATE_B = domain("amoeba/tensor/auth-state/b1")
KEPT_VERSION_B = domain("amoeba/tensor/kept-version/b1")
CONTROL_STATUS = 2


# ---- Chunked levels (label b2): the device's TC_CHUNKED_LEVELS build ---------------------
# Off by default: every function below is b1's, byte for byte. use_chunked_levels() turns
# market_root_b, state_root_b and state_root_b1s into their b2 forms
# (chunked_levels_model.market_root_b2 / state_root_b2, and auth-state/b2s with slots), so
# every runner that checks B's roots through this module checks b2 with one switch.
CHUNKED_LEVELS = False
AUTH_STATE_B2S = domain("amoeba/tensor/auth-state/b2s")


def use_chunked_levels(on=True):
    global CHUNKED_LEVELS
    CHUNKED_LEVELS = bool(on)


def market_root_b(market, executed, balances, book):
    """commitment/market.cuh market_root under B: format 2's fields without the digest.
    balances {account: (net_lots, cash_ticks)}, book {(side, price): [(position, account, remaining)]}.
    With use_chunked_levels(): market-state/b2 over the v3 level leaves."""
    if CHUNKED_LEVELS:
        import chunked_levels_model as cl
        return cl.market_root_b2(market, executed, balances, book)
    import commitment_v2_model as v2
    accounts, sides = v2.market_trees(balances, book)
    live = sum(len(orders) for orders in book.values())
    return sha(MARKET_STATE_B + struct.pack("<IQ", market, executed) +
               struct.pack("<IIIII", v2.TICKS, v2.ORDERS, v2.ACCOUNTS, v2.GROUP, live) +
               tree_hash(accounts) + tree_hash(sides[0]) + tree_hash(sides[1]))


def book_market_root_b(book):
    """market_root_b of a cancel_scan_model.Book."""
    balances = {a: tuple(v) for a, v in book.balances.items()}
    levels = {k: [tuple(o) for o in line] for k, line in book.levels.items() if line}
    return market_root_b(book.market, book.executed, balances, levels)


def state_root_b(genesis, market_hash, authority_hash):
    """protocol/auth.cuh seal under B: no history (the node binds its event root beside it)."""
    if CHUNKED_LEVELS:
        import chunked_levels_model as cl
        return cl.state_root_b2(genesis, market_hash, authority_hash)
    return sha(AUTH_STATE_B + genesis + market_hash + authority_hash)


def control_head(position, kind, control):
    """The head of an event that is not a trade (grant, revoke): status CONTROL_STATUS,
    filled = kind, rested = control (protocol/auth.cuh record under B)."""
    return outcome_head(position, CONTROL_STATUS, 0, 0, kind, control, 0)


def control_leaf(request_hash, position, kind, control):
    return event_leaf(request_hash, [], control_head(position, kind, control))


def kept_version(node, serial):
    """The kept trees' version tag a state based on `node` gets (auth.cuh set_version)."""
    return sha(KEPT_VERSION_B + node + struct.pack("<Q", serial))


def continues(stream_leaves, base, base_position, x, parent_position):
    """history.cuh continues: whether a stream based on node `base` (id, position)
    whose leaves are {position: leaf} continues certified node x."""
    if x.position < base_position or x.position > max(stream_leaves, default=base_position):
        return False
    if x.position == base_position:
        return x.id == base
    if x.parent != base or parent_position != base_position or parent_position + 1 != x.first:
        return False
    leaves = [stream_leaves.get(p) for p in range(x.first, x.position + 1)]
    return None not in leaves and node_events_root(GENESIS, x.market, x.first, x.count, tree_hash(leaves)) == x.events


# ---- Slice S4b: placement points, imports, closed and final roots under B ------
# docs/state-commitments.md. The slot reference (tests/slots_model/reference.py, Rules(fmt_b=True))
# produces the placement record hashes these leaves take.

AUTH_STATE_B1S = domain("amoeba/tensor/auth-state/b1s")
MARKET_CLOSED_B = domain("amoeba/tensor/market-closed/b1")
MARKET_SETTLED_B = domain("amoeba/tensor/market-settled/b1")
PLACEMENT_STATUS = 3   # a placement point's head status (neither trade status nor CONTROL_STATUS)
PLACEMENT_KIND = 8     # the Result kind the device records a placement point under
IMPORT_KIND = 7        # the Result kind of an import row (OP_CLOSE, OP_SETTLE, oracle price)


def placement_point_leaf(position, record_hash, nchanged, d):
    """A placement point's leaf: status PLACEMENT_STATUS, filled = changed slots, notional = d."""
    return placement_leaf(record_hash, outcome_head(position, PLACEMENT_STATUS, 0, 0, nchanged, 0, d))


def import_leaf(request_hash, position, status, reason, rested, notional):
    """An import row's leaf: an event with no fills."""
    return event_leaf(request_hash, [], outcome_head(position, status, reason, 0, 0, rested, notional))


def state_root_b1s(genesis, market_hash, authority_hash, bank_hash):
    """auth-state/b1s: state_root_b with the slot bank's root as a fourth input (slots on)."""
    if CHUNKED_LEVELS:
        return sha(AUTH_STATE_B2S + genesis + market_hash + authority_hash + bank_hash)
    return sha(AUTH_STATE_B1S + genesis + market_hash + authority_hash + bank_hash)


def closed_root_b1(market_state_b1_root, n, events):
    """A closed market's root under B (v1: settle_reference.roots CLOSED, plus the event root)."""
    return sha(MARKET_CLOSED_B + market_state_b1_root + struct.pack("<Q", n) + events)


def final_root_b1(market, executed, events, n, source, value, k, s, settled_tree):
    """A settled market's root under B: v1's market-settled field order (settle_reference.roots
    FINAL) with the event root in the digest's place."""
    import commitment_v2_model as v2
    return sha(MARKET_SETTLED_B + struct.pack("<IQ", market, executed) + events +
               struct.pack("<IIII", v2.TICKS, v2.ORDERS, v2.ACCOUNTS, v2.GROUP) +
               struct.pack("<QBQQQ", n, source, value, k, s) + settled_tree)


def continues_with_cut(stream_leaves, base, base_position, x, parent_position, cut_leaf):
    """The carry rule with slots under B: continues, and a tail run past x carries only
    when its first leaf after x is the placement point the leader's cut made."""
    if not continues(stream_leaves, base, base_position, x, parent_position):
        return False
    return x.position == max(stream_leaves, default=base_position) or stream_leaves.get(x.position + 1) == cut_leaf


def s4b_tests():
    count = 0

    def ok(condition, what):
        nonlocal count
        if not condition:
            raise AssertionError(what)
        count += 1

    h = bytes([0x31]) * 32
    base = placement_point_leaf(1, h, 0, 1)
    ok(base == placement_leaf(h, outcome_head(1, PLACEMENT_STATUS, 0, 0, 0, 0, 1)), "placement point leaf form")
    ok(placement_point_leaf(1, bytes([0x32]) * 32, 0, 1) != base, "a placement leaf binds the record hash")
    ok(placement_point_leaf(2, h, 0, 1) != base, "a placement leaf binds its position")
    ok(placement_point_leaf(1, h, 1, 1) != base and placement_point_leaf(1, h, 0, 2) != base,
       "a placement leaf binds the changed count and d")
    # A status change changes the record (tests/slots_model/reference.placement_record_b) and so the leaf.
    from slots_model import reference as ref
    statuses = [ref.EMPTY] * ref.SLOT_BANK
    s1 = ref.placement_hash_b(ref.placement_record_b(1, h, statuses, []))
    statuses[5] = ref.WAITING
    s2 = ref.placement_hash_b(ref.placement_record_b(1, h, statuses, []))
    ok(placement_point_leaf(1, s1, 0, 1) != placement_point_leaf(1, s2, 0, 1), "a placement leaf binds a status")
    q = bytes([0x41]) * 32
    il = import_leaf(q, 4, ACCEPTED, 0, 0, 0)
    ok(il == event_leaf(q, [], outcome_head(4, ACCEPTED, 0, 0, 0, 0, 0)), "import leaf form")
    ok(len({il, import_leaf(q, 5, 0, 0, 0, 0), import_leaf(q, 4, 1, 3, 0, 0), import_leaf(q, 4, 0, 0, 1, 0),
            import_leaf(q, 4, 0, 0, 0, 9)}) == 5, "import leaf fields bound")
    # The carry rule with the cut: positions 1..20 node x, 21 the cut's placement point.
    leaves = {p: sha(struct.pack("<Q", p)) for p in range(1, 31)}
    x = Node(GENESIS, 0, 1, 1, [leaves[p] for p in range(1, 21)], bytes(32), bytes(32))
    ok(continues_with_cut(leaves, bytes(32), 0, x, 0, leaves[21]), "a tail starting with the cut carries")
    ok(not continues_with_cut(leaves, bytes(32), 0, x, 0, bytes([7]) * 32), "a tail without the cut leaf does not")
    short = {p: leaves[p] for p in range(1, 21)}
    ok(continues_with_cut(short, bytes(32), 0, x, 0, bytes([7]) * 32), "no tail past x carries")
    other = dict(leaves); other[21] = bytes(32)
    ok(not continues_with_cut(other, bytes(32), 0, x, 0, leaves[21]), "a differing leaf at x + 1 is refused")
    # Closed and final roots bind the event root.
    m = bytes([0x51]) * 32
    ok(closed_root_b1(m, 3, h) != closed_root_b1(m, 3, q) and closed_root_b1(m, 3, h) != closed_root_b1(m, 4, h),
       "closed root binds events and n")
    f = final_root_b1(0, 9, h, 3, 1, 500, 2, 7, m)
    ok(f != final_root_b1(0, 9, q, 3, 1, 500, 2, 7, m), "final root binds events")
    ok(f != final_root_b1(0, 10, h, 3, 1, 500, 2, 7, m), "final root binds executed")
    ok(state_root_b1s(GENESIS, m, h, q) != state_root_b1s(GENESIS, m, h, bytes(32)) and
       state_root_b1s(GENESIS, m, h, q) != state_root_b(GENESIS, m, h), "b1s binds the bank root")
    return count


def runtime_tests():
    """The S4 additions' own checks (independent of the device)."""
    count = 0

    def ok(condition, what):
        nonlocal count
        if not condition:
            raise AssertionError(what)
        count += 1

    import commitment_v2_model as v2
    # The B market root is format 2's with the digest removed: different domain, so
    # it never equals a format-2 root, and the digest no longer moves it.
    book = csm.Book()
    for k, tx in enumerate(load(7, 20)):
        book.apply(tx, k + 1)
    r = book_market_root_b(book)
    ok(r != v2.market_root(book.market, book.executed, book.digest,
                           {a: tuple(x) for a, x in book.balances.items()},
                           {k: [tuple(o) for o in line] for k, line in book.levels.items() if line}), "b1 differs from v2")
    other = book.clone(); other.digest = bytes(32)
    ok(book_market_root_b(other) == r, "the digest is not in the b1 market root")
    other.executed += 1
    ok(book_market_root_b(other) != r, "executed is in the b1 market root")
    # Control leaves bind position, kind and control.
    q = bytes([9]) * 32
    base = control_leaf(q, 5, 1, 0)
    ok(len({base, control_leaf(q, 6, 1, 0), control_leaf(q, 5, 2, 0), control_leaf(q, 5, 1, 2),
            control_leaf(bytes(32), 5, 1, 0)}) == 5, "control leaf fields bound")
    # A control head is never a trade's: status 2 is neither accepted nor rejected.
    ok(control_head(5, 1, 0)[8] not in (ACCEPTED, REJECTED), "control status")
    # The state root binds the market and the authority, nothing else.
    ok(state_root_b(GENESIS, r, bytes(32)) != state_root_b(GENESIS, bytes(32), bytes(32)), "market bound")
    # Tail carry: a node of the base's child range continues only with the base as
    # its parent and equal leaves; a fork at the same position does not.
    leaves = {p: sha(struct.pack("<Q", p)) for p in range(1, 41)}
    n1 = Node(GENESIS, 0, 1, 1, [leaves[p] for p in range(1, 21)], bytes(32), bytes(32))
    n2 = Node(GENESIS, 0, 2, 21, [leaves[p] for p in range(21, 41)], n1.id, bytes(32))
    fork = Node(GENESIS, 0, 1, 1, [leaves[p] for p in range(1, 21)], bytes([1]) * 32, bytes(32))
    ok(continues(leaves, n1.id, 20, n2, 20), "carry from the parent")
    ok(continues(leaves, n1.id, 20, n1, 0), "carry at the base itself")
    ok(not continues(leaves, fork.id, 20, n2, 20), "a fork at the same position is not carried")
    changed = dict(leaves); changed[30] = bytes(32)
    ok(not continues(changed, n1.id, 20, n2, 20), "a differing leaf in the range is not carried")
    ok(kept_version(n1.id, 1) != kept_version(fork.id, 1) and kept_version(n1.id, 1) != kept_version(n1.id, 2),
       "version tags differ across forks and serials")
    return count


def piece_tests():
    """S5b: the piece rule's own checks (the device's verify_piece is held to them by
    the runtime's runs; these hold the rule itself)."""
    count = 0

    def ok(condition, what):
        nonlocal count
        if not condition:
            raise AssertionError(what)
        count += 1

    v, x = examples()
    leader_key = ed25519_public(LEADER_SECRET)
    # Every range is a node: the tree over the pieces' roots is the step tree, for
    # every count up to 70 and pieces of 1, 2, 4, 8, 16, and a leaf's full path is
    # its path inside its piece followed by its piece's path.
    for n in range(1, 71):
        leaves = [sha(struct.pack("<QQ", n, k)) for k in range(n)]
        for piece in (1, 2, 4, 8, 16):
            ps = make_pieces(leaves, piece)
            ok(tree_hash([tree_hash(pl) for _, pl, _ in ps]) == tree_hash(leaves), f"pieces' roots tree n={n} P={piece}")
            for j, (f, pl, pp) in enumerate(ps):
                ok(inclusion_tree(tree_hash(pl), j, len(ps), pp) == tree_hash(leaves), f"piece path n={n} P={piece} j={j}")
                for i in range(len(pl)):
                    ok(inclusion_path(i, pl) + pp == inclusion_path(f + i, leaves), f"leaf path n={n} P={piece} {f + i}")
    # The signed step in pieces: each verifies alone; each refusal the runtime's
    # broken builds stand for is refused here.
    s = v["piece_step_node_2_of_2"]
    head, sig = bytes.fromhex(s["head"]), bytes.fromhex(s["signature"])
    leaves = [bytes.fromhex(h) for h in s["leaves"]]
    ps = make_pieces(leaves, 2)
    ok(len(ps) == 3 and [len(pl) for _, pl, _ in ps] == [2, 2, 1], "node 2's pieces of 2")
    for f, pl, pp in ps:
        ok(verify_piece(head, sig, f, pl, pp, 2, leader_key, GENESIS), f"piece at {f} verifies alone")
    f, pl, pp = ps[1]
    # (a) the wrong subtree position: piece 1 checked as piece 0 or 2
    ok(not verify_piece(head, sig, 0, pl, pp, 2, leader_key, GENESIS), "piece 1 at place 0 refused")
    ok(not verify_piece(head, sig, 4, pl[:1], pp, 2, leader_key, GENESIS), "piece 1 at place 2 refused")
    ok(inclusion_tree(tree_hash(pl), 2, 3, pp) != tree_hash(leaves), "the root at the next place is not the tree")
    # (b) a sibling hash altered, dropped, or one too many
    for k in range(len(pp)):
        bad = list(pp); bad[k] = bytes([bad[k][0] ^ 1]) + bad[k][1:]
        ok(not verify_piece(head, sig, f, pl, bad, 2, leader_key, GENESIS), f"sibling {k} altered refused")
    ok(not verify_piece(head, sig, f, pl, pp[:-1], 2, leader_key, GENESIS), "a sibling dropped refused")
    ok(not verify_piece(head, sig, f, pl, pp + [bytes(32)], 2, leader_key, GENESIS), "an extra sibling refused")
    # (c) shapes: misaligned, short, long, past the end, another piece size
    ok(not verify_piece(head, sig, 1, leaves[1:3], pp, 2, leader_key, GENESIS), "misaligned refused")
    ok(not verify_piece(head, sig, f, pl[:1], pp, 2, leader_key, GENESIS), "a short piece refused")
    ok(not verify_piece(head, sig, 6, [leaves[4]], [], 2, leader_key, GENESIS), "past the end refused")
    ok(not verify_piece(head, sig, 4, [leaves[4], leaves[4]], ps[2][2], 2, leader_key, GENESIS), "a long last piece refused")
    # (d) the last piece dropped: its leaves are under no other piece's root
    others = {h for _, pl2, _ in ps[:2] for h in pl2}
    ok(leaves[4] not in others, "the last piece's leaf is carried by it alone")
    # a leaf altered inside a piece, and another signer
    ok(not verify_piece(head, sig, f, [pl[0], bytes(32)], pp, 2, leader_key, GENESIS), "a leaf altered refused")
    ok(not verify_piece(head, sig, f, pl, pp, 2, ed25519_public(VALIDATOR_SECRETS[0]), GENESIS), "another key refused")
    # The 11-leaf vector replays from its leaves.
    e = v["piece_11_of_4"]
    l11 = [bytes.fromhex(h) for h in e["leaves"]]
    ok(tree_hash(l11).hex() == e["tree"] and [p["count"] for p in e["pieces"]] == [4, 4, 3], "piece_11_of_4 shape")
    for j, p in enumerate(e["pieces"]):
        ok(inclusion_tree(bytes.fromhex(p["root"]), j, 3, [bytes.fromhex(h) for h in p["path"]]).hex() == e["tree"],
           f"piece_11_of_4 piece {j}")
    return count


def main():
    values, _ = examples()
    text = json.dumps(values, indent=1, sort_keys=True) + "\n"
    if sys.argv[1:] == ["--write"]:
        VECTORS.write_text(text)
    elif sys.argv[1:]:
        raise SystemExit("usage: format_b_model.py [--write]")
    else:
        assert VECTORS.read_text() == text, "format B vectors differ from the independent examples"
    n = tests() + runtime_tests() + piece_tests() + s4b_tests()
    print(f"format B model: vectors match, {n} checks passed")
    print(f"node_2 events {values['node_2']['events']}  id {values['node_2']['id']}")
    print(f"fixture_64 tree {values['fixture_64']['tree']}")


if __name__ == "__main__":
    main()
