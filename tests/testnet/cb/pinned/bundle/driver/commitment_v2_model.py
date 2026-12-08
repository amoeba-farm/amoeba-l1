#!/usr/bin/env python3
"""Independent model of commitment format 2 (docs/state-commitments.md).

Plain hashlib and struct. It is an encoder and a Merkle tree, not a matcher and
not a CPU execution path: it never decides what a market does, only how a given
state and a given list of events are committed. It never consumes a hash the GPU
produced.

Run with no argument to check the device constants in
crates/tensor-gpu/kernels/commitment/vectors.cuh against the hand-specified
examples below; --write rewrites that file from them.
"""
import hashlib
import os
import struct
import sys
from pathlib import Path

GROUP = 16
TICKS, ORDERS, ACCOUNTS = 1024, 4096, 1024


def market_accounts(roots):
    cap = ACCOUNTS
    while cap < roots:
        cap *= 2
    return cap


def market_orders(roots=None):
    """The book's resting-order slots (tc.cuh TC_MARKET_ORDERS): the bundle's TC_MARKET_ORDERS (pinned/build.sh
    records it in the profile's environment; a TC_WIDE_BOOK=1 build has four a market account, 524,288 at
    100,000 roots), else 4,096. `roots` is the image's root count (kept for the callers; the size is the build's)."""
    return int(os.environ.get('TC_MARKET_ORDERS') or ORDERS)


def sha(data):
    return hashlib.sha256(data).digest()


def domain(name):
    encoded = name.encode()
    assert len(encoded) < 32
    return encoded.ljust(32, b"\0")


# ---- Merkle rules shared by every tree ---------------------------------------

def node(left, right):
    return sha(domain("amoeba/tensor/merkle-node/v2") + left + right)


EMPTY = sha(domain("amoeba/tensor/merkle-empty/v2"))


def tree_hash(leaves):
    """RFC 6962 section 2.1 over already-hashed leaves."""
    count = len(leaves)
    if count == 0:
        return EMPTY
    if count == 1:
        return leaves[0]
    split = 1 << ((count - 1).bit_length() - 1)
    return node(tree_hash(leaves[:split]), tree_hash(leaves[split:]))


def inclusion_path(index, leaves):
    """RFC 6962 section 2.1.1: the audit path for leaves[index], leaf to root."""
    count = len(leaves)
    assert 0 <= index < count
    if count == 1:
        return []
    split = 1 << ((count - 1).bit_length() - 1)
    if index < split:
        return inclusion_path(index, leaves[:split]) + [tree_hash(leaves[split:])]
    return inclusion_path(index - split, leaves[split:]) + [tree_hash(leaves[:split])]


def inclusion_tree(leaf, index, count, path):
    """RFC 9162, "Verifying an Inclusion Proof", written from the text, not from the device code.

    Returns the tree hash the path implies, or None when its length does not fit."""
    if index >= count:
        return None
    position, last, value = index, count - 1, leaf
    for sibling in path:
        if last == 0:
            return None
        if position & 1 or position == last:
            value = node(sibling, value)
            if not position & 1:
                while position and not position & 1:
                    position >>= 1
                    last >>= 1
        else:
            value = node(value, sibling)
        position >>= 1
        last >>= 1
    return value if last == 0 else None


def verify_inclusion(leaf, index, count, path, root):
    """Only for a tree whose leaf count is fixed and bound elsewhere."""
    return inclusion_tree(leaf, index, count, path) == root


# ---- The transcript: one leaf per stream position -----------------------------

def outcome(position, status, reason, fills, filled, rested, notional, digest):
    return struct.pack("<QIIIIIQ", position, status, reason, fills, filled, rested, notional) + digest


def event_leaf(request, position, kind, control, trade):
    """request: 32-byte request identity. trade: outcome(...) bytes, 68 of them."""
    assert len(request) == 32 and len(trade) == 68
    return sha(domain("amoeba/tensor/event-leaf/v2") + request +
               struct.pack("<QII", position, kind, control) + trade)


def bound_root(genesis, market, count, tree):
    return sha(domain("amoeba/tensor/transcript/v2") + genesis + struct.pack("<IQ", market, count) + tree)


def transcript_root(genesis, market, leaves):
    return bound_root(genesis, market, len(leaves), tree_hash(leaves))


def verify_event(leaf, position, count, path, genesis, market, root):
    """position is one-based. The size is checked because the root binds it."""
    tree = inclusion_tree(leaf, position - 1, count, path) if position else None
    return tree is not None and bound_root(genesis, market, count, tree) == root


# ---- Market state --------------------------------------------------------------

def accounts_leaf(group, balances):
    data = domain("amoeba/tensor/accounts-leaf/v2") + struct.pack("<I", group)
    for account in range(group * GROUP, (group + 1) * GROUP):
        data += struct.pack("<qq", *balances.get(account, (0, 0)))
    return sha(data)


def levels_leaf(side, group, book):
    data = domain("amoeba/tensor/levels-leaf/v2") + struct.pack("<II", side, group)
    for price in range(group * GROUP, (group + 1) * GROUP):
        orders = book.get((side, price), [])
        data += struct.pack("<I", len(orders))
        for position, account, remaining in orders:
            data += struct.pack("<QII", position, account, remaining)
    return sha(data)


def market_trees(balances, book):
    accounts = [accounts_leaf(g, balances) for g in range(ACCOUNTS // GROUP)]
    sides = [[levels_leaf(side, g, book) for g in range(TICKS // GROUP)] for side in range(2)]
    return accounts, sides


def market_root(market, executed, digest, balances, book):
    """balances: {account: (net_lots, cash_ticks)}; book: {(side, price): [(position, account, remaining)]}."""
    accounts, sides = market_trees(balances, book)
    live = sum(len(orders) for orders in book.values())
    return sha(domain("amoeba/tensor/market-state/v2") + struct.pack("<IQ", market, executed) + digest +
               struct.pack("<IIIII", TICKS, ORDERS, ACCOUNTS, GROUP, live) +
               tree_hash(accounts) + tree_hash(sides[0]) + tree_hash(sides[1]))


# ---- The signed state: market, authority and transcript under one root -----------

def authority(roots, sessions):
    """roots: [(next_nonce, exhausted, revoked)] by account. sessions: any order,
    (account, active, id, granted_at, key, top, used); hashed in grant order.
    v3 (12 November): a session's replay state is its nonce window, top (highest
    nonce used + 1, 0 for none) and the 64-bit map of the nonces below it."""
    data = domain("amoeba/tensor/authority/v3") + struct.pack("<I", len(roots))
    for next_nonce, exhausted, revoked in roots:  # revoked: the revocation watermark (v3)
        data += struct.pack("<QIQ", next_nonce, exhausted, revoked)
    data += struct.pack("<I", len(sessions))
    for account, active, session, granted_at, key, top, used in sorted(sessions, key=lambda v: v[3]):
        assert len(key) == 32
        data += struct.pack("<IIQQ", account, active, session, granted_at) + key + struct.pack("<QQ", top, used)
    return sha(data)


def authority_m1(roots, sessions, root_leaves=None, session_leaves=None):
    """Incremental Merkle authority commitment (TC_AUTH_MERKLE_AUTHORITY).
    roots: [(next_nonce, exhausted, revoked)] for 0..R-1.
    sessions: [(account, active, id, granted_at, key, top, used)] in slot order 0..session_count-1."""
    def pow2_ceil(n):
        v = 1
        while v < n:
            v <<= 1
        return v
    n_roots = len(roots)
    n_sessions = len(sessions)
    if root_leaves is None:
        root_leaves = pow2_ceil((n_roots + GROUP - 1) // GROUP)
    if session_leaves is None:
        session_leaves = pow2_ceil((max(1, n_sessions) + GROUP - 1) // GROUP)
    r_dom = domain("amoeba/tensor/auth-roots/m1")
    r_leaves = []
    for g in range(root_leaves):
        data = bytearray(r_dom)
        data += struct.pack("<I", g)
        base = g * GROUP
        for k in range(GROUP):
            idx = base + k
            if idx < n_roots:
                next_nonce, exhausted, revoked = roots[idx]
                data += struct.pack("<QIQ", next_nonce, exhausted, revoked)
            else:
                data += bytes(20)
        r_leaves.append(sha(bytes(data)))
    s_dom = domain("amoeba/tensor/auth-sess/m1")
    s_leaves = []
    for g in range(session_leaves):
        data = bytearray(s_dom)
        data += struct.pack("<I", g)
        base = g * GROUP
        for k in range(GROUP):
            idx = base + k
            if idx < n_sessions:
                account, active, sid, granted_at, key, top, used = sessions[idx]
                assert len(key) == 32
                data += struct.pack("<IIQQ", account, active, sid, granted_at) + key + struct.pack("<QQ", top, used)
            else:
                data += bytes(72)
        s_leaves.append(sha(bytes(data)))
    return sha(domain("amoeba/tensor/authority/m1") + struct.pack("<II", n_roots, n_sessions) +
               tree_hash(r_leaves) + tree_hash(s_leaves))


def state_root(genesis, market, authority_hash, history):
    """market: market_root(...). history: transcript_root(...) at the same position."""
    return sha(domain("amoeba/tensor/auth-state/v2") + genesis + market + authority_hash + history)


def opened_step(root, account, key_hash):
    """One applied OPEN (docs/transactions.md) into a state's opened root (auth.cuh
    opened_step): root is 32 zero bytes before a term's first OPEN; key_hash = sha256(the 897-byte Falcon key)."""
    return sha(domain("amoeba/tensor/opened/v1") + root + struct.pack("<I", account) + key_hash)


def opened_root(opens):
    """The opened root after `opens`, [(account, key bytes)] in the order they applied."""
    root = bytes(32)
    for account, key in opens:
        root = opened_step(root, account, sha(key))
    return root


def authority_opened(authority_hash, root):
    """The authority a state root binds (auth.cuh seal): with an OPEN applied this term (a non-zero opened root)
    sha256("amoeba/tensor/auth-opened/v1" || authority || opened root); without one the authority as it is."""
    return authority_hash if not any(root) else sha(domain("amoeba/tensor/auth-opened/v1") + authority_hash + root)


# ---- Reading a raw MarketState (diagnostic readback, no hashes) -------------------

def parse_market(raw, at_digest, at_executed, at_market, at_live, at_levels, at_orders, at_accounts, order_size):
    """Returns (market, executed, digest, live, balances, book) from device bytes.

    Order is {position u64, account u32, remaining u32, next u32, prev u32}; Level
    is {head u32, tail u32}; Balance is {net_lots i64, cash_ticks i64}."""
    digest = raw[at_digest:at_digest + 32]
    executed, = struct.unpack_from("<Q", raw, at_executed)
    market, = struct.unpack_from("<I", raw, at_market)
    live, = struct.unpack_from("<I", raw, at_live)
    balances = {}
    for account in range(ACCOUNTS):
        lots, cash = struct.unpack_from("<qq", raw, at_accounts + account * 16)
        if lots or cash:
            balances[account] = (lots, cash)
    book = {}
    for side in range(2):
        for price in range(TICKS):
            slot, = struct.unpack_from("<I", raw, at_levels + (side * TICKS + price) * 8)
            resting = []
            while slot != 0xFFFFFFFF:
                if slot >= ORDERS or len(resting) > ORDERS:
                    raise SystemExit("FAIL: raw book is not a list; the device should have refused it")
                position, account, remaining, slot = struct.unpack_from("<QIII", raw, at_orders + slot * order_size)
                resting.append((position, account, remaining))
            if resting:
                book[(side, price)] = resting
    return market, executed, digest, live, balances, book


# ---- Hand-specified examples ----------------------------------------------------

def tx(account, side, price, qty):
    return struct.pack("<BBBBIIIIIQQQQQ", 0, 1, side, 0, 0, account, price, qty, 0, 0, 0, 0, 0, 0)


def legacy_outcome(position, fills, filled, rested, notional):
    return struct.pack("<QBBBBIIIQ", position, 0, 0, 0, 0, fills, filled, rested, notional)


def examples():
    # The same three market states as tests/state_vectors.py: nothing, two asks
    # at 100 (3 lots from account 1, 4 from account 2), then account 3 buying 5.
    stream = sha(domain("amoeba/tensor/v0/market-stream") + bytes(4))
    first = sha(stream + tx(1, 1, 100, 3) + legacy_outcome(1, 0, 0, 3, 0))
    second = sha(first + tx(2, 1, 100, 4) + legacy_outcome(2, 0, 0, 4, 0))
    fills = struct.pack("<QIIII", 1, 1, 100, 3, 0) + struct.pack("<QIIII", 2, 2, 100, 2, 0)
    third = sha(second + tx(3, 0, 101, 5) + fills + legacy_outcome(3, 2, 5, 0, 500))
    states = {
        "MARKET_GENESIS": market_root(0, 0, stream, {}, {}),
        "MARKET_TWO_ASKS": market_root(0, 2, second, {}, {(1, 100): [(1, 1, 3), (2, 2, 4)]}),
        "MARKET_PARTIAL_FILL": market_root(0, 3, third, {1: (-3, 300), 2: (-2, 200), 3: (5, -500)},
                                           {(1, 100): [(2, 2, 2)]}),
    }
    # Eight events. Request identity k is 32 bytes of value k. The first three are
    # the trades above; then a grant, a revoke that found no session, and three
    # rejected trades (reason 9, not found) with made-up stream digests.
    leaves = [
        event_leaf(bytes([1]) * 32, 1, 3, 0, outcome(1, 0, 0, 0, 0, 3, 0, first)),
        event_leaf(bytes([2]) * 32, 2, 3, 0, outcome(2, 0, 0, 0, 0, 4, 0, second)),
        event_leaf(bytes([3]) * 32, 3, 3, 0, outcome(3, 0, 0, 2, 5, 0, 500, third)),
        event_leaf(bytes([4]) * 32, 4, 1, 0, bytes(68)),
        event_leaf(bytes([5]) * 32, 5, 2, 1, bytes(68)),
    ]
    for position in (6, 7, 8):
        leaves.append(event_leaf(bytes([position]) * 32, position, 3, 0,
                                 outcome(position, 1, 9, 0, 0, 0, 0, bytes([0x40 + position]) * 32)))
    genesis = bytes([0xA5]) * 32
    transcript = {f"TRANSCRIPT_TREE_{n}": tree_hash(leaves[:n]) for n in (0, 1, 2, 3, 5, 8)}
    for n in (3, 5, 8):
        transcript[f"TRANSCRIPT_ROOT_{n}"] = transcript_root(genesis, 0, leaves[:n])
    # Audit paths in a five-leaf tree: an interior leaf, and the lone right leaf.
    proofs = {
        "PROOF_2_OF_5": inclusion_path(2, leaves[:5]),
        "PROOF_4_OF_5": inclusion_path(4, leaves[:5]),
    }
    for name, path in proofs.items():
        index = int(name.split("_")[1])
        assert verify_inclusion(leaves[index], index, 5, path, transcript["TRANSCRIPT_TREE_5"])
        assert verify_event(leaves[index], index + 1, 5, path, genesis, 0, transcript["TRANSCRIPT_ROOT_5"])
    # A tree hash alone does not bind its size: the same path for leaf 2 also
    # walks to this hash when 6, 7 or 8 leaves are claimed. The root does bind it.
    two = proofs["PROOF_2_OF_5"]
    for claimed in (6, 7, 8):
        assert verify_inclusion(leaves[2], 2, claimed, two, transcript["TRANSCRIPT_TREE_5"])
        assert not verify_event(leaves[2], 3, claimed, two, genesis, 0, transcript["TRANSCRIPT_ROOT_5"])
    single = {"LEAF_3": leaves[2], "LEAF_5": leaves[4]}
    return states, transcript, proofs, single


def rendered():
    states, transcript, proofs, single = examples()

    def array(value):
        return ("{\n  " + ", ".join(f"0x{b:02x}" for b in value[:16]) + ",\n  " +
                ", ".join(f"0x{b:02x}" for b in value[16:]) + "\n}")

    text = ("#pragma once\n// Fixed examples independently encoded by tests/commitment_v2_model.py.\n"
            "namespace tc::merkle::vectors {\n")
    for group in (states, transcript, single):
        for name, value in group.items():
            text += f"TC_CONST uint8_t {name}[32] = {array(value)};\n"
    for name, path in proofs.items():
        text += f"constexpr uint32_t {name}_COUNT = {len(path)};\n"
        text += f"TC_CONST uint8_t {name}[{len(path)}][32] = {{\n" + ",\n".join(array(p) for p in path) + "\n};\n"
    text += "} // namespace tc::merkle::vectors\n"
    return text, {**states, **transcript, **single}


def main():
    destination = Path(__file__).resolve().parents[1] / "crates/tensor-gpu/kernels/commitment/vectors.cuh"
    text, values = rendered()
    if sys.argv[1:] == ["--write"]:
        destination.write_text(text)
    elif sys.argv[1:]:
        raise SystemExit("usage: commitment_v2_model.py [--write]")
    else:
        assert destination.read_text() == text, "format 2 vectors differ from the independent examples"
    for name, value in values.items():
        print(f"{name}: {value.hex()}")


if __name__ == "__main__":
    main()
