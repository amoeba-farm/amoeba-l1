#!/usr/bin/env python3
"""Independent check of the settlement vectors (tensor/release/docs/markets.md, "Settlement").

Reads model/vectors/settlement-v1.txt, which the Rust model writes, and
recomputes every number in it from the inputs alone: s from the terms and the
value, each settled amount, its 16 bytes, every settled leaf, the accounts
tree and the final root. The Merkle rules and the domain padding come from
the format-2 model (commitment_v2_model.py); nothing here reads a hash the
Rust model produced except to compare it. Exit status 0 when every case
agrees.
"""
import hashlib
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from commitment_v2_model import ACCOUNTS, GROUP, ORDERS, TICKS, domain, tree_hash  # noqa: E402


def sha(data):
    return hashlib.sha256(data).digest()


def per_lot(value, lo, vpt, k):
    if value <= lo:
        return 0
    return min((value - lo) * k // vpt, (TICKS - 1) * k)


def i128(v):
    return (v & ((1 << 128) - 1)).to_bytes(16, "little")


def settled_leaf(g, settled):
    data = domain("amoeba/tensor/settled-leaf/v1") + struct.pack("<I", g)
    for a in range(g * GROUP, (g + 1) * GROUP):
        data += i128(settled.get(a, 0))
    return sha(data)


def check(case):
    t = case["terms"]
    imp = case["import"]
    s = per_lot(int(imp["value"]), int(t["lo_value"]), int(t["value_per_tick"]), int(t["k"]))
    assert s == case["s"], (case["name"], "s", s, case["s"])
    k = int(t["k"])
    settled = {a: cash * k + lots * s for a, (lots, cash) in case["rows"].items()}
    settled = {a: v for a, v in settled.items() if v != 0}
    assert settled.keys() == case["settled"].keys(), (case["name"], "which rows")
    for a, v in settled.items():
        got_v, got_hex = case["settled"][a]
        assert v == got_v and i128(v).hex() == got_hex, (case["name"], "row", a)
    assert sum(settled.values()) == case["sum"], (case["name"], "sum")
    leaves = [settled_leaf(g, settled) for g in range(ACCOUNTS // GROUP)]
    assert [l.hex() for l in leaves] == case["leaves"], (case["name"], "leaves")
    root = tree_hash(leaves)
    assert root.hex() == case["accounts_root"], (case["name"], "accounts root")
    f = case["final"]
    data = domain("amoeba/tensor/market-settled/v1")
    data += struct.pack("<IQ", int(f["market"]), int(f["executed"])) + bytes.fromhex(f["digest"])
    data += struct.pack("<IIII", TICKS, ORDERS, ACCOUNTS, GROUP)
    data += struct.pack("<QBQQQ", int(imp["position"]), int(imp["source"]), int(imp["value"]), k, s)
    data += root
    assert sha(data).hex() == f["root"], (case["name"], "final root")


def fields(words):
    return dict(w.split("=", 1) for w in words)


def parse(text):
    cases, c = [], None
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        word, *rest = line.split()
        if word == "case":
            c = {"name": rest[0], "rows": {}, "settled": {}, "leaves": []}
            cases.append(c)
        elif word in ("terms", "import", "final"):
            c[word] = fields(rest)
        elif word == "s":
            c["s"] = int(rest[0])
        elif word == "row":
            c["rows"][int(rest[0])] = (int(rest[1]), int(rest[2]))
        elif word == "settled":
            c["settled"][int(rest[0])] = (int(rest[1]), rest[2])
        elif word == "sum":
            c["sum"] = int(rest[0])
        elif word == "leaf":
            assert int(rest[0]) == len(c["leaves"])
            c["leaves"].append(rest[1])
        elif word == "accounts_root":
            c["accounts_root"] = rest[0]
        else:
            raise ValueError(line)
    return cases


def main():
    path = Path(__file__).resolve().parent.parent / "model/vectors/settlement-v1.txt"
    cases = parse(path.read_text())
    assert cases, "no cases"
    for c in cases:
        assert int(c["terms"]["ticks"]) == TICKS
        check(c)
    print(f"settlement vectors: {len(cases)} cases agree")


if __name__ == "__main__":
    main()
