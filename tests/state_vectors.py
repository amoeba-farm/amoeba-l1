#!/usr/bin/env python3
"""Independent, hand-specified vectors for prototype state format v1.

This is a fixture encoder using hashlib, not a matcher or CPU execution path.
It never consumes GPU output. Default: check the checked-in device constants.
--write explicitly writes constants derived from these three fixed examples.
"""
import hashlib
from pathlib import Path
import struct
import sys


def sha(data):
    return hashlib.sha256(data).digest()


def tx(account, side, price, qty):
    return struct.pack("<BBBBIIIIIQQQQQ", 0, 1, side, 0, 0, account,
                       price, qty, 0, 0, 0, 0, 0, 0)


def outcome(position, fills, filled, rested, notional):
    return struct.pack("<QBBBBIIIQ", position, 0, 0, 0, 0,
                       fills, filled, rested, notional)


def root(position, history, balances, book):
    data = bytearray(b"amoeba/tensor/v1/market-state".ljust(32, b"\0"))
    data += struct.pack("<IQ", 0, position) + history
    live = sum(len(orders) for orders in book.values())
    data += struct.pack("<IIII", 1024, 4096, 1024, live)
    for account in range(1024):
        data += struct.pack("<qq", *balances.get(account, (0, 0)))
    for side in range(2):
        for price in range(1024):
            orders = book.get((side, price), [])
            data += struct.pack("<I", len(orders))
            for order in orders:
                data += struct.pack("<QII", *order)
    assert len(data) == 24668 + 16 * live
    return sha(data)


genesis = sha(b"amoeba/tensor/v0/market-stream".ljust(32, b"\0") + bytes(4))
assert genesis.hex() == "93e9494f4525eb277e04fa5a4ee0a8d22008ae2eb0ac5e539500f05cbd233cbe"
first = sha(genesis + tx(1, 1, 100, 3) + outcome(1, 0, 0, 3, 0))
second = sha(first + tx(2, 1, 100, 4) + outcome(2, 0, 0, 4, 0))
fills = struct.pack("<QIIII", 1, 1, 100, 3, 0) + struct.pack("<QIIII", 2, 2, 100, 2, 0)
third = sha(second + tx(3, 0, 101, 5) + fills + outcome(3, 2, 5, 0, 500))
vectors = {
    "STATE_GENESIS": root(0, genesis, {}, {}),
    "STATE_TWO_ASKS": root(2, second, {}, {(1, 100): [(1, 1, 3), (2, 2, 4)]}),
    "STATE_PARTIAL_FILL": root(3, third, {1: (-3, 300), 2: (-2, 200), 3: (5, -500)},
                               {(1, 100): [(2, 2, 2)]}),
}
expected = "#pragma once\n// Fixed examples independently encoded by tests/state_vectors.py.\nnamespace tc {\n"
for name, value in vectors.items():
    expected += f"TC_CONST uint8_t {name}[32] = {{\n  "
    expected += ", ".join(f"0x{b:02x}" for b in value[:16]) + ",\n  "
    expected += ", ".join(f"0x{b:02x}" for b in value[16:]) + "\n};\n"
expected += "} // namespace tc\n"
destination = Path(__file__).resolve().parents[1] / "crates/tensor-gpu/kernels/state_vectors.cuh"
if sys.argv[1:] == ["--write"]:
    destination.write_text(expected)
elif sys.argv[1:]:
    raise SystemExit("usage: state_vectors.py [--write]")
else:
    assert destination.read_text() == expected, "state vectors differ from the independent fixtures"
for name, value in vectors.items():
    print(f"{name}: {value.hex()}")
