#!/usr/bin/env python3
"""Exercise GPU authentication/market execution; no CPU event or auth path.

Usage: auth_gpu.py auth.fatbin falcon-reference.so rfc8032.txt [EXPECTED_MASK]
Setup provisions only disposable test keys, never messages or signatures.
All requests, signing, verification, replay decisions and market changes run on
the GPU. This fixture does not provide network consensus or durable recovery.
"""
import argparse
import ctypes as c
import struct
from pathlib import Path
import commitment_v2_model as model
from ed25519_vectors import rfc_vectors
from gpu_fixture_driver import Gpu, U32, U64


class Setup(c.Structure):
    _fields_ = [("root_private", (c.c_uint8 * 1281) * 2),
                ("root_public", (c.c_uint8 * 897) * 2),
                ("session_seed", (c.c_uint8 * 32) * 2)]


def provision(library, rfc, setup):
    reference = c.CDLL(str(Path(library).resolve()))
    rng_init = reference.shake256_init_prng_from_seed
    rng_init.argtypes, rng_init.restype = [c.c_void_p, c.c_void_p, c.c_size_t], None
    keygen = reference.falcon_det512_keygen
    keygen.argtypes, keygen.restype = [c.c_void_p] * 3, c.c_int
    rng = (U64 * 26)()
    vectors = rfc_vectors(rfc)
    try:
        for i in range(2):
            seed = f"key-{i:04}".encode()
            rng_init(rng, seed, len(seed))
            if keygen(rng, setup.root_private[i], setup.root_public[i]):
                raise ValueError("test key provisioning failed")
            for j in range(32):
                setup.session_seed[i][j] = vectors[i][0][j]
    finally:
        c.memset(rng, 0, c.sizeof(rng))
        for seed, *_ in vectors:
            seed[:] = bytes(len(seed))


COMMITMENT_DIFFERS = 0x10000


def independent_commitment(gpu, fixture, layout, format_b=False):
    """Commit the fixture's final state again from raw bytes with hashlib.

    Returns a list of differences from what the device committed. Nothing here
    reads a hash as an input except to compare it at the end."""
    (_, _, _, at_state, state_size, at_genesis, at_market, at_roots, at_sessions, at_receipts,
     at_session_count, at_receipt_count, at_history, session_size, receipt_size, cursor_size,
     at_request, at_result, at_trade, at_result_history, at_key, at_nonce,
     m_digest, m_executed, m_market, m_live, m_levels, m_orders, m_accounts, order_size, market_size,
     at_transcript) = (int(v) for v in layout)
    raw_state = (c.c_uint8 * state_size)()
    gpu.read(raw_state, U64(fixture.value + at_state), state_size)
    raw = bytes(raw_state)
    raw_genesis = (c.c_uint8 * 32)()
    gpu.read(raw_genesis, U64(fixture.value + at_genesis), 32)
    genesis = bytes(raw_genesis)
    device = gpu.alloc(40)
    gpu.run("tc_auth_commitment", fixture, device)
    device_raw = (c.c_uint8 * 33)()
    gpu.read(device_raw, device, 33)
    device_root, device_ok = bytes(device_raw[:32]), device_raw[32]
    # The same state's root from its kept trees (rehashing only what the last
    # step changed), judged against the same independent commitment below. The
    # full root above was read first, so this cannot have influenced it.
    gpu.run("tc_auth_commitment_kept", fixture, device)
    kept_raw = (c.c_uint8 * 34)()
    gpu.read(kept_raw, device, 34)
    kept_root, kept_ok, kept_rebuilt = bytes(kept_raw[:32]), kept_raw[32], kept_raw[33]

    market, executed, digest, live, balances, book = model.parse_market(
        raw[at_market:at_market + market_size], m_digest, m_executed, m_market, m_live,
        m_levels, m_orders, m_accounts, order_size)
    session_count, = struct.unpack_from("<I", raw, at_session_count)
    receipt_count, = struct.unpack_from("<I", raw, at_receipt_count)
    history = raw[at_history:at_history + 32]
    roots = [(lambda c: (c[0], c[1], c[3]))(struct.unpack_from("<QIIQ", raw, at_roots + i * cursor_size)) for i in range(2)]
    sessions = []
    for i in range(session_count):
        base = at_sessions + i * session_size
        account, active, session, granted_at = struct.unpack_from("<IIQQ", raw, base)
        key = raw[base + at_key:base + at_key + 32]
        top, used = struct.unpack_from("<QQ", raw, base + at_nonce)  # the nonce window
        sessions.append((account, active, session, granted_at, key, top, used))
    slots = (at_session_count - at_receipts) // receipt_size  # the ring's size, from the layout
    assert slots * receipt_size == at_session_count - at_receipts and slots
    leaves, differences = [], []
    if receipt_count != executed or executed > slots:
        differences.append(f"expected every result still kept: {receipt_count} kept of {executed}")
    for position in range(1, executed + 1):
        base = at_receipts + ((position - 1) % slots) * receipt_size
        request = raw[base + at_request:base + at_request + 32]
        result = base + at_result
        kept_position, kind, control = struct.unpack_from("<QII", raw, result)
        o_position, status, reason, _, _, fills, filled, rested, notional, o_digest = struct.unpack_from(
            "<QBBBBIIIQ32s", raw, result + at_trade)
        if kept_position != position:
            differences.append(f"slot for position {position} holds {kept_position}")
        leaves.append(model.event_leaf(request, kept_position, kind, control,
                                       model.outcome(o_position, status, reason, fills, filled, rested, notional, o_digest)))
        claimed = raw[result + at_result_history:result + at_result_history + 32]
        if format_b:
            # Format B: the result's history
            # is its event leaf, the outcome's hash; a control event's head and leaf
            # are recomputed here (a trade's needs its fills, which the fixture
            # does not keep: tests/format_b_runtime_gpu.py checks those).
            import format_b_model as fb
            if claimed != o_digest:
                differences.append(f"result {position}: its history is not its event leaf")
            if kind != 3 and (raw[result + at_trade:result + at_trade + 32] != fb.control_head(position, kind, control)
                              or o_digest != fb.control_leaf(request, position, kind, control)):
                differences.append(f"result {position}: the control head or leaf differs from the model's")
            continue
        if claimed != model.transcript_root(genesis, market, leaves):
            differences.append(f"result {position}: its history is not the transcript root over events 1..{position}")
    if format_b:
        import format_b_model as fb
        if executed and history != o_digest:
            differences.append("state history is not the last event's leaf")
        want = fb.state_root_b(genesis, fb.market_root_b(market, executed, balances, book), model.authority(roots, sessions))
        if not device_ok or device_root != want:
            differences.append("device state root differs from the independent one (format B)")
        if not kept_ok or kept_root != want:
            differences.append("device state root from kept trees differs from the independent one (format B)")
        if kept_rebuilt:
            differences.append("the kept trees did not describe the final state: its market was hashed whole")
        return differences, executed, session_count
    want_history = model.transcript_root(genesis, market, leaves)
    if history != want_history:
        differences.append("state history differs from the independent transcript root")
    want = model.state_root(genesis, model.market_root(market, executed, digest, balances, book),
                            model.authority(roots, sessions), want_history)
    if not device_ok or device_root != want:
        differences.append("device state root differs from the independent one")
    if not kept_ok or kept_root != want:
        differences.append("device state root from kept trees differs from the independent one")
    if kept_rebuilt:
        differences.append("the kept trees did not describe the final state: its market was hashed whole")
    return differences, executed, session_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fatbin", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("rfc", type=Path)
    parser.add_argument("expected", nargs="?", type=lambda s: int(s, 0), default=0)
    parser.add_argument("--require-failure-mask", type=lambda s: int(s, 0), default=0,
                        help="mutation run: require these specific checks to fail; later checks may fail too")
    parser.add_argument("--format-b", action="store_true",
                        help="a build with -DTC_FORMAT_B=1: the independent commitment by format B's rules")
    parser.add_argument("--exact", action="store_true",
                        help="with --require-failure-mask: no other bit may fail (a later step on a broken chain reports CHAIN_BROKEN, 1<<62)")
    parser.add_argument("--chunked", action="store_true",
                    help="a build with -DTC_CHUNKED_LEVELS=1 as well: B's roots under label b2 "
                         "(format_b_model.use_chunked_levels)")
    args = parser.parse_args()
    if args.chunked:
        import format_b_model
        format_b_model.use_chunked_levels()
    setup = Setup()
    with Gpu(args.fatbin) as gpu:
        setup_device = U64()
        try:
            out = gpu.alloc(256)
            gpu.run("tc_auth_layout", out)
            layout = (U64 * 32)()
            gpu.read(layout, out, c.sizeof(layout))
            if layout[1] != c.sizeof(setup) or layout[2] != 24 or not layout[0]:
                raise ValueError("authentication fixture layout mismatch")
            fixture = gpu.alloc(layout[0])
            setup_device = gpu.alloc(c.sizeof(setup))
            provision(args.reference, args.rfc, setup)
            gpu.write(setup_device, c.byref(setup), c.sizeof(setup))
            c.memset(c.byref(setup), 0, c.sizeof(setup))
            combined = 0
            for index in range(layout[2]):
                gpu.run("tc_auth_fixtures", fixture, setup_device, out, U32(index))
                result = U64()
                gpu.read(c.byref(result), out, 8)
                combined |= result.value
                print(f"authentication step {index}: mask {result.value:#x}", flush=True)
            differences, executed, sessions = independent_commitment(gpu, fixture, layout, args.format_b)
            for line in differences[:8]:
                print("commitment:", line, flush=True)
            if differences:
                combined |= COMMITMENT_DIFFERS
            else:
                print(f"final state ({executed} events, {sessions} sessions): state root (from the whole state, and "
                      f"from its kept trees), history and every result's history equal the independent hashlib "
                      f"commitment", flush=True)
            print(f"GPU ordered authentication: mask {combined:#x}; expected {args.expected:#x}", flush=True)
            if args.require_failure_mask:
                if combined & args.require_failure_mask != args.require_failure_mask:
                    raise SystemExit("FAIL: the deliberate defect escaped its required checks")
                if args.exact and combined != args.require_failure_mask:
                    raise SystemExit(f"FAIL: mask {combined:#x} is wider than the exact prediction {args.require_failure_mask:#x}")
            elif combined != args.expected:
                raise SystemExit("FAIL: authentication fixture mismatch")
        finally:
            c.memset(c.byref(setup), 0, c.sizeof(setup))
            if setup_device.value:
                gpu.clear(setup_device, 0, c.sizeof(setup))


if __name__ == "__main__":
    main()
