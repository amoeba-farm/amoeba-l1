#!/usr/bin/env python3
"""GPU Basic HotStuff transition tests, not network/durability evidence.

The host supplies only disposable genesis keys and kernel step numbers. GPU
code creates/signs every request, proposal, vote and certificate and executes
the histories independently. Private setup data is cleared, never output.
"""
import argparse
import ctypes as c
from pathlib import Path
from auth_gpu import Setup as AccountSetup, provision
from gpu_fixture_driver import Gpu, U32, U64


class Setup(c.Structure):
    _fields_ = [("accounts", AccountSetup), ("validator_private", (c.c_uint8 * 1281) * 4),
                ("validator_public", (c.c_uint8 * 897) * 4)]


def setup_keys(library, rfc, setup):
    provision(library, rfc, setup.accounts)
    reference = c.CDLL(str(Path(library).resolve()))
    rng_init = reference.shake256_init_prng_from_seed
    rng_init.argtypes, rng_init.restype = [c.c_void_p, c.c_void_p, c.c_size_t], None
    keygen = reference.falcon_det512_keygen
    keygen.argtypes, keygen.restype = [c.c_void_p] * 3, c.c_int
    rng = (U64 * 26)()
    try:
        for i in range(4):
            seed = f"consensus-validator-{i}".encode()
            rng_init(rng, seed, len(seed))
            if keygen(rng, setup.validator_private[i], setup.validator_public[i]):
                raise ValueError("test validator key provisioning failed")
    finally:
        c.memset(rng, 0, c.sizeof(rng))


def decision_timing(gpu, fixture, setup_device, out):
    """The signature work of one decision (tc_consensus_decision_timing), on one
    thread, hot keys and then Falcon roots: nine launches each, timed here."""
    import json, statistics, time
    rows = {}
    def launch(scheme, part):
        started = time.perf_counter()
        gpu.run("tc_consensus_decision_timing", fixture, setup_device, out, U32(scheme), U32(part))
        seconds = time.perf_counter() - started
        done = U64(); gpu.read(c.byref(done), out, 8)
        return seconds, done.value
    for name, scheme in (("hot keys", 0), ("Falcon roots", 1)):
        totals, longest = [], 0.0
        for _ in range(3):
            empty = min(launch(scheme, 9)[0] for _ in range(3))
            total, work = 0.0, 0
            for part in range(9):
                seconds, done = launch(scheme, part)
                longest = max(longest, seconds); total += seconds - empty; work += done
            if work != 17 + 12 + 3:
                raise SystemExit(f"FAIL: decision timing {name} did {work} of 32 operations")
            totals.append(total)
        rows[name] = {"decision_ms_best": round(min(totals) * 1e3, 2), "decision_ms_median": round(statistics.median(totals) * 1e3, 2),
                      "longest_launch_s": round(longest, 4)}
        if longest > 0.45:
            raise SystemExit(f"FAIL: a decision timing launch took {longest:.3f} s")
        print(f"decision signature work, {name}: {min(totals)*1e3:.1f} ms (best of 3; 17 signed and checked, "
              f"12 collected, 3 certificates checked; one thread)", flush=True)
    print(json.dumps({"decision_signature_work": rows}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fatbin", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("rfc", type=Path)
    parser.add_argument("--require-failure-mask", type=lambda s: int(s, 0), default=0)
    parser.add_argument("--require-chain-failure-mask", type=lambda s: int(s, 0), default=0,
                        help="a build with a deliberate defect in chain_headers_decide: these bits of its check must fire")
    parser.add_argument("--decision-timing", action="store_true",
                        help="after a pass, time the signature work of one decision under each scheme")
    args = parser.parse_args()
    setup = Setup()
    # Nested history/certificate checks exceed the primitive harness's 8 KiB
    # thread stack. This is explicit GPU stack storage, not a host fallback.
    with Gpu(args.fatbin) as gpu:
        setup_device = U64()
        fixture, extra = U64(), U64()
        fixture_bytes = extra_bytes = 0
        try:
            out = gpu.alloc(24)
            gpu.run("tc_consensus_layout", out)
            layout = (U64 * 3)()
            gpu.read(layout, out, c.sizeof(layout))
            if layout[1] != c.sizeof(setup) or layout[2] != 39 or not layout[0]:
                raise ValueError("consensus fixture layout mismatch")
            fixture_bytes = int(layout[0])
            fixture = gpu.alloc(fixture_bytes)
            setup_device = gpu.alloc(c.sizeof(setup))
            setup_keys(args.reference, args.rfc, setup)
            gpu.write(setup_device, c.byref(setup), c.sizeof(setup))
            c.memset(c.byref(setup), 0, c.sizeof(setup))
            combined = 0
            for index in range(layout[2]):
                gpu.run("tc_consensus_fixtures", fixture, setup_device, out, U32(index))
                result = U64()
                gpu.read(c.byref(result), out, 8)
                combined |= result.value
                print(f"consensus transition step {index}: mask {result.value:#x}", flush=True)
                if index == 0:
                    # Storage of the later steps, attached once step 0 has reset the fixture.
                    gpu.run("tc_consensus_extra_layout", out); extra_size = U64(); gpu.read(c.byref(extra_size), out, 8)
                    extra_bytes = int(extra_size.value)
                    extra = gpu.alloc(extra_bytes); gpu.clear(extra, 0, extra_bytes)
                    gpu.run("tc_consensus_attach", fixture, extra)
                    # The committee's hot-key grants: each validator's root makes
                    # one on the device, then all four are accepted once.
                    for grant in range(5):
                        result.value = 2
                        while result.value == 2:  # a hot-key grant takes two launches (hot_fixture.cuh): 2 asks for the second
                            gpu.run("tc_consensus_grants", fixture, setup_device, out, U32(grant)); gpu.read(c.byref(result), out, 8)
                        if result.value:
                            raise SystemExit(f"FAIL: hot-key grant step {grant}")
            print(f"GPU consensus transitions: mask {combined:#x}", flush=True)
            # Chained note 16.4: the commit rule from headers (chain_headers_decide), after the steps set the committee up.
            gpu.run("tc_consensus_chain_proof", fixture, setup_device, out)
            chain = U64(); gpu.read(c.byref(chain), out, 8)
            print(f"GPU chained headers commit rule: mask {chain.value:#x}", flush=True)
            if args.require_chain_failure_mask:
                if chain.value & args.require_chain_failure_mask != args.require_chain_failure_mask:
                    raise SystemExit("FAIL: deliberate defect in the chained headers rule escaped its check")
                print("chained headers rule: the deliberate defect was caught", flush=True)
            elif chain.value:
                raise SystemExit("FAIL: chained headers commit rule mismatch")
            if args.decision_timing and not combined:
                decision_timing(gpu, fixture, setup_device, out)
            if args.require_failure_mask:
                if combined & args.require_failure_mask != args.require_failure_mask:
                    raise SystemExit("FAIL: deliberate defect escaped its required checks")
            elif combined:
                raise SystemExit("FAIL: consensus transition fixture mismatch")
        finally:
            c.memset(c.byref(setup), 0, c.sizeof(setup))
            if setup_device.value:
                gpu.clear(setup_device, 0, c.sizeof(setup))
            # The extra fixture owns an actor, including its expanded Falcon
            # key. Erase it on both success and failure before releasing VRAM.
            if extra.value:
                gpu.clear(extra, 0, extra_bytes)
            if fixture.value:
                gpu.clear(fixture, 0, fixture_bytes)


if __name__ == "__main__":
    main()
