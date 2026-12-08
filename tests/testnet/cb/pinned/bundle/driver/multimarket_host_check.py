#!/usr/bin/env python3
"""Measure shared-context market residency and verify roots after two complete sweeps."""
import argparse
import copy
import ctypes
import json
import os
from pathlib import Path
import struct

from cb_live_term_gpu import opening_economics
from gpu_fixture_driver import Gpu, Handle, U32, U64

HERE = Path(__file__).resolve().parent
COOPERATIVE = dict(threads=128, cooperative=True)


def memory(gpu):
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    gpu.api('cuMemGetInfo_v2', ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t))(
        ctypes.byref(free), ctypes.byref(total))
    return total.value - free.value, total.value


def upload(gpu, data):
    ptr = gpu.alloc(len(data))
    gpu.write(ptr, ctypes.c_char_p(data), len(data))
    return ptr


def words(gpu, ptr, count):
    buf = (U64 * count)()
    gpu.read(buf, ptr, ctypes.sizeof(buf))
    return list(buf)


def check(args, gpu, manifest):
    used_ord, total = memory(gpu)
    sink = copy.copy(gpu)
    sink.module = Handle()
    gpu.load(ctypes.byref(sink.module), os.fsencode(args.bundle/'bin/sink-private-fast-commit-3060.cubin'))
    sink.check_stack()
    used_both, _ = memory(gpu)
    results = gpu.alloc(256)

    def call(name, *params, want=1, grid=False):
        sink.run('tc_live_sink_' + name, *params, results, **(COOPERATIVE if grid else {}))
        actual = words(gpu, results, 2)
        if actual[0] != want:
            raise RuntimeError(f'{name} returned {actual}, expected {want}')

    gpu.run('tc_term_funded_bind_genesis', U64(0), U64(0), results)
    gen_bytes = words(gpu, results, 1)[0]
    sink.run('tc_live_sink_bind_genesis', U64(0), U64(0), results)
    sink_bytes, state_bytes = words(gpu, results, 2)
    assert gen_bytes == sink_bytes and gen_bytes > 0
    shared = gpu.alloc(gen_bytes)
    gpu.run('tc_term_funded_bind_genesis', shared, U64(gen_bytes), results)
    assert words(gpu, results, 1) == [1]
    call('bind_genesis', shared, U64(gen_bytes))
    sink.run('tc_live_sink_size', results)
    box_size = words(gpu, results, 1)[0]
    box = gpu.alloc(box_size)
    gpu.clear(box, 0, box_size)
    if args.compressed:
        call('bind_compressed_market', U32(0), U32(0), U64(0), U64(0), want=0)
        _, header_size, market_cap, hot_cap = words(gpu, results, 4)
        if args.max_markets > market_cap or args.hot_slots > hot_cap:
            raise ValueError(f'compiled pool has {market_cap} markets and {hot_cap} hot slots')

    env = json.loads((args.bundle/'profile.json').read_bytes())['environment']
    for flag in ('TC_TERM_CREDIT', 'TC_TERM_ORACLE_CASH'):
        os.environ[flag] = env.get(flag, '0')
    if env.get('TC_TERM_CREDIT') == '1' and 'credit_limit' not in manifest:
        manifest.update(credit_owner=None, credit_limit=0, short_d=0, short_r=0)
    if env.get('TC_TERM_ORACLE_CASH') == '1' and 'oracle_in' not in manifest:
        manifest.update(oracle_in=0, oracle_out=0)
    base = manifest['collateral']
    roots_count = len(base)
    accounts = max(1024, 1 << (roots_count - 1).bit_length())
    book = gpu.alloc(8 * (4 + 4 * accounts + 4 * int(env.get('TC_MARKET_ORDERS', 4096))))
    root = gpu.alloc(32)
    genesis = upload(gpu, bytes.fromhex(manifest['genesis']))
    first = manifest.get('market', 7)
    milestones = {1, 2, 10, 100, 256, 512, args.max_markets}
    roots = []
    backing = 0

    def check_book(slot):
        sink.run('tc_live_sink_book', book, root)
        _, collateral, _, valid = words(gpu, book, 4)
        assert valid == 1 and collateral == initial_collateral + slot * 1000, (slot, collateral, valid)
        digest = (ctypes.c_ubyte * 32)()
        gpu.read(digest, root, 32)
        return bytes(digest)

    initial_collateral = sum(base)
    print(f'device_bytes={total} used_ordering_bytes={used_ord} used_both_modules_bytes={used_both}')
    for slot in range(args.max_markets):
        mid = first if not slot else slot + (slot >= first)
        if args.compressed:
            if slot < args.hot_slots:
                call('bind_hot_slot', U32(slot), gpu.alloc(state_bytes), U64(state_bytes))
            buf = gpu.alloc(header_size)
            call('bind_compressed_market', U32(slot), U32(mid), buf, U64(header_size))
        else:
            call('bind_market_state', U32(slot), U32(mid), gpu.alloc(state_bytes), U64(state_bytes))
        if not slot:
            public = (args.corpus/'authority.bin').read_bytes()
            authority = upload(gpu, public)
            # Service builds read the carried tail. Simpler builds read just
            # the common prefix, so this also works for older bundle profiles.
            econ = upload(gpu, opening_economics(manifest, True))
            call('init', box, U32(0), authority, U32(len(public)), genesis, econ, want=0)
            gpu.free(authority)
        else:
            col = base.copy()
            col[0] += slot * 1000
            econ = upload(gpu, struct.pack(f'<{3 + roots_count}Q', *manifest['terms'], *col))
            call('init_market', U32(slot), U32(mid), genesis, econ, want=0)
            call('select_market', U32(slot), grid=True)
        gpu.free(econ)
        if args.compressed:
            # Reserve exactly this fixture's image size. Trading workloads can
            # grow and rebind the allocation before their next eviction.
            call('dehydrate_market', U32(slot), U64(0), U64(0), want=0, grid=True)
            size = words(gpu, results, 2)[1]
            assert size >= header_size
            if size > header_size:
                call('bind_compressed_market', U32(slot), U32(mid), gpu.alloc(size), U64(size))
                gpu.free(buf)
            backing += size
        roots.append(check_book(slot))
        if slot + 1 in milestones:
            used, _ = memory(gpu)
            print(f'markets={slot + 1} used_bytes={used} allocated_backing_bytes={backing}')
    for slot in reversed(range(args.max_markets)):
        call('select_market', U32(slot), grid=True)
        assert check_book(slot) == roots[slot], slot
    assert len(set(roots)) == len(roots)
    if args.compressed:
        sink.run('tc_live_sink_market_vram_stats', results)
        active, hot, cold, size, evicted, hydrated = words(gpu, results, 6)
        assert (active, hot, cold) == (len(roots), min(len(roots), args.hot_slots), max(0, len(roots)-args.hot_slots))
        if cold:
            assert evicted >= cold and hydrated >= cold
        print(f'hot={hot} cold={cold} cold_image_bytes={size} evictions={evicted} hydrations={hydrated}')
    print(f'PASS {len(roots)} independent roots and collateral totals')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, default=HERE.parent)
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--max-markets', type=int, default=32)
    ap.add_argument('--hot-slots', type=int, default=4)
    ap.add_argument('--compressed', action='store_true')
    ap.add_argument('--device', type=int, default=0)
    args = ap.parse_args()
    if min(args.hot_slots, args.max_markets) < 1:
        ap.error('market and hot slot counts must be positive')
    manifest = json.loads((args.corpus/'manifest.json').read_bytes())
    with Gpu(args.bundle/'bin/source-core-b-adjacent-3060.cubin', device=args.device) as gpu:
        check(args, gpu, manifest)


if __name__ == '__main__':
    main()
