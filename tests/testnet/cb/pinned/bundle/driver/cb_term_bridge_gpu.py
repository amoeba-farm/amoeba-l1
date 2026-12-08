#!/usr/bin/env python3
"""Four GPU validators and a separate GPU client over native UDP, with opaque fsyncs.

Run python3 -B tests/cb_term_bridge_gpu.py <fixture.cubin> <libudp_bridge.so>.
The fixed-term fixture certifies two increasing nonempty order prefixes.
"""
import argparse
import ctypes
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time

from bridge.udp_bridge_lib import Bridge, Peer
from gpu_fixture_driver import Gpu, U32, U64


def expected_roots(count=4):
    def leaf(v):
        record = struct.pack('<I', 3) + bytes([v & 255, 52, 17])
        return hashlib.sha256(b'amoeba/tensor/request-body/f1'.ljust(32, b'\0') + record).digest()
    node = b'amoeba/tensor/merkle-node/v2'.ljust(32, b'\0')
    return b''.join(hashlib.sha256(node + leaf(5 + 2*i) + leaf(6 + 2*i)).digest() for i in range(count))


def stored_footer(path, record):
    with path.open('xb') as f:
        f.write(record)
        f.flush()
        os.fsync(f.fileno())
    with path.open('rb') as f:
        on_disk = f.read()
    if on_disk != record:
        raise RuntimeError('opaque durable data mismatch')
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return on_disk[-32:]


def run(cubin, lib):
    with ExitStack() as stack:
        gpu = stack.enter_context(Gpu(cubin))
        services = [stack.enter_context(Bridge(lib, gpu.context, [0], bind='127.0.0.1',
                                               out_capacity=64, in_capacity=64)) for _ in range(5)]
        for service in services:
            for v, endpoint in enumerate(services):
                port = endpoint.port(0)
                service.set_peer(v, Peer('127.0.0.1', port, port, port, port))
        links = b''.join(s.attach_bytes() for s in services)
        addresses, roots = gpu.alloc(len(links)), gpu.alloc(128)
        scratch, metrics = gpu.alloc(4096), gpu.alloc(130 * 8)
        gpu.write(addresses, ctypes.c_char_p(links), len(links))
        expected = expected_roots()
        gpu.write(roots, ctypes.c_char_p(expected), len(expected))
        gpu.run('tc_term_bridge_init', addresses, roots, threads=64, blocks=1, cooperative=True)
        store = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        raw = (ctypes.c_ubyte * 4096)()
        for v in range(4):
            gpu.run('tc_term_bridge_archive', U32(v), scratch)
            gpu.read(raw, scratch, len(raw))
            size, = struct.unpack_from('<I', raw)
            assert 32 < size <= len(raw) - 4
            footer = stored_footer(store / f'body-{v}', bytes(raw[4:4 + size]))
            gpu.write(scratch, ctypes.c_char_p(footer), 32)
            gpu.run('tc_term_bridge_archive_ack', U32(v), scratch)
        for s in services:
            s.start()
        gpu.run('tc_term_bridge_offer')
        rx, verify = gpu.stream(), gpu.stream()
        durable = [0] * 4
        archive_input, wal_input = gpu.alloc(4096), gpu.alloc(4096)
        deadline = time.monotonic() + 20
        while True:
            gpu.launch_async(rx, 'tc_term_bridge_pump', threads=1, blocks=5)
            gpu.launch_async(verify, 'tc_term_bridge_check', threads=128, blocks=5)
            gpu.stream_sync(rx)
            gpu.stream_sync(verify)
            for v in range(4):
                gpu.run('tc_term_bridge_wal', U32(v), scratch)
                gpu.read(raw, scratch, len(raw))
                size, seq = struct.unpack_from('<IQ', raw)
                if not size:
                    continue
                assert 32 < size <= len(raw) - 12 and seq == durable[v] + 1
                record = bytes(raw[12:12 + size])
                # A wrong cursor before fsync must release no vote.
                wrong = struct.pack('<Q', seq) + bytes(32)
                gpu.write(scratch, ctypes.c_char_p(wrong), len(wrong))
                gpu.run('tc_term_bridge_ack', U32(v), scratch)
                path = store / f'vote-{v}-{seq}'
                footer = stored_footer(path, record)
                ack = struct.pack('<Q', seq) + footer
                gpu.write(scratch, ctypes.c_char_p(ack), len(ack))
                gpu.run('tc_term_bridge_ack', U32(v), scratch)
                durable[v] = seq
                if v == 2 and seq == 1:
                    archive_bytes = (store / f'body-{v}').read_bytes()
                    journal_bytes = path.read_bytes()
                    gpu.write(archive_input, ctypes.c_char_p(archive_bytes), len(archive_bytes))
                    gpu.write(wal_input, ctypes.c_char_p(journal_bytes), len(journal_bytes))
                    gpu.run('tc_term_bridge_restore', wal_input, U32(len(journal_bytes)), archive_input, U32(len(archive_bytes)),
                            threads=64, blocks=1, cooperative=True)
            gpu.run('tc_term_bridge_stats', metrics)
            output = (U64 * 130)()
            gpu.read(output, metrics, ctypes.sizeof(output))
            rows = [list(output[v*26:(v+1)*26]) for v in range(5)]
            if any(r[0] for r in rows):
                raise RuntimeError(f'shadow endpoint rejected its scheduled input: {rows}')
            if all(r[4] == 7 for r in rows) and all(r[6] == 4 for r in rows[:4]):
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f'incomplete shadow transport: {rows}; bridge: {[s.counters() for s in services]}')
            time.sleep(0.001)
        ports = [s.port(0) for s in services]
        assert len(set(ports)) == 5 and durable == [2, 2, 3, 2]
        validators, client = rows[:4], rows[4]
        assert [r[10] for r in validators] == [16, 16, 14, 12]
        assert [r[11] for r in validators] == [14, 14, 14, 12]
        assert [r[12] for r in validators] == [0, 0, 1, 0]
        assert [r[3] for r in rows] == [7, 0, 0, 0, 0] and [r[5] for r in rows] == [4, 0, 0, 0, 0]
        assert all(r[1] == 15 and r[2] == n and r[7] == n for r, n in zip(validators, durable))
        assert client[1] == 15 and client[2] == 0 and client[6] == 0 and client[10] == 0
        datagrams = sum(r[8] for r in rows)
        assert datagrams == sum(r[9] for r in rows) == 44
        counters = [s.counters() for s in services]
        assert sum(c['sent'] for c in counters) == sum(c['received'] for c in counters) == datagrams
        # Device globaltimer is common to all five logical endpoints on this GPU.
        # Commit time for each range is the first verified proof covering it.
        samples = []
        prepare, commit12, commit14 = client[13:16]
        assert 0 < prepare < commit12 < commit14
        assert client[19] == 1 and client[20] == 1 and client[21] == 0
        for i, start in enumerate(rows[0][22:26]):
            end = 10 + 2*i
            samples.append(dict(begin=end-2, end=end, published_ns=start,
                                prepare_verified_ns=prepare if i < 3 else None,
                                commit_verified_ns=(commit12 if i < 2 else commit14) if i < 3 else None,
                                publish_to_prepare_ms=round((prepare-start)/1e6, 3) if i < 3 else None,
                                publish_to_commit_ms=round(((commit12 if i < 2 else commit14)-start)/1e6, 3) if i < 3 else None))
        print(json.dumps(dict(udp_datagrams=datagrams, sockets=len(ports), offered_before_votes=4, orders_per_range=2,
                              client_verified=[['PREPARE',14],['COMMIT',12],['COMMIT',14]],
                              signer_masks=client[16:19], suffix_lengths=client[19:22],
                              durable_prepared=[r[10] for r in validators], durable_locked=[r[11] for r in validators],
                              fsynced_vote_records=durable, recovered_validator=2, rejected_wrong_acks=sum(durable),
                              released_body_leases=sum(r[6] for r in validators), samples=samples)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cubin', type=Path); p.add_argument('bridge', type=Path)
    args = p.parse_args()
    run(args.cubin, args.bridge)
