#!/usr/bin/env python3
"""Launch four CUDA validators and an independent client.

Each validator on its own host's card with --roster (docs/runtime.md). Local endpoints use separate processes by default.
TC_CARD_HOST_DIR selects one daemon per local card. In that mode use absolute paths for
per-market files in the environment.
Only a public roster, readiness and diagnostic data cross the filesystem.
"""
import argparse
import ctypes
from contextlib import nullcontext
import json
import ipaddress
import math
import os
import shutil
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

from bridge.udp_bridge_lib import Bridge, Peer
from cb_term_bridge_gpu import expected_roots, stored_footer
from gpu_fixture_driver import Gpu, U32, U64


def atomic_json(path, value):
    draft = path.with_suffix('.tmp')
    draft.write_text(json.dumps(value))
    draft.replace(path)


def wait_endpoints(endpoints, deadline):
    while True:
        codes = [endpoint.poll() for endpoint in endpoints]
        if any(code not in (None, 0) for code in codes):
            raise RuntimeError(f'endpoint failures {codes}')
        if None not in codes:
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f'timed out waiting for endpoints {codes}')
        time.sleep(0.05)


def wait_files(directory, pattern, n, deadline, endpoints=()):
    from cb_term_stream_host import SERVICE_STOP
    while len(list(directory.glob(pattern))) != n:
        SERVICE_STOP.check_setup()
        codes = [endpoint.poll() for endpoint in endpoints]
        if any(code is not None for code in codes):
            raise RuntimeError(f'endpoint exited before {pattern}: {codes}')
        if time.monotonic() > deadline:
            raise RuntimeError(f'timed out waiting for {pattern}')
        time.sleep(0.01)


def push(gpu, dst, data):
    gpu.write(dst, ctypes.c_char_p(data), len(data))


def uuid_of(gpu):
    result = (ctypes.c_uint8 * 16)()
    gpu.api('cuDeviceGetUuid_v2', ctypes.c_void_p, ctypes.c_int)(ctypes.byref(result), 0)
    return bytes(result).hex()


def endpoint(args, shared_context=None, stop_event=None):
    from cb_term_stream_host import SERVICE_STOP
    SERVICE_STOP.phase, SERVICE_STOP.asked, SERVICE_STOP.event = 'setup', False, stop_event
    SERVICE_STOP.check_setup()
    v, directory = args.role, args.directory
    # Validators on separate hosts (multihost.py): with a roster, every socket has its container port and binds the
    # host's bind address, peers are where the roster says each viewer reaches them, and the run directory's signals
    # (identities, ready, done, the term's end) go through the hub. Without one, nothing changes.
    roster = None
    if args.roster:
        from multihost import Roster
        roster = Roster.load(args.roster)
        if not (args.stream_ranges and args.funded_corpus):
            raise ValueError('separate hosts need a funded stream endpoint')
        if os.getenv('TC_TERM_BOOTSTRAP_TCP') == '1' or os.getenv('TC_TERM_RELIABLE_INGRESS') == '1':
            raise ValueError('separate hosts: the TCP bootstrap is not supported')
        if os.getenv('TC_TERM_SEPARATE_REPAIR_RX') == '1' and v == 0 and not roster.endpoints[0].get('repair'):
            raise ValueError('roster: the leader needs its repair port (TC_TERM_SEPARATE_REPAIR_RX)')
    if os.getenv('TC_TERM_FRAG_TRACE') == '1' and v in (0, 1, 2, 3):
        # The fragment trace (diagnostic): the bridge library maps this file and writes its host records into it.
        os.environ['TC_BRIDGE_FRAG_TRACE_FILE'] = str((directory / f'frag-host-{v}.bin').resolve())
    if os.getenv('TC_TERM_BRIDGE_WIRE_CLOCK') == '1' and v in (0, 2, 3):
        direction = 'R' if v == 0 else 'S'
        path = (directory / f'wire-clock-{v}.bin').resolve()
        os.environ['TC_BRIDGE_WIRE_CLOCK_FILE'] = f'{direction}:{path}'
    deadline = time.monotonic() + args.timeout
    bulk = args.funded_corpus is not None
    capacity = 4096 if bulk else 128
    inbound_option = None
    split_followers = int(os.getenv('TC_TERM_TEST_SPLIT_FOLLOWERS', '0'))
    if split_followers not in (0, 12):
        raise ValueError('follower split mask must select roles 2 and 3 together')
    if bulk and 0 < v < 4 and split_followers & (1 << v):
        os.environ['TC_BRIDGE_SPLIT_IO'] = '1'
    if 0 < v < 4 and bulk and os.environ.get('TC_TERM_BRIDGE_GRO_FOLLOWERS') == '1':
        os.environ['TC_BRIDGE_GRO_LANE_ONE'] = '1'
    # A follower's body lane on several sockets (the leader's
    # card spreads its datagrams over them), and receive threads that never wait on a copy.
    stripes = int(os.getenv('TC_TERM_BRIDGE_RX_STRIPES', '1'))
    if roster is not None and 0 < v < 4 and len(roster.endpoints[v]['body']) != stripes:
        raise ValueError(f'roster: follower {v} has {len(roster.endpoints[v]["body"])} body ports for '
                         f'TC_TERM_BRIDGE_RX_STRIPES={stripes}')
    if 0 < v < 4 and bulk and stripes > 1:
        os.environ['TC_BRIDGE_RX_STRIPES'] = str(stripes)
        if roster is not None:
            os.environ['TC_BRIDGE_STRIPE_PORTS'] = ','.join(map(str, roster.endpoints[v]['body'][1:]))
    if os.getenv('TC_TERM_BRIDGE_RX_COPIER') == '1':
        os.environ['TC_BRIDGE_RX_COPIER'] = '1'
    # Section 11: drain the stripes in the leader's rotation, so the card gets them in send order.
    if os.getenv('TC_TERM_BRIDGE_RX_ORDERED') == '1':
        os.environ['TC_BRIDGE_RX_ORDERED'] = '1'
    # Section 12: the mapped receive ring. Every inbound ring of this endpoint's bridge is a pinned
    # ring the card pulls from (rx-ingest.cubin, a persistent kernel the bridge starts); the receive
    # thread calls no CUDA API and copies nothing. TC_TERM_RX_MAPPED_ROLES (default all five) picks
    # the endpoints, TC_TERM_RX_MAPPED_FORMAT 2 (groups, default) or 1 (one datagram per slot, which
    # needs receive coalescing off), TC_TERM_RX_CPUS one receive-thread core per role.
    rx_cpu = -1
    # Section 12.11: the outbound ring in mapped (cached) host memory for every bridge of this
    # endpoint, the leader's bulk and reply children included: the card writes the records and
    # publishes the head, the transmit thread sends from the slots and calls no CUDA API.
    if os.getenv('TC_TERM_TX_MAPPED') == '1':
        os.environ['TC_BRIDGE_TX_MAPPED'] = '1'
    mapped_roles = {int(r) for r in os.getenv('TC_TERM_RX_MAPPED_ROLES', '0,1,2,3,4').split(',') if r}
    if os.getenv('TC_TERM_RX_MAPPED') == '1' and v in mapped_roles:
        # (The bridge refuses stripes, the copier and the ordered drain beside it.)
        mapped_format = os.getenv('TC_TERM_RX_MAPPED_FORMAT', '2')
        if mapped_format not in ('1', '2'):
            raise ValueError('TC_TERM_RX_MAPPED_FORMAT: 1 or 2')
        os.environ['TC_BRIDGE_RX_MAPPED'] = mapped_format
        os.environ['TC_BRIDGE_RX_INGEST_CUBIN'] = os.environ['TC_TERM_RX_INGEST_CUBIN']
        if mapped_format == '1':
            os.environ.pop('TC_BRIDGE_GRO_LANE_ONE', None)
        cpus = [int(c) for c in os.getenv('TC_TERM_RX_CPUS', '').split(',') if c]
        if cpus:
            rx_cpu = cpus[v % len(cpus)]

    api_sockets = 1
    if v == 0 and args.api_port:
        inbound_option = 'TC_TERM_API_RX_CAPACITY'
        # The leader's API port (lane one) on several sockets (SO_REUSEPORT): the kernel spreads the clients over
        # them by source address and port, so their datagrams wait in several socket buffers, not one
        # (docs/runtime.md).
        # TC_TERM_API_RX_SOCKETS: default 16 for any client (TC_TERM_OPEN_CLIENTS), else 1 (one client).
        api_sockets = int(os.getenv('TC_TERM_API_RX_SOCKETS', '16' if os.getenv('TC_TERM_OPEN_CLIENTS') == '1' else '1'))
        if not 1 <= api_sockets <= 64:
            raise ValueError('TC_TERM_API_RX_SOCKETS: 1..64')
        if api_sockets > 1:
            os.environ.update(TC_BRIDGE_RX_STRIPES=str(api_sockets), TC_BRIDGE_STRIPE_RING='1',
                              TC_BRIDGE_RX_REUSEPORT='1')
        if os.getenv('TC_TERM_BRIDGE_GRO_LEADER') == '1':
            os.environ['TC_BRIDGE_GRO_LANE_ONE'] = '1'
        if os.getenv('TC_TERM_BRIDGE_SPLIT_LEADER') == '1':
            os.environ['TC_BRIDGE_SPLIT_IO'] = '1'
        if os.getenv('TC_TERM_BRIDGE_GSO_LEADER') == '1':
            os.environ['TC_BRIDGE_GSO'] = '1'
        if os.getenv('TC_TERM_TX_WIRE_REFS') == '1':
            os.environ['TC_BRIDGE_TX_REFS'] = '1'
    elif bulk and 0 < v < 4:
        inbound_option = 'TC_TERM_FOLLOWER_RX_CAPACITY'
    inbound = int(os.getenv(inbound_option, str(capacity))) if inbound_option else capacity
    if inbound <= 0 or inbound & (inbound - 1):
        raise ValueError(f'{inbound_option} must be a positive power of two')
    out_mode = int(os.getenv('TC_TERM_TEST_HYBRID_TX', '0')) if v == 0 and args.api_port else 0
    split_repair = bool(v == 0 and args.api_port and os.getenv('TC_TERM_SEPARATE_REPAIR_RX') == '1')
    if split_repair:
        os.environ['TC_BRIDGE_REPAIR_PORT'] = '1'
    ports = [0, 0, 0] if split_repair else [0, 0] if bulk else [0]
    if roster is not None:
        e = roster.endpoints[v]
        ports = [int(e['control']), int(e['body'][0])] + ([int(e['repair'])] if split_repair else [])
    tcp_ingress = os.getenv('TC_TERM_BOOTSTRAP_TCP') == '1' or os.getenv('TC_TERM_RELIABLE_INGRESS') == '1'
    tcp_bootstrap = v == 0 and args.api_port and tcp_ingress
    api_peer = os.getenv('TC_TERM_BOOTSTRAP_TCP_PEER_IPV4', '127.0.0.1') if tcp_bootstrap else '127.0.0.1'
    bridge_bind = os.getenv('TC_TERM_BOOTSTRAP_TCP_BIND_IPV4', '127.0.0.1') if tcp_bootstrap else '127.0.0.1'
    # Any client (docs/transactions.md; a TC_OPEN_CLIENTS=1 ordering cubin, whose bundle
    # profile sets this): the leader takes API datagrams from any address and answers each at its sender, so no
    # client is registered in peer slot 5, and its sockets bind TC_TERM_API_BIND_IPV4 (0.0.0.0: every
    # interface). Abuse protection is a separate decision. A closed cubin refuses to start without peer 5.
    open_clients = bool(v == 0 and args.api_port and os.getenv('TC_TERM_OPEN_CLIENTS') == '1')
    if open_clients:
        if tcp_bootstrap:
            raise ValueError('TC_TERM_OPEN_CLIENTS: the TCP bootstrap registers one client')
        bridge_bind = str(ipaddress.IPv4Address(os.getenv('TC_TERM_API_BIND_IPV4', '127.0.0.1')))
    if roster is not None:
        bridge_bind = roster.bind(roster.endpoints[v]['host'])  # every socket: its peers are on other hosts
        if os.getenv('TC_TERM_BRIDGE_RELAY') == '1' and v in (0, 1, 2, 3):
            for k, val in roster.relay_env(v).items():
                os.environ.setdefault(k, val)
    extra_modules = []
    live_sink = os.getenv('TC_TERM_LIVE_SINK')
    if live_sink:
        from cb_live_term_openings import listener_roles
        if v in listener_roles(os.getenv('TC_TERM_LIVE_ROLE', '1')):
            extra_modules.append(live_sink)
    receipt_client = os.getenv('TC_TERM_LIVE_RECEIPT_CLIENT')
    if receipt_client and v == 4:
        extra_modules.append(receipt_client)
    with Gpu(args.cubin, extra_modules=extra_modules, shared_context=shared_context) as gpu, Bridge(args.bridge, gpu.context, ports, bind=bridge_bind, cpu=rx_cpu,
                                        out_mode=out_mode, out_capacity=capacity, in_capacity=inbound) as service:
        # Host idle (host_idle.py): the driver's polling threads share this bridge library's activity clock.
        import host_idle
        host_idle.use(service.lib)
        if api_sockets > 1:
            # Only this bridge's API ring: the leader's transmit-only child bridges open one socket each.
            for name in ('TC_BRIDGE_RX_STRIPES', 'TC_BRIDGE_STRIPE_RING', 'TC_BRIDGE_RX_REUSEPORT'):
                os.environ.pop(name, None)
        if os.getenv('TC_BRIDGE_SPLIT_IO') == '1' and not (service.lib.tc_bridge_info() & 2):
            raise RuntimeError('bridge library does not implement separate receive and transmit workers')
        if os.getenv('TC_BRIDGE_GSO') == '1' and not (service.lib.tc_bridge_info() & 4):
            raise RuntimeError('bridge library does not implement transmit segmentation')
        if os.getenv('TC_BRIDGE_TX_REFS') == '1' and not (service.lib.tc_bridge_info() & 16):
            raise RuntimeError('bridge library does not implement shared outbound payload references')
        if os.getenv('TC_BRIDGE_GRO_LANE_ONE') == '1' and not (service.lib.tc_bridge_info() & 8):
            raise RuntimeError('bridge library does not implement UDP receive coalescing')
        scratch, checksum = gpu.alloc(4096), gpu.alloc(32)
        local = directory / f'store-{v}'
        local.mkdir(mode=0o700)
        if bulk:
            from cb_term_funded_stream_gpu import identity
            public = identity(args, gpu)
        else:
            push(gpu, scratch, os.urandom(32) if v < 4 else bytes(32))
            gpu.run('tc_term_bridge_local_key', U32(v), scratch, checksum)
            gpu.clear(scratch, 0, 32)
            pub = (ctypes.c_ubyte * 32)()
            gpu.read(pub, checksum, 32)
            public = bytes(pub)
        identity_record = dict(port=service.port(0), body_port=service.port(1 if bulk else 0),
                               pub=public.hex(), uuid=uuid_of(gpu))
        if split_repair:
            identity_record['repair_port'] = service.port(2)
        if bulk and service.receive_features:
            identity_record['body_stripes'] = service.stripe_ports(1)
            identity_record['rx_capacity'] = service.rx_capacity(1)
        if api_sockets > 1 and service.receive_features:
            identity_record['api_sockets'] = api_sockets
        from multihost import endpoint_link
        run_link = args.run_link = endpoint_link(args.roster, v, args.run_id, directory)
        run_link.publish_identity(identity_record)
        records = run_link.identities(deadline)
        assert len({row['pub'] for row in records[:4]}) == 4 and records[4]['pub'] == bytes(32).hex()
        if not bulk:
            push(gpu, scratch, b''.join(bytes.fromhex(r['pub']) for r in records[:4]))
            gpu.run('tc_term_bridge_local_committee', scratch)
        for i, row in enumerate(records):
            if roster is not None:
                # Where this endpoint reaches peer i and the address and source ports its datagrams carry here.
                if [row['port'], row['body_port']] != [int(roster.endpoints[i]['control']),
                                                       int(roster.endpoints[i]['body'][0])]:
                    raise RuntimeError(f'endpoint {i} bound other ports than the roster names: {row}')
                address, (port0, port1), (src0, src1) = roster.peer(v, i)
                service.set_peer(i, Peer(address, port0, port1, src0, src1))
                continue
            port, body_port = row['port'], row['body_port']
            service.set_peer(i, Peer('127.0.0.1', port, row.get('repair_port', body_port), port, body_port))
        if v == 0 and args.api_port and not open_clients:
            port = args.api_port
            service.set_peer(5, Peer(api_peer, port, port, port, port))
            if tcp_bootstrap:
                service.enable_bootstrap_tcp(1 if bulk else 0, api_peer, port)
        from worm_host import Worm
        operator_ipv4 = os.getenv('TC_TERM_OPERATOR_IPV4', '127.0.0.1')
        if open_clients and operator_ipv4 and Worm.has(gpu, 'tc_term_worm_operator'):
            # The operator worm rows are recorded as sent by (docs/transactions.md; a TC_WORM_GUARD or TC_WORM_VM, and
            # TC_OPEN_CLIENTS, ordering cubin): their replies, certificates and row proofs go there (the v2 tick
            # groups' rows too).
            # Default: the gateway's own socket (--service-port). TC_TERM_OPERATOR_IPV4= (empty) leaves it unset, and
            # the leader then refuses worm sections (placement stats `no_operator`) instead of stopping (error 140).
            from bridge.udp_bridge_lib import addr_n, port_n
            gpu.run('tc_term_worm_operator', U32(addr_n(operator_ipv4)),
                    U32(port_n(int(os.getenv('TC_TERM_OPERATOR_PORT', str(args.api_port))))))
        link = service.attach_bytes()
        if args.stream_ranges:
            from cb_term_stream_gpu import run_stream_endpoint
            run_stream_endpoint(args, gpu, service, link, scratch, local)
            return
        attachments = gpu.alloc(5*len(link))
        push(gpu, attachments, bytes(v*len(link)) + link + bytes((4-v)*len(link)))
        roots = gpu.alloc(128)
        push(gpu, roots, expected_roots())
        gpu.run('tc_term_bridge_init', attachments, roots, threads=64, blocks=1, cooperative=True)
        raw = (ctypes.c_ubyte * 4096)()
        if v < 4:
            gpu.run('tc_term_bridge_archive', U32(v), scratch)
            gpu.read(raw, scratch, len(raw))
            size, = struct.unpack_from('<I', raw)
            assert 32 < size <= len(raw)-4
            push(gpu, scratch, stored_footer(local / 'bodies', bytes(raw[4:4+size])))
            gpu.run('tc_term_bridge_archive_ack', U32(v), scratch)
        service.start()
        (directory / f'ready-{v}').touch()
        wait_files(directory, 'ready-*', 5, deadline)
        if v == 0:
            gpu.run('tc_term_bridge_offer')
        rx, verifier = gpu.stream(), gpu.stream()
        metrics, disk = gpu.alloc(5*26*8), gpu.alloc(4096)
        output = (U64 * 130)()
        durable = 0
        finished = False
        while True:
            SERVICE_STOP.check_setup()
            gpu.launch_async(rx, 'tc_term_bridge_pump', blocks=5)
            gpu.launch_async(verifier, 'tc_term_bridge_check', blocks=5, threads=128)
            gpu.stream_sync(rx)
            gpu.stream_sync(verifier)
            if v < 4:
                gpu.run('tc_term_bridge_wal', U32(v), scratch)
                gpu.read(raw, scratch, len(raw))
                size, sequence = struct.unpack_from('<IQ', raw)
                if size:
                    assert sequence == durable+1 and size <= len(raw)-12
                    wrong = struct.pack('<Q', sequence) + bytes(32)
                    push(gpu, scratch, wrong)
                    gpu.run('tc_term_bridge_ack', U32(v), scratch)
                    record = bytes(raw[12:12+size])
                    location = local / f'vote-{sequence}'
                    footer = stored_footer(location, record)
                    push(gpu, scratch, struct.pack('<Q', sequence) + footer)
                    gpu.run('tc_term_bridge_ack', U32(v), scratch)
                    durable = sequence
                    if v == 2 and sequence == 1:
                        archived = (local / 'bodies').read_bytes()
                        push(gpu, disk, archived)
                        push(gpu, scratch, location.read_bytes())
                        gpu.run('tc_term_bridge_restore', scratch, U32(size), disk, U32(len(archived)),
                                threads=64, blocks=1, cooperative=True)
            gpu.run('tc_term_bridge_stats', metrics)
            gpu.read(output, metrics, ctypes.sizeof(output))
            rows = [list(output[i*26:(i+1)*26]) for i in range(5)]
            row = rows[v]
            if row[0]:
                raise RuntimeError(f'endpoint {v} error {row}')
            if not finished and row[4] == 7 and (v == 4 or row[6] == 4):
                (directory / f'done-{v}').touch()
                finished = True
            if finished and len(list(directory.glob('done-*'))) == 5:
                assert all(not any(r) for i, r in enumerate(rows) if i != v)
                atomic_json(directory / f'result-{v}.json', dict(row=row, wal=durable, udp=service.counters()))
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f'endpoint {v} timed out {row} {service.counters()}')
            time.sleep(0.001)


def public_descriptor_count(rows, cap, group):
    from cb_term_funded_stream_gpu import MAX_FUNDED_RANGES, MAX_PUBLIC_RANGE_CAP, arrival_spares
    if not rows:
        raise ValueError('public arrival requires grants and funded requests')
    bootstrap, final = rows[0]['end'], rows[-1]['end']
    if not 0 < bootstrap <= MAX_PUBLIC_RANGE_CAP or final <= bootstrap:
        raise ValueError('public arrival requires a nonempty funded interval after at most 8192 bootstrap requests')
    funded = final - bootstrap
    count = 1 + (funded + cap - 1) // cap
    spares = arrival_spares()
    if count + spares > MAX_FUNDED_RANGES:
        raise ValueError('public descriptors and spares exceed 2049 ranges; increase TC_TERM_PUBLIC_RANGE_CAP')
    # The ordered placement ABI has four segments per datagram. A frame can
    # start at the last row of one slot and span three successors. In close
    # mode the shorter terminal descriptor can also precede a spare.
    short = (funded % cap or cap) if spares else cap
    if min(group, funded) > 1 + 2 * cap + short:
        raise ValueError('API groups can exceed four range segments; decrease --api-group or increase TC_TERM_PUBLIC_RANGE_CAP')
    return count


def public_arrival_inputs(api, args, directory, cap=8192):
    """Give mixed-arrival endpoints public genesis and fixed slot capacities.

    Only the sender opens the corpus. The finite benchmark still declares its
    bootstrap extent and final submission count, so the last partial range can
    close. Individual future range contents and encoded lengths stay private.
    """
    from cb_term_funded_stream_gpu import validate_public_range_cap
    cap = validate_public_range_cap(cap)
    count = public_descriptor_count(api.rows, cap, args.api_group)
    public = directory / 'genesis'
    public.mkdir()
    shutil.copyfile(args.funded_corpus / 'authority.bin', public / 'authority.bin')
    manifest = {key: api.manifest[key] for key in ('genesis', 'terms', 'collateral', 'validator_keys')
                if key in api.manifest}
    bootstrap = api.rows[0]

    def slot(begin, end, size):
        return dict(begin=begin, end=end, bytes=size, file=None, root='ff' * 32, sha256=None)

    manifest['public_range_cap'] = cap
    manifest['bootstrap'] = slot(0, bootstrap['end'], bootstrap['bytes'])
    ranges = []
    begin, final = bootstrap['end'], api.rows[-1]['end']
    while begin < final:
        end = min(begin + cap, final)
        # The live mixed receiver enforces its own two-MiB body limit. These
        # descriptors budget capacity without looking at the orders inside.
        ranges.append(slot(begin, end, min(2097152, 8 + 895 * (end - begin))))
        begin = end
    manifest['ranges'] = ranges
    atomic_json(public / 'manifest.json', manifest)
    keys = []
    for role in range(5):
        root = directory / f'role-{role}'
        root.mkdir()
        if role < 4 and not api.manifest.get('validator_keys'):     # key holders: no key file anywhere
            name = Path(f'M{role}/keys/validator-{role}.key')
            dest = root / name
            dest.parent.mkdir(parents=True)
            shutil.copyfile(args.funded_keys / name, dest)
            dest.chmod(0o600)
        keys.append(root)
    return public, keys, count


def sit_out_place(directory, i, sockets):
    """A validator that sits the term out (TC_TERM_ABSENT): its roster place is two of this launcher's sockets that read
    nothing, and its ready and done files are written here at once. Every endpoint waits for five ready files before its
    ordering loop and for five done files before it stops receiving (cb_term_stream_gpu.py): without these the others
    would wait for a process that never runs (the cards' sit-out term of 30 November reached its end and then waited
    for done-2 until the gateway's end timeout stopped it)."""
    atomic_json(directory / f'public-{i}.json',
                dict(port=sockets[0].getsockname()[1], body_port=sockets[1].getsockname()[1],
                     pub=bytes([0xff] * 31 + [i]).hex(), uuid=None, absent=True))
    (directory / f'ready-{i}').touch()
    (directory / f'done-{i}').touch()


def test_preload(env):
    """TEST: TC_TEST_LD_PRELOAD (a test library for the endpoints, e.g. the slow-disk shim tests/testnet/cb/slowdisk.c)
    becomes the endpoint's LD_PRELOAD. public_endpoint_environment keeps only TC_ switches and the runtime basics, so a
    plain LD_PRELOAD never reaches the validators; the TEST name keeps it out of any named profile."""
    if env.get('TC_TEST_LD_PRELOAD'):
        env['LD_PRELOAD'] = env['TC_TEST_LD_PRELOAD']
    return env


def public_endpoint_environment(environment):
    # A traffic generator may use arbitrary seed, profile and path variables.
    # Start the endpoint with just its runtime environment and device controls.
    system = {'PATH', 'HOME', 'USER', 'LANG', 'TMPDIR', 'LD_LIBRARY_PATH'}
    private = {'TC_TERM_TEST_API_INPUT_TMPFS', 'TC_TERM_TEST_API_SAMPLES_TMPFS',
               'TC_TERM_TEST_API_SAMPLE_EXPORT'}
    return {k: v for k, v in environment.items()
            if k in system or k.startswith(('CUDA_', 'NVIDIA_', 'LC_'))
            or (k.startswith('TC_') and not k.startswith('TC_API_') and k not in private)}


def run(args):
    if os.getenv('TC_CARD_HOST_DIR') and not args.roster:
        # The daemon has its own cwd. Resolve file arguments in the launcher's
        # directory just as Popen would when starting its child here.
        for name in ('cubin', 'bridge', 'workdir', 'output_dir', 'funded_corpus', 'funded_keys'):
            path = getattr(args, name)
            if path is not None:
                setattr(args, name, path.resolve())
    devices = args.devices.split(',')
    if len(devices) != 4:
        raise ValueError('--devices is a comma-separated list for four validators')
    client_slot = int(os.environ.get('TC_TERM_LIVE_CLIENT_DEVICE', '0'))
    if client_slot not in range(4) or (client_slot and (not args.funded_corpus or not os.environ.get('TC_TERM_LIVE_CLOCK_CUBIN'))):
        raise ValueError('an off-leader client needs a funded stream and GPU clock probe')
    mixed_external = args.api_client and os.getenv('TC_TERM_ARRIVAL_MIXED') == '1'
    if mixed_external:
        from cb_term_funded_stream_gpu import manifest_rows, validate_public_range_cap
        try:
            range_cap = int(os.getenv('TC_TERM_PUBLIC_RANGE_CAP', '8192'))
        except ValueError:
            raise ValueError('TC_TERM_PUBLIC_RANGE_CAP must be an integer in 1..8192') from None
        validate_public_range_cap(range_cap)
        _, rows = manifest_rows(args, spares=False)
        public_descriptor_count(rows, range_cap, args.api_group)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
    output = nullcontext(args.output_dir) if args.output_dir else tempfile.TemporaryDirectory(dir=args.workdir)
    if args.api_client:
        from cb_term_api_gpu import ApiClient
    tcp_ingress = os.getenv('TC_TERM_BOOTSTRAP_TCP') == '1' or os.getenv('TC_TERM_RELIABLE_INGRESS') == '1'
    if tcp_ingress and not (mixed_external and os.getenv('TC_TERM_ARRIVAL_CLOSE') == '1'):
        raise ValueError('TCP submission requires a card-ordered mixed API client')
    if (tcp_ingress and
            os.getenv('TC_TERM_BOOTSTRAP_TCP_PEER_IPV4', '127.0.0.1') != '127.0.0.1'):
        raise ValueError('the managed API client is local; launch a remote API client separately')
    with (output as tmp, (ApiClient(args, Path(tmp)) if args.api_client else nullcontext()) as api,
          (tempfile.TemporaryDirectory(prefix='tensor-public-inputs-') if mixed_external else nullcontext()) as staging):
        directory = Path(tmp)
        corpus, keys, range_count = args.funded_corpus, [args.funded_keys] * 5, args.stream_ranges
        if mixed_external:
            if (os.environ.get('TC_TERM_LIVE_REFERENCE') or os.getenv('TC_KEY_RADIX8', '1') != '0'
                    or os.getenv('TC_TERM_LIVE_JOINT_COMB', '0') != '0'):
                raise ValueError('public-input mixed arrival requires ordinary live-session verification')
            corpus, keys, range_count = public_arrival_inputs(api, args, Path(staging), range_cap)
        procs = []
        # A validator that sits the term out (service mode; docs/runtime.md): its key holder lost the key the previous
        # term named, so the genesis holds no hot-key grant for it
        # and no process of it runs. Its place in the roster is a socket of this launcher that reads nothing (the
        # others' frames to it are dropped, as to a lost validator), and its ready file is written here.
        absent = sorted({int(x) for x in os.environ.get('TC_TERM_ABSENT', '').split(',') if x.strip()})
        if absent and (not args.service_port or any(not 0 < a < 4 for a in absent)):
            raise ValueError('TC_TERM_ABSENT names followers (1..3) of a service term')
        holes = []
        # Validators on separate hosts (multihost.py): every endpoint is started by its host's agent through the hub;
        # the hub writes public-*, ready-*, done-*, end-chain.json and the shipped results into this directory.
        hosts = None
        if args.roster:
            from multihost import Launcher, Roster, input_specs
            layout = Roster.load(args.roster)
            if bool(client_slot) != (layout.endpoints[4]['card'] != layout.endpoints[0]['card']):
                raise ValueError('roster: TC_TERM_LIVE_CLIENT_DEVICE must be nonzero exactly when the observer has '
                                 'its own card')
            if not mixed_external and not (json.loads((Path(corpus) / 'manifest.json').read_text())
                                           .get('validator_keys')):
                raise ValueError('separate hosts need key holders on each host: a TEST genesis\'s key files are '
                                 'never sent to another host')
            hosts = Launcher(args.roster, directory, absent)
        if args.service_port:
            # A service term stopped from outside (the gateway's SIGTERM to the process group): leave through the
            # finally below, which waits for every endpoint, so the validators' stop exports are written before this
            # process exits (cb_term_stream_gpu.py service_stop_export). The default action would exit at once.
            import signal

            def stop(signum, frame):
                raise SystemExit(128 + signum)
            signal.signal(signal.SIGTERM, stop)
        try:
            for i, device in enumerate([*devices, devices[client_slot]]):
                if hosts is not None:
                    if i in absent:
                        procs.append(None)      # the hub places it (its roster ports, its ready and done)
                        continue
                    env = test_preload(public_endpoint_environment(dict(os.environ)))
                    env.setdefault('TC_STACK_BYTES', '12288')
                    if i == 4 and env.get('TC_STACK_BYTES_CLIENT'):
                        env['TC_STACK_BYTES'] = env['TC_STACK_BYTES_CLIENT']   # the client role: the ordering module
                    argv = [str(args.cubin), str(args.bridge), '--role', str(i), '--directory', '{run}',
                            '--timeout', str(args.timeout), '--stream-ranges', str(range_count),
                            '--prepare-policy', args.prepare_policy, '--range-interval-ms', str(args.range_interval_ms),
                            '--funded-corpus', '{inputs}/genesis', '--funded-keys', '{keys}',
                            '--roster', hosts.roster_arg(), '--run-id', hosts.rid]
                    if api:
                        argv += ['--api-port', str(api.port)]
                    elif args.service_port:
                        argv += ['--api-port', str(args.service_port)]
                    # The public genesis: on another host from its own copy of the corpus when the bytes match
                    # (authority.bin), else sent by the hub. A TEST key file is copied there from that host's own
                    # copy of the corpus's keys, never sent.
                    hints = {'authority.bin': str(Path(args.funded_corpus) / 'authority.bin')} if mixed_external else {}
                    inputs = [dict(spec, name=f'genesis/{spec["name"]}') for spec in input_specs(corpus, hints)]
                    key = None
                    if mixed_external:
                        name = Path(f'M{i}/keys/validator-{i}.key')
                        if (Path(keys[i]) / name).exists():
                            key = dict(name=str(name), hint=str(Path(args.funded_keys) / name))
                    procs.append(hosts.launch(i, argv, env, inputs, key))
                    continue
                if i in absent:
                    import socket
                    hole = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2)]
                    for h in hole:
                        h.bind(('127.0.0.1', 0))
                    holes += hole
                    sit_out_place(directory, i, hole)
                    procs.append(None)
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                if mixed_external:
                    env = public_endpoint_environment(env)
                env = test_preload(env)
                # The measured deepest fixture frame is 5,440 bytes. Retain
                # headroom while several independent contexts share a card.
                env.setdefault('TC_STACK_BYTES', '12288')
                # TC_STACK_BYTES_CLIENT (a spot bundle's): the client role (4) loads the ordering module only, whose
                # frames are shallower than the sink's: its own stack, so its card reserves less (pinned/build.sh).
                if i == 4 and env.get('TC_STACK_BYTES_CLIENT'):
                    env['TC_STACK_BYTES'] = env['TC_STACK_BYTES_CLIENT']
                cmd = [sys.executable, '-B', __file__, str(args.cubin), str(args.bridge), '--role', str(i),
                       '--directory', str(directory), '--timeout', str(args.timeout), '--stream-ranges', str(range_count),
                       '--prepare-policy', args.prepare_policy, '--range-interval-ms', str(args.range_interval_ms)]
                if args.funded_corpus:
                    cmd += ['--funded-corpus', str(corpus), '--funded-keys', str(keys[i])]
                if api:
                    cmd += ['--api-port', str(api.port)]
                elif args.service_port:
                    # Service mode (tests/testnet/cb/service): the gateway's own socket is the registered client.
                    cmd += ['--api-port', str(args.service_port)]
                if host_dir := os.getenv('TC_CARD_HOST_DIR'):
                    from card_host import CardHostClient
                    procs.append(CardHostClient(Path(host_dir) / f'card-{device}.sock', cmd[3:], env))
                else:
                    procs.append(subprocess.Popen(cmd, env=env))
            deadline = time.monotonic() + args.timeout + 10
            if hosts is not None:
                deadline += 120     # the agents stage the public genesis first
            if api:
                wait_files(directory, 'ready-*', 5, deadline, procs)
                procs.append(api.start())
            wait_endpoints([p for p in procs if p is not None], deadline)
            results = [None if v in absent else json.loads((directory/f'result-{v}.json').read_text()) for v in range(5)]
            roster = [json.loads((directory/f'public-{v}.json').read_text()) for v in range(5)]
            assert hosts is not None or client_slot in absent or roster[4]['uuid'] == roster[client_slot]['uuid']
            if args.service_port:
                # A service term ends where the gateway asked (end-position). Every validator's results are
                # compared here (docs/receipts.md): per-range outputs, full state root,
                # terminal market words, positions, archive roots and the state exports the next term opens
                # from. The verdict goes into summary.json; any difference fails the run.
                from service_state import compare_validators
                verdict = compare_validators(directory, results, absent)
                # Decision 3: what each validator signed and certified on the card, and whether it diverged.
                certificates = [{k: c[k] for k in ('signed', 'certified', 'mismatch', 'diverged', 'diverged_at',
                                                   'withheld_votes', 'bad_signature', 'certificates_sent')}
                                if r is not None and (c := r.get('live_cbx', {}).get('result_certificates')) else None
                                for r in results[:4]]
                # Row proofs (docs/receipts.md): what the leader's sink proved and sent.
                row_proofs = results[0].get('live_cbx', {}).get('row_proofs')
                atomic_json(directory / 'summary.json', dict(service=True, **verdict, certificates=certificates,
                                                             row_proofs=row_proofs, results=results, roster=roster,
                                                             absent=absent))
                print(json.dumps(dict(service=True, agreed=verdict['agreed'], first_difference=verdict['first_difference'],
                                      ended=[r.get('stats', [None] * 5)[:5] for r in results if r is not None],
                                      certificates=certificates, row_proofs=row_proofs)), flush=True)
                if not verdict['agreed']:
                    raise SystemExit(f'validators disagree: {verdict["first_difference"]}')
                return
            if args.stream_ranges:
                from cb_term_stream_gpu import stream_report
                report = stream_report(results, roster, args.stream_ranges, args.prepare_policy, args.range_interval_ns)
                if mixed_external:
                    report['validator_inputs'] = dict(mode='public_genesis_and_finite_capacity',
                        descriptor_slots=range_count, bootstrap_requests=api.rows[0]['end'], range_cap=range_cap,
                        declared_end=api.rows[-1]['end'], source_body_files=0, source_range_roots=0)
                if api:
                    report['api_confirmation'] = api.report(report, results[0])
                if args.output_dir:
                    atomic_json(directory / 'summary.json', report)
                print(json.dumps(report), flush=True)
                return
            rows = [res['row'] for res in results]
            assert [r['wal'] for r in results] == [2,2,3,2,0]
            assert [r[3] for r in rows] == [7,0,0,0,0] and all(r[4] == 7 for r in rows)
            assert [r[11] for r in rows] == [14,14,14,12,0] and rows[2][12] == 1
            assert all(r[6] == 4 for r in rows[:4])
            assert sum(r[8] for r in rows) == sum(r[9] for r in rows) == 44
            assert sum(i['udp']['sent'] for i in results) == sum(i['udp']['received'] for i in results) == 44
            prep, first, second = rows[4][13:16]
            assert prep < first < second and rows[4][19:22] == [1,1,0]
            samples = []
            for i, start in enumerate(rows[0][22:26]):
                samples.append(dict(end=10+2*i, published_ns=start,
                                    publish_to_prepare_ms=round((prep-start)/1e6, 3) if i < 3 else None,
                                    publish_to_commit_ms=round(((first if i < 2 else second)-start)/1e6, 3) if i < 3 else None))
            print(json.dumps(dict(processes=5, physical_gpus=len(set(r['uuid'] for r in roster)), udp_datagrams=44,
                                  client_on_leader_card=True, client_commit_positions=[12,14], recovered_validator=2,
                                  client_phase_ns=[prep,first,second], samples=samples)), flush=True)
        finally:
            if args.service_port:
                import signal
                signal.signal(signal.SIGTERM, signal.SIG_IGN)   # the endpoints are stopping: wait for them
            for p in procs:
                if p is not None and p.poll() is None:
                    p.terminate()
            for p in procs:
                if p is not None:
                    p.wait()
            for h in holes:
                h.close()
            if hosts is not None:
                hosts.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cubin', type=Path)
    parser.add_argument('bridge', type=Path)
    parser.add_argument('--devices', default='0,1,2,3')
    parser.add_argument('--workdir', type=Path)
    parser.add_argument('--stream-ranges', type=int, choices=range(2050), default=0, metavar='0..2049',
                        help='run this many nonempty ranges in one term using the stream fixture cubin')
    parser.add_argument('--funded-corpus', type=Path, help='use signed kept bodies; stream count includes the eight-grant bootstrap')
    parser.add_argument('--funded-keys', type=Path, help='split fixture test provisioning tree with M0 through M3')
    parser.add_argument('--output-dir', type=Path, help='new directory retaining endpoint results and opaque fixture journals')
    parser.add_argument('--prepare-policy', choices=('pairs', 'maximal'), default='pairs',
                        help='fixed pair or immediately coalesced durable contiguous PREPARE in stream mode')
    parser.add_argument('--range-interval-ms', type=float, default=0, help='GPU range-offer period; zero offers a burst')
    parser.add_argument('--timeout', type=float, default=35)
    parser.add_argument('--api-client', type=Path, help='external socket load executable compiled from cb_term_api_bench.cc')
    parser.add_argument('--api-rate', type=int, default=104000, help='offered signed requests per second from the external client')
    parser.add_argument('--api-group', type=int, default=1, choices=range(1, 11),
                        help='maximum individually signed trades per UDP submission datagram')
    parser.add_argument('--api-retry-ms', type=int, default=0,
                        help='time before resending the oldest unconfirmed input prefix (zero disables retries)')
    parser.add_argument('--api-retries', type=int, default=0, help='maximum resends per unconfirmed input prefix')
    parser.add_argument('--api-wait-bootstrap', action='store_true',
                        help='wait for committed session grants before starting the funded measurement')
    parser.add_argument('--api-reference', type=Path, help='optional reference generated with cb_term_api_gpu.py')
    parser.add_argument('--service-port', type=int, default=0,
                        help='service mode: the live gateway already bound this 127.0.0.1 UDP port as the one client')
    parser.add_argument('--roster', type=Path, help='validators on separate hosts: the deployment\'s roster (multihost.py), '
                        'PATH#M for market M of a roster with several; a hub and an agent on every host must be running')
    parser.add_argument('--run-id', help=argparse.SUPPRESS)
    parser.add_argument('--api-port', type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument('--role', type=int, choices=range(5), help=argparse.SUPPRESS)
    parser.add_argument('--directory', type=Path, help=argparse.SUPPRESS)
    parsed = parser.parse_args(argv)
    if not math.isfinite(parsed.range_interval_ms) or not 0 <= parsed.range_interval_ms <= ((1 << 64) - 1) // max(128, parsed.stream_ranges) / 1e6:
        parser.error('range offer period exceeds the device clock representation')
    parsed.range_interval_ns = round(parsed.range_interval_ms * 1e6)
    if not parsed.stream_ranges and (parsed.prepare_policy != 'pairs' or parsed.range_interval_ns):
        parser.error('the prepare policy and range-offer period apply to --stream-ranges')
    if bool(parsed.funded_corpus) != bool(parsed.funded_keys) or (parsed.funded_corpus and not parsed.stream_ranges):
        parser.error('funded stream requires a corpus, split test keys and a positive range count')
    if parsed.stream_ranges > 128 and not parsed.funded_corpus:
        parser.error('a synthetic stream supports up to 128 ranges')
    if parsed.api_client and (parsed.role is not None or not parsed.funded_corpus or parsed.stream_ranges < 2
                              or not os.environ.get('TC_TERM_LIVE_SINK') or os.environ.get('TC_TERM_LIVE_ROLE') != 'all'
                              or not parsed.api_client.is_file() or parsed.api_rate <= 0):
        parser.error('API confirmation requires an external client, at least one funded range and all four execution listeners')
    if parsed.api_port and (parsed.role is None or parsed.api_client or not parsed.funded_corpus or not 0 < parsed.api_port < 65536):
        parser.error('invalid external client binding for the funded endpoint')
    if parsed.service_port and (parsed.role is not None or parsed.api_client or not parsed.funded_corpus
                                or os.environ.get('TC_TERM_SERVICE') != '1' or not 0 < parsed.service_port < 65536):
        parser.error('service mode needs TC_TERM_SERVICE=1, a funded genesis and no prebuilt client')
    if parsed.api_reference and (not parsed.api_client or not parsed.api_reference.is_file()):
        parser.error('the API reference applies to an external client run')
    if (parsed.api_group != 1 or parsed.api_retry_ms or parsed.api_retries or parsed.api_wait_bootstrap) and not parsed.api_client:
        parser.error('API submission controls apply to an external client run')
    if parsed.api_client and (not 0 <= parsed.api_retry_ms < parsed.timeout * 1000 or parsed.api_retries < 0
                              or bool(parsed.api_retry_ms) != bool(parsed.api_retries)):
        parser.error('an API retry delay shorter than the timeout requires a positive retry count')
    return parsed


if __name__ == '__main__':
    parsed = parse_args()
    (run if parsed.role is None else endpoint)(parsed)
