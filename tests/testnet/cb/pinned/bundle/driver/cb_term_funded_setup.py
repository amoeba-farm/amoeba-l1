"""The funded validator's setup on the card (cb_term_funded_stream_gpu.py re-exports these).

Uploads, the range ring and its export layout (range_ring, ring_setup, ring_stats), the public range cap and the
arrival spares, the run manifest (manifest_rows), the no-disk vote authority, the validator's identity on the card
(identity) and the sink's committee roster (patch_sink_roster).
"""
import ctypes
import json
import os
import struct
import time

from gpu_fixture_driver import U32, U64


def upload(gpu, data):
    p = gpu.alloc(len(data))
    gpu.write(p, ctypes.c_char_p(data), len(data))
    return p


ARRIVAL_TRADE_STRIDE = 246  # 8 table bytes + 238 record bytes per fixed-layout TRADE request


def canonical_mixed_body(native, count):
    if not 0 < count <= 8192 or len(native) < 8 + 8 * count:
        return False
    if struct.unpack_from('<II', native) != (2, count):
        return False
    at = 8 + 8 * count
    for i in range(count):
        offset, = struct.unpack_from('<I', native, 8 + 4 * i)
        ordinal, = struct.unpack_from('<I', native, 8 + 4 * (count + i))
        if offset != at or ordinal != i or at + 4 > len(native):
            return False
        size, = struct.unpack_from('<I', native, at)
        if not 104 <= size <= 883:
            return False
        at += 4 + size
    return at == len(native)


MAX_FUNDED_RANGES = 2049


MAX_PUBLIC_RANGE_CAP = 8192


# The range ring (docs/runtime.md): TC_TERM_RANGE_RING=<R> reuses the
# term's R range slots, so a service term runs on indefinitely. Unset or 0: off, the fixed layout.
OPEN_COUNT = 0xf0000000     # live.count from init until tc_term_arrival_end cuts the term


def range_ring():
    """R from TC_TERM_RANGE_RING (0: off). The card refuses R above its build's MAX_RANGES."""
    text = os.environ.get('TC_TERM_RANGE_RING', '0') or '0'
    try:
        slots = int(text)
    except ValueError:
        raise ValueError('TC_TERM_RANGE_RING is a slot count R (14..2049) or 0') from None
    if slots and not 14 <= slots <= MAX_FUNDED_RANGES:  # 14: the card's floor, MAX_FLIGHT + 3
        raise ValueError('TC_TERM_RANGE_RING is a slot count R (14..2049) or 0')
    return slots


def ring_slot(k, slots):
    """The slot that holds range k: slot 0 is the bootstrap's for the whole term."""
    return k if k < slots else 1 + (k - 1) % (slots - 1)


def export_base(count, slots):
    """The range of row 0 of a ring-mode per-range readback over `count` ranges."""
    return count - (slots - 1) if count > slots - 1 else 0


def export_width(count, slots):
    """The rows a ring-mode per-range readback writes: W = min(count, R - 1)."""
    return min(count, slots - 1)


def ring_setup(gpu):
    """Turn the ring on for this endpoint (tc_term_range_ring) before any funded configuration. Returns R
    (0: off, nothing is called)."""
    slots = range_ring()
    if not slots:
        return 0
    if os.environ.get('TC_TERM_ARRIVAL_CLOSE', '0') != '1':
        raise ValueError('the range ring runs only in arrival close mode (TC_TERM_ARRIVAL_CLOSE=1)')
    out = upload(gpu, struct.pack('<2Q', 2 ** 64 - 1, 0))
    try:
        gpu.run('tc_term_range_ring', U32(slots), out)
    except RuntimeError as exc:
        if 'cuModuleGetFunction' in str(exc):
            raise RuntimeError('TC_TERM_RANGE_RING needs an ordering cubin built with -DTC_CB_TERM_RANGE_RING=1') from None
        raise
    status = U64()
    gpu.read(ctypes.byref(status), out, 8)
    gpu.free(out)
    if status.value:
        raise RuntimeError(f'the card refused the range ring of {slots} slots ({status.value:#x}): a build without '
                           'TC_CB_TERM_RANGE_RING, R above its MAX_RANGES, or configuration already begun')
    return slots


RING_STAT_NAMES = ('on', 'slots', 'retired', 'opened', 'recycled', 'full_turns', 'count', 'anchors', 'held_from',
                   'dropped', 'unsupported')


def ring_stats(gpu):
    """tc_term_range_ring_stats as a dict (RING_STAT_NAMES)."""
    out = gpu.alloc(8 * 16)
    gpu.clear(out, 0, 8 * 16)
    gpu.run('tc_term_range_ring_stats', out)
    words = (U64 * len(RING_STAT_NAMES))()
    gpu.read(words, out, ctypes.sizeof(words))
    stats = dict(zip(RING_STAT_NAMES, list(words), strict=True))
    try:  # the BUSY replies to datagrams the ring dropped (older cubins: absent)
        gpu.clear(out, 0, 8 * 16)
        gpu.run('tc_term_busy_stats', out)
        busy = (U64 * 3)()
        gpu.read(busy, out, ctypes.sizeof(busy))
        stats.update(busy_queued=busy[0], busy_sent=busy[1], busy_dropped=busy[2])
    except RuntimeError:
        pass
    gpu.free(out)
    return stats


def validate_public_range_cap(cap):
    if type(cap) is not int or not 1 <= cap <= MAX_PUBLIC_RANGE_CAP:
        raise ValueError('TC_TERM_PUBLIC_RANGE_CAP must be an integer in 1..8192')
    return cap


def arrival_spares():
    """Stage B (TC_TERM_ARRIVAL_CLOSE=1): spare range slots after the corpus's schedule. A range closed
    early leaves the rest of its configured width unused, so the stream needs more ranges than the
    schedule; spares use the public cap (8,192 for legacy manifests), and the run
    ends at the corpus's last position, not at the last spare (tc_term_arrival_end)."""
    if os.environ.get('TC_TERM_ARRIVAL_CLOSE', '0') != '1':
        return 0
    if range_ring():
        return range_ring() - 1      # the ring: the bootstrap and R - 1 spares, reused for every later range
    spares = int(os.environ.get('TC_TERM_ARRIVAL_SPARE_RANGES', '64'))
    if not 1 <= spares <= 1024:
        raise ValueError('TC_TERM_ARRIVAL_SPARE_RANGES is 1..1024')
    return spares


def manifest_rows(args, spares=True):
    spare_count = arrival_spares() if spares else 0
    # The range ring configures exactly R ranges, the bootstrap and R - 1 spares, whatever the corpus schedules:
    # the requests are placed by arrival, and the run ends at the schedule's end (manifest['ring_schedule_end'];
    # a service term: the bootstrap's, until the gateway sets its end).
    ring = spares and range_ring()
    if not 1 <= args.stream_ranges <= MAX_FUNDED_RANGES - (0 if ring else spare_count):
        raise ValueError('ranges and spares exceed the fixture limit of 2049 ranges')
    manifest = json.loads((args.funded_corpus / 'manifest.json').read_text())
    rows = [manifest['bootstrap'], *manifest['ranges'][:args.stream_ranges-1]]
    if len(rows) != args.stream_ranges or rows[0]['begin'] != 0:
        raise ValueError('funded stream must start with the grants at genesis')
    if ring:
        scheduled = getattr(args, 'ring_scheduled', args.stream_ranges)
        manifest['ring_schedule_end'] = ([manifest['bootstrap'], *manifest['ranges']][scheduled - 1])['end']
        rows = rows[:1]
    public = 'public_range_cap' in manifest
    if public:
        cap = manifest['public_range_cap']
    elif not manifest['ranges']:
        # A service term (genesis.py schedules no ranges: every range after the bootstrap is a spare or a ring slot):
        # its width is the run's TC_TERM_PUBLIC_RANGE_CAP (the production profile pins 4,096), which service.py puts in
        # every endpoint's environment alike. A corpus that schedules its ranges keeps 8,192 (its rows say so).
        try:
            cap = int(os.environ.get('TC_TERM_PUBLIC_RANGE_CAP', str(MAX_PUBLIC_RANGE_CAP)))
        except ValueError:
            raise ValueError('TC_TERM_PUBLIC_RANGE_CAP must be an integer in 1..8192') from None
    else:
        cap = MAX_PUBLIC_RANGE_CAP
    cap = validate_public_range_cap(cap)
    if public and not ring and (len(rows) < 2 or args.stream_ranges != 1 + len(manifest['ranges'])):
        raise ValueError('the full public funded descriptor table is required')
    end = 0
    for k, row in enumerate(rows):
        width = cap if k else MAX_PUBLIC_RANGE_CAP
        if row['begin'] != end or not end < row['end'] <= end + width or not 8 < row['bytes'] <= 2097152:
            raise ValueError('invalid funded range')
        if public and 0 < k < len(rows) - 1 and row['end'] - end != cap:
            raise ValueError('only the last public funded descriptor may be shorter than the cap')
        end = row['end']
    for _ in range(spare_count):
        rows.append(dict(file=None, begin=end, end=end + cap, bytes=8 + ARRIVAL_TRADE_STRIDE * cap,
                         root='ff' * 32, sha256=None, spare=True))
        end += cap
    return manifest, rows


def fresh_seed():
    """32 bytes of getrandom() written straight into a ctypes buffer (never a Python bytes object, which
    could not be erased), for one upload to the card; the caller zeroes it at once."""
    buffer = ctypes.create_string_buffer(32)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.getrandom.argtypes, libc.getrandom.restype = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint), ctypes.c_ssize_t
    if libc.getrandom(buffer, 32, 0) != 32:
        raise OSError(ctypes.get_errno(), 'getrandom')
    return buffer


def nodisk_mode(gpu):
    """TC_TERM_NODISK: the cubin's build mode (docs/runtime.md)."""
    out = gpu.alloc(48)
    gpu.clear(out, 0, 48)   # a cubin before the issued key writes five words: word 5 reads 0 (fresh key)
    try:
        gpu.run('tc_term_nodisk_mode', out)
    except RuntimeError as exc:
        if str(exc) == 'cuModuleGetFunction: CUDA error 500':
            raise RuntimeError('TC_TERM_NODISK=1 needs an ordering cubin built with -DTC_TERM_NODISK=1') from None
        raise
    mode = (U64 * 6)()
    gpu.read(mode, out, ctypes.sizeof(mode))
    return dict(nodisk=mode[0], reference_key=mode[1], test_build=mode[2], grant_bytes=mode[3], amnesia=mode[4],
                issued_key=mode[5])


def nodisk_authority(args, gpu, authority, mode):
    """Real no-disk build: make this validator's fast key on its card, publish its grant (public bytes:
    key, purposes, Falcon signature), and build the committee description from the four grants made at
    this start. The key never leaves the card; the 32-byte seed is erased on both sides."""
    from cb_term_bridge_process_gpu import atomic_json, wait_files
    role, directory, size = args.role, args.directory, mode['grant_bytes']
    # The grants end the configuration and come before its optional SLH and deprecation sections (runtime/genesis.cuh
    # description_sections), which the fresh grants keep: where they start is the configuration's length.
    manifest, _ = manifest_rows(args)
    version, markets = struct.unpack_from('<II', authority, 32)[0], struct.unpack_from('<I', authority, 72)[0]
    listed = 12 * markets + 24 if version == 3 else (12 if version == 2 else 4) * markets
    base = 76 + listed + len(manifest['collateral']) * 897 + 4 * (897 + 8)
    if base + 4 * size > len(authority):
        raise RuntimeError(f'the description ({len(authority)} bytes) is shorter than its configuration and four grants')
    tail = authority[base + 4 * size:]
    if role < 4:
        from validator_keys import load_secret
        with load_secret(args.funded_corpus, args.funded_keys, role, 'falcon') as secret:   # the Falcon root signs the grant
            falcon = gpu.alloc(secret.size)
            gpu.write(falcon, secret.pointer(), secret.size)
        seed = fresh_seed()
        seed_device = gpu.alloc(32)
        gpu.write(seed_device, seed, 32)
        ctypes.memset(seed, 0, 32)
        out = gpu.alloc(4 + size)
        gpu.run('tc_term_nodisk_fresh_grant', U32(role), upload(gpu, authority), U32(len(authority)),
                falcon, seed_device, out)
        gpu.clear(falcon, 0, 1281)
        result = (ctypes.c_ubyte * (4 + size))()
        gpu.read(result, out, len(result))
        if bytes(result[:4]) != bytes(4):
            raise RuntimeError(f'validator {role} could not make its fresh fast key and grant')
        atomic_json(directory / f'nodisk-grant-{role}.json', dict(grant=bytes(result[4:]).hex()))
    wait_files(directory, 'nodisk-grant-*.json', 4, time.monotonic() + args.timeout)
    grants = [bytes.fromhex(json.loads((directory / f'nodisk-grant-{v}.json').read_text())['grant']) for v in range(4)]
    return authority[:base] + b''.join(grants) + tail


def identity(args, gpu):
    role = args.role
    manifest, _ = manifest_rows(args)
    # The range ring comes before any funded configuration (the identity, the source, tc_term_stream_init).
    args.range_ring = ring_setup(gpu)
    market_id = int(os.environ.get('TC_TERM_MARKET_ID', '7'))
    if market_id != 7:
        mout = gpu.alloc(8)
        gpu.run('tc_term_set_market', U32(market_id), mout)
        gpu.free(mout)
    if manifest.get('chain_id'):
        # The chain this term's requests sign (docs/runtime.md): term 1's genesis id, for
        # the leader's own checks of request headers (edge admission); the sink names it at its opening.
        cout, chain = gpu.alloc(8), upload(gpu, bytes.fromhex(manifest['chain_id']))
        try:
            gpu.run('tc_term_set_chain', chain, cout)
        except RuntimeError as exc:
            if 'cuModuleGetFunction' not in str(exc):
                raise
        finally:
            gpu.free(chain)
            gpu.free(cout)
    # Phase 2.1: bind one shared Genesis<R> allocation across ordering + sink (when compiled with TC_CB_100K_SCALE).
    ginfo = gpu.alloc(16)
    try:
        gpu.run('tc_term_funded_bind_genesis', U64(0), U64(0), ginfo)
        need = U64()
        gpu.read(ctypes.byref(need), ginfo, 8)
        if need.value:
            gpu.shared_genesis = gpu.alloc(need.value)
            gpu.shared_genesis_bytes = need.value
            gpu.run('tc_term_funded_bind_genesis', gpu.shared_genesis, U64(need.value), ginfo)
            bound = U64()
            gpu.read(ctypes.byref(bound), ginfo, 8)
            if bound.value != 1:
                raise RuntimeError('ordering refused shared genesis binding')
    except RuntimeError as exc:
        if 'cuModuleGetFunction' not in str(exc):
            raise
    finally:
        gpu.free(ginfo)
    authority = (args.funded_corpus / 'authority.bin').read_bytes()
    key = U64(0)
    if os.environ.get('TC_TERM_NODISK') == '1':
        mode = nodisk_mode(gpu)
        # TC_TERM_NODISK_ISSUED_KEY (production): the fast key comes from the issued Falcon secret below, exactly as
        # without no-disk; the key holder issues it once per configuration (docs/runtime.md). Otherwise the stage-1
        # modes: a fresh key made here, or a TEST key-file key.
        if not mode['reference_key'] and not mode['issued_key']:
            # The fast key is made on the card at this start; no key file enters the identity check.
            authority = nodisk_authority(args, gpu, authority, mode)
            output = gpu.alloc(36)
            auth_ptr = upload(gpu, authority)
            gen_ptr = upload(gpu, bytes.fromhex(manifest['genesis']))
            gpu.run('tc_term_funded_identity', U32(role), auth_ptr, U32(len(authority)),
                    gen_ptr, U64(0), output)
            gpu.free(auth_ptr)
            gpu.free(gen_ptr)
            result = (ctypes.c_ubyte * 36)()
            gpu.read(result, output, len(result))
            gpu.free(output)
            status = int.from_bytes(bytes(result[:4]), 'little')
            if status == 2:
                raise RuntimeError(
                    f'fresh fast keys give this start genesis {bytes(result[4:]).hex()}; the corpus is signed for '
                    f'{manifest["genesis"]} (every request names its genesis): per-boot keys need traffic signed '
                    'for their own genesis')
            if status:
                raise RuntimeError(f'funded genesis or fresh key refused at {role}')
            return bytes(result[4:])
        if mode['reference_key'] and not mode['test_build']:
            raise RuntimeError('a key-file fast key with TC_TERM_NODISK is a TEST build only')
    if role < 4:
        # Only this validator's Falcon key enters this CUDA context: from its key holder (production: never on a disk,
        # validator_keys.py), or a TEST recipe key file. The host copy is erased once it is on the card; the card
        # derives the hot key from it and checks it against the genesis grant.
        from validator_keys import load_secret
        with load_secret(args.funded_corpus, args.funded_keys, role, 'falcon') as secret:
            key = gpu.alloc(secret.size)
            gpu.write(key, secret.pointer(), secret.size)
    output = gpu.alloc(36)
    auth_ptr = upload(gpu, authority)
    gen_ptr = upload(gpu, bytes.fromhex(manifest['genesis']))
    gpu.run('tc_term_funded_identity', U32(role), auth_ptr, U32(len(authority)),
            gen_ptr, key, output)
    gpu.free(auth_ptr)
    gpu.free(gen_ptr)
    if role < 4:
        gpu.clear(key, 0, 1281)
        gpu.free(key)
    result = (ctypes.c_ubyte * 36)()
    gpu.read(result, output, len(result))
    gpu.free(output)
    if bytes(result[:4]) != bytes(4):
        status = int.from_bytes(bytes(result[:4]), 'little')
        roots = len(manifest.get('collateral') or ())
        why = {3: f'its description ({len(authority)} bytes, {roots} roots by the manifest) is not one this ordering '
                  'cubin takes: its TC_TRAFFIC_ROOTS root keys (a production bundle: 100,000; --accounts must match), '
                  'the committee, four grants, then an optional SLH and deprecation section',
               4: 'its configuration or hot-key grants do not check',
               5: 'its genesis id is not the one the corpus manifest names'}.get(status, 'the local key or the authority')
        raise RuntimeError(f'funded canonical genesis or local key refused at {role}: {why}')
    roster = os.environ.get('TC_TERM_TEST_ROSTER')  # TEST ONLY: "w0,w1,w2,w3" (section 14(c))
    if roster:
        weights = [int(w) for w in roster.split(',')]
        if len(weights) != 4 or os.environ.get('TC_TERM_NODISK') != '1':
            raise ValueError('TC_TERM_TEST_ROSTER is four weights on a no-disk TEST build')
        out = gpu.alloc(48)
        gpu.run('tc_term_nodisk_test_roster', upload(gpu, struct.pack('<4Q', *weights)), out)
        layout = (U64 * 6)()
        gpu.read(layout, out, ctypes.sizeof(layout))
        if layout[0] != 1:
            raise RuntimeError('the GPU refused the TEST roster (TEST build?)')
        args.test_roster = dict(weights=weights, total=sum(weights), quorum=layout[5], weights_at=layout[1],
                                total_at=layout[2], quorum_at=layout[3], committee_bytes=layout[4])
    return bytes(result[4:])


def patch_sink_roster(sink, roster, cubin):
    """TEST ONLY (TC_TERM_TEST_ROSTER): give the execution module's copy of the committee the same weights.
    pinned/sink is not edited: its committee is a module global (the same Committee<4> layout), found by
    its symbol in the cubin and written once after tc_live_sink_init, before anything is executed."""
    name = sink_committee_symbol(cubin)
    pointer, size = U64(), ctypes.c_size_t()
    sink.api('cuModuleGetGlobal_v2', ctypes.POINTER(U64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
             ctypes.c_char_p)(ctypes.byref(pointer), ctypes.byref(size), sink.module, name)
    if size.value != roster['committee_bytes'] or roster['total_at'] != roster['weights_at'] + 32 or \
            roster['quorum_at'] != roster['total_at'] + 8:
        raise RuntimeError('the execution module committee layout differs')
    data = struct.pack('<6Q', *roster['weights'], roster['total'], roster['quorum'])
    sink.write(U64(pointer.value + roster['weights_at']), ctypes.c_char_p(data), len(data))
    check = ctypes.create_string_buffer(len(data))
    sink.read(check, U64(pointer.value + roster['weights_at']), len(data))
    if check.raw != data:
        raise RuntimeError('the execution module roster did not take')


def sink_committee_symbol(cubin):
    """The mangled name of the sink's `committee` global, read from the cubin's ELF symbol table."""
    raw = open(cubin, 'rb').read()
    if raw[:4] != b'\x7fELF' or raw[4] != 2:
        raise RuntimeError('execution cubin is not a 64-bit ELF')
    shoff, = struct.unpack_from('<Q', raw, 0x28)
    shentsize, shnum = struct.unpack_from('<HH', raw, 0x3a)
    sections = [struct.unpack_from('<IIQQQQIIQQ', raw, shoff + i * shentsize) for i in range(shnum)]
    for sec in sections:
        if sec[1] != 2:  # SHT_SYMTAB
            continue
        strtab = sections[sec[6]]
        names = raw[strtab[4]:strtab[4] + strtab[5]]
        for at in range(sec[4], sec[4] + sec[5], sec[9]):
            name_at, = struct.unpack_from('<I', raw, at)
            name = names[name_at:names.index(b'\0', name_at)]
            if name.endswith(b'9committeeE') and b'core_b_live_sink' in name:
                return name
    raise RuntimeError('execution cubin has no committee symbol')
