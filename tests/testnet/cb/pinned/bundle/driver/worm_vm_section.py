"""Worm VM v2's carried bank (Slice 3, recovery; docs/worm.md "Slice 3
(recovery)"): the v2 section a market whose bank was opened carries across a checkpoint and a term, in plain Python.
The mirror of crates/tensor-gpu/kernels/worm_vm/coreb/carry.cuh (put_section, install_section) and bank.cuh
put_manifest (the carried form), byte for byte; tests/testnet/cb/service/test_worm_vm_carry.py checks it against the
headers (scripts/worm_vm_carry_check.sh --emit).

Where the section goes:
- the state export (service_state.py): last, after every other word (the authority's, the record, the credit line,
  the oracle totals, a transfer section), found from the end by its trailer; absent while the bank was never opened,
  so an export of a market without the VM (or with it compiled in and never opened) is what it was;
- a checkpoint: the host lays it out of the raw snapshot (checkpoint_export.vm_section) and the blob records the driver
  read from the sink's arena (worm_vm_host.fetch_blobs: raw-{v}.wormvm.z);
- the next term's opening: `worm_vm` (hex) in the opening and its manifest; the driver's carried words put it right
  after the sessions (cb_live_term_openings.carried_opening), the sink installs it (open_carried) and its opening
  digest binds it last (opening_binding: genesis.opening_hash and service_state.opening_hash_of_export mirror it).

The section (little-endian, 8-byte aligned, the canonical offsets only):
  0   "WVMBANK1"  u32 version 1  u32 header bytes 128  u64 section bytes
  24  u32 market  u32 blobs  32 head[32] (manifest_head: the manifest's 2,048-byte chunks hashed, then their digests)
  64  u64 manifest offset 128, u64 its bytes; u64 words offset, u64 32; u64 blobs offset, u64 their bytes
  112 u32 registry entries  u32 active  u64 0
  128 the carried manifest (manifest.rs, staged parts and the open tick group left out), zero-padded to 8
  ..  the words: u64 max_tick_compute_units, u64 the mark's oracle position, u32 initial_margin_bps, u32 0, u64 0
  ..  the blobs once per (kind, hash), ascending: u32 kind (1 code, 2 weights) u32 length hash[32] bytes, padded to 8
  end u64 section bytes, "WVMBEND1"
Not carried (term-local): staged upload parts (clients restage) and the open tick group (an opening's first row is never
a slot row, so it ends the group anyway). Code and weights offsets, the state arena and the staging table are each
node's own: the sink's installer rebuilds them, never reloading an offset or pointer from the copy.
"""
import hashlib
import struct

MAGIC, END = b'WVMBANK1', b'WVMBEND1'
VERSION, HEAD, WORDS, TRAILER, BLOB_HEAD = 1, 128, 32, 16, 40
BLOB_CODE, BLOB_WEIGHTS = 1, 2
MANIFEST_MAGIC = b'WVMMAN02'
MANIFEST_DOMAIN = b'amoeba/tensor/worm-manifest/v3'
MANIFEST_CHUNK_DOMAIN, MANIFEST_CHUNK = b'amoeba/tensor/worm-manifest-chunk/v3', 2048
CODE_DOMAIN, WEIGHTS_DOMAIN = b'amoeba/tensor/worm-code/v2', b'amoeba/tensor/worm-weights/v2'
STATE_DOMAIN, ROOT_DOMAIN = b'amoeba/tensor/worm-state/v2', b'amoeba/tensor/worm-root/v2'
OPEN_DOMAIN = b'amoeba/tensor/worm-vm-open/v2'.ljust(32, b'\0')   # term_end::opening_digest's pad_domain
WORM_FOLD_DOMAIN = b'amoeba/tensor/auth-worm/v2'.ljust(32, b'\0')  # auth.cuh seal's fold while a worm is active
CHAIN_AT = 16              # the manifest's chain field (after its magic, version and market)
FIXED = 312                # the manifest's bytes before its funds
HEADER_BYTES = 152         # a worm header (spec section 2)
ENTRY_FIXED = HEADER_BYTES + 4 + 4 + 8 + 16 + 4 + 4   # a registry entry before its ownership index
ORDER_BYTES, FUND_BYTES, ALLOC_BYTES = 24, 32, 8
# The sink's capacities (coreb common.cuh; the pinned sink's auth.cuh sets TC_WORM_VM_BOOK and STATE_BYTES only).
WORMS, OWNERS, ALLOCS, WORM_ORDERS, MAX_PAYLOAD, CO_TOP = 80, 256, 256, 64, 262144, 1023
TIER_IMAGE = {1: 32768, 2: 262144}
TIER_STATE = {1: 4096, 2: 16384}
# install_section's reasons (carry.cuh); the sink's opening refuses with 100 + one of them.
REASONS = {1: 'length', 2: 'magic', 3: 'version', 4: 'layout', 5: 'market', 6: 'head', 7: 'manifest', 8: 'funds',
           9: 'allocations', 10: 'registry entries', 11: 'ownership index', 12: 'staged parts or an open group',
           13: 'words', 14: 'blobs', 15: 'blob hash', 16: 'code', 17: 'arena', 18: 'mapping', 19: 're-head',
           20: "the owners' bridged AMBA"}
OWNERS = 256    # coreb OWNERS: the funds and bridged-AMBA tables' capacity


class Refused(ValueError):
    """A section no installer takes; `reason` is carry.cuh's (REASONS)."""

    def __init__(self, reason, detail=''):
        super().__init__(f'v2 section refused: {REASONS.get(reason, reason)}' + (f' ({detail})' if detail else ''))
        self.reason = reason


def _sha(data):
    return hashlib.sha256(data).digest()


def align8(n):
    return (n + 7) & ~7


def code_hash(code):
    return _sha(CODE_DOMAIN + code)


def weights_hash(weights):
    return _sha(WEIGHTS_DOMAIN + weights)


def manifest_head(manifest, chain=None):
    """The manifest's head (manifest.rs head_of, bank.cuh): sha256(MANIFEST_DOMAIN || each 2,048-byte chunk's
    sha256(MANIFEST_CHUNK_DOMAIN || chunk) || u64 its length), with `chain` (32 bytes) in the manifest's chain field when
    given. In chunks so that a tick's grid hashes them side by side (9 December card run)."""
    if chain is not None:
        if len(chain) != 32:
            raise ValueError('a chain id is 32 bytes')
        manifest = manifest[:CHAIN_AT] + bytes(chain) + manifest[CHAIN_AT + 32:]
    digests = b''.join(_sha(MANIFEST_CHUNK_DOMAIN + manifest[at:at + MANIFEST_CHUNK])
                       for at in range(0, len(manifest), MANIFEST_CHUNK))
    return _sha(MANIFEST_DOMAIN + digests + struct.pack('<Q', len(manifest)))


# ---- the manifest (manifest.rs), its carried form ----
def parse_manifest(raw, market=None, executed=None, live=False):
    """The carried manifest's fields as a dict (every list in its order), with read_manifest's checks: raises Refused
    with carry.cuh's reason. `market`, `executed`: when given, the market it must name and the position no ownership
    entry may pass. `live`: the bank's live manifest (put_manifest, not carried), whose staged parts' request ids are
    read into 'staged' (the unified engine root binds the live head: unified_worm_fuzz.py)."""
    r = _Reader(raw)
    if r.take(8) != MANIFEST_MAGIC or r.u32() != 1:
        raise Refused(7, 'magic or version')
    m = dict(market=r.u32(), chain=r.take(32), last_tick=r.u64(), last_time_ms=r.u64(), epoch=r.u64())
    if market is not None and m['market'] != market:
        raise Refused(7, f'market {m["market"]}, not {market}')
    m['params'] = dict(min_slot_stake=r.u64(), notional_per_amba=r.u64(), levels_base=r.u32(), levels_step=r.u32(),
                       levels_max=r.u32(), fault_limit=r.u32(), epoch_ms=r.u64())
    if not m['params']['min_slot_stake'] or not m['params']['epoch_ms']:
        raise Refused(7, 'stake rules without a slot minimum or an epoch')
    mark, present, zero8, zero32 = r.u16(), r.u8(), r.u8(), r.u32()
    if zero8 or zero32 or present > 1 or (not present and mark) or mark > CO_TOP:
        raise Refused(7, 'mark')
    m['mark'] = mark if present else None
    m['tape'] = [r.take(24) for _ in range(8)]
    funds = []
    for _ in range(_count(r, OWNERS, 8)):
        owner, zero, available, unstaking, unlock = r.u32(), r.u32(), r.u64(), r.u64(), r.u64()
        if zero or (funds and owner <= funds[-1]['owner']):
            raise Refused(8)
        funds.append(dict(owner=owner, available=available, unstaking=unstaking, unlock_epoch=unlock))
    m['funds'] = funds
    allocs = []
    for _ in range(_count(r, ALLOCS, 9)):
        sub, owner = r.u32(), r.u32()
        if sub == owner or (allocs and sub <= allocs[-1][0]):
            raise Refused(9)
        allocs.append((sub, owner))
    m['allocations'] = allocs
    owner_of = dict(allocs)
    worms, bound = [], set()
    for _ in range(_count(r, WORMS, 10)):
        header = r.take(HEADER_BYTES)
        w = dict(header=header, **header_fields(header), owner=r.u32(), sub_account=r.u32(), basis_lots=_s64(r.u64()))
        lo, hi = r.u64(), r.u64()
        w['basis_cost'] = _s128(lo | hi << 64)
        w['faults'] = r.u32()
        tier = w['tier']
        if ((worms and w['worm_id'] <= worms[-1]['worm_id']) or w['active'] > 1 or tier not in TIER_IMAGE or
                any(header[144:152]) or w['max_drawdown_bps'] > 10000 or not w['code_len'] or w['code_len'] % 8 or
                w['code_len'] + w['weights_len'] > TIER_IMAGE[tier] or w['state_len'] > TIER_STATE[tier] or
                owner_of.get(w['sub_account']) != w['owner'] or w['sub_account'] in bound):
            raise Refused(10, f'worm {w["worm_id"]}')
        bound.add(w['sub_account'])
        orders = []
        for _ in range(_count(r, WORM_ORDERS, 11)):
            o = dict(client=r.u32(), side=r.u8(), flags=r.u8(), tick=r.u16(), position=r.u64(), remaining=r.u32())
            if (r.u32() or o['side'] > 1 or o['tick'] > CO_TOP or not o['position'] or
                    (executed is not None and o['position'] > executed) or
                    (orders and o['client'] <= orders[-1]['client'])):
                raise Refused(11, f'worm {w["worm_id"]}')
            orders.append(o)
        w['orders'] = orders
        if r.u32() != w['state_len']:
            raise Refused(10, 'state length')
        w['state'] = r.take(w['state_len'])
        worms.append(w)
    m['worms'] = worms
    if live:
        m['staged'] = [r.take(32) for _ in range(r.u32())]
    elif r.u32():                                 # the carried form holds no staged part
        raise Refused(12)
    # The owners' bridged AMBA (docs/worm.md), in the first of the two words that were
    # reserved: none is 05d36d1c9's bytes.
    amba = []
    try:                                          # carry.cuh: a read past the bytes here is X_AMBA too
        n = r.u32()
        if n > OWNERS:
            raise Refused(20)
        for _ in range(n):
            owner, zero, received, sent = r.u32(), r.u32(), r.u64(), r.u64()
            if zero or (amba and owner <= amba[-1]['owner']):
                raise Refused(20)
            amba.append(dict(owner=owner, received=received, sent=sent))
    except Refused as e:
        if e.reason == 7:
            raise Refused(20, 'short') from None
        raise
    m['amba'] = amba
    if r.u32():
        raise Refused(12)
    if r.at != len(raw):
        raise Refused(7, 'bytes after the manifest')
    return m


def encode_manifest(m):
    """parse_manifest's dict back to its bytes (bank.cuh put_manifest, carried form)."""
    p = m['params']
    out = bytearray(MANIFEST_MAGIC + struct.pack('<II', 1, m['market']) + m['chain'] +
                    struct.pack('<3Q', m['last_tick'], m['last_time_ms'], m['epoch']) +
                    struct.pack('<QQIIIIQ', p['min_slot_stake'], p['notional_per_amba'], p['levels_base'],
                                p['levels_step'], p['levels_max'], p['fault_limit'], p['epoch_ms']) +
                    struct.pack('<HBBI', m['mark'] or 0, int(m['mark'] is not None), 0, 0))
    for t in m['tape']:
        out += t
    out += struct.pack('<I', len(m['funds']))
    for f in m['funds']:
        out += struct.pack('<IIQQQ', f['owner'], 0, f['available'], f['unstaking'], f['unlock_epoch'])
    out += struct.pack('<I', len(m['allocations']))
    for sub, owner in m['allocations']:
        out += struct.pack('<II', sub, owner)
    out += struct.pack('<I', len(m['worms']))
    for w in m['worms']:
        cost = w['basis_cost'] & (1 << 128) - 1
        out += w['header'] + struct.pack('<IIqQQII', w['owner'], w['sub_account'], w['basis_lots'],
                                         cost & (1 << 64) - 1, cost >> 64, w['faults'], len(w['orders']))
        for o in w['orders']:
            out += struct.pack('<IBBHQII', o['client'], o['side'], o['flags'], o['tick'], o['position'],
                               o['remaining'], 0)
        out += struct.pack('<I', len(w['state'])) + w['state']
    out += struct.pack('<I', 0)                  # no staged part
    amba = m.get('amba', [])
    out += struct.pack('<I', len(amba))
    for a in amba:
        out += struct.pack('<IIQQ', a['owner'], 0, a['received'], a['sent'])
    out += struct.pack('<I', 0)
    return bytes(out)


def live_manifest(carried, staged=()):
    """The bank's live manifest (bank.cuh put_manifest, not carried) from its carried form's bytes and the staged parts'
    ids (32 bytes each, ascending: the staging table's order): the carried form with the staged count and ids where it
    holds a zero count (the one difference between the two forms). The unified engine root binds its head
    (commitment/unified.cuh engine_worm_fold; checkpoint_export.state_roots)."""
    staged = [bytes(x) for x in staged]
    if any(len(x) != 32 for x in staged) or staged != sorted(staged) or len(set(staged)) != len(staged):
        raise ValueError('staged part ids are 32 bytes each, ascending, each once')
    parse_manifest(carried)                       # a carried manifest (its staged count zero)
    at = _staged_at(carried)
    return carried[:at] + struct.pack('<I', len(staged)) + b''.join(staged) + carried[at + 4:]


def _staged_at(raw):
    """The byte offset of a carried manifest's staged count (after its registry entries)."""
    r = _Reader(raw)
    r.take(8 + 4 + 4 + 32 + 24 + 8 + 8 + 4 + 4 + 4 + 4 + 8 + 2 + 1 + 1 + 4 + 8 * 24)
    r.take(32 * r.u32())                          # the funds
    r.take(8 * r.u32())                           # the allocations
    for _ in range(r.u32()):                      # the registry
        r.take(HEADER_BYTES + 4 + 4 + 8 + 16 + 4)
        r.take(24 * r.u32())
        r.take(r.u32())
    return r.at


def header_fields(header):
    """A worm header's fields (spec section 2: the 152 bytes, coreb header_bytes)."""
    (worm_id, staked, notional, drawdown, tier, active, code_len, weights_len, state_len,
     peak) = (struct.unpack_from('<Q', header, 0)[0], struct.unpack_from('<Q', header, 40)[0],
              struct.unpack_from('<Q', header, 112)[0], *struct.unpack_from('<HBBIIIq', header, 120))
    return dict(worm_id=worm_id, owner_account=header[8:40], staked_amba=staked, bytecode_hash=header[48:80],
                weights_hash=header[80:112], max_position_notional=notional, max_drawdown_bps=drawdown, tier=tier,
                active=active, code_len=code_len, weights_len=weights_len, state_len=state_len, peak_equity=peak)


def subroot(manifest):
    """The active subroot (bank.cuh subroot_of; spec section 8) of a parsed manifest: its active entries' leaves
    sha256(STATE_DOMAIN || header || state), paired with ROOT_DOMAIN tag 1 (the odd last node with itself), then
    sha256(ROOT_DOMAIN || 2 || count u64 || top, or 32 zeros for none)."""
    nodes = [_sha(STATE_DOMAIN + w['header'] + w['state']) for w in manifest['worms'] if w['active'] == 1]
    count, k = len(nodes), len(nodes)
    while k > 1:
        nodes = [_sha(ROOT_DOMAIN + b'\x01' + nodes[2 * j] + nodes[min(2 * j + 1, k - 1)]) for j in range((k + 1) // 2)]
        k = len(nodes)
    return _sha(ROOT_DOMAIN + b'\x02' + struct.pack('<Q', count) + (nodes[0] if count else bytes(32)))


def active_count(manifest):
    return sum(1 for w in manifest['worms'] if w['active'] == 1)


# ---- the section ----
def encode(manifest, words, blobs):
    """The section from the carried manifest's bytes, the words {units, mark_n, margin_bps} and the blobs {(kind,
    hash): bytes} (exactly the ones its registry references). put_section's bytes."""
    m = parse_manifest(manifest)
    refs = blob_refs(m)
    if set(refs) != set(blobs):
        raise ValueError('the blobs are not exactly the ones the registry references')
    for (kind, digest), length in refs.items():
        data = blobs[(kind, digest)]
        if len(data) != length or (code_hash if kind == BLOB_CODE else weights_hash)(data) != digest:
            raise ValueError(f'blob {kind}/{digest.hex()[:16]} is not the registry\'s')
    body = b''.join(struct.pack('<II', kind, len(blobs[(kind, digest)])) + digest + blobs[(kind, digest)] +
                    bytes(align8(BLOB_HEAD + len(blobs[(kind, digest)])) - BLOB_HEAD - len(blobs[(kind, digest)]))
                    for kind, digest in sorted(blobs))
    moff, mlen = HEAD, len(manifest)
    woff = moff + align8(mlen)
    boff = woff + WORDS
    total = boff + len(body) + TRAILER
    out = (MAGIC + struct.pack('<IIQII', VERSION, HEAD, total, m['market'], len(blobs)) + manifest_head(manifest) +
           struct.pack('<6Q', moff, mlen, woff, WORDS, boff, len(body)) +
           struct.pack('<IIQ', len(m['worms']), active_count(m), 0) + manifest + bytes(align8(mlen) - mlen) +
           struct.pack('<QQIIQ', int(words['units']), int(words['mark_n']), int(words['margin_bps']), 0, 0) + body +
           struct.pack('<Q', total) + END)
    assert len(out) == total
    return out


def blob_refs(manifest):
    """{(kind, hash): length} of the blobs a parsed manifest's registry references (code and weights of each entry).
    Raises Refused (14) when two entries name one hash with different lengths."""
    refs = {}
    for w in manifest['worms']:
        for key, length in (((BLOB_CODE, w['bytecode_hash']), w['code_len']),
                            ((BLOB_WEIGHTS, w['weights_hash']), w['weights_len'])):
            if refs.setdefault(key, length) != length:
                raise Refused(14, 'one hash, two lengths')
    return refs


def decode(section, market=None, executed=None):
    """A section's parts, with every check install_section makes but the static code check and this node's arena
    (the card's): {head, manifest (bytes), parsed (parse_manifest's dict), words {units, mark_n, margin_bps}, blobs
    {(kind, hash): bytes}, bytes}. Raises Refused with carry.cuh's reason."""
    n = len(section)
    if n < HEAD + WORDS + TRAILER or n % 8:
        raise Refused(1)
    if section[:8] != MAGIC:
        raise Refused(2)
    version, head_bytes, length, sec_market, nblobs = struct.unpack_from('<IIQII', section, 8)
    if (version, head_bytes) != (VERSION, HEAD):
        raise Refused(3)
    if length != n or struct.unpack_from('<Q', section, n - 16)[0] != n or section[n - 8:] != END:
        raise Refused(1)
    if market is not None and sec_market != market:
        raise Refused(5)
    moff, mlen, woff, wlen, boff, blen = struct.unpack_from('<6Q', section, 64)
    if (moff != HEAD or mlen > n or woff != moff + align8(mlen) or wlen != WORDS or boff != woff + WORDS or blen > n or
            boff + blen + TRAILER != n or struct.unpack_from('<Q', section, 120)[0] or any(section[moff + mlen:woff]) or
            nblobs > 2 * WORMS):
        raise Refused(4)
    head = section[32:64]
    manifest = section[moff:moff + mlen]
    if manifest_head(manifest) != head:
        raise Refused(6)
    parsed = parse_manifest(manifest, sec_market, executed)
    if parsed['market'] != sec_market:
        raise Refused(7, 'market')
    if struct.unpack_from('<II', section, 112) != (len(parsed['worms']), active_count(parsed)):
        raise Refused(4, 'registry counts')
    units, mark_n, margin, zero32, zero64 = struct.unpack_from('<QQIIQ', section, woff)
    if not 0 < margin <= 10000 or zero32 or zero64:
        raise Refused(13)
    blobs, at, last = {}, boff, None
    for _ in range(nblobs):
        if boff + blen - at < BLOB_HEAD:
            raise Refused(14)
        kind, size = struct.unpack_from('<II', section, at)
        digest = section[at + 8:at + 40]
        span = align8(BLOB_HEAD + size)
        if (kind not in (BLOB_CODE, BLOB_WEIGHTS) or size > MAX_PAYLOAD or span > boff + blen - at or
                (last is not None and (kind, digest) <= last) or any(section[at + BLOB_HEAD + size:at + span])):
            raise Refused(14)
        data = section[at + BLOB_HEAD:at + BLOB_HEAD + size]
        if (code_hash if kind == BLOB_CODE else weights_hash)(data) != digest:
            raise Refused(15)
        blobs[(kind, digest)] = data
        last = (kind, digest)
        at += span
    if at != boff + blen:
        raise Refused(14)
    refs = blob_refs(parsed)
    for key, length in refs.items():
        if key not in blobs or len(blobs[key]) != length:
            raise Refused(18)
    if set(blobs) != set(refs):
        raise Refused(14, 'a blob no entry uses')
    return dict(head=head, manifest=manifest, parsed=parsed, words=dict(units=units, mark_n=mark_n, margin_bps=margin),
                blobs=blobs, bytes=n)


def opening_binding(section, chain):
    """What the opening hash takes last for a carried bank (term_end::opening_digest): OPEN_DOMAIN || the carried
    manifest's head with `chain` (the opening's chain field, 32 bytes: zeros for a chain's first term) in its chain
    field || units u64 || mark_n u64 || margin_bps u32."""
    d = decode(section)
    return (OPEN_DOMAIN + manifest_head(d['manifest'], chain) +
            struct.pack('<QQI', d['words']['units'], d['words']['mark_n'], d['words']['margin_bps']))


def split(raw):
    """(the export's words without its v2 section, the section) of a state export's bytes; (raw, b'') without one.
    The section is last and found by its trailer (its length, then "WVMBEND1") and its magic at that length back."""
    n = len(raw)
    if n < HEAD + WORDS + TRAILER or raw[n - 8:] != END:
        return raw, b''
    length = struct.unpack_from('<Q', raw, n - 16)[0]
    if length % 8 or length > n or length < HEAD + WORDS + TRAILER or raw[n - length:n - length + 8] != MAGIC or \
            struct.unpack_from('<Q', raw, n - length + 16)[0] != length:
        raise ValueError('a state export ends with a v2 section trailer but holds no section')
    return raw[:n - length], raw[n - length:]


def blob_records(blobs):
    """The section's blob part ({(kind, hash): bytes}, ascending): what the driver writes beside a raw checkpoint
    (raw-{v}.wormvm.z) and records_of reads back."""
    return b''.join(struct.pack('<II', kind, len(data)) + digest + data + bytes(align8(BLOB_HEAD + len(data)) -
                                                                                 BLOB_HEAD - len(data))
                    for (kind, digest), data in sorted(blobs.items()))


def records_of(blob):
    """blob_records' bytes back to {(kind, hash): bytes}, each checked against its hash (ValueError otherwise)."""
    out, at = {}, 0
    while at < len(blob):
        if len(blob) - at < BLOB_HEAD:
            raise ValueError('the blob records are not whole')
        kind, size = struct.unpack_from('<II', blob, at)
        digest, data = bytes(blob[at + 8:at + 40]), bytes(blob[at + BLOB_HEAD:at + BLOB_HEAD + size])
        if kind not in (BLOB_CODE, BLOB_WEIGHTS) or len(data) != size or \
                (code_hash if kind == BLOB_CODE else weights_hash)(data) != digest:
            raise ValueError('a blob record is not its hash\'s bytes')
        out[(kind, digest)] = data
        at += align8(BLOB_HEAD + size)
    return out


# ---- helpers ----
class _Reader:
    def __init__(self, raw):
        self.raw, self.at = bytes(raw), 0

    def take(self, n):
        if n > len(self.raw) - self.at:
            raise Refused(7, 'short')
        out = self.raw[self.at:self.at + n]
        self.at += n
        return out

    def u8(self):
        return self.take(1)[0]

    def u16(self):
        return struct.unpack('<H', self.take(2))[0]

    def u32(self):
        return struct.unpack('<I', self.take(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.take(8))[0]


def _count(r, cap, reason):
    n = r.u32()
    if n > cap:
        raise Refused(reason, f'{n} past {cap}')
    return n


def _s64(v):
    return v - (1 << 64) if v >> 63 else v


def _s128(v):
    return v - (1 << 128) if v >> 127 else v
