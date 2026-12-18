"""Service mode (docs/runtime.md): each
validator's term-end state export, and the comparison of the four validators' results at a term's end.

Plain Python (json, hashlib, struct): the driver, the gateway (service/service.py) and the stand-in chain
(service/fake_chain.py) all import it, so it loads nothing from the card.

Files in a run directory, for each validator v in 0..3 (written by cb_live_term_gpu.Live.stats on a clean
finish in service mode):
- state-{v}.bin: the sink's committed state as little-endian u64 words. First the market (tc_live_sink_book,
  core_b_live_sink.cu): [executed, total_collateral, live, ok], then one row per market account
  (market_accounts(roots) rows) [net_lots (two's complement), collateral, sent, received], then each resting
  order [side*1024+tick, position, account, remaining] in book order (side 0 then 1, ticks ascending, time
  priority within a tick): the layout of traffic/oracle.py Book.state_words(). Then the authority
  (tc_live_sink_authority; docs/state-commitments.md): [roots R, sessions C], R root
  cursors [next, exhausted, revoked], C sessions in slot order [account | active << 32 | mark << 40 | way << 48, id,
  granted_at, key (4 words, its bytes little-endian), nonce top, nonce used], a Falcon session's (mark SCHEME_FALCON,
  way 0 or 1: the way of the card's key table its key is in; docs/
  keys-and-identity.md, "Sessions") followed by its 897-byte key in FALCON_KEY_WORDS words (an
  Ed25519 session's mark is 0: its words are what they were), then K and the K slots whose root the term moved (an
  OPEN of a keyless slot, an OPEN_PAIR, a ROOT_CHANGE: docs/keys-and-identity.md) [account | flags << 32,
  the 897-byte Falcon key in 113 words, then when flags bit 0 is set its SLH-DSA half in 4 words; flags bit 1: a
  ROOT_CHANGE; an OPEN's entry has no flag, as before], then the state's opened root (4
  words: commitment_v2_model.opened_root of the term's OPENs in the order they applied, the part of the state root
  that binds them; zero for none), then (format v4) the market's settlement record, SETTLE_WORDS words [phase,
  source, n, value, k, s] (settle.cuh Record: all zero while Open; Closed sets phase 1 and n; Final phase 2 and every
  field): what the closed and final roots bind beside the state. The next term's sink opens from all of it (the opened
  keys go into its genesis authority as roots; a Closed or Final market opens Closed or Final with its record, so a
  second close or settle is refused and trades are MARKET_CLOSED). A format v3 export (written before the record was
  carried) has no record words and is read as an Open market. A TC_CREDIT sink's export (format v5; staked AMBA backs
  the house maker, docs/markets.md) ends with the market's credit line, CREDIT_WORDS words
  [credit_owner (CREDIT_NONE 0xFFFFFFFF: none), credit_limit, short_d, short_r]; the next term's opening carries them
  right after its faucet flag. A TC_ORACLE_CASH sink's export (format v6; users' own USDC pays oracle bonds,
  docs/oracle.md; the switch requires TC_CREDIT) ends with the credit line and then the
  market's two oracle totals, ORACLE_WORDS words [oracle_in, oracle_out] (oracle_out <= oracle_in); the next term's
  opening carries them right after the credit line.
  A TC_WORM_VM sink's export whose market opened its v2 bank ends, after all of that (a transfer section too), with the
  bank's v2 section (worm_vm_section.py; Slice 3, recovery): the carried manifest, the market's v2 words and every
  blob its registry names, found from the end by its trailer ("WVMBEND1"); the next term's opening carries it
  (`worm_vm`, hex) and binds it last. A market without the VM, or with it compiled in and never opened, exports as
  before (no section), whatever its format.
- state-{v}.json: FORMAT, validator, genesis, market, accounts (rows), live, roots, sessions, words, sha256 (of
  the .bin), market_sha256 (of its market words: live_cbx terminal_market_words_sha256), and the last executed
  range's position, node and state_root; with a v2 section, wormVm {head, bytes, worms, active}.

A term that does not end cleanly (an endpoint crashed or failed, the term-end timeout, a gateway restart: SIGTERM)
still leaves each surviving validator's committed state (docs/runtime.md): the validator stops (the leader closes its
placement), executes what it has committed, then exports the
state after its last executed range, the same words, with `stop` (why) and `ranges` (ranges executed) added to the
header (cb_live_term_gpu.Live.stop_export). A validator that executed no range writes only state-{v}.json with
`ranges` 0, `position` 0 and `executed` the term's opening position (write_unexecuted). recovery_verdict picks the
chain's state from these: the highest position at which validators holding a consensus quorum by weight exported
identical states. No range past it can have been certified (a certificate needs a quorum of validators that executed
it), so nothing a client was told is lost; with no such quorum the market halts (service.py).
"""
import hashlib
import json
import os
from pathlib import Path
import struct

from commitment_v2_model import market_accounts, market_orders  # noqa: F401  (the card's account rows, book slots)

FORMAT = 'amoeba-service-state/v4'
FORMAT_V3 = 'amoeba-service-state/v3'          # no settlement record (read as Open)
FORMAT_V5 = 'amoeba-service-state/v5'          # a TC_CREDIT sink's: v4 and the credit line's words
FORMAT_V6 = 'amoeba-service-state/v6'          # a TC_ORACLE_CASH sink's: v5 and the oracle's two totals
FORMAT_V7 = 'amoeba-service-state/v7'
# The AMBA/USDC spot market's export (spot_state.py: its own rows, grid and totals, the futures' authority words after
# them; docs/markets.md): every reader here hands a spot export (first word SPOT_MARK) to it.
FORMAT_SPOT = 'amoeba-service-state/spot1'
# A unified chain's export (unified_state.py, contract 14.3: one engine, every market a section; the authority words
# after its market words): every reader here hands a unified export (first word unified_state.EXPORT_MARK) to it.
FORMAT_UNIFIED = 'amoeba-service-state/unified1'
FORMATS = (FORMAT_V3, FORMAT, FORMAT_V5, FORMAT_V6, FORMAT_V7, FORMAT_SPOT, FORMAT_UNIFIED)


def is_spot(raw):
    """Whether `raw` is a spot market's export (spot_state.SPOT_MARK first)."""
    import spot_state
    return spot_state.is_spot(raw)


def is_unified(raw):
    """Whether `raw` is a unified chain's export (unified_state.EXPORT_MARK first)."""
    import unified_state
    return unified_state.is_unified(raw)


VALIDATORS = 4
HEADER_WORDS, ROW_WORDS = 4, 4
CURSOR_WORDS, SESSION_WORDS, OPENED_WORDS, OPENED_ROOT_WORDS = 3, 9, 114, 4
# The settlement record's words (core_b_live_sink.cu settle_words), in this order; SETTLE_WORDS of them.
SETTLE_FIELDS = ('phase', 'source', 'n', 'value', 'k', 's')
SETTLE_WORDS = len(SETTLE_FIELDS)
PHASE_OPEN, PHASE_CLOSED, PHASE_FINAL = 0, 1, 2
# The credit line's words (core_b_live_sink.cu credit_words), in this order; CREDIT_WORDS of them. The opening manifest
# and parse name them by these keys; credit_owner None is CREDIT_NONE on the card.
CREDIT_FIELDS = ('credit_owner', 'credit_limit', 'short_d', 'short_r')
CREDIT_WORDS = len(CREDIT_FIELDS)
CREDIT_NONE = 0xFFFFFFFF
# The oracle's two totals (core_b_live_sink.cu oracle_words; docs/oracle.md), in this order,
# ORACLE_WORDS of them, after the credit line. The opening manifest names them by these keys (top level, ints, only on a
# chain that runs oracle cash); parse gives them as `oracle` {oracle_in, oracle_out}.
ORACLE_FIELDS = ('oracle_in', 'oracle_out')
ORACLE_WORDS = len(ORACLE_FIELDS)
# The words after the opened root (and the deprecated set) in each format: the record, the credit line, the oracle's.
RECORD_WORDS = {FORMAT_V3: 0, FORMAT: SETTLE_WORDS, FORMAT_V5: SETTLE_WORDS + CREDIT_WORDS,
                FORMAT_V6: SETTLE_WORDS + CREDIT_WORDS + ORACLE_WORDS}
FALCON_PUBLIC = 897
# Falcon sessions (docs/keys-and-identity.md): a session's scheme mark in bits 40..47 of its first
# carried word (0: Ed25519, every session before 6 December) and its key's way in bits 48..55 (0 or 1, 0 for Ed25519),
# and a Falcon session's key in FALCON_KEY_WORDS words right after its 9 (core_b_live_sink.cu authority_readback,
# open_carried). A session dict of a Falcon session has scheme=SCHEME_FALCON, way and falcon_key (hex, 897 bytes, whose
# sha256 is its key); an Ed25519 session's has none of them.
SCHEME_FALCON = 2
FALCON_KEY_WORDS = (FALCON_PUBLIC + 7) // 8


# Root pairs and changes (docs/keys-and-identity.md): an opened-slot entry's flags (its first word's bits
# 32..34): ROOT_SLH, its root's SLH-DSA half follows its key in SLH_WORDS words; ROOT_CHANGED, a ROOT_CHANGE's key;
# ROOT_OPENED_INIT, a slot opened AND rotated via ROOT_CHANGE in the same term, so its initial opening Falcon key
# follows in FALCON_KEY_WORDS words (preserving its immutable bridge recipient).
ROOT_SLH, ROOT_CHANGED, ROOT_OPENED_INIT = 1, 2, 4
SLH_WORDS, SLH_BYTES = 4, 32
BRIDGE_RECIPIENTS_MARK = 0x3150434552445242   # "BRDRECP1" (core_b_live_sink.cu open_carried); never a settlement phase
# The market's deprecated schemes (docs/keys-and-identity.md): when it has any, the export's opened
# root is followed by DEPRECATED_MARK and the set (bit 1 << scheme id: 0x02 Ed25519, 0x04 Falcon); none: no words, the
# export as it was. parse gives it as `deprecated` only when present.
DEPRECATED_MARK = 0x3144455441434550   # "PECATED1" (core_b_live_sink.cu authority_readback); never a settlement phase
DEPRECATED_WORDS = 2
DEPRECABLE = (1 << 1) | (1 << 2)


def opened_span(words, at):
    """How many words the opened-slot entry at words[at] takes (OPENED_WORDS, SLH_WORDS with its SLH half, and
    FALCON_KEY_WORDS when ROOT_OPENED_INIT carries a same-term opened-then-changed slot's initial opening key)."""
    flags = int(words[at]) >> 32
    if flags & ~(ROOT_SLH | ROOT_CHANGED | ROOT_OPENED_INIT):
        raise ValueError(f'an opened-slot entry with unknown flags: {flags:#x}')
    if (flags & ROOT_OPENED_INIT) and not (flags & ROOT_CHANGED):
        raise ValueError('ROOT_OPENED_INIT requires ROOT_CHANGED')
    return (OPENED_WORDS + (SLH_WORDS if flags & ROOT_SLH else 0) +
            (FALCON_KEY_WORDS if flags & ROOT_OPENED_INIT else 0))


def opened_entries(opened=None, changed=None, root_slh=None, opened_init=None):
    """The export's opened-slot entries' words, in account order, from parse's dicts: `opened` {account: key hex} (an
    OPEN or OPEN_PAIR this term), `changed` {account: key hex} (a ROOT_CHANGE this term), `root_slh` {account: SLH half
    hex} (a moved root's non-zero SLH half), `opened_init` {account: key hex} (a slot opened and changed in this term,
    its initial opening Falcon key)."""
    opened, changed, root_slh, opened_init = opened or {}, changed or {}, root_slh or {}, opened_init or {}
    if set(opened) & set(changed) or not set(root_slh) <= set(opened) | set(changed) or not set(opened_init) <= set(changed):
        raise ValueError('a slot is opened and changed, or has an SLH half or initial key with no matching root')
    out = []
    for account in sorted(set(opened) | set(changed), key=int):
        key = bytes.fromhex(changed.get(account) or opened[account]).ljust(8 * (OPENED_WORDS - 1), b'\0')
        slh = bytes.fromhex(root_slh[account]) if account in root_slh else b''
        if slh and (len(slh) != SLH_BYTES or not any(slh)):
            raise ValueError('an SLH-DSA half is 32 bytes, not all zero')
        init_key = bytes.fromhex(opened_init[account]) if account in opened_init else b''
        if init_key and len(init_key) != FALCON_PUBLIC:
            raise ValueError('an initial opening key is 897 bytes')
        flags = ((ROOT_SLH if slh else 0) | (ROOT_CHANGED if account in changed else 0) |
                 (ROOT_OPENED_INIT if init_key else 0))
        out += [int(account) | flags << 32, *struct.unpack(f'<{OPENED_WORDS - 1}Q', key)]
        if slh:
            out += struct.unpack('<4Q', slh)
        if init_key:
            out += struct.unpack(f'<{FALCON_KEY_WORDS}Q', init_key.ljust(8 * FALCON_KEY_WORDS, b'\0'))
    return out


def session_word0(v):
    """A session dict's first carried word: account | active << 32 | mark << 40 | way << 48."""
    if v.get('scheme') != SCHEME_FALCON:
        return v['account'] | v['active'] << 32
    if v.get('way', 0) not in (0, 1):
        raise ValueError('a Falcon session\'s way is 0 or 1')
    return v['account'] | v['active'] << 32 | SCHEME_FALCON << 40 | v.get('way', 0) << 48


def session_carried(v):
    """A session dict's carried words: its 9, then a Falcon session's key."""
    words = [session_word0(v), v['id'], v['granted_at'], *struct.unpack('<4Q', bytes.fromhex(v['key'])), v['top'],
             v['used']]
    if v.get('scheme') == SCHEME_FALCON:
        key = bytes.fromhex(v['falcon_key'])
        if len(key) != FALCON_PUBLIC or hashlib.sha256(key).digest() != bytes.fromhex(v['key']):
            raise ValueError('a Falcon session\'s key is 897 bytes whose sha256 is its key hash')
        words += struct.unpack(f'<{FALCON_KEY_WORDS}Q', key.ljust(8 * FALCON_KEY_WORDS, b'\0'))
    return words


def session_span(words, at):
    """How many words the carried session at words[at] takes (9, or 9 + FALCON_KEY_WORDS for a Falcon session)."""
    mark, way = (int(words[at]) >> 40) & 0xff, (int(words[at]) >> 48) & 0xff
    if int(words[at]) >> 56 or mark not in (0, SCHEME_FALCON) or way > 1 or (way and not mark):
        raise ValueError(f'a session word names no scheme or way: {int(words[at]):#x}')
    return SESSION_WORDS + (FALCON_KEY_WORDS if mark == SCHEME_FALCON else 0)


def session_of(words, at):
    """The session dict carried at words[at] (session_span's words)."""
    w = [int(x) for x in words[at:at + SESSION_WORDS]]
    v = dict(account=w[0] & 0xffffffff, active=(w[0] >> 32) & 0xff, id=w[1], granted_at=w[2],
             key=struct.pack('<4Q', *w[3:7]).hex(), top=w[7], used=w[8])
    if session_span(words, at) > SESSION_WORDS:
        key = struct.pack(f'<{FALCON_KEY_WORDS}Q', *words[at + SESSION_WORDS:at + SESSION_WORDS + FALCON_KEY_WORDS])
        if len(key) != 8 * FALCON_KEY_WORDS or any(key[FALCON_PUBLIC:]) or \
                hashlib.sha256(key[:FALCON_PUBLIC]).digest() != bytes.fromhex(v['key']):
            raise ValueError(f'a Falcon session\'s key words are not its key (account {v["account"]}, id {v["id"]})')
        v.update(scheme=SCHEME_FALCON, way=(w[0] >> 48) & 0xff, falcon_key=key[:FALCON_PUBLIC].hex())
    return v
# Every validator states these for every executed range; they must be equal across the four (add_summary).
AGREED_RANGE_FIELDS = ('ordered', 'executed', 'applied', 'refused', 'node', 'state_root', 'receipt_root',
                       'rolling_root', 'result_digest')
EXPORT_FIELDS = ('genesis', 'market', 'accounts', 'live', 'roots', 'sessions', 'words', 'sha256', 'market_sha256',
                 'position', 'node', 'state_root')


def atomic_write(path, data):
    path = Path(path)
    draft = path.with_name(path.name + '.tmp')
    draft.write_bytes(data)
    draft.replace(path)


def market_words(accounts, live):
    return HEADER_WORDS + ROW_WORDS * (accounts + live)


RELIST_MARK = int.from_bytes(b'WRELIST1', 'little')
CO_K_MAX = 2_000_000


# RANGES01 carries the versioned sparse trailer before any VM bank.
RANGES_MARK = b'RANGES01'
# The old trailer's first field was a nonnegative signed-64 exposure.
RANGES_CLAIMS = (1 << 64) - 1
RANGES_HEAD = struct.Struct('<8sQqQIIIIII')
NO_RANGE_POOL = 0xffffffff
CLAIM_SLOTS = 8


def valid_range(word):
    return 0 < word <= 0xffffffff and (word & 65535) < 1023 - (word >> 16)


def range_section(capped, roots):
    pool = capped.get('pool')
    sigma, spread = capped['sigma'], capped['spread_bps']
    base, exposure = capped.get('pool_pay_at_0', 0), capped.get('exposure', 0)
    if (pool is not None and not 0 <= pool < roots or not 0 <= sigma < 1 << 32 or
            not 0 <= spread < 1 << 32 or not -(1 << 63) <= base < 1 << 63 or not 0 <= exposure < 1 << 64):
        raise ValueError('invalid range terms or exposure')
    claims = []
    last_account = -1
    for a, slots in sorted((int(a), slots) for a, slots in capped.get('claims', {}).items()):
        if a <= last_account or not slots:
            raise ValueError('invalid sparse claim account')
        last_account = a
        previous = -1
        for slot, pad, lots in slots:
            if (not 0 <= a < roots or a == pool or pool is None or not previous < slot < CLAIM_SLOTS or
                    not valid_range(pad) or not lots or not -(1 << 31) <= lots < 1 << 31):
                raise ValueError('invalid range claim')
            claims.append(struct.pack('<IIIi', a, slot, pad, lots))
            previous = slot
    orders = []
    previous = 0
    for pos, pad in sorted((int(p), r) for p, r in capped.get('order_ranges', {}).items()):
        if not previous < pos < 1 << 64 or not valid_range(pad):
            raise ValueError('invalid resting range')
        previous = pos
        orders.append(struct.pack('<QII', pos, pad, 0))
    return (RANGES_HEAD.pack(RANGES_MARK, RANGES_CLAIMS, base, exposure, sigma, spread, NO_RANGE_POOL if pool is None else pool,
                             len(claims), len(orders), 0) + b''.join(claims) + b''.join(orders))


def split_ranges(raw, record_at, roots):
    """Look only at record boundaries, including the exact end of an AMXFER01 section."""
    candidates = [record_at + size for size in (48, 80, 96)]
    for base, at in enumerate(candidates, 4):
        if raw[at:at + 8] == b'AMXFER01' and len(raw) >= at + 32:
            version, n, k = struct.unpack_from('<3Q', raw, at + 8)
            end = at + 80 + 120 * n + 16 * k
            if version == base and end <= len(raw) and raw[end - 8:end] == b'AMXEND01':
                candidates = [end]
                break
    invalid = legacy = False
    for at in candidates:
        if raw[at:at + 8] != RANGES_MARK:
            continue
        # A v6 oracle_in can have the marker's bits, followed only by oracle_out.
        if at == record_at + 80 and len(raw) == at + 16:
            continue
        invalid = True
        if len(raw) >= at + 16 and struct.unpack_from('<Q', raw, at + 8)[0] != RANGES_CLAIMS:
            legacy = True
            continue
        if len(raw) < at + RANGES_HEAD.size:
            continue
        _, version, base, exposure, sigma, spread, pool, nc, no, reserved = RANGES_HEAD.unpack_from(raw, at)
        start = at + RANGES_HEAD.size
        if reserved or len(raw) != start + 16 * (nc + no):
            continue
        claims = {}
        for a, slot, pad, lots in struct.iter_unpack('<IIIi', raw[start:start + 16 * nc]):
            claims.setdefault(str(a), []).append([slot, pad, lots])
        orders = {str(p): pad for p, pad, _ in struct.iter_unpack('<QII', raw[start + 16 * nc:])}
        capped = dict(pool_pay_at_0=base, exposure=exposure, sigma=sigma, spread_bps=spread,
                      pool=None if pool == NO_RANGE_POOL else pool, claims=claims, order_ranges=orders)
        if range_section(capped, roots) != raw[at:]:
            raise ValueError('range accounts must be unique and sorted')
        return raw[:at], capped
    if legacy:
        raise ValueError('legacy single-range RANGES01 checkpoint cannot restore multi-claim economics')
    if invalid:
        raise ValueError('invalid range section length')
    return raw, None


def range_curve(capped, wg_net, ticks=1024):
    """Reconstruct the committed pool base and each interval slope in account + grid time."""
    if capped.get('pool') is None and wg_net:
        raise ValueError('whole-grid positions without a pool must sum to zero')
    base = 0
    bound = abs(wg_net) * (ticks - 1)
    diff = [0] * ticks
    for slots in capped['claims'].values():
        for _, pad, lots in slots:
            lo, hi = pad & 0xffff, ticks - 1 - (pad >> 16)
            if not 0 <= lo < hi < ticks:
                raise ValueError('claim outside settlement grid')
            width = hi - lo
            base += max(0, -lots) * width
            bound += abs(lots) * width
            diff[lo] += lots
            diff[hi] -= lots
    if bound >= 1 << 63:
        raise ValueError('pool curve exceeds signed arithmetic')
    slope, value, peak = wg_net, base, base
    for tick in range(ticks - 1):
        slope += diff[tick]
        diff[tick] = slope
        value += slope
        peak = max(peak, value)
    diff[-1] = 0
    if base != capped['pool_pay_at_0'] or peak != capped['exposure']:
        raise ValueError('pool base or exposure disagrees with claims')
    return diff


def check_range_orders(capped, resting):
    pads = {int(pos): pad for pos, pad in capped.get('order_ranges', {}).items()}
    held = {}
    for o in resting:
        pad = pads.pop(o['position'], 0)
        if pad:
            if o['account'] == capped.get('pool'):
                raise ValueError('pool has a ranged order')
            amounts = held.setdefault(o['account'], {}).setdefault(pad, [0, 0])
            amounts[o['side']] += o['remaining']
    if pads:
        raise ValueError('range pad without resting order')
    for a, ranges in held.items():
        slots = capped.get('claims', {}).get(str(a), ())
        used = {pad for _, pad, _ in slots}
        if len(slots) + len(ranges.keys() - used) > CLAIM_SLOTS:
            raise ValueError('resting ranges exceed claim slots')
        for pad, (bid, ask) in ranges.items():
            lots = [n for _, r, n in slots if r == pad] + [0]
            if max(lots) + bid >= 1 << 31 or -min(lots) + ask > 1 << 31:
                raise ValueError('resting range exceeds signed claim lots')


def range_block_words(capped, roots, resting=()):
    """Five u64 header words, eight packed claims per account and a pad per resting order."""
    range_section(capped, roots)
    check_range_orders(capped, resting)
    pool = capped.get('pool')
    claims = [0] * (roots * CLAIM_SLOTS)
    for account, slots in capped.get('claims', {}).items():
        for slot, pad, lots in slots:
            claims[int(account) * CLAIM_SLOTS + slot] = pad | ((lots & 0xffffffff) << 32)
    orders = {int(pos): pad for pos, pad in capped.get('order_ranges', {}).items()}
    pads = [orders.pop(order['position'], 0) for order in resting]
    if orders:
        raise ValueError('range pad without resting order')
    return [(1 << 64) - 1 if pool is None else pool, capped['sigma'], capped['spread_bps'],
            capped.get('pool_pay_at_0', 0) & ((1 << 64) - 1), capped.get('exposure', 0), *claims, *pads]


def range_binding(capped, roots, resting=()):
    words = range_block_words(capped, roots, resting)
    return pad32('amoeba/dev-service/ranges/v1') + struct.pack(f'<{len(words)}Q', *words)


def relist_words(record):
    """The five u64 words shared by the card ABI, export, and opening commitment."""
    week, expiry = record['week_number'], record['expiry_ts']
    lo, step, k = record['terms']
    words = (week, expiry, lo, step, k)
    if (any(type(n) is not int or not 0 <= n < 1 << 64 for n in words) or
            not week or not expiry or not step or not 0 < k <= CO_K_MAX or lo + 1023 * step >= 1 << 64):
        raise ValueError('invalid weekly contract number, expiry or terms')
    return words


def relist_at(raw, at):
    """Optional contract immediately before the settlement record, at a parsed section boundary."""
    if raw[at:at + 8] != b'WRELIST1':
        return None, at
    if len(raw) < at + 48:
        raise ValueError('truncated weekly contract')
    week, expiry, *terms = struct.unpack_from('<5Q', raw, at + 8)
    record = dict(week_number=week, expiry_ts=expiry, terms=terms)
    relist_words(record)
    return record, at + 48


def relist_binding(contract):
    return pad32('amoeba/tensor/relist-contract/v1') + struct.pack('<5Q', *relist_words(contract))


def requested_relist(manifest, environment=None):
    """Operator proposal for this term. The manifest's relist is the *active* contract."""
    source = (environment or {}).get('TC_TERM_RELIST_JSON', os.environ.get('TC_TERM_RELIST_JSON'))
    if source:
        proposal = json.loads(source if source.lstrip().startswith('{') else Path(source).read_text())
    else:
        proposal = manifest.get('next_relist')
    if proposal is None:
        return None
    if not isinstance(proposal, dict):
        raise ValueError('expected a weekly contract proposal')
    if proposal.get('market', manifest['market']) != manifest['market']:
        return None
    proposal = proposal.get('relist', proposal)
    relist_words(proposal)
    return {key: proposal[key] for key in ('week_number', 'expiry_ts', 'terms')}


def check_relist(state, proposal):
    week, expiry, *_ = relist_words(proposal)
    prior = state.get('relist') or {}
    if ((state.get('settlement') or {}).get('phase') != PHASE_FINAL or state['resting'] or
            any(row[0] for row in state['rows']) or state.get('credit_limit') or
            state.get('short_d') or state.get('short_r') or week != prior.get('week_number', 0) + 1 or
            expiry <= prior.get('expiry_ts', 0)):
        raise ValueError('re-list requires a fully settled Final market and the next weekly contract')


def weekly_opening(manifest, state, proposal=None):
    """Weekly fields of a successor, also used when reconstructing a term after restart."""
    active = (state or manifest).get('relist')
    history = list(manifest.get('past_weeks', []))
    if proposal is not None:
        check_relist(state, proposal)
        history.append(dict(**(active or dict(week_number=0, expiry_ts=0, terms=manifest['terms'])),
                            settlement=state['settlement'], end_position=state['executed']))
        active = proposal
    return {**({'relist': active} if active else {}), **({'past_weeks': history} if history else {})}


def settlement_words(settlement):
    """The record's SETTLE_WORDS words from its dict (None: Open, all zero)."""
    return [int((settlement or {}).get(name, 0)) for name in SETTLE_FIELDS]


def settlement_of(words):
    """The record dict from its words, or None for an Open market (every word zero)."""
    words = [int(w) for w in words]
    if len(words) != SETTLE_WORDS:
        raise ValueError('a settlement record is six words')
    if not words[0]:
        if any(words):
            raise ValueError('an Open market holds no settlement record')
        return None
    if words[0] not in (PHASE_CLOSED, PHASE_FINAL) or words[1] > 1:
        raise ValueError(f'not a settlement record: phase {words[0]} source {words[1]}')
    return dict(zip(SETTLE_FIELDS, words))


def credit_words(credit):
    """The credit line's CREDIT_WORDS words from a dict with CREDIT_FIELDS' keys (parse's, the opening manifest's;
    credit_owner None or CREDIT_NONE (4294967295) both mean none and give the word CREDIT_NONE)."""
    owner = credit.get('credit_owner')
    return [CREDIT_NONE if owner is None else int(owner)] + [int(credit.get(name) or 0) for name in CREDIT_FIELDS[1:]]


def credit_of(words):
    """The credit line's dict (CREDIT_FIELDS' keys, credit_owner None for none) from its words."""
    words = [int(w) for w in words]
    if len(words) != CREDIT_WORDS:
        raise ValueError('a credit line is four words')
    if words[0] != CREDIT_NONE and words[0] >> 32:
        raise ValueError(f'not a credit owner: {words[0]}')
    return dict(zip(CREDIT_FIELDS, [None if words[0] == CREDIT_NONE else words[0]] + words[1:]))


def oracle_words(d):
    """The oracle's ORACLE_WORDS words [oracle_in, oracle_out] from a dict with ORACLE_FIELDS' keys (parse's `oracle`,
    the opening manifest's top-level keys; absent: 0)."""
    words = [int(d.get(name) or 0) for name in ORACLE_FIELDS]
    if any(w < 0 or w >> 64 for w in words):
        raise ValueError('the oracle totals are u64')
    return words


def oracle_of(words):
    """The oracle's totals {oracle_in, oracle_out} from their words; only totals a state holds (core_b_live_sink.cu
    oracle_held: never more paid out than ever came in)."""
    words = [int(w) for w in words]
    if len(words) != ORACLE_WORDS:
        raise ValueError('the oracle totals are two words')
    if words[1] > words[0]:
        raise ValueError(f'oracle totals that pay out more than ever came in: in {words[0]}, out {words[1]}')
    return dict(zip(ORACLE_FIELDS, words))


def export_header(role, genesis, market, accounts, raw, last_row, format=FORMAT):
    """The header of an export's words `raw` (format v4: with the settlement record; v3: without; v5: v4 and the
    credit line; v6: v5 and the oracle's totals). format None: the one the words' length names (a TC_CREDIT sink's
    export is v5, a TC_ORACLE_CASH sink's v6)."""
    if format is not None and format not in FORMATS:
        raise ValueError(f'not a state export format: {format}')
    if format == FORMAT_SPOT or (format is None and is_spot(raw)):
        import spot_state
        return spot_state.export_header(role, genesis, market, accounts, raw, last_row)
    if format == FORMAT_UNIFIED or (format is None and is_unified(raw)):
        import unified_state
        return unified_state.export_header(role, genesis, market, accounts, raw, last_row)
    if is_spot(raw):
        raise ValueError(f'a spot market export named {format}')
    if is_unified(raw):
        raise ValueError(f'a unified chain\'s export named {format}')
    import worm_vm_section as WV
    full = raw
    raw, vm = WV.split(raw)            # the v2 section is last (a TC_WORM_VM market whose bank was opened)
    vm_fields = {}
    if vm:
        d = WV.decode(vm)
        vm_fields = dict(wormVm=dict(head=d['head'].hex(), bytes=d['bytes'], worms=len(d['parsed']['worms']),
                                     active=WV.active_count(d['parsed'])))
    words = len(raw) // 8
    live = struct.unpack_from('<Q', raw, 16)[0]
    at = market_words(accounts, live)
    if words < at + 2:
        raise ValueError('state export length does not match its accounts and resting orders')
    roots, sessions = struct.unpack_from('<QQ', raw, 8 * at)
    tail = at + 2 + CURSOR_WORDS * roots
    for _ in range(sessions):   # 9 words a session, a Falcon session's key after its 9
        if words < tail + SESSION_WORDS:
            break
        tail += session_span(struct.unpack_from('<Q', raw, 8 * tail), 0)
    if words <= tail:
        raise ValueError('state export length does not match its accounts, resting orders, roots and sessions')
    opened = struct.unpack_from('<Q', raw, 8 * tail)[0]
    base = tail + 1
    for _ in range(opened):                    # an entry with an SLH half takes SLH_WORDS more
        if words <= base:
            break
        base += opened_span(struct.unpack_from('<Q', raw, 8 * base), 0)
    base += OPENED_ROOT_WORDS
    if words >= base + DEPRECATED_WORDS and struct.unpack_from('<Q', raw, 8 * base)[0] == DEPRECATED_MARK:
        base += DEPRECATED_WORDS
    contract, record_at = relist_at(raw, base * 8)
    base = record_at // 8
    with_ranges = raw
    raw, capped = split_ranges(raw, record_at, roots)
    words = len(raw) // 8
    section = transfer_suffix(raw, record_at)
    extra = {}
    if section:
        if format not in (None, FORMAT_V7):
            raise ValueError('transfer state in a legacy export')
        state = parse(with_ranges, accounts, roots, market=market)
        extra = dict(baseFormat=state['transferBase'], transferGroup=section[32:64].hex(),
                     transferWords=len(section)//8, transferHash=transfer_hash(section).hex())
        format = FORMAT_V7
    elif format == FORMAT_V7:
        raise ValueError('missing transfer state')
    if format is None:
        format = {base + record: f for f, record in RECORD_WORDS.items()}.get(words)
        if format is None:
            raise ValueError('state export length does not match its opened slots and settlement record')
    record = words - base if section else RECORD_WORDS[format]
    if words != base + record:
        raise ValueError('state export length does not match its opened slots' +
                         (' and settlement record' if record else '') +
                         (' and credit line' if format in (FORMAT_V5, FORMAT_V6) else '') +
                         (' and oracle totals' if format == FORMAT_V6 else ''))
    return dict(format=format, validator=role, genesis=genesis, market=market, accounts=accounts, live=live,
                roots=roots, sessions=sessions, words=len(full) // 8, sha256=hashlib.sha256(full).hexdigest(),
                market_sha256=hashlib.sha256(raw[:8 * at]).hexdigest(), position=last_row['ordered'],
                node=last_row['node'], state_root=last_row['state_root'], **extra, **({'rangeTerms': dict(sigma=capped['sigma'], spreadBps=capped['spread_bps'],
                                                               pool=capped['pool'])} if capped else {}), **vm_fields, **({'relist': contract} if contract else {}))


# Header fields of an export written when the term did not end cleanly (Live.stop_export): why it stopped and how
# many ranges the validator had executed. A clean term end's header has neither, as before.
STOP_FIELDS = ('stop', 'ranges')


def write_export(directory, role, words, genesis, market, accounts, last_row, stop=None, ranges=None, format=FORMAT):
    """Write state-{role}.bin and state-{role}.json; return the header. `words`: the u64 words (ints). `stop` and
    `ranges` (the stop export of a term that did not end cleanly) go into the header when given. `format`: FORMAT_V5
    for a TC_CREDIT sink's words (with the credit line), FORMAT_V6 for a TC_ORACLE_CASH sink's (and the oracle's
    totals)."""
    raw = struct.pack(f'<{len(words)}Q', *words)
    header = export_header(role, genesis, market, accounts, raw, last_row, format)
    if stop is not None:
        header.update(stop=str(stop), ranges=int(ranges))
    directory = Path(directory)
    atomic_write(directory / f'state-{role}.bin', raw)
    atomic_write(directory / f'state-{role}.json', json.dumps(header).encode())
    return header


def write_unexecuted(directory, role, genesis, market, accounts, executed, stop):
    """A validator that stopped before executing any range of its term: its state is the term's opening (`executed`
    its position). Only state-{role}.json, `ranges` 0 and `position` 0 (a range's position counts the term's ordered
    requests, so 0 is before the bootstrap); no words."""
    header = dict(format=FORMAT, validator=role, genesis=genesis, market=market, accounts=accounts, position=0,
                  node=None, state_root=None, sha256=None, executed=int(executed), stop=str(stop), ranges=0)
    directory = Path(directory)
    (directory / f'state-{role}.bin').unlink(missing_ok=True)
    atomic_write(directory / f'state-{role}.json', json.dumps(header).encode())
    return header


def read_export(directory, role):
    """(header, raw) of validator `role`'s export, or None when it wrote none; raw is None for a validator that
    executed nothing (write_unexecuted). Raises ValueError on a damaged one (length, hash or header that does not
    describe its words)."""
    directory = Path(directory)
    head, body = directory / f'state-{role}.json', directory / f'state-{role}.bin'
    if not head.exists():
        return None
    header = json.loads(head.read_text())
    if header.get('format') not in FORMATS or header.get('validator') != role:
        raise ValueError(f'validator {role}: not a {FORMAT} (or v3, v5, v6) export')
    if header.get('ranges') == 0 and header.get('stop') is not None:
        if body.exists() or header.get('position') != 0 or not isinstance(header.get('executed'), int):
            raise ValueError(f'validator {role}: an export of no executed range holds words or a position')
        return header, None
    if not body.exists():
        return None
    raw = body.read_bytes()
    if len(raw) % 8 or len(raw) < 8 * HEADER_WORDS:
        raise ValueError(f'validator {role}: state export is not whole words')
    if export_header(role, header['genesis'], header['market'], header['accounts'], raw,
                     dict(ordered=header['position'], node=header['node'], state_root=header['state_root']),
                     header['format']) != {
                         k: v for k, v in header.items() if k not in STOP_FIELDS + ('checkpoint',)}:
        raise ValueError(f'validator {role}: state export header does not describe its words')
    if ('stop' in header) != ('ranges' in header) or ('ranges' in header and not (
            isinstance(header['ranges'], int) and header['ranges'] > 0)):
        raise ValueError(f'validator {role}: a stop export names why it stopped and its executed ranges')
    if not struct.unpack_from('<Q', raw, 24)[0]:
        raise ValueError(f'validator {role}: the card did not confirm its book readback (ok word 0)')
    return header, raw


def signed(v):
    return v - (1 << 64) if v >> 63 else v


def parse(raw, accounts, roots, market=None, group=None):
    """The export's words: executed, total collateral, every root account's row [net, collateral, sent,
    received] (net signed), the resting orders (dicts in the gateway's shape, Market.resting(), by position), and
    the authority: cursors (sparse {account: [next, exhausted, revoked]}) and sessions (dicts in slot order, as
    genesis.opening_of takes them), the slots opened this term, the opened root and the settlement record (None:
    Open; a v3 export has none), and for a v5 export (a TC_CREDIT sink's) the credit line under CREDIT_FIELDS' keys
    (credit_owner None for none; absent from a v3 or v4 export's dict), and for a v6 export (a TC_ORACLE_CASH sink's)
    the credit line and `oracle` {oracle_in, oracle_out} (absent from a v3, v4 or v5 export's dict). The rows above
    `roots` (the market's power-of-two padding) must be empty. A TC_WORM_VM export's v2 section (last) is checked
    (worm_vm_section.decode) and given as `worm_vm` (hex), what the next opening carries; absent without one."""
    import worm_vm_section as WV
    if is_spot(raw):
        import spot_state
        return spot_state.parse(raw, accounts, roots, market, group)
    if is_unified(raw):
        import unified_state
        return unified_state.parse(raw, accounts, roots, market, group)
    raw, vm = WV.split(raw)
    if vm:
        WV.decode(vm, market=market, executed=struct.unpack_from('<Q', raw)[0])
    words = struct.unpack(f'<{len(raw) // 8}Q', raw)
    executed, total, live, _ = words[:HEADER_WORDS]
    rows = [list(words[HEADER_WORDS + ROW_WORDS * a:HEADER_WORDS + ROW_WORDS * (a + 1)]) for a in range(accounts)]
    if any(any(row) for row in rows[roots:]):
        raise ValueError('the chain state has an account beyond the genesis roots')
    for row in rows:
        row[0] = signed(row[0])
    at = HEADER_WORDS + ROW_WORDS * accounts
    resting = []
    for i in range(live):
        key, position, account, remaining = words[at + ROW_WORDS * i:at + ROW_WORDS * (i + 1)]
        resting.append(dict(position=position, account=account, side=key // 1024, price=key % 1024,
                            remaining=remaining))
    resting.sort(key=lambda r: r['position'])
    at = market_words(accounts, live)
    nroots, nsessions = words[at:at + 2]
    if nroots != roots:
        raise ValueError(f'the chain state has {nroots} root cursors, the genesis {roots} roots')
    at += 2
    cursors = {str(a): list(words[at + CURSOR_WORDS * a:at + CURSOR_WORDS * (a + 1)]) for a in range(nroots)
               if any(words[at + CURSOR_WORDS * a:at + CURSOR_WORDS * (a + 1)])}
    at += CURSOR_WORDS * nroots
    sessions = []
    for i in range(nsessions):
        sessions.append(session_of(words, at))
        at += session_span(words, at)
    # The slots whose root the term moved: `opened` (OPEN, OPEN_PAIR), `changed` (ROOT_CHANGE), `root_slh` (their
    # non-zero SLH halves), `opened_init` (same-term opened-then-changed slots' initial opening Falcon keys).
    opened, changed, root_slh, opened_init = {}, {}, {}, {}
    count, at = words[at], at + 1
    for _ in range(count):
        span = opened_span(words, at)
        w = words[at:at + span]
        account, flags = str(w[0] & 0xffffffff), w[0] >> 32
        key = struct.pack(f'<{OPENED_WORDS - 1}Q', *w[1:OPENED_WORDS])
        if any(key[FALCON_PUBLIC:]):
            raise ValueError(f'slot {account}\'s key words are not zero padded')
        (changed if flags & ROOT_CHANGED else opened)[account] = key[:FALCON_PUBLIC].hex()
        pos = OPENED_WORDS
        if flags & ROOT_SLH:
            slh = struct.pack('<4Q', *w[pos:pos + SLH_WORDS])
            if not any(slh):
                raise ValueError(f'slot {account}\'s SLH-DSA half is all zero')
            root_slh[account] = slh.hex()
            pos += SLH_WORDS
        if flags & ROOT_OPENED_INIT:
            init_raw = struct.pack(f'<{FALCON_KEY_WORDS}Q', *w[pos:pos + FALCON_KEY_WORDS])
            if any(init_raw[FALCON_PUBLIC:]):
                raise ValueError(f'slot {account}\'s initial key words are not zero padded')
            opened_init[account] = init_raw[:FALCON_PUBLIC].hex()
        at += span
    opened_root = struct.pack('<4Q', *words[at:at + OPENED_ROOT_WORDS])
    at += OPENED_ROOT_WORDS
    deprecated = None
    if len(words) >= at + DEPRECATED_WORDS and words[at] == DEPRECATED_MARK:
        deprecated = words[at + 1]
        if not deprecated or deprecated & ~DEPRECABLE:
            raise ValueError(f'not a set of deprecated schemes: {deprecated:#x}')
        at += DEPRECATED_WORDS
    contract, record_at = relist_at(raw, at * 8)
    at = record_at // 8
    raw, capped = split_ranges(raw, record_at, roots)
    if capped is not None:
        words = words[:len(raw) // 8]
    section = transfer_suffix(raw, record_at)
    if section:
        words = words[:-len(section)//8]
    if len(words) not in (at, at + SETTLE_WORDS, at + SETTLE_WORDS + CREDIT_WORDS,
                          at + SETTLE_WORDS + CREDIT_WORDS + ORACLE_WORDS):
        raise ValueError('the chain state does not end with its opened root and settlement record')
    settlement = settlement_of(words[at:at + SETTLE_WORDS]) if len(words) > at else None
    out = dict(executed=executed, total=total, rows=rows[:roots], resting=resting, cursors=cursors,
               sessions=sessions, opened=opened, opened_root=opened_root.hex() if any(opened_root) else None,
               settlement=settlement, **({'relist': contract} if contract else {}))
    if capped is not None:
        if settlement and settlement['phase'] == PHASE_FINAL and any(capped[k] for k in ('exposure', 'pool_pay_at_0', 'claims', 'order_ranges')):
            raise ValueError('a Final market must have cleared its ranges')
        range_curve(capped, sum(row[0] for row in rows))
        check_range_orders(capped, resting)
        for row in rows:
            row[1] = signed(row[1])
        out['capped'] = capped
    if changed or root_slh:
        out.update(changed=changed, root_slh=root_slh)
    if opened_init:
        out.update(opened_init=opened_init)
    if deprecated is not None:
        out.update(deprecated=deprecated)
    if len(words) >= at + SETTLE_WORDS + CREDIT_WORDS:
        out.update(credit_of(words[at + SETTLE_WORDS:at + SETTLE_WORDS + CREDIT_WORDS]))
    if len(words) == at + SETTLE_WORDS + CREDIT_WORDS + ORACLE_WORDS:
        out['oracle'] = oracle_of(words[at + SETTLE_WORDS + CREDIT_WORDS:])
    if vm:
        out['worm_vm'] = vm.hex()
    if section:
        base = struct.unpack_from('<Q', section, 8)[0]
        final = bool(settlement and settlement['phase'] == PHASE_FINAL)
        owner, limit = out.get('credit_owner'), out.get('credit_limit', 0)
        d, r = out.get('short_d', 0), out.get('short_r', 0)
        if (roots > accounts or total > 1 << 62 or sum(row[1] for row in rows) != total or
                owner is not None and owner >= roots or owner is None and (limit or d or r) or
                limit > total or final and limit or (d and (not final or d > r)) or (not d and r)):
            raise ValueError('invalid transfer base collateral or credit line')
        if settlement and (live or (final and any(row[0] for row in rows)) or
                           (not final and any(settlement[field] for field in ('source', 'value', 'k', 's')))):
            raise ValueError('invalid transfer base settlement')
        transfer = decode_transfer(section, market, roots, [r[1] if capped is not None else signed(r[1]) for r in rows],
                                   bool(settlement and settlement['phase'] == PHASE_FINAL and out.get('short_d')), group)
        out.update(transferSection=section, transferBase=base)
        if group is not None:
            out['marketTransfer'] = transfer
    return out


def authority_words(cursors, sessions, roots, opened=None, opened_root=None, settlement=None, credit=None, changed=None,
                    root_slh=None, deprecated=None, opened_init=None, oracle=None, relist=None):
    """The export's authority words (format v4) from the sparse cursors, the session dicts, the slots opened this
    term ({account: key hex}; parse's shapes), the opened root (hex; None: zero, no OPEN) and the market's settlement
    record (parse's dict; None: Open, six zero words); with `credit` (a dict with CREDIT_FIELDS' keys) the credit
    line's words after it (format v5); with `oracle` too (a dict with ORACLE_FIELDS' keys, parse's `oracle`; only with
    `credit`: TC_ORACLE_CASH requires TC_CREDIT) the oracle's two totals after the line (format v6). `deprecated`: the
    market's deprecated schemes (parse's; None or 0: none)."""
    if oracle is not None and credit is None:
        raise ValueError('the oracle totals follow the credit line (TC_ORACLE_CASH requires TC_CREDIT)')
    words = [roots, len(sessions)]
    rows = [[0, 0, 0] for _ in range(roots)]
    for account, row in cursors.items():
        rows[int(account)] = list(row)
    for row in rows:
        words.extend(row)
    for v in sessions:
        words.extend(session_carried(v))
    words.append(len(set(opened or {}) | set(changed or {})))
    words.extend(opened_entries(opened, changed, root_slh, opened_init))
    words.extend(struct.unpack('<4Q', bytes.fromhex(opened_root) if opened_root else bytes(32)))
    if deprecated:
        if deprecated & ~DEPRECABLE:
            raise ValueError(f'not a set of deprecated schemes: {deprecated:#x}')
        words.extend((DEPRECATED_MARK, deprecated))
    if relist is not None:
        words.extend((RELIST_MARK, *relist_words(relist)))
    words.extend(settlement_words(settlement))
    if credit is not None:
        words.extend(credit_words(credit))
    if oracle is not None:
        words.extend(oracle_of(oracle_words(oracle)).values())
    return words


def replay_words(book_words, accounts, authority=()):
    """oracle.Book.state_words() of a book with fewer rows, padded to the card's `accounts` rows (as raw), then the
    authority words (authority_words) when given."""
    roots = (len(book_words) - HEADER_WORDS - ROW_WORDS * book_words[2]) // ROW_WORDS
    pad = [0] * (ROW_WORDS * (accounts - roots))
    at = HEADER_WORDS + ROW_WORDS * roots
    words = list(book_words[:at]) + pad + list(book_words[at:]) + list(authority)
    return struct.pack(f'<{len(words)}Q', *words)


def first_word_difference(a, b, accounts):
    """Where two exports first differ, in words a person reads."""
    import worm_vm_section as WV
    if is_spot(a) and is_spot(b):
        import spot_state
        return spot_state.first_difference(a, b, accounts)
    if is_spot(a) != is_spot(b):
        return 'one export is a spot market\'s, the other not'
    if is_unified(a) and is_unified(b):
        import unified_state
        return unified_state.first_difference(a, b, accounts)
    if is_unified(a) != is_unified(b):
        return 'one export is a unified chain\'s, the other not'
    try:
        (a, va), (b, vb) = WV.split(a), WV.split(b)
    except ValueError:
        va = vb = b''
    if a == b and va != vb:      # the words agree, the v2 banks (the section after them) do not
        at = next((i for i in range(min(len(va), len(vb))) if va[i] != vb[i]), min(len(va), len(vb)))
        heads = [x[32:64].hex()[:16] if len(x) >= 64 else None for x in (va, vb)]
        return f'v2 bank section byte {at} (carried heads {heads[0]} != {heads[1]})'
    wa, wb = struct.unpack(f'<{len(a) // 8}Q', a), struct.unpack(f'<{len(b) // 8}Q', b)
    names = ('executed', 'total_collateral', 'live', 'ok')
    live = wa[2] if len(wa) > 2 else 0
    authority = market_words(accounts, live)
    roots = wa[authority] if len(wa) > authority else 0
    for i in range(max(len(wa), len(wb))):
        x, y = (wa[i] if i < len(wa) else None), (wb[i] if i < len(wb) else None)
        if x == y:
            continue
        if i < HEADER_WORDS:
            return f'{names[i]} {x} != {y}'
        if i < HEADER_WORDS + ROW_WORDS * accounts:
            account, field = divmod(i - HEADER_WORDS, ROW_WORDS)
            return f'account {account} {("net", "collateral", "sent", "received")[field]} {x} != {y}'
        if i < authority:
            order, field = divmod(i - HEADER_WORDS - ROW_WORDS * accounts, ROW_WORDS)
            return f'resting order {order} {("side*1024+tick", "position", "account", "remaining")[field]} {x} != {y}'
        if i < authority + 2:
            return f'{("roots", "sessions")[i - authority]} {x} != {y}'
        if i < authority + 2 + CURSOR_WORDS * roots:
            account, field = divmod(i - authority - 2, CURSOR_WORDS)
            return f'root cursor {account} {("next", "exhausted", "revoked")[field]} {x} != {y}'
        sessions = wa[authority + 1] if len(wa) > authority + 1 else 0
        opened, starts = authority + 2 + CURSOR_WORDS * roots, []
        for _ in range(sessions):    # where each session starts (a Falcon session's key after its 9 words)
            if opened >= len(wa):
                break
            starts.append(opened)
            try:
                opened += session_span(wa, opened)
            except ValueError:
                opened += SESSION_WORDS
        if i < opened:
            session = max(k for k, start in enumerate(starts) if start <= i)
            field = i - starts[session]
            name = ("account|active|mark", "id", "granted_at", "key", "key", "key", "key", "nonce top",
                    "nonce used")[field] if field < SESSION_WORDS else 'Falcon key'
            return f'session {session} {name} {x} != {y}'
        record = None
        if len(wa) > opened:
            record = opened + 1
            for _ in range(wa[opened]):
                if record >= len(wa):
                    break
                try:
                    record += opened_span(wa, record)
                except ValueError:
                    record += OPENED_WORDS
            record += OPENED_ROOT_WORDS
            if record + DEPRECATED_WORDS <= len(wa) and wa[record] == DEPRECATED_MARK:
                if record <= i < record + DEPRECATED_WORDS:
                    return f'deprecated schemes (word {i - record}) {x} != {y}'
                record += DEPRECATED_WORDS
            if record < min(len(wa), len(wb)) and RELIST_MARK in (wa[record], wb[record]):
                if record <= i < record + 6:
                    field = ('marker', 'week_number', 'expiry_ts', 'lo_value', 'value_per_tick', 'k')[i - record]
                    return f'weekly contract {field} {x} != {y}'
                record += 6
        if record is not None and i >= record + SETTLE_WORDS:
            for raw in (a, b):
                try:
                    prefix, capped = split_ranges(raw, record * 8, roots)
                except ValueError:
                    continue
                if capped is not None and i >= len(prefix) // 8:
                    offset = i - len(prefix) // 8
                    names = ('marker', 'claim format', 'pool_pay_at_0', 'exposure', 'sigma/spread_bps', 'pool/claim count', 'order count')
                    field = names[offset] if offset < len(names) else f'claim/order record word {offset - len(names)}'
                    return f'ranges {field} {x} != {y}'
        if record is not None and i >= record and i < record + SETTLE_WORDS:
            return f'settlement record {SETTLE_FIELDS[i - record]} {x} != {y}'
        if record is not None and i >= record + SETTLE_WORDS and i < record + SETTLE_WORDS + CREDIT_WORDS:
            return f'credit line {CREDIT_FIELDS[i - record - SETTLE_WORDS]} {x} != {y}'
        oracle = None if record is None else record + SETTLE_WORDS + CREDIT_WORDS
        if oracle is not None and oracle <= i < oracle + ORACLE_WORDS:
            return f'oracle totals {ORACLE_FIELDS[i - oracle]} {x} != {y}'
        return f'opened slots (word {i}) {x} != {y}'
    return None


def export_verdict(directory, absent=()):
    """The four validators' exports compared with each other. Returns dict(status, present, first_difference,
    header, raw): status 'agreed' (all four present and identical), 'mismatch' (two differ, or one is damaged)
    or 'missing' (fewer than four, and those present agree). `absent`: validators that sat the term out (no hot-key
    grant, no process: docs/runtime.md); 'agreed' then means every
    other validator's export present and identical."""
    present, first, base = [], None, None
    for v in range(VALIDATORS):
        if v in absent:
            continue
        try:
            got = read_export(directory, v)
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            present.append(v)
            first = first or str(error)
            continue
        if got is None:
            continue
        present.append(v)
        if got[1] is None:
            first = first or f'validator {v} executed no range (a stop export)'
            continue
        if base is None:
            base = (v, got)
            continue
        (v0, (h0, r0)), (h, r) = base, got
        for field in EXPORT_FIELDS:
            if first is None and h[field] != h0[field]:
                first = f'validator {v} state export {field} {h[field]} differs from validator {v0} {h0[field]}'
        if first is None and r != r0:
            first = f'validator {v} state export differs from validator {v0}: ' + str(
                first_word_difference(r, r0, h0['accounts']))
    if first:
        return dict(status='mismatch', present=present, first_difference=first, header=None, raw=None)
    if base is None or len(present) < VALIDATORS - len(set(absent)):
        return dict(status='missing', present=present, first_difference=None,
                    header=base[1][0] if base else None, raw=base[1][1] if base else None)
    return dict(status='agreed', present=present, first_difference=None, header=base[1][0], raw=base[1][1])


def ring_rows(holders):
    """The range ring (docs/runtime.md): each validator reports its sink's retained rows (each
    with its `range`), which may start at different ranges. Returns (first, count): the ranges every one of
    them holds are [first, count), which must include the last range. None when no holder runs the ring."""
    rings = [trace.get('ring') for _, trace in holders]
    if not any(rings):
        return None
    if not all(rings):
        return 'only some validators ran the range ring'
    counts = {ring['count'] for ring in rings}
    if len(counts) != 1:
        return f'validators executed {sorted(counts)} ranges'
    count = counts.pop()
    first = max(trace['ranges'][0]['range'] for _, trace in holders if trace['ranges'])
    if not all(trace['ranges'] and trace['ranges'][-1]['range'] == count - 1 for _, trace in holders):
        return f'a validator\'s retained rows do not end at the last range {count - 1}'
    return first, count


def live_difference(endpoints):
    """The comparison of add_summary (cb_live_term_gpu.py): every validator's executed ranges (AGREED_RANGE_FIELDS),
    full state root and fills against the first holder's. Returns the first difference as text, or None.
    With the range ring the ranges compared are the ones every validator still holds (ring_rows)."""
    holders = [(v, e['live_cbx']) for v, e in enumerate(endpoints[:VALIDATORS]) if 'live_cbx' in e]
    if not holders:
        return None
    baseline = holders[0][1]
    window = ring_rows(holders)
    if isinstance(window, str):
        return window
    if window:
        first, _ = window
        held = {role: {row['range']: row for row in trace['ranges'] if row['range'] >= first}
                for role, trace in holders}
        for role, trace in holders:
            if sorted(held[role]) != sorted(held[holders[0][0]]):
                return f'validator {role} holds other ranges from {first} than validator {holders[0][0]}'
            for k, expected in held[holders[0][0]].items():
                row = held[role][k]
                for field in AGREED_RANGE_FIELDS:
                    if row[field] != expected[field]:
                        return f'live execution outputs disagree at range {k} ({row["ordered"]}) on validator {role} ({field})'
            if trace['full_state_root'] != baseline['full_state_root'] or trace['independent_fills'] != baseline['independent_fills']:
                return f'final live state or fills disagree on validator {role}'
        return None
    for role, trace in holders:
        if len(trace['ranges']) != len(baseline['ranges']):
            return f'validator {role} executed {len(trace["ranges"])} ranges, validator {holders[0][0]} {len(baseline["ranges"])}'
        for row, expected in zip(trace['ranges'], baseline['ranges'], strict=True):
            for field in AGREED_RANGE_FIELDS:
                if row[field] != expected[field]:
                    return f'live execution outputs disagree at {row["ordered"]} on validator {role} ({field})'
        if trace['full_state_root'] != baseline['full_state_root'] or trace['independent_fills'] != baseline['independent_fills']:
            return f'final live state or fills disagree on validator {role}'
    return None


def compare_validators(directory, results, absent=()):
    """Service mode's term-end check (the driver, after every endpoint exited 0): the four validators' per-range
    results, full state roots, terminal market words, positions, archive roots and state exports. Returns
    dict(agreed, first_difference, terminal): terminal is the agreed export's header. `absent`: validators that sat
    the term out (their result is None); the others are compared."""
    def verdict(first, terminal=None):
        return dict(agreed=first is None, first_difference=first, terminal=terminal)

    if absent:
        results = [r for v, r in enumerate(results) if v not in absent]
        if any(r is None for r in results):
            return verdict('a validator that did not sit the term out left no result')
        # The leader (0) never sits out (genesis.py refuses it), so results[0] stays the leader's.
        validators = results[:VALIDATORS - len(set(absent))]
        exports = export_verdict(directory, absent)
        observers = results[VALIDATORS - len(set(absent)):]
    else:
        validators, observers, exports = results[:VALIDATORS], results[VALIDATORS:], None
    missing = [v for v, r in enumerate(validators) if 'live_cbx' not in r]
    if missing:
        return verdict(f'validators {missing} report no live execution (live_cbx)')
    first = live_difference(validators)
    if first:
        return verdict(first)
    lead = validators[0]
    for v, r in enumerate(validators):
        mine, theirs = r['live_cbx'].get('terminal_market_words_sha256'), lead['live_cbx'].get('terminal_market_words_sha256')
        if mine != theirs:
            return verdict(f'validator {v} terminal market words {mine} differ from validator 0 {theirs}')
        if r.get('positions') != lead.get('positions'):
            return verdict(f'validator {v} range positions differ from the leader')
        if 'range_ring' in lead:
            # The ring: archives are each store's retained tail, by range, with no card root (the card's rows of
            # retired ranges read zero): their bytes and positions are compared over the ranges both hold.
            mine = {row['range']: row for row in r.get('archives', [])}
            theirs = {row['range']: row for row in lead.get('archives', [])}
            for k in sorted(set(mine) & set(theirs)):
                if any(mine[k][f] != theirs[k][f] for f in ('sha256', 'begin', 'end', 'bytes')):
                    return verdict(f'validator {v} archive of range {k} differs from the leader')
            if lead['range_ring']['count'] - 1 not in set(mine) & set(theirs):
                return verdict(f'validator {v} and the leader do not both hold the last range archive')
        elif [row['root'] for row in r.get('archives', [])] != [row['root'] for row in lead.get('archives', [])]:
            return verdict(f'validator {v} archive body roots differ from the leader')
    for v, r in enumerate(observers, VALIDATORS):
        if 'positions' in r and r['positions'] != lead.get('positions'):
            return verdict(f'endpoint {v} range positions differ from the leader')
    exports = exports or export_verdict(directory)
    if exports['status'] != 'agreed':
        return verdict(exports['first_difference'] or f'state exports only from validators {exports["present"]}')
    header = exports['header']
    last = lead['live_cbx']['ranges'][-1]
    if (header['position'], header['node'], header['state_root']) != (last['ordered'], last['node'], last['state_root']):
        return verdict('the state export is not the last executed range')
    words = lead['live_cbx'].get('terminal_market_words_sha256')
    if words is not None and words != header['market_sha256']:
        return verdict('the state export is not the terminal market words the validators hashed')
    return verdict(None, header)


def weight_quorum(weights):
    """committee.cuh configure: the consensus quorum, total - (total - 1) // 3 (7 of 10 for weights 1, 2, 3, 4)."""
    total = sum(weights)
    return total - (total - 1) // 3


def recovery_verdict(directory, weights):
    """The chain's committed state in a run directory, from whatever exports the validators wrote: a clean term
    end's four, or the stop exports of a term that did not end cleanly (module docstring). Returns dict(status,
    present, validators, header, raw, first_difference, groups):

    - 'agreed': all four exported identical states (a clean end, or four stop exports at one position).
    - 'recovered': validators whose consensus weight reaches the quorum (`weights`, weight_quorum) exported
      identical states at one position, the highest such; `validators` names them. Any other export is at another
      position (a validator that stopped behind, or one that executed a range the quorum did not: no such range can
      have been certified, since a certificate needs a quorum of validators that executed it).
    - 'mismatch': two validators exported different states at the same position, or an export is damaged: as at a
      clean end, the market halts on any difference.
    - 'lost': no position holds identical exports of a quorum by weight (too few validators exported, or they
      stopped at different positions): the committed state is not recoverable from the validators.

    header and raw are the chosen export's (raw None when the quorum executed nothing: the state is the term's
    opening, header['executed'] its position)."""
    present, exports = [], {}
    for v in range(VALIDATORS):
        try:
            got = read_export(directory, v)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            return dict(status='mismatch', present=present + [v], validators=[], header=None, raw=None,
                        first_difference=str(error), groups=[])
        if got is not None:
            present.append(v)
            exports[v] = got
    groups = {}
    for v, (header, raw) in exports.items():
        key = (header['position'], header['genesis'], header.get('sha256'), header.get('node'), header.get('state_root'),
               header.get('executed') if raw is None else None)
        groups.setdefault(key, []).append(v)
    listed = [dict(position=key[0], validators=vs, weight=sum(weights[v] for v in vs)) for key, vs in
              sorted(groups.items(), key=lambda item: (item[0][0], item[1]))]
    positions = {}
    for key, vs in groups.items():
        positions.setdefault(key[0], []).append(vs)
    for position, sets in sorted(positions.items()):
        if len(sets) > 1:
            a, b = sorted(sets, key=lambda vs: (-sum(weights[v] for v in vs), vs))[:2]
            (_, ra), (_, rb) = exports[a[0]], exports[b[0]]
            detail = first_word_difference(ra, rb, exports[a[0]][0]['accounts']) if ra and rb else None
            def who(vs):
                return f'validator {vs[0]}' if len(vs) == 1 else f'validators {vs}'
            return dict(status='mismatch', present=present, validators=[], header=None, raw=None, groups=listed,
                        first_difference=f'{who(b)} exported another state than {who(a)} at position {position}'
                                         + (f': {detail}' if detail else ''))
    quorum = weight_quorum(weights)
    chosen = max((key for key, vs in groups.items() if sum(weights[v] for v in vs) >= quorum),
                 key=lambda key: key[0], default=None)
    if chosen is None:
        return dict(status='lost', present=present, validators=[], header=None, raw=None, groups=listed,
                    first_difference=None)
    validators = sorted(groups[chosen])
    header, raw = exports[validators[0]]
    status = 'agreed' if len(validators) == VALIDATORS else 'recovered'
    return dict(status=status, present=present, validators=validators, header=header, raw=raw, groups=listed,
                first_difference=None)



# ---- Background checkpoints (docs/runtime.md) -----------------------------
# Every TC_TERM_CHECKPOINT_S seconds each validator's driver (cb_live_term_gpu.Checkpointer) writes, off the path, its
# committed state after some executed range r (its export, in the layout above, `stop` "checkpoint" and `ranges` the
# ranges executed) and the result certificate of range r - 1 as it holds it (TC/api-cert/v1: a consensus quorum's hot-key
# signatures over (position, node, state root, receipt root); the hot keys are granted by the validators' Falcon keys in
# the term's genesis), into run/checkpoints/r{ranges:012d}/ (state-{v}.bin, certificate-{v}.bin, then state-{v}.json
# last: a header names a whole checkpoint). Every file is synced and renamed into place, the directories synced. They
# are what a whole-box power loss leaves (the term's own exports need its processes): checkpoint_verdict picks the
# newest one a quorum certified, and service.py --recover-checkpoint opens the next chain from it (a manual fallback:
# decisions served as final after it are lost, the window the docs state).
CHECKPOINTS = 'checkpoints'
CHECKPOINT_KEEP = 2       # a validator keeps its newest two checkpoints (the newer may be half written at a loss)


def durable_write(path, data):
    """Write, fsync, rename into place and fsync the directory: on disk once this returns."""
    path = Path(path)
    draft = path.with_name(path.name + '.tmp')
    with draft.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    draft.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint_dir(run, ranges):
    return Path(run) / CHECKPOINTS / f'r{int(ranges):012d}'


def checkpoint_header(role, genesis, market, accounts, raw, last_row):
    """export_header for a checkpoint's words: format v4, or v5 for a TC_CREDIT sink's, or v6 for a TC_ORACLE_CASH
    sink's (the words' length says which); a v3 export's length is refused, as before."""
    header = export_header(role, genesis, market, accounts, raw, last_row, None)
    if header['format'] == FORMAT_V3:
        raise ValueError('state export length does not match its opened slots and settlement record')
    return header


def write_checkpoint(run, role, raw, genesis, market, accounts, last_row, ranges, certificate, taken_at=None):
    """Validator `role`'s checkpoint after `ranges` executed ranges (raw: its export words as bytes; certificate: the
    TC/api-cert/v1 payload of range ranges - 1, or b'' when it held none). Returns the header. Older checkpoints of this
    validator beyond CHECKPOINT_KEEP are removed."""
    directory = checkpoint_dir(run, ranges)
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    header = checkpoint_header(role, genesis, market, accounts, raw, last_row)
    header.update(stop='checkpoint', ranges=int(ranges))
    durable_write(directory / f'state-{role}.bin', raw)
    if certificate:
        durable_write(directory / f'certificate-{role}.bin', certificate)
    durable_write(directory / f'state-{role}.json', json.dumps(dict(
        header, checkpoint=dict(certificate=bool(certificate), taken_at=taken_at))).encode())
    mine = sorted(d for d in (Path(run) / CHECKPOINTS).iterdir() if (d / f'state-{role}.json').exists())
    for old in mine[:-CHECKPOINT_KEEP]:
        for name in (f'state-{role}.json', f'state-{role}.bin', f'certificate-{role}.bin'):
            (old / name).unlink(missing_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
    return header


RAW_FORMAT = 'amoeba-checkpoint-raw/v1'
RAW_FILES = ('raw-{v}.json', 'raw-{v}.state.z', 'raw-{v}.keys.z', 'raw-{v}.falcon.z', 'raw-{v}.changed.z',
             'raw-{v}.wormvm.z', 'certificate-{v}.bin', 'state-{v}.json', 'state-{v}.bin')


def write_raw_checkpoint(run, role, state, keys, layout, genesis, market, accounts, last_row, ranges, certificate,
                         taken_at=None, falcon=b'', changed=b'', worm_vm=b''):
    """Validator `role`'s checkpoint as the driver takes it since 1 December (cb_live_term_gpu.Checkpointer): the raw
    committed state its card copied (sizeof(State) bytes) and the occupied opened-key pool prefix (an older sink's flat
    opened-keys table), both as the copy engine
    brought them to host memory, zlib-compressed, with their layout (checkpoint_export.LAYOUT), the range's row and its
    certificate. No kernel lays the export out while the chain runs; materialize_checkpoints does it on the host, where
    a checkpoint is read. Files: raw-{v}.state.z, raw-{v}.keys.z, certificate-{v}.bin, then raw-{v}.json last (it names
    a whole checkpoint), each synced and renamed into place. Older checkpoints of this validator beyond CHECKPOINT_KEEP
    are removed. zlib releases the interpreter while it compresses (the driver's host loop keeps running).
    `falcon`: the key entries of the Falcon sessions the state names (checkpoint_export.falcon_record's records, read
    from the sink's Falcon key table; docs/keys-and-identity.md), written as
    raw-{v}.falcon.z and hashed in the meta (falcon_sha256) only when there is one: a checkpoint without a Falcon session
    is written as before. `changed`: both ways' changed-key entries of every slot whose root a ROOT_CHANGE moved this
    term (checkpoint_export.changed_record's records; docs/keys-and-identity.md), as raw-{v}.changed.z
    with changed_sha256, only when there is one. `worm_vm`: the blobs an opened v2 bank's registry names, read from the
    sink's arena at the take (worm_vm_section.blob_records' records; worm_vm_host.fetch_blobs), as raw-{v}.wormvm.z
    with worm_vm_sha256, only when there are any (the layout's VM fields, when the sink names them, are in the meta's
    layout with the rest)."""
    import zlib
    directory = checkpoint_dir(run, ranges)
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    durable_write(directory / f'raw-{role}.state.z', zlib.compress(state, 1))
    durable_write(directory / f'raw-{role}.keys.z', zlib.compress(keys, 1))
    if falcon:
        durable_write(directory / f'raw-{role}.falcon.z', zlib.compress(falcon, 1))
    if changed:
        durable_write(directory / f'raw-{role}.changed.z', zlib.compress(changed, 1))
    if worm_vm:
        durable_write(directory / f'raw-{role}.wormvm.z', zlib.compress(worm_vm, 1))
    if certificate:
        durable_write(directory / f'certificate-{role}.bin', certificate)
    meta = dict(format=RAW_FORMAT, validator=role, genesis=genesis, market=market, accounts=accounts,
                ranges=int(ranges), row=dict(last_row), layout=dict(layout), taken_at=taken_at,
                state_sha256=hashlib.sha256(state).hexdigest(), keys_sha256=hashlib.sha256(keys).hexdigest(),
                certificate=bool(certificate))
    if falcon:
        meta['falcon_sha256'] = hashlib.sha256(falcon).hexdigest()
    if changed:
        meta['changed_sha256'] = hashlib.sha256(changed).hexdigest()
    if worm_vm:
        meta['worm_vm_sha256'] = hashlib.sha256(worm_vm).hexdigest()
    durable_write(directory / f'raw-{role}.json', json.dumps(meta).encode())
    mine = sorted(d for d in (Path(run) / CHECKPOINTS).iterdir() if (d / f'raw-{role}.json').exists()
                  or (d / f'state-{role}.json').exists())
    for old in mine[:-CHECKPOINT_KEEP]:
        for name in RAW_FILES:
            (old / name.format(v=role)).unlink(missing_ok=True)
        try:
            old.rmdir()
        except OSError:
            pass
    return meta


def load_raw_checkpoint(directory, v, genesis=None):
    """Validator v's raw checkpoint in `directory` (write_raw_checkpoint), laid out on the host and checked: (header,
    raw), the export header (`stop` "checkpoint", `ranges`, `checkpoint`) and the export's words. Raises ValueError
    (or OSError, zlib.error, KeyError, json.JSONDecodeError) saying why it is not usable:
    - its files are not validator v's (the meta names another validator: a copy of another's files under v's name),
      not of `genesis` (32 bytes, when given), or do not hash to what was written;
    - its words do not give, by the card's commitment computed here (checkpoint_export.snapshot_roots), the state root
      its row names: so a changed word (a balance, an order, a session) is found, whatever the meta says;
    - the keys its term's OPENs installed are not the ones the opened root (bound by the state root) names
      (checkpoint_export.opened_order, in the order of the OPENs' positions the sink's opened-keys table keeps since
      layout version 3): a changed key is found. An older sink's checkpoint is searched for an order, up to
      OPENED_SEARCH_MAX opened slots; past that it is refused.
    The row itself is the validator's own, unsigned: checkpoint_verdict trusts a checkpoint only where a verified
    certificate names exactly its position, node and state root.
    A unified chain's checkpoint is laid out and its root computed in the engine form its own layout names
    (unified_state.checkpoint_house: a spot house's 35-word section headers exactly when it names the house's five
    offsets, contract 21.6), not by this process's TC_TERM_UNIFIED_SPOT_HOUSE: a tool or a process that has not set the
    switch checks a house chain's checkpoint as the card certified it (13 December: AMBA's r884/r885 were refused so)."""
    import unified_state
    meta = json.loads((Path(directory) / f'raw-{v}.json').read_text())
    with unified_state.house_form(unified_state.checkpoint_house(meta.get('layout') if isinstance(meta, dict) else None)):
        return _load_raw_checkpoint(directory, v, genesis, meta)


def _load_raw_checkpoint(directory, v, genesis, meta):
    """load_raw_checkpoint's lay-out and checks of the meta it read, in the engine form that meta's layout names."""
    import zlib
    from checkpoint_export import (CREDIT_LAYOUT_VERSION, FALCON_LAYOUT, ORACLE_LAYOUT, POOL_LAYOUT, POOL_LAYOUT_MARK, ROOT_PAIR_LAYOUT, TRANSFER_LAYOUT,
                                   VM_LAYOUT, VM_AMBA_LAYOUT, VM_STAGING_LAYOUT, validate_vm_layout, SPOT_LAYOUT, validate_spot_layout,
                                   LAYOUT,
                                   LAYOUT_CREDIT, NO_POSITION,
                                   opened_chain, opened_steps,
                                   NO_SETTLEMENT, OPENED_AT, OPENED_SEARCH_MAX, SETTLE, export_words, layout_of,
                                   opened_order, opened_positions, opened_slots, snapshot_roots)
    directory = Path(directory)
    if meta.get('format') != RAW_FORMAT:
        raise ValueError(f'not a {RAW_FORMAT} checkpoint')
    if meta.get('validator') != v:
        raise ValueError(f'raw-{v}.json names validator {meta.get("validator")}: another validator\'s files')
    if genesis is not None and meta.get('genesis') != genesis.hex():
        raise ValueError(f'a checkpoint of genesis {meta.get("genesis")}, not this term\'s')
    state = zlib.decompress((directory / f'raw-{v}.state.z').read_bytes())
    keys = zlib.decompress((directory / f'raw-{v}.keys.z').read_bytes())
    if (hashlib.sha256(state).hexdigest(), hashlib.sha256(keys).hexdigest()) != (
            meta['state_sha256'], meta['keys_sha256']):
        raise ValueError('the raw state or keys do not hash to what was written')
    # The Falcon sessions' key entries (write_raw_checkpoint `falcon`): only a checkpoint holding a Falcon session has them.
    falcon = zlib.decompress((directory / f'raw-{v}.falcon.z').read_bytes()) if 'falcon_sha256' in meta else b''
    if 'falcon_sha256' in meta and hashlib.sha256(falcon).hexdigest() != meta['falcon_sha256']:
        raise ValueError('the Falcon key entries do not hash to what was written')
    # The changed-key entries (write_raw_checkpoint `changed`): only a checkpoint after a ROOT_CHANGE has them.
    changed = zlib.decompress((directory / f'raw-{v}.changed.z').read_bytes()) if 'changed_sha256' in meta else b''
    if 'changed_sha256' in meta and hashlib.sha256(changed).hexdigest() != meta['changed_sha256']:
        raise ValueError('the changed-key entries do not hash to what was written')
    # The v2 bank's blob records (write_raw_checkpoint `worm_vm`): only a checkpoint of an opened bank with a worm.
    worm_vm = zlib.decompress((directory / f'raw-{v}.wormvm.z').read_bytes()) if 'worm_vm_sha256' in meta else b''
    if 'worm_vm_sha256' in meta and hashlib.sha256(worm_vm).hexdigest() != meta['worm_vm_sha256']:
        raise ValueError('the v2 bank\'s blob records do not hash to what was written')
    layout = dict(meta['layout'])
    for name in SETTLE:                       # a version 1 layout written before the record: laid out Open
        layout.setdefault(name, NO_SETTLEMENT)
    for name in OPENED_AT:                    # version 1 or 2: no OPEN positions (the order is searched for)
        layout.setdefault(name, NO_POSITION)
    # A version 4 layout (a TC_CREDIT sink's) also names the credit line's fields: its export is format v5.
    names = LAYOUT_CREDIT if int(layout.get('version', 0)) == CREDIT_LAYOUT_VERSION else LAYOUT
    falcon_fields = {name: int(layout[name]) for name in FALCON_LAYOUT if name in layout}
    pair_fields = {name: int(layout[name]) for name in ROOT_PAIR_LAYOUT if name in layout}
    # A TC_ORACLE_CASH sink's (a version 4 layout's) oracle totals (checkpoint_export.ORACLE_LAYOUT): its export is v6.
    oracle_fields = {name: int(layout[name]) for name in ORACLE_LAYOUT if name in layout}
    pooled = {}
    if 'pool_layout' in layout:
        if layout['pool_layout'] != POOL_LAYOUT_MARK or not all(name in layout for name in POOL_LAYOUT):
            raise ValueError('invalid pooled checkpoint layout')
        pooled = {name: int(layout[name]) for name in POOL_LAYOUT}
    layout = layout_of([int(layout[name]) for name in names])
    layout.update(pooled)
    if len(falcon_fields) == len(FALCON_LAYOUT):   # a sink since 6 December names the mark and way bytes and its table
        layout.update(falcon_fields)
    if len(pair_fields) == len(ROOT_PAIR_LAYOUT):  # and since its root pairs, where an opened key's SLH half is
        layout.update(pair_fields)
    if len(oracle_fields) == len(ORACLE_LAYOUT):   # and a TC_ORACLE_CASH sink's, where the oracle's two totals are
        if names is not LAYOUT_CREDIT:
            raise ValueError('a checkpoint layout naming the oracle totals without the credit line')
        layout.update(oracle_fields)
    if any(name in meta['layout'] for name in TRANSFER_LAYOUT):
        layout.update({name: int(meta['layout'][name]) for name in TRANSFER_LAYOUT})
    # A TC_WORM_VM sink's bank (checkpoint_export.VM_LAYOUT): all of its fields, or none.
    if any(name in meta['layout'] for name in VM_LAYOUT):
        layout.update({name: int(meta['layout'][name]) for name in VM_LAYOUT})
        # A version-2 layout's bridged AMBA (VM_AMBA_LAYOUT): all of them, as the sink wrote them (version 1: none).
        layout.update({name: int(meta['layout'][name]) for name in VM_AMBA_LAYOUT if name in meta['layout']})
        # A version-3 (the unified engine's bank) layout's staging table (VM_STAGING_LAYOUT): the live head's parts.
        layout.update({name: int(meta['layout'][name]) for name in VM_STAGING_LAYOUT if name in meta['layout']})
        validate_vm_layout(layout)
    # A TC_SPOT sink's market fields (checkpoint_export.SPOT_LAYOUT): all of them, or none; its export is FORMAT_SPOT.
    if any(name in meta['layout'] for name in SPOT_LAYOUT):
        layout.update({name: int(meta['layout'][name]) for name in SPOT_LAYOUT})
        validate_spot_layout(layout)
    # A TC_UNIFIED sink's engine block (unified_state.CHECKPOINT_LAYOUT, contract 14.6): all of it, or none; its export
    # is FORMAT_UNIFIED.
    import unified_state
    if any(name in meta['layout'] for name in unified_state.CHECKPOINT_LAYOUT):
        layout.update({name: int(meta['layout'][name]) for name in unified_state.CHECKPOINT_LAYOUT})
        # A spot house's engine (contract 21.6): the house's five offsets too (unified_state.HOUSE_LAYOUT).
        layout.update({name: int(meta['layout'][name]) for name in unified_state.HOUSE_LAYOUT if name in meta['layout']})
        if layout['unified_layout'] != unified_state.CHECKPOINT_MARK:
            raise ValueError('not a unified checkpoint layout')
        unified_state.validate_checkpoint_layout(layout, len(state))
    from checkpoint_export import RANGES_LAYOUT, validate_ranges_layout
    if any(name in meta['layout'] for name in RANGES_LAYOUT):
        if meta['layout'].get('range_claim_format') != RANGES_CLAIMS:
            raise ValueError('legacy single-range checkpoint layout cannot restore claim slots')
        if not all(name in meta['layout'] for name in RANGES_LAYOUT):
            raise ValueError('incomplete range checkpoint layout')
        layout.update({name: int(meta['layout'][name]) for name in RANGES_LAYOUT})
        validate_ranges_layout(layout)
    if 'relist_week' in meta['layout'] or 'relist_terms' in meta['layout']:
        layout.update({name: int(meta['layout'][name]) for name in ('relist_week', 'relist_terms')})
    raw = export_words(state, keys, layout, falcon, changed, worm_vm)
    row = dict(meta['row'])
    header = checkpoint_header(v, meta['genesis'], meta['market'], meta['accounts'], raw, row)
    header.update(stop='checkpoint', ranges=int(meta['ranges']), checkpoint=dict(
        certificate=meta['certificate'], taken_at=meta['taken_at'], laid_out='host'))
    genesis = bytes.fromhex(meta['genesis'])
    expected = bytes.fromhex(row['state_root'])
    roots = snapshot_roots(state, raw, layout, genesis)
    fold = 'all'
    import worm_vm_section as WV
    base_raw = WV.split(raw)[0]               # the record's words end the export before a v2 section
    record = len(base_raw) - 8 * RECORD_WORDS.get(header['format'], 0)
    if expected not in roots and header['format'] in (FORMAT_V7, FORMAT_SPOT, FORMAT_UNIFIED) and 'ranges_layout' not in layout:
        # The same v7 (or spot) layout serves both Format B level commitments. The certified root selects its encoding.
        roots = snapshot_roots(state, raw, layout, genesis, chunked=False)
    elif expected not in roots and 'ranges_layout' not in layout and base_raw[record:record + 8] == struct.pack('<Q', PHASE_FINAL):
        # A sink before 1 December's settled-fold fix: its Final root binds only the first 4,095 settled leaves
        # (checkpoint_export.OLD_SETTLED_FOLD_LEAVES). Accepted as that sink certified it, and said (settled_fold).
        roots, fold = snapshot_roots(state, raw, layout, bytes.fromhex(meta['genesis']), old_fold=True), 'old-4095'
    if expected not in roots:
        raise ValueError('its words do not give the state root its row names (checked on the host)')
    paired = {}                               # {account: SLH half} of its OPEN_PAIRs, and its changed slots
    slots, opened_root = opened_slots(raw, layout.get('u_accounts', layout['accounts_cap']), paired)
    if 'changed_keys_address' in layout:
        # A root pair layout (docs/keys-and-identity.md): every OPEN, OPEN_PAIR and ROOT_CHANGE of
        # the term from the tables, by position. A slot changed three times or more this term lost a step: its keys are
        # then bound only by a consensus quorum's identical copies (checkpoint_verdict), which the header says.
        steps, complete = opened_steps(state, keys, layout, changed, bytes.fromhex(meta['genesis'])[:8])
        if complete and opened_chain(steps) != opened_root:
            raise ValueError(f'its {len(steps)} OPENs and root changes are not the ones its opened root binds')
        header['checkpoint'].update(state_root='host', opened=len(slots), settled_fold=fold,
                                    opened_keys='host' if complete else 'agreement')
        return header, raw
    if paired.pop('changed', None):
        raise ValueError('a checkpoint holding a changed root under a layout that names no changed-key table')
    positions = opened_positions(keys, layout, [a for a, _ in slots])
    if opened_order(slots, opened_root, positions, paired) is None:
        raise ValueError(f'its {len(slots)} opened keys are not the ones its opened root binds in its OPENs\' order'
                         if positions is not None or len(slots) <= OPENED_SEARCH_MAX else
                         f'{len(slots)} slots opened this term by a sink that keeps no OPEN positions (layout '
                         f'{layout["version"]}): more than the {OPENED_SEARCH_MAX} whose keys the host binds by search')
    header['checkpoint'].update(state_root='host', opened=len(slots), settled_fold=fold)
    return header, raw


def materialize_checkpoints(run):
    """Lay out every raw checkpoint of a run directory (write_raw_checkpoint) as the export the term end writes
    (state-{v}.bin/json, `stop` "checkpoint", `ranges`; checkpoint_export.export_words), where none is yet, for an
    operator to read; only those whose words give their row's state root (load_raw_checkpoint). Returns what could not
    be laid out ([text]). checkpoint_verdict does not read these files: it lays every raw checkpoint out again."""
    import zlib
    problems = []
    for directory in sorted((Path(run) / CHECKPOINTS).glob('r*')):
        for meta_path in sorted(directory.glob('raw-[0-3].json')):
            v = int(meta_path.name[4])
            if (directory / f'state-{v}.json').exists():
                continue
            try:
                header, raw = load_raw_checkpoint(directory, v)
                durable_write(directory / f'state-{v}.bin', raw)
                durable_write(directory / f'state-{v}.json', json.dumps(header).encode())
            except (ValueError, KeyError, TypeError, OSError, zlib.error, json.JSONDecodeError) as error:
                problems.append(f'{directory.name} validator {v}: {error}')
    return problems


def checkpoint_verdict(run, weights, verify, genesis=None):
    """The newest usable checkpoint of a run directory (run/checkpoints), for a manual fallback after the term's own
    exports are lost. `verify(payload)` checks a TC/api-cert/v1 payload with the term's hot keys and weights
    (service.verify_certificate) and returns (cert, reason); `genesis`: the term's genesis id (32 bytes).

    Only the certified path recovers (source 'checkpoint-certified'). In each directory, newest first:
    - every validator's raw checkpoint is laid out on the host and its state root computed from its words
      (load_raw_checkpoint): a copy whose words do not give its row's root, another validator's files under its
      name, damaged files, are rejected, each with its reason in `skipped`, and the others are still used;
    - every certificate file of the directory is verified (any of them may certify any copy: it is a quorum's
      signatures, not its holder's); a copy is certified when a verified certificate names exactly its position, node
      and state root, so the words it gives are the state a consensus quorum signed;
    - the certified copies are the recovery. They can differ only in what the state root does not hash (nothing but
      their opened keys, which load_raw_checkpoint binds too); if they still differ, the copies holding a consensus
      quorum by weight are taken, else the directory is skipped. Two verified certificates of one position that name
      different results halt (status 'mismatch': a quorum signed two results).
    A directory with no certified copy is skipped for the next older one. A quorum of identical but uncertified copies
    is noted, not used: unsigned files prove nothing (a copy of one validator's files under the others' names makes
    one). An export-format checkpoint (state-{v} with no raw files: written before 1 December) has no snapshot to
    compute its root from and is not used.

    Returns recovery_verdict's dict with status 'recovered' plus `source`, `checkpoint` (the directory), `certificate`
    (the verified fields) and `skipped`; status 'mismatch'; None when the run holds no checkpoint; else status 'lost'
    with `skipped` saying why each was not used."""
    import zlib
    root = Path(run) / CHECKPOINTS
    directories = sorted((d for d in root.iterdir() if d.is_dir()), reverse=True) if root.exists() else []
    if not directories:
        return None
    skipped, quorum = [], weight_quorum(weights)
    for directory in directories:
        name = directory.name
        copies = {}
        for v in range(VALIDATORS):
            if not (directory / f'raw-{v}.json').exists():
                if (directory / f'state-{v}.json').exists():
                    skipped.append(f'{name} validator {v}: an export-format checkpoint (no snapshot): its root '
                                   f'cannot be checked, not used')
                continue
            try:
                copies[v] = load_raw_checkpoint(directory, v, genesis)
            except (ValueError, KeyError, TypeError, OSError, zlib.error, json.JSONDecodeError) as error:
                skipped.append(f'{name} validator {v}: {error}')
        certs = []
        for v in range(VALIDATORS):
            path = directory / f'certificate-{v}.bin'
            if path.exists():
                cert, reason = verify(path.read_bytes())
                if cert is None:
                    skipped.append(f'{name} certificate-{v}.bin: {reason}')
                else:
                    certs.append(cert)
        results = {}
        for cert in certs:
            results.setdefault(cert['position'], {})[(cert['node'], cert['stateRoot'])] = cert
        if any(len(named) > 1 for named in results.values()):
            return dict(status='mismatch', present=sorted(copies), validators=[], header=None, raw=None, groups=[],
                        first_difference=f'{name}: verified certificates of one position name different results',
                        source='checkpoint-certified', checkpoint=name, certificate=None, skipped=skipped)
        certified = {}
        for v, (header, raw) in copies.items():
            cert = results.get(header['position'], {}).get((header['node'], header['state_root']))
            if cert is None:
                skipped.append(f'{name} validator {v}: no verified certificate names its position, node and state root')
            else:
                certified[v] = (header, raw, cert)
        groups = {}
        for v, (header, raw, cert) in certified.items():
            groups.setdefault(raw, []).append(v)
        listed = [dict(position=certified[vs[0]][0]['position'], validators=vs, weight=sum(weights[v] for v in vs))
                  for vs in groups.values()]
        chosen = None
        # Copies whose opened keys the host could not rebind (opened_keys 'agreement': a slot changed three times or
        # more this term) are used only when a consensus quorum by weight holds the same words.
        unbound = {raw for v, (header, raw, cert) in certified.items()
                   if header['checkpoint'].get('opened_keys') == 'agreement'}
        if len(groups) == 1 and not (unbound and sum(weights[v] for v in next(iter(groups.values()))) < quorum):
            chosen = next(iter(groups.values()))
        elif len(groups) == 1:
            skipped.append(f'{name}: its opened keys are bound only by a consensus quorum\'s identical copies, and '
                           f'{listed} hold less')
        elif groups:
            best = max(groups.values(), key=lambda vs: sum(weights[v] for v in vs))
            if sum(weights[v] for v in best) >= quorum:
                chosen = best
                for vs in groups.values():
                    if vs is not best:
                        skipped.append(f'{name} validators {vs}: certified, but other words than the quorum\'s {best}')
            else:
                skipped.append(f'{name}: certified copies differ and no consensus quorum holds one: {listed}')
        if chosen is not None:
            header, raw, cert = certified[chosen[0]]
            return dict(status='recovered', present=sorted(copies), validators=sorted(chosen), header=header, raw=raw,
                        groups=listed, first_difference=None, source='checkpoint-certified', checkpoint=name,
                        certificate=cert, skipped=skipped)
        same = {}
        for v, (header, raw) in copies.items():
            same.setdefault(raw, []).append(v)
        held = [vs for vs in same.values() if sum(weights[v] for v in vs) >= quorum]
        skipped.append(f'{name}: no certified checkpoint' + (
            f' (validators {held[0]} wrote identical uncertified ones: unsigned copies are not used)' if held else ''))
    return dict(status='lost', skipped=skipped)


# ---- The term-end statement (docs/runtime.md) ------------------------------------
# Each validator's card signs, with its hot key (receipts purpose), at every term end (clean or not):
#   "amoeba/tensor/term-end/v1" (zero-padded to 32) || chain id (32) || term genesis (32) || end position (u64 LE)
#   || end node (32) || export hash (32) || root-keys digest (32) || next validator set (32)        (232 bytes)
# (pinned/sink/tests/core_b_live_sink.cu tc_live_sink_end_fields, pinned/ordering/.../core_b_result_certificate.cuh
# tc_term_end_sign). The export hash is the next term's opening hash (service/genesis.py opening_hash) of the
# validator's committed state (opening_hash_of_export below gives the same bytes from the export); the root-keys
# digest commits to every account slot's Falcon key; the next validator set (validator_set_hash) to the next term's
# committee, so a validator that lost its memory-only key rejoins with a fresh one the others' quorum admitted. The
# validator's driver writes end-{v}.json beside its export.
# The next term's sink opens only from an opening proved by a weight quorum of these (tc_live_sink_check_opening);
# the gateway gathers them into the term's opening-proof.bin (proof_bytes).
END_FORMAT = 'amoeba-term-end/v1'
END_MESSAGE_BYTES = 232
SET_BYTES = VALIDATORS * (FALCON_PUBLIC + 8)    # a committee as a configuration holds it: N x (Falcon key, weight u64)
GRANT_BYTES = 32 + 8 + 4 + 713          # traffic/fixture.py HOT_GRANT_BYTES (hot_key.cuh: Falcon signatures up to 713 bytes)


def pad32(text):
    return text.encode().ljust(32, b'\0')


# The opening's bridge recipients section (core_b_live_sink.cu opening_digest). The card's pad_domain keeps a domain's
# first 32 bytes and this name is 39 long, so the card hashes 'amoeba/dev-service/bridge-recipi': hashed here exactly
# so (pad32 would hash all 39 and no term-end statement would match; found on the cards 6 December).
BRIDGE_RECIPIENTS_DOMAIN = b'amoeba/dev-service/bridge-recipients/v1'[:32]


def end_message(chain, genesis, position, node, export_hash, roots, next_set):
    return (pad32('amoeba/tensor/term-end/v1') + chain + genesis + struct.pack('<Q', position) + node + export_hash
            + roots + next_set)


NEXT_SET_FILE, NEXT_SET_FORMAT = 'next-validators.json', 'amoeba-next-validators/v1'   # the key holders' interface


IDENTITY_MARK, IDENTITY_DOMAIN, IDENTITY_KEY_BYTES = b'VSLHID01', 'amoeba/tensor/validator-slh/v1', 32
IDENTITIES_BYTES = VALIDATORS * IDENTITY_KEY_BYTES
NEXT_BYTES = SET_BYTES + 8 + IDENTITIES_BYTES   # core_b_live_sink.cu term_end::NEXT_BYTES: rows, flag, identity keys
SLH_SIGNATURE_BYTES = 7856
SLH_MARK = b'SLHSIGS1'                          # the opening proof's SLH trailer (tc_live_sink_check_opening)


def validator_set_hash(section, identities=None):
    """sha256(pad32("amoeba/tensor/next-validators/v1") || N u32 || the committee rows [|| pad32(IDENTITY_DOMAIN) || the
    N identity keys]): `section` N x (897-byte key, weight u64), the configuration's encoding; `identities` the
    committee's identity keys (N x 32 bytes) when it has them (validator_keys.set_digest; core_b_live_sink.cu
    term_end::validator_set; docs/keys-and-identity.md)."""
    if len(section) != SET_BYTES:
        raise ValueError('a validator set is N rows of a Falcon key and a weight')
    if identities is not None and len(identities) != IDENTITIES_BYTES:
        raise ValueError('identity keys are N x 32 bytes')
    return hashlib.sha256(pad32('amoeba/tensor/next-validators/v1') + struct.pack('<I', VALIDATORS) + section +
                          (pad32(IDENTITY_DOMAIN) + identities if identities is not None else b'')).digest()


def next_set_document(section, identities=None):
    """A <run>/next-validators.json (validator_keys.next_set's shape) of committee rows and identity keys."""
    rows = [section[i * (FALCON_PUBLIC + 8):(i + 1) * (FALCON_PUBLIC + 8)] for i in range(VALIDATORS)]
    keys = [identities[i * IDENTITY_KEY_BYTES:(i + 1) * IDENTITY_KEY_BYTES] for i in range(VALIDATORS)] \
        if identities is not None else None
    return dict(format=NEXT_SET_FORMAT, digest=validator_set_hash(section, identities).hex(),
                validators=[dict(index=i, falcon=r[:FALCON_PUBLIC].hex(), weight=struct.unpack_from('<Q', r, FALCON_PUBLIC)[0],
                                 falcon_sha256=hashlib.sha256(r[:FALCON_PUBLIC]).hexdigest(),
                                 **({'slh': keys[i].hex()} if keys else {})) for i, r in enumerate(rows)])


def read_next_set(path, identities=False):
    """The committee rows of a next-validators.json (its digest checked), or None when there is none or it is not one;
    with `identities`, (rows, identity keys (N x 32 bytes) or None)."""
    path = Path(path)
    if not path.exists():
        return (None, None) if identities else None
    try:
        data = json.loads(path.read_text())
        rows = sorted(data['validators'], key=lambda v: v['index'])
        section = b''.join(bytes.fromhex(v['falcon']) + struct.pack('<Q', int(v['weight'])) for v in rows)
        named = [v.get('slh') for v in rows]
        keys = b''.join(bytes.fromhex(k) for k in named) if all(named) else None
        if any(named) and keys is None:
            raise ValueError('identity keys for some validators only')
        if data.get('format') != NEXT_SET_FORMAT or [v['index'] for v in rows] != list(range(VALIDATORS)) or \
                validator_set_hash(section, keys).hex() != data['digest']:
            return (None, None) if identities else None
        return (section, keys) if identities else section
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return (None, None) if identities else None


def next_buffer(section, identities):
    """The next committee as tc_live_sink_end_fields takes it (NEXT_BYTES): rows, u64 1 and the identity keys when there
    are some (else u64 0 and zeros)."""
    return section + struct.pack('<Q', 1 if identities else 0) + (identities or bytes(IDENTITIES_BYTES))


def authority_identity(authority):
    """A description's identity section (N x 32 bytes: the validators' SLH-DSA identity keys, last, before IDENTITY_MARK;
    runtime/genesis.cuh), or None."""
    if len(authority) >= IDENTITIES_BYTES + 8 and authority[-8:] == IDENTITY_MARK:
        return bytes(authority[-IDENTITIES_BYTES - 8:-8])
    return None


def authority_validators(authority, roots):
    """A genesis authority's committee rows (validator_set_hash's input)."""
    markets = struct.unpack_from('<I', authority, 72)[0]
    at = 76 + 4 * markets + roots * FALCON_PUBLIC
    return authority[at:at + SET_BYTES]


def end_fields(message):
    if len(message) != END_MESSAGE_BYTES or message[:32] != pad32('amoeba/tensor/term-end/v1'):
        raise ValueError('not a term-end statement')
    return dict(chain=message[32:64], genesis=message[64:96], position=struct.unpack_from('<Q', message, 96)[0],
                node=message[104:136], export_hash=message[136:168], roots=message[168:200], next_set=message[200:232])


def write_end_statement(directory, role, message, signature, slh=None, deprecated=None, relist=None):
    """end-{v}.json: the statement, its hot-key signature, its identity key's SLH-DSA signature over the same message
    (when the validator has one) and the next term's deprecated set the export hash binds (when not zero)."""
    atomic_write(Path(directory) / f'end-{role}.json', json.dumps(dict(
        format=END_FORMAT, validator=role, message=message.hex(), signature=signature.hex(),
        **({'relist': relist} if relist is not None else {}),
        **({'slh': slh.hex()} if slh else {}), **({'deprecated': int(deprecated)} if deprecated else {}))).encode())


def read_end_statements(directory):
    """{validator: (fields, message, signature)} of the end-{v}.json files a run directory holds."""
    out = {}
    for v in range(VALIDATORS):
        path = Path(directory) / f'end-{v}.json'
        if not path.exists():
            continue
        try:
            d = json.loads(path.read_text())
            message, signature = bytes.fromhex(d['message']), bytes.fromhex(d['signature'])
            if d.get('format') != END_FORMAT or d.get('validator') != v or len(signature) != 64:
                continue
            fields = end_fields(message)
            slh = bytes.fromhex(d['slh']) if d.get('slh') else None
            if slh is not None and len(slh) != SLH_SIGNATURE_BYTES:
                continue
            if 'relist' in d:
                relist_words(d['relist'])
                fields['relist'] = {key: d['relist'][key] for key in ('week_number', 'expiry_ts', 'terms')}
            fields.update(slh=slh, deprecated=int(d.get('deprecated') or 0))
            out[v] = (fields, message, signature)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return out


def roots_digest(keys, slh=None):
    """H("amoeba/tensor/root-keys/v1", count u64, each slot's leaf): `keys` the slots' 897-byte keys (zeros: keyless),
    as tc_live_sink_root_leaves and roots_digest on the card. A slot's leaf is sha256(key), or sha256(key || SLH half)
    for a paired root (`slh`: the slots' 32-byte SLH-DSA halves, all zero for a Falcon-only root; None: none paired)."""
    h = hashlib.sha256(pad32('amoeba/tensor/root-keys/v1') + struct.pack('<Q', len(keys)))
    for i, k in enumerate(keys):
        half = slh[i] if slh is not None else b''
        h.update(hashlib.sha256(k + (half if any(half) else b'')).digest())
    return h.digest()


DEPRECATION_MARK = b'DEPRECA1'   # runtime/genesis.cuh: the description's deprecation section ends with it


def authority_sections(authority, roots, validators=VALIDATORS):
    """A genesis authority's optional sections after its grants (runtime/genesis.cuh): (where the grants end, the SLH
    section's bytes or None, {market id: deprecated set} or None). The deprecation section (a u32 set per listed market,
    bit 1 << scheme id, then DEPRECATION_MARK; docs/keys-and-identity.md) ends the authority; the
    SLH section (roots x 32 bytes; docs/keys-and-identity.md) comes before it. ValueError for any other
    length."""
    version, markets = struct.unpack_from('<I', authority, 32)[0], struct.unpack_from('<I', authority, 72)[0]
    if authority_identity(authority) is not None:      # the identity section, last of all (authority_identity)
        authority = authority[:-IDENTITIES_BYTES - 8]
    listed = 12 * markets + 24 if version == 3 else (12 if version == 2 else 4) * markets   # genesis.cuh market_bytes
    end = 76 + listed + roots * FALCON_PUBLIC + validators * (FALCON_PUBLIC + 8) + validators * GRANT_BYTES
    length, deprecated = len(authority), None
    if length >= end + 4 * markets + 8 and authority[-8:] == DEPRECATION_MARK:
        length -= 4 * markets + 8
        ids = struct.unpack_from(f'<{markets}I', authority, 76)
        deprecated = dict(zip(ids, struct.unpack_from(f'<{markets}I', authority, length)))
    if length == end:
        return end, None, deprecated
    if length == end + roots * SLH_BYTES:
        return end, bytes(authority[end:length]), deprecated
    raise ValueError('the authority does not end with its grants (and an SLH or a deprecation section)')


def authority_root_slh(authority, roots, validators=VALIDATORS):
    """The account slots' SLH-DSA halves of a genesis authority: its SLH section (roots x 32 bytes after the grants,
    present only when a root is paired: runtime/genesis.cuh, docs/keys-and-identity.md), else zeros."""
    _, slh, _ = authority_sections(authority, roots, validators)
    if slh is not None:
        return [slh[i * SLH_BYTES:(i + 1) * SLH_BYTES] for i in range(roots)]
    return [bytes(SLH_BYTES)] * roots


def authority_root_keys(authority, roots):
    """The account slots' Falcon keys of a genesis authority (the configuration after its markets)."""
    markets = struct.unpack_from('<I', authority, 72)[0]
    at = 76 + 4 * markets
    return [authority[at + i * FALCON_PUBLIC:at + (i + 1) * FALCON_PUBLIC] for i in range(roots)]


def bridge_recipient(chain_id, root_public):
    """bridge_validators.recipient / core_b_live_sink.cu bridge_recipient_hash."""
    return hashlib.sha256(b'amoeba/bridge/recipient/v2' + chain_id + root_public).digest()


def carried_bridge_recipients(manifest, chain_state, authority, chain_id):
    """The immutable 32-byte bridge recipients ({str(account): hex}) carried into the next term for every account that
    ran ROOT_CHANGE in this term or any earlier term: manifest's carried map plus each slot in chain_state['changed']
    not already pinned, derived from its initial opening key (opened_init, if opened and changed in the same term) or
    its key in this term's genesis authority."""
    out = dict(manifest.get('bridge_recipients') or {})
    changed = (chain_state or {}).get('changed') or {}
    if not changed:
        return out
    opened_init = (chain_state or {}).get('opened_init') or {}
    roots = manifest.get('accounts') or len(manifest.get('collateral') or ())
    genesis_keys = None
    for a in sorted(changed, key=int):
        if a in out:
            continue
        if a in opened_init:
            prev_key = bytes.fromhex(opened_init[a])
        elif a in (manifest.get('opened') or {}):
            prev_key = bytes.fromhex(manifest['opened'][a])
        elif a in (manifest.get('changed') or {}):
            prev_key = bytes.fromhex(manifest['changed'][a])
        elif a == '0' and manifest.get('service_root'):
            prev_key = bytes.fromhex(manifest['service_root'])
        else:
            if genesis_keys is None:
                if authority is None:
                    raise ValueError(f'slot {a} ran ROOT_CHANGE without authority bytes to derive its bridge recipient')
                genesis_keys = authority_root_keys(authority, roots)
            prev_key = genesis_keys[int(a)]
        if len(prev_key) != FALCON_PUBLIC or prev_key[0] != 9:
            raise ValueError(f'slot {a} has no initial Falcon key for its bridge recipient')
        out[a] = bridge_recipient(chain_id, prev_key).hex()
    return out


def opening_hash_of_export(raw, accounts, roots, chain, test_faucet, bridge_recipients=None, deprecated=None, activation=None,
                           upgrade=None, relist=None):
    """service/genesis.py opening_hash of the opening the next term takes from this export (the chain id it names,
    the faucet flag it keeps): the export's words in opening_hash's layout. A v5 export's credit line (TC_CREDIT) is
    hashed right after the faucet flag, four u64 (credit_owner None as CREDIT_NONE), and a v6 export's oracle totals
    (TC_ORACLE_CASH) right after it, two u64 [oracle_in, oracle_out], as the card's opening_digest. `activation`: a
    base-format export's successor takes that registry (zero lanes); `upgrade`: a v7 export's successor takes that
    registry G' (upgrade_section: docs/markets.md). A TC_WORM_VM export's v2
    section is bound last (worm_vm_section.opening_binding: its carried manifest head with `chain` in its chain field,
    the units, the mark's oracle position, the margin), as the card's opening_digest binds an opened bank; it is
    split off first, so an activation or an upgrade sees the transfer section last."""
    import worm_vm_section as WV
    if relist is not None and (is_spot(raw) or activation is not None or upgrade is not None):
        raise ValueError('weekly re-list requires a futures term with unchanged transfer registry')
    if is_spot(raw):
        import spot_state
        return spot_state.opening_hash_of_export(raw, accounts, roots, chain, test_faucet, bridge_recipients,
                                                 deprecated, activation, upgrade)
    if is_unified(raw):
        # One chain, every market a section (contract 14.5): no transfer section to activate or upgrade.
        if activation is not None or upgrade is not None:
            raise ValueError('a unified chain has no transfer registry: nothing activates or upgrades')
        import unified_state
        return unified_state.opening_hash_of_export(raw, accounts, roots, chain, test_faucet, bridge_recipients,
                                                    deprecated)
    raw, vm = WV.split(raw)
    capped_section = b''
    if activation is not None or upgrade is not None:
        prior = parse(raw, accounts, roots)
        capped = prior.get('capped')
        if capped is not None:
            capped_section = range_section(capped, roots)
            raw = raw[:-len(capped_section)]
    if upgrade is not None:
        if activation is not None:
            raise ValueError('a term end activates or upgrades, not both')
        section = prior.get('transferSection')
        if not section or not raw.endswith(section):
            raise ValueError('a registry upgrade needs an activated (v7) predecessor')
        raw = raw[:len(raw) - len(section)] + upgrade_section(section, upgrade)
    if activation is not None:
        if 'transferSection' in prior:
            raise ValueError('the market already activated transfers')
        base = 6 if 'oracle' in prior else 5 if 'credit_owner' in prior else 4
        new = initial_transfer(activation, base)
        from bridge_validators import parse_group
        local = next((m for m,r,c in parse_group(activation)['peers'] if c == chain and r == roots), None)
        if local is None or test_faucet:
            raise ValueError('activation differs from the funded predecessor')
        raw += encode_transfer(new, local, roots, [row[1] for row in prior['rows']], False)
    raw += capped_section + vm
    chain_state = parse(raw, accounts, roots)
    if 'transferSection' in chain_state:
        if test_faucet:
            raise ValueError('a transfer opening cannot carry a faucet')
        section = chain_state['transferSection']
        n = struct.unpack_from('<Q', section, 16)[0]
        local = next((struct.unpack_from('<I', section, at)[0] for at in range(64, 64+120*n, 120)
                      if section[at+8:at+40] == chain), None)
        if local is None:
            raise ValueError('transfer opening is missing its permanent chain')
        parse(raw, accounts, roots, market=local)
    out = bytearray(pad32('amoeba/dev-service/opening/v2') + struct.pack('<QQ', roots, len(chain_state['resting']))
                    + chain + struct.pack('<Q', chain_state['executed']))
    for n, c, s, r in chain_state['rows']:
        out += struct.pack('<QQQQ', n & (1 << 64) - 1, c & ((1 << 64) - 1), s, r)
    for o in chain_state['resting']:
        out += struct.pack('<QQQQ', o['side'] * 1024 + o['price'], o['position'], o['account'], o['remaining'])
    out += bytes([1 if test_faucet else 0])
    if 'credit_owner' in chain_state:     # a TC_CREDIT sink's export: the credit line after the faucet flag
        out += struct.pack(f'<{CREDIT_WORDS}Q', *credit_words(chain_state))
    if chain_state.get('oracle') is not None:   # a TC_ORACLE_CASH sink's export: the oracle's totals after the line
        out += struct.pack(f'<{ORACLE_WORDS}Q', *oracle_words(chain_state['oracle']))
    out += chain_state.get('transferSection', b'')
    for a in range(roots):
        out += struct.pack('<QQQ', *(chain_state['cursors'].get(str(a)) or (0, 0, 0)))
    out += struct.pack('<Q', len(chain_state['sessions']))
    for v in chain_state['sessions']:   # 9 words a session (a Falcon session's key hash, not its key words)
        out += struct.pack('<9Q', session_word0(v), v['id'], v['granted_at'],
                           *struct.unpack('<4Q', bytes.fromhex(v['key'])), v['top'], v['used'])
    if relist is not None:
        check_relist(chain_state, relist)
    elif chain_state['settlement']:          # a Closed or Final market's record; an Open market's hash is as before
        out += struct.pack(f'<{SETTLE_WORDS}Q', *settlement_words(chain_state['settlement']))
    if bridge_recipients:
        items = sorted(((int(a), bytes.fromhex(r)) for a, r in bridge_recipients.items()), key=lambda x: x[0])
        out += BRIDGE_RECIPIENTS_DOMAIN + struct.pack('<Q', len(items))
        for a, who in items:
            out += struct.pack('<Q', a) + who
    # The next term's deprecated set (docs/keys-and-identity.md): `deprecated` as the statements sign it
    # (the export's own, with a deprecation its validators were asked to add), else the export's; only when not zero.
    deprecated = int(chain_state.get('deprecated') or 0) if deprecated is None else int(deprecated)
    if deprecated:
        out += pad32('amoeba/tensor/deprecated/v1') + struct.pack('<I', deprecated)
    if chain_state.get('worm_vm'):        # a TC_WORM_VM market's opened bank, last (term_end::opening_digest)
        out += WV.opening_binding(bytes.fromhex(chain_state['worm_vm']), chain)
    contract = relist if relist is not None else chain_state.get('relist')
    if contract:
        out += relist_binding(contract)
    if 'capped' in chain_state:
        out += range_binding(chain_state['capped'], roots, chain_state['resting'])
    return hashlib.sha256(bytes(out)).digest()


def proof_bytes(term, link=None, nonce=None):
    """A term's opening-proof.bin (tc_live_sink_check_opening): the term number, then for an opening that carries a
    chain the previous term's end (`link`: previous genesis, configuration identity, committee rows, anchor position
    and node, export hash, root-keys digest, next validator set, the 4 grants, the signatures [signer, hex]); for a
    chain's first term with a chain nonce (genesis.py network), the nonce (32 bytes), which the card takes into the
    network field it recomputes (a wrong one does not match it)."""
    if link is None:
        return struct.pack('<Q', term) + (bytes.fromhex(nonce) if nonce else b'')
    signatures = sorted(link['signatures'], key=lambda e: e[0])
    out = (struct.pack('<Q', term) + bytes.fromhex(link['previous']) + bytes.fromhex(link['configuration'])
           + bytes.fromhex(link['validators']) + struct.pack('<Q', link['position']) + bytes.fromhex(link['node'])
           + bytes.fromhex(link['export_hash']) + bytes.fromhex(link['roots']) + bytes.fromhex(link['next_set'])
           + bytes.fromhex(link['grants']) + struct.pack('<I', len(signatures)))
    for signer, signature in signatures:
        out += struct.pack('<I', signer) + bytes.fromhex(signature)
    # The SLH trailer (docs/keys-and-identity.md): the ending committee's identity keys and their
    # signatures over the same term-end message, in increasing signer order.
    if link.get('identities'):
        slh = sorted(link.get('slh') or [], key=lambda e: e[0])
        out += SLH_MARK + bytes.fromhex(link['identities']) + struct.pack('<I', len(slh))
        for signer, signature in slh:
            out += struct.pack('<I', signer) + bytes.fromhex(signature)
    return out


def parse_proof(raw, validators=VALIDATORS):
    term = struct.unpack_from('<Q', raw)[0]
    if len(raw) == 8:
        return dict(term=term, link=None, nonce=None)
    if len(raw) == 40:                       # a chain's first term with its chain nonce
        return dict(term=term, link=None, nonce=raw[8:40].hex())
    a = 72 + SET_BYTES
    head = a + 8 + 32 + 32 + 32 + 32
    grants = raw[head:head + validators * GRANT_BYTES]
    count = struct.unpack_from('<I', raw, head + validators * GRANT_BYTES)[0]
    at = head + validators * GRANT_BYTES + 4
    end = at + 68 * count
    trailer = {}
    if len(raw) > end:
        if raw[end:end + 8] != SLH_MARK or len(raw) < end + 8 + IDENTITIES_BYTES + 4:
            raise ValueError('the opening proof has bytes after its signatures that are no SLH trailer')
        keys = raw[end + 8:end + 8 + IDENTITIES_BYTES]
        n = struct.unpack_from('<I', raw, end + 8 + IDENTITIES_BYTES)[0]
        first = end + 8 + IDENTITIES_BYTES + 4
        if len(raw) != first + (4 + SLH_SIGNATURE_BYTES) * n:
            raise ValueError('the opening proof\'s SLH trailer does not hold its signatures')
        step = 4 + SLH_SIGNATURE_BYTES
        trailer = dict(identities=keys.hex(), slh=[(struct.unpack_from('<I', raw, first + step * i)[0],
                                                    raw[first + step * i + 4:first + step * (i + 1)].hex())
                                                   for i in range(n)])
    elif len(raw) != end:
        raise ValueError('the opening proof does not hold its signatures')
    signatures = [(struct.unpack_from('<I', raw, at + 68 * i)[0], raw[at + 68 * i + 4:at + 68 * i + 68].hex())
                  for i in range(count)]
    return dict(term=term, link=dict(previous=raw[8:40].hex(), configuration=raw[40:72].hex(),
                                     validators=raw[72:a].hex(), position=struct.unpack_from('<Q', raw, a)[0],
                                     node=raw[a + 8:a + 40].hex(), export_hash=raw[a + 40:a + 72].hex(),
                                     roots=raw[a + 72:a + 104].hex(), next_set=raw[a + 104:a + 136].hex(),
                                     grants=grants.hex(), signatures=signatures, **trailer))


def transfer_hash(section):
    return hashlib.sha256(pad32('amoeba/xfer/state/v1') + section).digest()


def transfer_suffix(raw, record_at):
    """Find X only after walking the authority and an exact v4/v5/v6 record."""
    length = len(raw) - record_at
    if length in (0, 48, 80, 96):
        return b''
    for base, size in ((4, 48), (5, 80), (6, 96)):
        section = raw[record_at + size:]
        if section[:8] == b'AMXFER01' and len(section) >= 80 and struct.unpack_from('<Q', section, 8)[0] == base:
            return section
    raise ValueError('unknown service state suffix')


# A spot market's transfer section (spot_state.py; docs/markets.md): its base
# format names the spot export (not 4, 5 or 6), its lanes move the quote side (USDC), and it never holds par rows.
SPOT_TRANSFER_BASE = 8


def decode_transfer(section, market, roots, collateral, final_short, group=None, spot=False):
    """Validate X. Supplying the trusted G also resolves the successor manifest's registry. `spot`: a spot market's X
    (base SPOT_TRANSFER_BASE, `collateral` its quote column)."""
    from bridge_validators import parse_group
    if len(section) < 80 or section[:8] != b'AMXFER01' or section[-8:] != b'AMXEND01':
        raise ValueError('invalid transfer section markers')
    base, n, k = struct.unpack_from('<QQQ', section, 8)
    if (base not in ((SPOT_TRANSFER_BASE,) if spot else (4, 5, 6)) or n == 0 or len(section) != 80 + 120*n + 16*k or
            struct.unpack_from('<Q', section, len(section)-16)[0] != len(section)):
        raise ValueError('invalid transfer section length or base')
    gid = section[32:64]
    peers, lanes, par = [], [], []
    for i in range(n):
        at = 64 + 120*i
        peer = struct.unpack_from('<II32s', section, at)
        out, inc, lo, hi, il, ih, tip = struct.unpack_from('<6Q32s', section, at + 40)
        sent, received = lo + (hi << 64), il + (ih << 64)
        if (not peer[1] or (peers and peer[0] <= peers[-1][0]) or
                not out <= sent <= out << 62 or not inc <= received <= inc << 62 or
                bool(out) != any(tip) or (peer[0] == market and (out or inc or peer[1] != roots))):
            raise ValueError('invalid transfer lane')
        peers.append(peer)
        lanes.append(dict(marketId=peer[0], outSeq=str(out), inSeq=str(inc), outTo=str(sent),
                          inFrom=str(received), outTip=tip.hex()))
    if len({p[2] for p in peers}) != n or (market is not None and market not in {p[0] for p in peers}):
        raise ValueError('invalid local registry')
    if k and not final_short:
        raise ValueError('par outside Final short')
    for account, atoms in struct.iter_unpack('<QQ', section[64+120*n:-16]):
        if (account >= roots or (par and account <= par[-1]['account']) or
                not 0 < atoms <= collateral[account]):
            raise ValueError('invalid par row')
        par.append(dict(account=account, atoms=str(atoms)))
    result = dict(baseFormat=base, lanes=lanes, par=par)
    if group is not None:
        if hashlib.sha256(group).digest() != gid or parse_group(group)['peers'] != peers:
            raise ValueError('transfer registry differs from trusted group')
        result['group'] = group.hex()
    return result


def encode_transfer(manifest, market, roots, collateral, final_short, spot=False):
    from bridge_validators import parse_group
    group = bytes.fromhex(manifest['group'])
    peers = parse_group(group)['peers']
    lanes, par = manifest['lanes'], manifest['par']
    if len(peers) != len(lanes):
        raise ValueError('missing transfer lane')
    section = bytearray(b'AMXFER01' + struct.pack('<3Q', manifest['baseFormat'], len(peers), len(par)) +
                        hashlib.sha256(group).digest())
    for (p, capacity, chain), lane in zip(peers, lanes):
        section += struct.pack('<II32sQQ', p, capacity, chain, int(lane['outSeq']), int(lane['inSeq']))
        section += int(lane['outTo']).to_bytes(16, 'little') + int(lane['inFrom']).to_bytes(16, 'little')
        section += bytes.fromhex(lane['outTip'])
    for row in par:
        section += struct.pack('<QQ', row['account'], int(row['atoms']))
    section += struct.pack('<Q', len(section) + 16) + b'AMXEND01'
    decoded = decode_transfer(section, market, roots, collateral, final_short, group, spot)
    if (decoded != manifest or type(manifest['baseFormat']) != int or
            any(type(lane['marketId']) != int for lane in lanes) or any(type(row['account']) != int for row in par)):
        raise ValueError('noncanonical transfer manifest')
    return bytes(section)

def opening_transfer_section(opening):
    from bridge_validators import parse_group
    manifest = opening['marketTransfer']
    chain = bytes.fromhex(opening.get('chain') or opening.get('chain_id') or '')
    peers = parse_group(bytes.fromhex(manifest['group']))['peers']
    market = next((m for m, _, c in peers if c == chain), None)
    spot = bool(opening.get('spot'))      # a spot market's (spot_state.py): its quote is `collateral`
    base = SPOT_TRANSFER_BASE if spot else 6 if 'oracle_in' in opening else 5 if 'credit_owner' in opening else 4
    if market is None or manifest['baseFormat'] != base or opening.get('test_faucet'):
        raise ValueError('transfer opening needs its permanent chain, funded base format and no faucet')
    return encode_transfer(manifest, market, len(opening['collateral']), opening['collateral'],
                           (opening.get('settlement') or {}).get('phase') == PHASE_FINAL and opening.get('short_d'),
                           spot)


def upgrade_section(section, group):
    """The transfer section X' the successor of a v7 state with section X opens with under the approved registry G'
    (`group`): the card's core_b_transfer_activation.cuh `upgrade`, byte for byte. G is rebuilt from G''s head and X's
    entries and must hash to X's group id; G' must be a registry upgrade of it (bridge_validators.group_upgrade). X'
    keeps the base format, every old lane (sequences, totals, tip) and the par rows exactly, adds a zero lane for each
    new peer, and names H(G')."""
    from bridge_validators import group_upgrade
    if len(section) < 80 or section[:8] != b'AMXFER01' or section[-8:] != b'AMXEND01':
        raise ValueError('invalid transfer section markers')
    base, n, k = struct.unpack_from('<QQQ', section, 8)
    if len(section) != 80 + 120*n + 16*k or len(group) < 264:
        raise ValueError('invalid transfer section length')
    entries = [section[64 + 120*i:64 + 120*i + 40] for i in range(n)]
    old = group[:260] + struct.pack('<I', n) + b''.join(entries)
    if hashlib.sha256(old).digest() != section[32:64]:
        raise ValueError('the upgrade registry has another custody, bridge keys or home than the running one')
    group_upgrade(old, group)
    total = struct.unpack_from('<I', group, 260)[0]
    out = bytearray(b'AMXFER01' + struct.pack('<3Q', base, total, k) + hashlib.sha256(group).digest())
    for i in range(total):
        out += group[264 + 40*i:304 + 40*i]
        out += section[104 + 120*i:184 + 120*i] if i < n else bytes(80)
    out += section[64 + 120*n:64 + 120*n + 16*k]
    out += struct.pack('<Q', len(out) + 16) + b'AMXEND01'
    return bytes(out)


def upgrade_transfer(transfer, group):
    """An opening's or end's `marketTransfer` (decode_transfer's dict) under the approved registry G' (`group`): every
    lane of the running registry as it is, a zero lane for each peer G' adds, the par rows unchanged
    (upgrade_section's section, as a manifest)."""
    from bridge_validators import group_upgrade
    added = group_upgrade(bytes.fromhex(transfer['group']), group)
    zero = dict(outSeq='0', inSeq='0', outTo='0', inFrom='0', outTip='00'*32)
    return dict(transfer, group=group.hex(), lanes=[dict(lane) for lane in transfer['lanes']] +
                [dict(marketId=m, **zero) for m, _, _ in added])


def initial_transfer(group, base):
    from bridge_validators import parse_group
    return dict(baseFormat=base, group=group.hex(), par=[], lanes=[
        dict(marketId=m, outSeq='0', inSeq='0', outTo='0', inFrom='0', outTip='00'*32)
        for m, _, _ in parse_group(group)['peers']])
