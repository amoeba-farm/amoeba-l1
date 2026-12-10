"""Worm VM v2's opening in a validator process (TC_WORM_VM cubins; docs/worm.md, section 6).
Off unless TC_TERM_WORM_VM_OPEN is set. Every validator gives the same opening, before its first range:

  TC_TERM_WORM_VM_OPEN = "funds;allocations;units;margin_bps[;params[;mark]]"
      funds        comma list of owner=amba (AMBA atomic units an owner can stake on worms)
      allocations  comma list of sub_account=owner (trading sub-accounts allocated to owners)
      units        the market's max_tick_compute_units (consensus parameter)
      margin_bps   the market's initial_margin_bps (1..10000; 10000 = fully funded)
      params       optional stake rules, 7 comma-separated integers: min_slot_stake (AMBA atoms), notional_per_amba
                   (quote atoms), levels_base, levels_step, levels_max, epoch_ms, fault_limit. Unset: the owner's
                   test values (TEST_STAKE: 10,000 AMBA minimum, 1 USDC per AMBA, 8/+8/32 levels, 1 hour, 3 faults)
      mark         optional, TEST (a chain without an oracle): the opening's oracle mark, a tick in 1..1022; unset or 0,
                   none until the first accepted oracle import (ticks refuse NO_MARK until then)
  e.g. "10=1000000,11=500;20=10,21=10,22=11;524288;10000"

The leader's ordering module then places one WORM_TICK row at each range's natural close, the range's last, and only
with room left in that range for the tick's placements, which rest inside the TICK's own event at the positions after
its own (no slot rows): room = placement_bound(units) = 8 x min(floor(units / 65,536), 80) positions
(tc_term_worm_vm_ticks). Owners' funds on the chain come from bridged AMBA (kind 23, docs/worm.md); this opening is the
stand-in, as TC_TERM_WORM_SLOTS is the guard's.

Ticks on an idle market (the leader's choice, not consensus): with nothing else to close a range, the leader forces one
holding only a TICK, at most once per TC_TERM_WORM_VM_IDLE_MS (milliseconds, default 1,000: an idle tick only
lets time pass, every external row already brings one; 0: none), and only while Arm (below) has armed it from its own sink's bank.

Slice 3 (recovery): a market whose bank was opened carries it. A term's end exports it after the authority's words
(export_words: the sink's tc_live_sink_worm_vm_export, the v2 section of worm_vm_section.py), a background checkpoint
lays it out of the snapshot on the host (checkpoint_layout: where the bank is; fetch_blobs: its code and weights, read
from the sink's blob arena with the copy engine), and the next term's opening carries it (the manifest's `worm_vm`),
which the sink installs in tc_live_sink_init (open_carried) before its opening check. Such a term is opened already:
open_bank then skips TC_TERM_WORM_VM_OPEN's fresh opening, checks the installed bank against the carried section and
logs one `worm vm carried {json}` line (the TEST evidence of test_worm_vm_card.sh roll), and the leader's ticks take
their room from the carried units."""
from contextlib import nullcontext
import ctypes
import hashlib
import json
import os
import struct
import time

from checkpoint_export import vm_bank, vm_layout_of, VM_LAYOUT_WORDS
import worm_vm_section as WV

U64 = ctypes.c_uint64   # gpu_fixture_driver's


def parse_opening(spec):
    fields = spec.split(';')
    funds_s, allocs_s, units_s, margin_s = fields[:4]
    params = [int(x) for x in fields[4].split(',')] if len(fields) > 4 and fields[4] else None
    if params is not None and len(params) != 7:
        raise ValueError('worm vm: params are 7 integers')
    mark = int(fields[5]) if len(fields) > 5 and fields[5] else 0
    if not 0 <= mark <= 1022:
        raise ValueError('worm vm: the mark is a tick in 1..1022 (0: none)')
    funds = [tuple(int(x) for x in item.split('=')) for item in funds_s.split(',') if item]
    allocs = [tuple(int(x) for x in item.split('=')) for item in allocs_s.split(',') if item]
    return funds, allocs, int(units_s), int(margin_s), params, mark


REGISTRY = 80      # coreb WORMS (TC_WORM_VM_WORMS): the registry's capacity in the sink


def placement_bound(units):
    """The most orders one tick can place (coreb placement_bound; tensor-worm-vm market.rs): eight intents per admitted
    worm, at most floor(units / 65,536) worms (the Tier 1 budget) and at most the registry. The leader's room: the
    positions a closing range keeps free after its TICK (the sink's walk refuses a TICK whose worst case does not fit
    its node)."""
    return 8 * min(units // 65536, REGISTRY)


def idle_ns():
    """TC_TERM_WORM_VM_IDLE_MS: the leader's least interval between forced idle ticks, in ns (0: none)."""
    ms = float(os.environ.get('TC_TERM_WORM_VM_IDLE_MS', '1000') or 0)
    if not 0 <= ms < 2**63 / 1e6:
        raise ValueError('worm vm: TC_TERM_WORM_VM_IDLE_MS is a number of milliseconds, 0 or more')
    return int(ms * 1e6)


def open_bank(live, U32, U64):
    """The sink's tc_live_sink_worm_vm_open and, on the leader, the ordering's tc_term_worm_vm_ticks. A term whose
    opening carries a bank (the manifest's `worm_vm`) is opened already (open_carried installed it): open_carried_bank."""
    if live.manifest.get('worm_vm'):
        return open_carried_bank(live, U32, U64)
    spec = os.environ.get('TC_TERM_WORM_VM_OPEN')
    if not spec:
        return None
    funds, allocs, units, margin, params, mark = parse_opening(spec)
    sink = live.sink

    def array(fmt, values):
        data = struct.pack('<%d%s' % (len(values), fmt), *values) if values else b'\0' * 8
        dev = sink.alloc(max(8, len(data)))
        sink.write(dev, ctypes.c_char_p(data), len(data))
        return dev
    owners = array('I', [o for o, _ in funds])
    amounts = array('Q', [a for _, a in funds])
    subs = array('I', [s for s, _ in allocs])
    sub_owners = array('I', [o for _, o in allocs])
    params_dev = array('Q', params) if params else U64(0)
    sink.run('tc_live_sink_worm_vm_open', owners, amounts, U32(len(funds)), subs, sub_owners, U32(len(allocs)),
             U64(units), U32(margin), params_dev, U32(mark), live.results)
    words = live.words(5)
    if words[0] != 0:
        raise RuntimeError(f'worm vm: opening refused at step {words[0]}')
    head = b''.join(struct.pack('<Q', w) for w in words[1:5]).hex()
    if getattr(live, 'source', None) is not None:
        live.source.run('tc_term_worm_vm_ticks', U32(placement_bound(units)), U64(idle_ns()), live.results)
    return head


def read_bank(live, light=0):
    """tc_live_sink_worm_vm_read's words as a dict (pack: hex of four words)."""
    live.sink.run('tc_live_sink_worm_vm_read', live.results, ctypes.c_uint(light))
    w = live.words(20)
    pack = lambda ws: b''.join(struct.pack('<Q', x) for x in ws).hex()   # noqa: E731
    return dict(active=w[0], head=pack(w[1:5]), subroot=pack(w[5:9]), length=w[9], waiting=w[10], due_ms=w[11],
                mark=w[12], opened=w[13], units=w[14], carried=pack(w[15:19]), blob_used=w[19])


def open_carried_bank(live, U32, U64):
    """A term that opened with a carried bank (Slice 3): the sink installed the section in tc_live_sink_init, and its
    opening check bound it. Checked here once more against the section the manifest names: the bank is opened, with the
    section's active count and subroot, and its carried manifest head is the section's with this term's chain id in
    the chain field (the same head at a term rollover; a re-anchored chain's own id otherwise). One `worm vm carried`
    line with the values (and the authority export's hash) before any range; then the leader's ticks, their room from
    the carried units. Returns the installed bank's manifest head (hex)."""
    m = live.manifest
    d = WV.decode(bytes.fromhex(m['worm_vm']), market=m.get('market'))
    chain = bytes.fromhex(m.get('chain_id') or m['genesis'])
    bank = read_bank(live)
    want = dict(opened=1, active=WV.active_count(d['parsed']), units=d['words']['units'],
                carried=WV.manifest_head(d['manifest'], chain).hex(),
                subroot=WV.subroot(d['parsed']).hex() if WV.active_count(d['parsed']) else '00' * 32)
    got = {k: bank[k] for k in want}
    authority = hashlib.sha256(bytes(live.authority_words(live.sink))).hexdigest()
    print('worm vm carried ' + json.dumps(dict(role=live.bodies.role, executed=int(m.get('executed') or 0),
                                               section_head=d['head'].hex(), chain=chain.hex(), authority=authority,
                                               **bank, agrees=got == want), sort_keys=True), flush=True)
    if got != want:
        raise RuntimeError(f'worm vm: the installed bank is not the carried one: {got} != {want}')
    if getattr(live, 'source', None) is not None:
        live.source.run('tc_term_worm_vm_ticks', U32(placement_bound(d['words']['units'])), U64(idle_ns()),
                        live.results)
    return bank['head']


# ---- Slice 3 (recovery): the bank in a term end's export and in a checkpoint ----
def export_words(live, gpu):
    """The committed bank's v2 section as u64 words for the state export (after the authority's), [] when the bank
    was never opened or the sink has no such kernel (a TC_WORM_VM=0 build: its export is as before)."""
    section = export_section(live, gpu)
    return list(struct.unpack(f'<{len(section) // 8}Q', section)) if section else []


def export_section(live, gpu):
    """tc_live_sink_worm_vm_export's bytes (b'' as export_words' []); RuntimeError when an opened bank cannot be
    exported (a blob its registry names is not in the arena: no export to agree on)."""
    sink = live.sink
    if not getattr(sink, 'has_function', None) or not sink.has_function('tc_live_sink_worm_vm_export'):
        return b''
    result = gpu.alloc(24)
    try:
        sink.run('tc_live_sink_worm_vm_export', U64(0), U64(0), result)
        head = (ctypes.c_uint64 * 3)()
        gpu.read(head, result, 24)
        length, _, broken = head
        if broken:
            raise RuntimeError('worm vm: the opened bank cannot be exported (a blob is missing from the arena)')
        if not length:
            return b''
        out = gpu.alloc(length)
        try:
            sink.run('tc_live_sink_worm_vm_export', out, U64(length), result)
            gpu.read(head, result, 24)
            if head[1] != 1 or head[0] != length:
                raise RuntimeError('worm vm: the bank\'s section was not written')
            data = (ctypes.c_ubyte * length)()
            gpu.read(data, out, length)
        finally:
            gpu.free(out)
    finally:
        gpu.free(result)
    return bytes(data)


def checkpoint_layout(checkpointer):
    """The VM layout (checkpoint_export.VM_LAYOUT) of a TC_WORM_VM sink, read once before the chain runs, as the
    checkpoint layout is; {} for a sink without the kernel."""
    sink, gpu = checkpointer.sink, checkpointer.gpu
    if not sink.has_function('tc_live_sink_worm_vm_layout'):
        return {}
    out = gpu.alloc(8 * VM_LAYOUT_WORDS)
    try:
        gpu.clear(out, 0, 8 * VM_LAYOUT_WORDS)
        sink.run('tc_live_sink_worm_vm_layout', out)
        words = (ctypes.c_uint64 * VM_LAYOUT_WORDS)()
        gpu.read(words, out, ctypes.sizeof(words))
    finally:
        gpu.free(out)
    layout = vm_layout_of(list(words))
    checkpointer.vm_blobs = {}          # (kind, hash) -> bytes: a blob never changes under its hash, read once
    return layout


def fetch_blobs(checkpointer, state):
    """The blob records (worm_vm_section.blob_records) of every code and weights blob the snapshot `state`'s registry
    names, read from the sink's arena with the copy engine on the checkpointer's stream (no kernel), each verified by
    its hash; b'' for a layout without the bank or a bank never opened. A blob already read (its hash) is not read
    again. Read after the snapshot: the arena is append-only, so the bytes a snapshot's entry names stay put."""
    L = checkpointer.layout
    if 'vm_layout' not in L:
        return b''
    opened, _, _, refs = vm_bank(state, L)
    if not opened:
        return b''
    cache = checkpointer.vm_blobs
    for key, (offset, length) in refs.items():
        if key in cache:
            continue
        if offset + length > L['vm_blob_capacity']:
            raise ValueError(f'a v2 blob outside the sink\'s arena ({offset}+{length})')
        data = b''
        if length:
            if getattr(checkpointer, 'vm_host', None) is None or checkpointer.vm_host_bytes < length:
                checkpointer.vm_host_bytes = max(length, 1 << 18)
                checkpointer.vm_host = checkpointer.pin_host(checkpointer.vm_host_bytes)
            checkpointer.fetch(checkpointer.vm_host.value, U64(L['vm_blobs_address'] + offset), length)
            checkpointer.gpu.stream_sync(checkpointer.stream)
            data = ctypes.string_at(checkpointer.vm_host.value, length)
        if (WV.code_hash if key[0] == WV.BLOB_CODE else WV.weights_hash)(data) != key[1]:
            raise ValueError('a v2 blob read from the arena is not its hash\'s bytes')
        cache[key] = data
    return WV.blob_records({key: cache[key] for key in refs})


TIMING_MAGIC = 0x31304d49544d5657   # "WVMTIM01"
# worm_vm_auth.cuh WormVmTiming. 9 December: `finish` stamps the commit's end (auction, settlement, the placements in
# the market); `leaves` (the slot rows' stamp before) the TICK's own leaf and its placements' receipts and leaves
# recorded, apply_worm_vm_tick's end; `positions` (the slot rows' count before) the event's, 1 + placements. Inside
# them (15 words an entry): `settled` (the settle's end: staging, auction, ledger, subroot) and `leafed` (the TICK's own
# leaf formed, its manifest head hashed).
TIMING_FIELDS = ('seq', 'tick', 'flags', 'prepare', 'prepared', 'vm', 'vm_end', 'finish', 'leaves', 'settled',
                 'leafed', 'admitted', 'tripped', 'units', 'intents', 'fills', 'placements', 'positions', 'active')
TIMING_ENTRY = struct.Struct('<11Q8I')   # 120 bytes, 15 words
TIMING_ENTRY_13 = struct.Struct('<9Q8I')  # without settled and leafed: 104 bytes, 13 words
TIMING_RING = 512                        # its WORM_VM_TIMING


def timing_entries(words, after=0):
    """tc_live_sink_worm_vm_timing's words -> (the entries with seq > after, ascending, each a dict of TIMING_FIELDS;
    the ticks lost: timed after `after` but overwritten in the ring before this read). A sink from before the settled
    and leafed stamps (13 words an entry) reads with those two at 0."""
    if len(words) < 4 or words[0] != TIMING_MAGIC or words[3] * 8 not in (TIMING_ENTRY.size, TIMING_ENTRY_13.size):
        raise ValueError('worm vm: not tc_live_sink_worm_vm_timing\'s words')
    total, ring = words[1], words[2]
    layout = TIMING_ENTRY if words[3] * 8 == TIMING_ENTRY.size else TIMING_ENTRY_13
    fields = TIMING_FIELDS if layout is TIMING_ENTRY else TIMING_FIELDS[:9] + TIMING_FIELDS[11:]
    data = struct.pack(f'<{len(words) - 4}Q', *words[4:])
    out = []
    for i in range(min(ring, len(data) // layout.size)):
        entry = dict(settled=0, leafed=0)
        entry.update(zip(fields, layout.unpack_from(data, i * layout.size)))
        if after < entry['seq'] <= total:
            out.append(entry)
    out.sort(key=lambda e: e['seq'])
    return out, max(0, total - after - len(out))


def timing_line(role, e):
    """One timed tick as its `worm vm timing` line: the phases in ns (None where the tick never got there: a refused
    tick has no leaves), `at` its first stamp (the card's %globaltimer, ns), and its counts. recorded: flags bit 2, the
    leaves stamped."""
    def span(a, b):
        return e[b] - e[a] if e[a] and e[b] and e[b] >= e[a] else None
    flags = e['flags']
    return dict(role=role, seq=e['seq'], tick=e['tick'], grid=flags & 1, finished=flags >> 1 & 1,
                recorded=flags >> 2 & 1, applied=flags >> 3 & 1, cls=flags >> 8 & 0xff, code=flags >> 16 & 0xff,
                at=e['prepare'], prepare=span('prepare', 'prepared'), sync=span('prepared', 'vm'),
                vm=span('vm', 'vm_end'), finish=span('vm_end', 'finish'), leaves=span('finish', 'leaves'),
                total=span('prepare', 'leaves' if e['leaves'] else 'finish'),
                # inside finish and leaves: the settle (staging, auction, ledger, subroot), the commit (the bank, the
                # market, the placements), the TICK's leaf (its manifest head), its record and placement leaves
                settle=span('vm_end', 'settled'), commit=span('settled', 'finish'), leaf=span('finish', 'leafed'),
                place=span('leafed', 'leaves'),
                **{k: e[k] for k in TIMING_FIELDS[11:]})


class Watch:
    """TEST evidence (TC_TERM_WORM_VM_WATCH = seconds between looks; tensor/tests/testnet/cb/service/test_worm_vm_card.sh):
    while this validator's execution stream is idle, its committed state's position, the sha256 of its authority export
    (tc_live_sink_authority, the export's words) and, in a TC_WORM_VM build, the v2 bank (tc_live_sink_worm_vm_read:
    active count, manifest head, subroot, manifest length). One `worm vm watch {json}` line each time any of them
    changed: every validator's lines at one position must agree, and an off build's authority must equal an on build's
    with no worm on the same requests. Nothing is written to the state.
    With TC_TERM_WORM_VM_TIMING=1 (test_worm_vm_card.sh latency) each look also reads the sink's tick timing ring
    (tc_live_sink_worm_vm_timing: the last 512 prepared ticks' phase stamps) and logs one `worm vm timing {json}` line
    a tick timed since the last look (timing_line), and a `worm vm timing-lost {json}` line when the ring wrapped
    between two looks."""

    def __init__(self, live, every):
        self.live, self.every, self.next, self.last = live, every, 0.0, None
        try:
            live.sink.get_function('tc_live_sink_worm_vm_read')
            self.vm = True
        except Exception:
            self.vm = False
        self.timing, self.timing_seq = None, 0
        if self.vm and os.environ.get('TC_TERM_WORM_VM_TIMING') == '1':
            if live.sink.has_function('tc_live_sink_worm_vm_timing'):
                self.timing_words = 4 + TIMING_RING * TIMING_ENTRY.size // 8
                self.timing = live.sink.alloc(8 * self.timing_words)
            else:
                print('worm vm: TC_TERM_WORM_VM_TIMING is set, but the sink has no tc_live_sink_worm_vm_timing',
                      flush=True)

    def read_timing(self):
        """The ticks timed since the last look, as log lines (the caller holds the exec launch lock and found this
        validator's execution stream idle)."""
        live = self.live
        live.sink.run('tc_live_sink_worm_vm_timing', self.timing, ctypes.c_uint(self.timing_words), threads=256)
        words = (U64 * self.timing_words)()
        live.sink.read(words, self.timing, ctypes.sizeof(words))
        entries, lost = timing_entries(list(words), self.timing_seq)
        role = live.bodies.role
        lines = []
        if lost:
            lines.append('worm vm timing-lost ' + json.dumps(dict(role=role, after=self.timing_seq, lost=lost)))
        lines += ['worm vm timing ' + json.dumps(timing_line(role, e)) for e in entries]
        self.timing_seq = max([self.timing_seq + lost] + [e['seq'] for e in entries])
        return lines

    def tick(self):
        now = time.monotonic()
        if now < self.next:
            return
        self.next = now + self.every
        live = self.live
        lock = getattr(live, 'exec_launch_lock', None)
        with lock if lock is not None else nullcontext():
            if not live.sink.stream_idle(live.stream):
                return
            live.sink.run('tc_live_sink_status', live.results)
            error, _, rows, position = live.words(4)
            bank = read_bank(live) if self.vm else None
            authority = hashlib.sha256(bytes(live.authority_words(live.sink))).hexdigest()
            timed = self.read_timing() if self.timing is not None else []
        for text in timed:
            print(text, flush=True)
        line = dict(role=live.bodies.role, position=position, rows=rows, error=error, authority=authority)
        if bank is not None:
            # carried: the head a checkpoint or a term end exports (no staged part; Slice 3).
            line.update(active=bank['active'], head=bank['head'], subroot=bank['subroot'], length=bank['length'],
                        carried=bank['carried'])
        key = {k: v for k, v in line.items() if k != 'rows'}
        if key != self.last:
            self.last = key
            print('worm vm watch ' + json.dumps(line, sort_keys=True), flush=True)


def optional_watch(live):
    every = os.environ.get('TC_TERM_WORM_VM_WATCH')
    return Watch(live, float(every)) if every else None


NEVER = 2**64 - 1


def idle_from(active, due_ms, mark):
    """The leader-stamped time (ms) from which a forced idle tick does something, as the sink's tick_prepare decides
    it: 1 (now) while a worm is active and the bank has a mark; the time withdrawn stake comes due while none is
    active; 0 otherwise (disarmed: every TICK would be refused, no position)."""
    if active:
        return 1 if mark else 0
    return 0 if due_ms == NEVER else due_ms


class Arm:
    """The leader's idle ticks (tc_term_worm_vm_arm; leader-local, not consensus: validators decide every row
    themselves). While this validator's execution stream is idle, at most every EVERY seconds, a light look at its own
    sink's committed bank (tc_live_sink_worm_vm_read with light = 1: active count, stake waiting and when it comes due,
    the mark) and, when the answer changed, the ordering module's arming (idle_from). A stale answer costs refused rows
    (a worm just stopped) or a late tick (one just started): the next idle look corrects it. One `worm vm idle` line a
    change, with the ordering's counters (forced idle ticks, interval, arming)."""
    EVERY = 0.01

    def __init__(self, live):
        self.live, self.next, self.sent = live, 0.0, None

    def tick(self):
        now = time.monotonic()
        live = self.live
        if now < self.next or not live.sink.stream_idle(live.stream):   # busy: asked again next turn, no lock taken
            return
        lock = getattr(live, 'exec_launch_lock', None)
        with lock if lock is not None else nullcontext():
            if not live.sink.stream_idle(live.stream):
                return
            live.sink.run('tc_live_sink_worm_vm_read', live.results, ctypes.c_uint(1))
            words = live.words(13)
            self.next = now + self.EVERY
            active, waiting, due, mark = words[0], words[10], words[11], words[12]
            armed = idle_from(active, due, mark)
            if armed == self.sent:
                return
            live.source.run('tc_term_worm_vm_arm', ctypes.c_uint64(armed), live.results)
            counters = live.words(9)
        self.sent = armed
        print('worm vm idle ' + json.dumps(dict(armed=armed, active=active, waiting=waiting, due_ms=due, mark=mark,
                                                idle_groups=counters[6], idle_ns=counters[7], groups=counters[1])),
              flush=True)


def optional_arm(live, role):
    """The leader's Arm, when its opening set the ticks (TC_TERM_WORM_VM_OPEN) and both cubins have the entries;
    None otherwise (followers never place rows)."""
    if role != 0 or not (os.environ.get('TC_TERM_WORM_VM_OPEN') or live.manifest.get('worm_vm')) or \
            getattr(live, 'source', None) is None:
        return None
    try:
        live.sink.get_function('tc_live_sink_worm_vm_read')
        live.source.get_function('tc_term_worm_vm_arm')
    except Exception:
        return None
    return Arm(live)
