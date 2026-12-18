"""The worm runtime in a validator process (tensor/worm/README.md). Off unless TC_TERM_WORM=1.

The host only gives the model runtime resources: it loads libworm.so into the validator's own CUDA
context, points it at the sink's view kernel (tc_live_sink_worm_view, a -DTC_WORM_VIEW=1 sink build)
and calls worm_tick() from the validator loop. The model reads the committed book on the card, in
place; the host never reads or passes chain data to it. Settings:
  TC_TERM_WORM=1               on
  TC_TERM_WORM_LIB             path of libworm.so
  TC_TERM_WORM_MODELS          comma list of model files (AMWORM01), one per slot
  TC_TERM_WORM_OWNERS          comma list of accounts, one per slot (each slot's inventory and own quotes)
  TC_TERM_WORM_ROLES           validator roles that may run worms (comma list; default 1,2,3: every validator except
                               the term's leader, role 0: worms never run on the current leader)
  TC_TERM_WORM_HOME=0          every chosen role runs every slot (comparison only). Default 1: each slot runs on its
                               one home validator, home(s) = H[s mod |H|], H = home_set() below, nowhere else
  TC_TERM_WORM_HOME_SET=spare  H = only the followers no quorum needs (default all followers)
  TC_TERM_WORM_WEIGHTS         the committee's weights by role (default v12's fixture committee 1,2,3,4)
  TC_TERM_WORM_FLAT=1          evaluate whenever the last evaluation finished (default: after each new commit)
  TC_TERM_WORM_MAILBOX         file the latest mailbox of slot 0 is written to (JSON, atomically), or unset
  TC_TERM_WORM_YIELD=0         launch even while the validator's own execution stream is busy (default 1: yield).
                               A follower whose vote no quorum needs is not waited for, and a slowed v12 follower
                               was measured never to catch up (docs/worm.md)
"""
import ctypes
import json
import os
import struct
import threading
import time
from pathlib import Path

from gpu_fixture_driver import Handle, U32, U64


VIEW_FMT = '<5Q8I2I2q' + '4I' * 32 + '2I2Q'   # core_b_worm_view.cuh View, TC/worm-view/v2 (tensor/worm/worm.py)
VIEW_BYTES = struct.calcsize(VIEW_FMT)          # 632


class Quote(ctypes.Structure):
    _fields_ = [('price', ctypes.c_uint16), ('pad', ctypes.c_uint16), ('size', ctypes.c_uint32)]


class Mailbox(ctypes.Structure):  # spec 2 section 5.3; worm.cu Mailbox
    _fields_ = [('seq', ctypes.c_uint64), ('model', ctypes.c_uint64), ('input_position', ctypes.c_uint64),
                ('input_time', ctypes.c_uint64), ('withdraw', ctypes.c_uint8), ('levels', ctypes.c_uint8),
                ('pad', ctypes.c_uint8 * 6), ('quotes', Quote * 16), ('digest', ctypes.c_uint8 * 32)]


assert ctypes.sizeof(Mailbox) == 200


def mailbox_dict(m):
    levels = m.levels
    return dict(seq=m.seq, model=f'{m.model:016x}', input_position=m.input_position, input_time_ns=m.input_time,
                withdraw=bool(m.withdraw), levels=levels,
                bids=[[q.price, q.size] for q in m.quotes[:8]][:levels],
                asks=[[q.price, q.size] for q in m.quotes[8:16]][:levels],
                digest=bytes(m.digest).hex())


# The one runtime of this process when libworm.so has no worm_create (tensor/worm/worm.cu before 12 December kept the
# runtime in file-scope variables). On the shared card host (card_host.py) every market's endpoint on a card runs in one
# process and a library is loaded once, so a second validator's worm_init would replace the first's bank, stream,
# graph and pacing word; the first's loop would then launch the second's graph, and after the second's endpoint closed,
# a graph naming its unloaded view kernel and read a pacing word its context had freed.
_PROCESS_RUNTIME = None
_PROCESS_LOCK = threading.Lock()


class Runtime:
    """libworm.so's model runtime for one validator: its own (worm_create .. worm_destroy) when the library has them,
    else the library's single runtime, refused while another validator in this process holds it."""
    def __init__(self, lib, ctx, models, owners, view_fn, notice, flags):
        global _PROCESS_RUNTIME
        self.lib, self.handle, self.legacy = lib, None, not hasattr(lib, 'worm_create')
        paths = (ctypes.c_char_p * len(models))(*[os.fsencode(m) for m in models])
        accounts = (ctypes.c_uint32 * len(owners))(*owners)
        head = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        if self.legacy:
            with _PROCESS_LOCK:
                if _PROCESS_RUNTIME is not None:
                    raise RuntimeError('worm: this libworm.so keeps one runtime a process (no worm_create) and another '
                                       'validator in this process runs it: rebuild libworm.so from tensor/worm/worm.cu')
                _PROCESS_RUNTIME = self
            lib.worm_init.argtypes = head
            lib.worm_mailbox.argtypes = [ctypes.c_int, ctypes.POINTER(Mailbox)]
            lib.worm_device_mailbox.restype = ctypes.c_void_p
            rc = lib.worm_init(ctx, paths, len(models), accounts, view_fn, notice, flags)
            if rc:
                self.close()
                raise RuntimeError(f'worm: worm_init refused ({rc})')
            return
        lib.worm_create.argtypes = head + [ctypes.POINTER(ctypes.c_int)]
        lib.worm_create.restype = ctypes.c_void_p
        lib.worm_tick_of.argtypes = lib.worm_destroy.argtypes = [ctypes.c_void_p]
        lib.worm_device_mailbox_of.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.worm_device_mailbox_of.restype = ctypes.c_void_p
        lib.worm_mailbox_of.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(Mailbox)]
        lib.worm_stats_of.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        status = ctypes.c_int()
        self.handle = lib.worm_create(ctx, paths, len(models), accounts, view_fn, notice, flags, ctypes.byref(status))
        if not self.handle:
            raise RuntimeError(f'worm: worm_create refused ({status.value})')

    def tick(self):
        return self.lib.worm_tick() if self.legacy else self.lib.worm_tick_of(self.handle)

    def device_mailbox(self, slot):
        return self.lib.worm_device_mailbox(slot) if self.legacy else self.lib.worm_device_mailbox_of(self.handle, slot)

    def mailbox(self, slot, out):
        return self.lib.worm_mailbox(slot, out) if self.legacy else self.lib.worm_mailbox_of(self.handle, slot, out)

    def stats(self, buf, n):
        return self.lib.worm_stats(buf, n) if self.legacy else self.lib.worm_stats_of(self.handle, buf, n)

    def close(self):
        """The last evaluation finished; with worm_create, everything the runtime made in the context freed."""
        global _PROCESS_RUNTIME
        if self.legacy:
            with _PROCESS_LOCK:
                if _PROCESS_RUNTIME is self:
                    self.lib.worm_stop()
                    _PROCESS_RUNTIME = None
        elif self.handle:
            handle, self.handle = self.handle, None
            self.lib.worm_destroy(handle)


LEADER = 0  # a v12 term has one fixed leader, role 0 (term_fixed_authority); a new leader means a new term


# The committee's weights by role. v12's fixture committee is (1, 2, 3, 4) with quorum 7 (traffic/fixture.py
# WEIGHTS); TC_TERM_WORM_WEIGHTS overrides it for another committee.
def weights():
    return [int(w) for w in os.environ.get('TC_TERM_WORM_WEIGHTS', '1,2,3,4').split(',')]


def quorum(ws):
    return 2 * sum(ws) // 3 + 1


def followers(ws=None, leader=LEADER):
    ws = ws or weights()
    return [v for v in range(len(ws)) if v != leader]


def spare_set(ws=None, leader=LEADER):
    """The largest set of followers, lightest first (then by role), that can all be missing while the rest of the
    committee still reaches a quorum. With v12's weights (1, 2, 3, 4), quorum 7: role 1 alone."""
    ws = ws or weights()
    spare, rest = [], sum(ws)
    for v in sorted(followers(ws, leader), key=lambda v: (ws[v], v)):
        if rest - ws[v] >= quorum(ws):
            spare.append(v)
            rest -= ws[v]
    return sorted(spare)


def home_set(ws=None, leader=LEADER):
    """The followers worms live on. Default: every follower. With
    TC_TERM_WORM_HOME_SET=spare: only the spare ones (spare_set), so no quorum waits for a worm's card;
    measured free for the chain, but a spare v12 follower that falls behind was measured not to catch up
    (2 of 3 runs), so it waits for back-pressure from the validator's own lag (worm-runtime doc, section 9)."""
    ws = ws or weights()
    if os.environ.get('TC_TERM_WORM_HOME_SET', 'all') == 'spare':
        return spare_set(ws, leader) or followers(ws, leader)
    return followers(ws, leader)


def home(slot, ws=None, leader=LEADER):
    """A slot's home validator: fixed by its slot number and the home set, so nobody picks among copies."""
    h = home_set(ws, leader)
    return h[slot % len(h)]


def fallback_order(slot, ws=None, leader=LEADER):
    """The home first, then the rest of the home set in order, then the other followers: who takes over when
    the home's output is missing."""
    h = home_set(ws, leader)
    order = [h[(slot + k) % len(h)] for k in range(len(h))]
    return order + [v for v in followers(ws, leader) if v not in order]


def home_slots(role, slots, ws=None, leader=LEADER):
    return [s for s in range(slots) if home(s, ws, leader) == role]


def assign_slots(live, spec=None):
    """TC_TERM_WORM_SLOTS = "slot:owner:home:model16hex:levels_max,band,max_size,position_limit,max_age;...": the
    worm guard's slot table (a TC_WORM_GUARD sink), the same on every validator, set before the first range. A
    stand-in for the stake rules, which are the owner's (brief 2: assign slots directly for testing)."""
    if spec is None:
        spec = os.environ.get('TC_TERM_WORM_SLOTS')
    if not spec:
        return
    sink = live.sink
    for item in spec.split(';'):
        slot, owner, home_role, model, guard = item.split(':')
        g = [int(x) for x in guard.split(',')]
        model_dev = sink.alloc(8)
        sink.write(model_dev, ctypes.c_char_p(bytes.fromhex(model)), 8)
        guard_dev = sink.alloc(20)
        sink.write(guard_dev, ctypes.c_char_p(struct.pack('<5I', *g)), 20)
        sink.run('tc_live_sink_worm_assign', U32(int(slot)), U32(int(owner)), U32(int(home_role)), model_dev, guard_dev,
                 live.results)
        if live.words(1) != [0]:
            raise RuntimeError(f'worm: slot assignment {item} refused ({live.words(1)})')


class Stats:
    """TC_TERM_WORM_STATS = a directory: once a second, this validator's worm counters as worm-<role>.json (the
    leader's placement and quote-age counters, a follower's sealing counters). Harness only."""
    PLACEMENT = ('groups', 'rows_placed', 'refused', 'received', 'duplicates', 'dropped', 'drained',
                 'place_wait_ns_sum', 'place_wait_ns_max', 'age_receive_ns_sum', 'age_receive_ns_max',
                 'age_place_ns_sum', 'age_place_ns_max', 'age_count', 'superseded', 'natural', 'forced', 'no_operator')
    VOTE = ('sources', 'appended', 'torn', 'no_room', 'sealed', 'seal_ns_sum', 'standalone')

    def __init__(self, live, role):
        self.live, self.role, self.at = live, role, 0.0
        self.path = Path(os.environ['TC_TERM_WORM_STATS']) / f'worm-{role}.json'
        self.out = live.source.alloc(8 * 32)

    def tick(self):
        if time.monotonic() - self.at < 1.0:
            return
        self.at = time.monotonic()
        row = {}
        for kernel, names in (('tc_term_worm_placement_stats', self.PLACEMENT), ('tc_term_worm_vote_stats', self.VOTE)):
            if not Worm.has(self.live.source, kernel):
                continue
            self.live.source.run(kernel, self.out)
            words = (U64 * 32)()
            self.live.source.read(words, self.out, ctypes.sizeof(words))
            row.update(zip(names, list(words)))
        row['at'] = time.time()
        draft = self.path.with_suffix('.tmp')
        draft.write_text(json.dumps(row))
        draft.replace(self.path)


def optional_stats(live, role):
    return Stats(live, role) if os.environ.get('TC_TERM_WORM_STATS') else None


def optional(live, role):
    if os.environ.get('TC_TERM_WORM') != '1':
        return None
    roles = [int(r) for r in os.environ.get('TC_TERM_WORM_ROLES', '1,2,3').split(',')]
    if role not in roles:
        return None
    slots = list(range(len([m for m in os.environ['TC_TERM_WORM_MODELS'].split(',') if m])))
    if os.environ.get('TC_TERM_WORM_HOME', '1') == '1':
        slots = home_slots(role, len(slots))
    return Worm(live, role, slots) if slots else None


class Worm:
    def __init__(self, live, role, slots):
        self.role, self.slots = role, slots
        self.yields = os.environ.get('TC_TERM_WORM_YIELD', '1') == '1'
        sink = live.sink
        self.sink = sink
        function = Handle()
        try:
            sink.function(ctypes.byref(function), sink.module, b'tc_live_sink_worm_view')
        except RuntimeError:
            raise RuntimeError('worm: the sink was built without the worm view (-DTC_WORM_VIEW=1)') from None
        # The pacing word: the sink stores each new tc_worm_seq in this host-mapped word.
        address, mapped = ctypes.c_void_p(), U64()
        sink.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, U32)(ctypes.byref(address), 64, 2)
        ctypes.memset(address, 0, 64)
        sink.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(U64), ctypes.c_void_p, U32)(ctypes.byref(mapped), address, 0)
        self.notice = ctypes.c_void_p(address.value)
        sink.run('tc_live_sink_worm_attach', mapped, live.results)
        if live.words(1) != [2]:  # the attach answers worm_view::VERSION (TC/worm-view/v2)
            raise RuntimeError('worm: the sink refused the worm view attach')
        info = sink.alloc(64)
        sink.run('tc_live_sink_worm_view', U64(0), U64(0), U32(0), info)
        layout = (U64 * 5)()
        sink.read(layout, info, ctypes.sizeof(layout))
        self.layout = list(layout)
        if self.layout[:3] != [2, VIEW_BYTES, 16]:
            raise RuntimeError(f'worm: view layout {list(layout)} is not TC/worm-view/v2 (rebuild the sink and libworm together)')
        # Step 5 (TC_TERM_WORM_PROPOSED=1, a -DTC_WORM_PROPOSED=1 sink): the view reads this follower's speculation of
        # the proposed range from the moment it is saved (core_b_worm_view.cuh).
        self.proposed = os.environ.get('TC_TERM_WORM_PROPOSED') == '1'
        self.live = live
        if self.proposed:
            if not self.has(sink, 'tc_live_sink_worm_proposed'):
                raise RuntimeError('worm: TC_TERM_WORM_PROPOSED needs a -DTC_WORM_PROPOSED=1 sink')
            sink.run('tc_live_sink_worm_proposed', U32(1), live.results)
            if live.words(1) != [1]:
                raise RuntimeError('worm: the sink refused the proposed view')
        models = [m for m in os.environ['TC_TERM_WORM_MODELS'].split(',') if m]
        owners = [int(a) for a in os.environ.get('TC_TERM_WORM_OWNERS', '0').split(',')]
        if len(owners) != len(models):
            raise ValueError('worm: one owner account a model')
        models, owners = [models[s] for s in slots], [owners[s] for s in slots]  # this validator's slots only
        self.owners = owners
        flags = int(os.environ.get('TC_TERM_WORM_FLAT', '0') == '1')
        self.runtime = Runtime(ctypes.CDLL(os.environ['TC_TERM_WORM_LIB']), sink.context.value, models, owners,
                               function.value, self.notice, flags)
        if getattr(sink, 'endpoint_cleanup', None) is not None:
            # The shared card host: the process outlives this validator. Its runtime stops (and, with worm_create, frees
            # what it made) before the endpoint unloads the view kernel and frees the pacing word.
            sink.endpoint_cleanup.callback(self.close)
        # Slice 4: the ordering module seals each new output of this validator's slots on its votes (TC_WORM_GUARD).
        self.source = live.source
        self.voting = False
        self.sealed_path = os.environ.get('TC_TERM_WORM_SEALED')
        self.sealed_next = 0
        if os.environ.get('TC_TERM_WORM_VOTE', '1') == '1' and self.has(live.source, 'tc_term_worm_source'):
            for i, (slot, owner) in enumerate(zip(slots, owners)):
                live.source.run('tc_term_worm_source', U64(self.runtime.device_mailbox(i)), U32(slot), U32(owner),
                                live.results)
                if live.words(1) != [0]:
                    raise RuntimeError(f'worm: the ordering module refused slot {slot} as a vote source')
            self.voting = True
            self.vote_out = live.source.alloc(64)
            self.sealed_out = live.source.alloc(1100)
        self.mailbox_path = os.environ.get('TC_TERM_WORM_MAILBOX')
        self.written = 0
        self.last_write = 0.0

    @staticmethod
    def has(gpu, kernel):
        try:
            gpu.function(ctypes.byref(Handle()), gpu.module, kernel.encode())
            return True
        except RuntimeError:
            return False

    def copy_sealed(self):
        """Harness only: the rows this validator sealed on its votes, appended to TC_TERM_WORM_SEALED (hex lines) for
        the dev gateway's replay, which needs every committed row's bytes. Nothing here decides anything."""
        self.source.run('tc_term_worm_vote_stats', self.vote_out)
        stats = (U64 * 6)()
        self.source.read(stats, self.vote_out, ctypes.sizeof(stats))
        count = stats[4]
        out = (ctypes.c_uint8 * 1100)()
        lines = []
        while self.sealed_next < count:
            self.source.run('tc_term_worm_sealed', U64(self.sealed_next), self.sealed_out)
            self.source.read(out, self.sealed_out, ctypes.sizeof(out))
            n = struct.unpack_from('<I', bytes(out), 0)[0]
            if n:
                lines.append(bytes(out)[4:4 + n].hex())
            self.sealed_next += 1
        if lines:
            with open(self.sealed_path, 'a') as f:
                f.write('\n'.join(lines) + '\n')

    def tick(self):
        self.runtime.tick()
        if self.voting and self.sealed_path and time.monotonic() - getattr(self, 'last_sealed', 0.0) > 0.02:
            self.last_sealed = time.monotonic()
            self.copy_sealed()
        if self.mailbox_path and time.monotonic() - self.last_write > 0.02:
            self.last_write = time.monotonic()
            m = Mailbox()
            if not self.runtime.mailbox(0, ctypes.byref(m)) and m.seq and m.seq != self.written:
                self.written = m.seq
                path = Path(self.mailbox_path)
                draft = path.with_suffix('.tmp')
                draft.write_text(json.dumps(mailbox_dict(m)))
                draft.replace(path)

    def check_view(self, owner):
        """The one comparison: the worm's in-place view against the chain's own full book readback
        (tc_live_sink_book), field by field, once the run has stopped committing."""
        sink = self.sink
        view = sink.alloc(VIEW_BYTES)
        owners = sink.alloc(4)
        sink.write(owners, ctypes.c_char_p(struct.pack('<I', owner)), 4)
        sink.run('tc_live_sink_worm_view', view, owners, U32(1), U64(0), threads=256)
        raw = (ctypes.c_uint8 * VIEW_BYTES)()
        sink.read(raw, view, VIEW_BYTES)
        f = struct.unpack(VIEW_FMT, bytes(raw))
        accounts, orders = self.layout[4], 4096
        words = 4 * (1 + accounts + orders)
        book = sink.alloc(8 * words)
        root = sink.alloc(32)
        sink.run('tc_live_sink_book', book, root)
        out = (U64 * words)()
        sink.read(out, book, ctypes.sizeof(out))
        executed, live = out[0], out[2]
        levels = {0: {}, 1: {}}
        for i in range(min(live, orders)):
            side_tick, _, account, remaining = out[4 * (1 + accounts + i):4 * (2 + accounts + i)]
            side, tick = divmod(side_tick, 1024)
            levels[side].setdefault(tick, []).append((account, remaining))
        def side_rows(side):
            ticks = sorted(levels[side], reverse=side == 0)[:16]
            rows = []
            for t in ticks:
                q = levels[side][t][:64]
                rows += [t, sum(r for _, r in q), len(q), sum(r for a, r in q if a == owner)]
            return rows + [0xFFFFFFFF, 0, 0, 0] * (16 - len(ticks))
        want = dict(valid=1, executed=executed, live=live,
                    best_bid=max(levels[0]) if levels[0] else 0xFFFFFFFF,
                    best_ask=min(levels[1]) if levels[1] else 0xFFFFFFFF,
                    own_net=ctypes.c_int64(out[4 + 4 * owner]).value if owner < accounts else 0,
                    bids=side_rows(0), asks=side_rows(1))
        got = dict(valid=f[6], executed=f[2], live=f[11], best_bid=f[13], best_ask=f[14], own_net=f[15],
                   bids=list(f[17:81]), asks=list(f[81:145]))
        differ = [k for k in want if want[k] != got[k]]
        return dict(equal=not differ, differ=differ, executed=executed, live=live, best_bid=want['best_bid'],
                    best_ask=want['best_ask'], levels=[len(levels[0]), len(levels[1])], tries=f[7])

    def stats(self):
        buf = ctypes.create_string_buffer(4096)
        n = self.runtime.stats(buf, len(buf))
        out = json.loads(buf.value[:n].decode())
        out.update(role=self.role, slots=self.slots)
        try:
            out['view_vs_book'] = self.check_view(self.owners[0])
        except Exception as e:  # reported, never fatal: the run's own checks stand
            out['view_vs_book'] = dict(error=str(e))
        m = Mailbox()
        if not self.runtime.mailbox(0, ctypes.byref(m)):
            out['mailbox0'] = mailbox_dict(m)
        if self.proposed:
            self.sink.run('tc_live_sink_worm_proposed', U32(1), self.live.results)
            out['proposed'] = dict(zip(('on', 'saved_results', 'spec_started', 'spec_saved'), self.live.words(4)))
        return out

    def close(self):
        self.runtime.close()
