"""The oracle service's ring hand-in to the execution image (docs/oracle.md;
the production line: docs/oracle.md).

The sink admits a close or settle import (kind 7) only when this validator's checked-value ring holds
the same row (settle/chain.cuh ring_check: the newest of the last 16 rows for (market, op, n); none =
refused, another = refused). The ring is the sink module's `__device__ settle::Ring imports`
(tests/core_b_live_sink.cu), written by the host only: row (published % 16), then `published` + 1.

Switch: TC_TERM_ORACLE_RING=PATH ('{role}' in it becomes the validator's role; unset: nothing here is
imported or called, so every existing run is what it was). PATH is the service's durable ring file:
64-byte rows (`settle::RingRow`), appended in the order the service posts them. The driver:
  1. at start, before the sink's first turn, posts the newest RING_ROWS rows of the file (a restart, a
     new term or a replay finds the rows its imports need: the ring is device memory and starts empty);
  2. on its polls (`Live.advance`, at most every POLL_S), posts the rows appended since, then writes
     PATH.posted (the count of rows posted, a decimal line, replaced by rename).
The service's rule: it sends its notes for a batch only once PATH.posted covers the rows that batch
produces. An import goes in only after every validator's notes (import_weight = all), so every card's
ring holds the row before the import can execute anywhere.

The leader (role 0) also hands the ring's device address to its ordering module
(`tc_term_import_ring_attach`, core_b_external_api_receive.cuh): the leader places a kind-7 request only
when its own ring holds that exact row, and ends the range right after it (an import must be the last
record of its range, core_b_exec.cuh). An ordering image without the kernel places no import at all.

A second source (staked AMBA backs the house maker, docs/markets.md): TC_TERM_CREDIT_RING=PATH
('{role}' substituted the same way) is the credit service's ring file (tensor-credit-svc: its credit import rows, op 7,
in the same 64- or 80-byte form), posted into the same `imports` ring beside the oracle's, with its own PATH.posted.
With both files the start (rule 1) posts the newest rows of each, together at most RING_ROWS: an equal share of the
ring each, a file with fewer rows leaving the rest to the other (RingFiles); the polls post each file's new rows in
turn. With one file, everything is as before.

A third source (the oracle mark, the worm guard's reference while the book is not two-sided; service/mark_feed.py):
TC_TERM_MARK_RING=PATH, OP_ORACLE_PRICE rows (op 5: n the feed's position, value the index), the same way.

Nothing here decides a vote or an outcome: the cards compare; the host only copies the service's rows.
"""
import ctypes
import json
import os
import re
import time

RING_ROWS = 16
ROW_BYTES = 64
HEAD_BYTES = 64          # published u64, list_replay u64, pad[6]
POLL_S = 0.005           # how often an advance looks at the file (a stat): not a protocol limit
STATS_S = 1.0            # how often the leader's import counters are written (PATH.imports.json): reporting only
# tc_term_import_stats (core_b_external_api_receive.cuh), in order.
IMPORT_STATS = ('ring_attached', 'placed', 'ended_range', 'filled_range', 'dropped_no_ring', 'dropped_bad_form',
                'dropped_not_in_ring', 'dropped_other_row', 'dropped_already_placed', 'imports_waited',
                'datagrams_waited', 'requests_waited', 'ranges_closed_for_import')


def symbol(image):
    """The `imports` global's name in IMAGE: it is declared in core_b_live_sink.cu's anonymous namespace, so
    its name is mangled with the build's path seed (pinned/build.sh fixes the seed): taken from the cubin's
    string table, which must hold exactly one such name."""
    with open(image, 'rb') as f:
        names = set(re.findall(rb'_ZN[0-9A-Za-z_]*core_b_live_sink_cu[0-9A-Za-z_]*7importsE(?=\0)', f.read()))
    if len(names) != 1:
        raise RuntimeError(f'{image}: {len(names)} names for the import ring')
    return names.pop()


def ring_path(template, role):
    return template.replace('{role}', str(role))


class Ring:
    """The `imports` global of a loaded sink module (IMAGE: its cubin, for the symbol's name)."""

    def __init__(self, gpu, image=None, name=None):
        from gpu_fixture_driver import U64
        name = name or symbol(image)
        self.gpu, self.U64 = gpu, U64
        address, size = U64(), ctypes.c_size_t()
        get = gpu.api('cuModuleGetGlobal_v2', ctypes.POINTER(U64), ctypes.POINTER(ctypes.c_size_t),
                      ctypes.c_void_p, ctypes.c_char_p)
        get(ctypes.byref(address), ctypes.byref(size), gpu.module, name)
        if size.value != HEAD_BYTES + RING_ROWS * ROW_BYTES:
            raise RuntimeError(f'the sink\'s import ring is {size.value} bytes, not {HEAD_BYTES + RING_ROWS * ROW_BYTES}')
        self.address, self.size = address.value, size.value

    def read(self):
        buf = ctypes.create_string_buffer(self.size)
        self.gpu.read(buf, self.U64(self.address), self.size)
        return buf.raw

    def published(self):
        return int.from_bytes(self.read()[:8], 'little')

    def post(self, row):
        """One row: the row first, then the count (two copies, in order on the legacy stream)."""
        if len(row) != ROW_BYTES:
            raise ValueError('a ring row is 64 bytes')
        n = self.published()
        at = self.address + HEAD_BYTES + (n % RING_ROWS) * ROW_BYTES
        self.gpu.write(self.U64(at), ctypes.c_char_p(bytes(row)), ROW_BYTES)
        self.gpu.write(self.U64(self.address), ctypes.c_char_p((n + 1).to_bytes(8, 'little')), 8)
        return n + 1


class RingFile:
    """The service's ring file, followed by the driver (rules 1 and 2 above). `start`: how many of its newest rows
    rule 1 posts (RING_ROWS: the whole ring; less when files share it, RingFiles)."""

    def __init__(self, ring, path, clock=time.monotonic, start=RING_ROWS):
        self.ring, self.path, self.taken, self.clock, self.next_poll = ring, path, 0, clock, 0.0
        self.counters = None        # the leader: (ordering module, device buffer), set by attach
        self.next_stats = 0.0
        rows = self._rows()
        start = max(0, len(rows) - start)
        for row in rows[start:]:          # rule 1: the newest RING_ROWS rows (its share of them), before any turn
            ring.post(row)
        self.taken = len(rows)
        self._ack()

    def _rows(self):
        try:
            with open(self.path, 'rb') as f:
                data = f.read()
        except FileNotFoundError:
            return []
        whole = len(data) // ROW_BYTES * ROW_BYTES   # a row being appended is taken on the next poll
        return [data[i:i + ROW_BYTES] for i in range(0, whole, ROW_BYTES)]

    def _ack(self):
        tmp = f'{self.path}.posted.tmp'
        with open(tmp, 'w') as f:
            f.write(f'{self.taken}\n')
        os.replace(tmp, f'{self.path}.posted')

    def poll(self, force=False):
        """Rule 2: post rows appended since the last poll; acknowledge the count. A stat at most every POLL_S."""
        now = self.clock()
        if not force and now < self.next_poll:
            return 0
        self.next_poll = now + POLL_S
        if self.counters is not None and now >= self.next_stats:
            self.next_stats = now + STATS_S
            self.write_counters()
        try:
            size = os.path.getsize(self.path)
        except FileNotFoundError:
            return 0
        if size // ROW_BYTES <= self.taken:
            return 0
        rows = self._rows()
        for row in rows[self.taken:]:
            self.ring.post(row)
        new = len(rows) - self.taken
        self.taken = len(rows)
        self._ack()
        return new


    def write_counters(self):
        """The leader's import counters (tc_term_import_stats) as PATH.imports.json, once a STATS_S: reporting only."""
        from gpu_fixture_driver import U64
        gpu, out = self.counters
        gpu.run('tc_term_import_stats', out)
        words = (U64 * 16)()
        gpu.read(words, out, ctypes.sizeof(words))
        tmp = f'{self.path}.imports.json.tmp'
        with open(tmp, 'w') as f:
            f.write(json.dumps(dict(zip(IMPORT_STATS, [int(w) for w in words]), at=time.time())))
        os.replace(tmp, f'{self.path}.imports.json')


def shares(counts, total=RING_ROWS):
    """How many of each file's newest rows rule 1 posts when several files share the ring: equal shares of `total`,
    one row at a time in file order, a file that has no more rows leaving its turn to the others."""
    out, left = [0] * len(counts), total
    while left and any(n < c for n, c in zip(out, counts)):
        for i, c in enumerate(counts):
            if left and out[i] < c:
                out[i] += 1
                left -= 1
    return out


class RingFiles:
    """Several services' ring files posted into the one ring (the oracle's and the credit service's): rule 1 with
    shares of the ring (shares), then each file followed as a RingFile, its own PATH.posted. poll and counters as
    RingFile's (the leader's import counters are written beside the first file)."""

    def __init__(self, ring, paths, clock=time.monotonic):
        counts = []
        for path in paths:
            try:
                counts.append(os.path.getsize(path) // ROW_BYTES)
            except FileNotFoundError:
                counts.append(0)
        self.files = [RingFile(ring, path, clock, start=n) for path, n in zip(paths, shares(counts))]

    @property
    def counters(self):
        return self.files[0].counters

    @counters.setter
    def counters(self, value):
        self.files[0].counters = value

    def poll(self, force=False):
        return sum(f.poll(force) for f in self.files)


def attach_ordering(gpu, ring):
    """The leader's ordering module takes the ring's address (same CUDA context as the sink module). False when
    the ordering image has no such kernel (then it places no kind-7 request at all)."""
    from gpu_fixture_driver import U64
    try:
        gpu.run('tc_term_import_ring_attach', U64(ring.address))
    except Exception:  # noqa: BLE001 - an image built before the kernel: imports are never placed
        return False
    return True


def attach(live, path, image, role=None, gpu=None):
    """Hook a Live listener (cb_live_term_gpu.py): post the file's rows now, before its first turn, and poll on
    its advances. With `gpu` (the leader's ordering module), hand it the ring's address. Returns the RingFile.
    `path` may be a list of files (TC_TERM_ORACLE_RING, TC_TERM_CREDIT_RING, TC_TERM_MARK_RING): one ring, a RingFiles
    over them."""
    ring = Ring(live.sink, image)
    paths = [path] if isinstance(path, str) else list(path)
    paths = [ring_path(p, role) if role is not None else p for p in paths]
    follower = RingFile(ring, paths[0]) if len(paths) == 1 else RingFiles(ring, paths)
    live.oracle_ring = follower
    live.oracle_ordering = attach_ordering(gpu, ring) if gpu is not None else None
    if live.oracle_ordering:
        out = gpu.alloc(8 * 16)
        gpu.clear(out, 0, 8 * 16)
        follower.counters = (gpu, out)
    return follower
