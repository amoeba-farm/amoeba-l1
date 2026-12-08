"""The funded validator's disk side: archives and the vote log (cb_term_funded_stream_gpu.py re-exports these).

Archive paths and records (prepare_archive_paths, persist_record, persist_in_place), the archive server the card asks
for bodies (ArchiveServer), the background archive writer and its lag histogram (BackgroundArchive, LagHistogram), and
the fixed-size vote log (FixedVoteLog).
"""
import ctypes
import json
import os
import mmap
import struct
import threading
import time

from gpu_fixture_driver import U32, U64


def prepare_archive_paths(directory, names, sizes=None, *, reserve_slots=0, reserve_bytes=0):
    """Make record paths and optional materialized storage durable before ingress."""
    empty = memoryview(bytes(max(sizes.values()))) if sizes else None
    reservation = None
    if reserve_slots:
        stat = os.statvfs(directory)
        block = stat.f_frsize
        planned = reserve_slots * ((reserve_bytes + block - 1) // block) * block
        if sizes or not 0 < reserve_slots <= len(names) or reserve_bytes <= 0:
            raise ValueError('invalid empty archive reserve pool')
        if planned > stat.f_bavail * block:
            raise OSError(f'archive reservation requires {planned} bytes on {directory}')
        fallocate = ctypes.CDLL(None, use_errno=True).fallocate
        fallocate.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64)
        fallocate.restype = ctypes.c_int
        reservation = dict(slots=reserve_slots, bytes_per_slot=reserve_bytes, physical_bytes=0)
        started = time.monotonic_ns()
    for k, name in enumerate(names):
        with (directory / name).open('xb') as f:
            if k < reserve_slots:
                # Linux FALLOC_FL_KEEP_SIZE reserves blocks without writing a logical body.
                if fallocate(f.fileno(), 0x01, 0, reserve_bytes) != 0:
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error), str(directory / name))
                slot = os.fstat(f.fileno())
                if slot.st_size or slot.st_blocks * 512 < reserve_bytes:
                    raise RuntimeError(f'archive reservation did not produce an empty allocated slot {name}')
                reservation['physical_bytes'] += slot.st_blocks * 512
            if empty is not None:
                size = sizes[name]
                if f.write(empty[:size]) != size:
                    raise RuntimeError(f'short archive allocation for {name}')
                f.flush()
            os.fsync(f.fileno())
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if reservation is not None:
        reservation['setup_ns'] = time.monotonic_ns() - started
    return reservation


def persist_record(path, data, prepared=False, trace=None):
    if trace is not None:
        trace.append(time.monotonic_ns())
    with path.open('r+b' if prepared else 'xb') as f:
        if prepared and os.fstat(f.fileno()).st_size != 0:
            raise RuntimeError(f'durable record {path.name} already written')
        f.write(data)
        f.flush()
        if trace is not None:
            trace.append(time.monotonic_ns())
        sync = os.fdatasync if prepared else os.fsync
        sync(f.fileno())
    if not prepared:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    if trace is not None:
        trace.append(time.monotonic_ns())
    return path.read_bytes()


def persist_in_place(path, data, dsync, trace, preallocated=False, shrink=False, reuse=False):
    """Sync the exact record and read it back into its own transfer buffer. `reuse` (the range ring): the
    slot's file still holds the retired range of its previous turn, which is cut before the new body."""
    if trace is not None:
        trace.append(time.monotonic_ns())
    fd = os.open(path, os.O_RDWR | (os.O_DSYNC if dsync else 0))
    try:
        if reuse:
            # The card posts range k >= R only after range k - (R - 1), the slot's previous range, retired
            # (archived and acknowledged): its bytes are no longer needed (docs/runtime.md).
            os.ftruncate(fd, 0)
        if preallocated:
            # Stage B (arrival close, docs/arrival-sequencing section 11): a range closed early is shorter
            # than the slot preallocated for its configured width; the empty slot is cut to the body.
            if shrink and os.fstat(fd).st_size > len(data) and os.pread(fd, 8, 0) == bytes(8):
                os.ftruncate(fd, len(data))
            if os.fstat(fd).st_size != len(data) or os.pread(fd, 8, 0) != bytes(8):
                raise RuntimeError(f'durable record {path.name} has no empty preallocated slot')
        elif os.fstat(fd).st_size:
            raise RuntimeError(f'durable record {path.name} already written')
        if os.pwritev(fd, [data], 0) != len(data):
            raise RuntimeError(f'short durable write for {path.name}')
        if trace is not None:
            trace.append(time.monotonic_ns())
        if not dsync:
            os.fdatasync(fd)
        if trace is not None:
            trace.append(time.monotonic_ns())
        if os.preadv(fd, [data], 0) != len(data):
            raise RuntimeError(f'short durable readback for {path.name}')
    finally:
        os.close(fd)
    return data


class LagHistogram:
    """Bounded latency statistics (BackgroundArchive's queued -> on-disk time): a log histogram of 8 buckets an octave
    (each within 9.1% of its values) from 1 us up, plus the exact count and maximum. Memory is fixed however long the
    term runs; a percentile is its bucket's upper edge."""
    STEPS = 8
    BUCKETS = 8 * 44          # 1 us .. 2^44 ns (about 4.9 hours): anything longer lands in the last bucket

    def __init__(self):
        self.counts = [0] * self.BUCKETS
        self.n = 0
        self.max = 0

    def add(self, ns):
        ns = max(0, int(ns))
        self.n += 1
        self.max = max(self.max, ns)
        if ns < 1000:
            i = 0
        else:
            octave = ns.bit_length() - 1
            fraction = (ns - (1 << octave)) * self.STEPS >> octave      # 0..STEPS-1 within the octave
            i = min(self.BUCKETS - 1, (octave - 9) * self.STEPS + fraction)
        self.counts[i] += 1

    def upper(self, i):
        if i == 0:
            return 1000
        octave, fraction = divmod(i, self.STEPS)
        octave += 9
        return (1 << octave) + ((fraction + 1) << octave) // self.STEPS

    def at(self, q):
        if not self.n:
            return 0
        rank = max(1, -(-int(q * self.n * 1000) // 1000))
        seen = 0
        for i, c in enumerate(self.counts):
            seen += c
            if seen >= rank:
                return min(self.upper(i), self.max)
        return self.max


class ArchiveServer:
    """Catch-up from the leader's body archive (docs/runtime.md), the host's part: it moves bytes.

    A follower that fell further behind than the leader's source ring wants bodies whose source slots newer ranges
    took. The leader's card names each such (follower, replay slot, range) in a mapped mailbox; this thread copies
    that range's body from the leader's own background archive (the queued copy, else its file: what the card
    verified and the host already read back) into the replay slot in card memory with the copy engine, on its own
    stream, then writes the answer word (the size it copied, 0 for none). It parses, verifies and decides nothing:
    the card checks the size against its own record and sends the fragments, and the follower checks the body
    against the order root its proposal signs. Nothing waits for it: no vote, proposal or ordinary body send goes
    through here, and a range it cannot find stays asked (the card asks again on the follower's next WANT).
    Bodies come from its own memory first: the archive's writer threads copy every body they take into a ring of
    slots here (one a range, slot k % slots, TC_TERM_ARCHIVE_SERVE_BYTES in all, default 1 GiB; a memory protection,
    not a pace), allocated once, so the driver's loop, which hands the archive its bodies, allocates nothing more
    and copies nothing more (holding the bodies themselves kept the loop's allocations on fresh pages: ~1 ms at
    400k). With the range ring the archive's files are one a ring slot (a later range overwrites
    them), so
    that copy is the only one past the archive's queue; with the fixed layout a range's own file is read when it is
    no longer in memory."""
    SLOTS = 8   # archive_serve::SLOTS
    PEERS = 4   # N

    def __init__(self, gpu, bodies, stride):
        self.gpu, self.bodies, self.stride = gpu, bodies, stride
        self.kept_bound = int(os.environ.get('TC_TERM_ARCHIVE_SERVE_BYTES', '') or (1 << 30))
        self.kept_slots = max(self.SLOTS, self.kept_bound // stride)
        self.kept = bytearray(self.kept_slots * stride)   # the ring: slot k % kept_slots holds range k
        self.kept_k = [-1] * self.kept_slots
        self.kept_len = [0] * self.kept_slots
        self.kept_lock = threading.Lock()
        n = self.PEERS * self.SLOTS
        self.n = n
        self.box_ptr = gpu.alloc_host(16 * n)
        ctypes.memset(self.box_ptr.value, 0, 16 * n)
        self.words = (ctypes.c_uint32 * (4 * n)).from_address(self.box_ptr.value)
        self.replay = gpu.alloc(n * stride)
        self.stage_ptr = gpu.alloc_host(stride)
        self.htod = gpu.api('cuMemcpyHtoDAsync_v2', U64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
        self.bind = gpu.api('cuCtxSetCurrent', ctypes.c_void_p)
        # The card's pace a follower: TC_TERM_ARCHIVE_SERVE_MBPS, else half the bridge's per-peer pace
        # (TC_BRIDGE_TX_PACE_MBPS), else 400 Mbit/s; in fragments (1,200 bytes and headers) a millisecond.
        pace = float(os.environ.get('TC_BRIDGE_TX_PACE_MBPS', '0') or 0)
        mbps = float(os.environ.get('TC_TERM_ARCHIVE_SERVE_MBPS', '') or (pace / 2 if pace > 0 else 400))
        self.frames_per_ms = max(1, int(mbps * 1e6 / 8 / 1300 / 1000))
        out = gpu.alloc(8)
        gpu.run('tc_term_archive_serve', U64(self.box_ptr.value), self.replay, U32(stride), U32(self.SLOTS),
                U32(self.PEERS), U32(self.frames_per_ms), out)
        accepted = U64()
        gpu.read(ctypes.byref(accepted), out, 8)
        gpu.free(out)
        if accepted.value != 1:
            raise RuntimeError('the card refused the archive serve (no archive_serve in this image, or the range ring)')
        self.answered = [0] * n
        self.stats = dict(slots=self.SLOTS, stride=stride, frames_per_ms=self.frames_per_ms, asked=0, served=0, absent=0, busy=0, from_queue=0,
                          from_file=0, from_memory=0, kept_bound=self.kept_bound, bytes=0, copy_ms_max=0.0, first_k=None, last_k=None)
        self.failure = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name='archive-serve', daemon=True)
        self.thread.start()
        print(json.dumps(dict(archive_serve='on', stride=stride, frames_per_ms=self.frames_per_ms)), flush=True)

    def keep(self, k, data):
        """An archive writer thread, for each body it takes: its copy in the ring (off the driver's loop)."""
        n = len(data)
        if k < 0 or not 0 < n <= self.stride:
            return
        s = k % self.kept_slots
        at = s * self.stride
        with self.kept_lock:
            self.kept_k[s] = -1
            self.kept[at:at + n] = data
            self.kept_len[s] = n
            self.kept_k[s] = k

    def lookup(self, k):
        s = k % self.kept_slots
        with self.kept_lock:
            if self.kept_k[s] == k:
                at = s * self.stride
                return bytes(self.kept[at:at + self.kept_len[s]]), 'from_memory'
        archive, name = self.bodies.nodisk_archive, self.bodies.archive_name(k)
        if archive is not None:
            with archive.cond:
                entry = archive.queued.get(name)
                busy = name in archive.busy
                lost = archive.lost.get(name) == k
            if entry is not None and entry['k'] == k:
                return entry['data'], 'from_queue'
            if busy or lost:
                return None, 'busy' if busy else 'absent'
        if self.bodies.ring:
            return None, 'absent'   # the ring's file is its slot's: it may hold a later range
        try:
            data = (self.bodies.store / name).read_bytes()
        except OSError:
            return None, 'absent'
        return (data, 'from_file') if data else (None, 'absent')

    def run(self):
        n, words = self.n, self.words
        try:
            self.bind(self.gpu.context)
            stream = self.gpu.stream()
            shown = 0.0
            busy_until = 0.0
            while not self.stop.is_set():
                moved = False
                for i in range(n):
                    seq = words[n + i]
                    if seq == self.answered[i]:
                        continue
                    k = words[i] - 1
                    moved = True
                    self.stats['asked'] += 1
                    data, where = self.lookup(k) if k >= 0 else (None, 'absent')
                    size = 0
                    if data is not None and 0 < len(data) <= self.stride:
                        began = time.monotonic_ns()
                        ctypes.memmove(self.stage_ptr.value, bytes(data), len(data))
                        self.htod(U64(self.replay.value + i * self.stride), self.stage_ptr.value, len(data), stream)
                        self.gpu.stream_sync(stream)
                        size = len(data)
                        self.stats['served'] += 1
                        self.stats['bytes'] += size
                        self.stats['copy_ms_max'] = max(self.stats['copy_ms_max'],
                                                        round((time.monotonic_ns() - began) / 1e6, 3))
                        if self.stats['first_k'] is None:
                            self.stats['first_k'] = k
                        self.stats['last_k'] = k
                    self.stats[where] += 1
                    words[3 * n + i] = size   # done_size, then done_seq (x86 keeps the order of the stores)
                    words[2 * n + i] = seq
                    self.answered[i] = seq
                now = time.monotonic()
                if moved:
                    busy_until = now + 1.0
                elif now < busy_until:
                    self.stop.wait(0.001)   # serving: the next range's ask comes within milliseconds
                else:
                    # Idle (no follower behind): wake rarely, so the leader's driver loop, which shares the
                    # interpreter's lock with this thread, is not interrupted 500 times a second for nothing.
                    # The first ask of a catch-up waits at most this long; the follower re-asks meanwhile.
                    self.stop.wait(0.05)
                if moved and now - shown >= 1.0:  # one line a second while it serves (the run's log)
                    shown = now
                    print(json.dumps(dict(archive_serve=self.stats)), flush=True)
        except BaseException as error:
            self.failure = error
            print(json.dumps(dict(archive_serve='stopped', why=repr(error))), flush=True)
        finally:
            try:
                self.bind(None)
            except RuntimeError:
                pass

    def halt(self):
        """Stop the thread and wait for it: it reads the mapped mailbox, which goes away with the CUDA context (the
        endpoint's cleanup calls this before the context is destroyed; a thread left polling it died on SIGSEGV)."""
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=5)

    def report(self, gpu):
        self.halt()
        out = gpu.alloc(8 * 14)
        try:
            gpu.run('tc_term_archive_serve_stats', out)
            card = (U64 * 14)()
            gpu.read(ctypes.byref(card), out, ctypes.sizeof(card))
        finally:
            gpu.free(out)
        names = ('stale_wants', 'stale_wants_served', 'asks', 'loaded', 'absent', 'frames_sent', 'replays',
                 'hint_frames', 'asked_again', 'wrong_size', 'headers_kept', 'retired_wants', 'proposals_from_headers')
        return dict(self.stats, on=bool(card[0]), card=dict(zip(names, list(card)[1:])),
                    failure=None if self.failure is None else repr(self.failure))


class BackgroundArchive:
    """TC_TERM_NODISK: the body archive written behind the chain (docs/runtime.md). The card counts a body from its own
    verified bytes;
    the host hands a copy here and goes on. put() never waits for a disk: it queues the copy and returns.

    - `threads` writers (the profile's archive workers) take entries oldest first; `write(entry)` is the caller's
      synced write and readback (Bodies.nodisk_write) and raises on any failure.
    - A failed write (EIO, ENOSPC, a short write, a readback that differs) never stops the validator (the
      rule: a disk never sets the chain's pace; the archive is audit and catch-up material): it is counted
      (`failed`, `last_error`), the range is `lost` (its file does not hold it) and the writer goes on with the next
      body. What is lost: that range's archived body (a later range of the same ring slot that writes cleanly
      replaces the loss). The driver reports the counts (progress thread, the gateway's status, the watcher's
      disk-writer-errors) and the term end reads back only the ranges that are not lost. `fatal=True` (the stage-1
      draft path, whose write is the body's acknowledgement) keeps the old rule: the first failure stops the
      archive and is raised again by the next put() or check().
    - Entries are keyed by file name. A newer body for a file whose older body is still queued replaces it (the
      range ring reuses one file a slot: the older body would be overwritten anyway), counted `superseded`. Two
      bodies of one file are never written at once, and a file's bodies are written in the order they came.
    - Memory is bounded by `bound_bytes` (R4's B, a protection against running the process out of memory while
      the disk stalls, not a pacing rule): beyond it the oldest queued entries are dropped (`dropped`), a gap in
      the archive (also `lost`), never a wait. The newest entry is always kept.
    - drain() writes everything still queued and stops the writers (a term's end; its stats need the files)."""

    def __init__(self, write, threads, bound_bytes, name='nodisk-bodies', fatal=False):
        if threads < 1 or bound_bytes < 1:
            raise ValueError('a background archive needs a writer and a memory bound')
        self.write, self.bound, self.fatal = write, bound_bytes, fatal
        self.cond = threading.Condition()
        self.queued = {}          # file name -> entry (insertion order: oldest first)
        self.busy = set()         # file names being written
        self.bytes = 0
        self.error = None
        self.closing = False
        self.stats = dict(posted=0, written=0, superseded=0, dropped=0, failed=0, queue_max=0, bytes_max=0,
                          write_ns_max=0, bound_bytes=bound_bytes, writers=threads)
        self.last_error = None
        self.behind = LagHistogram()  # per written entry: queued -> on disk, synced and read back (bounded)
        self.dropped_ranges = []      # the first 64
        self.failed_ranges = []       # the first 64
        self.lost = {}                # file name -> the range its file should hold and does not (dropped or failed)
        self.tap = None               # the leader's archive serve: its copy of every body taken (ArchiveServer.keep)
        self.writers = [threading.Thread(target=self.run, name=f'{name}-{i}', daemon=True) for i in range(threads)]
        for t in self.writers:
            t.start()

    def check(self):
        if self.error is not None:
            raise RuntimeError('background body archive failed') from self.error

    def disk_errors(self):
        """(failed writes, dropped bodies, the last error): the driver's progress thread reports them."""
        with self.cond:
            return self.stats['failed'], self.stats['dropped'], self.last_error

    def lost_ranges(self):
        """The ranges whose file does not hold them (dropped past the bound, or a failed write) and that no later
        range of the same file replaced."""
        with self.cond:
            return set(self.lost.values())

    def put(self, name, k, data, **extra):
        entry = dict(extra, name=name, k=k, data=data, queued_at=time.monotonic_ns())
        with self.cond:
            self.check()
            if self.closing:
                raise RuntimeError('background body archive is closed')
            old = self.queued.pop(name, None)
            if old is not None:
                self.bytes -= len(old['data'])
                self.stats['superseded'] += 1
            self.queued[name] = entry
            self.bytes += len(data)
            self.stats['posted'] += 1
            while self.bytes > self.bound and len(self.queued) > 1:
                oldest = next(iter(self.queued))
                gone = self.queued.pop(oldest)
                self.bytes -= len(gone['data'])
                self.stats['dropped'] += 1
                self.lost[oldest] = gone['k']
                if len(self.dropped_ranges) < 64:
                    self.dropped_ranges.append(gone['k'])
            self.stats['queue_max'] = max(self.stats['queue_max'], len(self.queued))
            self.stats['bytes_max'] = max(self.stats['bytes_max'], self.bytes)
            self.cond.notify()

    def take(self):
        """The oldest queued entry whose file is not being written; None once closing and nothing is left."""
        with self.cond:
            while True:
                if self.error is not None:
                    return None
                for name, entry in self.queued.items():
                    if name not in self.busy:
                        del self.queued[name]
                        self.bytes -= len(entry['data'])
                        self.busy.add(name)
                        return entry
                if self.closing and not self.queued:
                    return None
                self.cond.wait()

    def run(self):
        while True:
            entry = self.take()
            if entry is None:
                return
            if self.tap is not None:
                try:
                    self.tap(entry['k'], entry['data'])   # the leader's archive serve: a copy, on this thread
                except Exception:
                    pass
            try:
                self.write(entry)
            except BaseException as exc:
                with self.cond:
                    self.busy.discard(entry['name'])
                    self.stats['failed'] += 1
                    self.last_error = f'range {entry["k"]}: {type(exc).__name__}: {exc}'[:300]
                    self.lost[entry['name']] = entry['k']
                    if len(self.failed_ranges) < 64:
                        self.failed_ranges.append(entry['k'])
                    if self.fatal or not isinstance(exc, Exception):
                        self.error = self.error or exc
                    self.cond.notify_all()
                if self.fatal or not isinstance(exc, Exception):
                    return
                continue
            done = time.monotonic_ns()
            with self.cond:
                self.busy.discard(entry['name'])
                if self.lost.get(entry['name'], -1) <= entry['k']:
                    self.lost.pop(entry['name'], None)
                self.stats['written'] += 1
                self.stats['write_ns_max'] = max(self.stats['write_ns_max'], done - entry['queued_at'])
                self.behind.add(done - entry['queued_at'])
                self.cond.notify_all()

    def drain(self):
        began = time.monotonic_ns()
        with self.cond:
            self.closing = True
            self.cond.notify_all()
        for t in self.writers:
            t.join()
        self.stats['drain_after_run_ns'] = time.monotonic_ns() - began
        self.check()

    def report(self):
        behind = self.behind
        with self.cond:
            lost = sorted(set(self.lost.values()))
            return dict(self.stats, dropped_ranges=list(self.dropped_ranges), failed_ranges=list(self.failed_ranges),
                        last_error=self.last_error, lost=len(lost), lost_ranges=lost[:64],
                        written_after_post_ns=dict(p50=behind.at(0.5), p99=behind.at(0.99), max=behind.max,
                                                   samples=behind.n, resolution='log histogram, 8 buckets an octave'))


class FixedVoteLog:
    """Store exact vote records in preallocated, write-once fixture slots."""

    SLOT_BYTES = 4096

    def __init__(self, directory, slots, sync_mode=0, ring=False):
        self.path = directory / 'vote-slots.bin'
        self.slots = slots
        self.sync_mode = sync_mode
        # The range ring: record `sequence` goes to slot (sequence - 1) % slots and overwrites the record
        # `slots` before it (capacity 2R; the card reuses a slot only after its range retired).
        self.ring = ring
        # A transfer market keeps every vote record at its own offset, except with no disk on the voting path: there
        # the card's vote ring and its background writer (native_vote.NodiskVoteRing) lay the file out as a ring of
        # `slots` records, and the term end reads it as one (retained_window).
        self.keep_history = (os.environ.get('TC_TERM_MARKET_TRANSFER') == '1' and
                             os.environ.get('TC_TERM_NODISK') != '1')
        with self.path.open('xb') as stream:
            empty = bytes(self.SLOT_BYTES * slots)
            if stream.write(empty) != len(empty):
                raise RuntimeError('short vote journal allocation')
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

        flags = os.O_RDWR | (os.O_DIRECT | os.O_DSYNC if sync_mode == 2 else 0)
        self.fd = os.open(self.path, flags) if sync_mode else None
        self.aligned = mmap.mmap(-1, self.SLOT_BYTES) if sync_mode == 2 else None

    def close(self):
        if self.aligned is not None:
            self.aligned.close()
        if self.fd is not None:
            os.close(self.fd)

    def offset(self, sequence):
        if self.keep_history and sequence >= 1:
            return (sequence-1) * self.SLOT_BYTES
        if self.ring and sequence >= 1:
            return (sequence - 1) % self.slots * self.SLOT_BYTES
        if not 1 <= sequence <= self.slots:
            raise RuntimeError('vote journal sequence exceeds its allocation')
        return (sequence - 1) * self.SLOT_BYTES

    def reused(self, sequence):
        return self.ring and sequence > self.slots

    def write(self, sequence, record):
        if not 32 <= len(record) <= self.SLOT_BYTES - 4:
            raise RuntimeError('unexpected vote record length')
        offset = self.offset(sequence)
        if self.keep_history and sequence > self.slots:
            # An absolute, write-once slot even when the device reuses its range ring.
            with self.path.open('r+b', buffering=0) as stream:
                os.posix_fallocate(stream.fileno(), offset, self.SLOT_BYTES)
                if os.pread(stream.fileno(), 4, offset) != bytes(4):
                    raise RuntimeError('transfer vote slot already written')
        payload = struct.pack('<I', len(record)) + record
        if self.sync_mode == 1:
            if not self.reused(sequence) and os.pread(self.fd, 4, offset) != bytes(4):
                raise RuntimeError('vote journal slot already written')
            if os.pwritev(self.fd, [payload], offset, os.RWF_DSYNC) != len(payload):
                raise RuntimeError('short durable vote range write')
            persisted = os.pread(self.fd, len(payload), offset)
            if persisted != payload:
                raise RuntimeError('opaque durable data mismatch')
            return persisted[-32:]
        if self.sync_mode == 2:
            if os.preadv(self.fd, [self.aligned], offset) != self.SLOT_BYTES:
                raise RuntimeError('short preallocated vote slot read')
            if not self.reused(sequence) and self.aligned[:4] != bytes(4):
                raise RuntimeError('vote journal slot already written')
            self.aligned[:] = payload.ljust(self.SLOT_BYTES, b'\0')
            if os.pwritev(self.fd, [self.aligned], offset) != self.SLOT_BYTES:
                raise RuntimeError('short durable direct vote slot write')
            if os.preadv(self.fd, [self.aligned], offset) != self.SLOT_BYTES:
                raise RuntimeError('short direct vote readback')
            persisted = self.aligned[:len(payload)]
            if persisted != payload:
                raise RuntimeError('opaque durable data mismatch')
            return persisted[-32:]
        with self.path.open('r+b', buffering=0) as stream:
            fd = stream.fileno()
            if not self.reused(sequence) and os.pread(fd, 4, offset) != bytes(4):
                raise RuntimeError('vote journal slot already written')
            if os.pwrite(fd, payload, offset) != len(payload):
                raise RuntimeError('short vote journal write')
            os.fdatasync(fd)
            persisted = os.pread(fd, len(payload), offset)
            if persisted != payload:
                raise RuntimeError('opaque durable data mismatch')
        return persisted[-32:]

    def read(self, sequence):
        offset = self.offset(sequence)
        with self.path.open('rb', buffering=0) as stream:
            fd = stream.fileno()
            header = os.pread(fd, 4, offset)
            if len(header) != 4:
                raise RuntimeError('short durable vote header')
            size, = struct.unpack('<I', header)
            if not 32 <= size <= self.SLOT_BYTES - 4:
                raise RuntimeError('invalid durable vote slot')
            record = os.pread(fd, size, offset + 4)
            if len(record) != size:
                raise RuntimeError('short durable vote read')
        return record
