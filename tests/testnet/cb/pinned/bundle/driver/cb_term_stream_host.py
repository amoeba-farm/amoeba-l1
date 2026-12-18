"""The stream endpoint's host-side helpers (cb_term_stream_gpu.py runs the endpoint and re-exports these).

A service validator's stop on SIGTERM (ServiceStop, SERVICE_STOP, service_stop_export), the host loop's files and
background writers (HostFiles), the ingress graph's credit, the opaque launch worker, the reply format and the leader's
close wait, and the optional fragment trace (TC_TERM_FRAG_TRACE, a diagnostic).
"""
from collections import deque
from pathlib import Path
from threading import Event, Thread, local
import ctypes
import os
import json
import struct
import time

from gpu_fixture_driver import U32, U64
import host_idle


# A service term that does not end cleanly (docs/runtime.md):
# a SIGTERM (the launcher's, after another endpoint failed; the gateway's, at its term-end timeout or after its own
# restart) stops a validator so that it still leaves its committed state. Before the ordering loop runs nothing can
# have executed, so it stops at once; in the loop it only asks the loop to stop (the leader closes its placement,
# every validator executes what commits until the leader's end or nothing more comes, STOP_QUIET_S); once it
# exports, a further SIGTERM changes nothing.
class ServiceStop(BaseException):
    """The ordering loop of a service validator stopped (SIGTERM): export the committed state, then exit."""


class _StopState(local):
    phase = 'setup'        # setup, loop or export
    asked = False
    event = None

    def check_setup(self):
        if self.event is not None and self.event.is_set():
            raise ServiceStop('signal')


SERVICE_STOP = _StopState()


# How long a stopping validator waits with nothing new executed before it exports. Not a protocol limit: it only
# bounds the drain of a term that is being stopped anyway (the gateway's kill after STOP_WAIT_S is the outer bound);
# a range's whole cycle is ~0.1 s on the shared rig, so two seconds without one means nothing more will commit.
STOP_QUIET_S = 2.0


class HostFiles:
    """The ordering host loop's files, off the loop (no disk on the path: docs/runtime.md). One background thread
    - appends the progress lines the loop posts (TC_TERM_PROGRESS_DUMP=1, progress-{role}.jsonl) from a bounded queue:
      the loop only builds the line; a write, a flush or a page-cache throttle that blocks on a stalled device blocks
      this thread. A line posted while LINES are still queued drops the oldest (`dropped`), never a wait;
    - keeps disk-{role}.json (written whole, renamed) with the background writers' counts (the vote file's disk
      errors and laps, the body archive's failed writes and dropped bodies), which the gateway's status shows and the
      watcher alerts on (disk-writer-errors), and the progress file's own write errors and dropped lines;
    - and a second thread looks for the files the loop waits on (`watch`: the gateway's end-position, the leader's
      end-chain.json) every POLL_S, so the loop reads a flag instead of the directory, and a write held by a stalled
      device never hides the term's end."""
    LINES = 64
    POLL_S = 0.02

    def __init__(self, directory, role, progress, watch=()):
        self.directory, self.role, self.progress = directory, role, progress
        self.lines = deque()
        self.health = None
        self.seen = {path: False for path in watch}
        self.stats = dict(lines=0, dropped=0, errors=0, last_error=None)
        self.wake = Event()
        self.stopping = False
        self.thread = Thread(target=self.run, name=f'host-files-{role}', daemon=True)
        self.thread.start()
        if self.seen:
            Thread(target=self.look, name=f'host-files-watch-{role}', daemon=True).start()

    def look(self):
        while not self.stopping and not all(self.seen.values()):
            for path in self.seen:
                if not self.seen[path]:
                    try:
                        self.seen[path] = path.exists()
                    except OSError:
                        pass
            time.sleep(self.POLL_S)

    def post(self, line):
        """The loop: a progress line (a dict), queued; never a wait."""
        if len(self.lines) >= self.LINES:
            try:
                self.lines.popleft()
                self.stats['dropped'] += 1
            except IndexError:
                pass
        self.lines.append(line)
        self.wake.set()

    def report_disk(self, health):
        """The loop: the background writers' counts (a dict); written to disk-{role}.json when they change."""
        self.health = health

    def exists(self, path):
        return self.seen.get(path, False)

    def run(self):
        out = None
        written = None
        while True:
            self.wake.wait(1.0)
            self.wake.clear()
            try:
                while self.lines:
                    line = self.lines.popleft()
                    if out is None:
                        out = open(self.directory / f'progress-{self.role}.jsonl', 'a')
                    out.write(json.dumps(line) + '\n')
                    self.stats['lines'] += 1
                if out is not None:
                    out.flush()
                health = self.health
                if health is not None:
                    health = dict(health, progress=dict(self.stats))
                    if health != written:
                        draft = self.directory / f'disk-{self.role}.json.tmp'
                        draft.write_text(json.dumps(dict(health, validator=self.role, t=round(time.time(), 3))))
                        draft.replace(self.directory / f'disk-{self.role}.json')
                        written = health
            except OSError as error:
                self.stats['errors'] += 1
                self.stats['last_error'] = str(error)[:200]
            if self.stopping and not self.lines:
                break
        if out is not None:
            try:
                out.close()
            except OSError:
                pass

    def close(self):
        """The term's end: the queued lines are written; never waits more than a second for a stalled device."""
        self.stopping = True
        self.wake.set()
        self.thread.join(1.0)


def _on_service_term(signum, frame):
    SERVICE_STOP.asked = True
    if SERVICE_STOP.phase == 'setup':
        raise ServiceStop('signal')


def service_stop_export(args, gpu, error):
    """Export this validator's committed state when its service term ends any way but cleanly (Live.stop_export).
    Best effort: a validator that cannot (its sink failed, or its state does not match its last range) writes
    nothing and the gateway decides from the others' exports."""
    SERVICE_STOP.phase = 'export'
    reason = 'signal' if isinstance(error, ServiceStop) else f'error: {type(error).__name__}: {error}'[:300]
    live = getattr(args, 'service_live', None)
    try:
        if live is not None:
            header = live.stop_export(gpu, reason)
        elif os.environ.get('TC_TERM_LIVE_SINK'):
            # The sink is made before the ordering loop: without it, nothing executed.
            from commitment_v2_model import market_accounts
            from service_state import write_unexecuted
            manifest = json.loads((args.funded_corpus / 'manifest.json').read_text())
            header = write_unexecuted(args.directory, args.role, manifest['genesis'], manifest.get('market'),
                                      market_accounts(len(manifest['collateral'])), int(manifest.get('executed') or 0),
                                      reason)
        else:
            return
        print(json.dumps(dict(service_stop_export=args.role, reason=reason, ranges=header.get('ranges'),
                              position=header.get('position'), sha256=header.get('sha256'))), flush=True)
        if live is not None and os.environ.get('TC_TERM_LIVE_EXEC_DIAG') == '1':
            # The sink's stage counters (result-{role}.json carries them after a clean end; a term stopped any other
            # way writes no result): exec-diag-{role}.json, read by the card bench (test_unified_cards.sh BENCH_DIAG).
            try:
                (Path(args.directory) / f'exec-diag-{args.role}.json').write_text(
                    json.dumps(dict(stop=reason, **live.execution_diagnostics())))
            except Exception as failure:
                print(json.dumps(dict(exec_diag=args.role, failed=str(failure)[:300])), flush=True)
    except Exception as failure:
        print(json.dumps(dict(service_stop_export=args.role, reason=reason, failed=str(failure)[:300])), flush=True)


class IngressGraphCredit:
    """One ordered successor beyond the current CUDA input graph."""
    def __init__(self, gpu, stream, cleanup):
        handle = ctypes.c_void_p
        create = gpu.api('cuEventCreate', ctypes.POINTER(handle), U32)
        destroy = gpu.api('cuEventDestroy_v2', handle)
        self.record = gpu.api('cuEventRecord', handle, handle)
        self.query = gpu.library.cuEventQuery
        self.query.argtypes, self.query.restype = (handle,), ctypes.c_int
        self.stream = stream
        self.available = deque()
        self.in_flight = deque()
        self.submitted = 0
        self.retired = 0
        self.successors = 0
        self.maximum = 0
        for _ in range(2):
            event = handle()
            create(ctypes.byref(event), U32(2))  # CU_EVENT_DISABLE_TIMING
            cleanup.callback(destroy, event)
            self.available.append(event)

    def ready(self):
        while self.in_flight:
            status = self.query(self.in_flight[0])
            if status == 600:  # CUDA_ERROR_NOT_READY
                break
            if status:
                raise RuntimeError(f'cuEventQuery ingress graph: CUDA error {status}')
            self.available.append(self.in_flight.popleft())
            self.retired += 1
        return bool(self.available)

    def submit(self, launch):
        event = self.available.popleft()
        self.successors += bool(self.in_flight)
        launch()
        self.record(event, self.stream)
        self.in_flight.append(event)
        self.submitted += 1
        self.maximum = max(self.maximum, len(self.in_flight))

    def finish(self):
        # The worker is stopped and its stream has been synchronized.
        self.ready()
        if self.in_flight or self.retired != self.submitted:
            raise RuntimeError('unretired input graph after stream synchronization')


class OpaqueLaunchWorker:
    """CUDA launch service for opaque GPU wake counters.

    Host idle (host_idle.py): the worker polls every min(interval/8, 125 us) as before. Only with
    TC_HOST_IDLE_WORKER=1, once the process has been quiet for the spin window, does it wait on the process's wake
    descriptor instead (TC_HOST_IDLE_WORKER_*: 50 us doubling to 10 ms), its rechecks then once a wait; activity
    anywhere in the process (a datagram, the card's progress) ends the wait at once, but the card's own launch
    counter does not, so it is off by default."""
    def __init__(self, gpu, stream, activity, initial, launch, interval_ns, name, queued=False,
                 recheck_ns=None, credit=None):
        self.gpu = gpu
        self.stream = stream
        self.activity, self.initial, self.launch = activity, initial, launch
        self.interval_ns = interval_ns
        self.recheck_ns = interval_ns if recheck_ns is None else recheck_ns
        self.queued = queued
        self.credit = credit
        self.signals = 0
        self.rechecks = 0
        self.failure = None
        self.stop = Event()
        self.gate = host_idle.gate(host_idle.WORKER)
        handle = ctypes.c_void_p
        self.bind = gpu.api('cuCtxSetCurrent', handle)
        self.worker = Thread(target=self.run, name=name)
        self.worker.start()

    def run(self):
        last = 0
        stamp = self.initial
        host_idle.name_thread(self.worker.name)   # top -H shows the worker by its name
        try:
            self.bind(self.gpu.context)
            try:
                while not self.stop.is_set():
                    notice = self.activity()
                    now = time.monotonic_ns()
                    signal = notice != stamp
                    if signal or now - last >= self.recheck_ns:
                        ready = self.credit.ready() if self.credit else (
                            self.queued or self.gpu.stream_idle(self.stream))
                        if ready:
                            if self.credit:
                                self.credit.submit(self.launch)
                            else:
                                self.launch()
                            self.signals += signal
                            self.rechecks += not signal
                            stamp, last = notice, now
                    if self.gate is not None and self.gate.idle():
                        self.gate.wait()   # the process is quiet: until activity, or the wait ladder's step
                    else:
                        self.stop.wait(min(self.interval_ns / 8_000_000_000, 0.000125))
            finally:
                self.bind(None)
        except Exception as error:
            self.failure = error

    def check(self):
        if self.failure is not None:
            raise RuntimeError('independent CUDA launch worker failed') from self.failure

    def close(self):
        self.stop.set()
        if self.gate is not None:
            host_idle.wake()     # out of an idle wait now, not at the end of its step
        self.worker.join()


def reply_format():
    """The API reply format the leader writes (tc_term_funded_api_compact_results: 0 full rows; 1 compact rows,
    TC/api-result/v2, the service's; 2 compact body-bound replies; 3 identity-prefixed rows). TC_TERM_REPLY_FORMAT is
    its production name (service/profiles/production.json); TC_TERM_TEST_COMPACT_RESULTS, the name it was qualified
    under, is read when that is unset. Both set and different is refused."""
    named, old = os.environ.get('TC_TERM_REPLY_FORMAT'), os.environ.get('TC_TERM_TEST_COMPACT_RESULTS')
    if named is not None and old is not None and named != old:
        raise ValueError('TC_TERM_REPLY_FORMAT and TC_TERM_TEST_COMPACT_RESULTS disagree')
    return int(named if named is not None else old if old is not None else '0')


def close_wait():
    """The leader's bounded range wait (mixed arrival close): TC_TERM_RANGE_CLOSE_WAIT_US (default 2000; 0 off) and
    TC_TERM_RANGE_CLOSE_MIN_ROWS (default 1, at most a range's 8,192). Returns (ns, rows)."""
    wait_us = int(os.environ.get('TC_TERM_RANGE_CLOSE_WAIT_US', '2000') or 0)
    rows = int(os.environ.get('TC_TERM_RANGE_CLOSE_MIN_ROWS', '1') or 1)
    if not 0 <= wait_us <= 10_000_000 or not 1 <= rows <= 8192:
        raise ValueError('TC_TERM_RANGE_CLOSE_WAIT_US is 0..10000000 and TC_TERM_RANGE_CLOSE_MIN_ROWS 1..8192')
    return wait_us * 1000, rows


# ---------------------------------------------------------------- fragment trace (diagnostic)
# TC_TERM_FRAG_TRACE=1 (off by default): the ordering card's fragment events (kernels/protocol/frag_trace.cuh) go to a
# ring in mapped, pinned host memory (2^TC_TERM_FRAG_TRACE_DEVICE_LOG2 records, default 2^23 = 128 MiB), written to
# frag-dev-{role}.bin when the run times out or ends; the oldest unverified ranges with their present bitmaps go to
# frag-oldest-{role}.json (and the stall dump). The bridge library writes frag-host-{role}.bin itself
# (cb_term_bridge_process_gpu.py names it). tests/testnet/cb/trace_decode.py reads all three.
FRAG_WORDS = 512


def frag_trace_attach(gpu, role):
    if os.getenv('TC_TERM_FRAG_TRACE') != '1' or role >= 4:
        return None
    if not gpu.has_function('tc_term_frag_trace_attach'):
        print(f'stream endpoint {role}: TC_TERM_FRAG_TRACE=1 but this ordering cubin has no fragment trace', flush=True)
        return None
    log2 = int(os.getenv('TC_TERM_FRAG_TRACE_DEVICE_LOG2', '23'))
    if not 10 <= log2 <= 28:
        raise ValueError('TC_TERM_FRAG_TRACE_DEVICE_LOG2 is 10..28')
    size = 64 + (16 << log2)
    host = ctypes.c_void_p()
    gpu.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)(
        ctypes.byref(host), size, 0x3)  # CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP
    ctypes.memset(host, 0, size)
    device = U64()
    gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(U64), ctypes.c_void_p, ctypes.c_uint)(
        ctypes.byref(device), host, 0)
    before = time.time_ns()
    gpu.run('tc_term_frag_trace_attach', device, U32(log2), U32(role))
    after = time.time_ns()
    header = (U64 * 4).from_address(host.value)
    if header[1] != 1 << log2:
        raise RuntimeError('GPU refused the fragment trace buffer')
    print(f'stream endpoint {role}: fragment trace on (2^{log2} card records)', flush=True)
    return dict(host=host, size=size, log2=log2, attach_host_ns=(before + after) // 2, attach_host_span=after - before)


def frag_oldest_decode(words):
    """tc_term_frag_trace_oldest's 512 words: the oldest unverified ranges, what this endpoint holds of each body
    and the fragments it is missing (index, byte offset and length in the body)."""
    frag = 1200
    out = dict(layout=words[0], who=words[1], next_archive=words[2], verified_commit=words[3], open_count=words[4],
               ranges_total=words[5], frames=words[6], wants=words[7], selective_wants=words[8], rx_dropped=words[9],
               stale_bodies=words[10], ring_drops=words[11], card_trace_records=words[12], wire_slots=words[13],
               ranges=[])
    bitmap_words = words[15]
    for i in range(words[14]):
        w = words[16 + 96 * i:16 + 96 * (i + 1)]
        body_id = b''.join(x.to_bytes(8, 'little') for x in w[3:7])
        k = w[0]
        size, count = w[2] & 0xffffffff, w[2] >> 32
        found = bool(w[1] & 8)
        entry_state, total, received = w[7] >> 32, w[8] & 0xffffffff, w[8] >> 32
        extent = total if found and total else size
        frames = (extent + frag - 1) // frag
        present = w[32:32 + bitmap_words]
        missing = [j for j in range(frames) if not (present[j // 64] >> (j % 64)) & 1] if found else list(range(frames))
        key = (int.from_bytes(body_id[0:4], 'little') & 0xfffff) | \
              (((int.from_bytes(body_id[4:8], 'little') - 1) & 0xfff) << 20)
        out['ranges'].append(dict(
            k=k, got=bool(w[1] & 1), known=bool(w[1] & 2), verified=bool(w[1] & 4), entry_found=found,
            mixed=bool(w[1] & 16), size=size, count=count, body_id=body_id.hex(), trace_key=key,
            entry=dict(slot=w[7] & 0xffffffff, state=entry_state, total=total, received=received, generation=w[9],
                       source=w[10] & 0xffffffff, pins=w[10] >> 32, touched=w[25]) if found else None,
            entries_with_id=w[11], frames=frames, held=frames - len(missing) if found else 0,
            present_bitmap=[hex(x) for x in present[:(frames + 63) // 64]] if found else None,
            missing=[dict(index=j, offset=j * frag, bytes=min(frag, extent - j * frag), pair=j - j % 2)
                     for j in missing[:256]],
            missing_count=len(missing),
            verified_at=w[12], request_at=w[13], repair_requested=w[14], full_want_at=w[15],
            wants=dict(full=w[16], selective=w[17], selective_fragments=w[18], extent=w[19],
                       extent_fragments=w[20], first_ns=w[21], last_ns=w[22],
                       extent_attempted=('fell back to full' if w[23] == (1 << 64) - 1 else w[23])),
            gap_deferred=w[24]))
    return out


def frag_trace_dump(gpu, trace, directory, role, bridge, why):
    """Write frag-dev-{role}.bin and frag-oldest-{role}.json (returns the decoded oldest ranges, or None). Each part
    is independent and diagnostic: a failure is reported in the result, never raised."""
    result = None
    try:
        scratch = gpu.alloc(8 * FRAG_WORDS)
        words = (U64 * FRAG_WORDS)()
        gpu.run('tc_term_frag_trace_oldest', scratch)
        gpu.read(words, scratch, ctypes.sizeof(words))
        result = frag_oldest_decode(list(words))
        result['why'] = why
        (directory / f'frag-oldest-{role}.json').write_text(json.dumps(result, indent=1))
    except Exception as error:  # diagnostic only
        result = dict(error=repr(error))
    if trace is not None:
        try:
            scratch = gpu.alloc(8 * 3)
            clock = (U64 * 3)()
            before = time.time_ns()
            gpu.run('tc_term_frag_trace_head', scratch)
            after = time.time_ns()
            gpu.read(clock, scratch, ctypes.sizeof(clock))
            mapped = (U64 * 4).from_address(trace['host'].value)
            # 64-byte header: magic, records, head, role, attach (host ns, card ns), dump (host ns, card ns); then the ring.
            head = struct.pack('<8sQQQqQqQ', b'FGTRDEV1', mapped[1], clock[0], role, trace['attach_host_ns'],
                               mapped[2], (before + after) // 2, clock[2])
            ring = ctypes.string_at(trace['host'].value + 64, trace['size'] - 64)
            with open(directory / f'frag-dev-{role}.bin', 'wb') as f:
                f.write(head)
                f.write(ring)
            result['card_trace'] = dict(records=clock[0], ring=mapped[1], file=f'frag-dev-{role}.bin')
        except Exception as error:
            result['card_trace'] = dict(error=repr(error))
    try:
        if hasattr(bridge.lib, 'tc_bridge_frag_trace_info'):
            info = (ctypes.c_uint64 * 4)()
            bridge.lib.tc_bridge_frag_trace_info.argtypes = (ctypes.POINTER(ctypes.c_uint64),)
            bridge.lib.tc_bridge_frag_trace_info.restype = None
            bridge.lib.tc_bridge_frag_trace_info(info)
            bridge.lib.tc_bridge_frag_trace_sync.restype = ctypes.c_int
            synced = bridge.lib.tc_bridge_frag_trace_sync()
            result['host_trace'] = dict(on=info[0], records=info[1], ring=info[2], sync_errno=synced,
                                        file=os.getenv('TC_BRIDGE_FRAG_TRACE_FILE'))
    except Exception as error:
        result['host_trace'] = dict(error=repr(error))
    return result
