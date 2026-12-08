"""A native byte-only durable vote worker; the GPU owns all vote decisions."""
import ctypes
import os
import time
from pathlib import Path
from gpu_fixture_driver import U32, U64

class NativeVoteWal:
    def __init__(self,gpu,votes,scratch):
        self.gpu=gpu
        self.slots=votes.slots
        # The range ring (docs/runtime.md): the vote file is a ring of 2R slots (record seq in slot
        # (seq-1) % 2R), and so are this trace and the card's stamps.
        self.ring=getattr(votes,'ring',False)
        self.trace=(U64*(4*self.slots))()
        self.done=0
        self.worker=None
        self.host=ctypes.c_void_p();self.device=U64()
        self.lib=ctypes.CDLL(os.environ['TC_NATIVE_WAL_LIBRARY'])
        handle=ctypes.c_void_p
        for name,params,result in (
            ('lane_start',[ctypes.c_int,handle,handle,U32,U32],handle),
            ('lane_stop',[handle,ctypes.POINTER(U64)],ctypes.c_int),
            ('lane_error',[handle],ctypes.c_int)):
            f=getattr(self.lib,name);f.argtypes=params;f.restype=result
        if self.ring:
            entry = 'lane_start_archive' if getattr(votes, 'keep_history', False) else 'lane_start_ring'
            writer = getattr(self.lib, entry, None)
            if writer is None:
                raise RuntimeError(f'vote WAL library lacks {entry}: rebuild pinned/host/native_vote.c')
            writer.argtypes=[ctypes.c_int,handle,handle,U32]
            writer.restype=handle
        alloc=gpu.api('cuMemHostAlloc',ctypes.POINTER(handle),ctypes.c_size_t,U32)
        mapped=gpu.api('cuMemHostGetDevicePointer_v2',ctypes.POINTER(U64),handle,U32)
        self.free=gpu.api('cuMemFreeHost',handle)
        alloc(ctypes.byref(self.host),4224,U32(3))
        try:
            ctypes.memset(self.host,0,4224)
            mapped(ctypes.byref(self.device),self.host,U32(0))
            gpu.run('tc_native_wal_attach',self.device,scratch)
            ok=U64();gpu.read(ctypes.byref(ok),scratch,8)
            if ok.value!=1: raise RuntimeError('GPU refused native vote storage registration')
            self.worker=(writer(votes.fd,self.host,self.trace,self.slots) if self.ring else
                         self.lib.lane_start(votes.fd,self.host,self.trace,self.slots,0))
            if not self.worker: raise RuntimeError('could not start native fixed vote-file writer')
        except BaseException:
            self.free(self.host);self.host=None;raise

    def check(self):
        err=self.lib.lane_error(self.worker)
        if err: raise OSError(err,'native vote storage failed')

    def stop(self):
        if self.worker:
            done=U64()
            err=self.lib.lane_stop(self.worker,ctypes.byref(done))
            self.done=done.value;self.worker=None
            if err: raise OSError(err,'native vote storage stopped')

    def close(self):
        try:
            self.gpu.sync()
        except BaseException:
            # Stop the native reader. The context teardown owns its mapped
            # allocation if CUDA could not confirm GPU access had ended.
            self.stop()
            raise
        try:
            self.stop()
        finally:
            if self.host:
                self.free(self.host);self.host=None

    def finish(self,clock_samples):
        from cb_live_term_clocks import gpu_to_host
        self.stop()
        vals=(U64*(3+3*self.slots))()
        dev=self.gpu.alloc(ctypes.sizeof(vals))
        self.gpu.run('tc_native_wal_stats',dev)
        self.gpu.read(vals,dev,ctypes.sizeof(vals))
        if list(vals[:3])!=[self.done]*3: raise RuntimeError(f'native WAL mismatch: {list(vals[:3])}, disk={self.done}')
        # Ring: the retained records' rows, oldest first (slot (seq-1) % slots).
        sequences=range(max(1,self.done-self.slots+1) if self.ring else 1,self.done+1)
        index=[(seq-1)%self.slots for seq in sequences]
        device_rows=[list(vals[3+3*i:6+3*i]) for i in index]
        file_rows=[list(self.trace[4*i:4*i+4]) for i in index]
        if not all(a<=b<=c<=d and a for a,b,c,d in file_rows): raise RuntimeError('native WAL timestamp order')
        if not all(a<=b<=c and a for a,b,c in device_rows): raise RuntimeError('GPU WAL timestamp order')
        trace=[]
        if clock_samples:
            host,bracket=gpu_to_host(clock_samples)
            for i,(disk,device) in enumerate(zip(file_rows,device_rows,strict=True)):
                # The existing diagnostic consumer expects the final supplied
                # host timestamp. Here it is the end of GPU token service
                # (or the moment the owner retained the still-body-gated token).
                # The common trace starts on worker entry, before the empty-slot
                # read. storage_host_ns also includes exact pwritev2 entry.
                observed=host(device[2])
                if observed+bracket<disk[2]: raise RuntimeError('GPU accepted before exact readback')
                trace.append((sequences[i],disk[0],disk[2],observed))
        report=dict(contiguous_records=self.done,storage_host_ns=file_rows,owner_gpu_ns=device_rows,
            owner_stamp_names=['export_begin','offer_release','token_service_end_or_held'])
        if self.ring:
            report['first_retained_record']=sequences[0] if sequences else None
        return self.done,trace,report


def retained_window(done, slots, ring, last_missing):
    """The vote records the term-end audit can check in the background writer's file: the last `slots` (the range
    ring; every record without it), after the last record the file does not hold (`last_missing`: the newest record
    the card lapped before the writer copied it, header word 11, or the disk failed, word 14). The oldest record
    the ring still holds at the term's end can itself be such a gap: the writer, not yet told the card has stopped,
    must treat the slot as about to be reused once the card is slots - 1 records ahead (nodisk_vote.c `lapped`), so
    a writer that lags 2R - 1 records at the end leaves it out. Only the oldest retained record can be one (a gap
    needs the card slots - 1 ahead of it), so the window keeps at least slots - 1 records."""
    first = max(1, done - slots + 1) if ring else 1
    return range(max(first, last_missing + 1), done + 1)


class NodiskVoteRing:
    """TC_TERM_NODISK (docs/runtime.md): the vote ring the card writes before it
    acknowledges, signs and sends a vote itself, and the background thread that copies it to the vote
    file. Nothing here is waited on by the card. Same interface as NativeVoteWal.
    The range ring (docs/runtime.md): the mapped ring, the vote file and the
    trace are rings of 2R records (record s in slot (s - 1) % 2R); a record the card laps before the writer copied
    it is a gap in the file (header word 10), never a wait."""
    HEADER = 128
    SLOT = 4096

    def __init__(self, gpu, votes, scratch):
        self.gpu = gpu
        self.slots = votes.slots
        self.ring = getattr(votes, 'ring', False)
        self.trace = (U64 * (4 * self.slots))()
        self.done = 0
        self.worker = None
        self.host = ctypes.c_void_p(); self.device = U64()
        self.lib = ctypes.CDLL(os.environ['TC_TERM_NODISK_LIBRARY'])
        handle = ctypes.c_void_p
        for name, params, result in (
                ('nodisk_start', [ctypes.c_int, handle, handle, U64], handle),
                ('nodisk_stop', [handle, ctypes.POINTER(U64)], ctypes.c_int),
                ('nodisk_error', [handle], ctypes.c_int)):
            f = getattr(self.lib, name); f.argtypes = params; f.restype = result
        if self.ring:
            if not hasattr(self.lib, 'nodisk_start_ring'):
                raise RuntimeError('TC_TERM_NODISK_LIBRARY has no nodisk_start_ring: rebuild pinned/host/nodisk_vote.c')
            self.lib.nodisk_start_ring.argtypes = [ctypes.c_int, handle, handle, U64]
            self.lib.nodisk_start_ring.restype = handle
        alloc = gpu.api('cuMemHostAlloc', ctypes.POINTER(handle), ctypes.c_size_t, U32)
        mapped = gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(U64), handle, U32)
        self.free = gpu.api('cuMemFreeHost', handle)
        self.size = self.HEADER + self.SLOT * self.slots
        alloc(ctypes.byref(self.host), self.size, U32(3))
        try:
            ctypes.memset(self.host, 0, self.size)
            self.header = (U64 * 16).from_address(self.host.value)
            self.header[1] = self.slots
            mapped(ctypes.byref(self.device), self.host, U32(0))
            gpu.run('tc_native_wal_attach_ring', self.device, scratch)
            ok = U64(); gpu.read(ctypes.byref(ok), scratch, 8)
            if ok.value != 1:
                raise RuntimeError('GPU refused the no-disk vote ring')
            start = self.lib.nodisk_start_ring if self.ring else self.lib.nodisk_start
            self.worker = start(votes.fd, self.host, self.trace, U64(self.slots))
            if not self.worker:
                raise RuntimeError('could not start the background vote-file writer')
        except BaseException:
            self.free(self.host); self.host = None; raise

    def check(self):
        """A protocol fault of the writer (a record out of order or of an impossible length: a bug, not a disk) stops
        the validator. A disk error never does: it is counted in the header (disk_errors) and the record is missing
        from the vote file (nodisk_vote.c `failed`)."""
        err = self.lib.nodisk_error(self.worker)
        if err:
            raise OSError(err, 'background vote-file writer failed')

    def disk_errors(self):
        """(records the disk failed, the last of them, its errno): reported by the driver's progress thread, the
        gateway's status and the watcher (disk-writer-errors), never fatal."""
        return self.header[13], self.header[14], self.header[15]

    def lag(self):
        return self.header[0] - self.header[8], self.header[9]

    def last_footer(self):
        """The footer (last 32 bytes) of the last record the card wrote: the acknowledgement it took (the ring's
        audit_wal_ring compares the file's last retained record with it)."""
        seq = self.header[0]
        if not seq:
            return None
        at = self.host.value + self.HEADER + ((seq - 1) % self.slots) * self.SLOT
        n = ctypes.c_uint32.from_address(at).value
        return ctypes.string_at(at + 4 + n - 32, 32)

    def stop(self):
        if self.worker:
            done = U64()
            err = self.lib.nodisk_stop(self.worker, ctypes.byref(done))
            self.done = done.value; self.worker = None
            if err:
                raise OSError(err, 'background vote-file writer stopped')

    def close(self):
        try:
            self.gpu.sync()
        except BaseException:
            self.stop()
            raise
        try:
            self.stop()
        finally:
            if self.host:
                self.free(self.host); self.host = None

    def finish(self, clock_samples):
        from cb_live_term_clocks import gpu_to_host
        lag_at_stop = self.header[0] - self.header[8]
        stop_began = time.monotonic_ns()
        self.stop()
        drain_ns = time.monotonic_ns() - stop_began
        vals = (U64 * (3 + 3 * self.slots))()
        dev = self.gpu.alloc(ctypes.sizeof(vals))
        self.gpu.run('tc_native_wal_stats', dev)
        self.gpu.read(vals, dev, ctypes.sizeof(vals))
        if list(vals[:3]) != [self.done] * 3:
            raise RuntimeError(f'no-disk vote ring mismatch: {list(vals[:3])}, file={self.done}')
        ring = (U64 * 4)()
        self.gpu.run('tc_native_wal_ring_stats', dev)
        self.gpu.read(ring, dev, ctypes.sizeof(ring))
        # The range ring: the retained records, oldest first (row (seq - 1) % slots); without it every record.
        # The records the file holds at the end: the retained ones after the last lapped or failed record.
        gaps, written, errors = self.header[10], self.header[12], self.header[13]
        last_missing = max(self.header[11] if gaps else 0, self.header[14] if errors else 0)
        sequences = retained_window(self.done, self.slots, self.ring, last_missing)
        index = [(seq - 1) % self.slots for seq in sequences]
        device_rows = [list(vals[3+3*i:6+3*i]) for i in index]
        file_rows = [list(self.trace[4*i:4*i+4]) for i in index]
        if not self.ring and (gaps or written + errors != self.done):
            raise RuntimeError(f'no-disk vote file: {gaps} gaps, {written} of {self.done} written, {errors} failed')
        if not all(a <= b <= c <= d and a for a, b, c, d in file_rows):
            raise RuntimeError('no-disk writer timestamp order')
        if not all(a <= b <= c and a for a, b, c in device_rows):
            raise RuntimeError('GPU vote ring timestamp order')
        trace, behind_ns = [], []
        if clock_samples:
            host, bracket = gpu_to_host(clock_samples)
            for seq, disk, device in zip(sequences, file_rows, device_rows, strict=True):
                trace.append((seq, disk[0], disk[2], host(device[2])))
                # How long after the card published the slot the record was on disk (synced, read back).
                behind_ns.append(disk[3] - host(device[1]))
        return self.done, trace, dict(
            contiguous_records=self.done, storage_host_ns=file_rows, owner_gpu_ns=device_rows,
            owner_stamp_names=['record_staged', 'ring_published', 'acknowledged_signed_queued'],
            nodisk=dict(writer_lag_max_records=self.header[9], lag_at_stop_records=lag_at_stop,
                        drain_after_run_ns=drain_ns, deferred_acks=ring[3], ring=self.ring,
                        records_written=written, records_lapped=gaps, last_lapped=self.header[11],
                        write_errors=errors, last_error_record=self.header[14] if errors else None,
                        last_errno=self.header[15] if errors else None,
                        first_retained_record=sequences[0] if sequences else None,
                        on_disk_after_publish_ns=behind_ns))
