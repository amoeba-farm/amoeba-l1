"""Read-only copy of the leader's public results, certificates and proof datagrams for all clients.

Runs on a separate copy stream. Body preimages come from the ordinary durable kept-body archive.
The service independently verifies the grant set, range certificate, request identity and each row path.
"""
import ctypes
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import struct
import threading
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from bridge_validators import write_whole
from core_b_funded_body import requests_from_kept_body

U64 = ctypes.c_uint64
BODY_WAIT_S = 30.0   # a released range whose body the archive still lacks after this is a gap (incomplete.json)


def public_archive(body, native_rows, proof_span, parts, certificate):
    count = len(native_rows) // 80
    if not count or len(native_rows) != 80 * count or len(body) < 8 + 8 * count:
        raise ValueError('invalid archived result dimensions')
    kind, width = struct.unpack_from('<II', body)
    if kind != 2 or width != count:
        raise ValueError('kept body and result count differ')
    last = struct.unpack_from('<I', body, 8 + 4 * (count - 1))[0]
    if last + 4 > len(body):
        raise ValueError('incomplete kept body')
    end = last + 4 + struct.unpack_from('<I', body, last)[0]
    if end > len(body) or any(body[end:]):
        raise ValueError('invalid kept body padding')
    entries = []
    for i, request in enumerate(requests_from_kept_body(body[:end])):
        record = native_rows[80*i:80*(i+1)]
        pos, admission, kind, control, status, reason = struct.unpack_from('<QIIIBB', record, 32)
        if admission:
            continue
        frame = hashlib.sha256(request).digest()
        if record[:32] != frame and any(record[:32]):
            raise ValueError('request differs from result fingerprint')
        # Compact body replies can omit the fingerprint. The receipt proof still binds the request.
        compact = frame + struct.pack('<QBBBBI', pos, admission, kind, status, reason, control)
        compact += record[56:68] + record[72:80]
        entries.append(dict(index=i, request=request.hex(), row=compact.hex()))
    packets = []
    if 16 * parts > len(proof_span):
        raise ValueError('truncated proof table')
    for _, offset, length, _ in struct.iter_unpack('<4I', proof_span[:16*parts]):
        if offset < parts*16 or offset + length > len(proof_span):
            raise ValueError('invalid proof packet extent')
        packets.append(proof_span[offset:offset+length].hex())
    return dict(certificate=certificate.hex(), body=body[:end].hex(), entries=entries, parts=packets)


class PublicArchive:
    def __init__(self, live):
        self.live, self.gpu = live, live.source
        if not live.proof_board or not live.api_outbox:
            raise ValueError('shared USDC requires both the API result and proof boards')
        self.dir = Path(os.environ.get('TC_TRANSFER_PUBLIC_ROWS', Path(live.bodies.store).parent / 'certified-rows'))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.repair = None
        self.body_wait = {}   # range -> when copy_range first found its body not yet archived
        live.sink.run('tc_term_live_api_outbox_size', live.results)
        size = live.words(1)[0]
        self.stride, remainder = divmod(size-16, 8)
        if remainder or self.stride < 88:
            raise ValueError('unsupported API outbox layout')
        self.board, self.arena = live.proof_extent
        # core_b_row_proofs.cuh Board. Its fixed prefix includes 14 u64 counters,
        # followed by 24-byte spans, u32 settled stamps and the alignment word.
        self.slots, remainder = divmod(self.board-164, 28)
        if remainder or self.slots not in (129, 513, 2049):
            raise ValueError('unsupported row proof board layout')
        self.gpu.run('tc_term_result_certificate_layout', live.results)
        (version, self.votes, self.range_size, self.range_slots, self.mask, self.stamp, self.vote_size,
         self.state, self.statement, self.signature, self.ring, self.validators, self.market) = live.words(13)
        if version != 1 or self.validators != 4 or self.market != live.manifest['market']:
            raise ValueError('unsupported result-vote layout')
        self.scope = bytes.fromhex(live.manifest['chain_id']+live.manifest['genesis'])
        from cb_live_term_gpu import Checkpointer
        keys, weights = Checkpointer.hot_keys(live)
        if len(weights) != 4 or len(set(weights)) != 1 or not weights[0]:
            raise ValueError('invalid committee for public transfer evidence')
        self.hot = [Ed25519PublicKey.from_public_bytes(key) if key else None for key in keys]
        self.signing_prefix = Checkpointer.CERT_DOMAIN + self.scope + struct.pack('<I', self.market)
        self.stream = self.gpu.stream()
        self.host, self.space = None, 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name='public-transfer-proofs', daemon=True)
        self.thread.start()

    def attach_repair(self, memory, slots, size):
        # The reply repair table is filled before publication. Its row section precedes group roots.
        if slots:
            per_slot = size // slots
            lo, hi = 0, per_slot // 80
            while lo < hi:
                mid = (lo + hi) // 2
                if mid * 80 + ((mid + 31) // 32) * 32 < per_slot:
                    lo = mid + 1
                else:
                    hi = mid
            if slots * (lo * 80 + ((lo + 31) // 32) * 32) != size:
                raise ValueError('unsupported repair ring row extent')
            self.repair = memory.value, slots, lo, None
        else:
            offsets, groups, total = [], 0, 0
            for row in self.live.bodies.rows:
                count = row['end'] - row['begin']
                offsets.append((total, count))
                groups += (count + 31) // 32
                total += count
            if total * 80 + groups * 32 != size:
                raise ValueError('unsupported whole-term repair row extent')
            self.repair = memory.value, 0, 0, offsets

    def result_rows(self, k, count, out):
        produced = struct.unpack('<I', self.read(out, 4))[0]
        if produced - k < 8:
            base = out + 16 + k % 8 * self.stride
            if struct.unpack('<I', self.read(base, 4))[0] != count:
                raise ValueError('kept body and published row count differ')
            rows = self.read(base + 8, count * 80)
            if struct.unpack('<I', self.read(out, 4))[0] - k < 8:
                return rows
        if not self.repair:
            raise ValueError(f'public outbox advanced beyond range {k} without repair storage')
        ptr, slots, capacity, offsets = self.repair
        start, width = ((k % slots) * capacity, capacity) if slots else offsets[k]
        if count > width:
            raise ValueError('kept body exceeds repair slot')
        rows = self.read(ptr + start * 80, count * 80)
        if slots and struct.unpack('<I', self.read(out, 4))[0] - k >= slots:
            raise ValueError(f'repair ring advanced beyond range {k}')
        return rows

    def read(self, addr, size):
        if not size:
            return b''
        if self.space < size:
            self.gpu.free_host(self.host)
            self.host = self.gpu.alloc_host(size)
            self.space = size
        self.gpu.copy_dtoh_async(self.host, U64(addr), size, self.stream)
        self.gpu.stream_sync(self.stream)
        return ctypes.string_at(self.host, size)

    def certificate(self, k):
        addr = self.votes+k%self.range_slots*self.range_size
        # The ordering module publishes this mask after writing the selected signatures.
        mask = struct.unpack('<I', self.read(addr+self.mask, 4))[0]
        raw = self.read(addr, self.range_size)
        if self.ring:
            generation = struct.unpack_from('<I', raw, self.stamp)[0]
            if generation > k+1:
                raise ValueError(f'certificate for range {k} was superseded')
            if generation != k+1:
                return
        by_tuple = defaultdict(list)
        for role in range(4):
            at = role*self.vote_size
            if self.hot[role] and mask >> role & 1 and struct.unpack_from('<I', raw, at+self.state)[0] == 1:
                statement = raw[at+self.statement:at+self.statement+104]
                signature = raw[at+self.signature:at+self.signature+64]
                try:
                    self.hot[role].verify(signature, self.signing_prefix + statement)
                except InvalidSignature:
                    continue
                by_tuple[statement].append((role, signature))
        for statement, votes in by_tuple.items():
            if len(votes)>=3:
                header = struct.pack('<IIII', k, sum(1<<v for v, _ in votes), len(votes), self.market)
                return b'TC/api-cert/v1\0\0'+header+self.scope+statement+b''.join(
                    struct.pack('<I', i)+sig for i, sig in votes)

    def kept_body(self, k):
        """Range k's kept body as this validator archives it, or None while it is not archived yet. With no disk on
        the voting path (TC_TERM_NODISK) the background writers archive bodies behind the chain
        (cb_term_funded_stream_gpu.BackgroundArchive): a released range's body may still be queued (its bytes are
        taken from the queue), being written, or not yet queued."""
        bodies = self.live.bodies
        name = bodies.archive_name(k)
        archive = getattr(bodies, 'nodisk_archive', None)
        if archive is not None:
            with archive.cond:
                entry = archive.queued.get(name)
                if entry is not None and entry['k'] == k:
                    return bytes(entry['data'])
                if name in archive.busy:
                    return None
                if archive.lost.get(name) == k:
                    raise ValueError(f'range {k}: the background archive lost its body')
        try:
            data = (bodies.store/name).read_bytes()
        except FileNotFoundError:
            return None
        return data or None

    def copy_range(self, k):
        out = self.live.api_outbox.value
        _, released = struct.unpack('<II', self.read(out, 8))
        if released <= k:
            return False
        body = self.kept_body(k)
        if body is None:
            first = self.body_wait.setdefault(k, time.monotonic())
            if time.monotonic() - first > BODY_WAIT_S:
                raise ValueError(f'range {k}: its body was not archived within {BODY_WAIT_S:.0f} s')
            return False
        self.body_wait.pop(k, None)
        count = struct.unpack_from('<I', body, 4)[0]
        if not count or count*80+8 > self.stride:
            raise ValueError('unsupported compact result layout')
        rows = self.result_rows(k, count, out)
        proof = self.live.proof_board.value
        span = proof+160+k%self.slots*24
        header = self.read(span, 24)
        stamp, parts, offset, size = struct.unpack('<IIQQ', header)
        cert = self.certificate(k)
        if stamp != k+1:
            published = proof+160+self.slots*24+(k%self.slots)*4
            if struct.unpack('<I', self.read(published, 4))[0] >= k+1:
                raise ValueError(f'proof for settled range {k} is unavailable')
            return False
        if not cert:
            return False
        if offset%self.arena+size > self.arena:
            raise ValueError('invalid published proof span')
        data = self.read(proof+self.board+offset%self.arena, size)
        if self.read(span, 24) != header or struct.unpack('<Q', self.read(proof+8, 8))[0]-offset > self.arena:
            raise ValueError(f'proof span {k} was superseded during copy')
        item = public_archive(body, rows, data, parts, cert)
        write_whole(self.dir/f'{k}.json', item, durable=True)
        return True

    def run(self):
        k = 0
        try:
            self.gpu.api('cuCtxSetCurrent', ctypes.c_void_p)(self.gpu.context)
            while True:
                try:
                    if not self.copy_range(k):
                        if self.stop.wait(.01):
                            break
                        continue
                except (ValueError, struct.error) as error:
                    # Keep capturing subsequent proofs. A restored range fills the gap at the
                    # service; until then the contiguous certified cut is explicitly incomplete.
                    write_whole(self.dir/'incomplete.json', dict(range=k, error=str(error)), durable=True)
                k += 1
        except (RuntimeError, OSError) as error:
            write_whole(self.dir/'incomplete.json', dict(range=k, error=str(error)), durable=True)
        finally:
            self.gpu.free_host(self.host)

    def close(self, wait):
        self.stop.set()
        if wait:
            self.thread.join()
