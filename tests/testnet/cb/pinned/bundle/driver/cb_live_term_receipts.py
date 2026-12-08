"""Opt-in keyless receipt client on the funded term process harness."""
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct

from cb_term_funded_stream_gpu import upload
from gpu_fixture_driver import Handle, U32, U64


def optional_receipts(bodies, args, gpu, store):
    image = os.environ.get('TC_TERM_LIVE_RECEIPT_CLIENT')
    return LiveReceipts(bodies, args, gpu, image) if image and args.role == 4 else bodies


class LiveReceipts:
    def __init__(self, bodies, args, gpu, image):
        self.bodies, self.source = bodies, gpu
        self.client = copy.copy(gpu)  # Distinct module in the keyless client's existing context.
        self.client.module = Handle()
        gpu.load(ctypes.byref(self.client.module), os.fsencode(image))
        self.client.check_stack()

        self.output = gpu.alloc(12 * 8)
        gpu.clear(self.output, 0, 12 * 8)
        self.client.run('tc_live_receipt_client_layout', self.output)
        layout = self.words(6)
        inbox_bytes, witness_bytes, self.sample_bytes, index_bytes, self.prepare_blocks, self.chunk = layout
        self.chunk = self.chunk or 512
        if (witness_bytes, self.sample_bytes, index_bytes) != (36, 32, 32 if self.prepare_blocks else 8):
            raise RuntimeError('unexpected GPU receipt fixture layout')
        self.inbox = gpu.alloc(inbox_bytes)
        gpu.clear(self.inbox, 0, inbox_bytes)
        if len(self.rows) < 2:
            raise ValueError('receipt timing needs at least one funded range after grants')
        self.count = self.rows[-1]['end']
        self.grants = self.rows[0]['end']
        self.samples = gpu.alloc(self.sample_bytes * self.count)
        witness = gpu.alloc(witness_bytes * self.count)
        index = gpu.alloc(index_bytes * self.count)

        # This is the client's own fixture corpus, uploaded before the bridge
        # starts. Only the receipt and its membership evidence use the live wire.
        packed, ranges = bytearray(), bytearray()
        for row in self.rows:
            raw = (args.funded_corpus / row['file']).read_bytes()
            if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
                raise RuntimeError(f'original signed corpus mismatch at {row["file"]}')
            ranges += struct.pack('<QQII', row['begin'], row['end'], len(packed), len(raw))
            packed += raw
        authority = (args.funded_corpus / 'authority.bin').read_bytes()
        self.client.run('tc_live_receipt_client_init', self.inbox, witness, self.samples, index,
                        upload(gpu, bytes(packed)), U32(len(packed)), upload(gpu, bytes(ranges)), U32(len(self.rows)),
                        upload(gpu, authority), U32(len(authority)), upload(gpu, bytes.fromhex(self.manifest['genesis'])))
        self.client.run('tc_live_receipt_client_index', index, threads=128, blocks=len(self.rows))
        self.refresh()
        gpu.run('tc_term_receipt_client_attach', self.inbox)
        self.stream = gpu.stream() if os.environ.get('TC_TERM_LIVE_ASYNC_CLIENT') == '1' else None

    def __getattr__(self, name):
        return getattr(self.bodies, name)

    def words(self, n):
        result = (U64 * n)()
        self.source.read(result, self.output, ctypes.sizeof(result))
        return list(result)

    def refresh(self):
        self.client.run('tc_live_receipt_client_status', self.output)
        self.progress = self.words(12)
        if self.progress[0] or self.progress[11]:
            raise RuntimeError(f'keyless GPU receipt verifier rejected its inputs {self.progress}')

    def save_available(self):
        self.bodies.save_available()
        if self.receipt_complete():
            return
        if self.stream is None:
            if self.prepare_blocks:
                self.client.run('tc_live_receipt_client_prepare', threads=128, blocks=self.prepare_blocks)
            self.client.run('tc_live_receipt_client_pump', threads=128)
            self.refresh()
        elif self.client.stream_idle(self.stream):
            # The UDP owner can keep draining the native ring. Its anchors,
            # shares and complete witness ranges are published individually
            # with release fences before this stream reads them.
            self.refresh()
            if not self.receipt_complete():
                if self.prepare_blocks:
                    self.client.launch_async(self.stream, 'tc_live_receipt_client_prepare', threads=128,
                                             blocks=self.prepare_blocks)
                self.client.launch_async(self.stream, 'tc_live_receipt_client_pump', threads=128)

    def receipt_complete(self):
        return self.progress[2] == len(self.rows) and self.progress[4] == self.count

    def stats(self, gpu):
        base = self.bodies.stats(gpu)
        self.refresh()
        (_, anchors, ranges, seen, verified, applied, certificates, signers, weight,
         invalid, backpressure, _) = self.progress
        if not self.receipt_complete() or (seen, verified, applied) != (self.count,) * 3:
            raise RuntimeError(f'incomplete funded receipt verification {self.progress}')

        output = gpu.alloc(88 + 4 * 64)
        self.client.run('tc_live_receipt_client_certificate', output)
        raw = (ctypes.c_ubyte * (88 + 4 * 64))()
        gpu.read(raw, output, len(raw))
        certificate = bytes(raw)
        ordered, executed, term = struct.unpack_from('<QQQ', certificate)
        anchor, root = certificate[24:56].hex(), certificate[56:88].hex()
        if not term or (ordered, executed) != (verified, applied) or not signers or not weight:
            raise RuntimeError(f'final receipt tuple differs from the verified GPU frontier {self.progress}')
        reference = os.environ.get('TC_TERM_LIVE_REFERENCE')
        if reference:
            want = json.loads(Path(reference).read_text())
            if want['genesis'] != self.manifest['genesis'] or want['rows'][ranges-1]['rolling_root'] != root:
                raise RuntimeError('keyless receipt checkpoint differs from the independent funded replay')

        data = (ctypes.c_ubyte * (self.sample_bytes * self.count))()
        gpu.read(data, self.samples, len(data))
        stages = [[], [], []]
        range_samples = []
        row = 0
        for k, (commit, quorum, member, admission) in enumerate(struct.iter_unpack('<QQQI4x', data)):
            if not 0 < commit <= quorum <= member or admission:
                raise RuntimeError(f'missing or non-applied authenticated receipt at original index {k}')
            meta = self.rows[row]
            if k == meta['begin']:
                range_samples.append(dict(begin=k, end=meta['end'], commit_ns=commit,
                                          quorum_ns=quorum, membership_ns=member))
            elif (commit, quorum, member) != tuple(range_samples[-1][key]
                                                   for key in ('commit_ns', 'quorum_ns', 'membership_ns')):
                raise RuntimeError(f'different receipt stage timestamps within range {row}')
            if k + 1 == meta['end']:
                row += 1
            if k >= self.grants:
                for xs, ns in zip(stages, (quorum - commit, member - quorum, member - commit), strict=True):
                    xs.append(ns / 1e6)

        from cb_term_stream_gpu import nearest_rank

        def pcts(xs):
            return {f'p{p}_ms': round(nearest_rank(xs, p), 4) for p in (50, 99)}

        terminal_shares = {s: certificate[88 + 64*s:88 + 64*(s+1)].hex() for s in range(4) if signers & (1 << s)}
        base['live_receipts'] = dict(term_commit_anchors=anchors, verified_ranges=ranges,
                                     verified_orders=verified-self.grants, bootstrap_requests=self.grants,
                                     receipt_certificates=certificates, terminal_ordered=ordered,
                                     terminal_applied=executed, terminal_term=term, terminal_anchor=anchor,
                                     terminal_rolling_root=root, terminal_signer_mask=signers, terminal_weight=weight,
                                     terminal_signatures=terminal_shares, rejected_shares=invalid,
                                     inbox_backpressure=backpressure, client_has_private_keys=False,
                                     range_samples=range_samples,
                                     prepared_tree_blocks=self.prepare_blocks, witness_chunk=self.chunk,
                                     commit_to_receipt_quorum=pcts(stages[0]), receipt_quorum_to_membership=pcts(stages[1]),
                                     commit_to_membership=pcts(stages[2]))
        return base
