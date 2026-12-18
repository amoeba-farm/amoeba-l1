"""Opt-in same-context public GPU listener for one funded UDP validator."""
import copy
from contextlib import nullcontext
import ctypes
import json
import os
import struct
from threading import Event, Lock, Thread
import time

from pathlib import Path

from gpu_fixture_driver import Handle, U32, U64
from service_state import SETTLE_WORDS   # the settlement record after the authority (export v4)
from service_state import CREDIT_WORDS   # a TC_CREDIT sink's credit line after the record (export v5)
from service_state import ORACLE_WORDS   # a TC_ORACLE_CASH sink's oracle totals after the credit line (export v6)


# This file is the entry point; its code is split by topic into the modules below (tensor/release/docs/code-map.md).
# Every name they define is re-exported here, so `from cb_live_term_gpu import NAME` works as before.
from cb_live_term_openings import (  # noqa: F401
    listener_roles, credit_opening, oracle_opening, transfer_opening, opening_economics, carried_opening,
    economics_bytes, add_summary)


def market_word_count(layout, values):
    """The term end's market words (book_readback's `values`) of a sink with this checkpoint layout: a futures
    market's 4 x (1 + accounts + live), a spot market's spot_state.market_words, a unified chain's W (its word 9,
    contract 14.3). `values` may be the resting count alone for a single market's layout."""
    live = values if isinstance(values, int) else values[2]
    if 'unified_layout' in layout:
        return int(values[9])
    if 'spot_layout' in layout:
        import spot_state
        return spot_state.market_words(layout['accounts_cap'], live)
    return 4 * (1 + layout['accounts_cap'] + live)


class Checkpointer:
    """Background checkpoints (docs/runtime.md): every `interval` seconds,
    this validator's committed state is written to disk off the ordering, voting and receipt path, so that a whole-box
    power loss (all four validators' memory at once) loses at most the decisions after the newest checkpoint.

    - The take: this thread sets a mapped word; the sink copies its committed state into `snapshot` (device memory) at
      the end of its next execution turn and clears the word (core_b_live_sink.cu checkpoint_turn). One bank copy on
      the execution stream; nothing else waits (measured free on the cards, 1 December).
    - Everything after the take is host work and copy-engine copies on this thread's own non-blocking stream: the
      snapshot (sizeof(State), 29 MB at 100,000 accounts) and the sink's opened-keys table go to pinned host memory
      (cuMemcpyDtoHAsync), the range's result votes too, and the certificate is laid out here. **No kernel runs for a
      checkpoint while the chain runs**: the layouts are read once (here, before the chain), and the term end's self
      check after it. The first version ran single-thread readback kernels of the copy beside the chain's cooperative
      grids and held them about 0.4 s a checkpoint (1 December). What the copies can take from the chain is PCIe
      bandwidth: about 150 MB a checkpoint (the snapshot and the 120 MB keys table), a few milliseconds of one copy
      engine every interval.
    - service_state.write_raw_checkpoint writes them as they are (zlib, synced files in run/checkpoints/, the newest two
      kept); the export's words are laid out on the host where a checkpoint is read (checkpoint_export.py), and the
      term's end checks here that the host's layout of the committed state equals the card's own export (self_check).
    The next take is asked only after this one is written: a slow disk makes checkpoints rarer, never the chain slower.
    """
    from checkpoint_export import READ_WORDS as WORDS  # also holds the checkpoint board and its row
    CERT_WAIT_S = 5.0     # a range is certified milliseconds after it executes; past that, written uncertified
    CERT_DOMAIN = b'amoeba/tensor/result-cert/v1'.ljust(32, b'\0')   # core_b_result_certificate.cuh `message`

    FALCON_CHUNK = 4096   # Falcon key table entries read in one copy (about 3.9 MB of pinned host memory)

    def __init__(self, live, interval):
        from checkpoint_export import READ_WORDS, layout_of, opened_keys_bytes
        self.live, self.interval = live, interval
        gpu, sink = live.source, live.sink
        self.gpu, self.sink = gpu, sink
        out = gpu.alloc(8 * self.WORDS)
        sink.run('tc_live_sink_checkpoint_size', out)
        sizes = (U64 * 2)()
        gpu.read(sizes, out, 16)
        self.state_bytes, self.row_bytes = sizes
        self.snapshot = gpu.alloc(self.state_bytes)
        alloc_host = gpu.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, U32)
        device_of = gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(U64), ctypes.c_void_p, U32)

        def pinned(size, flags=0):
            address = ctypes.c_void_p()
            alloc_host(ctypes.byref(address), size, U32(flags))
            return address
        self.pin_host = pinned
        self.falcon_host = None   # pinned on the first snapshot that holds a Falcon session (falcon_keys)
        self.host = pinned(8 * self.WORDS, 3)
        ctypes.memset(self.host, 0, 8 * self.WORDS)
        self.mapped = (U64 * self.WORDS).from_address(self.host.value)
        device = U64()
        device_of(ctypes.byref(device), self.host, U32(0))
        sink.run('tc_live_sink_checkpoint_attach', self.snapshot, U64(self.state_bytes), device, out)
        ok = U64()
        gpu.read(ctypes.byref(ok), out, 8)
        if ok.value != 1 or 4 + self.row_bytes // 8 > self.WORDS:
            raise RuntimeError('the sink refused background checkpoints')
        # The layouts, once, before the chain runs: the snapshot's (for the host's export) and the result votes'.
        # cuMemAlloc may return a previous module's layout. Older kernels
        # write only their prefix, so clear all optional extension markers.
        gpu.clear(out, 0, 8 * self.WORDS)
        if READ_WORDS > self.WORDS:
            raise RuntimeError('the checkpoint layout outgrew the driver buffer')
        sink.run('tc_live_sink_checkpoint_layout', out)
        # Version 3's words, or version 4's (a TC_CREDIT sink's credit fields), then the Falcon sessions' (words 51..,
        # checkpoint_export.FALCON_LAYOUT: a sink since 6 December), the root pairs' (words 60..,
        # checkpoint_export.ROOT_PAIR_LAYOUT) and a TC_ORACLE_CASH sink's oracle totals (words 72..74,
        # checkpoint_export.ORACLE_LAYOUT) and a TC_SPOT sink's market fields (words 85..92, checkpoint_export.SPOT_LAYOUT).
        # An older sink leaves the later words zero: no marker, not read.
        words = (U64 * READ_WORDS)()
        gpu.read(words, out, ctypes.sizeof(words))
        self.layout = layout_of(list(words))
        # A TC_WORM_VM sink's bank (Slice 3): where the snapshot holds it and the sink's blob arena (worm_vm_host.py).
        from worm_vm_host import checkpoint_layout as worm_vm_layout
        self.layout.update(worm_vm_layout(self))
        self.transfer = 'marketTransfer' in live.manifest
        if self.transfer != ('transfer_layout' in self.layout):
            raise RuntimeError('the checkpoint layout disagrees with the transfer profile')
        if bool(live.manifest.get('spot')) != ('spot_layout' in self.layout):
            raise RuntimeError('the checkpoint layout disagrees with the market\'s kind (spot or futures)')
        if bool(live.manifest.get('unified')) != ('unified_layout' in self.layout):
            raise RuntimeError('the checkpoint layout disagrees with the chain\'s kind (unified or a single market)')
        if self.transfer and 5 + self.row_bytes // 8 > self.WORDS:
            raise RuntimeError('checkpoint descriptor exceeds its board')
        if (self.layout['state_bytes'] > self.state_bytes if self.transfer else
                self.layout['state_bytes'] != self.state_bytes):
            raise RuntimeError('the checkpoint layout names another state size')
        live.source.run('tc_term_result_certificate_layout', out)
        cert = (U64 * 13)()
        gpu.read(cert, out, ctypes.sizeof(cert))
        gpu.free(out)
        if cert[0] != 1:
            raise RuntimeError('the ordering module gave no result-vote layout')
        self.cert_layout = dict(zip(('version', 'ranges', 'range_size', 'slots', 'mask', 'stamp', 'vote_size',
                                     'vote_state', 'vote_tuple', 'vote_signature', 'ring', 'validators', 'market'),
                                    (int(w) for w in cert)))
        self.keys_bytes = opened_keys_bytes(self.layout)
        self.state_host = pinned(self.state_bytes)
        self.keys_host = pinned(self.keys_bytes)
        self.pool_hosts = {'opened': self.keys_host}
        self.count_host = pinned(4) if 'pool_layout' in self.layout else None
        self.range_host = pinned(self.cert_layout['range_size'])
        # The market's account rows (market_accounts(roots) on a card): a unified sink's engine rows (its block's A).
        self.accounts = self.layout.get('u_accounts', self.layout['accounts_cap'])
        self.chain_id = bytes.fromhex(live.manifest.get('chain_id') or live.manifest['genesis'])
        self.genesis = bytes.fromhex(live.manifest['genesis'])
        self.hot, self.weights = self.hot_keys(live)
        self.stream = gpu.stream()
        self.copy = gpu.api('cuMemcpyDtoHAsync_v2', ctypes.c_void_p, U64, ctypes.c_size_t, ctypes.c_void_p)
        self.bind = gpu.api('cuCtxSetCurrent', ctypes.c_void_p)
        self.stats = dict(interval_s=interval, state_bytes=self.state_bytes, keys_bytes=self.keys_bytes, asked=0,
                          taken=0, written=0, certified=0, uncertified=0, last=None, take_ms_max=0, copy_ms_max=0,
                          write_ms_max=0, gaps_s_max=0, laid_out='host', signers_dropped=0)
        self.failure = None
        # The executed position the newest written, certified checkpoint holds (requests up to it). A whole-box loss
        # reopens from such a checkpoint, so a transfer debit leaves this validator only below it
        # (bridge_validators.BoardHost.covered).
        self.covered = 0
        self.stop = Event()
        self.thread = Thread(target=self.run, name='checkpoints', daemon=True)
        self.thread.start()

    def run(self):
        try:
            self.bind(self.gpu.context)
            # TEST (TC_TEST_CHECKPOINT_FIRST_S): the first take this many seconds after the start instead of one interval,
            # so a bench term of a few seconds holds a checkpoint at the production interval.
            first = float(os.environ.get('TC_TEST_CHECKPOINT_FIRST_S', '') or self.interval)
            last = time.monotonic() - (self.interval - first)
            while not self.stop.wait(max(0.0, self.interval - (time.monotonic() - last))):
                if self.take():
                    now = time.monotonic()
                    self.stats['gaps_s_max'] = max(self.stats['gaps_s_max'], round(now - last, 3))
                    last = now
        except BaseException as error:
            self.failure = error
            print(json.dumps(dict(checkpoints='stopped', validator=self.live.bodies.role, why=repr(error))), flush=True)
        finally:
            try:
                self.bind(None)
            except RuntimeError:
                pass

    def fetch(self, host_address, device, size):
        """Device to host with the copy engine on this thread's stream (no kernel); stream_sync before reading."""
        self.copy(ctypes.c_void_p(host_address), device, size, self.stream)

    def active_pool(self, name, capacity):
        """Copy the occupied prefix. Physical slots and their owners are never recycled."""
        layout = self.layout
        size = layout[name + '_key_size']
        self.fetch(self.count_host.value, U64(layout[name + '_count_address']), 4)
        self.gpu.stream_sync(self.stream)
        count = U32.from_address(self.count_host.value).value
        if count > capacity:
            raise ValueError(f'invalid {name} key pool count {count} (capacity {capacity})')
        if not count:
            return b''
        if name not in self.pool_hosts:
            self.pool_hosts[name] = self.pin_host(capacity * size)
        host = self.pool_hosts[name]
        self.fetch(host.value, U64(layout[name + '_keys_address']), count * size)
        self.gpu.stream_sync(self.stream)
        return ctypes.string_at(host.value, count * size)

    def opened_keys(self):
        if 'pool_layout' in self.layout:
            return self.active_pool('opened', self.layout['opened_keys_count'])
        self.fetch(self.keys_host.value, U64(self.layout['opened_keys_address']), self.keys_bytes)
        self.gpu.stream_sync(self.stream)
        return ctypes.string_at(self.keys_host.value, self.keys_bytes)

    def pooled_records(self, name, capacity, is_named):
        size = self.layout[name + '_key_size']
        block = self.active_pool(name, capacity)
        records = []
        for at in range(0, len(block), size):
            logical = struct.unpack_from('<I', block, at + size - 4)[0]
            slot, way = divmod(logical, 2)
            if is_named(slot, way) and struct.unpack_from('<I', block, at)[0]:
                records.append(struct.pack('<II', slot, way) + block[at:at + size])
        return b''.join(records)

    def falcon_keys(self, state):
        """The key entries of the Falcon sessions the snapshot `state` names (checkpoint_export.falcon_sessions: their
        slot and way), read from the sink's Falcon key table with the copy engine, FALCON_CHUNK entries a copy (no
        kernel), as checkpoint_export.falcon_record's records; b'' when it names none (or the layout names no table).
        The table is read after the snapshot was taken: an entry a later grant overwrote, or one being written, is laid
        out by no one (export_words refuses the checkpoint where it is read; docs/keys-and-identity.md)."""
        from checkpoint_export import SCHEME_FALCON, falcon_record, falcon_sessions
        L = self.layout
        if 'pool_layout' in L:
            count = struct.unpack_from('<I', state, L['session_count'])[0]
            if not count:
                return b''

            def is_named(slot, way):
                if slot >= count:
                    return False
                off = L['sessions'] + slot * L['session_size'] + L['session_pad']
                return struct.unpack_from('<BB', state, off) == (SCHEME_FALCON, way)
            return self.pooled_records('falcon', L['pool_caps'] >> 32, is_named)
        named = falcon_sessions(state, L) if 'falcon_keys_address' in L else []
        if not named:
            return b''
        size, ways, chunk = L['falcon_key_size'], L['falcon_ways'], self.FALCON_CHUNK
        total = L['falcon_slots'] * ways
        if self.falcon_host is None:
            self.falcon_host = self.pin_host(chunk * size)
        by_chunk = {}
        for slot, way in named:
            entry = slot * ways + way
            if slot >= L['falcon_slots'] or way >= ways:
                raise ValueError(f'session {slot} names way {way} outside the sink\'s Falcon key table')
            by_chunk.setdefault(entry // chunk, []).append((slot, way, entry))
        out = []
        for c, entries in sorted(by_chunk.items()):
            n = min(chunk, total - c * chunk)
            self.fetch(self.falcon_host.value, U64(L['falcon_keys_address'] + c * chunk * size), n * size)
            self.gpu.stream_sync(self.stream)
            block = ctypes.string_at(self.falcon_host.value, n * size)
            for slot, way, entry in entries:
                at = (entry - c * chunk) * size
                out.append(falcon_record(slot, way, block[at:at + size]))
        return b''.join(out)

    def changed_keys(self, state):
        """Both ways' entries of every slot whose cursor names a ROOT_CHANGE's key in the snapshot `state`
        (checkpoint_export.changed_slots), read from the sink's changed-key table with the copy engine (two entries a
        copy, no kernel), as checkpoint_export.changed_record's records; b'' when it names none (or the layout names no
        table). Read after the snapshot, like the Falcon entries: an entry a later change overwrote lays out nowhere
        (export_words or opened_steps refuse the checkpoint where it is read)."""
        from checkpoint_export import TAG_CHANGED, changed_record, changed_slots
        L = self.layout
        if 'pool_layout' in L:

            def is_named(slot, way):
                off = L['roots'] + slot * L['cursor_size'] + L['cursor_opened']
                return slot < L['roots_count'] and struct.unpack_from('<Q', state, off)[0] & TAG_CHANGED
            return self.pooled_records('changed', L['pool_caps'] & 0xffffffff, is_named)
        named = changed_slots(state, L) if 'changed_keys_address' in L else []
        if not named:
            return b''
        size, ways = L['changed_key_size'], L['changed_ways']
        host = self.pin_host(ways * size) if getattr(self, 'changed_host', None) is None else self.changed_host
        self.changed_host = host
        out = []
        for slot in named:
            if slot >= L['changed_slots']:
                raise ValueError(f'slot {slot} names a changed key outside the sink\'s changed-key table')
            self.fetch(host.value, U64(L['changed_keys_address'] + slot * ways * size), ways * size)
            self.gpu.stream_sync(self.stream)
            block = ctypes.string_at(host.value, ways * size)
            out += [changed_record(slot, way, block[way * size:(way + 1) * size]) for way in range(ways)]
        return b''.join(out)

    def take(self):
        from service_state import write_raw_checkpoint
        began = time.monotonic_ns()
        self.stats['asked'] += 1
        self.mapped[0] = 1                         # the sink takes it at the end of its next execution turn
        while self.mapped[0] == 1:
            if self.stop.wait(0.005):
                return False                       # a term end: the sink may still take it; nothing reads it
        taken = time.monotonic_ns()
        self.stats['taken'] += 1
        self.stats['take_ms_max'] = max(self.stats['take_ms_max'], round((taken - began) / 1e6, 3))
        rows, position = int(self.mapped[1]), int(self.mapped[2])
        row = ctypes.string_at(self.host.value + 32, self.row_bytes)
        last = dict(ordered=struct.unpack_from('<Q', row, 40)[0], node=row[72:104].hex(), state_root=row[104:136].hex())
        layout = self.layout
        if self.transfer:
            length = self.mapped[4 + self.row_bytes // 8]
            size = layout['transfer_offset'] + length
            if not length or size > self.state_bytes:
                raise RuntimeError('invalid frozen transfer section size')
            layout = dict(layout, transfer_length=length, state_bytes=size)
        size = layout['state_bytes']
        self.fetch(self.state_host.value, self.snapshot, size)
        keys = self.opened_keys()  # also joins the preceding state copy on this stream
        copied = time.monotonic_ns()
        state = (ctypes.c_char * size).from_address(self.state_host.value)
        falcon = self.falcon_keys(memoryview(state))   # the Falcon sessions' key entries (b'' for none)
        changed = self.changed_keys(memoryview(state))  # the changed slots' changed-key entries (b'' for none)
        from worm_vm_host import fetch_blobs
        worm_vm = fetch_blobs(self, memoryview(state))  # an opened v2 bank's code and weights (b'' for none)
        certificate = self.certificate(rows - 1, last) if last['ordered'] == position else b''
        live = self.live
        write_raw_checkpoint(live.bodies.store.parent, live.bodies.role, memoryview(state), memoryview(keys), layout,
                             live.manifest['genesis'], live.manifest.get('market'), self.accounts, last, rows,
                             certificate, taken_at=time.time(), falcon=falcon, changed=changed, worm_vm=worm_vm)
        written = time.monotonic_ns()
        self.stats['written'] += 1
        self.stats['certified' if certificate else 'uncertified'] += 1
        self.stats['copy_ms_max'] = max(self.stats['copy_ms_max'], round((copied - taken) / 1e6, 3))
        self.stats['write_ms_max'] = max(self.stats['write_ms_max'], round((written - copied) / 1e6, 3))
        self.stats['last'] = dict(ranges=rows, position=position, certified=bool(certificate), wall=time.time())
        if certificate:
            # Written and synced above (write_raw_checkpoint). A receipt's position (a transfer record's) counts the
            # chain's executed requests, the opening's included: the row's `executed`, not its term-local `ordered`.
            self.covered = max(self.covered, struct.unpack_from('<Q', row, 48)[0])
        return True

    @staticmethod
    def hot_keys(live):
        """The term's validators' hot public keys (32 bytes; None for an absent grant) and consensus weights, from its
        genesis authority's tail (traffic/fixture.py make_authority: the configuration's committee rows, then the four
        hot-key grants; service.certificate_keys reads the same, and checks the grants' Falcon signatures where a
        checkpoint is read). ([], []) when the authority cannot be read: the certificate is then laid out unchecked."""
        from service_state import FALCON_PUBLIC, GRANT_BYTES, VALIDATORS, authority_sections
        try:
            roots = len(live.manifest['collateral'])
            authority = (live.corpus_dir / 'authority.bin').read_bytes()
            # The grants end the configuration, before its optional SLH and deprecation sections.
            end, _, _ = authority_sections(authority, roots, VALIDATORS)
            at = end - VALIDATORS * GRANT_BYTES - VALIDATORS * (FALCON_PUBLIC + 8)
            committee = authority[at:at + VALIDATORS * (FALCON_PUBLIC + 8)]
            grants = authority[end - VALIDATORS * GRANT_BYTES:end]
            if at < 76 + roots * FALCON_PUBLIC:
                raise ValueError('the authority does not end with the committee and four grants')
        except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as error:
            print(json.dumps(dict(checkpoints='certificates unchecked', why=str(error))), flush=True)
            return [], []
        weights = [struct.unpack_from('<Q', committee, i * (FALCON_PUBLIC + 8) + FALCON_PUBLIC)[0]
                   for i in range(VALIDATORS)]
        hot = [grants[i * GRANT_BYTES:i * GRANT_BYTES + 32] if any(grants[i * GRANT_BYTES:(i + 1) * GRANT_BYTES])
               else None for i in range(VALIDATORS)]
        return hot, weights

    def certificate(self, k, last):
        """Range k's result certificate (TC/api-cert/v1), laid out here from its result votes as the ordering module
        holds them (core_b_result_certificate.cuh: Range, put_api_certificate), read with the copy engine. Empty while
        no quorum's votes on exactly `last` are there (waited for up to CERT_WAIT_S), or the range ring gave the slot to
        a later range.

        The signer mask is read first, in a copy of its own, and the votes after it: the card writes a vote before it
        widens the mask (published last), so every signer the mask names has its vote in the second copy (one copy of
        both could take a vote before a signer was added and the mask after). The second copy must still be range k's
        (the ring's stamp). A signer goes in only if its vote is live (state 1), names exactly `last`, and its signature
        verifies under its hot key from the term's genesis; one that fails is dropped (`signers_dropped`) and the rest
        go in while their weight still reaches the consensus quorum. service.verify_certificate checks it all again
        where a checkpoint is read."""
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from service_state import weight_quorum
        C = self.cert_layout
        address = C['ranges'] + (k % C['slots']) * C['range_size']
        wanted = struct.pack('<Q', last['ordered']) + bytes.fromhex(last['node']) + bytes.fromhex(last['state_root'])
        head = b'TC/api-cert/v1\0\0'
        deadline = time.monotonic() + self.CERT_WAIT_S
        while True:
            self.fetch(self.range_host.value, U64(address + C['mask']), 4)
            self.gpu.stream_sync(self.stream)
            mask = struct.unpack_from('<I', ctypes.string_at(self.range_host.value, 4))[0]
            if mask:                                 # published last, only once the signers reach the quorum
                self.fetch(self.range_host.value, U64(address), C['range_size'])
                self.gpu.stream_sync(self.stream)
                r = ctypes.string_at(self.range_host.value, C['range_size'])
                stamp = struct.unpack_from('<I', r, C['stamp'])[0]
                if C['ring'] and stamp > k + 1:
                    return b''                       # the ring gave the slot to a later range
                if C['ring'] and stamp != k + 1:
                    mask = 0                         # still an earlier range's slot: range k's votes are not there yet
            if mask:
                votes = []
                for j in range(C['validators']):
                    if mask >> j & 1:
                        v = j * C['vote_size']
                        votes.append((j, struct.unpack_from('<I', r, v + C['vote_state'])[0] == 1,
                                      r[v + C['vote_tuple']:v + C['vote_tuple'] + 104],
                                      r[v + C['vote_signature']:v + C['vote_signature'] + 64]))
                named = [t for _, live, t, _ in votes if live and t[:72] == wanted]
                if not named:
                    return b''                       # another result was certified: written uncertified
                tuple_ = named[0]                    # position, node, state root and the receipt root they signed
                # service.certificate_message: the statement each validator signs for an executed range.
                message = (self.CERT_DOMAIN + self.chain_id + self.genesis + struct.pack('<IQ', C['market'],
                                                                                        last['ordered']) + tuple_[8:])
                signers = []
                for j, live, t, signature in votes:
                    ok = live and t == tuple_
                    if ok and self.hot:
                        try:
                            ok = self.hot[j] is not None
                            if ok:
                                Ed25519PublicKey.from_public_bytes(self.hot[j]).verify(signature, message)
                        except (InvalidSignature, ValueError):
                            ok = False
                    if ok:
                        signers.append((j, signature))
                if not self.weights or sum(self.weights[j] for j, _ in signers) >= weight_quorum(self.weights):
                    self.stats['signers_dropped'] += len(votes) - len(signers)
                    payload = (head + struct.pack('<IIII', k, sum(1 << j for j, _ in signers), len(signers), C['market']) +
                               self.chain_id + self.genesis + tuple_)
                    for j, signature in signers:
                        payload += struct.pack('<I', j) + signature
                    return payload
            if time.monotonic() >= deadline or self.stop.wait(0.005):
                return b''

    def self_check(self, values, carried):
        """The term's end, the chain stopped: the host's layout of the committed state (checkpoint_export.export_words
        over a copy-engine read of it) must equal the card's own export words (`values`: book_readback's market words,
        `carried`: authority_readback's). The proof, on every run, that checkpoints laid out on the host are the export
        the term end writes."""
        from checkpoint_export import export_words
        out = self.gpu.alloc(24)
        self.sink.run('tc_live_sink_checkpoint_committed', out)
        descriptor = (U64 * 3)()
        self.gpu.read(descriptor, out, 24 if self.transfer else 8)
        self.gpu.free(out)
        layout = self.layout
        self.fetch(self.state_host.value, U64(descriptor[0]), layout.get('transfer_offset', self.state_bytes))
        if self.transfer:
            offset = layout['transfer_offset']
            length = descriptor[2]
            if not length or offset+length > self.state_bytes:
                raise ValueError('invalid committed transfer extent')
            self.fetch(self.state_host.value+offset, U64(descriptor[1]), length)
            layout = dict(layout, state_bytes=offset+length, transfer_length=length)
        keys = self.opened_keys()  # also joins the preceding state copies on this stream
        from worm_vm_host import export_section, fetch_blobs
        card = ctypes.string_at(ctypes.addressof(values), 8 * market_word_count(self.layout, values)) + \
            bytes(carried) + export_section(self.live, self.gpu)
        try:
            state = ctypes.string_at(self.state_host.value, layout['state_bytes'])
            host = export_words(state, keys, layout,
                                self.falcon_keys(state), self.changed_keys(state), fetch_blobs(self, state))
        except ValueError as error:
            return dict(equal=False, error=str(error))
        first = next((i // 8 for i in range(0, min(len(card), len(host)), 8) if card[i:i + 8] != host[i:i + 8]), None)
        return dict(equal=card == host, words=len(card) // 8, host_words=len(host) // 8, first_different_word=first)

    def close(self, wait=True):
        self.stop.set()
        if wait:
            self.thread.join()
        report = dict(self.stats)
        if self.failure is not None:
            report['failure'] = repr(self.failure)
        return report


# cb_live_term_listener.py takes Checkpointer from this file, so it is imported here, after the definitions above
# (either file may be imported first).
from cb_live_term_listener import optional_listener, Live  # noqa: E402,F401
