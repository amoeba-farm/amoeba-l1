"""The funded validator's bodies (cb_term_funded_stream_gpu.py re-exports Bodies).

Bodies holds a validator's funded range bodies on the host and the card: generating or receiving them, their roots,
the archive and the replies.
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
import struct
import time

from gpu_fixture_driver import U32, U64
from cb_term_funded_archive import (
    ArchiveServer, BackgroundArchive, persist_in_place, persist_record, prepare_archive_paths)
from cb_term_funded_setup import (
    arrival_spares, ARRIVAL_TRADE_STRIDE, canonical_mixed_body, export_base, export_width, manifest_rows, range_ring,
    ring_slot, ring_stats, upload)


class Bodies:
    ECHO_METADATA_BYTES = 32
    WAIT_ECHO_METADATA_BYTES = 128
    ECHO_READY, ECHO_ACCEPTED, ECHO_REJECTED = range(1, 4)

    def __init__(self, args, gpu, store):
        self.role, self.gpu, self.store = args.role, gpu, store
        self.manifest, self.rows = manifest_rows(args)
        # Shared USDC keeps every range's body under its own name (archive_name: body-k, never a reused ring slot),
        # for the transfer journal's replay. With no disk on the voting path (TC_TERM_NODISK, kept by the owner on
        # 7 December) the background writers archive those same names; a transfer's fact still leaves only after a
        # certified checkpoint holds its debit and its journal record is committed (bridge_validators.py covered).
        self.keep_history = 'marketTransfer' in self.manifest
        self.configured_ranges = len(self.rows)
        # The range ring (docs/runtime.md): self.rows are the R configured slots; range k lives in
        # slot ring_slot(k), its archive is body-{slot}, and the per-range maps keep only the last R ranges.
        self.ring = range_ring()
        if self.ring and len(self.rows) != self.ring:
            raise ValueError(f'the range ring configures {self.ring} ranges, not {len(self.rows)}')
        self.ring_count = self.ring_end = self.ring_window = None
        self.acked = 0                 # bodies acknowledged (the ring's files map is pruned)
        self.high_ack = -1
        self.frames_floor = 0          # the ring's running minimum of native body frames (stats)
        self.arrival_mixed = os.environ.get('TC_TERM_ARRIVAL_MIXED') == '1'
        self.pinned_native = os.getenv('TC_TERM_TEST_MIXED_PINNED_NATIVE') == '1'
        if self.pinned_native and not self.arrival_mixed:
            raise ValueError('pinned native mixed archives require card-ordered mixed arrival')
        self.mixed_raw_width = int(os.environ.get('TC_TERM_MIXED_RAW_WARP', '0'))
        if self.mixed_raw_width not in (0, 1, 8):
            raise ValueError('mixed raw receive width is 0, 1, or 8')
        if self.mixed_raw_width and not (self.arrival_mixed and
                os.environ.get('TC_TERM_FUNDED_WARP_BODY_RECEIVE') == '1' and
                os.environ.get('TC_TERM_FUNDED_COALESCED_RX') == '1'):
            raise ValueError('mixed raw warp receive requires mixed arrival and coalesced cooperative body RX')
        self.interior = os.getenv('TC_TERM_ARRIVAL_INTERIOR', '0')
        if self.interior not in ('0', '1'):
            raise ValueError('arrival interior takes 0 or 1')
        self.interior = self.interior == '1'
        if self.interior and not (self.mixed_raw_width and self.arrival_mixed and all(
                os.getenv(k) == '1' for k in ('TC_TERM_FUNDED_PARALLEL_TX','TC_TERM_API_EARLY_FANOUT',
                                               'TC_TERM_TEST_NATIVE_TX_WAVES'))):
            raise ValueError('arrival interior requires mixed native follower RX and cooperative native TX waves')
        mixed_bulk = os.getenv('TC_TERM_MIXED_DETACHED_BULK', '0')
        if mixed_bulk not in ('0','1'):
            raise ValueError('mixed detached bulk takes 0 or 1')
        self.mixed_bulk = mixed_bulk == '1'
        if self.mixed_bulk and not (self.arrival_mixed and all(os.getenv(key)=='1' for key in
                ('TC_TERM_TEST_BULK_RING','TC_TERM_API_GRID_RX','TC_TERM_FUNDED_PARALLEL_TX','TC_TERM_API_EARLY_FANOUT'))):
            raise ValueError('mixed detached bulk requires sealed mixed arrival, grid RX and cooperative fanout')
        if self.arrival_mixed:
            if not (os.environ.get('TC_TERM_ARRIVAL') == '1' and arrival_spares()
                    and os.environ.get('TC_TERM_ARRIVAL_ROOT') == 'ingress'):
                raise ValueError('mixed arrival requires external arrival, ingress roots and readiness closes')
            # This first profile uses raw native frames, whole-body repair and native archives.
            # TC_TERM_NODISK runs here since 30 November (the held ack: docs/runtime.md).
            incompatible = ('TC_TERM_FUNDED_PACKED_FANOUT', 'TC_TERM_FUNDED_PACKED_ARCHIVE',
                            'TC_TERM_FUNDED_SELECTIVE_REPAIR', 'TC_TERM_FUNDED_PREPARE_PATHS',
                            'TC_TERM_FUNDED_ARCHIVE_PREALLOCATE', 'TC_TERM_TEST_BULK_RING',
                            'TC_TERM_FUNDED_WARP_BODY_RECEIVE', 'TC_TERM_FUNDED_ARCHIVE_EARLY', 'TC_TERM_FUNDED_LEADER_EARLY_ARCHIVE')
            if os.getenv('TC_TERM_TEST_MIXED_PREPARED_EMPTY') == '1':
                # Sync empty names and their directory before intake. Each variable-length
                # native body is still data-synced, read back, and checked before voting.
                if (os.getenv('TC_TERM_FUNDED_PREPARE_PATHS') != '1' or
                        (os.getenv('TC_TERM_FUNDED_ARCHIVE_FAST') == '1') != self.pinned_native):
                    raise ValueError('empty mixed archive slots require prepared paths and native readback')
                incompatible = tuple(key for key in incompatible if key != 'TC_TERM_FUNDED_PREPARE_PATHS')
            if self.pinned_native and os.getenv('TC_TERM_TEST_MIXED_PREPARED_EMPTY') != '1':
                raise ValueError('pinned native mixed archives require durable empty paths')
            if ('TC_TERM_MIXED_RAW_WARP' in os.environ and
                    os.environ.get('TC_TERM_FUNDED_COALESCED_RX') == '1'):
                incompatible = tuple(k for k in incompatible if k != 'TC_TERM_FUNDED_WARP_BODY_RECEIVE')
            if self.mixed_bulk:
                incompatible = tuple(key for key in incompatible if key != 'TC_TERM_TEST_BULK_RING')
                incompatible += ('TC_TERM_TEST_BULK_COHORT','TC_TERM_TEST_WINDOW_CREDIT')
            active = [key for key in incompatible if os.environ.get(key) == '1']
            if active:
                raise ValueError('mixed native arrival profile conflicts with ' + ', '.join(active))
        # Capacities reserve bytes. The card will publish the actual canonical extent.
        self.arena_sizes = [
            min(2097152, 8 + (12 + 883) * (row['end'] - row['begin']))
            if self.arrival_mixed and k else row['bytes'] for k, row in enumerate(self.rows)]
        if sum(self.arena_sizes) > 0xffffffff:
            raise ValueError('funded arena exceeds its 32-bit offset space')
        # Stage B: the corpus ends at the last scheduled range; sizes are what the card's drafts say.
        self.arrival_close = arrival_spares() > 0
        self.stream_end = self.manifest['ring_schedule_end'] if range_ring() else self.rows[args.stream_ranges - 1]['end']
        self.sizes = {}
        self.files, self.pending = {}, {}
        self.archive_high_water = 0
        self.prepared_paths = self.role < 4 and os.environ.get('TC_TERM_FUNDED_PREPARE_PATHS') == '1'
        self.fast_archive = self.role < 4 and os.environ.get('TC_TERM_FUNDED_ARCHIVE_FAST') == '1'
        self.preallocated_archive = self.fast_archive and os.environ.get('TC_TERM_FUNDED_ARCHIVE_PREALLOCATE') == '1'
        self.packed_archive = (self.role < 4 and not self.keep_history and
                               os.environ.get('TC_TERM_FUNDED_PACKED_ARCHIVE') == '1')
        if self.packed_archive and not (self.fast_archive and self.preallocated_archive):
            raise ValueError('projected archives require pinned preallocated records')
        reserve_archive = self.role < 4 and os.getenv('TC_TERM_TEST_MIXED_ARCHIVE_RESERVE') == '1'
        if reserve_archive and (not (self.arrival_mixed and self.prepared_paths and self.fast_archive)
                or self.preallocated_archive or self.packed_archive
                or any(os.getenv(key) == '1' for key in ('TC_TERM_NODISK', 'TC_TERM_FUNDED_ARCHIVE_EARLY',
                                                        'TC_TERM_FUNDED_LEADER_EARLY_ARCHIVE'))):
            raise ValueError('extent reservation requires durable empty native mixed archives')
        self.archive_reservation = None
        if self.prepared_paths:
            paths = {f'body-{k:04}': self.archive_extent(k) for k in range(len(self.rows))}
            # Use the public mixed-body ceiling and configured horizon only. Spare paths stay unallocated.
            self.archive_reservation = prepare_archive_paths(
                store, paths, paths if self.preallocated_archive else None,
                reserve_slots=args.stream_ranges if reserve_archive else 0,
                reserve_bytes=2097152 if reserve_archive else 0)
        external = self.role == 0 and bool(getattr(args, 'api_port', 0))
        self.test_ack_delay_ms = int(os.environ.get('TC_TERM_TEST_ACK_DELAY_MS', '0')) if external else 0
        self.test_ack_delay_range = int(os.environ.get('TC_TERM_TEST_ACK_DELAY_RANGE', '16'))
        self.test_ack_delay_until = 0
        if self.test_ack_delay_ms and not 0 < self.test_ack_delay_range < len(self.rows):
            raise ValueError('delayed archive ACK must name a non-bootstrap test range')
        self.api_timing = external and os.environ.get('TC_TERM_LIVE_API_TIMING') == '1'
        self.local_delivery = self.role == 0 and (external or os.environ.get('TC_TERM_FUNDED_LOCAL_DELIVERY') == '1')
        self.block_ack = os.environ.get('TC_TERM_FUNDED_BLOCK_ACK') == '1'
        self.workers = int(os.environ.get('TC_TERM_FUNDED_ARCHIVE_WORKERS', '0')) if self.role < 4 else 0
        # TC_TERM_NODISK: no body waits for a disk. Two paths (docs/runtime.md): with archive drafts (gaps 14, stage 1)
        # the card counts a body once its draft verified it; without
        # (production: mixed arrival, the ring), the held ack: the host reads the verified body, as it always did
        # for its archive, and the card acknowledges it from its own held bytes (body_ack: the same candidate, seal
        # and spill copy, no readback). Either way the host's copy goes to a background archive (BackgroundArchive).
        self.nodisk = self.role < 4 and os.environ.get('TC_TERM_NODISK') == '1'
        self.nodisk_staged = {}
        self.nodisk_archive = None
        self.nodisk_posted = 0
        self.nodisk_bound = int(os.environ.get('TC_TERM_NODISK_ARCHIVE_BYTES', str(4 << 30)))
        if not 0 <= self.workers <= 8:
            raise ValueError('funded body archive worker count must fit the in-flight window')
        self.leader_archive_drafts = external and os.environ.get('TC_TERM_FUNDED_LEADER_EARLY_ARCHIVE') == '1'
        self.archive_drafts = self.leader_archive_drafts or (
            self.role in (1, 2, 3) and os.environ.get('TC_TERM_FUNDED_ARCHIVE_EARLY') == '1')
        max_body = max(self.arena_sizes)
        self.dsync_archive = self.fast_archive and os.environ.get('TC_TERM_FUNDED_ARCHIVE_DSYNC') == '1'
        self.archive_times = ((dict() if self.ring else [None] * len(self.rows)) if self.role < 4 and
                              os.environ.get('TC_TERM_PREPARE_TRACE') == '1' else None)
        self.pinned = []
        role_mask = int(os.getenv('TC_TERM_WAIT_ECHO_ROLES', '0'))
        if role_mask & ~15:
            raise ValueError('invalid wait echo role mask')
        self.wait_echo = self.role < 4 and bool(role_mask & (1 << self.role))
        self.wait_echo_count = 0
        if self.wait_echo and not (self.fast_archive and self.archive_drafts and self.workers):
            raise ValueError('wait echoes require pinned early body archives')
        self.mapped_echoes = self.role == 0 and os.environ.get('TC_TERM_FUNDED_MAPPED_BODY_ECHO') == '1'
        self.nodisk_drafts = self.nodisk and self.archive_drafts
        self.nodisk_held = self.nodisk and not self.archive_drafts
        if self.nodisk and (self.wait_echo or self.mapped_echoes):
            raise ValueError('TC_TERM_NODISK writes bodies in the background: set TC_TERM_WAIT_ECHO_ROLES=0 and '
                             'TC_TERM_FUNDED_MAPPED_BODY_ECHO=0')
        self.inline_echoes = self.role == 0 and os.environ.get('TC_TERM_FUNDED_MAPPED_BODY_ECHO_INLINE') == '1'
        self.mapped_fault = self.mapped_echoes and os.environ.get('TC_TERM_FUNDED_MAPPED_BODY_ECHO_FAULT') == '1'
        self.mapped_faults = 0
        if self.wait_echo and self.mapped_echoes:
            raise ValueError('choose one mapped readback mode')
        if self.packed_archive and self.mapped_echoes:
            raise ValueError('projected archives restore into the ordinary GPU echo buffer')
        if self.mapped_echoes and not (self.fast_archive and self.leader_archive_drafts and self.workers):
            raise ValueError('mapped body echoes need pinned leader draft archives')
        if self.inline_echoes and not self.mapped_echoes:
            raise ValueError('inline echo comparison requires mapped body echoes')
        if self.fast_archive:
            if not self.prepared_paths or not self.workers:
                raise ValueError('pinned archives require precreated records and disk workers')
            alloc_host = gpu.api('cuMemAllocHost_v2', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
            if self.mapped_echoes:
                self.allocate_mapped_echoes(max_body)
            elif self.wait_echo:
                self.allocate_wait_echoes(max_body)
            else:
                for _ in range(self.workers):
                    address = ctypes.c_void_p()
                    alloc_host(ctypes.byref(address), max_body)
                    self.pinned.append(address)
        tiled_follower = self.role in (1, 2, 3) and os.environ.get('TC_TERM_TILED_ROOT') == '1'
        tiled_leader = self.leader_archive_drafts and os.environ.get('TC_TERM_TILED_ROOT_LEADER') == '1'
        self.tiled_root = self.archive_drafts and (tiled_follower or tiled_leader)
        tap1_mask=int(os.environ.get('TC_TERM_TAP1_RX_MASK','0'))
        if tap1_mask & ~14:
            raise ValueError('TAP1 deferred receive selects follower roles 1 through 3')
        self.tap1_rx=bool(tap1_mask & (1 << self.role))
        self.tap1_compact={}
        self.early_selection = None
        self.early_selection_turns = self.early_selection_waves = 0
        self.tap1_profile=bool(int(os.environ.get('TC_TERM_TAP1_PROFILE_MASK','0')) & (1<<self.role))
        self.tap1_waves=[]
        if self.tap1_profile:
            if not self.archive_drafts:
                raise ValueError('TAP1 timing requires the ordinary archive draft path')
            handle=ctypes.c_void_p
            create=gpu.api('cuEventCreate',ctypes.POINTER(handle),U32)
            self.tap1_record=gpu.api('cuEventRecord',handle,handle)
            self.tap1_elapsed=gpu.api('cuEventElapsedTime',ctypes.POINTER(ctypes.c_float),handle,handle)
            self.tap1_events=[handle() for _ in range(3)]
            for event in self.tap1_events:
                create(ctypes.byref(event),0)
        if self.tap1_rx and not (self.tiled_root and self.packed_archive and self.archive_drafts):
            raise ValueError('TAP1 deferred RX requires packed follower archives and tiled draft verification')
        if self.archive_drafts:
            if not self.fast_archive:
                raise ValueError('early body archive needs pinned transfers and a disk worker')
            self.posts = (U64 * ((5 if self.tap1_rx else 4) * self.workers))()
            self.post_device = gpu.alloc(ctypes.sizeof(self.posts))
            self.draft_verify = gpu.stream()
            self.draft_copy = gpu.stream()
            self.draft_mask = gpu.alloc(8)
            self.read_draft = gpu.api('cuMemcpyDtoHAsync_v2', ctypes.c_void_p, U64, ctypes.c_size_t,
                                      ctypes.c_void_p)
        if self.ring:
            unsupported = [name for name, on in (
                ('TC_TERM_ARRIVAL_MIXED (required)', not self.arrival_mixed),
                ('TC_TERM_FUNDED_ARCHIVE_FAST with prepared paths (required)',
                 self.role < 4 and not (self.fast_archive and self.prepared_paths)),
                ('TC_TERM_FUNDED_ARCHIVE_PREALLOCATE', self.preallocated_archive),
                ('TC_TERM_FUNDED_PACKED_ARCHIVE', self.packed_archive),
                ('TC_TERM_FUNDED_ARCHIVE_EARLY / LEADER_EARLY_ARCHIVE', self.archive_drafts),
                ('TC_TERM_FUNDED_MAPPED_BODY_ECHO', self.mapped_echoes),
                ('TC_TERM_WAIT_ECHO_ROLES', self.wait_echo),
                ('TC_TERM_TEST_MIXED_ARCHIVE_RESERVE', reserve_archive),
                ('TC_TERM_TEST_ACK_DELAY_MS', bool(self.test_ack_delay_ms))) if on]
            if unsupported:
                # The host's rolling archive covers the service profile only (the card refuses every other mode
                # with the ring on).
                raise ValueError('the range ring host path does not support: ' + ', '.join(unsupported))
        source = U64(0)
        total = sum(self.arena_sizes)
        self.api_source = None
        api_source_ring = None
        if external:
            api_slots = int(os.environ.get('TC_TERM_API_SOURCE_SLOTS', '64'))
            api_stride = (max(self.arena_sizes) + 15) & ~15
            ring_bytes = api_slots * api_stride
            # The range ring (docs/runtime.md) takes requests into the bounded source ring only: its
            # ranges are unbounded, whatever the R slots' own arena would take.
            if range_ring() and api_slots < 32:
                raise ValueError('the range ring needs TC_TERM_API_SOURCE_SLOTS >= 32')
            if range_ring() or (api_slots >= 32 and len(self.arena_sizes) > api_slots and ring_bytes < total):
                arena = gpu.alloc(ring_bytes)
                gpu.clear(arena, 0, ring_bytes)
                source = self.api_source = arena
                api_source_ring = (api_slots, api_stride, ring_bytes)
            else:
                # Align funded records after the variable-sized bootstrap body.
                bias = self.rows[0]['bytes'] & 1 if os.environ.get('TC_TERM_API_GRID_RX') == '1' else 0
                arena = gpu.alloc(total + bias)
                gpu.clear(arena, 0, total + bias)
                source = self.api_source = U64(arena.value + bias)
        elif self.role == 0:
            raw = bytearray()
            for row in self.rows:
                b = (args.funded_corpus / row['file']).read_bytes()
                if len(b) != row['bytes'] or hashlib.sha256(b).hexdigest() != row['sha256']:
                    raise RuntimeError(f'bad load source {row["file"]}')
                raw += b
            source = upload(gpu, bytes(raw))
        meta = b''.join(struct.pack('<II', row['end']-row['begin'], size)
                        for row, size in zip(self.rows, self.arena_sizes))
        self.info = gpu.alloc(32)
        self.data = gpu.alloc(max_body) if self.role < 4 else None
        compact_max = max(self.archive_extent(k) for k in range(len(self.rows)))
        self.projected = gpu.alloc(compact_max) if self.packed_archive else None
        self.projection_status = gpu.alloc(4) if self.packed_archive else None
        self.verify_stream = None
        self._nodisk_copy_stream = None
        self.status_host_ptr = None
        self.posts_host_ptr = None
        self.nodisk_draft_select = False
        self.nodisk_draft_in_owner = False
        self.nodisk_draft_cap = 0
        self._nodisk_cap_arg = None
        self.status = (U64 * 4)()
        if (self.nodisk_held
                and os.environ.get('TC_TERM_NODISK_DRAFT_SELECT', '1') == '1'
                and (self.role in (1, 2, 3) or external)
                and len(self.pinned) > 0
                and gpu.has_function('tc_term_funded_archive_drafts')
                and gpu.has_function('tc_term_funded_archive_check')
                and (self.role != 0 or gpu.has_function('tc_term_funded_leader_archive_drafts'))):
            self.nodisk_draft_select = True
            self.nodisk_draft_cap = min(len(self.pinned), 4)
            self._nodisk_cap_arg = U32(self.nodisk_draft_cap)
            self.verify_stream = gpu.stream()
            self._nodisk_copy_stream = gpu.stream()
            self.status_host_ptr = gpu.alloc_host(ctypes.sizeof(U64) * 4)
            self.status = (U64 * 4).from_address(self.status_host_ptr.value)
            self.post_device = gpu.alloc(32 * self.nodisk_draft_cap)
            self.draft_mask = gpu.alloc(8)
            self.posts_host_ptr = gpu.alloc_host(32 * self.nodisk_draft_cap)
            self.posts = (U64 * (4 * self.nodisk_draft_cap)).from_address(self.posts_host_ptr.value)
        meta_ptr = upload(gpu, meta)
        if api_source_ring is not None:
            api_slots, api_stride, ring_bytes = api_source_ring
            gpu.run('tc_term_funded_source_ring', U32(self.role), U32(len(self.rows)), meta_ptr,
                    source, U64(ring_bytes), U32(api_slots), U32(api_stride), self.info)
        else:
            gpu.run('tc_term_funded_source', U32(self.role), U32(len(self.rows)), meta_ptr, source, U64(total), self.info)
        gpu.free(meta_ptr)
        gpu.read(self.status, self.info, ctypes.sizeof(self.status))
        if self.status[0]:
            raise RuntimeError('funded descriptor rejected')
        self.disk = ThreadPoolExecutor(self.workers) if self.workers and not self.nodisk else None
        if gpu.endpoint_cleanup is not None and self.disk:
            gpu.endpoint_cleanup.callback(self.disk.shutdown)
        if self.disk or self.nodisk:
            gpu.run('tc_term_funded_archive_mode', U32(1))
        if self.nodisk_drafts:
            if not (self.workers and self.fast_archive and self.archive_drafts):
                raise ValueError('TC_TERM_NODISK needs the pinned early-archive path (drafts, workers)')
            enabled = U64()
            gpu.run('tc_term_funded_nodisk_bodies', self.info)
            gpu.read(ctypes.byref(enabled), self.info, 8)
            if enabled.value != 1:
                raise RuntimeError('the GPU refused background body archives (cubin without TC_TERM_NODISK?)')
        if self.nodisk_held and (self.packed_archive or self.preallocated_archive or self.tap1_rx):
            raise ValueError('the no-disk held ack writes native bodies: no packed, preallocated or TAP1 archives')
        if self.nodisk:
            if not self.fast_archive:
                # The held ack reads each body into a pinned buffer (the fast archive's); the stage-1 path needs it too.
                raise ValueError('TC_TERM_NODISK needs pinned archive transfers (TC_TERM_FUNDED_ARCHIVE_FAST=1)')
            # The held ack (production): a failed write is counted and the range lost, never fatal. The stage-1
            # draft path acknowledges a body by its write: there the first failure stops the archive, as before.
            self.nodisk_archive = BackgroundArchive(self.nodisk_write, max(1, self.workers), self.nodisk_bound,
                                                    fatal=bool(self.nodisk_drafts))
            if gpu.endpoint_cleanup is not None:
                gpu.endpoint_cleanup.callback(self.nodisk_archive.drain)
        # Catch-up from the leader's archive (docs/runtime.md): the leader, fixed layout, source ring.
        self.archive_server = None
        if (self.role == 0 and self.nodisk_archive is not None and api_source_ring is not None
                and os.environ.get('TC_TERM_ARCHIVE_SERVE', '1') == '1' and gpu.has_function('tc_term_archive_serve')):
            self.archive_server = ArchiveServer(gpu, self, api_source_ring[1])
            if gpu.endpoint_cleanup is not None:
                gpu.endpoint_cleanup.callback(self.archive_server.thread.join)
                gpu.endpoint_cleanup.callback(self.archive_server.halt)
            self.nodisk_archive.tap = self.archive_server.keep
        elif self.role == 0:
            print(json.dumps(dict(archive_serve='off', nodisk=self.nodisk_archive is not None,
                                  source_ring=api_source_ring is not None,
                                  env=os.environ.get('TC_TERM_ARCHIVE_SERVE', '1'))), flush=True)
        if self.wait_echo:
            gpu.run('tc_term_funded_wait_echo_enable')
        if self.local_delivery:
            gpu.run('tc_term_funded_local_mode', U32(1))
        self.reserve_gap = (self.role < 4 and not self.local_delivery
                            and os.environ.get('TC_TERM_FUNDED_RESERVE_GAP') == '1')
        self.selective_repair = self.role < 4 and os.environ.get('TC_TERM_FUNDED_SELECTIVE_REPAIR') == '1'
        prompt_repair = os.environ.get('TC_TERM_PROMPT_REPAIR') == '1'
        warp_after_hole = os.environ.get('TC_TERM_WARP_AFTER_HOLE') == '1'
        self.trace_repair = self.selective_repair and (
            prompt_repair or warp_after_hole or os.environ.get('TC_TERM_REPAIR_TIMING') == '1')
        if self.selective_repair:
            gpu.run('tc_term_funded_selective_repair')
        if self.trace_repair:
            gpu.run('tc_term_funded_repair_options', U32(prompt_repair), U32(warp_after_hole))
        if self.reserve_gap:
            gpu.run('tc_term_funded_reserve_gap')

    def row_of(self, k):
        """Range k's configured row (with the ring: its slot's; every spare is alike)."""
        return self.rows[ring_slot(k, self.ring)] if self.ring else self.rows[k]

    def archive_name(self, k):
        return f'body-{ring_slot(k, self.ring) if self.ring and not self.keep_history else k:04}'

    @property
    def count(self):
        """The ranges the term used (after trim; the configured ranges before)."""
        if self.ring:
            return self.ring_count if self.ring_count is not None else len(self.rows)
        return len(self.rows)

    @property
    def end_position(self):
        """The term's last position (after trim)."""
        if self.ring and self.ring_end is not None:
            return self.ring_end
        return self.rows[-1]['end']

    def size_of(self, k):
        """A range body's size: as the card's archive draft stated it (stage B), else the schedule's."""
        return self.sizes.get(k, self.row_of(k)['bytes'])

    def archive_extent(self, k, size=None):
        size = self.size_of(k) if size is None else size
        if self.arrival_close:  # stage B: the width is what the card's draft size says
            count, rest = divmod(size - 8, ARRIVAL_TRADE_STRIDE)
            fixed = count and not rest
        else:  # the schedule's width; a range with any other request (a session grant) is not fixed
            count = self.row_of(k)['end'] - self.row_of(k)['begin']
            fixed = size == 8 + ARRIVAL_TRADE_STRIDE * count
        if self.packed_archive and k and fixed:
            return 8 + 114 * count
        return size

    def trim(self, n, end=None):
        """Stage B: the run ended at range n; spare ranges after it were never used. The rows take the
        positions this card agreed (a range closed early moves every later range's positions).
        With the ring the configured rows stay (n can be far above R); the term's count, its end position and
        the card's ring watermarks are kept. Range positions then come from the retained bodies themselves
        (report_arrival_archives): the card's per-range rows of retired ranges read zero."""
        if self.ring:
            if self.ring_count is None:
                self.ring_count, self.ring_end = n, end
                self.ring_window = ring_stats(self.gpu)
                if self.ring_window['on'] != 1 or self.ring_window['slots'] != self.ring:
                    raise RuntimeError(f'the card does not run the range ring it accepted: {self.ring_window}')
            return
        if n == len(self.rows) and getattr(self, 'trimmed', False):
            return
        gpu = self.gpu
        held = (ctypes.c_ubyte * (48 * n))()
        device = gpu.alloc(ctypes.sizeof(held))
        gpu.run('tc_term_arrival_ranges', device, threads=128, blocks=(n + 127) // 128)
        gpu.read(held, device, ctypes.sizeof(held))
        rows = []
        for k in range(n):
            begin, end = struct.unpack_from('<QQ', held, 48 * k)
            row = dict(self.rows[k])
            if (begin, end) != (row['begin'], row['end']):
                row.update(begin=begin, end=end, root='00' * 32, sha256=None,
                           bytes=(self.sizes.get(k, self.arena_sizes[k]) if self.arrival_mixed else
                                  8 + ARRIVAL_TRADE_STRIDE * (end - begin) if k else row['bytes']))
            rows.append(row)
        self.rows = rows
        self.trimmed = True
        if self.archive_times is not None:
            self.archive_times = self.archive_times[:n]

    def archive_transform(self, kernel, k, *args):
        gpu = self.gpu
        gpu.clear(self.projection_status, 0, 4)
        gpu.run(kernel, U32(k), *args, self.projection_status, threads=256, blocks=128)
        result = U32()
        gpu.read(ctypes.byref(result), self.projection_status, 4)
        return result.value == 0

    def restore_projection(self, k, encoded):
        expected = self.archive_extent(k)
        size = self.size_of(k)
        if not self.packed_archive or expected == size or len(encoded) != expected:
            raise RuntimeError(f'durable body {k} has an unexpected archive encoding')
        self.gpu.write(self.projected, ctypes.cast(encoded, ctypes.c_void_p), expected)
        if not self.archive_transform('tc_term_funded_archive_restore', k,
                                      U32(expected), self.projected, U32(size), self.data):
            raise RuntimeError(f'durable body {k} has a bad projected archive header')

    def read_archive(self, k):
        archived = (self.store / self.archive_name(k)).read_bytes()
        size = self.size_of(k)
        if len(archived) == size:
            return archived
        self.restore_projection(k, ctypes.create_string_buffer(archived, len(archived)))
        native = ctypes.create_string_buffer(size)
        self.gpu.read(native, self.data, size)
        return native.raw

    def allocate_wait_echoes(self, max_body):
        gpu = self.gpu
        handle = ctypes.c_void_p
        support = ctypes.c_int()
        gpu.attribute(ctypes.byref(support), 122, 0)
        if not support.value:
            raise RuntimeError('64-bit CUDA stream wait unsupported')
        self.wait_value = gpu.api('cuStreamWaitValue64_v2', handle, U64, U64, U32)
        atomic = ctypes.CDLL(os.environ['TC_TERM_WAIT_ECHO_LIBRARY'])
        self.wait_post, self.wait_status = atomic.store_release, atomic.load_acquire
        self.wait_post.argtypes, self.wait_post.restype = (handle, U64), None
        self.wait_status.argtypes, self.wait_status.restype = (handle,), U64
        allocate = gpu.api('cuMemHostAlloc', ctypes.POINTER(handle), ctypes.c_size_t, U32)
        get_device = gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(U64), handle, U32)
        self.wait_lanes = {}
        for _ in range(self.workers):
            address, device = handle(), U64()
            allocate(ctypes.byref(address), max_body + self.WAIT_ECHO_METADATA_BYTES, 3)
            get_device(ctypes.byref(device), address, 0)
            self.pinned.append(address)
            self.wait_lanes[address.value] = (address, device, gpu.stream())

    def close_wait_echoes(self):
        self.disk.shutdown()
        free = self.gpu.api('cuMemFreeHost', ctypes.c_void_p)
        for address, _, stream in self.wait_lanes.values():
            self.gpu.stream_sync(stream)
            free(address)

    def arm_wait_echo(self, address, k, generation, size):
        _, device, stream = self.wait_lanes[address.value]
        ctypes.memset(address, 0, self.WAIT_ECHO_METADATA_BYTES)
        self.wait_value(stream, device, U64(generation), U32(1))
        self.gpu.launch_async(stream, 'tc_term_funded_wait_echo_compare',
                              U32(k), U64(generation), device, U32(size), threads=128, blocks=32)
        self.gpu.launch_async(stream, 'tc_term_funded_wait_echo_publish', U32(k), U64(generation), device)

    def persist_wait_echo(self, k, incoming, trace, address, generation):
        # Always release an armed lane. An incomplete write has invalid lease
        # metadata and also raises its original I/O error on the host.
        try:
            persisted = self.persist(k, incoming, trace, address, generation)
            header = (U64 * 4).from_address(address.value)
            header[1:] = (k, generation, len(persisted))
            if trace is not None:
                trace.append(time.monotonic_ns())
            return persisted
        finally:
            self.wait_post(address, generation)

    def finish_wait_echo(self, address, k, generation, persisted, trace):
        verdict = self.wait_status(address.value + 32)
        if not verdict:
            return False
        if verdict != 1:
            raise RuntimeError(f'independent exact durable readback refused range {k}')
        self.record_ack(k, generation, self.size_of(k), trace)
        if self.packed_archive:
            self.files[k]['stored_bytes'] = len(persisted)
        self.wait_echo_count += 1
        return True

    def allocate_mapped_echoes(self, max_body):
        gpu = self.gpu
        atomic = ctypes.CDLL(os.environ['TC_TERM_FUNDED_MAPPED_BODY_ECHO_ATOMIC_LIB'])
        self.acquire = atomic.tc_mapped_echo_acquire
        self.acquire.argtypes, self.acquire.restype = (ctypes.c_void_p,), U64
        self.release = atomic.tc_mapped_echo_release
        self.release.argtypes, self.release.restype = (ctypes.c_void_p, U64), None
        allocate = gpu.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, U32)
        device_pointer = gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(U64), ctypes.c_void_p, U32)
        devices = (U64 * self.workers)()
        for i in range(self.workers):
            address, device = ctypes.c_void_p(), U64()
            allocate(ctypes.byref(address), max_body + self.ECHO_METADATA_BYTES, U32(3))
            ctypes.memset(address, 0, self.ECHO_METADATA_BYTES)
            device_pointer(ctypes.byref(device), address, U32(0))
            self.pinned.append(address)
            devices[i] = device.value
        self.mapped_addresses = tuple(self.pinned)
        self.mapped_devices = gpu.alloc(ctypes.sizeof(devices))
        gpu.write(self.mapped_devices, devices, ctypes.sizeof(devices))

    def start_mapped_echoes(self):
        self.gpu.run('tc_term_funded_mapped_echo_setup', self.mapped_devices, U32(self.workers),
                     U32(self.inline_echoes))

    def close_mapped_echoes(self):
        self.disk.shutdown()
        self.gpu.sync()
        free = self.gpu.api('cuMemFreeHost', ctypes.c_void_p)
        for address in self.mapped_addresses:
            free(address)

    def post_mapped_echo(self, address, k, generation, size):
        header = (U64 * 4).from_address(address.value)
        header[1:] = (k, generation, size)
        self.release(address, U64(self.ECHO_READY))

    def finish_mapped_echo(self, address, k, generation, persisted, trace):
        state = self.acquire(address)
        if state == self.ECHO_READY:
            return False
        if self.mapped_fault and k == 1 and self.mapped_faults < 2:
            if state != self.ECHO_REJECTED:
                raise RuntimeError('mapped echo accepted a wrong generation or changed original-index byte')
            index_byte = 8 + 4 * (self.rows[k]['end'] - self.rows[k]['begin'])
            persisted[index_byte] ^= 1
            self.mapped_faults += 1
            self.post_mapped_echo(address, k, generation, len(persisted))
            return False
        if state != self.ECHO_ACCEPTED:
            raise RuntimeError(f'mapped exact durable body readback refused {k}')
        self.record_ack(k, generation, len(persisted), trace)
        return True

    def acknowledge_available(self):
        for k, (generation, task, address, trace) in tuple(self.pending.items()):
            if not task.done():
                continue
            persisted = task.result()
            if self.wait_echo and k:
                if not self.finish_wait_echo(address, k, generation, persisted, trace):
                    continue
            elif self.mapped_echoes and k:
                if not self.finish_mapped_echo(address, k, generation, persisted, trace):
                    continue
            else:
                if self.test_ack_delay_ms and k == self.test_ack_delay_range:
                    now = time.monotonic_ns()
                    if not self.test_ack_delay_until:
                        self.test_ack_delay_until = now + self.test_ack_delay_ms * 1_000_000
                    if now < self.test_ack_delay_until:
                        continue
                self.acknowledge(k, generation, persisted, trace)
            if address is not None:
                self.pinned.append(address)
            del self.pending[k]

    def select_drafts_in_turn(self, stream, capacity):
        self.gpu.launch_async(stream, 'tc_term_funded_archive_drafts', self.post_device, U32(capacity))

    def enqueue_nodisk_drafts(self, stream):
        """Queue single-thread body selection + 128 B pinned descriptor copy on `stream` (captured in owner graph)."""
        self.gpu.launch_async(stream, 'tc_term_funded_archive_drafts', self.post_device, self._nodisk_cap_arg)
        self.gpu.copy_dtoh_async(self.posts_host_ptr, self.post_device, 32 * self.nodisk_draft_cap, stream)

    def enable_nodisk_draft_in_owner(self):
        self.nodisk_draft_in_owner = True

    def offer_early_selection(self):
        if self.early_selection is not None:
            raise RuntimeError('an archive selection still owns the GPU descriptor buffer')
        if not self.ring and len(self.files) == len(self.rows):
            return 0
        capacity = self.workers - len(self.pending)
        if capacity > 0:
            self.early_selection = capacity, time.monotonic_ns()
            self.early_selection_turns += 1
        return capacity

    def nodisk_write(self, entry):
        """BackgroundArchive's write (TC_TERM_NODISK): the synced write (O_DSYNC with TC_TERM_FUNDED_ARCHIVE_DSYNC=1,
        else a data sync) and readback of a synchronous archive, compared with the host's own copy. Nothing the card
        reads waits for it. Bytes go straight from the queued copy to the file and back (system calls, which release
        the interpreter); the only copy that holds it is the compare. The trace (TC_TERM_PREPARE_TRACE) gets
        persist_in_place's stamps: write start, written, synced, read back and compared."""
        k, data, trace = entry['k'], entry['data'], entry.get('trace')
        if self.nodisk_drafts:
            buffer = bytearray(data)
            self.persist(k, (ctypes.c_ubyte * len(buffer)).from_buffer(buffer), trace)
            if bytes(buffer) != data:
                raise RuntimeError(f'background archive readback of body {k} differs')
            self.record_ack(k, entry['generation'], len(data), trace)
            return
        path = self.store / self.archive_name(k)
        if trace is not None:
            trace.append(time.monotonic_ns())
        # A transfer market keeps every range's body under its own name (keep_history: archive_name), past the ring's
        # prepared files: that file is made here, and its directory synced once it holds the body.
        made = self.keep_history and not path.exists()
        fd = os.open(path, os.O_RDWR | (os.O_CREAT if self.keep_history else 0) | (os.O_DSYNC if self.dsync_archive else 0),
                     0o644)
        try:
            # The range ring's file holds the slot's previous range, or an older one (a superseded body is never
            # written); the fixed layout's is the prepared empty path.
            if self.ring and not self.keep_history:
                os.ftruncate(fd, 0)
            elif os.fstat(fd).st_size:
                raise RuntimeError(f'durable record {path.name} already written')
            if os.pwrite(fd, data, 0) != len(data):
                raise RuntimeError(f'short durable write for {path.name}')
            if trace is not None:
                trace.append(time.monotonic_ns())
            if not self.dsync_archive:
                os.fdatasync(fd)
            if trace is not None:
                trace.append(time.monotonic_ns())
            back = os.pread(fd, len(data), 0)
        finally:
            os.close(fd)
        if back != data:
            raise RuntimeError(f'background archive readback of body {k} differs')
        if made:
            directory = os.open(self.store, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        if trace is not None:
            trace.append(time.monotonic_ns())

    def nodisk_post(self):
        """Queue every accepted body of this wave, in range order (TC_TERM_NODISK, archive drafts)."""
        for k in sorted(self.nodisk_staged):
            generation, data, trace = self.nodisk_staged[k]
            self.nodisk_archive.put(self.archive_name(k), k, data, generation=generation, trace=trace)
            self.nodisk_posted += 1
        self.nodisk_staged.clear()

    def nodisk_drain(self):
        if self.nodisk_archive is not None and not self.nodisk_archive.closing:
            self.nodisk_archive.drain()

    def nodisk_held_save(self):
        """TC_TERM_NODISK, the held ack (production: mixed arrival and the range ring). The same selection as the
        synchronous archive (tc_term_funded_verify, then tc_term_funded_pending: verified, sealed, spill room), the
        same read of the body into host memory, then the card acknowledges the body from its own held bytes:
        tc_term_funded_body_ack with the wire slot as the "restored" copy. That kernel keeps every rule of the
        disk path (candidate, generation, seal, spill room; it copies the body into the execution spill and stamps
        durable_at, which next_archive and so PREPARE follow), and compares nothing a disk wrote. The host copy goes
        to the background archive at once. Range 0 still gets the two refused test echoes (a changed byte, a wrong
        generation) from the host copy, as on the disk path."""
        archive = self.nodisk_archive
        archive.check()
        gpu = self.gpu
        if self.nodisk_draft_select:
            if not self.nodisk_draft_in_owner:
                self.enqueue_nodisk_drafts(self.verify_stream)
                gpu.stream_sync(self.verify_stream)
            if not self.posts[0]:
                return
            drafts = []
            for i in range(self.nodisk_draft_cap):
                slot = self.posts[4 * i]
                if not slot:
                    break
                drafts.append((slot, self.posts[4 * i + 1], self.posts[4 * i + 2], self.posts[4 * i + 3]))
            gpu.launch_cooperative_async(self.verify_stream, 'tc_term_funded_archive_check', self.draft_mask,
                                         threads=128, blocks=8)
            gpu.copy_dtoh_async(self.status_host_ptr, self.draft_mask, 8, self.verify_stream)
            copied = []
            for i, (slot, _generation, size, device) in enumerate(drafts):
                k = slot - 1
                arena = self.arena_sizes[ring_slot(k, self.ring) if self.ring else k]
                if device and 0 < size <= arena:
                    gpu.copy_dtoh_async(self.pinned[i], U64(device), size, self._nodisk_copy_stream)
                    copied.append(i)
            gpu.stream_sync(self.verify_stream)
            mask = self.status[0]
            copy_synced = not copied
            staged = []
            for i, (slot, generation, size, device) in enumerate(drafts):
                if not (mask & (1 << i)):
                    continue
                k = slot - 1
                arena = self.arena_sizes[ring_slot(k, self.ring) if self.ring else k]
                assert (size == self.row_of(k)['bytes'] or (self.arrival_close and 0 < size <= arena)) and generation
                self.sizes[k] = size
                if self.archive_extent(k) != size:
                    raise RuntimeError(f'the held ack writes native bodies; range {k} has another archive extent')
                trace = [time.monotonic_ns()] if self.archive_times is not None else None
                if not k:
                    if not copy_synced:
                        gpu.stream_sync(self._nodisk_copy_stream)
                        copy_synced = True
                    data = bytearray((ctypes.c_ubyte * size).from_address(self.pinned[i].value))
                    if trace is not None:
                        trace.append(time.monotonic_ns())
                    row = self.row_of(k)
                    altered = bytearray(data)
                    altered[8 + 4 * (row['end'] - row['begin'])] ^= 1  # unsigned original-index table
                    if self.held_ack(k, generation, self.upload_echo(bytes(altered)), size) or \
                            self.held_ack(k, generation + 1, self.upload_echo(bytes(data)), size):
                        raise RuntimeError('wrong archive bytes or generation opened the prepare gate')
                    if self.held_ack(k, generation, U64(device), size) != 1:
                        raise RuntimeError(f'the card refused its own held body {k}')
                    self.record_ack(k, generation, size, trace)
                    archive.put(self.archive_name(k), k, data, generation=generation, trace=trace)
                    self.nodisk_posted += 1
                else:
                    if self.held_ack(k, generation, U64(device), size) != 1:
                        raise RuntimeError(f'the card refused its own held body {k}')
                    staged.append((i, k, generation, size, trace))
            if not copy_synced:
                gpu.stream_sync(self._nodisk_copy_stream)
            for i, k, generation, size, trace in staged:
                if trace is not None:
                    trace.append(time.monotonic_ns())
                data = bytearray((ctypes.c_ubyte * size).from_address(self.pinned[i].value))
                self.record_ack(k, generation, size, trace)
                archive.put(self.archive_name(k), k, data, generation=generation, trace=trace)
                self.nodisk_posted += 1
            return
        for slot, generation, size, device in self.archive_descriptors(self.workers or 1):
            if not slot:
                break
            k = slot - 1
            arena = self.arena_sizes[ring_slot(k, self.ring) if self.ring else k]
            assert (size == self.row_of(k)['bytes'] or (self.arrival_close and 0 < size <= arena)) and generation
            self.sizes[k] = size
            if self.archive_extent(k) != size:
                raise RuntimeError(f'the held ack writes native bodies; range {k} has another archive extent')
            trace = [time.monotonic_ns()] if self.archive_times is not None else None
            if self._nodisk_copy_stream is not None and self.pinned:
                gpu.copy_dtoh_async(self.pinned[0], U64(device), size, self._nodisk_copy_stream)
                gpu.stream_sync(self._nodisk_copy_stream)
                data = bytearray((ctypes.c_ubyte * size).from_address(self.pinned[0].value))
            else:
                # The host's copy, read straight into the buffer the background archive keeps (no interpreter-held copy).
                data = bytearray(size)
                gpu.read((ctypes.c_ubyte * size).from_buffer(data), U64(device), size)
            if trace is not None:
                trace.append(time.monotonic_ns())
            if not k:
                row = self.row_of(k)
                altered = bytearray(data)
                altered[8 + 4*(row['end']-row['begin'])] ^= 1  # unsigned original-index table
                if self.held_ack(k, generation, self.upload_echo(bytes(altered)), size) or \
                        self.held_ack(k, generation + 1, self.upload_echo(bytes(data)), size):
                    raise RuntimeError('wrong archive bytes or generation opened the prepare gate')
            if self.held_ack(k, generation, U64(device), size) != 1:
                raise RuntimeError(f'the card refused its own held body {k}')
            self.record_ack(k, generation, size, trace)
            archive.put(self.archive_name(k), k, data, generation=generation, trace=trace)
            self.nodisk_posted += 1

    def upload_echo(self, data):
        self.gpu.write(self.data, ctypes.c_char_p(data), len(data))
        if self.verify_stream is not None:
            # Complete the legacy-stream upload before the non-blocking verify_stream reads self.data.
            self.gpu.stream_sync(None)
        return self.data

    def held_ack(self, k, generation, restored, size):
        if self.verify_stream is not None and self.status_host_ptr is not None:
            k_arg, gen_arg, size_arg = U32(k), U64(generation), U32(size)
            if self.block_ack:
                self.gpu.launch_async(self.verify_stream, 'tc_term_funded_body_ack_block',
                                      k_arg, gen_arg, restored, size_arg, self.info, threads=256)
            else:
                self.gpu.launch_cooperative_async(self.verify_stream, 'tc_term_funded_body_ack',
                                                  k_arg, gen_arg, restored, size_arg, self.info,
                                                  threads=128, blocks=8)
            self.gpu.copy_dtoh_async(self.status_host_ptr, self.info, ctypes.sizeof(U64), self.verify_stream)
            self.gpu.stream_sync(self.verify_stream)
            return self.status[0]
        if self.block_ack:
            self.gpu.run('tc_term_funded_body_ack_block', U32(k), U64(generation), restored, U32(size), self.info,
                         threads=256)
        else:
            self.gpu.run('tc_term_funded_body_ack', U32(k), U64(generation), restored, U32(size), self.info,
                         threads=128, blocks=8, cooperative=True)
        self.gpu.read(self.status, self.info, ctypes.sizeof(U64))
        return self.status[0]

    def save_available(self):
        if self.role == 4 or (not self.ring and len(self.files) == len(self.rows)):
            return
        if self.nodisk_drafts:
            return self.nodisk_save()
        if self.nodisk_held:
            return self.nodisk_held_save()
        gpu = self.gpu
        self.acknowledge_available()
        capacity = (self.workers or 1) - len(self.pending)
        if self.early_selection is not None:
            if not 0 < self.early_selection[0] <= capacity:
                raise RuntimeError('prefetched archive draft has no matching transfer capacity')
            capacity = self.early_selection[0]
        for slot, generation, size, device in self.archive_descriptors(capacity):
            if not slot:
                break
            k = slot - 1
            assert k not in self.pending and k not in self.files
            # Stage B: the card states the size (a range closed early is shorter); the host carries it.
            arena = self.arena_sizes[ring_slot(k, self.ring) if self.ring else k]
            assert (size == self.row_of(k)['bytes'] or (self.arrival_close and 0 < size <= arena)) \
                and generation and (self.disk or k == (self.acked if self.ring else len(self.files)))
            self.sizes[k] = size
            trace = [time.monotonic_ns()] if self.archive_times is not None else None
            compact = self.archive_extent(k)
            tap1_address=self.tap1_compact.pop(k,0) if self.tap1_rx else 0
            if tap1_address:
                if not compact < size:
                    raise RuntimeError('TAP1 loan has an incompatible archive extent')
                device,size=tap1_address,compact
            elif compact < size and self.archive_transform('tc_term_funded_archive_project', k,
                                                          U32(size), U64(device), U32(compact), self.projected):
                device, size = self.projected.value, compact
            address = self.pinned.pop() if self.fast_archive else None
            shape = ctypes.c_ubyte * size
            offset = (self.WAIT_ECHO_METADATA_BYTES if self.wait_echo else
                      self.ECHO_METADATA_BYTES if self.mapped_echoes else 0)
            incoming = shape.from_address(address.value + offset) if address is not None else shape()
            if self.archive_drafts:
                self.read_draft(incoming, U64(device), size, self.draft_copy)
                gpu.stream_sync(self.draft_copy)
            else:
                gpu.read(incoming, U64(device), size)
            if trace is not None:
                trace.append(time.monotonic_ns())
            if self.disk:
                persist = self.persist
                if self.wait_echo and k:
                    self.arm_wait_echo(address, k, generation, size)
                    persist = self.persist_wait_echo
                task = self.disk.submit(persist, k, incoming, trace, address, generation)
                self.pending[k] = generation, task, address, trace
                self.archive_high_water = max(self.archive_high_water, len(self.pending))
            else:
                self.acknowledge(k, generation, self.persist(k, incoming, trace), trace)

    def nodisk_save(self):
        """TC_TERM_NODISK: the same draft selection, verification and copy as save_available, then the copy
        goes to the background writer at once and the pinned buffer is free again. The owner graph does
        not run during this call (the host loop launches it, waits, then calls this), so every body the
        card can count (archive_posted, set by tc_term_funded_archive_check) is already copied here."""
        self.nodisk_archive.check()
        if self.nodisk_posted == len(self.rows):
            return
        capacity = self.workers
        for slot, generation, size, device in self.archive_descriptors(capacity):
            if not slot:
                break
            k = slot - 1
            assert k not in self.nodisk_staged and k not in self.files
            assert size == self.rows[k]['bytes'] and generation
            trace = [time.monotonic_ns()] if self.archive_times is not None else None
            compact = self.archive_extent(k)
            tap1_address = self.tap1_compact.pop(k, 0) if self.tap1_rx else 0
            if tap1_address:
                if not compact < size:
                    raise RuntimeError('TAP1 loan has an incompatible archive extent')
                device, size = tap1_address, compact
            elif compact < size and self.archive_transform('tc_term_funded_archive_project', k,
                                                          U32(size), U64(device), U32(compact), self.projected):
                device, size = self.projected.value, compact
            address = self.pinned.pop()
            incoming = (ctypes.c_ubyte * size).from_address(address.value)
            self.read_draft(incoming, U64(device), size, self.draft_copy)
            self.gpu.stream_sync(self.draft_copy)
            data = bytes(incoming)
            self.pinned.append(address)
            if trace is not None:
                trace.append(time.monotonic_ns())
            self.nodisk_staged[k] = generation, data, trace
        self.nodisk_post()

    def archive_descriptors(self, capacity):
        gpu = self.gpu
        if self.archive_drafts:
            if not capacity:
                return
            prefetched = self.early_selection is not None
            if prefetched:
                selected_capacity, select_begin = self.early_selection
                if selected_capacity != capacity:
                    raise RuntimeError('prefetched archive draft capacity changed')
                self.early_selection = None
            else:
                select_begin = time.monotonic_ns() if self.tap1_profile else 0
                gpu.run('tc_term_funded_archive_drafts', self.post_device, U32(capacity))
            gpu.read(self.posts, self.post_device, 32 * capacity)
            if not self.posts[0]:
                return
            self.early_selection_waves += int(prefetched)
            if self.tap1_profile:
                descriptor_read=time.monotonic_ns()
                self.tap1_record(self.tap1_events[0],self.draft_verify)
            reconstructed=False
            if self.tap1_rx:
                jobs=next((i for i in range(capacity) if not self.posts[4*i]),capacity)
                if any(not self.posts[4*i+3] for i in range(jobs)):
                    # No raw pointer crosses this boundary until every marked half
                    # has a reconstruction receipt for the frozen slot generation.
                    reconstructed=True
                    gpu.launch_async(self.draft_verify,'tc_term_tap1_rx_restore',threads=128,blocks=32*jobs)
                    if self.tap1_profile:
                        self.tap1_record(self.tap1_events[1],self.draft_verify)
                    gpu.launch_async(self.draft_verify,'tc_term_tap1_rx_loans',self.post_device,U32(capacity),
                                     threads=64,blocks=jobs)
                    if self.tap1_profile:
                        self.tap1_record(self.tap1_events[2],self.draft_verify)
                    gpu.stream_sync(self.draft_verify)
                    gpu.read(self.posts,self.post_device,40*capacity)
                    if any(not self.posts[4*i+3] for i in range(jobs)):
                        raise RuntimeError('TAP1 withheld a raw archive loan after reconstruction')
                    self.tap1_compact={self.posts[4*i]-1:self.posts[4*capacity+i] for i in range(jobs)}
            if self.tap1_profile:
                if not reconstructed:
                    self.tap1_record(self.tap1_events[1],self.draft_verify)
                    self.tap1_record(self.tap1_events[2],self.draft_verify)
                raw_ready=time.monotonic_ns()
            if self.tiled_root:
                jobs = next((i for i in range(capacity) if not self.posts[4*i]), capacity)
                gpu.launch_async(self.draft_verify, 'tc_term_funded_archive_tiles', threads=64, blocks=128*jobs)
            gpu.launch_cooperative_async(self.draft_verify, 'tc_term_funded_archive_check', self.draft_mask,
                                         threads=128, blocks=8)
            drafted = []
            for i in range(capacity):
                row = self.posts[4*i:4*i+4]
                if not row[0]:
                    break
                drafted.append(row[0] - 1)
                yield row
            # Disk workers can write while the verifier uses the immutable device
            # bytes. Finish the device-owner turn before a durable ACK can run.
            gpu.stream_sync(self.draft_verify)
            if self.tap1_profile:
                spans=[]
                for x,y in zip(self.tap1_events,self.tap1_events[1:]):
                    ms=ctypes.c_float()
                    self.tap1_elapsed(ctypes.byref(ms),x,y)
                    spans.append(round(ms.value*1e6))
                self.tap1_waves.append([drafted, int(reconstructed), select_begin,
                                        descriptor_read, raw_ready, *spans])
            mask = U64()
            gpu.read(ctypes.byref(mask), self.draft_mask, 8)
            for i, k in enumerate(drafted):
                if not mask.value & (1 << i) and self.nodisk_drafts:
                    self.nodisk_staged.pop(k)  # not accepted: never queued, nothing written
                    continue
                if not mask.value & (1 << i):
                    _, task, address, _ = self.pending.pop(k)
                    task.result()
                    if self.wait_echo and k:
                        self.gpu.stream_sync(self.wait_lanes[address.value][2])
                    elif self.mapped_echoes:
                        self.release(address, U64(0))
                    self.pinned.append(address)
                    # A rejected job never acquires a seal or becomes eligible
                    # for a durable ACK. Clear only its unaccepted scratch file.
                    path = self.store / self.archive_name(k)
                    if self.preallocated_archive:
                        with path.open('r+b', buffering=0) as slot:
                            if slot.write(bytes(8)) != 8:
                                raise RuntimeError(f'short clear of rejected archive {path.name}')
                            os.fdatasync(slot.fileno())
                    else:
                        os.truncate(path, 0)
        else:
            gpu.run('tc_term_funded_verify', threads=128, blocks=8, cooperative=True)
            for _ in range(capacity):
                gpu.run('tc_term_funded_pending', self.info)
                gpu.read(self.status, self.info, ctypes.sizeof(self.status))
                yield self.status

    def persist(self, k, incoming, trace, address=None, generation=0):
        path = self.store / self.archive_name(k)
        if self.keep_history and self.ring and k >= self.ring:
            # The old range's authenticated native bytes remain available for evidence replay.
            persisted = persist_record(path, incoming, trace=trace)
        elif self.fast_archive:
            if self.packed_archive and len(incoming) != self.archive_extent(k):
                # A body that fails the GPU layout check keeps its native bytes.
                with path.open('r+b', buffering=0) as empty:
                    if empty.read(8) != bytes(8):
                        raise RuntimeError(f'projected archive fallback found a written slot {k}')
                    os.posix_fallocate(empty.fileno(), 0, len(incoming))
            persisted = persist_in_place(path, incoming, self.dsync_archive, trace, self.preallocated_archive,
                                         shrink=self.arrival_close, reuse=bool(self.ring) and k >= self.ring)
        else:
            persisted = persist_record(path, incoming, self.prepared_paths, trace)
        if trace is not None:
            trace.append(time.monotonic_ns())
        row = self.row_of(k)
        if self.arrival_mixed and not self.fast_archive:
            if bytes(persisted) != bytes(incoming):
                raise RuntimeError(f'native readback differs from the sealed body at {k}')
        elif not self.fast_archive and (len(persisted) != row['bytes'] or hashlib.sha256(persisted).hexdigest() != row['sha256']):
            raise RuntimeError(f'durable body {k} failed the independent corpus hash')
        if trace is not None:
            trace.append(time.monotonic_ns())
        if self.mapped_echoes and k:
            if self.test_ack_delay_ms and k == self.test_ack_delay_range:
                time.sleep(self.test_ack_delay_ms / 1000)
            if trace is not None:
                trace.append(time.monotonic_ns())
            if self.mapped_fault and k == 1:
                generation += 1
            self.post_mapped_echo(address, k, generation, len(persisted))
        return persisted

    def acknowledge(self, k, generation, persisted, trace):
        gpu, row, size = self.gpu, self.row_of(k), self.size_of(k)
        projected = len(persisted) != size

        def echo(data, gen):
            if projected:
                self.restore_projection(k, data)
            else:
                gpu.write(self.data, ctypes.cast(data, ctypes.c_void_p), size)
            if self.block_ack:
                gpu.run('tc_term_funded_body_ack_block', U32(k), U64(gen), self.data, U32(size), self.info, threads=256)
            else:
                gpu.run('tc_term_funded_body_ack', U32(k), U64(gen), self.data, U32(size), self.info,
                        threads=128, blocks=8, cooperative=True)
            gpu.read(self.status, self.info, ctypes.sizeof(U64))
            return self.status[0]

        if not k:
            altered = bytearray(persisted)
            altered[8 + 4*(row['end']-row['begin'])] ^= 1  # unsigned original-index table
            if echo(bytes(altered), generation) or echo(persisted, generation + 1):
                raise RuntimeError('wrong archive bytes or generation opened the prepare gate')
        if trace is not None:
            trace.append(time.monotonic_ns())
        if echo(persisted, generation) != 1:
            raise RuntimeError('exact durable body readback refused')
        self.record_ack(k, generation, size, trace)
        if self.packed_archive:
            self.files[k]['stored_bytes'] = len(persisted)

    def record_ack(self, k, generation, size, trace):
        row = self.row_of(k)
        if trace is not None:
            trace.append(time.monotonic_ns())
            self.archive_times[k] = trace
        self.files[k] = dict(file=self.archive_name(k), sha256=row['sha256'], root=row['root'], bytes=size,
                             begin=row['begin'], end=row['end'], generation=generation)
        self.acked += 1
        if self.ring:
            self.frames_floor += (self.size_of(k) + 1199) // 1200
            self.prune(k)

    def prune(self, k):
        """The ring: drop the per-range entries of ranges below k - (R - 1) other than the bootstrap. Range k
        was posted only after range k - (R - 1) retired, so every range below it is retired here and its slot
        may already hold a later range; no pending archive is below it either."""
        if k <= self.high_ack:
            return
        floor, self.high_ack = k - (self.ring - 1), k
        for table in (self.files, self.sizes, self.archive_times if self.archive_times is not None else {}):
            for old in [j for j in table if 0 < j < floor]:
                del table[old]

    def retained(self):
        """The ring: the ranges whose archives this store still holds at the term's end, in order: the
        bootstrap, then [max(1, count - (R - 1)), count) (a later range of the same slot was never posted)."""
        n = self.count
        return [0] + list(range(max(1, n - (self.ring - 1)), n))

    def report_ring_archives(self):
        """The ring: reopen the retained archives. The card's rows of retired ranges read zero, so each
        range's positions come from its own canonical body (its request count), chained back from the term's
        end position; the sink's rows (cb_live_term_gpu) are checked against them."""
        n = self.count
        if self.acked != n:
            raise RuntimeError(f'{self.acked} bodies archived; the term used {n} ranges')
        lost = self.archive_lost()
        widths = {}
        for k in self.retained():
            if k in lost:
                # The background archive lost this body (a failed write, or dropped past its memory bound): reported,
                # never fatal. Its positions, and those of every older retained range (they chain back through its
                # width), are unknown here; the sink's rows keep them.
                self.files[k].update(range=k, lost=True, root=None, sha256=None)
                continue
            archived = self.read_archive(k)
            record = self.files.get(k)
            if record is None or len(archived) != record['bytes'] or len(archived) < 8:
                raise RuntimeError(f'retained range {k} has no or a different durable byte extent')
            kind, width = struct.unpack_from('<II', archived)
            if kind != 2 or not canonical_mixed_body(archived, width):
                raise RuntimeError(f'retained range {k} has a noncanonical mixed body')
            widths[k] = width
            record.update(range=k, bytes=len(archived), root=None, sha256=hashlib.sha256(archived).hexdigest())
        end = self.end_position
        for k in reversed(self.retained()):
            if k == 0:
                break
            if end is None or k in lost:
                self.files[k].update(begin=None, end=None)
                end = None
                continue
            self.files[k].update(begin=end - widths[k], end=end)
            end -= widths[k]
        if 0 in lost:
            self.files[0].update(begin=None, end=None)
            return
        self.files[0].update(begin=0, end=widths[0])
        if end is None:
            return
        whole = n - (self.ring - 1) <= 1     # every range of the term is still retained
        if end < widths[0] or (whole and end != widths[0]):
            raise RuntimeError(f'the retained bodies do not chain back to the bootstrap ({end} != {widths[0]})')

    def archive_lost(self):
        """The ranges the no-disk background archive lost (held ack: failed writes, bodies dropped past the bound)."""
        archive = self.nodisk_archive
        return archive.lost_ranges() if archive is not None and not archive.fatal else set()

    def report_arrival_archives(self, gpu):
        """Read the agreed range from the card and reopen the corresponding durable bytes."""
        if self.ring:
            return self.report_ring_archives()
        held = (ctypes.c_ubyte * (48 * len(self.rows)))()
        device = gpu.alloc(ctypes.sizeof(held))
        gpu.run('tc_term_arrival_ranges', device, threads=128, blocks=(len(self.rows) + 127) // 128)
        gpu.read(held, device, ctypes.sizeof(held))
        previous = self.rows[0]['begin']
        lost = self.archive_lost()
        for k, row in enumerate(self.rows):
            begin, end = struct.unpack_from('<QQ', held, 48 * k)
            root = bytes(held[48*k + 16:48*k + 48])
            if begin != previous or end <= begin or not any(root):
                raise RuntimeError(f'agreed range {k} has a discontinuous or unanchored descriptor')
            if not self.arrival_close and (begin, end) != (row['begin'], row['end']):
                raise RuntimeError(f'agreed range {k} has positions {begin}..{end}')
            if k in lost:   # the background archive lost its body (reported): the card's descriptor only
                self.files[k].update(begin=begin, end=end, root=root.hex(), lost=True, sha256=None)
                previous = end
                continue
            archived = self.read_archive(k)
            record = self.files[k]
            if len(archived) != record['bytes']:
                raise RuntimeError(f'agreed range {k} has a different durable byte extent')
            if self.arrival_close:
                if self.arrival_mixed:
                    if not canonical_mixed_body(archived, end - begin):
                        raise RuntimeError(f'agreed range {k} has a noncanonical mixed body')
                elif k and len(archived) != 8 + ARRIVAL_TRADE_STRIDE * (end - begin):
                    raise RuntimeError(f'agreed range {k} ({begin}..{end}) disagrees with its body size')
            record.update(begin=begin, end=end, root=root.hex(), bytes=len(archived),
                          sha256=hashlib.sha256(archived).hexdigest())
            previous = end

    def stats(self, gpu):
        assert not self.pending
        archive_serve = self.archive_server.report(gpu) if getattr(self, 'archive_server', None) else None
        self.nodisk_drain()
        if self.disk:
            self.disk.shutdown()
        if self.fast_archive:
            free_host = gpu.api('cuMemFreeHost', ctypes.c_void_p)
            if not (self.mapped_echoes or self.wait_echo):
                for address in self.pinned:
                    free_host(address)
        if self.posts_host_ptr is not None:
            gpu.free_host(self.posts_host_ptr)
            self.posts_host_ptr = None
            self.posts = None
        if self.status_host_ptr is not None:
            gpu.free_host(self.status_host_ptr)
            self.status_host_ptr = None
            self.status = (U64 * 4)()
        if self.nodisk_draft_select:
            gpu.free(self.post_device)
            gpu.free(self.draft_mask)
            self.post_device = self.draft_mask = None
        arrival = os.environ.get('TC_TERM_ARRIVAL') == '1'
        if arrival and self.role < 4:
            self.report_arrival_archives(gpu)
        elif self.fast_archive:
            lost = self.archive_lost()
            for k, row in enumerate(self.rows):
                if k in lost:
                    continue
                if hashlib.sha256(self.read_archive(k)).hexdigest() != row['sha256']:
                    raise RuntimeError(f'durable body {k} failed the independent corpus hash')
        # The ring: every per-range readback writes W = min(c, R - 1) rows, row i being range base + i
        # (c = min(count, opened)); rows of ranges no longer held (retired) read zero.
        ring_rows = None
        if self.ring:
            c = min(self.count, self.ring_window['opened'])
            ring_rows = (export_width(c, self.ring), export_base(c, self.ring))
        rows_out = ring_rows[0] if ring_rows else len(self.rows)
        words = 8 + 4 * rows_out
        # Stage B: some readbacks size by the configured ranges (spares included), not the ranges used.
        output = gpu.alloc(8 * max(words, 8 + 4 * self.configured_ranges))
        data = (U64 * words)()
        gpu.run('tc_term_funded_stats', output)
        gpu.read(data, output, ctypes.sizeof(data))
        n = rows_out
        interior_status = None
        if self.interior and self.role < 4:
            interior_status=(U64*11)()
            gpu.run('tc_term_arrival_interior', U32(0), output)
            gpu.read(interior_status, output, ctypes.sizeof(interior_status))
            assert interior_status[0] == 1
        evidence = (U64 * (3*n))()
        gpu.run('tc_term_funded_signed_at', output)
        gpu.read(evidence, output, ctypes.sizeof(evidence))
        signed, initial_fanout, received = evidence[:n], evidence[n:2*n], evidence[2*n:]
        if self.role < 4:
            # Arrival test (TC_TERM_TEST_ARRIVAL_FORGE): the one tampered body this follower refused
            # counts as one root rejection; anything else still fails. No readback reaches the card with
            # TC_TERM_NODISK, so its two refused test echoes (range 0) are not made.
            forged = int(os.environ.get('TC_TERM_TEST_ARRIVAL_FORGE', ':-1').split(':')[1]) == self.role
            assert data[0] == data[1] == self.count and data[2] == (0 if self.nodisk_drafts else 2 + self.mapped_faults) \
                and data[3] == int(forged)
            if self.mapped_fault and len(self.rows) > 1:
                assert self.mapped_faults == 2
            if self.ring:
                assert self.acked == self.count and all(k in self.files for k in self.retained())
            else:
                assert len(self.files) == len(self.rows)
            if self.local_delivery:
                assert not data[4]
            elif self.ring:
                # Every range's native frames, summed as each body was archived (no packed fanout in the ring).
                pair_packets = interior_status[1]+interior_status[2] if interior_status is not None else 0
                assert pair_packets <= data[4] and data[4]+pair_packets >= self.frames_floor
            else:
                packed = os.environ.get('TC_TERM_FUNDED_PACKED_FANOUT') == '1'
                mixed_interior = os.environ.get('TC_TERM_TEST_MIXED_INTERIOR') == '1'
                minimum_frames = 0
                for k, row in enumerate(self.rows):
                    size = self.size_of(k) if self.arrival_mixed else row['bytes']
                    native = (size+1199)//1200
                    # Both tested packed formats carry at most two native
                    # fragments per datagram. The remaining audits check every
                    # body hash and native fragment before releasing execution.
                    fixed = size == 8 + (8+4+234)*(row['end']-row['begin'])
                    minimum_frames += (native+1)//2 if packed and (fixed or mixed_interior) else native
                pair_packets = interior_status[1]+interior_status[2] if interior_status is not None else 0
                assert pair_packets <= data[4] and data[4]+pair_packets >= minimum_frames
            for k in range(n):
                if ring_rows and not (received[k] or signed[k] or any(data[8+4*k:12+4*k])):
                    continue           # the ring: a retired range's row reads zero
                assert 0 < received[k] <= data[10+4*k] <= data[11+4*k] <= signed[k]
                if self.role == 0:
                    assert 0 < data[8+4*k] <= initial_fanout[k] <= data[9+4*k]
        else:
            assert not any(data[:8]) and not self.files and not any(signed)
        if self.role >= 4:
            archives = []
        elif self.ring:
            archives = [self.files[k] for k in self.retained()]
        else:
            archives = [self.files[k] for k in range(n)]
        report = dict(body_progress=list(data[:8]), body_stamps=list(data[8:]), post_wal_prepare_ns=signed,
                      initial_fanout_ns=initial_fanout, received_last_fragment_ns=received,
                      archives=archives,
                      funded_genesis=self.manifest['genesis'], source_body_upload=self.role == 0 and self.api_source is None,
                      archive_workers=self.workers, archive_high_water=self.archive_high_water,
                      prepared_archive_paths=self.prepared_paths,
                      local_delivery=self.local_delivery)
        if self.ring:
            # Per-range lists above are W rows from export_base; archives are the retained tail, each with
            # its range (docs/runtime.md).
            report['range_ring'] = dict(self.ring_window, count=self.count, end=self.end_position,
                                        rows=ring_rows[0], export_base=ring_rows[1],
                                        retained_from=max(1, self.count - (self.ring - 1)))
        if self.pinned_native and self.role < 4:
            report['pinned_native_readback'] = True
        if interior_status is not None:
            sent=list(interior_status[3:7])
            scheduled=list(interior_status[7:11])
            assert all(pairs <= total for pairs,total in zip(sent,scheduled,strict=True))
            report['arrival_interior'] = dict(fast_pairs=interior_status[1],scalar_pairs=interior_status[2],
                sent_pairs_by_peer=sent,stripe_datagrams_by_peer=scheduled,
                virtual_wire_bytes_saved_by_peer=[1344*pairs for pairs in sent])
        if self.nodisk_archive is not None:
            report['nodisk_bodies'] = dict(self.nodisk_archive.report(), mode='drafts' if self.nodisk_drafts else 'held')
        if archive_serve is not None:
            report['archive_serve'] = archive_serve
        if self.archive_times is not None:
            if self.ring:
                report['body_archive_trace'] = {str(k): self.archive_times[k] for k in self.retained()}
            else:
                assert all(row is not None for row in self.archive_times)
                report['body_archive_trace'] = self.archive_times
        if self.tap1_profile:
            report['tap1_archive_waves']=self.tap1_waves
        report['pinned_archive'] = self.fast_archive
        report['dsync_archive'] = self.dsync_archive
        report['preallocated_archive'] = self.preallocated_archive
        if self.archive_reservation is not None:
            report['archive_extent_reservation'] = self.archive_reservation
        report['mapped_body_echoes'] = self.mapped_echoes
        report['mapped_body_echo_faults'] = self.mapped_faults
        if self.inline_echoes:
            gpu.run('tc_term_funded_mapped_echo_stats', self.info)
            gpu.read(self.status, self.info, 16)
            report['mapped_body_echo_parallel'] = dict(enabled=True, compare_ctas=3,
                                                        waves=self.status[0], slots=self.status[1])
        report['early_archive'] = self.archive_drafts
        report['wait_echoes'] = self.wait_echo_count
        report['early_archive_selection'] = dict(turns=self.early_selection_turns,
                                                  waves=self.early_selection_waves)
        if self.wait_echo and self.archive_times is not None:
            stamps = (U64 * (2 * len(self.rows)))()
            device = gpu.alloc(ctypes.sizeof(stamps))
            gpu.run('tc_term_funded_wait_echo_stamps', device, threads=128, blocks=(len(self.rows)+127)//128)
            gpu.read(stamps, device, ctypes.sizeof(stamps))
            report['wait_echo_stamps'] = list(stamps)
        if self.api_source is not None:
            gpu.run('tc_term_funded_api_stats', self.info)
            gpu.read(self.status, self.info, ctypes.sizeof(self.status))
            accepted, duplicates, rejected, queued = self.status
            if accepted != self.end_position or queued != accepted or rejected:
                raise RuntimeError(f'API device rejected or skipped requests: {list(self.status)}')
            report['api_device'] = dict(accepted=accepted, duplicates=duplicates, rejected=rejected, queued_responses=queued)
            try:
                gpu.run('tc_term_funded_api_packets', self.info)
            except RuntimeError as exc:
                if str(exc) != 'cuModuleGetFunction: CUDA error 500':
                    raise
            else:
                packets = (U64 * 2)()
                gpu.read(packets, self.info, ctypes.sizeof(packets))
                report['api_device'].update(received_submission_datagrams=packets[0], queued_reply_datagrams=packets[1])
            # Outside input, counted, never a failure (older cubins: absent): datagrams from an address that is no API
            # client's (strays), and client datagrams that do not decode or whose request framing the leader refuses
            # (malformed). docs/runtime.md.
            for name in ('strays', 'malformed'):
                try:
                    gpu.run(f'tc_term_funded_api_{name}', self.info)
                except RuntimeError as exc:
                    if str(exc) != 'cuModuleGetFunction: CUDA error 500':
                        raise
                else:
                    count = U64()
                    gpu.read(ctypes.byref(count), self.info, 8)
                    report['api_device'][name] = count.value
            # Junk the grid receive dropped inside its leases, by reason (core_b_ingress_junk.h; older cubins: absent).
            junk_out = gpu.alloc(16 * 8)
            try:
                gpu.run('tc_term_ingress_junk_stats', junk_out)
            except RuntimeError as exc:
                if str(exc) != 'cuModuleGetFunction: CUDA error 500':
                    raise
            else:
                words = (U64 * 14)()
                gpu.read(words, junk_out, ctypes.sizeof(words))
                names = ('dropped', 'record', 'source', 'transport', 'tag', 'order', 'batch', 'import_form',
                         'import_no_ring', 'import_absent', 'import_mismatch', 'import_repeated', 'worm', 'leases')
                report['api_device']['junk'] = dict(zip(names, words, strict=True))
            warp_receive = os.environ.get('TC_TERM_API_WARP_RECEIVE') == '1'
            if (('TC_TERM_API_RX_BUDGET_MULTIPLIER' in os.environ or warp_receive) and
                    os.environ.get('TC_TERM_FUNDED_COALESCED_RX') == '1'):
                gpu.run('tc_term_funded_api_rx_stats', self.info)
                gpu.read(self.status, self.info, ctypes.sizeof(self.status))
                names = ('nonempty_turns', 'turns_above_budget', 'peak_visible_frames', 'service_ns')
                receive = report['api_device']['coalesced_rx'] = dict(zip(names, self.status, strict=True))
                try:
                    gpu.run('tc_term_funded_api_rx_work_stats', self.info)
                except RuntimeError as exc:
                    if warp_receive or str(exc) != 'cuModuleGetFunction: CUDA error 500':
                        raise
                else:
                    gpu.read(self.status, self.info, ctypes.sizeof(self.status))
                    names = ('fast_frames', 'scalar_frames', 'peak_service_ns', 'peak_backlog_gap_ns')
                    receive.update(zip(names, self.status, strict=True))
                if warp_receive and (os.environ.get('TC_TERM_API_WARP_DUPLICATES') == '1'
                                     or os.environ.get('TC_TERM_API_GRID_RX') == '1'):
                    gpu.run('tc_term_funded_api_rx_duplicates', self.info)
                    gpu.read(self.status, self.info, ctypes.sizeof(U64))
                    receive['fast_duplicate_frames'] = self.status[0]
            if self.api_timing:
                stamps = (U64 * (3*n))()
                gpu.run('tc_term_funded_api_stamps', output, threads=128, blocks=(n+127)//128)
                gpu.read(stamps, output, ctypes.sizeof(stamps))
                report['api_device_stamps'] = list(stamps)
        if self.tiled_root:
            gpu.run('tc_term_funded_tiled_count', self.info)
            gpu.read(self.status, self.info, ctypes.sizeof(U64))
            report['tiled_body_roots'] = self.status[0]
        if self.selective_repair:
            gpu.run('tc_term_funded_repair_stats', self.info)
            gpu.read(self.status, self.info, ctypes.sizeof(self.status))
            enabled, selective, full, sent = self.status
            assert enabled == 1
            report['body_repair'] = dict(selective_wants=selective, full_wants=full, repair_frames=sent)
        if self.trace_repair:
            stamps = (U64 * (4*n))()
            gpu.run('tc_term_funded_repair_stamps', output, threads=128, blocks=(n+127)//128)
            gpu.read(stamps, output, ctypes.sizeof(stamps))
            report['repair_stamps'] = {key: list(stamps[i*n:(i+1)*n]) for i,key in
                                       enumerate(('observed','requested','accepted','sent'))}
        if self.reserve_gap:
            gpu.run('tc_term_funded_gap_stats', self.info)
            gpu.read(self.status, self.info, ctypes.sizeof(self.status))
            enabled, floor, deferred, prompt = self.status
            assert enabled == 1 and floor <= self.count and prompt <= self.count
            report['gap_reservation'] = dict(retired=floor, deferred_frames=deferred, prompt_wants=prompt)
        return report
