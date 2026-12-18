"""Persistent-window fixture helpers for cb_term_bridge_process_gpu.py.

Build using tests/cb_term_fixture_build.sh stream and launch the process
harness with --stream-ranges 128 --output-dir <new-directory>.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from threading import Event, Thread
import ctypes
import math
import os
import signal
import hashlib
import json
import struct
import time

from cb_term_bridge_gpu import expected_roots, stored_footer
from gpu_fixture_driver import U32, U64
import host_idle


# This file is the entry point; its code is split by topic into the modules below (tensor/release/docs/code-map.md).
# Every name they define is re-exported here, so `from cb_term_stream_gpu import NAME` works as before.
from cb_term_stream_host import (  # noqa: F401
    ServiceStop, _StopState, SERVICE_STOP, STOP_QUIET_S, HostFiles, _on_service_term, service_stop_export,
    IngressGraphCredit, OpaqueLaunchWorker, reply_format, close_wait, FRAG_WORDS, frag_trace_attach,
    frag_oldest_decode, frag_trace_dump)
from cb_term_stream_report import (  # noqa: F401
    audit_client, nodisk_report, audit_wal, JOURNAL_DOMAIN, JOURNAL_HEAD_DOMAIN, JOURNAL_HASH_DOMAIN, journal_record,
    audit_wal_ring, nearest_rank, stream_report, add_receipt_latency)

# The endpoint itself (run_stream_endpoint, run_stream_owner) stays here: checks read and patch its text in this
# file (service/test_teardown_threads.py, rolling_faults.py, pinned/host/arrival_tile_graph_check.py).


def run_stream_endpoint(args, gpu, bridge, link, scratch, store):
    service_validator = os.environ.get('TC_TERM_SERVICE') == '1' and args.role < 4 and bool(args.funded_corpus)
    if service_validator and SERVICE_STOP.event is None:
        signal.signal(signal.SIGTERM, _on_service_term)
    with ExitStack() as cleanup:
        try:
            return run_stream_owner(args, gpu, bridge, link, scratch, store, cleanup)
        except BaseException as error:
            # Every way a service term's validator ends but cleanly (a SIGTERM, an error, a timeout) still leaves
            # its committed state, before the cleanup stops anything (service_stop_export).
            if service_validator and SERVICE_STOP.phase != 'export':
                service_stop_export(args, gpu, error)
            if isinstance(error, RuntimeError):
                raise RuntimeError(f'stream endpoint {args.role} failed: {error}') from error
            raise


def run_stream_owner(args, gpu, bridge, link, scratch, store, cleanup):
    from cb_term_bridge_process_gpu import atomic_json, push, wait_files

    # The range ring (docs/runtime.md) configures the bootstrap and R - 1 spares, whatever the corpus
    # schedules; a benchmark run still ends at the schedule's end (manifest_rows: ring_scheduled).
    if os.environ.get('TC_TERM_RANGE_RING', '0') not in ('', '0') and args.stream_ranges != 1:
        args.ring_scheduled, args.stream_ranges = args.stream_ranges, 1
    role, n, directory = args.role, args.stream_ranges, args.directory
    role_arg = U32(role)
    # The run directory's signals (multihost.py): files on one host (FileLink), messages through the hub with a roster.
    run_link = args.run_link
    remote = run_link.multihost
    # TC_TERM_NODISK (docs/runtime.md): votes are recorded in a pinned ring the card
    # writes, acknowledged, signed and sent in the same turn; vote file and body archive are written in
    # the background. Needs a cubin built with -DTC_TERM_NODISK=1 (checked in identity()).
    nodisk = os.environ.get('TC_TERM_NODISK') == '1' and bool(args.funded_corpus)
    funded = None
    public_capacity = None
    if args.funded_corpus:
        from cb_term_funded_stream_gpu import Bodies
        funded = Bodies(args, gpu, store)
        # Threads that read mapped host memory stop before the CUDA context goes (the cleanup runs before the
        # caller's `with Gpu(...)` ends). Left polling, they read freed memory at teardown and the endpoint died on
        # SIGSEGV after an ordinary failure (seen once, H4: the leader's archive server thread in
        # _ctypes).
        if getattr(funded, 'archive_server', None) is not None:
            cleanup.callback(funded.archive_server.halt)
        if funded.mapped_echoes:
            cleanup.callback(funded.close_mapped_echoes)
        if funded.wait_echo:
            cleanup.callback(funded.close_wait_echoes)
        n = len(funded.rows)  # stage B adds spare ranges after the schedule (arrival_spares)
        if 'public_range_cap' in funded.manifest:
            def max_width(rows):
                return max((row['end'] - row['begin'] for row in rows), default=0)
            public_capacity = dict(
                descriptor_max=max_width(funded.rows[1:args.stream_ranges]),
                spare_max=max_width(funded.rows[args.stream_ranges:]),
                configured_slots=n,
            )
    arrival_close = bool(funded and funded.arrival_close)
    # The range ring (docs/runtime.md): n is R here (the configured slots); every resource
    # sized by it is a ring, and the term's real count, known at its end, can be far above it.
    ring = funded.ring if funded else 0
    if ring:
        from cb_term_funded_stream_gpu import OPEN_COUNT, export_base, export_width, ring_stats
    rows_out, rows_base = n, 0      # per-range readback rows and the range of row 0 (the ring sets them at the end)
    cooperative_tx = bool(funded and role == 0 and os.environ.get('TC_TERM_FUNDED_PARALLEL_TX') == '1')
    if funded and funded.mapped_echoes and not cooperative_tx:
        raise ValueError('mapped body echoes need the cooperative leader pump')
    coalesced_rx = bool(funded and role < 4 and os.environ.get('TC_TERM_FUNDED_COALESCED_RX') == '1')
    warp_body_receive = bool(funded and 0 < role < 4 and os.environ.get('TC_TERM_FUNDED_WARP_BODY_RECEIVE') == '1')
    packed_body_fanout = bool(funded and role < 4 and os.environ.get('TC_TERM_FUNDED_PACKED_FANOUT') == '1')
    packed_tx_cache = bool(packed_body_fanout and role == 0
                           and os.environ.get('TC_TERM_FUNDED_PACKED_TX_CACHE') == '1')
    packed_pad_tx = bool(packed_body_fanout and role == 0
                         and os.environ.get('TC_TERM_FUNDED_PACKED_PAD_TX') == '1')
    packed_rx_vector = bool(packed_body_fanout and 0 < role < 4
                            and os.environ.get('TC_TERM_FUNDED_PACKED_RX_VECTOR') == '1')
    trace_body_receive = warp_body_receive or bool(
        funded and 0 < role < 4 and os.environ.get('TC_TERM_FUNDED_BODY_RX_TRACE') == '1')
    async_wal = bool(funded and role < 4 and os.environ.get('TC_TERM_FUNDED_ASYNC_WAL') == '1')
    pinned_wal = bool(async_wal and os.environ.get('TC_TERM_FUNDED_PINNED_WAL') == '1')
    client_rounds = int(os.environ.get('TC_TERM_LIVE_CLIENT_CONTROL_ROUNDS', '0')) if funded and role == 4 else 0
    poll_sleep = int(os.environ.get('TC_TERM_LIVE_POLL_SLEEP_US', '500')) if funded else 500
    observer_quiet_us = int(os.environ.get('TC_TERM_TEST_OBSERVER_QUIET_US', '0')) if role == 4 and funded else 0
    if not 0 <= observer_quiet_us <= 2000:
        raise ValueError('observer quiet lease must fit the bounded poll cadence')
    observer_idle_turns = 0
    observer_turns = 0
    if not 0 <= poll_sleep <= 500:
        raise ValueError('funded service poll sleep must be between 0 and 500 microseconds')
    ordered_voter = bool(funded and role < 4 and os.environ.get('TC_TERM_LIVE_ORDERED_VOTER') == '1')
    vote_first = bool(funded and role < 4 and os.environ.get('TC_TERM_LIVE_VOTE_FIRST') == '1')
    if pinned_wal and not (ordered_voter and vote_first):
        raise ValueError('pinned vote snapshots need an ordered, vote-first service turn')
    order_priority = bool(funded and role < 4 and os.environ.get('TC_TERM_LIVE_ORDER_PRIORITY') == '1')
    trace_prepare = bool(funded and role < 4 and os.environ.get('TC_TERM_PREPARE_TRACE') == '1')
    compact_poll = bool(funded and os.environ.get('TC_TERM_PREPARE_COMPACT_POLL') == '1')
    peer_mode=int(os.environ.get('TC_TERM_PEER_PREPARE','0'))
    if peer_mode not in (0,1):raise ValueError('invalid peer PREPARE mode')
    if role in (2,3):
        gpu.run('tc_term_peer_prepare_mode',U32(peer_mode),scratch)
        status=(U64*8)();gpu.read(status,scratch,64)
        if status[0]!=peer_mode:raise RuntimeError('peer PREPARE option failed to bind')
    # Loss and repair: card-side re-requests and re-sends.
    recovery_mode = int(os.environ.get('TC_TERM_RECOVERY', '0'))
    adaptive_cohort = int(os.environ.get('TC_TERM_ADAPTIVE_COHORT', '0'))
    if recovery_mode not in (0, 1, 2) or adaptive_cohort not in (0, 1) or (adaptive_cohort and not recovery_mode):
        raise ValueError('TC_TERM_RECOVERY is 0, 1 or 2 (2: every validator serves certificates); '
                         'TC_TERM_ADAPTIVE_COHORT is 0 or 1 and needs recovery')
    recovery_out = None
    if funded and recovery_mode:
        recovery_out = gpu.alloc(8 * 48)
        gpu.run('tc_term_recovery_mode', U32(recovery_mode), U32(adaptive_cohort), recovery_out)
        bound = (U64 * 2)()
        gpu.read(bound, recovery_out, ctypes.sizeof(bound))
        if list(bound) != [recovery_mode, adaptive_cohort]:
            raise RuntimeError('recovery option failed to bind')
        forge = os.environ.get('TC_TERM_TEST_FORGE_RESEND')  # TEST ONLY: "range:role"
        if forge and role == 0:
            forged_range, forged_to = map(int, forge.split(':'))
            gpu.run('tc_term_recovery_forge', U32(forged_range), U32(forged_to))
        solicit = os.environ.get('TC_TERM_TEST_SOLICIT')  # TEST ONLY: role that takes forwarded certificates unasked
        if solicit and role == int(solicit):
            gpu.run('tc_term_recovery_test_solicit')
        # No whole-body request and no silence fallback while the
        # follower's own body lane holds unread records.
        hold = int(os.environ.get('TC_TERM_HOLD_WANTS', '0'))
        if hold:
            gpu.run('tc_term_funded_hold_wants', U32(hold), recovery_out)
            bound = (U64 * 1)()
            gpu.read(bound, recovery_out, ctypes.sizeof(bound))
            if bound[0] != hold:
                raise RuntimeError('TC_TERM_HOLD_WANTS failed to bind')
        # core_b_body_want_policy.h: on stalled cursors alone, a follower asks for a body it holds no fragment of
        # only once its proposal is held and its body lane quiet for the grace (card default 25 ms). TEST ONLY: set
        # it (0 is the rule before, the 30 November span storm).
        grace = os.environ.get('TC_TERM_TEST_ABSENT_WANT_GRACE_US')
        if grace is not None and role in (1, 2, 3):
            grace_ns = int(grace) * 1000
            if not 0 <= grace_ns <= 200_000_000:
                raise ValueError('TC_TERM_TEST_ABSENT_WANT_GRACE_US is 0..200000')
            gpu.run('tc_term_funded_absent_grace', U64(grace_ns), recovery_out)
            bound = (U64 * 1)()
            gpu.read(bound, recovery_out, ctypes.sizeof(bound))
            if bound[0] != grace_ns:
                raise RuntimeError('TC_TERM_TEST_ABSENT_WANT_GRACE_US failed to bind')
    local_certificates = bool(funded and role == 0 and os.environ.get('TC_TERM_LIVE_LOCAL_CERTIFICATES') == '1')
    commit_body_bypass = bool(funded and funded.api_source is not None
                              and os.environ.get('TC_TERM_LIVE_COMMIT_BODY_BYPASS') == '1')
    speculative_commit_mailbox = bool(funded and funded.api_source is not None
                                      and os.environ.get('TC_TERM_LIVE_SPECULATIVE_COMMIT_MAILBOX') == '1')
    if speculative_commit_mailbox and os.environ.get('TC_TERM_LIVE_RECEIPT_CLIENT'):
        raise ValueError('speculative COMMIT staging is wired to the external API result gate')
    inline_certificate_check = local_certificates and os.environ.get('TC_TERM_LIVE_INLINE_CERTIFICATE_CHECK') == '1'
    overlap_prepare_wal = bool(funded and role < 4 and os.environ.get('TC_TERM_FUNDED_OVERLAP_PREPARE_WAL') == '1')
    flush_durable_vote = bool(vote_first and os.environ.get('TC_TERM_LIVE_FLUSH_DURABLE_VOTE') == '1')
    ordered_rounds = client_rounds or int(ordered_voter)
    if not 0 <= ordered_rounds <= 8:
        raise ValueError('control rounds must fit the bounded service lease')
    graph_order = bool(funded and ordered_rounds and os.environ.get('TC_TERM_LIVE_ORDER_GRAPH') == '1')
    inline_archive_check = funded and funded.inline_echoes
    if inline_archive_check and not graph_order:
        raise ValueError('inline echo comparison requires an ordered owner graph')
    tx_budget = int(os.environ.get('TC_TERM_FUNDED_TX_BUDGET', '512')) if cooperative_tx else 0
    tx_peer_run = int(os.environ.get('TC_TERM_FUNDED_TX_PEER_RUN', '1')) if cooperative_tx else 1
    tx_wave = int(os.environ.get('TC_TERM_FUNDED_TX_WAVE', '0')) if role == 0 else 0
    if cooperative_tx and not 1 <= tx_budget <= bridge.attach.out_capacity:
        raise ValueError('funded TX budget exceeds the bounded output ring')
    if not 1 <= tx_peer_run <= 8:
        raise ValueError('per-peer TX run must fit one cooperative warp wave')
    ends = ([0] + [r['end'] for r in funded.rows]) if funded else [8+2*k for k in range(n+1)]
    stream_end = funded.stream_end if arrival_close else ends[-1]  # stage B: the corpus's last position
    edge = os.environ.get('TC_TERM_EDGE_SIGNATURE') == '1'
    if edge and not (arrival_close and funded.arrival_mixed):
        raise ValueError('edge admission requires mixed arrival sequencing with short closes')
    reliable_denial = os.getenv('TC_TERM_EDGE_RELIABLE_DENIAL') == '1'
    if reliable_denial and not (edge and os.getenv('TC_TERM_SEPARATE_REPAIR_RX') == '1' and
                                os.getenv('TC_TERM_API_REPLY_REPAIR') == '1'):
        raise ValueError('reliable edge denial requires independent repair RX and client completion signaling')
    edge_prefix = None
    edge_status = None
    next_edge_poll = 0
    if edge:
        edge_status = gpu.alloc(8 * 9)
    # Service mode (tests/testnet/cb/service, docs/runtime.md): the term has no end in the
    # corpus; until the gateway asks for one the run goes on (TC_TERM_SERVICE=1). end-position holds "close":
    # the leader's card ends the term at its own cursor (tc_term_arrival_close: every request it placed, from
    # any client), and the leader's driver writes that end to end-chain.json (position, ranges in use), which the
    # followers and the observer cut their ranges at and the gateway names its terminal token with. A number
    # there is the older form: every endpoint ends at that position, exact only when it is the leader's count.
    service = os.environ.get('TC_TERM_SERVICE') == '1'
    if service and not arrival_close:
        raise ValueError('TC_TERM_SERVICE needs arrival close mode (TC_TERM_ARRIVAL_CLOSE=1)')
    # Edge admission over an open end (docs/runtime.md): the leader's end
    # starts as arrival::OPEN_END, and the gateway's end position later replaces it (tc_term_arrival_end).
    # There is no finite stop marker: the service end finishes the term.
    edge_open = edge and os.getenv('TC_TERM_EDGE_OPEN_END') == '1'
    if edge_open and not service:
        raise ValueError('TC_TERM_EDGE_OPEN_END needs service mode: the end comes from the gateway')
    if edge and service and not edge_open:
        raise ValueError('edge admission in service mode needs an open end (TC_TERM_EDGE_OPEN_END=1)')
    edge_finished = edge_open
    service_end_file = directory / 'end-position'
    service_chain_file = directory / 'end-chain.json'
    service_end = None
    service_close = gpu.alloc(8 * 3) if service and role == 0 else None
    deadline = time.monotonic() + args.timeout
    attach = gpu.alloc(len(link))
    roots = gpu.alloc(n*32)
    archive = gpu.alloc(16384)
    push(gpu, attach, link)
    push(gpu, roots, b''.join(bytes.fromhex(r['root']) for r in funded.rows) if funded else expected_roots(n))
    gpu.run('tc_term_stream_policy', U32(args.prepare_policy == 'maximal'), U64(args.range_interval_ns))
    gpu.run('tc_term_stream_init', U32(role), U32(n), attach, roots, threads=64, blocks=1, cooperative=True)
    # Arrival sequencing (docs/receipts.md): the leader's card orders requests
    # by arrival and states each range's root at run time; the uploaded manifest roots are discarded.
    arrival = bool(funded and os.environ.get('TC_TERM_ARRIVAL') == '1')
    arrival_out = None
    if arrival:
        if (os.environ.get('TC_TERM_API_INPUT_GAP_NS', '0') != '0' or reply_format() == 2
                or os.environ.get('TC_TERM_API_EARLY_FANOUT') != '1' or os.environ.get('TC_TERM_LIVE_REFERENCE')):
            raise ValueError('TC_TERM_ARRIVAL needs early fixed-layout fanout, no input gap probes, identity-bearing '
                             'replies (TC_TERM_REPLY_FORMAT 0, 1 or 3) and no precomputed execution reference')
        arrival_out = gpu.alloc(8 * 32)
        # Mode bits: 1 arrival placement; 2 the leader makes each range's root at its ingress
        # (TC_TERM_ARRIVAL_ROOT=ingress, docs section 10); 4 close at readiness (TC_TERM_ARRIVAL_CLOSE=1, stage B).
        arrival_mode = 1
        if os.environ.get('TC_TERM_ARRIVAL_ROOT', 'verify') == 'ingress':
            arrival_mode |= 2
        elif os.environ.get('TC_TERM_ARRIVAL_ROOT', 'verify') != 'verify':
            raise ValueError('TC_TERM_ARRIVAL_ROOT is ingress or verify')
        if os.environ.get('TC_TERM_ARRIVAL_CLOSE', '0') == '1':
            arrival_mode |= 4
        if arrival_close and not os.environ.get('TC_TERM_ARRIVAL_ROOT') == 'ingress':
            raise ValueError('TC_TERM_ARRIVAL_CLOSE needs TC_TERM_ARRIVAL_ROOT=ingress')
        if funded.arrival_mixed:
            if arrival_mode != 7:
                raise ValueError('mixed arrival requires ingress roots and close at readiness')
            arrival_mode |= 8
        gpu.run('tc_term_arrival_mode', U32(arrival_mode), arrival_out)
        bound = (U64 * 2)()
        gpu.read(bound, arrival_out, ctypes.sizeof(bound))
        if list(bound) != [0, 1]:
            raise RuntimeError('TC_TERM_ARRIVAL failed to bind (is the ordering cubin built with TC_CB_TERM_ARRIVAL=1?)')
        if role == 0 and arrival_close and funded.arrival_mixed:
            # The bounded wait of the mixed close (docs/runtime.md): the open range closes once its first request has
            # waited this long, queued datagrams or not
            # (always with an empty flight window). 0 turns it off (the close before: only with nothing queued).
            wait_ns, wait_rows = close_wait()
            gpu.run('tc_term_arrival_close_wait', U64(wait_ns), U32(wait_rows), arrival_out)
            taken = (U64 * 1)()
            gpu.read(taken, arrival_out, ctypes.sizeof(taken))
            if taken[0] not in (0, 2):  # 2: a build whose mixed close never waits on the queue
                raise RuntimeError('the leader GPU refused the range close wait (TC_TERM_RANGE_CLOSE_WAIT_US)')
        if arrival_close and not service:
            gpu.run('tc_term_arrival_end', U64(stream_end))
        elif edge_open and role == 0:
            gpu.run('tc_term_arrival_end', U64(2**64 - 1))  # arrival::OPEN_END, before tc_term_edge_config
        forge = os.environ.get('TC_TERM_TEST_ARRIVAL_FORGE')  # TEST ONLY: "range:role", a tampered body copy
        if forge and role == int(forge.split(':')[1]):
            gpu.run('tc_term_arrival_forge', U32(int(forge.split(':')[0])))
    # TEST ONLY: "range:from:mask", a lying follower. Armed after init: the kernel refuses an endpoint
    # whose role is not yet set (section 11: before, it was armed before init and silently refused).
    forge = os.environ.get('TC_TERM_TEST_FORGE_CERT') if recovery_out is not None else None
    if forge:
        forged_range, forger, forged_mask = map(int, forge.split(':'))
        if role == forger:
            gpu.run('tc_term_recovery_forge_certificate', U32(forged_range), U32(forged_mask))
    if funded and funded.mapped_echoes:
        funded.start_mapped_echoes()
    if trace_prepare:
        gpu.run('tc_term_stream_trace_enable')
    if local_certificates:
        gpu.run('tc_term_stream_local_certificates')
    if inline_certificate_check:
        gpu.run('tc_term_stream_inline_certificate_check')
    if overlap_prepare_wal:
        gpu.run('tc_term_stream_overlap_prepare_wal')
    flight = U32(8)
    requested_flight = int(os.environ['TC_TERM_TEST_FLIGHT'])
    if requested_flight not in (8, 11):
        raise ValueError('select one of the two tested flight counts')
    gpu.run('tc_term_stream_flight_limit', U32(requested_flight))
    try:
        gpu.run('tc_term_stream_flight', scratch)
    except RuntimeError as exc:
        if str(exc) != 'cuModuleGetFunction: CUDA error 500':
            raise
    else:
        gpu.read(ctypes.byref(flight), scratch, ctypes.sizeof(flight))
    if flight.value != requested_flight:
        raise RuntimeError('GPU declined the requested flight capacity')
    if funded and funded.api_source is not None:
        gpu.run('tc_term_funded_api_mode', funded.api_source)
        if funded.leader_archive_drafts or funded.nodisk_draft_select:
            gpu.run('tc_term_funded_leader_archive_drafts')
        if funded.api_timing:
            gpu.run('tc_term_funded_api_timing')
        if os.environ.get('TC_TERM_API_EARLY_FANOUT') == '1':
            gpu.run('tc_term_funded_api_early_fanout', threads=256, blocks=8)
            body_lookahead = int(os.environ.get('TC_TERM_API_BODY_LOOKAHEAD', '0'))
            if not 0 <= body_lookahead <= 16 - flight.value:
                raise ValueError('API body lookahead must fit the native body store')
            if body_lookahead:
                gpu.run('tc_term_funded_api_body_lookahead', U32(body_lookahead))
        if cooperative_tx and os.environ.get('TC_TERM_API_WARP_RESPONSES') == '1':
            gpu.run('tc_term_funded_api_warp_responses')
    if funded and os.environ.get('TC_TERM_LIVE_SINK'):
        from cb_live_term_gpu import optional_listener
        funded = optional_listener(funded, args, gpu, store)
        if hasattr(funded, 'stop_export'):
            args.service_live = funded       # service_stop_export
            if hasattr(funded, 'close_checkpoints'):
                cleanup.callback(funded.close_checkpoints, True)   # the checkpointer polls a mapped word
    if commit_body_bypass:
        gpu.run('tc_term_stream_commit_body_bypass')
    if speculative_commit_mailbox:
        gpu.run('tc_term_stream_speculative_commit_mailbox')
    ready_commit = role == 0 and os.getenv('TC_TERM_TEST_READY_COMMIT_CREDIT') == '1'
    if ready_commit:
        if nodisk or not speculative_commit_mailbox or not local_certificates:
            raise ValueError('ready commit credit requires durable bodies and staged local certificates')
        credit_stats = (U64 * 3)()
        gpu.run('tc_term_ready_commit_credit', U32(1), scratch)
        gpu.read(credit_stats, scratch, ctypes.sizeof(credit_stats))
        if list(credit_stats) != [1, 0, 0]:
            raise RuntimeError('ready commit credit could not start')
    reply_repair = bool(funded and role == 0 and funded.api_source is not None
                        and os.environ.get('TC_TERM_API_REPLY_REPAIR') == '1')
    repair_stats = (U64 * 4)() if reply_repair else None
    if reply_repair:
        bytes_needed = U64()
        gpu.run('tc_term_funded_api_repair_size', scratch)
        gpu.read(ctypes.byref(bytes_needed), scratch, ctypes.sizeof(bytes_needed))
        if not bytes_needed.value:
            raise RuntimeError('committed API reply repair storage is unavailable')
        repair_slots = int(os.environ.get('TC_TERM_API_REPAIR_SLOTS', '128'))
        ring_bytes = U64(0)
        if ring and repair_slots < 32:
            raise ValueError('the range ring needs the bounded reply repair ring (TC_TERM_API_REPAIR_SLOTS >= 32)')
        if repair_slots >= 32:
            try:
                gpu.run('tc_term_funded_api_repair_ring_size', U32(repair_slots), scratch)
                gpu.read(ctypes.byref(ring_bytes), scratch, ctypes.sizeof(ring_bytes))
            except RuntimeError as exc:
                if 'cuModuleGetFunction' not in str(exc):
                    raise
        if ring and not ring_bytes.value:
            raise RuntimeError('the range ring needs the bounded reply repair ring (tc_term_funded_api_repair_ring_size)')
        # The range ring always takes the bounded repair ring: the card refuses the whole-term store then, and
        # keeps repair state per repair slot, so a reply stays repairable after its range slot is reused.
        if ring_bytes.value and (ring or ring_bytes.value < bytes_needed.value):
            repair_memory = gpu.alloc(ring_bytes.value)
            gpu.run('tc_term_funded_api_repair_ring_attach', repair_memory,
                    ring_bytes, U32(repair_slots), scratch)
            attached = U64()
            gpu.read(ctypes.byref(attached), scratch, ctypes.sizeof(attached))
            if attached.value != 1:
                raise RuntimeError('ordering refused bounded API reply repair ring')
            if getattr(funded, 'public_archive', None):
                funded.public_archive.attach_repair(repair_memory, repair_slots, ring_bytes.value)
        else:
            repair_memory = gpu.alloc(bytes_needed.value)
            gpu.run('tc_term_funded_api_repair_attach', repair_memory, bytes_needed)
            if getattr(funded, 'public_archive', None):
                funded.public_archive.attach_repair(repair_memory, 0, bytes_needed.value)

    def vote_file(sequence):
        return store / f'vote-{sequence:04}'

    def read_vote(sequence):
        return vote_file(sequence).read_bytes()

    def store_vote(sequence, record):
        return stored_footer(vote_file(sequence), record)

    packed_vote_log = bool(funded and role < 4 and os.environ.get('TC_TERM_FUNDED_PACKED_VOTE_WAL') == '1')
    if packed_vote_log:
        from cb_term_funded_stream_gpu import FixedVoteLog

        vote_sync = int(os.environ.get('TC_TERM_VOTE_SYNC', '0'))
        if vote_sync not in (0,1,2):
            raise ValueError('unsupported per-record durability mode')
        votes = FixedVoteLog(store, 2*n, vote_sync, ring=bool(ring))
        cleanup.callback(votes.close)
        read_vote, store_vote = votes.read, votes.write
    elif ring and role < 4:
        raise ValueError('the range ring keeps votes in the fixed vote file (TC_TERM_FUNDED_PACKED_VOTE_WAL=1)')
    elif funded and funded.prepared_paths:
        from cb_term_funded_stream_gpu import prepare_archive_paths, persist_record

        prepare_archive_paths(store, (vote_file(seq).name for seq in range(1, 2*n+1)))

        def store_vote(sequence, record):
            actual = persist_record(vote_file(sequence), record, prepared=True)
            if actual != record:
                raise RuntimeError('opaque durable data mismatch')
            return actual[-32:]
    if funded and role == 4 and os.environ.get('TC_TERM_LIVE_RECEIPT_CLIENT'):
        from cb_live_term_receipts import optional_receipts
        funded = optional_receipts(funded, args, gpu, store)
    if funded and os.environ.get('TC_TERM_LIVE_WITNESS_BULK') == '1':
        gpu.run('tc_term_receipt_witness_lane')
    if funded and os.environ.get('TC_TERM_LIVE_WITNESS_SHARD') == '1':
        gpu.run('tc_term_receipt_witness_shard')
    if funded and os.environ.get('TC_TERM_LIVE_WITNESS_HEADER_ID') == '1':
        if os.environ.get('TC_TERM_LIVE_WITNESS_BULK') != '1':
            raise ValueError('witness header IDs need the separate witness lane')
        gpu.run('tc_term_receipt_witness_header_id')
    receipt_complete = getattr(funded, 'receipt_complete', lambda: True)
    release = None
    if funded and role == 0 and funded.api_source is None and os.environ.get('TC_TERM_LIVE_OFFER_STAMPS') == '1':
        release = gpu.alloc(8 * ends[-1])
        gpu.clear(release, 0, 8 * ends[-1])
        gpu.run('tc_term_receipt_offer_attach', release, U64(ends[-1]))
    if cooperative_tx:
        gpu.run('tc_term_funded_tx_mode', U32(tx_budget))
        if tx_peer_run > 1:
            gpu.run('tc_term_funded_tx_peer_run', U32(tx_peer_run))
    if coalesced_rx:
        gpu.run('tc_term_funded_rx_mode', U32(1))
    if trace_body_receive:
        if not coalesced_rx:
            raise ValueError('funded body receive tracing and warps need coalesced RX')
        gpu.run('tc_term_funded_body_rx_mode', U32(warp_body_receive))
    mixed_native_status = None
    if funded and funded.mixed_raw_width and 0 < role < 4:
        mixed_native_status = (U64 * 4)()
        gpu.run('tc_term_mixed_raw_rx', U32(funded.mixed_raw_width), scratch)
        gpu.read(mixed_native_status, scratch, ctypes.sizeof(mixed_native_status))
        if mixed_native_status[0] != funded.mixed_raw_width:
            raise RuntimeError('GPU declined mixed raw native wave receive')
    scalar_rx_limit = int(os.getenv('TC_TERM_TEST_SCALAR_RX_SLICE', '0')) if warp_body_receive else 0
    if scalar_rx_limit:
        if not 1 <= scalar_rx_limit <= 1024:
            raise ValueError('scalar receive slice must be between 1 and 1024 packets')
        gpu.run('tc_term_funded_body_rx_scalar_limit', U32(scalar_rx_limit))
    packed_cache_bytes = U64()
    if packed_body_fanout:
        if not coalesced_rx or (role == 0 and (not cooperative_tx or funded.api_source is None
                                             or os.environ.get('TC_TERM_API_EARLY_FANOUT') != '1')):
            raise ValueError('packed fanout needs coalesced RX and cooperative early API fanout')
        gpu.run('tc_term_funded_packed_fanout')
    if role < 4 and os.getenv('TC_TERM_TEST_MIXED_INTERIOR') == '1':
        if not packed_body_fanout or (role == 0 and os.getenv('TC_TERM_TEST_NATIVE_TX_WAVES') != '1'):
            raise ValueError('mixed-interior transport requires packed fanout and native TX waves')
        gpu.run('tc_term_funded_mixed_interior')
    duplicate_bypass=0 < role < 4 and os.getenv('TC_TERM_TEST_PACKED_DUPLICATE_BYPASS')=='1'
    if duplicate_bypass:
        if not packed_body_fanout:
            raise ValueError('packed duplicate bypass requires packed body receive')
        gpu.run('tc_term_funded_packed_duplicate_mode', U32(1), scratch)
    if packed_pad_tx:
        gpu.run('tc_term_funded_packed_pad_tx')
    if packed_tx_cache:
        gpu.run('tc_term_funded_packed_tx_cache_size', scratch)
        gpu.read(ctypes.byref(packed_cache_bytes), scratch, ctypes.sizeof(packed_cache_bytes))
        if packed_cache_bytes.value:
            cache = gpu.alloc(packed_cache_bytes.value)
            gpu.run('tc_term_funded_packed_tx_cache_attach', cache, packed_cache_bytes)
        else:
            tx_wave = 0  # Every body in this stream uses native fragments.
    if tx_wave:
        if not (cooperative_tx and packed_tx_cache and packed_body_fanout and 8 <= tx_wave <= 32):
            raise ValueError('packed TX wave requires the checked transmit cache and 8–32 pairs')
        gpu.run('tc_term_funded_tx_wave', U32(tx_wave))
        if os.environ.get('TC_TERM_TX_SHARE_PAYLOAD') == '1':
            gpu.run('tc_term_funded_tx_shared_payload')
        if os.environ.get('TC_TERM_TX_WIRE_REFS') == '1':
            gpu.run('tc_term_funded_tx_wire_refs')
    native_waves = cooperative_tx and os.getenv('TC_TERM_TEST_NATIVE_TX_WAVES') == '1'
    if native_waves:
        gpu.run('tc_term_funded_native_tx_wave')
    if funded and funded.interior and role < 4:
        interior_status=(U64*11)()
        gpu.run('tc_term_arrival_interior', U32(1), scratch)
        gpu.read(interior_status, scratch, ctypes.sizeof(interior_status))
        if interior_status[0] != 1:
            raise RuntimeError('GPU declined mixed arrival interior codec')
    if packed_rx_vector:
        if not warp_body_receive:
            raise ValueError('vector packed receive needs cooperative body receive')
        gpu.run('tc_term_funded_packed_rx_vector')
    if funded and funded.tap1_rx:
        if not packed_rx_vector:
            raise ValueError('TAP1 deferred RX requires the validated vector packed receiver')
        gpu.run('tc_term_tap1_rx_attach',U64(0),U64(0),scratch)
        selection=(U64*2)()
        gpu.read(selection,scratch,16)
        if not selection[0] or selection[1]:
            raise RuntimeError('invalid TAP1 pool requirement')
        funded.tap1_storage=gpu.alloc(selection[0])
        gpu.run('tc_term_tap1_rx_attach',funded.tap1_storage,U64(selection[0]),scratch)
        gpu.read(selection,scratch,16)
        if selection[1]!=1:
            raise RuntimeError('TAP1 packed receive declined the supplied pool')
    external_api = bool(funded and funded.api_source is not None)
    if external_api and os.getenv('TC_TERM_TEST_COMPACT_GROUPS') == '1':
        gpu.run('tc_term_funded_api_compact_groups', threads=128)
    warp_api_receive = external_api and os.environ.get('TC_TERM_API_WARP_RECEIVE') == '1'
    if external_api:
        response_format = reply_format()
        if not 0 <= response_format <= 3:  # 3: identity-prefixed rows (arrival sequencing, section 14)
            raise ValueError('response format must be between 0 and 3')
        if response_format:
            gpu.run('tc_term_funded_api_compact_results', U32(response_format))
    grid_rx = external_api and os.environ.get('TC_TERM_API_GRID_RX') == '1'
    gap_retry_ns = int(os.environ.get('TC_TERM_API_INPUT_GAP_NS', '0')) if external_api else 0
    if gap_retry_ns and (not grid_rx or os.getenv('TC_TERM_API_EARLY_FANOUT') != '1'
                         or os.getenv('TC_TERM_API_WARP_RESPONSES') != '1'
                         or not 1000000 <= gap_retry_ns < 2**63):
        raise ValueError('input repair requires early fixed-layout fanout, grid RX, cooperative responses and at least 1 ms')
    grant_forward = role == 0 and os.getenv('TC_TERM_EDGE_GRANT_FORWARD') == '1'
    if grant_forward:
        if not (grid_rx and arrival and os.environ.get('TC_TERM_EDGE_SIGNATURE') == '1'
                and os.environ.get('TC_TERM_VERIFY_FIRST_ON_REPLAY') == '5'):
            raise ValueError('direct session grants require checked card-ordered grid intake')
        grant_forward_stats = (U64 * 2)()
        grant_forward_ptr = gpu.alloc(ctypes.sizeof(grant_forward_stats))
        gpu.run('tc_term_edge_grant_forward', U32(1), grant_forward_ptr)
        gpu.read(grant_forward_stats, grant_forward_ptr, ctypes.sizeof(grant_forward_stats))
        if grant_forward_stats[0] != 1:
            raise ValueError('edge GRANT forwarding failed to enable')
    if grid_rx and not warp_api_receive:
        raise ValueError('grid API receive requires the ordered scalar fallback')
    if warp_api_receive:
        if not (cooperative_tx and coalesced_rx):
            raise ValueError('warp API receive needs the cooperative leader pump and coalesced RX')
        gpu.run('tc_term_funded_api_warp_receive')
        if os.environ.get('TC_TERM_API_WARP_DUPLICATES') == '1':
            gpu.run('tc_term_funded_api_warp_duplicates')
        if grid_rx:
            gpu.run('tc_term_funded_api_grid_rx_enable')
            if os.getenv('TC_TERM_TEST_MIXED_API_GRID_RX') == '1':
                if not funded.arrival_mixed:
                    raise ValueError('mixed API grid receive requires native mixed arrival')
                mixed_api_grid = U64()
                gpu.run('tc_term_funded_api_mixed_grid', U32(1), scratch)
                gpu.read(ctypes.byref(mixed_api_grid), scratch, ctypes.sizeof(mixed_api_grid))
                if mixed_api_grid.value != 1:
                    raise RuntimeError('GPU declined mixed API grid receive')
            if os.getenv('TC_TERM_TEST_PEER_CREDIT_DRAIN') == '1':
                if os.getenv('TC_TERM_TEST_WINDOW_CREDIT') != '1':
                    raise ValueError('peer-credit draining requires window credit')
                gpu.run('tc_term_funded_api_credit_drain', U32(1), scratch)
            if gap_retry_ns:
                gpu.run('tc_term_funded_api_gap_config', U64(gap_retry_ns))
            if os.environ.get('TC_TERM_SEPARATE_REPAIR_RX') == '1':
                gpu.run('tc_term_funded_separate_repair_rx', U32(1), scratch)
        if os.getenv('TC_TERM_TEST_PACK_INGRESS') == '1' and packed_cache_bytes.value:
            gpu.run('tc_term_funded_pack_ingress_tiles', threads=128)
    if role == 0 and os.environ.get('TC_TERM_MIXED_RETAIN_HEAD') == '1':
        if not (funded and funded.arrival_mixed and grid_rx and os.environ.get('TC_TERM_SEPARATE_REPAIR_RX') == '1'):
            raise ValueError('mixed byte-boundary retention requires the GPU receive lease and separate repair ring')
        hold_status = gpu.alloc(48)
        gpu.run('tc_term_mixed_retain_head', U32(1), hold_status)
        bound = (U64 * 6)()
        gpu.read(bound, hold_status, ctypes.sizeof(bound))
        if bound[0] != 1:
            raise RuntimeError('GPU declined mixed byte-boundary retention')
    if role < 4 and not funded:
        raw = (ctypes.c_ubyte * 16384)()
        gpu.run('tc_term_stream_archive', archive)
        gpu.read(raw, archive, len(raw))
        size, = struct.unpack_from('<I', raw)
        assert 32 < size <= len(raw)-4
        push(gpu, scratch, stored_footer(store / 'bodies', bytes(raw[4:4+size])))
        gpu.run('tc_term_stream_archive_ack', scratch)
    clock = None
    clock_image = os.environ.get('TC_TERM_LIVE_CLOCK_CUBIN')
    off_leader = role in (0, 4) and int(os.environ.get('TC_TERM_LIVE_CLIENT_DEVICE', '0'))
    api_clock = clock_image and funded and funded.api_source is not None
    if off_leader or api_clock or (trace_prepare and clock_image):
        from cb_live_term_clocks import Clock
        clock = Clock(gpu, clock_image)
        clock_begin = clock.capture()
    child = None
    schedule_detached = role==0 and os.environ.get('TC_TERM_TEST_BULK_RING')=='1'
    ahead_interior=int(os.getenv('TC_TERM_TEST_AHEAD_INTERIOR_TX','0')) if role==0 else 0
    split_stripe=role==0 and os.getenv('TC_TERM_TEST_NATIVE_STRIPE_SPLIT')=='1'
    if split_stripe and not ahead_interior:
        raise ValueError('native stripe split needs mixed-interior staging')
    stage_code_bytes=stage_payload_bytes=0
    if ahead_interior:
        if ahead_interior not in (1,2) or not (native_waves and grid_rx and schedule_detached) or arrival:
            raise ValueError('ahead interior staging needs native waves, static original-order bodies and detached grid TX')
        if os.getenv('TC_TERM_TEST_MIXED_INTERIOR')!='1':
            raise ValueError('ahead interior staging needs mixed interior transport')
        gpu.run('tc_term_interior_stage_size',U32(ahead_interior),scratch)
        sizes=(U64*2)()
        gpu.read(sizes,scratch,ctypes.sizeof(sizes))
        stage_code_bytes,stage_payload_bytes=sizes
        if stage_code_bytes:
            stage_codes=gpu.alloc(stage_code_bytes)
            gpu.clear(stage_codes,0,stage_code_bytes)
            stage_bytes=gpu.alloc(stage_payload_bytes) if stage_payload_bytes else U64(0)
            stage_options=ahead_interior | (4 if split_stripe else 0)
            gpu.run('tc_term_interior_stage_attach',U32(stage_options),stage_codes,stage_bytes,scratch)
            configured=U64()
            gpu.read(ctypes.byref(configured),scratch,ctypes.sizeof(configured))
            if configured.value!=stage_options:
                raise RuntimeError('GPU refused the interior staging buffers')
    if schedule_detached:
        from bridge.udp_bridge_lib import Bridge
        if not (grid_rx and cooperative_tx and bridge.config.out_mode==2):
            raise ValueError('detached bulk needs the grid receiver, cooperative TX and hybrid TX ring')
        child=cleanup.enter_context(Bridge(args.bridge,gpu.context,[0,0],bind='127.0.0.1',
                                              out_mode=2,out_capacity=bridge.attach.out_capacity,in_capacity=2))
        ctypes.memmove(child.attach.peers,bridge.attach.peers,ctypes.sizeof(bridge.attach.peers))
        bulk_link=gpu.alloc(len(link))
        push(gpu,bulk_link,child.attach_bytes())
        gpu.run('tc_term_bulk_attach',bulk_link)
        if funded.mixed_bulk:
            selected=(U64*4)()
            gpu.run('tc_term_mixed_bulk_stats',scratch)
            gpu.read(selected,scratch,ctypes.sizeof(selected))
            if selected[0]!=1:
                raise RuntimeError('GPU declined mixed sealed bulk attachment')
    window_credit = bool(role < 4 and os.getenv('TC_TERM_TEST_WINDOW_CREDIT') == '1')
    if window_credit:
        credit_mask=int(os.getenv('TC_TERM_TEST_WINDOW_CREDIT_MASK','14'))
        gpu.run('tc_term_window_credit_select',U32(credit_mask))
    # Credit sized from what each follower's sockets hold (its
    # bridge measured it; the follower's card advertises it), and the leader's card spreading each
    # follower's body datagrams over that follower's stripe ports.
    capacity_credit = window_credit and os.getenv('TC_TERM_CAPACITY_CREDIT') == '1'
    rx_capacity = None
    if capacity_credit:
        if role == 0:
            gpu.run('tc_term_window_capacity', U64(1), U32(0))
        elif credit_mask & (1 << role):
            rx_capacity = bridge.rx_capacity(1)
            if not rx_capacity['datagrams']:
                raise RuntimeError(f'bridge could not measure its receive capacity: {rx_capacity}')
            gpu.run('tc_term_window_capacity', U64(rx_capacity['datagrams']), U32(1 if packed_body_fanout else 0))
    if role == 0 and funded and int(os.getenv('TC_TERM_BRIDGE_RX_STRIPES', '1')) > 1:
        for peer in range(1, 4):
            if remote:  # the ports the leader sends each stripe to (its host's published ports)
                ports = run_link.roster.stripes(0, peer)
            else:
                ports = json.loads((directory / f'public-{peer}.json').read_text()).get('body_stripes', [])
            if len(ports) > 1:
                table = gpu.alloc(2 * len(ports))
                push(gpu, table, b''.join(struct.pack('>H', port) for port in ports))
                gpu.run('tc_term_body_stripes', U32(peer), U32(len(ports)), table)
    cohort_mask = 0
    if role == 0 and os.getenv('TC_TERM_TEST_BULK_COHORT') == '1':
        if not (child and window_credit):
            raise ValueError('bulk cohorts require the detached credited sender')
        gpu.run('tc_term_bulk_cohort_select',scratch)
        mask=U64()
        gpu.read(ctypes.byref(mask),scratch,ctypes.sizeof(mask))
        if not 0 < mask.value < 14:
            raise RuntimeError('GPU found no proper follower quorum for bulk cohorts')
        cohort_mask=mask.value
    word_mode = os.getenv('TC_TERM_WORD_CONTINUATION') if role < 4 else None
    word_trace=int(os.environ.get('TC_TERM_WORD_TRACE_RANGE','811'))
    if word_mode is not None:
        assert 0 <= word_trace and word_trace + 1 < n
        gpu.run('tc_term_word_repair_setup',U32(int(word_mode)),U32(word_trace))
    mixed_prefix = int(os.getenv('TC_TERM_MIXED_GRID_PREFIX', '0')) if role == 0 else 0
    if mixed_prefix:
        if mixed_prefix not in (1, 2) or not (funded and funded.arrival_mixed and grid_rx and
                os.getenv('TC_TERM_TEST_MIXED_API_GRID_RX') == '1' and
                os.getenv('TC_TERM_SEPARATE_REPAIR_RX') == '1'):
            raise ValueError('mixed grid prefix needs arrival grid and separate peer repair ring')
        checked = U64()
        gpu.run('tc_term_mixed_grid_prefix_mode', U32(mixed_prefix), scratch)
        gpu.read(ctypes.byref(checked), scratch, ctypes.sizeof(checked))
        if checked.value != mixed_prefix:
            raise RuntimeError('GPU declined mixed grid prefix')
    mixed_extent = bool(funded and role < 4 and os.getenv('TC_TERM_MIXED_EXTENT_REPAIR') == '1')
    if mixed_extent:
        if not (funded.mixed_bulk and funded.arrival_mixed and not funded.selective_repair and
                word_mode in (None, '0')):
            raise ValueError('mixed extent hints require detached mixed arrival and the ordinary repair owner')
        gpu.run('tc_term_mixed_extent_repair',U32(1),scratch)
        enabled=U64()
        gpu.read(ctypes.byref(enabled),scratch,8)
        if enabled.value != 1:
            raise RuntimeError('mixed extent repair was not enabled on this validator')
    sparse_rewant=bool(funded and 0<role<4 and os.getenv('TC_TERM_TEST_SPARSE_REWANT')=='1')
    if sparse_rewant:
        gpu.run('tc_term_funded_sparse_rewant',U32(1),scratch)
        configured=U64()
        gpu.read(ctypes.byref(configured),scratch,ctypes.sizeof(configured))
        if configured.value!=1:
            raise ValueError('sparse re-WANT needs adjacent selective repair')
    repair_mode = int(os.environ.get('TC_TERM_MEMO_EARLY_WANT', '0'))
    repair_mask = int(os.environ.get('TC_TERM_MEMO_EARLY_WANT_MASK', '0'))
    repaired_here = funded and 0 < role < 4 and bool(repair_mask & (1 << role))
    if repaired_here:
        repair_counts = (U64 * 3)()
        gpu.run('tc_term_memo_early_want', U32(repair_mode), scratch)
        gpu.read(repair_counts, scratch, ctypes.sizeof(repair_counts))
        assert repair_counts[0] == repair_mode
    reply_bridge = None
    if role == 0 and funded and funded.api_source is not None and os.getenv('TC_TERM_TEST_DETACHED_REPLY') == '1':
        from bridge.udp_bridge_lib import Bridge
        # API replies go directly to the client, never through bulk pacing or follower Turbine relay.
        saved_env = {k: os.environ.pop(k, None) for k in
                     ('TC_BRIDGE_RELAY_MODE', 'TC_BRIDGE_TX_PER_PEER', 'TC_BRIDGE_TX_PACE_MBPS')}
        try:
            reply_bridge = cleanup.enter_context(Bridge(args.bridge, gpu.context, [0, 0], bind='127.0.0.1',
                out_mode=bridge.config.out_mode, out_capacity=bridge.attach.out_capacity, in_capacity=2))
        finally:
            for k, v in saved_env.items():
                if v is not None:
                    os.environ[k] = v
        ctypes.memmove(reply_bridge.attach.peers, bridge.attach.peers, ctypes.sizeof(bridge.attach.peers))
        reply_link = gpu.alloc(len(link))
        push(gpu, reply_link, reply_bridge.attach_bytes())
        enabled = U32()
        gpu.run('tc_term_funded_api_detach_reply', reply_link, scratch)
        gpu.read(ctypes.byref(enabled), scratch, 4)
        if enabled.value != 1:
            raise RuntimeError('GPU declined dedicated reply output')
    impairment = os.getenv('TC_TERM_TEST_LEADER_BODY_IMPAIRMENT') if role == 0 else None
    if impairment:
        if child is None:
            raise ValueError('leader body impairment requires detached bulk output')
        child.impair(impairment)
    frag_trace = frag_trace_attach(gpu, role)  # TC_TERM_FRAG_TRACE=1 (diagnostic)
    bridge.start()
    if reply_bridge:
        launch_reply = reply_bridge.lib.tc_bridge_start_bulk_child
        launch_reply.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        launch_reply.restype = ctypes.c_int
        if launch_reply(bridge.handle, reply_bridge.handle) != 0:
            raise RuntimeError(reply_bridge.lib.tc_bridge_last_error().decode())
        reply_bridge.started = True
        assert reply_bridge.port(1) == bridge.port(1)
    if child:
        launch_child=child.lib.tc_bridge_start_bulk_child
        launch_child.argtypes=[ctypes.c_void_p,ctypes.c_void_p]
        launch_child.restype=ctypes.c_int
        if launch_child(bridge.handle,child.handle)!=0:
            raise RuntimeError(child.lib.tc_bridge_last_error().decode())
        child.started=True
        assert child.port(1)==bridge.port(1)
        # TEST (TC_TERM_TEST_PIN_FIRST_UNSENT=PIN[,KEEP]): hold the leader's first_unsent at range PIN, as a range
        # that never reads complete does; KEEP=1 keeps the rule before (the cursor stays on PIN after the ring
        # retires it). The ring's stall reproduction (the whole-chain stall).
        pin = os.getenv('TC_TERM_TEST_PIN_FIRST_UNSENT')
        if pin:
            parts = [int(x) for x in pin.split(',')]
            gpu.run('tc_term_test_pin_first_unsent', U32(parts[0]), U32(parts[1] if len(parts) > 1 else 0))
    if edge and role == 0:
        gpu.run('tc_term_edge_config', U32(1), edge_status)
        enabled = U64()
        gpu.read(ctypes.byref(enabled), edge_status, 8)
        if enabled.value != 1:
            raise RuntimeError('leader GPU did not enable pre-order signature admission')
        if reliable_denial:
            mode = 2 if os.getenv('TC_TERM_EDGE_TEST_DROP_ONE') == '1' else 1
            gpu.run('tc_term_edge_delivery_config', U32(mode), edge_status)
            gpu.read(ctypes.byref(enabled), edge_status, 8)
            if enabled.value != 1:
                raise RuntimeError('leader GPU did not enable retained edge denial delivery')
    ready_after_init = os.getenv('TC_TERM_TEST_READY_AFTER_INIT') == '1'

    def mark_ready():
        run_link.ready(deadline)
        return time.monotonic_ns()

    host_ready_ns = 0 if ready_after_init else mark_ready()
    owner = gpu.stream(high_priority=order_priority)
    verifier = gpu.stream(high_priority=order_priority)
    reply_priority = os.environ.get('TC_TERM_TEST_REPLY_STREAM_HIGH_PRIORITY') == '1'
    reply_stream = gpu.stream(high_priority=reply_priority) if reply_bridge else None
    wake_interval_ns = 1000 * int(os.getenv('TC_TERM_TEST_DETACHED_WAKE_US', '0')) if reply_stream else 0
    if wake_interval_ns and (not 0 < wake_interval_ns <= 4_000_000 or not funded.notice_address):
        raise ValueError('detached reply wake needs a mapped leader notice and a bounded recheck')
    last_reply_launch = 0
    produced_wake = role == 0 and os.getenv('TC_TERM_TEST_API_PRODUCED_WAKE') == '1'
    if produced_wake and not (wake_interval_ns and getattr(funded, 'api_produced_wake', False)):
        raise ValueError('API produced wake requires the mapped sink and detached reply worker')
    reply_slots = (0, 8, 16, 24, 32, 40) if produced_wake else (0, 8, 16, 24, 32)
    reply_notice = (0,) * len(reply_slots)
    reply_produced_launches = 0
    last_produced_launch = 0
    sampled_reply_notice = reply_notice

    def reply_activity():
        nonlocal sampled_reply_notice
        sampled_reply_notice = tuple(funded.notice_words[i] for i in reply_slots)
        return sampled_reply_notice

    def record_reply_launch():
        nonlocal last_produced_launch, reply_produced_launches
        if produced_wake and sampled_reply_notice[-1] != last_produced_launch:
            last_produced_launch = sampled_reply_notice[-1]
            reply_produced_launches += 1
    reply_signal_launches = reply_recheck_launches = 0
    reply_worker = None
    threaded_reply = bool(role == 0 and os.getenv('TC_TERM_TEST_REPLY_LAUNCH_WORKER') == '1')
    if threaded_reply and not wake_interval_ns:
        raise ValueError('the independent reply launcher needs mapped GPU notices')
    if reply_stream:
        cleanup.callback(gpu.stream_sync, reply_stream)
    bulk_priority = os.getenv('TC_TERM_TEST_BULK_STREAM_HIGH_PRIORITY', '0') == '1'
    bulk_stream = gpu.stream(high_priority=bulk_priority) if child else None
    if child:
        cleanup.callback(gpu.stream_sync,bulk_stream)
    input_stream = gpu.stream(high_priority=order_priority) if grid_rx else None
    extra = 18 + 3*n
    words = extra + 20
    metrics = gpu.alloc(words*8)
    result = (U64 * words)()
    if arrival_close and not compact_poll:
        raise ValueError('TC_TERM_ARRIVAL_CLOSE reads the ranges in use from the compact progress poll')
    progress = (U64 * 19)() if compact_poll else result  # word 18: ranges in use (stage B)
    raw_type = ctypes.c_ubyte * 4096
    raw = raw_type()
    snapshot_progress = graph_order and compact_poll
    progress_host = None
    if snapshot_progress:
        progress_host = ctypes.c_void_p()
        alloc_host = gpu.api('cuMemAllocHost_v2', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
        alloc_host(ctypes.byref(progress_host), ctypes.sizeof(progress))
        progress = (U64 * 19).from_address(progress_host.value)
        copy_progress = gpu.api('cuMemcpyDtoHAsync_v2', ctypes.c_void_p, U64, ctypes.c_size_t, ctypes.c_void_p)
    if pinned_wal:
        wal_host = ctypes.c_void_p()
        alloc_host = gpu.api('cuMemAllocHost_v2', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
        alloc_host(ctypes.byref(wal_host), ctypes.sizeof(raw) + 40)
        ack_host = ctypes.c_void_p(wal_host.value + ctypes.sizeof(raw))
        raw = raw_type.from_address(wal_host.value)
        copy_wal = gpu.api('cuMemcpyDtoHAsync_v2', ctypes.c_void_p, U64, ctypes.c_size_t, ctypes.c_void_p)
        copy_ack = gpu.api('cuMemcpyHtoDAsync_v2', U64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    native=None
    native_report=None
    vote_sign_phases = vote_sign_wake = 0
    vote_sign_worker = None
    vote_sign_stream = None
    native_mask=int(os.environ.get('TC_NATIVE_WAL_MASK','0'))
    if role<4 and nodisk:
        # Every validator, the leader included: the card records, acknowledges and signs in one turn.
        from native_vote import NodiskVoteRing
        if not (packed_vote_log and vote_sync==1 and ordered_rounds and vote_first and not pinned_wal):
            raise ValueError('the no-disk vote ring needs the fixed vote file and the ordered vote-first turn')
        native=NodiskVoteRing(gpu,votes,scratch)
        cleanup.callback(native.close)
        vote_sign_phases = int(os.getenv('TC_TERM_TEST_WAL_SIGN_PHASES','0'))
        vote_sign_wake = idle_sign_us = 0
        if vote_sign_phases:
            if vote_sign_phases not in (1,2,3):
                raise ValueError('invalid private WAL signature phase mask')
            gpu.run('tc_native_wal_warp_sign_enable',U32(vote_sign_phases),U32(0),scratch)
            selected = U64()
            gpu.read(ctypes.byref(selected),scratch,8)
            if selected.value != vote_sign_phases:
                raise RuntimeError('the GPU refused inline vote signing on the no-disk ring')
    elif role<4 and native_mask & (1<<role):
        from native_vote import NativeVoteWal
        if not (packed_vote_log and vote_sync==1 and async_wal and ordered_rounds and order_priority and vote_first and not pinned_wal):
            raise ValueError('native vote WAL requires RWF_DSYNC fixed slots and the ordered high-priority voter')
        native=NativeVoteWal(gpu,votes,scratch)
        cleanup.callback(native.close)
        vote_sign_phases = int(os.getenv('TC_TERM_TEST_WAL_SIGN_PHASES','0')) if role in (2,3) else 0
        vote_sign_wake = int(os.getenv('TC_TERM_TEST_WAL_SIGN_WAKE_US','0')) if role in (2,3) else 0
        idle_sign_us = int(os.getenv('TC_TERM_TEST_WAL_SIGN_IDLE_US','0')) if role in (2,3) else 0
        if idle_sign_us and not (vote_sign_wake and 2*vote_sign_wake <= idle_sign_us <= 2_000):
            raise ValueError('private sign idle rechecks must be separately bounded')
        if vote_sign_wake and not (vote_sign_phases and 0 < vote_sign_wake <= 2000):
            raise ValueError('detached vote signing needs an enabled phase and a bounded launch wake')
        if vote_sign_phases:
            if vote_sign_phases not in (1,2,3):
                raise ValueError('invalid private WAL signature phase mask')
            detached = bool(vote_sign_wake)
            gpu.run('tc_native_wal_warp_sign_enable',U32(vote_sign_phases),U32(detached),scratch)
            selected = U64()
            gpu.read(ctypes.byref(selected),scratch,8)
            if selected.value != (vote_sign_phases | (int(detached) << 8)):
                raise RuntimeError('the GPU refused private vote signing')
            if detached:
                vote_sign_stream = gpu.stream(high_priority=order_priority)
                notice = U64.from_address(native.host.value)
                def launch_private_vote():
                    gpu.launch_async(vote_sign_stream, 'tc_native_wal_detached_sign_turn', threads=32)
                vote_sign_worker = OpaqueLaunchWorker(
                    gpu, vote_sign_stream, lambda: notice.value, 0,
                    launch_private_vote, vote_sign_wake * 1000, 'gpu-private-vote-sign',
                    recheck_ns=(idle_sign_us or vote_sign_wake) * 1000)
                cleanup.callback(vote_sign_worker.close)
                cleanup.callback(gpu.stream_sync, vote_sign_stream)
                cleanup.callback(vote_sign_worker.close)
    durable = 0
    nodisk_lag_seen = 0
    amnesia = os.environ.get('TC_TERM_TEST_AMNESIA')  # TEST ONLY "role:range:fresh" (section 14 hazard test)
    amnesia_role = int(amnesia.split(':')[0]) if amnesia else -1
    if amnesia and role == amnesia_role:
        if not nodisk:
            raise ValueError('the amnesia test runs on the no-disk build')
        _, at_range, fresh = map(int, amnesia.split(':'))
        from cb_term_funded_stream_gpu import fresh_seed
        seed = fresh_seed()
        seed_device = gpu.alloc(32)
        gpu.write(seed_device, seed, 32)
        ctypes.memset(seed, 0, 32)
        gpu.run('tc_term_nodisk_test_amnesia_arm', U32(at_range), U32(fresh), seed_device, scratch)
        armed = U64()
        gpu.read(ctypes.byref(armed), scratch, 8)
        if armed.value != 1:
            raise RuntimeError('the GPU refused the amnesia test (TEST build with TC_TEST_TERM_AMNESIA?)')
    wal_pool = ThreadPoolExecutor(1) if async_wal and not native else None
    if wal_pool:
        cleanup.callback(wal_pool.shutdown)
    pending_wal = None
    last_wal_record = None
    last_footer = None      # the footer of the last vote record the card accepted (the ring's WAL audit)
    finished = False
    host_done_ns = 0
    # TC_TERM_PROGRESS_DUMP=1 (diagnostics): once a second, this endpoint's progress row (0 error, 1 published,
    # 2 seen, 3 verified prepare, 4 verified commit, 5 released, 14 transmit backlog, 15 rejected), its WAL tips,
    # the ranges in use and the sink's host counters, appended to progress-{role}.jsonl: where a stalled
    # endpoint stopped, when it never writes its result.
    # Written by HostFiles' thread, never by the loop (it only posts the line).
    progress_dump = True if os.environ.get('TC_TERM_PROGRESS_DUMP') == '1' else None
    host_files = None
    next_host_report = 0.0
    if progress_dump is not None or service or nodisk:
        host_files = HostFiles(directory, role, progress_dump is not None,
                               watch=(service_end_file, service_chain_file) if service and not remote else ())
        cleanup.callback(host_files.close)
    pump_threads = 256 if cooperative_tx or warp_body_receive else 1
    # The ring: one row a vote record would grow for as long as the term runs; the last 2R are kept.
    journal_trace = deque(maxlen=2 * n) if ring else []
    input_turns = int(os.environ.get('TC_TERM_API_GRID_LEASES', '1')) if grid_rx else 1
    input_blocks = int(os.environ.get('TC_TERM_API_GRID_BLOCKS', '12'))
    if input_turns < 1 or input_blocks < 1:
        raise ValueError('GPU input graph needs a positive launch shape')

    def enqueue_order_pump():
        if inline_archive_check:
            gpu.launch_cooperative_async(owner, 'tc_term_stream_pump_inline_ack',
                                         threads=pump_threads, blocks=4)
        else:
            gpu.launch_async(owner, 'tc_term_stream_pump', threads=pump_threads)

    # Result certificates (docs/receipts.md): after the pump, one block of four warps
    # signs this validator's next executed result and checks the votes the pump received (cb_live_term_gpu.py
    # attach_result_board; core_b_result_certificate.cuh).
    result_turn = role < 4 and getattr(funded, 'result_board', None) is not None

    def enqueue_result_turn():
        if result_turn:
            gpu.launch_async(owner, 'tc_term_result_turn', threads=128)

    nodisk_draft_in_owner = bool(funded and getattr(funded, 'nodisk_draft_select', False)
                                 and (graph_order or ordered_rounds)
                                 and not int(os.getenv('TC_TERM_TEST_EARLY_ARCHIVE_SELECTION', '0')))
    if nodisk_draft_in_owner:
        funded.enable_nodisk_draft_in_owner()

    def enqueue_order_turn(early_archive_capacity=0):
        # Queue, verify and apply in device order. The GPU chooses the work
        # in each bounded turn using the current queues and durable tokens.
        for turn in range(ordered_rounds):
            enqueue_order_pump()
            if early_archive_capacity and turn == 0:
                funded.select_drafts_in_turn(owner, early_archive_capacity)
            gpu.launch_async(owner, 'tc_term_stream_check', threads=128, blocks=8)
        enqueue_order_pump()
        enqueue_result_turn()
        if nodisk_draft_in_owner:
            funded.enqueue_nodisk_drafts(owner)
        if snapshot_progress:
            if pinned_wal:
                gpu.launch_async(owner, 'tc_term_bridge_wal', role_arg, scratch)
                copy_wal(wal_host, scratch, ctypes.sizeof(raw), owner)
            gpu.launch_async(owner, 'tc_term_stream_progress', metrics)
            copy_progress(progress_host, metrics, ctypes.sizeof(progress), owner)

    handle = ctypes.c_void_p

    def capture_graph(stream, enqueue):
        graph, executable = handle(), handle()
        # On the shared card host another market's bridge setup fences the whole context; the two take turns
        # (card_host.ThreadLocalEnviron.context_fence). A process of its own has nothing to share.
        with getattr(os.environ, 'context_fence', nullcontext)():
            gpu.api('cuStreamBeginCapture_v2', handle, U32)(stream, U32(1))
            enqueue()
            gpu.api('cuStreamEndCapture', handle, ctypes.POINTER(handle))(stream, ctypes.byref(graph))
        try:
            instantiate = gpu.api('cuGraphInstantiateWithFlags', ctypes.POINTER(handle), handle, U64)
            instantiate(ctypes.byref(executable), graph, U64(0))
        finally:
            gpu.api('cuGraphDestroy', handle)(graph)
        return executable

    ahead_proposals = bool(input_stream and os.environ.get('TC_TERM_API_AHEAD_PROPOSALS') == '1')
    if ahead_proposals:
        gpu.run('tc_term_stream_ahead_proposal_signing')

    # Arrival (docs/receipts.md): the leader's ingress roots are made
    # by three small kernels after every lease, outside the cooperative lease kernel.
    arrival_roots = bool(arrival and role == 0 and arrival_mode & 2)
    overlap_hash = role == 0 and os.getenv('TC_TEST_OVERLAP_INPUT_TILES') == '1'
    if overlap_hash:
        if not (input_turns > 1 and arrival_roots and os.getenv('TC_TERM_EDGE_SIGNATURE') == '1'
                and os.getenv('TC_TERM_ARRIVAL_MIXED') == '1'
                and os.getenv('TC_TERM_VERIFY_FIRST_ON_REPLAY') == '5'):
            raise ValueError('tile overlap requires captured mixed ingress with check-first admission')
        tile_stream = gpu.stream(high_priority=order_priority)
        create_tile_event = gpu.api('cuEventCreate', ctypes.POINTER(handle), U32)
        destroy_tile_event = gpu.api('cuEventDestroy_v2', handle)
        record_tile_event = gpu.api('cuEventRecord', handle, handle)
        wait_tile_event = gpu.api('cuStreamWaitEvent', handle, handle, U32)
        tile_events = []
        for _ in range(input_turns - 1):
            pair = []
            for _ in range(2):
                event = handle()
                create_tile_event(ctypes.byref(event), U32(2))  # CU_EVENT_DISABLE_TIMING
                cleanup.callback(destroy_tile_event, event)
                pair.append(event)
            tile_events.append(pair)
        cleanup.callback(gpu.stream_sync, tile_stream)

    def receive_one():
        gpu.launch_cooperative_async(input_stream, 'tc_term_funded_api_receive_grid',
                                     threads=pump_threads, blocks=input_blocks)

    def enqueue_input():
        receive_one()
        for turn in range(input_turns):
            more = turn + 1 < input_turns
            if arrival_roots:
                gpu.launch_async(input_stream, 'tc_term_arrival_tile_plan', threads=1)
                if overlap_hash and more:
                    # Freeze a complete native prefix, then append a younger receive
                    # while the hash stream only reads that older immutable prefix.
                    fork, join = tile_events[turn]
                    record_tile_event(fork, input_stream)
                    wait_tile_event(tile_stream, fork, U32(0))
                    gpu.launch_async(tile_stream, 'tc_term_arrival_tiles', threads=256, blocks=8)
                    record_tile_event(join, tile_stream)
                    receive_one()
                    wait_tile_event(input_stream, join, U32(0))
                else:
                    gpu.launch_async(input_stream, 'tc_term_arrival_tiles', threads=256, blocks=8)
                # A short close may replace the reverse-offset table. Both readers
                # have completed before it executes and before the plan is reused.
                gpu.launch_async(input_stream, 'tc_term_arrival_close_roots', threads=32)
            if more and not overlap_hash:
                receive_one()
        if ahead_proposals:
            gpu.launch_async(input_stream, 'tc_term_stream_prepare_proposals', threads=32, blocks=8)

        if stage_code_bytes:
            gpu.launch_async(input_stream,'tc_term_interior_stage_plan',threads=1)
            gpu.launch_async(input_stream,'tc_term_interior_stage_build',threads=128,blocks=8)

    order_exec = capture_graph(owner, enqueue_order_turn) if graph_order else None
    selection_mask = int(os.getenv('TC_TERM_TEST_EARLY_ARCHIVE_SELECTION', '0'))
    if selection_mask not in (0, 12):
        raise ValueError('early archive selection supports the two TAP1 wait-echo followers')
    archive_selection_graphs = {}
    if selection_mask & (1 << role):
        if not (graph_order and ordered_rounds and native and vote_first and funded and funded.workers and
                funded.archive_drafts and funded.tap1_rx and funded.wait_echo):
            raise ValueError('early archive selection requires the ordered TAP1 follower and native WAL')
        for capacity in range(1, funded.workers + 1):
            graph = capture_graph(owner, lambda capacity=capacity: enqueue_order_turn(capacity))
            archive_selection_graphs[capacity] = graph
            cleanup.callback(gpu.api('cuGraphExecDestroy', handle), graph)
        cleanup.callback(gpu.stream_sync, owner)
    input_exec = capture_graph(input_stream, enqueue_input) if input_turns > 1 else None
    bulk_drain_turns=int(os.getenv('TC_TERM_TEST_BULK_DRAIN_TURNS','0')) if role==0 else 0
    if bulk_drain_turns not in (0, 4, 8, 12) or (
            bulk_drain_turns and (not child or (arrival and not funded.mixed_bulk))):
        raise ValueError('bulk drain requires detached static or sealed mixed bodies and 4, 8 or 12 turns')
    span_blocks = int(os.getenv('TC_TERM_TEST_SPAN_BLOCKS', '8')) if (
        role == 0 and os.getenv('TC_TERM_MIXED_SPAN_TX') == '1') else 0
    if span_blocks not in (0, 4, 8, 16):
        raise ValueError('span sender blocks must be 4, 8 or 16')
    if span_blocks:
        if not (child and funded and funded.mixed_bulk and native_waves and bulk_drain_turns):
            raise ValueError('mixed span TX requires detached sealed mixed data, native waves and drain turns')
        gpu.run('tc_term_span_enable',scratch)
        span_enabled=U64(); gpu.read(ctypes.byref(span_enabled),scratch,8)
        if span_enabled.value!=1: raise RuntimeError('GPU declined mixed span TX')
    def enqueue_bulk():
        if span_blocks:
            for _ in range(bulk_drain_turns):
                gpu.launch_async(bulk_stream,'tc_term_span_plan',threads=256)
                gpu.launch_async(bulk_stream,'tc_term_span_qualify',threads=128,blocks=span_blocks)
                gpu.launch_async(bulk_stream,'tc_term_span_layout',threads=1)
                gpu.launch_async(bulk_stream,'tc_term_span_emit',threads=128,blocks=span_blocks)
                gpu.launch_async(bulk_stream,'tc_term_span_finish',threads=256)
        elif bulk_drain_turns:
            gpu.launch_async(bulk_stream,'tc_term_bulk_drain',U32(bulk_drain_turns),threads=256)
        else:
            for _ in range(4):
                gpu.launch_async(bulk_stream,'tc_term_bulk_turn',threads=256)
    bulk_exec=capture_graph(bulk_stream,enqueue_bulk) if child else None
    if order_exec or input_exec or bulk_exec:
        launch_graph = gpu.api('cuGraphLaunch', handle, handle)
    if bulk_exec:
        def close_bulk_graph():
            gpu.stream_sync(bulk_stream)
            gpu.api('cuGraphExecDestroy', handle)(bulk_exec)
        cleanup.callback(close_bulk_graph)

    def measure_write(sequence, record):
        started = time.monotonic_ns()
        footer = store_vote(sequence, record)
        return footer, started, time.monotonic_ns()

    write_vote = measure_write if trace_prepare else store_vote
    arm_joint = getattr(funded, 'arm_joint_worker', None)
    if arm_joint:
        arm_joint()
    arm_execution = getattr(funded, 'arm_execution_worker', None)
    stop_execution = None
    if arm_execution and arm_execution():
        stop_execution = funded.stop_execution_worker
        cleanup.callback(stop_execution)
    if threaded_reply:
        reply_kernel = ctypes.c_void_p()
        gpu.function(ctypes.byref(reply_kernel), gpu.module, b'tc_term_funded_api_detached_reply_turn')
        def launch_reply_turn():
            gpu.launch(reply_kernel, 1, 1, 1, 256, 1, 1, 0, reply_stream, None, None)
            record_reply_launch()
        reply_worker = OpaqueLaunchWorker(gpu, reply_stream, reply_activity, reply_notice,
                                          launch_reply_turn, wake_interval_ns, 'reply-cuda-launch')
        cleanup.callback(reply_worker.close)
    input_worker = None
    input_credit = None
    input_lookahead = int(os.getenv('TC_TERM_TEST_INPUT_LOOKAHEAD', '0')) if role == 0 else 0
    if input_lookahead not in (0, 1):
        raise ValueError('independent ingress lookahead supports one successor graph')
    input_worker_us = int(os.getenv('TC_TERM_TEST_INPUT_LAUNCH_WAKE_US', '0')) if role == 0 else 0
    if input_lookahead and not input_worker_us:
        raise ValueError('ingress lookahead requires the independent graph launcher')
    if input_worker_us:
        if not input_exec or not 100 <= input_worker_us <= 4000:
            raise ValueError('independent ingress launch requires a captured graph and bounded wake')
        def input_activity():
            return bridge.counters()['ring_in'][1]
        def launch_input_turn():
            launch_graph(input_exec, input_stream)
        if input_lookahead:
            input_credit = IngressGraphCredit(gpu, input_stream, cleanup)
        input_worker = OpaqueLaunchWorker(gpu, input_stream, input_activity, 0, launch_input_turn,
                                          input_worker_us * 1000, 'ingress-cuda-launch', credit=input_credit)
        cleanup.callback(input_worker.close)
    auth_worker = None
    if role == 0 and getattr(funded, 'ingress_auth_mode', None) in ('2', '3'):
        if not input_stream or not arrival_roots:
            raise ValueError('the independent signature stream requires GPU ingress-root tiles')
        auth_stream = gpu.stream()
        auth_kernel = ctypes.c_void_p()
        gpu.function(ctypes.byref(auth_kernel), gpu.module, b'tc_term_ingress_auth_worker')

        auth_blocks = int(os.getenv('TC_TERM_TEST_INGRESS_AUTH_BLOCKS', '4'))
        if not 1 <= auth_blocks <= 128:
            raise ValueError('signature workers need between one and 128 descriptor stripes')

        def launch_auth_turn():
            gpu.launch(auth_kernel, auth_blocks, 1, 1, 64, 1, 1, 0, auth_stream, None, None)

        launch_auth_turn()
        gpu.stream_sync(auth_stream)
        auth_worker = OpaqueLaunchWorker(gpu, auth_stream, lambda: bridge.counters()['ring_in'][1], 0,
                                         launch_auth_turn, 100_000, 'ingress-auth-cuda-launch')
        cleanup.callback(auth_worker.close)
    # The mapped receive ring's ingest kernel never returns on
    # its own, so it is stopped first at the end (callbacks run last-registered first): the closes
    # registered above synchronise the whole context (native_vote, mapped echoes).
    rx_mapped = hasattr(bridge, 'rx_mapped') and bridge.rx_mapped
    if rx_mapped:
        cleanup.callback(bridge.rx_ingest_stop)
    if ready_after_init:
        # Resolve the empty startup kernels before admitting any client request.
        # No synthetic order is sent to prime this path.
        if funded and role<4:
            for suffix in ('archive_drafts', 'archive_tiles', 'archive_check'):
                kernel = ctypes.c_void_p()
                name = f'tc_term_funded_{suffix}'.encode()
                gpu.function(ctypes.byref(kernel), gpu.module, name)
        host_ready_ns = mark_ready()

    # Where a validator's host loop spends its longest turns.
    # Per phase: the longest (ns) and when it began (CLOCK_MONOTONIC), and a histogram of whole
    # turns (bucket b: under 2^b us).
    loop_diag = dict(turn=[0, 0], owner_sync=[0, 0], archive=[0, 0], hist=[0] * 16)
    # Arrival section 14: where long turns go. Per phase: total ns, calls over 4 ms, and the bulk
    # (body fanout) and input graphs' launch-to-launch gaps (histogram, bucket b: under 2^b us).
    loop_phases = {name: [0, 0] for name in ('owner_sync', 'save', 'wal', 'ack', 'reply')}
    launch_gaps = dict(bulk=[0] * 16, input=[0] * 16)
    last_launch = dict(bulk=0, input=0)
    def phase(name, began):
        spent = time.monotonic_ns() - began
        loop_phases[name][0] += spent
        loop_phases[name][1] += spent > 4_000_000
        return spent
    def launched(name):
        now = time.monotonic_ns()
        if last_launch[name]:
            gap, bucket = (now - last_launch[name]) // 1000, 0
            while gap and bucket < 15:
                gap >>= 1
                bucket += 1
            launch_gaps[name][bucket] += 1
        last_launch[name] = now
    def loop_mark(name, began):
        spent = time.monotonic_ns() - began
        if spent > loop_diag[name][0]:
            loop_diag[name] = [spent, began]
        return spent
    bulk_worker = None
    # TEST (TC_TERM_TEST_BULK_HEARTBEAT=1, the leader with a detached bulk sender): every ~100 ms one line in this
    # endpoint's log, so a stall of the leader's body output explains itself without a dump: the card's bulk ring
    # (produced, the bridge's tail, bulk turns, rewinds), the bulk child bridge's counters, the bulk launches and
    # whether the bulk stream is idle, and for the oldest uncommitted ranges each follower's bulk phase and cursor
    # (tc_term_funded_stall_dump's words). Diagnostic readbacks only; off by default.
    bulk_heartbeat = None
    if role == 0 and child and os.getenv('TC_TERM_TEST_BULK_HEARTBEAT') == '1':
        bulk_heartbeat = [0.0]
        hb_vals = (U64 * 4)()
        hb_dump = (U64 * 256)()
        hb_device = gpu.alloc(8 * 1024)  # tc_term_arrival_stall_dump writes 1024 words
        def bulk_heartbeat_line(row):
            gpu.run('tc_term_bulk_stats', hb_device)
            gpu.read(hb_vals, hb_device, ctypes.sizeof(hb_vals))
            gpu.run('tc_term_funded_stall_dump', hb_device)
            gpu.read(hb_dump, hb_device, ctypes.sizeof(hb_dump))
            c = child.counters()
            span = None
            if span_blocks:
                gpu.run('tc_term_span_stats', hb_device)
                sp = (U64 * 15)()
                gpu.read(sp, hb_device, ctypes.sizeof(sp))
                span = dict(batches=sp[0], empty=sp[1], fallbacks=sp[2], tiles=sp[4], records=sp[5],
                            last_committed=sp[10], last_planned=sp[11], incomplete=sp[13], fallback_records=sp[14])
            gpu.run('tc_term_arrival_stall_dump', hb_device)
            ad = (U64 * 32)()
            gpu.read(ad, hb_device, ctypes.sizeof(ad))
            ranges = []
            for i in range(4):
                w = hb_dump[16 + 14 * i:16 + 14 * (i + 1)]
                if not w[0] and i:
                    break
                peers = [(w[12] >> 56, (w[12] >> 32) & 0xffffff), ((w[12] >> 24) & 0xff, w[12] & 0xffffff),
                         ((w[13] >> 24) & 0xff, w[13] & 0xffffff)]
                ranges.append(dict(k=w[0], phase_cursor=peers))
            print(json.dumps(dict(bulk_heartbeat=dict(
                t=round(time.time(), 3), published=row[1], prepared=row[3], committed=row[4], released=row[5],
                card=dict(produced=hb_vals[0], tail=hb_vals[1], turns=hb_vals[2], rewinds=hb_vals[3]),
                child=dict(read=c.get('out_lane1'), sent=c.get('sent'), dropped=c.get('impair_dropped'),
                           errors=c.get('send_errors')),
                launches=sum(launch_gaps['bulk']) + (1 if last_launch['bulk'] else 0),
                last_launch_ms=round((time.monotonic_ns() - last_launch['bulk']) / 1e6, 1) if last_launch['bulk'] else None,
                stream_idle=gpu.stream_idle(bulk_stream),
                worker=dict(signals=bulk_worker.signals, rechecks=bulk_worker.rechecks) if bulk_worker else None,
                span=span, rewind_floor=ad[21], first_unsent=ad[22],
                ranges=ranges))), flush=True)
    bulk_wake_us = int(os.getenv('TC_TERM_TEST_BULK_LAUNCH_WAKE_US', '0')) if role == 0 else 0
    bulk_idle_us = int(os.getenv('TC_TERM_TEST_BULK_LAUNCH_IDLE_US', str(bulk_wake_us))) if role == 0 else 0
    if not bulk_wake_us <= bulk_idle_us <= 4000 or (bulk_idle_us and not bulk_wake_us):
        raise ValueError('bulk idle recheck requires a launch worker and a bounded interval')
    body_wake = role == 0 and os.getenv('TC_TERM_TEST_MIXED_BODY_WAKE') == '1'
    if body_wake and not (bulk_wake_us and funded and funded.mixed_bulk and funded.notice_address):
        raise ValueError('sealed body wake requires a mixed bulk worker and mapped execution notices')
    if bulk_wake_us:
        if not bulk_exec or not 100 <= bulk_wake_us <= 4000:
            raise ValueError('independent bulk launch requires a detached sender and bounded wake')
        def bulk_activity():
            sent = child.counters()['out_lane1']
            return (funded.notice_words[1], sent) if body_wake else sent
        def launch_bulk_turn():
            launch_graph(bulk_exec, bulk_stream)
            launched('bulk')
        bulk_worker = OpaqueLaunchWorker(gpu, bulk_stream, bulk_activity, bulk_activity(),
                                         launch_bulk_turn, bulk_wake_us * 1000, 'bulk-cuda-launch',
                                         recheck_ns=bulk_idle_us * 1000)
        cleanup.callback(bulk_worker.close)
    if not getattr(gpu, '_owns_context', True):
        report = gpu.vram_report(role)
        if report is not None:
            report['vram'].update(shared_context=True, market=os.getenv('TC_TERM_MARKET_ID'))
            print(json.dumps(report), flush=True)
    stop_began = stop_change = stop_seen = None
    # Host idle (host_idle.py): while this process moves datagrams or the card progresses, the turns run back to
    # back as before (or with the explicit TC_TERM_LIVE_POLL_SLEEP_US / observer quiet sleeps); once it has been
    # quiet for the spin window, the loop waits for activity (or the wait ladder's step) before its next turn.
    idle_gate = host_idle.gate(host_idle.TURN)
    stop_poll = 0.0
    if service:
        SERVICE_STOP.phase = 'loop'
        if SERVICE_STOP.asked:
            raise ServiceStop('signal')
    while True:
        if SERVICE_STOP.event is not None and SERVICE_STOP.event.is_set():
            if not service or role == 4:
                raise ServiceStop('signal')
            SERVICE_STOP.asked = True
        turn_began = time.monotonic_ns()
        if vote_sign_worker:
            vote_sign_worker.check()
        if reply_worker:
            reply_worker.check()
        if input_worker:
            input_worker.check()
        if auth_worker:
            auth_worker.check()
        if bulk_worker:
            bulk_worker.check()
        if role == 4:
            observer_turns += 1
        if bulk_exec and not bulk_worker and gpu.stream_idle(bulk_stream):
            launch_graph(bulk_exec,bulk_stream)
            launched('bulk')
        if input_stream and not input_worker and gpu.stream_idle(input_stream):
            launched('input')
            if input_exec:
                launch_graph(input_exec, input_stream)
            else:
                enqueue_input()
        # The host gives the hardware leases. The GPU decides which range,
        # packet, vote or certificate is eligible to produce or consume.
        if archive_selection_graphs:
            capacity = funded.offer_early_selection()
            launch_graph(archive_selection_graphs.get(capacity, order_exec), owner)
        elif graph_order:
            launch_graph(order_exec, owner)
        elif ordered_rounds:
            enqueue_order_turn()
        else:
            gpu.launch_async(owner, 'tc_term_stream_pump', threads=pump_threads)
            enqueue_result_turn()
            gpu.launch_async(verifier, 'tc_term_stream_check', threads=128, blocks=8)
        if pinned_wal and not snapshot_progress and pending_wal is None:
            # Snapshot the exact pending GPU record before leaving this turn.
            gpu.launch_async(owner, 'tc_term_bridge_wal', role_arg, scratch)
            copy_wal(wal_host, scratch, ctypes.sizeof(raw), owner)
        sync_began = time.monotonic_ns()
        gpu.stream_sync(owner)
        loop_mark('owner_sync', sync_began)
        phase('owner_sync', sync_began)
        if not ordered_rounds:
            gpu.stream_sync(verifier)
        reply_began = time.monotonic_ns()
        if reply_stream and not reply_worker:
            stamp = reply_activity() if wake_interval_ns else None
            now = time.monotonic_ns() if wake_interval_ns else 0
            signaled = stamp is not None and stamp != reply_notice
            # A bounded recheck retries a full ring or an unfinished GPU credit
            # gate. Only the ordinary device checks permit any bytes to leave.
            if (not wake_interval_ns or signaled or now-last_reply_launch >= wake_interval_ns) and gpu.stream_idle(reply_stream):
                gpu.launch_async(reply_stream, 'tc_term_funded_api_detached_reply_turn', threads=256)
                if stamp is not None:
                    record_reply_launch()
                    reply_notice = stamp
                    last_reply_launch = now
                    reply_signal_launches += signaled
                    reply_recheck_launches += not signaled
        phase('reply', reply_began)
        if funded and not vote_first:
            archive_began = time.monotonic_ns()
            funded.save_available()
            loop_mark('archive', archive_began)
        if native:
            native.check()
            if nodisk:
                behind = native.lag()[0]
                if behind > nodisk_lag_seen:
                    nodisk_lag_seen = behind
        if role < 4 and not native:
            footer = None
            if pending_wal:
                sequence, task = pending_wal
                if task.done():
                    footer = task.result()
                    pending_wal = None
            else:
                if not pinned_wal:
                    wal_began = time.monotonic_ns()
                    if order_priority:
                        gpu.launch_async(owner, 'tc_term_bridge_wal', role_arg, scratch)
                        gpu.stream_sync(owner)
                    else:
                        gpu.run('tc_term_bridge_wal', role_arg, scratch)
                    gpu.read(raw, scratch, len(raw))
                    phase('wal', wal_began)
                size, sequence = struct.unpack_from('<IQ', raw)
                if size:
                    if size > len(raw)-12:
                        raise RuntimeError(f'validator {role} journal record exceeds its readback buffer')
                    record = bytes(raw[12:12+size])
                    if overlap_prepare_wal and sequence == durable and record == last_wal_record:
                        # Storage supplied this exact token. The GPU can still
                        # be waiting on the body before it advances its cursor.
                        pass
                    elif sequence != durable + 1:
                        raise RuntimeError(f'validator {role} journal expects {durable + 1}, received {sequence} ({size} bytes)')
                    elif wal_pool:
                        pending_wal = sequence, wal_pool.submit(write_vote, sequence, record)
                        last_wal_record = record
                    else:
                        footer = write_vote(sequence, record)
                        last_wal_record = record
            if footer is not None:
                ack_began = time.monotonic_ns()
                if trace_prepare:
                    footer, started, stored = footer
                    journal_trace.append((sequence, started, stored, time.monotonic_ns()))
                ack = struct.pack('<Q', sequence) + footer
                last_footer = bytes(footer)
                if pinned_wal:
                    ctypes.memmove(ack_host, ack, len(ack))
                    copy_ack(scratch, ack_host, len(ack), owner)
                else:
                    push(gpu, scratch, ack)
                if pinned_wal or order_priority or flush_durable_vote:
                    if not pinned_wal:
                        # Complete the pageable upload before the nonblocking
                        # order stream reads the ACK.
                        gpu.stream_sync(None)
                    gpu.launch_async(owner, 'tc_term_stream_ack', scratch)
                    if flush_durable_vote:
                        # Give newly signed votes a network turn before servicing bodies.
                        enqueue_order_pump()
                    gpu.stream_sync(owner)
                else:
                    gpu.run('tc_term_stream_ack', scratch)
                durable = sequence
                phase('ack', ack_began)
        if vote_first:
            save_began = time.monotonic_ns()
            funded.save_available()
            phase('save', save_began)
        spent = loop_mark('turn', turn_began) // 1000
        bucket = 0
        while spent and bucket < 15:
            spent >>= 1
            bucket += 1
        loop_diag['hist'][bucket] += 1
        if not snapshot_progress:
            gpu.run('tc_term_stream_progress' if compact_poll else 'tc_term_stream_stats', metrics)
            gpu.read(progress, metrics, ctypes.sizeof(progress))
        row = list(progress[:16])
        if bulk_heartbeat is not None and time.monotonic() >= bulk_heartbeat[0]:
            bulk_heartbeat[0] = time.monotonic() + 0.1
            bulk_heartbeat_line(row)
        if row[0] == 126 and role == 0 and arrival_close and funded.arrival_mixed:
            gpu.run('tc_term_arrival_stats', arrival_out)
            exhausted = (U64 * 32)()
            gpu.read(exhausted, arrival_out, ctypes.sizeof(exhausted))
            raise RuntimeError(f'mixed arrival cannot fit the remaining datagram stream in {exhausted[24]} configured range slots '
                               f'at position {exhausted[2]} of {stream_end}, '
                               f'with {exhausted[20]} short closes')
        if row[0]:
            if row[0] == 130:  # the range ring refused a mode it does not support (range_ring::unsupported_mode)
                from cb_term_funded_stream_gpu import ring_stats
                raise RuntimeError(f'stream endpoint {role} error: {row}; range ring {ring_stats(gpu)}')
            raise RuntimeError(f'stream endpoint {role} error: {row}')
        local_tips = list(progress[16:18] if compact_poll else result[extra-2:extra])
        if host_files is not None and time.monotonic() >= next_host_report:
            # Once a second: the progress line (TC_TERM_PROGRESS_DUMP) and the background writers' counts, handed to
            # HostFiles' thread; nothing here touches a file.
            next_host_report = time.monotonic() + 1.0
            disk = {}
            if nodisk and native is not None:
                errors, last_record, last_errno = native.disk_errors()
                disk['votes'] = dict(write_errors=errors, last_error_record=last_record, last_errno=last_errno,
                                     lapped=int(native.header[10]), behind=int(native.lag()[0]))
            archive = getattr(funded, 'nodisk_archive', None) if funded else None
            if archive is not None:
                failed, dropped, last_error = archive.disk_errors()
                disk['bodies'] = dict(failed=failed, dropped=dropped, last_error=last_error)
            host_files.report_disk(disk)
            if progress_dump is not None:
                sink = {}
                if funded:
                    sink = dict(rows=len(funded.rows), submitted=getattr(funded, 'submitted_drains', None),
                                retired=getattr(funded, 'retired_drains', None), pending=bool(getattr(funded, 'pending', None)))
                # Host idle (host_idle.py): this process's waits by loop, and which progress words ended quiet spells.
                idle_now = host_idle.stats() if idle_gate is not None else None
                if idle_now is not None:
                    idle_now['turn_progress_changes'] = idle_gate.changed
                    # The receive side, for a datagram lost before the card (card run 12101704): the receive thread's
                    # longest gap between passes, per inbound ring the kernel's drops on its sockets, their fullest
                    # queue, and the card's longest consumption stall.
                    try:
                        d1, d2 = bridge.rx_diag(), bridge.rx_diag2()
                        idle_now['rx'] = dict(pass_gap_max_us=d1['pass_gap_max_us'],     # the receive thread's
                                              pass_gaps_over_ms=d1['pass_gaps_over_ms'],  # longest absence
                                              socket_capacity=[r['capacity'] for r in d1['rings']],
                                              kernel_drops=[r['kernel_drops'] for r in d1['rings']],
                                              queue_high_bytes=[r['queue_high_bytes'] for r in d1['rings']],
                                              card_stall_ms=[round(r['card_stall_ns'] / 1e6, 1) for r in d2['rings']],
                                              in_full_stops=bridge.counters().get('in_full_stops'))
                    except (AttributeError, RuntimeError, KeyError):
                        pass
                host_files.post(dict(t=round(time.time(), 3), row=row, tips=local_tips,
                                     in_use=int(progress[18]) if compact_poll else None,
                                     finished=finished, sink=sink, disk=disk, host_idle=idle_now))
        # The ordinary progress snapshot already carries the GPU's range limit.
        # Read the terminal accounting once the finite leader trims its spares
        # or exhausts them. Keep synchronous status kernels off the live path.
        if (edge and not edge_finished and (role != 0 or progress[18] < n or row[3] == n)
                and time.monotonic_ns() >= next_edge_poll):
            next_edge_poll = time.monotonic_ns() + 20_000_000
            # This shared test directory already coordinates endpoint start and stop.
            # This marker bounds the finite test only; each card verifies its own anchor.
            marker = directory / 'edge-terminal.json'
            if edge_prefix is None and remote:
                if role == 0:
                    vals = (U64 * 9)()
                    gpu.run('tc_term_edge_stats', edge_status)
                    gpu.read(vals, edge_status, ctypes.sizeof(vals))
                    if vals[3] and vals[0] == funded.stream_end and vals[4] == vals[5]:
                        if vals[1] + vals[2] != vals[0] or vals[1] != vals[8] or vals[2] != vals[4]:
                            raise RuntimeError(f'GPU admission accounting mismatch {list(vals)}')
                        edge_prefix = [vals[6], vals[8]]
                        run_link.publish_edge(edge_prefix)
                else:
                    edge_prefix = run_link.edge_prefix()
            elif edge_prefix is None:
                if role == 0:
                    vals = (U64 * 9)()
                    gpu.run('tc_term_edge_stats', edge_status)
                    gpu.read(vals, edge_status, ctypes.sizeof(vals))
                    if vals[3] and vals[0] == funded.stream_end and vals[4] == vals[5]:
                        if vals[1] + vals[2] != vals[0] or vals[1] != vals[8] or vals[2] != vals[4]:
                            raise RuntimeError(f'GPU admission accounting mismatch {list(vals)}')
                        edge_prefix = [vals[6], vals[8]]
                        atomic_json(marker, edge_prefix)
                elif marker.exists():
                    edge_prefix = json.loads(marker.read_text())
            if edge_prefix is not None:
                count, end = edge_prefix
                if not (0 < count <= n and 0 < end <= funded.stream_end):
                    raise RuntimeError('invalid finite edge stop marker')
                gpu.run('tc_term_edge_finish', U32(count), U64(end), edge_status)
                ready = U64()
                gpu.read(ctypes.byref(ready), edge_status, 8)
                if ready.value:
                    stream_end = end
                    edge_finished = True
        # A stopping leader closes as at a term end (nothing more is placed, its open range closes at its cursor) and
        # stopping followers cut at its end-chain.json, as at a clean end.
        if service and service_end is None and (
                (run_link.end_asked() is not None if remote else host_files.exists(service_end_file))
                or SERVICE_STOP.asked):
            if remote:
                asked = run_link.end_asked() or 'close'
            else:
                asked = service_end_file.read_text().strip() if service_end_file.exists() else 'close'
            if asked != 'close':
                service_end = int(asked)
                gpu.run('tc_term_arrival_end', U64(service_end))
            elif role == 0:
                closed = (U64 * 3)()
                try:
                    gpu.run('tc_term_arrival_close', service_close)
                except RuntimeError as exc:
                    raise RuntimeError(f'this ordering cubin cannot close a service term ({exc})') from None
                gpu.read(closed, service_close, ctypes.sizeof(closed))
                if not closed[2]:
                    raise RuntimeError('the leader refused the close (not in arrival close mode)')
                if closed[0] and closed[1]:
                    service_end = closed[0]
                    if remote:  # the leader's end, to the followers and the observer (and the gateway's file)
                        run_link.publish_chain(dict(position=closed[0], ranges=closed[1]))
                    else:
                        atomic_json(service_chain_file, dict(position=closed[0], ranges=closed[1]))
            elif remote and run_link.leader_chain() is not None:
                service_end = run_link.leader_chain()['position']
                gpu.run('tc_term_arrival_end', U64(service_end))
            elif not remote and host_files.exists(service_chain_file):
                service_end = json.loads(service_chain_file.read_text())['position']
                gpu.run('tc_term_arrival_end', U64(service_end))
            if service_end is not None:
                if service_end < funded.rows[0]['end']:
                    raise RuntimeError(f'service end {service_end} is inside the bootstrap')
                stream_end = service_end
        if service and service_end is None:
            complete = False
        elif arrival_close:
            # Stage B: the run ends at the corpus's last position; the card cut its range count there.
            in_use = progress[18]
            # The ring: the count is OPEN_COUNT until the card has taken the end, then the real count (any size).
            fits = in_use != OPEN_COUNT if ring else in_use <= n
            complete = ((not edge or edge_finished) and fits and row[3] == in_use and row[4] == in_use and not row[14] and
                        (role == 4 or (row[5] == in_use and local_tips == [stream_end] * 2)) and
                        (not funded or not (funded.mapped_echoes or funded.wait_echo) or not funded.pending))
            if complete and not finished and ring:
                n = in_use
                funded.trim(n, stream_end)
                # Per-range readbacks write W = min(c, R - 1) rows from export_base(c), c = min(count, opened);
                # the stats tips follow them (out + 16 + 3W).
                ring_c = min(n, funded.ring_window['opened'])
                rows_out, rows_base = export_width(ring_c, ring), export_base(ring_c, ring)
                extra = 18 + 3 * rows_out
                ends = [0, stream_end]    # the term's first and last positions (per range: the sink's rows)
            elif complete and not finished:
                n = rows_out = in_use
                extra = 18 + 3 * n
                funded.trim(n)
                ends = [0] + [r['end'] for r in funded.rows]  # the agreed positions
                if ends[-1] != stream_end:
                    raise RuntimeError(f'stage B run ended at {ends[-1]}, not at the corpus end {stream_end}')
        else:
            complete = (row[3] == n and row[4] == n and not row[14] and
                        (role == 4 or (row[5] == n and local_tips == [ends[-1]] * 2)) and
                        (not funded or not (funded.mapped_echoes or funded.wait_echo) or not funded.pending))
        if service and SERVICE_STOP.asked and role < 4:
            # Stopping (SIGTERM): go on ordering and executing what commits, then export (run_stream_endpoint) once
            # this validator has executed through the leader's end, or nothing more has executed for STOP_QUIET_S.
            now = time.monotonic()
            if stop_began is None:
                stop_began = stop_change = now
                print(json.dumps(dict(service_stopping=role)), flush=True)
            if now >= stop_poll:
                stop_poll = now + 0.05
                live = getattr(args, 'service_live', None)
                if live is None:
                    raise ServiceStop('signal')
                _, executed_ranges, executed_end = live.executed()
                if (executed_ranges, executed_end) != stop_seen:
                    stop_seen, stop_change = (executed_ranges, executed_end), now
                if (service_end is not None and executed_end >= service_end) or now - stop_change >= STOP_QUIET_S:
                    print(json.dumps(dict(service_stopped=role, ranges=executed_ranges, position=executed_end,
                                          end=service_end, drained_s=round(now - stop_began, 3))), flush=True)
                    raise ServiceStop('signal')
        if complete and not finished and receipt_complete():
            if reply_repair and service and (run_link.terminal() if remote else (directory / 'terminal').exists()):
                # The operator (the gateway) says the term has really ended: repairs end here, not by a client's
                # token (docs/runtime.md).
                gpu.run('tc_term_funded_api_repair_finish', scratch)
            if reply_repair:
                gpu.run('tc_term_funded_api_repair_status', scratch)
                gpu.read(repair_stats, scratch, ctypes.sizeof(repair_stats))
            if not reply_repair or repair_stats[0]:
                host_done_ns = time.monotonic_ns()
                run_link.done()
                finished = True
        if finished and run_link.all_done():
            assert not pending_wal
            # Section 12: every endpoint is done, so nothing more needs receiving; the persistent
            # ingest kernel stops before the frees below (cuMemFreeHost may wait for the card).
            if rx_mapped:
                bridge.rx_ingest_stop()
            if stop_execution:
                stop_execution()
            if input_worker:
                input_worker.close()
                input_worker.check()
            if auth_worker:
                auth_worker.close()
                auth_worker.check()
                gpu.stream_sync(auth_stream)
            if input_stream:
                gpu.stream_sync(input_stream)
                if input_credit:
                    input_credit.finish()
                if input_exec:
                    gpu.api('cuGraphExecDestroy', handle)(input_exec)
                gpu.run('tc_term_funded_api_sync_receive_error')
                gpu.run('tc_term_stream_progress' if compact_poll else 'tc_term_stream_stats', metrics)
                gpu.read(progress, metrics, ctypes.sizeof(progress))
                row = list(progress[:16])
                if row[0]:
                    raise RuntimeError(f'stream endpoint {role} final ingress error: {row}')
            reply_audit = None
            if reply_stream:
                if reply_worker:
                    reply_worker.close()
                    reply_worker.check()
                    reply_signal_launches = reply_worker.signals
                    reply_recheck_launches = reply_worker.rechecks
                gpu.stream_sync(reply_stream)
                values = (U64 * 6)()
                while True:
                    gpu.run('tc_term_funded_api_detached_reply_stats', scratch)
                    gpu.read(values, scratch, ctypes.sizeof(values))
                    if values[5]:
                        raise RuntimeError(f'dedicated reply GPU error {values[5]}')
                    if values[0] == values[1]:
                        break
                    if time.monotonic() > deadline:
                        raise RuntimeError('dedicated reply ring did not drain')
                    time.sleep(.0001)
                counters = reply_bridge.counters()
                # TEST bridge (fault drills): datagrams it drops or holds are
                # not sends, so the one-for-one count cannot hold; the client's reply repair and the audits
                # check every reply. Every other build keeps the exact count.
                impaired = any(counters.get(k, 0) for k in ('impair_dropped', 'impair_duplicated', 'impair_held'))
                assert values[0] > 0 and (impaired or counters['sent'] == counters['out_lane1'] == values[0]), \
                    (counters, list(values))
                assert not counters['out_lane0'] and not counters['send_errors'] and values[4] == n
                reply_audit = dict(produced=values[0], tail=values[1], turns=values[2],
                                   engaged=values[3], commit_credit=values[4], udp=counters)
                reply_audit['high_priority'] = reply_priority
                if wake_interval_ns:
                    assert values[2] == reply_signal_launches + reply_recheck_launches
                    reply_audit['wake'] = dict(signal=reply_signal_launches,
                                               recheck=reply_recheck_launches, microseconds=wake_interval_ns//1000,
                                               independent_launch_worker=bool(reply_worker))
                    if produced_wake:
                        reply_audit['wake']['launches_with_new_produced'] = reply_produced_launches
            bulk_audit=None
            if child:
                if bulk_worker:
                    bulk_worker.close()
                    bulk_worker.check()
                gpu.stream_sync(bulk_stream)
                vals=(U64*4)()
                while True:
                    gpu.run('tc_term_bulk_stats',scratch)
                    gpu.read(vals,scratch,ctypes.sizeof(vals))
                    stats=child.counters()
                    mh_c=child.multihost_diag() if hasattr(child,'multihost_diag') else None
                    saved_c=mh_c['relay_leader_saved'] if mh_c else 0
                    dropped_c=mh_c['peer_queue_drops'] if mh_c else 0
                    if vals[0]==vals[1] and (child.impair_build or stats['sent']+saved_c+dropped_c>=vals[0]):
                        break
                    if time.monotonic()>deadline: raise RuntimeError('bulk ring drain timed out')
                    time.sleep(.0001)
                assert not stats['send_errors'] and stats['out_lane0']==0
                if child.impair_build:
                    # Test impairment: dropped datagrams are never sent, duplicates are sent twice,
                    # and delayed ones may still be queued in the bridge at this point.
                    assert stats['sent']==stats['out_lane1'] and vals[0]>0
                    assert stats['sent']-stats['impair_duplicated']+stats['impair_dropped']<=vals[0]
                elif saved_c or dropped_c:
                    assert stats['sent']==stats['out_lane1'] and vals[0]>0 and stats['sent']+saved_c+dropped_c==vals[0], \
                        (stats, mh_c, list(vals))
                else:
                    assert stats['sent']==stats['out_lane1']==vals[0] and vals[0]>0, (stats, list(vals))
                bulk_audit=dict(produced=vals[0],tail=vals[1],leases=vals[2],rewinds=vals[3],
                                source_port=child.port(1),segments=child.segment_counters(),udp=stats)
                if span_blocks:
                    gpu.run('tc_term_span_stats',scratch)
                    span_stats=(U64*15)()
                    gpu.read(span_stats,scratch,ctypes.sizeof(span_stats))
                    names=('batches','empty','fallbacks','multiple_ranges','tiles','records','interior',
                           'early_heads','final_heads','largest_prefix','last_committed','last_planned','independent_younger_tiles','incomplete','fallback_records')
                    bulk_audit['span_tx'] = dict(zip(names, span_stats, strict=True))
                    bulk_audit['span_blocks'] = span_blocks
                    if (span_stats[0]!=vals[2] or span_stats[5]+span_stats[14]!=vals[0] or span_stats[13] or span_stats[6]>span_stats[5] or
                            span_stats[10]!=span_stats[11] or (span_stats[4] and not span_stats[7]+span_stats[8])):
                        raise RuntimeError('mixed span publication or lease accounting differs')
                if bulk_worker:
                    bulk_audit['wake'] = dict(signal=bulk_worker.signals, recheck=bulk_worker.rechecks,
                                             microseconds=bulk_wake_us, idle_microseconds=bulk_idle_us)
            clock_end = clock.capture() if clock else None
            if body_wake:
                if not funded.notice_words[1]:
                    raise RuntimeError('ordering module did not publish a sealed body notice')
                bulk_audit['body_ready_ordinal'] = int(funded.notice_words[1])
            if compact_poll:
                gpu.run('tc_term_stream_stats', metrics)
                gpu.read(result, metrics, ctypes.sizeof(result))
                assert list(result[:16]) == row and list(result[extra-2:extra]) == local_tips
            if vote_sign_worker:
                vote_sign_worker.close()
                vote_sign_worker.check()
                gpu.stream_sync(vote_sign_stream)
            first_kept = None
            if native:
                durable,journal_trace,native_report=native.finish((clock_begin,clock_end) if clock else None)
                if ring or nodisk:   # the mapped box's footer: the last record the lane wrote and the card took
                    last_footer = (native.last_footer() if nodisk else
                                   ctypes.string_at(native.host.value + 72, 32))
                if nodisk:
                    # The background vote file holds the records after the last one it lacks (a lap, a disk error):
                    # the audit starts there (native_vote.retained_window).
                    first_kept = native_report['nodisk']['first_retained_record'] or durable + 1
            if wal_pool:
                wal_pool.shutdown()
            if ring:
                audit = (audit_client(gpu, scratch, store, row[6] + row[7], ends[0], ends[-1], retain=2 * ring)
                         if role == 4 else audit_wal_ring(gpu, scratch, read_vote, durable, ends[-1], votes, row,
                                                          last_footer, role, overlap_prepare_wal, first_kept))
            elif role != 4 and first_kept is not None and first_kept > 1:
                # No disk, fixed layout: a record the disk failed is missing from the vote file, so the card cannot
                # replay it from the genesis; the host checks the tail after it, as on the ring.
                audit = audit_wal_ring(gpu, scratch, read_vote, durable, ends[-1], votes, row, last_footer, role,
                                       overlap_prepare_wal, first_kept)
            else:
                audit = (audit_client(gpu, scratch, store, row[6] + row[7], ends[0], ends[-1]) if role == 4 else
                         audit_wal(gpu, scratch, read_vote, durable, ends[-1], overlap_prepare_wal,
                                   amnesiac=role == amnesia_role))
            if public_capacity is not None:
                audit['public_capacity'] = public_capacity
            if nodisk:
                audit['nodisk'] = nodisk_report(gpu, scratch, role, nodisk_lag_seen, role == amnesia_role)
            if reply_audit:
                audit['detached_replies'] = reply_audit
            if repaired_here:
                gpu.run('tc_term_memo_early_want', U32(3), scratch)
                gpu.read(repair_counts, scratch, ctypes.sizeof(repair_counts))
                assert repair_counts[0] == repair_mode
                audit['memo_early_want'] = dict(mode=repair_counts[0], first=repair_counts[1], second=repair_counts[2])
            if word_mode is not None:
                if role == 0 and int(word_mode) >= 5:
                    packed_repair = U64()
                    gpu.run('tc_term_packed_word_repair_stats', scratch)
                    gpu.read(ctypes.byref(packed_repair), scratch, ctypes.sizeof(packed_repair))
                    audit['packed_repair_frames'] = packed_repair.value
                audit['word_repair']={}
                held_from = ring_stats(gpu)['held_from'] if ring else 0
                for k in (word_trace,word_trace+1):
                    if ring and k and not held_from <= k < n:
                        continue   # the ring: a retired range's slot holds a later range
                    header=(U64*4)()
                    # The GPU emits the first four words even for a single-thread read.
                    limit=(2097152+1199)//1200
                    words=(limit+63)//64
                    nstats=4+4*8*limit+11*words
                    vals=(U64*nstats)()
                    dev=gpu.alloc(ctypes.sizeof(vals))
                    gpu.run('tc_term_word_repair_stats',dev,U32(k),threads=128,blocks=(4*8*limit+127)//128)
                    gpu.read(vals,dev,ctypes.sizeof(vals))
                    assert vals[0]==int(word_mode) and vals[2]==limit and vals[3]==k
                    events=['requested','want_rx','repair_tx','raw_rx','filled','duplicate','refused','packed_rx']
                    audit['word_repair'][str(k)]=dict(mode=vals[0],advanced=vals[1],range=vals[3],
                        by_peer=[{name:list(vals[4+(peer*8+j)*limit:4+(peer*8+j+1)*limit])
                                        for j,name in enumerate(events)} for peer in range(4)],
                        first_want=list(vals[4+4*8*limit:4+4*8*limit+words]),
                        first_sent=[list(vals[4+4*8*limit+(peer+1)*words:4+4*8*limit+(peer+2)*words])
                                    for peer in range(4)],
                        last_sent=[list(vals[4+4*8*limit+(peer+5)*words:4+4*8*limit+(peer+6)*words])
                                   for peer in range(4)],
                        first_fill=list(vals[4+4*8*limit+9*words:4+4*8*limit+10*words]),
                        last_fill=list(vals[4+4*8*limit+10*words:4+4*8*limit+11*words]))
            if window_credit:
                credit=(U64*17)()
                gpu.run('tc_term_window_credit_stats',scratch)
                gpu.read(credit,scratch,ctypes.sizeof(credit))
                assert credit[12] == credit_mask
                assert credit[0] == bool(credit_mask & (1<<role) if role else credit_mask)
                audit['window_credit']=dict(offers=credit[1],received=credit[2],advertised_right=credit[3],
                    per_peer_right=list(credit[4:8]),blocked_leases=list(credit[8:12]),
                    mask=credit[12],received_by_peer=list(credit[13:17]))
            if cohort_mask:
                counts=(U64*4)()
                gpu.run('tc_term_bulk_cohort_stats',scratch)
                gpu.read(counts,scratch,ctypes.sizeof(counts))
                assert counts[0] == cohort_mask or adaptive_cohort
                audit['bulk_cohort'] = dict(mask=counts[0], quorum_records=counts[1],
                    residual_records=counts[2], borrowed_turns=counts[3])
            if mixed_native_status is not None:
                gpu.run('tc_term_mixed_raw_rx', U32(0), scratch)
                gpu.read(mixed_native_status, scratch, ctypes.sizeof(mixed_native_status))
                audit['mixed_raw_wave'] = dict(zip(('frames_per_wave','fresh','partial_duplicate','verified_duplicate'),
                                                    list(mixed_native_status),strict=True))
            try:  # datagrams this role dropped instead of stopping (older cubins: absent)
                drops = (U64 * 2)()
                gpu.run('tc_term_rx_drops', scratch)
                gpu.read(drops, scratch, ctypes.sizeof(drops))
                audit['rx_drops'] = dict(body=drops[0], control=drops[1])
            except Exception:
                pass
            if arrival_out is not None:
                labels = ('enabled', 'anchored', 'cursor', 'admitted_datagrams', 'admitted_requests',
                          'refused_capacity', 'refused_layout', 'refused_requests', 'extended',
                          'adopted', 'early_proposals', 'bad_ranges', 'root_mismatch',
                          'unknown_targets', 'forged', 'ingress_root', 'ingress_roots', 'verify_roots',
                          'close_mode', 'closes', 'short_closes', 'close_attempts', 'stale_bodies', 'close_turns')
                if funded.arrival_mixed:
                    labels += ('ranges_in_use', 'mixed_drain_turns', 'mixed_drain_frames', 'end_position',
                               'refused_closed', 'wait_closes', 'close_wait_ns', 'close_wait_rows')
                values = (U64 * len(labels))()
                gpu.clear(arrival_out, 0, 8 * 32)  # a stage A cubin writes only its first 15 words
                gpu.run('tc_term_arrival_stats', arrival_out)
                gpu.read(values, arrival_out, ctypes.sizeof(values))
                audit['arrival'] = dict(zip(labels, list(values), strict=True))
                if role == 0 and edge:
                    gpu.run('tc_term_edge_stats', edge_status)
                    counts = (U64 * 9)()
                    gpu.read(counts, edge_status, ctypes.sizeof(counts))
                    audit['edge_admission'] = dict(zip(
                        ('offered', 'ordered', 'rejected', 'finished', 'notifications_queued',
                         'notifications_sent', 'ranges', 'outbox_backpressure', 'end'),
                        list(counts), strict=True))
                    if reliable_denial:
                        gpu.run('tc_term_edge_delivery_stats', edge_status)
                        delivery = (U64 * 5)()
                        gpu.read(delivery, edge_status, ctypes.sizeof(delivery))
                        audit['edge_delivery'] = dict(zip(
                            ('acked', 'retired', 'retransmitted', 'controlled_drops', 'unmatched_acks'), delivery, strict=True))
                if arrival_close and 0 < role < 4:
                    drops = (U64 * 11)()
                    gpu.run('tc_term_arrival_rx_drops', arrival_out)
                    gpu.read(drops, arrival_out, ctypes.sizeof(drops))
                    audit['arrival_rx_drops'] = dict(count=drops[0], first=list(drops[1:]))
                if role == 0:
                    try:  # section 14: leases placed by the parallel prefix and one datagram at a time
                        leases = (U64 * 2)()
                        gpu.run('tc_term_arrival_lease_stats', arrival_out)
                        gpu.read(leases, arrival_out, ctypes.sizeof(leases))
                        audit['arrival_leases'] = dict(parallel=leases[0], serial=leases[1])
                    except RuntimeError:
                        pass
                if grant_forward:
                    gpu.run('tc_term_edge_grant_forward', U32(0), grant_forward_ptr)
                    gpu.read(grant_forward_stats, grant_forward_ptr, ctypes.sizeof(grant_forward_stats))
                    audit['edge_grant_forward'] = dict(enabled=grant_forward_stats[0],
                                                       forwarded=grant_forward_stats[1])
                if role == 0 and arrival_mode & 2:
                    made = (U64 * rows_out)()
                    made_device = gpu.alloc(8 * max(1, rows_out))
                    gpu.run('tc_term_arrival_made_at', made_device, threads=128, blocks=(rows_out + 127) // 128 or 1)
                    gpu.read(made, made_device, ctypes.sizeof(made))
                    audit['arrival_root_made_ns'] = list(made)
            if recovery_out is not None:
                values = (U64 * 43)()
                gpu.run('tc_term_recovery_stats', recovery_out)
                gpu.read(values, recovery_out, ctypes.sizeof(values))
                labels = ('enabled', 'adaptive_cohort', 'statuses', 'evidence_statuses', 'silence_statuses',
                          'status_rx', 'status_limited', 'status_bad', 'proposals_resent', 'certificates_resent',
                          'votes_resent', 'duplicate_proposals', 'duplicate_certificates', 'equivocations',
                          'forged', 'body_wants', 'cohort_changes', 'verified_end', 'top')
                audit['recovery'] = dict(zip(labels, list(values[:19])))
                audit['recovery']['ack_tip'] = list(values[19:23])
                audit['wire_store'] = dict(zip(('frames', 'frames_dup', 'frames_bad', 'partial_evicted',
                                                'held_evicted', 'store_full'), list(values[23:29])))
                audit['recovery']['certificates_dropped'] = values[29]
                audit['recovery'].update(zip(('certificates_beyond', 'statuses_held', 'ring_answers',
                    'peer_certificates', 'holders', 'body_rewants', 'credit_capacity', 'certificates_invalid',
                    'forged_certificates', 'unsolicited_certificates', 'certificates_shed', 'stale_certificates',
                    'stale_certificates_ahead'), list(values[30:43])))
                if cohort_mask:
                    counts = (U64 * 4)()
                    gpu.run('tc_term_bulk_cohort_stats', scratch)
                    gpu.read(counts, scratch, ctypes.sizeof(counts))
                    audit['recovery']['final_cohort'] = counts[0]
            if role == 0 and os.environ.get('TC_TERM_MIXED_RETAIN_HEAD') == '1':
                gpu.run('tc_term_mixed_retain_head', U32(0), hold_status)
                gpu.read(bound, hold_status, ctypes.sizeof(bound))
                audit['mixed_byte_close'] = dict(held=bound[2], released=bound[3], range=bound[5])
                if bound[2] != bound[3] or bound[5]:
                    raise RuntimeError('mixed byte-boundary head still retained at completion')
            if role == 4:
                audit['observer_leases'] = dict(turns=observer_turns, idle=observer_idle_turns, quiet_us=observer_quiet_us)
            if bulk_audit:
                if funded.mixed_bulk:
                    selected=(U64*4)()
                    gpu.run('tc_term_mixed_bulk_stats',scratch)
                    gpu.read(selected,scratch,ctypes.sizeof(selected))
                    if selected[0]!=1 or selected[2]>selected[1]:
                        raise RuntimeError('invalid mixed sealed bulk lease statistics')
                    bulk_audit.update(immutable_high=selected[1],last_data_cap=selected[2],
                                      rewinds_above_last_data_cap=selected[3])
                audit['detached_bulk']=bulk_audit
            mh_parent = bridge.multihost_diag() if hasattr(bridge, 'multihost_diag') else None
            mh_child = child.multihost_diag() if (child and hasattr(child, 'multihost_diag')) else None
            if (mh_parent and (mh_parent['per_peer_tx'] or mh_parent['relay_mode'])) or (
                    mh_child and (mh_child['per_peer_tx'] or mh_child['relay_mode'])):
                audit['multihost_bridge'] = dict(parent=mh_parent, bulk_child=mh_child)
            if role in (2,3):
                gpu.run('tc_term_peer_prepare_mode',U32(2),scratch)
                status=(U64*8)();gpu.read(status,scratch,64)
                labels=('mode','emitted','received','skipped','attempts','invalid','advanced','unequal')
                audit['peer_prepare']=dict(zip(labels,list(status)))
                stamps=(U64*rows_out)();ptr=gpu.alloc(max(8,ctypes.sizeof(stamps)))
                gpu.run('tc_term_peer_prepare_stamps',ptr,blocks=(rows_out+127)//128 or 1,threads=128)
                gpu.read(stamps,ptr,ctypes.sizeof(stamps))
                audit['peer_prepare']['local_at']=list(stamps)
            if local_certificates:
                gpu.run('tc_term_stream_local_certificate_count', scratch)
                count = U64()
                gpu.read(ctypes.byref(count), scratch, 8)
                assert count.value == row[6] + row[7]
                audit['local_certificates'] = count.value
            if inline_certificate_check:
                gpu.run('tc_term_stream_inline_certificate_count', scratch)
                count = U64()
                gpu.read(ctypes.byref(count), scratch, 8)
                assert 0 < count.value <= row[6] + row[7]
                audit['inline_certificate_checks'] = count.value
            if commit_body_bypass:
                counts = (U64 * 2)()
                gpu.run('tc_term_stream_commit_body_bypass_stats', scratch)
                gpu.read(counts, scratch, ctypes.sizeof(counts))
                assert counts[0] <= row[7] and counts[0] <= counts[1] <= n
                audit['commit_body_bypass'] = dict(proofs=counts[0], ranges=counts[1])
            if ready_commit:
                gpu.run('tc_term_ready_commit_credit', U32(2), scratch)
                gpu.read(credit_stats, scratch, ctypes.sizeof(credit_stats))
                audit['ready_commit_credit'] = dict(zip(('enabled', 'proofs', 'ranges'), credit_stats, strict=True))
            if speculative_commit_mailbox:
                counts = (U64 * 2)()
                gpu.run('tc_term_stream_speculative_commit_mailbox_stats', scratch)
                gpu.read(counts, scratch, ctypes.sizeof(counts))
                assert counts[1] <= counts[0] <= n
                audit['speculative_commit_mailbox'] = dict(ranges=counts[0], reply_holds=counts[1])
            if overlap_prepare_wal:
                gpu.run('tc_term_stream_prepare_wal_stats', scratch)
                counts = (U64 * 3)()
                gpu.read(counts, scratch, ctypes.sizeof(counts))
                assert counts[1] <= counts[0] <= row[8] and not counts[2]
                audit['prepare_wal_overlap'] = dict(early_records=counts[0], tokens_held=counts[1])
            if native_report:
                audit['native_wal']=native_report
                if vote_sign_phases:
                    gpu.run('tc_native_wal_warp_sign_stats',scratch)
                    vals = (U64*8)()
                    gpu.read(vals,scratch,ctypes.sizeof(vals))
                    report = dict(zip(('signed','used','missed','elapsed_ns','prepares','commits',
                                       'ticket_offered','ticket_busy'),vals,strict=True))
                    report.update(wake_us=vote_sign_wake,
                                  signals=vote_sign_worker.signals if vote_sign_worker else 0,
                                  rechecks=vote_sign_worker.rechecks if vote_sign_worker else 0)
                    report['idle_us'] = idle_sign_us
                    audit['private_vote_signing'] = report
            if clock:
                audit['gpu_clock_samples'] = [clock_begin, clock_end]
            if bridge.receive_features:
                audit['bridge_rx'] = bridge.rx_diag()
                if rx_capacity:
                    audit['bridge_rx']['advertised'] = rx_capacity
            if hasattr(bridge.lib, 'tc_bridge_rx_diag2'):  # section 11
                audit['bridge_rx2'] = bridge.rx_diag2()
            if rx_mapped:  # section 12
                audit['bridge_rx_mapped'] = bridge.rx_mapped_diag()
            try:  # section 12.11: how often the card held frames because its outbound ring was full
                holds = (U64 * 4)()
                gpu.run('tc_term_tx_hold_stats', scratch, threads=32)
                gpu.read(holds, scratch, ctypes.sizeof(holds))
                audit['tx_holds'] = dict(zip(('repair', 'packed', 'turn', 'replies'), list(holds)))
            except RuntimeError as exc:
                if str(exc) != 'cuModuleGetFunction: CUDA error 500':
                    raise
            if hasattr(bridge.lib, 'tc_bridge_tx_diag'):  # section 12.10: the outbound side, per bridge
                audit['bridge_tx'] = {name: x.tx_diag() for name, x in
                                      (('main', bridge), ('bulk', child), ('reply', reply_bridge)) if x}
            audit['main_loop'] = dict(loop_diag, phases=loop_phases, launch_gaps=launch_gaps)
            idle_stats = host_idle.stats()   # host idle (host_idle.py): this process's waits by loop
            if idle_stats is not None:
                audit['host_idle'] = dict(idle_stats, turn_waits=idle_gate.waits if idle_gate else None,
                                          turn_woken=idle_gate.woken if idle_gate else None,
                                          turn_progress_changes=idle_gate.changed if idle_gate else None,
                                          timeline=host_idle.timeline())
            if funded and role < 4:
                try:
                    gpu.run('tc_term_funded_body_rx_diag', scratch)
                except RuntimeError as exc:
                    if str(exc) != 'cuModuleGetFunction: CUDA error 500':
                        raise
                else:
                    words = (U64 * 48)()
                    gpu.read(words, scratch, ctypes.sizeof(words))
                    w = list(words)
                    audit['body_rx_diag'] = dict(
                        turn_hist_us_log2=w[0:16],
                        peak=dict(zip(('start_ns', 'ns', 'visible', 'consumed', 'scalar', 'scalar_ns', 'fast',
                                       'slowest_scalar_ns', 'slowest_kind', 'slowest_range'), w[16:26])),
                        gap_max_ns=w[26], gap_at_ns=w[27], scalar=w[28], scalar_ns=w[29],
                        slowest_scalar_ns=w[30], slowest_kind=w[31], slowest_range=w[32],
                        wants_held=w[33], hold_wants=w[34], absent_held=w[37], absent_grace_ns=w[38])
                    if scalar_rx_limit:
                        if w[35] != scalar_rx_limit:
                            raise RuntimeError('requested scalar receive slice was unavailable')
                        audit['body_rx_diag']['scalar_slices'] = w[36]
            if mixed_prefix:
                counters = (U64 * 14)()
                gpu.run('tc_term_mixed_grid_prefix_stats', scratch, threads=32)
                gpu.read(counters, scratch, ctypes.sizeof(counters))
                sample_count = min(counters[13], 2048)
                words = 8 * sample_count
                samples = (U64 * words)()
                if sample_count:
                    ptr = gpu.alloc(ctypes.sizeof(samples))
                    gpu.run('tc_term_mixed_grid_prefix_samples', ptr, U32(sample_count),
                            threads=128, blocks=(words + 127) // 128)
                    gpu.read(samples, ptr, ctypes.sizeof(samples))
                audit['mixed_grid_prefix'] = dict(
                    mode=mixed_prefix, counters=list(counters),
                    samples=[list(samples[i:i + 8]) for i in range(0, words, 8)])
            if mixed_extent:
                values=(U64*8)()
                gpu.run('tc_term_mixed_extent_repair',U32(0),scratch)
                gpu.read(values,scratch,ctypes.sizeof(values))
                audit['mixed_extent_repair']=dict(zip(
                    ('enabled','hints','requested_fragments','accepted','accepted_fragments',
                     'sent_fragments','full_fallbacks','ignored'),values))
                if role==0:
                    rows=(U64*(12*rows_out*4))()
                    ptr=gpu.alloc(max(8,ctypes.sizeof(rows)))
                    gpu.run('tc_term_mixed_extent_rows',ptr,blocks=(rows_out*4+127)//128 or 1,threads=128)
                    gpu.read(rows,ptr,ctypes.sizeof(rows))
                    fields=('word','accepted_mask','accept_ns','first_send_ns','last_send_ns',
                            'sent_datagrams','native_payload_bytes','last_native_index_plus_one',
                            'whole_rewinds','cursor_before_last_whole_rewind','ending_bulk_cursor',
                            'whole_replayed_native_bytes')
                    audit['mixed_extent_by_range']=[
                        dict(range=rows_base+k,peer=v,**dict(zip(fields,rows[12*(4*k+v):12*(4*k+v+1)])))
                        for k in range(rows_out) for v in (1,2,3)
                        if rows[12*(4*k+v)+1] or rows[12*(4*k+v)+8]]
            if sparse_rewant:
                gpu.run('tc_term_funded_sparse_rewant',U32(2),scratch)
                sparse_stats=(U64*3)()
                gpu.read(sparse_stats,scratch,ctypes.sizeof(sparse_stats))
                audit['sparse_rewant']=dict(requests=sparse_stats[1],native_fragments=sparse_stats[2])
            if os.environ.get('TC_BRIDGE_SPLIT_IO') == '1':
                audit['bridge_split_io'] = True
            if os.environ.get('TC_BRIDGE_GRO_LANE_ONE') == '1':
                audit['bridge_gro_rx'] = bridge.gro_counters()
            if os.environ.get('TC_BRIDGE_GSO') == '1':
                audit['bridge_segment_tx'] = bridge.segment_counters()
            if graph_order:
                audit['order_graph'] = True
            if grid_rx:
                if os.getenv('TC_TERM_TEST_PEER_CREDIT_DRAIN') == '1':
                    gpu.run('tc_term_funded_api_credit_drain', U32(2), scratch)
                    counters=(U64*5)()
                    gpu.read(counters,scratch,ctypes.sizeof(counters))
                    drain_mode,leases,records,extra_credits,caps=counters
                    if drain_mode!=1 or records!=leases+extra_credits or extra_credits>15*leases or caps>leases:
                        raise RuntimeError('invalid peer credit drain counters')
                    audit['peer_credit_drain']=dict(leases=leases, controls=records, extra=extra_credits,
                                                    cap_hits_with_backlog=caps, limit=16)
                if os.environ.get('TC_TERM_SEPARATE_REPAIR_RX') == '1':
                    gpu.run('tc_term_funded_separate_repair_rx', U32(0), scratch)
                    repair_rx = U64()
                    gpu.read(ctypes.byref(repair_rx), scratch, ctypes.sizeof(repair_rx))
                    audit['independent_repair_rx_datagrams'] = repair_rx.value
                if gap_retry_ns:
                    gpu.run('tc_term_funded_api_gap_stats', scratch)
                    gap = (U64 * 3)()
                    gpu.read(gap, scratch, ctypes.sizeof(gap))
                    audit['submit_gap_requests'] = dict(probes=gap[0], orders=gap[1], witness_turns=gap[2])
                audit['input_grid_turns'] = input_turns
                audit['overlap_receive_with_tiles'] = overlap_hash
                audit['independent_ingress_launch'] = dict(
                    configured_us=input_worker_us, signals=input_worker.signals if input_worker else 0,
                    rechecks=input_worker.rechecks if input_worker else 0)
                if input_credit:
                    audit['independent_ingress_launch'].update(
                        graph_credit=2, graph_submitted=input_credit.submitted, graph_retired=input_credit.retired,
                        successor_submissions=input_credit.successors, maximum_outstanding=input_credit.maximum)
            if ahead_proposals:
                proposal_counts = (U32 * 2)()
                gpu.run('tc_term_stream_ahead_proposal_stats', scratch)
                gpu.read(proposal_counts, scratch, ctypes.sizeof(proposal_counts))
                if sum(proposal_counts) != n:
                    raise RuntimeError('ahead proposal audit does not cover every published range')
                audit['ahead_proposals'] = dict(prepared=proposal_counts[0], scalar=proposal_counts[1])
            if reply_repair:
                names = ('client_complete', 'accepted', 'rejected', 'replayed_datagrams')
                audit['api_reply_repair'] = dict(zip(names, repair_stats, strict=True))
                try:  # older cubins: absent
                    guard = (U64 * 3)()
                    gpu.run('tc_term_funded_api_repair_guard', scratch)
                    gpu.read(guard, scratch, ctypes.sizeof(guard))
                    audit['api_reply_repair'].update(merged=guard[0], tokens_refused=guard[1], queued=guard[2])
                except RuntimeError:
                    pass
            if trace_prepare:
                # One row per exact signed tip. A proof may cover an older range
                # using a signer's vote whose tip is newer than that range.
                stamp_words = 5 + 4 * 4
                stamps = (U64 * (rows_out * stamp_words))()
                stamp_device = gpu.alloc(max(8, ctypes.sizeof(stamps)))
                gpu.run('tc_term_stream_prepare_trace', stamp_device, threads=128, blocks=(rows_out+127)//128 or 1)
                gpu.read(stamps, stamp_device, ctypes.sizeof(stamps))
                audit['prepare_trace'] = [list(stamps[i:i+stamp_words]) for i in range(0, len(stamps), stamp_words)]
                audit['vote_storage_trace'] = list(journal_trace)
            if funded:
                audit.update(funded.stats(gpu))
                if auth_worker:
                    audit['ingress_auth']['worker'].update(
                        blocks=auth_blocks, launch_signals=auth_worker.signals, launch_rechecks=auth_worker.rechecks)
                audit['positions'] = ends
                audit['cooperative_tx'] = cooperative_tx
                audit['coalesced_rx'] = coalesced_rx
                if packed_body_fanout:
                    gpu.run('tc_term_funded_packed_frames', scratch)
                    counts = (U64 * 2)()
                    gpu.read(counts, scratch, ctypes.sizeof(counts))
                    audit['packed_body_fanout'] = dict(sent=counts[0], received=counts[1])
                    audit['packed_rx_vector'] = packed_rx_vector
                    if duplicate_bypass:
                        gpu.run('tc_term_funded_packed_duplicate_mode', U32(2), scratch)
                        dups=(U64*4)()
                        gpu.read(dups,scratch,ctypes.sizeof(dups))
                        if dups[0]!=1 or not dups[1]<=dups[2]<=2*dups[1] or dups[3]>dups[1]:
                            raise RuntimeError('invalid packed duplicate counters')
                        audit['packed_duplicate_bypass']=dict(datagrams=dups[1],native_fragments=dups[2],
                                                              whole_body_datagrams=dups[3])
                    if funded.tap1_rx:
                        gpu.run('tc_term_tap1_rx_stats',scratch)
                        tap1_counts=(U64*5)()
                        gpu.read(tap1_counts,scratch,40)
                        audit['tap1_rx']=dict(zip(('active','deferred_halves','restored_jobs',
                                                   'compact_loans','raw_fallbacks'),tap1_counts,strict=True))
                    audit['packed_tx_cache_bytes'] = packed_cache_bytes.value
                    audit['packed_pad_tx'] = packed_pad_tx
                if trace_body_receive:
                    gpu.run('tc_term_funded_body_rx_stats', scratch)
                    stats = (U64 * 8)()
                    gpu.read(stats, scratch, ctypes.sizeof(stats))
                    assert stats[0] == warp_body_receive and stats[1] + stats[2] <= row[13]
                    names = ('warp_enabled', 'fast_frames', 'scalar_frames', 'nonempty_turns',
                             'turns_above_budget', 'peak_visible_frames', 'service_ns', 'peak_service_ns')
                    audit['funded_body_receive'] = dict(zip(names, stats, strict=True))
                if packed_vote_log:
                    audit['vote_sync'] = vote_sync
                if stage_code_bytes:
                    gpu.run('tc_term_interior_stage_stats',scratch)
                    stage_stats=(U64*(8 if split_stripe else 7))()
                    gpu.read(stage_stats,scratch,ctypes.sizeof(stage_stats))
                    labels=('mode','capacity_pairs','prepared_ranges','valid_pairs','cache_hits','cache_misses','cached_payloads')
                    if split_stripe:
                        labels+=('native_stripe_splits',)
                    audit['ahead_interior_tx']=dict(zip(labels,stage_stats,strict=True),
                                                    code_bytes=stage_code_bytes,payload_bytes=stage_payload_bytes)
                if bulk_drain_turns:
                    audit['bulk_drain_turns']=bulk_drain_turns
                if native_waves:
                    gpu.run('tc_term_funded_native_tx_wave_stats', scratch)
                    native_counts = (U64 * 3)()
                    gpu.read(native_counts, scratch, ctypes.sizeof(native_counts))
                    audit['native_tx_waves'] = dict(waves=native_counts[0], records=native_counts[1], interior=native_counts[2])
                if tx_wave:
                    gpu.run('tc_term_funded_tx_wave_stats', scratch)
                    wave_counts = (U64 * 2)()
                    gpu.read(wave_counts, scratch, ctypes.sizeof(wave_counts))
                    audit['packed_tx_waves'] = dict(waves=wave_counts[0], records=wave_counts[1])
                    if os.getenv('TC_TERM_TEST_PACK_INGRESS') == '1':
                        packed = (U64 * 2)()
                        gpu.run('tc_term_funded_pack_ingress_stats', scratch)
                        gpu.read(packed, scratch, ctypes.sizeof(packed))
                        assert packed[0] == 1 and packed[1] > 0
                        audit['packed_ingress_tiles'] = dict(enabled=bool(packed[0]), pairs=packed[1])
                    if os.environ.get('TC_TERM_TX_WIRE_REFS') == '1':
                        refs = U64()
                        gpu.run('tc_term_funded_tx_wire_ref_stats', scratch)
                        gpu.read(ctypes.byref(refs), scratch, 8)
                        assert 0 < refs.value < wave_counts[1]
                        audit['packed_tx_references'] = refs.value
                audit['async_wal'] = async_wal
                audit['pinned_wal'] = pinned_wal
                audit['packed_vote_wal'] = packed_vote_log
                audit['tx_budget'] = tx_budget
                if tx_peer_run > 1:
                    audit['tx_peer_run'] = tx_peer_run
                audit['ordered_voter'] = ordered_voter
                audit['ready_after_init'] = ready_after_init
                audit['vote_first'] = vote_first
                audit['order_priority'] = order_priority
                audit['flush_durable_vote'] = flush_durable_vote
                audit['compact_order_poll'] = compact_poll
                if client_rounds:
                    audit['client_control_rounds'] = client_rounds
                if role == 0:
                    quorum_times = (U64 * (2*rows_out))()
                    quorum_device = gpu.alloc(max(8, ctypes.sizeof(quorum_times)))
                    gpu.run('tc_term_stream_quorum_times', quorum_device, threads=128, blocks=(rows_out+127)//128 or 1)
                    gpu.read(quorum_times, quorum_device, ctypes.sizeof(quorum_times))
                    audit['quorum_times'] = list(quorum_times)
                    if release:
                        release_times = (U64 * ends[-1])()
                        gpu.read(release_times, release, ctypes.sizeof(release_times))
                        audit['source_request_release_ns'] = list(release_times)
            widths = list(result[extra:extra+17])
            mode, interval, origin = result[extra+17:extra+20]
            assert mode == (args.prepare_policy == 'maximal') and interval == args.range_interval_ns
            if role < 4 and role != amnesia_role:  # TEST amnesia: its PREPAREs re-cover ranges (section 14)
                assert sum(widths) == row[8] and sum(i*k for i, k in enumerate(widths)) == n
            atomic_json(directory / f'result-{role}.json', dict(stats=row, receipts=list(result[16:extra-2]),
                                                               local_tips=local_tips, durable_prepare_widths=widths,
                                                               offer_origin=origin, wal=durable, udp=bridge.counters(),
                                                               outbound_mode=bridge.config.out_mode,
                                                               host_ready_ns=host_ready_ns, host_done_ns=host_done_ns,
                                                               flight_limit=flight.value,
                                                               **audit))
            if frag_trace is not None:
                frag_trace_dump(gpu, frag_trace, directory, role, bridge, 'end')
            if graph_order:
                gpu.api('cuGraphExecDestroy', ctypes.c_void_p)(order_exec)
            if pinned_wal or progress_host:
                free_host = gpu.api('cuMemFreeHost', ctypes.c_void_p)
                if pinned_wal:
                    free_host(wal_host)
                if progress_host:
                    free_host(progress_host)
            break
        if time.monotonic() > deadline:
            counts = (U64 * (8+4*n))()
            if funded:
                device = gpu.alloc(ctypes.sizeof(counts))
                gpu.run('tc_term_funded_stats', device)
                gpu.read(counts, device, ctypes.sizeof(counts))
            recovery_counts = None
            if recovery_out is not None:
                values = (U64 * 43)()
                gpu.run('tc_term_recovery_stats', recovery_out)
                gpu.read(values, recovery_out, ctypes.sizeof(values))
                recovery_counts = list(values)
            if funded:  # section 11: the state of the ranges this endpoint waits on
                try:
                    dump = (U64 * 256)()
                    device = gpu.alloc(ctypes.sizeof(dump))
                    gpu.run('tc_term_funded_stall_dump', device)
                    gpu.read(dump, device, ctypes.sizeof(dump))
                    extra = {}
                    if arrival_out is not None:
                        # Arrival: this role's view of the ranges it waits on, its wire slots (what it
                        # holds of each body: range, width, fragments) and its arrival counters
                        # (tests/testnet/cb/arrival_dump.py decodes them). Each read is independent.
                        scratch_dump = gpu.alloc(8 * 1024)
                        probes = [('tc_term_arrival_stall_dump', 1024), ('tc_term_arrival_stats', 32),
                                  ('tc_term_arrival_rx_drops', 11)]
                        if reply_repair:
                            probes.append(('tc_term_funded_api_repair_status', 4))
                        for name, words in probes:
                            try:
                                values = (U64 * words)()
                                gpu.clear(scratch_dump, 0, 8 * 1024)
                                gpu.run(name, scratch_dump)
                                gpu.read(values, scratch_dump, ctypes.sizeof(values))
                                extra[name] = list(values)
                            except RuntimeError as error:
                                extra[name] = str(error)
                        try:  # the first body refused for its root (section 14): what this role held
                            kept = (ctypes.c_ubyte * (80 + 16384))()
                            gpu.run('tc_term_arrival_mismatch', scratch_mismatch := gpu.alloc(ctypes.sizeof(kept)),
                                    threads=256, blocks=4)
                            gpu.read(kept, scratch_mismatch, ctypes.sizeof(kept))
                            flag, k_bad, total = struct.unpack_from('<3I', kept)
                            if flag:
                                extra['mismatch'] = dict(range=k_bad, total=total, recomputed=bytes(kept[16:48]).hex(),
                                                         proposed=bytes(kept[48:80]).hex(),
                                                         body=bytes(kept[80:80 + min(total, 16384)]).hex())
                        except RuntimeError as error:
                            extra['mismatch'] = str(error)
                        # What the completion test above waits on (stage B: the ranges in use, the
                        # local tips, execution's count and position, the reply outbox).
                        extra['completion'] = dict(
                            in_use=progress[18] if arrival_close else n, n=n, tips=local_tips,
                            stream_end=stream_end, rows=len(funded.rows), released=row[5])
                        def execution_status():
                            try:
                                gpu.api('cuCtxSetCurrent', ctypes.c_void_p)(gpu.context)  # this thread's context
                                read_execution_status()
                            except Exception as error:  # diagnostic only
                                extra['completion']['status_error'] = repr(error)
                        def read_execution_status():
                            sink = getattr(funded, 'sink', None)
                            if sink is None:
                                return
                            sink.run('tc_live_sink_status', funded.results)
                            extra['completion']['sink_status'] = funded.words(4)
                            if getattr(funded, 'receipts', None) is not None:
                                positions = (ctypes.c_uint32 * 2)()
                                funded.source.read(positions, funded.receipts, ctypes.sizeof(positions))
                                extra['completion']['receipt_positions'] = list(positions)
                            if getattr(funded, 'api_outbox', None) is not None:
                                from cb_term_api_gpu import outbox_complete
                                extra['completion']['outbox_complete'] = bool(
                                    outbox_complete(funded.source, funded.api_outbox, len(funded.rows)))
                        # A sink stream that never idles would block this read: bounded by a thread.
                        import threading
                        reader = threading.Thread(target=execution_status, daemon=True)
                        reader.start()
                        reader.join(5)
                        if gpu.endpoint_cleanup is not None:
                            gpu.endpoint_cleanup.callback(reader.join)
                    if frag_trace is not None:  # TC_TERM_FRAG_TRACE=1: the missing fragments, both traces written
                        extra['frag_trace'] = frag_trace_dump(gpu, frag_trace, directory, role, bridge, 'stall')
                    (directory / f'stall-dump-{role}.json').write_text(json.dumps(dict(
                        role=role, row=list(row), dump=list(dump), recovery=recovery_counts,
                        bridge_rx2=bridge.rx_diag2() if hasattr(bridge.lib, 'tc_bridge_rx_diag2') else None,
                        bridge_rx_mapped=bridge.rx_mapped_diag() if rx_mapped else None, **extra)))
                except RuntimeError:
                    pass
            raise RuntimeError(f'stream endpoint {role} timed out: {row}; bodies={list(counts[:8])}; bridge: {bridge.counters()}; recovery={recovery_counts}')
        if (idle_gate is not None and time.monotonic_ns() - idle_gate.last.value >= idle_gate.half_ns
                and idle_gate.rest(progress)):
            if observer_quiet_us:
                observer_idle_turns += 1
        elif observer_quiet_us:
            # The bridge reports only opaque DMA progress. Work already on
            # the device still gets a fresh lease after the bounded timer.
            if finished or bridge.counters()['copied_in'] <= row[13]:
                observer_idle_turns += 1
                time.sleep(observer_quiet_us / 1_000_000)
        elif poll_sleep:
            time.sleep(poll_sleep / 1_000_000)
