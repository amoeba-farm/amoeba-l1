"""The live listener (cb_live_term_gpu.py re-exports Live and optional_listener).

Live runs a funded validator's sink in the ordering module's context: it executes each committed range, signs and
checks results and receipts, and writes the validator's state at the term's end. Its background checkpoints are
cb_live_term_gpu.Checkpointer.
"""
import copy
from contextlib import nullcontext
import ctypes
import json
import os
import struct
from threading import Lock
import time
from pathlib import Path

from gpu_fixture_driver import Handle, U32, U64
from service_state import SETTLE_WORDS
from service_state import CREDIT_WORDS
from service_state import ORACLE_WORDS
from cb_live_term_openings import economics_bytes, listener_roles, transfer_opening


def optional_listener(bodies, args, gpu, store):
    path = os.environ.get('TC_TERM_LIVE_SINK')
    roles = listener_roles(os.environ.get('TC_TERM_LIVE_ROLE', '1'))
    if 'marketTransfer' in bodies.manifest and (not path or set(roles) != set(range(4))):
        raise ValueError('every transfer validator needs its funded execution sink')
    return Live(bodies, args, gpu, store, path) if path and args.role in roles else bodies


def market_word_count(manifest, market_cap, values):
    """The book readback's market words: a futures market's 4 x (1 + accounts + live), a TC_SPOT market's
    spot_state.market_words, a TC_UNIFIED chain's W (its word 9, contract 14.3: "how many it wrote", 14.9)."""
    if manifest.get('unified'):
        return int(values[9])
    if manifest.get('spot'):   # a TC_SPOT sink's export words (spot_state.words; core_b_spot.cuh export_market)
        import spot_state
        return spot_state.market_words(market_cap, values[2])
    return 4 * (1 + market_cap + values[2])
def _changed_spans(now, then):
    """[[start, end), ...] of the byte runs where `now` differs from `then` (equal lengths)."""
    spans, start = [], None
    for i, (a, b) in enumerate(zip(now, then)):
        if a != b and start is None:
            start = i
        elif a == b and start is not None:
            spans.append([start, i])
            start = None
    if start is not None:
        spans.append([start, len(now)])
    return spans


class Live:
    worm = None  # the worm runtime (worm_host.py), set at the end of __init__ when TC_TERM_WORM=1
    worm_stats = None
    worm_vm_stall = None  # a unified chain's worm stall check (worm_vm_host.py Stall), set in __init__
    oracle_ring = None  # the ring files (oracle_ring.py), when TC_TERM_ORACLE_RING, _CREDIT_RING or _MARK_RING is set
    checkpointer = None
    checkpoint_note = None
    checkpoint_closed = None
    public_archive = None

    def __init__(self, bodies, args, gpu, store, image):
        self.bodies, self.source, self.store = bodies, gpu, store
        self.sink_image = image
        self._bridge, self._bridge_args = None, args   # the bridge board (advance_bridge)
        self.sink = copy.copy(gpu)  # Same CUcontext, independent module globals.
        self.exec_worker = None
        self.exec_launch_stats = dict(configured_us=0, signals=0, rechecks=0)
        self.exec_launch_lock = None
        self.sink.module = gpu.claim_module(image)
        self.sink.check_stack()
        self.bilateral_mode=os.environ.get('TC_TERM_LIVE_BILATERAL')
        if self.bilateral_mode is not None:
            self.sink.run('tc_bilateral_control', U32(int(self.bilateral_mode)))
        self.key_radix=int(os.environ.get('TC_KEY_RADIX8','1'))
        self.joint_comb = '1' if self.key_radix else os.environ.get('TC_TERM_LIVE_JOINT_COMB')
        if self.joint_comb:
            self.sink.run('tc_live_joint_comb_mode', U32(int(self.joint_comb)))
        self.nonce_prefix = os.environ.get('TC_TERM_LIVE_NONCE_PREFIX')
        if self.nonce_prefix:
            self.sink.run('tc_live_sink_nonce_prefix_mode', U32(int(self.nonce_prefix)))
        self.stack_mode=os.environ.get('TC_TERM_LIVE_FIVE_STACK')
        if self.stack_mode is not None:
            self.sink.run('tc_stack_enable', U32(int(self.stack_mode)))
        if os.environ.get('TC_TERM_LIVE_C2_SERIAL') == '1':
            self.sink.run('tc_c2_grid_select', U32(1))
        self.results = gpu.alloc(256)
        self.state_bank_mode = int(os.environ.get('TC_TERM_TEST_STATE_BANK', '0'))
        self.sink.run('tc_live_sink_state_bank', U32(self.state_bank_mode), self.results, threads=1)
        assert self.words(3) == [self.state_bank_mode, 0, 0]
        self.body_prefix = int(os.environ['TC_TERM_MATERIALIZE_MODE'])
        denominator = int(os.environ.get('TC_TERM_TEST_DENOMINATOR_MODE', '0'))
        self.sink.run('tc_denominator_mode', U32(denominator), self.results, threads=1)
        assert self.words(1) == [denominator]
        fusion = int(os.environ.get('TC_TERM_TEST_RECEIPT_ROLLING_FUSION', '0'))
        self.sink.run('tc_live_receipt_rolling_fusion', U32(fusion), self.results, threads=1)
        assert self.words(5) == [fusion, 0, 0, 0, 0]
        self.sink.run('tc_live_sink_materialize_mode', U32(self.body_prefix), self.results, threads=1)
        assert self.words(1) == [self.body_prefix]
        self.sink.run('tc_live_key_radix8',U32(self.key_radix),self.results)
        if self.words(2)[0]!=self.key_radix: raise RuntimeError('key radix mode rejected')
        self.group_observed = os.environ.get('TC_TERM_GROUP_OBSERVED_SIGNERS', '0') == '1'
        if self.group_observed:
            self.sink.run('tc_live_observed_signers', U32(1), self.results, threads=1)
            if self.words(4) != [1, 0, 0, 0]:
                raise RuntimeError('GPU failed to initialize signer grouping')
        family_shape = os.environ.get('TC_TERM_SIGNATURE_FAMILY_WARPS', '0')
        self.family_warps = 2**32 - 2 if family_shape == 'auto' else int(family_shape)
        if self.family_warps:
            if not 0 < self.family_warps < 2**32 - 1:
                raise ValueError('invalid root signature warp count')
            self.sink.run('tc_live_signature_family_warps', U32(self.family_warps), self.results, threads=1)
            if self.words(3) != [self.family_warps, 0, 0]:
                raise RuntimeError('signature family scheduler initialization failed')
        self.verify_first = os.getenv('TC_TERM_VERIFY_FIRST_ON_REPLAY')
        if args.role == 0:
            self.verify_first = os.getenv('TC_TERM_LEADER_VERIFY_FIRST_ON_REPLAY', self.verify_first)
        if self.verify_first is not None:
            if self.verify_first not in ('0', '1', '2', '3', '5', '6', '8'):
                raise ValueError('verify-first on replay expects off (0), one clean range (1), measured replay cost (2), consecutive expensive ranges (3), forced verify-first (5), forced optimistic (6), or observed negatives (8)')
            self.sink.run('tc_live_verify_first_on_replay', U32(int(self.verify_first)), self.results, threads=1)
            if self.words(3) != [int(self.verify_first), 0, 0]:
                raise RuntimeError('GPU failed to initialize its replay scheduling policy')
        self.retry_facts = os.getenv('TC_TERM_TEST_SPARSE_RETRY_FACTS')
        if self.retry_facts is not None:
            if self.retry_facts not in ('0', '1'):
                raise ValueError('sparse retry facts mode must be 0 or 1')
            self.sink.run('tc_live_retry_facts', U32(int(self.retry_facts)), self.results, threads=1)
            if self.words(4) != [int(self.retry_facts), 0, 0, 0]:
                raise RuntimeError('sink refused sparse retry facts mode')
        self.dense_mode = int(os.environ.get('TC_TERM_DENSE_GROUP', '0'))
        self.sink.run('tc_live_dense_group', U32(self.dense_mode), self.results, threads=1)
        if self.words(1)[0] != self.dense_mode:
            raise RuntimeError('dense group mode did not initialize')
        self.private_key_workspace = os.environ.get('TC_TERM_LIVE_PRIVATE_KEY_WORKSPACE', '0') == '1'
        if self.private_key_workspace:
            self.sink.run('tc_live_sink_private_key_workspace', U32(1), self.results)
            if self.words(1) != [1]:
                raise RuntimeError('GPU declined the private key workspace')
        self.prepared_arithmetic = int(os.environ.get('TC_TERM_LIVE_PREPARED_ARITHMETIC', '0'))
        if self.prepared_arithmetic:
            self.sink.run('tc_live_sink_prepared_arithmetic', U32(self.prepared_arithmetic), self.results)
            if self.words(1) != [self.prepared_arithmetic]:
                raise RuntimeError('GPU declined the prepared arithmetic mode')
        stride = os.environ.get('TC_TERM_LIVE_ROLLING_CADENCE')
        if stride:
            stride = int(stride)
            if stride < 64 or stride & (stride - 1):
                raise ValueError('rolling cadence must be a power of two of at least 64')
            self.sink.run('tc_live_rolling_cut_stride', U32(stride), self.results)
            if self.words(1)[0] & 0xffffffff != stride:
                raise RuntimeError('requested rolling cadence was unavailable')
        self.rolling_cut_workers = os.environ.get('TC_TERM_LIVE_ROLLING_CUT_WORKERS')
        if self.rolling_cut_workers == '1':
            self.sink.run('tc_live_parallel_rolling_cuts')
        self.wide_base = os.environ.get('TC_TERM_LIVE_ED25519_WIDE_BASE') == '1'
        if self.wide_base:
            self.sink.run('tc_live_sink_ed25519_wide_base', self.results)
            if self.words(1) != [1]:
                raise RuntimeError('live execution did not install the wide fixed base')
        self.fixed_base_radix = os.environ.get('TC_TERM_LIVE_ED25519_RADIX')
        if self.fixed_base_radix:
            self.fixed_base_radix = int(self.fixed_base_radix)
            self.sink.run('tc_live_sink_fixed_radix', U32(self.fixed_base_radix), self.results)
            if self.words(1) != [self.fixed_base_radix]:
                raise RuntimeError('requested fixed-base radix was unavailable')
        self.sink.run('tc_live_sink_size', self.results)
        size = self.words(1)[0]
        self.spill = None
        self.mailbox_groups = args.role == 0 and os.environ.get('TC_TERM_TEST_MAILBOX_BODY_GROUPS') == '1'
        if self.mailbox_groups and (
                os.environ.get('TC_TERM_LIVE_EXEC_SPILL') != '1' or os.environ.get('TC_TERM_ARRIVAL') == '1'):
            raise ValueError('verified body groups need fixed ingress extents and the durable execution archive')
        if os.environ.get('TC_TERM_LIVE_EXEC_SPILL') == '1':
            gpu.run('tc_term_live_source_layout', self.results)
            if self.words(1)[0] != size:
                raise RuntimeError('ordering and execution mailbox layouts disagree')
            archive_bytes = sum((capacity + 15) & ~15 for capacity in bodies.arena_sizes)
            ring = int(os.environ.get('TC_TERM_RANGE_RING', '0') or 0)
            spill_slots = int(os.environ.get('TC_TERM_LIVE_EXEC_SPILL_SLOTS', '16' if ring else '64'))
            spill_stride = (max(bodies.arena_sizes) + 15) & ~15
            ring_bytes = spill_slots * spill_stride
            # The range ring (docs/runtime.md) executes from the bounded spill ring only: its ranges
            # are unbounded, whatever the R slots' own archive would take.
            if ring and spill_slots < 16:
                raise ValueError('the range ring needs TC_TERM_LIVE_EXEC_SPILL_SLOTS >= 16')
            if ring or (spill_slots >= 16 and len(bodies.arena_sizes) > spill_slots and ring_bytes < archive_bytes):
                self.spill = gpu.alloc(ring_bytes)
                gpu.run('tc_term_funded_execution_archive_ring', self.spill, U64(ring_bytes),
                        U32(spill_slots), U32(spill_stride), self.results)
                if self.words(1) != [1]:
                    raise RuntimeError('ordering refused bounded execution spill ring')
            else:
                self.spill = gpu.alloc(archive_bytes)
                gpu.run('tc_term_funded_execution_archive', self.spill, U64(archive_bytes))
            if self.mailbox_groups:
                group_stride = self.words(2)[1]
                if not group_stride:
                    raise RuntimeError('ordering image has no verified body groups')
                group_bytes = len(bodies.rows) * group_stride
                self.verified_groups = gpu.alloc(group_bytes)
                gpu.run('tc_term_funded_execution_groups', self.verified_groups, U64(group_bytes), self.results)
                if self.words(1) != [1]:
                    raise RuntimeError('ordering refused storage for verified body groups')
        self.box = gpu.alloc(size)
        gpu.clear(self.box, 0, size)

        def upload(data):
            ptr = gpu.alloc(len(data))
            gpu.write(ptr, ctypes.c_char_p(data), len(data))
            return ptr

        market_id = int(os.environ.get('TC_TERM_MARKET_ID', '7'))
        if market_id != 7:
            self.sink.run('tc_live_sink_set_market', U32(market_id), self.results)
        # Phase 2.1: bind shared Genesis<R> (reusing ordering's allocation in the same CUDA context)
        # and dynamically allocate this market's auth::State slot.
        self.market_state = None
        try:
            self.sink.run('tc_live_sink_bind_genesis', U64(0), U64(0), self.results)
            gen_bytes, state_bytes = self.words(2)
            if gen_bytes:
                shared = getattr(gpu, 'shared_genesis', None)
                if shared is None or getattr(gpu, 'shared_genesis_bytes', 0) != gen_bytes:
                    shared = gpu.alloc(gen_bytes)
                    gpu.shared_genesis = shared
                    gpu.shared_genesis_bytes = gen_bytes
                self.sink.run('tc_live_sink_bind_genesis', shared, U64(gen_bytes), self.results)
                if self.words(1) != [1]:
                    raise RuntimeError('execution listener refused shared genesis binding')
            if state_bytes:
                self.market_state = gpu.alloc(state_bytes)
                self.sink.run('tc_live_sink_bind_market_state', U32(0), U32(market_id),
                              self.market_state, U64(state_bytes), self.results)
                if self.words(1) != [1]:
                    raise RuntimeError('execution listener refused market state slot binding')
        except RuntimeError as exc:
            if 'cuModuleGetFunction' not in str(exc):
                raise

        m = bodies.manifest
        needs_ranges = m.get('capped') is not None or os.environ.get('TC_TERM_RANGES') == '1'
        if needs_ranges != self.sink.has_function('tc_live_sink_ranges'):
            raise ValueError('ranges opening disagrees with loaded CUDA module')
        section, group = transfer_opening(m)
        if (bool(group) != self.sink.has_function('tc_live_sink_transfer_recover') or
                bool(group) != gpu.has_function('tc_term_transfer_profile')):
            raise ValueError('transfer opening disagrees with loaded CUDA modules')
        if group:
            from bridge_validators import BOARD_BYTES, VERDICT_BYTES
            gpu.clear(self.results, 0, 56)
            self.sink.run('tc_live_sink_bridge_config', U64(0), U64(0), self.results, U64(0))
            abi = self.words(8)
            gpu.run('tc_term_transfer_profile', self.results)
            if (abi[1] != BOARD_BYTES or abi[4:6] != [3, VERDICT_BYTES] or
                    self.words(4) != [3, BOARD_BYTES, VERDICT_BYTES, abi[7]]):
                raise ValueError('market transfer requires bridge board ABI v3')
        self.corpus_dir = args.funded_corpus
        self.keys_dir = getattr(args, 'funded_keys', None)
        public = (args.funded_corpus / 'authority.bin').read_bytes()
        from service_state import authority_identity
        # The committee's SLH-DSA identity keys (docs/keys-and-identity.md): each term end is then signed
        # by this validator's identity key too (sign_end).
        self.identity = authority_identity(public)
        # Three terms, then one genesis collateral a root: 5 words for the 2-root image, 3 + R with
        # the many-account switch (the sink refuses a genesis whose root count is not its own).
        econ = economics_bytes(m, section)
        pub_ptr = upload(public)
        gen_ptr = upload(bytes.fromhex(m['genesis']))
        econ_ptr = upload(econ)
        group_ptr = upload(group) if group else None
        transfer_args = (U64(len(econ)), group_ptr, U64(len(group))) if group else ()
        if not group and self.sink.has_function('tc_live_sink_relist_end_fields'):
            transfer_args = (U64(len(econ)),)
        self.sink.run('tc_live_sink_init', self.box, U32(args.role), pub_ptr, U32(len(public)),
                      gen_ptr, econ_ptr, self.results, *transfer_args)
        if group_ptr is not None:
            gpu.free(group_ptr)
        gpu.free(pub_ptr)
        gpu.free(gen_ptr)
        gpu.free(econ_ptr)
        if self.words(1) != [0]:
            raise RuntimeError(f'public execution listener refused the funded genesis (opening reason {self.words(2)[1]})')
        self.end_leaves = None
        if os.environ.get('TC_SERVICE_OPENING') == '1':
            self.check_opening(gpu, args)
            if group and args.role < 4:
                from transfer_journal import Journal, outgoing_limits
                from transfer_replay import restore
                facts = Path(os.environ['TC_BRIDGE_FACTS'])
                journal = Journal(facts.parent/'transfer-journal'/f'v{args.role}.sqlite3')
                from bridge_validators import parse_group
                journal.check_files(bytes.fromhex(m['chain_id']), facts/f'v{args.role}', parse_group(group)['keys'][args.role],
                                    outgoing_limits(m['marketTransfer']))
                restore(self, journal, m, self.verified_opening_proof, args.role)
                self.transfer_store = journal
        if os.environ.get('TC_TERM_SERVICE_OPENING_SESSIONS', '1') == '1' and m.get('sessions'):
            # A carried session's key table (or lazy point) before the first range (core_b_live_sink.cu).
            gpu.clear(self.results, 0, 16)
            self.sink.run('tc_live_sink_open_sessions', self.results, threads=128, blocks=64)
            made, failed = self.words(2)
            if failed or made != len(m['sessions']):
                raise RuntimeError(f'carried sessions: {made} made, {failed} refused of {len(m["sessions"])}')
        self.follower_exec_mode = (os.getenv('TC_TERM_TEST_LEADER_FALLBACK_MODE') if args.role == 0 else
                                   os.getenv('TC_TERM_TEST_FOLLOWER_EXEC_MODE') if 0 < args.role < 4 else None)
        self.canonical_exec_label = 'leader_fallback_exec' if args.role == 0 else 'follower_exec'
        if self.follower_exec_mode is not None:
            self.follower_exec_mode = int(self.follower_exec_mode)
            if not 0 <= self.follower_exec_mode <= 3:
                raise ValueError('follower execution mode must be between 0 and 3')
            self.sink.run('tc_live_follower_exec_mode', U32(self.follower_exec_mode), self.results, threads=1)
            if self.words(1) != [self.follower_exec_mode]:
                raise RuntimeError('requested follower execution mode was unavailable')
        if getattr(args, 'test_roster', None):  # TEST ONLY (TC_TERM_TEST_ROSTER)
            from cb_term_funded_stream_gpu import patch_sink_roster
            patch_sink_roster(self.sink, args.test_roster, image)
        self.proof_tail = args.role == 0 and os.environ.get('TC_TERM_LIVE_PROOF_TAIL') == '1'
        if self.proof_tail:
            self.sink.run('tc_live_sink_proof_tail_enable')
        self.notice_address = None
        self.notice_observed = (0,) * 4
        use_notice = args.role == 0 and os.environ.get('TC_TERM_TEST_EXECUTION_NOTICE', '0') == '1'
        self.api_produced_wake = args.role == 0 and os.getenv('TC_TERM_TEST_API_PRODUCED_WAKE') == '1'
        if self.api_produced_wake and not use_notice:
            raise ValueError('API produced wake requires mapped leader execution notices')
        if use_notice:
            self.notice_address = ctypes.c_void_p()
            mapped = U64()
            alloc = gpu.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, U32)
            device_address = gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(U64), ctypes.c_void_p, U32)
            # The source uses slots 0, 8 and 16, plus 1 for an optional sealed-body notice. Both sink images
            # write a continuation pulse at index 32, on a fifth cache line.
            notice_count = (6 if self.api_produced_wake else 5) * 8
            notice_bytes = notice_count * ctypes.sizeof(U64)
            alloc(ctypes.byref(self.notice_address), notice_bytes, 2)
            ctypes.memset(self.notice_address, 0, notice_bytes)
            device_address(ctypes.byref(mapped), self.notice_address, 0)
            self.notice_words = (U64 * notice_count).from_address(self.notice_address.value)
            gpu.run('tc_term_live_execution_notice', mapped)
            self.sink.run('tc_live_sink_execution_notice', mapped)
            if self.api_produced_wake:
                produced_word = U64(mapped.value + 40 * ctypes.sizeof(U64))
                self.sink.run('tc_live_sink_api_produced_notice', produced_word, self.results, threads=1)
                if self.words(1) != [1]:
                    raise RuntimeError('leader sink refused the API publication notice')
        ack_placement = os.getenv('TC_TERM_LIVE_ACK_LOOKAHEAD', '0')
        if ack_placement not in ('0', '1', '2'):
            raise ValueError('ACK lookahead mode must be 0, 1 (root only), or 2 (market first)')
        leader_ack = os.environ.get('TC_TERM_LEADER_ACK_LOOKAHEAD', '0') == '1'
        self.ack_lookahead = int(ack_placement) if 0 < args.role < 4 or (args.role == 0 and leader_ack) else 0
        self.foreground_projection = self.ack_lookahead and os.environ.get('TC_TERM_FOREGROUND_PROJECTION') == '1'
        if self.foreground_projection:
            self.sink.run('tc_live_foreground_projection', U32(1), self.results, threads=1)
            if self.words(2) != [1, 0]:
                raise RuntimeError('foreground projection was not enabled')
        if self.ack_lookahead:
            if self.spill is None or not bodies.pinned_native:
                raise ValueError('ACK lookahead requires native durable readback and execution spill')
            self.sink.run('tc_live_ack_lookahead_stats', U32(self.ack_lookahead), self.results, threads=1)
            if self.words(12) != [1] + [0] * 10 + [self.ack_lookahead]:
                raise RuntimeError('execution listener did not enable ACK lookahead')
        gpu.run('tc_term_live_source_attach', self.box, U32(args.role))
        self.ingress_auth_mode = os.getenv('TC_TERM_TEST_INGRESS_SIGNATURES') if args.role == 0 else None
        if self.ingress_auth_mode is not None:
            if self.ingress_auth_mode not in ('0', '1', '2', '3'):
                raise ValueError('ingress signature mode must be 0 (off), 1 (inline), 2 (open-range stream), or 3 (uncommitted-range stream)')
            mode = int(self.ingress_auth_mode)
            config = ((self.sink, 'tc_live_ingress_auth_config'), (gpu, 'tc_term_ingress_auth_config'))
            shapes = []
            for module, kernel in config:
                module.run(kernel, U64(0), U64(0), U32(2), self.results)
                shapes.append(self.words(4))
            if shapes[0] != shapes[1] or shapes[0][3] or min(shapes[0][:3]) <= 0:
                raise RuntimeError(f'incompatible ingress signature memory layouts {shapes}')
            key_bytes, fact_bytes, slots = shapes[0][:3]
            keys = gpu.alloc(key_bytes)
            facts = gpu.alloc(fact_bytes * slots)
            gpu.clear(keys, 0, key_bytes)
            gpu.clear(facts, 0, fact_bytes * slots)
            for module, kernel in config:
                module_mode = min(mode, 1) if module is self.sink else mode
                module.run(kernel, keys, facts, U32(module_mode), self.results)
                if self.words(4) != [key_bytes, fact_bytes, slots, module_mode]:
                    raise RuntimeError(f'{kernel} did not bind the observed-key registry')
            self.ingress_auth_layout = dict(key_bytes=key_bytes, fact_bytes=fact_bytes, slots=slots)
            self.sink.run('tc_live_ingress_auth_owned_kat', self.results)
            if self.words(1) != [0]:
                raise RuntimeError('value-owned ingress verdict binding failed its device checks')
        self.api_outbox = None
        if bodies.api_source is not None:
            from cb_term_api_gpu import attach_outbox
            self.api_outbox = attach_outbox(gpu, self.sink)
        self.result_board = None
        if os.environ.get('TC_TERM_RESULT_CERTIFICATES') == '1':
            self.attach_result_board(gpu, args)
        self.proof_board = None
        self.proof_pass = None
        if self.api_outbox is not None and os.environ.get('TC_TERM_ROW_PROOFS') == '1':
            self.attach_row_proofs(gpu)
        self.receipts = None
        if os.environ.get('TC_TERM_LIVE_RECEIPT_CLIENT'):
            self.sink.run('tc_live_sink_receipt_size', self.results)
            size = self.words(1)[0]
            self.receipts = gpu.alloc(size)
            gpu.clear(self.receipts, 0, size)
            self.sink.run('tc_live_sink_receipt_attach', self.receipts)
            gpu.run('tc_term_receipt_source_attach', self.receipts)
            if os.environ.get('TC_TERM_LIVE_WITNESS_SHARD') == '1':
                self.sink.run('tc_live_sink_receipt_shard')
        self.private_prefix = args.role == 0 and os.environ.get('TC_TERM_TEST_PRIVATE_PREFIX') in ('0', '1')
        if self.private_prefix:
            mode = int(os.environ['TC_TERM_TEST_PRIVATE_PREFIX'])
            self.sink.run('tc_live_sink_private_gate_kat', self.results)
            if self.words(1) != [1]:
                raise RuntimeError('private prefix gate accepted a mismatched anchor or order count')
            self.sink.run('tc_live_sink_private_prefix', U32(mode), self.results)
            if self.words(3) != [mode, 0, 0]:
                raise RuntimeError('private prefix sink did not enter the requested mode')
        self.ready_preview_priority = args.role == 0 and os.getenv('TC_TERM_TEST_READY_PREVIEW_PRIORITY') == '1'
        if self.ready_preview_priority:
            self.sink.run('tc_live_sink_ready_preview_priority', U32(1), self.results, threads=1)
            if self.words(1) != [1]:
                raise RuntimeError('ready-preview priority requires an initialized reversible private leader')
        self.fast_commit_mode = int(os.getenv('TC_TERM_TEST_FAST_PRIVATE_COMMIT','0')) if args.role == 0 else 0
        self.fast_commit_stream = None
        if self.fast_commit_mode:
            if self.fast_commit_mode not in (1,2) or not self.private_prefix or not self.notice_address:
                raise ValueError('a narrow commit verifier requires the private prefix and execution notices')
            self.sink.run('tc_live_sink_fast_commit_mode', U32(self.fast_commit_mode), self.results)
            if self.words(6) != [self.fast_commit_mode,0,0,0,0,0]:
                raise RuntimeError('GPU declined the requested fast private commit mode')
            self.fast_commit_stream = gpu.stream(high_priority=True)
        self.execution_priority = (args.role == 0 or os.environ.get('TC_TERM_JOINT_PREP_ALL_HIGH') == '1') and os.environ.get('TC_TERM_LIVE_EXEC_PRIORITY') == '1'
        self.stream = gpu.stream(high_priority=self.execution_priority)
        self.mailbox_trace = os.environ.get('TC_TERM_LIVE_EXEC_TRACE') == '1'
        self.owner_retire = os.environ.get('TC_TERM_LIVE_OWNER_RETIRE') == '1'
        self.leases = int(os.environ.get('TC_TERM_LIVE_EXEC_LEASES', '1'))
        queued = os.environ.get('TC_TERM_LIVE_EXEC_LEASES_BY_ROLE')
        if queued:
            by_role = tuple(map(int, queued.split(',')))
            if len(by_role) != 4 or any(n not in (8, 16) for n in by_role):
                raise ValueError('expected four bounded execution lease budgets')
            self.leases = by_role[args.role]
        if not 1 <= self.leases <= (16 if queued else 8):
            raise ValueError('live execution lease must fit the bounded dispatch budget')
        role_blocks = os.environ.get('TC_TERM_LIVE_EXEC_BLOCKS_BY_ROLE')
        if role_blocks:
            blocks = tuple(map(int, role_blocks.split(',')))
            if len(blocks) != 4:
                raise ValueError('live dispatch needs one execution grid size per validator')
            self.blocks = blocks[args.role]
        else:
            self.blocks = int(os.environ.get('TC_TERM_LIVE_EXEC_BLOCKS', '8'))
        if self.blocks < 2:
            raise ValueError('live execution needs at least two blocks')
        self.eager = (os.environ.get('TC_TERM_LIVE_EAGER_EXEC') == '1'
                      and args.role in listener_roles(os.environ.get('TC_TERM_LIVE_EAGER_ROLES', 'all')))
        self.fused = os.environ.get('TC_TERM_LIVE_FUSED_EXEC') == '1'
        self.pipeline = (self.eager and os.environ.get('TC_TERM_LIVE_PIPELINED_PREVIEW') == '1'
                         and args.role in listener_roles(os.environ.get('TC_TERM_LIVE_PIPELINED_PREVIEW_ROLES', 'all')))
        self.drain_turns = int(os.environ.get('TC_TERM_LIVE_PREVIEW_DRAIN_TURNS', '1')) if self.pipeline else 1
        if self.pipeline and args.role == 0:
            self.drain_turns = int(os.getenv('TC_TERM_LIVE_LEADER_DRAIN_TURNS', self.drain_turns))
        self.continuation_depth = int(os.getenv('TC_TERM_LIVE_EXEC_CONTINUATION_DEPTH', '0')) if args.role == 0 else 0
        single_owner_drain = (self.continuation_depth, self.drain_turns, self.leases) == (1, 16, 8)
        if not 1 <= self.drain_turns <= self.leases and not single_owner_drain:
            raise ValueError('preview drain turns must fit the live execution lease')
        self.parallel_bodies = int(os.environ.get('TC_TERM_LIVE_PARALLEL_BODIES', '0')) if args.role == 0 else 0
        if self.parallel_bodies not in (0, 1, 2):
            raise ValueError('unsupported parallel body check mode')
        if self.parallel_bodies:
            self.sink.run('tc_live_sink_parallel_bodies_enable', U32(self.parallel_bodies))
        if self.leases > 8 and (not self.pipeline or self.drain_turns != 8):
            raise ValueError('queued continuation needs two bounded eight-turn drains')
        if self.notice_address and (not self.continuation_depth or self.proof_tail):
            raise ValueError('execution notice requires bounded leader drains with ordinary proof handling')
        if self.continuation_depth:
            schedule = (self.continuation_depth, self.drain_turns)
            if not self.pipeline or self.leases != 8 or schedule not in ((1, 16), (2, 8), (4, 4)):
                raise ValueError('event continuation requires sixteen queued turns in one, two, or four drains')
            self.turn_events = [Handle() for _ in range(self.continuation_depth)]
            self.submitted_drains = self.retired_drains = 0
            event_create = gpu.api('cuEventCreate', ctypes.POINTER(Handle), U32)
            self.record_drain = gpu.api('cuEventRecord', Handle, Handle)
            self.query_drain = getattr(gpu.library, 'cuEventQuery')
            self.query_drain.argtypes, self.query_drain.restype = (Handle,), ctypes.c_int
            for event in self.turn_events:
                event_create(ctypes.byref(event), 2)  # CU_EVENT_DISABLE_TIMING
        thread_widths = tuple(map(int, os.getenv('TC_TERM_TEST_EXEC_THREADS_BY_ROLE', '128,128,128,128').split(',')))
        if len(thread_widths) != 4 or not all(width in (128, 192, 256) for width in thread_widths):
            raise ValueError('unsupported execution thread width')
        self.exec_threads = thread_widths[args.role]
        self.exec_shared = 0
        role_mask = int(os.environ.get('TC_TERM_TEST_SHARED_ENDPOINT_ROLE_MASK', '0'))
        if (role_mask & (1 << args.role)) and len(bodies.manifest['collateral']) <= 1024:
            self.exec_shared = 16 * len(bodies.manifest['collateral'])
        self.deadline = time.monotonic() + args.timeout
        self.joint_stream = None
        self.joint_polled = os.environ.get('TC_TERM_JOINT_PREP_POLL') == '1'
        self.joint_start = False
        self.joint_notice = U32()
        if self.joint_comb in ('0', '1') and self.pipeline:
            self.sink.run('tc_live_sink_pipeline_drain', U32(self.drain_turns),
                          blocks=self.blocks, threads=self.exec_threads, cooperative=True, shared=self.exec_shared)
        if self.joint_comb == '1' and self.pipeline:
            self.sink.run('tc_live_joint_build_rows', threads=128, blocks=1)
            self.joint_signal = gpu.alloc(4)
            gpu.clear(self.joint_signal, 0, 4)
            self.sink.run('tc_live_joint_row_signal', self.joint_signal)
            self.joint_stream = gpu.stream()
        # The worm guard's slots (TC_WORM_GUARD sinks): the same assignment on every validator, before any range.
        from worm_host import assign_slots
        assign_slots(self)
        # Worm VM v2's opening (TC_WORM_VM cubins): the same on every validator, before any range; nothing unless
        # TC_TERM_WORM_VM_OPEN is set (a unified chain's engine bank: TC_TERM_UNIFIED_WORM_VM_OPEN) or the opening
        # carries a bank (`worm_vm`, installed by tc_live_sink_init; Slice 3: then it is checked and the leader's ticks
        # set) (worm_vm_host.py).
        if os.environ.get('TC_TERM_WORM_VM_OPEN') or os.environ.get('TC_TERM_UNIFIED_WORM_VM_OPEN') or m.get('worm_vm'):
            from worm_vm_host import open_bank as open_worm_vm
            print(f'worm vm: opened, manifest head {open_worm_vm(self, U32, U64)}', flush=True)
        from worm_vm_host import optional_watch as optional_worm_vm_watch
        self.worm_vm_watch = optional_worm_vm_watch(self)   # TEST evidence; None unless TC_TERM_WORM_VM_WATCH is set
        # The leader's idle ticks (worm_vm_host.py Arm): armed from its own sink's v2 bank; None on followers and
        # without an opening.
        from worm_vm_host import optional_arm as optional_worm_vm_arm
        self.worm_vm_arm = optional_worm_vm_arm(self, args.role)
        # A unified chain's engine worm (docs/worm.md 6.8): the card's worm work watched from
        # host memory, and a stall stops this validator loudly (worm_vm_host.py Stall); None on every other chain.
        from worm_vm_host import optional_stall as optional_worm_vm_stall
        self.worm_vm_stall = optional_worm_vm_stall(self)
        if group:
            # Preserve the executed slot rules with this vote holder's bodies. Replay never runs a maker model.
            from bridge_validators import write_whole
            write_whole(store/'transfer-opening.json', dict(genesis=m['genesis'], market=m['market'],
                        wormSlots=os.environ.get('TC_TERM_WORM_SLOTS', '')), durable=True)
        # The worm runtime (tensor/worm/README.md): None unless TC_TERM_WORM=1.
        from worm_host import optional as optional_worm, optional_stats
        self.worm = optional_worm(self, args.role)
        self.worm_stats = optional_stats(self, args.role)
        # The oracle's ring hand-in (oracle_ring.py; docs/oracle.md): the
        # service's close and settle rows posted into the sink's import ring before its first turn, then on polls.
        # Unset: nothing is imported or called. The leader's ordering module also gets the ring (it places a kind-7
        # request only when its ring holds that row, and ends the range after it).
        # TC_TERM_CREDIT_RING (docs/markets.md): the credit service's ring file, a second source
        # into the same ring (its credit import rows, op 7), its own PATH.posted.
        # TC_TERM_MARK_RING (service/mark_feed.py): the oracle mark's rows (op 5, OP_ORACLE_PRICE: the worm guard's
        # reference while the book is not two-sided), a third source into the same ring, its own PATH.posted.
        # TC_TERM_SECTION_RING (service/service_unified.py SectionFeed; contract 14.7): a unified chain's LIST, RETIRE
        # and ROLL rows, a fourth source into the same ring, its own PATH.posted.
        files = [f for f in (os.environ.get('TC_TERM_ORACLE_RING'), os.environ.get('TC_TERM_CREDIT_RING'),
                             os.environ.get('TC_TERM_MARK_RING'), os.environ.get('TC_TERM_SECTION_RING')) if f]
        ring_file = files[0] if len(files) == 1 else files
        if ring_file:
            from oracle_ring import attach as attach_oracle_ring
            attach_oracle_ring(self, ring_file, image, args.role, gpu if args.role == 0 else None)
        # Background checkpoints (docs/runtime.md): validators, a sink built with
        # them (an older one: noted, none taken).
        # A checkpoint never stops the chain: a sink without the kernels, or no card memory for the copy, leaves the
        # term running without them, said loudly (the term's report and a log line).
        interval = float(os.environ.get('TC_TERM_CHECKPOINT_S', '0') or 0)
        if interval > 0 and args.role < 4:
            try:
                self.checkpointer = Checkpointer(self, interval)
                if gpu.endpoint_cleanup is not None:
                    gpu.endpoint_cleanup.callback(self.checkpointer.close, True)
            except Exception as exc:     # e.g. a layout this driver does not read (ValueError): never stops the term
                if group:
                    raise RuntimeError('v7 checkpoint initialization failed') from exc
                self.checkpoint_note = f'unavailable: {exc}'
                print(json.dumps(dict(checkpoints='unavailable', validator=args.role, why=str(exc))), flush=True)
        if group:
            # tc_term_stream_init has assigned this ordering role. Check its persistent identity before readiness.
            from bridge_validators import BoardHost, board_config
            self._bridge = BoardHost(self, args, os.environ['TC_BRIDGE_DIR'], board_config())
            if args.role == 0:
                from transfer_public_archive import PublicArchive
                self.public_archive = PublicArchive(self)
                if gpu.endpoint_cleanup is not None:
                    gpu.endpoint_cleanup.callback(self.public_archive.close, True)
        report = gpu.vram_report(args.role) if getattr(gpu, '_owns_context', True) and hasattr(gpu, 'vram_report') else None
        if report is not None:      # TC_TERM_VRAM_REPORT=1 (TEST): this validator's card memory once set up
            print(json.dumps(report), flush=True)

    def launch_joint_worker(self):
        self.sink.launch_async(self.joint_stream, 'tc_live_joint_build_rows', threads=128, blocks=256)
        self.joint_start = True

    def arm_joint_worker(self):
        if self.joint_stream is None or self.joint_polled:
            return
        wait = self.source.api('cuStreamWaitValue32_v2', Handle, U64, U32, U32)
        wait(self.joint_stream, self.joint_signal, 1, 1)  # CU_STREAM_WAIT_VALUE_EQ
        self.launch_joint_worker()

    def arm_execution_worker(self):
        delay = int(os.environ.get('TC_TERM_TEST_SINK_LAUNCH_WAKE_US', '0')) if self.bodies.role == 0 else 0
        if not delay:
            return False
        if not (100 <= delay <= 4000 and self.notice_address and self.continuation_depth and self.owner_retire):
            raise ValueError('the sink launch worker requires mapped notices and an owner-retired continuation queue')
        from cb_term_stream_gpu import OpaqueLaunchWorker
        self.exec_launch_lock = Lock()

        def execution_notice():
            return tuple(self.notice_words[i] for i in (0, 8, 16, 24))

        def schedule_turns():
            with self.exec_launch_lock:
                if self.fast_commit_stream is not None and self.sink.stream_idle(self.fast_commit_stream):
                    self.sink.launch_async(self.fast_commit_stream,'tc_live_sink_fast_commit',threads=128)
                self.advance_drains()

        self.exec_launch_stats['configured_us'] = delay
        self.exec_worker = OpaqueLaunchWorker(self.sink, self.stream, execution_notice, (0,)*4,
                                              schedule_turns, delay*1000, 'execution-cuda-launch', queued=True)
        return True

    def close_checkpoints(self, wait=True):
        if self.public_archive:
            self.public_archive.close(wait)
        if self.checkpointer is not None:
            self.checkpoint_closed = self.checkpointer
            self.checkpoint_note, self.checkpointer = self.checkpointer.close(wait), None

    def credit_export(self):
        """Whether this term's sink is a TC_CREDIT one (its opening named the credit line, credit_opening): its export
        then ends with the credit line's CREDIT_WORDS words (service_state.py format v5). Never a spot market's (TC_SPOT
        refuses TC_CREDIT)."""
        return 'credit_owner' in self.manifest and not self.manifest.get('spot')

    def oracle_export(self):
        """Whether this term's sink is a TC_ORACLE_CASH one (its opening named the oracle totals, oracle_opening): its
        export then ends with the credit line and the oracle's ORACLE_WORDS words (service_state.py format v6). Never
        a spot market's."""
        return 'oracle_in' in self.manifest and not self.manifest.get('spot')

    def authority_words(self, gpu, values):
        """tc_live_sink_authority's words (export_state's second half), as a ctypes array."""
        transfer = 'marketTransfer' in self.manifest
        self.sink.run('tc_live_sink_authority', self.results, U64(7 if transfer else 2))
        # falcon: the Falcon sessions, each 113 key words more; paired: the moved roots with an SLH half, 4 words more;
        # deprecated: the market's deprecated schemes, 2 words more when there is one
        roots, sessions, opened, falcon, paired, deprecated = self.words(6)
        if opened == 2**64 - 1:
            raise RuntimeError('the sink cannot export its carried authority')
        count = 3 + 3 * roots + 9 * sessions + 113 * falcon + 114 * opened + 4 * paired + 4 + (2 if deprecated else 0) + \
            SETTLE_WORDS   # + the settlement record (v4)
        if self.manifest.get('relist'):
            count += 6
        if self.credit_export():
            count += CREDIT_WORDS                                                # + the credit line (v5)
        if self.oracle_export():
            count += ORACLE_WORDS                                                # + the oracle totals (v6)
        if transfer:
            need = self.words(7)[6]
            if need < count + 10:
                raise RuntimeError('invalid transfer section extent from sink')
            count = need
        authority = gpu.alloc(8 * count)
        self.sink.run('tc_live_sink_authority', authority, U64(count))
        carried = (U64 * count)()
        gpu.read(carried, authority, ctypes.sizeof(carried))
        gpu.free(authority)
        if transfer and carried[0] != roots:
            raise RuntimeError('transfer authority readback failed')
        if self.sink.has_function('tc_live_sink_ranges'):
            from service_state import market_accounts, range_section
            cap = market_accounts(roots)
            dense = (U64 * (5 + 8 * cap + values[2]))()
            block = gpu.alloc(ctypes.sizeof(dense))
            try:
                self.sink.run('tc_live_sink_ranges', block)
                gpu.read(dense, block, ctypes.sizeof(dense))
            finally:
                gpu.free(block)
            pool, sigma, spread, base, exposure = dense[:5]
            claims = {}
            for a in range(cap):
                for slot in range(8):
                    v = dense[5 + 8 * a + slot]
                    if v:
                        claims.setdefault(str(a), []).append([slot, v & 0xffffffff, ctypes.c_int32(v >> 32).value])
            orders = {str(values[4 + 4 * cap + 4 * i + 1]): pad for i, pad in enumerate(dense[5 + 8 * cap:]) if pad}
            capped = dict(pool=None if pool == (1 << 64) - 1 else pool, sigma=sigma, spread_bps=spread,
                          pool_pay_at_0=ctypes.c_int64(base).value, exposure=exposure, claims=claims, order_ranges=orders)
            trailer = range_section(capped, roots)
            return (U64 * (count + len(trailer) // 8)).from_buffer_copy(bytes(carried) + trailer)
        return carried

    def stop_execution_worker(self):
        worker = self.exec_worker
        if worker:
            self.exec_worker = None
            worker.close()
            if self.fast_commit_stream is not None:
                self.sink.stream_sync(self.fast_commit_stream)
            self.exec_launch_stats.update(signals=worker.signals, rechecks=worker.rechecks)
            worker.check()

    def __getattr__(self, key):
        return getattr(self.bodies, key)

    def words(self, n):
        result = (U64 * n)()
        self.source.read(result, self.results, ctypes.sizeof(result))
        return list(result)

    # Result certificates (docs/receipts.md): the keyless sink writes every executed
    # range's result on a board in this context; this validator's ordering module signs it with its hot key,
    # exchanges the votes with the other validators and, on the leader, sends each range's certificate with
    # its replies (pinned/ordering/.../core_b_result_certificate.cuh). The chain id slot: the manifest's chain_id.
    RESULT_COUNTS = ('signed', 'sent', 'received', 'verified', 'bad_signature', 'malformed', 'duplicate',
                     'conflict', 'mismatch', 'certified', 'asks_sent', 'asks_answered', 'inbox_full',
                     'withheld_votes', 'bad_row', 'reply_waits', 'certificates_sent', 'certificates_repaired',
                     'certificate_wait_ns', 'certificate_wait_max_ns')

    def attach_result_board(self, gpu, args):
        self.sink.run('tc_live_sink_result_board', U64(0), self.results)
        size = self.words(2)[0]
        self.result_board = gpu.alloc(size)
        gpu.clear(self.result_board, 0, size)
        self.sink.run('tc_live_sink_result_board', self.result_board, self.results)
        if self.words(2) != [size, 1]:
            raise RuntimeError('the execution sink refused the result board')
        # The chain id (docs/runtime.md: term 1's genesis id), signed into every certificate.
        chain = bytes.fromhex(self.manifest.get('chain_id') or self.manifest['genesis'])
        chain_ptr = gpu.alloc(32)
        gpu.write(chain_ptr, ctypes.c_char_p(chain), 32)
        gpu.run('tc_term_result_certificates', self.result_board, chain_ptr, self.results)
        gpu.free(chain_ptr)
        if self.words(2) != [1, size]:
            raise RuntimeError('the ordering module refused the result board (layouts differ?)')
        fault = os.environ.get('TC_TERM_TEST_RESULT_FAULT')  # TEST ONLY "role:range": sign a wrong state root
        if fault:
            role, at = map(int, fault.split(':'))
            if role == args.role:
                self.sink.run('tc_live_sink_result_fault', U32(at), self.results)
                if self.words(2)[0] != at:
                    raise RuntimeError('the execution sink refused the result fault')

    # Row proofs (docs/receipts.md; a TC_ROW_PROOFS=1 bundle): the leader's sink writes
    # each executed range's proofs on a board with an arena after it (TC_TERM_ROW_PROOF_BYTES, default 16 MiB), and
    # its ordering module sends them with the replies (core_b_row_proofs.cuh, core_b_external_api_proofs_tx.cuh).
    PROOF_COUNTS = ('ranges', 'rows', 'parts', 'bytes', 'unproven_rows', 'root_mismatch', 'arena_full',
                    'fill_overflow', 'tampered', 'build_ns', 'skipped', 'superseded', 'late', 'snapshot_ns')
    PROOF_SENT = ('parts_sent', 'ranges_sent', 'ranges_missing', 'parts_repaired', 'stale', 'waits')

    def attach_row_proofs(self, gpu):
        self.sink.run('tc_live_sink_row_proofs', U64(0), U64(0), self.results)
        board = self.words(2)[0]
        arena = int(os.environ.get('TC_TERM_ROW_PROOF_BYTES', str(16 << 20)))
        size = board + (arena + 15) // 16 * 16
        self.proof_extent = board, size-board
        self.proof_board = gpu.alloc(size)
        gpu.clear(self.proof_board, 0, board)
        self.sink.run('tc_live_sink_row_proofs', self.proof_board, U64(size), self.results)
        if self.words(2) != [board, 1]:
            raise RuntimeError('the execution sink refused the row proof board')
        gpu.run('tc_term_row_proofs', self.proof_board, self.results)
        if self.words(2) != [1, board]:
            raise RuntimeError('the ordering module refused the row proof board (layouts differ?)')
        tamper = os.environ.get('TC_TERM_TEST_ROW_TAMPER')  # TEST ONLY: a range; its rows' first proved one changed
        if tamper:
            self.sink.run('tc_live_sink_row_tamper', U32(int(tamper)), self.results)
            if self.words(1)[0] != int(tamper):
                raise RuntimeError('the execution sink refused the row tamper')
        self.proof_pass = None
        if os.environ.get('TC_TERM_ROW_PROOF_PASS', '1') == '1':
            self.attach_proof_pass(gpu)

    # The proof pass (core_b_live_sink.cu proof_pass; docs/runtime.md): the
    # execution job only copies what a range's proofs are built from into a ring of TC_TERM_ROW_PROOF_RING slots
    # (default 8, one executed range each); a cooperative kernel of TC_TERM_ROW_PROOF_BLOCKS blocks (default 8) on its
    # own stream builds every range taken and returns. This loop launches it whenever the proof stream is idle and the
    # ring has a range taken and not done (at most every TC_TERM_ROW_PROOF_POLL_US, default 200). No stream waits on
    # device memory: a stream blocked in cuStreamWaitValue32 stalled the leader's other streams that share its hardware
    # queue (first card run, 30 November: the leader hung at its first launches). TC_TERM_ROW_PROOF_PASS=0 builds
    # inline, in the execution job, as before.
    def attach_proof_pass(self, gpu):
        depth = int(os.environ.get('TC_TERM_ROW_PROOF_RING', '8'))
        blocks = int(os.environ.get('TC_TERM_ROW_PROOF_BLOCKS', '8'))
        # At least the outbox's OUTBOX_SLOTS (8, core_b_external_api.cuh): execution runs at most that far ahead of the
        # released replies, so a ring that deep never fills; a shallower one lets a lagging pass skip a range (it goes
        # out without proofs, SKIPPED in snapshot_row_proofs) and the gateway never releases its rows.
        if not 8 <= depth <= 64 or not 1 <= blocks <= 256:
            raise ValueError('row proof pass: TC_TERM_ROW_PROOF_RING is 8 (OUTBOX_SLOTS)..64, '
                             'TC_TERM_ROW_PROOF_BLOCKS 1..256')
        self.sink.run('tc_live_sink_row_proof_ring', U64(0), U32(0), self.results)
        head, slot, _ = self.words(3)
        ring = gpu.alloc(head + depth * slot)
        gpu.clear(ring, 0, head)
        self.sink.run('tc_live_sink_row_proof_ring', ring, U32(depth), self.results)
        if self.words(3) != [head, slot, 1]:
            raise RuntimeError('the execution sink refused the row proof pass ring')
        support = ctypes.c_int()
        gpu.attribute(ctypes.byref(support), 95, 0)  # CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH
        if not support.value:
            raise RuntimeError('row proof pass: no cooperative launch on this card')
        words_ptr = gpu.alloc_host(ctypes.sizeof(U32) * 4)
        words = (U32 * 4).from_address(words_ptr.value)
        self.proof_pass = dict(ring=ring, depth=depth, blocks=blocks, slot_bytes=slot, stream=gpu.stream(),
                               words_ptr=words_ptr, words=words, launches=0, polls=0, next=0.0, released=False,
                               notice=(0, 0),
                               poll=int(os.environ.get('TC_TERM_ROW_PROOF_POLL_US', '200')) / 1e6)

    def proof_ring_words(self):
        p = self.proof_pass
        if p['words_ptr'] is not None:
            self.source.copy_dtoh_async(p['words_ptr'], p['ring'], ctypes.sizeof(p['words']), p['stream'])
            self.source.stream_sync(p['stream'])
        else:
            self.source.read(p['words'], p['ring'], ctypes.sizeof(p['words']))
        return list(p['words'])  # gate, taken, done, depth

    def advance_proofs(self):
        """Launch the pass when its stream is idle and a range is taken and not yet built."""
        p = self.proof_pass
        if p is None or p['released']:
            return
        stamp = ((int(self.notice_words[32]), int(self.notice_words[40]) if self.api_produced_wake else 0)
                 if self.notice_address else None)
        signaled = stamp is not None and stamp != p['notice']
        now = time.monotonic()
        if not signaled and now < p['next']:
            return
        if not self.sink.stream_idle(p['stream']):
            if not signaled:
                p['next'] = now + p['poll']
            return
        p['next'] = now + p['poll']
        if stamp is not None:
            p['notice'] = stamp
        p['polls'] += 1
        _, taken, done, _ = self.proof_ring_words()
        if taken != done:
            self.sink.launch_cooperative_async(p['stream'], 'tc_live_sink_row_proof_pass', blocks=p['blocks'], threads=128)
            p['launches'] += 1

    def release_row_proofs(self):
        """The term's end (execution has stopped): build what is left, then wait for the proof stream."""
        p = self.proof_pass
        if p is None or p['released']:
            return
        p['released'] = True
        self.sink.stream_sync(p['stream'])
        _, taken, done, _ = self.proof_ring_words()
        if taken != done:
            self.sink.launch_cooperative_async(p['stream'], 'tc_live_sink_row_proof_pass', blocks=p['blocks'], threads=128)
            p['launches'] += 1
            self.sink.stream_sync(p['stream'])
        if p['words_ptr'] is not None:
            self.source.free_host(p['words_ptr'])
            p['words_ptr'] = None
            p['words'] = (U32 * 4)()

    def row_proof_stats(self):
        self.release_row_proofs()
        self.sink.run('tc_live_sink_row_proof_stats', self.results)
        n = len(self.PROOF_COUNTS)
        sink = self.words(n + 4)
        stats = dict(zip(self.PROOF_COUNTS, sink[:n], strict=True), fill_pool_overflow=sink[n])
        if self.proof_pass is not None:
            p = self.proof_pass
            stats['pass'] = dict(ring=sink[n + 1], taken=sink[n + 2], done=sink[n + 3], blocks=p['blocks'],
                                 launches=p['launches'], polls=p['polls'], slot_bytes=p['slot_bytes'])
        out = self.source.alloc(64)
        self.source.clear(out, 0, 64)
        self.source.run('tc_term_row_proof_stats', out)
        values = (U64 * len(self.PROOF_SENT))()
        self.source.read(values, out, ctypes.sizeof(values))
        stats.update(zip(self.PROOF_SENT, list(values), strict=True))
        return stats

    def result_stats(self):
        out = self.source.alloc(512)
        self.source.clear(out, 0, 512)
        self.source.run('tc_term_result_stats', out)
        values = (U64 * (8 + len(self.RESULT_COUNTS) + 4))()
        self.source.read(values, out, ctypes.sizeof(values))
        values = list(values)
        stats = dict(zip(('enabled', 'who', 'signed_next', 'sent_next', 'certified_floor', 'diverged', 'diverged_at',
                          'board_produced'), values[:8], strict=True))
        stats.update(zip(self.RESULT_COUNTS, values[8:8 + len(self.RESULT_COUNTS)], strict=True))
        stats['verified_by'] = values[8 + len(self.RESULT_COUNTS):]
        self.sink.run('tc_live_sink_result_fault', U32(0xffffffff), self.results)
        stats['test_fault'] = dict(zip(('from', 'rows'), self.words(2), strict=True))
        # Per range: the certificate's signers as this validator holds them (range ring: the last R - 1 signed
        # ranges, from certificate_signers_from; older slots hold later ranges).
        masks = []
        row = (ctypes.c_ubyte * 160)()
        ring = getattr(self.bodies, 'ring', 0) or 0
        first = max(0, values[2] - (ring - 1)) if ring else 0
        stats['certificate_signers_from'] = first
        for k in range(first, values[2]):
            self.source.run('tc_term_result_range', U32(k), out)
            self.source.read(row, out, 160)
            masks.append(struct.unpack_from('<I', bytes(row))[0])
        stats['certificate_signers'] = masks
        return stats

    def book_words(self, market_cap, orders):
        """tc_live_sink_book's words at most: a futures market's 4 x (1 + accounts + orders), a TC_SPOT market's
        spot_state.market_words (13 + 6 x accounts + 4 x orders), a TC_UNIFIED chain's EXPORT_WORDS_MAX (contract 14.9:
        10 + 6A + 8 DIRECTORY + SECTIONS (30 + 4 ORDERS) + FUTURE_SLOTS x 2A, contract 18; the engine's SECTIONS,
        DIRECTORY and futures slots from TC_TERM_UNIFIED_SECTIONS, TC_TERM_UNIFIED_DIRECTORY and
        TC_TERM_UNIFIED_FUTURE_SLOTS, the contract's defaults 8, 256 and one a section when unset)."""
        if self.manifest.get('unified'):
            import unified_state
            future = os.environ.get('TC_TERM_UNIFIED_FUTURE_SLOTS')
            return unified_state.export_words_max(
                market_cap, int(os.environ.get('TC_TERM_UNIFIED_DIRECTORY') or unified_state.DIRECTORY_DEFAULT),
                int(os.environ.get('TC_TERM_UNIFIED_SECTIONS') or unified_state.SECTIONS_DEFAULT), orders,
                int(future) if future else None)
        if self.manifest.get('spot'):
            import spot_state
            return spot_state.market_words(market_cap, orders)
        return 4 * (1 + market_cap + orders)

    def export_state(self, gpu, values, market_cap, book_words, last_row, stop=None, ranges=None):
        """Write this validator's state export (service_state.write_export): the book words `values`
        (tc_live_sink_book, already checked against `last_row`'s state root), then the committed authority."""
        from service_state import write_export
        market_words = market_word_count(self.manifest, market_cap, values)
        if market_words > book_words:
            raise RuntimeError('live CBX resting order count exceeds the exported book')
        carried = self.authority_words(gpu, values)
        # A TC_WORM_VM market's opened v2 bank, last (worm_vm_host.export_words; none otherwise: Slice 3).
        from worm_vm_host import export_words as worm_vm_words
        bank = worm_vm_words(self, gpu)
        from service_state import FORMAT, FORMAT_V5, FORMAT_V6, FORMAT_V7
        export_format = FORMAT_V6 if self.oracle_export() else FORMAT_V5 if self.credit_export() else FORMAT
        if 'marketTransfer' in self.manifest:
            export_format = FORMAT_V7
        if self.manifest.get('spot'):
            from service_state import FORMAT_SPOT
            export_format = FORMAT_SPOT
        if self.manifest.get('unified'):
            from service_state import FORMAT_UNIFIED
            export_format = FORMAT_UNIFIED
        return write_export(self.bodies.store.parent, self.bodies.role,
                            list(values[:market_words]) + list(carried) + bank,
                            self.manifest['genesis'], self.manifest.get('market'), market_cap, last_row,
                            stop=stop, ranges=ranges, format=export_format)

    def opened_check(self, gpu):
        """What the state root binds of the term's OPENs (tc_live_sink_opened_check): the root, the same state's root
        with no OPEN, and the opened root (equal roots exactly when no OPEN applied this term)."""
        roots = gpu.alloc(96)
        self.sink.run('tc_live_sink_opened_check', self.results, roots)
        three = (ctypes.c_ubyte * 96)()
        gpu.read(three, roots, 96)
        gpu.free(roots)
        computed, = self.words(1)
        return dict(computed=bool(computed), state_root=bytes(three[:32]).hex(), without_opened=bytes(three[32:64]).hex(),
                    opened_root=bytes(three[64:]).hex())

    # The term-end statement and the opening check (docs/runtime.md;
    # core_b_live_sink.cu): the card checks, the host only hands over the proof's bytes and keeps scratch buffers.
    OPENING_REASONS = {1: 'no proof', 2: 'the book is no state', 3: 'the proof is malformed',
                       4: "the configuration's network field does not commit to this opening and end",
                       5: 'the opening is not the signed one', 6: 'the root keys are not the signed ones',
                       7: "the previous term's hot-key grants do not check", 8: 'a signature does not verify',
                       9: 'the signers are below the quorum',
                       10: "this genesis's committee is not the signed next validator set",
                       11: 'an SLH identity signature does not verify', 12: 'the SLH signers are below the quorum',
                       13: 'a deprecated scheme without the ending committee\'s SLH signatures',
                       14: 'the adoption record does not match this opening and its proof'}

    def check_opening(self, gpu, args):
        """Before anything executes: the sink verifies its opening on the card against the previous term's term-end
        statements (opening-proof.bin in the corpus) and refuses to execute otherwise (it holds local.error until
        then). A sink built before the check has no kernel for it (and no such hold)."""
        from commitment_v2_model import market_orders
        roots = len(self.manifest['collateral'])
        leaves, pairs = gpu.alloc(32 * roots), gpu.alloc(16 * market_orders(roots))
        try:
            self.sink.run('tc_live_sink_root_leaves', leaves, threads=128, blocks=256)
        except RuntimeError as exc:
            if 'cuModuleGetFunction' not in str(exc) or 'marketTransfer' in self.manifest:
                raise
            print(json.dumps(dict(opening_check='unavailable', validator=self.bodies.role)), flush=True)
            return
        self.end_leaves, self.end_pairs = leaves, pairs
        path = args.funded_corpus / 'opening-proof.bin'
        proof = path.read_bytes() if path.exists() else b''
        if self.manifest.get('adoption'):
            # An adoption term (the unified contract 16.4): the record of the spot chain it
            # adopts, handed to the sink before its check, which wraps the opening's digest with it and checks it.
            from unified_adopt import record_of
            record = record_of(self.manifest['adoption'])
            if not self.sink.has_function('tc_live_sink_adoption'):
                raise RuntimeError('an adoption term needs a unified sink with tc_live_sink_adoption')
            rptr = gpu.alloc(len(record))
            gpu.write(rptr, ctypes.c_char_p(record), len(record))
            self.sink.run('tc_live_sink_adoption', rptr, U64(len(record)), self.results)
            gpu.free(rptr)
            loaded, = self.words(1)
            print(json.dumps(dict(adoption_record=dict(validator=self.bodies.role, refused=loaded))), flush=True)
            if loaded:
                raise RuntimeError(f'the sink refused the adoption record ({loaded})')
        ptr = gpu.alloc(max(8, len(proof)))
        if proof:
            gpu.write(ptr, ctypes.c_char_p(proof), len(proof))
        self.sink.run('tc_live_sink_check_opening', ptr, U32(len(proof)), leaves, pairs,
                      self.results)
        gpu.free(ptr)
        reason, weight, quorum = self.words(3)
        if not reason:
            self.verified_opening_proof = proof
        verdict = dict(validator=self.bodies.role, reason=reason, why=self.OPENING_REASONS.get(reason),
                       weight=weight, quorum=quorum, genesis=self.manifest['genesis'])
        print(json.dumps(dict(opening_check=verdict)), flush=True)
        if reason:
            from service_state import atomic_write
            atomic_write(self.bodies.store.parent / f'opening-refused-{self.bodies.role}.json',
                         json.dumps(verdict).encode())
            raise RuntimeError(f'the sink refused its opening: {verdict["why"] or reason}')

    def sign_end(self, gpu):
        """The term-end statement over this validator's committed state (after its export): the sink's fields, the
        ordering module's hot-key signature, both on the card; written as end-{v}.json. The next validator set is
        the run directory's next-validators.json (written when the term is ready and again just
        before its close; its digest checked), else this committee. None without the check."""
        if self.end_leaves is None:
            return None
        from service_state import END_MESSAGE_BYTES, NEXT_SET_FILE, SET_BYTES, read_next_set, write_end_statement
        self.sink.run('tc_live_sink_root_leaves', self.end_leaves, threads=128, blocks=256)  # an OPEN adds a key
        # A deprecation this validator's operator asks the next term to start with (service.py: POST
        # /v1/l1/admin/deprecate writes it into the run directory): the card adds it to the set its export hash binds,
        # one way, when the committee has identity keys (tc_live_sink_end_fields).
        add = 0
        request = self.bodies.store.parent / 'next-deprecation.json'
        if request.exists():
            try:
                add = int(json.loads(request.read_text()).get('add') or 0)
            except (ValueError, TypeError, json.JSONDecodeError):
                add = 0
        # The handover lock (validator_keys.next_set_lock) from reading the set to writing the statement: the gateway
        # never replaces the set between them (it checks for a statement and writes the set under the same lock).
        from validator_keys import next_set_lock
        import multihost
        link = multihost.current()
        # On separate hosts (multihost.py) the lock is the gateway's, held at the hub from handing this driver the set
        # to its statement being in the gateway's run directory; the set is written here first, as the gateway wrote it.
        with (next_set_lock(self.bodies.store.parent) if link is None else link.seal()) as granted:
            path = self.bodies.store.parent / NEXT_SET_FILE
            if link is not None:
                handed, put_statement = granted
                if handed is None:
                    path.unlink(missing_ok=True)
                else:
                    from service_state import atomic_write
                    atomic_write(path, handed.encode())
            section, identities = read_next_set(path, identities=True)
            section = section or b''
            if len(section) != SET_BYTES and path.exists():
                print(json.dumps(dict(term_end_statement=self.bodies.role, next_validators='unreadable: this committee')), flush=True)
            approved = os.environ.get('TC_TERM_TRANSFER_ACTIVATION')
            from service_state import requested_relist, relist_words
            try:
                proposal = requested_relist(self.manifest)
            except (ValueError, TypeError, KeyError, OSError) as error:
                print(json.dumps(dict(term_end_statement=self.bodies.role, signed=False, reason=str(error))), flush=True)
                return None

            def end_fields(fields, next_set):
                args = (self.end_leaves, self.end_pairs, next_set, U32(add), fields)
                if proposal is not None:
                    if approved:
                        raise ValueError('cannot change registry and weekly contract in the same term end')
                    raw = struct.pack('<5Q', *relist_words(proposal))
                    record = gpu.alloc(len(raw))
                    try:
                        gpu.write(record, ctypes.c_char_p(raw), len(raw))
                        self.sink.run('tc_live_sink_relist_end_fields', *args, record)
                    finally:
                        gpu.free(record)
                elif approved and 'marketTransfer' in self.manifest:
                    # An activated (v7) chain's registry upgrade (docs/markets.md):
                    # the approved G' adds markets to the running registry G; the card checks it again
                    # (core_b_transfer_activation.cuh upgrade) and signs nothing on a refusal (ok 0).
                    from bridge_validators import group_upgrade, parse_group, board_config, sha
                    public = self._bridge.bridge_public if self._bridge else getattr(self, 'bridge_public', None)
                    group = Path(approved).read_bytes()
                    running = bytes.fromhex(self.manifest['marketTransfer']['group'])
                    registry, config = parse_group(group), board_config()
                    group_upgrade(running, group)
                    if (public is None or not self.sink.has_function('tc_live_sink_upgrade_transfer') or
                            sha(running).hex() != config.get('transferGroup') or
                            sha(group).hex() != config.get('transferUpgrade') or
                            registry['program'].hex() != config['program'] or registry['mint'].hex() != config['mint'] or
                            registry['keys'][self.bodies.role] != public):
                        raise ValueError('registry upgrade differs from validator custody, role or bundle')
                    registry_ptr = gpu.alloc(len(group))
                    try:
                        gpu.write(registry_ptr, ctypes.c_char_p(group), len(group))
                        self.sink.run('tc_live_sink_upgrade_transfer', *args, registry_ptr, U64(len(group)))
                    finally:
                        gpu.free(registry_ptr)
                elif approved:
                    from bridge_validators import term_activation_proofs, parse_group, board_config, sha
                    public = self._bridge.bridge_public if self._bridge else getattr(self, 'bridge_public', None)
                    if 'marketTransfer' in self.manifest or public is None:
                        raise ValueError('activation requires a base-format predecessor and its validator bridge')
                    group = Path(approved).read_bytes()
                    registry, config = parse_group(group), board_config()
                    if (sha(group).hex() != config.get('transferGroup') or registry['program'].hex() != config['program'] or
                            registry['mint'].hex() != config['mint'] or registry['keys'][self.bodies.role] != public):
                        raise ValueError('activation registry differs from validator custody or role')
                    proofs = term_activation_proofs(self.manifest, self.bodies.role)
                    registry_ptr = gpu.alloc(len(group))
                    proof_ptr = gpu.alloc(len(proofs)) if proofs else U64(0)
                    try:
                        gpu.write(registry_ptr, ctypes.c_char_p(group), len(group))
                        if proofs:
                            gpu.write(proof_ptr, ctypes.c_char_p(proofs), len(proofs))
                        self.sink.run('tc_live_sink_activate_transfer', *args, registry_ptr, U64(len(group)),
                                      proof_ptr, U64(len(proofs)))
                    finally:
                        if proofs:
                            gpu.free(proof_ptr)
                        gpu.free(registry_ptr)
                elif os.environ.get('TC_TERM_SPOT_TERMINAL') == '1':
                    # The spot chain's terminal term end (the unified contract 16.2): the
                    # export hash is the adoption digest A, so no later spot term can open; the unified chain adopts it.
                    if proposal is not None or approved:
                        raise ValueError('a terminal term end carries no relist and no registry change')
                    if not self.manifest.get('spot') or not self.sink.has_function('tc_live_sink_end_terminal'):
                        raise ValueError('a terminal term end needs a spot market on a TC_SPOT_TERMINAL bundle')
                    self.sink.run('tc_live_sink_end_terminal', *args)
                else:
                    self.sink.run('tc_live_sink_end_fields', *args)

            def sign(next_set):
                """One statement over `next_set` (U64(0): this committee): the sink's fields, then the ordering module's
                hot-key signature; (the fields, out) as read back."""
                fields, out = gpu.alloc(192), gpu.alloc(8 + END_MESSAGE_BYTES + 64)
                end_fields(fields, next_set)
                signed_fields = (ctypes.c_ubyte * 192)()
                gpu.read(signed_fields, fields, 192)
                self.source.run('tc_term_end_sign', fields, out, threads=32)
                raw = (ctypes.c_ubyte * (8 + END_MESSAGE_BYTES + 64))()
                gpu.read(raw, out, ctypes.sizeof(raw))
                return bytes(signed_fields), bytes(raw)

            signed_fields, raw = self.checked_statement(gpu, sign, section, identities)
            if raw is None:
                return None
            deprecated = struct.unpack_from('<I', signed_fields, 176)[0]
            if add and deprecated & add != add:
                print(json.dumps(dict(term_end_statement=self.bodies.role, deprecation_refused=add,
                                      why='this committee has no identity keys')), flush=True)
            ok, signer = struct.unpack_from('<II', raw)
            if not ok or signer != self.bodies.role:
                print(json.dumps(dict(term_end_statement=self.bodies.role, signed=False)), flush=True)
                return None
            message, signature = raw[8:8 + END_MESSAGE_BYTES], raw[8 + END_MESSAGE_BYTES:]
            slh = None
            if self.identity is not None:
                # The same message, signed by this validator's identity key (its key holder, on its card; TEST its recipe
                # seed): the next term's sinks need more than two thirds of the weight under them for a deprecated scheme.
                from validator_keys import identity_sign
                try:
                    slh = identity_sign(self.corpus_dir, self.keys_dir, signer, message)
                except (OSError, RuntimeError, ValueError) as error:
                    print(json.dumps(dict(term_end_statement=signer, slh='unsigned', error=str(error)[:200])), flush=True)
            write_end_statement(self.bodies.store.parent, signer, message, signature, slh, deprecated, proposal)
            if link is not None:
                put_statement(json.loads((self.bodies.store.parent / f'end-{signer}.json').read_text()))
        print(json.dumps(dict(term_end_statement=signer, position=struct.unpack_from('<Q', message, 96)[0],
                              export_hash=message[136:168].hex())), flush=True)
        return message.hex()

    # The next validator set a statement names is known here: next-validators.json, its digest checked. The card hashes
    # the set from a device buffer this driver allocates and fills at the term's end, single-threaded and only after the
    # opening digest of the whole state, so a write into that buffer from elsewhere on the card in between is signed as
    # an unknown set. On 11 December (NANDX-27Q1 term 10, the shared card host) validator 3 signed 3bf1a32f.. for the
    # published 5e401093..: its hot-key signature verifies over that message, so the card hashed foreign bytes. A
    # statement is written only over the digest the host expects; a refused attempt's buffers stay allocated (never
    # handed out again while their writer may still be at work), the attempt is repeated once in fresh buffers and the
    # run log gets the evidence: the buffer's address, the byte spans that changed and what the card signed.
    STATEMENT_ATTEMPTS = 2

    def checked_statement(self, gpu, sign, section, identities):
        """sign(next_set) -> (fields, out) as read back, checked: the out's message names the next validator set
        `section`/`identities` (service_state.validator_set_hash). (fields, out), or (None, None) when no attempt
        signed it. Without a readable set (U64(0): this committee) and for a statement the card refused (ok 0) there is
        nothing to compare."""
        from service_state import NEXT_BYTES, SET_BYTES, next_buffer, validator_set_hash
        if len(section) != SET_BYTES:
            return sign(U64(0))
        uploaded = next_buffer(section, identities)
        expected = validator_set_hash(section, identities)
        role = self.bodies.role
        for attempt in range(1, self.STATEMENT_ATTEMPTS + 1):
            next_set = gpu.alloc(NEXT_BYTES)
            gpu.write(next_set, ctypes.c_char_p(uploaded), NEXT_BYTES)
            fields, out = sign(next_set)
            signed = out[8 + 200:8 + 232]        # the message's next validator set (service_state.end_fields)
            if not struct.unpack_from('<I', out)[0] or signed == expected:
                if attempt > 1:
                    print(json.dumps(dict(term_end_statement=role, next_set_check='signed after a retry',
                                          attempt=attempt)), flush=True)
                return fields, out
            held = (ctypes.c_ubyte * NEXT_BYTES)()
            gpu.read(held, next_set, NEXT_BYTES)
            held = bytes(held)
            flag = held[SET_BYTES:SET_BYTES + 8] != bytes(8)
            print(json.dumps(dict(
                term_end_statement=role, next_set_check='differs', attempt=attempt, address=hex(next_set.value),
                expected=expected.hex(), signed=signed.hex(), fields=fields[144:176].hex(),
                # What the card's hash of the buffer gives now: equal to `signed` when the bytes changed before it read
                # them, else they changed later or the fields did.
                held=validator_set_hash(held[:SET_BYTES], held[SET_BYTES + 8:] if flag else None).hex(),
                changed=_changed_spans(held, uploaded)[:16])), flush=True)
        print(json.dumps(dict(term_end_statement=role, signed=False,
                              reason='the card did not sign the next validator set it was given')), flush=True)
        return None, None

    def executed(self):
        """(error, ranges executed, their end position) from the sink, between its launches."""
        with self.exec_launch_lock if self.exec_launch_lock is not None else nullcontext():
            self.sink.stream_sync(self.stream)
            self.sink.run('tc_live_sink_status', self.results)
            error, _, count, position = self.words(4)
        return error, count, position

    def stop_export(self, gpu, reason):
        """A service term that does not end cleanly (docs/runtime.md): the state after this validator's last executed
        range, exported as at a clean end, with `stop`
        and `ranges` in its header (service_state.py). Its caller has stopped the ordering loop, so nothing more
        commits; the execution worker stops here and the sink's queued work finishes, then the committed state is
        read back and checked against the last executed range's state root, as at a clean end. A validator that
        executed no range writes service_state.write_unexecuted. Returns the header."""
        from commitment_v2_model import market_accounts, market_orders
        from service_state import write_unexecuted
        self.close_checkpoints(wait=False)
        self.stop_execution_worker()
        self.sink.stream_sync(self.stream)
        if self._bridge:
            self.bridge_public = self._bridge.bridge_public
            self._bridge.close()
            self._bridge = False
        self.release_row_proofs()
        error, n, position = self.executed()
        market_cap = market_accounts(len(self.manifest['collateral']))
        if error:
            raise RuntimeError(f'live execution error {error}: no state export')
        if not n:
            return write_unexecuted(self.bodies.store.parent, self.bodies.role, self.manifest['genesis'],
                                    self.manifest.get('market'), market_cap, int(self.manifest.get('executed') or 0),
                                    reason)
        self.sink.run('tc_live_sink_row', U32(n - 1), self.results)
        result = (ctypes.c_ubyte * 232)()
        gpu.read(result, self.results, len(result))
        raw = bytes(result)
        last = dict(ordered=struct.unpack_from('<Q', raw, 40)[0],
                    **{name: raw[72 + 32 * i:104 + 32 * i].hex() for i, name in enumerate(('node', 'state_root'))})
        if last['ordered'] != position:
            raise RuntimeError(f'the last executed range ends at {last["ordered"]}, the sink at {position}')
        book_words = self.book_words(market_cap, market_orders(len(self.manifest['collateral'])))
        book, root = gpu.alloc(8 * book_words), gpu.alloc(32)
        self.sink.run('tc_live_sink_book', book, root)
        values = (U64 * book_words)()
        whole = (ctypes.c_ubyte * 32)()
        gpu.read(values, book, ctypes.sizeof(values))
        gpu.read(whole, root, 32)
        gpu.free(book)
        gpu.free(root)
        if not values[3] or bytes(whole).hex() != last['state_root']:
            raise RuntimeError('the committed state does not match the last executed range: no state export')
        header = self.export_state(gpu, values, market_cap, book_words, last, stop=reason, ranges=n)
        self.sign_end(gpu)
        return header

    def execution_diagnostics(self):
        stages = ('setup', 'copy_in', 'facts', 'admit', 'engine', 'barrier', 'record', 'kept_tree', 'book',
                  'state_root', 'receipt_tree', 'copy_out', 'rewalk', 'end')
        counts = ('reused_signatures', 'ed25519_verifications', 'falcon_verifications', 'refused_events',
                  'trades_walked', 'admission_rounds', 'full_market_root_rebuilds')
        self.sink.run('tc_live_sink_exec_diag', self.results)
        jobs_at = len(stages)
        values = self.words(jobs_at + 2 + len(counts))
        diagnostics = dict(stage_ns=dict(zip(stages, values[:jobs_at], strict=True)), jobs=values[jobs_at],
                           events=values[jobs_at + 1], counters=dict(zip(counts, values[jobs_at + 2:], strict=True)))
        if os.environ.get('TC_TERM_RANGES') == '1':
            # The engine's serial-lane windows by the range gate (engine/window.cuh tc_rg_paths): per gate class
            # windows, events, walk ns, margin certificate, endpoint bound, packed opening; then the gate's reasons
            # and the ranged takers' checks. Diagnostics only.
            self.sink.run('tc_live_sink_rg_paths', self.results, U32(0))
            words = self.words(24)
            self.sink.run('tc_live_sink_rg_paths', self.results, U32(24))
            cycles = self.words(16)
            fields = ('windows', 'events', 'walk_ns', 'margin_certified', 'endpoints', 'packed')
            diagnostics['range_paths'] = dict(
                **{f'{cls}_{f}': words[6 * c + i] for c, cls in enumerate(('whole', 'certified', 'exact'))
                   for i, f in enumerate(fields) if not (c == 1 and i in (2, 3))},
                # These two previously unmeasured fields stay zero for existing readers.
                certified_walk_ns=0, certified_margin_certified=0,
                hybrid_windows=words[8], hybrid_events=words[9],
                range_change_windows=words[18], pool_row_windows=words[19], certificate_refused=words[20],
                ranged_limits=words[21], quick_yes=words[22], exact_walks=words[23])
            if any(cycles):  # TC_RG_CYCLES builds: events and SM cycles of the walk by class, and the range steps
                names = ('ranged_limit', 'ranged_window_whole_limit', 'ranged_window_cancel', 'whole_window_limit',
                         'whole_window_cancel')
                diagnostics['range_cycles'] = dict(
                    **{f'{n}_{f}': cycles[2 * i + j] for i, n in enumerate(names) for j, f in enumerate(('events', 'cycles'))},
                    admission_cycles=cycles[10], fill_cycles=cycles[11], fill_calls=cycles[12],
                    reserve_cycles=cycles[13], reserve_calls=cycles[14])
        return diagnostics

    def advance_drains(self):
        if self.continuation_depth:
            while self.retired_drains < self.submitted_drains:
                event = self.turn_events[self.retired_drains % self.continuation_depth]
                status = self.query_drain(event)
                if status == 600:  # CUDA_ERROR_NOT_READY
                    break
                if status:
                    raise RuntimeError(f'cuEventQuery: CUDA error {status}')
                self.retired_drains += 1
            stamps = None
            if self.notice_address:
                stamps = tuple(self.notice_words[i] for i in (0, 8, 16, 24))
            while (self.submitted_drains - self.retired_drains < self.continuation_depth
                   and (stamps is None or stamps != self.notice_observed)):
                self.sink.launch_cooperative_async(self.stream, 'tc_live_sink_pipeline_drain',
                                                   U32(self.drain_turns), blocks=self.blocks, threads=self.exec_threads, shared=self.exec_shared)
                event = self.turn_events[self.submitted_drains % self.continuation_depth]
                self.record_drain(event, self.stream)
                self.submitted_drains += 1
                if stamps is not None:
                    self.notice_observed = stamps
        elif self.sink.stream_idle(self.stream):
            # The host gives resources only. Neither the target proof nor the
            # selected range is observed or supplied by this scheduler.
            for start in range(0, self.leases, self.drain_turns):
                if self.drain_turns > 1:
                    budget = min(self.drain_turns, self.leases - start)
                    self.sink.launch_cooperative_async(self.stream, 'tc_live_sink_pipeline_drain', U32(budget),
                                                       blocks=self.blocks, threads=self.exec_threads, shared=self.exec_shared)
                    continue
                if self.pipeline:
                    self.sink.launch_cooperative_async(self.stream, 'tc_live_sink_pipeline_turn', blocks=self.blocks, threads=self.exec_threads, shared=self.exec_shared)
                    continue
                if self.fused:
                    self.sink.launch_cooperative_async(self.stream, 'tc_live_sink_commit_turn', blocks=self.blocks, threads=self.exec_threads, shared=self.exec_shared)
                else:
                    self.sink.launch_cooperative_async(self.stream, 'tc_live_sink_accept', blocks=8, threads=128)
                    self.sink.launch_cooperative_async(self.stream, 'tc_live_sink_execute', blocks=self.blocks, threads=self.exec_threads, shared=self.exec_shared)
                if self.eager:
                    self.sink.launch_cooperative_async(self.stream, 'tc_live_sink_speculate', blocks=self.blocks, threads=self.exec_threads, shared=self.exec_shared)

    def advance_bridge(self):
        # The bridge run by the validators (docs/bridge.md; bridge_validators.py): a
        # validator's board, attached at its first turn (its ordering identity is set by then), then one pass
        # a turn: post, launch the sink's check on its execution stream and the signing after it, collect.
        if self._bridge is False:
            return
        if self._bridge is None:
            from bridge_validators import BoardHost, board_config
            config = board_config()
            if not config or self.bodies.role >= 4:
                self._bridge = False
                return
            self._bridge = BoardHost(self, self._bridge_args, os.environ['TC_BRIDGE_DIR'], config)
        self._bridge.poll(self.stream)

    def advance(self, readback=False):
        if self.worm_vm_stall is not None:
            self.worm_vm_stall.beat()
        self.advance_bridge()
        if self.oracle_ring is not None:
            self.oracle_ring.poll()
        if self.worm is not None and (not self.worm.yields or self.sink.stream_idle(self.stream)):
            self.worm.tick()  # yields: only while this validator's own execution stream has nothing queued
        if self.worm_stats is not None:
            self.worm_stats.tick()
        if self.worm_vm_watch is not None:
            self.worm_vm_watch.tick()
        if self.worm_vm_arm is not None:
            self.worm_vm_arm.tick()
        self.advance_proofs()
        if self.joint_polled and self.joint_stream is not None and not self.joint_start:
            # Only inspect the once-per-session GPU resource notification.
            # The worker still reads and checks its immutable snapshot on the device.
            self.source.read(ctypes.byref(self.joint_notice), self.joint_signal, ctypes.sizeof(self.joint_notice))
            if self.joint_notice.value:
                self.launch_joint_worker()
        if self.exec_worker:
            self.exec_worker.check()
        else:
            self.advance_drains()
        if self.owner_retire and not readback:
            return
        self.source.run('tc_term_live_source_retire', self.results)
        state = self.words(3)
        if state[2]:
            raise RuntimeError(f'live body/proof handoff failed {state}')
        return state

    def save_available(self):
        self.advance()
        self.bodies.save_available()

    def receipt_complete(self):
        if self.api_outbox is not None:
            from cb_term_api_gpu import outbox_complete
            if not outbox_complete(self.source, self.api_outbox, self.bodies.count):
                return False
        if self.receipts is None:
            with self.exec_launch_lock if self.exec_launch_lock is not None else nullcontext():
                self.sink.stream_sync(self.stream)
                self.sink.run('tc_live_sink_status', self.results)
                error, _, count, position = self.words(4)
            if error:
                raise RuntimeError(f'live execution refused terminal status {error}')
            return count == self.bodies.count and position == self.bodies.end_position
        positions = (U32 * 2)()
        self.source.read(positions, self.receipts, ctypes.sizeof(positions))
        return tuple(positions) == (self.bodies.count,) * 2

    def stats(self, gpu):
        self.close_checkpoints()
        base = self.bodies.stats(gpu)
        if self.checkpoint_note is not None:
            base['checkpoints'] = self.checkpoint_note
        base['independent_sink_launch'] = dict(self.exec_launch_stats)
        if self.worm is not None:
            base['worm'] = self.worm.stats()
        if self.fast_commit_mode:
            self.sink.run('tc_live_sink_fast_commit_mode', U32(0), self.results)
            names = ('mode','attempts','claimed','checked','published','max_hold_ns')
            base['fast_private_commit'] = dict(zip(names,self.words(6),strict=True))
        if self.continuation_depth:
            base['exec_event_queue'] = dict(depth=self.continuation_depth,
                                            submitted=self.submitted_drains, retired=self.retired_drains)

        ring = self.bodies.ring
        target = self.bodies.end_position
        while True:
            produced, retired, _ = self.advance(readback=True)
            self.sink.stream_sync(self.stream)
            self.sink.run('tc_live_sink_status', self.results)
            error, consumed, n, position = self.words(4)
            if error or time.monotonic() > self.deadline:
                raise RuntimeError(f'live execution error={error} produced={produced} retired={retired} consumed={consumed} position={position}')
            if position == target and produced == retired == consumed and n == self.bodies.count:
                break
        if self._bridge:
            self.bridge_public = self._bridge.bridge_public
            self._bridge.close()
            base['bridge'] = self._bridge.stats()
            self._bridge = False
        # The ring (docs/runtime.md): the sink keeps a ring of RECORD_LIMIT rows; status out[4] is
        # the lowest row it still holds, and tc_live_sink_row answers only for held rows [out[4], rows). These
        # rows carry the per-range comparison across validators (each executed range's position, node, state
        # and receipt roots); the ordering side's rows of retired ranges read zero.
        lowest = 0
        if ring:
            self.sink.run('tc_live_sink_status', self.results)
            lowest = self.words(5)[4]
            if not lowest < n:
                raise RuntimeError(f'the execution ring holds rows from {lowest} of {n}')
        archived = {a['range']: a for a in base['archives']} if ring else None
        observed = None
        if self.mailbox_trace and not ring:   # ring: its row layout is the sink's, not checked here
            observed = (U64 * n)()
            stamps = gpu.alloc(ctypes.sizeof(observed))
            self.sink.run('tc_live_sink_mailbox_trace', stamps, threads=128, blocks=(n + 127) // 128)
            gpu.read(observed, stamps, ctypes.sizeof(observed))
        rows = []
        for k in range(lowest, n):
            self.sink.run('tc_live_sink_row', U32(k), self.results)
            result = (ctypes.c_ubyte * 232)()
            gpu.read(result, self.results, len(result))
            raw = bytes(result)
            names = ('sequence','accepted_ns','copied_ns','start_ns','finish_ns','ordered','executed','applied','refused')
            row = dict(zip(names, struct.unpack_from('<9Q', raw), strict=True))
            hashes = ('node','state_root','receipt_root','rolling_root','result_digest')
            row.update({name:raw[72+32*i:104+32*i].hex() for i,name in enumerate(hashes)})
            assert row['accepted_ns'] <= row['copied_ns'] <= row['start_ns'] <= row['finish_ns']
            if observed is not None:
                row['ready_observed_ns'] = observed[k]
                assert row['accepted_ns'] <= observed[k] <= row['copied_ns']
            if ring:
                row['range'] = k
                if k in archived and archived[k].get('end') is not None:   # (none: its archived body was lost)
                    assert row['ordered'] == archived[k]['end'], (k, row['ordered'], archived[k]['end'])
                assert not rows or rows[-1]['ordered'] <= row['ordered']
            else:
                assert row['ordered'] == self.rows[k]['end']
            rows.append(row)
        if ring and rows[-1]['ordered'] != target:
            raise RuntimeError(f'the last executed range ends at {rows[-1]["ordered"]}, the term at {target}')
        from commitment_v2_model import market_accounts, market_orders, sha
        market_cap = market_accounts(len(self.manifest['collateral']))
        book_words = self.book_words(market_cap, market_orders(len(self.manifest['collateral'])))
        book = gpu.alloc(8 * book_words)
        root = gpu.alloc(32)
        self.sink.run('tc_live_sink_book', book, root)
        values = (U64 * book_words)()
        whole = (ctypes.c_ubyte * 32)()
        gpu.read(values, book, ctypes.sizeof(values))
        gpu.read(whole, root, 32)
        if not values[3] or bytes(whole).hex() != rows[-1]['state_root']:
            raise RuntimeError('live CBX full state root differs from canonical worker')

        reference = os.environ.get('TC_TERM_LIVE_REFERENCE')
        deferred_arrival = (not reference and os.getenv('TC_TERM_ARRIVAL') == '1'
                            and os.getenv('TC_TERM_ARRIVAL_AUDIT') == 'defer')
        if ring and not deferred_arrival:
            raise ValueError('the range ring keeps only the last ranges: use the deferred arrival audit '
                             '(TC_TERM_ARRIVAL_AUDIT=defer, no TC_TERM_LIVE_REFERENCE)')
        if reference:
            expected = json.loads(Path(reference).read_text())
            if expected['genesis'] != self.manifest['genesis']:
                raise RuntimeError('the independent execution oracle belongs to another genesis')
            for archive, row, want in zip(base['archives'], rows, expected['rows'], strict=True):
                for field in ('begin','end','sha256'):
                    if archive[field] != want[field]:
                        raise RuntimeError(f'independent body identity mismatch at {archive["begin"]}')
                # A corpus with refusals states each range's count of them
                refused = want.get('refused', 0)
                if (row['receipt_root'] != want['receipt_root'] or row['rolling_root'] != want['rolling_root']
                        or row['refused'] != refused or row['applied'] != want['end'] - want['begin'] - refused):
                    raise RuntimeError(f'live receipts disagree with the independent oracle at {archive["begin"]}')
            matches, market = expected['fills'], expected['state_words']
        elif deferred_arrival:
            # Arrival sequencing: the independent replay of the agreed bodies runs after the run
            # (tests/testnet/cb/arrival_offline_audit.py on the kept leader store); here the four
            # validators are only compared with each other (add_summary).
            matches, market = None, list(values[:0])
        else:
            matches, market = self.audit(rows)
        if list(values[:len(market)]) != market:
            raise RuntimeError('live CBX collateral, FIFO book or balances differ from independent replay')
        overlap = [(i,j) for i,row in enumerate(rows) for j,nxt in enumerate(rows)
                   if nxt['sequence']>row['sequence'] and row['start_ns']<nxt['accepted_ns']<row['finish_ns']]
        # The body events belong to this same GPU. They do not mix card clocks.
        receives = base['received_last_fragment_ns']
        if ring:   # receives are W rows from export_base: pairs of ranges
            first = base['range_ring']['export_base']
            body_overlap = [(row['range'], first + j) for row in rows for j, ts in enumerate(receives)
                            if first + j > row['range'] and ts and row['start_ns'] < ts < row['finish_ns']]
        else:
            body_overlap = [(i,j) for i,row in enumerate(rows) for j,ts in enumerate(receives)
                            if j>i and row['start_ns']<ts<row['finish_ns']]
        base['live_cbx'] = dict(copied_then_retired=retired, applied_commits=consumed, ranges=rows,
                                full_state_root=bytes(whole).hex(), independent_fills=matches,
                                receipt_and_rolling_roots_verified=n, origin_fields=[0,0],
                                subsequent_commit_during_execution=overlap, subsequent_body_during_execution=body_overlap,
                                private_keys_in_execution_module=0, durable_execution_archive=self.spill is not None,
                                execution_body_binding='ingress_group_roots' if self.mailbox_groups else 'request_sha256',
                                high_priority_execution=self.execution_priority,
                                queued_execution_leases=self.leases, execution_blocks=self.blocks,
                                execution_threads=self.exec_threads,
                                owner_retires_pins=self.owner_retire, pipelined_preview=self.pipeline)
        if ring:
            base['live_cbx']['ring'] = dict(slots=ring, count=n, lowest_row=lowest)
        if deferred_arrival:
            market_words = market_word_count(self.manifest, market_cap, values)
            if market_words > book_words:
                raise RuntimeError('live CBX resting order count exceeds the exported book')
            market = struct.pack(f'<{market_words}Q', *values[:market_words])
            base['live_cbx']['terminal_market_words_sha256'] = sha(market).hex()
        if os.environ.get('TC_TERM_SERVICE') == '1':
            # Service mode (docs/runtime.md): the committed state the next term opens
            # from, every account and the resting book, beside the result file (service_state.py); checked
            # above against the last row's state root. The gateway opens the next term only from four
            # identical exports.
            base['live_cbx']['state_export'] = self.export_state(gpu, values, market_cap, book_words, rows[-1])
            base['live_cbx']['term_end_statement'] = self.sign_end(gpu)
            base['live_cbx']['opened_check'] = self.opened_check(gpu)
        if self.checkpoint_closed is not None:
            # The term's end, the chain stopped: the host's layout of the committed state against the card's export.
            try:
                base['checkpoint_self_check'] = self.checkpoint_closed.self_check(values, self.authority_words(gpu, values))
            except RuntimeError as error:
                base['checkpoint_self_check'] = dict(equal=False, error=str(error))
        self.sink.run('tc_live_key_radix8',U32(2),self.results)
        base['key_radix8']=self.words(2)
        if os.environ.get('TC_TERM_TEST_INDEX_RECEIPT_QUERIES') == '1':
            self.sink.run('tc_live_indexed_query_stats', self.results, threads=1)
            base['indexed_receipt_queries'] = dict(zip(('ranges', 'rows'), self.words(2), strict=True))
        if self.group_observed:
            self.sink.run('tc_live_observed_signers', U32(2), self.results, threads=1)
            base['observed_signers'] = dict(zip(('enabled', 'waves', 'session_rows', 'root_rows'), self.words(4), strict=True))
        if self.family_warps:
            self.sink.run('tc_live_signature_family_warps', U32(2**32 - 1), self.results, threads=1)
            base['signature_families'] = dict(zip(('root_warps', 'waves', 'root_checks'), self.words(3), strict=True))
            if self.family_warps == 2**32 - 2:
                base['signature_families']['root_warps'] = 'auto'
        if self.foreground_projection:
            self.sink.run('tc_live_foreground_projection', U32(2), self.results, threads=1)
            base['foreground_projection'] = dict(zip(('enabled', 'skipped_rows'), self.words(2), strict=True))
        if self.ingress_auth_mode is not None:
            self.source.run('tc_term_ingress_auth_stats', self.results, threads=1)
            produced = dict(zip(('checked', 'completed_preclose', 'preclose_ranges', 'negative',
                                 'missing_key', 'ring_conflict'), self.words(6), strict=True))
            self.sink.run('tc_live_ingress_auth_stats', self.results, threads=1)
            consumed = dict(zip(('published_keys', 'key_collisions', 'published_ranges', 'executed',
                                 'hits', 'negative_hits', 'preclose_hits', 'preclose_negative_hits'), self.words(8), strict=True))
            base['ingress_auth'] = dict(mode=int(self.ingress_auth_mode), layout=self.ingress_auth_layout,
                                       producer=produced, consumer=consumed)
            if self.ingress_auth_mode in ('2', '3'):
                self.source.run('tc_term_ingress_auth_worker_stats', self.results, threads=1)
                names = ('slots', 'published_tiles', 'occupied_drops', 'expired_tiles', 'verified_tiles',
                         'pending_tiles', 'queue_ns_sum', 'queue_ns_max', 'verification_ns_sum',
                         'verification_ns_max')
                worker = dict(zip(names, self.words(10), strict=True))
                if (worker['published_tiles'] != worker['expired_tiles'] + worker['verified_tiles'] + worker['pending_tiles']
                        or produced['checked'] > 64 * worker['verified_tiles']):
                    raise RuntimeError(f'ingress verifier tile accounting mismatch: {worker}')
                base['ingress_auth']['worker'] = worker
        if self.ack_lookahead:
            self.sink.run('tc_live_ack_lookahead_stats', U32(3), self.results, threads=1)
            base['ack_lookahead'] = dict(zip(
                ('enabled', 'available', 'unavailable', 'waves', 'checked', 'hits', 'negatives',
                 'market_waves', 'root_waves', 'market_hits', 'root_hits', 'placement'),
                self.words(12), strict=True))
        if self.verify_first is not None:
            self.sink.run('tc_live_verify_first_on_replay', U32(4), self.results, threads=1)
            base['verify_first_on_replay'] = dict(zip(('enabled', 'jobs', 'rows'), self.words(3), strict=True))
            if self.verify_first == '8':
                self.sink.run('tc_live_verify_first_on_replay', U32(9), self.results, threads=1)
                base['current_negative_hint'] = dict(zip(('triggered_jobs', 'observed_bad_facts'), self.words(2), strict=True))
            if self.verify_first in ('5', '6'):
                self.sink.run('tc_live_verify_first_on_replay', U32(7), self.results, threads=1)
                words = self.words(16)
                fields = ('first_jobs', 'first_rows', 'optimistic_walks', 'optimistic_rows',
                          'fallback_jobs', 'fallback_rows', 'retries', 'promotions')
                base['verification_order'] = {
                    'canonical': dict(zip(fields, words[:8], strict=True)),
                    'private_preview': dict(zip(fields, words[8:], strict=True)),
                }
        self.sink.run('tc_live_sink_materialize_mode', U32(4), self.results, threads=1)
        base['body_prefix'] = self.words(1)[0]
        self.sink.run('tc_live_sink_state_bank', U32(3), self.results, threads=1)
        base['state_bank'] = dict(zip(('mode','bank','publications','receipt_attempts','receipt_closes','receipt_slots_inherited','receipt_full_writes','receipt_partial_writes','receipt_fallbacks'), self.words(9), strict=True))
        self.sink.run('tc_live_receipt_rolling_fusion', U32(3), self.results, threads=1)
        base['receipt_rolling_fusion'] = dict(zip(('mode', 'joined', 'measured', 'ns', 'prefilled'),
                                                  self.words(5), strict=True))
        self.sink.run('tc_denominator_stats', self.results, threads=1)
        base['denominator'] = dict(zip(('mode','groups','zero_fallbacks'), self.words(3), strict=True))
        self.sink.run('tc_live_dense_group', U32(3), self.results, threads=1)
        base['dense_group'] = dict(zip(('mode', 'projected', 'direct', 'joins', 'invalid', 'memo_bypasses'),
                                       self.words(6), strict=True))
        base['private_key_workspace'] = self.private_key_workspace
        base['prepared_arithmetic'] = self.prepared_arithmetic
        if self.retry_facts is not None:
            self.sink.run('tc_live_retry_facts', U32(2), self.results, threads=1)
            base['retry_facts'] = dict(zip(('enabled', 'ranges', 'positive', 'negative'), self.words(4), strict=True))
        if os.getenv('TC_TERM_TEST_ENGINE_BRANCH_TIMING') == '1':
            self.sink.run('tc_engine_branch_timing', self.results, threads=32)
            names = ('windows', 'trades', 'market_last', 'market_excess_ns', 'other_last', 'other_excess_ns')
            base['engine_branch_timing'] = dict(zip(names, self.words(6), strict=True))
        if os.getenv('TC_TERM_TEST_REFUSAL_EQUIVALENCE_STATS') == '1':
            self.sink.run('tc_live_refusal_equivalence_stats', self.results)
            base['corrected_nonce_refusals'] = dict(zip(('ranges', 'rows'), self.words(2), strict=True))
        if os.getenv('TC_TERM_TEST_KEPT_SLOT_STATS') == '1':
            self.sink.run('tc_live_kept_slot_stats', self.results, threads=1)
            base['kept_slot_comparisons'] = self.words(1)[0]
        if os.getenv('TC_TERM_TEST_RECEIPT_VISIBILITY_STATS') == '1':
            self.sink.run('tc_live_receipt_visibility_stats', self.results, threads=1)
            base['receipt_visibility'] = dict(zip(('eligible', 'converged', 'exact_fallback'), self.words(3), strict=True))
        if os.getenv('TC_TERM_TEST_INERT_MARKET_STATS') == '1':
            self.sink.run('tc_live_sink_inert_market_stats', self.results, threads=1)
            base['inert_market'] = dict(zip(('proven_windows', 'trades'), self.words(2), strict=True))
        if self.proof_tail:
            self.sink.run('tc_live_sink_proof_tail_stats', self.results)
            base['live_cbx']['proof_tail_ranges'] = self.words(1)[0]
        if self.follower_exec_mode is not None:
            self.sink.run('tc_live_follower_exec_mode', U32(4), self.results, threads=1)
            fields = ('mode', 'jobs', 'run_ns', 'copy_ns', 'finish_ns', 'deferred_grants', 'reruns')
            base['live_cbx'][self.canonical_exec_label] = dict(zip(fields, self.words(len(fields)), strict=True))
        if self.joint_comb:
            self.sink.run('tc_live_joint_comb_stats', self.results)
            base['live_cbx']['joint_comb_keys'] = self.words(1)[0]
        if self.parallel_bodies:
            self.sink.run('tc_live_sink_parallel_bodies_stats', self.results)
            fields = ('groups', 'ranges', 'grid_levels', 'separate_levels')
            if self.mailbox_groups:
                fields += ('verified_groups_reused', 'preview_groups_reused')
            base['parallel_body_banks'] = dict(zip(fields, self.words(len(fields)), strict=True))
        if self.drain_turns > 1:
            self.sink.run('tc_live_sink_drain_stats', self.results)
            base['live_cbx']['preview_drain'] = dict(zip(('launches', 'turns', 'followups'), self.words(3), strict=True))
            base['live_cbx']['preview_drain']['budget'] = self.drain_turns
        if self.eager:
            self.sink.run('tc_live_sink_preview_stats', self.results)
            base['live_cbx']['preview'] = dict(zip(('started', 'saved', 'promoted'), self.words(3), strict=True))
        if self.private_prefix and ring:
            # The ring: the private row arrays are the sink's ring; only the counters are kept.
            self.sink.run('tc_live_sink_private_prefix', U32(0), self.results)
            mode, promoted, executed = self.words(3)
            base['private_prefix'] = dict(mode=mode, promoted=promoted, executed=executed)
        elif self.private_prefix:
            self.sink.run('tc_live_sink_private_prefix', U32(0), self.results)
            mode, promoted, executed = self.words(3)
            stamps = (U64 * (2 * n))()
            device_stamps = gpu.alloc(ctypes.sizeof(stamps))
            self.sink.run('tc_live_sink_private_trace', device_stamps, threads=128, blocks=(n+127)//128)
            gpu.read(stamps, device_stamps, ctypes.sizeof(stamps))
            trace = tuple(zip(stamps[::2], stamps[1::2], strict=True))
            assert sum(bool(end) for _, end in trace) == promoted
            assert all(not start or start <= end <= row['finish_ns']
                       for (start, end), row in zip(trace, rows, strict=True))
            base['private_prefix'] = dict(mode=mode, promoted=promoted, executed=executed, trace=trace)
        if self.ready_preview_priority:
            self.sink.run('tc_live_sink_ready_preview_priority', U32(2), self.results, threads=1)
            fields=('mode', 'eligible_commits', 'chosen', 'finished', 'promoted')
            base['ready_preview_priority'] = dict(zip(fields,self.words(5),strict=True))
        if self.nonce_prefix:
            self.sink.run('tc_live_sink_nonce_prefix_stats', self.results)
            names = ('checked_ranges', 'classified_events', 'classified_ranges')
            base['live_cbx']['nonce_prefix'] = dict(zip(names, self.words(3), strict=True))
        if os.environ.get('TC_TERM_LIVE_EXEC_DIAG') == '1':
            base['live_cbx']['execution_diagnostics'] = self.execution_diagnostics()
        if self.wide_base:
            base['live_cbx']['ed25519_wide_base'] = True
        if self.fixed_base_radix:
            base['live_cbx']['ed25519_fixed_base_bits'] = self.fixed_base_radix
        if self.rolling_cut_workers in ('0', '1'):
            self.sink.run('tc_live_rolling_cut_measure', self.results)
            cuts = self.words(3)
            base['rolling_cut_measure'] = dict(zip(('ranges','cutpoints','stage_ns'),cuts,strict=True))
        if self.stack_mode is not None:
            self.sink.run('tc_stack_engagement', self.results)
            base['live_cbx']['physical_stack_binding']=dict(zip(
                ('eligible', 'bound', 'refused', 'bound_operations'), self.words(4), strict=True))
        if self.bilateral_mode is not None:
            self.sink.run('tc_bilateral_stats', self.results, threads=16)
            base['live_cbx']['bilateral_tick']=dict(zip((
                'attempted', 'used', 'shape', 'hot_cancel', 'participating_drop',
                'capacity', 'collateral', 'fill_capacity', 'fast_events', 'fast_fills',
                'planner_cycles'), self.words(11),strict=True))
        if self.notice_address:
            base['exec_notice'] = dict(input=self.notice_words[0], api_releases=self.notice_words[8],
                                       receipt_releases=self.notice_words[16], continuations=self.notice_words[24],
                                       sink_continuations=self.notice_words[32],
                                       mapped_bytes=ctypes.sizeof(self.notice_words))
            if self.api_produced_wake:
                base['exec_notice']['api_produced'] = self.notice_words[40]
        if self.result_board is not None:
            base['live_cbx']['result_certificates'] = self.result_stats()
        if self.proof_board is not None:
            base['live_cbx']['row_proofs'] = self.row_proof_stats()
        return base

    def audit(self, rows):
        import core_b_funded_oracle as model
        from commitment_v2_model import domain, sha, tree_hash
        from core_b_funded_body import requests_from_kept_body
        market = model.Oracle(self.manifest['terms'], self.manifest['collateral'], fixture_arrivals=False)
        rolling = []
        # Arrival sequencing (docs/receipts.md): the leader also writes, per agreed
        # position, the request's identity, its kind byte and the replay's outcome; the reply audit
        # (cb_term_api_gpu.report_arrival) compares every client reply with it.
        agreed = None
        if os.environ.get('TC_TERM_ARRIVAL') == '1':
            # The replay script's fast path (rolling_stress_replay.py): when the corpus's whole request
            # set is proved to cover every prefix in any order, the matcher skips collateral checks.
            # The reply audit then proves the agreed order holds exactly that set.
            from cb_term_api_gpu import FullyFundedMarket, collateral_bound
            if collateral_bound(self.corpus_dir, self.manifest, self.rows) is not None:
                original = market.market
                market.market = FullyFundedMarket(original.k, original.vpt, original.lo, 0, original.capacity)
                market.market.__dict__.update(original.__dict__)
        if os.environ.get('TC_TERM_ARRIVAL') == '1' and self.bodies.role == 0:
            import hashlib
            from cb_term_api_gpu import OUTCOME
            agreed = (self.bodies.store.parent / 'agreed-order.bin').open('wb')
        for k, out in enumerate(rows):
            raw = self.bodies.read_archive(k)
            requests = requests_from_kept_body(raw)
            leaves = []
            for request in requests:
                receipt = market.apply(request, len(rolling))
                if agreed:
                    agreed.write(hashlib.sha256(request).digest() + bytes((request[model.AUTH_HEADER_BYTES + 1],))
                                 + OUTCOME.pack(*market.last_outcome))
                leaf = sha(domain('amoeba/tensor/rolling-leaf/v1') + struct.pack('<QI', len(rolling),0)
                           + sha(request) + receipt)
                leaves.append(receipt)
                rolling.append(leaf)
            if (out['applied'] != len(requests) or out['refused'] or tree_hash(leaves).hex() != out['receipt_root']
                    or tree_hash(rolling).hex() != out['rolling_root']):
                raise RuntimeError(f'live economic witness differs from independent replay after range {k}')
        if agreed:
            agreed.close()
        return market.fills, market.state_words()


# Checkpointer stays in cb_live_term_gpu.py: it reads Thread from that module's globals, which checkpoint_host_check.py
# replaces. Imported here, after the definitions above, because cb_live_term_gpu.py imports this module at its
# end: either file may be imported first.
from cb_live_term_gpu import Checkpointer  # noqa: E402
