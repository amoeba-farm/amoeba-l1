"""A background checkpoint's export, laid out on the host (docs/runtime.md).

The card copies its committed state into a snapshot (core_b_live_sink.cu checkpoint_turn); the driver copies the
snapshot and the sink's opened-keys table to host memory with the copy engine and writes them as they are
(service_state.write_raw_checkpoint). This module turns such a raw state into the state export's words: the same u64
words, in the same order, as the term end's card readbacks give (core_b_live_sink.cu book_readback and
authority_readback; service_state.py's module docstring names the layout), from the snapshot's byte layout as the
sink reported it at attach (tc_live_sink_checkpoint_layout, LAYOUT below). Plain Python: the driver (its term-end self
check), the gateway (--recover-checkpoint) and checkpoint_check.py use it; nothing here touches a card.

The card's readback also computes the state root over the state (book_readback's out[3] is "the walk was whole and the
commitment computed"); here out[3] is 1 when the walk was whole, and `state_roots` below computes the root on the host
from the export's own words with the card's commitment (auth.cuh `commitment` as the production sink builds it), so a
recovery trusts a checkpoint's words only once their root is the root a quorum certified
(service_state.checkpoint_verdict).

A spot market's sink (TC_SPOT, docs/markets.md) names its market's fields in SPOT_LAYOUT
(below): its export's market words are spot_state.py's (spot_market_words) and its market root is market-state/s2 or s1
over its 48-byte rows, both totals, the grid and the roll input (spot_market_root); the authority after them is the
futures' own, laid out and hashed by the same code.

A unified chain's sink (TC_UNIFIED, the unified contract section 14.6) writes 160 layout
words: the futures' words 0, 1, 18-39, 46, 51-71 and 75-79 as today (word 0 is 3), words 2-17 and 40-45 all ones (no
single market, no state-level record), then the engine's block after UNIFCKP1 at words 96..155
(unified_state.CHECKPOINT_LAYOUT). Its export's market words are 14.3's (unified_state.snapshot_market_words), its
state root H("auth-state/u1" (u2: chunked levels) || genesis || the engine root (unified_commitment_model, contract
13) || the authority) with the authority's folds as today and no worm table (unified_state_roots).
With the engine's worm (TC_UNIFIED_WORM_VM, docs/worm.md 6.8) its VM layout is version 3
(the unified sink's tc_live_sink_worm_vm_layout): the bank is the engine's (inside the engine's bytes, not after the
authority), words 5 and 6 are MASK (no oracle position, full margin: its carried words are units, 0, 10,000) and
VM_STAGING_LAYOUT names the staging table; once the bank is open the engine root folds the bank's live manifest head
(the carried manifest with the staged parts' ids: worm_vm_section.live_manifest) and its subroot
(unified_commitment_model.engine_worm_fold), and the export ends with the bank's v2 section as the term end's does.
"""
import hashlib
import struct

LAYOUT_VERSION = 3
# The words of tc_live_sink_checkpoint_layout, in order (byte offsets in the snapshot unless named otherwise).
# Version 2 adds the settlement record's fields (SETTLE: the export's last six words, service_state.SETTLE_FIELDS'
# order; phase and source one byte each, the rest u64). Version 3 adds where an opened key's entry holds the position
# of the OPEN that installed it (OPENED_AT: auth.cuh OpenedKey.opened_at, 7 bytes little-endian), the order the
# opened root chains the term's OPENs in (opened_order).
SETTLE = ('settle_phase', 'settle_source', 'settle_n', 'settle_value', 'settle_k', 'settle_s')
OPENED_AT = ('opened_key_position',)
LAYOUT = ('version', 'state_bytes', 'executed', 'live', 'levels', 'orders', 'accounts', 'total_collateral',
          'ticks', 'orders_cap', 'accounts_cap', 'nil', 'level_size', 'order_size', 'balance_size',
          'order_account', 'order_remaining', 'order_next', 'roots', 'cursor_size', 'roots_count',
          'cursor_exhausted', 'cursor_keyed', 'cursor_revoked', 'cursor_opened', 'sessions', 'session_size',
          'session_count', 'session_active', 'session_id', 'session_granted_at', 'session_key', 'session_nonce_top',
          'session_nonce_used', 'opened_root', 'opened_keys_address', 'opened_key_size', 'opened_key_key',
          'falcon_public', 'opened_keys_count') + SETTLE + OPENED_AT
MASK = (1 << 64) - 1
NO_COLLATERAL = MASK
NO_SETTLEMENT = MASK      # a sink built without settlement (its market is always Open)
NO_POSITION = MASK        # a sink before OpenedKey.opened_at (layout version 1 or 2)
# Version 4, a TC_CREDIT sink's (staked AMBA backs the house maker, docs/markets.md): LAYOUT's
# words, then where the market's credit line is (tc.cuh MarketState: credit_owner u32, then credit_limit, short_d,
# short_r u64). Its export carries the four words after the settlement record (service_state.py format v5) and its
# market root hashes them after the total. LAYOUT itself stays version 3's (a sink without the switch).
CREDIT_LAYOUT_VERSION = 4
CREDIT = ('credit_owner', 'credit_limit', 'short_d', 'short_r')
LAYOUT_CREDIT = LAYOUT + CREDIT
NO_CREDIT = MASK          # a sink without the credit line (TC_CREDIT 0): no credit words
CREDIT_NONE = 0xFFFFFFFF  # credit_owner of a market with no credit owner
# Falcon sessions (docs/keys-and-identity.md): the kernel's words 51.. in every version,
# after FALCON_LAYOUT_MARK: where a session's scheme mark and way bytes are (auth.cuh Session.pad_align bytes 0 and 1)
# and the sink's Falcon key table (auth.cuh falcon_keys[falcon_slots][falcon_ways], entries of falcon_key_size bytes:
# version u32 (even: stable), tag (sha256 of the key), key). A layout without them (a sink before 6 December, or a
# stand-in) has no Falcon session: every session is laid out as before. The driver reads the entries the snapshot's
# Falcon sessions name and writes them beside it (falcon_blob: records [slot u32, way u32, entry]); export_words lays
# a Falcon session out as authority_readback does (mark in bits 40..47 and way in 48..55 of its first word, its key in
# FALCON_KEY_WORDS words after its 9).
FALCON_LAYOUT_AT = 51
FALCON_LAYOUT_MARK = 0x46414c434f4e5331   # "FALCONS1"
FALCON_LAYOUT = ('falcon_layout', 'session_pad', 'falcon_keys_address', 'falcon_key_size', 'falcon_key_version',
                 'falcon_key_tag', 'falcon_key_key', 'falcon_slots', 'falcon_ways')
FALCON_LAYOUT_WORDS = FALCON_LAYOUT_AT + len(FALCON_LAYOUT)
# Root pairs, backup contexts, root changes and deprecated schemes (docs/keys-and-identity.md,
# docs/keys-and-identity.md): the kernel's words 60.. after ROOT_PAIR_LAYOUT_MARK: where an
# opened-keys entry holds its OPEN_PAIR's SLH-DSA half; the state's backup contexts (backup_entries entries of
# backup_entry_size bytes at backup_offset, the first BACKUP_COMMITTED committed), their count and the deprecated set
# (the last field before the worm table); and the sink's changed-key table (changed_slots x changed_ways entries of
# changed_key_size bytes: CHANGED_ENTRY's fields). With it, Cursor.opened's bit 1 marks a ROOT_CHANGE's key and bit 2
# its way. The export's opened entries: [account | flags << 32, the Falcon key's 113 words, and 4 SLH words when flags
# has ROOT_SLH]; ROOT_CHANGED marks a changed root's (service_state.py). The checkpointer reads both ways' entries of
# every changed slot the snapshot names (changed_record's records), which export_words lays out and opened_steps
# chains into the opened root.
ROOT_PAIR_LAYOUT_AT = FALCON_LAYOUT_WORDS
ROOT_PAIR_LAYOUT_MARK = 0x524f4f5450415232   # "ROOTPAR2"
ROOT_PAIR_LAYOUT = ('root_pair_layout', 'opened_key_slh', 'backup_offset', 'backup_entry_size', 'backup_entries',
                    'backup_committed', 'backup_count_offset', 'deprecated_offset', 'changed_keys_address',
                    'changed_key_size', 'changed_slots', 'changed_ways')
ROOT_PAIR_LAYOUT_WORDS = ROOT_PAIR_LAYOUT_AT + len(ROOT_PAIR_LAYOUT)
# The oracle's two totals (docs/oracle.md; a TC_ORACLE_CASH sink, which is a TC_CREDIT one: its
# layout is version 4): the kernel's words 72.. after ORACLE_LAYOUT_MARK: where the market's oracle_in and oracle_out
# (tc.cuh MarketState, u64 each) are. Its export carries the two words after the credit line (service_state.py format
# v6) and its market root hashes them after the credit line. A layout without the marker (a sink without the switch, or
# an older one) has none: its export is as before.
ORACLE_LAYOUT_AT = ROOT_PAIR_LAYOUT_WORDS
ORACLE_LAYOUT_MARK = 0x4f5241434c453031   # "ORACLE01"
ORACLE_LAYOUT = ('oracle_layout', 'oracle_in', 'oracle_out')
ORACLE_LAYOUT_WORDS = ORACLE_LAYOUT_AT + len(ORACLE_LAYOUT)
POOL_LAYOUT_AT = ORACLE_LAYOUT_WORDS
POOL_LAYOUT_MARK = 0x4b4559504f4f4c31   # "KEYPOOL1"
POOL_LAYOUT = ('pool_layout', 'opened_count_address', 'changed_count_address', 'falcon_count_address', 'pool_caps')
POOL_LAYOUT_WORDS = POOL_LAYOUT_AT + len(POOL_LAYOUT)
# A TC_MARKET_TRANSFER sink's transfer section (the shared-USDC spec), after the key pools' block (words
# 80..84; they were 75..79 before the key pools took those words, 8 December).
TRANSFER_LAYOUT_AT = POOL_LAYOUT_WORDS
TRANSFER_LAYOUT_MARK = int.from_bytes(b'AMXCKP01', 'little')
TRANSFER_LAYOUT = ('transfer_layout', 'transfer_offset', 'transfer_length', 'transfer_base', 'transfer_markets')
LAYOUT_WORDS = TRANSFER_LAYOUT_AT + len(TRANSFER_LAYOUT)   # every word tc_live_sink_checkpoint_layout writes (85)
# A spot market's sink (TC_SPOT; core_b_spot.cuh checkpoint_layout), words 85..92 after SPOT_LAYOUT_MARK: where the
# market holds each asset's total, the grid's lo, step and lot (u64 each) and the roll input's lots and lots x tick
# (u128 each, [low, high]). Such a layout's word 7 (the futures' total) is NO_COLLATERAL and its row (balance_size) the
# 48-byte SpotBalance: base, quote (two's complement), base_received, base_sent, quote_received, quote_sent. It names
# no credit line, oracle totals, transfer section or v2 bank (a spot sink is built with none). The driver reads
# READ_WORDS words, including the optional weekly and ranges blocks below.
SPOT_LAYOUT_AT = LAYOUT_WORDS
SPOT_LAYOUT_MARK = int.from_bytes(b'SPOTCKP1', 'little')
SPOT_LAYOUT = ('spot_layout', 'spot_total_base', 'spot_total_quote', 'spot_grid_lo', 'spot_grid_step', 'spot_grid_lot',
               'spot_roll_lots', 'spot_roll_ticks')
SPOT_LAYOUT_WORDS = SPOT_LAYOUT_AT + len(SPOT_LAYOUT)     # 93 (core_b_spot.cuh CHECKPOINT_WORDS)
SPOT_ROW = 48
SPOT_EXPORT_MARK = int.from_bytes(b'SPOTMKT1', 'little')   # spot_state.SPOT_MARK: a spot export's first word
RELIST_LAYOUT_AT = SPOT_LAYOUT_WORDS
RANGES_LAYOUT_AT = RELIST_LAYOUT_AT + 3  # marker, adjacent week/expiry, adjacent lo/step/k
RANGES_LAYOUT_MARK = 0x52414e4745533031
RANGES_LAYOUT = ('ranges_layout', 'range_claim_format', 'range_terms', 'range_base', 'range_slope', 'range_claims', 'order_ranges')
RANGES_LAYOUT_WORDS = RANGES_LAYOUT_AT + len(RANGES_LAYOUT)
# A unified chain's sink (contract 14.6): the engine's block at words 96..159 (unified_state.CHECKPOINT_LAYOUT) after
# UNIFIED_LAYOUT_MARK at word 96. A unified sink is never a spot, weekly or ranges one, so its block shares words
# 93..102 with theirs: the mark at word 96 tells them apart (layout_of).
UNIFIED_LAYOUT_AT = 96
UNIFIED_LAYOUT_WORDS = 160
UNIFIED_LAYOUT_MARK = int.from_bytes(b'UNIFCKP1', 'little')   # unified_state.CHECKPOINT_MARK
# A spot house's unified sink (contract 21.6, TC_UNIFIED_SPOT_HOUSE) names its house words' offsets at 160..164
# (unified_state.HOUSE_LAYOUT); every other sink leaves those words zero.
UNIFIED_HOUSE_LAYOUT_WORDS = 168
READ_WORDS = max(RANGES_LAYOUT_WORDS, UNIFIED_HOUSE_LAYOUT_WORDS)   # the layout words the driver reads (168)
# Worm VM v2's bank (Slice 3, recovery; a TC_WORM_VM sink): its own kernel's words (tc_live_sink_worm_vm_layout,
# core_b_worm_vm.cuh; the driver reads them once beside the layout above: worm_vm_host.checkpoint_layout), in this
# order after VM_LAYOUT_MARK: the snapshot's size, where the state holds the bank and its words (units, the mark's
# oracle position, the margin, whether it is opened), the bank's fields (bank-relative) and its records' (each
# record-relative, after its size), the capacities, the sink's blob arena (its address, the address of its bytes in
# use, its size: the driver reads the blobs a snapshot's registry names there, append-only) and where the worm guard
# table's digest is (MASK: no guard). A layout without them (a sink without the switch) has no bank: its export is as
# before. vm_section lays the bank's v2 section (worm_vm_section.py) out of a snapshot.
VM_LAYOUT_MARK = int.from_bytes(b'WVMLAY01', 'little')
VM_LAYOUT = ('vm_layout', 'vm_version', 'vm_state_bytes', 'vm_bank', 'vm_units', 'vm_mark_n', 'vm_margin_bps',
             'vm_open', 'vm_bank_bytes', 'vm_chain', 'vm_market', 'vm_mark', 'vm_mark_present', 'vm_last_tick',
             'vm_last_time_ms', 'vm_epoch', 'vm_min_slot_stake', 'vm_notional_per_amba', 'vm_levels_base',
             'vm_levels_step', 'vm_levels_max', 'vm_epoch_ms', 'vm_fault_limit', 'vm_tape', 'vm_trade_size',
             'vm_n_funds', 'vm_n_allocs', 'vm_n_worms', 'vm_funds', 'vm_fund_size', 'vm_fund_owner',
             'vm_fund_available', 'vm_fund_unstaking', 'vm_fund_unlock_epoch', 'vm_allocs', 'vm_alloc_size',
             'vm_alloc_sub', 'vm_alloc_owner', 'vm_worms', 'vm_worm_size', 'vm_worm_header', 'vm_worm_owner',
             'vm_worm_sub', 'vm_worm_code_off', 'vm_worm_weights_off', 'vm_worm_state_off', 'vm_worm_n_orders',
             'vm_worm_basis_lots', 'vm_worm_basis_cost', 'vm_worm_faults', 'vm_worm_orders', 'vm_order_size',
             'vm_order_client', 'vm_order_side', 'vm_order_flags', 'vm_order_tick', 'vm_order_position',
             'vm_order_remaining', 'vm_state', 'vm_cap_worms', 'vm_cap_owners', 'vm_cap_allocs', 'vm_cap_orders',
             'vm_cap_state', 'vm_blobs_address', 'vm_blob_used_address', 'vm_blob_capacity', 'vm_guard_digest')
# Version 2 (9 December, docs/worm.md): the owners' bridged AMBA after them. A version-1 sink
# (05d36d1c9) writes the first 68 words only: its bank has no bridged AMBA.
VM_AMBA_LAYOUT = ('vm_n_amba', 'vm_amba', 'vm_amba_size', 'vm_amba_owner', 'vm_amba_received', 'vm_amba_sent')
VM_LAYOUT_WORDS = len(VM_LAYOUT) + len(VM_AMBA_LAYOUT)     # 74 (core_b_worm_vm.cuh WORM_VM_LAYOUT_WORDS)
# Version 3 (the unified engine's bank, core_b_worm_vm_unified.cuh; stage 3): the staging table after them, so the host
# forms the live manifest head the engine root binds: its place in the bank, its count (u32), its order (u32 slot
# numbers in ascending id order), its parts and a part's size (the id its first 32 bytes), its capacity.
VM_STAGING_LAYOUT = ('vm_staging', 'vm_staging_count', 'vm_staging_order', 'vm_staging_parts', 'vm_part_size',
                     'vm_cap_parts')
VM_LAYOUT_READ = VM_LAYOUT_WORDS + len(VM_STAGING_LAYOUT)  # 80: the words the driver reads (a futures sink writes 74)
VM_UNIFIED_WORDS = dict(mark_n=0, margin_bps=10000)        # a unified bank's carried words but its units (worm_uni_words)
TAG_CHANGED, TAG_WAY, ROOT_SLH, ROOT_CHANGED, ROOT_OPENED_INIT, SLH_BYTES = 2, 4, 1, 2, 4, 32
BACKUP_COMMITTED = 544        # auth.cuh BackupContext: at, nonce, account, length, pieces, pad, id, R commitment, bytes, piece
CHANGED_ENTRY = dict(version=0, tag=4, key=36, slh=933, changed_at=965, term=972, changes=980)   # auth.cuh ChangedKey
CHANGED_KEY_SIZE = 992
DEPRECATED_MARK = 0x3144455441434550   # service_state.DEPRECATED_MARK: the export's deprecated set follows it
SCHEME_FALCON = 2
FALCON_PUBLIC = 897
FALCON_KEY_WORDS = (FALCON_PUBLIC + 7) // 8
FALCON_KEY_ENTRY = 944    # auth.cuh sizeof(FalconKey): version u32, tag 32, key 897, padding (the TEST snapshot's)


def layout_of(words):
    """layout_base's dict, with the Falcon sessions' fields (FALCON_LAYOUT), the root pairs' (ROOT_PAIR_LAYOUT) and the
    oracle totals' (ORACLE_LAYOUT) when the words carry them (each block after its marker). The oracle block is only a
    version 4 layout's (TC_ORACLE_CASH requires TC_CREDIT): a marker in another version's words is refused."""
    layout = layout_base(words)
    words = [int(w) for w in words]
    if len(words) >= FALCON_LAYOUT_WORDS and words[FALCON_LAYOUT_AT] == FALCON_LAYOUT_MARK:
        layout.update(zip(FALCON_LAYOUT, words[FALCON_LAYOUT_AT:FALCON_LAYOUT_WORDS]))
    if len(words) >= ROOT_PAIR_LAYOUT_WORDS and words[ROOT_PAIR_LAYOUT_AT] == ROOT_PAIR_LAYOUT_MARK:
        layout.update(zip(ROOT_PAIR_LAYOUT, words[ROOT_PAIR_LAYOUT_AT:ROOT_PAIR_LAYOUT_WORDS]))
    if len(words) >= ORACLE_LAYOUT_WORDS and words[ORACLE_LAYOUT_AT] == ORACLE_LAYOUT_MARK:
        if words[0] != CREDIT_LAYOUT_VERSION:
            raise ValueError('a checkpoint layout naming the oracle totals without the credit line (version '
                             f'{words[0]}, not {CREDIT_LAYOUT_VERSION})')
        layout.update(zip(ORACLE_LAYOUT, words[ORACLE_LAYOUT_AT:ORACLE_LAYOUT_WORDS]))
    if len(words) >= POOL_LAYOUT_WORDS and words[POOL_LAYOUT_AT] == POOL_LAYOUT_MARK:
        layout.update(zip(POOL_LAYOUT, words[POOL_LAYOUT_AT:POOL_LAYOUT_WORDS]))
    if any(words[TRANSFER_LAYOUT_AT:LAYOUT_WORDS]):
        if len(words) < LAYOUT_WORDS or words[TRANSFER_LAYOUT_AT] != TRANSFER_LAYOUT_MARK:
            raise ValueError('invalid transfer checkpoint marker')
        layout.update(zip(TRANSFER_LAYOUT, words[TRANSFER_LAYOUT_AT:LAYOUT_WORDS]))
        validate_transfer_layout(layout)
    if any(words[SPOT_LAYOUT_AT:SPOT_LAYOUT_WORDS]):
        if len(words) < SPOT_LAYOUT_WORDS or words[SPOT_LAYOUT_AT] != SPOT_LAYOUT_MARK:
            raise ValueError('invalid spot checkpoint marker')
        layout.update(zip(SPOT_LAYOUT, words[SPOT_LAYOUT_AT:SPOT_LAYOUT_WORDS]))
        validate_spot_layout(layout)
    if len(words) > UNIFIED_LAYOUT_AT and words[UNIFIED_LAYOUT_AT] == UNIFIED_LAYOUT_MARK:
        import unified_state
        block = unified_state.checkpoint_layout(words)
        if not block:
            raise ValueError('invalid unified checkpoint marker')
        layout.update(block)
        unified_state.validate_checkpoint_layout(layout, layout['state_bytes'])
        return layout
    if any(words[RELIST_LAYOUT_AT:RANGES_LAYOUT_AT]):
        from service_state import RELIST_MARK
        if len(words) < RANGES_LAYOUT_AT or words[RELIST_LAYOUT_AT] != RELIST_MARK or 'spot_layout' in layout:
            raise ValueError('invalid weekly checkpoint marker')
        layout['relist_week'], layout['relist_terms'] = words[RELIST_LAYOUT_AT + 1:RANGES_LAYOUT_AT]
    if any(words[RANGES_LAYOUT_AT:RANGES_LAYOUT_WORDS]):
        if len(words) < RANGES_LAYOUT_WORDS or words[RANGES_LAYOUT_AT] != RANGES_LAYOUT_MARK or 'spot_layout' in layout:
            raise ValueError('invalid ranges checkpoint marker')
        layout.update(zip(RANGES_LAYOUT, words[RANGES_LAYOUT_AT:RANGES_LAYOUT_WORDS]))
        validate_ranges_layout(layout)
    if any(words[RANGES_LAYOUT_WORDS:UNIFIED_LAYOUT_WORDS]):
        raise ValueError('invalid unified checkpoint marker')   # words past the ranges block are a unified block's
    return layout


def validate_ranges_layout(layout):
    if layout['ranges_layout'] != RANGES_LAYOUT_MARK or 'spot_layout' in layout:
        raise ValueError('invalid futures ranges checkpoint layout')
    if layout.get('range_claim_format') != (1 << 64) - 1:
        raise ValueError('legacy single-range checkpoint layout cannot restore claim slots')
    for name, size in (('range_terms', 12), ('range_base', 8), ('range_slope', 8 * layout['ticks']),
                       ('range_claims', 64 * layout['accounts_cap']), ('order_ranges', 4 * layout['orders_cap'])):
        if not 0 <= layout[name] <= layout['state_bytes'] - size:  # bound even a saved JSON layout
            raise ValueError(f'ranges checkpoint offset outside state: {name}')


def validate_spot_layout(L, size=None):
    """A spot market's layout (SPOT_LAYOUT) checked: its row, no futures total, no other market block, and every field
    inside a snapshot of `size` bytes (the layout's state_bytes when None)."""
    size = L['state_bytes'] if size is None else size
    if (L.get('spot_layout') != SPOT_LAYOUT_MARK or any(name not in L for name in SPOT_LAYOUT) or
            L['balance_size'] != SPOT_ROW or L['total_collateral'] != NO_COLLATERAL or
            L['version'] != LAYOUT_VERSION or
            any(name in L for name in CREDIT + ('oracle_layout', 'transfer_layout', 'vm_layout'))):
        raise ValueError('not a spot market\'s checkpoint layout (its 48-byte row, no futures total, credit line, oracle '
                         'totals, transfers or v2 bank)')
    if (any(L[f] + 8 > size for f in ('spot_total_base', 'spot_total_quote', 'spot_grid_lo', 'spot_grid_step',
                                      'spot_grid_lot', 'executed', 'live')) or
            any(L[f] + 16 > size for f in ('spot_roll_lots', 'spot_roll_ticks')) or
            L['accounts'] + SPOT_ROW * L['accounts_cap'] > size or
            L['levels'] + 2 * L['ticks'] * L['level_size'] > size or
            L['orders'] + L['orders_cap'] * L['order_size'] > size or L['ticks'] > 1024):
        raise ValueError('a spot checkpoint layout outside its snapshot')


def is_unified_export(raw):
    """Whether the export's words are a unified chain's (unified_state.is_unified: UNIFMKT1 first)."""
    import unified_state
    return unified_state.is_unified(raw)


def layout_accounts(layout):
    """The snapshot's account rows: a unified layout's engine rows (u_accounts), else accounts_cap."""
    return layout.get('u_accounts', layout['accounts_cap'])


def is_spot_export(raw):
    """Whether the export's words are a spot market's (spot_state.is_spot: SPOT_MARK first)."""
    return len(raw) >= 8 and struct.unpack_from('<Q', raw)[0] == SPOT_EXPORT_MARK


def authority_at(raw, accounts):
    """The byte offset of an export's carried authority (its [R, C] words): after a futures market's words (4, then 4 a
    row and 4 a resting order) or a spot market's (spot_state.market_words: 13, then 6 a row and 4 an order). Both
    exports hold their resting count in word 2."""
    live = struct.unpack_from('<Q', raw, 16)[0]
    if is_spot_export(raw):
        import spot_state
        return 8 * spot_state.market_words(accounts, live)
    if is_unified_export(raw):              # contract 14.3: W, the market words with the header, in word 9
        return 8 * struct.unpack_from('<Q', raw, 72)[0]
    return 32 + 32 * accounts + 32 * live


def authority_tail(layout):
    """Whether the snapshot holds the worm guard's table after its authority (the guard's digest goes into its state
    root: snapshot_roots). Raises ValueError when the bytes after the authority are not what the layout names."""
    end = layout['deprecated_offset'] + 4 if 'deprecated_offset' in layout else layout['opened_root'] + 32
    if 'vm_layout' in layout and vm_unified(layout):
        # The unified engine's bank (version 3) is the engine's last member, inside the market's bytes: the bytes after
        # the authority are as without it (no guard table: TC_UNIFIED refuses the guard).
        validate_vm_layout(layout)
        if 'unified_layout' not in layout:
            raise ValueError('a version 3 (unified) v2 bank layout in a snapshot that is no unified chain\'s')
        if layout['vm_bank'] + layout['vm_bank_bytes'] > end:
            raise ValueError('the unified engine\'s v2 bank reaches past the authority')
        return base_tail(layout)[0]
    if 'vm_layout' in layout:
        # A TC_WORM_VM sink's state (auth.cuh State): the worm table when the guard is built, then the v2 bank and its
        # words; the layout names the bank's place and the guard digest's.
        validate_vm_layout(layout)
        gap = layout['vm_bank'] - end
        guard = layout['vm_guard_digest'] != MASK
        if not (WORM_TABLE_BYTES <= gap < WORM_TABLE_BYTES + 16 if guard else 0 <= gap < 16) or (
                guard and not end <= layout['vm_guard_digest'] <= layout['vm_bank'] - 32):
            raise ValueError(f'invalid snapshot extent between the authority and the v2 bank ({gap} bytes)')
        return guard
    return base_tail(layout)[0]


# auth.cuh PoolCounts: the State's last field in a sink with the key pools' admission caps (not committed). A state
# without the v2 bank ends, after its authority (and its worm table), in under 16 bytes of padding without them and
# in 16 to 31 bytes with them: the two never overlap, so a snapshot of either build reads.
POOL_COUNTS_BYTES = 16


def base_tail(layout):
    """(guard, pools) of a state without the v2 bank: whether the worm guard's table follows its authority, and
    whether the pool counts (POOL_COUNTS_BYTES) end it. Raises ValueError when the bytes after the authority are
    neither."""
    end = layout['deprecated_offset'] + 4 if 'deprecated_offset' in layout else layout['opened_root'] + 32
    tail = layout.get('transfer_offset', layout['state_bytes']) - end
    for pools in (0, POOL_COUNTS_BYTES):
        rest = tail - pools
        if 0 <= rest < 16:
            return False, bool(pools)
        if WORM_TABLE_BYTES <= rest < WORM_TABLE_BYTES + 16:
            return True, bool(pools)
    raise ValueError(f'invalid base snapshot extent after authority ({tail} bytes)')


def vm_layout_of(words):
    """The VM layout's dict from tc_live_sink_worm_vm_layout's words (VM_LAYOUT's names), checked; {} for words
    without the marker (no such kernel, or a sink without the switch)."""
    words = [int(w) for w in words]
    if len(words) < len(VM_LAYOUT) or words[0] != VM_LAYOUT_MARK:
        return {}
    layout = dict(zip(VM_LAYOUT, words[:len(VM_LAYOUT)]))
    if layout.get('vm_version') in (2, 3):
        layout.update(zip(VM_AMBA_LAYOUT, words[len(VM_LAYOUT):VM_LAYOUT_WORDS]))
    if layout.get('vm_version') == 3:
        if len(words) < VM_LAYOUT_READ:
            raise ValueError('a version-3 v2 bank layout without its staging words')
        layout.update(zip(VM_STAGING_LAYOUT, words[VM_LAYOUT_WORDS:VM_LAYOUT_READ]))
    validate_vm_layout(layout)
    return layout


def vm_unified(L):
    """Whether a VM layout is the unified engine's bank (version 3: words 5 and 6 MASK, the staging table named)."""
    return L.get('vm_version') == 3


def validate_vm_layout(L):
    if L.get('vm_layout') != VM_LAYOUT_MARK or L.get('vm_version') not in (1, 2, 3) or any(name not in L for name in VM_LAYOUT):
        raise ValueError('not a version 1, 2 or 3 v2 bank layout')
    if vm_unified(L) and (any(name not in L for name in VM_STAGING_LAYOUT) or L['vm_mark_n'] != MASK or
                          L['vm_margin_bps'] != MASK or L['vm_part_size'] < 32 or L['vm_cap_parts'] > 1 << 16 or
                          L['vm_staging_count'] + 4 > L['vm_bank_bytes'] or
                          L['vm_staging_order'] + 4 * L['vm_cap_parts'] > L['vm_bank_bytes'] or
                          L['vm_staging_parts'] + L['vm_part_size'] * L['vm_cap_parts'] > L['vm_bank_bytes']):
        raise ValueError('a version 3 (unified) v2 bank layout without its staging table, or with oracle words')
    if L['vm_version'] in (2, 3) and (any(name not in L for name in VM_AMBA_LAYOUT) or
                                 L['vm_amba'] + L['vm_cap_owners'] * L['vm_amba_size'] > L['vm_bank_bytes'] or
                                 L['vm_n_amba'] + 4 > L['vm_bank_bytes']):
        raise ValueError('a version 2 v2 bank layout without its bridged AMBA, or outside its bank')
    if (('state_bytes' in L and L['vm_state_bytes'] != L.get('transfer_offset', L['state_bytes'])) or
            L['vm_bank'] + L['vm_bank_bytes'] > L['vm_state_bytes'] or L['vm_trade_size'] != 24 or
            L['vm_cap_worms'] > 1024 or L['vm_cap_orders'] > 1024 or L['vm_cap_owners'] > 1 << 20 or
            L['vm_cap_allocs'] > 1 << 20 or
            L['vm_worms'] + L['vm_cap_worms'] * L['vm_worm_size'] > L['vm_bank_bytes'] or
            L['vm_state'] + L['vm_cap_state'] > L['vm_bank_bytes'] or
            any(L[f] + 8 > L['vm_state_bytes'] for f in ('vm_units',) + (() if vm_unified(L) else ('vm_mark_n',))) or
            any(L[f] + 4 > L['vm_state_bytes'] for f in ('vm_open',) + (() if vm_unified(L) else ('vm_margin_bps',)))):
        raise ValueError('a v2 bank layout outside its snapshot')


def validate_transfer_layout(layout):
    off, size = layout['transfer_offset'], layout['transfer_length']
    base = 6 if 'oracle_layout' in layout else 5 if layout['version'] == CREDIT_LAYOUT_VERSION else 4
    if (layout['transfer_layout'] != TRANSFER_LAYOUT_MARK or off % 8 or off < layout['opened_root'] + 32 or
            size < 80 or size % 8 or off + size != layout['state_bytes'] or layout['transfer_base'] != base):
        raise ValueError('invalid transfer checkpoint extent or base')


def vm_bank(state, layout):
    """The snapshot's v2 bank, from the VM layout: (opened, the carried manifest's fields as
    worm_vm_section.parse_manifest gives them, the words {units, mark_n, margin_bps}, {(kind, hash): (arena offset,
    length)} of the blobs its registry names). (False, None, None, {}) when the bank was never opened. ValueError for a
    bank no state holds (counts past the capacities, an entry's state outside the arena)."""
    import worm_vm_section as WV
    L = layout
    state = _view(state)   # the live snapshot is a ctypes char array: its '<c' view cannot be indexed (9 Dec card run: checkpoints stopped)
    u8, u16 = (lambda at: state[at]), (lambda at: struct.unpack_from('<H', state, at)[0])
    u32, u64 = (lambda at: struct.unpack_from('<I', state, at)[0]), (lambda at: struct.unpack_from('<Q', state, at)[0])
    if not u32(L['vm_open']):
        return False, None, None, {}
    b = L['vm_bank']
    n_funds, n_allocs, n_worms = u32(b + L['vm_n_funds']), u32(b + L['vm_n_allocs']), u32(b + L['vm_n_worms'])
    if n_funds > L['vm_cap_owners'] or n_allocs > L['vm_cap_allocs'] or n_worms > L['vm_cap_worms']:
        raise ValueError('the snapshot\'s v2 bank holds more than its capacities')
    present = u8(b + L['vm_mark_present'])
    m = dict(market=u32(b + L['vm_market']), chain=bytes(state[b + L['vm_chain']:b + L['vm_chain'] + 32]),
             last_tick=u64(b + L['vm_last_tick']), last_time_ms=u64(b + L['vm_last_time_ms']),
             epoch=u64(b + L['vm_epoch']),
             params=dict(min_slot_stake=u64(b + L['vm_min_slot_stake']),
                         notional_per_amba=u64(b + L['vm_notional_per_amba']),
                         levels_base=u32(b + L['vm_levels_base']), levels_step=u32(b + L['vm_levels_step']),
                         levels_max=u32(b + L['vm_levels_max']), fault_limit=u32(b + L['vm_fault_limit']),
                         epoch_ms=u64(b + L['vm_epoch_ms'])),
             mark=u16(b + L['vm_mark']) if present else None,
             tape=[bytes(state[b + L['vm_tape'] + 24 * i:b + L['vm_tape'] + 24 * (i + 1)]) for i in range(8)])
    m['funds'] = [dict(owner=u32(f + L['vm_fund_owner']), available=u64(f + L['vm_fund_available']),
                       unstaking=u64(f + L['vm_fund_unstaking']), unlock_epoch=u64(f + L['vm_fund_unlock_epoch']))
                  for f in (b + L['vm_funds'] + i * L['vm_fund_size'] for i in range(n_funds))]
    m['allocations'] = [(u32(a + L['vm_alloc_sub']), u32(a + L['vm_alloc_owner']))
                        for a in (b + L['vm_allocs'] + i * L['vm_alloc_size'] for i in range(n_allocs))]
    worms, blobs = [], {}
    for i in range(n_worms):
        w = b + L['vm_worms'] + i * L['vm_worm_size']
        header = bytes(state[w + L['vm_worm_header']:w + L['vm_worm_header'] + WV.HEADER_BYTES])
        fields = WV.header_fields(header)
        n_orders, state_off = u32(w + L['vm_worm_n_orders']), u32(w + L['vm_worm_state_off'])
        if n_orders > L['vm_cap_orders'] or state_off + fields['state_len'] > L['vm_cap_state']:
            raise ValueError('a v2 registry entry outside its bank\'s capacities')
        lo, hi = struct.unpack_from('<QQ', state, w + L['vm_worm_basis_cost'])
        orders = []
        for j in range(n_orders):
            o = w + L['vm_worm_orders'] + j * L['vm_order_size']
            orders.append(dict(client=u32(o + L['vm_order_client']), side=u8(o + L['vm_order_side']),
                               flags=u8(o + L['vm_order_flags']), tick=u16(o + L['vm_order_tick']),
                               position=u64(o + L['vm_order_position']), remaining=u32(o + L['vm_order_remaining'])))
        at = b + L['vm_state'] + state_off
        worms.append(dict(header=header, **fields, owner=u32(w + L['vm_worm_owner']),
                          sub_account=u32(w + L['vm_worm_sub']),
                          basis_lots=WV._s64(u64(w + L['vm_worm_basis_lots'])), basis_cost=WV._s128(lo | hi << 64),
                          faults=u32(w + L['vm_worm_faults']), orders=orders,
                          state=bytes(state[at:at + fields['state_len']])))
        blobs[(WV.BLOB_CODE, fields['bytecode_hash'])] = (u64(w + L['vm_worm_code_off']), fields['code_len'])
        blobs[(WV.BLOB_WEIGHTS, fields['weights_hash'])] = (u64(w + L['vm_worm_weights_off']), fields['weights_len'])
    m['worms'] = worms
    m['amba'] = []
    if 'vm_amba' in L:                  # a version-2 layout: the owners' bridged AMBA
        n_amba = u32(b + L['vm_n_amba'])
        if n_amba > L['vm_cap_owners']:
            raise ValueError('the snapshot\'s v2 bank holds more than its capacities')
        m['amba'] = [dict(owner=u32(x + L['vm_amba_owner']), received=u64(x + L['vm_amba_received']),
                          sent=u64(x + L['vm_amba_sent']))
                     for x in (b + L['vm_amba'] + i * L['vm_amba_size'] for i in range(n_amba))]
    if vm_unified(L):        # the unified bank's carried words (worm_uni_words): its units, no oracle position, 10,000
        words = dict(units=u64(L['vm_units']), **VM_UNIFIED_WORDS)
    else:
        words = dict(units=u64(L['vm_units']), mark_n=u64(L['vm_mark_n']), margin_bps=u32(L['vm_margin_bps']))
    return True, m, words, blobs


def vm_staged(state, layout):
    """The ids (32 bytes each, in the manifest's ascending order) of the parts the snapshot's bank holds staged, from a
    version-3 layout's staging table; [] for another layout or a bank never opened. What the live manifest binds and
    the carried one leaves out (worm_vm_section.live_manifest)."""
    L = layout
    if 'vm_layout' not in L or not vm_unified(L):
        return []
    state = _view(state)
    if not struct.unpack_from('<I', state, L['vm_open'])[0]:
        return []
    st = L['vm_bank'] + L['vm_staging']
    count = struct.unpack_from('<I', state, st + L['vm_staging_count'])[0]
    if count > L['vm_cap_parts']:
        raise ValueError('the snapshot\'s staging table holds more than its capacity')
    out = []
    for i in range(count):
        slot = struct.unpack_from('<I', state, st + L['vm_staging_order'] + 4 * i)[0]
        if slot >= L['vm_cap_parts']:
            raise ValueError('the snapshot\'s staging order names a slot past its capacity')
        at = st + L['vm_staging_parts'] + slot * L['vm_part_size']
        out.append(bytes(state[at:at + 32]))
    if out != sorted(out) or len(set(out)) != len(out):
        raise ValueError('the snapshot\'s staged parts are not in ascending id order')
    return out


def vm_section(state, layout, records):
    """The v2 section (worm_vm_section.encode, the sink's put_section) of a snapshot whose layout names the bank:
    b'' when the bank was never opened (or the layout names none). `records`: the blob records the driver read from
    the sink's arena at the take (worm_vm_section.blob_records' bytes, raw-{v}.wormvm.z); every blob the registry
    names must be there under its hash (ValueError: the card's export refuses too)."""
    import worm_vm_section as WV
    if 'vm_layout' not in layout:
        return b''
    opened, m, words, refs = vm_bank(state, layout)
    if not opened:
        return b''
    held = WV.records_of(records or b'')
    missing = [key for key in refs if key not in held]
    if missing:
        raise ValueError(f'the checkpoint holds no bytes of {len(missing)} blob(s) its v2 registry names')
    return WV.encode(WV.encode_manifest(m), words, {key: held[key] for key in refs})


def falcon_sessions(state, layout):
    """[(slot, way)] of the snapshot's Falcon sessions (their mark byte SCHEME_FALCON), in slot order; [] for a layout
    that names no mark."""
    L = layout
    if 'session_pad' not in L:
        return []
    count = struct.unpack_from('<I', state, L['session_count'])[0]
    try:
        view = memoryview(state).cast('B')
    except TypeError:                      # a ctypes array's '<c' view: read it as bytes
        view = memoryview(bytes(state))
    first = L['sessions'] + L['session_pad']
    marks = view[first:first + L['session_size'] * count:L['session_size']].tobytes()
    out = []
    for slot in (i for i, m in enumerate(marks) if m):
        out.append((slot, view[first + slot * L['session_size'] + 1]))
    return out


def falcon_record(slot, way, entry):
    """One record of a checkpoint's Falcon key blob: slot u32, way u32, then the table entry's bytes."""
    return struct.pack('<II', slot, way) + bytes(entry)


# ---- Root changes and backup contexts in a snapshot (docs/keys-and-identity.md) ------------------
def _view(state):
    try:
        return memoryview(state).cast('B')
    except TypeError:                      # a ctypes array's '<c' view: read it as bytes
        return memoryview(bytes(state))


def changed_slots(state, layout):
    """The slots whose cursor names a ROOT_CHANGE's key (Cursor.opened bit 1; only with the root pair layout), in slot
    order: the slots the checkpointer reads both ways of from the sink's changed-key table."""
    L = layout
    if 'changed_keys_address' not in L:
        return []
    view = _view(state)
    tags = view[L['roots'] + L['cursor_opened']:L['roots'] + L['roots_count'] * L['cursor_size']:L['cursor_size']]
    return [a for a in range(L['roots_count']) if tags[a] & TAG_CHANGED]   # the tag's low byte holds bits 0..2


def changed_record(slot, way, entry):
    """One record of a checkpoint's changed-key blob: slot u32, way u32, then the ChangedKey entry's bytes."""
    return struct.pack('<II', slot, way) + bytes(entry)


def changed_entries(blob, layout):
    """{(slot, way): entry bytes} of a changed-key blob (changed_record's)."""
    if not blob:
        return {}
    size = 8 + layout['changed_key_size']
    if len(blob) % size:
        raise ValueError('the changed-key blob is not whole records')
    return {struct.unpack_from('<II', blob, at): bytes(blob[at + 8:at + size]) for at in range(0, len(blob), size)}


def changed_fields(entry):
    """A ChangedKey entry's fields: (version, tag, key, SLH half, changed_at, term, changes)."""
    E = CHANGED_ENTRY
    return (struct.unpack_from('<I', entry, E['version'])[0], bytes(entry[E['tag']:E['tag'] + 32]),
            bytes(entry[E['key']:E['key'] + FALCON_PUBLIC]), bytes(entry[E['slh']:E['slh'] + SLH_BYTES]),
            int.from_bytes(entry[E['changed_at']:E['changed_at'] + 7], 'little'), bytes(entry[E['term']:E['term'] + 8]),
            struct.unpack_from('<I', entry, E['changes'])[0])


def opened_tag(key_hash):
    """auth.cuh opened_tag: the key hash's first 8 bytes (LE), bits 0..2 cleared, bit 0 set."""
    return (struct.unpack_from('<Q', key_hash)[0] & ~7) | 1


def changed_tag(key_hash, way):
    """auth.cuh changed_tag: opened_tag with bit 1 (a change) and bit 2 (its way)."""
    return opened_tag(key_hash) | TAG_CHANGED | (TAG_WAY if way else 0)


def changed_named(entries, slot, tag):
    """The pair (key, SLH half) the cursor tag `tag` of a changed slot names: its way's entry, stable, tagged so that
    changed_tag gives `tag`, its key hashing to its tag. ValueError otherwise (the card exports no state then)."""
    way = 1 if tag & TAG_WAY else 0
    entry = entries.get((slot, way))
    if entry is None:
        raise ValueError(f'slot {slot}\'s root changed this term but the checkpoint holds no changed-key entry at way {way}')
    version, key_hash, key, slh, _, _, _ = changed_fields(entry)
    if version & 1 or changed_tag(key_hash, way) != tag or _sha(key) != key_hash:
        raise ValueError(f'slot {slot}\'s changed-key entry is not the one its cursor names (being written, overwritten, '
                         'or damaged)')
    return key, slh


def backup_root(state, layout):
    """(the backup contexts' tree root, how many are open) of a snapshot (auth.cuh backup_root_whole): entry i's leaf
    H("backup-leaf/v1" || i u32 || its BACKUP_COMMITTED bytes) when open (at != 0), else zero; a node H("backup-node/v1"
    || left || right) unless both are zero. (zero root, 0) for a layout without contexts."""
    L = layout
    n = L.get('backup_entries', 0)
    if not n:
        return bytes(32), 0
    if n & (n - 1) or L['backup_committed'] != BACKUP_COMMITTED:
        raise ValueError('the backup contexts are not laid out as this host hashes them')
    view = _view(state)
    leaf_dom, node_dom = _domain('amoeba/tensor/backup-leaf/v1'), _domain('amoeba/tensor/backup-node/v1')
    level, open_ = [], 0
    for i in range(n):
        at = L['backup_offset'] + i * L['backup_entry_size']
        if struct.unpack_from('<Q', view, at)[0]:
            open_ += 1
            level.append(_sha(leaf_dom + struct.pack('<I', i) + view[at:at + BACKUP_COMMITTED].tobytes()))
        else:
            level.append(bytes(32))
    zero = bytes(32)
    while len(level) > 1:
        level = [zero if level[j] == zero and level[j + 1] == zero else _sha(node_dom + level[j] + level[j + 1])
                 for j in range(0, len(level), 2)]
    return level[0], open_


def falcon_entries(blob, layout):
    """{(slot, way): entry bytes} of a Falcon key blob (falcon_record's)."""
    if not blob:
        return {}
    size = 8 + layout['falcon_key_size']
    if len(blob) % size:
        raise ValueError('the Falcon key blob is not whole records')
    out = {}
    for at in range(0, len(blob), size):
        slot, way = struct.unpack_from('<II', blob, at)
        out[(slot, way)] = bytes(blob[at + 8:at + size])
    return out


def falcon_key_of(entry, key_hash, layout):
    """The 897 key bytes of a table entry, when it is stable and tagged with `key_hash` and they hash to it; else None."""
    L = layout
    version = struct.unpack_from('<I', entry, L['falcon_key_version'])[0]
    tag = bytes(entry[L['falcon_key_tag']:L['falcon_key_tag'] + 32])
    key = bytes(entry[L['falcon_key_key']:L['falcon_key_key'] + FALCON_PUBLIC])
    if version & 1 or tag != key_hash or hashlib.sha256(key).digest() != key_hash:
        return None
    return key


def session_spans(raw, at, count):
    """The carried sessions at byte `at` of an export: ([each session's 9 words, 72 bytes], the byte after the last).
    A Falcon session (mark SCHEME_FALCON in bits 40..47 of its first word, way 0 or 1 in 48..55) is followed by its key
    in FALCON_KEY_WORDS words, which must hash to its key and end in zero padding. Raises ValueError otherwise."""
    out = []
    for _ in range(count):
        if at + 72 > len(raw):
            raise ValueError('the export is shorter than its authority')
        w0 = struct.unpack_from('<Q', raw, at)[0]
        mark, way = (w0 >> 40) & 0xff, (w0 >> 48) & 0xff
        if w0 >> 56 or mark not in (0, SCHEME_FALCON) or way > 1 or (way and not mark):
            raise ValueError(f'a session word names no scheme or way: {w0:#x}')
        out.append(bytes(raw[at:at + 72]))
        if mark == SCHEME_FALCON:
            words = bytes(raw[at + 72:at + 72 + 8 * FALCON_KEY_WORDS])
            if len(words) != 8 * FALCON_KEY_WORDS or any(words[FALCON_PUBLIC:]) or \
                    hashlib.sha256(words[:FALCON_PUBLIC]).digest() != bytes(raw[at + 24:at + 56]):
                raise ValueError('a Falcon session\'s key words are not its key')
            at += 8 * FALCON_KEY_WORDS
        at += 72
    return out, at


def layout_base(words):
    """The layout dict from the kernel's words (len(LAYOUT) of them for version 3, len(LAYOUT_CREDIT) for version 4: a
    TC_CREDIT sink's, which also names the credit line's fields). A version 2 layout (a sink before the OPENs' positions
    were kept) names no position (NO_POSITION); a version 1 layout (before the settlement record was carried) no record
    either: its market is laid out Open, as it always was. Only version 4 names the credit fields."""
    words = [int(w) for w in words]
    v1, v2 = len(LAYOUT) - len(SETTLE) - len(OPENED_AT), len(LAYOUT) - len(OPENED_AT)
    if len(words) >= len(LAYOUT_CREDIT) and words[0] == CREDIT_LAYOUT_VERSION:
        return dict(zip(LAYOUT_CREDIT, words[:len(LAYOUT_CREDIT)]))
    if len(words) >= len(LAYOUT) and words[0] == LAYOUT_VERSION:
        return dict(zip(LAYOUT, words[:len(LAYOUT)]))
    if len(words) >= v2 and words[0] == 2:
        return dict(zip(LAYOUT, words[:v2] + [NO_POSITION]))
    if len(words) >= v1 and words[0] == 1:
        return dict(zip(LAYOUT, words[:v1] + [NO_SETTLEMENT] * len(SETTLE) + [NO_POSITION]))
    raise ValueError(f'not a version 1, 2, {LAYOUT_VERSION} or {CREDIT_LAYOUT_VERSION} checkpoint layout')


def opened_keys_bytes(layout):
    return layout['opened_keys_count'] * layout['opened_key_size']


def opened_offsets(keys, layout):
    """Byte offset by logical account in a flat table or an active pooled prefix."""
    size = layout['opened_key_size']
    if size <= 0 or len(keys) % size or len(keys) > opened_keys_bytes(layout):
        raise ValueError('invalid opened-key table length')
    if 'pool_layout' not in layout:
        if len(keys) != opened_keys_bytes(layout):
            raise ValueError('incomplete flat opened-key table')
        return range(0, len(keys), size)
    offsets = {}
    for at in range(0, len(keys), size):
        if not struct.unpack_from('<Q', keys, at)[0]:
            continue  # reserved concurrently, or a speculative OPEN still writing
        account = struct.unpack_from('<I', keys, at + size - 8)[0]
        if account >= layout['accounts_cap'] or account in offsets:
            raise ValueError('invalid or duplicate opened-key owner')
        offsets[account] = at
    return offsets


def opening_at(offsets, account):
    try:
        return offsets[account]
    except (KeyError, IndexError):
        raise ValueError(f'slot {account} has no opening key in the checkpoint') from None


def resting_book(state, L, pads=None):
    """The snapshot's resting book in book order (bids then asks, price ascending, each level's list from its head):
    [side*1024 + tick, position, account, remaining] each, as book_readback exports it. ValueError where the card's
    export refuses: a list that does not walk (a slot outside the book, more orders than it holds), or a count other
    than the market's."""
    u64 = struct.Struct('<Q').unpack_from
    u32 = struct.Struct('<I').unpack_from
    ticks, orders_cap, nil = L['ticks'], L['orders_cap'], L['nil']
    book, count = [], 0
    for side in range(2):
        for tick in range(ticks):
            at = u32(state, L['levels'] + (side * ticks + tick) * L['level_size'])[0]
            while at != nil:
                if at >= orders_cap or count >= orders_cap:
                    raise ValueError('the resting book does not walk (book_readback would not export it)')
                o = L['orders'] + at * L['order_size']
                if pads is not None:
                    pad = u32(state, L['order_ranges'] + at * 4)[0]
                    if pad:
                        pads[str(u64(state, o)[0])] = pad
                book.append(struct.pack('<4Q', side * 1024 + tick, u64(state, o)[0], u32(state, o + L['order_account'])[0],
                                        u32(state, o + L['order_remaining'])[0]))
                count += 1
                at = u32(state, o + L['order_next'])[0]
    live = u32(state, L['live'])[0]
    if count != live:
        raise ValueError(f'the book holds {count} resting orders, the market {live}')
    return b''.join(book)


def spot_market_words(state, L):
    """A spot market's export words (spot_state.words' market part, as core_b_spot.cuh export_market writes them at the
    term's end) laid out of the snapshot `state` in the spot layout L: [SPOT_MARK, executed, live, 1, total_base,
    total_quote, the roll input's four words], the grid [lo, step, lot], each market row's six words as the snapshot
    holds them, then the resting book (resting_book). ValueError for a layout outside the snapshot or a book that does
    not walk."""
    validate_spot_layout(L, len(state))
    u64 = struct.Struct('<Q').unpack_from
    u32 = struct.Struct('<I').unpack_from
    book = resting_book(state, L)
    rows = bytes(memoryview(state)[L['accounts']:L['accounts'] + SPOT_ROW * L['accounts_cap']])
    header = struct.pack('<10Q', SPOT_EXPORT_MARK, u64(state, L['executed'])[0], u32(state, L['live'])[0], 1,
                         u64(state, L['spot_total_base'])[0], u64(state, L['spot_total_quote'])[0],
                         *struct.unpack_from('<2Q', state, L['spot_roll_lots']),
                         *struct.unpack_from('<2Q', state, L['spot_roll_ticks']))
    grid = struct.pack('<3Q', *(u64(state, L[f'spot_grid_{name}'])[0] for name in ('lo', 'step', 'lot')))
    return header + grid + rows + book


def export_words(state, keys, layout, falcon=b'', changed=b'', worm_vm=b''):
    """The export's bytes (little-endian u64 words: the market words, then the carried authority) of the raw state
    `state` (sizeof(State) bytes) with the opened-keys table `keys`, the Falcon key blob `falcon` (falcon_record's
    records for the Falcon sessions the state names; b'' for none) and the changed-key blob `changed` (changed_record's,
    for the changed slots it names). Raises ValueError where the card's export refuses (a broken book walk; an opened
    slot whose key the table does not hold under the state's tag; a Falcon session whose key the blob does not hold at
    its slot and way, stable and tagged with its key hash; a changed slot whose named entry is not there). `worm_vm`:
    the v2 bank's blob records (vm_section; a TC_WORM_VM layout's): an opened bank's section goes last, as the term
    end's export puts it (worm_vm_host.export_section). A spot layout's (SPOT_LAYOUT) market words are
    spot_market_words'; its authority is the futures' own."""
    L = layout
    entries = falcon_entries(falcon, L) if 'session_pad' in L else {}
    moved = changed_entries(changed, L) if 'changed_keys_address' in L else {}
    offsets = opened_offsets(keys, L)
    if len(state) != L['state_bytes']:
        raise ValueError('the snapshot has another size than its layout')
    if 'opened_root' in L:
        authority_tail(L)
    u64 = struct.Struct('<Q').unpack_from
    u32 = struct.Struct('<I').unpack_from
    view = memoryview(state)
    if 'spot_layout' in L:       # a spot market's words (spot_state.words; core_b_spot.cuh export_market)
        market = spot_market_words(state, L)
    elif 'unified_layout' in L:  # a unified chain's market words (contract 14.3, laid out of the 14.6 block)
        import unified_state
        words = unified_state.snapshot_market_words(state, L, L['roots_count'])
        market = struct.pack(f'<{len(words)}Q', *words)
    else:
        if L['balance_size'] != 32:
            raise ValueError('the export needs the collateral row (32 bytes)')
        executed = u64(state, L['executed'])[0]
        live = u32(state, L['live'])[0]
        total = u64(state, L['total_collateral'])[0] if L['total_collateral'] != NO_COLLATERAL else 0
        # Each Balance: net_lots, collateral, sent, received.
        rows = bytes(view[L['accounts']:L['accounts'] + 32 * L['accounts_cap']])
        if 'ranges_layout' in L:
            validate_ranges_layout(L)
        pads = {} if 'ranges_layout' in L else None
        market = struct.pack('<4Q', executed, total, live, 1) + rows + resting_book(state, L, pads)
    # The carried authority (authority_readback): [R, C], R cursors [next, exhausted, revoked], C sessions, K, the K
    # opened slots [account, its Falcon key in 113 words], the opened root, the settlement record.
    roots, sessions = L['roots_count'], u32(state, L['session_count'])[0]
    cursors, opened = [], []
    for a in range(roots):
        c = L['roots'] + a * L['cursor_size']
        nxt, exhausted = u64(state, c)[0], u32(state, c + L['cursor_exhausted'])[0]
        keyed = u32(state, c + L['cursor_keyed'])[0]
        cursors.append(struct.pack('<3Q', nxt, exhausted, u64(state, c + L['cursor_revoked'])[0]))
        tag = u64(state, c + L['cursor_opened'])[0]
        if tag & TAG_CHANGED and 'changed_keys_address' in L:   # a ROOT_CHANGE's pair, from the changed-key blob
            key, slh = changed_named(moved, a, tag)
            flags = ROOT_CHANGED | (ROOT_SLH if any(slh) else 0)
            init_bytes = b''
            if not keyed:
                entry = opening_at(offsets, a)
                if not u64(keys, entry)[0]:
                    raise ValueError(f'slot {a} was opened and changed but the table holds no initial opening key')
                init_key = bytes(keys[entry + L['opened_key_key']:entry + L['opened_key_key'] + L['falcon_public']])
                flags |= ROOT_OPENED_INIT
                init_bytes = init_key.ljust(8 * ((L['falcon_public'] + 7) // 8), b'\0')
            opened.append(struct.pack('<Q', a | flags << 32) + key.ljust(8 * ((L['falcon_public'] + 7) // 8), b'\0') +
                          (slh if flags & ROOT_SLH else b'') + init_bytes)
            continue
        if keyed or not (nxt or exhausted):
            continue
        entry = opening_at(offsets, a)
        if not tag or u64(keys, entry)[0] != tag:
            raise ValueError(f'slot {a} was opened but the table holds no key under its tag (the card exports no state)')
        key = bytes(keys[entry + L['opened_key_key']:entry + L['opened_key_key'] + L['falcon_public']])
        slh = bytes(keys[entry + L['opened_key_slh']:entry + L['opened_key_slh'] + SLH_BYTES]) if 'opened_key_slh' in L else b''
        flags = ROOT_SLH if any(slh) else 0
        opened.append(struct.pack('<Q', a | flags << 32) + key.ljust(8 * ((L['falcon_public'] + 7) // 8), b'\0') +
                      (slh if flags else b''))
    words = [struct.pack('<2Q', roots, sessions), b''.join(cursors)]
    for i in range(sessions):
        v = L['sessions'] + i * L['session_size']
        k = L['session_key'] + v
        mark, way = (state[v + L['session_pad']], state[v + L['session_pad'] + 1]) if 'session_pad' in L else (0, 0)
        if mark not in (0, SCHEME_FALCON) or way > 1 or (way and not mark):
            raise ValueError(f'session {i} names no scheme or way (mark {mark}, way {way})')
        words.append(struct.pack('<3Q', u32(state, v)[0] | (u32(state, v + L['session_active'])[0] << 32) |
                                 (mark << 40) | (way << 48),
                                 u64(state, v + L['session_id'])[0], u64(state, v + L['session_granted_at'])[0]) +
                     bytes(view[k:k + 32]) +
                     struct.pack('<2Q', u64(state, v + L['session_nonce_top'])[0], u64(state, v + L['session_nonce_used'])[0]))
        if mark == SCHEME_FALCON:   # its key words (authority_readback's), from the entry its slot and way name
            entry = entries.get((i, way))
            key = falcon_key_of(entry, bytes(view[k:k + 32]), L) if entry is not None else None
            if key is None:
                raise ValueError(f'session {i} is a Falcon session whose key the checkpoint does not hold at its slot '
                                 f'and way {way} (the card exports no state)')
            words.append(key.ljust(8 * FALCON_KEY_WORDS, b'\0'))
    words.append(struct.pack('<Q', len(opened)))
    words += opened
    words.append(bytes(view[L['opened_root']:L['opened_root'] + 32]))
    # The market's deprecated schemes (authority_readback: two words after the opened root when there is one).
    deprecated = u32(state, L['deprecated_offset'])[0] if 'deprecated_offset' in L else 0
    if deprecated:
        words.append(struct.pack('<2Q', DEPRECATED_MARK, deprecated))
    if 'relist_week' in L:
        from service_state import RELIST_MARK, relist_at
        for name, size in (('relist_week', 16), ('relist_terms', 24)):
            offset = L.get(name)
            if type(offset) is not int or offset < 0 or offset % 8 or offset + size > len(state):
                raise ValueError(f'invalid weekly checkpoint offset {name}')
        week, expiry = struct.unpack_from('<2Q', state, L['relist_week'])
        terms = struct.unpack_from('<3Q', state, L['relist_terms'])
        tagged = struct.pack('<6Q', RELIST_MARK, week, expiry, *terms)
        relist_at(tagged, 0)
        words.append(tagged)
    # The settlement record (authority_readback's last SETTLE_WORDS: phase, source, n, value, k, s); all zero while
    # Open, and for a layout that names none (version 1, or no settlement in the build).
    if L.get('settle_phase', NO_SETTLEMENT) == NO_SETTLEMENT:
        words.append(bytes(8 * len(SETTLE)))
    else:
        words.append(struct.pack('<6Q', state[L['settle_phase']], state[L['settle_source']],
                                 *(u64(state, L[f'settle_{name}'])[0] for name in ('n', 'value', 'k', 's'))))
    # The credit line (authority_readback's credit words, a version 4 layout only: export format v5).
    credit = L.get('credit_owner', NO_CREDIT) != NO_CREDIT
    if credit:
        words.append(struct.pack('<4Q', u32(state, L['credit_owner'])[0],
                                 *(u64(state, L[name])[0] for name in ('credit_limit', 'short_d', 'short_r'))))
    # The oracle's two totals after it (authority_readback's oracle words, a layout with ORACLE_LAYOUT: format v6).
    if 'oracle_layout' in L:
        if not credit:
            raise ValueError('a layout naming the oracle totals without the credit line')
        words.append(struct.pack('<2Q', u64(state, L['oracle_in'])[0], u64(state, L['oracle_out'])[0]))
    raw = market + b''.join(words)
    if 'transfer_layout' in L:
        from service_state import parse, transfer_hash
        validate_transfer_layout(L)
        section = bytes(view[L['transfer_offset']:])
        if (struct.unpack_from('<2Q', section, 8) != (L['transfer_base'], L['transfer_markets']) or
                bytes(view[L['total_collateral']+16:L['total_collateral']+48]) != transfer_hash(section)):
            raise ValueError('checkpoint transfer section disagrees with its frozen bank')
        raw += section
    if 'ranges_layout' in L:
        validate_ranges_layout(L)
        from service_state import range_section, range_curve, NO_RANGE_POOL
        sigma, spread, pool = struct.unpack_from('<3I', state, L['range_terms'])
        claims = {}
        for a in range(L['accounts_cap']):
            for slot in range(8):
                pad, lots = struct.unpack_from('<Ii', state, L['range_claims'] + a * 64 + slot * 8)
                if pad or lots:
                    claims.setdefault(str(a), []).append([slot, pad, lots])
        base = struct.unpack_from('<q', state, L['range_base'])[0]
        slopes = struct.unpack_from(f"<{L['ticks']}q", state, L['range_slope'])
        value = maximum = base
        for slope in slopes[:-1]:
            value += slope
            maximum = max(maximum, value)
        capped = dict(sigma=sigma, spread_bps=spread, pool=None if pool == NO_RANGE_POOL else pool,
                      exposure=max(0, maximum), pool_pay_at_0=base, claims=claims, order_ranges=pads)
        wg_net = sum(n for n, _, _, _ in struct.iter_unpack('<qqQQ', rows))
        if list(slopes) != range_curve(capped, wg_net, L['ticks']):
            raise ValueError('checkpoint pool slopes disagree with claims')
        raw += range_section(capped, L['roots_count'])
    if 'transfer_layout' in L:
        parse(raw, L['accounts_cap'], L['roots_count'], market=u32(state, L['executed'] + 8)[0])
    return raw + vm_section(state, L, worm_vm)


# ---- The state root on the host (docs/runtime.md) -------------------------
# auth.cuh `commitment` as the production sink is built (TC_FORMAT_B, TC_COLLATERAL, TC_CHUNKED_LEVELS, TC_SETTLEMENT,
# TC_AUTH_MERKLE_AUTHORITY, TC_WORM_GUARD; no maker slots), over the export's words, so the words a recovery opens from
# are exactly the words hashed:
#   market    = H("market-state/c2" || market u32 || executed u64 || total collateral u64 || [a TC_CREDIT sink's
#               credit line: owner u32, limit, D, R u64] || [a TC_ORACLE_CASH sink's oracle totals: in, out u64] ||
#               TICKS, ORDERS, ACCOUNTS,
#               GROUP, live u32 || accounts tree (accounts-leaf/c1) || bid levels tree || ask levels tree (levels-leaf/v3:
#               each level's count and the RFC 6962 queue-node/v3 tree of its level-chunk/v3 digests))
#               (commitment/market.cuh market_root_stream; chunked_levels_model.market_root_c2)
#   authority = H("authority/m1" || R u32 || C u32 || roots tree (auth-roots/m1) || sessions tree (auth-sess/m1)) over
#               RG = auth_leaf_count(R) and SG = auth_leaf_count(S) leaves (S the sink's session capacity), then with
#               a non-zero opened root H("auth-opened/v1" || authority || opened root)
#               (auth.cuh seal, auth_m1_root; commitment_v2_model.authority_m1, authority_opened)
#   root      = H("auth-state/w2" || genesis || market || authority || the worm table's digest), or without the worm
#               guard H("auth-state/b2" || genesis || market || authority)
# Every tree is RFC 6962's with merkle-node/v2 nodes (commitment/tree.cuh). A Closed or Final market's root binds its
# node's event root (auth.cuh settle_phase_root over the kept results), which the export does not carry: state_roots
# takes it (`events`), snapshot_roots computes it from the snapshot (its results ring and the node's base). The Final
# form folds every settled leaf, as the sink does since 1 December; an older sink's root folded only the first 4,095
# (OLD_SETTLED_FOLD_LEAVES: the launch rehearsal's checkpoints give their certified roots with that cut). The Closed
# form has no card checkpoint yet.
# The sink's session capacity S is not in the layout: every leaf count from the session count's up to
# the one the snapshot's session region can hold is a candidate, and the root of each is returned. Accepting any of
# them is as binding as knowing S: each candidate is a commitment to the same words (trees of other shapes differ in
# a leaf-against-node domain), so no other words give a certified root under any of them.
# What the root does not bind directly: the bytes of the keys the term's OPENs installed (the export's opened slots).
# The root binds them through the opened root, a hash chain over (account, sha256(key)) in the order the OPENs applied,
# which the state does not keep: since layout version 3 the sink's opened-keys table holds each OPEN's position
# (OpenedKey.opened_at) and `opened_order` rebuilds the chain in that order; for an older sink's checkpoint it searches
# (OPENED_SEARCH_MAX slots). A checkpoint whose opened keys it cannot bind is not trusted (load_raw_checkpoint).
# Checked against the cards: the dev service's production-profile checkpoints of 1 December (RAMX, NANDX, BATX; terms
# 1-4, ranges 1-6; collateral rows, sessions, an opened root, the worm digest): every root equals the one the card wrote
# in its row and the quorum certified, at SG = 8,192 (S = 131,072).
GROUP = 16
OPENED_SEARCH_MAX = 8
OLD_SETTLED_FOLD_LEAVES = (1 << 12) - 1   # sinks before 1 December's fix: their settled fold's cut (state_roots)
WORM_TABLE_BYTES = 256 * 368 + 4 * 32 + 24 + 32   # worm.cuh Table: SLOTS Slot (368 bytes), SENDERS keys, the mark, the digest


def _domain(name):
    return name.encode().ljust(32, b'\0')


def _sha(data):
    return hashlib.sha256(data).digest()


_NODE, _EMPTY = _domain('amoeba/tensor/merkle-node/v2'), _sha(_domain('amoeba/tensor/merkle-empty/v2'))


def _tree(leaves):
    """RFC 6962 over hashed leaves (commitment/tree.cuh; commitment_v2_model.tree_hash)."""
    if not leaves:
        return _EMPTY
    while len(leaves) > 1:
        if len(leaves) & (len(leaves) - 1):         # not a power of two: split at the largest one below
            split = 1 << ((len(leaves) - 1).bit_length() - 1)
            return _sha(_NODE + _tree(leaves[:split]) + _tree(leaves[split:]))
        leaves = [_sha(_NODE + leaves[i] + leaves[i + 1]) for i in range(0, len(leaves), 2)]
    return leaves[0]


def _queue_root(side, price, orders):
    if not orders:
        return bytes(32)
    chk, qnd = _domain('amoeba/tensor/level-chunk/v3'), _domain('amoeba/tensor/queue-node/v3')
    digests = [_sha(chk + struct.pack('<IIII', side, price, c, len(orders[i:i + 32])) +
                    b''.join(struct.pack('<QIII' if len(o) == 4 else '<QII', *o) for o in orders[i:i + 32]))
               for c, i in enumerate(range(0, len(orders), 32))]

    def fold(d):
        if len(d) == 1:
            return d[0]
        split = 1 << ((len(d) - 1).bit_length() - 1)
        return _sha(qnd + fold(d[:split]) + fold(d[split:]))
    return fold(digests)


def level_trees(raw, at, live, ticks, chunked, order_ranges=None):
    """The bid and ask levels trees (commitment/market.cuh: levels-leaf/v3 over each level's count and chunked queue
    root, or levels-leaf/v2 over its orders) of the `live` resting orders at byte `at` of an export ([side*1024 + tick,
    position, account, remaining] each, in book order), and the byte after them. ValueError for orders out of book
    order or not of a market's sizes."""
    book = {}
    last = None
    for i in range(live):
        key, position, account, remaining = struct.unpack_from('<4Q', raw, at + 32 * i)
        side, price = divmod(key, 1024)
        if side > 1 or price >= ticks or account >> 32 or remaining >> 32 or (last is not None and (side, price) < last):
            raise ValueError('the book is not in book order')
        last = (side, price)
        record = (position, account, remaining)
        if order_ranges is not None:
            record += (order_ranges.pop(str(position), 0),)
        book.setdefault((side, price), []).append(record)
    if order_ranges:
        raise ValueError('range pad without resting order')
    level_domain = _domain('amoeba/tensor/levels-leaf/v3' if chunked else 'amoeba/tensor/levels-leaf/v2')
    sides = []
    for side in range(2):
        leaves = []
        for g in range(ticks // GROUP):
            data = bytearray(level_domain + struct.pack('<II', side, g))
            for price in range(g * GROUP, (g + 1) * GROUP):
                level = book.get((side, price), [])
                data += struct.pack('<I', len(level))
                if chunked:
                    data += _queue_root(side, price, level)
                else:
                    data += b''.join(struct.pack('<QII', *order) for order in level)
            leaves.append(_sha(bytes(data)))
        sides.append(_tree(leaves))
    return sides, at + 32 * live


def spot_market_root(raw, accounts, market, ticks, orders, chunked=True):
    """(the market root, the byte its authority starts at) of a spot export's market words (spot_state.words; a TC_SPOT
    sink's commitment/market.cuh header): H("market-state/s2" (chunked levels; "market-state/s1" over the v2 ones) ||
    market u32 || executed, total_base, total_quote, lo, step, lot u64 || the roll input's four words || TICKS, ORDERS,
    ACCOUNTS, GROUP, live u32 || accounts tree (accounts-leaf/s1: GROUP rows of six words) || bid levels tree || ask
    levels tree). ValueError for words no spot market holds: no SPOT_MARK, a walk not whole, a grid no market holds,
    rows that do not sum to their totals."""
    import spot_state
    words = len(raw) // 8
    if len(raw) % 8 or words < spot_state.HEADER_WORDS + spot_state.GRID_WORDS or not is_spot_export(raw):
        raise ValueError('not a spot export')
    header = struct.unpack_from(f'<{spot_state.HEADER_WORDS + spot_state.GRID_WORDS}Q', raw)
    _, executed, live, ok, total_base, total_quote = header[:6]
    roll, grid = header[6:10], header[10:13]
    if ok != 1:
        raise ValueError('the book walk was not whole')
    if not spot_state.grid_valid(*grid):
        raise ValueError(f'a spot export holds no grid a market can hold: {list(grid)}')
    at = 8 * (spot_state.HEADER_WORDS + spot_state.GRID_WORDS)
    if words < spot_state.market_words(accounts, live) + 2:
        raise ValueError('the export is shorter than its rows and book')
    rows = raw[at:at + SPOT_ROW * accounts]
    signed = struct.unpack_from(f'<{6 * accounts}q', rows)
    if sum(signed[0::6]) != total_base or sum(signed[1::6]) != total_quote:
        raise ValueError('a spot export\'s rows do not sum to its totals')
    leaf = _domain('amoeba/tensor/accounts-leaf/s1')
    account_leaves = [_sha(leaf + struct.pack('<I', g) + rows[SPOT_ROW * GROUP * g:SPOT_ROW * GROUP * (g + 1)])
                      for g in range(accounts // GROUP)]
    sides, at = level_trees(raw, at + SPOT_ROW * accounts, live, ticks, chunked)
    label = _domain('amoeba/tensor/market-state/s2' if chunked else 'amoeba/tensor/market-state/s1')
    root = _sha(label + struct.pack('<IQQQQQQ4Q', market, executed, total_base, total_quote, *grid, *roll) +
                struct.pack('<IIIII', ticks, orders, accounts, GROUP, live) +
                _tree(account_leaves) + sides[0] + sides[1])
    return root, at


def auth_leaf_count(n):
    """auth.cuh auth_leaf_count: the power of two (at least 2) of GROUP-entry leaves that covers n."""
    g, need = 2, (n + GROUP - 1) // GROUP
    while g < need:
        g <<= 1
    return g


def node_events(genesis, market, base, executed, leaves):
    """auth.cuh node_events: the event root of the node after position `base` up to `executed`, over its leaves (the
    kept results' history, position base + 1 first): H("node-events/b1" || genesis || market u32 || first u64 || count
    u64 || the RFC 6962 tree of the leaves) (commitment/format_b.cuh node_events_root; format_b_model)."""
    if len(leaves) != executed - base:
        raise ValueError('a leaf a position')
    return _sha(_domain('amoeba/tensor/node-events/b1') + genesis + struct.pack('<IQQ', market, base + 1, executed - base) +
                _tree(list(leaves)))


def unified_engine_root(raw, accounts, ticks, orders, chunked=True, sizes=None):
    """(the engine root, the byte its authority starts at) of a unified export's market words (contract 14.3; the
    engine root of contract 13 in form u2 (chunked levels) or u1). `sizes`: the engine's SECTIONS and DIRECTORY
    (unified_commitment_model.Sizes; None: the contract's defaults, 8 and 256), which the export does not carry.
    ValueError for words no unified chain holds."""
    import unified_commitment_model as UC
    import unified_state as US
    words = struct.unpack(f'<{len(raw) // 8}Q', raw)
    state, size = US.parse_market(words, accounts)
    sizes = sizes or UC.Sizes(ticks, orders, accounts, US.SECTIONS_DEFAULT, US.DIRECTORY_DEFAULT)
    if (sizes.ticks, sizes.orders, sizes.accounts) != (ticks, orders, accounts):
        raise ValueError('the engine\'s sizes are not the export\'s')
    for _, e, _ in state.live():
        US.check_book(e.section, accounts, orders)   # a section whose book is not sound has no root (14.8)
    return US.engine_view(state, sizes, 'u2' if chunked else 'u1').root, 8 * size


def state_roots(raw, accounts, market, genesis, ticks, orders, worm_digest=None, sessions_max=None, events=None,
                settled_fold=None, backup=None, chunked=True, unified_sizes=None, worm_staged=None):
    """The state roots of the export `raw`, {session leaves SG: root} (one per candidate session capacity: above)
    (service_state.py's
    words: the market, then the carried authority, then the settlement record) for a market `market` of `accounts`
    rows, `ticks` prices and `orders` book slots, under `genesis` (32 bytes), with the worm table's digest (None: a
    sink without the worm guard). `sessions_max`: the most sessions the sink can hold (None: no bound but 2^20).
    `events`: for a Closed or Final market, the event root of the state's node (node_events: its root binds it in
    place of the open market's); None for one leaves it uncomputed (ValueError). `settled_fold`: a Final market's
    settled leaves folded only up to that many (an old sink's cut, OLD_SETTLED_FOLD_LEAVES); None: every leaf.
    `backup`: the backup contexts' tree root while one is open (backup_root; the export does not carry them), else None.
    Raises ValueError for words no state of the chain can have.
    A unified chain's export (contract 14.3) binds its engine root under auth-state/u2 (u1 unchunked), 14.8;
    `unified_sizes` gives its engine's SECTIONS and DIRECTORY (unified_engine_root). With the engine's worm (its export
    ends with the bank's v2 section: the bank is open) the engine root is folded with the bank's live manifest head and
    its subroot (unified_commitment_model.engine_worm_fold; docs/worm.md 6.8), the live
    manifest being the carried one with `worm_staged` (the staged parts' ids, ascending: vm_staged's; None or [] for
    none: a term end's export cannot name them, so its root is checked this way only while no part is staged).
    A TC_WORM_VM export's v2 section (last: worm_vm_section.split) binds the state root while a worm is active: the
    authority is then H("auth-worm/v2" || authority || the active subroot) after the deprecated set's fold (auth.cuh
    seal), computed here from the section's carried manifest (its headers and states)."""
    import worm_vm_section as WV
    raw, vm = WV.split(raw)
    worm_subroot = None
    if vm:
        parsed = WV.decode(vm)['parsed']
        if WV.active_count(parsed):
            worm_subroot = WV.subroot(parsed)
    words = len(raw) // 8
    u64 = struct.Struct('<Q').unpack_from
    if len(raw) % 8 or words < 4:
        raise ValueError('not an export')
    if accounts % GROUP or ticks % GROUP:
        raise ValueError('accounts and ticks are whole leaves')
    spot = is_spot_export(raw)
    unified = is_unified_export(raw)
    if unified:              # a unified chain's market words and engine root (contract 13, 14.8); the authority as below
        if worm_digest is not None:
            raise ValueError('a unified chain holds no worm table (TC_UNIFIED refuses the guard)')
        spot_root, at = unified_engine_root(raw, accounts, ticks, orders, chunked, unified_sizes)
        if vm:               # the engine's worm bank, open (worm_vm_section.live_manifest; engine_worm_fold)
            import unified_commitment_model as UC
            d = WV.decode(vm)
            live = WV.live_manifest(d['manifest'], worm_staged or ())
            spot_root = UC.engine_worm_fold(spot_root, WV.manifest_head(live), WV.subroot(d['parsed']))
        worm_subroot = None  # (the unified authority folds no worm: the engine root binds the bank)
    elif spot:               # a spot market's words and root (spot_market_root); the authority after them as below
        spot_root, at = spot_market_root(raw, accounts, market, ticks, orders, chunked)
    else:
        executed, total, live, ok = struct.unpack_from('<4Q', raw)
        if ok != 1:
            raise ValueError('the book walk was not whole')
        rows = raw[32:32 + 32 * accounts]
        acc = _domain('amoeba/tensor/accounts-leaf/c1')
        account_leaves = [_sha(acc + struct.pack('<I', g) + rows[512 * g:512 * (g + 1)])
                          for g in range(accounts // GROUP)]
        at = 32 + 32 * accounts
        if words < at // 8 + 4 * live + 2:
            raise ValueError('the export is shorter than its book')
        levels_at = at
        at += 32 * live
    roots, count = struct.unpack_from('<2Q', raw, at)
    at += 16
    if words < at // 8 + 3 * roots + 9 * count + 1 or roots >> 32 or count >> 32:
        raise ValueError('the export is shorter than its authority')
    cursors = raw[at:at + 24 * roots]
    at += 24 * roots
    # Each session's 9 words (a Falcon session's key words after them are checked against its key hash and skipped:
    # the authority binds the hash, and the mark and way through the active word).
    spans, at = session_spans(raw, at, count)
    sessions = b''.join(spans)
    if len(raw) < at + 8:
        raise ValueError('the export is shorter than its authority')
    opened = u64(raw, at)[0]
    at += 8
    for _ in range(opened):          # an entry with an SLH half (bit 0) adds 4 words; ROOT_OPENED_INIT (bit 2) adds 113
        if at + 8 > len(raw):
            raise ValueError('the export is shorter than its opened slots')
        flags = u64(raw, at)[0] >> 32
        if flags & ~(ROOT_SLH | ROOT_CHANGED | ROOT_OPENED_INIT) or ((flags & ROOT_OPENED_INIT) and not (flags & ROOT_CHANGED)):
            raise ValueError('an opened-slot entry with unknown flags')
        at += 8 * 114 + (32 if flags & ROOT_SLH else 0) + (8 * FALCON_KEY_WORDS if flags & ROOT_OPENED_INIT else 0)
    opened_root = raw[at:at + 32]
    deprecated = 0          # the market's deprecated schemes: two words after the opened root when it has any
    if len(raw) >= at + 48 and u64(raw, at + 32)[0] == DEPRECATED_MARK:
        deprecated = u64(raw, at + 40)[0]
        if not deprecated or deprecated >> 32:
            raise ValueError('not a set of deprecated schemes')
        raw = raw[:at + 32] + raw[at + 48:]      # the rest of the words as without them
    from service_state import transfer_suffix, transfer_hash, parse
    if spot or unified:
        # A spot (or unified) export ends with its opened root and six zero record words: no settlement, credit line,
        # oracle totals or transfer section (a spot sink is built with none; spot_state.words; contract 14.3).
        if len(raw) != at + 32 + 48 or any(raw[at + 32:]):
            raise ValueError(f'a {"unified" if unified else "spot"} export does not end with its opened root and six '
                             'zero record words')
        label = (('amoeba/tensor/auth-state/u2' if chunked else 'amoeba/tensor/auth-state/u1') if unified else None)
        return _candidates(roots, count, cursors, sessions, opened, opened_root, deprecated, backup, worm_subroot,
                           worm_digest, sessions_max, genesis, spot_root, label)
    from service_state import relist_at, split_ranges, NO_RANGE_POOL
    contract, record_at = relist_at(raw, at + 32)
    original = raw
    raw, capped = split_ranges(raw, record_at, roots)
    if contract:
        raw = raw[:at + 32] + raw[record_at:]
    section = transfer_suffix(raw, at + 32)
    if section:
        parse(original, accounts, roots, market=market)
        raw = raw[:-len(section)]
    if len(raw) not in (at + 32, at + 32 + 48, at + 32 + 48 + 32, at + 32 + 48 + 32 + 16):
        raise ValueError('the export does not end with its opened root and settlement record')
    record = struct.unpack_from('<6Q', raw, at + 32) if len(raw) >= at + 80 else (0,) * 6
    # A TC_CREDIT sink's export (service_state.py v5): the credit line after the record, hashed after the total in the
    # market's header and in a Final market's (commitment/market.cuh, settle/commit.cuh final_hash_b): owner u32, then
    # limit, D, R u64. None: a sink without it (its roots as before).
    credit = struct.unpack_from('<4Q', raw, at + 80) if len(raw) >= at + 112 else None
    if credit is not None and credit[0] >> 32:
        raise ValueError('a credit owner is a u32')
    credit_bytes = struct.pack('<IQQQ', *credit) if credit is not None else b''
    # A TC_ORACLE_CASH sink's export (service_state.py v6): the oracle's two totals after the credit line, hashed after
    # it in both headers (docs/oracle.md): in, out u64. Never more out than ever came in.
    oracle = struct.unpack_from('<2Q', raw, at + 112) if len(raw) == at + 128 else None
    if oracle is not None and oracle[1] > oracle[0]:
        raise ValueError('oracle totals that pay out more than ever came in')
    credit_bytes += struct.pack('<QQ', *oracle) if oracle is not None else b''   # both after the total, in order
    if section:
        credit_bytes += transfer_hash(section)
    market_domain = _domain('amoeba/tensor/market-state/c2' if chunked else 'amoeba/tensor/market-state/c1')
    if capped and not chunked:
        raise ValueError('range markets require chunked levels')
    sides, _ = level_trees(raw, levels_at, live, ticks, chunked, dict(capped['order_ranges']) if capped else None)
    range_header = range_root = b''
    if capped is not None:
        market_domain = _domain('amoeba/tensor/market-state/r1')
        pool = capped['pool'] if capped['pool'] is not None else NO_RANGE_POOL
        range_header = struct.pack('<qQIII', capped['pool_pay_at_0'], capped['exposure'], capped['sigma'],
                                   capped['spread_bps'], pool)
        leaves = [bytes(32)] * (accounts // GROUP)
        groups = {}
        for account, slots in capped['claims'].items():
            group, offset = divmod(int(account), GROUP)
            data = groups.setdefault(group, bytearray(64 * GROUP))
            for slot, pad, lots in slots:
                struct.pack_into('<Ii', data, 64 * offset + 8 * slot, pad, lots)
        for group, data in groups.items():
            leaves[group] = _sha(_domain('amoeba/tensor/ranges-leaf/r1') + struct.pack('<I', group) + data)
        range_root = _tree(leaves)
    market_root = _sha(market_domain + struct.pack('<IQQ', market, executed, total) +
                       credit_bytes + range_header + struct.pack('<IIIII', ticks, orders, accounts, GROUP, live) +
                       _tree(account_leaves) + sides[0] + sides[1] + range_root)
    phase, source, n, value, k, s = record
    if not phase and any(record):
        raise ValueError('an Open market holds no settlement record')
    if phase > 2 or source > 1:
        raise ValueError(f'not a settlement record: phase {phase} source {source}')
    if phase and (events is None or len(events) != 32):
        raise ValueError('a Closed or Final market: its root binds its node\'s event root, which was not given')
    if phase == 1:
        # settle/commit.cuh closed_hash_b: H("market-closed/b1" || the open market root || n u64 || events).
        market_root = _sha(_domain('amoeba/tensor/market-closed/b1') + market_root + struct.pack('<Q', n) + events)
    elif phase == 2:
        if capped is not None and any(capped[k] for k in ('exposure', 'pool_pay_at_0', 'claims', 'order_ranges')):
            raise ValueError('a Final market must have cleared its ranges')
        # settle/commit.cuh final_hash_b (TC_COLLATERAL): H("market-settled/c1" || market u32 || executed u64 || events ||
        # TICKS, ORDERS, ACCOUNTS, GROUP u32 || n u64 || source u8 || value, k, s u64 || total collateral u64 || the tree
        # of the settled-leaf/c1 leaves over the same 32-byte rows).
        # Every settled leaf (settle/chain.cuh final_root_scalar_b, its fold sized for them since 1 December). A sink
        # before that fix folded with a 12-peak accumulator whose refusal past 2^12 - 1 leaves it ignored, so its root
        # binds only the first OLD_SETTLED_FOLD_LEAVES leaves (accounts 0 to 65,519): `settled_fold` gives that cut
        # for such a sink's checkpoints (snapshot_roots(old_fold=True); checked against the cards' Final checkpoints
        # of the launch rehearsal, 1 December).
        settled = _domain('amoeba/tensor/settled-leaf/c1')
        tree = _tree([_sha(settled + struct.pack('<I', g) + rows[512 * g:512 * (g + 1)])
                      for g in range(min(accounts // GROUP, settled_fold or accounts // GROUP))])
        market_root = _sha(_domain('amoeba/tensor/market-settled/c1') + struct.pack('<IQ', market, executed) + events +
                           struct.pack('<IIII', ticks, orders, accounts, GROUP) +
                           struct.pack('<QBQQQ', n, source, value, k, s) + struct.pack('<Q', total) + credit_bytes +
                           tree)
    return _candidates(roots, count, cursors, sessions, opened, opened_root, deprecated, backup, worm_subroot,
                       worm_digest, sessions_max, genesis, market_root)


def _candidates(roots, count, cursors, sessions, opened, opened_root, deprecated, backup, worm_subroot, worm_digest,
                sessions_max, genesis, market_root, label=None):
    """state_roots' {session leaves: root} over the authority's parsed words and the market root. `label`: a unified
    chain's auth-state label (contract 14.8: H(label || genesis || engine root || authority), no worm table)."""
    if not any(opened_root) and opened:
        raise ValueError('slots opened this term with no opened root')
    rdom, sdom = _domain('amoeba/tensor/auth-roots/m1'), _domain('amoeba/tensor/auth-sess/m1')
    root_leaves = []
    for g in range(auth_leaf_count(roots)):
        data = bytearray(rdom + struct.pack('<I', g))
        for a in range(g * GROUP, (g + 1) * GROUP):
            if a < roots:
                n, exhausted, revoked = struct.unpack_from('<3Q', cursors, 24 * a)
                if exhausted >> 32:
                    raise ValueError('a root cursor is not one the chain can hold')
                data += struct.pack('<QIQ', n, exhausted, revoked)
            else:
                data += bytes(20)
        root_leaves.append(_sha(bytes(data)))
    roots_tree = _tree(root_leaves)
    packed = []
    for i in range(count):
        # The active word is active | mark << 8 | way << 16 (auth.cuh session_active_word): 0 above the low byte for
        # an Ed25519 session, as before.
        w = struct.unpack_from('<9Q', sessions, 72 * i)
        packed.append(struct.pack('<IIQQ', w[0] & 0xffffffff, w[0] >> 32, w[1], w[2]) + sessions[72 * i + 24:72 * i + 56] +
                      struct.pack('<QQ', w[7], w[8]))
    first, top = auth_leaf_count(count), auth_leaf_count(min(sessions_max if sessions_max is not None else 1 << 20, 1 << 20))
    if top < first:
        raise ValueError('more sessions than the sink can hold')
    zero = bytes(72)
    session_leaves = [_sha(sdom + struct.pack('<I', g) + b''.join(packed[i] if i < count else zero
                                                                    for i in range(g * GROUP, (g + 1) * GROUP)))
                      for g in range(top)]
    # Every power-of-two prefix of the leaves is a candidate tree; each one's root is the left subtree of the next.
    candidates, size = {}, first
    subtree = _tree(session_leaves[:first])
    while True:
        authority = _sha(_domain('amoeba/tensor/authority/m1') + struct.pack('<II', roots, count) + roots_tree + subtree)
        if any(opened_root):
            authority = _sha(_domain('amoeba/tensor/auth-opened/v1') + authority + opened_root)
        if backup is not None:        # auth.cuh seal: the open backup contexts' root, then the deprecated set
            authority = _sha(_domain('amoeba/tensor/auth-backup/v1') + authority + backup)
        if deprecated:
            authority = _sha(_domain('amoeba/tensor/auth-deprec/v1') + authority + struct.pack('<I', deprecated))
        if worm_subroot is not None:     # a worm active in the v2 bank
            import worm_vm_section as WV
            authority = _sha(WV.WORM_FOLD_DOMAIN + authority + worm_subroot)
        if label is not None:
            candidates[size] = _sha(_domain(label) + genesis + market_root + authority)
        elif worm_digest is None:
            candidates[size] = _sha(_domain('amoeba/tensor/auth-state/b2') + genesis + market_root + authority)
        else:
            candidates[size] = _sha(_domain('amoeba/tensor/auth-state/w2') + genesis + market_root + authority +
                                    worm_digest)
        if size >= top:
            return candidates
        subtree = _sha(_NODE + subtree + _tree(session_leaves[size:2 * size]))
        size *= 2


RECEIPT_BYTES, RECEIPT_POSITION, RECEIPT_HISTORY = 168, 56, 136   # auth.cuh Receipt: its Result's position and history


def snapshot_roots(state, raw, layout, genesis, old_fold=False, chunked=True):
    """The candidate state roots (a set) of the export `raw` laid out from the raw snapshot `state` in `layout`: the
    market id, the worm table's digest (the snapshot's last field: present when the bytes after the opened root are
    exactly one worm table) and the session bound are read from the snapshot as the sink laid it out (auth.cuh State,
    tc.cuh MarketState). A Closed or Final market's node event root (node_events) comes from the snapshot too: the node's
    base position (settle::Chain base, after the 40-byte Record and the 24-byte Terms) and the kept results
    (State.receipts[H], which end where session_count begins: result at (position - 1) % H, its position checked as
    auth.cuh receipt_at does); H is the sink's TC_HISTORY, not in the layout, so every power of two the session region
    can hold beside the sessions is a candidate (each as binding: the root fixes the leaves, wherever they were read).
    `old_fold`: a Final market's root as a sink before 1 December's fix computed it (OLD_SETTLED_FOLD_LEAVES)."""
    L = layout
    if 'unified_layout' in L:
        # A unified chain's snapshot (contract 14.6): no single market, record or worm table; its sizes from the block.
        import unified_commitment_model as UC
        if authority_tail(L):
            raise ValueError('a unified snapshot holds no worm table')
        contexts, open_ = backup_root(state, L)
        region = L['session_count'] - L['sessions']
        sizes = UC.Sizes(L['u_ticks'], L['u_orders_cap'], L['u_accounts'], L['u_sections_cap'], L['u_directory_cap'])
        return set(state_roots(raw, L['u_accounts'], 0, genesis, L['u_ticks'], L['u_orders_cap'], None,
                               region // L['session_size'], backup=contexts if open_ else None, chunked=chunked,
                               unified_sizes=sizes, worm_staged=vm_staged(state, L)).values())
    market = struct.unpack_from('<I', state, L['executed'] + 8)[0]   # MarketState: digest[32], executed u64, market u32
    # The fields after the opened root: a root pair layout's backup contexts, their tree and count and the deprecated
    # set (deprecated_offset is the last), then the worm table when the build has one.
    base_bytes = L.get('transfer_offset', L['state_bytes'])
    guard = authority_tail(L)
    if guard and 'vm_layout' in L:      # a TC_WORM_VM state: the guard's table is before the bank, its digest named
        worm = bytes(state[L['vm_guard_digest']:L['vm_guard_digest'] + 32])
    else:
        # the table's digest ends it: last, or right before the pool counts
        end = base_bytes - (POOL_COUNTS_BYTES if guard and base_tail(L)[1] else 0)
        worm = bytes(state[end-32:end]) if guard else None
    contexts, open_ = backup_root(state, L)
    region = L['session_count'] - L['sessions']
    args = (raw, L['accounts_cap'], market, genesis, L['ticks'], L['orders_cap'], worm, region // L['session_size'])
    extra = dict(backup=contexts if open_ else None, chunked=chunked)
    phase = state[L['settle_phase']] if L.get('settle_phase', NO_SETTLEMENT) != NO_SETTLEMENT else 0
    if not phase:
        return set(state_roots(*args, **extra).values())
    if L['settle_phase'] != L['settle_n'] + 32:
        raise ValueError('the settlement record is not laid out as settle.cuh Record')
    base = struct.unpack_from('<Q', state, L['settle_n'] + 64)[0]
    executed = struct.unpack_from('<Q', state, L['executed'])[0]
    count = struct.unpack_from('<I', state, L['session_count'])[0]
    out = set()
    receipt_bytes = RECEIPT_BYTES
    for bits in range(17):
        h = 1 << bits
        if executed - base > h or base > executed or receipt_bytes * h > region - count * L['session_size'] or \
                (region - receipt_bytes * h) % L['session_size']:
            continue
        first = L['session_count'] - receipt_bytes * h
        leaves = []
        for p in range(base + 1, executed + 1):
            at = first + receipt_bytes * ((p - 1) % h)
            if struct.unpack_from('<Q', state, at + RECEIPT_POSITION)[0] != p:
                break
            leaves.append(bytes(state[at + RECEIPT_HISTORY:at + RECEIPT_HISTORY + 32]))
        else:
            out |= set(state_roots(*args, events=node_events(genesis, market, base, executed, leaves),
                                   settled_fold=OLD_SETTLED_FOLD_LEAVES if old_fold else None, **extra).values())
    if not out:
        raise ValueError('a Closed or Final market whose node\'s results the snapshot does not keep')
    return out


def opened_slots(raw, accounts, slh_out=None):
    """The export's opened slots [(account, 897-byte key)] and its opened root (service_state.py's layout, `accounts`
    market rows). `slh_out` (a dict, when given) takes {account: SLH-DSA half} of the paired ones and, under
    'changed', the accounts whose entry is a ROOT_CHANGE's."""
    at = authority_at(raw, accounts)
    roots, count = struct.unpack_from('<2Q', raw, at)
    _, at = session_spans(raw, at + 16 + 24 * roots, count)
    slots = []
    n, at = struct.unpack_from('<Q', raw, at)[0], at + 8
    for _ in range(n):
        word = struct.unpack_from('<Q', raw, at)[0]
        account, flags = word & 0xffffffff, word >> 32
        slots.append((account, bytes(raw[at + 8:at + 8 + 897])))
        end = at + 8 * 114
        if flags & ROOT_SLH:
            if slh_out is not None:
                slh_out[account] = bytes(raw[end:end + 32])
            end += 32
        if flags & ROOT_CHANGED and slh_out is not None:
            slh_out.setdefault('changed', set()).add(account)
        if flags & ROOT_OPENED_INIT:
            if slh_out is not None:
                slh_out.setdefault('opened_init', {})[account] = bytes(raw[end:end + 897])
            end += 8 * FALCON_KEY_WORDS
        at = end
    return slots, bytes(raw[at:at + 32])


def opened_positions(keys, layout, accounts):
    """{account: the position of the OPEN that installed its key} from the opened-keys table `keys` as the sink keeps it
    (auth.cuh OpenedKey.opened_at), for the given accounts; None for a layout that names no position (version 1, 2)."""
    at = layout.get('opened_key_position', NO_POSITION)
    if at == NO_POSITION:
        return None
    offsets = opened_offsets(keys, layout)
    positions = {}
    for account in accounts:
        position = opening_at(offsets, account) + at
        positions[account] = int.from_bytes(keys[position:position + 7], 'little')
    return positions


def opened_order(slots, opened_root, positions=None, slh=None):
    """The order in which the term's OPENs applied, as accounts, when the opened slots `slots` [(account, key)] give
    the opened root by auth.cuh opened_step (H("amoeba/tensor/opened/v1" || root || account u32 || sha256(key)) from
    zero) in it; else None. With `positions` ({account: its OPEN's position}, opened_positions) the order is theirs:
    one pass over the slots, as many as the term opened. Without (a sink before OpenedKey.opened_at) it is found by
    search, for at most OPENED_SEARCH_MAX slots. The positions are only a hint: whatever they say, a key other than
    the one an OPEN installed, or another order, gives another root."""
    import itertools
    if not slots:
        return [] if not any(opened_root) else None
    dom, pair = _domain('amoeba/tensor/opened/v1'), _domain('amoeba/tensor/opened-pair/v1')
    slh = slh or {}
    # An OPEN_PAIR's step also takes its SLH half (auth.cuh pair_step); an OPEN's is as it was.
    steps = {account: (pair if account in slh else dom, struct.pack('<I', account) + _sha(key) + slh.get(account, b''))
             for account, key in slots}

    def chain(order):
        root = bytes(32)
        for account in order:
            domain, step = steps[account]
            root = _sha(domain + root + step)
        return root
    if positions is not None:
        at = [positions.get(account, 0) for account, _ in slots]
        if 0 in at or len(set(at)) != len(at):
            return None                      # every OPEN has a position of its own
        order = [account for _, account in sorted(zip(at, (a for a, _ in slots)))]
        return order if chain(order) == opened_root else None
    if len(slots) > OPENED_SEARCH_MAX:
        return None
    for order in itertools.permutations([account for account, _ in slots]):
        if chain(order) == opened_root:
            return list(order)
    return None


def opened_steps(state, keys, layout, changed, term):
    """The term's steps into the opened root, from a root pair layout's snapshot `state`, its opened-keys table `keys`
    and changed-key blob `changed` (changed_record's: both ways of every changed slot), `term` the genesis id's first 8
    bytes: [(position, domain, account, sha256(key), SLH half or None)] sorted by position, and whether they are all of
    them. Each OPEN or OPEN_PAIR (a slot keyless at genesis that moved: its opened-keys entry, tagged opened_tag of its
    key, at OpenedKey.opened_at) and each ROOT_CHANGE (the way its cursor names, and the other way's entry for the
    change before it when the named one is the slot's second this term: same term, one change fewer). A slot changed
    three times or more this term lost a step to the two ways (auth.cuh changed_keys): not complete then, and the
    opened root cannot be rebuilt (load_raw_checkpoint then needs a quorum's identical copies)."""
    L = layout
    if 'changed_keys_address' not in L or L.get('opened_key_position', NO_POSITION) == NO_POSITION:
        raise ValueError('not a root pair layout')
    u64 = struct.Struct('<Q').unpack_from
    u32 = struct.Struct('<I').unpack_from
    moved = changed_entries(changed, L)
    plain, pair, change = (_domain('amoeba/tensor/opened/v1'), _domain('amoeba/tensor/opened-pair/v1'),
                           _domain('amoeba/tensor/root-change/v1'))
    steps, complete = [], True
    offsets = opened_offsets(keys, L)
    accounts = (set(offsets).union(a for a, _ in moved) if 'pool_layout' in L else range(L['roots_count']))
    for a in accounts:
        if a >= L['roots_count']:
            continue
        c = L['roots'] + a * L['cursor_size']
        tag = u64(state, c + L['cursor_opened'])[0]
        if not tag:
            continue
        if not u32(state, c + L['cursor_keyed'])[0]:       # keyless at genesis: an OPEN or OPEN_PAIR moved it first
            e = opening_at(offsets, a)
            key = bytes(keys[e + L['opened_key_key']:e + L['opened_key_key'] + L['falcon_public']])
            slh = bytes(keys[e + L['opened_key_slh']:e + L['opened_key_slh'] + SLH_BYTES])
            h = _sha(key)
            if u64(keys, e)[0] != opened_tag(h) or (not tag & TAG_CHANGED and u64(keys, e)[0] != tag):
                raise ValueError(f'slot {a} was opened but the table holds no key under its tag')
            position = int.from_bytes(keys[e + L['opened_key_position']:e + L['opened_key_position'] + 7], 'little')
            steps.append((position, pair if any(slh) else plain, a, h, slh if any(slh) else None))
        if tag & TAG_CHANGED:
            way = 1 if tag & TAG_WAY else 0
            changed_named(moved, a, tag)                       # the named entry is the one the cursor names
            _, h, _, slh, at, made, n = changed_fields(moved[(a, way)])
            if made != term or not n:
                raise ValueError(f'slot {a}\'s changed-key entry is not this term\'s')
            steps.append((at, change, a, h, slh))
            if n >= 2:
                other = moved.get((a, way ^ 1))
                if other is None:
                    raise ValueError(f'slot {a} changed twice this term but the checkpoint holds one change')
                version, h2, key2, slh2, at2, made2, n2 = changed_fields(other)
                if version & 1 or made2 != term or n2 != n - 1 or _sha(key2) != h2 or at2 >= at:
                    raise ValueError(f'slot {a}\'s earlier change this term is not in its other way')
                steps.append((at2, change, a, h2, slh2))
            if n >= 3:
                complete = False
    steps.sort(key=lambda s: s[0])
    if len({s[0] for s in steps}) != len(steps):
        raise ValueError('two steps into the opened root at one position')
    return steps, complete


def opened_chain(steps):
    """auth.cuh opened_step and pair_step over `steps` (opened_steps') from zero."""
    root = bytes(32)
    for _, domain, account, h, slh in steps:
        root = _sha(domain + root + struct.pack('<I', account) + h + (slh if slh is not None else b''))
    return root


def _vm_region(st, section, guard):
    """TEST (snapshot_of_export): appends to the snapshot `st` a v2 bank holding `section`'s, in a compact layout of
    its own after the worm table (or the authority), and its words; returns (the VM layout's fields, the blob records
    the driver would have read from the arena)."""
    guard_digest = len(st) - 32 if guard else MASK
    st.extend(bytes(-len(st) % 16))
    region, f, records = _vm_bank(section, len(st), guard_digest)
    st.extend(region)
    f['vm_state_bytes'] = len(st)
    return f, records


def _vm_bank(section, bank, guard_digest, unified=False, staged=()):
    """TEST: (the bank's bytes with its words after it, the VM layout's fields, the blob records) of `section`'s bank
    laid out compact at byte `bank` of a snapshot (vm_state_bytes left for the caller). `unified`: the unified engine's
    bank (version 3: no oracle position or margin words, MASK; a staging table holding `staged`, the parts' ids)."""
    import worm_vm_section as WV
    d = WV.decode(section)
    m, words = d['parsed'], d['words']
    amba = m.get('amba', [])
    caps = dict(worms=max(1, len(m['worms'])), owners=max(1, len(m['funds']), len(amba)), allocs=max(1, len(m['allocations'])),
                orders=max([1] + [len(w['orders']) for w in m['worms']]), state=max(8, sum(len(w['state']) for w in m['worms'])))
    f = dict(vm_chain=0, vm_market=32, vm_mark=36, vm_mark_present=38, vm_last_tick=40, vm_last_time_ms=48,
             vm_epoch=56, vm_min_slot_stake=64, vm_notional_per_amba=72, vm_levels_base=80, vm_levels_step=84,
             vm_levels_max=88, vm_fault_limit=92, vm_epoch_ms=96, vm_tape=104, vm_trade_size=24, vm_n_funds=296,
             vm_n_allocs=300, vm_n_worms=304, vm_funds=312, vm_fund_size=32, vm_fund_owner=0, vm_fund_available=8,
             vm_fund_unstaking=16, vm_fund_unlock_epoch=24, vm_alloc_size=8, vm_alloc_sub=0, vm_alloc_owner=4,
             vm_worm_header=0, vm_worm_owner=152, vm_worm_sub=156, vm_worm_code_off=160, vm_worm_weights_off=168,
             vm_worm_state_off=176, vm_worm_n_orders=180, vm_worm_basis_lots=184, vm_worm_basis_cost=192,
             vm_worm_faults=208, vm_worm_orders=216, vm_order_size=24, vm_order_client=0, vm_order_side=4,
             vm_order_flags=5, vm_order_tick=6, vm_order_position=8, vm_order_remaining=16)
    f['vm_allocs'] = f['vm_funds'] + 32 * caps['owners']
    f['vm_worms'] = (f['vm_allocs'] + 8 * caps['allocs'] + 15) & ~15
    f['vm_worm_size'] = (216 + 24 * caps['orders'] + 15) & ~15
    f['vm_state'] = f['vm_worms'] + f['vm_worm_size'] * caps['worms']
    # Version 2: the owners' bridged AMBA, its count in the free word after n_worms, its entries after the state arena.
    f.update(vm_n_amba=308, vm_amba=(f['vm_state'] + caps['state'] + 15) & ~15, vm_amba_size=24, vm_amba_owner=0,
             vm_amba_received=8, vm_amba_sent=16)
    f['vm_bank_bytes'] = (f['vm_amba'] + 24 * caps['owners'] + 15) & ~15
    staged = [bytes(x) for x in staged]
    if unified:                 # version 3: the staging table after the bridged AMBA (cap, count, order, parts' ids)
        cap = max(1, len(staged))
        f.update(vm_staging=f['vm_bank_bytes'], vm_staging_count=4, vm_staging_order=8, vm_staging_parts=8 + 4 * cap,
                 vm_part_size=32, vm_cap_parts=cap)
        f['vm_bank_bytes'] = (f['vm_bank_bytes'] + 8 + 4 * cap + 32 * cap + 15) & ~15
    region = bytearray(f['vm_bank_bytes'] + 32)
    region[0:32] = m['chain']
    struct.pack_into('<IHB', region, 32, m['market'], m['mark'] or 0, int(m['mark'] is not None))
    p = m['params']
    struct.pack_into('<5QIIIIQ', region, 40, m['last_tick'], m['last_time_ms'], m['epoch'], p['min_slot_stake'],
                     p['notional_per_amba'], p['levels_base'], p['levels_step'], p['levels_max'], p['fault_limit'],
                     p['epoch_ms'])
    for i, t in enumerate(m['tape']):
        region[104 + 24 * i:128 + 24 * i] = t
    struct.pack_into('<IIII', region, 296, len(m['funds']), len(m['allocations']), len(m['worms']), len(amba))
    for i, a in enumerate(amba):
        struct.pack_into('<IIQQ', region, f['vm_amba'] + 24 * i, a['owner'], 0, a['received'], a['sent'])
    for i, fund in enumerate(m['funds']):
        struct.pack_into('<IIQQQ', region, f['vm_funds'] + 32 * i, fund['owner'], 0, fund['available'],
                         fund['unstaking'], fund['unlock_epoch'])
    for i, (sub, owner) in enumerate(m['allocations']):
        struct.pack_into('<II', region, f['vm_allocs'] + 8 * i, sub, owner)
    state_at, arena = 0, 4096       # the arena offsets are the driver's to read with; any will do here
    for i, w in enumerate(m['worms']):
        at = f['vm_worms'] + f['vm_worm_size'] * i
        region[at:at + 152] = w['header']
        cost = w['basis_cost'] & (1 << 128) - 1
        struct.pack_into('<IIQQIIq', region, at + 152, w['owner'], w['sub_account'], arena, arena + w['code_len'],
                         state_at, len(w['orders']), w['basis_lots'])
        struct.pack_into('<QQI', region, at + 192, cost & (1 << 64) - 1, cost >> 64, w['faults'])
        arena += w['code_len'] + w['weights_len']
        for j, o in enumerate(w['orders']):
            struct.pack_into('<IBBHQI', region, at + 216 + 24 * j, o['client'], o['side'], o['flags'], o['tick'],
                             o['position'], o['remaining'])
        region[f['vm_state'] + state_at:f['vm_state'] + state_at + len(w['state'])] = w['state']
        state_at += len(w['state'])
    words_at = bank + f['vm_bank_bytes']
    if unified:
        st_at = f['vm_staging']
        struct.pack_into('<II', region, st_at, f['vm_cap_parts'], len(staged))
        for i, part in enumerate(sorted(staged)):
            struct.pack_into('<I', region, st_at + 8 + 4 * i, i)
            region[st_at + f['vm_staging_parts'] + 32 * i:st_at + f['vm_staging_parts'] + 32 * (i + 1)] = part
        struct.pack_into('<QI', region, f['vm_bank_bytes'], words['units'], 1)
        f.update(vm_layout=VM_LAYOUT_MARK, vm_version=3, vm_bank=bank, vm_units=words_at, vm_mark_n=MASK,
                 vm_margin_bps=MASK, vm_open=words_at + 8)
    else:
        struct.pack_into('<QQII', region, f['vm_bank_bytes'], words['units'], words['mark_n'], words['margin_bps'], 1)
        f.update(vm_layout=VM_LAYOUT_MARK, vm_version=2, vm_bank=bank, vm_units=words_at, vm_mark_n=words_at + 8,
                 vm_margin_bps=words_at + 16, vm_open=words_at + 20)
    f.update(vm_cap_worms=caps['worms'], vm_cap_owners=caps['owners'], vm_cap_allocs=caps['allocs'],
             vm_cap_orders=caps['orders'], vm_cap_state=caps['state'], vm_blobs_address=0, vm_blob_used_address=0,
             vm_blob_capacity=0, vm_guard_digest=guard_digest)
    assert set(f) | {'vm_state_bytes'} == set(VM_LAYOUT) | set(VM_AMBA_LAYOUT) | (set(VM_STAGING_LAYOUT) if unified
                                                                                    else set())
    return region, f, WV.blob_records(d['blobs'])


def _spot_shaped(raw, accounts):
    """TEST (snapshot_of_export): a spot export as a futures-shaped stand-in (its executed, resting count and book in
    the futures' market words, zero rows; the authority after them unchanged) and its market's own parts: the 48-byte
    rows, both totals, the grid and the roll input. Refuses a transfer section (a spot sink is built without one)."""
    import spot_state
    if spot_state.transfer_suffix(raw)[1]:
        raise ValueError('a spot export with a transfer section: no spot sink holds one')
    header = struct.unpack_from(f'<{spot_state.HEADER_WORDS + spot_state.GRID_WORDS}Q', raw)
    executed, live = header[1], header[2]
    rows_at = 8 * (spot_state.HEADER_WORDS + spot_state.GRID_WORDS)
    book_at = rows_at + SPOT_ROW * accounts
    shaped = struct.pack('<4Q', executed, 0, live, 1) + bytes(32 * accounts) + raw[book_at:]
    return shaped, dict(original=bytes(raw), rows=bytes(raw[rows_at:book_at]), totals=header[4:6], roll=header[6:10],
                        grid=header[10:13])


def _unified_shaped(raw, accounts):
    """TEST (snapshot_of_export): a unified export as a futures-shaped stand-in (its executed, no rows or book in the
    futures' market words; the authority after them unchanged) and its engine state (unified_state.parse_market)."""
    import unified_state as US
    state, size = US.parse_market(struct.unpack(f'<{len(raw) // 8}Q', raw), accounts)
    shaped = struct.pack('<4Q', state.executed, 0, 0, 1) + bytes(32 * accounts) + raw[8 * size:]
    return shaped, dict(original=bytes(raw), state=state)


# TEST (snapshot_of_export): the compact engine region of a unified snapshot, its fields' offsets (contract 14.6's
# names; the card's own offsets are its layout kernel's, read the same way).
UNIFIED_SECTION_FIELDS = dict(s_market=0, s_kind=4, s_executed=8, s_live=16, s_product=20, s_expiry=24, s_words=32,
                              s_roll_lots=56, s_roll_ticks=72, s_rolls=88, s_n=96, s_value=104, s_k=112, s_s=120,
                              s_phase=128, s_source=129, s_credit_owner=132, s_credit_limit=136, s_short_d=144,
                              s_short_r=152, s_oracle_in=160, s_oracle_out=168, s_ed=176, s_eu=184, s_sigma=192,
                              s_spread_bps=196, s_future=200)
# A spot house's engine (contract 21.6, unified_state.spot_house): its five words after the futures slot, the levels
# after them (unified_state.HOUSE_LAYOUT names them in the layout at words 160-164).
UNIFIED_HOUSE_FIELDS = dict(s_house_target=208, s_house_ref=216, s_house_ref_n=224, s_house_ref_t=232,
                            s_house_frozen=240)


def unified_region(state, accounts, ticks, orders, sections, directory, base, future_slots=None):
    """TEST: (the engine region's bytes, its 14.6 block {name: value}) of a unified state laid out compact at byte
    `base` of a snapshot: the header (executed, totals, faucet, directory count), the directory (48-byte entries), the
    rows (48 bytes), then `sections` slots (each: the header fields with its futures slot, levels [head, tail], orders
    [position, account, remaining, next]), then `future_slots` futures slots (contract 18: net_lots, range; default
    one a section), the live futures sections taking them in directory order."""
    import unified_state as US
    house = US.spot_house()
    F = dict(UNIFIED_SECTION_FIELDS, **(UNIFIED_HOUSE_FIELDS if house else {}))
    future_slots = sections if future_slots is None else future_slots
    levels = 248 if house else 208
    order_at = levels + 2 * ticks * 8
    section_size = (order_at + orders * 24 + 7) // 8 * 8
    net_at, range_at = 0, 8 * accounts
    position_size = (range_at + 4 * accounts + 7) // 8 * 8
    dir_at = 32
    rows_at = dir_at + 48 * directory
    sections_at = rows_at + 48 * accounts
    positions_at = sections_at + sections * section_size
    region = bytearray(positions_at + future_slots * position_size)
    struct.pack_into('<QQQII', region, 0, state.executed, state.total_usdc & MASK, state.total_amba & MASK,
                     state.faucet, len(state.directory))
    for i, e in enumerate(state.directory):
        root = e.final if e.state == US.RETIRED else bytes(32)
        struct.pack_into('<IIII', region, dir_at + 48 * i, e.market, e.kind, e.state, state.slots[i])
        region[dir_at + 48 * i + 16:dir_at + 48 * i + 48] = root
    for a, r in enumerate(state.rows[:accounts]):
        struct.pack_into('<qq4Q', region, rows_at + 48 * a, *r)
    nil = 0xFFFFFFFF
    for slot in range(sections):
        struct.pack_into('<I', region, sections_at + slot * section_size + F['s_future'], nil)
    futures = 0
    for _, e, slot in state.live():
        sec, b = e.section, sections_at + slot * section_size
        pool = None
        if sec.kind == US.FUTURES:
            if futures >= future_slots:
                raise ValueError('more futures sections than futures slots')
            pool, futures = positions_at + futures * position_size, futures + 1
            struct.pack_into('<I', region, b + F['s_future'], futures - 1)
        struct.pack_into('<IIQIIQ', region, b, sec.market, sec.kind, sec.executed, sec.live, sec.product, sec.expiry)
        struct.pack_into('<3Q', region, b + F['s_words'], *sec.words)
        struct.pack_into('<2Q2QQ', region, b + F['s_roll_lots'], sec.roll_lots & MASK, sec.roll_lots >> 64,
                         sec.roll_ticks & MASK, sec.roll_ticks >> 64, sec.rolls)
        struct.pack_into('<4QBB', region, b + F['s_n'], sec.n, sec.value, sec.k, sec.s, sec.phase, sec.source)
        struct.pack_into('<I7QII', region, b + F['s_credit_owner'], sec.credit_owner, sec.credit_limit, sec.short_d,
                         sec.short_r, sec.oracle_in, sec.oracle_out, sec.ed, sec.eu, sec.sigma, sec.spread_bps)
        if house:
            struct.pack_into('<4QI', region, b + F['s_house_target'], *US.house_of(sec))
        for i in range(2 * ticks):
            struct.pack_into('<II', region, b + levels + 8 * i, nil, nil)
        for i, (side, tick, position, account, remaining) in enumerate(US.book_order(sec)):
            level = b + levels + 8 * (side * ticks + tick)
            head, tail = struct.unpack_from('<II', region, level)
            struct.pack_into('<QIII', region, b + order_at + 24 * i, position, account, remaining, nil)
            if head == nil:
                head = i
            else:
                struct.pack_into('<I', region, b + order_at + 24 * tail + 16, i)
            struct.pack_into('<II', region, level, head, i)
        for a, (n, rng) in sec.positions.items():
            struct.pack_into('<q', region, pool + net_at + 8 * a, n)
            struct.pack_into('<I', region, pool + range_at + 4 * a, rng)
    block = dict(unified_layout=US.CHECKPOINT_MARK, u_executed=base, u_total_usdc=base + 8, u_total_amba=base + 16,
                 u_test_faucet=base + 24, u_directory_count=base + 28, u_directory=base + dir_at, u_dir_size=48,
                 u_directory_cap=directory, u_rows=base + rows_at, u_row_size=48, u_accounts=accounts,
                 u_sections=base + sections_at, u_section_size=section_size, u_sections_cap=sections, u_ticks=ticks,
                 u_orders_cap=orders, u_nil=nil, **F, s_levels=levels, s_level_size=8, s_orders=order_at,
                 s_order_size=24, s_net_lots=net_at, s_range=range_at, o_position=0, o_account=8, o_remaining=12,
                 o_next=16, l_head=0, d_market=0, d_kind=4, d_state=8, d_slot=12, d_root=16,
                 u_positions=base + positions_at if future_slots else 0, u_position_size=position_size,
                 u_future_slots=future_slots)
    return bytes(region), block


def layout_words(L):
    """TEST: the layout kernel's 160 words of a layout dict (168 with a spot house's offsets: the inverse of layout_of:
    each block at its words; words a block does not name zero)."""
    import unified_state as US
    words = [0] * (UNIFIED_HOUSE_LAYOUT_WORDS if 's_house_target' in L else UNIFIED_LAYOUT_WORDS)
    names = LAYOUT_CREDIT if L.get('version') == CREDIT_LAYOUT_VERSION else LAYOUT
    for i, name in enumerate(names):
        words[i] = L[name]
    for at, block in ((FALCON_LAYOUT_AT, FALCON_LAYOUT), (ROOT_PAIR_LAYOUT_AT, ROOT_PAIR_LAYOUT),
                      (ORACLE_LAYOUT_AT, ORACLE_LAYOUT), (POOL_LAYOUT_AT, POOL_LAYOUT),
                      (TRANSFER_LAYOUT_AT, TRANSFER_LAYOUT), (SPOT_LAYOUT_AT, SPOT_LAYOUT),
                      (UNIFIED_LAYOUT_AT, US.CHECKPOINT_LAYOUT), (US.HOUSE_LAYOUT_AT, US.HOUSE_LAYOUT)):
        if block[0] in L:
            words[at:at + len(block)] = [L[name] for name in block]
    return words


def snapshot_of_export(raw, accounts, market, ticks=1024, orders=4096, sessions_cap=4096, worm_digest=None,
                       node=None, history=64, opened_in=None, with_falcon=False, authority_history=None,
                       worm_vm=None, unified_sizes=None, worm_staged=()):
    """TEST (the stand-in chain, service/fake_chain.py, and checkpoint_host_check.py): a raw snapshot, its opened-keys
    table and a version 2 layout of its own, compact (not the card's offsets), whose export_words are exactly the export
    `raw` (asserted), with the worm table last when `worm_digest` is given and, for a Closed or Final market, `node`:
    (base, leaves) of its node (node_events), kept in a results ring of `history` slots. So the stand-in writes raw
    checkpoints a recovery reads as it reads a card's, and their state roots are snapshot_roots'. `opened_in`: the
    opened slots' accounts in the order their OPENs applied (each entry's opened_at: 1, 2, ...); None: slot order.
    Returns (state, keys, layout); with `with_falcon` (required for an export holding a Falcon session), (state, keys,
    layout, falcon): the layout then names the mark and way bytes and a key table of its own (FALCON_LAYOUT), and
    `falcon` is the blob of its Falcon sessions' entries (falcon_record), as the driver writes it. An export with the
    credit line (v5) gets a version 4 layout, and one with the oracle totals after it (v6) the ORACLE_LAYOUT block too.
    An export with a v2 section (a TC_WORM_VM market's) gets a v2 bank after the worm table (_vm_region) and the VM
    layout; `worm_vm` (a dict, required then) receives the blob records under 'records' (export_words' `worm_vm`).
    A spot market's export (spot_state.words) gets its 48-byte rows, both totals, the grid and the roll input in the
    market's place and the spot layout (SPOT_LAYOUT); the authority after them as a futures export's.
    A unified chain's export (contract 14.3) gets the engine region (unified_region) before the authority and a 14.6
    layout: words 2-17 and 40-45 all ones, the UNIFCKP1 block. `unified_sizes`: (SECTIONS, DIRECTORY), the contract's
    defaults (8, 256) when None. With the engine's worm (its export ends with the bank's v2 section) the bank lies after
    the engine region, inside the state before the authority as the engine's last member does, in a version-3 VM layout
    (no oracle words; a staging table holding `worm_staged`, the staged parts' ids: what the live head binds)."""
    import worm_vm_section as WV
    raw, vm = WV.split(bytes(raw))
    if vm and worm_vm is None:
        raise ValueError('an export with a v2 section: ask for its blob records (worm_vm={})')
    spot = None
    if is_spot_export(raw):
        if vm:
            raise ValueError('a spot export carries no v2 bank')
        raw, spot = _spot_shaped(raw, accounts)
    unified = None
    if is_unified_export(raw):
        if worm_digest is not None or node is not None:
            raise ValueError('a unified export carries no worm table or single market\'s node')
        raw, unified = _unified_shaped(raw, accounts)
    live = struct.unpack_from('<Q', raw, 16)[0]
    o = dict(executed=32, live=48, levels=64)
    at = 64 + 2 * ticks * 8
    o['orders'] = at; at += orders * 24
    o['accounts'] = at; at += accounts * (SPOT_ROW if spot else 32)
    if spot:           # both totals, the grid, the roll input (two u128), then 8 bytes as the card's MarketState pads
        o.update(total_collateral=NO_COLLATERAL, spot_total_base=at, spot_total_quote=at + 8, spot_grid_lo=at + 16,
                 spot_grid_step=at + 24, spot_grid_lot=at + 32, spot_roll_lots=at + 40, spot_roll_ticks=at + 56)
        at += 80
    else:
        o['total_collateral'] = at; at += 16
    roots, count = struct.unpack_from('<2Q', raw, 32 + 32 * accounts + 32 * live)
    # An export with the credit line (format v5, a TC_CREDIT sink's): its fields after the total, a version 4 layout.
    session_words, slots_at = session_spans(raw, 32 + 32 * accounts + 32 * live + 16 + 24 * roots, count)
    falcon_named, slots_of, pos = [], [], 32 + 32 * accounts + 32 * live + 16 + 24 * roots
    for i, w in enumerate(session_words):          # where each Falcon session's key words start
        falcon = (struct.unpack_from('<Q', w)[0] >> 40) & 0xff
        slots_of.append(pos + 72)
        pos += 72 + (8 * FALCON_KEY_WORDS if falcon else 0)
        if falcon:
            falcon_named.append(i)
    if falcon_named and not with_falcon:
        raise ValueError('an export with a Falcon session: ask for its key blob (with_falcon)')
    # Opened roots with an SLH-DSA half (OPEN_PAIR) are laid out with the root pair layout (ROOT_PAIR_LAYOUT: entries
    # of 944 bytes, the half after opened_at, and the card's opened tags); a ROOT_CHANGE's root is refused (as
    # export_words refuses a card's checkpoint holding one). Without either, the snapshot is as it was.
    paired = {}
    slots, _ = opened_slots(raw, accounts, paired)
    changed_accounts = paired.pop('changed', set())
    initial = paired.pop('opened_init', {})
    if changed_accounts and authority_history is None:
        raise ValueError('a changed-root snapshot needs its ordered key history')
    opened_bytes = 8 + sum(8 * 114 + (SLH_BYTES if a in paired else 0) for a, _ in slots) + 904 * len(initial)
    after_root = len(raw) - (slots_at + opened_bytes + 32)   # the record's words, and the credit line's
    # The market's deprecated schemes (two words after the opened root): laid out in the root pair layout too.
    deprecated = 0
    if after_root >= 16 and struct.unpack_from('<Q', raw, slots_at + opened_bytes + 32)[0] == DEPRECATED_MARK:
        deprecated = struct.unpack_from('<Q', raw, slots_at + opened_bytes + 40)[0]
        after_root -= 16
    from service_state import transfer_suffix, transfer_hash, parse, relist_at
    contract_at = len(raw) - after_root
    contract, record_at = relist_at(raw, contract_at)
    from service_state import split_ranges, NO_RANGE_POOL
    original = raw
    base_raw, capped = split_ranges(raw, record_at, roots)
    capped_section = raw[len(base_raw):]
    raw = base_raw
    after_root -= len(capped_section)
    contract_bytes = raw[contract_at:record_at]
    if contract:
        raw = raw[:contract_at] + raw[record_at:]
        after_root -= len(contract_bytes)
    section = transfer_suffix(raw, len(raw)-after_root)
    if section:
        parse(original, accounts, roots, market=market)
        raw = raw[:-len(section)]
        after_root -= len(section)
        at += 32
    receipt_bytes = RECEIPT_BYTES
    pair_layout = bool(paired or deprecated or changed_accounts)
    entry_size = 944 if pair_layout else 912
    credit = struct.unpack_from('<4Q', raw, len(raw) - after_root + 48) if after_root in (48 + 32, 48 + 32 + 16) else None
    if credit is not None:
        o.update(credit_owner=at, credit_limit=at + 8, short_d=at + 16, short_r=at + 24)
        at += 32
    # An export with the oracle's totals after the line (format v6, a TC_ORACLE_CASH sink's): their fields after it.
    oracle = struct.unpack_from('<2Q', raw, len(raw) - 16) if after_root == 48 + 32 + 16 else None
    if oracle is not None:
        o.update(oracle_in=at, oracle_out=at + 8)
        at += 16
    if unified:                # the engine region (contract 14.6), before the authority as the card's State holds it
        import unified_state as US
        sections, directory, *future = unified_sizes or (US.SECTIONS_DEFAULT, US.DIRECTORY_DEFAULT)
        unified['region'], unified['block'] = unified_region(unified['state'], accounts, ticks, orders, sections,
                                                             directory, at, future[0] if future else None)
        unified['at'] = at
        at += len(unified['region'])
        if vm:                 # the engine's worm bank (stage 3): the engine's last member, before the authority
            at += -at % 16
            unified['vm_region'], unified['vm_fields'], unified['vm_records'] = _vm_bank(vm, at, MASK, True,
                                                                                          worm_staged)
            unified['vm_at'] = at
            at += len(unified['vm_region'])
    if contract:
        o.update(relist_week=at, relist_terms=at + 16)
        at += 40
    if capped is not None:
        o.update(range_claim_format=(1 << 64) - 1, range_terms=at, range_base=at + 16, range_slope=at + 24, range_claims=at + 24 + ticks * 8,
                 order_ranges=at + 24 + ticks * 8 + accounts * 64)
        at += 24 + ticks * 8 + accounts * 64 + orders * 4
    o['roots'] = at; at += roots * 32
    o['sessions'] = at; at += sessions_cap * 80
    receipts = at; at += history * receipt_bytes
    o['session_count'] = at; at += 8
    o.update(settle_n=at, settle_value=at + 8, settle_k=at + 16, settle_s=at + 24, settle_phase=at + 32,
             settle_source=at + 33)
    at += 64 + 8                                     # Record, Terms, then the node's base
    o['opened_root'] = at; at += 32
    if pair_layout:            # no backup contexts in a TEST snapshot; their count, then the deprecated set
        o['backup_count_offset'] = at; o['deprecated_offset'] = at + 4; at += 8
    if worm_digest is not None:
        at += WORM_TABLE_BYTES
    layout = dict(version=CREDIT_LAYOUT_VERSION if credit is not None else LAYOUT_VERSION, state_bytes=at, ticks=ticks, orders_cap=orders, accounts_cap=accounts,
                  nil=0xffffffff, level_size=8, order_size=24, balance_size=SPOT_ROW if spot else 32, order_account=8,
                  order_remaining=12,
                  order_next=16, cursor_size=32, roots_count=roots, cursor_exhausted=8, cursor_keyed=12,
                  cursor_revoked=16, cursor_opened=24, session_size=80, session_active=4, session_id=8,
                  session_granted_at=16, session_key=24, session_nonce_top=56, session_nonce_used=64,
                  opened_keys_address=0, opened_key_size=entry_size, opened_key_key=8, falcon_public=897,
                  opened_keys_count=accounts, opened_key_position=8 + 897, **o)
    if count > sessions_cap or live > orders:
        raise ValueError('the export holds more sessions or orders than the snapshot')
    st = bytearray(at)
    if capped is not None:
        struct.pack_into('<3I', st, o['range_terms'], capped['sigma'], capped['spread_bps'],
                         NO_RANGE_POOL if capped['pool'] is None else capped['pool'])
        struct.pack_into('<q', st, o['range_base'], capped['pool_pay_at_0'])
        wg_net = sum(struct.unpack_from('<q', raw, 32 + 32 * a)[0] for a in range(accounts))
        from service_state import range_curve
        slopes = range_curve(capped, wg_net, ticks)
        for a, slots in capped['claims'].items():
            for slot, pad, lots in slots:
                struct.pack_into('<Ii', st, o['range_claims'] + 64 * int(a) + slot * 8, pad, lots)
        struct.pack_into(f'<{ticks}q', st, o['range_slope'], *slopes)
    if contract:
        st[o['relist_week']:o['relist_week'] + 40] = contract_bytes[8:]
    keys = bytearray(accounts * entry_size)
    executed, total = struct.unpack_from('<2Q', raw)
    struct.pack_into('<QI', st, 32, executed, market)
    struct.pack_into('<I', st, 48, live)
    if spot:
        st[o['accounts']:o['accounts'] + SPOT_ROW * accounts] = spot['rows']
        struct.pack_into('<5Q', st, o['spot_total_base'], *spot['totals'], *spot['grid'])
        struct.pack_into('<4Q', st, o['spot_roll_lots'], *spot['roll'])
    else:
        struct.pack_into('<Q', st, o['total_collateral'], total)
        st[o['accounts']:o['accounts'] + 32 * accounts] = raw[32:32 + 32 * accounts]
    for i in range(2 * ticks):
        struct.pack_into('<II', st, 64 + 8 * i, 0xffffffff, 0xffffffff)
    w = 32 + 32 * accounts
    for i in range(live):
        key, position, account, remaining = struct.unpack_from('<4Q', raw, w + 32 * i)
        if capped is not None:
            struct.pack_into('<I', st, o['order_ranges'] + i * 4, capped['order_ranges'].get(str(position), 0))
        level = 64 + 8 * ((key // 1024) * ticks + key % 1024)
        head, tail = struct.unpack_from('<II', st, level)
        struct.pack_into('<QIIII', st, o['orders'] + 24 * i, position, account, remaining, 0xffffffff, tail)
        if head == 0xffffffff:
            head = i
        else:
            struct.pack_into('<I', st, o['orders'] + 24 * tail + 16, i)
        struct.pack_into('<II', st, level, head, i)
    w += 32 * live + 16
    slots, opened_root = opened_slots(raw, accounts)
    opened = dict(slots)
    sequence = {a: i + 1 for i, a in enumerate(opened_in if opened_in is not None else sorted(opened))}
    changes_blob = bytearray()
    for a in range(roots):
        n, exhausted, revoked = struct.unpack_from('<3Q', raw, w + 24 * a)
        tag = struct.unpack_from('<Q', _sha(opened[a]))[0] if a in opened else 0
        tag = ((tag & ~7) | 1 if pair_layout else tag | 1) if a in opened else 0   # auth.cuh opened_tag (and before)
        original = initial.get(a) if a in changed_accounts else opened.get(a)
        if a in changed_accounts:
            chain = authority_history['changed'][a]
            if (not chain or chain[-1][1] != opened[a] or chain[-1][2] != paired.get(a, bytes(32))):
                raise ValueError('key history and exported root differ')
            for j, (position, key, half) in enumerate(chain):
                way = j % 2
                key_hash = _sha(key)
                tag = changed_tag(key_hash, way)
                if j + 2 < len(chain):
                    continue
                entry = bytearray(CHANGED_KEY_SIZE)
                entry[:36] = struct.pack('<I', 2) + key_hash
                entry[36:933] = key
                entry[933:965] = half
                entry[965:972] = position.to_bytes(7, 'little')
                entry[972:980] = authority_history['term'][:8]
                struct.pack_into('<I', entry, 980, j + 1)
                changes_blob.extend(changed_record(a, way, entry))
        struct.pack_into('<QIIQQ', st, o['roots'] + 32 * a, n, exhausted, int(original is None), revoked, tag)
        if original is not None:
            e = entry_size * a
            named = opened_tag(_sha(original)) if pair_layout else tag
            struct.pack_into('<Q', keys, e, named)
            keys[e + 8:e + 8 + 897] = original
            if authority_history is not None:
                position, half = authority_history['opened'][a]
            else:
                position, half = sequence[a], paired.get(a)
            keys[e + 905:e + 912] = position.to_bytes(7, 'little')
            if pair_layout and half:
                keys[e + 912:e + 912 + SLH_BYTES] = half
    w += 24 * roots
    blob = []
    for i in range(count):
        s = struct.unpack_from('<9Q', session_words[i])
        v = o['sessions'] + 80 * i
        struct.pack_into('<IIQQ', st, v, s[0] & 0xffffffff, (s[0] >> 32) & 0xff, s[1], s[2])
        st[v + 24:v + 56] = session_words[i][24:56]
        struct.pack_into('<QQ', st, v + 56, s[7], s[8])
        mark, way = (s[0] >> 40) & 0xff, (s[0] >> 48) & 0xff
        st[v + 72], st[v + 73] = mark, way             # Session.pad_align bytes 0 and 1
        if mark:
            key = bytes(raw[slots_of[i]:slots_of[i] + FALCON_PUBLIC])
            entry = struct.pack('<I', 2) + session_words[i][24:56] + key   # version 2 (stable), tag, key
            blob.append(falcon_record(i, way, entry.ljust(FALCON_KEY_ENTRY, b'\0')))
    struct.pack_into('<I', st, o['session_count'], count)
    st[o['opened_root']:o['opened_root'] + 32] = opened_root
    if pair_layout:
        struct.pack_into('<I', st, o['deprecated_offset'], deprecated)
    end = len(raw) - after_root if after_root in (48, 48 + 32, 48 + 32 + 16) else None
    if end is not None:
        phase, source, n, value, k, s = struct.unpack_from('<6Q', raw, end)
        struct.pack_into('<4Q', st, o['settle_n'], n, value, k, s)
        st[o['settle_phase']], st[o['settle_source']] = phase, source
    if node is not None:
        base, leaves = node
        struct.pack_into('<Q', st, o['settle_n'] + 64, base)
        for i, leaf in enumerate(leaves):
            p = base + 1 + i
            r = receipts + receipt_bytes * ((p - 1) % history)
            struct.pack_into('<Q', st, r + RECEIPT_POSITION, p)
            st[r + RECEIPT_HISTORY:r + RECEIPT_HISTORY + 32] = leaf
    if worm_digest is not None:
        st[-32:] = worm_digest
    if credit is not None:
        struct.pack_into('<IIQQQ', st, o['credit_owner'], credit[0], 0, *credit[1:])
    if oracle is not None:
        struct.pack_into('<QQ', st, o['oracle_in'], *oracle)
    vm_fields, vm_records = {}, b''
    if vm and unified:
        st[unified['vm_at']:unified['vm_at'] + len(unified['vm_region'])] = unified['vm_region']
        vm_fields, vm_records = dict(unified['vm_fields'], vm_state_bytes=len(st)), unified['vm_records']
        worm_vm['records'] = vm_records
    elif vm:
        vm_fields, vm_records = _vm_region(st, vm, worm_digest is not None)
        layout['state_bytes'] = len(st)
        worm_vm['records'] = vm_records
    layout = layout_of([layout[name] for name in (LAYOUT_CREDIT if credit is not None else LAYOUT)])
    if contract:
        layout.update(relist_week=o['relist_week'], relist_terms=o['relist_terms'])
        raw = raw[:contract_at] + contract_bytes + raw[contract_at:]
    if capped is not None:
        layout.update(ranges_layout=RANGES_LAYOUT_MARK, **{k: o[k] for k in RANGES_LAYOUT[1:]})
    layout.update(vm_fields)
    if spot:
        layout.update(spot_layout=SPOT_LAYOUT_MARK, **{name: o[name] for name in SPOT_LAYOUT[1:]})
        validate_spot_layout(layout)
    if unified:                # 14.6: no single market and no state-level record (all ones), then the engine's block
        st[unified['at']:unified['at'] + len(unified['region'])] = unified['region']
        layout.update({name: MASK for name in LAYOUT[2:18] + SETTLE})
        layout.update(unified['block'])
    if oracle is not None:
        layout.update(oracle_layout=ORACLE_LAYOUT_MARK, oracle_in=o['oracle_in'], oracle_out=o['oracle_out'])
    if pair_layout:
        layout.update(root_pair_layout=ROOT_PAIR_LAYOUT_MARK, opened_key_slh=912, backup_offset=o['backup_count_offset'],
                      backup_entry_size=0, backup_entries=0, backup_committed=BACKUP_COMMITTED,
                      backup_count_offset=o['backup_count_offset'], deprecated_offset=o['deprecated_offset'],
                      changed_keys_address=0, changed_key_size=CHANGED_KEY_SIZE, changed_slots=accounts, changed_ways=2)
    if section:
        at = layout['total_collateral'] + 16
        st[at:at+32] = transfer_hash(section)
        st.extend(bytes(-len(st) % 8))
        base, n = struct.unpack_from('<2Q', section, 8)
        layout.update(transfer_layout=TRANSFER_LAYOUT_MARK, transfer_offset=len(st), transfer_length=len(section),
                      transfer_base=base, transfer_markets=n, state_bytes=len(st)+len(section))
        st.extend(section)
        raw += section
    raw += capped_section + vm
    if spot:
        raw = spot['original']
    if unified:
        raw = unified['original'] + vm
    state, keys = bytes(st), bytes(keys)
    if not with_falcon and authority_history is None:
        assert export_words(state, keys, layout, worm_vm=vm_records) == bytes(raw), 'the snapshot lays out as the export'
        return state, keys, layout
    layout.update(falcon_layout=FALCON_LAYOUT_MARK, session_pad=72, falcon_keys_address=0,
                  falcon_key_size=FALCON_KEY_ENTRY, falcon_key_version=0, falcon_key_tag=4, falcon_key_key=36,
                  falcon_slots=sessions_cap, falcon_ways=2)
    falcon = b''.join(blob)
    assert export_words(state, keys, layout, falcon, changes_blob, vm_records) == bytes(raw), \
        'the snapshot lays out as the export'
    if authority_history is not None:
        return state, keys, layout, falcon, bytes(changes_blob)
    return state, keys, layout, falcon
