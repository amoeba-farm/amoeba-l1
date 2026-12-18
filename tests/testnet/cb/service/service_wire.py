"""The gateway's wire (service.py; docs/runtime.md, docs/receipts.md): the datagram tags and sizes, the timing
constants of the link and the range ring, the frames the gateway sends to a market's leader, the result
certificates it checks (certificate_keys, verify_certificate), the request builders (trade_signed, grant_signed,
cash_signed, ...) and parse_request.

Part of service.py, which imports every name here and re-exports it (`import service` keeps working).
"""
import hashlib
import os
from pathlib import Path
import signal
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
# service.py puts these two folders on sys.path before it imports this module; a direct import of one of
# the service_*.py modules gets them here (already there: nothing changes).
for _folder in (HERE.parent / 'traffic', HERE.parent / 'pinned/bundle/driver'):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))
import fixture as F  # noqa: E402
import bridge as B  # noqa: E402
import bridge_validators as BV  # noqa: E402  (pinned/bundle/driver: the bridge run by the validators)
import slh as SLH  # noqa: E402  (traffic: SLH-DSA-SHA2-128s pieces, the R commitment)


# ---- wire (pinned/host/cb_term_api_body_bound.cc) -------------------------------------------------------------
FRAME_HEADER, API_HEADER = 106, 32
LEADER, CLIENT = 1, 6
SUBMIT_TAG = b'TC/api-order/v1\0'
REPAIR_TAG = b'TC/api-repair/v1'
COMPACT_REPLY_TAG = b'TC/api-result/v2'
FRAGMENT_TAG = b'TC/fragment/v1\0\0'
COMPACT_ROW, COMPACT_HEADER = 68, API_HEADER + 4      # rows after the u32 shift
# Result certificates (decision 3; the card side is pinned/ordering/.../core_b_result_certificate.cuh).
CERT_TAG = b'TC/api-cert/v1\0\0'
# The range ring's refusal (core_b_external_api_source.cuh transmit_busy): the leader dropped a datagram because the
# open range had no room yet; it names the datagram's fragment identity (a request's sha256 here). BUSY = 18 (after
# ACCOUNT_TAKEN): the leader's own code, never in a reply row. The request is sent again after BUSY_RETRY_S.
BUSY_TAG, BUSY = b'TC/api-busy/v1\0\0', 18
BUSY_RETRY_S = 0.05
CERT_DOMAIN = b'amoeba/tensor/result-cert/v1'.ljust(32, b'\0')
CERT_HEAD, CERT_ROW, VALIDATORS = 200, 68, 4
# CHAIN ID SLOT: the manifest field that names the chain id (docs/runtime.md); until a genesis
# records it, the term's genesis id stands in, as on the card (tc_term_result_certificates with no chain id).
CHAIN_ID_FIELD = 'chain_id'
REPLY_ROWS = (1200 - API_HEADER) // COMPACT_ROW       # 17 rows a reply datagram
APPLIED = 0
OP_DEPOSIT, OP_WITHDRAW = 8, 9                        # tc.cuh; CASH requests (kind 9) are root-signed
OP_ORACLE_IN = 11       # tc.cuh (TC_ORACLE_CASH): collateral into the oracle (docs/oracle.md)
UNKNOWN_OP = 4
# A unified chain's worm stake (TC_UNIFIED_WORM_VM; docs/worm.md 6.8): CASH requests 15 STAKE
# and 16 UNSTAKE, AMBA (side 1) between the row's free AMBA and the bank's funds, the amount in reserved[0]. Only such a
# chain takes them (service_api.Api.relay refuses them elsewhere; every other chain's parse is MALFORMED).
OP_WORM_STAKE, OP_WORM_UNSTAKE = 15, 16
WORM_KINDS = (13, 14)       # WORM, WORM_PLACE (traffic/worm_events.py; 10 OPEN, 11 KEY, 12 the bridge deposit)
# Worm VM v2 (TC_WORM_VM; pinned/sink/.../protocol/auth_wire.cuh, worm/worm_vm_auth.cuh;
# docs/worm.md): an account's WORM_UPLOAD_PART (unsigned), WORM_REGISTER (root)
# and WORM_CONTROL (root, or a hot session's PAUSE), and the leader's WORM_TICK row, whose client is the operator (this
# gateway's socket, tc_term_worm_operator): the gateway never sends it, it only gets its replies. An applied TICK at
# position P whose tick placed n orders (its reply's rested) takes positions P .. P + n: its placements rest inside its
# own event (9 December). Kind 23 is WORM_FUND (docs/worm.md): bridged AMBA into an owner's
# worm-stake funds, quorum-signed by the validators' observations as kind 12 is and relayed by the gateway's bridge
# (never taken from a client; the slot rows that once had 23 are gone).
WORM_UPLOAD_PART, WORM_REGISTER, WORM_CONTROL, WORM_TICK, WORM_FUND = 19, 20, 21, 22, 23
WORM_VM_CLIENT_KINDS = (WORM_UPLOAD_PART, WORM_REGISTER, WORM_CONTROL)
WORM_VM_LEADER_KINDS = (WORM_TICK,)
WORM_VM_BRIDGE_KINDS = (WORM_FUND,)
WORM_VM_KINDS = WORM_VM_CLIENT_KINDS + WORM_VM_LEADER_KINDS + WORM_VM_BRIDGE_KINDS
WORM_PART_BODY = 32 + 736   # the next part's request id, then 736 payload bytes
# A refused v2 row (auth.cuh Admission 22; 21 is UNFUNDED): no position, no nonce used, `cls << 8 | code` in its reply's
# control (class 2 a v2 rule, class 1 a malformed v2 body: MALFORMED). An applied one has control 0 and its code in the
# reply's `rested` (the v2 leaf's head: status 2, filled = kind, rested = code).
WORM_REFUSED = 22
# The reply's names for a class-2 code of an account's v2 row (tensor-worm-vm coreb::bundle::refusal_code). A TICK's
# class-2 codes are the tick's (tick_refusal_code), numbered on their own.
WORM_VM_REFUSALS = {1: 'malformed', 2: 'wrong-market', 3: 'wrong-chain', 4: 'bad-image', 5: 'duplicate-worm',
                    6: 'wrong-owner', 7: 'not-allocated', 8: 'sub-account-bound', 9: 'insufficient-stake',
                    10: 'stake-overflow', 11: 'equity-mismatch', 12: 'no-mark', 13: 'unknown-worm', 14: 'over-budget',
                    15: 'bad-limits', 16: 'missing-part', 17: 'wrong-index', 18: 'wrong-object', 19: 'wrong-length',
                    20: 'wrong-part-owner', 21: 'bad-link', 24: 'registry-full', 25: 'staging-full',
                    26: 'sub-account-busy', 27: 'stake-below-minimum', 28: 'notional-over-cap',
                    29: 'owner-unfunded', 30: 'already-allocated', 31: 'insufficient-funds', 32: 'wrong-total',
                    33: 'self-allocation', 34: 'worm-not-stopped', 35: 'storage-full', 36: 'owner-storage-quota',
                    37: 'owner-staging-full'}
# What a leader row's reply registers as here (service_link.ChainLink.leader_pending), and what its ledger line holds in
# place of the row's bytes, which this gateway never has (the TICK's leader-stamped time and its number are in no
# reply): pad32(LEADER_ROW_DOMAIN) || the row's identity (sha256 of its bytes, the reply's) || kind, market, 0,
# code (LE u32: at bytes 64..80, so a reader that looks at a request's kind there sees 22). A TICK's code is the
# orders it placed: the replay takes 1 + code positions for it. Never sent anywhere.
LEADER_ROW_DOMAIN = b'amoeba/gateway/worm-vm-row/v1'.ljust(32, b'\0')
LEADER_ROW_WHAT = {WORM_TICK: 'worm-tick'}


TICK_EXTRA = struct.Struct('<Q32s32s32sIIII')   # time, parent, manifest head, leaf, fills, filled, notional, flags
TICK_PARENT = 1                                   # flags: the parent hash is known


def leader_row_record(identity, kind, market, code, tick=None):
    """The ledger's stand-in for a leader row (LEADER_ROW_DOMAIN): 80 bytes, then with `tick` (a dict: what the TICK's
    proof and reply carried, for the replay to run it: service_unified.UnifiedMarket.leader_row) 144 more: its
    leader-stamped `time`, its `parent` hash (the event leaf before it, None when this gateway does not know it), the
    proven manifest `head` after it, its own event `leaf`, and the chain's `fills`, `filled` and `notional` (the
    clearing tick)."""
    out = LEADER_ROW_DOMAIN + identity + struct.pack('<IIII', kind, market, 0, code)
    if tick is not None:
        parent = tick.get('parent')
        out += TICK_EXTRA.pack(int(tick['time']), parent or bytes(32), tick['head'], tick.get('leaf') or bytes(32),
                               int(tick['fills']), int(tick['filled']), int(tick['notional']),
                               TICK_PARENT if parent is not None else 0)
    return out


def parse_leader_row_record(record):
    """(identity, kind, market, code) of a leader row's stand-in, or None for any other bytes."""
    if len(record) not in (80, 80 + TICK_EXTRA.size) or record[:32] != LEADER_ROW_DOMAIN:
        return None
    kind, market, _, code = struct.unpack_from('<IIII', record, 64)
    return (record[32:64], kind, market, code) if kind in WORM_VM_LEADER_KINDS else None


def leader_row_tick(record):
    """A stand-in's tick fields (leader_row_record's `tick`), or None when it carries none (written before 17 December,
    or by a gateway that had no proof of the TICK)."""
    if len(record) != 80 + TICK_EXTRA.size:
        return None
    time_ms, parent, head, leaf, fills, filled, notional, flags = TICK_EXTRA.unpack_from(record, 80)
    return dict(time=time_ms, parent=parent if flags & TICK_PARENT else None, head=head, leaf=leaf, fills=fills,
                filled=filled, notional=notional)

OUTCOME_FIELDS = ('status', 'reason', 'fills', 'filled', 'rested', 'notional')
ROLLOVER_MARGIN = 16      # ranges kept free at a term's end (each order may take one range at low traffic)
REPLY_WAIT_S = 3.0        # an order without a reply after this is reported unknown (the leader sends none for
#                           a request it drops for layout or capacity; see the doc's missing list)
# TEST only: L1SVC_TEST_REPLY_WAIT_S, a longer wait for the routes' replies on a slow rig (test_credit.sh on one card:
# four validators time-sliced on it, and a Final market's state root on one thread, take ~5 s a commit).
REPLY_WAIT_S = float(os.environ.get('L1SVC_TEST_REPLY_WAIT_S') or REPLY_WAIT_S)
REPAIR_AFTER_S = 0.25
# The house worm's rows (house_worm.OnChain) are registered from validator 1's log, never sent here, so no send time
# bounds where the leader placed them. A section the leader never placed (a newer one of its slot superseded it in
# its inbox) has no reply: once a newer section of the slot has its reply this long (a few repair rounds, for a
# placed one whose reply was lost), the older one is taken as never placed and dropped (Chain.drop_overtaken); a reply
# row of it that still comes (ORPHAN_KEEP_S) registers it again (on_datagram).
OVERTAKEN_S = 1.5
# A section with no reply row and no newer section of its slot (the leader refused it, or it was the slot's last) once
# held every skip until the 30 s unanswered drop (review of 1 December, finding 6). The leader drains its held sections
# into the range it closes next (core_b_external_api_grid_receive.cuh arrival_close_ready_worm, a worm-only range when
# idle), so a section that has no reply row OVERTAKEN_S after the gateway saw a range UNPLACED_RANGES past the one it
# had seen at registration (beyond the pipeline's ranges in flight, the ring floor 14), or OVERTAKEN_S after any later
# range once UNPLACED_S passed since registration, was never placed: dropped as an overtaken one is (a reply row that
# still comes registers it again: worm-placed-late).
UNPLACED_RANGES = 16
UNPLACED_S = 5.0
ORPHAN_KEEP_S = 30.0      # a reply row whose request is not registered here: kept (and holding the replay) this long
RESEND_AFTER_S = 1.0      # a trade without any reply is sent again (a copy the leader did place is refused
RESENDS = 3               #   on its nonce, so a resend never executes twice)
BOOTSTRAP_BURST, BOOTSTRAP_PAUSE_S = 16, 0.005
BOOTSTRAP_SETTLE_S = 5.0
HISTORY_TERMS = 200       # earlier terms whose trades the API serves (never deleted from disk)
# A term stopped from outside (term-end timeout, a failed endpoint, a leftover after this process restarts) gets this
# long after SIGTERM to drain and write its validators' stop exports (docs/runtime.md) before its process group is
# killed. Not a protocol limit: it bounds a stop already decided.
STOP_WAIT_S = 120.0
# The range ring: per-range reply state kept for the most recent ranges only, so a term that runs for weeks keeps
# the gateway's memory flat. Twice the leader's reply repair ring (TC_TERM_API_REPAIR_SLOTS, 128 by default): an
# older range's replies cannot be repaired by the leader any more (its request is reported unanswered after 30 s).
RING_KEEP_RANGES = int(os.environ.get('L1SVC_TEST_RING_KEEP_RANGES') or 256)
# ... and kept for this long as well, whatever their number (review of 1 December: at ~60 ranges a second 256 ranges
# were ~4 s, less than a delayed proof or certificate may take); a range with a held row is kept until that row goes
# (released, or dropped unanswered after 30 s: Chain.drop_held). L1SVC_TEST_RING_KEEP_RANGES / _S: TEST only, small
# windows for the stand-in (test_worm_replay.sh).
RING_KEEP_S = float(os.environ.get('L1SVC_TEST_RING_KEEP_S') or 30.0)
RING_PRUNE_PLACED = 1024  # applied requests between prunes of the placement times of orders no longer resting
REJOIN_POLL_S = 5.0       # while a validator sits a term out: how often its key holder is asked whether it is back
DISK_VIEW_S = 5.0         # the validators' background-writer counts (run/disk-{v}.json) are read at most this often

# The latest card-ordered settings over the
# bundle's arrival-mixed profile, and harden/run2.sh's arrival mode.
LATEST_ARRIVAL = {
    'TC_TERM_MIXED_RETAIN_HEAD': '1', 'TC_TERM_MIXED_EXTENT_REPAIR': '1', 'TC_TERM_TEST_BULK_DRAIN_TURNS': '4',
    'TC_TERM_API_GRID_LEASES': '8', 'TC_TERM_MIXED_GRID_PREFIX': '2', 'TC_TERM_MIXED_SPAN_TX': '1',
    'TC_TERM_TEST_SPAN_BLOCKS': '16',
    # Not TC_TERM_TEST_PRIVATE_PREFIX: v12's check-before-match builds removed the private prefix mode
    # (their profile sets it to 0, and asking for 1 fails the term).
    'TC_TERM_TEST_MAILBOX_BODY_GROUPS': '0', 'TC_TERM_LIVE_EAGER_EXEC': '1',
    'TC_TERM_LIVE_EXEC_SPILL': '1', 'TC_TERM_LIVE_ROLE': 'all', 'TC_TERM_TEST_SPARSE_RETRY_FACTS': '1',
    'TC_TERM_TEST_KEPT_SLOT_STATS': '1', 'TC_TERM_TEST_REFUSAL_EQUIVALENCE_STATS': '1',
    'TC_TERM_TEST_MIXED_PINNED_NATIVE': '1', 'TC_TERM_TEST_MIXED_PREPARED_EMPTY': '1',
    'TC_TERM_FUNDED_PREPARE_PATHS': '1', 'TC_TERM_FUNDED_ARCHIVE_FAST': '1',
}


def be16(n):
    return struct.pack('>H', n)


def be32(n):
    return struct.pack('>I', n)


def ip_checksum(header):
    total = sum(struct.unpack('>10H', header))
    while total >> 16:
        total = (total & 0xffff) + (total >> 16)
    return (~total) & 0xffff


def frame(payload, identity):
    """wrap() in the client: the fragment header the leader's bridge expects, then the payload."""
    size = FRAME_HEADER + len(payload)
    b = bytearray(size)
    b[0] = b[6] = 2
    b[2:6], b[8:12], b[12:14] = be32(LEADER), be32(CLIENT), be16(0x800)
    b[14], b[16:18], b[22], b[23] = 0x45, be16(size - 14), 64, 17
    b[26:30], b[30:34] = be32(CLIENT), be32(LEADER)
    b[24:26] = be16(ip_checksum(bytes(b[14:34])))
    b[34:36], b[36:38], b[38:40] = be16(9100), be16(9100), be16(size - 34)
    b[42:58] = FRAGMENT_TAG
    b[58:90] = identity
    b[90:94] = struct.pack('<I', len(payload))
    b[98:102] = struct.pack('<I', len(payload))
    b[FRAME_HEADER:] = payload
    return bytes(b)


def submission(request):
    identity = hashlib.sha256(request).digest()
    payload = SUBMIT_TAG + struct.pack('<IIII', 0, 0, 0, len(request)) + request
    return identity, frame(payload, identity)


def chain_outcome(row):
    """A compact reply row's execution outcome (expand_compact_result in the client; SAMPLE in cb_term_api_gpu):
    identity 32, position 8, admission, kind, status, reason (1 byte each), control u32, fills, filled, rested u32,
    notional u64."""
    kind, status, reason = row[41], row[42], row[43]
    control, fills, filled, rested, notional = struct.unpack_from('<IIIIQ', row, 44)
    return dict(kind=kind, status=status, reason=reason, control=control, fills=fills, filled=filled, rested=rested,
                notional=notional)


def repair_probe(k, first, mask, floor, identity):
    return frame(REPAIR_TAG + struct.pack('<IIII', k, first, mask, floor), identity)


def certificate_keys(authority, roots, genesis, falcon):
    """The four validators' hot keys from a term's genesis authority (traffic/fixture.py make_authority: the
    configuration, then four grants), each grant's Falcon signature checked against its validator's key in the
    configuration and the grants' genesis id checked against the term's: the keys a result certificate is
    checked with, and the consensus weights. Returns ([Ed25519PublicKey] * 4, [weight] * 4) or raises ValueError."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    markets = struct.unpack_from('<I', authority, 72)[0]
    at = 76 + 4 * markets + roots * F.FALCON_PUBLIC
    try:     # its optional SLH and deprecation sections after the grants (runtime/genesis.cuh description_sections)
        config, grants, section, deprecation = F.split_authority(authority, roots, markets)
    except ValueError:
        raise ValueError('the authority does not hold this many roots')
    configuration = F.configuration_identity(config, roots, markets, slh=section, deprecation=deprecation,
                                             identity=F.split_identity(authority)[1])
    if F.genesis_id(configuration, grants) != genesis:
        raise ValueError("the authority's grants do not make this term's genesis id")
    keys = []
    for i in range(VALIDATORS):
        grant = grants[i * F.HOT_GRANT_BYTES:(i + 1) * F.HOT_GRANT_BYTES]
        if not any(grant):
            keys.append(None)              # an absent grant (hot_key.cuh): validator i sits this term out
            continue
        hot, (purposes, length) = grant[:32], struct.unpack_from('<QI', grant, 32)
        falcon_public = config[at + i * (F.FALCON_PUBLIC + 8):at + i * (F.FALCON_PUBLIC + 8) + F.FALCON_PUBLIC]
        if not purposes & F.HOT_RECEIPTS or not 0 < length <= F.FALCON_SIG_MAX:
            raise ValueError(f'validator {i} has no hot key for receipts')
        if not falcon.verify(falcon_public, F.hot_statement(configuration, i, hot, purposes), grant[44:44 + length]):
            raise ValueError(f"validator {i}'s hot-key grant is not signed by its key")
        keys.append(Ed25519PublicKey.from_public_bytes(hot))
    weights = [struct.unpack_from('<Q', config, at + i * (F.FALCON_PUBLIC + 8) + F.FALCON_PUBLIC)[0]
               for i in range(VALIDATORS)]
    return keys, weights


def weight_quorum(weights):
    """committee.cuh configure: the consensus quorum, total - (total - 1) // 3 (7 of 10 for weights 1, 2, 3, 4)."""
    total = sum(weights)
    return total - (total - 1) // 3


def config_weights(authority, roots):
    """The four validators' consensus weights from a term's genesis authority (the configuration's committee rows,
    as certificate_keys reads them, without checking the grants)."""
    markets = struct.unpack_from('<I', authority, 72)[0]
    at = 76 + 4 * markets + roots * F.FALCON_PUBLIC
    return [struct.unpack_from('<Q', authority, at + i * (F.FALCON_PUBLIC + 8) + F.FALCON_PUBLIC)[0]
            for i in range(VALIDATORS)]


def group_alive(pgid):
    """Whether any process of process group `pgid` still runs (a zombie does not count: a container's init may never
    reap the children of a launcher whose parent died)."""
    for stat in Path('/proc').glob('[0-9]*/stat'):
        try:
            text = stat.read_text()
        except OSError:
            continue
        fields = text[text.rindex(')') + 2:].split()
        if int(fields[2]) == pgid and fields[0] not in ('Z', 'X'):
            return True
    return False


def stop_group(pgid, log=None):
    """SIGTERM a term's process group, wait up to STOP_WAIT_S for it to exit (its validators write their stop
    exports), then SIGKILL what is left."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + STOP_WAIT_S
    while group_alive(pgid) and time.monotonic() < deadline:
        time.sleep(0.2)
    if group_alive(pgid):
        if log:
            log('term-stop-killed', pgid=pgid)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def certificate_message(chain_id, genesis, market, position, node, state_root, receipt_root):
    """The statement each validator signs for an executed range (core_b_result_certificate.cuh `message`)."""
    return CERT_DOMAIN + chain_id + genesis + struct.pack('<IQ', market, position) + node + state_root + receipt_root


def verify_certificate(payload, market, chain_id, genesis, keys, weights):
    """A TC/api-cert/v1 payload: (cert, None) when distinct validators whose consensus weight reaches the quorum
    (weight_quorum, the rule the term's votes use) signed the range's result and every signature checks under its
    signer's granted hot key, else (None, reason). Any bad signature refuses it whole."""
    from cryptography.exceptions import InvalidSignature
    if len(payload) < CERT_HEAD or payload[:16] != CERT_TAG:
        return None, 'malformed'
    k, mask, n, m = struct.unpack_from('<IIII', payload, 16)
    if len(payload) != CERT_HEAD + n * CERT_ROW:
        return None, 'malformed'
    if m != market or payload[32:64] != chain_id or payload[64:96] != genesis:
        return None, 'another chain'
    position = struct.unpack_from('<Q', payload, 96)[0]
    node, state_root, receipt_root = payload[104:136], payload[136:168], payload[168:200]
    signers = [struct.unpack_from('<I', payload, CERT_HEAD + i * CERT_ROW)[0] for i in range(n)]
    if signers != sorted(set(signers)) or any(s >= VALIDATORS for s in signers) or mask != sum(1 << s for s in signers):
        return None, 'malformed'
    if sum(weights[s] for s in signers) < weight_quorum(weights):
        return None, 'below quorum'
    message = certificate_message(chain_id, genesis, market, position, node, state_root, receipt_root)
    for i, signer in enumerate(signers):
        at = CERT_HEAD + i * CERT_ROW + 4
        if keys[signer] is None:
            return None, f'no hot key (validator {signer} sits this term out)'
        try:
            keys[signer].verify(payload[at:at + 64], message)
        except InvalidSignature:
            return None, f'bad signature (validator {signer})'
    return dict(range=k, position=position, signers=signers, node=node.hex(), stateRoot=state_root.hex(),
                receiptRoot=receipt_root.hex()), None


def trade_signed(market, genesis, account, session, nonce, op, side, price, qty, target, pad=0):
    """fixture.trade_signed for an explicit market (the fixture reads one module-wide MARKET)."""
    header = (F.pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', F.TRADE, market, account, 0) +
              struct.pack('<QQII', nonce, session, 64, 0))
    return header + F.TRADE_BODY.pack(0, op, side, 0, market, account, price, qty, pad, nonce, target, 0, 0, 0)


def grant_signed(market, genesis, account, root_nonce, session_public):
    """fixture.grant_signed for an explicit market: the account's session `root_nonce`, signed by its root."""
    return (F.pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', F.GRANT, market, account, 0) +
            struct.pack('<QQII', root_nonce, root_nonce, 32, 0) + session_public)


def cash_signed(market, genesis, account, root_nonce, op, amount, destination=None, asset=0):
    """A deposit (op 8: `amount` is the account's total moved in) or withdraw (op 9), signed by the account's
    root (traffic/negative.py cash_signed, for an explicit market). `destination` (a withdraw only): the 32-byte
    Solana token account it is paid to, committed in reserved[1..2] (bridge.destination_commitment; none: 0).
    `asset`: its side, a spot market's asset (0 USDC, 1 AMBA; docs/markets.md);
    a futures market takes 0 only."""
    words = (0, 0)
    if destination is not None:
        if op != OP_WITHDRAW:
            raise ValueError('only a withdraw names a destination')
        words = struct.unpack('<QQ', B.destination_commitment(destination))
    header = (F.pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', F.CASH, market, account, 0) +
              struct.pack('<QQII', root_nonce, 0, 64, 0))
    return header + F.TRADE_BODY.pack(0, op, asset, 0, market, account, 0, 0, 0, root_nonce, 0, amount, *words)


def move_signed(market, genesis, account, root_nonce, dest, amount, asset=0, tag=0):
    """MOVE (CASH op 14, a unified chain's: the unified contract 3.3 and 14.8): `amount` of
    `asset` (its side: 0 USDC, 1 AMBA) from the account's row to slot `dest` (target), reserved[1] the open tag T (0
    none: shared-usdc section 10's tag, the slot then resolved by auth), signed by the account's root."""
    header = (F.pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', F.CASH, market, account, 0) +
              struct.pack('<QQII', root_nonce, 0, 64, 0))
    return header + F.TRADE_BODY.pack(0, 14, asset, 0, market, account, 0, 0, 0, root_nonce, dest, amount, tag, 0)


def revoke_signed(market, genesis, account, root_nonce, session):
    """A session revocation (kind 2, no body): `session` revoked at the account's `root_nonce`, root-signed."""
    return (F.pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', F.REVOKE, market, account, 0) +
            struct.pack('<QQII', root_nonce, session, 0, 0))


def key_parts(market, genesis, account, public):
    """The two KEY requests (kind 11, auth_wire.cuh) that carry a Falcon-512 public key to the chain before its
    OPEN: unsigned (signature length 0), session 0, nonce = the part's index, body = sha256(key) || 449 key bytes
    (part 1: bytes 449..896 and one zero byte)."""
    if len(public) != F.FALCON_PUBLIC:
        raise ValueError('a KEY carries a Falcon-512 public key (897 bytes)')
    named = hashlib.sha256(public).digest()
    bodies = (named + public[:KEY_PART], named + public[KEY_PART:] + b'\0')
    return [F.finish(F.pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', KEY, market, account, 0) +
                     struct.pack('<QQII', i, 0, len(body), 0) + body, b'') for i, body in enumerate(bodies)]


def open_signed(market, genesis, account, public):
    """OPEN (kind 10): installs the key whose two KEY parts the chain holds into the keyless slot `account`; root
    nonce 0, session 0, body = sha256(key), signed by that same key (proof of possession)."""
    return (F.pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', OPEN, market, account, 0) +
            struct.pack('<QQII', 0, 0, 32, 0) + hashlib.sha256(public).digest())


def parse_request(request):
    """The framing of an account's request (auth_wire.cuh parse, the layout only; the chain checks the rest):
    dict(kind, market, account, nonce, session). ValueError when it is not one request of an account's kind (grant,
    GRANT_KEYED, revoke, trade, cash, OPEN, KEY, and since the paired roots SLH_PART, ROOT_CHANGE and OPEN_PAIR) with its
    body and signature. A trade's signature is 64 bytes for an Ed25519 session and det512's 2..713 for a Falcon one
    (docs/keys-and-identity.md): which one its session takes is the chain's to check. The header's
    reserved words carry a paired root's R commitment (root-signed kinds only; docs/keys-and-identity.md).
    A Worm VM v2 request (kinds 19-21) is framed as a TC_WORM_VM build's auth_wire.cuh parses it (worm_vm_body); a chain
    built without the VM refuses it (MALFORMED). The leader's WORM_TICK row is no account's; kind 23 (the slot rows
    until 9 December) is no kind: both refused, as the chain refuses them (MALFORMED)."""
    if len(request) >= 68 and struct.unpack_from('<I', request, 64)[0] == BV.TRANSFER_KIND and request[:32] == BV.XFER_REQUEST:
        _, market, account, _, seq, _, _, _, _ = BV.parse_transfer_request(request)
        return dict(kind=BV.TRANSFER_KIND, market=market, account=account, nonce=seq, session=0)
    if not F.HEADER_BYTES + 2 <= len(request) <= MAX_REQUEST_BYTES or request[:32] != F.pad32('amoeba/tensor/auth/v1'):
        raise ValueError('not a request (domain amoeba/tensor/auth/v1, a 104-byte header, at most 883 bytes)')
    kind, market, account, zero = struct.unpack_from('<IIII', request, 64)
    nonce, session, body_len, zero2 = struct.unpack_from('<QQII', request, 80)
    want = (32 + SLH.piece_bytes(session) if session < F.SLH_PIECES else -1) if kind == F.SLH_PART else \
        RELAY_BODY_BYTES.get(kind)
    # The R commitment's words: the root-signed kinds only, a WORM_REGISTER, and a WORM_CONTROL its root signs (authority
    # byte 1; auth_wire.cuh parse checks the body's bounds first).
    r_commit = kind in R_COMMIT_KINDS or kind == WORM_REGISTER or (
        kind == WORM_CONTROL and body_len == 64 and len(request) >= F.HEADER_BYTES + 66 and request[F.HEADER_BYTES + 1] == 1)
    if kind in WORM_VM_LEADER_KINDS:
        raise ValueError(f"kind {kind} (WORM_TICK) is the leader's row, not a request an account sends")
    if want is None or body_len != want or ((zero or zero2) and not r_commit):
        raise ValueError(f'kind {kind} with a {body_len}-byte body is not a request an account sends')
    if (kind in (F.GRANT, F.GRANT_KEYED) and session != nonce) or (kind in (OPEN, F.OPEN_PAIR) and (session or nonce)) or (
            kind == KEY and (session or nonce > 1)):
        raise ValueError('the session and nonce do not fit the kind')
    signed = F.HEADER_BYTES + body_len
    if len(request) < signed + 2:
        raise ValueError('the request has no signature length')
    length = struct.unpack_from('<H', request, signed)[0]
    unsigned = kind in (KEY, F.SLH_PART, WORM_UPLOAD_PART)
    if len(request) != signed + 2 + length or length > F.FALCON_SIG_MAX or (unsigned and length) or (
            not unsigned and length < 2):
        raise ValueError('the signature length does not match the request')
    if kind == F.GRANT_KEYED and any(request[F.HEADER_BYTES + 1:F.HEADER_BYTES + 32]):
        raise ValueError('a GRANT_KEYED body is its scheme byte, 31 zero bytes and its key')
    if kind == KEY and nonce == 1 and request[signed - 1]:
        raise ValueError('a KEY part 1 ends in a zero byte')
    if kind == F.CASH:
        if request[105] == 12:
            BV.parse_transfer_out(request)
        elif request[105] not in (OP_DEPOSIT, OP_WITHDRAW, OP_ORACLE_IN, OP_WORM_STAKE, OP_WORM_UNSTAKE):
            raise ValueError('unknown CASH opcode')
    if kind in WORM_VM_CLIENT_KINDS:
        worm_vm_body(kind, request, session, bool(zero or zero2))
    return dict(kind=kind, market=market, account=account, nonce=nonce, session=session)


def worm_vm_body(kind, request, session, r_committed):
    """auth_wire.cuh parse's v2 body forms (TC_WORM_VM), checked before any state is read: a REGISTER is root-signed
    (session 0): image head id, sub-account (LE u32), 28 zero bytes; a CONTROL's op is 0..8 (PAUSE, RESUME,
    UPDATE_WEIGHTS, UPDATE_LIMITS, STAKE_DELTA; the owner-level ALLOCATE, DEALLOCATE, FUNDS_OUT of
    docs/worm.md, worm id 0, FUNDS_OUT's amount above 0; RETIRE, a worm's, no argument), its
    authority 0 (a hot session's PAUSE, no R commitment) or 1 (the root, session 0), bytes 2..7 zero, 8..15 the worm
    id, then the op's argument and zero padding (coreb wire.cuh parse_control). A part's object (its session word) is
    checked where the chain stages it."""
    body = request[F.HEADER_BYTES:F.HEADER_BYTES + 64]
    if kind == WORM_REGISTER and (any(body[36:64]) or session):
        raise ValueError('a WORM_REGISTER is root-signed (session 0): image head id, sub-account, 28 zero bytes')
    if kind == WORM_CONTROL:
        op, authority = body[0], body[1]
        used = {2: 32, 3: 10, 4: 9, 5: 4, 7: 48}.get(op, 0)
        owner_op = 5 <= op <= 7
        if (any(body[2:8]) or any(body[16 + used:64]) or op > 8 or authority > 1 or (op == 4 and body[24] > 1) or
                (owner_op and any(body[8:16])) or (op == 7 and not any(body[16:24]))):
            raise ValueError('not a WORM_CONTROL body (op 0..8, authority 0 or 1, the worm id (0 for an owner op), '
                             'its argument)')
        if authority == 0 and (op != 0 or not session or r_committed):
            raise ValueError("a WORM_CONTROL signed by a hot session is that session's PAUSE")
        if authority == 1 and session:
            raise ValueError('a WORM_CONTROL signed by the root names session 0')


# Admissions (pinned/sink/crates/tensor-gpu/kernels/protocol/auth.cuh Admission) and grant/revoke controls.
RETRY, MALFORMED, UNKNOWN_ACCOUNT, BAD_SIGNATURE = 1, 2, 5, 6
UNKNOWN_SESSION, REVOKED_SESSION, NONCE_GAP, ALREADY_EXECUTED, NONCE_EXPIRED = 7, 8, 9, 14, 15
NONCE_CONFLICT = 10                      # a used nonce whose receipt (other bytes) is still in the ring
KEY_INCOMPLETE, ACCOUNT_TAKEN = 16, 17
UNFUNDED = 21                            # an OPEN of a slot no opening deposit funded for its key (auth.cuh open_funded)
KEY_POOL_FULL = 23                       # an OPEN or ROOT_CHANGE past its term's key cap (auth.cuh PoolCounts): send later
SCHEME_REFUSED = 19                      # a GRANT_KEYED scheme the market does not accept (18 is the leader's BUSY)
BACKUP_REFUSED = F.BACKUP_REFUSED        # 20: an SLH_PART with no open context of its account, another id, out of order
AWAITING_BACKUP = F.AWAITING_BACKUP      # control 4: a paired root's request opened its context, or a piece verified
BACKUP_CONTEXTS, BACKUP_WAYS = 1024, 4   # auth.cuh TC_BACKUP_CONTEXTS in buckets of 4 by account
CONTROL_OK, SESSION_NOT_FOUND, NO_FREE_SLOT, GRANT_BEFORE_REVOKE = 0, 1, 2, 3
NONCE_WINDOW = 64
OPEN, KEY = 10, 11                       # auth_wire.cuh: accounts that open on the chain
KEY_PART, PENDING_KEYS, PENDING_WAYS = 449, 4096, 4  # auth_wire.cuh KEY_PART_BYTES, auth.cuh TC_PENDING_KEYS/_WAYS


def resendable(request):
    """Whether the gateway may send `request` again when no reply came (RESEND_AFTER_S): only a request whose copy can
    never execute twice. A KEY part cannot: it is unsigned, uses no nonce and keeps no result, so the card applies a
    copy again at a new position (auth/key_open.cuh: "a resent part is applied again"). With shared USDC the replay
    skips no position, and that copy's row, whose first reply was already committed, held every later row of its
    market for the rest of the term (unanswered requests, a replay mismatch at the term end)."""
    return len(request) < 68 or struct.unpack_from('<I', request, 64)[0] != KEY
MAX_REQUEST_BYTES = F.HEADER_BYTES + 64 + 2 + F.FALCON_SIG_MAX      # auth_wire.cuh: 883
RELAY_BODY_BYTES = {F.GRANT: 32, F.REVOKE: 0, F.TRADE: 64, F.CASH: 64, OPEN: 32, KEY: 32 + KEY_PART, F.GRANT_KEYED: 64,
                    F.ROOT_CHANGE: 64, F.OPEN_PAIR: 64,          # SLH_PART's follows its piece index
                    WORM_UPLOAD_PART: WORM_PART_BODY, WORM_REGISTER: 64, WORM_CONTROL: 64}   # v2 (TC_WORM_VM)
R_COMMIT_KINDS = (F.GRANT, F.REVOKE, F.CASH, F.GRANT_KEYED, F.ROOT_CHANGE)   # auth_wire.cuh r_commit_kind
ROOT_KINDS = R_COMMIT_KINDS              # the root-signed kinds a paired root's backup context takes
# An OPEN refused for one of these says nothing about its slot (RETRY, MALFORMED, WRONG_GENESIS, WRONG_MARKET,
# BAD_SIGNATURE, CAPACITY_UNAVAILABLE, KEY_INCOMPLETE, UNFUNDED, KEY_POOL_FULL); any other refusal (ACCOUNT_TAKEN) keeps the
# free-account hint off the slot.
OPEN_REFUSED_NOT_TAKEN = {1, 2, 3, 4, 6, 11, 16, UNFUNDED, KEY_POOL_FULL}
