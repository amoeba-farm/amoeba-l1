"""The bridge run by the validators (docs/bridge.md).

Shared by the validator host (this driver: its observer reads Solana from the validator's own RPC endpoint and
hands the bytes to its cards through the bridge board), the TEST stand-in chain (service/fake_chain.py) and the
gateway, which only relays (service/bridge.py ValidatorBridge).

- Deposit: each validator's host reads the program's Ledger accounts of the chain's collateral mint from its own
  RPC endpoint and posts each account's Ledger bytes to its sink, which checks them (mint, recipient v2 of the
  account's root key) and writes the deposit observation; the ordering module signs it with the term's hot key.
  Any relayer joins 3 of 4 validators' observations into one BRIDGE DEPOSIT request (kind 12) whose total is the
  smallest of theirs; the chain checks the quorum against the genesis hot keys and credits total - received.
- Release: the relayer posts a committed withdraw request (its position, the destination it names) to every
  validator; each sink checks it against its own committed receipts and writes the release message with the
  outbound total after it; the ordering module signs it with the validator's bridge key, which Solana's attester
  set names (weight 1 each, threshold 3).

The files a validator host exchanges with a relayer (one directory a validator, `<run>/bridge/v<role>`):
    keys.json           {"role", "bridge": hex, "hot": hex}: the bridge and hot public keys (the card's)
    release-<name>.json  {"request": hex, "position", "destination": hex32, "setVersion"} (the relayer's)
    signed-<name>.json   {"kind", "account", "total", "amount", "signer", "key": hex, "signature": hex,
                          "message": hex} or {"refused": status}; <name> = "obs-<account>-<total>" for observations
Each file is written whole (a temporary name, then renamed).

Opening deposits (a small deposit is
required to open an account slot): a keyless slot opens only once a deposit funded it for its key. The observer
also names the keys waiting in keyless slots (both KEY parts pending: BoardHost.refresh_pending reads them from the
card) by their recipients; a ledger of such a recipient is posted with the key's hash after it, the sink checks the
pair against its committed state and the hot key signs the 112-byte opening observation (deposit_message with
`key_hash`); the relayer's kind-12 body then names the key (deposit_request `key_hash`). A key a keyed slot holds
never names a keyless one, and of several keyless slots waiting with one key the earliest pair names it.

Worm stake from bridged AMBA (a VM-on market whose config names `ambaMint`; docs/worm.md):
- the observer also reads each keyed account's AMBA Ledger (98 bytes: ... released, staked, unbond_ts) and posts it as
  an OBSERVE_AMBA job; the sink checks it (core_b_bridge_sink.cuh observe_amba: the figure deposited - staked above the
  bank's amba[account].received) and the hot key signs deposit_amba_message (80 bytes). Files
  `signed-amba-obs-<account>-<figure>.json` (kind "observe-amba"); the relayer joins three into a kind-23 WORM_FUND
  (fund_request, total = the least figure);
- an owner's applied FUNDS_OUT (a kind-21 CONTROL, op 7: amount, after, destination) is released from the AMBA vault:
  the relayer writes `amba-release-<name>.json` {"request": hex (its 168 signed bytes), "piece": hex (a paired root's
  last SLH_PART, where it applied; optional), "position", "destination": hex32, "setVersion", "releasedFloor"
  (optional)}, the sink checks the receipt at that position (release_amba) and the bridge key signs the release message
  with the AMBA mint; reply `signed-amba-rel-<name>.json` (kind "release-amba").
AMBA out of the credit pool (config "poolExits"; pool_exits.py): an AMBA market's observer adds, to what the Solana
ledger of a recipient holds, the pool exits to that recipient its own pool service applied and their owner's key signed
(`with_exits`). The bridge's AMBA vault holds both, so the account's AMBA received on the chain is their sum.

An offer the card refused (other than nothing-new) is offered again by a later poll, after a back-off
(Observer.settled), for both assets.
"""
import base64
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

DEPOSIT_KIND, CASH_KIND, OP_WITHDRAW = 12, 9, 9
HEADER_BYTES, BODY_BYTES, ENTRY_BYTES, QUORUM = 104, 64, 73, 3
LEDGER_BYTES, KIND_LEDGER = 82, 3
AUTH_DOMAIN = b'amoeba/tensor/auth/v1'.ljust(32, b'\0')
DEPOSIT_DOMAIN = b'amoeba/bridge/deposit/v1'.ljust(32, b'\0')
DEPOSIT_KEY_DOMAIN = b'amoeba/bridge/deposit-key/v1'.ljust(32, b'\0')   # an opening deposit's (bridge_chain.cuh)
ACCOUNT_TAKEN = 17                  # auth.cuh: an opening deposit for a slot with a key or bound to another key
RECIPIENT_V2 = b'amoeba/bridge/recipient/v2'
RELEASE_DOMAIN = b'amoeba/bridge/release/v1'
# A release job's optional floor, after the request (and its fact): Solana's released total for the account. The card
# signs the release from the floor up to the withdraw's committed total (tests/core_b_bridge_sink.cuh release()).
RELEASE_FLOOR_DOMAIN = b'amoeba/bridge/release-floor/v1'.ljust(32, b'\0')


def release_floor(floor):
    return RELEASE_FLOOR_DOMAIN + struct.pack('<Q', floor)
DESTINATION_DOMAIN = b'amoeba/withdraw-destination/v1'
REQUEST_DOMAIN = b'amoeba/tensor/request/v1'.ljust(32, b'\0')
ATTESTER_KEY_DOMAIN = b'amoeba/bridge/attester-key/v1'.ljust(32, b'\0')
ATTESTER_KEY_DOMAIN_V2 = b'amoeba/bridge/attester-key/v2'.ljust(32, b'\0')   # a key holder's bridge secret
STATUS = ('ok', 'not-configured', 'bad-job', 'not-a-ledger', 'wrong-mint', 'wrong-recipient', 'nothing-new',
          'not-a-withdraw', 'not-committed', 'wrong-destination', 'too-old', 'faucet-build', 'no-key',
          'bad-message', 'no-state', 'bad-fact', 'not-checked', 'sequence-gap')
FACT_DOMAIN = b'amoeba/bridge/withdraw-fact/v1'.ljust(32, b'\0')
# Worm stake from bridged AMBA (the module's docstring): the AMBA Ledger (carryover v2's 98 bytes), the observation's
# domain (bridge_chain.cuh deposit_amba_message), kind 23 WORM_FUND, and the owner-level CONTROL that sends it back out.
AMBA_LEDGER_BYTES = 98
DEPOSIT_AMBA_DOMAIN = b'amoeba/bridge/deposit-amba/v1'.ljust(32, b'\0')
# A spot market's AMBA opening deposit (docs/markets.md): AMBA into a keyless slot's
# base side funds it for the key waiting there, as a USDC opening deposit does (kind 12 with DEPOSIT_KEY_DOMAIN); the
# 112-byte observation names the key (open_amba_message), the kind-23 body carries its hash in bytes 8..40.
OPEN_AMBA_DOMAIN = b'amoeba/bridge/open-amba/v1'.ljust(32, b'\0')
FUND_KIND, WORM_CONTROL, OP_FUNDS_OUT, SLH_PART, SLH_PIECES = 23, 21, 7, 16, 12
ASSETS = ('USDC', 'AMBA')     # the collateral mint (config "mint") and, with the worm VM, config "ambaMint"


def request_id(request):
    """A request's id as the chain names it (auth.cuh apply_with): over its signed bytes (header and body)."""
    signed = HEADER_BYTES + struct.unpack_from('<I', request, 96)[0]
    return sha(REQUEST_DOMAIN + request[:signed])


def fact_message(chain_id, market, account, rid, amount, after, position):
    """A WITHDRAW FACT (tests/core_b_bridge_sink.cuh, 128 bytes): signed by the validator's bridge key."""
    return FACT_DOMAIN + chain_id + struct.pack('<II', market, account) + rid + struct.pack('<QQQ', amount, after, position)


def sha(data):
    return hashlib.sha256(data).digest()


def recipient(chain_id, root_public):
    """An account as the bridge names it on one market chain (v2): its chain and its root key."""
    return sha(RECIPIENT_V2 + chain_id + root_public)


def deposit_message(genesis_field, market, account, observed, key_hash=None):
    """What a validator's hot key signs for an observed deposit total (bridge_chain.cuh, 80 bytes); with `key_hash`
    (32 bytes) an opening deposit's for a keyless slot (deposit_key_message, 112 bytes: the hash last)."""
    if key_hash is not None and any(key_hash):
        return DEPOSIT_KEY_DOMAIN + genesis_field + struct.pack('<IIQ', market, account, observed) + key_hash
    return DEPOSIT_DOMAIN + genesis_field + struct.pack('<IIQ', market, account, observed)


# The least an opening transfer (an OUT naming an open tag) moves (transfer.cuh OPEN_TRANSFER_MIN: 1 USDC).
OPEN_TRANSFER_MIN = 1_000_000


def funding_tag(key_hash):
    """auth.cuh funding_tag (opened_tag): the word a keyless slot's cursor holds once an opening deposit for the key
    whose sha256 is `key_hash` funded it (the cursor's third word, the revocation watermark of a keyed account)."""
    return (struct.unpack_from('<Q', key_hash)[0] & ~7) | 1


def release_message(program, mint, who, outbound_after, amount, destination, set_version):
    """The amoeba_bridge release message (176 bytes; the program's own layout)."""
    return (RELEASE_DOMAIN + program + mint + who + struct.pack('<QQ', outbound_after, amount) + destination +
            struct.pack('<Q', set_version))


def destination_commitment(destination):
    return sha(DESTINATION_DOMAIN + destination)[:16]


def deposit_request(genesis_field, market, account, total, entries, key_hash=None):
    """A BRIDGE DEPOSIT (kind 12). entries: [(signer, observed, signature)], any order (sorted here); `key_hash`: an
    opening deposit's key (its body's bytes 8..40; the signatures are then over the 112-byte message)."""
    header = (AUTH_DOMAIN + genesis_field + struct.pack('<IIII', DEPOSIT_KIND, market, account, 0) +
              struct.pack('<QQII', 0, 0, BODY_BYTES, 0))
    body = struct.pack('<Q', total) + (key_hash or bytes(32)) + bytes(BODY_BYTES - 40)
    proof = b''.join(bytes([s]) + struct.pack('<Q', o) + sig for s, o, sig in sorted(entries))
    return header + body + struct.pack('<H', len(proof)) + proof


def parse_deposit(request):
    """(genesis field, market, account, total, [(signer, observed, signature)]) or None (bridge_chain.cuh's form)."""
    signed = HEADER_BYTES + BODY_BYTES
    if len(request) < signed + 2 or request[:32] != AUTH_DOMAIN:
        return None
    kind, market, account, zero = struct.unpack_from('<IIII', request, 64)
    nonce, session, body_len, zero2 = struct.unpack_from('<QQII', request, 80)
    body = request[HEADER_BYTES:signed]
    if kind != DEPOSIT_KIND or zero or nonce or session or body_len != BODY_BYTES or zero2 or any(body[40:]):
        return None
    length = struct.unpack_from('<H', request, signed)[0]
    if len(request) != signed + 2 + length or length % ENTRY_BYTES:
        return None
    entries = [(request[at], struct.unpack_from('<Q', request, at + 1)[0], request[at + 9:at + 73])
               for at in range(signed + 2, len(request), ENTRY_BYTES)]
    return request[32:64], market, account, struct.unpack_from('<Q', body)[0], entries


def deposit_key_hash(request):
    """The key an opening deposit names (its body's bytes 8..40), or None for a keyed slot's deposit (all zero)."""
    named = request[HEADER_BYTES + 8:HEADER_BYTES + 40]
    return named if any(named) else None


def check_deposit(request, genesis_id, market, hot_publics, received, keyed=None, bound=None):
    """The chain's admission of a kind-12 request (auth::apply_bridge_deposit), for the TEST stand-in and the
    gateway's checks: 0 APPLIED, 2 MALFORMED, 3 WRONG_GENESIS, 4 WRONG_MARKET, 5 UNKNOWN_ACCOUNT,
    6 BAD_SIGNATURE, 17 ACCOUNT_TAKEN (an opening deposit for a slot with a key, `keyed(account)`, or bound to another
    key, `bound(account)`: its funding tag, 0 for none), 14 ALREADY_EXECUTED. Returns (admission, total)."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    parsed = parse_deposit(request)
    if parsed is None:
        return 2, 0
    field, m, account, total, entries = parsed
    key_hash = deposit_key_hash(request)
    if len(entries) < QUORUM or len(entries) > len(hot_publics):
        return 2, 0
    if field != genesis_id:
        return 3, 0
    if m != market:
        return 4, 0
    if account >= len(received):
        return 5, 0
    last = -1
    for signer, observed, signature in entries:
        if signer <= last or signer >= len(hot_publics) or observed < total:
            return 6, 0
        last = signer
        try:
            Ed25519PublicKey.from_public_bytes(hot_publics[signer]).verify(
                signature, deposit_message(field, m, account, observed, key_hash))
        except InvalidSignature:
            return 6, 0
    if key_hash is not None and ((keyed is not None and keyed(account)) or
                                 (bound is not None and bound(account) not in (0, funding_tag(key_hash)))):
        return ACCOUNT_TAKEN, 0
    if total <= received[account]:
        return 14, 0
    return 0, total


# ---- worm stake from bridged AMBA (the module's docstring) ----------------------------------------------------------
def deposit_amba_message(genesis_field, market, account, figure, key_hash=None):
    """What a validator's hot key signs for an AMBA ledger's worm-stake figure (bridge_chain.cuh deposit_amba_message,
    80 bytes); with `key_hash` a spot market's AMBA opening deposit for a keyless slot (112 bytes under
    OPEN_AMBA_DOMAIN, the hash last)."""
    if key_hash is not None and any(key_hash):
        return OPEN_AMBA_DOMAIN + genesis_field + struct.pack('<IIQ', market, account, figure) + key_hash
    return DEPOSIT_AMBA_DOMAIN + genesis_field + struct.pack('<IIQ', market, account, figure)


def fund_request(genesis_field, market, account, total, entries, key_hash=None):
    """A WORM_FUND (kind 23; worm/worm_vm_fund.cuh): kind 12's form under kind 23, the body `total` then 56 zero bytes.
    entries: [(signer, figure, signature)] over deposit_amba_message, any order (sorted here). `key_hash`: a spot
    market's AMBA opening deposit (the body's bytes 8..40, as kind 12's; the signatures over the 112-byte message)."""
    header = (AUTH_DOMAIN + genesis_field + struct.pack('<IIII', FUND_KIND, market, account, 0) +
              struct.pack('<QQII', 0, 0, BODY_BYTES, 0))
    body = struct.pack('<Q', total) + (key_hash or bytes(32)) + bytes(BODY_BYTES - 40)
    proof = b''.join(bytes([s]) + struct.pack('<Q', o) + sig for s, o, sig in sorted(entries))
    return header + body + struct.pack('<H', len(proof)) + proof


def parse_fund(request, opening=False):
    """(genesis field, market, account, total, [(signer, figure, signature)]) or None (worm_vm_fund.cuh's form).
    `opening`: a spot market's, whose body may name a key in bytes 8..40 (fund_key_hash); a VM-on bank's never does."""
    signed = HEADER_BYTES + BODY_BYTES
    if len(request) < signed + 2 or request[:32] != AUTH_DOMAIN:
        return None
    kind, market, account, zero = struct.unpack_from('<IIII', request, 64)
    nonce, session, body_len, zero2 = struct.unpack_from('<QQII', request, 80)
    if kind != FUND_KIND or zero or nonce or session or body_len != BODY_BYTES or zero2 or \
            any(request[HEADER_BYTES + (40 if opening else 8):signed]):
        return None
    length = struct.unpack_from('<H', request, signed)[0]
    if len(request) != signed + 2 + length or length % ENTRY_BYTES:
        return None
    entries = [(request[at], struct.unpack_from('<Q', request, at + 1)[0], request[at + 9:at + 73])
               for at in range(signed + 2, len(request), ENTRY_BYTES)]
    return request[32:64], market, account, struct.unpack_from('<Q', request, HEADER_BYTES)[0], entries


def fund_key_hash(request):
    """The key a spot market's AMBA opening deposit names (its body's bytes 8..40), or None (all zero)."""
    named = request[HEADER_BYTES + 8:HEADER_BYTES + 40]
    return named if any(named) else None


def check_fund(request, genesis_id, market, hot_publics, roots, received=None, keyed=None, bound=None, opening=False):
    """The chain's admission of a kind-23 request (worm_vm_fund.cuh fund_refusal), for TEST stand-ins and checks: 0
    APPLIED, 2 MALFORMED, 3 WRONG_GENESIS, 4 WRONG_MARKET, 5 UNKNOWN_ACCOUNT (out of `roots`, or not `keyed(account)`),
    6 BAD_SIGNATURE, 14 ALREADY_EXECUTED (the total not above `received` {account: amba received}). (admission, total).
    `opening` (a spot market's: its base side): a body naming a key is an AMBA opening deposit of a keyless slot,
    checked as kind 12's (signatures over the 112-byte open-amba message; 17 ACCOUNT_TAKEN for a slot with a key,
    `keyed(account)`, or bound to another key, `bound(account)`: its funding tag, 0 for none)."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    parsed = parse_fund(request, opening)
    if parsed is None:
        return 2, 0
    field, m, account, total, entries = parsed
    key_hash = fund_key_hash(request) if opening else None
    if len(entries) < QUORUM or len(entries) > len(hot_publics):
        return 2, 0
    if field != genesis_id:
        return 3, 0
    if m != market:
        return 4, 0
    if account >= roots or (key_hash is None and keyed is not None and not keyed(account)):
        return 5, 0
    last = -1
    for signer, figure, signature in entries:
        if signer <= last or signer >= len(hot_publics) or hot_publics[signer] is None or figure < total:
            return 6, 0
        last = signer
        try:
            Ed25519PublicKey.from_public_bytes(hot_publics[signer]).verify(
                signature, deposit_amba_message(field, m, account, figure, key_hash))
        except InvalidSignature:
            return 6, 0
    if key_hash is not None and ((keyed is not None and keyed(account)) or
                                 (bound is not None and bound(account) not in (0, funding_tag(key_hash)))):
        return ACCOUNT_TAKEN, 0
    if total <= (received or {}).get(account, 0):
        return 14, 0
    return 0, total


def amba_ledger_bytes(mint, who, deposited, released, staked=0, unbond_ts=0, bump=0):
    """An AMBA Ledger account's data (carryover v2 state.rs Ledger: 98 bytes, staked and unbond_ts after released)."""
    return ledger_bytes(mint, who, deposited, released, bump) + struct.pack('<Qq', staked, unbond_ts)


def amba_figure(data):
    """An AMBA Ledger's worm-stake figure, deposited - staked (a carryover Claim's staked part counts in the credit
    pool, never here); None for bytes that are no 98-byte ledger or whose staked is above deposited (the card refuses
    both NOT_A_LEDGER)."""
    if len(data) != AMBA_LEDGER_BYTES or data[0] != KIND_LEDGER:
        return None
    deposited, staked = struct.unpack_from('<Q', data, 66)[0], struct.unpack_from('<Q', data, 82)[0]
    return None if staked > deposited else deposited - staked


def amba_claimed(ledgers, amba_mint):
    """{recipient: deposited} of AMBA ledgers' bytes, each the mint's and its recipient's own: for a pool id, all the AMBA
    its owner brought into the credit pool on Solana (its carryover claims, staked part and rewards, and its own
    deposits to its pool id: carryover.Carryover.poll_deposits)."""
    return {who: struct.unpack_from('<Q', data, 66)[0] for who, data in ledgers.items()
            if amba_figure(data) is not None and data[2:34] == amba_mint and data[34:66] == who}


def with_exits(data, amba_mint, who, out):
    """An AMBA ledger's bytes as the card is shown them: `out` atoms of pool exits to `who` (pool_exits.PoolExits) in its
    deposited. `data` None: no ledger on Solana yet (the recipient's AMBA came from the pool alone)."""
    if not out:
        return data
    if data is None:
        return amba_ledger_bytes(amba_mint, who, out, 0)
    deposited = struct.unpack_from('<Q', data, 66)[0]
    return data[:66] + struct.pack('<Q', deposited + out) + data[74:]


def observe_amba(data, amba_mint, who, received):
    """The card's OBSERVE_AMBA (core_b_bridge_sink.cuh observe_amba), in its order, for TEST stand-ins: (status name,
    figure). `who`: the account's immutable bridge recipient (None: a keyless slot); `received`: the bank's
    amba[account].received."""
    if not any(amba_mint):
        return 'not-configured', 0
    figure = amba_figure(data)
    if figure is None:
        return 'not-a-ledger', 0
    if data[2:34] != amba_mint:
        return 'wrong-mint', 0
    if who is None or data[34:66] != who:
        return 'wrong-recipient', 0
    if figure <= received:
        return 'nothing-new', 0
    return 'ok', figure


def parse_funds_out(request):
    """An owner's FUNDS_OUT (a kind-21 CONTROL, op 7, root, worm id 0; coreb wire.cuh parse_control): dict(chain, market,
    account, nonce, amount, after, destination, signed: its 168 signed bytes). ValueError for anything else."""
    signed = HEADER_BYTES + BODY_BYTES
    if len(request) < signed or request[:32] != AUTH_DOMAIN:
        raise ValueError('not a FUNDS_OUT request')
    kind, market, account = struct.unpack_from('<III', request, 64)
    nonce, session, body_len = struct.unpack_from('<QQI', request, 80)
    body = request[HEADER_BYTES:signed]
    worm_id, amount, after = struct.unpack_from('<QQQ', body, 8)
    if kind != WORM_CONTROL or session or body_len != BODY_BYTES or body[0] != OP_FUNDS_OUT or body[1] != 1 or \
            any(body[2:8]) or worm_id or not amount or after < amount:
        raise ValueError('not a FUNDS_OUT request (kind 21, op 7, root, worm id 0, amount > 0, after >= amount)')
    return dict(chain=request[32:64], market=market, account=account, nonce=nonce, amount=amount, after=after,
                destination=body[32:64], signed=request[:signed])


def amba_release_job(request, piece=None, floor=None):
    """A RELEASE_AMBA job's data: the FUNDS_OUT's signed bytes, a paired root's last SLH_PART (its signed bytes), then
    the optional release floor (core_b_bridge_sink.cuh release_amba)."""
    data = parse_funds_out(request)['signed']
    if piece:
        piece_len = HEADER_BYTES + struct.unpack_from('<I', piece, 96)[0]
        data += piece[:piece_len]
    return data + (release_floor(floor) if floor is not None else b'')


def amba_release(request, program, amba_mint, who, set_version, floor=None):
    """The release the card signs for an applied FUNDS_OUT (release_amba, after its receipt checks): (message, after,
    paid), the AMBA mint in the message, `after` and the amount the request's own (from `floor` up to `after` with a
    floor). ValueError('not-committed') for a floor above after - amount."""
    f = parse_funds_out(request)
    paid = f['amount']
    if floor is not None:
        if floor > f['after'] - f['amount']:
            raise ValueError('not-committed')
        paid = f['after'] - floor
    return (release_message(program, amba_mint, who, f['after'], paid, f['destination'], set_version),
            f['after'], paid)


def job_length(kind, data):
    """A posted job's `length` (the bytes the sink checks): a RELEASE's whole withdraw request (its fact and floor
    follow), a RELEASE_AMBA's FUNDS_OUT signed bytes and a paired root's last piece (its floor follows), else all."""
    if kind == RELEASE:
        return HEADER_BYTES + 64 + 2 + struct.unpack_from('<H', data, HEADER_BYTES + 64)[0]
    if kind == RELEASE_AMBA:
        signed = HEADER_BYTES + BODY_BYTES
        if data[signed:signed + 32] == AUTH_DOMAIN:
            return signed + HEADER_BYTES + struct.unpack_from('<I', data, signed + 96)[0]
        return signed
    return len(data)


def bridge_seed(secret):
    """core_b_bridge_sign.cuh: a validator's bridge (attester) key seed, from its key holder's 32-byte bridge secret
    (v2) or a TEST recipe validator's Falcon private key (v1). TEST tooling only (the stand-in chain, checks): on the
    cards the host never computes it."""
    return sha((ATTESTER_KEY_DOMAIN_V2 if len(secret) == 32 else ATTESTER_KEY_DOMAIN) + bytes(secret))


def ed25519_multi(pairs, message):
    """The native Ed25519 program's data with every (public, signature) over one message, all inside this
    instruction (amoeba_bridge Tally::add accepts several signatures an instruction)."""
    own, n = 0xffff, len(pairs)
    head = 2 + 14 * n
    keys_at = head
    sigs_at = keys_at + 32 * n
    msg_at = sigs_at + 64 * n
    data = bytes([n, 0])
    for i in range(n):
        data += struct.pack('<7H', sigs_at + 64 * i, own, keys_at + 32 * i, own, msg_at, len(message), own)
    return data + b''.join(p for p, _ in pairs) + b''.join(s for _, s in pairs) + message


# ---- Ledger readers: what a validator host reads from its own endpoint --------------------------------------------
def ledger_bytes(mint, who, deposited, released, bump=0):
    """A Ledger account's data (amoeba_bridge state.rs Ledger, borsh: 82 bytes)."""
    return bytes([KIND_LEDGER, bump]) + mint + who + struct.pack('<QQ', deposited, released)


class FakeLedgers:
    """TEST ONLY: the ledgers of bridge.FakeSolana's JSON file, as Ledger bytes (AMBA's: the 98-byte carryover v2
    form, with the staked part a carryover Claim brought in)."""

    def __init__(self, path, asset='USDC'):
        self.path, self.asset = Path(path), asset

    def read(self, recipients=None):
        state = json.loads(self.path.read_text()) if self.path.exists() else {}
        if not state:
            return {}
        mint = bytes.fromhex(state['mints'][self.asset]['mint'])
        wanted = None if recipients is None else {w.hex() for w in recipients}
        if self.asset == 'AMBA':
            return {bytes.fromhex(k): amba_ledger_bytes(mint, bytes.fromhex(k), v['deposited'], v['released'],
                                                        v.get('staked', 0), v.get('unbond_ts', 0))
                    for k, v in state['ledgers'][self.asset].items() if wanted is None or k in wanted}
        return {bytes.fromhex(k): ledger_bytes(mint, bytes.fromhex(k), v['deposited'], v['released'])
                for k, v in state['ledgers'][self.asset].items() if wanted is None or k in wanted}


B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'


def b58encode(raw):
    n = int.from_bytes(raw, 'big')
    out = ''
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return '1' * (len(raw) - len(raw.lstrip(b'\0'))) + out


P = 2 ** 255 - 19
D = -121665 * pow(121666, P - 2, P) % P
BATCH = 100                     # getMultipleAccounts takes at most 100 addresses a call


def on_curve(raw):
    """curve25519-dalek's decompress: y mod p decompresses iff (y^2 - 1)/(d y^2 + 1) is a square."""
    y = (int.from_bytes(raw, 'little') & ((1 << 255) - 1)) % P
    u, v = (y * y - 1) % P, (D * y * y + 1) % P
    x2 = u * pow(v, P - 2, P) % P
    return x2 == 0 or pow(x2, (P - 1) // 2, P) == 1


def find_pda(seeds, program):
    for bump in range(255, -1, -1):
        h = sha(b''.join(seeds) + bytes([bump]) + program + b'ProgramDerivedAddress')
        if not on_curve(h):
            return h
    raise ValueError('no program address')


# Solana JSON-RPC endpoints. A source is `URL`, or `keyfile:PROVIDER:PATH`: the provider's keyed URL with its API key
# read from PATH (a secret: kept in this process's memory only, never written, logged or put on a command line),
# then, for the gateway only (fallback=True), the provider's public fallback, used for a call the keyed endpoint
# answers 429 or 5xx or does not answer. A validator's observer never falls back (RpcLedgers): its observation is
# only as good as its one source, so a source that fails means that observer does not attest this round
# (docs/bridge.md).
PUBLIC_DEVNET_RPC = 'https://api.devnet.solana.com'
PUBLIC_MAINNET_RPC = 'https://api.mainnet-beta.solana.com'
KEYED_RPC = {'helius-devnet': ('https://devnet.helius-rpc.com/?api-key=', PUBLIC_DEVNET_RPC),
             'helius-mainnet': ('https://mainnet.helius-rpc.com/?api-key=', PUBLIC_MAINNET_RPC)}


def rpc_endpoints(spec, fallback=True):
    """The endpoints of an RPC source, in the order they are tried (see KEYED_RPC); fallback=False: its own only."""
    if not spec.startswith('keyfile:'):
        return [spec]
    _, provider, path = spec.split(':', 2)
    if provider not in KEYED_RPC:
        raise ValueError(f'RPC key file: unknown provider {provider!r} (one of {sorted(KEYED_RPC)})')
    key = Path(path).read_text().strip()
    if not key or not all(c.isalnum() or c in '-_' for c in key):
        raise ValueError(f'RPC key file {path}: not an API key')
    base, public = KEYED_RPC[provider]
    return [base + key, public] if fallback else [base + key]


# Second-level labels under which a country code's registrable domain has three labels (example.co.uk). Enough to tell
# RPC providers apart; not a public suffix list.
SHARED_SECOND_LEVEL = {'co', 'com', 'net', 'org', 'ac', 'gov', 'edu'}


def source_provider(spec):
    """Who answers a bridge source (`rpc:URL`, `rpc:keyfile:PROVIDER:PATH`, `rpc-keyfile:PROVIDER:PATH`): the URL
    host's registrable domain (solana-rpc.publicnode.com -> publicnode.com), without reading any key file. Raises
    ValueError for what cannot name a provider: another kind, a URL that is not https, an IP address or a
    one-label host (a forwarder hides who answers)."""
    kind, _, rest = spec.partition(':')
    if kind == 'rpc-keyfile':
        kind, rest = 'rpc', 'keyfile:' + rest
    if kind != 'rpc':
        raise ValueError(f'{spec.partition(":")[0]}: not a Solana RPC source')
    if rest.startswith('keyfile:'):
        provider = rest.split(':', 2)[1]
        if provider not in KEYED_RPC:
            raise ValueError(f'RPC key file: unknown provider {provider!r}')
        rest = KEYED_RPC[provider][0]
    url = urllib.parse.urlsplit(rest)
    host = (url.hostname or '').rstrip('.').lower()
    if url.scheme != 'https':
        raise ValueError(f'{redact(rest)}: not https')
    labels = host.split('.')
    if len(labels) < 2 or labels[-1].isdigit() or ':' in host:
        raise ValueError(f'{redact(rest)}: an IP address or a bare host names no provider')
    keep = 3 if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in SHARED_SECOND_LEVEL else 2
    return '.'.join(labels[-keep:])


def redact(url):
    """An endpoint as it may be shown: its API key (an api-key query value) replaced."""
    head, sep, tail = url.partition('api-key=')
    return head + sep + ('<redacted>' + tail[tail.index('&'):] if '&' in tail else '<redacted>') if sep else url


def rpc_post(urls, body, timeout=30):
    """One JSON-RPC call over the endpoints in order: the next is tried when one answers 429 or 5xx or does not
    answer; the last one's error is raised. Errors never carry a URL."""
    last = None
    for url in urls:
        try:
            request = urllib.request.Request(url, body, {'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise RuntimeError(f'HTTP {error.code}') from None
            last = RuntimeError(f'HTTP {error.code}')
            last.code = error.code
        except (urllib.error.URLError, OSError) as error:
            last = RuntimeError(f'unreachable ({type(error).__name__})')
    raise last


class RpcLedgers:
    """Ledger accounts of one mint, read over JSON-RPC at finalized: only the PDAs ["ledger", mint, recipient] of
    the recipients asked for, in getMultipleAccounts calls of at most 100 addresses (no getProgramAccounts: a public
    endpoint rate-limits it hard). `length`: the bytes kept of each (LEDGER_BYTES, the collateral's; the AMBA reader
    AMBA_LEDGER_BYTES, staked and unbond_ts included: a shorter account is no AMBA ledger)."""

    def __init__(self, spec, program, mint, length=LEDGER_BYTES):
        # Its own endpoint only: no fallback to another provider (rpc_endpoints above).
        self.urls, self.program, self.mint = rpc_endpoints(spec, fallback=False), program, mint
        self.length = length
        self.pdas = {}

    def pda(self, who):
        if who not in self.pdas:
            self.pdas[who] = find_pda([b'ledger', self.mint, who], self.program)
        return self.pdas[who]

    def call(self, method, *params):
        body = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=list(params))).encode()
        for attempt in range(4):
            try:
                answer = rpc_post(self.urls, body)
                if 'error' in answer:
                    raise RuntimeError(f'{method}: {answer["error"]}')
                return answer['result']
            except Exception as error:
                if attempt == 3:
                    raise
                # The public devnet endpoint refuses bursts (429): back off exponentially, with jitter.
                rate_limited = getattr(error, 'code', None) == 429
                time.sleep((2.0 ** (attempt + 2) if rate_limited else 1 + attempt) * (1 + random.random() / 4))

    def read(self, recipients):
        """{recipient: Ledger bytes} for those of `recipients` that have a ledger of this mint."""
        recipients = list(recipients)
        out = {}
        for at in range(0, len(recipients), BATCH):
            batch = recipients[at:at + BATCH]
            rows = self.call('getMultipleAccounts', [b58encode(self.pda(w)) for w in batch],
                             dict(encoding='base64', commitment='finalized'))['value']
            for who, row in zip(batch, rows):
                if not row:
                    continue
                data = base64.b64decode(row['data'][0])
                if len(data) >= self.length and data[0] == KIND_LEDGER and data[2:34] == self.mint and data[34:66] == who:
                    out[who] = data[:self.length]
        return out


def open_ledgers(config, role, asset='USDC'):
    """The reader of validator `role`: its own source (config["sources"][role], else config["source"]). `asset`: USDC,
    the collateral mint (config "mint"), or AMBA (config "ambaMint", with the worm VM: 98-byte ledgers)."""
    spec = (config.get('sources') or [config.get('source')] * 4)[role]
    kind, _, rest = spec.partition(':')
    if kind == 'fake':
        return FakeLedgers(rest, asset)
    mint, length = (config['ambaMint'], AMBA_LEDGER_BYTES) if asset == 'AMBA' else (config['mint'], LEDGER_BYTES)
    if kind == 'rpc':        # rpc:URL, or rpc:keyfile:PROVIDER:PATH (rpc_endpoints)
        return RpcLedgers(rest, bytes.fromhex(config['program']), bytes.fromhex(mint), length)
    if kind == 'rpc-keyfile':  # rpc-keyfile:PROVIDER:PATH, the same as rpc:keyfile:PROVIDER:PATH
        return RpcLedgers('keyfile:' + rest, bytes.fromhex(config['program']), bytes.fromhex(mint), length)
    raise ValueError(f'bridge source {spec}: fake:PATH, rpc:URL or rpc-keyfile:PROVIDER:PATH')


def provider_key(spec):
    """What two sources must not share to count as independent: an RPC source's provider (source_provider), else the
    spec itself (a fake: file is its own provider)."""
    try:
        return source_provider(spec)
    except ValueError:
        return spec


def cross_check_reader(config, role, asset='USDC'):
    """The reader that confirms validator `role`'s observations (config "crossCheck"): the next source after its own
    in the ring (role+1, role+2, role+3) from another provider that opens on this host (a keyfile: source names a
    file on its own validator's host). None when none does: that observer then attests nothing."""
    sources = config.get('sources') or []
    if len(sources) != 4:
        return None
    own = provider_key(sources[role])
    for step in (1, 2, 3):
        other = (role + step) % 4
        if provider_key(sources[other]) == own:
            continue
        try:
            return open_ledgers(config, other, asset)
        except (OSError, ValueError):
            continue
    return None


# ---- the files a validator host and a relayer exchange --------------------------------------------------------
def write_whole(path, value, durable=False):
    draft = path.with_name(path.name + '.tmp')
    with draft.open('w') as stream:
        json.dump(value, stream)
        if durable:
            stream.flush()
            os.fsync(stream.fileno())
    draft.replace(path)
    if durable:
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class Recipients:
    """Which account a recipient (v2) names on one market chain: the account holding that root key. Keys only come
    (a genesis root, or a slot an OPEN gave its key) and never change, so the table only grows. A key two slots hold
    names neither: one Solana Ledger would otherwise be credited to both (an OPEN does not refuse a key another slot
    has; only the key's holder can make one, so it only freezes that holder's own deposits)."""

    def __init__(self, chain_id):
        self.chain_id, self.keys, self.holders, self.accounts, self.of, self.pinned = chain_id, {}, {}, {}, {}, set()
        # Keys waiting to open keyless slots (set_pending): recipient -> (account, key hash), and account -> its
        # recipients, for opening deposits (the module's docstring).
        self.waiting, self.waiting_of = {}, {}

    def _bind(self, account, who):
        self.of[account] = who
        holders = self.holders.setdefault(who, set())
        holders.add(account)
        self.accounts[who] = account if len(holders) == 1 else None

    def add_recipients(self, mapping):
        """Pin immutable 32-byte recipients ({account: bytes32}) for accounts that ran ROOT_CHANGE in earlier terms;
        add(keys) never overwrites a pinned account's recipient."""
        for account, who in (mapping or {}).items():
            if not any(who) or account in self.pinned:
                continue
            self.pinned.add(account)
            self._bind(account, who)

    def add(self, keys):
        """keys: {account: Falcon public key}. A keyless slot's (all zero) bytes are not a key."""
        for account, public in keys.items():
            if account in self.pinned or not any(public) or self.keys.get(account) == public:
                continue
            self.keys[account] = public
            self._bind(account, recipient(self.chain_id, public))

    def get(self, who):
        return self.accounts.get(who)

    def set_pending(self, rows):
        """rows: [(account, position of the pair's first part, Falcon public key)], every complete KEY pair of a
        keyless slot as the card reads them now (BoardHost.refresh_pending; the set is replaced whole). A recipient a
        key of a keyed slot names is not taken (that slot's deposits are its own); of several slots waiting with one
        key, the pair that came first."""
        waiting, waiting_of = {}, {}
        for account, at, public in sorted(rows, key=lambda r: (r[1], r[0])):
            who = recipient(self.chain_id, public)
            if who in self.holders or who in waiting or account in self.of:
                continue
            waiting[who] = (account, sha(public))
            waiting_of.setdefault(account, []).append(who)
        self.waiting, self.waiting_of = waiting, waiting_of

    def opening(self, who):
        """(account, key hash) of the keyless slot a key waiting there names, or None."""
        return self.waiting.get(who)


class Observer:
    """One validator host's Solana observer: every `poll_s`, the ledgers of the chain's mint from its own source;
    each account's Ledger bytes are offered to `post` when its deposited total grew since last offered (the card
    decides whether it is the account's and new). Recipients are named from the genesis roots and from the keys
    OPEN installed since (`add_keys`: the host reads them from its own card, BoardHost.refresh_opened); a poll that
    reads a ledger no key names sets `want_keys`, so a deposit to an account opened in the running term is seen.
    With config "crossCheck" (mainnet: four providers), a ledger whose total grew is read again from another
    provider's source (cross_check_reader) and offered only when both return the same Ledger bytes; otherwise it is
    offered on a later poll, once they agree. One lying provider then cannot get even its own validator to attest.

    With config "ambaMint" (a VM-on market: worm stake from bridged AMBA), the same keyed accounts' AMBA ledgers too,
    each offered to `post_amba` when its worm-stake figure (amba_figure: deposited - staked) grew. `offered` is keyed by
    (asset, account). An offer the card refused (`settled`, from BoardHost) other than nothing-new is offered again by a
    later poll after a back-off: a refusal can be a race (the card's committed state behind the observer's read), and
    one left at its total stayed refused for good."""
    REOFFER_S = (10.0, 600.0)          # a refused offer's back-off: the first, and the most (doubling between)

    def __init__(self, config, role, root_publics, post, poll_s=None, hot=(), hint=None, recipients=None,
                 post_amba=None):
        self.reader = open_ledgers(config, role)
        self.cross = bool(config.get('crossCheck'))
        self.second = cross_check_reader(config, role) if self.cross else None
        # The AMBA ledgers (worm stake), with the worm VM only: config "ambaMint" and a host that takes the jobs.
        amba = bool(config.get('ambaMint')) and post_amba is not None
        self.amba = open_ledgers(config, role, 'AMBA') if amba else None
        self.spot = bool(config.get('spot'))          # a spot market's chain: AMBA opening deposits too
        self.amba_second = cross_check_reader(config, role, 'AMBA') if amba and self.cross else None
        self.exits, self.amba_mint = None, bytes.fromhex(config['ambaMint']) if amba else b''
        if amba and config.get('poolExits'):
            from pool_exits import PoolExits
            self.exits = PoolExits(config['poolExits'], role)
        self.disagreed = 0
        # What one poll reads (one getMultipleAccounts of up to 100 Ledger PDAs, more only when the hot set is
        # larger): the hot accounts (a ledger seen, counters in the opening, a key OPEN installed, the relayer's
        # hint file of accounts that asked to deposit), then the next accounts of a cursor over every keyed one.
        # The hint only orders the reads: a cold account is still read within (accounts / 100) polls.
        self.hot, self.hint, self.cursor = set(hot), hint, 0
        self.recipients = Recipients(bytes.fromhex(config['chainId']))
        self.recipients.add_recipients(recipients)
        self.recipients.add(dict(enumerate(root_publics)))
        self.lock = threading.Lock()
        self.want_keys = False
        self.want_pending = False     # a hinted slot is keyless: ask the card for the keys waiting there
        self.post, self.post_amba, self.poll_s = post, post_amba, float(poll_s or config.get('pollS', 2.0))
        # (asset, account) -> the total last offered; the total the card last signed; a refused offer's back-off
        # (seconds) and the time before which it is not offered again.
        self.offered, self.signed, self.backoff, self.wait_until = {}, {}, {}, {}
        self.stop = threading.Event()
        self.errors, self.reads, self.last_error = 0, 0, None
        self.thread = threading.Thread(target=self.run, daemon=True, name=f'bridge-observer-{role}')

    def start(self):
        self.thread.start()
        return self

    def add_keys(self, keys):
        with self.lock:
            self.recipients.add(keys)
            self.hot |= set(keys)

    def set_pending(self, rows):
        """The keys waiting in keyless slots, as the card reads them (Recipients.set_pending)."""
        with self.lock:
            self.recipients.set_pending(rows)

    def offered_accounts(self):
        # (asset, account) keys; a bare account too (a TEST stand-in marks reads that way: fake_chain.py)
        with self.lock:
            return {k[1] if isinstance(k, tuple) else k for k in self.offered}

    def watch(self):
        hot = set(self.hot) | self.offered_accounts()
        if self.hint is not None:
            try:
                hot |= set(json.loads(Path(self.hint).read_text()))
            except (OSError, ValueError):
                pass
        with self.lock:
            keyed = sorted(self.recipients.of)
            of = dict(self.recipients.of)
            waiting = {a: list(w) for a, w in self.recipients.waiting_of.items()}
        if any(a not in of for a in hot):
            self.want_keys = True             # a hinted account opened in this term: ask the card for its key
            self.want_pending = True          # or it is keyless: the keys waiting to open it
        opening = [who for a in sorted(hot) if a not in of for who in waiting.get(a, ())]
        out = [a for a in sorted(hot) if a in of]
        room = (-len(out)) % BATCH if out else BATCH
        if keyed and room:
            cold = [a for a in keyed if a not in hot]
            for i in range(min(room, len(cold))):
                out.append(cold[(self.cursor + i) % len(cold)])
            self.cursor = (self.cursor + room) % max(1, len(cold))
        return [of[a] for a in out] + opening

    def fresh(self, key, total):
        """Whether `total` is to be offered for (asset, account) `key` now: above the last offer, and no refusal's
        back-off running."""
        with self.lock:
            return total > self.offered.get(key, 0) and time.monotonic() >= self.wait_until.get(key, 0.0)

    def agreed(self, grew, second, length):
        """crossCheck: the grown ledgers another provider's source returns the same `length` bytes of."""
        if not grew or not self.cross:
            return grew
        if second is None:
            raise RuntimeError('crossCheck: no other provider\'s source opens on this host; nothing attested')
        other = second.read(list(grew))      # raises when that source fails: nothing offered this round
        # (an opening deposit's job carries the key hash after the ledger: the ledger's own bytes are compared)
        agreed = {who: v for who, v in grew.items() if other.get(who, b'')[:length] == v[1][:length]}
        self.disagreed += len(grew) - len(agreed)
        return agreed

    def once(self):
        unknown, grew = False, {}
        targets = self.watch()
        for who, data in self.reader.read(targets).items():
            with self.lock:
                account = self.recipients.get(who)
                opening = self.recipients.opening(who) if account is None else None
            if opening is not None:
                # An opening deposit: the slot's job names the key (core_b_bridge_sink.cuh observe).
                account, key_hash = opening
                data = data[:LEDGER_BYTES] + key_hash
            elif account is None:
                unknown = True
                continue
            deposited = struct.unpack_from('<Q', data, 66)[0]
            if self.fresh(('USDC', account), deposited):
                grew[who] = (account, data, deposited)
        if unknown:
            self.want_keys = True
        for account, data, deposited in self.agreed(grew, self.second, LEDGER_BYTES).values():
            with self.lock:
                self.offered[('USDC', account)] = deposited
            self.post(account, data)
        if self.amba is not None:
            self.once_amba(targets)

    def once_amba(self, targets):
        """The AMBA ledgers of the keyed accounts this poll reads (no opening form on a VM-on bank: AMBA funds a keyed
        owner). On a spot market's chain (config "spot") also those of the keys waiting in keyless slots, each posted
        with the key's hash after the ledger (an AMBA opening deposit; the sink checks the pair as it checks kind 12's).
        A ledger whose staked is above deposited has no figure and is not offered (the card refuses it NOT_A_LEDGER)."""
        with self.lock:
            named = {who: self.recipients.get(who) for who in targets}
            if self.spot:
                named.update({who: self.recipients.opening(who) for who, a in list(named.items()) if a is None})
        wanted = [who for who, account in named.items() if account is not None]
        out = {}
        if self.exits is not None:
            try:
                out = self.exits.totals(self.claimed)
            except (OSError, ValueError, KeyError, RuntimeError) as error:
                # The pool's files not readable now: no exit counts this poll, and Solana's deposits go on.
                self.errors += 1
                self.last_error = f'pool exits: {type(error).__name__}: {str(error)[:200]}'
        read = {who: data[:AMBA_LEDGER_BYTES] for who, data in (self.amba.read(wanted) if wanted else {}).items()}
        grew = {}
        for who in wanted:
            shown = with_exits(read.get(who), self.amba_mint, who, out.get(who, 0))
            figure = amba_figure(shown) if shown is not None else None
            account, key_hash = named[who] if isinstance(named[who], tuple) else (named[who], b'')
            if figure is not None and self.fresh(('AMBA', account), figure):
                # (compared as Solana holds it; no ledger at all compares as none)
                grew[who] = (account, read.get(who, b''), figure, shown + key_hash)
        for account, _, figure, shown in self.agreed(grew, self.amba_second, AMBA_LEDGER_BYTES).values():
            with self.lock:
                self.offered[('AMBA', account)] = figure
            self.post_amba(account, shown)

    def claimed(self, ids):
        """Pool id -> the deposited of its AMBA ledger: what its owner brought into the credit pool, from this
        validator's own source (crossCheck: only where another provider's returns the same bytes)."""
        read = {who: data[:AMBA_LEDGER_BYTES] for who, data in self.amba.read(ids).items()}
        if self.cross:
            if self.amba_second is None:
                raise RuntimeError('crossCheck: no other provider\'s source opens on this host; nothing attested')
            other = self.amba_second.read(ids)
            read = {who: data for who, data in read.items() if other.get(who, b'')[:AMBA_LEDGER_BYTES] == data}
        return amba_claimed(read, self.amba_mint)

    def settled(self, asset, account, total, refused=None):
        """The card's answer to the offer of `total` for (asset, account) (BoardHost.advance): signed (refused None), or
        refused with its status name. A refusal other than nothing-new (the chain holds that total already: nothing to
        offer until the ledger grows) puts the offer back to the last signed total, so a later poll offers it again
        after a back-off (REOFFER_S, doubling; a signature resets it)."""
        key = (asset, account)
        with self.lock:
            if refused is None:
                self.signed[key] = max(self.signed.get(key, 0), total)
                self.backoff.pop(key, None)
                self.wait_until.pop(key, None)
                return
            if refused == 'nothing-new' or self.offered.get(key) != total:
                return
            self.offered[key] = self.signed.get(key, 0)
            delay = min(self.REOFFER_S[1], 2 * self.backoff[key]) if key in self.backoff else self.REOFFER_S[0]
            self.backoff[key] = delay
            self.wait_until[key] = time.monotonic() + delay

    def run(self):
        while not self.stop.is_set():
            try:
                self.once()
                self.reads += 1
            except Exception as error:
                self.errors += 1
                self.last_error = f'{type(error).__name__}: {str(error)[:200]}'
            self.stop.wait(self.poll_s)


def root_publics_from_authority(authority, roots):
    """The genesis roots' Falcon public keys (runtime/genesis.cuh genesis_base, fixture.canonical: domain,
    version words, network, the market count (u32 at 72) and the markets, then the roots, 897 bytes each)."""
    at = 76 + 4 * struct.unpack_from('<I', authority, 72)[0]
    return [authority[at + i * 897:at + (i + 1) * 897] for i in range(roots)]


# ---- the driver's side: the mapped board between this host and its two card modules --------------------------
# MESSAGE_BYTES holds the 200-byte transfer observation (the shared-USDC spec, section 10), rounded to 208.
SLOTS, FACT_SLOTS, DATA_BYTES, MESSAGE_BYTES, CONFIG_BYTES, FACT_BYTES = 16, 4, 1152, 208, 96, 128
# With the worm VM the sink's config is 128 bytes, the AMBA mint last (core_b_bridge_board.cuh): the host always passes
# 128 (zero: no AMBA mint), an off build reads its 96.
CONFIG_BYTES_VM = 128
FALCON_PUBLIC = 897
OPENED_WORDS = 1 + (FALCON_PUBLIC + 7) // 8       # core_b_live_sink.cu: an opened slot's account and key
PENDING_WORDS = 2 + (FALCON_PUBLIC + 7) // 8      # core_b_bridge_sink.cuh tc_live_sink_bridge_pending: + position
PENDING_KEYS = 4096                                # auth.cuh TC_PENDING_KEYS: the most the card can list
OPENED_PENDING = 2 ** 64 - 2                       # the host's mark: the card has not answered yet
FREE, POSTED, CHECKED, SIGNED, REFUSED = range(5)
OBSERVE, RELEASE, FACT, TRANSFER_FACT, OBSERVE_TRANSFER = range(1, 6)
OBSERVE_AMBA, RELEASE_AMBA = 6, 7                  # TC_WORM_VM (core_b_bridge_board.cuh Kind)
KIND_NAMES = {OBSERVE: 'observe', OBSERVE_AMBA: 'observe-amba', RELEASE_AMBA: 'release-amba'}   # else 'release'
WITHDRAW_FACT_BYTES, TRANSFER_FACT_BYTES, MAX_SIGNED_FACT_BYTES = 128, 184, 248
OBSERVATION_BYTES = 200                            # bridge_chain.cuh observation: the 192 as before, then T at 192
# core_b_bridge_board.cuh sizeof(Verdict) under TC_MARKET_TRANSFER: 16 + MESSAGE_BYTES + 16 + MAX_SIGNED_FACT_BYTES,
# padded to 16 (the stride the sink reports with the board ABI v3).
VERDICT_BYTES = 16 + MESSAGE_BYTES + 16 + MAX_SIGNED_FACT_BYTES
VERDICT_BYTES += (-VERDICT_BYTES) % 16
JOB_BYTES = 16 + 16 + DATA_BYTES + 32 + MESSAGE_BYTES + 8 + 16 + 64 + 32 + 8
JOB_BYTES += (-JOB_BYTES) % 16
BOARD_BYTES = 16 + SLOTS * JOB_BYTES
OFF = dict(state=0, kind=4, account=8, length=12, position=16, set_version=24, data=32,
           destination=32 + DATA_BYTES, message=64 + DATA_BYTES, message_length=64 + DATA_BYTES + MESSAGE_BYTES,
           purpose=68 + DATA_BYTES + MESSAGE_BYTES, total=72 + DATA_BYTES + MESSAGE_BYTES,
           amount=80 + DATA_BYTES + MESSAGE_BYTES, signature=88 + DATA_BYTES + MESSAGE_BYTES,
           signer_key=152 + DATA_BYTES + MESSAGE_BYTES, signer=184 + DATA_BYTES + MESSAGE_BYTES,
           status=188 + DATA_BYTES + MESSAGE_BYTES)


class BoardHost:
    """In a validator's driver process (cb_live_term_gpu.Live): the mapped board, the sink and ordering halves
    attached, the observer, and the files. advance() posts, launches and collects; it never builds a message."""

    def __init__(self, live, args, directory, config):
        import ctypes
        self.ctypes = ctypes
        self.live, self.role = live, args.role
        self.dir = Path(directory) / f'v{args.role}'
        self.dir.mkdir(parents=True, exist_ok=True)
        gpu = live.source
        alloc = gpu.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        device_address = gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p,
                                 ctypes.c_uint)
        self.host = ctypes.c_void_p()
        alloc(ctypes.byref(self.host), BOARD_BYTES, 2)       # CU_MEMHOSTALLOC_DEVICEMAP
        ctypes.memset(self.host, 0, BOARD_BYTES)
        self.mapped = ctypes.c_uint64()
        device_address(ctypes.byref(self.mapped), self.host, 0)
        self.view = (ctypes.c_ubyte * BOARD_BYTES).from_address(self.host.value)
        self.transfer = 'marketTransfer' in live.bodies.manifest
        self.term_genesis = bytes.fromhex(live.bodies.manifest['genesis'])
        self.nodisk = os.environ.get('TC_TERM_NODISK') == '1'
        struct.pack_into('<II', self.view, 0, 3 if self.transfer else 2, SLOTS)
        U64 = ctypes.c_uint64
        board = U64(self.mapped.value)
        cfg = bytes.fromhex(config['chainId']) + bytes.fromhex(config['program']) + bytes.fromhex(config['mint'])
        # The AMBA mint (a VM-on market's: worm stake from bridged AMBA), else zero (the AMBA jobs NOT_CONFIGURED).
        cfg += bytes.fromhex(config['ambaMint']) if config.get('ambaMint') else bytes(32)
        cfg_ptr = gpu.alloc(CONFIG_BYTES_VM)
        gpu.write(cfg_ptr, ctypes.c_char_p(cfg), CONFIG_BYTES_VM)
        board_extent = (U64(BOARD_BYTES),) if self.transfer else ()
        live.sink.run('tc_live_sink_bridge_config', board, cfg_ptr, live.results, *board_extent)
        attach = ()
        configured, size, hot, verdicts = live.words(4)
        if self.transfer:
            version, stride, registry = live.words(7)[4:]
            if version != 3 or stride != VERDICT_BYTES or not registry:
                raise RuntimeError('invalid transfer bridge ABI')
            attach = (U64(registry), U64(BOARD_BYTES))
        gpu.free(cfg_ptr)
        if configured != 1 or size != BOARD_BYTES or hot != 4 or not verdicts:
            raise RuntimeError(f'the sink refused the bridge board ({configured}, {size} bytes, {hot} hot keys)')
        key, size = None, 0
        if args.role < 4:
            # The bridge key's secret, for the card only (validator_keys.load_secret): the key holder's bridge secret,
            # or a TEST recipe validator's key file. The host copy is erased once it is on the card.
            from validator_keys import load_secret
            with load_secret(args.funded_corpus, args.funded_keys, args.role, 'bridge') as secret:
                size = secret.size
                key = gpu.alloc(size)
                gpu.write(key, secret.pointer(), size)
        out = gpu.alloc(68)
        # The sink's verdicts reach the ordering module through device memory (the sink module's own global), never
        # through this mapped board (core_b_bridge_board.cuh).
        gpu.run('tc_term_bridge_attach', board, key if key is not None else U64(0), ctypes.c_uint32(size),
                U64(verdicts), out, *attach)
        result = (ctypes.c_ubyte * 68)()
        gpu.read(result, out, 68)
        gpu.free(out)
        if key is not None:
            gpu.clear(key, 0, size)
            gpu.free(key)
        if bytes(result[:4]) != bytes(4):
            raise RuntimeError('the ordering module refused the bridge board')
        self.bridge_public, self.hot_public = bytes(result[4:36]), bytes(result[36:68])
        write_whole(self.dir / 'keys.json', dict(role=args.role, bridge=self.bridge_public.hex(), hot=self.hot_public.hex()))
        self.slots = {}              # slot -> job name
        self.queue = []              # (name, kind, account, data, position, set_version, destination)
        self.lock = threading.Lock()
        self.seen = set()
        self.transfer_inputs = {}
        self.transfer_signed = set()
        self.held = set()   # (dest, seq) of facts waiting for a checkpoint (covered)
        self.counts = dict(posted=0, signed=0, refused=0, sink_turns=0, facts=0)
        self.observing = {}          # an observation job's name -> (asset, account, total offered): Observer.settled
        self.last_scan = self.last_turn = 0.0
        # The withdraw facts this validator signed, kept across terms (TC_BRIDGE_FACTS: the market's own folder).
        self.facts = Path(os.environ.get('TC_BRIDGE_FACTS') or self.dir) / f'v{args.role}'
        self.facts.mkdir(parents=True, exist_ok=True)
        self.journal = self.recovery = self.worker = self.turn = None
        if self.transfer and args.role < 4:
            from transfer_journal import JournalReader, FactRecovery
            self.journal = JournalReader(self, alloc, device_address)
            self.recovery = FactRecovery(self.journal, cfg[:32])
            from concurrent.futures import ThreadPoolExecutor
            self.worker = ThreadPoolExecutor(1, thread_name_prefix='transfer-board',
                                             initializer=gpu.api('cuCtxSetCurrent', ctypes.c_void_p),
                                             initargs=(gpu.context,))
        if getattr(gpu, 'endpoint_cleanup', None) is not None and self.worker:
            # A failure during setup or export can bypass BoardHost.close().
            gpu.endpoint_cleanup.callback(self.journal.executor.shutdown)
            gpu.endpoint_cleanup.callback(self.worker.shutdown)
        self.board_arg = board
        self.null = U64(0)
        root_publics = root_publics_from_authority((args.funded_corpus / 'authority.bin').read_bytes(),
                                                   len(live.bodies.manifest['collateral']))
        # The keys OPEN installed in this term, read from this card (tc_live_sink_bridge_opened) into mapped
        # memory when the observer asks: [K, then K slots of OPENED_WORDS words].
        self.opened_capacity, self.opened_buffer, self.opened_known, self.opened_pending = 0, None, 0, None
        self.opened_outgrown = []
        # The keys waiting to open keyless slots (tc_live_sink_bridge_pending), read whole when the observer asks.
        self.pending_buffer, self.pending_words, self.pending_args, self.pending_reading = None, None, None, False
        m = live.bodies.manifest
        hot = {a for a, (r, s) in enumerate(zip(m.get('received') or [], m.get('sent') or [])) if r or s}
        carried_recipients = {int(a): bytes.fromhex(r) for a, r in (m.get('bridge_recipients') or {}).items()}
        self.observer = Observer(config, args.role, root_publics, self.observed, hot=hot,
                                 hint=Path(directory) / 'watch.json', recipients=carried_recipients,
                                 post_amba=self.observed_amba).start() if args.role < 4 else None
        if getattr(gpu, 'endpoint_cleanup', None) is not None and self.observer:
            gpu.endpoint_cleanup.callback(self.observer.thread.join)
            gpu.endpoint_cleanup.callback(self.observer.stop.set)

    def observed(self, account, data):
        total = struct.unpack_from('<Q', data, 66)[0]
        name = f'obs-{account}-{total}'
        with self.lock:
            self.observing[name] = ('USDC', account, total)
            self.queue.append((name, OBSERVE, account, data, 0, 0, bytes(32)))

    def observed_amba(self, account, data):
        """An AMBA ledger whose worm-stake figure grew (Observer.once_amba): an OBSERVE_AMBA job, its reply
        `signed-amba-obs-<account>-<figure>.json`. A spot market's opening deposit carries the key hash after the 98
        ledger bytes."""
        figure = amba_figure(data[:AMBA_LEDGER_BYTES])
        name = f'amba-obs-{account}-{figure}'
        with self.lock:
            self.observing[name] = ('AMBA', account, figure)
            self.queue.append((name, OBSERVE_AMBA, account, data, 0, 0, bytes(32)))

    def scan(self):
        if self.transfer:
            for path in sorted(self.dir.glob('xfer-*.json')):
                name = path.stem
                reply = self.dir / f'signed-{name}.json'
                if name in self.seen and name not in self.transfer_signed:
                    continue  # the board owns this job
                try:
                    stat = path.stat()
                    stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
                    if name in self.transfer_signed and self.transfer_inputs[name][0] == stamp and reply.is_file():
                        continue
                    data = bytes.fromhex(json.loads(path.read_text())['signedFact'])
                    fixed(data, MAX_SIGNED_FACT_BYTES)
                    src, _, _, _, _, account, seq, _, _, _, _ = parse_transfer_fact(data[:TRANSFER_FACT_BYTES])
                    digest = sha(data)
                    if (name != f'xfer-{src.hex()}-{seq}' or
                            (name in self.transfer_signed and self.transfer_inputs[name][1] != digest)):
                        raise ValueError('conflicting transfer job')
                except (TypeError, ValueError, KeyError, OSError, struct.error):
                    write_whole(reply, dict(refused='bad-fact'), durable=True)
                    continue
                self.transfer_inputs[name] = (stamp, digest)
                self.transfer_signed.discard(name)
                self.seen.add(name)
                with self.lock:
                    self.queue.append((name, OBSERVE_TRANSFER, account, data, 0, 0, bytes(32)))
        for path in sorted(self.dir.glob('release-*.json')):
            name = path.stem[len('release-'):]
            if name in self.seen:
                continue
            self.seen.add(name)
            try:
                job = json.loads(path.read_text())
                request = bytes.fromhex(job['request'])
                account = struct.unpack_from('<I', request, 72)[0]
                # This validator's own fact of the withdraw, when it has one: the release is then signed from it.
                fact = self.facts / f'fact-{request_id(request).hex()}.json'
                data = request
                if fact.exists():
                    f = json.loads(fact.read_text())
                    data = request + bytes.fromhex(f['message']) + bytes.fromhex(f['signature'])
                if job.get('releasedFloor') is not None:
                    data += release_floor(int(job['releasedFloor']))
                with self.lock:
                    self.queue.append((f'rel-{name}', RELEASE, account, data, int(job['position']),
                                       int(job['setVersion']), bytes.fromhex(job['destination'])))
            except (ValueError, KeyError, OSError, struct.error):
                write_whole(self.dir / f'signed-rel-{name}.json', dict(refused='bad-job'))
        # An applied FUNDS_OUT's AMBA release (the module's docstring): no fact, its `after` is the request's own.
        for path in sorted(self.dir.glob('amba-release-*.json')):
            name = path.stem[len('amba-release-'):]
            if f'amba-{name}' in self.seen:
                continue
            self.seen.add(f'amba-{name}')
            try:
                job = json.loads(path.read_text())
                request = bytes.fromhex(job['request'])
                f = parse_funds_out(request)
                data = amba_release_job(request, bytes.fromhex(job['piece']) if job.get('piece') else None,
                                        int(job['releasedFloor']) if job.get('releasedFloor') is not None else None)
                with self.lock:
                    self.queue.append((f'amba-rel-{name}', RELEASE_AMBA, f['account'], data, int(job['position']),
                                       int(job['setVersion']), bytes.fromhex(job['destination'])))
            except (ValueError, KeyError, OSError, struct.error):
                write_whole(self.dir / f'signed-amba-rel-{name}.json', dict(refused='bad-job'))

    def poll(self, sink_stream):
        if self.worker is None:
            self.advance(sink_stream)
            return
        # Coalesce notifications while the board worker verifies or fsyncs evidence.
        # It enqueues the two device turns on the sink stream between whole execution kernels.
        if self.turn is not None:
            if not self.turn.done():
                return
            try:
                self.turn.result()
            except OSError as error:
                self.journal.error = str(error)
        self.turn = self.worker.submit(self.advance, sink_stream)

    def advance(self, sink_stream, owner_stream=None):
        """Post queued jobs into free slots, launch the sink's turn (on its execution stream) and the ordering
        module's (on `owner_stream`, else the sink stream: the same context), collect finished slots."""
        now = time.monotonic()
        scan = now - self.last_scan > 0.1
        if self.journal:
            self.journal.advance(sink_stream, scan)
        if scan:
            self.last_scan = now
            self.scan()
            if self.observer and int(now) % 5 == 0:   # what the observer saw, for the operator (status only)
                write_whole(self.dir / 'observer.json', dict(reads=self.observer.reads, errors=self.observer.errors,
                                                             last_error=self.observer.last_error,
                                                             offered=len(self.observer.offered), counts=self.counts))
        v = self.view
        posted = False
        collected = self.collect_facts()
        recovered = self.recovery and self.recovery.advance(sink_stream, scan)
        for s in range(SLOTS - FACT_SLOTS):
            base = 16 + s * JOB_BYTES
            state = struct.unpack_from('<I', v, base)[0]
            if state in (SIGNED, REFUSED) and s in self.slots:
                name = self.slots[s]
                if state == SIGNED:
                    get = lambda k, n: bytes(v[base + OFF[k]:base + OFF[k] + n])  # noqa: E731
                    length = struct.unpack_from('<I', v, base + OFF['message_length'])[0]
                    out = dict(kind=KIND_NAMES.get(struct.unpack_from('<I', v, base + OFF['kind'])[0], 'release'),
                               account=struct.unpack_from('<I', v, base + OFF['account'])[0],
                               total=struct.unpack_from('<Q', v, base + OFF['total'])[0],
                               amount=struct.unpack_from('<Q', v, base + OFF['amount'])[0],
                               signer=struct.unpack_from('<I', v, base + OFF['signer'])[0],
                               key=get('signer_key', 32).hex(), signature=get('signature', 64).hex(),
                               message=get('message', length).hex())
                else:
                    status = struct.unpack_from('<I', v, base + OFF['status'])[0]
                    out = dict(refused=STATUS[status] if status < len(STATUS) else status)
                observing = getattr(self, 'observing', {}).pop(name, None)
                if observing is not None and self.observer is not None:
                    # Signed, or refused: a refusal other than nothing-new is offered again later (Observer.settled).
                    self.observer.settled(*observing, None if state == SIGNED else out['refused'])
                if name.startswith('xfer-') and state == SIGNED:
                    out = {k: out[k] for k in ('signer', 'key', 'message', 'signature')}
                    out['termGenesis'] = self.live.bodies.manifest['genesis']
                try:
                    write_whole(self.dir / f'signed-{name}.json', out, durable=name.startswith('xfer-'))
                except OSError:
                    if not name.startswith('xfer-'):
                        raise
                    continue  # retry the same completed slot next turn
                if name.startswith('xfer-'):
                    if state == SIGNED:
                        self.transfer_signed.add(name)
                    else:
                        self.seen.discard(name)
                self.counts['signed' if state == SIGNED else 'refused'] += 1
                del self.slots[s]
                struct.pack_into('<I', v, base, FREE)
                state = FREE
            if state == FREE and s not in self.slots:
                with self.lock:
                    job = self.queue.pop(0) if self.queue else None
                if job is None:
                    continue
                name, kind, account, data, position, set_version, destination = job
                length = job_length(kind, data)
                if len(data) > DATA_BYTES:
                    write_whole(self.dir / f'signed-{name}.json', dict(refused='bad-job'))
                    continue
                struct.pack_into('<IIIIQQ', v, base, FREE, kind, account, length, position, set_version)
                v[base + OFF['data']:base + OFF['data'] + DATA_BYTES] = data.ljust(DATA_BYTES, b'\0')
                v[base + OFF['destination']:base + OFF['destination'] + 32] = destination
                struct.pack_into('<I', v, base, POSTED)       # last: the card reads the state first
                self.slots[s] = name
                self.counts['posted'] += 1
                posted = True
        # A turn whenever a job waits or facts came out (more may wait in the sink's queue), else every 20 ms: the sink
        # queues the withdraws committed since its last turn and writes their facts as slots free up.
        published = self.journal and self.journal.published()
        if self.slots or posted or collected or published or recovered or now - self.last_turn > 0.02:
            self.last_turn = now
            live = self.live
            live.sink.launch_async(sink_stream, 'tc_live_sink_bridge_turn', self.null, self.ctypes.c_uint32(0))
            self.counts['sink_turns'] += 1
            live.source.launch_async(owner_stream if owner_stream is not None else sink_stream, 'tc_term_bridge_turn')
        self.refresh_opened(sink_stream)
        self.refresh_pending(sink_stream)

    def opened_alloc(self, capacity):
        ctypes = self.ctypes
        gpu = self.live.source
        # An outgrown buffer is kept, not freed: cuMemFreeHost would wait for the card's persistent kernels.
        self.opened_outgrown.append(self.opened_buffer)
        host = ctypes.c_void_p()
        gpu.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)(
            ctypes.byref(host), 8 * (1 + capacity * OPENED_WORDS), 2)       # CU_MEMHOSTALLOC_DEVICEMAP
        mapped = ctypes.c_uint64()
        gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)(
            ctypes.byref(mapped), host, 0)
        self.opened_buffer, self.opened_capacity = host, capacity
        self.opened_words = (ctypes.c_uint64 * (1 + capacity * OPENED_WORDS)).from_address(host.value)
        self.opened_mapped = ctypes.c_uint64(mapped.value)

    def refresh_opened(self, sink_stream):
        """The observer read a ledger no key it holds names: ask this card for the slots opened in this term
        (on the sink's execution stream, between turns, as the board's checks), and give the observer the new keys
        once the card wrote them. The card checks every observation against its own keys whatever the host maps."""
        if self.observer is None:
            return
        U64 = self.ctypes.c_uint64
        if self.opened_pending is not None:
            count = self.opened_words[0]
            if count == OPENED_PENDING:
                return
            self.opened_pending = None
            if count == 2 ** 64 - 1:
                return                                        # no committed state yet: asked again on a later poll
            if count > self.opened_capacity:
                self.opened_alloc(max(2 * self.opened_capacity, count + 64))
                self.observer.want_keys = True
                return
            if count != self.opened_known:
                keys = {}
                for i in range(count):
                    row = self.opened_words[1 + i * OPENED_WORDS:1 + (i + 1) * OPENED_WORDS]
                    keys[int(row[0])] = struct.pack(f'<{OPENED_WORDS - 1}Q', *row[1:])[:FALCON_PUBLIC]
                self.observer.add_keys(keys)
                self.opened_known = count
                self.counts['opened'] = count
            return
        if not self.observer.want_keys:
            return
        self.observer.want_keys = False
        if self.opened_buffer is None:
            self.opened_alloc(64)
        self.opened_words[0] = OPENED_PENDING
        self.opened_args = (self.opened_mapped, U64(self.opened_capacity), U64(self.opened_known))
        self.live.sink.launch_async(sink_stream, 'tc_live_sink_bridge_opened', *self.opened_args, threads=256)
        self.opened_pending = True
        self.counts['opened_reads'] = self.counts.get('opened_reads', 0) + 1

    def covered(self, record):
        """Whether a committed OUT record (transfer_journal, 256 bytes) may leave this validator as a signed fact.
        No disk on the voting path (TC_TERM_NODISK): a whole-box power loss takes
        every validator's memory and the chain reopens from the newest certified checkpoint, so a debit after it would
        be undone. A destination credits only on three source validators' facts, so each validator publishes a debit
        only once one of its own written, certified checkpoints holds it (Checkpointer.covered: the requests before
        that position, inclusive): a recovered chain then always holds every debit a destination could have credited. The wait
        is one checkpoint interval (TC_TERM_CHECKPOINT_S, 1 s in production) and is off the ordering, voting and order
        path. A record of an earlier term is held by that term's end, which this term opened from. With no checkpoints
        the no-disk profile publishes none in its own term (the next term's recovery does); with the durable
        body-before-vote profile and no checkpoints nothing can reopen earlier, and the fact goes at once."""
        if bytes(record[:32]) != self.term_genesis:
            return True
        live = self.live
        checkpoints = getattr(live, 'checkpointer', None) or getattr(live, 'checkpoint_closed', None)
        if checkpoints is None:
            return not self.nodisk
        # Positions count from 1 and a checkpoint at position P holds request P (Checkpointer.covered).
        return struct.unpack_from('<Q', record, 32)[0] <= checkpoints.covered

    def collect_transfer(self, base):
        v = self.view
        message = bytes(v[base+OFF['message']:base+OFF['message']+TRANSFER_FACT_BYTES])
        src, dest, _, _, _, _, seq, _, _, rid, _ = parse_transfer_fact(message)
        position = struct.unpack_from('<Q', v, base+OFF['position'])[0]
        signature = bytes(v[base+OFF['signature']:base+OFF['signature']+64])
        verify_signed_fact(message + signature, self.bridge_public)
        record = dict(sourceChain=src.hex(), destChain=dest.hex(), seq=str(seq), requestId=rid.hex(),
                      position=str(position), message=message.hex(), signature=signature.hex(), key=self.bridge_public.hex())
        path = self.facts / f'xfer-{dest.hex()}-{seq}.json'
        existing = path.is_file()
        journal = (self.journal.store.lane(src, dest, seq, seq) if existing else
                   self.journal.store.positioned(src, dest, seq))
        if not journal:
            return False  # the journal commit is still pending
        if journal[72:256] != message or position != struct.unpack_from('<Q', journal, 32)[0]:
            raise ValueError('transfer fact disagrees with its committed range')
        if not existing and not self.covered(journal):
            self.held.add((dest, seq))
            return False  # held in its slot until a certified checkpoint holds the debit (covered)
        if (dest, seq) in self.held:
            self.held.discard((dest, seq))
            self.counts['held'] = self.counts.get('held', 0) + 1
        store_transfer_fact(path, record)  # checks the whole record if a replay and the live slot coincide
        self.journal.store.mark_published(src,dest,seq)
        self.recovery.ready = True
        self.counts['facts'] += int(not existing)
        return True

    def refresh_pending(self, sink_stream):
        """The observer has a hinted slot with no key: ask this card for every key waiting in a keyless slot (both KEY
        parts pending; tc_live_sink_bridge_pending, on the sink's execution stream between turns), and give the
        observer the whole set once the card wrote it (opening deposits; Recipients.set_pending). The card checks an
        opening deposit's job against its own pending keys whatever the host maps."""
        if self.observer is None:
            return
        ctypes, U64 = self.ctypes, self.ctypes.c_uint64
        if self.pending_reading:
            count = self.pending_words[0]
            if count == OPENED_PENDING:
                return
            self.pending_reading = False
            if count == 2 ** 64 - 1:
                return                                        # no committed state yet: asked again on a later poll
            rows = []
            for i in range(min(count, PENDING_KEYS)):
                row = self.pending_words[1 + i * PENDING_WORDS:1 + (i + 1) * PENDING_WORDS]
                rows.append((int(row[0]), int(row[1]), struct.pack(f'<{PENDING_WORDS - 2}Q', *row[2:])[:FALCON_PUBLIC]))
            self.observer.set_pending(rows)
            self.counts['pending'] = count
            return
        if not self.observer.want_pending:
            return
        self.observer.want_pending = False
        if self.pending_buffer is None:
            gpu = self.live.source
            host = ctypes.c_void_p()
            gpu.api('cuMemHostAlloc', ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)(
                ctypes.byref(host), 8 * (1 + PENDING_KEYS * PENDING_WORDS), 2)       # CU_MEMHOSTALLOC_DEVICEMAP
            mapped = ctypes.c_uint64()
            gpu.api('cuMemHostGetDevicePointer_v2', ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)(
                ctypes.byref(mapped), host, 0)
            self.pending_buffer = host
            self.pending_words = (ctypes.c_uint64 * (1 + PENDING_KEYS * PENDING_WORDS)).from_address(host.value)
            self.pending_args = (U64(mapped.value), U64(PENDING_KEYS))
        self.pending_words[0] = OPENED_PENDING
        self.live.sink.launch_async(sink_stream, 'tc_live_sink_bridge_pending', *self.pending_args, threads=256)
        self.pending_reading = True
        self.counts['pending_reads'] = self.counts.get('pending_reads', 0) + 1

    def collect_facts(self):
        """Signed withdraw facts out of the sink's slots into this validator's fact folder (kept across terms).
        Returns how many slots it emptied."""
        v = self.view
        emptied = 0
        for s in range(SLOTS - FACT_SLOTS, SLOTS):
            base = 16 + s * JOB_BYTES
            state = struct.unpack_from('<I', v, base)[0]
            if state not in (SIGNED, REFUSED):
                continue
            if state == SIGNED:
                if self.transfer and struct.unpack_from('<I', v, base+OFF['kind'])[0] == TRANSFER_FACT:
                    from cryptography.exceptions import InvalidSignature
                    import sqlite3
                    try:
                        if not self.collect_transfer(base):
                            continue
                    except (OSError, sqlite3.Error) as error:
                        self.journal.error = str(error)
                        continue  # retry publication from this slot
                    except (InvalidSignature, ValueError, TypeError, KeyError) as error:
                        self.journal.error = f'invalid transfer evidence: {error}'
                        self.counts['refused'] += 1
                    struct.pack_into('<I', v, base, FREE)
                    emptied += 1
                    continue
                message = bytes(v[base + OFF['message']:base + OFF['message'] + FACT_BYTES])
                signature = bytes(v[base + OFF['signature']:base + OFF['signature'] + 64])
                account, amount, after, position = (struct.unpack_from('<I', message, 68)[0],
                                                    *struct.unpack_from('<QQQ', message, 104))
                # Synced before the slot is freed: a torn fact would make this validator refuse the release (bad-job).
                write_whole(self.facts / f'fact-{message[72:104].hex()}.json', dict(
                    account=account, amount=amount, after=after, position=position, message=message.hex(),
                    signature=signature.hex(), key=self.bridge_public.hex()), durable=True)
                self.counts['facts'] += 1
            else:
                self.counts['refused'] += 1
            struct.pack_into('<I', v, base, FREE)
            emptied += 1
        return emptied

    def finish(self):
        """At the term's end (its streams idle): the last withdraws' facts, so a later term can release them. Turns
        until one writes no fact: the sink's queue is then empty."""
        live = self.live
        if self.journal:
            self.recovery.join()
            self.recovery.limits = self.journal.finish()
        while True:
            live.sink.run('tc_live_sink_bridge_turn', self.null, self.ctypes.c_uint32(1))
            live.source.run('tc_term_bridge_turn')
            before = self.counts['facts']
            self.collect_facts()
            if self.counts['facts'] == before and not (self.recovery and self.recovery.step(None)):
                break
        if self.journal:
            # A debit no certified checkpoint held yet stays unpublished: the next term, which opens from this
            # term's end, publishes it (FactRecovery; covered). Any other missing fact is an error.
            store, source = self.journal.store, self.recovery.source
            for dest, seq in store.missing_facts(source, self.facts, self.recovery.limits):
                if self.covered(store.lane(source, dest, seq, seq)):
                    raise RuntimeError('transfer facts pending at the certified end of term')
                self.counts['held_to_next_term'] = self.counts.get('held_to_next_term', 0) + 1

    def stats(self):
        out = dict(self.counts, bridge=self.bridge_public.hex(), hot=self.hot_public.hex())
        if self.journal and self.journal.error:
            out['transferJournalError'] = self.journal.error
        if self.observer:
            out['observer_errors'] = self.observer.errors
            if self.observer.cross:
                out['observer_disagreed'] = self.observer.disagreed
        return out

    def close(self):
        if self.observer:
            self.observer.stop.set()
        # The opened-keys buffer stays mapped: a read may still be in flight on the sink's stream.
        try:
            if self.worker:
                self.worker.shutdown(wait=True)
                if self.turn:
                    try:
                        self.turn.result()
                    except OSError as error:
                        self.journal.error = str(error)
                self.live.source.stream_sync(self.live.stream)
            self.finish()
        except Exception:
            self.counts['finish_error'] = 1
            if self.transfer:
                raise
        finally:
            if self.journal:
                self.journal.executor.shutdown(wait=True)


def board_config():
    """The validator's bridge configuration (TC_BRIDGE_CONFIG, a JSON file the service writes for the term):
    chainId, program, mint (hex), source or sources (per validator: fake:PATH | rpc:URL), pollS, crossCheck; a VM-on
    market's also ambaMint (hex: worm stake from bridged AMBA, the sink's config[96..128])."""
    path = os.environ.get('TC_BRIDGE_CONFIG')
    return json.loads(Path(path).read_text()) if path else None


TRANSFER_KIND = 13
GROUP_DOMAIN, XFER_REQUEST, XFER_FACT, XFER_IN, XFER_LINK, XFER_STATE = (
    ('amoeba/xfer/' + tag + '/v1').encode().ljust(32, b'\0')
    for tag in ('group', 'request', 'fact', 'in', 'link', 'state'))


def fixed(data, size):
    if not isinstance(data, bytes) or len(data) != size:
        raise ValueError(f'expected {size} bytes')
    return data


@lru_cache(maxsize=64)
def valid_receipt_key(key):
    """Match the device's canonical, nonidentity, prime-order point check."""
    import format_b_model as ed
    identity = (0, 1, 1, 0)
    point = ed._decompress(key)
    return (point is not None and ed._compress(point) == key and not ed._equal(point, identity)
            and ed._equal(ed._mul(ed._L, point), identity))


def transfer_group(genesis, program, mint, keys, home, peers):
    raw = GROUP_DOMAIN + b''.join(fixed(v, 32) for v in (genesis, program, mint, *keys))
    if len(keys) != 4:
        raise ValueError('four bridge roles required')
    raw += struct.pack('<II', home, len(peers))
    raw += b''.join(struct.pack('<II', market, roots) + fixed(chain, 32) for market, roots, chain in peers)
    parse_group(raw)
    return raw


def parse_group(raw):
    if len(raw) < 264 or raw[:32] != GROUP_DOMAIN:
        raise ValueError('invalid transfer group')
    home, n = struct.unpack_from('<II', raw, 256)
    if len(raw) != 264 + 40 * n:
        raise ValueError('invalid transfer registry length')
    keys = tuple(raw[i:i + 32] for i in range(128, 256, 32))
    if len(set(keys)) != 4 or not all(valid_receipt_key(k) for k in keys):
        raise ValueError('invalid persistent bridge identities')
    peers = list(struct.iter_unpack('<II32s', raw[264:]))
    ids = [p[0] for p in peers]
    if ids != sorted(set(ids)) or home not in ids or len({p[2] for p in peers}) != n or any(not p[1] for p in peers):
        raise ValueError('invalid transfer registry peers')
    return dict(genesis=raw[32:64], program=raw[64:96], mint=raw[96:128], keys=keys, home=home, peers=peers)


def group_upgrade(old, new):
    """The peers registry `new` (G') adds to the running registry `old` (G), checked as the card's
    core_b_transfer_activation.cuh `upgrade` checks it (docs/markets.md; the
    shared-USDC spec, section 2): the same Solana cluster, program, mint, persistent bridge keys and home; every peer
    of G as the first entries of G' at the same market id, roots and permanent chain id (an id's chain or custody is
    never replaced and the dense indices stay); only additions, sorted above every old id, each with its own chain id.
    [] when G' is G. ValueError otherwise."""
    before, after = parse_group(old), parse_group(new)
    n = len(before['peers'])
    if new[32:260] != old[32:260] or after['peers'][:n] != before['peers']:
        raise ValueError('a registry upgrade keeps the custody, bridge keys, home and every peer of the running registry')
    added = after['peers'][n:]
    if added and added[0][0] <= before['peers'][-1][0]:
        raise ValueError('a registry upgrade adds markets above every registered id')
    return added


def open_tag_valid(tag):
    """An open tag T (the shared-USDC spec, section 10): 0 (none), or a funding_tag (low three bits 001). The
    card refuses any other: the OUT unparsed (auth_wire.cuh), the credit MALFORMED, the fact BAD_FACT on the board."""
    return 0 <= tag < 1 << 64 and (not tag or tag & 7 == 1)


def transfer_out_body(dest_market, dest_account, dest_chain, amount, tag=0):
    """A TRANSFER_OUT body (CASH op 12, 64 bytes): the destination market, slot and chain, the amount, and at 56..64 the
    open tag T (the shared-USDC spec, section 10: funding_tag of the key that will OPEN the credited slot on the
    destination; 0, an ordinary transfer)."""
    return struct.pack('<BB2xII4x32sQQ', 0, 12, dest_market, dest_account, fixed(dest_chain, 32), amount, tag)


def parse_transfer_out_body(body):
    """(dest market, dest slot, dest chain, amount, open tag T)."""
    fixed(body, 64)
    ver, op, market, account, chain, amount, tag = struct.unpack('<BB2xII4x32sQQ', body)
    if body != transfer_out_body(market, account, chain, amount, tag) or not open_tag_valid(tag):
        raise ValueError('malformed transfer debit')
    return market, account, chain, amount, tag


def transfer_out_request(chain, market, account, nonce, body, signature, r_commit=bytes(8)):
    parse_transfer_out_body(body)
    lo, hi = struct.unpack('<II', fixed(r_commit, 8))
    if not 2 <= len(signature) <= 713 or signature[1]:
        raise ValueError('invalid det512 signature framing')
    header = AUTH_DOMAIN + fixed(chain, 32) + struct.pack('<IIIIQQII', CASH_KIND, market, account, lo,
                                                          nonce, 0, 64, hi)
    return header + body + struct.pack('<H', len(signature)) + signature


def parse_transfer_out(frame):
    if len(frame) < 172 or frame[:32] != AUTH_DOMAIN:
        raise ValueError('malformed transfer debit')
    kind, market, account, lo, nonce, session, size, hi = struct.unpack_from('<IIIIQQII', frame, 64)
    signature = frame[170:]
    if (kind != CASH_KIND or session or size != 64 or struct.unpack_from('<H', frame, 168)[0] != len(signature) or
            len(signature) > 713 or signature[1]):
        raise ValueError('malformed transfer debit')
    dest_market, dest_account, dest_chain, amount, tag = parse_transfer_out_body(frame[104:168])
    return dict(chain=frame[32:64], market=market, account=account, nonce=nonce, r_commit=struct.pack('<II', lo, hi),
                dest_market=dest_market, dest_account=dest_account, dest_chain=dest_chain, amount=amount, tag=tag)


def transfer_fact(source, dest, market, dest_market, account, dest_account, seq, amount, after, rid, tag=0):
    """The fact F (TRANSFER_FACT_BYTES, 184): the 176 bytes of the 7 December wire, then the OUT's open tag T (u64 LE)."""
    if (source == dest or market == dest_market or not 0 < seq < 1 << 64 or
            not 0 < amount <= 1 << 62 or not max(seq, amount) <= after <= seq << 62 or not open_tag_valid(tag)):
        raise ValueError('invalid transfer fact')
    return (XFER_FACT + fixed(source, 32) + fixed(dest, 32) +
            struct.pack('<IIIIQQ', market, dest_market, account, dest_account, seq, amount) +
            after.to_bytes(16, 'little') + fixed(rid, 32) + struct.pack('<Q', tag))


def parse_transfer_fact(fact):
    """(source chain, dest chain, source market, dest market, source slot, requested dest slot, seq, amount, after,
    request id, open tag T)."""
    fixed(fact, TRANSFER_FACT_BYTES)
    fields = (fact[32:64], fact[64:96], *struct.unpack_from('<IIIIQQ', fact, 96),
              int.from_bytes(fact[128:144], 'little'), fact[144:176], struct.unpack_from('<Q', fact, 176)[0])
    if fact != transfer_fact(*fields):
        raise ValueError('invalid transfer fact domain')
    return fields


def transfer_observation(dest, source, term, market, source_market, account, seq, amount, fact_hash, tag=0):
    """What a destination validator's hot key signs for a transfer (OBSERVATION_BYTES, 200): the 192 bytes of the
    7 December wire, then the open tag T (u64 LE)."""
    return (XFER_IN + fixed(dest, 32) + fixed(source, 32) + fixed(term, 32) +
            struct.pack('<III4xQQ', market, source_market, account, seq, amount) + fixed(fact_hash, 32) +
            struct.pack('<Q', tag))


def parse_observation(message):
    fixed(message, OBSERVATION_BYTES)
    dm, sm, account, pad, seq, amount = struct.unpack_from('<IIIIQQ', message, 128)
    if (message[:32] != XFER_IN or pad or sm == dm or message[32:64] == message[64:96] or not seq or not amount or
            not open_tag_valid(struct.unpack_from('<Q', message, 192)[0])):
        raise ValueError('malformed transfer observation')
    return (message[32:64], message[64:96], message[96:128], dm, sm, account, seq, amount, message[160:192],
            struct.unpack_from('<Q', message, 192)[0])


def observation_of(fact, term):
    source, dest, sm, dm, _, account, seq, amount, _, _, tag = parse_transfer_fact(fact)
    return transfer_observation(dest, source, term, dm, sm, account, seq, amount, sha(fact), tag)


def transfer_request(dest, market, account, source_market, seq, amount, fact_hash, signatures, tag=0):
    """A transfer credit (kind 13): body source market, seq, amount, sha256(F), and at body 56..64 (request 160..168)
    the fact's open tag T; the request id covers bytes 0..168."""
    signatures = list(signatures)
    roles = [index for index, _ in signatures]
    if len(roles) not in (3,4) or roles != sorted(set(roles)) or roles[0] < 0 or roles[-1] >= 4:
        raise ValueError('transfer certificate needs three or four distinct roles in index order')
    proof = b''.join(bytes([index]) + fixed(sig, 64) for index, sig in signatures)
    header = XFER_REQUEST + fixed(dest, 32) + struct.pack('<IIIIQQII', TRANSFER_KIND, market, account, 0, 0, 0, 64, 0)
    frame = header + struct.pack('<I4xQQ32sQ', source_market, seq, amount, fixed(fact_hash, 32), tag)
    frame += struct.pack('<H', len(proof)) + proof
    parse_transfer_request(frame)
    return frame


def parse_transfer_request(frame):
    """(dest chain, dest market, requested slot, source market, seq, amount, sha256(F), [(role, signature)], tag T)."""
    if len(frame) not in (365, 430) or frame[:32] != XFER_REQUEST:
        raise ValueError('invalid transfer certificate framing')
    kind, market, account, reserved, nonce, session, size, high = struct.unpack_from('<IIIIQQII', frame, 64)
    source, pad, seq, amount, fact, tag, length = struct.unpack_from('<IIQQ32sQH', frame, 104)
    if (kind != TRANSFER_KIND or size != 64 or any((reserved, nonce, session, high, pad)) or not seq or not amount or
            not open_tag_valid(tag)):
        raise ValueError('malformed transfer certificate')
    entries = list(struct.iter_unpack('<B64s', frame[170:]))
    if length != len(frame) - 170:
        raise ValueError('invalid transfer proof length')
    return frame[32:64], market, account, source, seq, amount, fact, entries, tag


def transfer_slot(requested, tag, roots, keyed, funded_for, collateral=lambda slot: 0):
    """The slot a transfer credit (kind 13) credits on its destination (the shared-USDC spec, section 10):
    `requested` itself for T = 0; else the first of requested, requested+1, ..., roots-1, 0, ..., requested-1 that is
    an open target (bridge_chain.cuh open_target): keyless (not `keyed(slot)`), and its funding word
    (`funded_for(slot)`) T already, or 0 with no collateral (`collateral(slot)`: money an untagged credit left in a
    keyless slot is not given to the next key that binds it). None: no slot qualifies (the card refuses it
    ACCOUNT_TAKEN, with no position)."""
    if not tag:
        return requested
    for i in range(roots):
        slot = (requested + i) % roots
        if not keyed(slot) and (funded_for(slot) == tag or (not funded_for(slot) and not collateral(slot))):
            return slot
    return None


def check_transfer(frame, chain, term, market, peers, hot, in_seq, consistent=True, keyed=None, funded_for=None,
                   collateral=lambda slot: 0):
    """Check in device admission order. peers maps market to (roots, chain), hot is four granted keys or None.
    With `keyed`, `funded_for` and `collateral` (the destination's authority and rows), an opening credit (T != 0) that
    no slot can take is ACCOUNT_TAKEN (transfer_slot), after the sequence checks: only the lane's next credit is
    placed."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        dest, dm, account, sm, seq, amount, fact, entries, tag = parse_transfer_request(frame)
    except ValueError:
        return 2
    if dest != chain:
        return 3
    if dm != market or sm == dm or sm not in peers:
        return 4
    if account >= peers[dm][0]:
        return 5
    if not consistent:
        return 12
    message = transfer_observation(chain, peers[sm][1], term, dm, sm, account, seq, amount, fact, tag)
    active = [key for key in hot if key is not None]
    signers = [index for index, _ in entries]
    if (len(hot) != 4 or len(set(active)) != len(active) or not all(valid_receipt_key(k) for k in active) or
            signers != sorted(set(signers)) or signers[-1] >= 4):
        return 6
    for index, signature in entries:
        if hot[index] is None:
            return 6
        try:
            Ed25519PublicKey.from_public_bytes(hot[index]).verify(signature, message)
        except InvalidSignature:
            return 6
    if seq <= in_seq:
        return 14
    if seq != in_seq + 1:
        return 9
    if keyed is not None and transfer_slot(account, tag, peers[dm][0], keyed, funded_for, collateral) is None:
        return ACCOUNT_TAKEN
    return 0


def verify_signed_fact(signed, public):
    """Check the transport evidence for one persistent validator role."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    fixed(signed, MAX_SIGNED_FACT_BYTES)
    fact = signed[:TRANSFER_FACT_BYTES]
    fields = parse_transfer_fact(fact)
    if not valid_receipt_key(public):
        raise ValueError('invalid persistent bridge identity')
    Ed25519PublicKey.from_public_bytes(public).verify(signed[TRANSFER_FACT_BYTES:], fact)
    return fields


def store_transfer_fact(path, record):
    """Publish immutable evidence, including when a recovery writer races the normal board worker."""
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.xfer-', delete=False) as draft:
        name = Path(draft.name)
        try:
            draft.write(json.dumps(record).encode())
            draft.flush()
            os.fsync(draft.fileno())
            try:
                os.link(name, path)
            except FileExistsError:
                if json.loads(path.read_bytes()) != record:
                    raise ValueError('conflicting transfer evidence')
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            name.unlink()


def activation_proofs(market_dir, role, chain):
    """Original auth bytes and this role's signed historical withdraw facts, in execution order.

    Body files supply preimages only. The predecessor checks the original IDs, signatures,
    order, exact cumulative amounts and coverage of every committed row's sent on card.
    """
    import mmap
    market_dir = Path(market_dir)
    expected = {}
    for path in (market_dir/'bridge-facts'/f'v{role}').glob('fact-*.json'):
        item = json.loads(path.read_bytes())
        message = fixed(bytes.fromhex(item['message']), FACT_BYTES)
        if message[32:64] == chain:
            expected[message[72:104]] = message + fixed(bytes.fromhex(item['signature']), 64)
    if not expected:
        return b''
    proofs = {}
    for pattern in ('body-[0-9]*', 'release-*.json'):
        for path in market_dir.rglob(pattern):
            if pattern.startswith('release'):
                request = bytes.fromhex(json.loads(path.read_bytes())['request'])
                candidates = [request[:168]]
            else:
                candidates = []
                with path.open('rb') as stream:
                    if not os.fstat(stream.fileno()).st_size:
                        continue
                    with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as body:
                        at = body.find(AUTH_DOMAIN + chain)
                        while at >= 0:
                            if body[at+64:at+68] == b'\x09\0\0\0' and body[at+105:at+106] == b'\x09':
                                candidates.append(body[at:at+168])
                            at = body.find(AUTH_DOMAIN + chain, at+1)
            for original in candidates:
                if len(original) != 168 or original[105] != 9:
                    continue
                rid = request_id(original)
                if rid in expected:
                    fact = expected.pop(rid)
                    position = struct.unpack_from('<Q', fact, 120)[0]
                    if position in proofs:
                        raise ValueError('two legacy withdrawals at one position')
                    proofs[position] = original + fact
            if not expected:
                break
        if not expected:
            break
    # Old untyped scanner files for other CASH operations need no evidence. A missing actual
    # withdrawal makes the card's comparison to the corresponding row's sent fail.
    return b''.join(proofs[k] for k in sorted(proofs))


def term_chain(manifest):
    """The chain id a term's requests and withdraw facts sign: its manifest's chain_id (term 1's genesis, or the id a
    re-anchor gave the chain), else its genesis. cb_term_funded_setup names it to the card (tc_term_set_chain,
    auth_wire.cuh signing_chain)."""
    return bytes.fromhex(manifest.get('chain_id') or manifest['genesis'])


def term_activation_proofs(manifest, role):
    """This role's activation evidence for the term `manifest` opens (the card driver's and the stand-in's): every
    original and fact under term_chain(manifest), the chain the card checks them against
    (core_b_transfer_activation.cuh), from the market folder that holds TC_BRIDGE_FACTS. Never the bridge
    configuration's chainId: the service writes that, and on a re-anchored chain it can name term 1's genesis, whose
    facts the card refuses."""
    return activation_proofs(Path(os.environ['TC_BRIDGE_FACTS']).parent, role, term_chain(manifest))


def check_activation_proofs(proofs, public, chain, market, sent, executed, pinned=(), spot=False):
    """Reconcile legacy signed evidence to every row's committed sent before activation (the sink's
    core_b_transfer_activation.cuh, check for check). `pinned`: the slots the term's opening carries a bridge recipient
    for (its bridge_recipients: a re-anchor's pins, a ROOT_CHANGE's). Their facts on this chain start where the first
    one says (the sent the chain opened with, from withdrawals under an older chain id and bridge key), and with none
    here the row's whole sent is that baseline. Every other slot's facts start at zero. `spot`: a spot market's chain
    (docs/markets.md): `sent` is its quote's, and a withdraw of AMBA (side 1) is
    no USDC history: its evidence is passed over (its signature still checked)."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if not valid_receipt_key(public) or len(proofs) % 360:
        raise ValueError('invalid activation evidence')
    key = Ed25519PublicKey.from_public_bytes(public)
    pinned = {int(a) for a in pinned}
    totals, position = [None if a in pinned else 0 for a in range(len(sent))], 0
    for at in range(0, len(proofs), 360):
        original, fact = proofs[at:at+168], proofs[at+168:at+296]
        signature = proofs[at+296:at+360]
        kind, sm, account = struct.unpack_from('<III', original, 64)
        amount, after, event = struct.unpack_from('<QQQ', fact, 104)
        if spot and original[106] == 1:
            if fact[72:104] != request_id(original) or not position < event <= executed:
                raise ValueError('legacy withdrawal evidence differs from committed history')
            key.verify(signature, fact)
            position = event
            continue
        if account < len(sent) and totals[account] is None and amount and after >= amount:
            totals[account] = after - amount       # a pinned slot's first fact here: the chain's opening sent
        if (original[:64] != AUTH_DOMAIN+chain or kind != CASH_KIND or sm != market or account >= len(sent) or
                struct.unpack_from('<I', original, 96)[0] != 64 or original[104:106] != bytes((0, 9)) or
                struct.unpack_from('<Q', original, 144)[0] != amount or
                fact[:72] != b'amoeba/bridge/withdraw-fact/v1'.ljust(32,b'\0')+chain+struct.pack('<II',market,account) or
                fact[72:104] != request_id(original) or not amount or totals[account] is None or
                after != totals[account] + amount or not position < event <= executed):
            raise ValueError('legacy withdrawal evidence differs from committed history')
        key.verify(signature, fact)
        totals[account], position = after, event
    if any(t is not None and t != s for t, s in zip(totals, sent)):
        raise ValueError('incomplete legacy withdrawal history')
