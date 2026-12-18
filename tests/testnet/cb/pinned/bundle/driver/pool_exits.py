"""AMBA out of the credit pool into an AMBA market, as each validator checks it for itself (docs/bridge.md).

The pool (staked AMBA: credit_gateway.py, model/src/credit.rs) is a log every validator replays; its AMBA is in the
bridge's vault on Solana, in no market's rows. An owner takes free AMBA out with a `withdraw_amba` line their root key
signed. Its destination is their own account on the AMBA market, named by its bridge recipient (v2: the chain and the
account's key), and that market's validators then count the amount as AMBA received by that recipient, beside what its
Solana ledger holds (bridge_validators.Observer.once_amba). From there it is the market's AMBA: traded, or withdrawn to
Solana by the account's own signed withdraw.

A validator counts a line only when all of these hold, from its own files and nothing the gateway says about them:
- its own pool service applied it: the id's `out` in that service's status is the sum of the id's lines up to the
  position the status is at (a line the pool refused, or one not replayed yet, counts nothing);
- one key is behind all of it: the id is that key's pool id (v1), the destination is the same key's recipient (v2) on
  this market's chain (or on a chain id the market ran under before, which its carried recipients keep), and that key
  signed the pool's message for exactly this amount, destination and sequence number.
- Solana says the owner brought that much: the id's lines together are at most the `deposited` of the id's own ledger in
  the bridge program (the old pool's AMBA its owner claimed into this pool, staked part and rewards, and the AMBA the
  owner deposited to its pool id: the gateway's `deposit_amba` lines), which the validator reads from its own source.
  The log's `carryover` lines are the gateway's, so without this it could write a claim that never was, for a key of
  its own, and sign that AMBA out of the vault; its `deposit_amba` lines likewise. AMBA that came into the pool any other
  way can't leave by this path.
So the gateway can neither make a line up, nor send one to anybody else, nor have one counted twice: the sequence number
is the id's count of signed lines before it, read from the log.

An account whose root moved to another key (a passkey upgrade) has its pool id under the first key and its market
account under the other: refused here and at the route until a rule for it exists.

Files (the pool's folder): `pool.log`; `pool-exits.jsonl`, one {"id", "seq", "key", "signature"} (hex) a line, written
before the log line it proves; and the validator's own `m<market>/v<role>/status.json`.
"""
import hashlib
import json
import struct
from pathlib import Path

STAKE_DOMAIN = b'amoeba/l1-stake/v1'.ljust(32, b'\0')
POOL_ID, RECIPIENT_V2 = b'amoeba/bridge/recipient/v1', b'amoeba/bridge/recipient/v2'
WITHDRAW_AMBA = 5                     # credit_gateway.ACTIONS: withdrawAmba's code in the signed message
# The kinds an owner signs (credit_gateway.SIGNED_KINDS): each moves the id's sequence number.
SIGNED_KINDS = frozenset(('stake', 'start_unstake', 'cancel_unstake', 'unstake', 'withdraw_amba', 'bridge_amba',
                          'oracle_in'))
B58 = {c: i for i, c in enumerate('123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz')}

# ---- Falcon-512, deterministic (det512), verify only -------------------------------------------------------------
Q, N, NORM, PUBLIC, SALT_VERSION = 12289, 512, 34034726, 897, 0


def sha(data):
    return hashlib.sha256(data).digest()


def _public(key):
    """The public key's 512 coefficients (14 bits each, most significant first), or None."""
    if len(key) != PUBLIC or key[0] != 9:
        return None
    bits = int.from_bytes(key[1:], 'big')
    out = [(bits >> (14 * (N - 1 - i))) & 16383 for i in range(N)]
    return out if max(out) < Q else None


def _compressed(data):
    """The signature's 512 signed coefficients (Falcon's compressed form: a sign bit, 7 low bits, the rest in unary),
    or None: every coefficient in its one encoding, and nothing after them but zero bits."""
    bits, left, out = int.from_bytes(data, 'big'), 8 * len(data), []
    for _ in range(N):
        if left < 9:
            return None
        left -= 8
        head = (bits >> left) & 255
        value = head & 127
        while True:
            if not left:
                return None
            left -= 1
            if (bits >> left) & 1:
                break
            value += 128
            if value > 2047:
                return None
        if head & 128:
            if not value:
                return None
            value = -value
        out.append(value)
    return None if bits & ((1 << left) - 1) or left > 7 else out


def falcon_verify(public, message, signature):
    """Whether `signature` (det512, compressed) is `public`'s over `message`: falcon_det512_verify_compressed's answer."""
    h = _public(public)
    if h is None or len(signature) < 3 or signature[0] != 0xB9 or signature[1] != SALT_VERSION:
        return False
    s2 = _compressed(signature[2:])
    if s2 is None:
        return False
    stream = hashlib.shake_256((bytes([SALT_VERSION, 9]) + b'FALCON_DET').ljust(40, b'\0') + message).digest(4 * N)
    c, at = [], 0
    while len(c) < N:
        if at + 2 > len(stream):
            stream = hashlib.shake_256((bytes([SALT_VERSION, 9]) + b'FALCON_DET').ljust(40, b'\0') + message).digest(
                2 * len(stream))
        word = stream[at] << 8 | stream[at + 1]
        at += 2
        if word < 5 * Q:
            c.append(word % Q)
    # s2 * h modulo x^512 + 1: one big-integer product, 40 bits a coefficient (each sum is under 2^37).
    pack = lambda v: int.from_bytes(b''.join((x % Q).to_bytes(5, 'little') for x in v), 'little')   # noqa: E731
    product = (pack(s2) * pack(h)).to_bytes(10 * N, 'little')
    norm = sum(x * x for x in s2)
    for i in range(N):
        low = int.from_bytes(product[5 * i:5 * i + 5], 'little')
        high = int.from_bytes(product[5 * (i + N):5 * (i + N) + 5], 'little')
        s1 = (c[i] - low + high) % Q
        s1 -= Q if s1 > Q // 2 else 0
        norm += s1 * s1
    return norm <= NORM


# ---- the pool's lines -------------------------------------------------------------------------------------------
def base58(text):
    n = 0
    for ch in text:
        n = n * 58 + B58[ch]
    zeros = len(text) - len(text.lstrip('1'))
    return bytes(zeros) + n.to_bytes((n.bit_length() + 7) // 8, 'big')


def exit_message(pool_id, amount, seq, destination):
    """What the owner signs (credit_gateway.stake_message, withdrawAmba)."""
    return STAKE_DOMAIN + pool_id + struct.pack('<BQQ', WITHDRAW_AMBA, amount, seq) + destination


def proven(line, key, signature, chains):
    """Whether one key is behind the line (the module's docstring): `chains`, the market's chain ids (bytes)."""
    pool_id = bytes.fromhex(line['id'])
    return (len(key) == PUBLIC and sha(POOL_ID + key) == pool_id and
            any(sha(RECIPIENT_V2 + chain + key) == line['destination'] for chain in chains) and
            falcon_verify(key, exit_message(pool_id, line['amount'], line['seq'], line['destination']), signature))


class PoolExits:
    """One validator's reading of the pool's exits into its market. `config`: the bridge config's `poolExits` {log,
    proofs, status (a path with {role}), chains (hex)}. `totals(claimed)`: recipient (32 bytes) -> AMBA atoms out to it;
    `claimed(ids)`: pool id (32 bytes) -> the `deposited` of its ledger as this validator reads Solana (absent: none)."""

    def __init__(self, config, role):
        self.log, self.proofs = Path(config['log']), Path(config['proofs'])
        self.status = Path(config['status'].replace('{role}', str(role)))
        self.chains = [bytes.fromhex(c) for c in config['chains']]
        self.at = self.pos = 0           # the log's bytes and lines read
        self.signed = {}                 # id -> its signed lines so far
        self.lines = {}                  # id -> its withdraw_amba lines, in order
        self.claimed = {}                # id -> the claimed AMBA Solana showed for it (it only grows)
        self.known = {}                  # (id, seq) -> whether the line is proven (checked once: the log only grows)

    def read(self):
        """The log's new whole lines. Out of order, or shorter than it was: not the log this read, so it stops here."""
        with open(self.log, 'rb') as f:
            f.seek(0, 2)
            if f.tell() < self.at:
                raise RuntimeError('the pool log is shorter than it was')
            f.seek(self.at)
            data = f.read()
        data = data[:data.rfind(b'\n') + 1]
        for raw in data.splitlines():
            head, _, rest = raw.decode().partition(' ')
            if int(head) != self.pos + 1:
                raise RuntimeError('the pool log is out of order')
            self.pos += 1
            kind, _, text = rest.partition(' ')[2].partition(' ')
            if kind not in SIGNED_KINDS:
                continue
            fields = dict(part.split('=', 1) for part in text.split())
            who = fields['id']
            seq = self.signed.get(who, 0)
            self.signed[who] = seq + 1
            if kind == 'withdraw_amba':
                destination = base58(fields['destination'])
                self.lines.setdefault(who, []).append(dict(id=who, pos=self.pos, seq=seq, amount=int(fields['amount']),
                                                           destination=destination))
        self.at += len(data)

    def check(self, wanted):
        """The lines in `wanted` whose proof is here and holds: (id, seq) -> True, kept; one without is asked again."""
        missing = {(x['id'], x['seq']): x for x in wanted if not self.known.get((x['id'], x['seq']))}
        if not missing:
            return
        try:
            text = self.proofs.read_text()
        except FileNotFoundError:
            return
        for raw in text.splitlines():
            try:
                p = json.loads(raw)
                line = missing.get((p['id'], p['seq']))
                if line is not None and proven(line, bytes.fromhex(p['key']), bytes.fromhex(p['signature']), self.chains):
                    self.known[(line['id'], line['seq'])] = True
            except (ValueError, KeyError, TypeError):
                continue                 # a line cut short by a crash, or not a proof: it proves nothing

    def totals(self, claimed):
        self.read()
        if not self.lines:
            return {}
        status = json.loads(self.status.read_text())
        out = {str(a['id']): int(a.get('out') or 0) for a in status.get('accounts') or []}
        applied = []
        for who, lines in self.lines.items():
            seen = [x for x in lines if x['pos'] <= int(status.get('pos') or 0)]
            # Every one of them applied, or none of the id's counts (a refused line takes no AMBA out of the pool).
            if seen and sum(x['amount'] for x in seen) == out.get(who, 0):
                applied += seen
        self.check(applied)
        applied = [x for x in applied if self.known.get((x['id'], x['seq']))]
        gone = {}
        for x in applied:
            gone[x['id']] = gone.get(x['id'], 0) + x['amount']
        short = [who for who, amount in gone.items() if amount > self.claimed.get(who, 0)]
        for who, staked in (claimed([bytes.fromhex(w) for w in short]) if short else {}).items():
            self.claimed[who.hex()] = max(self.claimed.get(who.hex(), 0), staked)
        totals = {}
        for x in applied:
            if gone[x['id']] <= self.claimed.get(x['id'], 0):
                totals[x['destination']] = totals.get(x['destination'], 0) + x['amount']
        return totals
