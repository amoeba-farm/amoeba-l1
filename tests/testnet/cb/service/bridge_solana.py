"""The bridge's Solana side on a real cluster (devnet for the dev chain): `amoeba_bridge` (bridge/programs/bridge) read
and driven over JSON-RPC, with no Solana SDK: PDAs, borsh instruction data,
legacy transactions and the Ed25519 signature-verify instruction are built here.

Config (JSON; keys are keypair files, never printed):
  {"rpc": "https://api.devnet.solana.com", "genesis": "<cluster genesis hash>", "program": "<id>",
   "payer": "<keypair path: pays fees and new ledgers' rent>", "attester": "<keypair path>",
   "assets": {"USDC": {"mint": "...", "tokenProgram": "Tokenkeg..."}, "AMBA": {...}},
   "attesterKeys": ["<keypair path>", ...] (optional, in place of "attester": several keys, e.g. a 3-of-4 set),
   "testWallet": "<keypair path, TEST deposits only>",
   "testMintAuthority": "<keypair path, optional: the dev mints' own mint authority; it pays and signs Get test USDC>"}

Refuses a cluster whose genesis hash is not the configured one, and mainnet unless it is asked for by name
(`cluster='mainnet'`: service.py --bridge mainnet:CONFIG, the validators' bridge only). The test faucet (Get test USDC)
runs only on devnet (DEVNET_GENESIS) and only with `testMintAuthority`: never with the release payer.

On mainnet (bridge/carryover/LIVE-BRIDGE.md) the config must name mainnet's genesis and hold no TEST key (`attester`,
`attesterKeys`, `testWallet`, `testMintAuthority`): the validators sign releases with their own bridge keys, and the
gateway holds only `payer`, a hot key with a little SOL that pays release fees and a destination's token account rent.
The program must be set up already (its config and every configured mint's state exist): nothing is read or sent
against a program that has no attester set.

The carryover program v2 (bridge/programs/carryover: the carryover program become the bridge,
docs/bridge.md) has amoeba_bridge's instructions, accounts and release message, with
these differences, all handled here:
- `"vaultAuthoritySeed": "carryover"` in the config: its vaults' owner is the PDA ["carryover"] (amoeba_bridge's
  ["vault-authority"] by default);
- each mint's vault is read from its mint state (bytes 68..100), as the program checks it (an adopted vault, as
  AMBA's, is no ["vault", mint] PDA); the same holds for amoeba_bridge, whose vault is that PDA;
- a ledger is 98 bytes: `staked` (offset 82) and `unbond_ts` (90) after `released` (`stakes`);
- the carryover's totals follow amoeba_bridge's config ([BRIDGE_CONFIG_LEN..]: mint, sealed, entries, entitled,
  claimed), the entries are ["entry", owner] (`entry`), and each Claim logs ACRYCLM1 (`claims`: read from the
  program's finalized transactions, as FakeSolana's claim records).
A read-only reader needs no key: `payer` and `attester` may be left out (nothing is sent then), and an asset's
`tokenProgram` too (read from its mint state).
"""
import base64
import hashlib
import json
from pathlib import Path
import random
import struct
import time
import urllib.request

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

import bridge as B

MAINNET_GENESIS = '5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d'
DEVNET_GENESIS = 'EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG'
SYSTEM = bytes(32)
TOKEN = 'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA'
TOKEN_2022 = 'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb'
ATA_PROGRAM = 'ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL'
ED25519_PROGRAM = 'Ed25519SigVerify111111111111111111111111111'
INSTRUCTIONS_SYSVAR = 'Sysvar1nstructions1111111111111111111111111'
LEDGER_LEN, KIND_LEDGER, KIND_MINT_STATE = 82, 3, 2
LEDGER_CARRY_LEN = 98                 # carryover v2: staked u64 at 82, unbond_ts u64 at 90
KIND_ENTRY, ENTRY_LEN = 4, 90         # carryover v2 ["entry", owner]: kind, bump, owner, amount, staked, unbond_ts, recipient
BRIDGE_CONFIG_LEN = 3 + 32 + 8 + 4 + 4 + 16 * 34     # amoeba_bridge's config; the carryover's totals follow it
CLAIM_EVENT = b'ACRYCLM1'
CLAIM_FIELDS = (8, 32, 32, 8, 8, 8, 8, 8)


def claim_events(logs, program):
    """The ACRYCLM1 records a transaction's log messages hold, from `program`'s own invocations only (a
    `Program data:` line belongs to the innermost program running): [{owner, recipient, amount, staked, unbond_ts,
    deposited, staked_total}] in log order. A malformed record raises ValueError (never skipped)."""
    stack, out = [], []
    for line in logs or []:
        parts = line.split(' ')
        if line.startswith('Program ') and len(parts) >= 3 and parts[2] == 'invoke':
            stack.append(parts[1])
        elif line.startswith('Program ') and len(parts) >= 3 and parts[2] in ('success', 'failed:', 'failed'):
            if stack:
                stack.pop()
        elif line.startswith('Program data: ') and stack and stack[-1] == program:
            fields = [base64.b64decode(f) for f in line[len('Program data: '):].split(' ')]
            if not fields or fields[0] != CLAIM_EVENT:
                continue
            if tuple(len(f) for f in fields) != CLAIM_FIELDS:
                raise ValueError(f'a malformed ACRYCLM1 record: {[len(f) for f in fields]}')
            amount, staked, unbond_ts, deposited, staked_total = (int.from_bytes(f, 'little') for f in fields[3:])
            out.append(dict(owner=b58encode(fields[1]), recipient=fields[2], amount=amount, staked=staked,
                            unbond_ts=unbond_ts, deposited=deposited, staked_total=staked_total))
    return out
P = 2 ** 255 - 19
D = -121665 * pow(121666, P - 2, P) % P


def b58encode(raw):
    n = int.from_bytes(raw, 'big')
    out = ''
    while n:
        n, r = divmod(n, 58)
        out = B.B58[r] + out
    return '1' * (len(raw) - len(raw.lstrip(b'\0'))) + out


def key(text):
    raw = B.b58decode(text)
    if len(raw) != 32:
        raise ValueError(f'{text} is not a 32-byte address')
    return raw


def on_curve(raw):
    """curve25519-dalek's decompress: y mod p (sign bit dropped) decompresses iff (y^2 - 1)/(d y^2 + 1) is a square."""
    y = int.from_bytes(raw, 'little') & ((1 << 255) - 1)
    y %= P
    u, v = (y * y - 1) % P, (D * y * y + 1) % P
    x2 = u * pow(v, P - 2, P) % P
    return x2 == 0 or pow(x2, (P - 1) // 2, P) == 1


def find_pda(seeds, program):
    for bump in range(255, -1, -1):
        h = hashlib.sha256(b''.join(seeds) + bytes([bump]) + program + b'ProgramDerivedAddress').digest()
        if not on_curve(h):
            return h, bump
    raise ValueError('no program address')


def ata(owner, mint, token_program):
    return find_pda([owner, token_program, mint], key(ATA_PROGRAM))[0]


class Keypair:
    def __init__(self, path):
        raw = bytes(json.loads(Path(path).read_text()))
        self.private = Ed25519PrivateKey.from_private_bytes(raw[:32])
        self.public = self.private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        if raw[32:] and raw[32:] != self.public:
            raise ValueError(f'{path}: public half does not match')

    def sign(self, message):
        return self.private.sign(message)


def compact(n):
    out = bytearray()
    while True:
        b = n & 0x7f
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def transaction(instructions, payer, signers, blockhash):
    """A legacy transaction. instructions: [(program, [(account, signer, writable)], data)]."""
    metas = {payer.public: [True, True]}
    order = [payer.public]
    for program, accounts, _ in instructions:
        for k, s, w in accounts + [(program, False, False)]:
            if k not in metas:
                metas[k] = [s, w]
                order.append(k)
            else:
                metas[k][0] |= s
                metas[k][1] |= w
    rank = lambda k: (0 if k == payer.public else 1, 0 if metas[k][0] else 1, 0 if metas[k][1] else 1)  # noqa: E731
    keys = sorted(order, key=lambda k: (rank(k), order.index(k)))
    signed = [k for k in keys if metas[k][0]]
    header = bytes([len(signed), sum(1 for k in signed if not metas[k][1]),
                    sum(1 for k in keys if not metas[k][0] and not metas[k][1])])
    message = header + compact(len(keys)) + b''.join(keys) + blockhash + compact(len(instructions))
    for program, accounts, data in instructions:
        message += bytes([keys.index(program)]) + compact(len(accounts)) + bytes(keys.index(a[0]) for a in accounts)
        message += compact(len(data)) + data
    by_key = {s.public: s for s in signers}
    signatures = [by_key[k].sign(message) for k in signed]
    return compact(len(signatures)) + b''.join(signatures) + message


# What a wallet may add to a Deposit while it signs: Phantom's guards (the Lighthouse program's assertions, which only
# check accounts and fail the transaction) and the compute price and limit. The wallet pays its own fee.
LIGHTHOUSE_PROGRAM = 'L2TExMFKdjpN9kozasaurPirfHy9P8sbXoAN1qA3S95'
COMPUTE_BUDGET_PROGRAM = 'ComputeBudget111111111111111111111111111111'


def parse_message(message):
    """A legacy or v0 message without lookup tables: (signers, keys, writable keys, [(program, accounts, data)]).
    ValueError for anything else, trailing bytes included."""
    at = 0

    def take(n):
        nonlocal at
        part = message[at:at + n]
        if len(part) != n:
            raise ValueError('short message')
        at += n
        return part

    def length():
        out = shift = 0
        while True:
            b = take(1)[0]
            out |= (b & 127) << shift
            if not b & 128:
                return out
            shift += 7
            if shift > 14:
                raise ValueError('long length')
    versioned = bool(message) and bool(message[0] & 128)
    if versioned and take(1)[0] != 128:
        raise ValueError('unknown message version')
    signers, read_signers, read_others = take(3)
    keys = [take(32) for _ in range(length())]
    take(32)                                   # the blockhash
    out = []
    for _ in range(length()):
        program = take(1)[0]
        accounts = take(length())
        data = take(length())
        if program >= len(keys) or any(a >= len(keys) for a in accounts):
            raise ValueError('account out of range')
        out.append((keys[program], [keys[a] for a in accounts], data))
    if versioned and length():
        raise ValueError('lookup tables')
    if at != len(message):
        raise ValueError('trailing bytes')
    writable = {k for i, k in enumerate(keys)
                if (i < signers - read_signers if i < signers else i < len(keys) - read_others)}
    return signers, keys, writable, out


def ed25519_instruction(public, signature, message):
    """The native Ed25519 program's data with one signature, everything inside this instruction."""
    own = 0xffff
    key_at, sig_at, msg_at = 16, 48, 112
    data = bytes([1, 0]) + struct.pack('<7H', sig_at, own, key_at, own, msg_at, len(message), own)
    return key(ED25519_PROGRAM), [], data + public + signature + message


class Rpc:
    def __init__(self, spec):
        """`spec`: a URL, or keyfile:PROVIDER:PATH (bridge_validators.rpc_endpoints: the key read from PATH, kept in
        memory; the provider's public endpoint the fallback on 429 or 5xx)."""
        import bridge_validators as BV
        self.urls = BV.rpc_endpoints(spec)
        self.post = BV.rpc_post

    def call(self, method, *params):
        body = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=list(params))).encode()
        # A public endpoint answers a burst with 429: back off exponentially (2, 4, 8, 16, 32 s, with jitter, or
        # what Retry-After asks), never a tight retry.
        for attempt in range(6):
            try:
                out = self.post(self.urls, body)
            except RuntimeError as error:
                if getattr(error, 'code', None) == 429 and attempt < 5:
                    time.sleep(2.0 ** (attempt + 1) * (1 + random.random() / 4))
                    continue
                raise
            if 'error' in out:
                raise RuntimeError(f'{method}: {out["error"]}')
            return out['result']
        raise RuntimeError(f'{method}: rate limited')


class DevnetSolana:
    """The program on a real cluster, behind the interface bridge.Bridge uses (as FakeSolana)."""
    poll_s = 4.0
    commitment = 'finalized'      # deposits credit the L1 only once Solana has finalized them

    def __init__(self, config_path, rpc=None, cluster=None):
        self.config = json.loads(Path(config_path).read_text())
        # `rpc` (service.py --solana-rpc): the endpoint spec in place of the config's (e.g. a key file's keyed one).
        self.rpc_spec = rpc or self.config['rpc']
        mainnet = cluster == 'mainnet'
        if mainnet:
            # Real money: no TEST key may sit beside the release payer (module docstring).
            test_keys = [k for k in ('attester', 'attesterKeys', 'testWallet', 'testMintAuthority') if self.config.get(k)]
            if test_keys or self.config.get('genesis') != MAINNET_GENESIS:
                raise SystemExit(f'bridge: a mainnet config names mainnet\'s genesis and no TEST key (it has '
                                 f'{", ".join(test_keys) or "genesis " + str(self.config.get("genesis"))})')
        elif cluster is not None:
            raise ValueError(f'cluster {cluster}: mainnet, or None (the config\'s own, never mainnet)')
        self.rpc = Rpc(self.rpc_spec)
        genesis = self.rpc.call('getGenesisHash')
        if genesis == MAINNET_GENESIS and not mainnet:
            raise SystemExit('bridge: the RPC is Solana mainnet, which a bridge reaches only as --bridge mainnet:CONFIG')
        if genesis != self.config['genesis']:
            raise SystemExit(f'bridge: cluster genesis {genesis} is not the configured {self.config["genesis"]}')
        self.program_id = key(self.config['program'])
        # None: a read-only reader (nothing can be sent).
        self.payer = Keypair(self.config['payer']) if self.config.get('payer') else None
        # The dev mints' mint authority (TEST): its own key since 1 December, so the bridge authority (the deployer) stays
        # off the validator hosts; it also pays the faucet's fees, rent and SOL top-ups (the release payer is not drained by visitors).
        # Without it there is no faucet: the payer is never taken in its place (review of 1 December, finding 7).
        self.mint_authority = Keypair(self.config['testMintAuthority']) if self.config.get('testMintAuthority') else None
        self.cluster = 'mainnet' if mainnet else 'devnet' if genesis == DEVNET_GENESIS else 'other'
        # The dev phase's attester keys: `attester` (one key file), or `attesterKeys` (several key files, for a set whose
        # threshold one key's weight does not reach: the carryover program's devnet set is four keys of weight 1,
        # threshold 3; bridge.Bridge.sign signs with as many as Solana's set needs). None when the validators sign the
        # releases (bridge.ValidatorBridge).
        paths = self.config.get('attesterKeys') or ([self.config['attester']] if self.config.get('attester') else [])
        self.attester_keys = [Keypair(p) for p in paths]
        self.attester = self.attester_keys[0] if self.attester_keys else None
        self.config_pda = find_pda([b'config'], self.program_id)[0]
        self.vault_authority = find_pda([self.config.get('vaultAuthoritySeed', 'vault-authority').encode()],
                                        self.program_id)[0]
        self.cache = {}
        self.assets = {a: dict(mint=key(v['mint'])) for a, v in self.config['assets'].items()}
        for a, v in self.config['assets'].items():
            # The mint's token program as the config names it, else as its mint state holds it (bytes 36..68).
            self.assets[a]['token_program'] = key(v['tokenProgram']) if v.get('tokenProgram') else \
                self.mint_state_bytes(a)[36:68]
        self.claim_log = dict(newest=None, records=[], seen=set())
        if mainnet:
            # The program is set up (Initialize, RegisterMint): its attester set exists, and each configured mint's
            # state names its vault (mint_state_bytes refuses otherwise).
            if self.account(self.config_pda, 'confirmed') is None:
                raise SystemExit(f'bridge: no config at {b58encode(self.config_pda)}: the program is not set up on '
                                 'mainnet yet (bridge/carryover/MAINNET.md)')
            for a in self.assets:
                self.vault(a)

    # -- addresses --
    def mint_state(self, asset):
        return find_pda([b'mint-state', self.assets[asset]['mint']], self.program_id)[0]

    def mint_state_bytes(self, asset):
        data = self.account(self.mint_state(asset), 'confirmed')
        if data is None or data[0] != KIND_MINT_STATE or data[4:36] != self.assets[asset]['mint']:
            raise SystemExit(f'bridge: no mint state for {asset} at {b58encode(self.mint_state(asset))}')
        return data

    def vault(self, asset):
        """The mint's vault as its mint state names it (bytes 68..100): the program checks this one. For amoeba_bridge
        it is the ["vault", mint] PDA; carryover v2 adopted AMBA's."""
        cache = self.cache.setdefault('vault', {})
        if asset not in cache:
            cache[asset] = self.mint_state_bytes(asset)[68:100]
        return cache[asset]

    def ledger(self, asset, who):
        return find_pda([b'ledger', self.assets[asset]['mint'], who], self.program_id)[0]

    # -- reads --
    def account(self, address, commitment=None):
        r = self.rpc.call('getAccountInfo', b58encode(address),
                          dict(encoding='base64', commitment=commitment or self.commitment))
        return base64.b64decode(r['value']['data'][0]) if r['value'] else None

    def program(self):
        return self.program_id

    def mint(self, asset):
        return self.assets[asset]['mint']

    def set_version(self):
        data = self.account(self.config_pda, 'confirmed')
        return struct.unpack_from('<Q', data, 35)[0]

    def ledgers(self, asset, recipients):
        """The ledgers of these recipients that exist: recipient -> (deposited, released), as of finalized. Only
        their PDAs, in getMultipleAccounts calls of at most 100 (a public endpoint rate-limits getProgramAccounts)."""
        mint = self.assets[asset]['mint']
        recipients, out = list(recipients), {}
        cache = self.cache.setdefault(('ledger-pda', asset), {})
        for at in range(0, len(recipients), 100):
            batch = recipients[at:at + 100]
            for who in batch:
                if who not in cache:
                    cache[who] = self.ledger(asset, who)
            rows = self.rpc.call('getMultipleAccounts', [b58encode(cache[w]) for w in batch],
                                 dict(encoding='base64', commitment=self.commitment))['value']
            for who, row in zip(batch, rows):
                if not row:
                    continue
                data = base64.b64decode(row['data'][0])
                if len(data) >= LEDGER_LEN and data[0] == KIND_LEDGER and data[2:34] == mint and data[34:66] == who:
                    out[who] = struct.unpack_from('<QQ', data, 66)
        return out

    def stakes(self, asset, recipients):
        """recipient -> its ledger's staked (carryover v2: the part of deposited that claims brought in as stake), for
        the recipients whose ledger has some; {} for amoeba_bridge's 82-byte ledgers."""
        return {who: staked for who, (staked, _) in self.ledger_carry(asset, recipients).items() if staked}

    def ledger_carry(self, asset, recipients):
        """recipient -> (staked, unbond_ts) of its 98-byte ledger, as of finalized."""
        mint, recipients, out = self.assets[asset]['mint'], list(recipients), {}
        for at in range(0, len(recipients), 100):
            batch = recipients[at:at + 100]
            rows = self.rpc.call('getMultipleAccounts', [b58encode(self.ledger(asset, w)) for w in batch],
                                 dict(encoding='base64', commitment=self.commitment))['value']
            for who, row in zip(batch, rows):
                data = base64.b64decode(row['data'][0]) if row else b''
                if len(data) >= LEDGER_CARRY_LEN and data[0] == KIND_LEDGER and data[2:34] == mint \
                        and data[34:66] == who:
                    out[who] = struct.unpack_from('<QQ', data, 82)
        return out

    def ledger_free(self, asset, recipients):
        """recipient -> (free, slot): its ledger's `deposited - staked` (carryover v2's 98-byte form; an 82-byte ledger
        has no staked part) as of this reader's commitment, and the slot the read was at. Only ledgers that exist and
        whose staked is not above deposited (NOT_A_LEDGER otherwise). getMultipleAccounts calls of at most 100."""
        mint, recipients, out = self.assets[asset]['mint'], list(recipients), {}
        for at in range(0, len(recipients), 100):
            batch = recipients[at:at + 100]
            reply = self.rpc.call('getMultipleAccounts', [b58encode(self.ledger(asset, w)) for w in batch],
                                  dict(encoding='base64', commitment=self.commitment))
            slot = int((reply.get('context') or {}).get('slot') or 0)
            for who, row in zip(batch, reply['value']):
                data = base64.b64decode(row['data'][0]) if row else b''
                if len(data) < LEDGER_LEN or data[0] != KIND_LEDGER or data[2:34] != mint or data[34:66] != who:
                    continue
                deposited = struct.unpack_from('<Q', data, 66)[0]
                staked = struct.unpack_from('<Q', data, 82)[0] if len(data) >= LEDGER_CARRY_LEN else 0
                if staked <= deposited:
                    out[who] = (deposited - staked, slot)
        return out

    def carry(self):
        """The carryover's totals in the config after amoeba_bridge's part: mint, sealed, entries, entitled, claimed;
        None without them."""
        data = self.account(self.config_pda)
        if data is None or len(data) < BRIDGE_CONFIG_LEN + 53:
            return None
        at = BRIDGE_CONFIG_LEN
        mint, sealed = data[at:at + 32], data[at + 32]
        entries, entitled, claimed = struct.unpack_from('<IQQ', data, at + 33)
        return dict(mint=mint, sealed=bool(sealed), entries=entries, entitled=entitled, claimed=claimed)

    def entry(self, owner):
        """A carryover entry (["entry", owner]): {amount, staked, unbond_ts, recipient (hex, None until claimed)}, or
        None."""
        data = self.account(find_pda([b'entry', key(owner)], self.program_id)[0])
        if data is None or len(data) < ENTRY_LEN or data[0] != KIND_ENTRY or data[2:34] != key(owner):
            return None
        amount, staked, unbond_ts = struct.unpack_from('<QQQ', data, 34)
        recipient = data[58:90]
        return dict(amount=amount, staked=staked, unbond_ts=unbond_ts,
                    recipient=None if recipient == bytes(32) else recipient.hex())

    def claims(self, recipients=None):
        """recipient -> its claims in order: [{owner, amount, staked, unbond_ts, deposited, staked_total, slot}], as
        FakeSolana.claims. Read from the program's finalized, successful transactions (ACRYCLM1 logs): the new ones
        since the last call, newest first from getSignaturesForAddress, back to the newest already read."""
        program = b58encode(self.program_id)
        state, fresh, before = self.claim_log, [], None
        while True:
            options = dict(limit=1000, commitment=self.commitment)
            if state['newest']:
                options['until'] = state['newest']
            if before:
                options['before'] = before
            page = self.rpc.call('getSignaturesForAddress', program, options)
            fresh += page
            if len(page) < 1000:
                break
            before = page[-1]['signature']
        for row in reversed(fresh):                          # oldest first
            signature = row['signature']
            if row.get('err') is None and signature not in state['seen']:
                tx = self.rpc.call('getTransaction', signature,
                                   dict(encoding='json', commitment=self.commitment, maxSupportedTransactionVersion=0))
                if tx and (tx.get('meta') or {}).get('err') is None:
                    for n, record in enumerate(claim_events(tx['meta'].get('logMessages'), program)):
                        state['records'].append(dict(record, slot=tx['slot'], signature=signature, index=n))
            state['seen'].add(signature)
        if fresh:
            state['newest'] = fresh[0]['signature']
        state['records'].sort(key=lambda r: (r['slot'], r['index']))
        wanted = None if recipients is None else set(recipients)
        out = {}
        for r in state['records']:
            if wanted is None or r['recipient'] in wanted:
                out.setdefault(r['recipient'], []).append({k: v for k, v in r.items() if k != 'recipient'})
        return out

    def released(self, asset, who):
        data = self.account(self.ledger(asset, who), 'confirmed')
        return struct.unpack_from('<Q', data, 74)[0] if data else 0

    def backing(self, asset):
        state = self.account(self.mint_state(asset))
        deposited, released = struct.unpack_from('<QQ', state, 100)
        vault = int(self.rpc.call('getTokenAccountBalance', b58encode(self.vault(asset)),
                                  dict(commitment=self.commitment))['value']['amount'])
        # Every ledger's outstanding sum would need getProgramAccounts: the mint state's totals stand for it.
        out = dict(vault=vault, depositedTotal=deposited, releasedTotal=released, ledgersOutstanding=deposited - released)
        carry = self.carry()
        if carry is not None and carry['mint'] == self.assets[asset]['mint']:
            # The carryover's entries not yet claimed: in the vault, in no ledger (bridge.FakeSolana.backing's keys).
            claims = [c for rows in self.claims().values() for c in rows]
            out.update(unclaimed=carry['entitled'] - carry['claimed'], entitledTotal=carry['entitled'],
                       claimedTotal=carry['claimed'], sealed=carry['sealed'], entries=carry['entries'],
                       claimed=len(claims), stakedTotal=sum(c['staked'] for c in claims))
        return out

    # -- writes --
    def send(self, instructions, signers, payer=None):
        payer = payer or self.payer
        blockhash = key(self.rpc.call('getLatestBlockhash', dict(commitment='confirmed'))['value']['blockhash'])
        tx = transaction(instructions, payer, [payer] + signers, blockhash)
        signature = self.rpc.call('sendTransaction', base64.b64encode(tx).decode(),
                                  dict(encoding='base64', preflightCommitment='confirmed'))
        for _ in range(60):
            status = self.rpc.call('getSignatureStatuses', [signature])['value'][0]
            if status and status.get('err'):
                raise B.Refused(f'transaction {signature} failed: {status["err"]}')
            if status and status.get('confirmationStatus') in ('confirmed', 'finalized'):
                return signature
            time.sleep(1)
        raise RuntimeError(f'transaction {signature} not confirmed in 60 s')

    def attesters(self):
        """Solana's attester set: ({public: weight}, threshold) from the Config account (state.rs Config)."""
        data = self.account(self.config_pda, 'confirmed')
        threshold, count = struct.unpack_from('<II', data, 43)
        return {data[51 + 34 * i:83 + 34 * i]: struct.unpack_from('<H', data, 83 + 34 * i)[0] for i in range(count)}, threshold

    def authority(self):
        """The bridge authority (state.rs Config.authority): the one signer of SetAttesters."""
        return self.account(self.config_pda, 'confirmed')[3:35]

    def set_attesters_instruction(self, attesters, threshold):
        """The exact SetAttesters instruction for this program (accounts: 0 authority (s); 1 config (w)), for the bridge
        authority to sign and send (bridge_set_attesters.py). The service only writes it down."""
        return dict(programId=b58encode(self.program_id),
                    accounts=[dict(pubkey=b58encode(self.authority()), name='authority', signer=True, writable=False),
                              dict(pubkey=b58encode(self.config_pda), name='config', signer=False, writable=True)],
                    data=B.set_attesters_data(attesters, threshold).hex(),
                    dataBase64=base64.b64encode(B.set_attesters_data(attesters, threshold)).decode())

    def set_attesters(self, authority, attesters, threshold):
        """Send SetAttesters signed by `authority` (a Keypair). Only bridge_set_attesters.py --send calls this."""
        if not B.check_set(attesters, threshold):
            raise B.Refused('not a valid attester set')
        if authority.public != self.authority():
            raise B.Refused('that keypair is not the bridge authority')
        accounts = [(authority.public, True, False), (self.config_pda, False, True)]
        # Without a payer in the config (an operator's machine, mainnet), the authority pays its own fee.
        payer = self.payer or authority
        signers = [] if authority.public == payer.public else [authority]
        return self.send([(self.program_id, accounts, B.set_attesters_data(attesters, threshold))], signers, payer=payer)

    def release(self, asset, who, outbound_after, amount, destination, signatures):
        a = self.assets[asset]
        dest = key(destination)
        # Every attester's signature in one Ed25519 instruction over one copy of the message (the program's
        # Tally takes several an instruction): three validators' signatures fit a transaction this way.
        message = B.release_message(self.program_id, a['mint'], who, outbound_after, amount, dest, self.set_version())
        import bridge_validators as BV
        ixs = [(key(ED25519_PROGRAM), [], BV.ed25519_multi(signatures, message))]
        data = bytes([3]) + who + struct.pack('<QQ', outbound_after, amount)
        accounts = [(self.payer.public, True, True), (self.config_pda, False, False), (a['mint'], False, False),
                    (self.mint_state(asset), False, True), (self.vault(asset), False, True),
                    (self.vault_authority, False, False), (self.ledger(asset, who), False, True), (dest, False, True),
                    (a['token_program'], False, False), (key(INSTRUCTIONS_SYSVAR), False, False), (SYSTEM, False, False)]
        try:
            return self.send(ixs + [(self.program_id, accounts, data)], [])
        except RuntimeError as error:
            if 'custom program error' in str(error) or 'InstructionError' in str(error):
                raise B.Refused(str(error)) from None
            raise

    def deposit(self, asset, wallet, who, amount):
        """TEST: the configured test wallet deposits `amount` for `who` (a user's wallet signs this on the site)."""
        w = Keypair(self.config['testWallet'])
        a = self.assets[asset]
        source = ata(w.public, a['mint'], a['token_program'])
        data = bytes([2]) + who + struct.pack('<Q', amount)
        accounts = [(w.public, True, True), (source, False, True), (a['mint'], False, False),
                    (self.mint_state(asset), False, True), (self.vault(asset), False, True),
                    (self.ledger(asset, who), False, True), (a['token_program'], False, False), (SYSTEM, False, False)]
        self.send([(self.program_id, accounts, data)], [], payer=w)

    def fund(self, asset, wallet, amount):
        """TEST: nothing here; the test wallet is funded with the dev mints by the setup script."""

    # -- the site's wallets (a browser wallet signs; the gateway sends) --
    def wallet_account(self, asset, wallet):
        a = self.assets[asset]
        return ata(key(wallet), a['mint'], a['token_program'])

    def create_ata(self, asset, owner, funder=None):
        """The associated token account instruction, idempotent: (program, accounts, data). `funder` pays its rent
        (default the payer)."""
        a = self.assets[asset]
        return (key(ATA_PROGRAM), [((funder or self.payer).public, True, True), (ata(owner, a['mint'], a['token_program']), False, True),
                                   (owner, False, False), (a['mint'], False, False), (SYSTEM, False, False),
                                   (a['token_program'], False, False)], bytes([1]))

    def token_account_ready(self, asset, destination):
        """Whether the destination token account exists (confirmed). A release never makes one (bridge.py
        token_account_missing): the payer paid a wallet's rent at every release and the wallet took it back by closing
        the account (12-08, mainnet), until the payer had no SOL."""
        return self.account(key(destination), 'confirmed') is not None

    def ensure_wallet_account(self, asset, wallet):
        """TEST tools only (drive_production_devnet.py), never a release: the wallet's token account for the mint (the
        payer pays its rent); its address."""
        address = self.wallet_account(asset, wallet)
        if self.account(address, 'confirmed') is None:
            self.send([self.create_ata(asset, key(wallet))], [])
        return b58encode(address)

    def wallet_balances(self, wallet):
        """sol and each asset's balance, and `opened`: the assets whose token account the wallet has (a withdrawal
        needs it: the bridge never makes one, bridge.token_account_missing)."""
        out = dict(sol=int(self.rpc.call('getBalance', wallet, dict(commitment='confirmed'))['value']), opened=[])
        for asset in self.assets:
            r = self.rpc.call('getAccountInfo', b58encode(self.wallet_account(asset, wallet)),
                              dict(encoding='base64', commitment='confirmed'))
            data = base64.b64decode(r['value']['data'][0]) if r['value'] else b''
            out[asset] = struct.unpack_from('<Q', data, 64)[0] if len(data) >= 72 else 0
            if r['value']:
                out['opened'].append(asset)
        return out

    def mint_authorities(self):
        """asset -> its mint's mint authority now (32 bytes; None when the mint has none), as of confirmed: one
        getMultipleAccounts call (an SPL or Token-2022 mint: COption<Pubkey> at bytes 0..36)."""
        names = list(self.assets)
        rows = self.rpc.call('getMultipleAccounts', [b58encode(self.assets[a]['mint']) for a in names],
                             dict(encoding='base64', commitment='confirmed'))['value']
        out = {}
        for asset, row in zip(names, rows):
            data = base64.b64decode(row['data'][0]) if row else b''
            out[asset] = data[4:36] if len(data) >= 36 and struct.unpack_from('<I', data, 0)[0] == 1 else None
        return out

    def faucet(self, wallet, amounts, sol_floor=10_000_000, sol_top_up=50_000_000, report=None):
        """TEST tokens for a site wallet on devnet: `amounts` of each dev mint the wallet holds less than (its token
        account made where it has none), and devnet SOL when it holds less than a deposit's fees and rent. Signed and
        paid by the mints' authority (`testMintAuthority`), never the release payer. Refused on any cluster but
        devnet, without the mint authority, and when the wallet already holds all of it (nothing is paid for a
        wallet that has its tokens and SOL: review of 1 December, finding 7).
        Only the mints whose mint authority is `testMintAuthority` now are minted: a mint with another authority (the
        carryover devnet program's AMBA(dev), HuwHXTRb..., whose authority is the deployer) is left out, so the rest
        (USDC, SOL) still goes, in place of one transaction that fails at that mint's MintTo (OwnerMismatch). The
        assets left out are listed in `report['notMintable']` (a dict the caller passes)."""
        if self.cluster != 'devnet':
            raise B.Refused('the test faucet runs on devnet only')
        minter = self.mint_authority
        if minter is None:
            raise B.Refused('no test mint authority (testMintAuthority) is configured: no faucet')
        owner = key(wallet)
        held = self.wallet_balances(wallet)
        authority = self.mint_authorities()
        not_mintable = sorted(a for a in amounts if authority.get(a) != minter.public)
        if report is not None:
            report['notMintable'] = not_mintable
        ixs = []
        for asset, amount in amounts.items():
            if held.get(asset, 0) >= amount or asset in not_mintable:
                continue                       # holds its test tokens already (or the faucet's key cannot mint it)
            a = self.assets[asset]
            address = ata(owner, a['mint'], a['token_program'])
            if self.account(address, 'confirmed') is None:
                ixs.append(self.create_ata(asset, owner, funder=minter))
            ixs.append((a['token_program'], [(a['mint'], False, True), (address, False, True),
                                             (minter.public, True, False)], bytes([7]) + struct.pack('<Q', amount)))
        if held['sol'] < sol_floor:
            ixs.append((SYSTEM, [(minter.public, True, True), (owner, False, True)],
                        struct.pack('<IQ', 2, sol_top_up)))
        if not ixs:
            raise B.Refused('this wallet already holds its test tokens and devnet SOL' +
                            (f' (the faucet cannot mint {", ".join(not_mintable)})' if not_mintable else ''))
        return self.send(ixs, [], payer=minter)

    def prepare_deposit(self, asset, wallet, who, amount):
        """An unsigned Deposit for a browser wallet (it pays the fee and a new ledger's rent): the transaction with
        an empty signature, base64. `submit` sends it on once signed."""
        owner = key(wallet)
        accounts = self.deposit_accounts(asset, owner, who)
        data = bytes([2]) + who + struct.pack('<Q', amount)
        blockhash = key(self.rpc.call('getLatestBlockhash', dict(commitment='confirmed'))['value']['blockhash'])

        class Unsigned:
            public = owner

            @staticmethod
            def sign(_):
                return bytes(64)
        return base64.b64encode(transaction([(self.program_id, accounts, data)], Unsigned, [Unsigned], blockhash)).decode()

    def deposit_accounts(self, asset, owner, who):
        """The bridge program's Deposit accounts, in order: [(account, signer, writable)]."""
        a = self.assets[asset]
        return [(owner, True, True), (ata(owner, a['mint'], a['token_program']), False, True), (a['mint'], False, False),
                (self.mint_state(asset), False, True), (self.vault(asset), False, True),
                (self.ledger(asset, who), False, True), (a['token_program'], False, False), (SYSTEM, False, False)]

    def is_deposit(self, message):
        """Whether a signed message is one Deposit as `prepare_deposit` makes it, whatever the wallet added to guard it
        (LIGHTHOUSE_PROGRAM, COMPUTE_BUDGET_PROGRAM) and however it ordered the accounts. Judged by what it does, not by
        remembering it: until 13 December only the exact bytes prepared since the last restart passed, so a wallet that
        adds its guards (Phantom) and a deposit signed before a restart were refused."""
        try:
            signers, keys, writable, instructions = parse_message(message)
        except ValueError:
            return False
        guards = {key(LIGHTHOUSE_PROGRAM), key(COMPUTE_BUDGET_PROGRAM)}
        deposits = [i for i in instructions if i[0] not in guards]
        if signers != 1 or len(deposits) != 1:
            return False
        program, accounts, data = deposits[0]
        if program != self.program_id or len(data) != 41 or data[0] != 2 or not struct.unpack_from('<Q', data, 33)[0]:
            return False
        for asset in self.assets:
            expected = self.deposit_accounts(asset, keys[0], data[1:33])
            if accounts == [k for k, _, _ in expected]:
                # Only the Deposit's own accounts may be written, whatever was added.
                return writable == {k for k, _, w in expected if w}
        return False

    def submit(self, signed_b64):
        """Send a browser-signed transaction, only when it is a Deposit into this bridge (`is_deposit`)."""
        tx = base64.b64decode(signed_b64)
        if len(tx) < 66 or tx[0] != 1 or not self.is_deposit(tx[65:]):
            raise B.Refused('Your wallet changed the deposit. Try again, or use another wallet.')
        signature = self.rpc.call('sendTransaction', base64.b64encode(tx).decode(),
                                  dict(encoding='base64', preflightCommitment='confirmed'))
        for _ in range(60):
            status = self.rpc.call('getSignatureStatuses', [signature])['value'][0]
            if status and status.get('err'):
                raise B.Refused(f'transaction {signature} failed: {status["err"]}')
            if status and status.get('confirmationStatus') in ('confirmed', 'finalized'):
                return signature
            time.sleep(1)
        raise RuntimeError(f'transaction {signature} not confirmed in 60 s')

    def describe(self):
        return dict(cluster=self.cluster, program=b58encode(self.program_id),
                    assets={a: dict(mint=b58encode(v['mint']), tokenProgram=b58encode(v['token_program']),
                                    decimals=B.ASSETS[a]) for a, v in self.assets.items()})


class ClaimsReader:
    """Read-only: the carryover program's claims on a cluster where the gateway runs no bridge of its own (production:
    the validators' bridge holds USDC only), for the credit pool's carryover lines (carryover.Carryover). Mainnet is
    allowed (nothing is ever sent; no key is held). Reads: the claims (ACRYCLM1 logs of the program's finalized
    transactions), an entry, the AMBA ledgers' staked part, the carryover's totals. Before the program's v2 is set up
    (no config, no claims: v1 on mainnet today) every read finds nothing and fails nothing."""
    poll_s = 60.0
    commitment = 'finalized'

    def __init__(self, program, amba_mint, rpc):
        self.rpc_spec = rpc
        self.rpc = Rpc(rpc)
        self.program_id = key(program)
        self.assets = {'AMBA': dict(mint=key(amba_mint))}
        self.config_pda = find_pda([b'config'], self.program_id)[0]
        self.claim_log = dict(newest=None, records=[], seen=set())
        self.cache = {}

    account = DevnetSolana.account
    ledger = DevnetSolana.ledger
    ledgers = DevnetSolana.ledgers
    ledger_carry = DevnetSolana.ledger_carry
    ledger_free = DevnetSolana.ledger_free
    stakes = DevnetSolana.stakes
    carry = DevnetSolana.carry
    entry = DevnetSolana.entry
    claims = DevnetSolana.claims

    def backing(self, asset):
        """The carryover's totals as FakeSolana.backing's keys (no vault read: this reader holds no mint state). From
        what the last poll read (no RPC here: the views call it on every request); the config at most once a poll."""
        claims = [c for c in self.claim_log['records']]
        out = dict(claimed=len(claims), stakedTotal=sum(c['staked'] for c in claims))
        if time.monotonic() >= self.cache.get('carry_due', 0.0):
            self.cache['carry_due'] = time.monotonic() + self.poll_s
            try:
                self.cache['carry'] = self.carry()
            except Exception:  # noqa: BLE001 - a view: the last one read stands
                pass
        carry = self.cache.get('carry')
        if carry is not None and carry['mint'] == self.assets['AMBA']['mint']:
            out.update(unclaimed=carry['entitled'] - carry['claimed'], entitledTotal=carry['entitled'],
                       claimedTotal=carry['claimed'], sealed=carry['sealed'], entries=carry['entries'])
        return out
