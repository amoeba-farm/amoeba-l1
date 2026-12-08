"""USDC and AMBA on the L1, backed 1:1 on Solana: the service's dev phase (docs/bridge.md).

A unit of cash on the L1 is a claim on one base unit of the token locked in the Solana program
`amoeba_bridge` (USDC 10^-6, AMBA 10^-9). Both directions are differences of monotone totals:

- in: the program's `Ledger[mint][recipient].deposited` (only grows) is read from Solana; what it grew by
  lands in the account's cash here; moving cash into a market sends that market the account's total moved in
  (`OP_DEPOSIT` through the dev chain's test faucet: the market credits `total - received`, so a resend
  credits nothing);
- out: a market withdraw (`OP_WITHDRAW`, root-signed) raises the market's committed `sent`, which returns to
  cash; a withdrawal from cash raises the account's outbound total, and the release message
  (domain, program, mint, recipient, outbound total after, amount, destination, attester set version) is
  signed by the attesters and submitted to Solana, which pays it once and in order.
- destination (docs/bridge.md): a market withdraw names where it is paid. Its
  `reserved[1..2]` carry `destination_commitment(destination)`, inside the root-signed bytes; a withdrawal
  that comes from such a committed request records its bytes, and a release is signed only for the
  destination they commit to (`check_withdraw_request`). A market withdraw with no commitment (zero: the
  move back to cash) authorizes no release by itself.

Here the gateway is the cash list (not on the chain yet) and the one attester (TEST key from a public recipe,
threshold 1); on a real chain the validators import the Solana totals and sign the releases. The cash
of an account is derived, never stored:

    cash = inbound - outbound + sum over markets (committed sent) - sum over markets (moved in)

`FakeSolana` (TEST ONLY) stands in for the program on a Solana chain: a JSON file with the program's state
and the same release checks, used until a Solana dev chain exists (root AGENTS.md: the loopback validator is
held off for now).

The carryover (docs/bridge.md): the carryover program becomes this bridge, one program with
amoeba_bridge's accounts and release message, its AMBA vault the drained stake pool's. Before Seal the authority adds
one entry per Solana owner (amount = staked principal + rewards, staked = the principal, unbond_ts); the owner's
Claim{recipient} adds the entry to Ledger[AMBA][recipient]: deposited += amount, staked += staked (both only grow),
unbond_ts kept. On the L1 the staked part arrives staked in the credit pool (its `carryover` line, carryover.py) and
the rest, deposited - staked, is the account's AMBA cash here; leaving is one path for both, the bridge's release.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import time
import traceback

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

RECIPIENT_DOMAIN = b'amoeba/bridge/recipient/v1'
DESTINATION_DOMAIN = b'amoeba/withdraw-destination/v1'
RELEASE_DOMAIN = b'amoeba/bridge/release/v1'
ASSETS = {'USDC': 6, 'AMBA': 9}       # decimals of the Solana mints; one L1 unit is one base unit
MARKET_ASSET = 'USDC'                 # markets hold USDC collateral; AMBA waits for the staking list
POLL_S = 0.5
ATTESTER_RECIPE = b'amoeba/dev-bridge/attester/v1'   # TEST ONLY: a public recipe, as the chain's test keys
B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'


def sha(data):
    return hashlib.sha256(data).digest()


def b58decode(text):
    n = 0
    for ch in text:
        n = n * 58 + B58.index(ch)
    raw = n.to_bytes((n.bit_length() + 7) // 8, 'big') if n else b''
    return b'\0' * (len(text) - len(text.lstrip('1'))) + raw


def address(text):
    """A Solana address (base58 of exactly 32 bytes) as its bytes; ValueError for anything else. Every destination is
    checked with this before a request is signed, sent or recorded: a name that is no address could never be paid, and
    its record stopped every later release (review of 1 December, finding 1)."""
    text = text if isinstance(text, str) else ''
    raw = None
    if 32 <= len(text) <= 44:
        try:
            raw = b58decode(text)
        except ValueError:
            raw = None
    if raw is None or len(raw) != 32:
        raise ValueError(f'{text[:64]!r} is not a Solana address (base58, 32 bytes)')
    return raw


def key32(text):
    """A destination (a Solana token account) as its 32 bytes: address(), as strict as bridge_solana.key. There is no
    fallback for names any more (FakeSolana is as strict as the cluster); tests name their wallets with test_address."""
    return address(text)


def test_address(name):
    """TEST: a stand-in wallet's address: base58 of sha256(domain || name), a well-formed 32-byte address."""
    return b58encode(sha(b'amoeba/bridge/test-address/v1' + name.encode()))


def b58encode(raw):
    n = int.from_bytes(raw, 'big')
    out = ''
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return '1' * (len(raw) - len(raw.lstrip(b'\0'))) + out


MAX_ATTESTERS = 16                    # amoeba_bridge state.rs MAX_ATTESTERS
SET_ATTESTERS = 4                     # BridgeInstruction::SetAttesters (borsh enum index)


def set_attesters_data(attesters, threshold):
    """`SetAttesters { attesters: Vec<Attester { key, weight: u16 }>, threshold: u32 }`, borsh."""
    return bytes([SET_ATTESTERS]) + struct.pack('<I', len(attesters)) + b''.join(
        key + struct.pack('<H', weight) for key, weight in attesters) + struct.pack('<I', threshold)


def check_set(attesters, threshold):
    """amoeba_bridge state.rs check_set: 1..16 distinct keys, weights >= 1, threshold 1..total weight."""
    keys = [k for k, _ in attesters]
    total = sum(w for _, w in attesters)
    return (0 < len(attesters) <= MAX_ATTESTERS and len(set(keys)) == len(keys) and all(0 < w < 1 << 16 for _, w in
            attesters) and 0 < threshold <= total)


def attester_plan(current, threshold, cards, known):
    """The SetAttesters that makes Solana's attester set name the validators' bridge keys as their cards report them
    (docs/keys-and-identity.md). `current` {key: weight} and `threshold`: Solana's set; `cards`
    {validator: {key, ...}}: the bridge keys the cards of every open term report (one a validator, two while one
    market still runs a term from before that validator's holder restarted); `known` {validator: {key, ...}}: every
    bridge key a validator's cards ever reported (and the recipe validators'). A known validator key in the set that
    no card reports now is that validator's old key: it goes, and the validator's new key takes its weight (1 for a
    validator with no old key in the set). Every other attester (dev's gateway attester) and the threshold stay.
    Returns None when the set already names every reported key and no old one, else the plan:
    {attesters: [(key, weight)], threshold, added: [(validator, key)], removed: [(validator, key)], valid}."""
    reported = set().union(*cards.values()) if cards else set()
    old = {v: [k for k in known.get(v, ()) if k in current and k not in reported] for v in cards}
    removed = [(v, k) for v, keys in old.items() for k in keys]
    added = [(v, k) for v, keys in sorted(cards.items()) for k in sorted(keys) if k not in current]
    if not removed and not added:
        return None
    gone = {k for _, k in removed}
    attesters = [(k, w) for k, w in current.items() if k not in gone]
    for v, key in added:
        weights = [current[k] for k in old.get(v, ())]
        attesters.append((key, weights[0] if len(set(weights)) == 1 else 1))
    return dict(attesters=attesters, threshold=threshold, added=added, removed=removed,
                valid=check_set(attesters, threshold))


def recipient(root_public):
    """An L1 account as the bridge names it: its root key, so the same across terms and geneses."""
    return sha(RECIPIENT_DOMAIN + root_public)


def destination_commitment(destination32):
    """A CASH withdraw's reserved[1..2] (16 bytes, little-endian words): the first 16 bytes of
    sha256(DESTINATION_DOMAIN || the 32-byte destination, a Solana token account)."""
    if len(destination32) != 32:
        raise ValueError('a destination is 32 bytes')
    return sha(DESTINATION_DOMAIN + destination32)[:16]


CASH_KIND, OP_DEPOSIT, OP_WITHDRAW, HEADER_BYTES = 9, 8, 9, 104   # auth_wire.cuh (CASH), tc.cuh (ops), the header
# A paired root's CASH request and its pieces (auth.cuh: Admission RETRY 1, BACKUP_REFUSED 20; ControlResult
# AWAITING_BACKUP 4; docs/keys-and-identity.md).
RETRY_ADMISSION, BACKUP_REFUSED_ADMISSION, AWAITING_BACKUP = 1, 20, 4


def check_withdraw_request(request, account, amount, destination):
    """Refused unless `request` (a committed request's bytes, as the gateway's ledger keeps them) is a CASH
    withdraw of `account` for `amount` whose destination commitment is `destination`'s."""
    if len(request) < HEADER_BYTES + 64:
        raise Refused('the withdraw request is too short')
    kind, _, who = (int.from_bytes(request[64 + 4 * i:68 + 4 * i], 'little') for i in range(3))
    body = request[HEADER_BYTES:HEADER_BYTES + 64]
    if kind != CASH_KIND or body[1] != OP_WITHDRAW or who != account:
        raise Refused("the request is not this account's withdraw")
    if int.from_bytes(body[40:48], 'little') != amount:
        raise Refused('the withdraw request names another amount')
    if body[48:64] != destination_commitment(key32(destination)):
        raise Refused('the withdraw request commits to another destination')


def check_cash_request(request, account, market, op, amount, destination=None):
    """Refused unless `request` (an account's own signed request, not yet sent) is a CASH `op` of `account` in
    `market` for `amount`, committing to `destination` (a withdraw to Solana) or to none (a deposit, a move back to
    cash)."""
    if len(request) < HEADER_BYTES + 64:
        raise Refused('the cash request is too short')
    kind, in_market, who = (int.from_bytes(request[64 + 4 * i:68 + 4 * i], 'little') for i in range(3))
    body = request[HEADER_BYTES:HEADER_BYTES + 64]
    if kind != CASH_KIND or body[1] != op or who != account or in_market != market:
        raise Refused("the request is not this account's cash request for this market")
    if int.from_bytes(body[40:48], 'little') != amount:
        raise Refused('the cash request names another amount')
    if body[48:64] != (bytes(16) if destination is None else destination_commitment(key32(destination))):
        raise Refused('the cash request commits to another destination')


def release_message(program, mint, who, outbound_after, amount, destination, set_version):
    return (RELEASE_DOMAIN + program + mint + who + outbound_after.to_bytes(8, 'little') +
            amount.to_bytes(8, 'little') + destination + set_version.to_bytes(8, 'little'))


def attester_key():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    key = Ed25519PrivateKey.from_private_bytes(sha(ATTESTER_RECIPE))
    return key, key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


class Refused(Exception):
    pass


# Back-off between tries of a release Solana refused or that failed (review of 1 December, finding 1: a refused record
# was sent again on every pass, about 6 RPC calls a second, for ever). Not a limit on what is paid: the record waits 4 s,
# doubling up to 10 minutes, between tries, and a restart of the gateway tries every record again at once.
RELEASE_RETRY_S, RELEASE_RETRY_MAX_S = 4.0, 600.0


class Retry:
    """When each owed release may be tried again: key -> (failures, monotonic time it is due)."""

    def __init__(self):
        self.state = {}

    def due(self, key, now):
        entry = self.state.get(key)
        return entry is None or now >= entry[1]

    def failed(self, key, now):
        n = self.state.get(key, (0, 0.0))[0] + 1
        delay = min(RELEASE_RETRY_MAX_S, RELEASE_RETRY_S * 2 ** (n - 1))
        self.state[key] = (n, now + delay)
        return n, delay

    def ok(self, key):
        self.state.pop(key, None)


def solana_attesters(source):
    """Solana's attester set: ({public: weight}, threshold), from a fake chain's file or a cluster's Config account."""
    state = source.read() if hasattr(source, 'read') else None
    if state is not None:
        return {bytes.fromhex(a): w for a, w in state['attesters']}, state['threshold']
    return source.attesters()


def payable(destination):
    """None, or why a recorded destination can never be paid (it is no address): such a record is kept and alerted,
    never sent (its account's later releases wait behind it: Solana pays an account's releases in order)."""
    try:
        address(destination)
        return None
    except ValueError as error:
        return str(error)


class FakeSolana:
    """TEST ONLY: `amoeba_bridge` on a Solana chain, as a JSON file (one writer at a time, flock). The release
    checks are the program's: attester weight at the threshold under the current set version, each attester
    once, `outbound_after - amount == released`, amount > 0 and within the vault."""
    poll_s = POLL_S


    def __init__(self, path, attesters=None, threshold=1):
        self.path = Path(path)
        self.lock_path = self.path.with_suffix('.lock')
        with self.locked() as s:
            if not s:
                s.update(program=sha(b'FAKE amoeba_bridge').hex(), set_version=0, threshold=threshold,
                         attesters=[[a.hex(), w] for a, w in (attesters or [])],
                         mints={a: dict(mint=sha(b'FAKE mint ' + a.encode()).hex(), decimals=d, vault=0,
                                        deposited_total=0, released_total=0) for a, d in ASSETS.items()},
                         ledgers={a: {} for a in ASSETS}, wallets={a: {} for a in ASSETS}, releases=[])

    @contextlib.contextmanager
    def locked(self):
        with open(self.lock_path, 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(self.path.read_text()) if self.path.exists() else {}
            before = json.dumps(state, sort_keys=True)
            yield state
            if json.dumps(state, sort_keys=True) != before:
                draft = self.path.with_suffix('.tmp')
                draft.write_text(json.dumps(state, indent=1))
                draft.replace(self.path)

    def read(self):
        with self.locked() as s:
            return json.loads(json.dumps(s))

    def program(self):
        return bytes.fromhex(self.read()['program'])

    def mint(self, asset):
        return bytes.fromhex(self.read()['mints'][asset]['mint'])

    def fund(self, asset, wallet, amount):
        """A test wallet's token balance (a localnet mint's airdrop)."""
        with self.locked() as s:
            w = s['wallets'][asset]
            w[wallet] = w.get(wallet, 0) + amount

    def deposit(self, asset, wallet, who, amount):
        """A test wallet's deposit into custody."""
        with self.locked() as s:
            return self.apply_deposit(s, asset, wallet, who, amount)

    @staticmethod
    def apply_deposit(s, asset, wallet, who, amount):
        if amount <= 0:
            raise Refused('amount is zero')
        w = s['wallets'][asset]
        if w.get(wallet, 0) < amount:
            raise Refused('the wallet holds less than the amount')
        w[wallet] -= amount
        m = s['mints'][asset]
        m['vault'] += amount
        m['deposited_total'] += amount
        ledger = s['ledgers'][asset].setdefault(who.hex(), dict(deposited=0, released=0))
        ledger['deposited'] += amount
        return ledger['deposited']

    def ledgers(self, asset, recipients=None):
        wanted = None if recipients is None else {w.hex() for w in recipients}
        return {bytes.fromhex(k): (v['deposited'], v['released']) for k, v in self.read()['ledgers'][asset].items()
                if wanted is None or k in wanted}

    # -- the carryover (the authority's entries, the owners' claims) --
    def carryover(self, s):
        return s.setdefault('carryover', dict(entries={}, sealed=False, entitled_total=0, claimed_total=0, slot=1_000))

    def fund_carryover(self, amount):
        """TEST: the AMBA vault already holds the drained stake pool's AMBA (unclaimed until claimed)."""
        with self.locked() as s:
            s['mints']['AMBA']['vault'] += amount

    def add_entry(self, owner, amount, staked, unbond_ts):
        """`AddEntry{owner, amount, staked, unbond_ts}` (the authority's): before Seal only, one per owner."""
        address(owner)
        if amount <= 0 or not 0 <= staked <= amount:
            raise Refused('amount is zero or staked is above it')
        with self.locked() as s:
            co = self.carryover(s)
            if co['sealed']:
                raise Refused('sealed: entries are fixed')
            if owner in co['entries']:
                raise Refused('that owner has an entry')
            co['entries'][owner] = dict(amount=amount, staked=staked, unbond_ts=unbond_ts, recipient=None)
            co['entitled_total'] += amount

    def seal(self):
        """`Seal`: refused unless the vault's AMBA beyond the ledgers covers every entry."""
        with self.locked() as s:
            co, m = self.carryover(s), s['mints']['AMBA']
            if co['entitled_total'] - co['claimed_total'] > m['vault'] - (m['deposited_total'] - m['released_total']):
                raise Refused('the entries are more than the vault holds')
            co['sealed'] = True

    def claim(self, owner, who):
        """`Claim{recipient}` signed by `owner` (TEST: the caller stands for the owner's wallet signature): the entry
        into Ledger[AMBA][recipient] (deposited += amount, staked += staked; a claim with a staked part sets unbond_ts
        to its own, as the program does), and its record (the program's ACRYCLM1 log). Returns the ledger's deposited."""
        with self.locked() as s:
            co = self.carryover(s)
            if not co['sealed']:
                raise Refused('not sealed')
            e = co['entries'].get(owner)
            if e is None:
                raise Refused('no entry for that owner')
            if e['recipient'] is not None:
                raise Refused('claimed already')
            e['recipient'] = who.hex()
            co['slot'] += 1
            co['claimed_total'] += e['amount']
            m = s['mints']['AMBA']
            m['deposited_total'] += e['amount']
            ledger = s['ledgers']['AMBA'].setdefault(who.hex(), dict(deposited=0, released=0))
            ledger['deposited'] += e['amount']
            ledger['staked'] = ledger.get('staked', 0) + e['staked']
            if e['staked']:
                ledger['unbond_ts'] = e['unbond_ts']
            ledger.setdefault('claims', []).append(dict(owner=owner, amount=e['amount'], staked=e['staked'],
                                                        unbond_ts=e['unbond_ts'], deposited=ledger['deposited'],
                                                        staked_total=ledger['staked'], slot=co['slot']))
            return ledger['deposited']

    def stakes(self, asset, recipients=None):
        """recipient -> its ledger's staked (the part of deposited a carryover claim brought in as stake)."""
        return {who: v for who, v in self._ledger_field(asset, recipients, 'staked').items() if v}

    def claims(self, recipients=None):
        """recipient -> its carryover claims in order: [{owner, amount, staked, unbond_ts, deposited, staked_total,
        slot}] (the program's ACRYCLM1 logs)."""
        return {who: v for who, v in self._ledger_field('AMBA', recipients, 'claims').items() if v}

    def _ledger_field(self, asset, recipients, field):
        wanted = None if recipients is None else {w.hex() for w in recipients}
        return {bytes.fromhex(k): v.get(field) for k, v in self.read()['ledgers'][asset].items()
                if wanted is None or k in wanted}

    def entry(self, owner):
        return self.carryover(self.read())['entries'].get(owner)

    def released(self, asset, who):
        return self.ledgers(asset).get(who, (0, 0))[1]

    def set_version(self):
        return self.read()['set_version']

    def release(self, asset, who, outbound_after, amount, destination, signatures):
        """`Release` with its Ed25519 signature-verify instructions: [(attester public, signature)]. As strict as the
        cluster (bridge_solana.DevnetSolana.release): a destination that is no address raises ValueError before
        anything is sent, and one that is no token account of the mint is refused (TEST: `not_token_accounts`, and a
        wallet's derived token account that was never created)."""
        dest = address(destination)
        if len(who) != 32 or not 0 < amount <= outbound_after < 1 << 64:
            raise Refused('invalid recipient, amount or cumulative release')
        with self.locked() as s:                  # (TEST: counted apart, a refusal below writes nothing)
            s['release_attempts'] = s.get('release_attempts', 0) + 1
        with self.locked() as s:
            if destination in s.get('not_token_accounts', []):
                raise Refused('the destination is not a token account of the mint (InvalidAccountData)')
            if any(destination in accounts for mint, accounts in s.get('derived_accounts', {}).items() if mint != asset):
                raise Refused('the destination token account belongs to a different mint')
            derived = s.get('derived_accounts', {}).get(asset, {})
            if destination in derived and not derived[destination]:
                raise Refused('the destination token account does not exist (AccountNotInitialized)')
            m = s['mints'][asset]
            message = release_message(bytes.fromhex(s['program']), bytes.fromhex(m['mint']), who, outbound_after,
                                      amount, dest, s['set_version'])
            weights = {bytes.fromhex(a): w for a, w in s['attesters']}
            weight, seen = 0, set()
            for public, signature in signatures:
                if public in seen or public not in weights:
                    raise Refused('a signer is not an attester or signs twice')
                try:
                    Ed25519PublicKey.from_public_bytes(public).verify(signature, message)
                except InvalidSignature:
                    raise Refused('a signature does not verify') from None
                seen.add(public)
                weight += weights[public]
            if weight < s['threshold']:
                raise Refused('attester weight below the threshold')
            ledger = s['ledgers'][asset].get(who.hex(), dict(deposited=0, released=0))
            if amount <= 0 or outbound_after - amount != ledger['released']:
                raise Refused('not the next release of this account (replayed or out of order)')
            if amount > m['vault']:
                raise Refused('the vault holds less than the amount')
            if amount > m['deposited_total'] - m['released_total']:
                raise Refused('mint accounted backing is below the release amount')
            s['ledgers'][asset][who.hex()] = ledger
            m['vault'] -= amount
            m['released_total'] += amount
            ledger['released'] = outbound_after
            w = s['wallets'][asset]
            w[destination] = w.get(destination, 0) + amount
            s['releases'].append(dict(asset=asset, recipient=who.hex(), outbound_after=outbound_after, amount=amount,
                                      destination=destination))

    # -- a site wallet's token account (as DevnetSolana: derived, made by the payer only for a committed withdrawal) --
    RENT = 2_039_280                  # a token account's rent-exempt lamports (what the payer spends making one)

    def wallet_account(self, asset, wallet):
        """The wallet's token account for the mint (TEST: sha256 of mint and owner, as an ATA is a PDA of both); its
        32 bytes. Pure: makes nothing."""
        owner = address(wallet)
        raw = sha(b'FAKE ata' + self.mint(asset) + owner)
        with self.locked() as s:
            s.setdefault('derived_accounts', {}).setdefault(asset, {}).setdefault(b58encode(raw), False)
        return raw

    def ensure_wallet_account(self, asset, wallet):
        """Make the wallet's token account if it has none (the payer pays its rent: counted in `payer_rent`)."""
        name = b58encode(self.wallet_account(asset, wallet))
        with self.locked() as s:
            derived = s['derived_accounts'][asset]
            if not derived[name]:
                derived[name] = True
                s['payer_rent'] = s.get('payer_rent', 0) + self.RENT
        return name

    def set_attesters(self, attesters, threshold):
        """`SetAttesters` (the bridge authority's): the program's check_set, then the new set and set_version + 1."""
        if not check_set(attesters, threshold):
            raise Refused('not a valid attester set')
        with self.locked() as s:
            s['attesters'] = [[k.hex(), w] for k, w in attesters]
            s['threshold'] = threshold
            s['set_version'] += 1
            return s['set_version']

    def set_attesters_instruction(self, attesters, threshold):
        return dict(programId=self.read()['program'], accounts=[dict(name='authority', signer=True, writable=False),
                                                                 dict(name='config', signer=False, writable=True)],
                    data=set_attesters_data(attesters, threshold).hex())

    def backing(self, asset):
        s = self.read()
        m = s['mints'][asset]
        ledgers = s['ledgers'][asset].values()
        out = dict(vault=m['vault'], depositedTotal=m['deposited_total'], releasedTotal=m['released_total'],
                   ledgersOutstanding=sum(v['deposited'] - v['released'] for v in ledgers))
        co = s.get('carryover')
        if asset == 'AMBA' and co:
            # The carryover's entries not yet claimed: in the vault, in no ledger.
            out.update(unclaimed=co['entitled_total'] - co['claimed_total'], entitledTotal=co['entitled_total'],
                       claimedTotal=co['claimed_total'], sealed=co['sealed'], entries=len(co['entries']),
                       claimed=sum(1 for e in co['entries'].values() if e['recipient']),
                       stakedTotal=sum(v.get('staked', 0) for v in ledgers))
        return out


class WalletFakeSolana(FakeSolana):
    """Test wallet transport for shared USDC. Use the real legacy Deposit instruction and wallet signature."""
    def prepare_deposit(self, asset, wallet, who, amount):
        import base64
        import bridge_solana as sol
        owner, program, mint, token = address(wallet), self.program(), self.mint(asset), sol.key(sol.TOKEN)
        accounts = [(owner,True,True),(sol.ata(owner,mint,token),False,True),(mint,False,False)]
        for seeds in ([b'mint-state',mint],[b'vault',mint],[b'ledger',mint,who]):
            accounts.append((sol.find_pda(seeds,program)[0],False,True))
        accounts.extend([(token,False,False),(sol.SYSTEM,False,False)])
        class Unsigned:
            public = owner
            @staticmethod
            def sign(message):
                return bytes(64)
        data = bytes([2])+who+struct.pack('<Q',amount)
        tx = sol.transaction([(program,accounts,data)],Unsigned,[Unsigned],os.urandom(32))
        with self.locked() as state:
            state.setdefault('prepared',{})[sha(tx[65:]).hex()] = [asset,wallet,who.hex(),amount]
        return base64.b64encode(tx).decode()

    def submit(self, signed):
        import base64
        tx = base64.b64decode(signed,validate=True)
        with self.locked() as state:
            record = state.get('prepared',{}).get(sha(tx[65:]).hex())
            if not record or tx[:1] != bytes([1]):
                raise Refused('unknown deposit transaction')
            asset,wallet,who,amount = record
            try:
                Ed25519PublicKey.from_public_bytes(address(wallet)).verify(tx[1:65],tx[65:])
            except InvalidSignature:
                raise Refused('invalid wallet signature') from None
            sig = b58encode(tx[1:65])
            paid = state.setdefault('confirmed',{})
            if sig not in paid:
                paid[sig] = self.apply_deposit(state,asset,wallet,bytes.fromhex(who),amount)
            return sig


class Bridge:
    """The cash-list stand-in and the attester, beside the market chains (service.py Hub)."""

    def __init__(self, hub, source, key_cache):
        self.hub, self.source, self.key_cache = hub, source, Path(key_cache)
        self.path = hub.root / 'bridge.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(accounts={})
        signer = getattr(source, 'attester', None)      # a real cluster's attester key file, else the recipe
        self.key, self.public = (signer.private, signer.public) if signer else attester_key()
        # Every attester key the gateway holds (a cluster config's `attesterKeys`: e.g. the carryover program's devnet
        # set, 4 keys of weight 1 at threshold 3); one key otherwise. `sign` takes as many as Solana's set needs.
        self.keys = [(k.private, k.public) for k in getattr(source, 'attester_keys', None) or []] or \
            [(self.key, self.public)]
        self.by_recipient = {}
        self.busy = {}               # account -> lock: one cash request of an account in flight at a time
        self.releasing = threading.Lock()   # one pass over the owed releases at a time (each is sent once)
        self.retry = Retry()

    # -- state --
    def save(self):
        draft = self.path.with_suffix('.tmp')
        draft.write_text(json.dumps(self.state, indent=1))
        draft.replace(self.path)

    def entry(self, account, asset):
        a = self.state['accounts'].setdefault(str(account), {})
        return a.setdefault(asset, dict(inbound=0, outbound=0, to_market={}, withdrawals=[]))

    def recipient_of(self, account):
        """The account's root key as the bridge names it: the key its OPEN installed, else its genesis root."""
        public = getattr(self.hub, 'opened', {}).get(account)
        if public is None:
            public = (self.key_cache / f'root-{account:05}.pub').read_bytes()
        return recipient(public)

    def account_of(self, who):
        if not self.by_recipient:
            for p in sorted(self.key_cache.glob('root-*.pub')):
                self.by_recipient[recipient(p.read_bytes())] = int(p.stem[5:])
        opened = dict(getattr(self.hub, 'opened', {}))     # (a copy in one step; the caller may hold hub.lock)
        for account, public in opened.items():      # an opened slot's key, not its genesis root
            self.by_recipient[recipient(public)] = account
        return self.by_recipient.get(who)

    def account_lock(self, account):
        with self.hub.lock:
            return self.busy.setdefault(account, threading.Lock())

    # -- derived amounts (under hub.lock) --
    @staticmethod
    def market_counters(chain, account):
        """(received, sent) of the account in this market's committed state (the replay of the chain)."""
        return chain.counters(account)

    def pool_flow(self, account):
        """(moved in, returned, carried) of the account's AMBA and the staking pool (credit_gateway.CreditPool.
        bridge_flow: docs/bridge.md), (0, 0, 0) without a pool."""
        credit = getattr(self.hub, 'credit', None)
        if credit is None:
            return 0, 0, 0
        try:
            who = self.recipient_of(account).hex()
        except OSError:
            return 0, 0, 0
        return credit.bridge_flow(who)

    def cash(self, account, asset):
        e = self.entry(account, asset)
        cash = e['inbound'] - e['outbound']
        if asset == MARKET_ASSET:
            for c in self.hub.chains:
                cash += self.market_counters(c, account)[1] - e['to_market'].get(c.symbol, 0)
        if asset == 'AMBA':
            # AMBA moved into the staking pool's free balance (bridge_amba) and back out of it (withdraw_amba: carried
            # AMBA too, once unstaked), as USDC moved to a market and back.
            moved, returned, _ = self.pool_flow(account)
            cash += returned - moved
        return cash

    # -- in --
    def poll(self):
        """Solana's totals into the accounts: what was deposited since, and (for a ledger this state has not
        followed from its start: the recipient is a root key, the same in every state of the dev chain) what
        Solana already paid out. Outbound here never trails Solana's released (each withdrawal raises it
        before its release is sent), so a released above it was paid before this state and is taken as such."""
        changed = False
        for asset in ASSETS:
            known = self.known_recipients()
            # The carryover's staked part arrives staked in the credit pool, not as cash here.
            staked = self.source.stakes(asset, known) if hasattr(self.source, 'stakes') else {}
            for who, (deposited, released) in self.source.ledgers(asset, known).items():
                account = self.account_of(who)
                if account is None:
                    continue
                deposited -= staked.get(who, 0)
                with self.hub.lock:
                    e = self.entry(account, asset)
                    if deposited > e['inbound']:
                        self.hub.log('bridge-in', asset=asset, account=account, credited=deposited - e['inbound'],
                                     inbound=deposited)
                        e['inbound'] = deposited
                        changed = True
                    if released > e['outbound']:
                        e['withdrawals'].append(dict(after=released, amount=released - e['outbound'],
                                                     destination='paid before this state', released=True,
                                                     adopted=True, ms=int(time.time() * 1000)))
                        self.hub.log('bridge-adopted', asset=asset, account=account, released=released,
                                     outbound=e['outbound'])
                        e['outbound'] = released
                        changed = True
        if changed:
            with self.hub.lock:
                self.save()
            self.hub.bump()

    def transfer(self, account, chain, amount, direction, destination=None, request=None, pieces=None):
        """Cash into a market (`in`) or a market's free collateral back to cash (`out`). Returns the request's
        Pending, or None between terms. `destination` (with `out`): the Solana token account the withdraw
        commits to (signed into the request), for a withdrawal to Solana that follows it. `request`: the account's
        own signed CASH request (a deposit of the total moved in, or the withdraw), sent as it is; without one the
        gateway signs with its TEST root (legacy signing). `pieces`: a paired root's 12 SLH_PART requests, sent in
        order after its request (which opens its backup context); the last one's Pending is the request's own reply
        (docs/keys-and-identity.md)."""
        signed = request
        if amount <= 0:
            raise Refused('amount is zero')
        with self.account_lock(account):
            with self.hub.lock:
                if not (chain.term and chain.term.open):
                    return None
                if direction == 'in':
                    if self.cash(account, MARKET_ASSET) < amount:
                        raise Refused('cash is less than the amount')
                    e = self.entry(account, MARKET_ASSET)
                    total = e['to_market'].get(chain.symbol, 0) + amount
                    if signed is not None:
                        check_cash_request(signed, account, chain.market_id, OP_DEPOSIT, total)
                        # Kept, so that a lost deposit is sent again as the account signed it (reconcile).
                        e.setdefault('deposit_requests', {})[chain.symbol] = signed.hex()
                    e['to_market'][chain.symbol] = total
                    self.save()
                    request = signed or chain.cash(account, 'deposit', total)
                elif signed is not None:
                    check_cash_request(signed, account, chain.market_id, OP_WITHDRAW, amount, destination)
                else:
                    request = chain.cash(account, 'withdraw', amount,
                                         None if destination is None else key32(destination))
            # A cash request is root-signed (no session): _submit, not submit, whose session grant on first use
            # would take the root nonce this request was signed with (NONCE_CONFLICT on the cards).
            pend = chain._submit(account, request, f'cash-{direction}')
            if pieces:
                pend = self.submit_pieces(chain, account, pend, pieces)
            outcome = pend.reply.get('outcome') if pend.reply else None
            if direction == 'in' and outcome and outcome.get('status', 0) != 0:
                # The market refused the deposit: the amount goes back to cash (the committed total stands).
                with self.hub.lock:
                    self.entry(account, MARKET_ASSET)['to_market'][chain.symbol] = self.market_counters(chain, account)[0]
                    self.save()
        self.hub.bump()
        return pend

    @staticmethod
    def submit_pieces(chain, account, pend, pieces):
        """A paired root's pieces after its request's Pending `pend`, in order (fixture.send_root, once): when the
        request opened its backup context (applied, AWAITING_BACKUP) or one is open for it already (RETRY), each piece
        until one is refused; the last piece's Pending carries the request's own outcome. Otherwise `pend` as it is
        (refused, or no answer)."""
        reply = pend.reply or {}
        opened = reply.get('admission') == 0 and (reply.get('outcome') or {}).get('control') == AWAITING_BACKUP
        if not (opened or reply.get('admission') == RETRY_ADMISSION):
            return pend
        known = opened
        for part in pieces:
            pend = chain._submit(account, part, 'cash-slh-part')
            admission = (pend.reply or {}).get('admission')
            if admission == 0:
                known = True
                continue
            if admission == BACKUP_REFUSED_ADMISSION and not known:
                continue                       # an open context took it already
            break
        return pend

    # -- out --
    def replay_faults(self):
        """The markets whose open term's replay disagrees with the chain (a mismatch, a row it refused). Hub lock."""
        return [c.symbol for c in self.hub.chains if c.term is not None and c.term.mismatches]

    def withdraw(self, account, asset, amount, destination, request=None, wallet=None, tag=None):
        """Cash out to Solana. `request`: the committed market withdraw (its bytes) this withdrawal pays out;
        it must commit to `destination` (and name this account and amount), and authorizes one withdrawal. `wallet`:
        the owner of `destination` when it is that wallet's derived token account, made (the payer pays its rent)
        only when this withdrawal is released, never for a request that was not checked and recorded. `tag`: what
        authorized it when no request did (the staking pool's withdraw_amba line: `pool:<position>`, root-signed with
        its destination); a tag is paid out once."""
        if asset not in ASSETS:
            raise Refused(f'asset is one of {sorted(ASSETS)}')
        if amount <= 0:
            raise Refused('amount is zero')
        address(destination)         # ValueError: no address, nothing signed or recorded
        if request is not None:
            check_withdraw_request(request, account, amount, destination)
        self.poll()                  # Solana's latest totals first (a payout made before this state counts)
        with self.account_lock(account), self.hub.lock:
            # Cash is derived from the replay of every market. While one market's replay disagrees with the chain
            # (counted a mismatch, alerted by the watcher as outcome-mismatch), cash may be wrong, so nothing leaves
            # for Solana until that term ends (its end keeps the chain's state).
            faults = self.replay_faults()
            if faults:
                raise Refused(f"the gateway's replay of {', '.join(faults)} disagrees with the chain this term: "
                              'withdrawals to Solana wait for the next term')
            if self.cash(account, asset) < amount:
                raise Refused('cash is less than the amount')
            e = self.entry(account, asset)
            if request is not None and any(w.get('request') == request.hex() for w in e['withdrawals']):
                raise Refused('that withdraw request was paid out already')
            if tag is not None and any(w.get('tag') == tag for w in e['withdrawals']):
                raise Refused('that tag was paid out already')
            after = e['outbound'] + amount
            e['outbound'] = after
            w = dict(after=after, amount=amount, destination=destination, released=False, ms=int(time.time() * 1000))
            if request is not None:
                w['request'] = request.hex()
            if tag is not None:
                w['tag'] = tag
            if wallet is not None:
                w['wallet'] = wallet
            e['withdrawals'].append(w)
            self.save()
        self.release_pending()
        with self.hub.lock:
            return shown(w)

    def sign(self, asset, who, w, account=None):
        """The attesters' signatures on a release; refused for a destination its withdraw request does not
        commit to. With one key, its signature; with several, those of the keys in Solana's attester set, in order,
        until their weight reaches its threshold (no more: the Ed25519 instruction and the transaction stay small)."""
        if w.get('request') is not None:
            check_withdraw_request(bytes.fromhex(w['request']), self.account_of(who) if account is None else account,
                                   w['amount'], w['destination'])
        message = release_message(self.source.program(), self.source.mint(asset), who, w['after'], w['amount'],
                                  key32(w['destination']), self.source.set_version())
        keys = self.keys
        if len(keys) > 1:
            weights, threshold = solana_attesters(self.source)
            chosen, weight = [], 0
            for private, public in keys:
                if weight < threshold and weights.get(public, 0) > 0:
                    chosen.append((private, public))
                    weight += weights[public]
            if weight < threshold:
                raise Refused(f'the gateway holds attester weight {weight} of Solana\'s set, below its threshold '
                              f'{threshold}')
            keys = chosen
        return [(public, private.sign(message)) for private, public in keys]

    def release_pending(self):
        """Every withdrawal not yet paid on Solana, in order per account (a refused one waits for the next poll)."""
        with self.releasing:
            self._release_pending()

    def _release_pending(self):
        """One pass. Each record on its own: one that fails never stops another account's (it stopped every later
        release: review of 1 December, finding 1). A record Solana refuses, or that fails (an RPC error), is tried
        again after a back-off (Retry); one whose destination is no address is never sent (`failed`, logged
        bridge-release-failed, counted in /v1/l1/backing's stuckReleases, which the watcher alerts on). An account's
        later records wait behind its first unpaid one: Solana pays them in order."""
        with self.hub.lock:
            work = [(int(a), asset, w) for a, assets in self.state['accounts'].items()
                    for asset, e in assets.items() for w in e['withdrawals'] if not w['released']]
        now, blocked = time.monotonic(), set()
        for account, asset, w in sorted(work, key=lambda x: (x[0], x[1], x[2]['after'])):
            key = (account, asset, w['after'], w['destination'])
            if (account, asset) in blocked or w.get('failed') or not self.retry.due(key, now):
                blocked.add((account, asset))
                continue
            why = payable(w['destination'])
            if why is not None:
                with self.hub.lock:
                    w['failed'] = why
                    self.save()
                self.hub.log('bridge-release-failed', asset=asset, account=account, after=w['after'], error=why)
                blocked.add((account, asset))
                continue
            try:
                who = self.recipient_of(account)
                released = self.source.released(asset, who)
                if released < w['after']:
                    if w.get('wallet') and not w.get('accountReady') and hasattr(self.source, 'ensure_wallet_account'):
                        # The wallet's token account, made now: the withdrawal is committed, checked and recorded.
                        self.source.ensure_wallet_account(asset, w['wallet'])
                        with self.hub.lock:
                            w['accountReady'] = True
                            self.save()
                    self.source.release(asset, who, w['after'], w['amount'], w['destination'],
                                        self.sign(asset, who, w, account))
                # else: paid already (a resubmission after a restart)
            except Exception as error:      # Refused (Solana or the attester said no) or a failure (RPC): back off
                n, delay = self.retry.failed(key, now)
                with self.hub.lock:
                    w['lastError'], w['tries'] = str(error)[:300], n
                    self.save()
                self.hub.log('bridge-release-refused' if isinstance(error, Refused) else 'bridge-release-error',
                             asset=asset, account=account, after=w['after'], error=str(error)[:300], tries=n,
                             retryInS=delay)
                blocked.add((account, asset))
                continue
            self.retry.ok(key)
            with self.hub.lock:
                w['released'] = True
                w.pop('lastError', None)
                self.save()
            self.hub.log('bridge-out', asset=asset, account=account, amount=w['amount'], outbound=w['after'],
                         destination=w['destination'])

    def stuck(self, asset):
        """Owed releases that cannot go now: never payable (`failed`) or tried and refused or failed. Hub lock."""
        return [dict(account=int(a), after=w['after'], amount=w['amount'], error=w.get('failed') or w.get('lastError'),
                     tries=w.get('tries', 0), final=bool(w.get('failed')))
                for a, assets in self.state['accounts'].items() for w in assets.get(asset, {}).get('withdrawals', [])
                if not w['released'] and (w.get('failed') or w.get('lastError'))]

    def reconcile(self):
        """A market whose committed received is behind the total moved in gets the total again (a lost or
        dropped deposit; the chain credits only the difference)."""
        for c in self.hub.chains:
            with self.hub.lock:
                if not (c.term and c.term.open):
                    continue
                behind = [(int(a), e[MARKET_ASSET]['to_market'][c.symbol])
                          for a, e in self.state['accounts'].items()
                          if MARKET_ASSET in e and e[MARKET_ASSET]['to_market'].get(c.symbol, 0)
                          > self.market_counters(c, int(a))[0]]
            for account, total in behind:
                lock = self.account_lock(account)
                if not lock.acquire(blocking=False):
                    continue
                try:
                    with self.hub.lock:
                        if not (c.term and c.term.open) or self.market_counters(c, account)[0] >= total:
                            continue
                        if self.hub.legacy_signing:
                            request = c.cash(account, 'deposit', total)
                        else:
                            # The account's own signed deposit of that total, as it was sent (the gateway signs
                            # nothing); none kept: nothing to send.
                            kept = self.entry(account, MARKET_ASSET).get('deposit_requests', {}).get(c.symbol)
                            request = bytes.fromhex(kept) if kept else None
                            if request is None or int.from_bytes(request[144:152], 'little') != total:
                                continue
                    self.hub.log('bridge-deposit-resend', market=c.symbol, account=account, total=total)
                    c._submit(account, request, 'cash-in')     # root-signed: no session grant first
                finally:
                    lock.release()

    def run(self):
        while not self.hub.stop.wait(self.source.poll_s):
            try:
                self.poll()
                self.reconcile()
                self.release_pending()
            except Exception:
                self.hub.log('bridge-error', trace=traceback.format_exc(limit=4))

    # -- views (under hub.lock) --
    def account_view(self, account):
        out = {}
        for asset in ASSETS:
            e = self.entry(account, asset)
            view = dict(recipient=self.recipient_of(account).hex(), inbound=str(e['inbound']),
                        outbound=str(e['outbound']), cash=str(self.cash(account, asset)), decimals=ASSETS[asset],
                        withdrawals=[shown(w) for w in e['withdrawals'][-20:]])
            if asset == 'AMBA':
                moved, returned, carried = self.pool_flow(account)
                view['stakingPool'] = dict(movedIn=str(moved), carried=str(carried), returned=str(returned))
            if asset == MARKET_ASSET:
                view['markets'] = {}
                for c in self.hub.chains:
                    counters = self.market_counters(c, account)
                    view['markets'][c.symbol] = dict(movedIn=str(e['to_market'].get(c.symbol, 0)),
                                                     received=str(counters[0]), sent=str(counters[1]))
            out[asset] = view
        return out

    def backing(self):
        """The 1:1 checks: Solana's vault against its ledgers, the gateway caught up with Solana, each market's
        total collateral against what was moved in and out, and no account's cash below zero. Solana is read
        first, without the hub lock (an RPC round trip); then the L1 side under it."""
        known = self.known_recipients()
        reads = {asset: (self.source.backing(asset), self.source.ledgers(asset, known),
                         self.source.stakes(asset, known) if hasattr(self.source, 'stakes') else {}) for asset in ASSETS}
        with self.hub.lock:
            return self._backing(reads)

    def known_recipients(self):
        """The recipients of the accounts this gateway serves (claimed by an owner, or with bridge state): only
        their ledgers are read (no getProgramAccounts on a public endpoint)."""
        with self.hub.lock:
            accounts = set(self.hub.accounts.values()) | {int(a) for a in self.state['accounts']}
        out = []
        for a in sorted(accounts):
            try:
                out.append(self.recipient_of(a))
            except OSError:
                pass
        return out

    def _backing(self, reads):
        out = {}
        for asset in ASSETS:
            solana, ledgers = reads[asset][:2]
            entries = {int(a): e[asset] for a, e in self.state['accounts'].items() if asset in e}
            inbound = sum(e['inbound'] for e in entries.values())
            # Only this gateway's recipients: another chain (a validators-mode chain, recipient v2) may share the
            # program, and its ledgers back its own chain, not this one.
            released = sum(r for who, (_, r) in ledgers.items() if self.account_of(who) is not None)
            pending = sum(w['amount'] for e in entries.values() for w in e['withdrawals'] if not w['released'])
            cash = {a: self.cash(a, asset) for a in entries}
            staked = reads[asset][2] if len(reads[asset]) > 2 else {}
            lag = sum(d - staked.get(who, 0) for who, (d, _) in ledgers.items()
                      if self.account_of(who) is not None) - inbound
            view = dict(decimals=ASSETS[asset], solana=solana, l1Inbound=inbound, solanaReleased=released,
                        pendingReleases=pending, l1Cash=sum(cash.values()), negativeCash=[a for a, v in cash.items() if v < 0],
                        inboundLag=lag, stuckReleases=self.stuck(asset))
            held = 0
            # The carryover's entries not yet claimed are in the vault only; what is left past them and the ledgers is
            # the vault's surplus (the carryover's rounding dust, or anything sent to the vault): never below 0.
            unclaimed = solana.get('unclaimed', 0)
            view['surplus'] = solana['vault'] - unclaimed - (solana['depositedTotal'] - solana['releasedTotal'])
            checks = [view['surplus'] >= 0 and ('entitledTotal' in solana or view['surplus'] == 0),
                      solana['depositedTotal'] - solana['releasedTotal'] == solana['ledgersOutstanding'],
                      not view['negativeCash']]
            if asset == 'AMBA':
                # AMBA in the staking pool: moved in from cash and carried in staked, less what came back to cash; held
                # there, as USDC in a market. The vault holds it all (the staked part of a claim is in its deposited).
                flows = [self.pool_flow(a) for a in entries]
                view['stakingPool'] = sum(m + c - r for m, r, c in flows)
                view['l1Carried'] = sum(c for _, _, c in flows)
                view['carryoverLag'] = sum(v for who, v in staked.items() if self.account_of(who) is not None) \
                    - view['l1Carried']
                held += view['stakingPool']
                inbound += view['l1Carried']
            if asset == MARKET_ASSET:
                view['markets'] = {}
                for c in self.hub.chains:
                    if not c.term:
                        continue
                    rows = c.term.market.book.rows
                    received, sent = sum(r[3] for r in rows), sum(r[2] for r in rows)
                    moved = sum(e['to_market'].get(c.symbol, 0) for e in entries.values())
                    total = c.term.market.book.total
                    # The staked-AMBA credit (credit_gateway.off_vault): the line and a shortfall's AMBA part are in the
                    # rows, never in a vault.
                    off = credit_off_vault(c)
                    view['markets'][c.symbol] = dict(totalCollateral=total, received=received, sent=sent, movedIn=moved,
                                                     inFlight=moved - received, allocation=c.allocation_total,
                                                     notInVault=off)
                    held += total - off - c.allocation_total + moved - received
                    checks.append(total - off == c.allocation_total + received - sent and moved >= received)
            # Vault = what Solana holds for L1 accounts = cash + held in markets + moves in flight + releases owed.
            view['l1Total'] = view['l1Cash'] + held + pending
            view['vaultForL1'] = inbound - released
            checks.append(view['l1Total'] == view['vaultForL1'])
            view['ok'] = all(checks)
            out[asset] = view
        return out


class ValidatorBridge:
    """The production bridge (docs/bridge.md; pinned/bundle/driver/bridge_validators.py):
    the validators observe Solana and sign releases; this gateway only relays and reads. It holds no cash list
    and no attester key. Cash is per market: a deposit lands in a market's collateral directly (its recipient is
    the account's root key on that market chain, recipient v2), and a withdraw leaves from it.

    - in: every validator's signed observations (`<run>/bridge/v<i>/signed-obs-*.json`) of an account are joined
      into one BRIDGE DEPOSIT (kind 12) once 3 validators observed a total above the market's committed received;
      its total is the smallest of the three (each signer's own total rides beside its signature);
    - out: a committed withdraw (root-signed, naming its destination) is posted to every validator
      (`release-*.json`); their release signatures (bridge keys) are checked against Solana's attester set and
      sent to Solana in one Ed25519 instruction once their weight reaches the threshold.
    It cannot forge either: a deposit needs 3 hot-key signatures over the validators' own reads, and a release 3
    bridge-key signatures over the validators' own committed state."""
    mode = 'validators'
    FINAL_REFUSALS = ('not-a-withdraw', 'not-committed', 'wrong-destination', 'bad-fact', 'bad-job', 'faucet-build')

    def __init__(self, hub, source, key_cache, asset=MARKET_ASSET):
        self.hub, self.source, self.key_cache, self.asset = hub, source, Path(key_cache), asset
        self.path = hub.root / 'bridge-validators.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else dict(accounts={}, withdrawals=[])
        self.public = b''
        self.recipients = {}           # market symbol -> {recipient: account}
        self.shared = None
        self.releasing = threading.Lock()
        self.submitted = {}            # (symbol, account) -> (total, ms): a deposit in flight
        self.hold = False              # TEST: releases wait (/v1/l1/admin/bridge/hold)
        self.hinted = {}               # watch.json path -> the accounts written there
        # Bridge attester continuity (docs/keys-and-identity.md): every bridge key a validator's cards
        # reported, kept across restarts; the recipe validators' keys are added by service.py (known_keys).
        self.keys_path = hub.root / 'validator-bridge-keys.json'
        self.known = {int(v): set(bytes.fromhex(k) for k in keys) for v, keys in
                      (json.loads(self.keys_path.read_text()) if self.keys_path.exists() else {}).items()}
        self.attester_check = dict(status='unchecked')
        self.checked = (None, 0.0)     # (the cards' keys, when Solana's set was last read)
        self.retry = Retry()           # owed releases' back-off (finding 1)
        # The gateway's certified ledgers, indexed (committed_at): market symbol -> dict(read: {file: bytes read},
        # first: {file: its first position}, withdraws: {position: (file, request sha256)}). Each line is read once.
        self.ledger_index, self.index_lock = {}, threading.Lock()
        # backing(): each account's Solana ledger as last read, with the chain counters it was checked against:
        # (symbol, account) -> ((received, sent), (deposited, released)); and where the rotating re-read is.
        self.ledger_cache, self.sweep_at = {}, {}

    # -- state --
    def save(self):
        draft = self.path.with_suffix('.tmp')
        draft.write_text(json.dumps(self.state, indent=1))
        draft.replace(self.path)

    def touch(self, account):
        self.state['accounts'].setdefault(str(account), {})

    def chain_id(self, chain):
        """The market chain's id: its term 1 genesis id (docs/runtime.md)."""
        if chain.term is not None:
            return chain.term.chain
        return bytes.fromhex(json.loads((chain.root / 'terms' / '00001' / 'genesis' / 'manifest.json').read_text())['genesis'])

    def root_public(self, account, chain=None):
        """The account's root key on the market chain now, the one its root signatures verify with (after a ROOT_CHANGE
        the new one): service.Chain.root_key, else its genesis recipe root."""
        key = chain.root_key(account) if chain is not None and hasattr(chain, 'root_key') else None
        if self.shared and key is None:
            raise Refused('no current root on this chain')
        return key or (self.key_cache / f'root-{account:05}.pub').read_bytes()

    def recipient_of(self, account, chain=None):
        if chain is None:
            raise Refused('a deposit names its market (cash is per market)')
        import bridge_validators as BV
        if hasattr(chain, 'bridge_recipient'):
            pinned = chain.bridge_recipient(account)      # the immutable one: the account's first key's
            if pinned is not None:
                if self.shared and self.shared.authority_index(chain)[1].get(pinned) != [account]:
                    raise Refused('ambiguous immutable bridge recipient')
                return pinned
        if self.shared:
            raise Refused('unresolved immutable recipient on this chain')
        return BV.recipient(self.chain_id(chain), (self.key_cache / f'root-{account:05}.pub').read_bytes())

    def account_of(self, chain, who):
        import bridge_validators as BV
        if self.shared:
            slots = self.shared.authority_index(chain)[1].get(who, ()) if chain.term else ()
            return slots[0] if len(slots) == 1 else None
        table = self.recipients.get(chain.symbol)
        if table is None:
            cid = self.chain_id(chain)
            table = self.recipients[chain.symbol] = {
                BV.recipient(cid, p.read_bytes()): int(p.stem[5:]) for p in sorted(self.key_cache.glob('root-*.pub'))}
        cid = self.chain_id(chain)
        for account, public in list(getattr(self.hub, 'opened', {}).items()):     # opened slots: their own keys
            table[BV.recipient(cid, public)] = account
        if getattr(chain, 'term', None) is not None:
            for account, hex_who in (chain.term.manifest.get('bridge_recipients') or {}).items():
                table[bytes.fromhex(hex_who)] = int(account)
            for account, public in list(chain.term.market.authority.opened_init.items()):
                table[BV.recipient(cid, public)] = account
        return table.get(who)

    def transfer(self, *_args, **_kw):
        raise Refused('cash is per market: deposit into the market, withdraw from it')

    def attesters(self):
        return solana_attesters(self.source)

    # -- in --
    @staticmethod
    def signed_files(term, prefix):
        out = []
        base = term.run_dir / 'bridge'
        for v in range(4):
            for path in sorted((base / f'v{v}').glob(f'signed-{prefix}*.json')):
                try:
                    out.append((v, path.stem[len('signed-'):], json.loads(path.read_text())))
                except (ValueError, OSError):
                    pass
        return out

    def known_accounts(self):
        with self.hub.lock:
            return sorted(set(self.hub.accounts.values()) | {int(a) for a in self.state['accounts']})

    def known_recipients(self, chain):
        out = []
        for a in self.known_accounts():
            try:
                out.append(self.recipient_of(a, chain))
            except OSError:
                pass
        return out

    def hint(self, term):
        """The accounts this gateway serves, for the validators' observers to read first
        (`<run>/bridge/watch.json`; bridge_validators.Observer): it orders their reads, never what is credited."""
        import bridge_validators as BV
        accounts = self.known_accounts()
        if self.shared:
            c = self.hub.chain(term.manifest['market'])
            with self.hub.lock:
                if c.term is not term:
                    return
                # The shared index's keyed slots, and every slot that asked to deposit (`touch`): a keyless slot
                # waiting for its opening deposit has no key in the index yet, and an observer reads its key's
                # ledger only once the hint names the slot (bridge_validators.Observer.watch, want_pending).
                accounts = sorted({a for group in self.shared.authority_index(c)[1].values() for a in group} |
                                  {int(a) for a in self.state['accounts']})
        path = term.run_dir / 'bridge' / 'watch.json'
        if self.hinted.get(str(path)) != accounts and path.parent.exists():
            BV.write_whole(path, accounts)
            self.hinted[str(path)] = accounts

    def relay_deposits(self):
        import bridge_validators as BV
        for c in self.hub.chains:
            with self.hub.lock:
                term = c.term
                if not (term and term.open):
                    continue
            self.hint(term)
            # (account, key hash) -> signer -> (observed, signature); the key hash of an opening deposit's 112-byte
            # observation (bridge_validators.deposit_message), None for a keyed slot's: only like ones are joined.
            best = {}
            for v, _, s in self.signed_files(term, 'obs-'):
                if 'signature' not in s or s.get('kind') != 'observe':
                    continue
                message = bytes.fromhex(s['message'])
                if message[32:64] != term.chain:          # the chain id (decision 1)
                    continue
                named = message[80:112] if len(message) == 112 else None
                mine = best.setdefault((s['account'], named), {})
                if s['signer'] == v and s['total'] > mine.get(v, (0, b''))[0]:
                    mine[v] = (s['total'], bytes.fromhex(s['signature']))
            for (account, named), signers in best.items():
                with self.hub.lock:
                    received = c.counters(account)[0]
                fresh = sorted(((o, v, sig) for v, (o, sig) in signers.items() if o > received), reverse=True)
                if len(fresh) < BV.QUORUM:
                    continue
                chosen = fresh[:BV.QUORUM]
                total = min(o for o, _, _ in chosen)
                inflight = self.submitted.get((c.symbol, account))
                if inflight and inflight[0] >= total and time.time() - inflight[1] < 10:
                    continue
                request = BV.deposit_request(term.chain, c.market_id, account, total,
                                             [(v, o, sig) for o, v, sig in chosen], named)
                self.submitted[(c.symbol, account)] = (total, time.time())
                with self.hub.lock:
                    self.touch(account)
                    self.save()
                pend = c._submit(account, request, 'bridge-in')
                reply = pend.reply
                self.hub.log('bridge-deposit', market=c.symbol, account=account, total=total,
                             signers=[v for _, v, _ in chosen], admission=reply and reply['admission'],
                             credited=reply and (reply.get('outcome') or {}).get('notional'))
                self.hub.bump()

    # -- out --
    def withdraw_market(self, account, chain, amount, destination, request=None, wallet=None):
        """The account's root-signed withdraw out of the market, then the validators' release. `request`: the
        account's own signed withdraw, sent as it is (it must commit to `destination`); without one (dev, legacy
        signing) the gateway signs it with the TEST root key. `wallet`: the owner of `destination` when that is the
        wallet's derived token account (made when the release goes, never before the withdraw committed).

        Whether the market released the amount is the CHAIN's committed outcome (the certified, proven reply row),
        never the gateway's replay of it: a replay that refused the row (a mismatch, counted and alerted) answered
        "not released" although the chain had debited the account, and the user's retry debited it again (review of
        1 December, finding 4)."""
        if amount <= 0:
            raise Refused('amount is zero')
        address(destination)
        signed = request
        with self.hub.lock:
            if not (chain.term and chain.term.open):
                return None, None
            if signed is not None:
                check_cash_request(signed, account, chain.market_id, OP_WITHDRAW, amount, destination)
            else:
                request = chain.cash(account, 'withdraw', amount, key32(destination))
        if self.shared:
            self.shared.remember_withdrawal(self.chain_id(chain),request,destination,wallet)
            position = self.shared.withdrawal_position(self.chain_id(chain),request)
            if position is not None:
                import service
                pend = service.Pending(sha(request),request,account,'withdraw')
                pend.reply = dict(admission=0,position=position,range=None,
                                  outcome=dict(kind='withdraw',status=0,notional=amount))
                pend.done.set()
                return pend,self.release_request(chain,position,request,destination,wallet=wallet)
        pend = chain._submit(account, request, 'cash-out')     # root-signed: no session grant first
        if not chain_released(pend.reply):
            return pend, None
        return pend, self.release_request(chain, pend.reply['position'], request, destination, wallet=wallet)

    def committed_at(self, chain, position, request):
        """Whether `request` committed at `position` on this market chain, as far as the gateway's ledgers know
        (they take a reply only with its range's verified result certificate; newest term first): True, False
        (another withdraw committed there), or None (not a withdraw this gateway relayed: with open clients the
        ledgers hold only its own; the validators then decide, and a quorum's refusal drops it). Indexed: each ledger
        line is read once, as it is appended; only CASH withdraws are kept (every call scanned every ledger file:
        review of 1 December, finding 9)."""
        if self.shared:
            recorded = self.shared.withdrawal_position(self.chain_id(chain),request)
            if recorded is not None:
                return recorded == position
        identity = hashlib.sha256(request).digest()
        with self.index_lock:
            ix = self.index(chain)
            hit = ix['withdraws'].get(position)
            for name in sorted(ix['first'], reverse=True):
                if hit is not None and hit[0] == name:
                    return hit[1] == identity
                if ix['first'][name] <= position:
                    return None       # this term's ledger spans the position: not a withdraw of ours there
            return None

    def index(self, chain):
        """The ledger index of `chain`, read on to the files' ends (index_lock held)."""
        ix = self.ledger_index.setdefault(chain.symbol, dict(read={}, first={}, withdraws={}))
        for ledger in sorted((chain.root / 'terms').glob('*/ledger.jsonl')):
            name = str(ledger)
            at = ix['read'].get(name, 0)
            try:
                size = ledger.stat().st_size
                if size <= at:
                    continue
                with ledger.open('rb') as f:
                    f.seek(at)
                    data = f.read(size - at)
            except OSError:
                continue
            end = data.rfind(b'\n') + 1
            for line in data[:end].split(b'\n'):
                try:
                    row = json.loads(line)
                    raw = bytes.fromhex(row['request'])
                    position = int(row['position'])
                except (ValueError, KeyError, TypeError):
                    continue
                ix['first'].setdefault(name, position)
                if len(raw) >= HEADER_BYTES + 64 and raw[64] == CASH_KIND and raw[HEADER_BYTES + 1] == OP_WITHDRAW:
                    ix['withdraws'][position] = (name, hashlib.sha256(raw).digest())
            ix['read'][name] = at + end
        return ix

    def check_signed(self, chain, request):
        """Refused unless `request` is a CASH withdraw for this market chain (its chain id and market) that its
        account's root key signed: /v1/l1/bridge/release takes nothing else (it took any bytes: review of 1 December,
        finding 9). The chain checked the same signature when it committed the request; this keeps the route from
        doing work for requests nobody signed."""
        if len(request) < HEADER_BYTES + 66:
            raise Refused('the withdraw request is too short')
        kind, market, account = (int.from_bytes(request[64 + 4 * i:68 + 4 * i], 'little') for i in range(3))
        if kind != CASH_KIND or request[HEADER_BYTES + 1] != OP_WITHDRAW or market != chain.market_id:
            raise Refused("the request is not a withdraw of this market")
        if request[32:64] != self.chain_id(chain):
            raise Refused('the request names another chain')
        signed = HEADER_BYTES + 64
        length = int.from_bytes(request[signed:signed + 2], 'little')
        signature = request[signed + 2:]
        if len(signature) != length or length < 2:
            raise Refused('the request carries no root signature')
        if self.shared and self.shared.withdrawal_position(self.chain_id(chain),request) is not None:
            return
        try:
            public = self.root_public(account, chain)
        except OSError:
            raise Refused('no root key is known for that account') from None
        with chain.falcon_lock:
            ok = chain.shared_falcon().verify(public, request[:signed], signature)
        if not ok:
            raise Refused("the request is not signed by its account's root key")

    def release_request(self, chain, position, request, destination, wallet=None):
        """A committed withdraw to pay out: checked committed at `position` (the gateway's certified ledger),
        recorded once, then posted to the validators."""
        address(destination)
        with self.hub.lock:
            existing = next((w for w in self.state['withdrawals'] if w['request'] == request.hex()
                             and not w.get('refused')),None)
            if existing:
                if self.shared and existing['position'] == position and existing['destination'] == destination:
                    return dict(existing)
                raise Refused('that withdraw request is paid out or on its way already')
        check_withdraw_request(request, int.from_bytes(request[72:76], 'little'),
                               int.from_bytes(request[HEADER_BYTES + 40:HEADER_BYTES + 48], 'little'), destination)
        account = int.from_bytes(request[72:76], 'little')
        amount = int.from_bytes(request[HEADER_BYTES + 40:HEADER_BYTES + 48], 'little')
        committed = self.committed_at(chain, position, request)
        if committed is False:
            raise Refused('another request committed at that position')
        with self.hub.lock:
            # Row proofs (docs/receipts.md): a withdraw counts only as a proven applied
            # row: the open term's at that position, or one in this gateway's ledgers (they hold only rows that
            # committed with their proofs), so a withdraw of an earlier term is still released from the facts.
            if committed is not True and not chain.proven_withdraw(position, request):
                raise Refused('that withdraw is not a proven committed row of the open term')
            # One live record a request: another (a wrong position, say) is refused while one waits, and taken
            # once the validators' refusal dropped the earlier one.
            existing = next((w for w in self.state['withdrawals'] if w['request'] == request.hex()
                             and not w.get('refused')),None)
            if existing:
                if self.shared and existing['position'] == position and existing['destination'] == destination:
                    return dict(existing)
                raise Refused('that withdraw request is paid out or on its way already')
            term = chain.term
            w = dict(market=chain.symbol, account=account, amount=amount, destination=destination,
                     destinationKey=key32(destination).hex(), position=position, term=term.number,
                     run=str(term.run_dir), request=request.hex(), released=False, ms=int(time.time() * 1000),
                     verified=bool(committed))
            if wallet is not None:
                w['wallet'] = wallet
            self.state['withdrawals'].append(w)
            self.touch(account)
            self.save()
        self.release_pending()
        with self.hub.lock:
            return dict(w)

    def post_release(self, w):
        """The release asked of the validators of the term running now: each signs it from its own withdraw fact
        (kept across terms), so a withdraw of an earlier term is released as well."""
        import bridge_validators as BV
        name = hashlib.sha256(bytes.fromhex(w['request'])).hexdigest()[:24]
        version = self.source.set_version()
        chain = self.hub.chain(w['market'])
        with self.hub.lock:
            if chain.term and chain.term.open and w.get('run') != str(chain.term.run_dir):
                w['run'] = str(chain.term.run_dir)
        for v in range(4):
            d = Path(w['run']) / 'bridge' / f'v{v}'
            if not d.exists():
                continue
            path = d / f'release-{name}-{version}.json'
            if not path.exists():
                BV.write_whole(path, dict(request=w['request'], position=w['position'], destination=w['destinationKey'],
                                          setVersion=version))
        return name, version

    def release_pending(self):
        with self.releasing:
            self._release_pending()

    def _release_pending(self):
        """One pass over the owed releases, each on its own: an error of one (an RPC failure, a destination that is
        no address) never stops the others (it stopped every later release: review of 1 December, finding 1). One
        Solana refused, or that failed, waits a back-off before it is tried again (Retry); one that can never be paid
        is marked `failed`, logged and counted in /v1/l1/backing's stuckReleases (the watcher alerts on it)."""
        if self.hold:
            return                            # TEST (/v1/l1/admin/bridge/hold)
        with self.hub.lock:
            work = [w for w in self.state['withdrawals'] if not w['released'] and not w.get('refused')
                    and not w.get('failed')]
        now = time.monotonic()
        for w in work:
            key = (w['request'], w['destination'])
            if not self.retry.due(key, now):
                continue
            why = payable(w['destination'])
            if why is not None:
                with self.hub.lock:
                    w['failed'] = why
                    self.save()
                self.hub.log('bridge-release-failed', market=w['market'], account=w['account'], error=why)
                continue
            try:
                self.release_one(w)
            except Exception as error:
                n, delay = self.retry.failed(key, now)
                with self.hub.lock:
                    w['lastError'], w['tries'] = str(error)[:300], n
                    self.save()
                self.hub.log('bridge-release-refused' if isinstance(error, Refused) else 'bridge-release-error',
                             market=w['market'], account=w['account'], error=str(error)[:300], tries=n, retryInS=delay)
                continue
            if w['released']:
                self.retry.ok(key)

    def release_one(self, w):
        """One owed release: paid already, still waiting for the validators' signatures (returns), dropped on a
        quorum's final refusal, or sent. Raises what Solana or the RPC raised."""
        chain = self.hub.chain(w['market'])
        who = self.recipient_of(w['account'], chain)
        if w.get('after') and self.source.released(self.asset, who) >= w['after']:
            self.mark(w, 'paid already')      # sent before a restart
            return
        name, version = self.post_release(w)
        weights, threshold = self.attesters()
        pairs, messages = {}, set()
        for v, stem, s in self.signed_files_of(w, f'rel-{name}-{version}'):
            if 'signature' not in s:
                w.setdefault('refusals', {})[str(v)] = s.get('refused')
                continue
            key = bytes.fromhex(s['key'])
            if key in weights and key not in pairs:
                pairs[key] = bytes.fromhex(s['signature'])
                messages.add((s['message'], s['total'], s['amount']))
        if len(messages) > 1:
            self.hub.log('bridge-release-disagree', market=w['market'], account=w['account'], messages=len(messages))
            return
        if sum(weights[k] for k in pairs) < threshold:
            # Refused for good by a quorum of the validators (it is not their committed withdraw, or not to
            # that destination): dropped, never asked again.
            final = [r for r in (w.get('refusals') or {}).values() if r in self.FINAL_REFUSALS]
            if len(final) >= 3:
                with self.hub.lock:
                    w['refused'] = sorted(set(final))
                    self.save()
                self.hub.log('bridge-release-dropped', market=w['market'], account=w['account'], refusals=w['refused'])
            return
        message, after, amount = next(iter(messages))
        if self.source.released(self.asset, who) >= after:
            w['after'] = after
            self.mark(w, 'paid already')
            return
        if w.get('wallet') and not w.get('accountReady') and hasattr(self.source, 'ensure_wallet_account'):
            # The wallet's token account, made only now: the withdraw committed, was checked, recorded and signed by
            # a quorum of the validators (the payer never spends on an unchecked request: finding 2).
            self.source.ensure_wallet_account(self.asset, w['wallet'])
            with self.hub.lock:
                w['accountReady'] = True
                self.save()
        self.source.release(self.asset, who, after, amount, w['destination'], list(pairs.items()))
        w['after'] = after
        with self.hub.lock:
            w.pop('lastError', None)
        self.mark(w, 'paid')

    def stuck(self):
        """Owed releases that cannot go now: never payable (`failed`), or tried and refused or failed. Hub lock."""
        return [dict(market=w['market'], account=w['account'], amount=w['amount'], position=w['position'],
                     error=w.get('failed') or w.get('lastError'), tries=w.get('tries', 0), final=bool(w.get('failed')))
                for w in self.state['withdrawals']
                if not w['released'] and not w.get('refused') and (w.get('failed') or w.get('lastError'))]

    def signed_files_of(self, w, stem):
        out = []
        for v in range(4):
            path = Path(w['run']) / 'bridge' / f'v{v}' / f'signed-{stem}.json'
            if path.exists():
                try:
                    out.append((v, stem, json.loads(path.read_text())))
                except ValueError:
                    pass
        return out

    def mark(self, w, how):
        with self.hub.lock:
            w['released'] = True
            self.save()
        self.hub.log('bridge-out', market=w['market'], account=w['account'], amount=w['amount'],
                     outbound=w.get('after'), destination=w['destination'], how=how)
        self.hub.bump()

    def run(self):
        while not self.hub.stop.wait(min(self.source.poll_s, 1.0)):
            try:
                self.check_attesters()
                if self.shared:
                    self.shared.relay()
                self.relay_deposits()
                self.release_pending()
            except Exception:
                self.hub.log('bridge-error', trace=traceback.format_exc(limit=4))

    # -- attester continuity --
    def known_keys(self, validator_keys):
        """Add bridge keys known to be validators' (each validator's list), e.g. the recipe validators'."""
        for v, key in enumerate(validator_keys):
            self.known.setdefault(v, set()).add(key)

    def card_keys(self):
        """{validator: {bridge key}} over every open term's cards (`<run>/bridge/v<i>/keys.json`, written by each
        validator's driver from what its card reports, tc_term_bridge_attach), and {market: [key hex or None] x 4}."""
        cards, by_market = {}, {}
        for c in self.hub.chains:
            with self.hub.lock:
                term = c.term
                if not (term and term.open):
                    continue
            row = []
            for v in range(4):
                try:
                    key = bytes.fromhex(json.loads((term.run_dir / 'bridge' / f'v{v}' / 'keys.json').read_text())['bridge'])
                except (OSError, ValueError, KeyError):
                    key = None
                if key and any(key):
                    cards.setdefault(v, set()).add(key)
                row.append(key.hex() if key else None)
            by_market[c.symbol] = row
        return cards, by_market

    def check_attesters(self, force=False):
        """Compare the cards' bridge keys with Solana's attester set. On a difference write the exact SetAttesters
        needed (`<state>/set-attesters-needed.json`, logged `bridge-attesters-mismatch`) for the bridge authority to
        send; this process never sends it (it holds no authority key). Solana's set is read again when the cards'
        keys change, and at most every 30 s otherwise."""
        cards, by_market = self.card_keys()
        if not cards:
            return self.attester_check
        signature = json.dumps({v: sorted(k.hex() for k in keys) for v, keys in sorted(cards.items())})
        if not force and signature == self.checked[0] and time.monotonic() - self.checked[1] < 30:
            return self.attester_check
        self.checked = (signature, time.monotonic())
        grew = False
        for v, keys in cards.items():
            if not keys <= self.known.get(v, set()):
                self.known.setdefault(v, set()).update(keys)
                grew = True
        if grew:
            draft = self.keys_path.with_suffix('.tmp')
            draft.write_text(json.dumps({str(v): sorted(k.hex() for k in keys) for v, keys in sorted(self.known.items())},
                                        indent=1))
            draft.replace(self.keys_path)
        current, threshold = self.attesters()
        plan = attester_plan(current, threshold, cards, self.known)
        needed = self.hub.root / 'set-attesters-needed.json'
        version = self.source.set_version()
        if plan is None:
            check = dict(status='match', cards=by_market, setVersion=version)
            if needed.exists():
                needed.unlink()
        else:
            if hasattr(self.source, 'set_attesters_instruction'):
                instruction = self.source.set_attesters_instruction(plan['attesters'], plan['threshold'])
            else:
                instruction = dict(data=set_attesters_data(plan['attesters'], plan['threshold']).hex())
            check = dict(
                status='mismatch', cards=by_market, setVersion=version,
                current=dict(attesters=[[k.hex(), b58encode(k), w] for k, w in current.items()], threshold=threshold),
                needed=dict(attesters=[[k.hex(), b58encode(k), w] for k, w in plan['attesters']],
                            threshold=plan['threshold']),
                added=[dict(validator=v, key=k.hex(), base58=b58encode(k)) for v, k in plan['added']],
                removed=[dict(validator=v, key=k.hex(), base58=b58encode(k)) for v, k in plan['removed']],
                valid=plan['valid'], instruction=instruction,
                note='SetAttesters, signed by the bridge authority (never sent by this service); it bumps set_version, '
                     'so release signatures under the old version are asked for again')
            draft = needed.with_suffix('.tmp')
            draft.write_text(json.dumps(check, indent=1) + '\n')
            draft.replace(needed)
        if (check['status'], check.get('needed')) != (self.attester_check.get('status'), self.attester_check.get('needed')):
            self.hub.log('bridge-attesters-' + check['status'], **{k: v for k, v in check.items() if k != 'status'})
        self.attester_check = check
        return check

    # -- views --
    def account_view(self, account, chain=None):
        out = {}
        for c in ([chain] if chain is not None else self.hub.chains):
            if self.shared and (not c.term or c.bridge_recipient(account) is None):
                continue
            received, sent = c.counters(account)
            try:
                who = self.recipient_of(account, c).hex()
            except OSError:
                who = None       # a keyless slot no opening deposit funded yet: no recipient on this chain
            out[c.symbol] = dict(recipient=who, received=str(received), sent=str(sent),
                                 withdrawals=[{k: v for k, v in w.items() if k != 'request'}
                                              for w in self.state['withdrawals']
                                              if w['account'] == account and w['market'] == c.symbol][-20:])
        return {self.asset: dict(decimals=ASSETS[self.asset], markets=out)}

    BACKING_SWEEP = 200        # accounts whose unchanged ledgers backing() reads again a call (in turn)

    def backing(self):
        """The 1:1 checks of a validators-mode chain, per account and per market (review of 1 December, finding 8:
        the old market check reduced to `deposited >= received and sent >= released` over sums, which a double credit
        of one account offset by another's lag passed).

        Per account a (every account with chain counters, and every one this gateway serves), its Solana ledger on
        this chain (recipient v2: chain id, root key) against the market's committed counters:
          - deposited(a) >= received(a): the chain never credited an account more than it locked on Solana itself
            (a deposit credited twice, or credited to the wrong account, fails here);
          - sent(a) >= released(a): Solana never paid an account more than the chain debited it (a release paid
            twice, or without a committed withdraw, fails here).
        Per market: collateral + inOracle - notInVault = allocation + received - sent (inOracle: what the accounts moved
        into the oracle and it has not paid back, docs/oracle.md; the chain's own book; notInVault: a credit
        line and a short settlement's AMBA part, credit_gateway.off_vault), and the sums of both
        inequalities. Solana: vault = deposited - released = the ledgers' outstanding. Together: every unit the
        market holds beyond the allocation is a unit locked on Solana for that same account, and nothing left Solana
        that the market did not send. Not proven here: that a deposit observed and not yet credited will be (the
        lag is shown), nor the other chains on the same program (only this chain's recipients are read).

        Reads: an account's ledger is read again when its chain counters changed since the last read, and
        BACKING_SWEEP unchanged ones a call in turn, so a 100k-account chain costs a few RPC calls a call."""
        if self.shared:
            return self.shared.backing()
        solana = self.source.backing(self.asset)
        known = set(self.known_accounts())
        with self.hub.lock:
            plan = []
            for c in self.hub.chains:
                if not c.term:
                    continue
                rows = c.term.market.book.rows
                counters = {a: (r[3], r[2]) for a, r in enumerate(rows) if r[2] or r[3] or a in known}
                plan.append((c, counters))
        for c, counters in plan:
            stale = [a for a, n in counters.items() if self.ledger_cache.get((c.symbol, a), (None,))[0] != n]
            changed = set(stale)
            rest = sorted(a for a in counters if a not in changed)
            if rest:
                at = self.sweep_at.get(c.symbol, 0) % len(rest)
                stale += (rest[at:] + rest[:at])[:self.BACKING_SWEEP]
                self.sweep_at[c.symbol] = at + self.BACKING_SWEEP
            who = {}
            for a in stale:
                try:
                    who[self.recipient_of(a, c)] = a
                except OSError:
                    pass
            read = self.source.ledgers(self.asset, list(who)) if who else {}
            for recipient, a in who.items():
                self.ledger_cache[(c.symbol, a)] = (counters[a], read.get(recipient, (0, 0)))
        with self.hub.lock:
            markets, held = {}, 0
            checks = [solana['vault'] == solana['depositedTotal'] - solana['releasedTotal'] == solana['ledgersOutstanding']]
            for c, counters in plan:
                rows = c.term.market.book.rows if c.term else []
                received, sent = sum(r[3] for r in rows), sum(r[2] for r in rows)
                total = c.term.market.book.total if c.term else 0
                off = credit_off_vault(c) if c.term else 0     # the credit line, a shortfall's AMBA part (no vault)
                # Oracle cash (docs/oracle.md): what the accounts moved into the oracle and it has not
                # paid back left the rows but not the chain: still the vault's (0 without oracle cash).
                book = c.term.market.book if c.term else None
                in_oracle = (book.oracle_in - book.oracle_out) if book is not None else 0
                deposited = released = 0
                over = []
                for a, (rec, snt) in counters.items():
                    d, r = self.ledger_cache.get((c.symbol, a), (None, (0, 0)))[1]
                    deposited, released = deposited + d, released + r
                    if rec > d or r > snt:
                        over.append(dict(account=a, received=rec, deposited=d, sent=snt, released=r))
                view = dict(totalCollateral=total, notInVault=off, inOracle=in_oracle, allocation=c.allocation_total,
                            received=received,
                            sent=sent, solanaDeposited=deposited, solanaReleased=released, inboundLag=deposited - received,
                            pendingReleases=sent - released, accountsChecked=len(counters),
                            accountsNotBacked=over[:20], accountsNotBackedCount=len(over))
                view['ok'] = (total + in_oracle - off == c.allocation_total + received - sent and not over
                              and deposited >= received and sent >= released)
                checks.append(view['ok'])
                held += deposited - released
                markets[c.symbol] = view
            return {self.asset: dict(decimals=ASSETS[self.asset], solana=solana, markets=markets, vaultForL1=held,
                                     mode='validators', stuckReleases=self.stuck(), ok=all(checks))}


def credit_off_vault(c):
    """credit_gateway.off_vault: what a market's rows hold that no vault backs (0 without a credit line)."""
    import credit_gateway
    return credit_gateway.off_vault(c)


def chain_released(reply):
    """Whether a CASH withdraw's reply row says the CHAIN applied it and released the amount: admitted (APPLIED) and
    its committed outcome's status 0. The chain's outcome, as the certified (and, with row proofs, proven) row
    carries it, not the replay's (finding 4)."""
    return bool(reply) and reply.get('admission') == 0 and (reply.get('chain') or {}).get('status') == 0


def shown(withdrawal):
    """A withdrawal as the API shows it: its request as its identity (sha256 of the bytes, the chain's reply
    identity) and its destination commitment, not the bytes."""
    out = dict(withdrawal)
    request = out.pop('request', None)
    if request is not None:
        raw = bytes.fromhex(request)
        out.update(requestIdentity=sha(raw).hex(), destinationCommitment=raw[HEADER_BYTES + 48:HEADER_BYTES + 64].hex())
    return out


def open_source(spec, attester_public, attesters=None, threshold=1, rpc=None):
    """`fake:PATH` (TEST ONLY: a JSON file), `devnet:CONFIG` (bridge_solana.py: the program on a cluster, never
    mainnet) or `mainnet:CONFIG` (the same on Solana mainnet, named so: real money; service.py allows it only for the
    validators' bridge with production keys and roots). `attesters` ([(public, weight)]) and `threshold`: a new fake
    chain's set (default: the one attester)."""
    kind, _, rest = spec.partition(':')
    if kind == 'fake':
        return FakeSolana(rest, attesters=attesters or [(attester_public, 1)], threshold=threshold)
    if kind in ('devnet', 'mainnet'):
        import bridge_solana
        return bridge_solana.DevnetSolana(rest, rpc, cluster='mainnet' if kind == 'mainnet' else None)
    raise SystemExit(f'--bridge {spec}: fake:PATH, devnet:CONFIG or mainnet:CONFIG')


if __name__ == '__main__':
    # TEST helper: fund a fake wallet and deposit for an L1 account's root key.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('file', type=Path)
    ap.add_argument('--key-cache', type=Path, required=True)
    ap.add_argument('--account', type=int, required=True)
    ap.add_argument('--asset', default='USDC')
    ap.add_argument('--amount', type=int, required=True)
    ap.add_argument('--wallet', default='test-wallet')
    a = ap.parse_args()
    fake = FakeSolana(a.file, attesters=[(attester_key()[1], 1)])
    fake.fund(a.asset, a.wallet, a.amount)
    who = recipient((a.key_cache / f'root-{a.account:05}.pub').read_bytes())
    print(json.dumps(dict(deposited=fake.deposit(a.asset, a.wallet, who, a.amount), recipient=who.hex())))
    os._exit(0)
