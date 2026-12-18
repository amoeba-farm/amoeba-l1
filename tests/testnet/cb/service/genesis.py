"""Service mode (docs/runtime.md): the genesis of one term of one market, in the funded
corpus layout the pipeline reads (manifest.json with genesis, terms, collateral, net, bootstrap, ranges;
authority.bin; the bootstrap body; keys/M{i}/keys/validator-{i}.key).

A service term has no prebuilt ranges: the bootstrap grants the sessions the gateway asks for (`--granted`;
at least one), then the leader places whatever the gateway sends (arrival mode, spare ranges). Term 1 starts
from the default collateral; term n+1 from term n's committed state as the four validators exported it
(`--opening`: every account's collateral, net position and received/sent totals, the resting book with each
order's own position, the position the chain continues from, and every account's root cursor, session table
and nonce windows), which the sink loads as it is: the resting orders keep their priority and ids, a session
granted once keeps trading, and a request of an earlier term is refused by its carried nonce
(docs/runtime.md). Its genesis names term n: the configuration's network field
is H(domain, market, term, previous genesis, last committed anchor (position, node), opening hash), so every
term has its own genesis id and the genesis commits to the state it opens with and to where the term before it
ended. Requests sign the chain id (term 1's genesis id, `chain_id` in every manifest), not the term's. A chain's
first term also puts a random 32-byte chain nonce (`chain_nonce`, recorded in every manifest of the chain and
carried with its opening) into its network field, so a chain started again from nothing (a lost box), or a dev
and a production chain with the same market and keys, never shares a chain id with another: a request signed for
one is WRONG_GENESIS on every other, and the bridge recipients (sha256(domain || chain id || root key)) differ.
The opening hash (`opening_hash`) covers all of the opening, so anyone holding the manifest can check it.
A market that was closed or settled carries its settlement phase and record (`settlement`: phase, source, n, value, k,
s; the export's last words, service_state.py format v4) into every later term: it opens Closed or Final, a second
close or settle is refused and trades are MARKET_CLOSED. An Open market's opening (no `settlement`) hashes as before.
A TC_CREDIT market (docs/markets.md) carries its credit line: `credit_owner` (the account that
may borrow, 0xFFFFFFFF none), `credit_limit`, `short_d`, `short_r`, hashed after the faucet flag only when the opening
has them, so an opening without them hashes as before. A TC_ORACLE_CASH market (docs/oracle.md; always a TC_CREDIT one)
also carries the oracle's two totals, `oracle_in` and `oracle_out` (oracle_out <= oracle_in),
hashed right after the credit line only when the opening has them.
A TC_WORM_VM market whose v2 bank was opened carries it (`worm_vm`: its v2 section, hex; worm_vm_section.py, Slice 3):
the carried manifest (every worm, active and paused, its stake, ownership index and state; funds, withdrawn stake
waiting, allocations, the epoch; no staged upload part and no open tick group, both term-local), the market's v2 words
and every blob its registry names. Its opening hash takes it last (worm_vm_section.opening_binding: the carried
manifest's head with the opening's chain field in its own, the units, the mark's oracle position, the margin), only
when the opening has it, so every other opening hashes as before.

The terms [lo value, value per tick, k] (TERMS; the card's runtime economics words 0-2) are the chain's: a chain's first
term takes TERMS (or --terms), and every later term opens at its previous term's, carried in its opening (`terms`), since
the carried positions and resting orders are in that term's ticks; a later term at other terms is refused. The terms
are in the manifest only for legacy contracts. Weekly futures also bind all three terms in their contract record.
A signed re-list replaces the settled contract. Its successor retains the previous record in past_weeks.

Since the genesis id depends on the term before it, a term's corpus is built after that term ends (about
2 s at 100,000 roots with cached keys and the accounts in use granted; docs/runtime.md).

The validators: `--validator-keys DIR` takes them from their key holders (pinned/bundle/driver/validator_keys.py,
docs/keys-and-identity.md): each holder's Falcon public key goes into the configuration, then each holder
grants its hot key for that configuration (the hot public key and the Falcon signature, checked here). Nothing
secret enters this process and no validator key is written; the manifest names the holders (`validator_keys`: the
configuration the drivers ask their holders for). `--test-recipe-validators` (TEST) uses the four public recipe
validators ('traffic-validator-i') and writes their key files (keys/M{i}/keys/validator-{i}.key), as before.

The account roots. Production (no flag): no recipe root at all. Every slot opens on the chain (keyless_from 1, OPEN
and KEY) except the slots an OPEN gave a key in an earlier term, and slot 0, the service's own account, which exists
only so the bootstrap range is never empty. Slot 0's root key is made once per chain, in its first term, from
os.urandom; its public key is carried in every later opening (`service_root`) and every later genesis of the chain
puts that same key in slot 0, since the term-end statement signs a digest of all the root keys (service_state
roots_digest) and the next term's sinks check their own against it. Before the private half is dropped, it signs
SERVICE_GRANTS grants of slot 0 (root nonces 0, 1, ...; each to a session key from os.urandom, also dropped) for the
chain's bootstraps: `service-grants.bin` in every term's corpus, the next genesis reads it from the term before
(`--service-grants`) and its bootstrap is the grant at slot 0's root cursor. Nobody can sign for slot 0 or its
sessions (it holds nothing: a production chain is backed, every unit came through the bridge to its owner's own
key); the grants are public and only ever grant slot 0 a session nobody holds. `--test-recipe-roots` (TEST): the roots below
keyless_from come from a public recipe ('traffic-root-NNNNN', as in traffic/fixture.py) and the gateway holds their
keys (its legacy signing); `--key-cache` keeps the derived root keys (mode 600) so a term's genesis is a second of
signing, not half a minute of key generation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'traffic'))
sys.path.insert(0, str(HERE.parent / 'pinned/bundle/driver'))
import fixture as F  # noqa: E402
from core_b_funded_body import kept_body  # noqa: E402
import validator_keys as VK  # noqa: E402
import range_book as RB
from service_state import CO_K_MAX, relist_binding, relist_words, range_binding, range_section, range_curve, check_range_orders
from service_state import SETTLE_WORDS, settlement_of, settlement_words  # noqa: E402
from service_state import BRIDGE_RECIPIENTS_DOMAIN, FALCON_PUBLIC, SCHEME_FALCON, session_word0  # noqa: E402
import worm_vm_section as WV  # noqa: E402
import spot_state as SP  # noqa: E402  (the AMBA/USDC spot market's opening: its rows, grid and hash)
import unified_state as US  # noqa: E402  (a unified chain's opening: its rows, directory and sections; contract 14)

# The credit line's opening words (docs/markets.md), in this order, after the faucet flag.
CREDIT_FIELDS = ('credit_owner', 'credit_limit', 'short_d', 'short_r')
NO_CREDIT_OWNER = 0xFFFFFFFF
# The oracle's two totals' opening words (docs/oracle.md), in this order, after the credit line
# (service_state.ORACLE_FIELDS).
ORACLE_FIELDS = ('oracle_in', 'oracle_out')

KEYLESS_FROM = None                # service.py --open-from: slots from here on open on the chain (none: every slot a root)
ACCOUNTS = 1024                    # the image's roots (TC_TRAFFIC_ROOTS, build-sparse-arrival.sh): 1,024, or
#                                    100,000 for a 100k-scale build (--accounts; service.py sets it from its own)
SESSION = 0                        # each account's one genesis session: its first root nonce (a grant's nonce is
#                                    the session id, and root nonces start at 0: nonce 1 first is NONCE_GAP 9)
# lo value, value per tick, k: a chain's first term's (later terms carry their chain's). The derived terms
# (tensor/model/src/settle.rs Terms::derived, docs/markets.md; every market starts at 100): tick p stands for the value
# p x 0.2 (6 decimals: 200,000), so the index
# 100 is tick 500 and the grid runs 0-204.6 in 0.2-point steps; k 2,000 cash units (USDC atoms) a lot a tick is $0.01 a
# lot a point, as on the Solana site. k is the card's compiled CO_K (settle/chain.cuh terms_valid). Chains before 7
# December opened at [700000, 1000, 2000] (traffic/gen.py's KAT terms) and keep them.
TERMS = [0, 200000, 2000]
T = 1023                           # top tick (oracle.T)
LOT_COLLATERAL = TERMS[2] * T      # collateral that covers one lot at any price
DEFAULT_LOTS = 1000                # each account's starting collateral, in fully covered lots
NAMESPACE = b'/amoeba-dev-service/v1'
FORMAT = 'amoeba-service-term/v6'
SERVICE_GRANTS = 4096              # slot 0's bootstrap grants signed when a production chain starts: one per term
SERVICE_GRANTS_FILE = 'service-grants.bin'
NO_TERM_EXIT = 3                   # exit status: the named validator set can never run a term (NoTerm; service.py halts)


class NoTerm(ValueError):
    """The validator set the previous term named can never run a term, whatever is retried: the leader's key holder
    holds another key than the named one (no leader change), or the validators whose holders hold another key leave
    the rest below the consensus quorum. A holder that is only unreachable is not this (it may come back)."""


def service_account(keyless_from=None):
    """The service's own account: the last keyed root (below the keyless slots, if any)."""
    return (keyless_from or ACCOUNTS) - 1


def falcon_path():
    path = os.environ.get('TRAFFIC_FALCON_LIB') or next(
        (p for p in F.FALCON_CANDIDATES if p and Path(p).exists()), None)
    if not path:
        raise SystemExit('falcon-reference.so not found (set TRAFFIC_FALCON_LIB)')
    return path


def session_seed(account, session=SESSION):
    """The gateway's TEST session key of `account` granted at root nonce `session` (the session id)."""
    return F.session_seed(account, session, NAMESPACE)


def network(market, term, previous, anchor=None, opening=None, nonce=None):
    """The configuration's network field: one per market and term, chained to the previous genesis, the previous
    term's last committed anchor (position, node id; zeros for term 1) and the hash of this term's opening; a
    chain's first term (an opening with no chain id) also takes the chain's random nonce (32 bytes hex), which
    makes its genesis id, the chain id, the chain's own."""
    position, node = anchor or (0, None)
    if nonce is not None and len(bytes.fromhex(nonce)) != 32:
        raise ValueError('the chain nonce is 32 bytes')
    return F.sha(F.pad32('amoeba/dev-service/term/v2') + market.to_bytes(4, 'little') + term.to_bytes(8, 'little')
                 + (bytes.fromhex(previous) if previous else bytes(32)) + position.to_bytes(8, 'little')
                 + (bytes.fromhex(node) if node else bytes(32)) + (bytes.fromhex(opening) if opening else bytes(32))
                 + (bytes.fromhex(nonce) if nonce else b''))


def chain_nonce():
    """A new chain's nonce: 32 random bytes (hex)."""
    return os.urandom(32).hex()


def opening_hash(opening):
    """H(domain, roots, resting count, chain id (zeros for a chain's first term), executed, each account [net
    (two's complement), collateral, sent, received] as u64, each resting order [side*1024+tick, position, account,
    remaining] as u64 in position order, faucet flag, each root's cursor [next, exhausted, revoked], the session
    count, each session in slot order [account | active << 32 | mark << 40 | way << 48, id, granted_at, key (4 words),
    nonce top, nonce used] (mark and way 0 for an Ed25519 session, as before; SCHEME_FALCON for a Falcon session, whose key words are
    not hashed: its key hash is, and the card checks the key words against it) (a TC_CREDIT market: [credit_owner,
    credit_limit, short_d, short_r] as u64 right after the faucet flag,
    only when the opening has credit_owner; a TC_ORACLE_CASH market: [oracle_in, oracle_out] as u64 right after that,
    only when the opening has oracle_in), then only for a Closed or Final market its settlement record [phase,
    source, n, value, k, s] as u64; an
    Open market's opening hashes as before the record was carried): the words of the validators' state export (pinned/bundle/driver/service_state.py), the sink's opening
    (core_b_live_sink.cu open_carried) and what the sink's opening check recomputes on the card (term_end
    opening_digest). The keyless slots and the keys OPEN gave slots in earlier terms are not here: they are the
    configuration's root keys (zero for a keyless slot), which the genesis id commits to and the term-end statement
    signs (its root-keys digest); the chain nonce is in a chain's first network field (network).
    A spot market's opening (its `spot` entry: docs/markets.md) hashes as
    spot_state.opening_digest: its own domain, the grid, six words a root. A unified chain's (its `unified` entry:
    the unified contract 14.5) as unified_state.manifest_digest: the u1 domain, six words a
    root, the directory, each live section, the authority, every block always present."""
    if opening.get('adoption'):
        # An adoption term (the unified contract 16.4): the unified digest wrapped with the
        # record of the spot chain it adopts (unified_adopt.manifest_hash), what that chain's terminal statement signed.
        import unified_adopt as UA
        return UA.manifest_hash(opening).hex()
    if opening.get('unified'):
        return US.manifest_digest(opening).hex()
    if opening.get('spot'):
        return SP.opening_digest(opening).hex()
    chain = bytes.fromhex(opening['chain']) if opening.get('chain') else bytes(32)
    collateral, resting = opening['collateral'], opening['resting']
    out = bytearray(F.pad32('amoeba/dev-service/opening/v2') + struct.pack('<QQ', len(collateral), len(resting))
                    + chain + struct.pack('<Q', opening.get('executed') or 0))
    for n, c, s, r in zip(opening['net'], collateral, opening['sent'], opening['received'], strict=True):
        out += struct.pack('<QQQQ', n & (1 << 64) - 1, c & ((1 << 64) - 1), s, r)
    for o in resting:
        out += struct.pack('<QQQQ', o['side'] * 1024 + o['price'], o['position'], o['account'], o['remaining'])
    out += bytes([1 if opening['test_faucet'] else 0])
    if opening.get('credit_owner') is not None:          # a TC_CREDIT market's line (section 2.7)
        out += struct.pack('<4Q', *(int(opening.get(name) or 0) for name in CREDIT_FIELDS))
    if opening.get('oracle_in') is not None:            # a TC_ORACLE_CASH market's totals, after the line
        out += struct.pack('<2Q', *(int(opening.get(name) or 0) for name in ORACLE_FIELDS))
    if 'marketTransfer' in opening:
        from service_state import opening_transfer_section
        out += opening_transfer_section(opening)
    out += b''.join(struct.pack('<QQQ', *c) for c in cursor_rows(opening.get('cursors'), len(collateral)))
    sessions = opening.get('sessions') or []
    out += struct.pack('<Q', len(sessions)) + b''.join(struct.pack('<9Q', *session_words(v)) for v in sessions)
    settlement = opening.get('settlement')
    if settlement and settlement.get('phase'):
        out += struct.pack(f'<{SETTLE_WORDS}Q', *settlement_words(settlement))
    bridge_recipients = opening.get('bridge_recipients') or {}
    if bridge_recipients:
        items = sorted(((int(a), bytes.fromhex(r)) for a, r in bridge_recipients.items()), key=lambda x: x[0])
        out += BRIDGE_RECIPIENTS_DOMAIN + struct.pack('<Q', len(items))   # the card's 32 bytes of it
        for a, who in items:
            out += struct.pack('<Q', a) + who
    # The market's deprecated schemes the opening carries (docs/keys-and-identity.md), last, only when not
    # zero: the card's opening_digest, so a carried term's genesis must carry exactly the set its quorum signed.
    deprecated = int(opening.get('deprecated') or 0)
    if deprecated:
        out += F.pad32('amoeba/tensor/deprecated/v1') + struct.pack('<I', deprecated)
    # A TC_WORM_VM market's carried v2 bank, last, only when the opening has one (term_end::opening_digest: the carried
    # manifest's head with this opening's chain field, zeros for a chain's first term, then units, mark position, margin).
    if opening.get('worm_vm'):
        out += WV.opening_binding(bytes.fromhex(opening['worm_vm']), chain)
    if opening.get('relist'):
        contract = opening['relist']
        if 'terms' in opening and opening['terms'] != contract['terms']:
            raise ValueError('weekly contract differs from opening terms')
        out += relist_binding(contract)
    if opening.get('capped') is not None:
        out += range_binding(opening['capped'], len(collateral), opening.get('resting', []))
    return F.sha(bytes(out)).hex()


def cursor_rows(cursors, roots):
    """Every root's cursor [next, exhausted, revoked] from the sparse form {account: [...]} (absent: zeros)."""
    rows = [(0, 0, 0)] * roots
    for account, row in (cursors or {}).items():
        rows[int(account)] = tuple(row)
    return rows


def session_words(v):
    """A session dict {account, active, id, granted_at, key (hex), top, used[, scheme, way, falcon_key]} as the export's
    first 9 words (a Falcon session's scheme mark in bits 40..47 and way in 48..55 of the first;
    service_state.session_word0)."""
    key = bytes.fromhex(v['key'])
    return (session_word0(v), v['id'], v['granted_at'], *struct.unpack('<4Q', key), v['top'], v['used'])


def _root(job):
    path, index, cache = job
    if cache:
        private_file, public_file = cache / f'root-{index:05}.key', cache / f'root-{index:05}.pub'
        if private_file.exists() and public_file.exists():
            return public_file.read_bytes()
    private, public = F.root_key(F.Falcon(path), index, NAMESPACE)
    if cache:
        # Several markets build at once from one cache: write each file whole, then rename it in place.
        old = os.umask(0o077)
        try:
            for target, data in ((private_file, private), (public_file, public)):
                draft = target.with_suffix(f'.{os.getpid()}.tmp')
                draft.write_bytes(data)
                draft.replace(target)
        finally:
            os.umask(old)
    return public


def _grants(job):
    """Each (account, root nonce) grant signed by the account's root: session id = the root nonce, key the
    gateway's TEST session key for it (session_seed). `scheme` 'falcon' (a genesis that deprecates Ed25519,
    docs/keys-and-identity.md): the Falcon-512 session key derived from that seed (kept in the key cache),
    its two KEY parts first, then its GRANT_KEYED."""
    path, chain, grants, cache, *rest = job
    scheme = rest[0] if rest else 'ed25519'
    falcon = F.Falcon(path)
    out = []
    for account, nonce in grants:
        cached = cache / f'root-{account:05}.key' if cache else None
        private = cached.read_bytes() if cached and cached.exists() else b''
        if len(private) != F.FALCON_PRIVATE:
            private = F.root_key(falcon, account, NAMESPACE)[0]
        if scheme == 'ed25519':
            signed = F.grant_signed(chain, account, nonce, F.ed25519(session_seed(account, nonce))[1])
            out.append(F.finish(signed, falcon.sign(private, signed)))
        else:
            key = F.session_key(scheme, session_seed(account, nonce), nonce, falcon, cache)
            out += F.session_grant(chain, account, nonce, key, lambda m: falcon.sign(private, m))
    return out


def _service_grants(job):
    """Slot 0's grants at the root nonces `nonces`, signed by its root key (production roots, a chain's first term),
    each to a session key from os.urandom that is never kept."""
    path, market, private, chain, nonces = job
    F.MARKET, F.MARKETS = market, (0, market)
    falcon = F.Falcon(path)
    out = []
    for nonce in nonces:
        signed = F.grant_signed(chain, 0, nonce, F.ed25519(os.urandom(32))[1])
        out.append(F.finish(signed, falcon.sign(private, signed)))
    return out


def write_service_grants(path, grants):
    """Slot 0's grants, root nonce i the i-th: each as u32 length, then the grant."""
    draft = Path(path).with_suffix('.tmp')
    draft.write_bytes(b''.join(struct.pack('<I', len(g)) + g for g in grants))
    draft.replace(path)


def service_grant(path, nonce, chain, public, falcon):
    """Slot 0's grant at root nonce `nonce` from the chain's pre-signed grants, checked: slot 0, this chain, this
    nonce, signed by slot 0's root key `public`."""
    raw, at, index = Path(path).read_bytes(), 0, 0
    while at < len(raw):
        size = struct.unpack_from('<I', raw, at)[0]
        if index == nonce:
            grant = raw[at + 4:at + 4 + size]
            signed = len(F.grant_signed(chain, 0, nonce, bytes(32)))
            if (grant[:signed] != F.grant_signed(chain, 0, nonce, grant[signed - 32:signed])
                    or struct.unpack_from('<H', grant, signed)[0] != len(grant) - signed - 2
                    or not falcon.verify(public, grant[:signed], grant[signed + 2:])):
                raise ValueError(f"slot 0's pre-signed grant at root nonce {nonce} is not this chain's, signed by its key")
            return grant
        at, index = at + 4 + size, index + 1
    raise ValueError(f"slot 0's pre-signed grants are used up (root nonce {nonce}): start the market's chain again")


def publics_of(path, cache, pool, count=None):
    """The recipe roots' Falcon public keys, the first `count` (default every root; the slots above open on the
    chain and have none). With a cache, also one file of them all (100,000 roots: 90 MB, read in a moment, where
    100,000 small files take seconds a term)."""
    count = ACCOUNTS if count is None else count
    whole = cache / f'publics-{count}.bin' if cache else None
    if whole and whole.exists() and whole.stat().st_size == count * F.FALCON_PUBLIC:
        raw = whole.read_bytes()
        return [raw[i * F.FALCON_PUBLIC:(i + 1) * F.FALCON_PUBLIC] for i in range(count)]
    publics = list(pool.map(_root, [(path, i, cache) for i in range(count)], chunksize=64))
    if whole:
        draft = whole.with_suffix(f'.{os.getpid()}.tmp')
        draft.write_bytes(b''.join(publics))
        draft.replace(whole)
    return publics


def opening_of(collateral=None, net=None, received=None, sent=None, resting=None, test_faucet=True, chain=None,
               executed=0, cursors=None, sessions=None, keyless_from=None, opened=None, chain_nonce=None,
               service_root=None, settlement=None, credit_owner=None, credit_limit=None, short_d=None, short_r=None,
               changed=None, root_slh=None, deprecated=None, bridge_recipients=None, oracle_in=None, oracle_out=None,
               marketTransfer=None, worm_vm=None, spot=None, spotDropped=None, unified=None, adoption=None,
               relist=None, past_weeks=None, capped=None, market_terms=None):
    """The term's opening with its defaults, checked: each account's collateral (default the starting amount),
    position and received/sent totals (the dev chain's deposits and withdrawals, carried so a resent total credits
    nothing twice), the resting orders (each with its own position, at most `executed`), the test faucet flag
    (on in service mode: deposits on the dev chain, never on a real one), and the carried authority: the chain id
    (None for a chain's first term), the position the chain continues from, every root's cursor (sparse
    {account: [next, exhausted, revoked]}) and the session table in slot order; and the account slots that open on
    the chain (docs/transactions.md): every slot from `keyless_from` on is keyless in the
    genesis, except those an OPEN gave a key in an earlier term (`opened` {account: key hex}), which are roots;
    and the chain's random nonce (`chain_nonce`, hex; build() draws one for a chain's first term that has none); and,
    with production roots, slot 0's root key (`service_root`, hex; build() makes it in a chain's first term); and the
    market's settlement phase and record (`settlement`: {phase, source, n, value, k, s} as service_state.parse gives
    it; None or phase 0: Open). Only a record a state holds (core_b_live_sink.cu open_carried checks the same): Closed
    sets n alone, Final every field with the terms' k and every position paid out (net 0); either has no resting order.
    A TC_CREDIT market's line (docs/markets.md: `credit_owner`, 0xFFFFFFFF for none, or an
    account; `credit_limit`, `short_d`, `short_r`): present only with credit_owner; no line without an owner, none in a
    Final market, a shortfall only in a Final market, and then at most R (custody R - D >= 0).
    A TC_ORACLE_CASH market's totals (docs/oracle.md: `oracle_in`, every unit ever moved into
    the oracle, and `oracle_out`, every unit ever paid back): present only with oracle_in, and only with the credit line
    (TC_ORACLE_CASH requires TC_CREDIT); u64, never more out than ever came in (the card refuses that opening: 16).
    Root pairs and changes (docs/keys-and-identity.md): `changed` {account: Falcon key hex}, the roots a
    ROOT_CHANGE gave (any keyed slot, a genesis root too: they replace its genesis key), and `root_slh` {account: SLH-DSA
    half hex}, the paired roots' halves (32 bytes, not all zero), as service_state.parse gives them; both absent from
    an opening without them. `deprecated`: the market's deprecated session/root schemes (bit 1 << scheme id: 0x02
    Ed25519, 0x04 Falcon; docs/keys-and-identity.md), carried from the export (service_state.parse)
    into the description's deprecation section; absent for none. The opening hash does not take it (the genesis id
    does, through the section). `worm_vm`: a TC_WORM_VM market's carried v2 bank (its section, hex, as
    service_state.parse gives it): checked as the card's installer checks it but for the static code check and this
    node's arena (worm_vm_section.decode: the layout, the declared manifest head over the manifest, every field one a
    bank holds, an ownership index naming no position past `executed`, each blob's hash, every entry's code and weights
    mapped); absent for none.
    `spot`: the AMBA/USDC spot market's entry (spot_state.opening_section: the grid, the last fill's cost, the base side's
    columns; the quote side is `collateral`, `received` and `sent`), checked as spot_state.check_opening checks it;
    `spotDropped`: the orders the roll did not place (shown to their owners; not hashed). Absent for a futures market.
    `unified`: a unified chain's entry (the unified contract section 14; unified_state.py's
    `unified` entry: the AMBA columns, the directory, the live sections, the symbols; the USDC columns are `collateral`,
    `received` and `sent`), checked as the card's opening checks it (unified_state.check, 14.2); such an opening has no
    resting order, record, credit line, oracle totals, transfer section, v2 bank or position of its own (its sections
    hold its markets). Absent for a single market's chain."""
    collateral = [DEFAULT_LOTS * LOT_COLLATERAL] * ACCOUNTS if collateral is None else list(collateral)
    net = list(net or [0] * ACCOUNTS)
    received = list(received or [0] * ACCOUNTS)
    sent = list(sent or [0] * ACCOUNTS)
    resting = sorted(resting or [], key=lambda o: o['position'])
    executed = int(executed or 0)
    if len(collateral) != ACCOUNTS or (capped is None and any(c < 0 for c in collateral)):
        raise ValueError('collateral is one non-negative amount per account')
    if len(net) != ACCOUNTS or ((capped is None or capped.get('pool') is None) and sum(net)):
        raise ValueError('opening positions are one per account and sum to zero')
    if len(received) != ACCOUNTS or len(sent) != ACCOUNTS or any(v < 0 for v in received + sent):
        raise ValueError('received and sent are one non-negative total per account')
    if any(not (0 <= o['account'] < ACCOUNTS and o['side'] in (0, 1) and 0 <= o['price'] <= T and o['remaining'] > 0
                and 0 < o['position'] <= executed) for o in resting) or len({o['position'] for o in resting}) != len(resting):
        raise ValueError('a resting order is not one of a root, side 0/1, tick 0..1023, lots > 0, its own position '
                         'at most the opening position')
    resting = [dict(position=o['position'], account=o['account'], side=o['side'], price=o['price'],
                    remaining=o['remaining']) for o in resting]
    cursors = {str(int(a)): [int(x) for x in row] for a, row in (cursors or {}).items() if any(row)}
    if any(not 0 <= int(a) < ACCOUNTS or len(row) != 3 or row[1] not in (0, 1) for a, row in cursors.items()):
        raise ValueError('a root cursor is not [next, exhausted 0/1, revoked] of a root')
    # A Falcon session (docs/keys-and-identity.md) also carries its scheme and its 897-byte key,
    # whose sha256 is its key (service_state.session_carried; the card checks the same in open_carried).
    sessions = [dict(account=v['account'], active=v['active'], id=v['id'], granted_at=v['granted_at'], key=v['key'],
                     top=v['top'], used=v['used'],
                     **(dict(scheme=SCHEME_FALCON, way=int(v.get('way', 0)), falcon_key=v['falcon_key'])
                        if v.get('scheme') == SCHEME_FALCON else {}))
                for v in sessions or []]
    if any(not (0 <= v['account'] < ACCOUNTS and v['active'] in (0, 1) and 0 < v['granted_at'] <= executed
                and len(bytes.fromhex(v['key'])) == 32 and (v['top'] or not v['used'])) for v in sessions):
        raise ValueError('a session is not one a state holds (account, active 0/1, granted at 1..executed, key, window)')
    if any(v.get('scheme') == SCHEME_FALCON and (len(bytes.fromhex(v['falcon_key'])) != FALCON_PUBLIC or v['way'] not in (0, 1)
                                                or hashlib.sha256(bytes.fromhex(v['falcon_key'])).hexdigest() != v['key'])
           for v in sessions):
        raise ValueError('a Falcon session carries its way (0 or 1) and its 897-byte key, whose sha256 is its key')
    if chain is not None and len(bytes.fromhex(chain)) != 32:
        raise ValueError('the chain id is 32 bytes')
    if chain_nonce is not None and len(bytes.fromhex(chain_nonce)) != 32:
        raise ValueError('the chain nonce is 32 bytes')
    keyless_from = None if keyless_from is None else int(keyless_from)
    if keyless_from is not None and not 0 < keyless_from <= ACCOUNTS:
        raise ValueError('the keyless slots start above the service account (slot 0 at least) and at most at the last '
                         'root')
    opened = {str(int(a)): k for a, k in (opened or {}).items()}
    if any(keyless_from is None or not keyless_from <= int(a) < ACCOUNTS or len(bytes.fromhex(k)) != 897
           or bytes.fromhex(k)[0] != 9 for a, k in opened.items()):
        raise ValueError('an opened slot is not a keyless slot with a Falcon-512 key')
    if service_root is not None and (len(bytes.fromhex(service_root)) != 897 or bytes.fromhex(service_root)[0] != 9
                                     or keyless_from != 1):
        raise ValueError("slot 0's root key is a Falcon-512 key, with production roots (keyless_from 1)")
    if deprecated is not None and (int(deprecated) != deprecated or deprecated & ~F.DEPRECABLE):
        raise ValueError('deprecated schemes are a set of 0x02 (Ed25519) and 0x04 (Falcon)')
    changed = {str(int(a)): k for a, k in (changed or {}).items()}
    root_slh = {str(int(a)): k for a, k in (root_slh or {}).items()}
    keyed = set(range(keyless_from or ACCOUNTS)) | {int(a) for a in opened} | {int(a) for a in changed}
    if any(not 0 <= int(a) < ACCOUNTS or len(bytes.fromhex(k)) != 897 or bytes.fromhex(k)[0] != 9 or a in opened
           for a, k in changed.items()):
        raise ValueError('a changed root is a Falcon-512 key of a slot (not also an opened one)')
    if any(int(a) not in keyed or len(bytes.fromhex(k)) != 32 or not any(bytes.fromhex(k)) for a, k in root_slh.items()):
        raise ValueError('an SLH-DSA half is 32 bytes, not all zero, of a keyed slot')
    bridge_recipients = {str(int(a)): r for a, r in (bridge_recipients or {}).items()}
    if any(int(a) not in keyed or len(bytes.fromhex(r)) != 32 or not any(bytes.fromhex(r))
           for a, r in bridge_recipients.items()):
        raise ValueError('a carried bridge recipient is 32 bytes, not all zero, of a keyed slot')
    if any(int(a) not in keyed for a, row in cursors.items() if row[0] or row[1]):
        raise ValueError('a root cursor moved on a slot with no key')
    settlement = settlement_of(settlement_words(settlement)) if settlement else None
    if relist is not None:
        relist_words(relist)
        if spot:
            raise ValueError('weekly contracts require a futures market')
        if not chain and (relist['week_number'] != 1 or settlement):
            raise ValueError('a new weekly chain opens with its first contract')
    if settlement is not None:
        phase, source, _, value, k, s = settlement_words(settlement)
        if resting:
            raise ValueError('a closed or settled market has no resting order')
        if phase == 1 and (source or value or k or s):
            raise ValueError('a closed market records its oracle position alone')
        if phase == 2 and (k != (relist['terms'][2] if relist else (market_terms or TERMS)[2]) or any(net)):
            raise ValueError("a settled market records the terms' k and every position paid out")
    credit = {}
    if credit_owner is not None:
        credit = dict(credit_owner=int(credit_owner), credit_limit=int(credit_limit or 0), short_d=int(short_d or 0),
                      short_r=int(short_r or 0))
        final = bool(settlement) and settlement['phase'] == 2
        if credit['credit_owner'] != NO_CREDIT_OWNER and not 0 <= credit['credit_owner'] < ACCOUNTS:
            raise ValueError('the credit owner is an account or none (0xFFFFFFFF)')
        if any(v < 0 or v >= 1 << 64 for v in credit.values()):
            raise ValueError('the credit words are u64')
        if credit['credit_limit'] and (credit['credit_owner'] == NO_CREDIT_OWNER or final):
            raise ValueError('a credit line needs a credit owner and an unsettled market')
        if (credit['short_d'] or credit['short_r']) and not (final and credit['short_d'] and
                                                             credit['short_d'] <= credit['short_r']):
            raise ValueError('a shortfall is a Final market\'s, D > 0 and D <= R')
    elif credit_limit or short_d or short_r:
        raise ValueError('the credit words come with credit_owner')
    oracle = {}
    if oracle_in is not None:
        oracle = dict(oracle_in=int(oracle_in), oracle_out=int(oracle_out or 0))
        if not credit:
            raise ValueError('the oracle totals come with the credit line (TC_ORACLE_CASH requires TC_CREDIT)')
        if any(v < 0 or v >= 1 << 64 for v in oracle.values()):
            raise ValueError('the oracle totals are u64')
        if oracle['oracle_out'] > oracle['oracle_in']:
            raise ValueError('the oracle totals pay out more than ever came in')
    elif oracle_out:
        raise ValueError('the oracle totals come with oracle_in')
    vm = {}
    if worm_vm and not unified:
        try:
            decoded = WV.decode(bytes.fromhex(worm_vm), executed=executed)
        except ValueError as error:
            raise ValueError(f'the carried v2 bank is not one a market holds: {error}') from None
        if any(sub >= ACCOUNTS or owner >= ACCOUNTS for sub, owner in decoded['parsed']['allocations']) or \
                any(f['owner'] >= ACCOUNTS for f in decoded['parsed']['funds']):
            raise ValueError('the carried v2 bank names an account outside the roots')
        vm = dict(worm_vm=bytes.fromhex(worm_vm).hex())
    if capped is not None:
        if spot:
            raise ValueError('a spot market cannot carry capped futures ranges')
        # Validate the sparse state before hashing or allocating the card's dense column.
        range_section(capped, ACCOUNTS)
        curve = {'claims': {}, 'pool_pay_at_0': 0, 'exposure': 0, **capped}
        range_curve(curve, sum(net))
        check_range_orders(capped, resting)
        positions = {int(a) for a, slots in capped.get('claims', {}).items() if slots}
        if capped.get('pool') is None and positions:
            raise ValueError('a ranged position requires a backstop pool')
        if any(not 0 <= c < 1 << 63 for c in collateral):
            raise ValueError('zero-floor claim collateral must fit a nonnegative i64')
        if settlement and settlement['phase'] == 2 and (positions or capped.get('order_ranges')):
            raise ValueError('a settled market has no claims or resting ranges')
    spot_fields = {}
    if spot:
        spot = dict(grid=[int(x) for x in spot['grid']],
                    base=[int(x) for x in spot['base']], baseReceived=[int(x) for x in spot['baseReceived']],
                    baseSent=[int(x) for x in spot['baseSent']])
        SP.check_opening(dict(collateral=collateral, net=net, received=received, sent=sent, resting=resting, spot=spot,
                              settlement=settlement, credit_owner=credit_owner, oracle_in=oracle_in,
                              marketTransfer=marketTransfer, worm_vm=worm_vm), ACCOUNTS)
        spot_fields = dict(spot=spot, **({'spotDropped': list(spotDropped)} if spotDropped else {}))
    unified_fields = {}
    if unified:
        if spot or resting or settlement or credit_owner is not None or oracle_in is not None or marketTransfer or \
                any(net):
            raise ValueError('a unified opening holds its markets in its sections: no resting order, record, credit line, '
                             'oracle totals, transfer section, spot entry or position of its own')
        entry = dict(amba=[int(x) for x in unified['amba']], ambaReceived=[int(x) for x in unified['ambaReceived']],
                     ambaSent=[int(x) for x in unified['ambaSent']], directory=[dict(d) for d in unified['directory']],
                     sections=[dict(x) for x in unified.get('sections') or ()],
                     symbols={str(k): v for k, v in (unified.get('symbols') or {}).items()})
        if any(len(entry[k]) != ACCOUNTS for k in ('amba', 'ambaReceived', 'ambaSent')):
            raise ValueError('a unified opening has one AMBA, AMBA received and AMBA sent a root')
        state = US.state_of_opening(dict(collateral=collateral, received=received, sent=sent, executed=executed,
                                         test_faucet=test_faucet, unified=entry))
        try:
            US.check(state, ACCOUNTS)
        except US.OpeningRefused as refused:
            raise ValueError(f'a unified opening no chain holds: {refused}') from None
        unified_fields = dict(unified=entry)
        if worm_vm:
            # The engine's worm bank (docs/worm.md 6.8; stage 3): bound to one of this
            # opening's live spot sections, checked as the sink's worm_uni_install checks it (unified_state
            # .worm_section_check), its accounts inside the roots.
            try:
                decoded = US.worm_section_check(bytes.fromhex(worm_vm), state)
            except ValueError as error:
                raise ValueError(f'the carried engine bank is not one this chain holds: {error}') from None
            if any(sub >= ACCOUNTS or owner >= ACCOUNTS for sub, owner in decoded['parsed']['allocations']) or \
                    any(f['owner'] >= ACCOUNTS for f in decoded['parsed']['funds']):
                raise ValueError('the carried engine bank names an account outside the roots')
            vm = dict(worm_vm=bytes.fromhex(worm_vm).hex())
        if adoption:
            # The adoption term (contract 16): it continues the adopted chain (its chain id), carries no session, and
            # names one spot predecessor whose record reads back (unified_adopt.record_of).
            import unified_adopt as UA
            if not chain or sessions:
                raise ValueError('an adoption opening continues its predecessor\'s chain and carries no session')
            UA.record_of(adoption)
            unified_fields['adoption'] = dict(adoption)
    elif adoption:
        raise ValueError('an adoption opening is a unified one')
    return dict(collateral=collateral, net=net, received=received, sent=sent, resting=resting, **spot_fields,
                **unified_fields,
                **({'capped': capped} if capped is not None else {}),
                **({'relist': relist} if relist else {}), **({'past_weeks': past_weeks} if past_weeks else {}),
                test_faucet=bool(test_faucet), chain=chain, executed=executed, cursors=cursors, sessions=sessions,
                keyless_from=keyless_from, opened=opened, chain_nonce=chain_nonce, service_root=service_root,
                settlement=settlement, **credit, **oracle, **({'marketTransfer': marketTransfer} if marketTransfer is not None else {}), **({'changed': changed} if changed else {}),
                **({'root_slh': root_slh} if root_slh else {}), **({'deprecated': deprecated} if deprecated else {}),
                **({'bridge_recipients': bridge_recipients} if bridge_recipients else {}), **vm)


def check_validator_set(expected, publics, weights=None):
    """The genesis's validators are the set the previous term's end statement named (validator_keys.next-validators.json):
    the same Falcon keys and weights (this genesis's: --weights, else the fixture's), in order."""
    got = list(zip(publics, tuple(weights or F.WEIGHTS)))
    for i, (a, b) in enumerate(zip(expected, got)):
        if a != b:
            raise ValueError(f'validator {i} is not the one the previous term named for this term (its key holder '
                             'restarted after the handover: it joins at the next one)')
    if len(expected) != len(got):
        raise ValueError('the validator set the previous term named has another size')


def holder_authority(directory, root_publics, expected=None, weights=None, root_slh=None, deprecated=None,
                     identity=False, expected_identities=None):
    """The committee description from the four validators' key holders: their Falcon public keys in the configuration
    (fixture.canonical, with the network field this process set), then each holder's hot-key grant for it, every
    grant checked against its holder's Falcon key here. Returns (authority, the validators' public facts)."""
    from validator_keys import Holder
    holders = [Holder(directory, i) for i in range(F.VALIDATORS)]
    weights = tuple(weights or F.WEIGHTS)     # the consensus weights (--weights; default the recorded fixture's)
    if len(weights) != F.VALIDATORS or any(not 0 < int(w) < 1 << 32 for w in weights):
        raise ValueError(f'{F.VALIDATORS} positive consensus weights')
    validators, absent, lost = [], [], []
    for i, holder in enumerate(holders):
        try:
            held = holder.public()
        except (OSError, RuntimeError, ValueError):
            if expected is None:
                raise
            held = None
        if expected is not None and held is not None and held['falcon'] != expected[i][0]:
            lost.append(i)        # its holder answers with another key: the named one is gone for good
        if expected is not None and (held is None or held['falcon'] != expected[i][0]):
            # A validator the previous term named for this one whose key holder lost that key (it restarted: a power
            # loss of that validator, its memory gone) or cannot be reached: it sits this term out. Its named key stays
            # in the configuration (the previous quorum signed exactly that set), its hot-key grant is absent (zero
            # bytes, hot_key.cuh accept_hot_grants: no vote, certificate or statement of it verifies this term), and
            # the granted validators' weight must reach the quorum. This term's end names its holder's new key
            # (service.py publish_next_validators), so it rejoins with a fresh identity at the next term
            # (docs/runtime.md).
            absent.append(i)
            validators.append(dict(falcon=expected[i][0], instance=None))
        else:
            validators.append(held)
    if expected is not None:
        check_validator_set(expected, [v['falcon'] for v in validators], weights)
    total = sum(int(w) for w in weights)
    quorum = total - (total - 1) // 3
    if 0 in lost:
        raise NoTerm("the leader's (validator 0) key holder lost the key the previous term named for it: the term "
                     'pipeline has no leader change, so no term can be built on this chain (an operator re-anchors it)')
    if sum(int(w) for i, w in enumerate(weights) if i not in lost) < quorum:
        raise NoTerm(f'validators {lost} lost the keys the previous term named for them and the others do not reach '
                     'the consensus quorum: no term can be built on this chain (an operator re-anchors it)')
    if 0 in absent:
        raise ValueError("the leader's (validator 0) key holder cannot be reached: no term without it (retried)")
    if sum(int(w) for i, w in enumerate(weights) if i not in absent) < quorum:
        raise ValueError(f'validators {absent} cannot grant a hot key for this term and the others do not reach the '
                         'consensus quorum: no term can be built now (retried)')
    config = F.canonical(F.NETWORK, F.MARKETS, root_publics, [(v['falcon'], int(w)) for v, w in zip(validators, weights)])
    section = F.slh_section(root_slh, len(root_publics)) if root_slh else None   # paired roots: the SLH section
    deprecation = F.deprecation_section(deprecated)           # schemes deprecated at genesis: the deprecation section
    # The validators' identity keys (docs/keys-and-identity.md): each holder's; a validator sitting the
    # term out keeps the one the previous term named; the next set's, when it names them, must be exactly these.
    identities = None
    if identity:
        keys = []
        for i, v in enumerate(validators):
            key = v.get('slh') if i not in absent else (expected_identities[i] if expected_identities else None)
            if not key:
                raise ValueError(f'validator {i} has no identity key (its key holder makes none: tensor-slh or a '
                                 'key-holder cubin with tc_key_holder_slh_keygen)')
            keys.append(key)
        if expected_identities is not None and keys != list(expected_identities):
            raise ValueError('the validators\' identity keys are not the ones the previous term named for this one')
        identities = F.identity_section(keys)
    configuration = F.configuration_identity(config, len(root_publics), slh=section, deprecation=deprecation,
                                             identity=identities)
    falcon = F.Falcon(falcon_path())
    purposes = F.HOT_RECEIPTS | F.HOT_VOTES
    grants = b''
    for i, (holder, v) in enumerate(zip(holders, validators)):
        if i in absent:
            grants += bytes(F.HOT_GRANT_BYTES)
            continue
        hot, signature = holder.grant(configuration, purposes)
        if not falcon.verify(v['falcon'], F.hot_statement(configuration, i, hot, purposes), signature):
            raise RuntimeError(f'key holder {i} gave a hot-key grant its Falcon key did not sign')
        grants += hot + struct.pack('<QI', purposes, len(signature)) + signature.ljust(F.FALCON_SIG_MAX, b'\0')
    return config + grants + (section or b'') + (deprecation + F.DEPRECATION_MARK if deprecation else b'') + (
        identities + F.IDENTITY_MARK if identities else b''), [
        dict(falcon_sha256=hashlib.sha256(v['falcon']).hexdigest(),
                                                       instance=v['instance'],
                                  **({'absent': True} if i in absent else {}))
                             for i, v in enumerate(validators)]


def rotated_validator(falcon, index):
    """TEST: validator `index`'s fresh Falcon key pair after a rotation (a key holder that restarted; recipe, public
    namespace): what --test-rotated gives it, and what service.py publishes as its next key."""
    return F.root_key(falcon, 9000 + index, b'TEST rotated validator')


def terms_of(terms, allow_dynamic_k=False):
    """Validate the settlement grid and its maximum representable oracle value."""
    terms = [int(t) for t in terms]
    if len(terms) != 3:
        raise ValueError('expected three futures terms')
    lo, step, k = terms
    if (lo < 0 or step <= 0 or lo + T * step >= 1 << 64 or
            not (0 < k <= CO_K_MAX if allow_dynamic_k else k == TERMS[2])):
        raise ValueError(f'invalid futures terms {terms}')
    return terms


def opening_terms(opening, terms=None):
    """The term's terms: those its opening carries (`terms`, its previous term's: a later term of a chain, or a chain
    re-anchored from one), else `terms`, else TERMS (a chain's first term). A carried opening at other terms than `terms`
    is refused: its positions and resting orders are in its own terms' ticks."""
    if opening.get('relist'):
        contract = opening['relist']
        relist_words(contract)
        active = contract['terms']
        if any(named is not None and terms_of(named, True) != active for named in (opening.get('terms'), terms)):
            raise ValueError('weekly contract differs from opening terms')
        return list(active)
    carried = opening.get('terms')
    if carried is not None:
        carried = terms_of(carried, opening.get('capped') is not None)
        if terms is not None and terms_of(terms, opening.get('capped') is not None) != carried:
            raise ValueError(f'a later term opens at its previous term\'s terms {carried}, not {terms_of(terms)}: the '
                             'carried positions and orders are in those ticks')
        return carried
    return terms_of(TERMS if terms is None else terms, opening.get('capped') is not None)


def build(out, term=1, market=F.MARKET, previous=None, opening=None, anchor=None, workers=None, cache=None,
          granted=None, validator_keys=None, test_recipe_validators=False, test_recipe_roots=False,
          validator_set=None, weights=None, rotated=(), service_grants=None, identity=False, terms=None):
    """Write the term's corpus to the new directory `out`; return its manifest. `opening`: opening_of()'s
    arguments (default the starting allocation); `anchor`: the previous term's last committed (position, node
    hex). `granted`: the accounts whose session the bootstrap grants, each at its root cursor (default every
    account with no carried session; the service grants the accounts in use that have none, and any other gets
    its grant the first time it sends, docs/runtime.md). The bootstrap range is never empty: with
    no account to grant it grants a session of the last root, the service's own (service_account(): never
    an owner's account). `validator_keys`: the key holders' directory (production); else
    `test_recipe_validators` must be set (TEST: the public recipe validators and their key files). Without
    `test_recipe_roots` (production) no root comes from a recipe (the module docstring). `validator_set`: the
    [(Falcon public key, weight)] the previous term named for this one (its next-validators.json); the genesis is
    refused unless its validators are exactly those. `service_grants`: production roots, a later term of a chain: the
    term before's service-grants.bin (slot 0's pre-signed grants, the module docstring). `identity`: the description
    takes the validators' SLH-DSA identity keys (docs/keys-and-identity.md): their key holders', or TEST
    the recipe's (their seed files written beside the Falcon key files); `validator_set` may then be ([(Falcon public
    key, weight)], [identity key] or None) and its identity keys, when it names them, must be these. `terms`: a chain's
    first term's [lo value, value per tick, k] (default TERMS); a later term takes its opening's (`terms`, carried from
    the previous term) and is refused at others (opening_terms)."""
    expected_identities = None
    if isinstance(validator_set, tuple):
        validator_set, expected_identities = validator_set
    if bool(validator_keys) == bool(test_recipe_validators):
        raise ValueError('the validators: key holders (validator_keys) or, TEST, the recipe (test_recipe_validators)')
    F.MARKET, F.MARKETS = market, (0, market)   # this process builds one market (fixture's encoders read these)
    opening = dict(opening or {})
    terms = opening_terms(opening, terms)
    opening.pop('terms', None)         # stored at manifest level; weekly openings hash their copy in relist
    if not test_recipe_roots:
        if opening.get('keyless_from') not in (None, 1):
            raise ValueError('production roots: every slot but the service account (0) opens on the chain '
                             '(keyless_from 1)')
        opening['keyless_from'] = 1
    elif opening.get('service_root'):
        raise ValueError('a carried service root is production roots only')
    opening = opening_of(**opening, market_terms=terms)
    if opening['chain'] is None:
        opening['service_root'] = None      # a chain's first term (or a chain started again): slot 0's key is made here
    if opening['chain'] is None and opening['chain_nonce'] is None:
        opening['chain_nonce'] = chain_nonce()       # a chain's first term: a chain id of its own
    committed = opening_hash(opening)
    out = Path(out)
    out.mkdir(parents=True)
    path = falcon_path()
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    if cache:
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
    falcon = F.Falcon(path)
    service_root = None
    with ProcessPoolExecutor(workers) as pool:
        if test_recipe_roots:
            publics = publics_of(path, cache, pool, opening['keyless_from'])
        else:
            # Slot 0's root: made once per chain (its first term) from os.urandom, held by this process until the
            # chain's bootstrap grants are signed, never written; every later term of the chain carries its public key.
            if opening['service_root'] is None:
                service_root = falcon.keygen(os.urandom(48))
                opening['service_root'] = service_root[1].hex()
            elif not service_grants:
                raise ValueError("production roots: a later term of a chain needs slot 0's pre-signed grants "
                                 '(service_grants: the term before\'s service-grants.bin)')
            publics = [bytes.fromhex(opening['service_root'])]
        if opening['keyless_from'] is not None:
            # Keyless slots: all zero (committee.cuh configure), but those an OPEN gave a key.
            publics = publics + [
                bytes.fromhex(opening['opened'][str(a)]) if str(a) in opening['opened'] else bytes(F.FALCON_PUBLIC)
                for a in range(opening['keyless_from'], ACCOUNTS)]
        # A ROOT_CHANGE's key replaces the slot's genesis (or opened) key (docs/keys-and-identity.md).
        for a, key in opening.get('changed', {}).items():
            publics[int(a)] = bytes.fromhex(key)
        # The paired roots' SLH-DSA halves: the description's SLH section after the grants, which the configuration's
        # identity takes (runtime/genesis.cuh, committee.cuh configure) and so the hot-key grants sign; none when every
        # root is Falcon-only (the description and its genesis id as before).
        root_slh = opening.get('root_slh') or None
        deprecated = opening.get('deprecated') or None      # the deprecation section (one set for each listed market)
        saved = F.NETWORK
        F.NETWORK = network(market, term, previous, anchor, committed,
                            opening['chain_nonce'] if opening['chain'] is None else None)
        try:
            if validator_keys:
                validators, (authority, holders) = [], holder_authority(validator_keys, publics, validator_set, weights,
                                                                        root_slh, deprecated, identity,
                                                                        expected_identities)
            else:
                validators, holders = F.recipe_validators(falcon), None
                for index in rotated:      # TEST: recipe validators whose keys rotated (rotated_validator)
                    validators[index] = rotated_validator(falcon, index)
                if validator_set is not None:
                    check_validator_set(validator_set, [public for _, public in validators], weights)
                identities = None
                if identity:          # TEST: the recipe's identity keys (fixture.recipe_identities)
                    import slh as SLH
                    identities = F.recipe_identities(SLH.Signer())
                    if expected_identities is not None and identities != list(expected_identities):
                        raise ValueError('the recipe identity keys are not the ones the previous term named')
                authority = F.make_authority(falcon, publics, validators, weights, root_slh, deprecated, identities)
        finally:
            F.NETWORK = saved
        chain = F.Chain(authority, ACCOUNTS, [v[0] for v in validators])
        chain_id = bytes.fromhex(opening['chain']) if opening['chain'] else chain.id
        with_session = {v['account'] for v in opening['sessions']}
        gateway = range(opening['keyless_from'] or ACCOUNTS)    # the slots whose TEST root key the gateway holds
        accounts = sorted(set(gateway) - with_session if granted is None else set(granted)) or [
            service_account(opening['keyless_from'])]
        if test_recipe_roots and int(opening.get('deprecated') or 0) >> F.SCHEMES['falcon'] & 1:
            # Falcon deprecated (docs/keys-and-identity.md): a Falcon-only root acts no more, so no recipe
            # root's grant can apply. One request keeps the bootstrap range from being empty; every card refuses it
            # SCHEME_REFUSED, which the service expects of a term with Falcon deprecated.
            accounts = [service_account(opening['keyless_from'])]
        if accounts[0] < 0 or accounts[-1] >= len(gateway):
            raise ValueError('a granted account is not one of the recipe roots')
        cursors = cursor_rows(opening['cursors'], ACCOUNTS)
        if any(cursors[a][1] for a in accounts):
            raise ValueError('a granted account has used every root nonce')
        nonces = [(a, cursors[a][0]) for a in accounts]
        # With Ed25519 deprecated at genesis the bootstrap grants Falcon sessions (GRANT and GRANT_KEYED 0x01 are refused).
        scheme = 'falcon' if int(opening.get('deprecated') or 0) >> F.SCHEME_ED25519 & 1 else 'ed25519'
        if not test_recipe_roots:
            if scheme != 'ed25519':
                raise ValueError("production roots: slot 0's pre-signed grants are Ed25519 sessions, which a genesis "
                                 'deprecating Ed25519 refuses (not built)')
            if accounts != [0]:
                raise ValueError('production roots: the bootstrap grants the service account (0) only')
            stock = out / SERVICE_GRANTS_FILE
            if service_root:
                # The chain's first term: all of slot 0's grants, then its private key goes.
                step = -(-SERVICE_GRANTS // workers)
                parts = [list(range(i, min(i + step, SERVICE_GRANTS))) for i in range(0, SERVICE_GRANTS, step)]
                write_service_grants(stock, [g for part in pool.map(
                    _service_grants, [(path, market, service_root[0], chain_id, p) for p in parts]) for g in part])
                service_root = None
            else:
                stock.write_bytes(Path(service_grants).read_bytes())
            grants = [service_grant(stock, nonces[0][1], chain_id, bytes.fromhex(opening['service_root']), falcon)]
        else:
            chunks = [nonces[i:i + 64] for i in range(0, len(nonces), 64)]
            grants = [g for part in pool.map(_grants, [(path, chain_id, list(c), cache, scheme) for c in chunks])
                      for g in part]
    body, root = kept_body(grants)
    (out / 'b000.body').write_bytes(body)
    (out / 'authority.bin').write_bytes(authority)
    bootstrap = dict(file='b000.body', begin=0, end=len(grants), bytes=len(body), root=root,
                     sha256=hashlib.sha256(body).hexdigest())
    old = os.umask(0o077)
    try:
        for i, (private, _) in enumerate(validators):       # TEST recipe validators only (none with key holders)
            key = out / 'keys' / f'M{i}' / 'keys' / f'validator-{i}.key'
            key.parent.mkdir(parents=True)
            key.write_bytes(private)
            if identity:      # its identity seed (validator_keys.identity_sign signs term ends with it)
                (key.parent / f'validator-{i}.slh.key').write_bytes(F.recipe_identity_seed(i))
    finally:
        os.umask(old)
    if holders:
        # Public only: the configuration the term's drivers ask their key holders for (validator_keys.load_secret),
        # and which holder instance (and Falcon key) each validator is this term.
        holder_fields = dict(validator_keys=dict(source='holders', configuration=chain.configuration.hex(),
                                                validators=holders))
    else:
        holder_fields = {}
    manifest = dict(format=FORMAT, term=term, market=market, genesis=chain.id.hex(), chain_id=chain_id.hex(),
                    terms=terms, **opening, opening_sha256=committed, bootstrap=bootstrap, ranges=[],
                    accounts=ACCOUNTS, session=SESSION, granted=[list(n) for n in nonces],
                    signer_namespace=NAMESPACE.decode(), test_recipe_roots=bool(test_recipe_roots),
                    weights=list(weights or F.WEIGHTS),
                    **({'validator_identity': [k.hex() for k in F.identity_keys(F.split_identity(authority)[1])]}
                       if identity else {}),
                    previous=previous, anchor=dict(position=anchor[0], node=anchor[1]) if anchor else None,
                    **holder_fields)
    write_manifest(out, manifest)
    return manifest


def write_manifest(out, manifest):
    draft = Path(out) / 'manifest.json.tmp'
    draft.write_text(json.dumps(manifest, indent=1) + '\n')
    draft.replace(Path(out) / 'manifest.json')


def check_opening(manifest):
    """The manifest's opening is the one its genesis commits to (opening_sha256, in the network field)."""
    got = opening_hash(manifest)
    if got != manifest['opening_sha256']:
        raise ValueError('the manifest opening is not the one its genesis commits to')
    return manifest


def range_arguments(ap):
    ap.add_argument('--ranges', action='store_true', help='enable capped ranges on futures markets')
    ap.add_argument('--range-pool', '--ranges-pool', dest='ranges_pool', type=int, metavar='ACCOUNT',
                    help='tail pool account for each futures market (service default: its house/credit owner)')
    ap.add_argument('--range-sigma', '--ranges-sigma', dest='ranges_sigma', type=int, metavar='TICKS',
                    help="override listing sigma in ticks (default: Solana's 40%% annualized volatility scaled "
                         "to the market's index, tick size and time to expiry at listing)")
    ap.add_argument('--range-spread-bps', '--ranges-spread-bps', dest='ranges_spread_bps', type=int,
                    default=RB.SOLANA_DEFAULT_SPREAD_BPS, help='spread on gross tail premium (default: 25 bps)')


def initial_capped(args, vpt, index_value, days_to_expiry):
    """Freeze the tail model at listing, using the board index and expiry in market units."""
    pool = args.ranges_pool if args.ranges_pool is not None else getattr(args, 'house_worm', None)
    return RB.range_terms(index_value, vpt, days_to_expiry, pool=pool, sigma=args.ranges_sigma,
                          spread_bps=args.ranges_spread_bps)


def main():
    global ACCOUNTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('--term', type=int, default=1)
    ap.add_argument('--market', type=int, default=F.MARKET)
    ap.add_argument('--previous', help="the previous term's genesis id (hex)")
    ap.add_argument('--key-cache', type=Path)
    ap.add_argument('--accounts', type=int, default=ACCOUNTS, help="the image's roots (TC_TRAFFIC_ROOTS)")
    ap.add_argument('--granted', type=Path, help='JSON list: the accounts the bootstrap grants, each at its root '
                    'cursor (default every account without a carried session; none: the service account)')
    ap.add_argument('--workers', type=int, help='key generation processes (default up to 8)')
    ap.add_argument('--opening', type=Path,
                    help='JSON {collateral, net, received, sent, resting, test_faucet, chain, executed, cursors, '
                         'sessions, settlement, and for a TC_CREDIT market credit_owner, credit_limit, short_d, '
                         'short_r, and for a TC_ORACLE_CASH market oracle_in, oracle_out}: the opening state (default '
                         'the starting allocation)')
    ap.add_argument('--anchor', help="POSITION:NODE, the previous term's last committed anchor (node id hex)")
    ap.add_argument('--keyless-from', type=int,
                    help='account slots from this one on are keyless (they open on the chain: OPEN), but those the '
                         "opening's `opened` lists (default: the opening's keyless_from, else none)")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument('--validator-keys', type=Path, metavar='DIR',
                     help="the validators' key holders' socket directory (validator_keys.py serve): production keys, "
                          'never on a disk')
    who.add_argument('--test-recipe-validators', action='store_true',
                     help="TEST: the four public recipe validators ('traffic-validator-i'), their key files written")
    ap.add_argument('--validator-identity', action='store_true',
                    help="the description takes the validators' SLH-DSA identity keys (their key holders', or TEST the "
                         "recipe's): each term end is then SLH-signed and a deprecation can be certified "
                         '(docs/keys-and-identity.md)')
    ap.add_argument('--validator-set', type=Path, metavar='NEXT_VALIDATORS_JSON',
                    help="the validator set the previous term named for this one (its run's next-validators.json, "
                         'validator_keys.py next_set): refused unless the validators are exactly those')
    ap.add_argument('--test-recipe-roots', action='store_true',
                    help="TEST: account roots below keyless_from from the public recipe (the gateway holds their keys); "
                         'without it no root comes from a recipe (production)')
    ap.add_argument('--service-grants', type=Path, metavar='SERVICE_GRANTS_BIN',
                    help="production roots, a later term of a chain: the term before's service-grants.bin (slot 0's "
                         'pre-signed grants)')
    ap.add_argument('--weights', help='the four validators\' consensus weights, e.g. 1,1,1,1 (quorum 3: any one may '
                                      'fail); default the recorded fixture\'s 1,2,3,4 (quorum 7 of 10)')
    ap.add_argument('--test-rotated', default='',
                    help="TEST: comma list of validators with a rotated key (rotated_validator), e.g. 1")
    ap.add_argument('--terms', metavar='LO,VPT,K',
                    help="a chain's first term's terms (default TERMS); a later term opens at its opening's (the "
                         'previous term\'s) and is refused at others')
    ap.add_argument('--no-test-faucet', action='store_true',
                    help='genesis without the test faucet flag (docs/bridge.md; a '
                         'production sink refuses the flag)')
    range_arguments(ap)
    ap.add_argument('--ranges-pool-collateral', type=int, metavar='ATOMS')
    args = ap.parse_args()
    ACCOUNTS = args.accounts
    anchor = None
    if args.anchor:
        position, _, node = args.anchor.partition(':')
        anchor = (int(position), node if node and int(node, 16) else None)
    opening = json.loads(args.opening.read_text()) if args.opening else {}
    if args.no_test_faucet:
        opening['test_faucet'] = False
    if args.keyless_from is not None:
        opening['keyless_from'] = args.keyless_from
    terms = [int(t) for t in args.terms.split(',')] if args.terms else None
    if (args.ranges or os.environ.get('TC_TERM_RANGES') == '1') and 'capped' not in opening and not opening.get('spot'):
        import time
        import oracle_gateway as OG
        now = int(time.time())
        contract = opening.get('relist') or {}
        grid = contract.get('terms') or opening.get('terms') or terms or TERMS
        expiry = contract.get('expiry_ts', OG.next_quarter(now))
        opening['capped'] = initial_capped(args, grid[1], 50_000_000 if contract else OG.BASE,
                                           max(0, expiry - now) / 86400)
    if args.ranges_pool_collateral is not None:
        pool = (opening.get('capped') or {}).get('pool')
        if pool is None or not 0 <= pool < ACCOUNTS or opening.get('chain'):
            ap.error('--ranges-pool-collateral requires a pool in a first-term futures opening')
        collateral = list(opening.get('collateral') or [DEFAULT_LOTS * LOT_COLLATERAL] * ACCOUNTS)
        collateral[pool] = args.ranges_pool_collateral
        opening['collateral'] = collateral
    try:
        m = build(args.out, args.term, args.market, args.previous, opening=opening or None, anchor=anchor,
                  workers=args.workers, cache=args.key_cache,
                  granted=json.loads(args.granted.read_text()) if args.granted else None,
                  validator_keys=args.validator_keys, test_recipe_validators=args.test_recipe_validators,
                  test_recipe_roots=args.test_recipe_roots,
                  validator_set=VK.read_next_set(args.validator_set, identities=True) if args.validator_set else None,
                  weights=[int(w) for w in args.weights.split(',')] if args.weights else None,
                  rotated=[int(v) for v in args.test_rotated.split(',') if v], service_grants=args.service_grants,
                  identity=args.validator_identity,
                  terms=terms)
    except NoTerm as error:
        print(f'genesis.py: {error}', file=sys.stderr, flush=True)
        sys.exit(NO_TERM_EXIT)
    print(json.dumps(dict(term=m['term'], market=m['market'], genesis=m['genesis'], grants=m['bootstrap']['end'],
                          opening=m['opening_sha256'])))


if __name__ == '__main__':
    main()
