"""Test equipment for the traffic harness: genesis, keys, signed requests, range anchors and
COMMIT certificates, built on the processor from public recipes.

TEST KEYS ONLY. Every key here is derived from a published recipe string (as the existing
fixtures' keys are: tests/auth_gpu.py "key-0000", tests/consensus_gpu.py
"consensus-validator-0"). They exist only in memory (or, asked, in a mode-600 key cache, as
genesis.py --key-cache keeps root keys), are never printed, and must never hold anything of value.

Session keys are Ed25519 (session_seed) or, since 6 December 2026, Falcon-512 derived from the same
seed (falcon_session_key; docs/keys-and-identity.md). `python3 test_falcon_sessions.py` checks
the Falcon session encoders on the host with the reference library.

Formats follow the execution sink's sources (tests/testnet/cb/pinned/sink, paths below are
inside crates/tensor-gpu/kernels/):
- request: protocol/auth_wire.cuh (begin, parse; 104-byte header, 64-byte trade body,
  u16 signature length, signature over header+body)
- genesis configuration and identity: runtime/genesis.cuh, protocol/committee.cuh configure,
  protocol/hot_key.cuh (hot_derive, hot_statement, bind_grants), tests/runtime_setup.py
- range anchor: protocol/core_b_term_prefix.cuh term_range_name
- vote and certificate: core_b_term_prefix.cuh term_vote_message, core_b_term_wire.cuh put_proof

`python3 fixture.py selfcheck --data DIR` checks these encoders against the recorded fixture
(the 512x8192 corpus and its keys): it must reproduce the recorded genesis id, every validator's
hot key, both COMMIT certificates the pinned probe embeds byte for byte, and accept the recorded
grants' Falcon signatures.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import struct

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

MARKET = 7                      # the sink's market (core_b_live_sink.cu MARKET)
MARKETS = (0, 7)                # the recorded fixture's genesis market list
HEADER_BYTES = 104
GRANT, REVOKE, TRADE, CASH = 1, 2, 3, 9
OP_LIMIT, OP_CANCEL = 1, 2
TRADE_BODY = struct.Struct('<4B5I5Q')   # auth_wire.cuh trade_bytes: 64 bytes, reserved[3] last; zero but a CASH
#                                         withdraw's reserved[1..2], its destination commitment (service/bridge.py)
FALCON_PRIVATE, FALCON_PUBLIC, FALCON_SIG_MAX = 1281, 897, 713
HOT_GRANT_BYTES = 32 + 8 + 4 + FALCON_SIG_MAX
HOT_RECEIPTS, HOT_VOTES = 1, 2
TERM_PREPARE, TERM_COMMIT = 1, 2
ANCHOR = struct.Struct('<QQ32s')
RANGE = struct.Struct('<QQQ32s32s')
VALIDATORS = 4
WEIGHTS = (1, 2, 3, 4)          # the recorded fixture committee (quorum 7)
NETWORK = hashlib.sha256(b'Tensor traffic harness TEST ONLY').digest()


def pad32(text):
    return text.encode().ljust(32, b'\0')


def sha(data):
    return hashlib.sha256(data).digest()


# ---- Falcon (the pinned independent C reference, det512) ------------------------------------------------------
FALCON_CANDIDATES = (os.environ.get('TRAFFIC_FALCON_LIB', ''),
                     '/opt/ameba-dev/cache/tensor-l1-a100run/ref/falcon-reference.so',
                     '/opt/ameba-dev/cache/l1-service/falcon-reference.so',
                     '/workspace/l1/base/ref/falcon-reference.so')


class Falcon:
    """falcon-reference.so (the det512 reference the GPU fixtures' known answers come from;
    tests/falcon_vectors.py). Keys from a recipe: SHAKE256 seeded with the recipe bytes."""

    def __init__(self, path=None):
        path = path or next((p for p in FALCON_CANDIDATES if p and Path(p).exists()), None)
        if not path:
            raise FileNotFoundError('falcon-reference.so not found (set TRAFFIC_FALCON_LIB)')
        self.path = Path(path)
        lib = ctypes.CDLL(str(self.path.resolve()))
        self.rng_init = lib.shake256_init_prng_from_seed
        self.rng_init.argtypes, self.rng_init.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], None
        self._keygen = lib.falcon_det512_keygen
        self._keygen.argtypes, self._keygen.restype = [ctypes.c_void_p] * 3, ctypes.c_int
        self._sign = lib.falcon_det512_sign_compressed
        self._sign.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
                               ctypes.c_void_p, ctypes.c_size_t]
        self._sign.restype = ctypes.c_int
        self._verify = lib.falcon_det512_verify_compressed
        self._verify.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self._verify.restype = ctypes.c_int

    def keygen(self, recipe):
        rng = (ctypes.c_uint64 * 26)()
        private, public = (ctypes.c_uint8 * FALCON_PRIVATE)(), (ctypes.c_uint8 * FALCON_PUBLIC)()
        try:
            self.rng_init(rng, recipe, len(recipe))
            if self._keygen(rng, private, public):
                raise RuntimeError('falcon keygen failed')
            return bytes(private), bytes(public)
        finally:
            ctypes.memset(rng, 0, ctypes.sizeof(rng))
            ctypes.memset(private, 0, ctypes.sizeof(private))

    def sign(self, private, message):
        signature = (ctypes.c_uint8 * FALCON_SIG_MAX)()
        size = ctypes.c_size_t(FALCON_SIG_MAX)
        if self._sign(signature, ctypes.byref(size), private, message, len(message)):
            raise RuntimeError('falcon sign failed')
        return bytes(signature[:size.value])

    def verify(self, public, message, signature):
        return self._verify(signature, len(signature), public, message, len(message)) == 0


def ed25519(seed):
    key = Ed25519PrivateKey.from_private_bytes(seed)
    return key, key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


# ---- genesis -----------------------------------------------------------------------------------------------------
def canonical(network, markets, account_publics, validators):
    """The genesis configuration bytes (runtime/genesis.cuh genesis_base; version 1)."""
    out = pad32('amoeba/tensor/runtime/v1') + struct.pack('<II', 1, 1) + network + struct.pack('<I', len(markets))
    out += b''.join(struct.pack('<I', m) for m in markets)
    out += b''.join(account_publics)
    out += b''.join(public + struct.pack('<Q', weight) for public, weight in validators)
    return out


def configuration_identity(config, roots, markets=len(MARKETS), slh=None, deprecation=None, identity=None):
    """committee.cuh configure: H(domain, network, R, roots, N, (key, weight)...[, the roots' SLH-DSA halves][, u32 LE
    length || the deprecation sets]). `slh`: the description's SLH section (roots x 32 bytes,
    docs/keys-and-identity.md), hashed after the committee only when not all zero; `deprecation`: its
    deprecation section's sets (a u32 a listed market, without the DEPRECA1 mark; docs/keys-and-identity.md),
    hashed after that only when present. Every configuration without them keeps its identity."""
    network = sha(config[:76 + 4 * markets])
    at = 76 + 4 * markets
    keys = config[at:at + roots * FALCON_PUBLIC]
    validators = config[at + roots * FALCON_PUBLIC:]
    if len(keys) != roots * FALCON_PUBLIC or len(validators) != VALIDATORS * (FALCON_PUBLIC + 8):
        raise ValueError('configuration length does not match the root count')
    if slh is not None and len(slh) != roots * SLH_KEY_BYTES:
        raise ValueError('an SLH section is 32 bytes a root')
    if identity is not None and (len(identity) != VALIDATORS * IDENTITY_KEY_BYTES or len(identity_keys(identity)) !=
                                 VALIDATORS):
        raise ValueError('an identity section is one non-zero 32-byte key a validator, no two equal')
    return sha(pad32('amoeba/tensor/genesis/v1') + network + struct.pack('<I', roots) + keys +
               struct.pack('<I', VALIDATORS) + validators + (slh if slh and any(slh) else b'') +
               (struct.pack('<I', len(deprecation)) + deprecation if deprecation is not None else b'') +
               (pad32(IDENTITY_DOMAIN) + identity if identity is not None else b''))


# The validators' identity keys (docs/keys-and-identity.md): the description's last section, N x 32 bytes
# (each validator's SLH-DSA-SHA2-128s public key, in committee order) then IDENTITY_MARK (runtime/genesis.cuh).
IDENTITY_MARK = b'VSLHID01'
IDENTITY_DOMAIN = 'amoeba/tensor/validator-slh/v1'
IDENTITY_KEY_BYTES = 32
IDENTITY_LABEL = b'amoeba-l1/validator/slh-dsa-sha2-128s'


def identity_keys(section):
    """The distinct non-zero 32-byte keys of an identity section (fewer than VALIDATORS: not a valid one)."""
    keys = [section[i * IDENTITY_KEY_BYTES:(i + 1) * IDENTITY_KEY_BYTES] for i in range(len(section) // IDENTITY_KEY_BYTES)]
    return [k for i, k in enumerate(keys) if any(k) and k not in keys[:i]]


def split_identity(authority):
    """(the authority without its identity section, the section or None)."""
    size = VALIDATORS * IDENTITY_KEY_BYTES
    if len(authority) >= size + 8 and authority[-8:] == IDENTITY_MARK:
        return authority[:-size - 8], authority[-size - 8:-8]
    return authority, None


def identity_section(keys):
    """The identity section's bytes (without its mark) of VALIDATORS keys, or None for none."""
    if not keys:
        return None
    section = b''.join(keys)
    if len(keys) != VALIDATORS or len(identity_keys(section)) != VALIDATORS:
        raise ValueError('identity keys: one non-zero 32-byte key a validator, no two equal')
    return section


def recipe_identity_seed(validator):
    """TEST: validator `validator`'s identity seed from the public recipe (pinned/bundle/driver/validator_keys.py
    recipe_identity_seed: HKDF-SHA256 of sha256('traffic-validator-i') with IDENTITY_LABEL). Anyone has it."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    return HKDF(algorithm=hashes.SHA256(), length=48, salt=None, info=IDENTITY_LABEL).derive(
        sha(f'traffic-validator-{validator}'.encode()))


def recipe_identities(signer):
    """TEST: the four recipe validators' identity public keys (`signer`: slh.Signer)."""
    return [signer.keygen(recipe_identity_seed(i))[1] for i in range(VALIDATORS)]


DEPRECATION_MARK = b'DEPRECA1'           # runtime/genesis.cuh: the deprecation section ends with it
DEPRECABLE = 0x06                        # bit 1 << scheme id: Ed25519 (0x02), Falcon (0x04)


def split_authority(authority, roots, markets=None):
    """(configuration, grants, SLH section or None, deprecation sets or None) of a committee description
    (runtime/genesis.cuh description_sections): after the grants, an optional SLH section (roots x 32 bytes, never all
    zero), then an optional deprecation section (a u32 set a listed market, then DEPRECA1; never all zero)."""
    markets = struct.unpack_from('<I', authority, 72)[0] if markets is None else markets
    authority, _ = split_identity(authority)      # the identity section, last (fixture.split_identity gives it)
    base = 76 + 4 * markets + roots * FALCON_PUBLIC + VALIDATORS * (FALCON_PUBLIC + 8)
    end, grants = len(authority), VALIDATORS * HOT_GRANT_BYTES
    deprecation = None
    if end >= base + grants + 4 * markets + 8 and authority[-8:] == DEPRECATION_MARK:
        end -= 4 * markets + 8
        deprecation = authority[end:end + 4 * markets]
        sets = struct.unpack(f'<{markets}I', deprecation)
        if not any(sets) or any(x & ~0x06 for x in sets):
            raise ValueError('a deprecation section names Ed25519 (0x02) and Falcon (0x04) only, and some')
    if end == base + grants:
        return authority[:base], authority[base:end], None, deprecation
    if end == base + grants + roots * SLH_KEY_BYTES and any(authority[base + grants:end]):
        return authority[:base], authority[base:base + grants], authority[base + grants:end], deprecation
    raise ValueError('authority length does not match the root count')


def deprecation_section(deprecated, markets=None):
    """The deprecation section's sets (a u32 a listed market) of `deprecated` (a set for every listed market, bit
    1 << scheme id: 0x02 Ed25519, 0x04 Falcon; or {market id: set}), or None for none."""
    markets = tuple(MARKETS if markets is None else markets)
    if not deprecated:
        return None
    sets = [int(deprecated.get(m, deprecated.get(str(m), 0))) if isinstance(deprecated, dict) else int(deprecated)
            for m in markets]
    if not any(sets) or any(x & ~0x06 for x in sets):
        raise ValueError('deprecated schemes: 0x02 (Ed25519) and 0x04 (Falcon) only')
    return struct.pack(f'<{len(sets)}I', *sets)


def hot_seed(configuration, identity, falcon_private):
    """hot_key.cuh hot_derive: the ed25519 seed of a validator's hot key."""
    return sha(pad32('amoeba/tensor/hot-key/v1') + configuration + struct.pack('<I', identity) + falcon_private)


def hot_statement(configuration, identity, key, purposes):
    return pad32('amoeba/tensor/hot-grant/v1') + configuration + struct.pack('<I', identity) + key + struct.pack('<Q', purposes)


def grant_id(configuration, identity, grant):
    if not any(grant[:HOT_GRANT_BYTES]):
        return bytes(32)    # an absent grant (hot_key.cuh accept_hot_grants): the validator sits the term out
    statement = hot_statement(configuration, identity, grant[:32], struct.unpack_from('<Q', grant, 32)[0])
    return sha(pad32('amoeba/tensor/vote-grant-id/v1') + statement)


def genesis_id(configuration, grants):
    ids = b''.join(grant_id(configuration, i, grants[i * HOT_GRANT_BYTES:(i + 1) * HOT_GRANT_BYTES])
                   for i in range(VALIDATORS))
    return sha(pad32('amoeba/tensor/genesis/v2') + configuration + struct.pack('<I', VALIDATORS) + ids)


class Chain:
    """A genesis and its committee's hot keys, from an authority (committee description) and
    the validators' Falcon private keys. Signs COMMIT certificates for ranges of this chain."""

    def __init__(self, authority, roots, validator_privates):
        self.authority, self.roots = authority, roots
        config, grants, slh, deprecation = split_authority(authority, roots, len(MARKETS))
        # The listed markets' deprecated schemes (the deprecation section; {} for none).
        self.deprecated = dict(zip(MARKETS, struct.unpack(f'<{len(MARKETS)}I', deprecation))) if deprecation else {}
        self.root_publics = [config[76 + 8 + i * FALCON_PUBLIC:76 + 8 + (i + 1) * FALCON_PUBLIC] for i in range(roots)]
        # The roots' SLH-DSA halves (all zero: a Falcon-only root; every root without an SLH section).
        self.root_slh = [slh[i * SLH_KEY_BYTES:(i + 1) * SLH_KEY_BYTES] if slh else bytes(SLH_KEY_BYTES)
                         for i in range(roots)]
        self.identity = split_identity(authority)[1]       # the validators' identity keys (none: None)
        self.configuration = configuration_identity(config, roots, slh=slh, deprecation=deprecation,
                                                    identity=self.identity)
        self.id = genesis_id(self.configuration, grants)
        self.grant_ids = [grant_id(self.configuration, i, grants[i * HOT_GRANT_BYTES:]) for i in range(VALIDATORS)]
        self.hot = []
        for i, private in enumerate(validator_privates):
            if not any(grants[i * HOT_GRANT_BYTES:(i + 1) * HOT_GRANT_BYTES]):
                self.hot.append(None)      # an absent grant: no hot key this term
                continue
            key, public = ed25519(hot_seed(self.configuration, i, private))
            if public != grants[i * HOT_GRANT_BYTES:i * HOT_GRANT_BYTES + 32]:
                raise ValueError(f'validator {i} key does not derive the granted hot key')
            self.hot.append(key)

    # -- ranges and certificates --
    def range_anchor(self, term, begin, end, parent, orders):
        name = (pad32('amoeba/tensor/term-range/v1') + self.id + struct.pack('<I', MARKET) +
                struct.pack('<QQQ', term, begin, end) + parent + orders)
        return ANCHOR.pack(term, end, sha(name))

    def vote_message(self, signer, phase, anchor):
        term, position, ident = ANCHOR.unpack(anchor)
        return (pad32('amoeba/tensor/term-vote/v1') + self.id + self.grant_ids[signer] +
                struct.pack('<III', MARKET, signer, phase) + struct.pack('<QQ', term, position) + ident)

    def certificate(self, target, signers=(0, 1, 2, 3), phase=TERM_COMMIT, indices=None, path=()):
        """core_b_term_wire.cuh put_proof. Default: every signer signs the target itself (count 0)."""
        term, position, ident = ANCHOR.unpack(target)
        anchors = [target]
        for rng in path:
            r_term, begin, end, parent, orders = RANGE.unpack(rng)
            if (begin, parent) != (ANCHOR.unpack(anchors[-1])[1], ANCHOR.unpack(anchors[-1])[2]):
                raise ValueError('certificate path does not extend the target')
            anchors.append(self.range_anchor(r_term, begin, end, parent, orders))
        indices = indices or {s: 0 for s in signers}
        mask = sum(1 << s for s in signers)
        out = (b'TC/term-wire/v1\0' + self.id + struct.pack('<III', MARKET, 2, phase) +
               struct.pack('<QQ', term, position) + ident + struct.pack('<QI', mask, len(path)))
        for s in sorted(signers):
            out += struct.pack('<I', indices[s]) + self.hot[s].sign(self.vote_message(s, phase, anchors[indices[s]]))
        return out + b''.join(rng[8:] for rng in path)


def recipe_validators(falcon):
    """The harness's own four TEST validators (recipe 'traffic-validator-i')."""
    return [falcon.keygen(f'traffic-validator-{i}'.encode()) for i in range(VALIDATORS)]


def root_key(falcon, index, signer_namespace=b''):
    """Account root `index` (recipe 'traffic-root-NNNNN'): (private, public)."""
    return falcon.keygen(f'traffic-root-{index:05}'.encode() + signer_namespace)


def session_seed(account, session, signer_namespace=b''):
    """An account's session `session` ed25519 seed (recipe; TEST ONLY)."""
    return sha(pad32('amoeba/tensor/traffic-session/v1') + struct.pack('<II', account, session) + signer_namespace)


def slh_section(root_slh, roots):
    """The SLH section of `roots` roots from their halves (a list of 32-byte halves, or {account: half}), or None when
    every root is Falcon-only (no section: the description is as before)."""
    halves = root_slh if isinstance(root_slh, (list, tuple)) else [
        (root_slh or {}).get(a, (root_slh or {}).get(str(a), bytes(SLH_KEY_BYTES))) for a in range(roots)]
    section = b''.join(bytes.fromhex(h) if isinstance(h, str) else bytes(h) for h in halves)
    if len(section) != roots * SLH_KEY_BYTES:
        raise ValueError('an SLH half is 32 bytes, one a root')
    return section if any(section) else None


def make_authority(falcon, root_publics, validators, weights=None, root_slh=None, deprecated=None, identities=None):
    """A new committee description: configuration with these roots and consensus weights (default WEIGHTS, the
    recorded fixture's), then the four hot-key grants, each Falcon-signed by its validator over the configuration's
    identity, then the SLH section when a root is paired (`root_slh`: slh_section's halves) and the deprecation section
    when a scheme is deprecated at genesis (`deprecated`: deprecation_section's); the identity takes both."""
    weights = tuple(weights or WEIGHTS)
    if len(weights) != VALIDATORS or any(not 0 < int(w) < 1 << 32 for w in weights):
        raise ValueError(f'{VALIDATORS} positive consensus weights')
    config = canonical(NETWORK, MARKETS, root_publics, [(public, int(w)) for (_, public), w in zip(validators, weights)])
    section = slh_section(root_slh, len(root_publics)) if root_slh is not None else None
    deprecation = deprecation_section(deprecated)
    identity = identity_section(identities)       # the validators' identity keys (last), or none
    configuration = configuration_identity(config, len(root_publics), slh=section, deprecation=deprecation,
                                           identity=identity)
    grants = b''
    for i, (private, public) in enumerate(validators):
        _, hot_public = ed25519(hot_seed(configuration, i, private))
        purposes = HOT_RECEIPTS | HOT_VOTES
        signature = falcon.sign(private, hot_statement(configuration, i, hot_public, purposes))
        if not falcon.verify(public, hot_statement(configuration, i, hot_public, purposes), signature):
            raise RuntimeError('reference rejected its own hot-key grant')
        grants += hot_public + struct.pack('<QI', purposes, len(signature)) + signature.ljust(FALCON_SIG_MAX, b'\0')
    return config + grants + (section or b'') + (deprecation + DEPRECATION_MARK if deprecation else b'') + \
        (identity + IDENTITY_MARK if identity else b'')


# ---- requests ------------------------------------------------------------------------------------------------------
def header(genesis, kind, account, nonce, session, body_size):
    return (pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', kind, MARKET, account, 0) +
            struct.pack('<QQII', nonce, session, body_size, 0))


def trade_signed(genesis, account, session, nonce, op, side, price, qty, target, pad=0):
    """The 168 signed bytes of a limit (op 1) or cancel (op 2). `pad`: a limit's capped range, lo | (T - hi) << 16
    (docs/markets.md, "Capped ranges"; 0 is [0, T], today's order, bit for bit)."""
    body = TRADE_BODY.pack(0, op, side, 0, MARKET, account, price, qty, pad, nonce, target, 0, 0, 0)
    return header(genesis, TRADE, account, nonce, session, 64) + body


def finish(signed, signature):
    return signed + struct.pack('<H', len(signature)) + signature


def grant_signed(genesis, account, root_nonce, session_public):
    """A session grant: kind 1, session == nonce == the account's root nonce, body the key."""
    return header(genesis, GRANT, account, root_nonce, root_nonce, 32) + session_public


# ---- session schemes: Falcon-512 sessions (docs/keys-and-identity.md) ----------------
# The wire (pinned/sink protocol/auth_wire.cuh, auth.cuh apply_with, 6 December 2026):
# - GRANT_KEYED (15): root-signed like GRANT (session == nonce == the root nonce); body 64 bytes: the scheme byte,
#   31 zero bytes (else MALFORMED), then the Ed25519 key (0x01) or sha256 of the 897-byte Falcon key (0x02). Any
#   other scheme byte is SCHEME_REFUSED (no position, no root nonce used).
# - A Falcon key arrives first in two KEY parts (11), as an OPEN's does: unsigned, session 0, nonce = the part index,
#   body = sha256(key) || 449 key bytes (part 1: bytes 449..896 and one zero byte), header account = the granting
#   account. Each part takes a position. The grant needs both pending (else KEY_INCOMPLETE) and consumes them.
# - A Falcon session's TRADE: the same 168 signed bytes, a det512 signature (2..713 bytes, byte 1 zero); an
#   Ed25519 session's: exactly 64 bytes. Any other: BAD_SIGNATURE (no position).
OPEN, KEY, GRANT_KEYED = 10, 11, 15
SCHEME_ED25519, SCHEME_FALCON = 0x01, 0x02
SCHEMES = {'ed25519': SCHEME_ED25519, 'falcon': SCHEME_FALCON}
KEY_HASH_BYTES, KEY_PART_BYTES = 32, 449
KEY_BODY_BYTES = KEY_HASH_BYTES + KEY_PART_BYTES
MAX_REQUEST_BYTES = HEADER_BYTES + 64 + 2 + FALCON_SIG_MAX      # auth_wire.cuh: 883
# auth.cuh Admission (pinned sink, 6 December 2026): KEY_INCOMPLETE 16, ACCOUNT_TAKEN 17, 18 is the leader's BUSY
# reply (never an admission), SCHEME_REFUSED 19.
KEY_INCOMPLETE, ACCOUNT_TAKEN, SCHEME_REFUSED = 16, 17, 19
# Paired roots (docs/keys-and-identity.md; the contract: docs/keys-and-identity.md): a root is a
# Falcon-512 key and an SLH-DSA-SHA2-128s key (32 bytes; all zero: Falcon-only). A paired root's request carries the R
# commitment (header bytes 76..79, 100..103) and opens its backup context (AWAITING_BACKUP, a control result with a
# position); its 12 unsigned SLH_PART pieces follow, and the last one's reply is the request's own result.
SLH_PART, ROOT_CHANGE, OPEN_PAIR = 16, 17, 18
SLH_KEY_BYTES, SLH_PIECES = 32, 12
BACKUP_REFUSED = 20
AWAITING_BACKUP = 4                      # auth.cuh ControlResult


def falcon_session_recipe(seed, session):
    """The 48-byte SHAKE256 seed of a Falcon session key (spec section 8: HKDF-SHA256 with the label
    `amoeba-l1/session/falcon512/<n>`), from the 32-byte seed the same session's Ed25519 key is made from
    (session_seed, or a client's own); `session` is the session id n."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    return HKDF(algorithm=hashes.SHA256(), length=48, salt=None,
                info=f'amoeba-l1/session/falcon512/{session}'.encode()).derive(seed)


class SessionKey:
    """One session's key, either scheme (TEST keys from recipes). `field`: what the grant's body names (the Ed25519
    key, or sha256 of the Falcon key); `public`: the key itself (32 or 897 bytes)."""

    def __init__(self, scheme, private, public, falcon=None):
        self.scheme, self.public, self.falcon = scheme, public, falcon
        self._private = private
        self.field = public if scheme == SCHEME_ED25519 else sha(public)

    def sign(self, message):
        if self.scheme == SCHEME_ED25519:
            return self._private.sign(message)
        return self.falcon.sign(self._private, message)       # det512: deterministic, byte 1 zero

    def verify(self, message, signature):
        if self.scheme == SCHEME_FALCON:
            return len(signature) >= 2 and signature[1] == 0 and self.falcon.verify(self.public, message, signature)
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        if len(signature) != 64:
            return False
        try:
            Ed25519PublicKey.from_public_bytes(self.public).verify(signature, message)
            return True
        except InvalidSignature:
            return False


def _write_whole(path, data, mode):
    """Write a file whole, then rename it in place (several processes may fill one cache; genesis.py _root)."""
    old = os.umask(0o077 if mode == 0o600 else 0o022)
    try:
        draft = path.with_suffix(f'{path.suffix}.{os.getpid()}.tmp')
        draft.write_bytes(data)
        draft.replace(path)
    finally:
        os.umask(old)


def falcon_session_key(falcon, seed, session, cache=None):
    """(private, public) of the Falcon-512 session key of `seed` and session id `session` (falcon_session_recipe).
    Keygen takes milliseconds, so with `cache` (a key-cache directory, as genesis.py --key-cache keeps the root
    keys) the pair is kept there by the recipe's hash: falcon-session-<16 hex>.key (mode 600) and .pub."""
    recipe = falcon_session_recipe(seed, session)
    if cache is not None:
        cache = Path(cache)
        stem = f'falcon-session-{sha(b"amoeba-l1/session-cache/v1" + recipe)[:8].hex()}'
        private_file, public_file = cache / f'{stem}.key', cache / f'{stem}.pub'
        if private_file.exists() and public_file.exists():
            private, public = private_file.read_bytes(), public_file.read_bytes()
            if len(private) == FALCON_PRIVATE and len(public) == FALCON_PUBLIC:
                return private, public
    private, public = falcon.keygen(recipe)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        _write_whole(public_file, public, 0o644)
        _write_whole(private_file, private, 0o600)
    return private, public


def session_key(scheme, seed, session, falcon=None, cache=None):
    """The SessionKey of `scheme` ('ed25519'/'falcon' or the id) for a session whose Ed25519 seed is `seed`: Ed25519
    keys are that seed's as before; a Falcon key derives from it (falcon_session_key)."""
    scheme = SCHEMES.get(scheme, scheme)
    if scheme == SCHEME_ED25519:
        private, public = ed25519(seed)
        return SessionKey(scheme, private, public)
    if scheme != SCHEME_FALCON:
        raise ValueError(f'session scheme {scheme!r}')
    if falcon is None:
        raise ValueError('a Falcon session key needs the Falcon reference')
    private, public = falcon_session_key(falcon, seed, session, cache)
    return SessionKey(scheme, private, public, falcon)


def key_parts(genesis, account, public, market=None):
    """The two KEY requests (kind 11, finished: unsigned) that carry a Falcon-512 key: session 0, nonce = the part
    index, body = sha256(key) || 449 key bytes (part 1: bytes 449..896 and one zero byte)."""
    if len(public) != FALCON_PUBLIC:
        raise ValueError('a KEY carries a Falcon-512 public key (897 bytes)')
    named = sha(public)
    bodies = (named + public[:KEY_PART_BYTES], named + public[KEY_PART_BYTES:] + b'\0')
    market = MARKET if market is None else market
    return [finish(pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', KEY, market, account, 0) +
                   struct.pack('<QQII', i, 0, KEY_BODY_BYTES, 0) + body, b'') for i, body in enumerate(bodies)]


def grant_keyed_signed(genesis, account, root_nonce, scheme, field, market=None):
    """GRANT_KEYED (kind 15): session == nonce == the root nonce; body the scheme byte, 31 zeros, the 32-byte key
    field (the Ed25519 key, or sha256 of the Falcon key). The signed bytes; the root signs them."""
    if len(field) != 32:
        raise ValueError('a keyed grant names 32 bytes')
    market = MARKET if market is None else market
    return (pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', GRANT_KEYED, market, account, 0) +
            struct.pack('<QQII', root_nonce, root_nonce, 64, 0) + bytes([scheme]) + bytes(31) + field)


def session_grant(genesis, account, root_nonce, key, sign_root, market=None, keyed=False):
    """The requests that grant session `root_nonce` to `key` (a SessionKey), in order, finished; `sign_root(signed)`
    signs with the account's root. Ed25519: one GRANT (kind 1, as before) or with `keyed` a GRANT_KEYED 0x01;
    Falcon: KEY part 0, KEY part 1, GRANT_KEYED 0x02."""
    market = MARKET if market is None else market
    if key.scheme == SCHEME_ED25519 and not keyed:
        signed = header(genesis, GRANT, account, root_nonce, root_nonce, 32) + key.public
        if market != MARKET:
            signed = signed[:68] + struct.pack('<I', market) + signed[72:]
        return [finish(signed, sign_root(signed))]
    parts = key_parts(genesis, account, key.public, market) if key.scheme == SCHEME_FALCON else []
    signed = grant_keyed_signed(genesis, account, root_nonce, key.scheme, key.field, market)
    return parts + [finish(signed, sign_root(signed))]


# ---- paired roots: keys, the R commitment, the backup signature's pieces -------------------------------------------
def root_seed(index, signer_namespace=b''):
    """Account `index`'s 32-byte TEST seed (spec section 8's one seed per account): sha256 of its Falcon root's recipe
    bytes ('traffic-root-NNNNN' + namespace, root_key), so the Falcon half stays the recipe's key, byte for byte."""
    return sha(f'traffic-root-{index:05}'.encode() + signer_namespace)


def slh_root_recipe(seed):
    """The 48 bytes SK.seed || SK.prf || PK.seed of an account's SLH-DSA-SHA2-128s root half: HKDF-SHA256 of its seed
    with the label `amoeba-l1/root/slh-dsa-sha2-128s` (spec section 8)."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    return HKDF(algorithm=hashes.SHA256(), length=48, salt=None, info=b'amoeba-l1/root/slh-dsa-sha2-128s').derive(seed)


def slh_root_key(signer, seed, cache=None):
    """(secret 64 bytes, public 32 bytes) of the SLH-DSA half derived from `seed` (slh_root_recipe; keygen tens of ms),
    kept in `cache` like the Falcon keys (slh-root-<16 hex>.key mode 600, .pub)."""
    recipe = slh_root_recipe(seed)
    if cache is not None:
        cache = Path(cache)
        stem = f'slh-root-{sha(b"amoeba-l1/slh-root-cache/v1" + recipe)[:8].hex()}'
        private_file, public_file = cache / f'{stem}.key', cache / f'{stem}.pub'
        if private_file.exists() and public_file.exists():
            private, public = private_file.read_bytes(), public_file.read_bytes()
            if len(private) == 2 * SLH_KEY_BYTES and len(public) == SLH_KEY_BYTES and private[SLH_KEY_BYTES:] == public:
                return private, public
    private, public = signer.keygen(recipe)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        _write_whole(public_file, public, 0o644)
        _write_whole(private_file, private, 0o600)
    return private, public


def request_id(signed):
    """auth.cuh's request id: sha256("amoeba/tensor/request/v1" || the signed bytes)."""
    return sha(pad32('amoeba/tensor/request/v1') + signed)


def with_r_commitment(signed, commitment):
    """The signed bytes with the R commitment's 8 bytes in the header's reserved words (76..79, then 100..103)."""
    if len(commitment) != 8:
        raise ValueError('an R commitment is 8 bytes')
    return signed[:76] + commitment[:4] + signed[80:100] + commitment[4:] + signed[104:]


def slh_parts(signed, pieces):
    """The 12 SLH_PART requests (kind 16, finished: unsigned) of a paired root's request (its signed bytes, R commitment
    included): header account and nonce the request's, session = the piece's index; body = the request id, then the
    piece."""
    import slh
    if len(pieces) != SLH_PIECES or any(len(x) != slh.piece_bytes(i) for i, x in enumerate(pieces)):
        raise ValueError('a backup signature is 12 pieces of crypto/slh_dsa.cuh piece_bytes')
    ident = request_id(signed)
    genesis, (market, account), nonce = signed[32:64], struct.unpack_from('<II', signed, 68), \
        struct.unpack_from('<Q', signed, 80)[0]
    return [finish(pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', SLH_PART, market, account, 0) +
                   struct.pack('<QQII', nonce, i, 32 + len(piece), 0) + ident + piece, b'')
            for i, piece in enumerate(pieces)]


class Root:
    """An account's root, TEST keys: its Falcon-512 half (private, public) and, for a paired root, its SLH-DSA half
    (secret, public; `signer`: slh.Signer). `sign` gives the requests a root-signed request goes out as."""

    def __init__(self, falcon, private, public, signer=None, slh_secret=None, slh_public=None):
        self.falcon, self.private, self.public = falcon, private, public
        self.signer, self.slh_secret, self.slh_public = signer, slh_secret, slh_public or bytes(SLH_KEY_BYTES)

    @property
    def paired(self):
        return any(self.slh_public)

    def sign(self, signed, attempt=0):
        """(request, pieces): a Falcon-only root's request alone (pieces []), as before; a paired root's carries its R
        commitment, its Falcon signature over that, and its 12 SLH_PART requests. R comes first and does not depend on
        the commitment it gives: PRF_msg(SK.prf, opt_rand, M0), M0 the request id with the commitment words zero
        (opt_rand PK.seed; `attempt` > 0 another, for a request that must differ from one already sent), then the
        backup signature of the real request id with that R (FIPS 205 verification takes any R)."""
        if not self.paired:
            return finish(signed, self.falcon.sign(self.private, signed)), []
        import slh
        plain = with_r_commitment(signed, bytes(8))
        R = self.signer.prf_msg(self.slh_secret, request_id(plain)) if not attempt else \
            sha(b'amoeba-l1/slh-r-attempt/v1' + self.slh_secret + request_id(plain) + struct.pack('<I', attempt))[:16]
        committed = with_r_commitment(plain, slh.r_commitment(R))
        ident = request_id(committed)
        signature = self.signer.sign_with_r(self.slh_secret, ident, R)
        return finish(committed, self.falcon.sign(self.private, committed)), \
            slh_parts(committed, slh.split(self.slh_public, ident, signature))


def send_root(submit, root, signed, tries=3):
    """A root-signed request as its account sends it (docs/keys-and-identity.md), through `submit(request) ->
    (admission, control, reply)`; returns the reply that decides it. A Falcon-only root's goes alone. A paired root's
    request opens its backup context (answered AWAITING_BACKUP; RETRY: its context is open already, its progress unknown),
    then its 12 pieces go in order, the last one's reply being the request's own result. A piece refused BACKUP_REFUSED
    before any piece was accepted after a RETRY was taken already (skipped); once one was accepted, BACKUP_REFUSED means
    the context is gone (a term started; another request replaced it): the request is sent again, up to `tries` times. A
    piece refused BAD_SIGNATURE ends it (that reply)."""
    request, parts = root.sign(signed)
    reply = None
    for _ in range(tries if parts else 1):
        admission, control, reply = submit(request)
        if not parts:
            return reply
        if not ((admission == 0 and control == AWAITING_BACKUP) or admission == 1):
            return reply                       # refused, or (no context) an answer from the ring
        known = admission == 0
        for i, part in enumerate(parts):
            admission, control, reply = submit(part)
            if admission == 0:
                if i + 1 == SLH_PIECES:
                    return reply
                known = True
                continue
            if admission == BACKUP_REFUSED and not known:
                continue                       # an open context took it already
            break
        if admission != BACKUP_REFUSED:
            return reply
    return reply


def open_pair_signed(genesis, account, falcon_public, slh_public, market=None):
    """OPEN_PAIR (kind 18): root nonce 0, session 0, body sha256(Falcon key) || SLH key (not all zero); the new Falcon
    key signs it (its KEY parts first, key_parts)."""
    market = MARKET if market is None else market
    if len(slh_public) != SLH_KEY_BYTES or not any(slh_public):
        raise ValueError('an OPEN_PAIR names an SLH-DSA key (a Falcon-only account opens with OPEN)')
    return (pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', OPEN_PAIR, market, account, 0) +
            struct.pack('<QQII', 0, 0, 64, 0) + sha(falcon_public) + slh_public)


def root_change_signed(genesis, account, root_nonce, falcon_public, slh_public=None, market=None):
    """ROOT_CHANGE (kind 17): root-signed at the account's root nonce, session 0, body sha256(new Falcon key) || new SLH
    key (zero: Falcon-only from then on); the new Falcon key's KEY parts first."""
    market = MARKET if market is None else market
    slh_public = slh_public or bytes(SLH_KEY_BYTES)
    return (pad32('amoeba/tensor/auth/v1') + genesis + struct.pack('<IIII', ROOT_CHANGE, market, account, 0) +
            struct.pack('<QQII', root_nonce, 0, 64, 0) + sha(falcon_public) + slh_public)


# ---- self-check against the recorded fixture -----------------------------------------------------------------------
def selfcheck(data):
    """Reproduce the recorded fixture from its public bytes and its TEST keys."""
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pinned/bundle/driver'))
    from core_b_funded_body import requests_from_kept_body
    falcon = Falcon()
    corpus = data / 'funded-corpus-512x8192'
    manifest = json.loads((corpus / 'manifest.json').read_text())
    authority = (corpus / 'authority.bin').read_bytes()
    privates = [(data / f'test-keys/M{i}/keys/validator-{i}.key').read_bytes() for i in range(VALIDATORS)]
    chain = Chain(authority, 2, privates)
    checks = dict(genesis_id=chain.id.hex() == manifest['genesis'], hot_keys_derived=True)
    # Both certificates the pinned probe embeds (rolling_stress_abort.py CERT_HEX), byte for byte.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rolling_stress_abort import CERT_HEX
    for n, cert_hex in enumerate(CERT_HEX):
        cert = bytes.fromhex(cert_hex)
        target = cert[60:108]
        mask, count = struct.unpack_from('<QI', cert, 108)
        signers = [s for s in range(VALIDATORS) if mask >> s & 1]
        at, indices = 120, {}
        for s in signers:
            indices[s] = struct.unpack_from('<I', cert, at)[0]
            at += 68
        path = [struct.pack('<Q', ANCHOR.unpack(target)[0]) + cert[at + 80 * i:at + 80 * (i + 1)] for i in range(count)]
        rebuilt = chain.certificate(target, signers, TERM_COMMIT, indices, path)
        checks[f'certificate_{n}_identical'] = rebuilt == cert
    # Recorded session grants: the reference Falcon verifier accepts them under the genesis roots.
    grants = requests_from_kept_body((corpus / manifest['bootstrap']['file']).read_bytes())
    ok = True
    for request in grants:
        kind, _, account = struct.unpack_from('<III', request, 64)
        signed_len = HEADER_BYTES + struct.unpack_from('<I', request, 96)[0]
        length = struct.unpack_from('<H', request, signed_len)[0]
        ok &= kind == GRANT and falcon.verify(chain.root_publics[account], request[:signed_len],
                                             request[signed_len + 2:signed_len + 2 + length])
    checks['recorded_grants_verify'] = ok
    # The encoders reproduce a recorded request byte for byte (signed part).
    first = requests_from_kept_body((corpus / manifest['ranges'][0]['file']).read_bytes())[0]
    kind, _, account, _, nonce, session = struct.unpack_from('<IIIIQQ', first, 64)
    _, op, side, _, _, _, price, qty, _, _, target, *_ = TRADE_BODY.unpack_from(first, HEADER_BYTES)
    checks['trade_encoding'] = trade_signed(chain.id, account, session, nonce, op, side, price, qty, target) == first[:168]
    # A configuration with the recorded roots and validators re-derives the recorded configuration identity.
    base = 76 + 8 + 2 * FALCON_PUBLIC + VALIDATORS * (FALCON_PUBLIC + 8)
    checks['configuration_identity'] = configuration_identity(authority[:base], 2) == chain.configuration
    return checks


if __name__ == '__main__':
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('selfcheck',))
    ap.add_argument('--data', type=Path, default=Path('/opt/ameba-dev/cache/tensor-order-pipeline/term-api'))
    args = ap.parse_args()
    result = selfcheck(args.data)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(result.values()) else 1)
