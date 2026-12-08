"""Production validator keys: made from real randomness, held in locked memory, never written to a disk
(docs/keys-and-identity.md).

A key holder is one long-lived process a validator, beside its cards. It outlives every term (each term's endpoints
are new driver processes). At its start it makes the validator's Falcon-512 key (det512, the pinned C reference)
from 48 bytes of getrandom() and, separately, a 32-byte bridge secret from getrandom(), in pages it locks (mlock:
never swapped; MADV_DONTDUMP; the process is not dumpable and writes no core). With `--card N` (production) it
then moves both into card N's memory, in a CUDA context it keeps for its whole life, erases the host pages, and
makes every hot-key grant on that card (protocol/key_holder.cu, built beside the ordering module): no hot key is
ever computed on the host. `--test-host` (TEST: the stand-in chain, a box with no card) keeps them in the locked
host pages and derives the grant's hot key on the host. It answers on a Unix socket `<dir>/validator-<i>.sock` (the
directory 0700) to processes of its own user only, one request a connection (a JSON line; the answer a JSON line,
then for `issue` the secret's bytes):

  {"op": "public"}                    the Falcon public key, the validator, this holder's instance id
  {"op": "grant", "configuration": hex, "purposes": n}
                                      the validator's hot-key grant in that configuration: the hot public key (as the
                                      ordering module derives it, hot_key.cuh hot_derive) and the Falcon signature
                                      over the grant statement (hot_statement). genesis.py puts it in the authority.
  {"op": "bridge_public"}             the bridge (Solana attester) public key, as a term's card derives it from the
                                      bridge secret (core_b_bridge_sign.cuh tc_term_bridge_attach, v2), derived here
                                      in locked pages: Solana's attester set can name it before any term runs the
                                      bridge (bridge/carryover/MAINNET.md). Nothing secret leaves the holder.
  {"op": "issue", "configuration": hex, "purpose": "falcon" | "bridge"}
                                      the secret itself, to the term's driver, which copies it to its card and erases
                                      its own copy. Once per configuration and purpose, and only for a configuration
                                      this holder granted.

genesis.py asks only for `public` and `grant`: the authority holds public keys and grants. The gateway asks for
nothing. A second `issue` for one configuration is refused: two processes never hold one validator's key for one
term (the rule "lose VRAM = toss identity": a validator that lost its memory of a term's votes does not vote
in that term again; every term has its own configuration, so its own hot keys).

A holder that stops takes its keys with it. Its next start is a new identity: a new Falcon key, so new hot keys in
the next genesis, and a new bridge key. The service then shows the SetAttesters that Solana needs
(service/bridge.py attester_plan).

    python3 validator_keys.py serve --dir DIR --validator I (--card N --cubin key-holder.cubin | --test-host)

`load_secret(corpus, keys, role, purpose)` is the driver's side: a genesis built from holders names them in its
manifest (`validator_keys`), and TC_VALIDATOR_KEYS names their directory. A TEST genesis (genesis.py
--test-recipe-validators) has the public recipe's key files instead.
"""
import argparse
import contextlib
import ctypes
import ctypes.util
import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import signal
import socket
import stat
import struct
import sys
import time

FALCON_PRIVATE, FALCON_PUBLIC, FALCON_SIG_MAX = 1281, 897, 713
BRIDGE_SECRET = 32
BRIDGE_KEY_DOMAIN = 'amoeba/bridge/attester-key/v2'    # core_b_bridge_sign.cuh: the holder's (v2) bridge key
PURPOSES = {'falcon': FALCON_PRIVATE, 'bridge': BRIDGE_SECRET}
SEED_BYTES = 48                       # the Falcon PRNG's seed (shake256_init_prng_from_seed)
NID_ED25519 = 1087                    # OpenSSL EVP_PKEY_ED25519
PR_SET_DUMPABLE = 4
FALCON_CANDIDATES = ('/opt/ameba-dev/cache/l1-service/falcon-reference.so',
                     '/opt/ameba-dev/cache/tensor-l1-a100run/ref/falcon-reference.so',
                     '/workspace/l1/base/ref/falcon-reference.so', '/root/l1svc/ref/falcon-reference.so')
ENV = 'TC_VALIDATOR_KEYS'
# The validator's SLH-DSA-SHA2-128s identity key (docs/keys-and-identity.md): made from 48 seed bytes,
# 64 secret bytes, a 32-byte public key; it signs only term-end statements, under its own context (pure SLH-DSA).
SLH_SEED, SLH_SECRET, SLH_PUBLIC, SLH_SIGNATURE = 48, 64, 32, 7856
SLH_SCRATCH = (2 * 4096 - 1 + 14) * 16    # crypto/slh_dsa_sign.cuh SIGN_SCRATCH_BYTES
SLH_THREADS = 256                         # protocol/key_holder.cu SLH_THREADS
VALIDATOR_CONTEXT = b'amoeba-l1 validator'
TERM_END_BYTES = 232                      # core_b_live_sink.cu term_end::MESSAGE_BYTES
IDENTITY_LABEL = b'amoeba-l1/validator/slh-dsa-sha2-128s'
IDENTITY_DOMAIN = 'amoeba/tensor/validator-slh/v1'
SLH_TOOL_CANDIDATES = (os.environ.get('TENSOR_SLH', ''), str(Path(__file__).resolve().parent / 'tensor-slh'),
                       '/opt/ameba-dev/cache/l1-service/tensor-slh', '/root/pqtest/tensor-slh', '/root/l1svc/tensor-slh')

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mlock.argtypes = _libc.munlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
_libc.getrandom.argtypes, _libc.getrandom.restype = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint), ctypes.c_ssize_t


def pad32(text):
    return text.encode().ljust(32, b'\0')


def socket_path(directory, validator):
    return Path(directory) / f'validator-{validator}.sock'


def unix_address(path):
    """(address, descriptor to close after bind or connect): the path itself, or, when it is longer than a Unix
    socket address may be, the same file through an O_PATH descriptor of its directory."""
    path = str(path)
    if len(path.encode()) < 100:
        return path, None
    fd = os.open(os.path.dirname(path), os.O_PATH | os.O_DIRECTORY)
    return f'/proc/self/fd/{fd}/{os.path.basename(path)}', fd


def unix_call(sock, method, path):
    address, fd = unix_address(path)
    try:
        getattr(sock, method)(address)
    finally:
        if fd is not None:
            os.close(fd)


class Secret:
    """Secret bytes in their own anonymous pages: locked (mlock), left out of core dumps and wiped in a forked child.
    `required` (the holder): refuse when the pages cannot be locked; else (a driver, which holds a secret for the few
    milliseconds of an upload) best effort. erase() zeroes and unmaps."""

    def __init__(self, size, required=True):
        self.size = size
        self.length = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE
        self.map = mmap.mmap(-1, self.length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self._c = ctypes.c_char.from_buffer(self.map)
        self.address = ctypes.addressof(self._c)
        self.locked = _libc.mlock(self.address, self.length) == 0
        if not self.locked and required:
            error = ctypes.get_errno()
            self.erase()
            raise OSError(error, 'mlock: a secret must stay in memory (raise RLIMIT_MEMLOCK)')
        for advice in ('MADV_DONTDUMP', 'MADV_WIPEONFORK'):
            if hasattr(mmap, advice):
                try:
                    self.map.madvise(getattr(mmap, advice))
                except OSError:
                    pass

    def view(self):
        return memoryview(self.map)[:self.size]

    def pointer(self):
        return ctypes.c_void_p(self.address)

    def random(self):
        """Fill with getrandom() (blocking until the kernel's pool is ready)."""
        done = 0
        while done < self.size:
            got = _libc.getrandom(self.address + done, self.size - done, 0)
            if got < 0:
                if ctypes.get_errno() == 4:     # EINTR
                    continue
                raise OSError(ctypes.get_errno(), 'getrandom')
            done += got
        return self

    def erase(self):
        if self.map is None:
            return
        ctypes.memset(self.address, 0, self.length)
        if self.locked:
            _libc.munlock(self.address, self.length)
        del self._c
        self.map.close()
        self.map = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.erase()


def term_end_message(message):
    """Whether `message` is a term-end statement (core_b_live_sink.cu term_end::message): the only thing an identity key
    signs."""
    return len(message) == TERM_END_BYTES and message[:32] == pad32('amoeba/tensor/term-end/v1')


def hkdf_sha256(key, info, length):
    """RFC 5869 HKDF-SHA256 with no salt."""
    import hmac
    prk = hmac.new(bytes(32), key, hashlib.sha256).digest()
    out, block = b'', b''
    for i in range(-(-length // 32)):
        block = hmac.new(prk, block + info + bytes([i + 1]), hashlib.sha256).digest()
        out += block
    return out[:length]


def recipe_identity_seed(validator):
    """TEST: validator `validator`'s identity seed from the public recipe (traffic-validator-i, as its Falcon key):
    HKDF-SHA256 of sha256 of the recipe with IDENTITY_LABEL. Anyone with this repository has it."""
    return hkdf_sha256(hashlib.sha256(f'traffic-validator-{validator}'.encode()).digest(), IDENTITY_LABEL, SLH_SEED)


def readable(path):
    """A candidate tool that is there (a path under a directory this user cannot enter is not)."""
    try:
        return Path(path).exists()
    except OSError:
        return False


class SlhTool:
    """crates/tensor-slh on the host (TEST holders and recipe keys; production signs on the card): one process for this
    object's life, its line protocol (keygen, sign, verify), one request at a time."""

    def __init__(self, path=None):
        path = path or next((p for p in SLH_TOOL_CANDIDATES if p and readable(p)), None)
        if not path:
            raise FileNotFoundError('tensor-slh not found (set TENSOR_SLH)')
        import subprocess
        import threading
        self.proc = subprocess.Popen([str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.lock = threading.Lock()

    def ask(self, *fields):
        with self.lock:
            line = ' '.join([fields[0]] + [f.hex() if f else '-' for f in fields[1:]])
            self.proc.stdin.write(line + '\n')
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
        if not line or line.startswith('error'):
            raise RuntimeError(f'tensor-slh {fields[0]}: {line or "no answer"}')
        return line

    def keygen(self, seed):
        secret, public = self.ask('keygen', bytes(seed)).split()
        return bytes.fromhex(secret), bytes.fromhex(public)

    def sign(self, secret, message):
        return bytes.fromhex(self.ask('sign', bytes(secret), VALIDATOR_CONTEXT, message))

    def verify(self, public, message, signature):
        return self.ask('verify', public, VALIDATOR_CONTEXT, message, signature) == 'ok'


def falcon_library(path=None):
    path = path or os.environ.get('TRAFFIC_FALCON_LIB') or next((p for p in FALCON_CANDIDATES if Path(p).exists()), None)
    if not path:
        raise FileNotFoundError('falcon-reference.so not found (--falcon-lib or TRAFFIC_FALCON_LIB)')
    lib = ctypes.CDLL(str(Path(path).resolve()))
    lib.shake256_init_prng_from_seed.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    lib.shake256_init_prng_from_seed.restype = None
    lib.falcon_det512_keygen.argtypes, lib.falcon_det512_keygen.restype = (ctypes.c_void_p,) * 3, ctypes.c_int
    lib.falcon_det512_sign_compressed.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p,
                                                  ctypes.c_void_p, ctypes.c_size_t)
    lib.falcon_det512_sign_compressed.restype = ctypes.c_int
    lib.falcon_det512_verify_compressed.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                                    ctypes.c_void_p, ctypes.c_size_t)
    lib.falcon_det512_verify_compressed.restype = ctypes.c_int
    return lib


def crypto_library():
    """OpenSSL's libcrypto: SHA-256 and Ed25519 over locked buffers (Python's hashlib and the cryptography package
    would copy the hot key's seed into objects that cannot be erased)."""
    name = ctypes.util.find_library('crypto')
    if not name:
        raise FileNotFoundError('libcrypto (OpenSSL) not found: the holder derives hot keys with it')
    lib = ctypes.CDLL(name)
    lib.SHA256.argtypes, lib.SHA256.restype = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p), ctypes.c_void_p
    lib.EVP_PKEY_new_raw_private_key.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    lib.EVP_PKEY_new_raw_private_key.restype = ctypes.c_void_p
    lib.EVP_PKEY_get_raw_public_key.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t))
    lib.EVP_PKEY_get_raw_public_key.restype = ctypes.c_int
    lib.EVP_PKEY_free.argtypes, lib.EVP_PKEY_free.restype = (ctypes.c_void_p,), None
    return lib


def ed25519_public(crypto, seed):
    """The Ed25519 public key of a 32-byte seed held in locked pages (OpenSSL; the seed is never copied)."""
    key = crypto.EVP_PKEY_new_raw_private_key(NID_ED25519, None, seed.pointer(), 32)
    if not key:
        raise RuntimeError('ed25519 key refused')
    try:
        public, size = (ctypes.c_uint8 * 32)(), ctypes.c_size_t(32)
        if crypto.EVP_PKEY_get_raw_public_key(key, public, ctypes.byref(size)) != 1 or size.value != 32:
            raise RuntimeError('ed25519 public key')
    finally:
        crypto.EVP_PKEY_free(key)
    return bytes(public)


def b58encode(raw):
    alphabet = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
    n, out = int.from_bytes(raw, 'big'), ''
    while n:
        n, r = divmod(n, 58)
        out = alphabet[r] + out
    return '1' * (len(raw) - len(raw.lstrip(b'\0'))) + out


def hot_statement(configuration, identity, key, purposes):
    """hot_key.cuh hot_statement: what a validator's Falcon key signs to grant a hot key."""
    return pad32('amoeba/tensor/hot-grant/v1') + configuration + struct.pack('<I', identity) + key + \
        struct.pack('<Q', purposes)


# ---- the holder -----------------------------------------------------------------------------------------------------
class CardKeys:
    """The validator's secrets in its card's memory (a CUDA context this holder keeps), and the grant made there."""
    GRANT_OUT = 4 + 32 + 4 + FALCON_SIG_MAX

    def __init__(self, card, cubin, private, bridge, public, slh_seed=None):
        os.environ['CUDA_VISIBLE_DEVICES'] = str(card)
        os.environ.setdefault('TC_STACK_BYTES', '2048')    # tc_key_holder_grant's frame is 1,280 bytes (ptxas)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gpu_fixture_driver import Gpu, U32, U64
        self.U32, self.U64 = U32, U64
        self.gpu = Gpu(cubin)
        self.private, self.bridge = self.gpu.alloc(FALCON_PRIVATE), self.gpu.alloc(BRIDGE_SECRET)
        self.gpu.write(self.private, private.pointer(), FALCON_PRIVATE)
        self.gpu.write(self.bridge, bridge.pointer(), BRIDGE_SECRET)
        self.public = self.gpu.alloc(FALCON_PUBLIC)
        self.gpu.write(self.public, ctypes.c_char_p(public), FALCON_PUBLIC)
        self.configuration, self.out = self.gpu.alloc(32), self.gpu.alloc(self.GRANT_OUT)
        self.slh_secret = self.slh_public = None
        if slh_seed is not None and self.gpu.has_function('tc_key_holder_slh_keygen'):
            # The identity key, made on the card from the seed (erased there); its secret stays in slh_secret.
            seed = self.gpu.alloc(SLH_SEED)
            self.gpu.write(seed, slh_seed.pointer(), SLH_SEED)
            self.slh_secret, self.slh_scratch = self.gpu.alloc(SLH_SECRET), self.gpu.alloc(SLH_SCRATCH)
            self.slh_message, self.slh_out = self.gpu.alloc(TERM_END_BYTES), self.gpu.alloc(4 + SLH_SIGNATURE)
            out = self.gpu.alloc(4 + SLH_PUBLIC)
            self.gpu.run('tc_key_holder_slh_keygen', seed, self.slh_secret, self.slh_scratch, out, threads=SLH_THREADS,
                         blocks=1)
            raw = (ctypes.c_ubyte * (4 + SLH_PUBLIC))()
            self.gpu.read(raw, out, ctypes.sizeof(raw))
            self.gpu.clear(seed, 0, SLH_SEED)
            self.gpu.free(seed)
            self.gpu.free(out)
            raw = bytes(raw)
            if struct.unpack_from('<I', raw)[0]:
                raise RuntimeError('the card refused to make the identity key')
            self.slh_public = raw[4:]

    def grant(self, configuration, identity, purposes):
        self.gpu.write(self.configuration, ctypes.c_char_p(configuration), 32)
        self.gpu.run('tc_key_holder_grant', self.private, self.public, self.configuration, self.U32(identity),
                     self.U64(purposes), self.out)
        out = (ctypes.c_ubyte * self.GRANT_OUT)()
        self.gpu.read(out, self.out, self.GRANT_OUT)
        out = bytes(out)
        status, length = struct.unpack_from('<I', out)[0], struct.unpack_from('<I', out, 36)[0]
        if status or not 2 <= length <= FALCON_SIG_MAX:
            raise RuntimeError('the card refused to make the grant')
        return out[4:36], out[40:40 + length]

    def slh_sign(self, message):
        """The identity key's signature over a term-end message, made on the card (it checks its own signature)."""
        self.gpu.write(self.slh_message, ctypes.c_char_p(message), TERM_END_BYTES)
        self.gpu.run('tc_key_holder_slh_sign', self.slh_secret, self.slh_message, self.U32(TERM_END_BYTES),
                     self.slh_scratch, self.slh_out, threads=SLH_THREADS, blocks=1)
        out = (ctypes.c_ubyte * (4 + SLH_SIGNATURE))()
        self.gpu.read(out, self.slh_out, ctypes.sizeof(out))
        out = bytes(out)
        status = struct.unpack_from('<I', out)[0]
        if status:
            raise RuntimeError(f'the card refused the identity signature (status {status})')
        return out[4:]

    def copy_out(self, purpose):
        """The secret, from the card into new locked host pages (the caller sends and erases them)."""
        secret = Secret(PURPOSES[purpose])
        self.gpu.read(secret.pointer(), self.private if purpose == 'falcon' else self.bridge, secret.size)
        return secret

    def erase(self):
        self.gpu.clear(self.private, 0, FALCON_PRIVATE)
        self.gpu.clear(self.bridge, 0, BRIDGE_SECRET)
        if self.slh_secret is not None:
            self.gpu.clear(self.slh_secret, 0, SLH_SECRET)
        self.gpu.sync()
        self.gpu.close()


class KeyHolder:
    def __init__(self, validator, falcon_lib=None, card=None, cubin=None):
        self.validator = validator
        self.falcon = falcon_library(falcon_lib)
        self.instance = os.urandom(16).hex()
        self.granted, self.issued = set(), set()
        self._bridge_public = None
        self.private = Secret(FALCON_PRIVATE)
        self.bridge = Secret(BRIDGE_SECRET).random()
        self.public = (ctypes.c_uint8 * FALCON_PUBLIC)()
        with Secret(SEED_BYTES) as seed, Secret(26 * 8) as rng:
            seed.random()
            self.falcon.shake256_init_prng_from_seed(rng.pointer(), seed.pointer(), SEED_BYTES)
            if self.falcon.falcon_det512_keygen(rng.pointer(), self.private.pointer(), self.public):
                raise RuntimeError('falcon keygen failed')
        self.public = bytes(self.public)
        self.card = None
        # The identity key (docs/keys-and-identity.md): 48 seed bytes from getrandom(), made into a key on
        # the card (production) or, TEST, by tensor-slh here (its secret then in locked pages). None when neither can.
        self.slh = self.slh_public = self.slh_tool = None
        slh_seed = Secret(SLH_SEED).random()
        try:
            if card is not None:
                try:
                    self.card = CardKeys(card, cubin, self.private, self.bridge, self.public, slh_seed)
                finally:
                    self.private.erase()        # from here the secrets live only on the card
                    self.bridge.erase()
                self.private = self.bridge = None
                self.slh_public = self.card.slh_public
                self.where = f'card {card}'
            else:
                self.crypto = crypto_library()
                self.where = 'host (TEST)'
                try:
                    self.slh_tool = SlhTool()
                except FileNotFoundError:
                    self.slh_tool = None
                if self.slh_tool:
                    with slh_seed.view() as view:
                        secret, self.slh_public = self.slh_tool.keygen(bytes(view))
                    self.slh = Secret(SLH_SECRET)
                    ctypes.memmove(self.slh.address, secret, SLH_SECRET)
        finally:
            slh_seed.erase()

    def erase(self):
        if self.card:
            self.card.erase()
        else:
            self.private.erase()
            self.bridge.erase()
            if self.slh is not None:
                self.slh.erase()

    def identity_sign(self, message):
        """The identity key's SLH-DSA signature over a term-end message (the card's, or TEST tensor-slh's)."""
        if self.card:
            return self.card.slh_sign(message)
        with self.slh.view() as view:
            signature = self.slh_tool.sign(bytes(view), message)
        if not self.slh_tool.verify(self.slh_public, message, signature):
            raise RuntimeError('the identity key\'s signature does not verify')
        return signature

    def falcon_sign(self, message):
        signature = (ctypes.c_uint8 * FALCON_SIG_MAX)()
        size = ctypes.c_size_t(FALCON_SIG_MAX)
        if self.falcon.falcon_det512_sign_compressed(signature, ctypes.byref(size), self.private.pointer(), message,
                                                     len(message)):
            raise RuntimeError('falcon sign failed')
        signature = bytes(signature[:size.value])
        if self.falcon.falcon_det512_verify_compressed(signature, len(signature), self.public, message, len(message)):
            raise RuntimeError('falcon refused its own signature')
        return signature

    def make_grant(self, configuration, purposes):
        """(hot public key, Falcon signature over the grant statement), made on the card (production) or, TEST, here."""
        if self.card:
            hot, signature = self.card.grant(configuration, self.validator, purposes)
            statement = hot_statement(configuration, self.validator, hot, purposes)
            if self.falcon.falcon_det512_verify_compressed(signature, len(signature), self.public, statement,
                                                           len(statement)):
                raise RuntimeError('the card\'s grant does not verify')
            return hot, signature
        hot = self.hot_public(configuration)
        return hot, self.falcon_sign(hot_statement(configuration, self.validator, hot, purposes))

    def bridge_public(self):
        """The bridge (attester) public key, exactly as tc_term_bridge_attach derives it from the holder's secret:
        Ed25519 from SHA-256(pad32(BRIDGE_KEY_DOMAIN) || secret). The secret is read from the card into locked pages
        (production) and erased after; the public key is kept (not secret)."""
        if self._bridge_public is None:
            crypto = getattr(self, 'crypto', None) or crypto_library()
            head = pad32(BRIDGE_KEY_DOMAIN)
            source = self.card.copy_out('bridge') if self.card else None
            try:
                with Secret(len(head) + BRIDGE_SECRET) as preimage, Secret(32) as seed:
                    ctypes.memmove(preimage.address, head, len(head))
                    ctypes.memmove(preimage.address + len(head), (source or self.bridge).address, BRIDGE_SECRET)
                    crypto.SHA256(preimage.pointer(), preimage.size, seed.pointer())
                    self._bridge_public = ed25519_public(crypto, seed)
            finally:
                if source is not None:
                    source.erase()
        return self._bridge_public

    def hot_public(self, configuration):
        """TEST (--test-host): hot_key.cuh hot_derive's public key: Ed25519 from SHA-256(domain || configuration ||
        identity || Falcon private), every secret step in locked pages."""
        head = pad32('amoeba/tensor/hot-key/v1') + configuration + struct.pack('<I', self.validator)
        with Secret(len(head) + FALCON_PRIVATE) as preimage, Secret(32) as seed:
            ctypes.memmove(preimage.address, head, len(head))
            ctypes.memmove(preimage.address + len(head), self.private.address, FALCON_PRIVATE)
            self.crypto.SHA256(preimage.pointer(), preimage.size, seed.pointer())
            return ed25519_public(self.crypto, seed)

    def answer(self, request, peer_pid):
        """(header dict, secret or None) for one request."""
        op = request.get('op')
        if op == 'public':
            return dict(ok=True, validator=self.validator, falcon=self.public.hex(), instance=self.instance,
                        **({'slh': self.slh_public.hex()} if self.slh_public else {})), None
        if op == 'bridge_public':
            key = self.bridge_public()
            log('bridge-public', validator=self.validator, key=key.hex(), peer=peer_pid)
            return dict(ok=True, validator=self.validator, bridge=key.hex(), instance=self.instance), None
        if op == 'slh_sign':
            message = bytes.fromhex(request.get('message') or '')
            if not self.slh_public:
                return dict(ok=False, error='this holder has no identity key'), None
            if not term_end_message(message):
                log('refused', validator=self.validator, peer=peer_pid, reason='identity signs term-end statements only')
                return dict(ok=False, error='the identity key signs term-end statements only'), None
            signature = self.identity_sign(message)
            log('slh-sign', validator=self.validator, message=hashlib.sha256(message).hexdigest(), peer=peer_pid)
            return dict(ok=True, signature=signature.hex()), None
        configuration = bytes.fromhex(request.get('configuration') or '')
        if len(configuration) != 32:
            return dict(ok=False, error='configuration: 32 bytes hex'), None
        if op == 'grant':
            purposes = int(request.get('purposes') or 0)
            if not 0 < purposes < 1 << 64:
                return dict(ok=False, error='purposes'), None
            hot, signature = self.make_grant(configuration, purposes)
            self.granted.add(configuration)
            log('grant', validator=self.validator, configuration=configuration.hex(), hot=hot.hex(), peer=peer_pid)
            return dict(ok=True, hot=hot.hex(), signature=signature.hex()), None
        if op == 'issue':
            purpose = request.get('purpose')
            if purpose not in PURPOSES:
                return dict(ok=False, error='purpose: falcon or bridge'), None
            if configuration not in self.granted:
                log('refused', validator=self.validator, configuration=configuration.hex(), purpose=purpose,
                    peer=peer_pid, reason='not granted by this holder')
                return dict(ok=False, error='this holder made no grant for that configuration'), None
            if (configuration, purpose) in self.issued:
                log('refused', validator=self.validator, configuration=configuration.hex(), purpose=purpose,
                    peer=peer_pid, reason='issued already')
                return dict(ok=False, error='issued already for that configuration (one process a term)'), None
            self.issued.add((configuration, purpose))
            log('issue', validator=self.validator, configuration=configuration.hex(), purpose=purpose, peer=peer_pid)
            if self.card:
                return dict(ok=True, bytes=PURPOSES[purpose]), self.card.copy_out(purpose)     # erased once sent
            return dict(ok=True, bytes=PURPOSES[purpose]), self.private if purpose == 'falcon' else self.bridge
        return dict(ok=False, error='op: public, bridge_public, slh_sign, grant or issue'), None


def log(event, **fields):
    print(json.dumps(dict(event=f'key-holder-{event}', at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                          **fields)), flush=True)


def harden():
    """No core file, not dumpable (also: no ptrace by other processes of this user)."""
    import resource
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    _libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
    if _libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'prctl(PR_SET_DUMPABLE, 0)')
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != hard:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))


def open_directory(directory):
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise SystemExit(f'{directory}: must be ours and mode 0700')
    return directory


def recv_line(conn, limit=1 << 16):
    data = bytearray()
    while not data.endswith(b'\n'):
        chunk = conn.recv(1)
        if not chunk:
            raise ConnectionError('closed before a full line')
        data += chunk
        if len(data) > limit:
            raise ValueError('line too long')
    return json.loads(data)


def peer(conn):
    pid, uid, _ = struct.unpack('3i', conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i')))
    return pid, uid


def serve(directory, validator, falcon_lib=None, card=None, cubin=None):
    harden()
    directory = open_directory(directory)
    path = socket_path(directory, validator)
    if path.exists():
        try:
            Holder(directory, validator).public()
            raise SystemExit(f'{path}: a holder already answers there')
        except (ConnectionError, OSError, ValueError):
            path.unlink()
    holder = KeyHolder(validator, falcon_lib, card, cubin)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o077)
    try:
        unix_call(server, 'bind', path)
    finally:
        os.umask(old)
    server.listen(16)
    server.settimeout(0.5)
    stopping = []
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda *_: stopping.append(1))
    log('started', validator=validator, instance=holder.instance, falcon_sha256=hashlib.sha256(holder.public).hexdigest(),
        keys=holder.where, socket=str(path), pid=os.getpid())
    try:
        while not stopping:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except InterruptedError:
                continue
            with conn:
                conn.settimeout(10)
                try:
                    pid, uid = peer(conn)
                    if uid != os.getuid():
                        log('refused', validator=validator, peer=pid, reason=f'peer uid {uid}')
                        continue
                    header, secret = holder.answer(recv_line(conn), pid)
                    conn.sendall(json.dumps(header).encode() + b'\n')
                    if secret is not None:
                        try:
                            with secret.view() as view:
                                conn.sendall(view)
                        finally:
                            if holder.card:
                                secret.erase()      # the card's copy-out: the card keeps the only lasting copy
                except (OSError, ValueError, ConnectionError) as error:
                    log('request-error', validator=validator, error=type(error).__name__)
    finally:
        holder.erase()
        server.close()
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
        log('stopped', validator=validator, instance=holder.instance)


# ---- clients ------------------------------------------------------------------------------------------------------
class Holder:
    """A validator's key holder, from genesis.py (public, grant) or the term's driver (issue)."""

    def __init__(self, directory, validator, timeout=30):
        self.path, self.validator, self.timeout = socket_path(directory, validator), validator, timeout

    def _ask(self, request):
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(self.timeout)
        unix_call(conn, 'connect', self.path)
        conn.sendall(json.dumps(request).encode() + b'\n')
        header = recv_line(conn)
        if not header.get('ok'):
            conn.close()
            raise RuntimeError(f'key holder {self.validator}: {header.get("error")}')
        return conn, header

    def public(self):
        conn, header = self._ask(dict(op='public'))
        conn.close()
        if header['validator'] != self.validator or len(bytes.fromhex(header['falcon'])) != FALCON_PUBLIC:
            raise RuntimeError(f'key holder {self.validator}: not that validator\'s holder')
        slh = bytes.fromhex(header['slh']) if header.get('slh') else None
        if slh is not None and len(slh) != SLH_PUBLIC:
            raise RuntimeError(f'key holder {self.validator}: an identity key is 32 bytes')
        return dict(falcon=bytes.fromhex(header['falcon']), instance=header['instance'], slh=slh)

    def bridge_public(self):
        """The validator's bridge (Solana attester) public key, 32 bytes."""
        conn, header = self._ask(dict(op='bridge_public'))
        conn.close()
        key = bytes.fromhex(header.get('bridge') or '')
        if header.get('validator') != self.validator or len(key) != 32:
            raise RuntimeError(f'key holder {self.validator}: not that validator\'s bridge key')
        return key

    def slh_sign(self, message):
        """The holder's identity signature over a term-end message (7,856 bytes)."""
        conn, header = self._ask(dict(op='slh_sign', message=message.hex()))
        conn.close()
        signature = bytes.fromhex(header['signature'])
        if len(signature) != SLH_SIGNATURE:
            raise RuntimeError(f'key holder {self.validator}: an identity signature is {SLH_SIGNATURE} bytes')
        return signature

    def grant(self, configuration, purposes):
        conn, header = self._ask(dict(op='grant', configuration=configuration.hex(), purposes=purposes))
        conn.close()
        return bytes.fromhex(header['hot']), bytes.fromhex(header['signature'])

    def issue(self, configuration, purpose, required=False):
        """The secret, in a Secret (erase it once copied to the card)."""
        conn, header = self._ask(dict(op='issue', configuration=configuration.hex(), purpose=purpose))
        with conn:
            if header.get('bytes') != PURPOSES[purpose]:
                raise RuntimeError(f'key holder {self.validator}: wrong secret size')
            secret = Secret(PURPOSES[purpose], required=required)
            done = 0
            try:
                with secret.view() as view:
                    while done < secret.size:
                        with view[done:] as rest:
                            got = conn.recv_into(rest)
                        if not got:
                            raise ConnectionError('key holder closed mid-secret')
                        done += got
            except BaseException:
                secret.erase()
                raise
            return secret


NEXT_SET_FILE = 'next-validators.json'
NEXT_SET_FORMAT = 'amoeba-next-validators/v1'
NEXT_SET_DOMAIN = 'amoeba/tensor/next-validators/v1'


def set_digest(validators, identities=None):
    """sha256(pad32("amoeba/tensor/next-validators/v1") || u32 count || count x (Falcon public key (897) || weight u64)
    [|| pad32("amoeba/tensor/validator-slh/v1") || count x identity key (32)]): the validator set a term's end statement
    names for the next term (the configuration's own encoding of each validator, fixture.canonical; the identity keys
    when the committee has them, core_b_live_sink.cu term_end::validator_set)."""
    h = hashlib.sha256(pad32(NEXT_SET_DOMAIN) + struct.pack('<I', len(validators)))
    for falcon, weight in validators:
        if len(falcon) != FALCON_PUBLIC:
            raise ValueError('a validator key is a Falcon-512 public key (897 bytes)')
        h.update(falcon + struct.pack('<Q', weight))
    if identities is not None:
        if len(identities) != len(validators) or any(len(k) != SLH_PUBLIC or not any(k) for k in identities) or \
                len(set(identities)) != len(identities):
            raise ValueError('identity keys: one non-zero 32-byte key a validator, no two equal')
        h.update(pad32(IDENTITY_DOMAIN) + b''.join(identities))
    return h.digest()


def next_set(validators, instances=None, identities=None):
    """The next term's validator set as `<run>/next-validators.json` holds it (public only): [(falcon, weight)], and each
    validator's identity key (`slh`) when the committee has them."""
    return dict(format=NEXT_SET_FORMAT, digest=set_digest(validators, identities).hex(),
                validators=[dict(index=i, falcon=f.hex(), weight=w, falcon_sha256=hashlib.sha256(f).hexdigest(),
                                 **({'instance': instances[i]} if instances else {}),
                                 **({'slh': identities[i].hex()} if identities else {}))
                            for i, (f, w) in enumerate(validators)])


NEXT_SET_LOCK = 'next-validators.lock'


@contextlib.contextmanager
def next_set_lock(run):
    """The handover lock of a term's run directory: the gateway holds it while it checks that no validator signed yet
    and writes next-validators.json (service.py publish_next_validators); each driver holds it from reading that file
    to writing its end-{v}.json (cb_live_term_gpu.sign_end, the stand-in's sign_end). So no driver signs one set while
    the gateway replaces it with another (an advisory flock; both sides are ours)."""
    fd = os.open(Path(run) / NEXT_SET_LOCK, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def read_next_set(path, identities=False):
    """[(falcon, weight)] from a next-validators.json, its digest checked; with `identities`, ([(falcon, weight)],
    [identity key] or None)."""
    data = json.loads(Path(path).read_text())
    validators = [(bytes.fromhex(v['falcon']), int(v['weight'])) for v in data['validators']]
    named = [v.get('slh') for v in data['validators']]
    keys = [bytes.fromhex(k) for k in named] if all(named) and named else None
    if any(named) and keys is None:
        raise ValueError(f'{path}: identity keys for some validators only')
    if data.get('format') != NEXT_SET_FORMAT or set_digest(validators, keys).hex() != data['digest']:
        raise ValueError(f'{path}: not a next-validators set, or its digest does not match')
    return (validators, keys) if identities else validators


def load_secret(corpus, keys, role, purpose):
    """A validator's secret for this term, for its card: from its key holder when the genesis names holders (its
    manifest's `validator_keys`; TC_VALIDATOR_KEYS names their directory), else (TEST: genesis.py
    --test-recipe-validators) its recipe key file. `purpose` falcon: the Falcon private key (1,281 bytes); bridge:
    the bridge secret (32 bytes, core_b_bridge_sign.cuh v2), or for a recipe key file the Falcon key itself (v1)."""
    manifest = json.loads((Path(corpus) / 'manifest.json').read_text())
    named = manifest.get('validator_keys')
    if named:
        if named.get('source') != 'holders':
            raise RuntimeError(f'unknown validator key source {named.get("source")!r}')
        directory = os.environ.get(ENV)
        if not directory:
            raise RuntimeError(f'this genesis names key holders (validator_keys): {ENV} names their directory')
        return Holder(directory, role).issue(bytes.fromhex(named['configuration']), purpose)
    path = Path(keys) / f'M{role}' / 'keys' / f'validator-{role}.key'
    secret = Secret(FALCON_PRIVATE, required=False)
    with open(path, 'rb', buffering=0) as f, secret.view() as view:
        got = f.readinto(view)
    if got != FALCON_PRIVATE:
        secret.erase()
        raise RuntimeError(f'{path}: not a Falcon-512 private key')
    return secret


def identity_sign(corpus, keys, role, message):
    """Validator `role`'s identity signature over a term-end message: by its key holder when the genesis names holders
    (load_secret's rule), else (TEST: --test-recipe-validators) from its recipe identity seed file
    (`keys/M{role}/keys/validator-{role}.slh.key`) through tensor-slh. None when the validator has no identity key."""
    if not term_end_message(message):
        raise ValueError('an identity key signs term-end statements only')
    manifest = json.loads((Path(corpus) / 'manifest.json').read_text())
    named = manifest.get('validator_keys')
    if named:
        directory = os.environ.get(ENV)
        if not directory:
            raise RuntimeError(f'this genesis names key holders (validator_keys): {ENV} names their directory')
        holder = Holder(directory, role, timeout=120)
        if not holder.public().get('slh'):
            return None
        return holder.slh_sign(message)
    path = Path(keys) / f'M{role}' / 'keys' / f'validator-{role}.slh.key'
    if not path.exists():
        return None
    seed = path.read_bytes()
    if len(seed) != SLH_SEED:
        raise RuntimeError(f'{path}: not an identity seed (48 bytes)')
    tool = SlhTool()
    secret, public = tool.keygen(seed)
    signature = tool.sign(secret, message)
    if not tool.verify(public, message, signature):
        raise RuntimeError('the identity signature does not verify')
    return signature


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    s = sub.add_parser('serve', help='hold one validator\'s keys until stopped')
    s.add_argument('--dir', required=True, type=Path, help='the holders\' socket directory (made 0700)')
    s.add_argument('--validator', required=True, type=int, choices=range(4))
    s.add_argument('--falcon-lib', help='falcon-reference.so (default TRAFFIC_FALCON_LIB)')
    where = s.add_mutually_exclusive_group(required=True)
    where.add_argument('--card', type=int, help='production: keep the keys on this card (its CUDA ordinal) and make '
                                               'the grants there')
    where.add_argument('--test-host', action='store_true',
                       help='TEST (no card): keep the keys in locked host pages, derive the hot keys on the host')
    s.add_argument('--cubin', type=Path, help='with --card: key-holder.cubin (protocol/key_holder.cu)')
    p = sub.add_parser('public', help="print a holder's public key digest and instance (nothing secret)")
    p.add_argument('--dir', required=True, type=Path)
    p.add_argument('--validator', required=True, type=int, choices=range(4))
    a = sub.add_parser('attesters', help='the four holders\' bridge public keys as the Solana attester set file '
                                         '(bridge/scripts/carryover_init.py --attesters; nothing secret)')
    a.add_argument('--dir', required=True, type=Path)
    a.add_argument('--weight', type=int, default=1)
    args = ap.parse_args()
    if args.command == 'attesters':
        rows = []
        for i in range(4):
            holder = Holder(args.dir, i)
            rows.append(dict(key=b58encode(holder.bridge_public()), weight=args.weight, validator=i,
                             instance=holder.public()['instance']))
        print('[' + ',\n '.join(json.dumps(r) for r in rows) + ']')
        return 0
    if args.command == 'serve':
        if args.card is not None and not args.cubin:
            ap.error('--card needs --cubin')
        serve(args.dir, args.validator, args.falcon_lib, args.card, args.cubin)
    else:
        v = Holder(args.dir, args.validator).public()
        print(json.dumps(dict(validator=args.validator, falcon_sha256=hashlib.sha256(v['falcon']).hexdigest(),
                              instance=v['instance'])))


if __name__ == '__main__':
    sys.exit(main())
