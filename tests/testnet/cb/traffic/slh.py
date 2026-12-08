"""SLH-DSA-SHA2-128s for the TEST clients of paired account roots (docs/keys-and-identity.md): the backup signature's
12 pieces, their check, and the host signer.

- Verification side, written here from FIPS 205 (August 2024), independent of the device code: whole verification of
  the pure interface (Algorithms 4, 5, 8, 11, 13, 17, 20, 24), `split` (the 12 SLH_PART payloads the device's
  crypto/slh_dsa.cuh piece_bytes/split_signature lay out: claimed node, then the layer's XMSS signature, top down;
  then the 14 FORS roots and the FORS trees) and `Pieces` (the device's piece check, top down, one piece at a time,
  a refused piece leaving the state unchanged). The stand-in chain (service/fake_chain.py) checks pieces with it.
- Signing: the `tensor-slh` binary (crates/tensor-slh), one process kept open (line protocol). A paired root's request
  commits to its signature's R in its header (r_commitment), and the signed message (the request id) includes that
  header, so R is chosen first: R = PRF_msg(SK.prf, PK.seed, M0) over the request id with the commitment words zero
  (`prf-msg`), then the request is signed with that R (`sign-with-r`). FIPS 205 verification takes any R.

TEST tooling only: keys come from public recipes (fixture.py) and must never hold anything of value.
"""
import hashlib
import os
from pathlib import Path
import subprocess
import threading

N, H_PRIME, LAYERS, A, K, LG_W = 16, 9, 7, 12, 14, 4
W = 1 << LG_W
LEN1, LEN2 = 32, 3
LEN = LEN1 + LEN2                       # 35 WOTS+ chains
XMSS_BYTES = (LEN + H_PRIME) * N        # 704
FORS_PART = (A + 1) * N                 # 208: a FORS tree's secret value and 12 AUTH nodes
FORS_BYTES = K * FORS_PART              # 2,912
SIGNATURE_BYTES = N + FORS_BYTES + LAYERS * XMSS_BYTES  # 7,856
PUBLIC_BYTES, SECRET_BYTES = 2 * N, 4 * N
PIECES, FORS_PIECE, FORS_IN_PIECE_7, FORS_PER_PIECE = 12, LAYERS, 2, 3
WOTS_HASH, WOTS_PK, TREE, FORS_TREE, FORS_ROOTS = 0, 1, 2, 3, 4
CONTEXT = b'amoeba-l1 root'             # auth.cuh BACKUP_CONTEXT_STRING (14 bytes)
R_DOMAIN = b'amoeba-l1/slh-r/v1'        # auth_wire.cuh SLH_R_DOMAIN: 18 ASCII bytes, no padding, no NUL
assert len(CONTEXT) == 14 and len(R_DOMAIN) == 18


def piece_bytes(piece):
    """crypto/slh_dsa.cuh piece_bytes: 736, 720 (pieces 1-6), 640 (piece 7), 624 (pieces 8-11)."""
    if piece == 0:
        return N + N + XMSS_BYTES
    if piece < FORS_PIECE:
        return N + XMSS_BYTES
    if piece == FORS_PIECE:
        return K * N + FORS_IN_PIECE_7 * FORS_PART
    return FORS_PER_PIECE * FORS_PART if piece < PIECES else 0


def piece_first_tree(piece):
    return 0 if piece == FORS_PIECE else FORS_IN_PIECE_7 + FORS_PER_PIECE * (piece - FORS_PIECE - 1)


def r_commitment(R):
    """The 8 bytes a paired root's request carries (header bytes 76..79 then 100..103)."""
    if len(R) != N:
        raise ValueError('R is 16 bytes')
    return hashlib.sha256(R_DOMAIN + R).digest()[:8]


# ---- FIPS 205 hashes (SHA2, security category 1: section 11.2.1) ----------------------------------------------------
class Address:
    """ADRS (section 4.2), compressed to ADRSc (section 11.2): layer, tree (8 bytes), type, then 12 bytes."""
    __slots__ = ('layer', 'tree', 'type', 'w1', 'w2', 'w3')

    def __init__(self, layer=0, tree=0):
        self.layer, self.tree, self.type, self.w1, self.w2, self.w3 = layer, tree, 0, 0, 0, 0

    def set_type(self, t):          # setTypeAndClear
        self.type, self.w1, self.w2, self.w3 = t, 0, 0, 0
        return self

    def compressed(self):
        return (bytes([self.layer & 0xff]) + (self.tree & ((1 << 64) - 1)).to_bytes(8, 'big') + bytes([self.type]) +
                self.w1.to_bytes(4, 'big') + self.w2.to_bytes(4, 'big') + self.w3.to_bytes(4, 'big'))


class Hasher:
    """F, H and T_l: Trunc_n(SHA-256(PK.seed || toByte(0, 64 - n) || ADRSc || input)), the seeded block absorbed once."""

    def __init__(self, pk_seed):
        self.base = hashlib.sha256(pk_seed + bytes(64 - N))

    def __call__(self, adrs, data):
        h = self.base.copy()
        h.update(adrs.compressed())
        h.update(data)
        return h.digest()[:N]


def base_2b(x, b, out_len):
    """Algorithm 4."""
    out, total, bits, at = [], 0, 0, 0
    for _ in range(out_len):
        while bits < b:
            total = (total << 8) | x[at]
            at += 1
            bits += 8
        bits -= b
        out.append((total >> bits) & ((1 << b) - 1))
    return out


def h_msg(R, pk, message):
    """MGF1-SHA-256(R || PK.seed || SHA-256(R || PK.seed || PK.root || M), m = 30)."""
    seed = R + pk[:N] + hashlib.sha256(R + pk + message).digest()
    out, counter = b'', 0
    while len(out) < 30:
        out += hashlib.sha256(seed + counter.to_bytes(4, 'big')).digest()
        counter += 1
    return out[:30]


class Indices:
    """Algorithm 20 lines 7-11: md (21 bytes), the tree index (54 bits), the leaf index (9 bits)."""
    __slots__ = ('md', 'tree', 'leaf')

    def __init__(self, R, pk, message):
        digest = h_msg(R, pk, message)
        self.md = digest[:21]
        self.tree = int.from_bytes(digest[21:28], 'big') & ((1 << 54) - 1)
        self.leaf = int.from_bytes(digest[28:30], 'big') & ((1 << H_PRIME) - 1)

    def layer(self, layer):
        """(tree, leaf) of hypertree layer `layer` (Algorithm 13)."""
        tree, leaf = self.tree, self.leaf
        for _ in range(layer):
            leaf, tree = tree & ((1 << H_PRIME) - 1), tree >> H_PRIME
        return tree, leaf


def pure_message(message, context=CONTEXT):
    """Algorithm 24 line 5: toByte(0, 1) || toByte(|ctx|, 1) || ctx || M."""
    if len(context) > 255:
        raise ValueError('a context is at most 255 bytes')
    return bytes([0, len(context)]) + context + message


def wots_pk_from_sig(f, sig, m, adrs):
    """Algorithm 8."""
    msg = base_2b(m, LG_W, LEN1)
    csum = sum(W - 1 - v for v in msg) << ((8 - (LEN2 * LG_W) % 8) % 8)
    msg += base_2b(csum.to_bytes((LEN2 * LG_W + 7) // 8, 'big'), LG_W, LEN2)
    ends = []
    for i in range(LEN):
        adrs.w2 = i                     # setChainAddress
        node = sig[i * N:(i + 1) * N]
        for j in range(msg[i], W - 1):  # Algorithm 5: chain from msg[i], W - 1 - msg[i] steps
            adrs.w3 = j                 # setHashAddress
            node = f(adrs, node)
        ends.append(node)
    pk_adrs = Address(adrs.layer, adrs.tree).set_type(WOTS_PK)
    pk_adrs.w1 = adrs.w1
    return f(pk_adrs, b''.join(ends))


def xmss_root(f, x, layer, message, xmss_sig):
    """Algorithm 11 for hypertree layer `layer`: the root it gives from the node it signs and its 704 bytes."""
    tree, leaf = x.layer(layer)
    adrs = Address(layer, tree).set_type(WOTS_HASH)
    adrs.w1 = leaf                      # setKeyPairAddress
    node = wots_pk_from_sig(f, xmss_sig[:LEN * N], message, adrs)
    adrs = Address(layer, tree).set_type(TREE)
    index = leaf
    for k in range(H_PRIME):
        auth = xmss_sig[LEN * N + k * N:LEN * N + (k + 1) * N]
        adrs.w2 = k + 1                 # setTreeHeight
        if (leaf >> k) & 1 == 0:
            index //= 2
            adrs.w3 = index             # setTreeIndex
            node = f(adrs, node + auth)
        else:
            index = (index - 1) // 2
            adrs.w3 = index
            node = f(adrs, auth + node)
    return node


def fors_tree_root(f, x, tree, part):
    """Algorithm 17 lines 2-20 for FORS tree `tree` from its 208-byte part (secret value, then 12 AUTH nodes)."""
    index = base_2b(x.md, A, K)[tree]
    adrs = Address(0, x.tree).set_type(FORS_TREE)
    adrs.w1 = x.leaf
    adrs.w2, adrs.w3 = 0, tree * (1 << A) + index
    node = f(adrs, part[:N])
    for j in range(A):
        auth = part[N + j * N:N + (j + 1) * N]
        adrs.w2 = j + 1
        if (index >> j) & 1 == 0:
            adrs.w3 //= 2
            node = f(adrs, node + auth)
        else:
            adrs.w3 = (adrs.w3 - 1) // 2
            node = f(adrs, auth + node)
    return node


def fors_public(f, x, roots):
    """Algorithm 17 lines 21-24: T_k over the 14 roots."""
    adrs = Address(0, x.tree).set_type(FORS_ROOTS)
    adrs.w1 = x.leaf
    return f(adrs, roots)


def signed_nodes(pk, x, sig):
    """Bottom up: the FORS roots, then the node each hypertree layer signs (layer 0: the FORS key; layer L: layer
    L - 1's root), and the top root."""
    f = Hasher(pk[:N])
    roots = b''.join(fors_tree_root(f, x, t, sig[N + t * FORS_PART:N + (t + 1) * FORS_PART]) for t in range(K))
    nodes = [fors_public(f, x, roots)]
    for layer in range(LAYERS):
        at = N + FORS_BYTES + layer * XMSS_BYTES
        nodes.append(xmss_root(f, x, layer, nodes[-1], sig[at:at + XMSS_BYTES]))
    return roots, nodes


def verify(pk, message, signature, context=CONTEXT):
    """Algorithm 24 (pure, with a context string)."""
    if len(pk) != PUBLIC_BYTES or len(signature) != SIGNATURE_BYTES or len(context) > 255:
        return False
    x = Indices(signature[:N], pk, pure_message(message, context))
    return signed_nodes(pk, x, signature)[1][-1] == pk[N:]


def split(pk, message, signature, context=CONTEXT):
    """The 12 SLH_PART payloads of a signature (without the request id the protocol puts in front)."""
    if len(signature) != SIGNATURE_BYTES:
        raise ValueError('an SLH-DSA-SHA2-128s signature is 7,856 bytes')
    R = signature[:N]
    x = Indices(R, pk, pure_message(message, context))
    roots, nodes = signed_nodes(pk, x, signature)
    out = []
    for piece in range(FORS_PIECE):
        layer = LAYERS - 1 - piece
        at = N + FORS_BYTES + layer * XMSS_BYTES
        out.append((R if piece == 0 else b'') + nodes[layer] + signature[at:at + XMSS_BYTES])
    for piece in range(FORS_PIECE, PIECES):
        first, count = piece_first_tree(piece), FORS_IN_PIECE_7 if piece == FORS_PIECE else FORS_PER_PIECE
        out.append((roots if piece == FORS_PIECE else b'') +
                   signature[N + first * FORS_PART:N + (first + count) * FORS_PART])
    assert [len(p) for p in out] == [piece_bytes(i) for i in range(PIECES)]
    return out


class Pieces:
    """One backup signature checked piece by piece, top down (the device's pieces_begin / piece_check): `check`
    accepts the next piece or refuses it and leaves the state as it was."""

    def __init__(self, pk, message, context=CONTEXT):
        self.pk, self.message, self.context = pk, pure_message(message, context), context
        self.f = Hasher(pk[:N])
        self.next, self.x, self.R, self.expect, self.roots = 0, None, None, pk[N:], None

    def done(self):
        return self.next == PIECES

    def check(self, piece, payload):
        if piece != self.next or piece >= PIECES or len(payload) != piece_bytes(piece):
            return False
        if piece == 0:
            x = Indices(payload[:N], self.pk, self.message)
            claimed = payload[N:]
        else:
            x, claimed = self.x, payload
        if piece < FORS_PIECE:
            if xmss_root(self.f, x, LAYERS - 1 - piece, claimed[:N], claimed[N:]) != self.expect:
                return False
            if piece == 0:
                self.x, self.R = x, payload[:N]
            self.expect = claimed[:N]
        elif piece == FORS_PIECE:
            roots = payload[:K * N]
            if fors_public(self.f, x, roots) != self.expect:
                return False
            for t in range(FORS_IN_PIECE_7):
                part = payload[K * N + t * FORS_PART:K * N + (t + 1) * FORS_PART]
                if fors_tree_root(self.f, x, t, part) != roots[t * N:(t + 1) * N]:
                    return False
            self.roots = roots
        else:
            first = piece_first_tree(piece)
            for t in range(FORS_PER_PIECE):
                part = payload[t * FORS_PART:(t + 1) * FORS_PART]
                if fors_tree_root(self.f, x, first + t, part) != self.roots[(first + t) * N:(first + t + 1) * N]:
                    return False
        self.next = piece + 1
        return True


# ---- the host signer (crates/tensor-slh) ------------------------------------------------------------------------------
SIGNER_CANDIDATES = (os.environ.get('TENSOR_SLH', ''),
                     str(Path(__file__).resolve().parents[4] / 'target/release/tensor-slh'),
                     '/opt/ameba-dev/cache/l1-service/tensor-slh')


class Signer:
    """tensor-slh, one process for this object's life (line protocol: keygen, prf-msg, sign-with-r, verify).
    Thread-safe: one request at a time."""

    def __init__(self, path=None):
        path = path or next((p for p in SIGNER_CANDIDATES if p and Path(p).exists()), None)
        if not path:
            raise FileNotFoundError('tensor-slh not found (build: scripts/shared-cargo.sh tensor build -p tensor-slh '
                                    '--release; or set TENSOR_SLH)')
        self.path = Path(path)
        self.proc = None
        self.lock = threading.Lock()

    def ask(self, *fields):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.proc = subprocess.Popen([str(self.path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             text=True, bufsize=1)
            self.proc.stdin.write(' '.join(f.hex() if isinstance(f, (bytes, bytearray)) and f else
                                           ('-' if isinstance(f, (bytes, bytearray)) else str(f)) for f in fields) + '\n')
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
        if not line or line.startswith('error'):
            raise RuntimeError(f'tensor-slh {fields[0]}: {line or "no answer"}')
        return line

    def keygen(self, seed48):
        """(sk 64 bytes, pk 32 bytes) of SK.seed || SK.prf || PK.seed (Algorithm 18)."""
        if len(seed48) != 3 * N:
            raise ValueError('an SLH-DSA-SHA2-128s key comes from 48 seed bytes')
        sk, pk = self.ask('keygen', bytes(seed48)).split()
        return bytes.fromhex(sk), bytes.fromhex(pk)

    def prf_msg(self, sk, message, context=CONTEXT):
        return bytes.fromhex(self.ask('prf-msg', sk, context, message))

    def sign_with_r(self, sk, message, R, context=CONTEXT):
        return bytes.fromhex(self.ask('sign-with-r', sk, context, message, R))

    def sign(self, sk, message, context=CONTEXT):
        """Deterministic FIPS 205 signing (Algorithm 22, R from PRF_msg over this message)."""
        return bytes.fromhex(self.ask('sign', sk, context, message))

    def verify(self, pk, message, signature, context=CONTEXT):
        return self.ask('verify', pk, context, message, signature) == 'ok'

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
            self.proc = None
