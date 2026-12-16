"""Slim term records for the shared USDC routes (/v1/l1/usdc/slim/...).

A term's authority (genesis/authority.bin) holds every account slot's root key: 100,000 slots x 897 bytes, ~90 MB, and
twice that as hex. The browser checks a row's certificate against the term's committee (web/src/lib/l1/usdc-proof.ts)
and walks the chain's terms back to its genesis to trust that committee; with the full authority each term cost 180 MB,
so a deposit's check never finished.

The slim form drops the roots (and the per-root SLH halves) and carries the term's configuration hash instead, computed
here from the full authority as the browser did (domain "amoeba/tensor/genesis/v1", the authority prefix's hash, the
root count, the roots, the committee, the SLH halves, the extensions). The browser does not need the roots to trust the
committee: the term genesis commits to the configuration and to each hot grant, each hot grant is signed by a member
key over the configuration, and the members are named by the previous committee's signed link (or, for a chain's first
term, committed to by the chain id). For a deposit's recipient, `slim/terms/CHAIN/GENESIS/ACCOUNT` adds that account's
root at the term's start (`root`), the recipient a re-anchor carried for it (`carried`, or null) and the chain ids this
gateway has terms of (`chains`); the browser takes them only when they derive from one of the wallet's own keys.

`light` = authority prefix + committee (4 x 905) + hot grants (4 x 757) + extension blocks (DEPRECA1, VSLHID01).

The routes are the full ones' (terms, proof, transfers) under `slim/`. A term record is built from its files (`record`),
never from the full hex.
"""
import hashlib
import json
import re
import struct
import threading
from collections import OrderedDict

MEMBER, GRANT, ROOT, SLH_HALF = 905, 757, 897, 32
_cache = OrderedDict()
_lock = threading.Lock()
_CACHE_MAX = 512
_request = threading.local()


def _domain(text):
    raw = text.encode()
    return raw + bytes(32 - len(raw))


def _word(n):
    return struct.pack('<I', n)


class active:
    """`with active(account):` — the shared USDC lookups in this thread return slim term records; `account` (or None)
    asks the term record for that account's root and carried recipient."""

    def __init__(self, account=None):
        self.account = account

    def __enter__(self):
        _request.slim = self
        return self

    def __exit__(self, *_):
        _request.slim = None


def current():
    return getattr(_request, 'slim', None)


def split(auth):
    """(prefix, roots count, roots bytes, committee+grants, slh halves, extension blocks, extensions for the hash) of a
    full authority, or None when its layout is not the one the browser reads."""
    if len(auth) < 76:
        return None
    n = struct.unpack_from('<I', auth, 72)[0]
    prefix = 76 + 4 * n
    tail = len(auth)
    extensions = []
    if auth[tail - 8:] == b'VSLHID01':
        tail -= 136
        extensions += [_domain('amoeba/tensor/validator-slh/v1'), auth[tail:tail + 128]]
    if auth[tail - 8:tail] == b'DEPRECA1':
        tail -= 4 * n + 8
        extensions = [_word(4 * n), auth[tail:tail + 4 * n]] + extensions
    rest = tail - prefix - 4 * (MEMBER + GRANT)
    plain, with_slh = rest % ROOT == 0, rest % (ROOT + SLH_HALF) == 0
    if rest <= 0 or plain == with_slh:
        return None
    count = rest // ROOT if plain else rest // (ROOT + SLH_HALF)
    committee_at = prefix + count * ROOT
    end = committee_at + 4 * (MEMBER + GRANT)
    slh = auth[end:tail]
    if slh and not any(slh):
        return None
    return prefix, count, auth[prefix:committee_at], auth[committee_at:end], slh, auth[tail:], extensions


def view(auth):
    """dict(light, configuration, roots, slh) of a full authority (hex fields), or None."""
    parts = split(auth)
    if parts is None:
        return None
    prefix, count, roots, committee, slh, blocks, extensions = parts
    h = hashlib.sha256()
    for part in (_domain('amoeba/tensor/genesis/v1'), hashlib.sha256(auth[:prefix]).digest(), _word(count), roots,
                 _word(4), committee[:4 * MEMBER], slh, *extensions):
        h.update(part)
    return dict(light=(auth[:prefix] + committee + blocks).hex(), configuration=h.hexdigest(), roots=count,
                slh=bool(slh), _prefix=prefix)


def root(path, light, account):
    """Account `account`'s root key at the term's start and its SLH half (hex; '' when none), read from the authority
    file at `path` by offset (`light`: its cached view), or None."""
    count, prefix = light['roots'], light['_prefix']
    if not 0 <= account < count:
        return None
    with open(path, 'rb') as f:
        f.seek(prefix + account * ROOT)
        key = f.read(ROOT)
        half = b''
        if light['slh']:
            f.seek(prefix + count * ROOT + 4 * (MEMBER + GRANT) + account * SLH_HALF)
            half = f.read(SLH_HALF)
    if len(key) != ROOT or (light['slh'] and len(half) != SLH_HALF):
        return None
    return dict(root=key.hex(), rootSlh=half.hex())


_chains = {}
_CHAIN = re.compile(rb'"chain"\s*:\s*"([0-9a-f]{64})"')


def known_chains(markets):
    """Every chain id a term manifest under `markets` (the state's markets/*/terms/*/genesis/manifest.json) names: the
    chains before each re-anchor too, under which a re-anchor carried an account's recipient. Each file read once."""
    for path in markets.glob('*/terms/*/genesis/manifest.json'):
        key = str(path)
        if key not in _chains:
            try:
                _chains[key] = {m.decode() for m in _CHAIN.findall(path.read_bytes())}
            except OSError:
                continue
    return set().union(*_chains.values()) if _chains else set()


def record(genesis, directory, chains=()):
    """The slim term record of the term whose genesis files are in `directory` (term_link's, slim): term, termGenesis,
    openingProof and the light fields, cached by genesis (term files never change); with the request's account, also
    its root, its carried recipient and `chains` (hex). None when the authority does not parse."""
    key = genesis.hex()
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
    if hit is None:
        auth = (directory/'authority.bin').read_bytes()
        light = view(auth)
        if light is None:
            return None
        manifest = json.loads((directory/'manifest.json').read_bytes())
        hit = dict(term=str(manifest['term']), termGenesis=key,
                   openingProof=(directory/'opening-proof.bin').read_bytes().hex(), **light)
        with _lock:
            _cache[key] = hit
            while len(_cache) > _CACHE_MAX:
                _cache.popitem(last=False)
    out = {k: v for k, v in hit.items() if not k.startswith('_')}
    request = current()
    if request is not None and request.account is not None:
        one = root(directory/'authority.bin', hit, request.account)
        if one is None:
            return None
        manifest = json.loads((directory/'manifest.json').read_bytes())
        out.update(one, carried=(manifest.get('bridge_recipients') or {}).get(str(request.account)),
                   chains=sorted(chains))
    return out
