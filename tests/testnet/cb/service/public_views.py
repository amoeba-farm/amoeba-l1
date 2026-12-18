"""What the gateway's public reads show (service_http.Handler.private decides who gets the full ones).

Everyone outside the gateway's machine reaches it through the site's proxy (a CDN, then nginx on the web VM, then the
tunnel), so the public port's peer is 127.0.0.1 for them too. The full views (holders' Solana addresses, the pool's
per-account entries, server paths, the Solana reader's errors, the host's backend label and devices, its disks) go only
to callers on the machine itself or its tunnel with no proxy in between, and to the admin socket (--admin-http). Everything else
gets these trimmed copies.

Each copy is a list of the keys it keeps, never of the keys it drops: a field added to a full view later stays private
until it is named here. What is kept is what the site (web/src/lib/l1-view.ts, l1/stake.ts, l1-status.ts), Petri for
DeepSeek (plugins/petri/lib/l1.mjs) and the public docs (docs/src/content/docs/developer/01-api.md) read: aggregate pool
numbers, the caller's own entry when it names its account, the chain's public progress.
"""

CONFIG_ROOT = ('cluster', 'rpcUrl', 'programs', 'usdcMint', 'usdcDecimals', 'sponsor')
# Left out: `profile` and `backend` (the host's labels) and `accounts` (every account the gateway knows).
CONFIG_L1 = ('viewOnly', 'service', 'genesis', 'ranges', 'bridge', 'markets', 'spot', 'chainId', 'relay')

STATUS_ROOT = ('viewOnly', 'service', 'ranges', 'reader', 'genesis', 'term', 'termOpen', 'nowMs', 'conventions')
# Left out per market: devices, backgroundDisk (the host's cards and disks), gatewayLimits, sitOut, rejoinPending,
# worm, testFaucet, openClients, carry, earlierTerms (operations), and the parts of crossCheck, certificates and oracle
# that carry error text or queue contents. Root `events` (validators' file names) and `backend` too.
STATUS_MARKET = ('id', 'symbol', 'market', 'kind', 'ranges', 'rangeTerms', 'term', 'genesis', 'termOpen', 'committed',
                 'liveOrders', 'openPositions', 'verified', 'live', 'validators')
STATUS_COMMITTED = ('position', 'ranges', 'rangeCapacity', 'rangeRing', 'rangesTracked', 'busyRefusals', 'fills')
STATUS_CROSS_CHECK = ('replayedAgainstChainOutcomes', 'mismatched')
STATUS_CERTIFICATES = ('required', 'quorum', 'chainId', 'certifiedRanges', 'uncertifiedRanges', 'last')
STATUS_CERT_LAST = ('range', 'position', 'signers', 'stateRoot', 'receiptRoot')
STATUS_ORACLE = ('expiryTs', 'phase', 'settlement', 'liveValue', 'liveTick', 'index')
STATUS_VALIDATOR = ('committed', 'executed', 'view')

# GET /v1/stake: the pool's aggregate numbers (its parameters, price, AMBA, capacity, each market's line) and flags.
# Left out: `accounts` (every holder's entry, carryover owners' Solana addresses among them), `log` (the pool log's
# path), `services`, `running`, `imported`, `refused`, `exits`, `carryover`, `feed`, `spotHouse`, `houses`, `errors`.
STAKE_ROOT = ('pool', 'poolDeposits', 'agreed', 'unclaimed')
STAKE_UNCLAIMED = ('owners', 'shares', 'amba')


def keep(body, keys):
    """`body`'s entries named in `keys` (a dict), or `body` itself when it is not a dict (None stays None)."""
    if not isinstance(body, dict):
        return body
    return {k: body[k] for k in keys if k in body}


def config(body):
    """GET /v1/config, public."""
    out = keep(body, CONFIG_ROOT)
    if isinstance(body, dict) and 'l1' in body:
        out['l1'] = keep(body['l1'], CONFIG_L1)
    return out


def market_status(m):
    if not isinstance(m, dict):
        return m
    out = keep(m, STATUS_MARKET)
    out['halted'] = bool(m.get('halted'))
    if 'committed' in m:
        out['committed'] = keep(m['committed'], STATUS_COMMITTED)
    if 'validators' in m:
        out['validators'] = [keep(v, STATUS_VALIDATOR) for v in m['validators'] or []]
    if 'crossCheck' in m:
        out['crossCheck'] = keep(m['crossCheck'], STATUS_CROSS_CHECK)
    certs = m.get('certificates')
    if isinstance(certs, dict):
        out['certificates'] = keep(certs, STATUS_CERTIFICATES)
        if isinstance(certs.get('last'), dict):
            out['certificates']['last'] = keep(certs['last'], STATUS_CERT_LAST)
        proofs = certs.get('rowProofs')
        if isinstance(proofs, dict):
            out['certificates']['rowProofs'] = keep(proofs, ('required', 'proven'))
    if 'oracle' in m:
        out['oracle'] = keep(m['oracle'], STATUS_ORACLE)
    return out


def status(body):
    """GET /v1/l1/status, public."""
    out = keep(body, STATUS_ROOT)
    if isinstance(body, dict) and isinstance(body.get('markets'), list):
        out['markets'] = [market_status(m) for m in body['markets']]
    return out


def stake(body):
    """GET /v1/stake, public. `account` (the caller named its account with ?account=) is its own entry and stays."""
    out = keep(body, STAKE_ROOT)
    if isinstance(body, dict):
        if 'unclaimed' in body:
            out['unclaimed'] = keep(body['unclaimed'], STAKE_UNCLAIMED)
        if 'account' in body:
            out['account'] = body['account']
    return out


def carryover(body):
    """GET /v1/carryover without ?owner=, public: the summary alone (its payouts name holders' Solana destinations,
    its errors are the Solana reader's tracebacks)."""
    return keep(body, ('summary',))
