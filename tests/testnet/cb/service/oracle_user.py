"""A user's own oracle or staking call on the L1 (docs/oracle.md; tensor/model/src/user.rs): the
reference client the website, petri and the plugin follow.

  1. POST /v1/l1/oracle/encode {market, account, call|stake}: the request's bytes on this chain and their digest
     (the gateway's encoder; a careful client decodes the bytes itself, `tensor-oracle-svc decode HEX`, or builds them);
  2. the call note: four cancels at (BID, 8 + i, qty 0) whose target is digest bytes 8i..8i+8, signed by the user's
     session at four fresh session nonces (GET /v1/l1/account-nonces gives the next);
  3. POST /v1/l1/oracle/calls {market, request, pieces}: the gateway keeps the bytes and relays the pieces;
  4. GET /v1/l1/oracle/calls?market=&account=: each call's state (noted, submitted, applied, refused: REASON).

  oracle_user.py URL --market RAMX --account N (--call JSON | --stake JSON) --test-session [--wait S]
TEST ONLY: --test-session signs with the account's public recipe session key (genesis.py session_seed, session 0), as
l1_client.py --test-trade does: a stand-in chain's accounts. A real client signs with the user's own session key.
It prints one JSON line: the encoder's reply, the submission's and, with --wait, the call's final state.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import service as S  # noqa: E402
import fixture as F  # noqa: E402  (traffic/fixture.py, on service's path)
import oracle_gateway as OG  # noqa: E402

CALL_PRICE, CALL_PIECES = OG.CALL_PRICE, OG.CALL_PIECES


def http(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read() or b'{}')
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')


def call_pieces(market_id, chain, account, session, first_nonce, digest, sign):
    """The four call note requests for `digest` (32 bytes), signed by `sign(signed_bytes) -> signature bytes`."""
    out = []
    for i in range(CALL_PIECES):
        target = int.from_bytes(digest[8 * i:8 * i + 8], 'little')
        signed = S.trade_signed(market_id, chain, account, session, first_nonce + i, F.OP_CANCEL, 0, CALL_PRICE + i,
                                0, target)
        out.append(F.finish(signed, sign(signed)))
    return out


def next_nonce(url, market, account, session):
    status, out = http(f'{url}/v1/l1/account-nonces?market={market}&account={account}')
    if status != 200:
        raise RuntimeError(f'account-nonces: {status} {out}')
    for s in out.get('sessions') or ():
        if int(s.get('session', -1)) == session and not s.get('revoked'):
            return int(s.get('next', 0))
    raise RuntimeError(f'account {account} has no session {session} on {market}: {out}')


def send(url, market, account, body, sign, session=0, first_nonce=None):
    """Encode, sign the call note and submit. Returns (encoded, submitted)."""
    status, enc = http(f'{url}/v1/l1/oracle/encode', dict(body, market=market, account=account))
    if status != 200:
        return enc, None
    request, digest = bytes.fromhex(enc['request']), bytes.fromhex(enc['digest'])
    chain = bytes.fromhex(enc['chain'])
    if OG.call_digest(request) != digest:
        raise RuntimeError('the encoder\'s digest is not its bytes\' digest')
    status, view = http(f'{url}/v1/l1/oracle?market={market}')
    market_id = view['markets'][0]['definition']['market']
    nonce = next_nonce(url, market, account, session) if first_nonce is None else first_nonce
    pieces = call_pieces(market_id, chain, account, session, nonce, digest, sign)
    status, sub = http(f'{url}/v1/l1/oracle/calls', dict(market=market, request=request.hex(),
                                                           pieces=[p.hex() for p in pieces]))
    return enc, dict(sub, httpStatus=status)


def state_of(url, market, account, position):
    status, out = http(f'{url}/v1/l1/oracle/calls?market={market}&account={account}')
    return next((c for c in out.get('calls', ()) if c.get('position') == position), None), out


def wait_final(url, market, account, position, seconds):
    """The call's state once applied or refused (or the last seen, after `seconds`)."""
    deadline, last = time.monotonic() + seconds, None
    while time.monotonic() < deadline:
        last, _ = state_of(url, market, account, position)
        if last and (last['state'] == 'applied' or last['state'].startswith('refused')):
            return last
        time.sleep(0.5)
    return last


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('url')
    ap.add_argument('--market', required=True)
    ap.add_argument('--account', type=int, required=True)
    ap.add_argument('--call')
    ap.add_argument('--stake')
    ap.add_argument('--test-session', action='store_true', required=True,
                    help='TEST: sign with the account\'s recipe session key (session 0)')
    ap.add_argument('--wait', type=float, default=0)
    a = ap.parse_args()
    if bool(a.call) == bool(a.stake):
        ap.error('one of --call or --stake')
    import l1_client as L  # noqa: PLC0415
    key = L.test_session(a.account)
    body = {'call': json.loads(a.call)} if a.call else {'stake': json.loads(a.stake)}
    enc, sub = send(a.url, a.market, a.account, body, key.sign)
    out = dict(encoded=enc, submitted=sub)
    if sub and sub.get('httpStatus') == 200 and a.wait:
        out['final'] = wait_final(a.url, a.market, a.account, sub['position'], a.wait)
    print(json.dumps(out))
    ok = sub is not None and sub.get('httpStatus') == 200 and (not a.wait or (out['final'] or {}).get('state') == 'applied')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
