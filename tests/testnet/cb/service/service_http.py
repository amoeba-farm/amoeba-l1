"""The HTTP front (service.py): the request handler (Handler: GET/POST routing, the event stream), the admin socket's
handler (AdminHandler) and the threaded server. The routes call service_api.Api (Handler.api, set by main).

Part of service.py, which imports every name here and re-exports it (`import service` keeps working).
"""
import http.server
import json
import socketserver
import time
from urllib.parse import parse_qs, urlparse

from service_api import expiry_of, GRID, owner_of
import range_book as RB
import fixture as F
import genesis as G
import bridge as B
import bridge_validators as BV  # pinned/bundle/driver: the bridge run by the validators
import shared_usdc as USDC
import public_views as PV  # what the public reads show (Handler.private)

# A request from the machine itself (or an operator's tunnel to it) with no proxy in between: peer and Host loopback, no
# forwarding header. Every public path adds at least one: a CDN's CF-Connecting-IP, the web VM's nginx
# X-Forwarded-For (and Host its upstream's name), Next's rewrite proxy (the path without nginx) X-Forwarded-Host, -Proto
# and -Port. Anything else is public.
LOOPBACK = frozenset({'127.0.0.1', '::1', '::ffff:127.0.0.1', 'localhost'})
FORWARDED = ('CF-Connecting-IP', 'True-Client-IP', 'X-Forwarded-For', 'X-Real-IP', 'Forwarded', 'X-Forwarded-Host',
             'X-Forwarded-Proto', 'X-Forwarded-Port', 'Via')


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    api = None
    admin = False              # AdminHandler: the admin socket (--admin-http)

    def log_message(self, *_):
        pass

    def client(self):
        """The visitor's address, for per-client limits: the front proxy's CF-Connecting-IP, else the first
        X-Forwarded-For hop, else the peer. The site's proxy reaches this gateway through a tunnel, so the peer alone
        is 127.0.0.1 for everyone (then the limit is shared by all visitors whose proxy forwards no header)."""
        for header in ('CF-Connecting-IP', 'X-Forwarded-For', 'X-Real-IP'):
            value = self.headers.get(header)
            if value:
                return value.split(',')[0].strip()[:64]
        return self.client_address[0]

    def private(self):
        """Whether this request may read the full views (public_views.py): on the admin socket, or from a loopback
        peer that named a loopback Host and came through no proxy. The site's visitors reach the public port through
        nginx and a tunnel (their peer is 127.0.0.1 too), so the headers decide; a missing Host is public."""
        if self.admin:
            return True
        peer, headers = getattr(self, 'client_address', ('',)), getattr(self, 'headers', None) or {}
        if peer[0] not in LOOPBACK or any(headers.get(h) for h in FORWARDED):
            return False
        host = (headers.get('Host') or '').strip().lower()
        host = host[1:host.index(']')] if host.startswith('[') and ']' in host else host.rsplit(':', 1)[0]
        return host in LOOPBACK

    def send(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        # The admin socket serves the same reads, always in full (Handler.private).
        api = self.api
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        seg = [x for x in url.path.split('/') if x]
        try:
            if seg[:3] == ['v1','l1','usdc']:
                return self.send(*api.usdc(seg[3:]))
            if len(seg) == 4 and seg[:2] == ['v1', 'markets'] and seg[3] == 'spot-window':
                c = api.hub.chain(seg[2])
                if c is None:
                    return self.send(404, dict(error='unknown market'))
                return self.send(200, api.spot_window(c, q))
            bridge = api.hub.bridge
            if seg == ['v1', 'l1', 'bridge'] and bridge is not None:
                def about_bridge():
                    about = bridge.source.describe() if hasattr(bridge.source, 'describe') else {"cluster": "fake"}
                    if getattr(bridge, 'mode', None) == 'validators':
                        weights, threshold = bridge.attesters()
                        return dict(about, mode='validators', recipientDomain=BV.RECIPIENT_V2.decode(),
                                    attesters={k.hex(): w for k, w in weights.items()}, threshold=threshold,
                                    attesterCheck=bridge.attester_check)
                    return dict(about, recipientDomain=B.RECIPIENT_DOMAIN.decode(), attester=bridge.public.hex(),
                                attesters=[public.hex() for _, public in bridge.keys])
                return self.send(200, api.cached_view(('bridge',), about_bridge))
            if seg[:4] == ['v1', 'l1', 'bridge', 'wallet'] and len(seg) == 5 and bridge is not None:
                if not hasattr(bridge.source, 'wallet_balances'):
                    return self.send(404, {"error": "no Solana cluster behind the bridge"})
                wallet = seg[4]
                return self.send(200, api.cached_view(('wallet', wallet), lambda: dict(
                    wallet=wallet, **{k: (v if isinstance(v, list) else str(v)) for k, v in bridge.source.wallet_balances(wallet).items()})))
            if seg == ['v1', 'l1', 'backing']:          # reads Solana first, then takes the lock itself
                if api.hub.bridge is None:
                    return self.send(404, {"error": "the bridge is off (--bridge)"})
                carry = api.hub.credit.carryover if api.hub.credit is not None else None
                def backing_view():
                    return {
                    "assets": api.hub.bridge.backing(),
                    "carryover": carry.summary() if carry is not None else None,
                    "rule": "a unit on the L1 is one base unit locked on Solana (USDC 10^-6, AMBA 10^-9)"}
                if getattr(api.hub, 'shared', None):
                    return self.send(200, backing_view())
                key = ('backing',)
                if isinstance(bridge, B.ValidatorBridge) and isinstance(bridge.source, B.FakeSolana):
                    key += (api.hub.version, bridge.source.path.stat().st_mtime_ns)
                return self.send(200, api.cached_view(key, backing_view))
            with api.hub.lock:
                if seg == ['v1', 'stream']:
                    return self.stream(q)
                body = self.route(seg, q)
        except (KeyError, ValueError) as error:
            return self.send(400, {"error": str(error)})
        except Exception as error:
            # The text of an unexpected failure is the server's (paths, Solana's replies): local callers only.
            return self.send(500, {"error": str(error) if self.private() else "internal error"})
        if body is None:
            return self.send(404, {"error": "not served by the L1 service"})
        self.send(*body)

    def route(self, seg, q):
        """A GET route's (status, body); the full views trimmed to public_views' for a public caller."""
        body = self.route_full(seg, q)
        if body is None or self.private():
            return body
        trim = {('v1', 'config'): PV.config, ('v1', 'l1', 'status'): PV.status, ('v1', 'stake'): PV.stake}.get(tuple(seg))
        if trim is None and seg == ['v1', 'carryover'] and not q.get('owner'):
            trim = PV.carryover
        return body if trim is None or body[0] != 200 else (body[0], trim(body[1]))

    def route_full(self, seg, q):
        api, hub = self.api, self.api.hub
        if seg == ['health']:
            return 200, {"ok": True, "service": True, "chainTime": int(time.time())}
        if seg == ['v1', 'config']:
            return 200, api.config()
        if seg == ['v1', 'l1', 'status']:
            return 200, api.status()
        if seg == ['v1', 'l1', 'oracle']:
            return api.oracle(q)
        if seg == ['v1', 'l1', 'oracle', 'calls']:
            return api.oracle_calls(q)
        if seg == ['v1', 'l1', 'free-account']:
            return api.free_account(q)
        if seg == ['v1', 'l1', 'account-nonces']:
            return api.account_nonces(q)
        if seg[:3] == ['v1', 'l1', 'bridge'] and len(seg) == 4:
            if hub.bridge is None:
                return 404, {"error": "the bridge is off (--bridge)"}
            who = seg[3]
            if getattr(hub,'shared',None):
                chain = api.chain_of(q) if 'market' in q else None
                if who.startswith('root:'):
                    root = USDC.hex32(who[5:])
                    markets = {}
                    for c in ([chain] if chain else hub.chains):
                        if not c.term or not c.term.open:
                            return 503, dict(error='account authority unavailable',code='incomplete')
                        slots = hub.shared.authority_index(c)[0].get(root,())
                        if len(slots) > 1:
                            return 409, dict(error='select a proved market and slot',code='ambiguous-account')
                        if slots:
                            row = hub.bridge.account_view(slots[0],c)[B.MARKET_ASSET]['markets'].get(c.symbol)
                            if row is not None:
                                markets[c.symbol] = dict(row, account=slots[0])
                    return 200, dict(account=who,assets={B.MARKET_ASSET:dict(decimals=6,markets=markets)})
                if not who.startswith('l1-account-'):
                    return 404, dict(error='unknown account',code='unknown')
                if chain is not None:
                    account = int(who[len('l1-account-'):])
                    if not 0 <= account < G.ACCOUNTS:
                        return 404, dict(error='unknown slot',code='unknown')
                    return 200, dict(account=owner_of(account),assets=hub.bridge.account_view(account,chain))
            account = int(who[len('l1-account-'):]) if who.startswith('l1-account-') else hub.accounts.get(who)
            if account is None or not 0 <= account < G.ACCOUNTS:
                return 404, {"error": "unknown account"}
            return 200, {"account": owner_of(account), "assets": hub.bridge.account_view(account)}
        if seg == ['v1', 'markets']:
            return 200, {"markets": [api.market_view(c) for c in hub.markets()]}
        if seg[:2] == ['v1', 'markets'] and len(seg) >= 3:
            c = hub.chain(seg[2])
            if c is None:
                return 404, {"error": "unknown market"}
            rest = seg[3:]
            if not rest:
                return 200, api.market_view(c)
            if rest == ['book']:
                return 200, api.book(c)
            if rest == ['depth']:
                lo, hi = int(q.get('lo', 0)), int(q.get('hi', GRID))
                RB.range_pad(lo, hi)
                return 200, api.depth(c, lo, hi)
            if rest == ['trades']:
                limit = max(1, min(1000, int(q.get('limit', 100))))
                fills = api.fills(c)[::-1]
                if 'before' in q:
                    at = next((i for i, f in enumerate(fills) if api.signature(c, f) == q['before']), len(fills) - 1)
                    fills = fills[at + 1:]
                return 200, {"trades": [api.trade_json(c, f) for f in fills[:limit]]}
            if rest == ['candles']:
                res = int(q.get('resolution', 300))
                if res not in (60, 300, 900, 3600, 14400, 86400):
                    return 400, {"error": "resolution is one of 60, 300, 900, 3600, 14400, 86400"}
                return 200, api.candles(c, res, int(q['from']) if 'from' in q else None,
                                        int(q['to']) if 'to' in q else None)
            if rest == ['index']:
                return 200, {"market": c.key, "symbol": c.symbol, "expiryTs": expiry_of(c), "month": None, "points": []}
            return None
        if seg[:2] == ['v1', 'accounts'] and len(seg) >= 3:
            owner = seg[2]
            tail = seg[3:]
            if not tail:
                return 200, api.account(owner)
            if tail == ['stake']:
                # the account's AMBA in the credit pool (none: zero); ?market= the market its slot is on
                return 200, api.account_stake(owner, q.get('market'))
            empty = {"history": {"owner": owner, "items": []},
                     "portfolio": {"owner": owner, "now": None, "points": []}}
            if tail == ['earn']:
                return 200, {"owner": owner, "usdc": "0", "vault": None, "position": None}
            if tail == ['earn', 'activity']:
                return 200, {"owner": owner, "activity": []}
            return (200, empty[tail[0]]) if len(tail) == 1 and tail[0] in empty else None
        if seg == ['v1', 'stake'] and hub.credit is not None:
            return 200, api.stake_view(q)
        if seg == ['v1', 'carryover']:
            return api.carryover_view(q)
        static = {('v1', 'earn'): {"vault": None}, ('v1', 'stake'): {"pool": None}, ('v1', 'news'): {"stories": []},
                  ('v1', 'leaderboard'): {"generatedAt": 0, "traders": [], "index": {"latestEventAt": None, "events": 0}}}
        if tuple(seg) in static:
            return 200, static[tuple(seg)]
        if seg[:2] == ['v1', 'wallets'] and len(seg) == 4 and seg[3] == 'usdc':
            return 200, {"owner": seg[2], "ata": "", "usdcAtoms": "0", "decimals": 6, "slot": 1}
        return None

    def do_POST(self):  # noqa: N802
        api = self.api
        seg = [x for x in urlparse(self.path).path.split('/') if x]
        try:
            length = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(length) or b'{}')
            if seg[:3] == ['v1','l1','usdc']:
                if self.admin:
                    return self.send(404,dict(error='public route',code='unknown'))
                if not isinstance(body,dict):
                    return self.send(400,dict(error='expected a JSON object',code='malformed'))
                return self.send(*api.usdc(seg[3:],body))
            if seg in (['v1', 'l1', 'account'], ['v1', 'l1', 'orders'], ['v1', 'l1', 'cancel'],
                       ['v1', 'l1', 'worm', 'stake']) and not api.hub.legacy_signing:
                return self.send(404, {"error": "this gateway signs for no one: send your signed request to /v1/l1/submit"})
            if seg == ['v1', 'l1', 'account']:
                return self.send(200, {"account": owner_of(api.hub.account_for(str(body['owner'])))})
            if seg == ['v1', 'l1', 'orders']:
                return self.send(*api.place(body))
            if seg == ['v1', 'l1', 'cancel']:
                return self.send(*api.cancel(body))
            if seg == ['v1', 'l1', 'worm', 'stake']:
                return self.send(*api.worm_stake(body))
            if seg == ['v1', 'l1', 'submit']:
                return self.send(*api.relay(body))
            if seg == ['v1', 'l1', 'oracle', 'encode']:
                return self.send(*api.oracle_encode(body))
            if seg == ['v1', 'l1', 'oracle', 'calls']:
                return self.send(*api.oracle_submit(body))
            if seg == ['v1', 'l1', 'bridge', 'transfer']:
                return self.send(*api.transfer(body))
            if seg == ['v1', 'l1', 'bridge', 'withdraw']:
                return self.send(*api.withdraw(body))
            if seg == ['v1', 'l1', 'bridge', 'release']:
                return self.send(*api.release(body))
            if seg == ['v1', 'l1', 'bridge', 'deposit-transaction']:
                return self.send(*api.deposit_transaction(body))
            if seg == ['v1', 'l1', 'bridge', 'submit']:
                return self.send(*api.submit(body))
            if seg == ['v1', 'l1', 'bridge', 'faucet']:
                return self.send(*api.faucet(body, self.client()))
            if seg[:2] == ['v1', 'stake'] and api.hub.credit is not None:
                # The credit pool's routes (credit_gateway.py): stake, startUnstake, cancelUnstake, unstake; TEST: a
                # price and test AMBA, only on a TEST pool (--credit-test).
                if seg == ['v1', 'stake']:
                    return self.send(*api.stake(body))
                if seg == ['v1', 'stake', 'deposit']:
                    return self.send(*api.hub.credit.deposit_check(body))
                if seg == ['v1', 'stake', 'price']:
                    return self.send(*api.hub.credit.test_event('price', body))
                if seg == ['v1', 'stake', 'test-amba']:
                    return self.send(*api.hub.credit.test_event('test_amba', body))
            if seg[:3] == ['v1', 'l1', 'admin']:
                # Admin routes only on the admin socket (--admin-http), never on the site's: the site proxies
                # /api/futures/* to this gateway through a tunnel, so every visitor's peer address is 127.0.0.1.
                if not self.admin:
                    return self.send(404, {"error": "not served by the L1 service"})
                if seg[3:] not in (['rollover'], ['deprecate']) and api.hub.profile:
                    # A named profile serves no TEST route (fake-deposit, submit-raw): only the operator's rollover and
                    # the emergency switch (deprecate).
                    return self.send(404, {"error": f"not served under the {api.hub.profile} profile"})
            elif self.admin:
                return self.send(404, {"error": "the admin socket serves /v1/l1/admin/ only"})
            if seg == ['v1', 'l1', 'admin', 'bridge', 'fake-deposit'] and api.hub.bridge is not None:
                # TEST ONLY: a test wallet's deposit for an account (the program's Deposit; on devnet the dev
                # mints' test wallet signs it).
                bridge = api.hub.bridge
                opening = api.opening_recipient(bridge, body)   # `root`: an opening deposit (a keyless slot)
                account = opening[0] if opening else api.resolve_account(body)
                asset, amount = str(body.get('asset', 'USDC')).upper(), int(body['amount'])
                wallet = str(body.get('wallet', f'fake-wallet-{account}'))
                bridge.source.fund(asset, wallet, amount)
                who = (opening[1] if opening else bridge.recipient_of(account, api.chain_of(body))
                       if getattr(bridge, 'mode', None) == 'validators' else bridge.recipient_of(account))
                total = bridge.source.deposit(asset, wallet, who, amount)
                return self.send(200, {"account": owner_of(account), "asset": asset, "deposited": total})
            if seg == ['v1', 'l1', 'admin', 'bridge', 'hold'] \
                    and getattr(api.hub.bridge, 'mode', None) == 'validators':
                # TEST ONLY: releases wait while held (a withdraw is then released in a later term, from facts).
                api.hub.bridge.hold = bool(body.get('hold'))
                return self.send(200, {"hold": api.hub.bridge.hold})
            if seg == ['v1', 'l1', 'admin', 'submit-raw']:
                # TEST ONLY: a request as given (e.g. a hand-made bridge deposit), relayed unchanged; its admission.
                c = api.chain_of(body)
                request = bytes.fromhex(str(body['request']))
                pend = c._submit(int.from_bytes(request[72:76], 'little'), request, 'raw')
                reply = pend.reply
                return self.send(200, {"admission": reply and reply['admission'], "position": reply and reply['position'],
                                       "outcome": reply and reply.get('outcome')})
            if seg == ['v1', 'l1', 'admin', 'deprecate']:
                # The operator's emergency switch (docs/keys-and-identity.md): ask the market's
                # validators to start the next term with a scheme deprecated; certified by their identity keys at this
                # term's end. It takes effect at the next term: end this one with the rollover route.
                c = api.chain_of(body)
                schemes = body.get('schemes') or ([body['scheme']] if body.get('scheme') else [])
                if not schemes or any(x not in F.SCHEMES or not (1 << F.SCHEMES[x]) & F.DEPRECABLE for x in schemes):
                    return self.send(400, {"error": "scheme(s): ed25519 and/or falcon"})
                add = c.request_deprecation(sum(1 << F.SCHEMES[x] for x in set(schemes)))
                return self.send(202, {"status": "deprecation requested for the next term", "market": c.key,
                                       "add": add, "then": "POST /v1/l1/admin/rollover"})
            if seg in (['v1', 'l1', 'admin', 'list'], ['v1', 'l1', 'admin', 'retire']):
                # A unified chain's sections (service_unified.SectionFeed; contract 4, 14.7): LIST a new market into
                # the chain {market: the chain, id, symbol, kind spot|futures, words [3] (spot lo, step, lot; futures
                # lo_value, value_per_tick, k), owner?, product?, expiry?}, or RETIRE a Final section {market, id}.
                c = api.chain_of(body)
                if getattr(c, 'sections', None) is None:
                    return self.send(400, {"error": f"{c.key} is not a unified chain"})
                if seg[-1] == 'list':
                    kind = {'futures': 0, 'spot': 1}[str(body.get('kind', 'spot'))]
                    owner = int(body.get('owner', 0xFFFFFFFF))
                    roots = c.term.market.roots if c.term is not None else 0
                    if owner != 0xFFFFFFFF and not 0 <= owner < roots:
                        # The card refuses a credit owner past the roots (contract 19): no opening could carry it.
                        return self.send(400, {"error": f"owner: an account below {roots}, or none"})
                    pend = c.sections.list(int(body['id']), str(body['symbol']).upper(), kind,
                                           [int(w) for w in body['words']], owner,
                                           int(body.get('product', 0)), int(body.get('expiry', 0)))
                else:
                    pend = c.sections.retire(int(body['id']))
                reply = pend.reply if pend is not None else None
                done = reply and reply['admission'] == 0 and (reply.get('outcome') or {}).get('status') == 0
                return self.send(200 if done else 409,
                                 {"admission": reply and reply['admission'], "position": reply and reply['position'],
                                  "outcome": reply and reply.get('outcome')})
            if seg == ['v1', 'l1', 'admin', 'rollover']:
                chains = [api.chain_of(body)] if body.get('market') else api.hub.chains
                for c in chains:
                    c.rollover_wanted.set()
                return self.send(202, {"status": "rollover requested", "markets": [c.key for c in chains]})
        except (KeyError, ValueError) as error:
            if seg[:3] == ['v1','l1','usdc']:
                return self.send(400,dict(error=str(error),code='malformed'))
            return self.send(400, {"error": str(error)})
        except Exception as error:
            if seg[:3] == ['v1','l1','usdc']:
                return self.send(500,dict(error=str(error),code='unavailable'))
            return self.send(500, {"error": str(error)})
        self.send(404, {"error": "not served by the L1 service"})

    def stream(self, q):
        """`book` on connect and on every change, `trade` for every new fill (tensor-view server.rs stream)."""
        api, hub = self.api, self.api.hub
        c = hub.chain(q.get('market') or q.get('instrument')) if ('market' in q or 'instrument' in q) else None
        if ('market' in q or 'instrument' in q) and c is None:
            return self.send(404, {"error": "unknown market"})
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache, no-transform')
        self.send_header('X-Accel-Buffering', 'no')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        last_book, sent = None, {api.signature(c, f) for f in api.fills(c)} if c else set()
        seen = -1
        while True:
            out = ''
            if c:
                book = json.dumps(api.book_event(c))
                if book != last_book:
                    out += f'event: book\ndata: {book}\n\n'
                    last_book = book
                for f in api.fills(c):
                    sig = api.signature(c, f)
                    if sig not in sent:
                        sent.add(sig)
                        out += f'event: trade\ndata: {json.dumps(api.trade_json(c, f))}\n\n'
            if not out:
                out = ': keep-alive\n\n'
            try:
                hub.lock.release()
                try:
                    self.wfile.write(out.encode())
                    self.wfile.flush()
                finally:
                    hub.lock.acquire()
            except OSError:
                return
            seen = hub.version if seen == -1 else seen
            hub.changed.wait_for(lambda: hub.version != seen, timeout=15)
            seen = hub.version


class AdminHandler(Handler):
    """The admin socket: POST /v1/l1/admin/... (rollover; and outside a named profile the TEST routes fake-deposit and
    submit-raw), and every GET route with its full view (public_views.py). Bound to its own local address, which the
    site's proxy and the VM's tunnel do not forward."""
    admin = True


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
