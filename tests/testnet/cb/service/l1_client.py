"""A standalone L1 client, for testing any-client leaders (docs/transactions.md): it sends
signed requests from its own UDP socket straight to a market's leader (TC/api-order/v1, as the gateway does)
and waits for each one's committed reply (TC/api-result/v2) and its range's result certificate (TC/api-cert/v1,
decision 3). It signs nothing for anyone: a request comes signed (--request HEX, --request-file PATH), or, TEST
ONLY, --test-trade builds one with the public recipe session key of an account (genesis.py session_seed), and
--test-grant first grants that session with the account's recipe root key (key cache; root nonce 0, so only a
fresh account: one whose session a 1,024-root bootstrap already granted refuses it, which is fine).
--session-scheme falcon (TEST; docs/keys-and-identity.md): the test session is a Falcon-512 key derived
from the same recipe seed (fixture.falcon_session_key, kept in the key cache), granted by its two KEY parts (sent and
answered first) and a GRANT_KEYED 0x02, and the test trades carry its det512 signatures; the default, ed25519, sends
the same bytes as before. An account a bootstrap granted holds an Ed25519 session 0 already (its Falcon grant at root
nonce 0 is refused and its Falcon trades on session 0 are BAD_SIGNATURE): give it a new session with --test-session 1.

It prints one JSON line: every request's reply (range, row, admission, position, outcome) and whether a valid
certificate came for its range (`certificate`: verified with the term's hot keys and weights, service.py
verify_certificate, and the row not past it), plus every row it received that answers a request it did not
send (`foreignRows`: an open leader sends none). With row proofs (docs/receipts.md;
on when the term directory says the chain runs them, or --row-proofs) an applied row counts only with its proof
(TC/api-proof/v2 batches, or v1 parts) putting it, with the request sent and the row as it came, in the certificate's receipt root
(row_proofs.verify_row): `proof` in each request's report.

  l1_client.py --term-dir STATE/markets/RAMX/terms/00001 --test-grant --test-trade ACCOUNT:NONCE:SIDE:PRICE:QTY
  l1_client.py --leader 127.0.0.1:PORT --request HEX
--term-dir reads the leader's port (run/public-0.json body_port), the chain id the requests sign and the hot keys
(genesis/manifest.json, genesis/authority.bin) of a service term. --clients N sends the requests round robin
from N sockets (N clients, interleaved, so their rows share ranges and reply frames); a row that reaches a
socket for another socket's request is foreign too. A request without an APPLIED reply is sent again after
--resend-after seconds (a copy the leader already placed is refused on its nonce), up to --resends times.
Exit status 0 when every request has a reply (with a valid certificate, when certificates are checked) and no
foreign row came, else 1.

--test-junk N (TEST): first sends N rounds of datagrams a leader must count and drop without failing its term
(junk() below: raw bytes, frames that do not decode, unknown tags, wrong lengths, truncated and oversized requests,
bad batches and repair probes), then the requests, if any. With no request it prints {"junk": datagrams} and exits 0.
--test-drop P (TEST): ignore each reply datagram's first copy with probability P, so replies come by repair.
--test-spam-seconds S (TEST): after its requests, for S seconds send repair probes for every frame of every range it
holds a row of and terminal tokens for the ranges after them, and count what comes back (`spam` in the report):
an open leader must merge the probes and refuse the tokens (docs/runtime.md).
"""
import argparse
import hashlib
import json
from pathlib import Path
import select
import socket
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import service as S  # noqa: E402
import genesis as G  # noqa: E402
import fixture as F  # noqa: E402  (traffic/fixture.py, on service's path)
import row_proofs as RP  # noqa: E402


def test_session(account, scheme='ed25519', falcon=None, key_cache=None, session=G.SESSION):
    """TEST: the account's recipe key of session `session` (default 0, genesis.py session_seed) of `scheme`; a Falcon
    one is derived from the same seed (fixture.falcon_session_key) and kept in the key cache."""
    return F.session_key(scheme, G.session_seed(account, session), session, falcon, key_cache)


def test_trade(spec, market, chain, key=None, session=G.SESSION):
    """TEST: a limit order signed with the account's public recipe session key (`key`: a test_session)."""
    account, nonce, side, price, qty = (int(x) for x in spec.split(':'))
    signed = S.trade_signed(market, chain, account, session, nonce, F.OP_LIMIT, side, price, qty, 0)
    return account, F.finish(signed, (key or test_session(account, session=session)).sign(signed))


def test_grant(account, market, chain, key_cache, falcon, key=None, session=G.SESSION):
    """TEST: session `session` of an account at that root nonce (0: a fresh account), signed with its recipe root key
    from the key cache: the requests in order (one GRANT; a Falcon session's two KEY parts, then its GRANT_KEYED)."""
    path = key_cache / f'root-{account:05}.key'
    private = path.read_bytes() if path.exists() else F.root_key(falcon, account, G.NAMESPACE)[0]  # the recipe
    return F.session_grant(chain, account, session, key or test_session(account, session=session),
                           lambda m: falcon.sign(private, m), market)


def rows_of(data):
    """(range, row, identity, admission, position, outcome) of each row of a compact reply datagram."""
    if len(data) < S.FRAME_HEADER + S.COMPACT_HEADER or data[S.FRAME_HEADER:S.FRAME_HEADER + 16] != S.COMPACT_REPLY_TAG:
        return []
    p = data[S.FRAME_HEADER:]
    k, first, count, _ = struct.unpack_from('<IIII', p, 16)
    if not count or len(p) != S.COMPACT_HEADER + count * S.COMPACT_ROW:
        return []
    out = []
    for i in range(count):
        row = p[S.COMPACT_HEADER + i * S.COMPACT_ROW:S.COMPACT_HEADER + (i + 1) * S.COMPACT_ROW]
        out.append((k, first + i, row[:32], row[40], struct.unpack_from('<Q', row, 32)[0], S.chain_outcome(row), row))
    return out


def junk(rng, signed):
    """TEST: one round of malformed client datagrams (docs/runtime.md). `signed`: a
    real signed request to cut short."""
    ident = rng.randbytes(32)

    def order(body, length=None):
        return S.frame(S.SUBMIT_TAG + struct.pack('<IIII', 0, 0, 0, len(body) if length is None else length) + body,
                       hashlib.sha256(body).digest())
    out = [rng.randbytes(n) for n in (1, 8, 64, 600, 1200, 1472)]                       # not a transport frame
    out.append(S.frame(rng.randbytes(100), ident))                                       # unknown tag
    out.append(S.frame(rng.randbytes(1300), ident))                                      # past one fragment
    good = order(rng.randbytes(40))
    out.append(good[:-10])                                                               # frame cut short
    out.append(good[:90] + struct.pack('<I', 7) + good[94:])                             # fragment total wrong
    out.append(order(rng.randbytes(40), 41))                                             # wrong request length
    out.append(order(b''))                                                               # empty request
    out.append(order(rng.randbytes(20)))                                                 # truncated request
    out.append(order(signed[:len(signed) - 10]))                                         # a real one cut short
    out.append(order(signed + rng.randbytes(16)))                                        # a real one, extra bytes
    out.append(order(rng.randbytes(1000)))                                               # oversized request
    out.append(S.frame(b'TC/api-batch/v1\0' + struct.pack('<IIII', 0, 0, 0, 0), ident))  # empty batch
    out.append(S.frame(b'TC/api-batch/v1\0' + struct.pack('<IIII', 0, 3 << 16, 0, 0) + rng.randbytes(50), ident))
    out.append(S.repair_probe(0xffffffff, rng.getrandbits(32), rng.getrandbits(32), 0, ident))  # nonsense probe
    out.append(S.repair_probe(1, 0, 0, 1, ident))                                        # a terminal token, false
    out.append(S.frame(S.REPAIR_TAG + b'\0' * 3, ident))                                 # probe cut short
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--leader', help='HOST:PORT of the leader API socket')
    ap.add_argument('--term-dir', type=Path, help="a service term's directory (leader port, chain id, hot keys)")
    ap.add_argument('--chain', help='hex: the chain id requests sign (default: the term manifest chain_id)')
    ap.add_argument('--market', type=int, help='market id for --test-trade (default: the manifest market)')
    ap.add_argument('--request', action='append', default=[], help='a signed request, hex')
    ap.add_argument('--request-file', action='append', default=[], type=Path, help='a signed request, raw bytes')
    ap.add_argument('--test-trade', action='append', default=[], metavar='ACCOUNT:NONCE:SIDE:PRICE:QTY',
                    help='TEST ONLY: a limit order signed with the recipe session key')
    ap.add_argument('--test-grant', action='store_true',
                    help="TEST ONLY: first grant each --test-trade account's session 0 with its recipe root key")
    ap.add_argument('--key-cache', type=Path, help='root keys for --test-grant and Falcon session keys (default: the '
                    "state key-cache, when --term-dir's state has one)")
    ap.add_argument('--test-session', type=int, default=G.SESSION, metavar='N',
                    help='TEST: the session id (= the root nonce of its --test-grant) of --test-trade (default 0; a '
                         'bootstrapped account has session 0 already, so a new session of it is 1)')
    ap.add_argument('--session-scheme', choices=sorted(F.SCHEMES), default='ed25519',
                    help='TEST: the --test-trade session\'s scheme (falcon: KEY parts + GRANT_KEYED, det512 trades)')
    ap.add_argument('--no-certificates', action='store_true', help='do not check result certificates')
    ap.add_argument('--row-proofs', action=argparse.BooleanOptionalAction, default=None,
                    help="require a row proof for every applied row (default: when --term-dir's term has the file "
                         "row-proofs, which service.py writes for a chain that runs them)")
    ap.add_argument('--bind', default='127.0.0.1:0', help='this client socket, HOST:PORT (port 0: any)')
    ap.add_argument('--clients', type=int, default=1, help='sockets (clients) to send from, round robin')
    ap.add_argument('--timeout', type=float, default=10.0)
    ap.add_argument('--resend-after', type=float, default=1.0)
    ap.add_argument('--resends', type=int, default=3)
    ap.add_argument('--linger', type=float, default=0.5, help='seconds to keep listening after the last reply')
    ap.add_argument('--test-junk', type=int, default=0, metavar='N', help='TEST: N rounds of malformed datagrams first')
    ap.add_argument('--test-drop', type=float, default=0.0, metavar='P', help="TEST: drop reply datagrams' first copies")
    ap.add_argument('--test-spam-seconds', type=float, default=0.0, metavar='S',
                    help='TEST: S seconds of repair probes and early terminal tokens after the requests')
    ap.add_argument('--test-spam-ready', type=Path, help='TEST: a file touched when the spam starts')
    args = ap.parse_args()

    leader, chain, market, manifest = None, None, args.market, None
    if args.term_dir:
        leader = ('127.0.0.1', json.loads((args.term_dir / 'run/public-0.json').read_text())['body_port'])
        manifest = json.loads((args.term_dir / 'genesis/manifest.json').read_text())
        chain = bytes.fromhex(manifest.get(S.CHAIN_ID_FIELD) or manifest['genesis'])
        market = market or manifest['market']
    if args.leader:
        host, _, port = args.leader.rpartition(':')
        leader = (host, int(port))
    if args.chain:
        chain = bytes.fromhex(args.chain)
    if leader is None:
        ap.error('--leader or --term-dir')
    falcon = None
    keys = weights = None
    if manifest is not None and not args.no_certificates:
        falcon = F.Falcon(G.falcon_path())
        keys, weights = S.certificate_keys((args.term_dir / 'genesis/authority.bin').read_bytes(),
                                           manifest.get('accounts') or len(manifest['collateral']),
                                           bytes.fromhex(manifest['genesis']), falcon)

    # The chain's kind, as the gateway proves its rows (service.py: a unified chain is a spot one too): a unified
    # chain's TRADE/CASH/IMPORT/deposit rows bind their section position and its v2 rows are the engine's events
    # (row_proofs.proven_leaf); without it every such proof was refused here (spot worm card run 3, 16 December).
    unified = bool(manifest and manifest.get('unified'))
    spot = unified or bool(manifest and manifest.get('spot'))

    proofs_required = args.row_proofs if args.row_proofs is not None else bool(
        args.term_dir and (args.term_dir / 'row-proofs').exists())
    if proofs_required and keys is None:
        ap.error('row proofs are checked against certificates (--term-dir, without --no-certificates)')

    host, _, port = args.bind.rpartition(':')
    socks = []
    for n in range(max(1, args.clients)):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((host, int(port) + n if int(port) else 0))
        socks.append(sock)

    # Requests in order, each with the socket it leaves from: given ones, then test trades round robin.
    plain = [bytes.fromhex(h) for h in args.request] + [p.read_bytes() for p in args.request_file]
    trades = []
    key_cache = args.key_cache or (args.term_dir.parents[3] / 'key-cache' if args.term_dir else None)
    session_keys = {}
    if args.test_trade:
        if chain is None or market is None:
            ap.error('--test-trade needs --chain and --market (or --term-dir)')
        if args.session_scheme != 'ed25519':
            falcon = falcon or F.Falcon(G.falcon_path())
        for spec in args.test_trade:
            account = int(spec.split(':')[0])
            if account not in session_keys:
                session_keys[account] = test_session(account, args.session_scheme, falcon,
                                                     key_cache if key_cache and key_cache.is_dir() else None,
                                                     args.test_session)
            trades.append(test_trade(spec, market, chain, session_keys[account], args.test_session))
    order = [(r, n % len(socks)) for n, r in enumerate(plain + [r for _, r in trades])]
    grants, key_parts = [], []
    if args.test_grant and trades:
        if key_cache is None:
            ap.error('--test-grant needs --key-cache (or --term-dir)')
        falcon = falcon or F.Falcon(G.falcon_path())
        at = {}
        for n, (account, _) in enumerate(trades):
            at.setdefault(account, (len(plain) + n) % len(socks))
        for a, s in at.items():
            *parts, grant = test_grant(a, market, chain, key_cache, falcon, session_keys[a], args.test_session)
            key_parts += [(r, s) for r in parts]
            grants.append((grant, s))
    if args.test_junk:
        import random
        rng = random.Random(7)
        if chain is None or market is None:
            ap.error('--test-junk needs --chain and --market (or --term-dir)')
        signed = test_trade(f'{G.ACCOUNTS - 1}:{1 << 40}:0:1:1', market, chain)[1]
        sent_junk = 0
        for _ in range(args.test_junk):
            for datagram in junk(rng, signed):
                socks[0].sendto(datagram, leader)
                sent_junk += 1
            time.sleep(0.01)
        if not order:
            print(json.dumps(dict(junk=sent_junk)))
            return 0
    if not order:
        ap.error('no request')

    owner = {hashlib.sha256(r).digest(): s for r, s in key_parts + grants + order}
    body = {hashlib.sha256(r).digest(): r for r, _ in key_parts + grants + order}
    replies, certs, foreign, datagrams = {}, {}, [], 0
    parts = {}     # (socket, range, row) -> row_proofs.Parts
    resent_refused = set()   # requests whose resent copy was refused as already placed (the first reply was lost)
    sent = {identity: (0.0, 0) for identity in body}

    def send(identity):
        _, datagram = S.submission(body[identity])
        socks[owner[identity]].sendto(datagram, leader)
        sent[identity] = (time.monotonic(), sent[identity][1] + 1)

    held = {}      # (socket, range) -> (row, identity) of a row of ours: the proof a repair probe names
    widths = {}    # range -> width, from reply headers

    def proof_of(identity):
        """The row's proof against its certificate: dict(valid, ...), or None while either is missing."""
        reply = replies.get(identity)
        cert = certs.get((owner[identity], reply['range'])) if reply else None
        got = parts.get((owner[identity], reply['range'], reply['row'])) if reply else None
        proof = got.proof() if got else None
        if not cert or 'refused' in cert or proof is None:
            return None
        ok, why = RP.verify_row(body[identity], reply['raw'], proof, bytes.fromhex(cert['receiptRoot']), spot, unified)
        return dict(valid=True, leaf=proof['leaf'], leaves=proof['leaves'], fills=proof['fills']) if ok else \
            dict(valid=False, reason=why)

    def complete(identity, applied_only):
        reply = replies.get(identity)
        if reply is None or (applied_only and reply['admission'] != 0):
            return False
        cert = certs.get((owner[identity], reply['range']))
        if keys is None or reply['admission'] != 0:
            return True
        return bool(cert and 'refused' not in cert) and (not proofs_required or proof_of(identity) is not None)

    def repair(phase, applied_only):
        """Ask again (TC/api-repair/v1, from each socket for its own requests) for every range from the first one
        holding a row of that socket's through two past the last: an open leader answers with the certificate and
        the asker's rows only, naming a proof row up to 255 ranges back (core_b_external_api_source.cuh)."""
        for at in {owner[i] for i in phase if not complete(i, applied_only)}:
            mine = sorted(k for s, k in held if s == at)
            if not mine:
                continue
            for k in range(mine[0], mine[-1] + 3):
                back = next((d for d in range(0, min(k, 255) + 1) if (at, k - d) in held), None)
                if back is None:
                    continue
                row, identity = held[(at, k - back)]
                frames = (widths.get(k, 1) + S.REPLY_ROWS - 1) // S.REPLY_ROWS
                for word in range(0, frames, 32):
                    socks[at].sendto(S.repair_probe(k, word | row << 10 | back << 24, 0xffffffff, 0, identity), leader)

    def exchange(phase, applied_only):
        nonlocal datagrams
        for identity in phase:
            send(identity)
        deadline, last, asked = time.monotonic() + args.timeout, None, time.monotonic()
        while time.monotonic() < deadline:
            if last is not None and all(complete(i, applied_only) for i in phase) and \
                    time.monotonic() - last > args.linger:
                return
            ready, _, _ = select.select(socks, [], [], 0.05)
            for sock in ready:
                data, _ = sock.recvfrom(65535)
                at = socks.index(sock)
                if args.test_drop and data not in dropped and drop_rng.random() < args.test_drop:
                    dropped.add(data)
                    continue
                if data[S.FRAME_HEADER:S.FRAME_HEADER + 16] == S.CERT_TAG:
                    payload = data[S.FRAME_HEADER:]
                    k = struct.unpack_from('<I', payload, 16)[0] if len(payload) >= 20 else None
                    if keys is None:
                        continue
                    cert, reason = S.verify_certificate(payload, market, chain, bytes.fromhex(manifest['genesis']),
                                                        keys, weights)
                    if cert is not None or (at, k) not in certs:
                        certs[(at, k)] = cert or dict(refused=reason)
                        last = time.monotonic()
                    continue
                if data[S.FRAME_HEADER:S.FRAME_HEADER + 16] in RP.PROOF_TAGS:
                    for k, row, p in (RP.parse_any(data[S.FRAME_HEADER:]) or []) if proofs_required else []:
                        parts.setdefault((at, k, row), RP.Parts()).add(p)
                        last = time.monotonic()
                    continue
                rows = rows_of(data)
                datagrams += bool(rows)
                if rows:
                    widths[rows[0][0]] = struct.unpack_from('<I', data, S.FRAME_HEADER + 28)[0] or widths.get(rows[0][0], 1)
                for k, row, identity, admission, position, outcome, raw in rows:
                    entry = dict(range=k, row=row, admission=admission,
                                 position=position if admission == 0 else None, outcome=outcome, raw=raw)
                    if identity not in body or owner[identity] != at:
                        foreign.append(dict(entry, identity=identity.hex(), at=at))
                        continue
                    held.setdefault((at, k), (row, identity))
                    if sent[identity][1] > 1 and admission in (S.RETRY, S.ALREADY_EXECUTED):
                        resent_refused.add(identity)
                        continue   # a resent copy of a placed request: its own row is earlier (repaired below)
                    if identity not in replies or (replies[identity]['admission'] != 0 and admission == 0):
                        replies[identity] = entry
                        last = time.monotonic()
            now = time.monotonic()
            for identity in phase:
                at, attempts = sent[identity]
                if identity not in replies and now - at > args.resend_after and attempts <= args.resends:
                    send(identity)
            if now - asked > args.resend_after and not all(complete(i, applied_only) for i in phase):
                repair(phase, applied_only)
                asked = now

    import random
    drop_rng, dropped = random.Random(11), set()
    if key_parts:     # a Falcon session's KEY parts: both pending before its GRANT_KEYED is admitted
        exchange([hashlib.sha256(r).digest() for r, _ in key_parts], False)
    if grants:
        exchange([hashlib.sha256(r).digest() for r, _ in grants], False)
    exchange([hashlib.sha256(r).digest() for r, _ in order], True)

    spam = None
    if args.test_spam_seconds:
        spam = dict(probes=0, tokens=0, received_datagrams=0, received_bytes=0)
        until = time.monotonic() + args.test_spam_seconds
        if args.test_spam_ready:
            args.test_spam_ready.touch()
        while time.monotonic() < until:
            for (at, k), (row, identity) in list(held.items()):
                socks[at].sendto(S.repair_probe(k, row << 10, 0xffffffff, 0, identity), leader)
                spam['probes'] += 1
                for later in range(k + 1, k + 9):    # terminal tokens: the end of repairs, early, for any end
                    socks[at].sendto(S.repair_probe(later, (later - 1 - k) << 24, 0, later, identity), leader)
                    spam['tokens'] += 1
            ready, _, _ = select.select(socks, [], [], 0.002)
            for sock in ready:
                while True:
                    try:
                        data = sock.recv(65535, socket.MSG_DONTWAIT)
                    except BlockingIOError:
                        break
                    spam['received_datagrams'] += 1
                    spam['received_bytes'] += len(data)

    opened_at = (manifest or {}).get('executed') or 0

    def certificate(identity):
        reply = replies.get(identity)
        if keys is None or reply is None:
            return None
        cert = certs.get((owner[identity], reply['range']))
        if cert is None:
            return dict(valid=False, reason='none came')
        if 'refused' in cert:
            return dict(valid=False, reason=cert['refused'])
        if reply['position'] is not None and reply['position'] - opened_at > cert['position']:
            return dict(valid=False, reason='row past its certificate')
        return dict(valid=True, position=cert['position'], signers=cert['signers'])

    report = dict(clients=['%s:%d' % s.getsockname() for s in socks], leader='%s:%d' % leader, datagrams=datagrams,
                  sessionScheme=args.session_scheme,
                  keyParts=[dict(identity=hashlib.sha256(r).hexdigest(), client=s,
                                 reply=replies.get(hashlib.sha256(r).digest())) for r, s in key_parts],
                  grants=[dict(identity=hashlib.sha256(r).hexdigest(), client=s,
                               reply=replies.get(hashlib.sha256(r).digest())) for r, s in grants],
                  requests=[dict(identity=i.hex(), client=owner[i], sent=sent[i][1], reply=replies.get(i),
                                 certificate=certificate(i), resentRefused=i in resent_refused,
                                 proof=(proof_of(i) or dict(valid=False, reason='none came'))
                                 if proofs_required and replies.get(i) and replies[i]['admission'] == 0 else None)
                            for i in (hashlib.sha256(r).digest() for r, _ in order)],
                  certificatesChecked=keys is not None, rowProofsChecked=proofs_required, foreignRows=foreign,
                  spam=spam, dropped=len(dropped))
    for q in report['requests'] + report['grants'] + report['keyParts']:
        if q['reply']:
            q['reply'] = {k: v for k, v in q['reply'].items() if k != 'raw'}
    for q in foreign:
        q.pop('raw', None)
    print(json.dumps(report))
    ok = all(q['reply'] for q in report['requests']) and not foreign and (
        keys is None or all(q['certificate'] and q['certificate']['valid'] for q in report['requests'])) and (
        not proofs_required or all(q['proof'] is None or q['proof']['valid'] for q in report['requests']))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
