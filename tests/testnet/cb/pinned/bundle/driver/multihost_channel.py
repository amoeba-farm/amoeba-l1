"""The control channel and the endpoint's link (multihost.py re-exports these; docs/runtime.md).

Datagrams under the deployment's control key (pack, unpack), sessions acknowledged and resent in order, files in
chunks (Session, Channel); and the endpoint's side of a run: FileLink (one host, the run directory) and Link (through
the hub).
"""
import collections
import contextlib
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import select
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import zlib


MAGIC = b'L1MH'


TAG = 16                     # truncated HMAC-SHA256 bytes


CHUNK = 1100                 # file bytes a datagram (with its header well under one Ethernet frame)


WINDOW = 256                 # unacknowledged datagrams a session keeps in flight


RESEND_S = (0.05, 1.0)       # first resend, longest resend interval


PING_S = 0.5


# ---------------------------------------------------------------- the channel


def pack(key, header, payload=b''):
    head = json.dumps(header, separators=(',', ':')).encode()
    body = struct.pack('<H', len(head)) + head + bytes(payload)
    return MAGIC + hmac.new(key, body, hashlib.sha256).digest()[:TAG] + body


def unpack(key, data):
    if len(data) < len(MAGIC) + TAG + 2 or data[:4] != MAGIC:
        return None
    tag, body = data[4:4 + TAG], data[4 + TAG:]
    if not hmac.compare_digest(tag, hmac.new(key, body, hashlib.sha256).digest()[:TAG]):
        return None
    n, = struct.unpack_from('<H', body)
    try:
        header = json.loads(body[2:2 + n])
    except ValueError:
        return None
    return header if isinstance(header, dict) else None, body[2 + n:]


class Session:
    """One authenticated conversation: reliable, ordered messages both ways."""

    def __init__(self, sid, member, address):
        self.sid, self.member, self.address = sid, member, address
        self.out_seq = 0
        self.queue = collections.deque()        # (seq, datagram) not yet sent
        self.flight = {}                        # seq -> [datagram, sent_at, interval]
        self.in_next = 1
        self.held = {}                          # out-of-order arrivals
        self.heard = time.monotonic()
        self.files = {}                         # incoming: file id -> state
        self.closed = False
        self.idle = threading.Condition()


class Channel:
    """The control channel's transport: a UDP socket, sessions, resends. `server` accepts joins (the hub); a client
    (agent, endpoint, launcher) has one session with the server. on_message(session, header, payload) gets every
    message once, in order; on_file(session, meta, path) every completed file."""

    def __init__(self, key, bind=('0.0.0.0', 0), server=False, on_message=None, on_file=None, on_join=None,
                 lost_after_s=10.0, spool=None):
        self.key, self.server = key, server
        self.on_message, self.on_file, self.on_join = on_message, on_file, on_join
        self.lost_after_s = lost_after_s
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
        self.sock.bind(bind)
        self.lock = threading.RLock()
        self.sessions = {}                      # sid -> Session
        self.by_member = {}                     # member -> Session (current)
        self.boot = secrets.token_bytes(32)     # the server's challenges
        self.used = set()                       # (member, client nonce) already joined here
        self.spool = Path(spool or tempfile.mkdtemp(prefix='l1mh-spool-'))
        self.spool.mkdir(parents=True, exist_ok=True)
        self.stopping = False
        self.client = None                      # client: dict(member, server address, nonce, session)
        self.joined = threading.Event()
        self.threads = [threading.Thread(target=self._receive, daemon=True, name='l1mh-rx'),
                        threading.Thread(target=self._tick, daemon=True, name='l1mh-tick')]
        for t in self.threads:
            t.start()

    # -- sending

    def _raw(self, header, payload, address):
        try:
            self.sock.sendto(pack(self.key, header, payload), address)
        except OSError:
            pass

    def send(self, session, kind, payload=b'', **fields):
        """Queue a reliable message on a session; returns its sequence number. A message too big for one datagram
        (a launch's environment) goes as a file the receiver delivers as that message."""
        if kind not in ('file', 'chunk') and len(json.dumps(fields)) + len(payload) > CHUNK:
            head = json.dumps(dict(fields, t=kind)).encode()
            return self._send_bytes(session, struct.pack('<I', len(head)) + head + bytes(payload), dict(_message=True))
        with self.lock:
            if session.closed:
                return None
            session.out_seq += 1
            header = dict(fields, k=session.sid, q=session.out_seq, t=kind)
            session.queue.append((session.out_seq, pack(self.key, header, payload)))
            self._pump(session)
            return session.out_seq

    def send_file(self, session, path, **meta):
        """A file in chunks (reliable, in order); the receiver gets it whole, its sha256 checked."""
        return self._send_bytes(session, Path(path).read_bytes(), meta)

    def send_data(self, session, data, **meta):
        """Bytes delivered as a file (send_file's rule) with `meta`."""
        return self._send_bytes(session, bytes(data), meta)

    def _send_bytes(self, session, data, meta):
        # zlib (level 1) when it saves a tenth: a term's genesis at 100,000 accounts is mostly unopened (zero) roots.
        if len(data) >= 4096:
            packed = zlib.compress(data, 1)
            if len(packed) < len(data) * 0.9:
                data, meta = packed, dict(meta, _z=1)
        fid = secrets.token_hex(8)
        count = (len(data) + CHUNK - 1) // CHUNK
        self.send(session, 'file', f=fid, n=count, size=len(data), sha=hashlib.sha256(data).hexdigest(), meta=meta)
        for i in range(count):
            self.send(session, 'chunk', data[i * CHUNK:(i + 1) * CHUNK], f=fid, i=i)
        return fid

    def flush(self, session, timeout=None):
        """Wait until everything sent on the session is acknowledged (False: closed or timed out)."""
        end = None if timeout is None else time.monotonic() + timeout
        with session.idle:
            while (session.queue or session.flight) and not session.closed:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                session.idle.wait(0.05 if left is None else min(0.05, left))
        return not session.closed

    def _pump(self, session):
        now = time.monotonic()
        while session.queue and len(session.flight) < WINDOW:
            seq, datagram = session.queue.popleft()
            session.flight[seq] = [datagram, now, RESEND_S[0]]
            try:
                self.sock.sendto(datagram, session.address)
            except OSError:
                pass

    # -- receiving

    def _receive(self):
        while not self.stopping:
            try:
                r, _, _ = select.select([self.sock], [], [], 0.2)
                if not r:
                    continue
                data, address = self.sock.recvfrom(65536)
            except OSError:
                if self.stopping:
                    return
                continue
            got = unpack(self.key, data)
            if got is None or got[0] is None:
                continue
            header, payload = got
            try:
                self._handle(header, payload, address)
            except Exception as error:  # a malformed (but authenticated) message must not stop the channel
                import traceback
                print(json.dumps(dict(l1mh='bad-message', kind=header.get('t'), why=repr(error)[:200],
                                      at=traceback.format_exc().splitlines()[-3:])), file=sys.stderr, flush=True)

    def _handle(self, header, payload, address):
        kind = header.get('t')
        if self.server and kind == 'hello':
            member, cn = str(header['m']), str(header['cn'])
            hn = hmac.new(self.boot, f'{member}|{cn}'.encode(), hashlib.sha256).hexdigest()[:32]
            self._raw(dict(t='challenge', m=member, cn=cn, hn=hn), b'', address)
            return
        if self.server and kind == 'join':
            member, cn, hn = str(header['m']), str(header['cn']), str(header['hn'])
            want = hmac.new(self.boot, f'{member}|{cn}'.encode(), hashlib.sha256).hexdigest()[:32]
            if not hmac.compare_digest(hn, want):
                return
            sid = hashlib.sha256(f'{member}|{cn}|{hn}'.encode()).hexdigest()[:24]
            with self.lock:
                session = self.sessions.get(sid)
                if session is None:
                    if (member, cn) in self.used:
                        return                      # a replayed join of an old session
                    self.used.add((member, cn))
                    old = self.by_member.get(member)
                    if old is not None:
                        self._close(old)
                    session = self.sessions[sid] = Session(sid, member, address)
                    self.by_member[member] = session
                    fresh = True
                else:
                    fresh = False
                session.address, session.heard = address, time.monotonic()
            self._raw(dict(t='welcome', k=sid), b'', address)
            if fresh and self.on_join:
                self.on_join(session)
            return
        if not self.server and self.client is not None:
            c = self.client
            if kind == 'challenge' and header.get('m') == c['member'] and header.get('cn') == c['nonce']:
                c['hn'] = header['hn']
                self._raw(dict(t='join', m=c['member'], cn=c['nonce'], hn=c['hn']), b'', c['server'])
                return
            if kind == 'welcome' and c.get('hn') and header.get('k') == hashlib.sha256(
                    f'{c["member"]}|{c["nonce"]}|{c["hn"]}'.encode()).hexdigest()[:24]:
                with self.lock:
                    if c.get('session') is None:
                        c['session'] = self.sessions[header['k']] = Session(header['k'], 'hub', c['server'])
                self.joined.set()
                return
        session = self.sessions.get(header.get('k'))
        if session is None or session.closed:
            return
        with self.lock:
            session.heard = time.monotonic()
            if self.server:
                session.address = address       # follow the client's NAT mapping
        if kind == 'ack':
            with self.lock:
                for seq in header.get('a', ()):
                    session.flight.pop(seq, None)
                self._pump(session)
                empty = not session.queue and not session.flight
            if empty:
                with session.idle:
                    session.idle.notify_all()
            return
        if kind == 'ping':
            return
        seq = header.get('q')
        if not isinstance(seq, int):
            return
        self._raw(dict(t='ack', k=session.sid, a=[seq]), b'', session.address)
        deliver = []
        with self.lock:
            if seq < session.in_next or seq in session.held:
                return
            session.held[seq] = (header, payload)
            while session.in_next in session.held:
                deliver.append(session.held.pop(session.in_next))
                session.in_next += 1
        for h, p in deliver:
            self._deliver(session, h, p)

    def _deliver(self, session, header, payload):
        kind = header['t']
        if kind == 'file':
            fd, name = tempfile.mkstemp(dir=self.spool, prefix='in-')
            session.files[header['f']] = dict(header=header, out=os.fdopen(fd, 'wb'), path=Path(name),
                                              hash=hashlib.sha256(), got=0)
            if header['n'] == 0:
                self._file_done(session, header['f'])
            return
        if kind == 'chunk':
            state = session.files.get(header['f'])
            if state is None or header['i'] != state['got']:
                return
            state['out'].write(payload)
            state['hash'].update(payload)
            state['got'] += 1
            if state['got'] == state['header']['n']:
                self._file_done(session, header['f'])
            return
        if self.on_message:
            self.on_message(session, header, payload)

    def _file_done(self, session, fid):
        state = session.files.pop(fid)
        state['out'].close()
        h = state['header']
        meta = h.get('meta') or {}
        if meta.get('_z') and state['hash'].hexdigest() == h['sha']:
            try:
                raw = zlib.decompress(state['path'].read_bytes())
            except zlib.error:
                raw = None
            if raw is None:
                state['path'].unlink(missing_ok=True)
                return
            state['path'].write_bytes(raw)
            h = dict(h, size=len(raw), sha=hashlib.sha256(raw).hexdigest())
            state['hash'] = None
        if meta.get('_message') and (state['hash'] is None or state['hash'].hexdigest() == h['sha']):
            raw = state['path'].read_bytes()
            state['path'].unlink(missing_ok=True)
            n, = struct.unpack_from('<I', raw)
            if self.on_message:
                self.on_message(session, dict(json.loads(raw[4:4 + n]), k=session.sid), raw[4 + n:])
            return
        if (state['hash'] is not None and state['hash'].hexdigest() != h['sha']) or \
                state['path'].stat().st_size != h['size']:
            state['path'].unlink(missing_ok=True)
            print(json.dumps(dict(l1mh='file-damaged', member=session.member, meta=h.get('meta'))), file=sys.stderr,
                  flush=True)
            return
        try:
            if self.on_file:
                self.on_file(session, dict({k: v for k, v in meta.items() if k != '_z'}, sha256=h['sha'],
                                           size=h['size']), state['path'])
        finally:
            state['path'].unlink(missing_ok=True)

    # -- time

    def _tick(self):
        last_ping = 0.0
        while not self.stopping:
            time.sleep(0.01)
            now = time.monotonic()
            c = self.client
            if c is not None and c.get('session') is None and now - c.get('asked', 0) > 0.2:
                c['asked'] = now
                if c.get('hn'):
                    self._raw(dict(t='join', m=c['member'], cn=c['nonce'], hn=c['hn']), b'', c['server'])
                else:
                    self._raw(dict(t='hello', m=c['member'], cn=c['nonce']), b'', c['server'])
            with self.lock:
                sessions = [s for s in self.sessions.values() if not s.closed]
                for s in sessions:
                    for seq, slot in list(s.flight.items()):
                        if now - slot[1] >= slot[2]:
                            slot[1], slot[2] = now, min(slot[2] * 2, RESEND_S[1])
                            try:
                                self.sock.sendto(slot[0], s.address)
                            except OSError:
                                pass
            if now - last_ping >= PING_S:
                last_ping = now
                for s in sessions:
                    self._raw(dict(t='ping', k=s.sid), b'', s.address)

    def lost(self, session):
        """A member silent for the roster's lost_after_s (no ping, no message) is lost: the multihost counterpart of
        an endpoint process that exited (the launcher's poll()), for a machine that went away with its processes."""
        return session.closed or time.monotonic() - session.heard > self.lost_after_s

    def _close(self, session):
        session.closed = True
        with session.idle:
            session.idle.notify_all()
        self.sessions.pop(session.sid, None)
        if self.by_member.get(session.member) is session:
            self.by_member.pop(session.member, None)

    def connect(self, server, member, timeout=None):
        """Client: join the server as `member`; returns the session."""
        self.client = dict(member=member, server=server, nonce=secrets.token_hex(12))
        if not self.joined.wait(timeout):
            raise TimeoutError(f'no answer from the hub at {server[0]}:{server[1]}')
        return self.client['session']

    def close(self):
        self.stopping = True
        try:
            self.sock.close()
        except OSError:
            pass
        shutil.rmtree(self.spool, ignore_errors=True)


# ---------------------------------------------------------------- the endpoint's link


class FileLink:
    """One host, one run directory: the files as they always were (the default, no roster)."""
    multihost = False

    def __init__(self, directory, role):
        self.directory, self.role = Path(directory), role

    def publish_identity(self, record):
        from cb_term_bridge_process_gpu import atomic_json
        atomic_json(self.directory / f'public-{self.role}.json', record)

    def identities(self, deadline):
        from cb_term_bridge_process_gpu import wait_files
        wait_files(self.directory, 'public-*.json', 5, deadline)
        return [json.loads((self.directory / f'public-{i}.json').read_text()) for i in range(5)]

    def ready(self, deadline):
        from cb_term_bridge_process_gpu import wait_files
        (self.directory / f'ready-{self.role}').touch()
        wait_files(self.directory, 'ready-*', 5, deadline)

    def done(self):
        (self.directory / f'done-{self.role}').touch()

    def all_done(self):
        return len(list(self.directory.glob('done-*'))) == 5


class Link:
    """An endpoint's half of the control channel (with a roster): the signals the run directory carried, as messages
    through the hub. Thread-safe; the ordering loop only reads flags it sets."""
    multihost = True

    def __init__(self, roster, role, run):
        self.roster, self.role, self.run = roster, role, run
        self.host = roster.endpoints[role]['host']
        self.lock = threading.Condition()
        self.roster_records = None
        self.go = self.everyone_done = self.terminal_asked = False
        self.end_text = None          # the gateway's end-position ("close" or a number)
        self.chain = None             # the leader's end {position, ranges}
        self.edge = None
        self.seal_reply = None
        self.channel = Channel(roster.key(), (roster.bind(self.host), 0), on_message=self._message,
                               lost_after_s=roster.lost_after_s)
        self.session = self.channel.connect(roster.hub_address(self.host), f'endpoint-{role}@{run}', timeout=60)

    def _message(self, session, header, payload):
        kind = header['t']
        with self.lock:
            if kind == 'roster':
                self.roster_records = header['records']
            elif kind == 'go':
                self.go = True
            elif kind == 'all-done':
                self.everyone_done = True
            elif kind == 'end-position':
                self.end_text = header['text']
            elif kind == 'end-chain':
                self.chain = header['chain']
            elif kind == 'terminal':
                self.terminal_asked = True
            elif kind == 'edge-terminal':
                self.edge = header['prefix']
            elif kind == 'seal-granted':
                self.seal_reply = header
            self.lock.notify_all()

    def _send(self, kind, **fields):
        self.channel.send(self.session, kind, run=self.run, role=self.role, **fields)

    def _wait(self, test, deadline, what):
        with self.lock:
            while not test():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RuntimeError(f'timed out waiting for {what}')
                if self.channel.lost(self.session):
                    raise RuntimeError(f'lost the hub waiting for {what}')
                self.lock.wait(min(left, 0.05))

    def publish_identity(self, record):
        self._send('identity', record=record)

    def identities(self, deadline):
        self._wait(lambda: self.roster_records is not None, deadline, 'the roster')
        return self.roster_records

    def ready(self, deadline):
        self._send('ready')
        self._wait(lambda: self.go, deadline, 'every endpoint ready')

    def done(self):
        self._send('done')

    def all_done(self):
        return self.everyone_done

    # the term's end (service mode)
    def end_asked(self):
        return self.end_text

    def publish_chain(self, chain):
        self.chain = dict(chain)
        self._send('end-chain', chain=chain)

    def leader_chain(self):
        return self.chain

    def terminal(self):
        return self.terminal_asked

    def publish_edge(self, prefix):
        self.edge = list(prefix)
        self._send('edge-terminal', prefix=prefix)

    def edge_prefix(self):
        return self.edge

    @contextlib.contextmanager
    def seal(self):
        """The handover lock of next-validators.json, held at the hub (the gateway's flock) from reading the set to
        this driver's end statement being in the run directory. Yields (set text or None, write(statement dict))."""
        with self.lock:
            self.seal_reply = None
        self._send('seal-acquire')
        self._wait(lambda: self.seal_reply is not None, float('inf'), 'the handover lock')
        statement = {}
        try:
            yield self.seal_reply.get('text'), statement.update
        finally:
            self._send('seal-release', statement=statement or None)
            self.channel.flush(self.session, timeout=30)

    def close(self):
        self.channel.flush(self.session, timeout=5)
        self.channel.close()
