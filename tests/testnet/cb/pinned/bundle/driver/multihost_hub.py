"""The hub and the agent (multihost.py re-exports these and runs them: `multihost.py hub`, `multihost.py agent`).

Service mode's side files and their mirrors between hosts (side_files, MirrorSide), the hub that keeps a run's
barriers and files on the gateway's host (Run, Hub), and the agent that starts and stops the endpoints on its host
and ships their output files back (Agent).
"""
import collections
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import select
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

from multihost_channel import Channel


OUTPUT_FILES = re.compile(r'^(result|state|end|opening-refused|disk|progress|stall-dump|stop-export)-[0-4]\.'
                          r'(json|bin|jsonl)$')


# ---------------------------------------------------------------- side files and mirrors

# Service mode's side files (docs/runtime.md): switches that name a path on
# the gateway's host. For an endpoint on another host each is placed there:
#   input   a public file read at the start: sent with the genesis ({inputs}/side/NAME/...);
#   keep    the validator's own files, kept on its host across terms ({keep}/ + the path's last four parts, e.g.
#           STATE/markets/RAMX/bridge-facts: a new state is a new folder);
#   oracle  its oracle service's file, beside it on its host ({oracle}/m<market>/NAME: oracle_gateway.py's layout);
#   credit  its credit service's file, beside it on its host ({oracle}/credit/m<market>/NAME: credit_gateway.py's
#           layout under the host's oracle directory, docs/markets.md);
#   run     in the endpoint's run directory there, and mirrored with the gateway's path while the run lives:
#           up (whole files the host writes), down (whole files the gateway writes), tail (an append-only file the host
#           writes: the gateway's file grows by what it appends) and replica (an append-only file the gateway writes).
# Any other path under the launcher's run directory becomes the same path under the endpoint's run directory. Paths
# elsewhere (the bundle, the worm's library and model) must be the same on every host.
SIDE_FILES = {
    'TC_BRIDGE_CONFIG': dict(place='input', file=True),
    'TC_TERM_TRANSFER_ACTIVATION': dict(place='input', file=True),
    'TC_TERM_RELIST_JSON': dict(place='run', file=True, down=True),  # may be published at settlement
    'TC_TRANSFER_PUBLIC_ROWS': dict(place='run', up=['*.json']),
    'TC_BRIDGE_DIR': dict(place='run', up=['v{role}/keys.json', 'v{role}/signed-*.json', 'v{role}/observer.json'],
                          down=['watch.json', 'v{role}/release-*.json','v{role}/xfer-*.json']),
    'TC_BRIDGE_FACTS': dict(place='keep'),
    'TC_TERM_ORACLE_RING': dict(place='oracle', file=True),
    'TC_TERM_CREDIT_RING': dict(place='credit', file=True),
    'TC_TERM_WORM_SEALED': dict(place='run', file=True, tail=True),
    'TC_TERM_WORM_MAILBOX': dict(place='run', file=True, up=True),
    'TC_TERM_WORM_STATS': dict(place='run', up=['worm-{role}.json']),
}


MIRROR_KINDS = ('up', 'down', 'tail', 'replica')


MIRROR_S = 0.1              # how often each side looks for changed mirrored files


# A stopped agent gives its endpoints this long after SIGTERM to drain and write their stop exports before it kills
# them (service.py's STOP_WAIT_S: not a protocol limit, it bounds a stop already decided).
STOP_WAIT_S = 120.0


NEVER_MIRRORED = ('.key', '.seed')


def _under(path, root):
    """`path` relative to `root` (with /), or None when it is not under it."""
    try:
        rel = Path(os.path.abspath(path)).relative_to(os.path.abspath(root))
    except ValueError:
        return None
    return rel.as_posix()


def side_files(env, run_dir, market, role):
    """An endpoint's environment for another host: (env, extra inputs, mirrors). See SIDE_FILES."""
    env, inputs, mirrors = dict(env), [], []
    for name, rule in SIDE_FILES.items():
        value = env.get(name)
        if not value or not value.startswith('/'):
            continue
        path = Path(value)
        if rule['place'] == 'input':
            spec = dict(name=f'side/{name}/{path.name}', hint=str(path), serve=str(path))
            spec.update(sha256=sha256_file(path), size=path.stat().st_size)
            inputs.append(spec)
            env[name] = '{inputs}/' + spec['name']
        elif rule['place'] == 'keep':
            env[name] = '{keep}/' + '/'.join(path.parts[-4:])
            if name == 'TC_BRIDGE_FACTS' and env.get('TC_TERM_MARKET_TRANSFER') == '1' and role < 4:
                mirrors.append(dict(local=str(path),remote=env[name],up=[f'v{role}/xfer-*.json']))
        elif rule['place'] == 'oracle':
            env[name] = '{oracle}/' + '/'.join(path.parts[-2:])
        elif rule['place'] == 'credit':
            env[name] = '{oracle}/credit/' + '/'.join(path.parts[-2:])
        else:
            under = _under(path, run_dir)
            remote = '{run}/' + under if under is not None else f'{{run}}/side/{name}' + (
                f'/{path.name}' if rule.get('file') else '')
            env[name] = remote
            if rule.get('file'):
                local, root = str(path.parent), remote.rsplit('/', 1)[0]
                globs = {k: [path.name] for k in MIRROR_KINDS if rule.get(k)}
            else:
                local, root = str(path), remote
                globs = {k: [g.format(role=role) for g in rule[k]] for k in MIRROR_KINDS if rule.get(k)}
            mirrors.append(dict(local=local, remote=root, **globs))
    for name, value in list(env.items()):
        if name not in SIDE_FILES and isinstance(value, str) and value.startswith('/'):
            under = _under(value, run_dir)
            if under is not None:
                env[name] = '{run}/' + under
    return env, inputs, mirrors


def substitute(text, values):
    for token, value in values.items():
        text = text.replace(token, value)
    return text


def mirror_matches(mirror, kind, rel):
    """`rel` (a path under the mirror's root) is one of its `kind` files: no absolute path, no '..', no key."""
    parts = Path(rel).parts
    if not rel or rel.startswith('/') or '..' in parts or '\\' in rel or rel.endswith(NEVER_MIRRORED):
        return False
    return any(fnmatch.fnmatchcase(rel, g) and len(Path(g).parts) == len(parts) for g in mirror.get(kind) or ())


class MirrorSide:
    """One side of a set of mirrors: finds what changed under its roots and sends it (whole files once their size or
    time changes; append-only files from the offset already sent), and writes what the other side sends. A mirror is
    {local: the gateway's root, remote: the host's root (tokens), up/down/tail/replica: globs under the roots}."""

    def __init__(self, mirrors, sending, receiving):
        self.mirrors = list(mirrors)
        self.sending, self.receiving = sending, receiving      # ('down', 'replica') at the hub, ('up', 'tail') on a host
        self.sent = {}                                         # (index, rel) -> (size, mtime_ns), or the offset sent
        self.taken = {}                                        # (index, rel) -> bytes of the other side's tail taken
        self.lock = threading.Lock()

    def reset(self):
        """The other side is new (a new session): everything is sent again (a tail from its start: the receiver skips
        what it already took)."""
        with self.lock:
            self.sent = {}

    def scan(self, roots, send):
        with self.lock:
            self._scan(roots, send)

    def _scan(self, roots, send):
        for i, m in enumerate(self.mirrors):
            root = Path(roots[i])
            for kind in self.sending:
                for pattern in m.get(kind) or ():
                    for path in sorted(root.glob(pattern)):
                        if (not path.is_file() or path.name.startswith('.') or path.name.endswith(('.tmp', '.part'))
                                or path.name.endswith(NEVER_MIRRORED)):
                            continue
                        rel = path.relative_to(root).as_posix()
                        try:
                            info = path.stat()
                            if kind in ('tail', 'replica'):
                                off = self.sent.get((i, rel), 0)
                                if info.st_size < off:      # started over (a new file): sent again from the start
                                    off = 0
                                if info.st_size == off:
                                    continue
                                with open(path, 'rb') as f:
                                    f.seek(off)
                                    data = f.read(info.st_size - off)
                                if send(i, kind, rel, data, off) is not False:
                                    self.sent[(i, rel)] = off + len(data)
                            else:
                                mark = (info.st_size, info.st_mtime_ns)
                                if self.sent.get((i, rel)) == mark:
                                    continue
                                if send(i, kind, rel, path.read_bytes(), 0) is not False:
                                    self.sent[(i, rel)] = mark
                        except OSError:
                            continue

    def write(self, root, index, kind, rel, source, off):
        """A change from the other side into this side's root (False: refused)."""
        if not 0 <= index < len(self.mirrors) or kind not in self.receiving or \
                not mirror_matches(self.mirrors[index], kind, rel):
            return False
        target = Path(root) / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = Path(source).read_bytes()
        if kind == 'tail':          # the other side's log grew: this side's file grows by the same bytes
            taken = self.taken.get((index, rel), 0)
            if off + len(data) <= taken:
                return True
            with open(target, 'ab') as f:
                f.write(data[max(0, taken - off):])
            self.taken[(index, rel)] = off + len(data)
        elif kind == 'replica':     # this side's copy is the other side's file
            with open(target, 'r+b' if target.exists() else 'w+b') as f:
                f.truncate(off)
                f.seek(off)
                f.write(data)
        else:
            draft = target.with_name(f'.{target.name}.{os.getpid()}.part')
            draft.write_bytes(data)
            os.replace(draft, target)
        return True


def note_public(seed_path):
    """A note key for an oracle service on this host (oracle_gateway.py): made once here (32 random bytes, mode 600,
    never sent or printed), its Ed25519 public key returned."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    seed_path = Path(seed_path)
    seed_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(seed_path.parent / '.lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if not seed_path.exists():
            draft = seed_path.with_name(f'.{seed_path.name}.{os.getpid()}.tmp')
            out = os.open(draft, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(out, 'wb') as f:
                f.write(os.urandom(32))
                f.flush()
                os.fsync(f.fileno())
            os.replace(draft, seed_path)
        seed = seed_path.read_bytes()
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
    key = Ed25519PrivateKey.from_private_bytes(seed)
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


SERVICE_BINARIES = ('tensor-oracle-svc', 'tensor-credit-svc')    # the only programs an agent starts as a host service


# ---------------------------------------------------------------- the hub


class Run:
    def __init__(self, rid, directory, absent, launcher, roster):
        self.rid, self.directory, self.absent, self.launcher = rid, Path(directory), set(absent), launcher
        self.roster = roster          # the run's market: its one-market view
        self.records, self.ready, self.done = {}, set(), set()
        self.started = {}             # role -> host, once launched
        self.chain = self.edge = None
        self.end_text = None
        self.terminal = False
        self.exits = {}
        self.ended = False
        self.mirrors = {}             # role -> (host, MirrorSide: the gateway's side of its side files)


class Hub:
    """The control channel's server, on the gateway's (the leader's) host. One hub serves every market of the roster:
    each launcher's run names its market, and the agents run the endpoints of all of them."""

    def __init__(self, roster, holder_proxy=None):
        self.roster = roster
        self.host = roster.hub['host']
        port = int(roster.hub['port'])
        self.channel = Channel(roster.key(), (roster.bind(self.host), port), server=True, on_message=self._message,
                               on_file=self._file, on_join=self._join, lost_after_s=roster.lost_after_s)
        self.lock = threading.RLock()
        self.runs = {}
        self.seal_locks = {}          # (run, role) -> fd held
        self.holder_waits = {}
        self.inputs = {}              # sha256 -> path on this host (a launch's public inputs)
        self.services = {}            # sid -> {owner, host, side} (a gateway's processes on other hosts)
        self.asks = {}                # ask id -> owner member
        self.stopping = False
        threading.Thread(target=self._watch, daemon=True, name='hub-watch').start()
        threading.Thread(target=self._mirror_loop, daemon=True, name='hub-mirrors').start()
        if holder_proxy:
            threading.Thread(target=self._holders, args=(Path(holder_proxy),), daemon=True, name='hub-holders').start()
        self.log('hub-up', host=self.host, port=port, roster=roster.digest()[:16],
                 markets=sorted(roster.markets) if roster.markets else None)

    def log(self, event, **fields):
        print(json.dumps(dict(t=round(time.time(), 3), hub=event, **fields)), flush=True)

    def member(self, name):
        return self.channel.by_member.get(name)

    def endpoints(self, run):
        return {v: self.member(f'endpoint-{v}@{run.rid}') for v in range(5)}

    def broadcast(self, run, kind, roles=range(5), **fields):
        for v, s in self.endpoints(run).items():
            if s is not None and v in roles:
                self.channel.send(s, kind, run=run.rid, **fields)

    def _join(self, session):
        self.log('join', member=session.member, address=f'{session.address[0]}:{session.address[1]}')
        if session.member.startswith('agent@'):
            host = session.member[6:]
            with self.lock:     # a new agent session: its mirrored files are sent again
                for run in self.runs.values():
                    for h, side in run.mirrors.values():
                        if h == host:
                            side.reset()
                for svc in self.services.values():
                    if svc['host'] == host:
                        svc['side'].reset()
            return
        m = re.fullmatch(r'endpoint-([0-4])@(.+)', session.member)
        if m:   # an endpoint that joins late (or again) gets what it missed
            with self.lock:
                run = self.runs.get(m.group(2))
                if run is None:
                    return
                if len(run.records) == 5:
                    self.channel.send(session, 'roster', run=run.rid, records=[run.records[v] for v in range(5)])
                if len(run.ready) == 5:
                    self.channel.send(session, 'go', run=run.rid)
                if run.end_text is not None:
                    self.channel.send(session, 'end-position', run=run.rid, text=run.end_text)
                if run.chain is not None:
                    self.channel.send(session, 'end-chain', run=run.rid, chain=run.chain)

    def _message(self, session, header, payload):
        kind = header['t']
        if session.member.startswith('launcher@'):
            return self._from_launcher(session, header)
        if session.member.startswith('agent@'):
            return self._from_agent(session, header)
        if session.member.startswith('owner@'):
            return self._from_owner(session, header)
        m = re.fullmatch(r'endpoint-([0-4])@(.+)', session.member)
        if not m or header.get('run') != m.group(2) or header.get('role') != int(m.group(1)):
            return
        with self.lock:
            run = self.runs.get(header['run'])
            if run is None:
                return
            v = header['role']
            if kind == 'identity':
                run.records[v] = header['record']
                self._write(run, f'public-{v}.json', json.dumps(header['record']))
                self._roster_ready(run)
            elif kind == 'ready':
                run.ready.add(v)
                (run.directory / f'ready-{v}').touch()
                if len(run.ready) == 5:
                    self.log('go', run=run.rid)
                    self.broadcast(run, 'go')
            elif kind == 'done':
                run.done.add(v)
                (run.directory / f'done-{v}').touch()
                if len(run.done) == 5:
                    self.broadcast(run, 'all-done')
            elif kind == 'end-chain' and v == 0:
                run.chain = header['chain']
                self._write(run, 'end-chain.json', json.dumps(run.chain))
                self.log('end-chain', run=run.rid, **run.chain)
                self.broadcast(run, 'end-chain', roles=range(1, 5), chain=run.chain)
            elif kind == 'edge-terminal' and v == 0:
                run.edge = header['prefix']
                self.broadcast(run, 'edge-terminal', roles=range(1, 5), prefix=run.edge)
            elif kind == 'seal-acquire':
                threading.Thread(target=self._seal, args=(run, v, session), daemon=True).start()
            elif kind == 'seal-release':
                self._unseal(run, v, header.get('statement'))

    def _roster_ready(self, run):
        for v in run.absent:
            if v not in run.records:
                e = run.roster.endpoints[v]
                run.records[v] = dict(port=int(e['control']), body_port=int(e['body'][0]),
                                      pub=bytes([0xff] * 31 + [v]).hex(), uuid=None, absent=True)
                self._write(run, f'public-{v}.json', json.dumps(run.records[v]))
                for name in (f'ready-{v}', f'done-{v}'):
                    (run.directory / name).touch()
                run.ready.add(v)
                run.done.add(v)
        if len(run.records) == 5:
            self.log('roster', run=run.rid)
            self.broadcast(run, 'roster', records=[run.records[v] for v in range(5)])

    def _write(self, run, name, text):
        draft = run.directory / (name + '.tmp')
        draft.write_text(text)
        draft.replace(run.directory / name)

    def _seal(self, run, v, session):
        """Take the gateway's handover lock for validator v's driver (validator_keys.next_set_lock) and hand it the
        set; the lock is held until its statement is written here (seal-release)."""
        path = run.directory / 'next-validators.lock'
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX)
        with self.lock:
            self.seal_locks[(run.rid, v)] = fd
        named = run.directory / 'next-validators.json'
        text = named.read_text() if named.exists() else None
        self.channel.send(session, 'seal-granted', run=run.rid, text=text)

    def _unseal(self, run, v, statement):
        fd = self.seal_locks.pop((run.rid, v), None)
        try:
            if statement:
                self._write(run, f'end-{v}.json', json.dumps(statement))
        finally:
            if fd is not None:
                os.close(fd)

    def _from_launcher(self, session, header):
        kind = header['t']
        if kind == 'run-begin':
            try:
                view = self.roster.market(header.get('market'))
            except ValueError as error:
                self.log('run-refused', run=header['run'], why=str(error))
                return
            with self.lock:
                run = self.runs[header['run']] = Run(header['run'], header['directory'], header.get('absent', ()),
                                                    session.member, view)
                self._roster_ready(run)
            self.log('run-begin', run=run.rid, market=view.market_id, directory=str(run.directory),
                     absent=sorted(run.absent))
        elif kind == 'launch':
            agent = self.member(f'agent@{header["host"]}')
            run = self.runs.get(header['run'])
            if run is not None:
                run.started[header['role']] = header['host']
                if header.get('mirrors'):
                    with self.lock:
                        run.mirrors[header['role']] = (header['host'], MirrorSide(header['mirrors'], ('down', 'replica'),
                                                                                   ('up', 'tail')))
            for spec in header.get('inputs', ()):
                self.inputs[spec['sha256']] = spec.get('serve') or spec['hint']
            if agent is None:
                self.channel.send(session, 'exit', run=header['run'], role=header['role'], code=-1001,
                                  why=f'no agent on {header["host"]}')
                return
            self.channel.send(agent, 'launch', **{k: v for k, v in header.items() if k not in ('t', 'k', 'q')})
        elif kind == 'stop':
            run = self.runs.get(header['run'])
            view = run.roster if run is not None else self.roster.market(header.get('market'))
            for host in {view.endpoints[v]['host'] for v in header['roles']}:
                agent = self.member(f'agent@{host}')
                if agent is not None:
                    self.channel.send(agent, 'stop', run=header['run'], roles=header['roles'], sig=header.get('sig', 15))
            if run is not None:
                self.log('stop', run=run.rid, roles=header['roles'], sig=header.get('sig', 15))
        elif kind == 'run-end':
            with self.lock:
                run = self.runs.pop(header['run'], None)
                for key in [k for k in self.seal_locks if k[0] == header['run']]:
                    os.close(self.seal_locks.pop(key))
            if run is not None:
                self.log('run-end', run=run.rid)

    def _from_agent(self, session, header):
        kind = header['t']
        run = self.runs.get(header.get('run'))
        if kind in ('started', 'exit') and run is not None:
            launcher = self.member(run.launcher)
            if kind == 'exit':
                run.exits[header['role']] = header['code']
            self.log(kind, run=run.rid, role=header['role'], code=header.get('code'), host=session.member[6:])
            if launcher is not None:
                self.channel.send(launcher, kind, run=run.rid, role=header['role'], code=header.get('code'),
                                  pid=header.get('pid'), why=header.get('why'), dir=header.get('dir'),
                                  host=session.member[6:])
        elif kind == 'need':
            threading.Thread(target=self._serve_input, args=(session, header['sha256']), daemon=True).start()
        elif kind == 'holder-reply':
            wait = self.holder_waits.pop(header['id'], None)
            if wait is not None:
                wait['reply'] = header.get('reply')
                wait['event'].set()
        elif kind == 'service-exit':
            with self.lock:
                svc = self.services.get(header['sid'])
                if svc is None or svc['host'] != session.member[6:]:
                    svc = None
                elif svc.get('nonce') == header.get('nonce'):
                    self.services.pop(header['sid'], None)
            self.log('service-exit', sid=header['sid'], code=header.get('code'), host=session.member[6:])
            owner = self.member(svc['owner']) if svc else None
            if owner is not None:
                self.channel.send(owner, 'service-exit', sid=header['sid'], code=header.get('code'),
                                  why=header.get('why'), nonce=header.get('nonce'))
        elif kind == 'answer':
            owner = self.member(self.asks.pop(header.get('id'), '') or '')
            if owner is not None:
                self.channel.send(owner, 'answer', id=header['id'], reply=header.get('reply'))

    def _from_owner(self, session, header):
        """A gateway's long-lived processes on other hosts (Services): started and stopped by their host's agent, their
        files mirrored here; stopped when the gateway that started them is lost."""
        kind = header['t']
        fields = {k: v for k, v in header.items() if k not in ('t', 'k', 'q')}
        if kind == 'service-start':
            agent = self.member(f'agent@{header["host"]}')
            if agent is None:
                self.channel.send(session, 'service-exit', sid=header['sid'], code=-1001, nonce=header.get('nonce'),
                                  why=f'no agent on {header["host"]}')
                return
            with self.lock:
                self.services[header['sid']] = dict(owner=session.member, host=header['host'], nonce=header.get('nonce'),
                                                    side=MirrorSide(header.get('mirrors') or (), ('down', 'replica'),
                                                                    ('up', 'tail')))
            self.log('service-start', sid=header['sid'], host=header['host'], owner=session.member)
            self.channel.send(agent, 'service-start', **fields)
            # Its files as they are now, then the go: the program starts with them in place (one session delivers in
            # order). Later changes follow through the mirror loop.
            self._scan_service(header['sid'], self.services[header['sid']], agent)
            self.channel.send(agent, 'service-go', sid=header['sid'], nonce=header.get('nonce'))
        elif kind == 'service-stop':
            with self.lock:     # kept until its exit comes back (forwarded to the owner)
                svc = self.services.get(header['sid'])
            host = svc['host'] if svc else header.get('host')
            agent = self.member(f'agent@{host}') if host else None
            if agent is not None:
                self.channel.send(agent, 'service-stop', **fields)
        elif kind == 'ask':
            agent = self.member(f'agent@{header["host"]}')
            if agent is None:
                self.channel.send(session, 'answer', id=header['id'], reply=dict(error=f'no agent on {header["host"]}'))
                return
            self.asks[header['id']] = session.member
            self.channel.send(agent, 'ask', **fields)

    def _serve_input(self, session, sha):
        """A launch input an agent lacks: a public genesis file this host holds (input_specs never names a key)."""
        path = self.inputs.get(sha)
        if path and Path(path).is_file() and sha256_file(path) == sha:
            self.channel.send_file(session, path, kind='input')
        else:
            self.log('input-missing', sha256=sha, member=session.member)

    def _file(self, session, meta, path):
        """An agent's output file or mirrored side file: into its run's directory (or its service's)."""
        if not session.member.startswith('agent@'):
            return
        host = session.member[6:]
        if meta.get('kind') == 'mirror':
            with self.lock:
                if meta.get('scope') == 'run':
                    run = self.runs.get(meta.get('run'))
                    entry = run.mirrors.get(meta.get('role')) if run is not None else None
                else:
                    svc = self.services.get(meta.get('sid'))
                    entry = (svc['host'], svc['side']) if svc is not None else None
            if entry is None or entry[0] != host:
                return
            side, index = entry[1], int(meta.get('m', -1))
            if 0 <= index < len(side.mirrors):
                if not side.write(side.mirrors[index]['local'], index, meta.get('mode'), meta.get('rel', ''), path,
                                  int(meta.get('off', 0))):
                    self.log('mirror-refused', host=host, rel=meta.get('rel'), mode=meta.get('mode'))
            return
        run = self.runs.get(meta.get('run'))
        name = meta.get('name', '')
        if run is None or not OUTPUT_FILES.match(name):
            return
        role = int(name.rsplit('-', 1)[1].split('.')[0])
        if run.roster.endpoints[role]['host'] != host:
            return                      # a host ships only its own endpoints' files
        draft = run.directory / (name + '.part')
        shutil.copyfile(path, draft)
        draft.replace(run.directory / name)

    def _mirror_loop(self):
        """The gateway's side files to the hosts that mirror them (down: whole files; replica: append-only ones)."""
        while not self.stopping:
            time.sleep(MIRROR_S)
            with self.lock:
                runs = [(run.rid, role, host, side) for run in self.runs.values()
                        for role, (host, side) in run.mirrors.items()]
                services = [(sid, svc['host'], svc['side']) for sid, svc in self.services.items()]
            for rid, role, host, side in runs:
                agent = self.member(f'agent@{host}')
                if agent is not None:
                    side.scan([m['local'] for m in side.mirrors],
                              lambda i, kind, rel, data, off, a=agent, r=rid, v=role: self.channel.send_data(
                                  a, data, kind='mirror', scope='run', run=r, role=v, m=i, mode=kind, rel=rel, off=off))
            for sid, host, side in services:
                agent = self.member(f'agent@{host}')
                if agent is not None:
                    self._scan_service(sid, dict(side=side), agent)

    def _scan_service(self, sid, svc, agent):
        side = svc['side']
        side.scan([m['local'] for m in side.mirrors], lambda i, kind, rel, data, off: self.channel.send_data(
            agent, data, kind='mirror', scope='service', sid=sid, m=i, mode=kind, rel=rel, off=off))

    def _watch(self):
        """The gateway's files in a run directory, forwarded as messages: end-position (to every endpoint) and
        terminal (to the leader). And the members that went away: a run whose launcher is lost is stopped (its
        endpoints' agents stop them, so each validator writes its stop export); an endpoint whose host's agent is lost
        is reported to the launcher as exited (-1004), as a process that died with its machine; a gateway's services
        are stopped when it is lost."""
        last_check = 0.0
        while not self.stopping:
            time.sleep(0.02)
            if time.monotonic() - last_check >= 0.5:
                last_check = time.monotonic()
                self._lost()
            for run in list(self.runs.values()):
                try:
                    if run.end_text is None and (run.directory / 'end-position').exists():
                        run.end_text = (run.directory / 'end-position').read_text().strip()
                        self.log('end-position', run=run.rid, text=run.end_text)
                        self.broadcast(run, 'end-position', text=run.end_text)
                    if not run.terminal and (run.directory / 'terminal').exists():
                        run.terminal = True
                        self.broadcast(run, 'terminal', roles=(0,))
                except OSError:
                    pass

    def _lost(self):
        with self.lock:
            for run in list(self.runs.values()):
                launcher = self.member(run.launcher)
                if launcher is None or self.channel.lost(launcher):
                    for host in {e['host'] for e in run.roster.endpoints.values()}:
                        agent = self.member(f'agent@{host}')
                        if agent is not None:
                            self.channel.send(agent, 'stop', run=run.rid, roles=list(range(5)), sig=15)
                    self.runs.pop(run.rid, None)
                    self.log('launcher-lost', run=run.rid)
                    continue
                for role, host in run.started.items():
                    agent = self.member(f'agent@{host}')
                    if role not in run.exits and (agent is None or self.channel.lost(agent)):
                        run.exits[role] = -1004
                        self.log('host-lost', run=run.rid, role=role, host=host)
                        self.channel.send(launcher, 'exit', run=run.rid, role=role, code=-1004,
                                          why=f'host {host} lost (no word from its agent for {self.roster.lost_after_s} s)')
            for sid, svc in list(self.services.items()):
                owner = self.member(svc['owner'])
                if owner is None or self.channel.lost(owner):
                    self.services.pop(sid, None)
                    agent = self.member(f'agent@{svc["host"]}')
                    if agent is not None:
                        self.channel.send(agent, 'service-stop', sid=sid, nonce=svc.get('nonce'))
                    self.log('owner-lost', sid=sid, owner=svc['owner'])

    def _holders(self, directory):
        """Unix sockets validator-{i}.sock in `directory` that pass the key holders' public operations (public,
        grant) to holder i on its host (through its agent). `issue`, the only operation that returns a secret, is
        refused here: a driver takes its secret from the holder on its own host."""
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        servers = []
        for v in range(4):
            path = directory / f'validator-{v}.sock'
            path.unlink(missing_ok=True)
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.bind(str(path))
            os.chmod(path, 0o600)
            s.listen(8)
            servers.append(s)
        while not self.stopping:
            r, _, _ = select.select(servers, [], [], 0.5)
            for s in r:
                conn, _ = s.accept()
                threading.Thread(target=self._holder_one, args=(servers.index(s), conn), daemon=True).start()

    def _holder_one(self, v, conn):
        with conn:
            data = b''
            while not data.endswith(b'\n') and len(data) < 1 << 16:
                part = conn.recv(4096)
                if not part:
                    break
                data += part
            try:
                request = json.loads(data)
            except ValueError:
                return
            if request.get('op') not in ('public', 'grant', 'slh_sign'):
                conn.sendall(json.dumps(dict(error='only public and grant pass between hosts')).encode() + b'\n')
                return
            agent = self.member(f'agent@{self.roster.validator_host(v)}')
            if agent is None:
                conn.sendall(json.dumps(dict(error='no agent on that host')).encode() + b'\n')
                return
            wid = secrets.token_hex(8)
            wait = self.holder_waits[wid] = dict(event=threading.Event(), reply=None)
            self.channel.send(agent, 'holder', id=wid, validator=v, request=request)
            if wait['event'].wait(60) and wait['reply'] is not None:
                conn.sendall(wait['reply'].encode())
            else:
                self.holder_waits.pop(wid, None)
                conn.sendall(json.dumps(dict(error='the holder did not answer')).encode() + b'\n')


# ---------------------------------------------------------------- the agent


class Agent:
    """Starts, stops and reports this host's endpoints for the hub (every market's); ships their output files back and
    mirrors their side files; runs the gateway's host services (the oracle services) and answers their key requests.

    Its directories: `workdir/runs/<run>` (an endpoint's run directory; the hub's directory on the hub's host),
    `workdir/inputs`, `workdir/cache` (public genesis files by sha256), `workdir/keep` ({keep}: a validator's files
    kept across terms, e.g. its bridge withdraw facts), and the oracle directory ({oracle}: --oracle-dir, default
    workdir/oracle: its services' stores, ring files and note keys)."""

    def __init__(self, roster, host, workdir, holders=None, oracle_dir=None):
        if host not in roster.hosts:
            raise SystemExit(f'{host}: not a host of the roster')
        self.roster, self.host, self.workdir = roster, host, Path(workdir)
        self.holders = Path(holders) if holders else None
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.keep = self.workdir / 'keep'
        self.oracle = Path(oracle_dir) if oracle_dir else self.workdir / 'oracle'
        self.procs = {}               # (run, role) -> dict(proc, dir, log, ...)
        self.mirrored = {}            # (run, role) -> dict(side, roots): its side files, from its launch message on
        self.services = {}            # sid -> dict(proc (None until its go), side, roots, nonce, header, log)
        self.cancelled = set()        # (run, role) stopped before it started
        self.lock = threading.RLock()
        self.channel = Channel(roster.key(), (roster.bind(host), 0), on_message=self._message, on_file=self._file,
                               lost_after_s=roster.lost_after_s, spool=self.workdir / 'spool')
        self.cache = self.workdir / 'cache'
        self.cache.mkdir(exist_ok=True)
        self.fetches = {}
        self.pinned = collections.Counter()     # cached inputs a launch is about to link
        self.last_mirror = 0.0
        self.stopping = threading.Event()
        self.reaping = threading.Lock()

    def stop(self, *_):
        """SIGTERM: stop this host's endpoints (each writes its stop export) and services, then leave (serve)."""
        self.stopping.set()

    def log(self, event, **fields):
        print(json.dumps(dict(t=round(time.time(), 3), agent=self.host, event=event, **fields)), flush=True)

    def serve(self):
        threading.Thread(target=self._serve, daemon=True, name='agent').start()
        self.stopping.wait()
        self.log('stopping')
        with self.lock:
            procs = [p['proc'] for p in [*self.procs.values(), *self.services.values()] if p['proc'] is not None]
        for proc in procs:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
        end = time.monotonic() + STOP_WAIT_S
        while any(proc.poll() is None for proc in procs) and time.monotonic() < end:
            time.sleep(0.1)
        if getattr(self, 'session', None) is not None and not self.channel.lost(self.session):
            self._reap()                # their exits and outputs to the hub
            self.channel.flush(self.session, timeout=10)
        for proc in procs:
            if proc.poll() is None:
                proc.kill()

    def _serve(self):
        while True:
            self.session = self.channel.connect(self.roster.hub_address(self.host), f'agent@{self.host}', timeout=None)
            self.log('joined')
            with self.lock:     # a new hub session: every mirrored file is sent again
                for p in self.mirrored.values():
                    p['side'].reset()
                for s in self.services.values():
                    s['side'].reset()
            while not self.channel.lost(self.session):
                time.sleep(0.05)
                if time.monotonic() - self.last_mirror >= MIRROR_S:
                    self.last_mirror = time.monotonic()
                    self._mirror_up()
                    self._reap()
            # The hub is gone: its runs cannot end cleanly, so their endpoints are stopped (each validator then
            # writes its stop export, as when the gateway stops a term), and so are its services; the agent waits for
            # the next hub.
            self.log('hub-lost')
            with self.lock:
                for p in [*self.procs.values(), *self.services.values()]:
                    if p['proc'] is not None and p['proc'].poll() is None:
                        p['proc'].send_signal(signal.SIGTERM)
            self.channel.client = None
            self.channel.joined.clear()

    def _message(self, session, header, payload):
        kind = header['t']
        if kind == 'launch':
            self._run_mirrors(header)
            threading.Thread(target=self._launch, args=(header,), daemon=True).start()
        elif kind == 'stop':
            with self.lock:
                for role in header['roles']:
                    p = self.procs.get((header['run'], role))
                    if p is None:
                        self.cancelled.add((header['run'], role))
                    elif p['proc'].poll() is None:
                        p['proc'].send_signal(int(header.get('sig', 15)))
        elif kind == 'holder':
            threading.Thread(target=self._holder, args=(header,), daemon=True).start()
        elif kind == 'service-start':
            self._service_register(header)
        elif kind == 'service-go':
            threading.Thread(target=self._service_go, args=(header,), daemon=True).start()
        elif kind == 'service-stop':
            with self.lock:
                s = self.services.get(header['sid'])
                if s is not None and (header.get('nonce') is None or header.get('nonce') == s['nonce']):
                    if s['proc'] is None:           # never started: gone at once
                        self.services.pop(header['sid'])
                        self.channel.send(self.session, 'service-exit', sid=header['sid'], code=None,
                                          nonce=s['nonce'], why='stopped before it started')
                    elif s['proc'].poll() is None:
                        s['proc'].send_signal(int(header.get('sig', 15)))
        elif kind == 'ask':
            threading.Thread(target=self._ask, args=(header,), daemon=True).start()

    def _file(self, session, meta, path):
        if meta.get('kind') == 'input':
            target = self.cache / meta['sha256']
            shutil.copyfile(path, str(target) + '.part')
            os.replace(str(target) + '.part', target)
            with self.lock:
                wait = self.fetches.pop(meta['sha256'], None)
            if wait is not None:
                wait.set()
        elif meta.get('kind') == 'mirror':
            with self.lock:
                if meta.get('scope') == 'run':
                    entry = self.mirrored.get((meta.get('run'), meta.get('role')))
                else:
                    entry = self.services.get(meta.get('sid'))
            if entry is None:
                return
            side, index = entry['side'], int(meta.get('m', -1))
            if 0 <= index < len(entry['roots']):
                if not side.write(entry['roots'][index], index, meta.get('mode'), meta.get('rel', ''), path,
                                  int(meta.get('off', 0))):
                    self.log('mirror-refused', rel=meta.get('rel'), mode=meta.get('mode'))

    def _holder(self, header):
        """A key holder's public operation from the hub (public, grant) to this host's holder."""
        if self.holders is None or header['request'].get('op') not in ('public', 'grant', 'slh_sign'):
            reply = json.dumps(dict(error='no key holders here')) + '\n'
        else:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.settimeout(60)
                    s.connect(str(self.holders / f'validator-{int(header["validator"])}.sock'))
                    s.sendall(json.dumps(header['request']).encode() + b'\n')
                    data = b''
                    while not data.endswith(b'\n'):
                        part = s.recv(65536)
                        if not part:
                            break
                        data += part
                reply = data.decode()
            except OSError as error:
                reply = json.dumps(dict(error=f'holder: {error}')) + '\n'
        self.channel.send(self.session, 'holder-reply', id=header['id'], reply=reply)

    def _ask(self, header):
        """A gateway's question for this host: `note-key` (an oracle service's note key, made here; its public key)."""
        try:
            if header.get('op') == 'note-key':
                reply = dict(public=note_public(self.oracle / f'v{int(header["validator"])}' / 'note.seed'))
            else:
                reply = dict(error=f'unknown question {header.get("op")}')
        except Exception as error:  # noqa: BLE001 - answered, not raised
            reply = dict(error=str(error)[:300])
        self.channel.send(self.session, 'answer', id=header['id'], reply=reply)

    def tokens(self, run_dir=None, inputs=None, keys=None):
        out = {'{roster}': str(self.roster.path), '{keep}': str(self.keep), '{oracle}': str(self.oracle)}
        if run_dir is not None:
            out['{run}'] = str(run_dir)
        if inputs is not None:
            out['{inputs}'] = str(inputs)
        if keys is not None:
            out['{keys}'] = str(keys)
        return out

    def _input(self, spec, target):
        """A launch input: from the hint path on this host when its bytes match, else this agent's cache, else the
        hub (which sends only public files: never a key)."""
        hint = spec.get('hint')
        target.parent.mkdir(parents=True, exist_ok=True)
        if hint and Path(hint).is_file() and sha256_file(hint) == spec['sha256']:
            os.symlink(hint, target)
            return
        cached = self.cache / spec['sha256']
        if not cached.exists():
            with self.lock:     # one fetch a file, however many launches wait for it
                event = self.fetches.get(spec['sha256'])
                if event is None:
                    event = self.fetches[spec['sha256']] = threading.Event()
                    self.channel.send(self.session, 'need', sha256=spec['sha256'], name=spec['name'])
            event.wait()
        if sha256_file(cached) != spec['sha256']:
            raise RuntimeError(f'input {spec["name"]} is damaged')
        try:
            os.link(cached, target)     # the genesis at 100,000 accounts is large: one copy a host
        except OSError:
            shutil.copyfile(cached, target)

    def run_dir(self, header):
        """An endpoint's run directory here: the hub's directory on the hub's host, else its own."""
        return Path(header['directory']) if self.host == self.roster.hub['host'] else self.workdir / 'runs' / header['run']

    def _run_mirrors(self, header):
        """A launch's side files, registered as its message arrives (before anything the hub mirrors to it)."""
        mirrors = header.get('mirrors') or []
        if not mirrors:
            return
        roots = [substitute(m['remote'], self.tokens(self.run_dir(header))) for m in mirrors]
        for root in roots:
            Path(root).mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.mirrored[(header['run'], int(header['role']))] = dict(
                side=MirrorSide(mirrors, ('up', 'tail'), ('down', 'replica')), roots=roots)

    def _launch(self, header):
        run, role = header['run'], int(header['role'])
        try:
            layout = self.roster.market(header.get('market'))
        except ValueError as error:
            return self.channel.send(self.session, 'exit', run=run, role=role, code=-1002, why=str(error)[:300])
        if layout.endpoints[role]['host'] != self.host:
            return self.channel.send(self.session, 'exit', run=run, role=role, code=-1002, why='not this host\'s role')
        try:
            here = self.run_dir(header)
            here.mkdir(parents=True, exist_ok=True)
            inputs = self.workdir / 'inputs' / run / f'r{role}'     # each endpoint its own copy
            shas = [spec['sha256'] for spec in header.get('inputs', ())]
            with self.lock:
                self.pinned.update(shas)
            try:
                for spec in header.get('inputs', ()):
                    name = Path(spec['name'])
                    if name.is_absolute() or '..' in name.parts or name.suffix in ('.key', '.seed'):
                        raise RuntimeError(f'refused input name {spec["name"]}')
                    self._input(spec, inputs / name)
            finally:
                with self.lock:
                    self.pinned.subtract(shas)
                    self.pinned += collections.Counter()
            keys = header.get('keys')       # the role's key file, from this host's own copy (never shipped)
            role_dir = inputs / f'role-{role}'
            if keys:
                dest = role_dir / keys['name']
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(keys['hint'], dest)
                dest.chmod(0o600)
            script = Path(header['script'])
            bundle = script.parent.parent
            if script.name != 'cb_term_bridge_process_gpu.py' or not (bundle / 'SHA256SUMS').is_file():
                raise RuntimeError('only the bundle\'s endpoint script runs here')
            if header.get('bundle') and sha256_file(bundle / 'SHA256SUMS') != header['bundle']:
                raise RuntimeError(f'this host\'s bundle {bundle} differs from the launcher\'s')
            subst = self.tokens(here, inputs, role_dir)
            argv = [substitute(a, subst) for a in header['argv']]
            env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'USER', 'LANG', 'TMPDIR')}
            env.update({k: substitute(v, subst) for k, v in header['env'].items()
                        if k.startswith(('TC_', 'CUDA_', 'NVIDIA_', 'LC_')) or k in ('LD_PRELOAD', 'LD_LIBRARY_PATH')})
            if self.holders is not None:
                env['TC_VALIDATOR_KEYS'] = str(self.holders)     # this host's key holders
            for name in ('TC_BRIDGE_FACTS',):       # a validator's own folders, kept on this host
                if env.get(name):
                    Path(env[name]).mkdir(parents=True, exist_ok=True)
            log = open(here / f'endpoint-{role}.log', 'ab')
            with self.lock:
                if (run, role) in self.cancelled:
                    raise RuntimeError('stopped before it started')
            proc = subprocess.Popen([sys.executable, '-B', str(script), *argv], cwd=script.parent, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            with self.lock:
                self.procs[(run, role)] = dict(proc=proc, dir=here, log=log, local=self.host == self.roster.hub['host'],
                                               inputs=inputs)
            self.log('started', run=run, role=role, pid=proc.pid, market=layout.market_id)
            self.channel.send(self.session, 'started', run=run, role=role, pid=proc.pid, dir=str(here))
        except Exception as error:
            self.log('launch-failed', run=run, role=role, why=str(error)[:300])
            with self.lock:
                self.mirrored.pop((run, role), None)
            self.channel.send(self.session, 'exit', run=run, role=role, code=-1003, why=str(error)[:300])

    def _service_register(self, header):
        """A gateway's long-lived process on this host, registered as its message arrives: its folder and mirrors
        (the hub sends its files next, then the go). Only a program named in SERVICE_BINARIES, its arguments and folder
        with this host's {oracle} and {keep}; it replaces a running one of the same id."""
        sid, nonce = header['sid'], header.get('nonce')
        try:
            subst = self.tokens()
            argv = [substitute(a, subst) for a in header['argv']]
            binary = Path(argv[0])
            if binary.name not in SERVICE_BINARIES or not os.access(binary, os.X_OK):
                raise RuntimeError(f'not a service program here: {binary}')
            cwd = Path(substitute(header.get('cwd') or '{oracle}', subst))
            cwd.mkdir(parents=True, exist_ok=True)
            mirrors = header.get('mirrors') or []
            roots = [substitute(m['remote'], subst) for m in mirrors]
            for root in roots:
                Path(root).mkdir(parents=True, exist_ok=True)
            log_path = Path(substitute(header['log'], subst)) if header.get('log') else cwd / f'{sid}.log'
            with self.lock:
                old = self.services.pop(sid, None)
                self.services[sid] = dict(proc=None, side=MirrorSide(mirrors, ('up', 'tail'), ('down', 'replica')),
                                          roots=roots, nonce=nonce, argv=argv, cwd=cwd, log_path=log_path, log=None)
            if old is not None and old['proc'] is not None and old['proc'].poll() is None:
                old['proc'].terminate()
                threading.Thread(target=self._retire, args=(old['proc'],), daemon=True).start()
        except Exception as error:
            self.log('service-failed', sid=sid, why=str(error)[:300])
            self.channel.send(self.session, 'service-exit', sid=sid, code=-1003, why=str(error)[:300], nonce=nonce)

    @staticmethod
    def _retire(proc):
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()

    def _service_go(self, header):
        """The registered service's files are in place: start it."""
        sid, nonce = header['sid'], header.get('nonce')
        with self.lock:
            s = self.services.get(sid)
            if s is None or s['nonce'] != nonce or s['proc'] is not None:
                return
        try:
            s['log_path'].parent.mkdir(parents=True, exist_ok=True)
            log = open(s['log_path'], 'ab')
            env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'USER', 'LANG', 'TMPDIR')}
            proc = subprocess.Popen(s['argv'], cwd=s['cwd'], env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            with self.lock:
                if self.services.get(sid) is s:
                    s['proc'], s['log'] = proc, log
                else:                       # replaced or stopped meanwhile
                    proc.terminate()
                    return
            self.log('service-started', sid=sid, pid=proc.pid)
        except Exception as error:
            self.log('service-failed', sid=sid, why=str(error)[:300])
            with self.lock:
                if self.services.get(sid) is s:
                    self.services.pop(sid)
            self.channel.send(self.session, 'service-exit', sid=sid, code=-1003, why=str(error)[:300], nonce=nonce)

    def _mirror_up(self):
        with self.lock:
            runs = list(self.mirrored.items())
            services = list(self.services.items())
        for (run, role), p in runs:
            self._scan_run(run, role, p)
        for sid, s in services:
            s['side'].scan(s['roots'], lambda i, kind, rel, data, off, s_=sid: self.channel.send_data(
                self.session, data, kind='mirror', scope='service', sid=s_, m=i, mode=kind, rel=rel, off=off))

    def _scan_run(self, run, role, p):
        p['side'].scan(p['roots'], lambda i, kind, rel, data, off: self.channel.send_data(
            self.session, data, kind='mirror', scope='run', run=run, role=role, m=i, mode=kind, rel=rel, off=off))

    def _reap(self):
        with self.reaping:      # one reaper at a time (the serve loop, and a stopping agent's last pass)
            self._reap_once()

    def _reap_once(self):
        with self.lock:
            items = list(self.procs.items())
            services = list(self.services.items())
        for (run, role), p in items:
            code = p['proc'].poll()
            disk = p['dir'] / f'disk-{role}.json'
            if not p['local'] and disk.exists():        # the gateway's live view of the background writers
                mtime = disk.stat().st_mtime
                if mtime != p.get('disk'):
                    p['disk'] = mtime
                    self._ship(run, disk)
            if code is None:
                continue
            with self.lock:
                self.procs.pop((run, role), None)
            p['log'].close()
            with self.lock:
                mirrored = self.mirrored.pop((run, role), None)
            if mirrored is not None:
                self._scan_run(run, role, mirrored)     # the last side files before the exit is reported
            if not p['local']:
                for path in sorted(p['dir'].iterdir()):
                    if OUTPUT_FILES.match(path.name) and path.name.rsplit('-', 1)[1].startswith(str(role)):
                        self._ship(run, path)
                self.channel.flush(self.session)
            shutil.rmtree(p['inputs'], ignore_errors=True)      # its genesis copy (the hub's host keeps the original)
            self._prune_cache()
            self.log('exit', run=run, role=role, code=code)
            self.channel.send(self.session, 'exit', run=run, role=role, code=code)
        for sid, s in services:
            code = s['proc'].poll() if s['proc'] is not None else None
            if code is None:
                continue
            with self.lock:
                if self.services.get(sid) is s:
                    self.services.pop(sid)
            s['log'].close()
            self.log('service-exit', sid=sid, code=code)
            self.channel.send(self.session, 'service-exit', sid=sid, code=code, nonce=s['nonce'])

    def _prune_cache(self):
        """Cached genesis files no endpoint's inputs link to any more and no launch is taking (one term's genesis is
        replaced by the next's)."""
        with self.lock:
            for path in self.cache.iterdir():
                try:
                    if path.name not in self.pinned and path.name not in self.fetches and path.stat().st_nlink == 1:
                        path.unlink()
                except OSError:
                    pass

    def _ship(self, run, path):
        self.channel.send_file(self.session, path, run=run, name=path.name)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()
