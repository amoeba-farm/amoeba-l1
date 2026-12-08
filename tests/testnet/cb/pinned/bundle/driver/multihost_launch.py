"""The gateway's side of validators on separate hosts (multihost.py re-exports these).

The launcher that asks the agents to start a run's endpoints (Remote, Launcher, input_specs) and a gateway's services
on other hosts (RemoteService, Services).
"""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time

from multihost_roster import Roster
from multihost_channel import Channel
from multihost_hub import sha256_file, side_files


# ---------------------------------------------------------------- the launcher's half


class Remote:
    """An endpoint on some host, started through the hub; poll/terminate/wait like a Popen."""

    def __init__(self, launcher, role):
        self.launcher, self.role = launcher, role
        self.returncode = None
        self.pid = None

    def poll(self):
        if self.returncode is None:
            self.returncode = self.launcher.exit_code(self.role)
        return self.returncode

    def terminate(self):
        self.launcher.stop([self.role])

    def kill(self):
        self.launcher.stop([self.role], sig=9)

    def wait(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if end is not None and time.monotonic() > end:
                raise subprocess.TimeoutExpired('remote endpoint', timeout)
            time.sleep(0.05)
        return self.returncode


class Launcher:
    """The launcher's (cb_term_bridge_process_gpu.run) half: begins a run at the hub, has every endpoint started by
    its host's agent, and reports their exits. `roster_ref` names one pipeline (PATH, or PATH#M of a roster with several
    markets). An endpoint on another host than the hub's gets its side files placed there (side_files); where each one
    runs is written to the run directory (multihost.json: checkpoints stay on their hosts)."""

    def __init__(self, roster_ref, directory, absent=(), script=None):
        self.roster = Roster.load(roster_ref)
        if self.roster.markets is not None:
            raise ValueError(f'roster: {roster_ref} has several markets; name one (PATH#M)')
        self.script = Path(script or Path(__file__).resolve().parent / 'cb_term_bridge_process_gpu.py')
        self.rid = f'{time.strftime("%Y%m%dT%H%M%S")}-{secrets.token_hex(4)}'
        self.directory = Path(directory)
        self.channel = Channel(self.roster.key(), (self.roster.bind(self.roster.hub['host']), 0),
                               on_message=self._message, lost_after_s=self.roster.lost_after_s)
        self.session = self.channel.connect(self.roster.hub_address(self.roster.hub['host']), f'launcher@{self.rid}',
                                            timeout=30)
        self.exits, self.why, self.pids, self.places = {}, {}, {}, {}
        self.lock = threading.Lock()
        self.channel.send(self.session, 'run-begin', run=self.rid, directory=str(self.directory), absent=list(absent),
                          market=self.roster.market_id)
        self.channel.flush(self.session, timeout=30)

    def roster_arg(self):
        """The endpoints' --roster: the agent's own roster path, and this run's market."""
        return '{roster}' + (f'#{self.roster.market_id}' if self.roster.market_id is not None else '')

    def _message(self, session, header, payload):
        if header.get('run') != self.rid:
            return
        if header['t'] == 'started':
            self.pids[header['role']] = header.get('pid')
            with self.lock:
                self.places[header['role']] = dict(host=header.get('host'), dir=header.get('dir'))
                places = dict(self.places)
            try:
                text = json.dumps(dict(run=self.rid, roster=self.roster.ref(), market=self.roster.market_id,
                                       endpoints={str(v): p for v, p in sorted(places.items())}), indent=1)
                draft = self.directory / 'multihost.json.tmp'
                draft.write_text(text + '\n')
                draft.replace(self.directory / 'multihost.json')
            except OSError:
                pass
        if header['t'] == 'exit':
            with self.lock:
                self.exits[header['role']] = header['code']
                if header.get('why'):
                    self.why[header['role']] = header['why']
            if header.get('why'):
                print(json.dumps(dict(remote_endpoint=header['role'], code=header['code'], why=header['why'])),
                      file=sys.stderr, flush=True)

    def exit_code(self, role):
        with self.lock:
            code = self.exits.get(role)
        if code is None and self.channel.lost(self.session):
            return -1000            # the hub is gone: so is the run
        return code

    def launch(self, role, argv, env, inputs=(), keys=None):
        e = self.roster.endpoints[role]
        script = self.script
        env = dict(env, CUDA_VISIBLE_DEVICES=str(e['card']))
        mirrors = []
        if e['host'] != self.roster.hub['host']:
            env, side_inputs, mirrors = side_files(env, self.directory, self.roster.market_id, role)
            inputs = [*inputs, *side_inputs]
        self.channel.send(self.session, 'launch', run=self.rid, role=role, host=e['host'], argv=argv, env=env,
                          inputs=list(inputs), keys=keys, script=str(script), directory=str(self.directory),
                          market=self.roster.market_id, mirrors=mirrors,
                          bundle=sha256_file(script.parent.parent / 'SHA256SUMS')
                          if (script.parent.parent / 'SHA256SUMS').is_file() else None)
        return Remote(self, role)

    def stop(self, roles, sig=15):
        self.channel.send(self.session, 'stop', run=self.rid, roles=list(roles), sig=sig, market=self.roster.market_id)

    def close(self):
        self.channel.send(self.session, 'run-end', run=self.rid)
        self.channel.flush(self.session, timeout=5)
        self.channel.close()


def input_specs(directory, hints=None, skip=('keys',)):
    """Every public file under a genesis directory as a launch input (name, sha256, size, hint, serve): an agent takes
    it from the hint path on its host when the bytes match, else the hub sends it (from `serve`, the launcher's own
    file). Never anything under keys/."""
    directory, out = Path(directory), []
    for path in sorted(directory.rglob('*')):
        rel = path.relative_to(directory)
        if not path.is_file() or rel.parts[0] in skip or path.suffix in ('.key', '.seed'):
            continue
        hint = (hints or {}).get(str(rel), str(path))
        out.append(dict(name=str(rel), sha256=sha256_file(path), size=path.stat().st_size, hint=hint, serve=str(path)))
    return out


# ---------------------------------------------------------------- a gateway's services on other hosts


class RemoteService:
    """A host service started through the hub (Services.start): poll/terminate/kill/wait like a Popen."""

    def __init__(self, services, sid, nonce):
        self.services, self.sid, self.nonce = services, sid, nonce
        self.returncode = None

    def poll(self):
        if self.returncode is None:
            self.returncode = self.services.exit_code(self.sid, self.nonce)
        return self.returncode

    def terminate(self):
        self.services.stop(self.sid, self.nonce)

    def kill(self):
        self.services.stop(self.sid, self.nonce, sig=9)

    def wait(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if end is not None and time.monotonic() > end:
                raise subprocess.TimeoutExpired('remote service', timeout)
            time.sleep(0.05)
        return self.returncode


class Services:
    """A gateway's client of the hub for its long-lived processes on other hosts (oracle_gateway.py: each validator's
    oracle service beside it): start (the host's agent runs it; `mirrors` keep its files and the gateway's in step),
    stop, and questions to a host's agent (`ask`: an oracle note key's public half). The hub stops them when this
    client is lost; a start with the same id replaces the running one."""

    def __init__(self, roster_ref, name='gateway'):
        self.roster = Roster.load(str(roster_ref).partition('#')[0])
        host = self.roster.hub['host']
        self.channel = Channel(self.roster.key(), (self.roster.bind(host), 0), on_message=self._message,
                               lost_after_s=self.roster.lost_after_s)
        self.session = self.channel.connect(self.roster.hub_address(host),
                                            f'owner@{name}-{os.getpid()}-{secrets.token_hex(3)}', timeout=30)
        self.lock = threading.Condition()
        self.exits, self.answers = {}, {}

    def _message(self, session, header, payload):
        with self.lock:
            if header['t'] == 'service-exit':
                self.exits[(header['sid'], header.get('nonce'))] = header.get('code')
                if header.get('why'):
                    print(json.dumps(dict(remote_service=header['sid'], code=header.get('code'), why=header['why'])),
                          file=sys.stderr, flush=True)
            elif header['t'] == 'answer':
                self.answers[header['id']] = header.get('reply')
            self.lock.notify_all()

    def lost(self):
        return self.channel.lost(self.session)

    def start(self, sid, host, argv, cwd='{oracle}', mirrors=(), log=None):
        nonce = secrets.token_hex(6)
        self.channel.send(self.session, 'service-start', sid=sid, host=host, argv=list(argv), cwd=cwd,
                          mirrors=list(mirrors), log=log, nonce=nonce)
        return RemoteService(self, sid, nonce)

    def stop(self, sid, nonce=None, sig=15):
        self.channel.send(self.session, 'service-stop', sid=sid, nonce=nonce, sig=sig)

    def exit_code(self, sid, nonce):
        with self.lock:
            code = self.exits.get((sid, nonce))
        if code is None and self.lost():
            return -1000
        return code

    def ask(self, host, op, timeout=60, **fields):
        qid = secrets.token_hex(8)
        self.channel.send(self.session, 'ask', id=qid, host=host, op=op, **fields)
        end = time.monotonic() + timeout
        with self.lock:
            while qid not in self.answers:
                left = end - time.monotonic()
                if left <= 0 or self.lost():
                    raise TimeoutError(f'{host} did not answer {op}')
                self.lock.wait(min(left, 0.1))
            reply = self.answers.pop(qid)
        if not isinstance(reply, dict) or reply.get('error'):
            raise RuntimeError(f'{host}: {op}: {(reply or {}).get("error") if isinstance(reply, dict) else reply}')
        return reply

    def close(self):
        self.channel.flush(self.session, timeout=5)
        self.channel.close()
