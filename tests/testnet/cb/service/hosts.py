#!/usr/bin/env python3
"""The L1 service on four hosts, one validator a host (docs/runtime.md, section 1; docs/run-a-testnet.md).

One hosts file describes the deployment; this tool, run on the first host (the gateway's), turns it into the roster
and starts, stops and checks every host's part over ssh. start.sh then runs the service on the first host with
L1SVC_ROSTER=DIR/roster.json in $L1SVC/service.env.

The hosts file (plain text; `#` starts a comment):

    dir=/opt/l1                  # $L1SVC on every host: the same path everywhere (default: this tool's L1SVC)
    budget=16                    # UDP ports each host publishes (default: a host's mapped= count, else no limit)
    stripes=3                    # a follower's body sockets a market (TC_TERM_BRIDGE_RX_STRIPES; default the most
                                 # that fit the budget, at most 14)
    relay=1                      # the follower relay's ports (default on; relay=0 frees one a market a host)
    markets=RAMX,NANDX,BATX      # the markets every host runs (default all three)
    key=/opt/l1/control.key      # the control channel's key, the same file on every host (default DIR/control.key)
    lost_after_s=10              # a host silent this long is lost (default 10)
    host v0 ssh=local      advertise=198.51.100.7 ports=41000 mapped=20172,20192,...
    host v1 ssh=node1      advertise=198.51.100.7 ports=41100
    host v2 ssh=node2      advertise=192.0.2.44   ports=41200 card=0
    host v3 ssh=root@203.0.113.9:2222 advertise=203.0.113.9 ports=41300

Four `host` lines in validator order: the first runs every market's leader and observer, the gateway (service.py)
and the hub; host i runs validator i of every market and key holder i. Per host: `ssh` (an ssh destination or alias as
this host reaches it, user@address:port, or `local` for this host), `advertise` (the address the other hosts send to),
`ports` (its first container port: hosts behind one public address need ranges that do not overlap), optionally
`mapped` (the published port of each container port from `ports` on, comma-separated, when a NAT publishes them under
other numbers, as a rented host's Docker does; default the same numbers), `card` (default 0), `bind` (default 0.0.0.0), `local`
(default 127.0.0.1), `dir` (its $L1SVC when it differs; the bundle must still be at the same path everywhere),
`budget` (its published UDP ports). The published ports a host needs: the first 5 a market + 1 (the hub; each
leader's API socket is not published: only the gateway, on that host, sends to it), the others (stripes + 2) a
market; 4 and (stripes + 1) without the relay (`hosts.py plan`: refused when a host is over its budget).

On each host the same names as start.sh (L1SVC_ROSTER) uses: DIR/roster.json, DIR/validator-keys/
(holder v: holder-v.pid), DIR/mh-agent.pid and DIR/mh-agent/ (the agent's folder: runs, kept files, oracle services),
DIR/mh-hub.pid (host 0) and its holder proxy DIR/validator-keys-proxy/.

    hosts.py plan HOSTS                      each host's published ports and count against its budget (exit 1:
                                             a host over its budget)
    hosts.py fits HOSTS                      which market sets fit every host's budget (with and without the relay),
                                             and the largest
    hosts.py roster HOSTS [--markets M] [--out FILE]
                                             write the roster (default DIR/roster.json) of the markets (the file's
                                             markets=, or --markets RAMX,NANDX / 1,2); plan and up take --markets too
    hosts.py key HOSTS                       the control key: made on the first host if missing, copied to the
                                             others (mode 600; never printed)
    hosts.py sync HOSTS PATH...              copy paths under DIR (the source tree, bundles, ref/, the worm's files,
                                             tensor-oracle-svc) from this host to the others, at the same paths
    hosts.py up HOSTS --bundle B [--holders] every host: its key holder (--holders), its agent; the first host also
                                             the hub (its holder proxy in DIR/validator-keys-proxy). What runs is left
                                             running (stop first to change its arguments); then start.sh with
                                             L1SVC_ROSTER=DIR/roster.json on the first host
    hosts.py down HOSTS [--holders]          stop the agents and the hub (and the key holders: their keys are gone)
    hosts.py status HOSTS                    each host's processes (JSON lines); exit 1 if one is missing
    hosts.py pull-checkpoints HOSTS STATE_DIR
                                             every term's checkpoints from the hosts that wrote them into the term's
                                             run directory (before --recover-checkpoint: they stay on their hosts)

Nothing here prints key material: the control key and the validators' keys are files of mode 600 and stay files.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pinned/bundle/driver'))
import multihost as MH  # noqa: E402

MARKET_IDS = {'RAMX': 1, 'NANDX': 2, 'BATX': 3}
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=15']


class Hosts:
    def __init__(self, path):
        self.path = Path(path)
        self.settings = dict(dir=os.environ.get('L1SVC', '/root/l1svc'), stripes='', markets='RAMX,NANDX,BATX',
                             lost_after_s='10', budget='', relay='1')
        self.hosts = []
        for n, raw in enumerate(self.path.read_text().splitlines(), 1):
            line = raw.split('#', 1)[0].strip()
            if not line:
                continue
            words = line.split()
            if words[0] == 'host':
                if len(words) < 2:
                    raise ValueError(f'{path}:{n}: host NAME key=value...')
                h = dict(name=words[1])
                for w in words[2:]:
                    k, eq, v = w.partition('=')
                    if not eq or k not in ('ssh', 'advertise', 'ports', 'mapped', 'card', 'bind', 'local', 'dir',
                                           'budget'):
                        raise ValueError(f'{path}:{n}: unknown host field {w}')
                    h[k] = v
                for k in ('ssh', 'advertise', 'ports'):
                    if k not in h:
                        raise ValueError(f'{path}:{n}: host {h["name"]} needs {k}=')
                h['ports'] = int(h['ports'])
                if 'mapped' in h:
                    h['mapped'] = [int(p) for p in h['mapped'].split(',') if p]
                self.hosts.append(h)
            else:
                k, eq, v = line.partition('=')
                if not eq or k.strip() not in ('dir', 'stripes', 'markets', 'key', 'lost_after_s', 'budget', 'relay'):
                    raise ValueError(f'{path}:{n}: unknown setting {line}')
                self.settings[k.strip()] = v.strip()
        if len(self.hosts) != 4:
            raise ValueError(f'{path}: four host lines, one validator each ({len(self.hosts)} given)')
        self.dir = self.settings['dir']
        self.key = self.settings.get('key') or f'{self.dir}/control.key'
        self.stripes = int(self.settings['stripes']) if self.settings['stripes'] else None    # default: the most that fit
        self.budget = int(self.settings['budget']) if self.settings['budget'] else None
        self.relay = self.settings['relay'] not in ('0', 'off', 'no')
        self.symbols = [m.strip().upper() for m in self.settings['markets'].split(',') if m.strip()]
        unknown = [m for m in self.symbols if m not in MARKET_IDS]
        if unknown or not self.symbols:
            raise ValueError(f'{path}: markets are some of {",".join(MARKET_IDS)} ({unknown})')
        self.markets = [MARKET_IDS[m] for m in self.symbols]
        self.first = self.hosts[0]
        for h in self.hosts:
            h.setdefault('dir', self.dir)

    def roster_data(self):
        return MH.layout_roster(self.hosts, self.markets, self.key, stripes=self.stripes,
                                lost_after_s=float(self.settings['lost_after_s']), relay=self.relay, budget=self.budget)

    @property
    def roster_path(self):
        return f'{self.first["dir"]}/roster.json'

    def plan(self):
        """Each host's published ports (and the leader's unpublished API sockets): raises ValueError when a host is
        over its budget (a host line's budget=, else its mapped= count, else the file's budget=)."""
        roster = MH.Roster(self.roster_data())
        view = next(iter(roster.markets.values()))
        stripes = len(view.endpoints[1]['body'])
        out = []
        for v, h in enumerate(self.hosts):
            p = roster.published_ports(h['name'])
            local = sorted(int(x.endpoints[0]['body'][0]) for x in roster.markets.values()) if v == 0 else []
            mapped = h.get('mapped')
            budget = int(h['budget']) if h.get('budget') else len(mapped) if mapped else self.budget
            out.append(dict(host=h['name'], validator=v, role='leaders, observers, gateway, hub' if v == 0 else
                            f'validator {v}', published=len(p), budget=budget, stripes=stripes, relay=self.relay,
                            ports=p, unpublished=local,
                            to=[roster.published(h['name'], x) for x in p] if mapped else 'the same'))
        return out


def run_on(h, script, check=True, capture=True, stdin=None):
    """`script` (bash) on host h: locally for ssh=local, else over ssh."""
    if h['ssh'] == 'local':
        cmd = ['bash', '-c', script]
    else:
        target, port = h['ssh'], None
        if ':' in target and '@' in target:
            target, _, port = target.rpartition(':')
        cmd = SSH + (['-p', port] if port else []) + [target, 'bash -c ' + shlex.quote(script)]
    return subprocess.run(cmd, check=check, text=stdin is None or isinstance(stdin, str), input=stdin,
                          capture_output=capture)


def rsync_target(h, path):
    """(rsync's -e shell or None for this host, the destination or source)."""
    if h['ssh'] == 'local':
        return None, path
    target, port = h['ssh'], None
    if ':' in target and '@' in target:
        target, _, port = target.rpartition(':')
    shell = ' '.join(SSH + (['-p', port] if port else []))
    return shell, f'{target}:{path}'


def cmd_fits(hf, args):
    """Which market sets fit every host's budget: each set (with and without the relay), its stripes and the published
    ports of the busiest host. The largest set that fits is the one to run (markets= or --markets)."""
    import itertools
    symbols = list(MARKET_IDS)
    best = None
    for n in range(len(symbols), 0, -1):
        for subset in itertools.combinations(symbols, n):
            for relay in (True, False):
                hf.symbols, hf.markets, hf.relay = list(subset), [MARKET_IDS[m] for m in subset], relay
                try:
                    rows = hf.plan()
                except ValueError as error:
                    print(json.dumps(dict(markets=','.join(subset), relay=relay, fits=False, why=str(error))))
                    continue
                print(json.dumps(dict(markets=','.join(subset), relay=relay, fits=True, stripes=rows[0]['stripes'],
                                      published={r['host']: r['published'] for r in rows},
                                      budget={r['host']: r['budget'] for r in rows})))
                if best is None:
                    best = dict(markets=','.join(subset), relay=relay, stripes=rows[0]['stripes'])
    print(json.dumps(dict(largest=best)))
    return 0 if best else 1


def cmd_plan(hf, args):
    try:
        rows = hf.plan()
    except ValueError as error:
        print(json.dumps(dict(refused=str(error))))
        return 1
    for row in rows:
        print(json.dumps(row))
    return 0


def cmd_roster(hf, args):
    data = hf.roster_data()
    out = Path(args.out or hf.roster_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    draft = out.with_suffix('.tmp')
    draft.write_text(json.dumps(data, indent=1) + '\n')
    draft.replace(out)
    print(json.dumps(dict(roster=str(out), markets=hf.markets, hub=data['hub'], digest=MH.Roster(data).digest()[:16])))
    return 0


def cmd_key(hf, args):
    """The control key: made on the first host (multihost.py make-key) if missing, then copied to the others through
    a pipe (never printed or put on a command line)."""
    first = hf.first
    run_on(first, f'test -f {shlex.quote(hf.key)} || {{ mkdir -p "$(dirname {shlex.quote(hf.key)})"; '
                  f'python3 -B {shlex.quote(str(HERE.parent / "pinned/bundle/driver/multihost.py"))} make-key '
                  f'{shlex.quote(hf.key)}; }}')
    data = run_on(first, f'cat {shlex.quote(hf.key)}', stdin=None).stdout
    for h in hf.hosts[1:]:
        run_on(h, f'umask 077; mkdir -p "$(dirname {shlex.quote(hf.key)})"; cat > {shlex.quote(hf.key)}.tmp && '
                  f'chmod 600 {shlex.quote(hf.key)}.tmp && mv {shlex.quote(hf.key)}.tmp {shlex.quote(hf.key)}', stdin=data)
    print(json.dumps(dict(key=hf.key, hosts=[h['name'] for h in hf.hosts])))
    return 0


def cmd_sync(hf, args):
    """Paths under DIR from this host to the others (rsync, same paths; keys are excluded)."""
    for p in args.paths:
        p = os.path.abspath(p)
        if not (p + '/').startswith(hf.dir.rstrip('/') + '/'):
            raise SystemExit(f'{p}: not under {hf.dir}')
        for h in hf.hosts[1:]:
            run_on(h, f'mkdir -p {shlex.quote(os.path.dirname(p))}')
            shell, dest = rsync_target(h, os.path.dirname(p) + '/')
            if shell is None:
                continue                # this host: already there
            subprocess.run(['rsync', '-a', '--delete', '--exclude=*.key', '--exclude=*.seed', '--exclude=.localnet/',
                            '-e', shell, p, dest], check=True)
        print(json.dumps(dict(synced=p, to=[h['name'] for h in hf.hosts[1:]])))
    return 0


def host_script(hf, v, args):
    """What `up` runs on host v: its key holder, its agent, and on the first host the hub; each only when not running
    (the names start.sh uses, so whichever starts it first, the other leaves it)."""
    h = hf.hosts[v]
    d = h['dir']
    driver = f'{args.bundle}/driver'
    agent = (f'python3 -B {driver}/multihost.py agent --roster {d}/roster.json --host {h["name"]} --workdir {d}/mh-agent '
             f'--holders {d}/validator-keys')
    hub = f'python3 -B {driver}/multihost.py hub --roster {d}/roster.json --holder-proxy {d}/validator-keys-proxy'
    holder = (f'TRAFFIC_FALCON_LIB={d}/ref/falcon-reference.so python3 -B {driver}/validator_keys.py serve '
              f'--dir {d}/validator-keys --validator {v} --card {h.get("card", "0")} '
              f'--cubin {args.bundle}/bin/key-holder-3060.cubin')
    # The oracle ring folders ({oracle}/m<market>, the agent's default {oracle} = workdir/oracle): an endpoint acknowledges
    # its ring file there at its start, before any oracle service has run on this host (once seen: every
    # follower's first term failed "No such file or directory ... ring-1.bin.posted.tmp"; the loopback check shares one
    # filesystem, so it never saw it).
    rings = ' '.join(f'mh-agent/oracle/m{m}' for m in sorted(set(MARKET_IDS.values())))
    lines = ['set -u', f'cd {shlex.quote(d)}', 'mkdir -p -m 700 validator-keys', f'mkdir -p {rings}',
             'alive() { [[ -f $1 ]] && kill -0 "$(cat "$1")" 2>/dev/null; }',
             # start NAME COMMAND: unless NAME runs
             'start() { local n=$1; shift; if alive "$n.pid"; then echo "{\\"$n\\": \\"running\\"}"; return; fi; '
             'setsid nohup bash -c "$*" >> "$n.log" 2>&1 < /dev/null & echo $! > "$n.pid"; '
             'echo "{\\"$n\\": \\"started\\"}"; }']
    if args.holders:
        # The key holder keeps its keys in memory only: it is never restarted here while it answers.
        lines.append(f'python3 -B {driver}/validator_keys.py public --dir {d}/validator-keys --validator {v} '
                     f'> /dev/null 2>&1 || {{ setsid nohup bash -c {shlex.quote(holder)} >> {d}/key-holders.log 2>&1 '
                     f'< /dev/null & echo $! > {d}/validator-keys/holder-{v}.pid; echo \'{{"holder": "started"}}\'; }}')
    if v == 0:
        lines.append(f'start mh-hub {shlex.quote(hub)}')
        lines.append('sleep 1')
    lines.append(f'start mh-agent {shlex.quote(agent)}')
    return '\n'.join(lines)


def cmd_up(hf, args):
    data = hf.roster_data()
    text = json.dumps(data, indent=1) + '\n'
    failed = 0
    for v, h in enumerate(hf.hosts):
        # the same roster on every host (written whole, then renamed)
        path = f'{h["dir"]}/roster.json'
        run_on(h, f'mkdir -p {shlex.quote(h["dir"])} && cat > {path}.tmp && mv {path}.tmp {path}', stdin=text)
    for v, h in enumerate(hf.hosts):
        r = run_on(h, host_script(hf, v, args), check=False)
        out = [json.loads(line) for line in r.stdout.splitlines() if line.startswith('{')]
        print(json.dumps(dict(host=h['name'], validator=v, code=r.returncode, **{k: x for o in out for k, x in o.items()},
                              **({'error': r.stderr.strip()[-300:]} if r.returncode else {}))), flush=True)
        failed += r.returncode != 0
    return 1 if failed else 0


def cmd_down(hf, args):
    for v, h in enumerate(hf.hosts):
        names = ['mh-agent'] + (['mh-hub'] if v == 0 else [])
        script = f'cd {shlex.quote(h["dir"])} 2>/dev/null || exit 0; ' + ' '.join(
            f'[[ -f {n}.pid ]] && kill "$(cat {n}.pid)" 2>/dev/null; rm -f {n}.pid;' for n in names)
        if args.holders:
            script += (f' [[ -f validator-keys/holder-{v}.pid ]] && kill "$(cat validator-keys/holder-{v}.pid)" '
                       f'2>/dev/null; rm -f validator-keys/holder-{v}.pid;')
        r = run_on(h, script + ' true', check=False)
        print(json.dumps(dict(host=h['name'], stopped=names + (['holder'] if args.holders else []), code=r.returncode)))
    return 0


def cmd_status(hf, args):
    missing = 0
    for v, h in enumerate(hf.hosts):
        names = ['mh-agent'] + (['mh-hub'] if v == 0 else [])
        script = (f'cd {shlex.quote(h["dir"])} 2>/dev/null || {{ echo "{{}}"; exit 0; }}; ' +
                  'printf "{"; ' + ' '.join(
                      f'if [[ -f {n}.pid ]] && kill -0 "$(cat {n}.pid)" 2>/dev/null; then printf \'"{n}": true, \'; '
                      f'else printf \'"{n}": false, \'; fi;' for n in names) +
                  f' if python3 -B -c "import socket,sys; s=socket.socket(socket.AF_UNIX); s.settimeout(2); '
                  f's.connect(\'validator-keys/validator-{v}.sock\')" 2>/dev/null; then printf \'"holder": true\'; '
                  f'else printf \'"holder": false\'; fi; echo "}}"')
        r = run_on(h, script, check=False)
        try:
            row = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            row = dict(error=(r.stderr or r.stdout).strip()[-300:])
        missing += not all(row.get(n) for n in names)
        print(json.dumps(dict(host=h['name'], validator=v, **row)))
    return 1 if missing else 0


def cmd_pull_checkpoints(hf, args):
    """Every term's checkpoints written on other hosts into the term's run directory (multihost.json says where each
    validator ran). Only checkpoints: the term's exports and statements already came back through the hub."""
    state = Path(args.state_dir)
    by_name = {h['name']: h for h in hf.hosts}
    pulled = 0
    for record in sorted(state.glob('markets/*/terms/*/run/multihost.json')):
        run = record.parent
        places = json.loads(record.read_text()).get('endpoints', {})
        for v, place in sorted(places.items()):
            h = by_name.get(place.get('host'))
            if h is None or h is hf.first or int(v) > 3 or not place.get('dir'):
                continue
            shell, src = rsync_target(h, place['dir'] + '/checkpoints/')
            (run / 'checkpoints').mkdir(exist_ok=True)
            r = subprocess.run(['rsync', '-a', '--exclude=*.key', '--exclude=*.seed', *(['-e', shell] if shell else []),
                                src, str(run / 'checkpoints') + '/'], capture_output=True, text=True)
            pulled += r.returncode == 0
            print(json.dumps(dict(run=str(run), validator=int(v), host=h['name'], code=r.returncode,
                                  **({'error': r.stderr.strip()[-200:]} if r.returncode else {}))))
    print(json.dumps(dict(pulled=pulled)))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('plan', 'fits', 'roster', 'key', 'sync', 'up', 'down', 'status', 'pull-checkpoints'):
        p = sub.add_parser(name)
        p.add_argument('hosts', type=Path)
        if name in ('plan', 'roster', 'up'):
            p.add_argument('--markets', help='the markets to run, e.g. NANDX or RAMX,NANDX or 1,2 (default the file\'s '
                                             'markets=)')
        if name == 'roster':
            p.add_argument('--out')
        if name == 'sync':
            p.add_argument('paths', nargs='+')
        if name == 'up':
            p.add_argument('--bundle', required=True, help='the bundle every host runs (the same path everywhere)')
            p.add_argument('--holders', action='store_true', help='each host\'s key holder (production keys)')
        if name == 'down':
            p.add_argument('--holders', action='store_true', help='the key holders too (their keys are gone)')
        if name == 'pull-checkpoints':
            p.add_argument('state_dir')
    args = ap.parse_args()
    hf = Hosts(args.hosts)
    if getattr(args, 'markets', None):
        ids = {str(i): s for s, i in MARKET_IDS.items()}
        hf.symbols = [ids.get(m.strip(), m.strip().upper()) for m in args.markets.split(',') if m.strip()]
        if not hf.symbols or any(m not in MARKET_IDS for m in hf.symbols):
            raise SystemExit(f'--markets: some of {",".join(MARKET_IDS)} or their ids 1-3 ({args.markets})')
        hf.markets = [MARKET_IDS[m] for m in hf.symbols]
    sys.exit({'plan': cmd_plan, 'fits': cmd_fits, 'roster': cmd_roster, 'key': cmd_key, 'sync': cmd_sync, 'up': cmd_up,
              'down': cmd_down, 'status': cmd_status, 'pull-checkpoints': cmd_pull_checkpoints}[args.cmd](hf, args))


if __name__ == '__main__':
    main()
