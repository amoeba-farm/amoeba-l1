#!/usr/bin/env python3
"""Validators on separate hosts (docs/runtime.md).

Without a roster nothing here runs: the launcher and the endpoints coordinate through one run directory, as before.
With one (`--roster FILE`, the same file on every host), each validator runs on its own machine:

- **The roster** (Roster) is static: each host's advertised address (its LAN address, as other hosts reach it), the
  address its own processes use for each other (loopback), its bind address, and the map from container ports to the
  ports its NAT publishes; each endpoint's host, card and container ports; the hub. Peers address an endpoint by
  viewer: on its own host at (local, container port), elsewhere at (advertised, mapped port), and expect its datagrams
  from (advertised, container port): Docker's MASQUERADE keeps the container port as the source (measured on rented
  hosts, 1 December). The card compares (address, source port) exactly, so the roster says where every peer is seen
  from every viewer (Roster.peer).
- **The control channel** (Channel) is one UDP port on the hub's host. Everything else connects to it as a client
  (agents, endpoints, the launcher), so nothing else needs a published port: replies follow the client's NAT mapping.
  Every datagram carries a truncated HMAC-SHA256 under the deployment's control key (a file of the operator's, mode
  0600, the same on every host; never on the wire). A client joins by challenge and response, so a recorded join does
  not take over a member; messages of a session are acknowledged, resent until acknowledged, and delivered once and in
  order; files go in chunks under the same rule.
- **The hub** (Hub, `multihost.py hub`) is long-lived on the gateway's host. Per run (a term, or a bench rung) it keeps
  what the run directory used to: the identities (public-{v}.json), ready-{v}, done-{v}, end-chain.json, and it writes
  them into the launcher's run directory, where the gateway and the audits read them as before. It forwards the
  gateway's end-position and terminal files to the endpoints as messages, serves the handover lock of
  next-validators.json to drivers on other hosts (it holds the gateway's flock until the driver's end statement is in
  the run directory), and writes the files each agent ships back (results, state exports, end statements, disk
  health, progress) into the run directory. It also proxies the key holders' public operations (`public`, `grant`;
  never `issue`) as Unix sockets, so genesis.py and the gateway reach holders on other hosts unchanged.
- **The agent** (Agent, `multihost.py agent`) is long-lived on every host with endpoints. It starts the endpoints the
  launcher asks for (only the bundle's own endpoint script, with TC_/CUDA_ switches), in its own run directory (the
  hub's directory on the hub's host), stops them on request, ships their output files and exit codes back, and stops
  them when the hub is lost.
- **The endpoint** (Link) sends its identity, ready, done and the leader's end through the hub and receives the roster,
  the barriers, the gateway's end and terminal and the leader's end as messages, not files.

Nothing on the validators' data path goes through here: the hub only sees setup, the term's end and the outputs.
"""
import argparse
import base64
import collections
import contextlib
import fcntl
import fnmatch
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib


# This file is the entry point; its code is split by topic into the modules below (tensor/release/docs/code-map.md).
# Every name they define is re-exported here, so `from multihost import NAME` works as before.
from multihost_roster import (  # noqa: F401
    FORMAT, Roster, make_key, make_roster, leader_block, follower_block, fit_stripes, layout_ports, layout_roster)
from multihost_channel import (  # noqa: F401
    MAGIC, TAG, CHUNK, WINDOW, RESEND_S, PING_S, pack, unpack, Session, Channel, FileLink, Link)
from multihost_hub import (  # noqa: F401
    OUTPUT_FILES, SIDE_FILES, MIRROR_KINDS, MIRROR_S, STOP_WAIT_S, NEVER_MIRRORED, _under, side_files, substitute,
    mirror_matches, MirrorSide, note_public, SERVICE_BINARIES, Run, Hub, Agent, sha256_file)
from multihost_launch import (  # noqa: F401
    Remote, Launcher, input_specs, RemoteService, Services)


_current = None


def current():
    """This endpoint process's Link, or None (one host)."""
    return _current


def endpoint_link(roster_path, role, run, directory):
    global _current
    if roster_path is None:
        return FileLink(directory, role)
    _current = Link(Roster.load(roster_path), role, run)
    return _current


# ---------------------------------------------------------------- command line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    h = sub.add_parser('hub', help='the control channel (on the gateway\'s host)')
    h.add_argument('--roster', type=Path, required=True)
    h.add_argument('--holder-proxy', type=Path, help='serve the remote key holders\' public operations here')
    a = sub.add_parser('agent', help='a host\'s endpoints')
    a.add_argument('--roster', type=Path, required=True)
    a.add_argument('--host', required=True)
    a.add_argument('--workdir', type=Path, required=True)
    a.add_argument('--holders', type=Path, help='this host\'s key holders\' socket directory')
    a.add_argument('--oracle-dir', type=Path, help='its oracle services\' directory ({oracle}; default WORKDIR/oracle)')
    k = sub.add_parser('make-key', help='a new control key file (mode 0600)')
    k.add_argument('path', type=Path)
    r = sub.add_parser('make-roster', help='write a validated 4-host bare-metal / --network host roster JSON')
    r.add_argument('--hosts', required=True, help='comma-separated 4 name=ip pairs (leader first)')
    r.add_argument('--key', type=Path, required=True, help='path to control key file on each host')
    r.add_argument('--stripes', type=int, help='follower body stripes (default 16; with --markets 14)')
    r.add_argument('--base-port', default='41000', help='starting UDP port (default 41000); with --markets one a host')
    r.add_argument('--relay', action='store_true', help='allocate relay ports for TC_TERM_BRIDGE_RELAY=1')
    r.add_argument('--cards', default='0,0,0,0,1', help='5 GPU indices for endpoints 0..4 (default 0,0,0,0,1)')
    r.add_argument('--markets', help='several markets on the same four hosts, one validator a host (e.g. 1,2,3): '
                                     'layout_roster\'s port plan, relay ports on, each host its own base when '
                                     '--base-port lists four (hosts behind one address); --cards then names each '
                                     'host\'s card (4 values, default 0,0,0,0). NAT-published ports: service/hosts.py')
    r.add_argument('--budget', type=int, help='with --markets: the UDP ports each host publishes; refused when a host '
                                              'needs more; the default stripes are the most that fit')
    r.add_argument('--out', type=Path, required=True, help='output roster JSON path')
    c = sub.add_parser('check', help='validate a roster and print each endpoint\'s peer table')
    c.add_argument('--roster', type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == 'make-key':
        make_key(args.path)
        return
    if args.cmd == 'make-roster' and args.markets:
        specs = [h.strip().split('=', 1) for h in args.hosts.split(',') if h.strip()]
        bases = [int(b) for b in str(args.base_port).split(',')]
        cards = [c.strip() for c in args.cards.split(',')] if args.cards != '0,0,0,0,1' else ['0'] * 4
        if len(specs) != 4 or len(bases) not in (1, 4) or len(cards) != 4:
            raise SystemExit('make-roster --markets: four name=ip hosts, one or four base ports, four cards')
        hosts = [dict(name=n, advertise=ip, ports=bases[i % len(bases)], card=cards[i]) for i, (n, ip) in enumerate(specs)]
        try:
            data = layout_roster(hosts, [int(m) for m in args.markets.split(',')], args.key, stripes=args.stripes,
                                 budget=args.budget)
        except ValueError as error:
            raise SystemExit(str(error))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2) + '\n')
        roster = Roster(data)
        stripes = len(next(iter(roster.markets.values())).endpoints[1]['body'])
        print(f'wrote {args.out} (markets {args.markets}, stripes {stripes}, relay)')
        for h in data['hosts']:
            p = roster.published_ports(h)
            print(json.dumps(dict(host=h, published=len(p), ports=p, budget=args.budget)))
        return
    if args.cmd == 'make-roster':
        data = make_roster([h.strip() for h in args.hosts.split(',') if h.strip()],
                           args.key, stripes=args.stripes or 16, base_port=int(args.base_port),
                           relay=args.relay, cards=[x.strip() for x in args.cards.split(',') if x.strip()])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, indent=2) + '\n')
        print(f'wrote {args.out} (stripes={args.stripes or 16}, relay={args.relay})')
        return
    roster = Roster.load(args.roster)
    if args.cmd == 'check':
        for market, view in roster.views().items():
            for viewer in range(5):
                row = dict(viewer=viewer, host=view.endpoints[viewer]['host'],
                           peers={v: view.peer(viewer, v) for v in range(5)},
                           stripes={v: view.stripes(viewer, v) for v in (1, 2, 3)})
                if market is not None:
                    row = dict(market=market, **row)
                if view.has_relay() and viewer < 4:
                    row['relay'] = view.relay_env(viewer)
                print(json.dumps(row))
        return
    if args.cmd == 'hub':
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        Hub(roster, args.holder_proxy)
        while True:
            time.sleep(3600)
    else:
        agent = Agent(roster, args.host, args.workdir, args.holders, args.oracle_dir)
        signal.signal(signal.SIGTERM, agent.stop)
        signal.signal(signal.SIGINT, agent.stop)
        agent.serve()


if __name__ == '__main__':
    main()
