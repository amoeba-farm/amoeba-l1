"""The roster of validators on separate hosts (multihost.py re-exports these; docs/runtime.md).

Roster: each host's addresses and port map, each endpoint's host, card and ports, the hub; make_key and make_roster;
the port layout of several markets on one roster (layout_ports, layout_roster).
"""
import collections
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import secrets


FORMAT = 'amoeba-l1-roster/v1'


# ---------------------------------------------------------------- roster


class Roster:
    """The static layout of a multihost deployment (the same JSON on every host).

    {"format": "amoeba-l1-roster/v1",
     "key": "ROSTER_DIR/control.key",                  # the control key file, on every host (mode 0600)
     "hub": {"host": "mh1", "port": 41005},             # the control channel: a container port of the hub's host
     "lost_after_s": 10,                                 # a member silent this long is lost (see Channel.lost)
     "hosts": {"mh1": {"advertise": "HOST_ADDRESS",      # how other hosts reach it
                       "local": "127.0.0.1",             # how its own processes reach each other (default)
                       "bind": "0.0.0.0",                # what its sockets bind (default)
                       "mapped": {"41000": 25267, ...}}, # container port -> published port (default: the same)
               ...},
     "endpoints": {"0": {"host": "mh1", "card": "0", "control": 41000, "body": [41001], "repair": 41002},
                   "1": {"host": "mh2", "card": "0", "control": 41000, "body": [41001, ..., 41015]},
                   ..., "4": {"host": "mh1", "card": "1", "control": 41003, "body": [41004]}}}

    Endpoint 4 is the observer; the bench client and the gateway run on the leader's host (its replies, its terminal,
    the client and leader GPU clock calibration). `body` is the body lane's sockets: one, or a follower's stripes.

    Several markets on the same hosts (service mode: one validator a host running every market): "markets" in place of
    "endpoints", {"1": {"endpoints": {...}}, "2": ...}, each market its own five endpoints on its own ports, one hub and
    one agent a host for all of them. Validator v is on the same host in every market (its key holder is there), and no
    port is used twice on a host across markets. A market's pipeline is the roster `PATH#M` (Roster.load, market()):
    the one-market view every endpoint, launcher and relay uses; the whole roster is what the hub and the agents load."""

    def __init__(self, data, path=None, market=None):
        self.data, self.path = data, path
        if data.get('format') != FORMAT:
            raise ValueError(f'roster: format must be {FORMAT}')
        self.hosts = data['hosts']
        self.hub = data['hub']
        self.lost_after_s = float(data.get('lost_after_s', 10))
        self.market_id = market
        self.markets = None
        if 'markets' in data:
            if 'endpoints' in data or market is not None:
                raise ValueError('roster: "endpoints" or "markets", not both')
            if not data['markets']:
                raise ValueError('roster: "markets" names no market')
            if self.hub['host'] not in self.hosts:
                raise ValueError('roster: the hub names an unknown host')
            base = {k: v for k, v in data.items() if k != 'markets'}
            self.markets = {int(m): Roster(dict(base, endpoints=spec['endpoints']), path, int(m))
                            for m, spec in sorted(data['markets'].items(), key=lambda kv: int(kv[0]))}
            first = next(iter(self.markets.values()))
            used = collections.defaultdict(list)
            for m, view in self.markets.items():
                if [view.endpoints[v]['host'] for v in range(5)] != [first.endpoints[v]['host'] for v in range(5)]:
                    raise ValueError(f'roster: market {m} places its validators on other hosts than market '
                                     f'{first.market_id} (validator v runs on one host, beside its key holder)')
                for v in range(5):
                    for p in view.ports(v):
                        used[(view.endpoints[v]['host'], p)].append(f'm{m}:{v}')
            used[(self.hub['host'], int(self.hub['port']))].append('hub')
            clash = {k: w for k, w in used.items() if len(w) > 1}
            if clash:
                raise ValueError(f'roster: ports used twice across markets {clash}')
            self.endpoints = None
            return
        self.endpoints = {int(k): v for k, v in data['endpoints'].items()}
        if sorted(self.endpoints) != [0, 1, 2, 3, 4]:
            raise ValueError('roster: endpoints 0..4 (four validators and the observer)')
        for v, e in self.endpoints.items():
            if e['host'] not in self.hosts:
                raise ValueError(f'roster: endpoint {v} names an unknown host {e["host"]}')
            if not e.get('body') or not isinstance(e['body'], list):
                raise ValueError(f'roster: endpoint {v} needs its body ports (a list)')
            if v != 1 and v != 2 and v != 3 and len(e['body']) != 1:
                raise ValueError(f'roster: only followers stripe their body lane (endpoint {v})')
        if self.hub['host'] not in self.hosts:
            raise ValueError('roster: the hub names an unknown host')
        if self.endpoints[4]['host'] != self.endpoints[0]['host'] or self.hub['host'] != self.endpoints[0]['host']:
            raise ValueError('roster: the hub (the gateway\'s host) and the observer run on the leader\'s host')
        used = collections.defaultdict(list)
        for v, e in self.endpoints.items():
            for p in self.ports(v):
                used[(e['host'], p)].append(v)
        used[(self.hub['host'], int(self.hub['port']))].append('hub')
        clash = {k: w for k, w in used.items() if len(w) > 1}
        if clash:
            raise ValueError(f'roster: ports used twice {clash}')
        local_only = self.local_only()
        for (host, port), _ in used.items():
            mapped = self.hosts[host].get('mapped')
            if mapped is not None and str(port) not in mapped and (host, port) not in local_only:
                raise ValueError(f'roster: {host} does not publish container port {port}')

    @classmethod
    def load(cls, ref):
        """A roster file, or one market's pipeline in it: `PATH#M` (a one-market roster is every market's)."""
        path, _, market = str(ref).partition('#')
        roster = cls(json.loads(Path(path).read_text()), Path(path))
        return roster.market(market) if market else roster

    def market(self, m):
        """Market m's pipeline: its one-market view (a one-market roster is its own, whatever m)."""
        if self.markets is None:
            return self
        if m is None or int(m) not in self.markets:
            raise ValueError(f'roster: no market {m} (it has {sorted(self.markets)}; name one as PATH#M)')
        return self.markets[int(m)]

    def ref(self):
        """How this pipeline is named on a command line: PATH, or PATH#M for one market of several."""
        return f'{self.path}#{self.market_id}' if self.market_id is not None else str(self.path)

    def views(self):
        """Every pipeline: {market: view}, or {None: self} for a one-market roster."""
        return dict(self.markets) if self.markets is not None else {None: self}

    def validator_host(self, v):
        """Validator v's host (the same in every market)."""
        return next(iter(self.views().values())).endpoints[v]['host']

    def endpoint_hosts(self):
        return {e['host'] for view in self.views().values() for e in view.endpoints.values()}

    def digest(self):
        return hashlib.sha256(json.dumps(self.data, sort_keys=True).encode()).hexdigest()

    def local_only(self):
        """(host, port) no other host sends to, so it needs no published port: the leader's API socket (its body
        lane) when it has a repair socket (every peer's lane 1 goes there) and the hub, the gateway and so the
        gateway's requests are on its host. Open clients off that host then reach the leader only through the gateway."""
        e0 = self.endpoints[0]
        if e0.get('repair') and self.hub['host'] == e0['host']:
            return {(e0['host'], int(e0['body'][0]))}
        return set()

    def published_ports(self, host):
        """The container ports of `host` other hosts send to (each needs a published port)."""
        out = {int(self.hub['port'])} if self.hub['host'] == host else set()
        for view in self.views().values():
            skip = view.local_only()
            out |= {p for v, e in view.endpoints.items() if e['host'] == host for p in view.ports(v)
                    if (host, p) not in skip}
        return sorted(out)

    def ports(self, v):
        e = self.endpoints[v]
        return ([int(e['control']), *map(int, e['body'])]
                + ([int(e['repair'])] if e.get('repair') else [])
                + ([int(e['relay'])] if e.get('relay') else []))

    def bind(self, host):
        return self.hosts[host].get('bind', '0.0.0.0')

    def local(self, host):
        return self.hosts[host].get('local', '127.0.0.1')

    def published(self, host, port):
        mapped = self.hosts[host].get('mapped')
        return int(mapped[str(port)]) if mapped is not None else int(port)

    def where(self, viewer_host, host, port):
        """(address, port) at which a process on viewer_host sends to container port `port` of `host`."""
        if viewer_host == host:
            return self.local(host), int(port)
        return self.hosts[host]['advertise'], self.published(host, port)

    def source(self, viewer_host, host):
        """The source address viewer_host sees on datagrams from `host` (its source ports are the container ports)."""
        return self.local(host) if viewer_host == host else self.hosts[host]['advertise']

    def peer(self, viewer, v):
        """Endpoint v as endpoint `viewer` reaches and recognises it: (address, [lane 0 port, lane 1 port],
        [lane 0 source port, lane 1 source port]) — the Peer of cb_term_bridge_process_gpu.endpoint. Lane 1 goes to
        the leader's repair socket when it has one, as on one host."""
        me, e = self.endpoints[viewer]['host'], self.endpoints[v]
        lane1 = int(e.get('repair') or e['body'][0])
        address, control = self.where(me, e['host'], e['control'])
        address1, body = self.where(me, e['host'], lane1)
        if address1 != address or self.source(me, e['host']) != address:
            raise ValueError('roster: one address an endpoint')
        return address, [control, body], [int(e['control']), int(e['body'][0])]

    def stripes(self, viewer, v):
        """Endpoint v's body stripe ports as `viewer` sends to them (the leader's card spreads bodies over them)."""
        me, e = self.endpoints[viewer]['host'], self.endpoints[v]
        return [self.where(me, e['host'], p)[1] for p in e['body']]

    def remote_followers(self):
        """Followers not co-located on the leader's host (co-located followers use loopback directly)."""
        h0 = self.endpoints[0]['host']
        return [v for v in (1, 2, 3) if self.endpoints[v]['host'] != h0]

    def has_relay(self):
        rem = self.remote_followers()
        return len(rem) >= 2 and all(self.endpoints[v].get('relay') for v in (0, *rem))

    def relay_env(self, viewer):
        """Environment variables wiring udp_bridge.cc's topology-aware Turbine body relay for validator `viewer`.
        Only followers on remote hosts enter the LAN relay ring: a follower co-located on the leader's
        host receives its bodies directly over loopback (0 LAN bytes), while remote followers split
        1/k of the body over LAN and cross-forward (over loopback if co-located on a 2x2 follower box)."""
        rem = self.remote_followers()
        if len(rem) < 2 or viewer not in (0, *rem):
            return {}
        if not self.has_relay():
            raise ValueError(f'roster: TC_TERM_BRIDGE_RELAY=1 requires a "relay" port on endpoints {[0, *rem]}')
        me = self.endpoints[viewer]['host']
        e0 = self.endpoints[0]
        leader_addr, leader_hb = self.where(me, e0['host'], e0['relay'])
        leader_body_src = int(e0['body'][0])
        peers = []
        for v in rem:
            ev = self.endpoints[v]
            addr, rport = self.where(me, ev['host'], ev['relay'])
            _, bport = self.where(me, ev['host'], ev['body'][0])
            peers.append(f'{v}:{addr}:{rport}:{bport}')
        env = dict(
            TC_BRIDGE_RELAY_MODE='leader' if viewer == 0 else 'follower',
            TC_BRIDGE_RELAY_SELF=str(viewer),
            TC_BRIDGE_RELAY_PORT=str(int(self.endpoints[viewer]['relay'])),
            TC_BRIDGE_RELAY_LEADER=f'{leader_addr}:{leader_body_src}:{leader_hb}',
            TC_BRIDGE_RELAY_PEERS=','.join(peers),
            TC_BRIDGE_RELAY_KEY_FILE=str(self.data['key']),
        )
        if viewer > 0 and os.environ.get('TC_BRIDGE_GSO') is None:
            env['TC_BRIDGE_GSO'] = '1'
        return env

    def hub_address(self, viewer_host):
        return self.where(viewer_host, self.hub['host'], self.hub['port'])

    def key(self):
        path = Path(self.data['key'])
        info = path.stat()
        if info.st_mode & 0o077:
            raise SystemExit(f'{path}: the control key must be mode 0600')
        raw = path.read_bytes().strip()
        if len(raw) < 32:
            raise SystemExit(f'{path}: the control key needs at least 32 bytes')
        return raw


def make_key(path):
    """A new control key file (32 random bytes, hex), mode 0600. Copy it to every host; never print it."""
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as out:
        out.write(secrets.token_hex(32) + '\n')


def make_roster(host_specs, key_path, stripes=16, base_port=41000, relay=False, cards=None, lost_after_s=10):
    """Build a bare-metal / --network host (no Docker NAT) 4-host roster JSON and validate it."""
    if len(host_specs) != 4:
        raise ValueError('make-roster requires exactly 4 host=ip entries (leader + 3 followers)')
    if not 1 <= stripes <= 64:
        raise ValueError('stripes must be 1..64')
    names, hosts = [], {}
    for spec in host_specs:
        if '=' not in spec:
            raise ValueError(f'host entry must be name=ip: {spec}')
        name, ip = spec.split('=', 1)
        ipaddress.IPv4Address(ip)
        names.append(name)
        hosts[name] = dict(advertise=ip, local='127.0.0.1', bind='0.0.0.0')
    card_list = [str(c) for c in (cards or ['0', '0', '0', '0', '1'])]
    if len(card_list) != 5:
        raise ValueError('cards must list 5 device indices (validators 0..3 and observer 4)')
    leader_ep = dict(host=names[0], card=card_list[0], control=base_port,
                     body=[base_port + 1], repair=base_port + 2)
    if relay:
        leader_ep['relay'] = base_port + 6
    endpoints = {'0': leader_ep}
    for v in (1, 2, 3):
        ep = dict(host=names[v], card=card_list[v], control=base_port,
                  body=[base_port + 1 + i for i in range(stripes)])
        if relay:
            ep['relay'] = base_port + 1 + stripes
        endpoints[str(v)] = ep
    endpoints['4'] = dict(host=names[0], card=card_list[4], control=base_port + 3, body=[base_port + 4])
    data = dict(format=FORMAT, key=str(key_path),
                hub=dict(host=names[0], port=base_port + 5),
                lost_after_s=lost_after_s, hosts=hosts, endpoints=endpoints)
    Roster(data)  # validate invariants
    return data


def leader_block(relay=True):
    """A market's published ports on the leaders' host: leader control, repair (, relay); observer control, body. The
    leader's API socket (its body lane) is not published: only the gateway, on the same host, sends to it."""
    return 5 if relay else 4


def follower_block(stripes, relay=True):
    """A market on a follower's host: control, `stripes` body sockets (, relay)."""
    return stripes + (2 if relay else 1)


def fit_stripes(budget, markets, relay=True):
    """The most body stripes a follower host can give each of `markets` markets within `budget` published ports."""
    return budget // markets - (2 if relay else 1)


def layout_ports(hosts, markets, stripes, relay=True):
    """The port plan of one validator a host and several markets (service mode): container ports each host uses,
    from its own base (`ports`), so hosts behind one public address never share a port (their routers keep source
    ports). Host 0 (the leader of every market, its observer, the gateway and the hub): market k's published ports at
    base + 5k (leader control, repair, relay; observer control, body; 4 without the relay), the hub after the last
    market, then each leader's API socket (unpublished: only the gateway, on host 0, sends to it). Host i > 0 (validator
    i of every market): market k at base + (stripes + 2)k (control, the stripes, relay; + 1 without the relay).
    Returns {host name: dict(published=[ports], local=[ports])}."""
    out, n = {}, len(markets)
    for i, h in enumerate(hosts):
        base = int(h['ports'])
        if i == 0:
            published = leader_block(relay) * n + 1
            out[h['name']] = dict(published=list(range(base, base + published)),
                                  local=list(range(base + published, base + published + n)))
        else:
            out[h['name']] = dict(published=list(range(base, base + follower_block(stripes, relay) * n)), local=[])
    return out


def layout_roster(hosts, markets, key_path, stripes=None, lost_after_s=10, relay=True, budget=None):
    """The roster of four hosts, one validator each, running every market in `markets` (ids), with the leader's repair
    socket (TC_TERM_SEPARATE_REPAIR_RX, the bundles' profile) and relay ports (unless relay=False). `hosts`: validator
    order, each {name, advertise, ports (its base container port), optionally card (default "0"), bind, local, mapped
    (a list of published ports in container port order from the base, or a {container: published} map; default the
    same), budget (its published UDP ports; default the length of `mapped`, else `budget`, else no limit)}.
    `stripes`: a follower's body sockets a market; default the most every follower host's budget allows (at most 14).
    A host over its budget is refused, with its port count."""
    if len(hosts) != 4:
        raise ValueError('layout: four hosts, one validator each (the first runs the leaders and the gateway)')
    markets = [int(m) for m in markets]
    if not markets or len(set(markets)) != len(markets):
        raise ValueError('layout: one or more distinct markets')
    names = [h['name'] for h in hosts]
    if len(set(names)) != 4:
        raise ValueError('layout: four distinct host names')

    def budget_of(h):
        if h.get('budget') is not None:
            return int(h['budget'])
        if h.get('mapped'):
            return len(h['mapped'])
        return budget
    if stripes is None:
        fits = [fit_stripes(budget_of(h), len(markets), relay) for h in hosts[1:] if budget_of(h) is not None]
        stripes = min([14] + fits)
    if not 1 <= stripes <= 64:
        raise ValueError(f'layout: {len(markets)} markets leave {stripes} body stripes a follower (1..64); '
                         f'a follower host needs {follower_block(1, relay)} ports a market at least')
    plan = layout_ports(hosts, markets, stripes, relay)
    for h in hosts:
        p, cap = plan[h['name']]['published'], budget_of(h)
        if cap is not None and len(p) > cap:
            raise ValueError(f'layout: {h["name"]} needs {len(p)} published ports ({p[0]}-{p[-1]}) for '
                             f'{len(markets)} markets at {stripes} stripes{"" if relay else " without the relay"}; '
                             f'it publishes {cap}')
    out_hosts = {}
    for h in hosts:
        ipaddress.IPv4Address(h['advertise'])
        entry = dict(advertise=h['advertise'], local=h.get('local', '127.0.0.1'), bind=h.get('bind', '0.0.0.0'))
        mapped = h.get('mapped')
        if mapped:
            ports = plan[h['name']]['published']
            if isinstance(mapped, dict):
                mapped = {str(k): int(v) for k, v in mapped.items()}
            else:
                base = int(h['ports'])
                mapped = {str(base + i): int(p) for i, p in enumerate(mapped)}
            missing = [p for p in ports if str(p) not in mapped]
            if missing:
                raise ValueError(f'layout: {h["name"]} publishes {len(mapped)} ports; this layout needs container ports '
                                 f'{ports[0]}-{ports[-1]} ({len(ports)}), {len(missing)} of them unpublished')
            entry['mapped'] = {str(p): mapped[str(p)] for p in ports}
        out_hosts[h['name']] = entry
    data_markets = {}
    lb, n = leader_block(relay), len(markets)
    for k, m in enumerate(markets):
        b0 = int(hosts[0]['ports']) + lb * k
        api = int(hosts[0]['ports']) + lb * n + 1 + k
        card = lambda i: str(hosts[i].get('card', '0'))  # noqa: E731
        leader = dict(host=names[0], card=card(0), control=b0, body=[api], repair=b0 + 1)
        if relay:
            leader['relay'] = b0 + 2
        ob = b0 + (3 if relay else 2)
        eps = {'0': leader, '4': dict(host=names[0], card=card(0), control=ob, body=[ob + 1])}
        for v in (1, 2, 3):
            b = int(hosts[v]['ports']) + follower_block(stripes, relay) * k
            eps[str(v)] = dict(host=names[v], card=card(v), control=b, body=list(range(b + 1, b + 1 + stripes)))
            if relay:
                eps[str(v)]['relay'] = b + 1 + stripes
        data_markets[str(m)] = dict(endpoints=eps)
    data = dict(format=FORMAT, key=str(key_path), lost_after_s=lost_after_s,
                hub=dict(host=names[0], port=int(hosts[0]['ports']) + lb * n),
                hosts=out_hosts, markets=data_markets)
    Roster(data)  # validate invariants
    return data
