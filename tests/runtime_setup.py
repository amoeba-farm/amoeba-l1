#!/usr/bin/env python3
"""Public genesis encoding and disposable setup for the bounded GPU runtime.

Independent Python encoding is compared with the GPU chain identity. The private
keys are reproducible TEST KEYS, stored only in an explicitly chosen scratch
folder with mode 600. They must never be used for funds or committed to Git.
"""
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import struct
from consensus_gpu import Setup, setup_keys

PROFILE = 'unfunded-fifo-4v2a-v1'

# The committee a genesis is provisioned with
# (docs/oracle.md):
# LEGACY is the hand-written test committee (weights 1, 2, 3, 4), kept so
# every existing fixture, run and golden is unchanged; any other value is the
# path of a committee description written by `tensor-genesis` from the test
# network's lists, in which each test validator qualified like a real one.
LEGACY = 'legacy'

def canonical(g):
    # Version 2 (docs/consensus.md, "Leader change and term change"): each market's
    # TENURE_POSITIONS, a u64 after the list of markets. Version 1 has none
    # (every market the placeholder 2^20).
    # Version 3 (TC_NODE_TIME builds, docs/consensus.md,
    # "Node time"): version 2, then time_tolerance_ms, time_transit_ms and
    # carry_allowance_ms (u64 each) after the tenures, hashed with them.
    version = 3 if g.get('time_params') else 2 if g.get('tenures') else 1
    out = b'amoeba/tensor/runtime/v1'.ljust(32, b'\0') + struct.pack('<II', version, 1)
    out += bytes.fromhex(g['network']) + struct.pack('<I', len(g['markets']))
    out += b''.join(struct.pack('<I', m) for m in g['markets'])
    if version >= 2:
        out += b''.join(struct.pack('<Q', t) for t in g.get('tenures') or [2**20] * len(g['markets']))
    if version == 3:
        out += struct.pack('<QQQ', *g['time_params'])
    out += b''.join(bytes.fromhex(k) for k in g['accounts'])
    out += b''.join(bytes.fromhex(v['public_key']) + struct.pack('<Q', v['weight']) for v in g['validators'])
    return out

HOT_GRANT_BYTES = 32 + 8 + 4 + 713

def configuration_identity(g):
    """The genesis configuration's identity (committee.cuh, configure): what
    the hot-key grants sign and the hot keys are derived from."""
    raw = canonical(g)
    network = hashlib.sha256(raw[:76 + (12 if g.get('tenures') or g.get('time_params') else 4)*len(g['markets']) +
                                 (24 if g.get('time_params') else 0)]).digest()
    base = b'amoeba/tensor/genesis/v1'.ljust(32, b'\0') + network + struct.pack('<I', 2)
    base += b''.join(bytes.fromhex(k) for k in g['accounts']) + struct.pack('<I', 4)
    base += b''.join(bytes.fromhex(v['public_key']) + struct.pack('<Q', v['weight']) for v in g['validators'])
    return hashlib.sha256(base).digest()

def identity(g, grants):
    """The chain's genesis id (protocol/hot_key.cuh, bind_grants) from public
    bytes alone: the configuration's identity, then each validator's grant id
    (SHA-256 of its domain and the statement its root signed), in committee
    order. `grants`: the committee description after the configuration, one
    encoded grant a validator (key, purposes, signature length, signature)."""
    config = configuration_identity(g)
    count = len(g['validators'])
    if len(grants) != HOT_GRANT_BYTES * count:
        raise ValueError('one hot-key grant a validator expected')
    ids = b''
    for i in range(count):
        grant = grants[i*HOT_GRANT_BYTES:(i+1)*HOT_GRANT_BYTES]
        statement = (b'amoeba/tensor/hot-grant/v1'.ljust(32, b'\0') + config + struct.pack('<I', i) +
                     grant[:32] + grant[32:40])
        ids += hashlib.sha256(b'amoeba/tensor/vote-grant-id/v1'.ljust(32, b'\0') + statement).digest()
    bound = b'amoeba/tensor/genesis/v2'.ljust(32, b'\0') + config + struct.pack('<I', count) + ids
    return hashlib.sha256(bound).hexdigest()

def private_file(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as out:
        out.write(data); out.flush(); os.fsync(out.fileno())

def validator_publics(reference, rfc):
    """The four reproducible TEST validators' Falcon-512 public keys (hex),
    in key order. The private halves are wiped before returning."""
    setup = Setup()
    try:
        setup_keys(reference, rfc, setup)
        return [bytes(k).hex() for k in setup.validator_public]
    finally: c.memset(c.byref(setup), 0, c.sizeof(setup))

def derive_committee(reference, rfc, tools, work, scenario='oracle', seed=7, unapproved='', short='', profile=()):
    """Runs the test network's lists from an empty start (tensor-test-sequencer:
    stake, register, bond, the stakers' approval, configure; then the fake
    feed) and writes the committee they give (tensor-genesis). Returns the
    paths (committee, log). Public keys only cross this boundary. profile:
    the sequencer's genesis-profile arguments, passed as they are (e.g.
    --profile reference --lock l1 --participation 50 --terms collateral
    --owner-validators 2; docs/oracle.md); empty: the equal-stake fixtures, every recorded value."""
    import subprocess
    tools, work = Path(tools), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work/'roots.hex').write_text('\n'.join(validator_publics(reference, rfc))+'\n')
    command = [str(tools/'tensor-test-sequencer'), '--roots', str(work/'roots.hex'), '--out', str(work/'lists.log'),
               '--scenario', scenario, '--seed', str(seed)]
    if unapproved: command += ['--unapproved', unapproved]
    if short: command += ['--short', short]
    command += list(profile)
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([str(tools/'tensor-genesis'), '--log', str(work/'lists.log'), '--out', str(work/'committee.json')],
                   check=True, stdout=subprocess.DEVNULL)
    return work/'committee.json', work/'lists.log'

def committee_order(committee, publics):
    """The derived committee against this network's validator keys: each
    member's key index, in committee order, and its weight. Refuses a
    committee that is not exactly the runtime's four, holds a key this network
    does not have, or leaves out one of its validators: a validator the lists
    do not list is not started."""
    members = json.loads(Path(committee).read_text())['validators']
    order = []
    for m in members:
        if m['public_key'] not in publics:
            raise ValueError('the lists\' committee holds a key this network does not have')
        order.append((publics.index(m['public_key']), int(m['weight'])))
    missing = [i for i in range(len(publics)) if i not in [o for o, _ in order]]
    if missing:
        raise ValueError(f'validator(s) {missing} not in the lists\' committee: refusing to start them')
    if len(order) != 4:
        raise ValueError('the runtime is built for four validators')
    return order

def test_weights():
    """The TEST committee's weights: 1, 2, 3, 4 (validator 3 alone is more
    than a third: quorum 7 of 10, so the other three cannot decide without
    it). TC_TEST_WEIGHTS=a,b,c,d replaces them (diagnostic; e.g. 1,1,1,1,
    quorum 3 of 4, where any one validator may be lost)."""
    raw = os.environ.get('TC_TEST_WEIGHTS')
    if not raw:
        return [1, 2, 3, 4]
    weights = [int(x) for x in raw.split(',')]
    if len(weights) != 4 or min(weights) < 1:
        raise ValueError('TC_TEST_WEIGHTS needs four positive weights')
    return weights

def provision(root, reference, rfc, markets=(0, 7), network=None, *, committee):
    """markets: the genesis market list (sorted, unique); default the two
    markets every existing test uses. network: 32 bytes of public network
    identity (default the fixed TEST value), so separate sandboxes with the
    same reproducible keys get separate chain identities. committee: LEGACY
    (the hand-written weights 1, 2, 3, 4) or the path of a derived committee
    description (`derive_committee`): its keys, order and weights, nothing
    hand-written."""
    markets = [int(m) for m in markets]
    if markets != sorted(set(markets)) or not markets:
        raise ValueError('markets must be a nonempty sorted list of unique ids')
    if network is not None and len(bytes(network)) != 32:
        raise ValueError('network must be 32 bytes')
    root = Path(root)
    for name in ('keys', 'demo-keys', 'data', 'archives'):
        (root/name).mkdir(mode=0o700)
    setup = Setup()
    try:
        setup_keys(reference, rfc, setup)
        publics = [bytes(k).hex() for k in setup.validator_public]
        # LEGACY: the TEST weights (1, 2, 3, 4, or TC_TEST_WEIGHTS: a stall diagnostic).
        if committee == LEGACY: order = list(enumerate(test_weights()))
        else: order = committee_order(committee, publics)
        g = {'version': 1, 'profile': PROFILE, 'network': (hashlib.sha256(b'Tensor runtime TEST ONLY').digest() if network is None else bytes(network)).hex(),
             'markets': markets, 'accounts': [bytes(k).hex() for k in setup.accounts.root_public],
             'validators': [{'public_key': publics[i], 'weight': w} for i, w in order]}
        (root/'genesis.json').write_text(json.dumps(g, indent=2)+'\n')
        for at, (i, _) in enumerate(order): private_file(root/'keys'/f'validator-{at}.key', memoryview(setup.validator_private[i]).cast('B'))
        for i in range(2):
            # Temporary concatenation contains TEST secrets and is never printed.
            data = bytearray(setup.accounts.root_private[i]) + bytearray(setup.accounts.session_seed[i])
            try: private_file(root/'demo-keys'/f'account-{i}.key', data)
            finally: data[:] = bytes(len(data))
        return g
    finally: c.memset(c.byref(setup), 0, c.sizeof(setup))

def provision_split(out, reference, rfc, hosts, markets=(0, 7), *, committee=LEGACY):
    """Split provisioning for one validator (or a few) per process
    (docs/runtime.md, "The host side"): the public genesis.json once,
    then one folder a process, out/NAME, holding only the keys of the
    identities that process hosts (keys/validator-V.key; the client's demo
    account keys in the folder of the process that hosts 'c'). hosts: NAME ->
    identities (ints 0..3 and 'c'). Each process makes its own validators'
    hot-key grants on its card; only their public bytes are exchanged."""
    import shutil, tempfile
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    seen = [i for ids in hosts.values() for i in ids]
    if sorted(map(str, seen)) != sorted(map(str, [0, 1, 2, 3, 'c'])):
        raise ValueError('every identity (0..3 and c) hosted exactly once')
    with tempfile.TemporaryDirectory(prefix='tensor-provision-') as tmp:
        (Path(tmp)/'all').mkdir()
        g = provision(Path(tmp)/'all', reference, rfc, markets, committee=committee)
        (out/'genesis.json').write_text(json.dumps(g, indent=2)+'\n')
        for name, ids in hosts.items():
            folder = out/name
            for sub in ('keys', 'demo-keys'): (folder/sub).mkdir(parents=True, mode=0o700)
            for v in ids:
                if v == 'c':
                    for i in range(2): shutil.copy2(Path(tmp)/'all'/'demo-keys'/f'account-{i}.key', folder/'demo-keys'/f'account-{i}.key')
                else: shutil.copy2(Path(tmp)/'all'/'keys'/f'validator-{v}.key', folder/'keys'/f'validator-{v}.key')
        for f in (Path(tmp)/'all').rglob('*.key'):  # overwrite the temporary copies of TEST secrets
            f.write_bytes(bytes(f.stat().st_size))
    return g

def parse_hosted(text):
    """'0,1,c' -> [0, 1, 'c']"""
    return [x if x == 'c' else int(x) for x in text.split(',') if x]

if __name__ == '__main__':
    # provision-split OUT REFERENCE RFC NAME=IDS ... (e.g. A=0,1,c B=2,3)
    import sys
    if len(sys.argv) < 6 or sys.argv[1] != 'provision-split':
        raise SystemExit('usage: runtime_setup.py provision-split OUT REFERENCE RFC NAME=0,1,c NAME=2,3')
    hosts = {a.split('=')[0]: parse_hosted(a.split('=')[1]) for a in sys.argv[5:]}
    provision_split(sys.argv[2], sys.argv[3], sys.argv[4], hosts)
    print(json.dumps({'provisioned': sys.argv[2], 'hosts': {k: [str(x) for x in v] for k, v in hosts.items()}}))
