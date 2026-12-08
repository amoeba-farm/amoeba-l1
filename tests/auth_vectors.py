#!/usr/bin/env python3
"""Independent canonical request IDs for the hand-authored GPU auth scenario.

Python struct/hashlib define the wire bytes independently of CUDA. These are
public IDs, not signatures, secrets, state roots or consensus certificates.
"""
import argparse
import ctypes as c
import hashlib
from pathlib import Path
import struct
from auth_gpu import Setup, provision
from ed25519_vectors import rfc_vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("rfc", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    setup = Setup()
    domain = lambda text: text.encode().ljust(32, b'\0')
    try:
        provision(args.reference, args.rfc, setup)
        genesis = hashlib.sha256(domain('amoeba/tensor/auth-fixture/v1') + struct.pack('<I', 2) +
                                 b''.join(bytes(key) for key in setup.root_public)).digest()
    finally:
        c.memset(c.byref(setup), 0, c.sizeof(setup))
    rfc = rfc_vectors(args.rfc)
    keys = [v[1] for v in rfc[:2]]
    for seed, *_ in rfc:
        seed[:] = bytes(len(seed))
    def request(kind, market, account, nonce, session, body):
        header = struct.pack('<32s32sIIIIQQII', domain('amoeba/tensor/auth/v1'), genesis,
                             kind, market, account, 0, nonce, session, len(body), 0)
        assert len(header) == 104
        return hashlib.sha256(domain('amoeba/tensor/request/v1') + header + body).digest()
    def grant(market, account, nonce):
        return request(1, market, account, nonce, nonce, keys[account])
    def revoke(account, nonce, session):
        return request(2, 0, account, nonce, session, b'')
    def trade(market, account, session, nonce, op, side, price, quantity, target=0):
        body = struct.pack('<4B5I2Q3Q', 0, op, side, 0, market, account, price, quantity, 0, nonce, target, 0, 0, 0)
        assert len(body) == 64
        return request(3, market, account, nonce, session, body)
    requests = [grant(0,0,0), trade(0,0,0,0,1,1,10,4), grant(0,1,0), trade(0,1,0,0,1,0,10,3),
                trade(0,1,0,1,1,0,1024,1), revoke(0,1,0), grant(0,0,2), trade(0,0,2,0,1,1,12,2),
                revoke(0,3,999), trade(0,0,2,1,2,1,12,0,8), trade(0,1,0,2,2,1,10,0,2), trade(0,1,0,3,1,0,9,1)]
    other = [grant(1,0,0), trade(1,0,0,0,1,1,7,1)]
    def array(name, data):
        return (f'static __device__ __constant__ const uint8_t {name}[{len(data)}][32] = {{\n' +
                ''.join('  {' + ','.join(f'0x{b:02x}' for b in row) + '},\n' for row in data) + '};\n')
    text = ('#pragma once\n// Independent Python struct/hashlib fixtures; tests/auth_vectors.py.\n'
            'namespace tc::auth::fixtures {\n' + array('GENESIS_ID', [genesis]) +
            array('REQUEST_IDS', requests) + array('OTHER_IDS', other) + '}\n')
    target = Path(__file__).resolve().parents[1] / 'crates/tensor-gpu/kernels/protocol/auth_vectors.cuh'
    if args.check:
        if target.read_text() != text:
            raise SystemExit('canonical authentication request IDs differ')
    else:
        target.write_text(text)
    print('Verified independent genesis ID and 14 canonical authenticated request IDs')


if __name__ == '__main__':
    main()
