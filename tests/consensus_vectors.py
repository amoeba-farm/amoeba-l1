#!/usr/bin/env python3
"""Independent public genesis/vote/certificate/node wire digests (hashlib/struct).

Disposable private keys exist only during test provisioning and are wiped.
Only fixed digests are emitted; no CUDA result is used to create expectations.
"""
import argparse
import ctypes as c
import hashlib
from pathlib import Path
import struct
from consensus_gpu import Setup, setup_keys


def domain(text):
    return text.encode().ljust(32, b'\0')


def generate(reference, rfc):
    setup = Setup()
    try:
        setup_keys(reference, rfc, setup)
        genesis = domain('amoeba/tensor/genesis/v1') + bytes([1])+bytes(31) + struct.pack('<I', 2)
        genesis += b''.join(bytes(key) for key in setup.accounts.root_public)
        genesis += struct.pack('<I', 4)
        genesis += b''.join(bytes(key)+struct.pack('<Q', 1) for key in setup.validator_public)
        genesis_id = hashlib.sha256(genesis).digest()
    finally:
        c.memset(c.byref(setup), 0, c.sizeof(setup))
    node, justify = bytes(range(32)), bytes(range(32, 64))
    body = struct.pack('<IIQ', 9, 6, 0x0102030405060708) + node + justify
    # v1, a Falcon root's vote, binds its regime; v2, a hot-key vote, binds the
    # signer's grant_id (here the fixed bytes 96..127).
    vote = domain('amoeba/tensor/vote/v1') + genesis_id + body + struct.pack('<I', 3) + struct.pack('<Q', 0x2122232425262728)
    vote_v2 = domain('amoeba/tensor/vote/v2') + genesis_id + body + struct.pack('<I', 3) + bytes(range(96, 128))
    assert len(vote) == 156 and len(vote_v2) == 180
    cert = domain('amoeba/tensor/certificate/v1') + genesis_id + body
    prefix = (domain('amoeba/tensor/prefix/v1') + genesis_id +
              struct.pack('<IQQ', 9, 0x0102030405060708, 0x1112131415161718) +
              node + justify + bytes(range(64, 96)))
    output = '// Independent hashlib/struct expectations; regenerate with tests/consensus_vectors.py.\n'
    output += '#pragma once\nnamespace tc::consensus::fixtures {\n'
    for name, data in [('GENESIS', genesis_id), ('VOTE', hashlib.sha256(vote).digest()),
                       ('VOTE_V2', hashlib.sha256(vote_v2).digest()), ('CERTIFICATE', hashlib.sha256(cert).digest()), ('NODE', hashlib.sha256(prefix).digest())]:
        output += f'static __device__ __constant__ uint8_t {name}[32] = {{' + ','.join(f'0x{x:02x}' for x in data) + '};\n'
    return output + '}\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('rfc', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = generate(args.reference, args.rfc)
    if args.check:
        if args.output.read_text() != result:
            raise SystemExit('FAIL: independent consensus wire vectors changed')
    else:
        args.output.write_text(result)
    print('Verified independent genesis, signed-vote, certificate and prefix digests')


if __name__ == '__main__':
    main()
