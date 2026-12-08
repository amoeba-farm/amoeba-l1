#!/usr/bin/env python3
"""Prepare public configuration and disposable fixture keys for Tensor's GPU sandbox.

Requires the pinned Algorand reference library and RFC fixture described in
protocol-testing.md. This setup-only tool never produces orders or votes.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tests'))
from runtime_setup import provision, identity, LEGACY


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--reference',required=True,type=Path)
    parser.add_argument('--rfc',required=True,type=Path)
    parser.add_argument('--disposable-fixture-keys',required=True,action='store_true')
    args=parser.parse_args()
    args.directory.mkdir(mode=0o700,parents=False,exist_ok=False)
    genesis=provision(args.directory,args.reference,args.rfc,committee=LEGACY)
    print('Prepared an UNFUNDED sandbox with PUBLICLY REPRODUCIBLE TEST KEYS.')
    print(f'Public genesis: {args.directory.resolve()/"genesis.json"}')
    print(f'Expected chain identity (independent setup calculation): {identity(genesis)}')
    print('Start with tensor-node run --backend gpunetio-sim; see tensor/docs/runtime.md.')


if __name__=='__main__': main()
