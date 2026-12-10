#!/usr/bin/env python3
"""Quarter boards (amoeba.l1.board.v1, src/board.rs) from the Heads molds the Solana boards ran on.

    python3 boards/from_heads_molds.py ../../oracle/governance/channel_molds.v1.json 2027-Q1 boards/

writes ramx.heads.2027-q1.json, nandx.heads.2027-q1.json and batx.heads.2027-q1.json: each product's items (the
molds' buckets, at their basket weights, on-chain id = the bucket label zero-padded, as Solana's `Bucket::id32`), the
quarter's mix from each item's mixSchedule (the Solana rule: before the first scheduled quarter the first applies,
after the last the last), the three channel sentences byte for byte, and Solana mainnet's Heads parameters
(futures/ops/fixtures/heads-mainnet-params.proposed.json) with no departures. No sources: a quarter starts fresh and
its heads are the users' (post a head, back it with AMBA, fill it with a bonded claim).
"""
import hashlib
import json
import sys
from pathlib import Path

USDC = 1_000_000
# Real AMBA reaches the L1 in atoms (9 decimals: bridge.py ASSETS, credit.rs AMBA_ATOMS), and so does the staking list's
# AMBA that backs heads.
AMBA = 1_000_000_000

PARAMS = {
    "note": "Solana mainnet Heads parameters (futures/ops/fixtures/heads-mainnet-params.proposed.json), unchanged: "
            "USDC in base units (6 decimals), AMBA in atoms (9 decimals).",
    "slashRateBps": 1000,
    "maxStrikes": 2,
    "proposerSlashBps": 10000,
    "prizeCutBps": 2000,
    "baseFillPrize": 5 * USDC,
    "fillPrizeSlopePpb": 0,
    "baseUpdatePrize": 1 * USDC,
    "updatePrizeSlopePpb": 0,
    "claimBond": 5 * USDC,
    "challengeBond": 5 * USDC,
    "challengeWindowSecs": 86400,
    "challengeExtensionSecs": 21600,
    "headTtlSecs": 1209600,
    "cooldownSecs": 1209600,
    "minDelegators": 1,
    "minLiveSources": 3,
    "minSettleWeight": 100_000 * AMBA,
    "alphaBps": 0,
    "floorPost": 50_000 * AMBA,
    "betaBps": 5000,
    "floorActivate": 100_000 * AMBA,
}


def quarter_mix(item, quarter):
    schedule = item['mixSchedule']
    pick = schedule[0]
    for q in schedule:
        if q['quarter'] <= quarter:
            pick = q
    return [pick['spot'], pick['contract'], pick['lta']]


def main(molds_path, quarter, out_dir):
    raw = Path(molds_path).read_bytes()
    molds = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    for p in molds['products']:
        items = []
        for it in p['items']:
            label = it['bucket'].encode()
            assert len(label) <= 32, it['bucket']
            sentences = {}
            for ch in ('spot', 'contract', 'lta'):
                s = it['sentences'][ch]
                assert hashlib.sha256(s['text'].encode()).hexdigest() == s['sha256'], (p['product'], it['bucket'], ch)
                sentences[ch] = s['text']
            items.append({
                "key": it['bucket'],
                "bucketId": (label + b'\0' * (32 - len(label))).hex(),
                "weightBps": it['basketWeightBps'],
                "mixBps": quarter_mix(it, quarter),
                "basis": it['mixBasis'],
                "sentences": sentences,
            })
        board = {
            "schema": "amoeba.l1.board.v1",
            "product": p['product'],
            "quarter": quarter,
            "title": f"{p['product']} {quarter}: the Heads board as on Solana, open to users' heads",
            "provenance": {
                "generator": "tensor/model/boards/from_heads_molds.py",
                "molds": "oracle/governance/channel_molds.v1.json",
                "moldsSha256": digest,
                "params": "futures/ops/fixtures/heads-mainnet-params.proposed.json",
            },
            "params": PARAMS,
            "items": items,
            "sources": [],
        }
        out = Path(out_dir) / f"{p['product'].lower()}.heads.{quarter.lower()}.json"
        out.write_text(json.dumps(board, indent=2, ensure_ascii=True) + '\n')
        print(out, len(items), sum(i['weightBps'] for i in items))


if __name__ == '__main__':
    main(*sys.argv[1:4])
