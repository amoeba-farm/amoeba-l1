#!/usr/bin/env python3
"""Quarter boards (amoeba.l1.board.v1, src/board.rs) from the Heads molds the Solana boards ran on.

    python3 boards/from_heads_molds.py ../../oracle/governance/channel_molds.v1.json 2027-Q1 boards/

writes ramx.heads.2027-q1.json, nandx.heads.2027-q1.json and batx.heads.2027-q1.json: each product's items (the
molds' buckets, at their basket weights, on-chain id = the bucket label zero-padded, as Solana's `Bucket::id32`), the
quarter's mix from each item's mixSchedule (the Solana rule: before the first scheduled quarter the first applies,
after the last the last), the three channel sentences byte for byte, and the parameters below. No sources: a quarter
starts fresh and its heads are the users' (post a head, back it with AMBA, fill it with a bonded claim).

The boards are AMBA boards ("currency": "amba", pure-AMBA oracle boards of 2026-12-15): bonds, funding,
delegators' rewards and fetchers' prizes are AMBA in atoms, so nobody needs USDC to take part, and the parameters are
low-capital ones. Until then they were Solana mainnet's (futures/ops/fixtures/
heads-mainnet-params.proposed.json): bonds 5 USDC, prizes 5 / 1 USDC, minLiveSources 3, floorPost 50,000 AMBA,
floorActivate and minSettleWeight 100,000 AMBA, betaBps 5000, cooldown 14 days.
"""
import hashlib
import json
import sys
from pathlib import Path

# Real AMBA reaches the L1 in atoms (9 decimals: bridge.py ASSETS, credit.rs AMBA_ATOMS), and so does the staking list's
# AMBA that backs heads.
AMBA = 1_000_000_000

CURRENCY = "amba"

PARAMS = {
    "note": "An AMBA board: every amount is AMBA in atoms (9 decimals), with low-capital parameters (2026-12-15).",
    "slashRateBps": 1000,
    "maxStrikes": 2,
    "proposerSlashBps": 10000,
    "prizeCutBps": 2000,
    "baseFillPrize": 10_000 * AMBA,
    "fillPrizeSlopePpb": 0,
    "baseUpdatePrize": 2_000 * AMBA,
    "updatePrizeSlopePpb": 0,
    "claimBond": 5_000 * AMBA,
    "challengeBond": 5_000 * AMBA,
    "challengeWindowSecs": 86400,
    "challengeExtensionSecs": 21600,
    "headTtlSecs": 1209600,
    "cooldownSecs": 604800,
    "minDelegators": 1,
    "minLiveSources": 1,
    "minSettleWeight": 2_000 * AMBA,
    "alphaBps": 0,
    "floorPost": 1_000 * AMBA,
    "betaBps": 0,
    "floorActivate": 2_000 * AMBA,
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
            "title": f"{p['product']} {quarter}: the Heads board as on Solana, in AMBA, open to users' heads",
            "provenance": {
                "generator": "tensor/model/boards/from_heads_molds.py",
                "molds": "oracle/governance/channel_molds.v1.json",
                "moldsSha256": digest,
                "params": "pure-AMBA oracle boards, 2026-12-15",
            },
            "currency": CURRENCY,
            "params": PARAMS,
            "items": items,
            "sources": [],
        }
        out = Path(out_dir) / f"{p['product'].lower()}.heads.{quarter.lower()}.json"
        out.write_text(json.dumps(board, indent=2, ensure_ascii=True) + '\n')
        print(out, len(items), sum(i['weightBps'] for i in items))


if __name__ == '__main__':
    main(*sys.argv[1:4])
