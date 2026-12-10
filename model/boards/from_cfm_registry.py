#!/usr/bin/env python3
"""Board definitions (amoeba.l1.board.v1, src/board.rs) from the CFM registry the Solana markets ran on.

    python3 boards/from_cfm_registry.py ../../oracle/governance/cfm_parent_proxy_registry.v1.json boards/

writes ramx.cfm.v1.json and nandx.cfm.v1.json, the 2026-Q4 boards (CFM is the example source for that quarter
only; later quarters start fresh on the Heads molds' boards, from_heads_molds.py): one item per registry row at its weight, Spot 100% (CFM's "Latest"
is the only channel the registry has; Contract and LTA carry 0 until sources for them exist), one source per row on
its Spot component whose spec is the row's definition transcript (byte for byte what the Solana CFM launch sealed),
fetched by the reporter's `cfm` kind (index_feed.py). The registry is the input; nothing here is product-specific
beyond copying its rows.

The parameters are Solana mainnet's Heads board's (futures/ops/fixtures/heads-mainnet-params.proposed.json: 5 USDC
bonds and fill prize, 1 USDC update prize, a day's challenge window, 14-day TTL and cooldown, slashes and strikes)
with three departures, all stated in the file: the board is LOCKED, the house's bootstrap for 2026-Q4 (as Solana's
CFM launch month): its sources are the house's, its claims carry no bond (claimBond 0, so no house money is made up),
and users' calls on it are refused;  minLiveSources 1, because each CFM row starts with one source (the
Solana CFM launch settled single-source rows the same way), to be raised as users add sources; and the AMBA amounts
(floors, settle weight) at the L1 staking list's current test scale, because the list holds no real AMBA yet.
"""
import hashlib
import json
import sys
from pathlib import Path

USDC = 1_000_000

PARAMS = {
    "note": "Solana mainnet Heads parameters (futures/ops/fixtures/heads-mainnet-params.proposed.json) in base "
            "units (USDC 6 decimals), except claimBond 0 (a locked board: the house's bootstrap claims carry no bond), "
            "minLiveSources 1 (one CFM source per row at the start; raise it as "
            "users add sources) and the AMBA amounts (floorPost, floorActivate, minSettleWeight), which stay at "
            "the L1 staking list's test scale until real AMBA reaches it (the owner's decision).",
    "slashRateBps": 1000,
    "maxStrikes": 2,
    "proposerSlashBps": 10000,
    "prizeCutBps": 2000,
    "baseFillPrize": 5 * USDC,
    "fillPrizeSlopePpb": 0,
    "baseUpdatePrize": 1 * USDC,
    "updatePrizeSlopePpb": 0,
    "claimBond": 0,
    "challengeBond": 5 * USDC,
    "challengeWindowSecs": 86400,
    "challengeExtensionSecs": 21600,
    "headTtlSecs": 1209600,
    "cooldownSecs": 1209600,
    "minDelegators": 1,
    "minLiveSources": 1,
    "minSettleWeight": 1,
    "alphaBps": 0,
    "floorPost": 100,
    "betaBps": 5000,
    "floorActivate": 100,
}


def main(registry_path, out_dir):
    raw = Path(registry_path).read_bytes()
    registry = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    for product in ('RAMX', 'NANDX'):
        items, sources = [], []
        for row in registry['parentRows']:
            if row['product'] != product:
                continue
            transcript = row['definitionTranscript']
            d = json.loads(transcript.split('\0', 1)[1])
            label = ' '.join(d['exact_row_label'].split())
            items.append({
                "key": row['id'],
                "bucketId": row['parentSourceId'],
                "weightBps": row['weightBps'],
                "mixBps": [10000, 0, 0],
                "basis": "assumed",
                "sentences": {
                    "spot": transcript,
                    "contract": f"{product} {row['id']} {label}: Contract channel, no source on this board yet "
                                f"(mix share 0)",
                    "lta": f"{product} {row['id']} {label}: LTA channel, no source on this board yet (mix share 0)",
                },
            })
            sources.append({
                "key": row['id'],
                "item": row['id'],
                "channel": "spot",
                "name": f"CFM {row['id']} {label}"[:64],
                "spec": transcript,
                "fetch": {
                    "kind": "cfm",
                    "series": d['cfm_series_id'],
                    "label": label,
                    "field": d.get('field', 'Latest'),
                    "page": f"https://www.memorymarket.com/price/ews/{d['cfm_series_id']}",
                    "category": row['canonicalLocator'],
                    "cadence": d.get('cadence'),
                    "currency": d.get('currency'),
                },
            })
        board = {
            "schema": "amoeba.l1.board.v1",
            "product": product,
            "quarter": "2026-Q4",
            "locked": True,
            "title": f"{product} 2026-Q4 on CFM (MemoryMarket) Latest prints, as the Solana markets ran",
            "provenance": {
                "generator": "tensor/model/boards/from_cfm_registry.py",
                "registry": "oracle/governance/cfm_parent_proxy_registry.v1.json",
                "registrySha256": digest,
                "solanaLaunch": "ship/releases/2026-10-16-futures-product/cfm-prints-evidence.json",
            },
            "params": PARAMS,
            "items": items,
            "sources": sources,
        }
        out = Path(out_dir) / f"{product.lower()}.cfm.v1.json"
        out.write_text(json.dumps(board, indent=2, ensure_ascii=True) + '\n')
        print(out, len(items), sum(i['weightBps'] for i in items))


if __name__ == '__main__':
    main(*sys.argv[1:3])
