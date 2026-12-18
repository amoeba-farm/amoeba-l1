"""Service mode (docs/runtime.md): the term pipeline as a chain that keeps running, one
pipeline a market (RAMX, NANDX, BATX), behind one gateway and one HTTP API.

--ranges enables capped futures orders. At listing, each market uses its house/credit owner as the
tail pool, Solana's 40% annualized volatility expressed in ticks to expiry, and 25 bps on gross
tail premium. --range-pool, --range-sigma and --range-spread-bps override these defaults.

One process on the first host (the leader's):
- supervisor, a market: runs terms back to back (genesis.py, then the market's bundle: four validators
  and an observer through cb_term_bridge_process_gpu.py --service-port); a term ends when its ranges run
  low, on `POST /v1/l1/admin/rollover`, or when an endpoint fails; the next term opens with the last
  committed state exactly, as the validators exported it (each account's collateral, net position and
  received/sent totals, the resting book, the authority): four identical exports at a clean end, or after a term
  that did not end cleanly the highest position a consensus quorum by weight of them exported identically (their
  stop exports); with no such quorum the market halts. Its genesis commits to the one before, that term's last
  committed anchor and the opening (genesis.py network). The gateway's replay is a cross-check of the export,
  never its source.
  With the range ring (`--range-ring R`, TC_TERM_RANGE_RING, docs/runtime.md) the card reuses its R
  range slots, so a term never runs low: it ends only on the admin rollover, a stop, a restart, a failure, or (either
  mode) once a validator that sits the term out has its key holder back (`rejoin-rollover`: rejoin_ready).
- gateway: each chain's one registered client: signs requests with the dev keys of the genesis roots
  (TEST recipes, held here only), sends them to the market's leader as TC/api-order/v1 datagrams, takes
  the compact replies (TC/api-result/v2), repairs lost ones (TC/api-repair/v1), and at a term's end sends
  the terminal token. A reply counts as committed only with its range's result certificate (TC/api-cert/v1,
  docs/receipts.md): 3 of the 4 validators' hot-key signatures over the range's
  executed result, checked against the hot keys the term's genesis authority grants (verify_certificate). With
  row proofs (a TC_ROW_PROOFS=1 bundle; docs/receipts.md) an applied row counts only
  when its proof (TC/api-proof/v1: the fills, arrival and audit path) hashes, with the request the gateway sent and
  the row as it came, to that certificate's receipt root (row_proofs.verify_row): the leader alone cannot make up a
  row. The relay, the bridge's withdrawals and every reply the API reports go through this check.
  Without legacy signing (--no-legacy-signing, production) it signs for no account: requests come signed by
  their accounts through the relay (POST /v1/l1/submit; accounts open on the chain with two KEY parts and an
  OPEN; docs/transactions.md), and the gateway only frames and forwards them;
- reader: every applied request is replayed in chain position order with the independent book
  (traffic/oracle.py Book), whose outcome must equal the chain's own reply (crossCheck); the HTTP API
  serves the shapes the dev site already reads (tensor-view's /v1), plus the order routes.

Nothing here decides, orders, matches, signs a vote or votes: the four validators on the cards do.
"""
# The service is split into modules beside this file, each imported here and every name re-exported, so
# `python3 service.py ...` and `import service` (the tests, the drivers, the gateways) work as they did:
#   service_wire.py    the wire: tags, timings, frames, certificates, request builders, parse_request
#   service_market.py  the reader: admission codes, Authority, Market, Term, Pending, Hub
#   service_link.py    Chain's keys, requests and gateway link (class ChainLink)
#   service_terms.py   Chain's genesis, terms and recovery (class ChainTerms)
#   service_api.py     the HTTP API's logic (class Api)
#   service_http.py    the HTTP handlers and server
# This file keeps the named profiles, class Chain (built from ChainLink and ChainTerms, with its __init__ and
# the supervisor loop, supervise), and main. Names a test sets on this module (PROFILE, REJOIN_POLL_S, Server)
# are read only by code in this file, so setting them here still reaches the code that reads them.
import argparse
from bisect import insort
import hashlib
import heapq
from decimal import Decimal
import http.server
import itertools
import json
import os
from pathlib import Path
import re
import signal
import random
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'traffic'))
sys.path.insert(0, str(HERE.parent / 'pinned/bundle/driver'))
import fixture as F  # noqa: E402
import genesis as G  # noqa: E402
from oracle import Book  # noqa: E402
import bridge as B  # noqa: E402
import bridge_validators as BV  # noqa: E402  (pinned/bundle/driver: the bridge run by the validators)
import service_state as SS  # noqa: E402  (pinned/bundle/driver: the validators' state exports)
import commitment_v2_model as CM  # noqa: E402  (pinned/bundle/driver: the opened root, auth.cuh opened_step)
import slh as SLH  # noqa: E402  (traffic: SLH-DSA-SHA2-128s pieces, the R commitment)
import shared_usdc as USDC
import row_proofs as RP  # noqa: E402  (this folder: a reply row against its range's certified receipt root)
import weekly as WK
import oracle_gateway as OG  # noqa: E402  (this folder: the oracle services beside the validators, settlement)
import credit_gateway as CG  # noqa: E402  (this folder: the staked-AMBA credit pool, its services and imports)
import mark_feed as MF  # noqa: E402  (this folder: the oracle mark, the worm guard's reference without a two-sided book)
import carryover as CO  # noqa: E402  (this folder: the carryover claims' staked AMBA into the pool, the payouts out)
import multihost as MH  # noqa: E402  (pinned/bundle/driver: validators on separate hosts, the roster)
from service_wire import (  # noqa: E402,F401
    ACCOUNT_TAKEN, ALREADY_EXECUTED, API_HEADER, APPLIED, AWAITING_BACKUP, BACKUP_CONTEXTS, BACKUP_REFUSED,
    BACKUP_WAYS, BAD_SIGNATURE, be16, be32, BOOTSTRAP_BURST, BOOTSTRAP_PAUSE_S, BOOTSTRAP_SETTLE_S, BUSY,
    BUSY_RETRY_S, BUSY_TAG, cash_signed, CERT_DOMAIN, CERT_HEAD, CERT_ROW, CERT_TAG, certificate_keys,
    certificate_message, CHAIN_ID_FIELD, chain_outcome, CLIENT, COMPACT_HEADER, COMPACT_REPLY_TAG, COMPACT_ROW,
    config_weights, CONTROL_OK, DISK_VIEW_S, FRAGMENT_TAG, frame, FRAME_HEADER, GRANT_BEFORE_REVOKE, grant_signed,
    group_alive, HISTORY_TERMS, ip_checksum, KEY, KEY_INCOMPLETE, KEY_PART, key_parts, LATEST_ARRIVAL, LEADER,
    MALFORMED, MAX_REQUEST_BYTES, NO_FREE_SLOT, NONCE_CONFLICT, NONCE_EXPIRED, NONCE_GAP, NONCE_WINDOW, OP_DEPOSIT,
    OP_ORACLE_IN, OP_WITHDRAW, OP_WORM_STAKE, OP_WORM_UNSTAKE, OPEN, OPEN_REFUSED_NOT_TAKEN, open_signed, ORPHAN_KEEP_S,
    OUTCOME_FIELDS,
    OVERTAKEN_S, parse_request, PENDING_KEYS, PENDING_WAYS, R_COMMIT_KINDS, REJOIN_POLL_S, RELAY_BODY_BYTES,
    REPAIR_AFTER_S, repair_probe, REPAIR_TAG, REPLY_ROWS, REPLY_WAIT_S, RESEND_AFTER_S, RESENDS, RETRY,
    revoke_signed, REVOKED_SESSION, RING_KEEP_RANGES, RING_KEEP_S, RING_PRUNE_PLACED, ROLLOVER_MARGIN, ROOT_KINDS,
    SCHEME_REFUSED, SESSION_NOT_FOUND, stop_group, STOP_WAIT_S, submission, SUBMIT_TAG, trade_signed, UNFUNDED,
    UNKNOWN_ACCOUNT, UNKNOWN_OP, UNKNOWN_SESSION, UNPLACED_RANGES, UNPLACED_S, VALIDATORS, verify_certificate,
    weight_quorum, WORM_KINDS, leader_row_record, LEADER_ROW_WHAT, parse_leader_row_record, WORM_CONTROL,
    WORM_REFUSED, WORM_REGISTER, WORM_TICK, WORM_UPLOAD_PART, WORM_VM_KINDS, WORM_VM_LEADER_KINDS
)
from service_market import (  # noqa: E402,F401
    Authority, carried_roots, credit_of, deprecated_from, genesis_slh, Hub, Market, oracle_of, pair_step, Pending,
    reanchor_recipients, root_owner, StateMismatch, Term, WormVm
)
from service_link import ChainLink  # noqa: E402,F401
from service_terms import ChainTerms, card_hosts, profiled_card_driver  # noqa: E402,F401
from service_api import Api, expiry_of, GRID, NO_EXPIRY_TS, owner_of, product_id  # noqa: E402,F401
from service_http import AdminHandler, Handler, Server  # noqa: E402,F401


# -- the named profiles (profiles/<name>.json; docs/building.md) --
PROFILES = HERE / 'profiles'
MARKET_SET_KEYS = {'TC_TERM_LIVE_POLL_SLEEP_US'}   # the driver's service-loop sleep (cb_term_stream_gpu.py): host polling only
PROFILE = None            # the loaded --profile, if any
PROFILE_BASE = None       # the matching base format when --profile ends in -transfer
PROFILE_TRANSFER = None   # the profile for an explicitly supplied futures transfer bundle
PROFILE_SPOT = None       # with a spot market: profiles/<--profile>-spot.json, the spot market's bundle's (service_spot.py)
PROFILE_SPOT_TRANSFER = None   # with --spot-transfer-bundle: profiles/<--profile>-spot-transfer.json
PROFILE_UNIFIED = None    # with a unified chain: profiles/<--profile>-unified.json, its bundle's (service_unified.py)
PROFILE_SPOT_TERMINAL = None   # with --spot-terminal: profiles/<--profile>-spot-terminal.json (contract 16.2)
# A weekly market (AMBA-WK) under a non-relisting --profile P runs its own re-listing build: P-relist-ranges or P-relist,
# whichever marker its bundle holds, and that profile's -transfer half for --weekly-transfer-bundle.
PROFILE_WEEKLY = None
PROFILE_WEEKLY_TRANSFER = None
TEST_NAME = re.compile(r'(^|_)(TEST|BENCH|FAULT|MUTANT)(_|$)')


def futures_bundle_profile(profile, bundle):
    """Weekly fleets also accept their non-relisting profile with the same ranges and transfer format."""
    if not profile or profile.get('build', {}).get('TC_RELIST') != '1':
        return profile
    name = profile['profile']
    legacy = name.replace('-relist', '')
    if not (bundle / f'{name}.json').exists() and (bundle / f'{legacy}.json').exists():
        return json.loads((PROFILES / f'{legacy}.json').read_text())
    return profile


def transfer_format(bundle):
    return json.loads((bundle / 'profile.json').read_text())['environment'].get('TC_TERM_MARKET_TRANSFER') == '1'


def futures_spec_profile(profile, profile_base, spec, bundle, transfer_hold, has_transfer_bundle):
    if profile_base and (spec[0] in transfer_hold or (has_transfer_bundle and not transfer_format(bundle))):
        profile = profile_base
    return futures_bundle_profile(profile, bundle)


def market_spec_profile(args, spec):
    if getattr(spec, 'unified', False) and PROFILE_UNIFIED is not None:
        return PROFILE_UNIFIED          # a unified chain's own bundle (service_unified.py)
    if spec[0] in args.spot_markets:
        if PROFILE_SPOT_TERMINAL is not None and spec[0] in (getattr(args, 'spot_terminal', None) or ()):
            return PROFILE_SPOT_TERMINAL    # the spot chain's last term (contract 16.2)
        if PROFILE_BASE and spec[0] not in args.transfer_hold:
            return PROFILE_SPOT_TRANSFER
        return PROFILE_SPOT
    if getattr(spec, 'weekly', False) and PROFILE_WEEKLY is not None:
        return PROFILE_WEEKLY_TRANSFER if PROFILE_WEEKLY_TRANSFER and transfer_format(spec[2]) else PROFILE_WEEKLY
    return futures_spec_profile(PROFILE, PROFILE_BASE, spec, spec[2], args.transfer_hold, args.transfer_bundle)


def successor_bundle(args, spec):
    """The transfer bundle a market's transfer-format terms run: a spot market's --spot-transfer-bundle, a weekly
    market's --weekly-transfer-bundle (its own re-listing build) when given, every other futures market's
    --transfer-bundle."""
    if getattr(spec, 'spot', False):
        return getattr(args, 'spot_transfer_bundle', None)
    if getattr(spec, 'weekly', False) and getattr(args, 'weekly_transfer_bundle', None):
        return args.weekly_transfer_bundle
    return getattr(args, 'transfer_bundle', None)


def market_environment(args, bundle, market_id, profile_doc=None):
    """A market's endpoint switches: the bundle's profile, --overlay files, LATEST_ARRIVAL (unless --profile-only), the
    spares, edge admission off, then --profile's decisions, then --set, then what the service itself sets (the
    opening, the run-time market, certificates). Returns (environment, bundle profile, root)."""
    profile = json.loads((bundle / 'profile.json').read_text())
    root = str(bundle.resolve())
    environment = {k: v.replace('/CORE_B_BUNDLE', root) for k, v in profile['environment'].items()}
    for overlay in args.overlay:
        environment.update(json.loads(overlay.read_text()).get('environment', {}))
    if not args.profile_only:
        environment.update(LATEST_ARRIVAL)
    environment['TC_TERM_ARRIVAL_SPARE_RANGES'] = str(args.spares)
    # v12's edge admission (signatures checked on the card before ordering) needs the term's end position
    # when the term starts (tc_term_edge_config: arrival::end_position); a service term's end is chosen
    # later by the gateway. So the service runs v12 with it off, and the settings that require it.
    environment.update({'TC_TERM_EDGE_SIGNATURE': '0', 'TC_TERM_EDGE_GRANT_FORWARD': '0',
                        'TC_TERM_EDGE_RELIABLE_DENIAL': '0', 'TC_TEST_OVERLAP_INPUT_TILES': '0'})
    # A spot market (service_spot.py) imports nothing: no oracle, credit pool or mark rows (TC_SPOT has none of them).
    spot = market_id in {m[1] for m in getattr(args, 'market', ()) if getattr(m, 'spot', False)}
    # A unified chain (service_unified.py) takes its sections' LIST, RETIRE and ROLL rows (TC_TERM_SECTION_RING) and none
    # of the oracle's, the credit pool's or the mark's (TC_UNIFIED refuses TC_CREDIT, TC_ORACLE_CASH, TC_WORM_GUARD).
    unified = market_id in {m[1] for m in getattr(args, 'market', ()) if getattr(m, 'unified', False)}
    if unified:
        environment['TC_TERM_SECTION_RING'] = str(args.state_dir.resolve() / 'sections' / f'u{market_id}' /
                                                  'ring-{role}.bin')
        spot = True
    # The oracle (oracle_gateway.py): every validator's driver posts its service's ring file into the card's import ring.
    if getattr(args, 'oracle', None) and not spot:
        environment['TC_TERM_ORACLE_RING'] = str(Path(args.oracle).resolve() / f'm{market_id}' / 'ring-{role}.bin')
    # The credit pool (credit_gateway.py): every validator's driver posts its credit service's ring file beside it.
    if getattr(args, 'credit', None) and not spot:
        environment['TC_TERM_CREDIT_RING'] = str(Path(args.credit).resolve() / f'm{market_id}' / 'ring-{role}.bin')
    # A unified chain's spot house (spot_house.py, contract 21): its HOUSE_LINE and HOUSE_TARGET rows are the credit
    # services' too, posted beside the section rows.
    if unified and getattr(args, 'credit', None) and market_id in getattr(args, 'spot_house_ids', ()):
        environment['TC_TERM_CREDIT_RING'] = str(Path(args.credit).resolve() / f'm{market_id}' / 'ring-{role}.bin')
    # The oracle mark (mark_feed.py): its rows (op 5) posted into the same ring, a third file.
    if getattr(args, 'mark', None) and not spot and not any(
            m[1] == market_id and getattr(m, 'weekly', False) for m in getattr(args, 'market', ())):
        environment['TC_TERM_MARK_RING'] = str(Path(args.mark).resolve() / f'm{market_id}' / 'ring-{role}.bin')
    if args.profile:
        apply_profile(profile_doc or futures_bundle_profile(PROFILE, bundle), environment)
    if getattr(args, 'roster', None):
        multihost_environment(environment, args.roster, market_id)
    for item in args.set:
        k, _, v = item.partition('=')
        environment[k] = v
    # --market-set ID:KEY=VALUE: one market's host-side polling only (MARKET_SET_KEYS), after --set. A market that
    # cannot trade yet (a quarter listed ahead) or trades little (spot) need not spin its validators' polling threads.
    for item in getattr(args, 'market_set', None) or ():
        mid, _, kv = item.partition(':')
        k, _, v = kv.partition('=')
        if mid == str(market_id):
            environment[k] = v
    if spot:
        environment.pop('TC_TERM_RANGES', None)
        environment.pop('TC_TERM_RELIST', None)
        environment.pop('TC_TERM_WORM_VM_OPEN', None)     # the VM-on profile's --set: a spot build has no v2 bank
    elif getattr(args, 'ranges', False):
        environment['TC_TERM_RANGES'] = '1'
    if not unified:
        # The unified chain's engine bank opening (--unified-worm's --set): a fleet's one --set reaches every market,
        # and no other market opens that bank (ChainLink refuses it there).
        environment.pop('TC_TERM_UNIFIED_WORM_VM_OPEN', None)
    if unified:
        # The engine's sizes and commitment form (contract 14.9) the driver's readback and the replay take: the bundle's
        # profile names them when they are not the contract's defaults (8 sections, 256 entries, u2).
        for key in ('TC_TERM_UNIFIED_SECTIONS', 'TC_TERM_UNIFIED_DIRECTORY', 'TC_TERM_UNIFIED_FUTURE_SLOTS',
                    'TC_TERM_UNIFIED_FORM', 'TC_TERM_UNIFIED_SPOT_HOUSE'):
            if profile.get('environment', {}).get(key):
                environment[key] = profile['environment'][key]
    if getattr(args,'market_transfer',None):
        if args.fake_chain:
            environment['TC_TERM_ROW_PROOFS'] = '1'
        elif environment.get('TC_TERM_ROW_PROOFS') != '1':
            raise ValueError('--market-transfer requires a row-proof bundle')
    if environment.get('TC_TERM_MARKET_TRANSFER') == '1' and not getattr(args, 'market_transfer', None):
        raise ValueError('--market-transfer and the bundle profile must agree')
    if not args.settle_positions:
        environment['TC_SERVICE_OPENING'] = '1'
    elif environment.get('TC_TERM_RANGES') == '1':
        raise ValueError('capped range terms require a carried service opening')
    # v12 takes the market at run time (TC_TERM_MARKET_ID), but only a 100k-scale build exports the kernels
    # that set it: there one bundle serves every market. The service's 1,024-account builds name their
    # market at build time (TC_SERVICE_MARKET, build-markets.sh), so nothing is set for them.
    if G.ACCOUNTS > 1024:
        environment['TC_TERM_MARKET_ID'] = str(market_id)
    # Result certificates (decision 3): on unless --no-certificates (a bundle built before them).
    environment['TC_TERM_RESULT_CERTIFICATES'] = '0' if args.no_certificates else '1'
    # Row proofs (docs/receipts.md): on when the bundle's profile has them (a
    # TC_ROW_PROOFS=1 build sets TC_TERM_ROW_PROOFS=1), unless --no-row-proofs; they need certificates.
    row_proofs = (not args.no_certificates and not getattr(args, 'no_row_proofs', False) and
                  environment.get('TC_TERM_ROW_PROOFS') == '1')
    environment['TC_TERM_ROW_PROOFS'] = '1' if row_proofs else '0'
    if args.profile and PROFILE.get('build', {}).get('TC_RELIST') == '1' and not environment.get('TC_TERM_RELIST'):
        # A fleet-wide proposal belongs only to the futures bundle that can sign it.
        environment['TC_TERM_RELIST_JSON'] = ''
    return environment, profile, root


def multihost_block(profile=None):
    """The layout of validators on separate hosts (profiles/production.json "multihost"): its defaults hold with any
    --roster, with or without a profile; under the profile its pinned settings are checked (multihost_refusals)."""
    return (profile or json.loads((PROFILES / 'production.json').read_text())).get('multihost', {})


def multihost_environment(environment, roster, market_id):
    """A market's switches on separate hosts: the layout's defaults (the relay, per-peer sending, the pacing measured
    on four hosts; docs/runtime.md) and the followers' body
    stripes as the roster has them (the endpoint refuses any other count). --set comes after. The relay only when the
    roster has its ports (a one-market roster made without --relay runs as before, without it)."""
    whole = MH.Roster.load(str(roster).partition('#')[0])
    view = whole.market(market_id)
    environment.update(multihost_block(PROFILE)['environment'])
    if not view.has_relay():
        environment.pop('TC_TERM_BRIDGE_RELAY', None)
    # The pacing cap is per process and destination host, and each market is its own process: n markets share the
    # links, so each paces at 1/n of the cap measured for one (800 Mbit/s: about 266 for three).
    n = len(whole.views())
    if n > 1 and environment.get('TC_BRIDGE_TX_PACE_MBPS'):
        environment['TC_BRIDGE_TX_PACE_MBPS'] = str(max(1, int(float(environment['TC_BRIDGE_TX_PACE_MBPS']) / n)))
    environment['TC_TERM_BRIDGE_RX_STRIPES'] = str(len(view.endpoints[1]['body']))


def multihost_refusals(profile, environment, relay_ports=True):
    """Under a roster: the profile's multihost settings pinned (the relay only where the roster has its ports), and the
    pacing on (no pacing stalled the cards)."""
    block, out = profile.get('multihost') or {}, []
    for name in block.get('pinned', []):
        if name == 'TC_TERM_BRIDGE_RELAY' and not relay_ports:
            continue
        if environment.get(name) != block['environment'][name]:
            out.append(f'{name} must be {block["environment"][name]} on separate hosts ({environment.get(name)})')
    for name in block.get('positive', {}):
        try:
            on = float(environment.get(name, '')) > 0
        except ValueError:
            on = False
        if not on:
            out.append(f'{name} must be above 0 on separate hosts ({environment.get(name)}): {block["positive"][name]}')
    return out


def apply_profile(profile, environment):
    """The profile's switch table: keep and off pin their value, remove and renamed drop the name; then its own
    environment (e.g. the renamed TC_TERM_REPLY_FORMAT)."""
    for name, row in profile['switches'].items():
        if row['decision'] in ('remove', 'renamed'):
            environment.pop(name, None)
        else:
            environment[name] = row['value']
    environment.update(profile['environment'])


def bundle_cuda_arch(root):
    """The chip a bundle was built for: its build-production.sh marker's cuda_arch (None without a bundle or marker)."""
    if not root:
        return None
    for marker in sorted(Path(root).glob('production*.json')):
        try:
            arch = json.loads(marker.read_text()).get('cuda_arch')
        except (OSError, ValueError, AttributeError):
            continue
        if arch:
            return arch
    return None


def environment_refusals(profile, environment, root=None):
    """What the profile refuses in a market's final environment: any switch named TEST, BENCH, FAULT or MUTANT that
    its table does not keep (or turn off) at exactly that value, a table switch at another value, its own
    environment changed, a setting outside its "ranges", and (with the bundle's `root`) a no-disk library that is not
    the bundle's own."""
    out = []
    table = profile['switches']
    if environment.get('TC_TERM_RANGES') == '1' and profile['build'].get('TC_RANGES') != '1':
        out.append('TC_TERM_RANGES=1 requires a futures profile built with TC_RANGES=1')
    for name, value in sorted(environment.items()):
        row = table.get(name)
        if TEST_NAME.search(name) and (row is None or row['decision'] not in ('keep', 'off')):
            out.append(f'{name}={value} is a test switch the profile does not allow')
    for name, row in table.items():
        if row['decision'] in ('keep', 'off') and environment.get(name) != row['value']:
            out.append(f'{name} must be {row["value"]} ({environment.get(name)})')
        if row['decision'] in ('remove', 'renamed') and name in environment:
            out.append(f'{name} is {row["decision"]} in the profile')
    at_most = {k: v for k, v in profile.get('per_card_at_most', {}).items() if isinstance(v, dict)}
    for name, value in {**profile['environment'], **profile.get('bundle_environment', {})}.items():
        if name in at_most and environment.get(name) != value:
            # A per-role list a smaller card may lower (profiles/production.json "per_card_at_most"): the same
            # length, each role between the rule's min and the pinned count.
            # `min_by_arch`: a lower floor for a bundle built for a smaller card's chip (its marker's cuda_arch), e.g.
            # the RTX 3060 build (sm_86, 28 compute units). The 4080S build (sm_89) is the base and keeps `min`.
            low = int(at_most[name].get('min_by_arch', {}).get(bundle_cuda_arch(root), at_most[name]['min']))
            pinned, got = value.split(','), (environment.get(name) or '').split(',')
            try:
                fits = len(got) == len(pinned) and all(low <= int(g) <= int(p) for g, p in zip(got, pinned))
            except ValueError:
                fits = False
            if not fits:
                out.append(f'{name} must be {value} or lower per role, each at least {low} ({environment.get(name)})')
            continue
        if environment.get(name) != value:
            out.append(f'{name} must be {value} ({environment.get(name)})')
    # The oracle (profiles/production.json "oracle_on"): settings that must be set, at any value (a market's ring file).
    for name in profile.get('oracle_on', {}).get('environment_set', []):
        if not environment.get(name):
            out.append(f'{name} must be set (the oracle services\' ring files: --oracle)')
    # The credit pool (profiles/production-credit.json "credit_on"): the credit services' ring files.
    for name in profile.get('credit_on', {}).get('environment_set', []):
        if not environment.get(name):
            out.append(f'{name} must be set (the credit services\' ring files: --credit)')
    # Worm VM v2 (profiles/production-credit-vm.json "worm_vm_on"): the fresh bank's opening, without the TEST mark.
    for name in profile.get('worm_vm_on', {}).get('environment_set', []):
        fields = (environment.get(name) or '').split(';')
        if not environment.get(name):
            out.append(f'{name} must be set (the v2 bank\'s opening: --set {name}=funds;allocations;units;margin_bps)')
        elif len(fields) > 5 and fields[5] not in ('', '0'):
            out.append(f'{name}: the opening\'s mark is TEST (a chain without an oracle)')
    if profile.get('worm_vm_on'):
        for name in ('TC_TERM_WORM_VM_WATCH', 'TC_TERM_WORM_VM_TIMING'):
            if environment.get(name, '0') != '0':
                out.append(f'{name} is for TEST runs (the profile\'s worm_vm_on "never")')
    # The engine's worm on a unified chain (profiles/production-credit-vm-unified-house-worm.json "unified_worm_on"): the
    # fresh bank's opening in its own form (market;units[;params]), never the futures one.
    for name in profile.get('unified_worm_on', {}).get('environment_set', []):
        if not environment.get(name):
            out.append(f'{name} must be set (the engine bank\'s opening: --set {name}=market;units[;params])')
        else:
            try:
                WormVm.unified(environment[name])
            except ValueError as error:
                out.append(f'{name}: {error}')
    if profile.get('unified_worm_on'):
        for name in ('TC_TERM_WORM_VM_OPEN', 'TC_TERM_WORM_VM_WATCH', 'TC_TERM_WORM_VM_TIMING'):
            if environment.get(name, '0') not in ('0', ''):
                out.append(f'{name} is not this profile\'s (its unified_worm_on "never")')
    # No disk on the path (profiles/production.json "nodisk"): run-time settings that must be on, at any value.
    for name in profile.get('nodisk', {}).get('positive', {}):
        try:
            on = float(environment.get(name, '')) > 0
        except ValueError:
            on = False
        if not on:
            out.append(f'{name} must be above 0 ({environment.get(name)}): background checkpoints')
    for name, rule in profile.get('ranges', {}).items():
        if not isinstance(rule, dict):
            continue
        value = environment.get(name) or rule.get('default')
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = None
        if number is None or not rule['min'] <= number <= rule['max']:
            out.append(f'{name} must be {rule["min"]}..{rule["max"]} ({environment.get(name)})')
    if root is not None:
        for name, path in profile.get('nodisk', {}).get('bundle_files', {}).items():
            if environment.get(name) != f'{root}/{path}':
                out.append(f"{name} must be the bundle's own {path} ({environment.get(name)})")
    return out


def bundle_refusals(profile, bundle):
    """A bundle the profile runs: built by build-production.sh from the profile's build switches (production.json in
    the bundle), every file SHA256SUMS lists (cubins, host libraries, the driver) unchanged since."""
    marker = bundle / f'{profile["profile"]}.json'
    if not marker.exists():
        return [f'{bundle}: no {marker.name} (build it with build-production.sh)']
    built = json.loads(marker.read_text())
    out = [f'{bundle}: built with {k}={built.get("build", {}).get(k)}, the profile has {v}'
           for k, v in profile['build'].items() if built.get('build', {}).get(k) != v]
    if profile['build'].get('TC_RELIST') == '1' and built.get('build', {}).get('TC_COMPACT_STACK') == '1':
        out.append(f'{bundle}: rebuild the relist bundle with TC_COMPACT_STACK off')
    sums = bundle / 'SHA256SUMS'
    if not sums.exists():
        return out + [f'{bundle}: no SHA256SUMS']
    for line in sums.read_text().splitlines():
        digest, _, name = line.partition('  ')
        path = bundle / name.lstrip('*')
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            out.append(f'{bundle}: {name} differs from SHA256SUMS')
    # The build's halves of its switches (pinned/build.sh writes them into profile.json): never set by the profile
    # itself, so a bundle built without them is refused rather than run with a switch its cubins lack.
    bundle_env = json.loads((bundle / 'profile.json').read_text())['environment']
    for name, value in profile.get('bundle_environment', {}).items():
        if bundle_env.get(name) != value:
            out.append(f'{bundle}: profile.json has {name}={bundle_env.get(name)}, the profile needs {value}')
    return out


def mainnet_source_refusals(bridge_sources):
    """--bridge mainnet: the four observers' Solana sources (--bridge-sources) must be four rpc sources answered by
    four different providers (registrable domains, https, no IP or forwarder). One provider for all four, as the
    default (the gateway's endpoint x4) was, lets that provider alone certify a deposit Solana never saw
    ."""
    sources = (bridge_sources or '').split(',') if bridge_sources else []
    if len(sources) != 4:
        return ['--bridge mainnet needs --bridge-sources S0,S1,S2,S3: four Solana RPC sources from four different '
                'providers (L1SVC_BRIDGE_SOURCES)']
    out, providers = [], []
    for i, spec in enumerate(sources):
        try:
            providers.append(BV.source_provider(spec))
        except ValueError as error:
            out.append(f'--bridge-sources #{i}: {error}')
    if not out and len(set(providers)) != 4:
        out.append(f'--bridge-sources: four different providers needed, got {sorted(set(providers))}')
    return out


def service_refusals(profile, args):
    """The service flags the profile requires (its "service" block) and what it never runs."""
    want, out = profile['service'], []
    if args.accounts != want['accounts']:
        out.append(f'--accounts {want["accounts"]} (not {args.accounts})')
    if args.backed != want['backed']:
        out.append('--backed')
    if not args.bridge and want.get('bridge_required', True):
        out.append(f'--bridge CLUSTER --bridge-mode {want["bridge_mode"]}')
    elif not args.bridge:
        pass        # no bridge: deposits closed (nothing enters or leaves the chain; no observer runs)
    elif args.bridge_mode != want['bridge_mode']:
        out.append(f'--bridge CLUSTER --bridge-mode {want["bridge_mode"]}')
    elif not args.bridge.startswith(('devnet:', 'mainnet:')):
        # A fake Solana (fake:PATH) is the stand-in tests' only. A real cluster: devnet, or mainnet by name (real
        # money; bridge/carryover/LIVE-BRIDGE.md), which the profile's other checks already hold to the key holders'
        # validator keys (--validator-keys: bridge keys from their own secrets, never the public recipe's), production
        # roots, no legacy signing and no test faucet.
        out.append(f'--bridge {args.bridge.partition(":")[0]}: a TEST Solana; devnet:CONFIG or mainnet:CONFIG')
    if bool(args.relay) != want['relay']:
        out.append('--relay')
    if bool(args.legacy_signing) != want['legacy_signing']:
        out.append('--no-legacy-signing (the gateway signs for no one)')
    if bool(args.test_faucet) != want['test_faucet']:
        out.append('no --test-faucet')
    if args.no_certificates == want['certificates']:
        out.append('result certificates on (no --no-certificates)')
    if want.get('weights') and (args.weights or '') != ','.join(map(str, want['weights'])):
        out.append(f'--weights {",".join(map(str, want["weights"]))} (equal weights: any one validator may fail)')
    if want['open_from'] and args.open_from is None:
        out.append('--open-from (accounts open on the chain from the browser)')
    # The house worm: the profile's "house_worm" says whether it runs (its build switches in
    # "build", TC_WORM_VIEW / TC_WORM_GUARD); off until its card run passes.
    if want.get('house_worm') and (args.house_worm is None or not (args.worm_lib and args.worm_model)):
        out.append('--house-worm ACCOUNT --worm-lib LIB --worm-model MODEL (the house worm)')
    if not want.get('house_worm') and args.house_worm is not None:
        out.append('no --house-worm (the profile runs no worm)')
    # The oracle and settlement (oracle_gateway.py; the profile's "oracle_on").
    if want.get('oracle') and not (getattr(args, 'oracle', None) and getattr(args, 'oracle_service', None)):
        out.append('--oracle DIR --oracle-service BIN (oracle updates and settlement at expiry)')
    if getattr(args, 'oracle_test', None):
        out.append('no --oracle-test (a TEST clock)')
    # The oracle index (index_feed.py; fixed at 100, as on Solana) and the house worm's mark.
    if want.get('oracle_feed') and not getattr(args, 'oracle_feed', None):
        out.append('--oracle-feed SOURCE (the index reporter: profiles/*.env L1SVC_ORACLE_FEED)')
    if want.get('oracle_mark') and not getattr(args, 'oracle_mark', False):
        out.append('--oracle-mark (the fed index as the house worm\'s mark)')
    # The credit pool (credit_gateway.py; the profile's "credit_on"): on only where the profile has it.
    if want.get('credit') and not (getattr(args, 'credit', None) and getattr(args, 'credit_svc', None)):
        out.append('--credit DIR --credit-svc BIN (the staked-AMBA credit pool)')
    if want.get('credit') and not getattr(args, 'house_worm_chain', False):
        out.append('--house-worm-chain (the credit owner quotes through WORM_PLACE only)')
    if not want.get('credit') and getattr(args, 'credit', None):
        out.append('no --credit (the profile runs no credit pool)')
    # Oracle cash (docs/oracle.md; the profile's build TC_ORACLE_CASH=1): on only where the profile has it.
    if want.get('oracle_cash') and not getattr(args, 'oracle_cash', False):
        out.append('--oracle-cash (users\' collateral into the oracle and back)')
    if not want.get('oracle_cash') and getattr(args, 'oracle_cash', False):
        out.append('no --oracle-cash (the profile\'s bundles run no oracle cash)')
    if getattr(args, 'credit_test', False):
        out.append('no --credit-test (TEST prices and TEST AMBA)')
    if getattr(args, 'mark_test', None):
        out.append('no --mark-test (TEST index values)')
    # The carryover's stake from genesis, the Meteora price feed, the claims reader (docs/bridge.md).
    if want.get('credit_stakes') and not getattr(args, 'credit_stakes', None):
        out.append('--credit-stakes SNAPSHOT (the carryover\'s staked entries in the pool genesis)')
    if want.get('credit_price_feed') and not getattr(args, 'credit_price_feed', None):
        out.append('--credit-price-feed RPC (the Meteora AMBA/SOL price, Solana mainnet read-only)')
    if want.get('credit_claims') and not getattr(args, 'credit_claims', None):
        out.append('--credit-claims PROGRAM (the carryover program\'s claims, read-only)')
    # Production keys (docs/keys-and-identity.md): the validators' key holders and no root from a recipe.
    if getattr(args, 'test_recipe_validators', False) or not getattr(args, 'validator_keys', None):
        out.append('--validator-keys (the key holders), not --test-recipe-validators')
    if getattr(args, 'test_recipe_roots', False):
        out.append('no --test-recipe-roots (production roots: every slot but the service account opens on the chain)')
    for flag in ('fake_chain', 'settle_positions', 'profile_only'):
        if getattr(args, flag):
            out.append(f'no --{flag.replace("_", "-")}')
    return out


class Chain(ChainLink, ChainTerms):
    """One market's pipeline, its gateway link and its reader."""

    def __init__(self, hub, args, symbol, market_id, bundle, devices, client_port):
        self.hub, self.args = hub, args
        self.symbol, self.market_id, self.key = symbol, market_id, f'l1-{market_id}'
        # The product and quarter the symbol names (market_name): the oracle definition, the API's productId and
        # label, the credit pool and the bridge treat RAMX-27Q1 as RAMX's 2027-Q1 contract.
        self.product, period = market_name(symbol)
        self.quarter = None if period == 'weekly' else period
        self.weekly = symbol in getattr(args, 'weekly_markets', ())
        self.bundle, self.devices, self.client_port = bundle, devices, client_port
        self.root = hub.root / 'markets' / symbol
        self.root.mkdir(parents=True, exist_ok=True)
        self.key_cache = hub.root / 'key-cache'
        self.term = None
        # The chain's terms: its newest term's (every term carries its chain's), genesis.TERMS for a market with no term.
        newest = self.newest_manifest()
        if self.weekly and newest and not newest.get('relist'):
            raise SystemExit(f'{symbol}: configured schedule differs from the existing chain')
        self.weekly_manifest = newest if self.weekly else None
        self.terms = list(newest['terms'] if newest else G.TERMS)
        # The AMBA/USDC spot market (service_spot.py): declared with `:spot`, its chain's manifests carry `spot`; a chain
        # is one kind for good (a spot export is no futures opening, nor the other way).
        self.spot = symbol in getattr(args, 'spot_markets', ())
        # A unified chain (service_unified.py; contract 14): one chain, every market a section. At step A its own
        # section (the declared id) is a spot section, so the API serves it with the spot views (self.spot), its
        # balances read from the one row; it imports no oracle, credit or mark rows and runs no worm.
        self.unified = symbol in getattr(args, 'unified_markets', ())
        adopted = self.unified and newest is not None and newest.get('spot') and self.adoption_pending()
        if newest is not None and bool(newest.get('unified')) != self.unified and not adopted:
            kinds = ('a single market\'s', 'a unified')
            raise SystemExit(f'{symbol}: the chain is {kinds[bool(newest.get("unified"))]} chain; --market '
                             f'{"declares it unified" if self.unified else "needs :unified after its port"}')
        if self.unified:
            self.spot = True
            self.sections = None          # SectionFeed, made once the hub's state root is known (below)
        self.spot_centre = (getattr(args, 'spot_centre', None) or {}).get(symbol)
        self.spot_house_root = (getattr(args, 'spot_house_roots', None) or {}).get(symbol)   # spot_house.SpotHouse.keyed
        self.spot_terminal = symbol in (getattr(args, 'spot_terminal', None) or ())
        if newest is not None and not self.unified and bool(newest.get('spot')) != self.spot:
            raise SystemExit(f'{symbol}: the chain is a {"spot" if newest.get("spot") else "futures"} market\'s; '
                             f'--market {"declares it spot" if self.spot else "needs :spot after its port"}')
        if self.spot and newest is None and self.spot_centre is None:
            raise SystemExit(f'{symbol}: a new spot chain needs --spot-centre (its first grid\'s centre, USDC per AMBA)')
        self._scale = None
        self.history = []          # earlier terms' summaries (fills kept for the tape)
        self.pending = {}          # identity -> Pending
        self.reset_queues()
        self.nonces = {}           # account -> next nonce of its gateway session, this term
        self.keys = {}             # (account, session id) -> ed25519 private key
        self.roots = {}            # account -> Falcon root private key (TEST recipe, from the key cache)
        self.falcon = None
        self.falcon_lock = threading.Lock()
        self.last_counters = None  # (received, sent) per account at the last term's end, between terms
        self.open_refused = set()  # slots an OPEN was refused for (the free-account hint skips them)
        # Keyless slots an opening deposit funded (bridge_chain.cuh):
        # account -> the Falcon key it was funded for, kept across terms (the chain keeps only its tag), so the
        # gateway names the slot's bridge recipient before its OPEN (bridge_recipient) and the key's root its slot.
        self.funding = {int(a): bytes.fromhex(k) for a, k in B.load_state(self.root / 'funding.json', {}).items()}
        # Genesis collateral every account gets in term 1: none when the chain is backed (every unit came
        # through the bridge), else the test allocation.
        self.allocation = 0 if args.backed else G.DEFAULT_LOTS * G.LOT_COLLATERAL
        self.allocation_total = self.allocation * G.ACCOUNTS
        self.last_state = None     # the last term end's verdict on the chain's state (crossCheck termEnd)
        self.halted = None         # set when no next term can open from the validators' states (halt)
        # TEST (--test-hooks, rotate-validator): validators whose keys rotated, kept for every later genesis.
        path = self.root / 'rotated.json'
        self.rotated = json.loads(path.read_text()) if path.exists() else []
        self.pending_rotation = None
        self.session_geometry = {}
        profile_doc = None
        if args.profile:
            spec = next(m for m in args.market if m[1] == market_id)
            profile_doc = market_spec_profile(args, spec)
        given = self.bundle_setup(args, symbol, market_id, bundle, profile_doc)
        # Shared USDC (the shared-USDC spec): a term runs the bundle of its opening's format (the transfer
        # section or not: the bundle's TC_TERM_MARKET_TRANSFER), so a fleet that activates names both: the base bundle
        # (--market; it signs the activation at a term end) and the transfer bundle (--transfer-bundle), which every
        # term with the transfer section runs. An activated fleet may name the transfer bundle alone.
        self.formats = {given[1].get('TC_TERM_MARKET_TRANSFER') == '1': given}
        # A spot chain's transfer-format terms run its own transfer bundle (TC_SPOT x TC_MARKET_TRANSFER,
        # --spot-transfer-bundle), never the futures one.
        # A weekly market's, its own re-listing transfer build (--weekly-transfer-bundle) when given. A unified chain is one
        # chain: no transfer-format terms (service_unified.py).
        transfer_bundle = successor_bundle(args, next(m for m in args.market if m[1] == market_id))
        if transfer_bundle and True not in self.formats and symbol not in args.transfer_hold and not self.unified:
            if self.spot:
                profile = PROFILE_SPOT_TRANSFER
            elif self.weekly and PROFILE_WEEKLY_TRANSFER is not None:
                profile = PROFILE_WEEKLY_TRANSFER
            else:
                profile = futures_bundle_profile(PROFILE_TRANSFER, transfer_bundle)
            self.formats[True] = self.bundle_setup(args, symbol, market_id, transfer_bundle, profile)
        _, environment, self.cubin, self.bridge = given
        if self.weekly and not args.fake_chain and any(
                form[1].get('TC_TERM_RELIST') != '1' for form in self.formats.values()):
            raise SystemExit('AMBA-WK requires a TC_RELIST futures bundle')
        self.environment = environment
        if self.unified:
            import service_unified as SU
            self.sections = SU.SectionFeed(self, hub.root / 'sections')
            for key in ('TC_TERM_UNIFIED_SECTIONS', 'TC_TERM_UNIFIED_DIRECTORY', 'TC_TERM_UNIFIED_FUTURE_SLOTS',
                    'TC_TERM_UNIFIED_FORM', 'TC_TERM_UNIFIED_SPOT_HOUSE'):
                if environment.get(key):
                    os.environ[key] = environment[key]   # the replay's engine sizes, form and spot house (unified_state)
            if symbol in getattr(args, 'spot_house_symbols', {}) and environment.get('TC_TERM_UNIFIED_SPOT_HOUSE') != '1':
                raise SystemExit(f'--spot-house {symbol}: the chain\'s bundle is not a TC_UNIFIED_SPOT_HOUSE build (its '
                                 'profile.json environment has no TC_TERM_UNIFIED_SPOT_HOUSE=1)')
        self.ranges = not self.spot and environment.get('TC_TERM_RANGES') == '1'
        self.ring = int(environment.get('TC_TERM_RANGE_RING', '0') or 0)
        # The bundle's book size (pinned/build.sh records TC_MARKET_ORDERS when it is not 4,096): the replay's capacity.
        if environment.get('TC_MARKET_ORDERS'):
            os.environ['TC_MARKET_ORDERS'] = environment['TC_MARKET_ORDERS']
        self.carry_positions = not args.settle_positions
        # The oracle and settlement (oracle_gateway.py): its definition, the four services, the note accounts.
        self.oracle = None
        if getattr(args, 'oracle', None) and not self.spot:      # a spot market never settles: no oracle
            try:
                boards = OG.board_files(args.oracle_boards) if getattr(args, 'oracle_boards', None) else None
                if self.weekly:
                    definition = OG.weekly_definition(args.oracle, boards, hub.spot_clock)
                    board = json.loads((args.oracle / definition['board']).read_bytes())
                    self.challenge_s = board['params']['challengeWindowSecs']
                    self.spot_source = board['sources'][0]['fetch']
                    self.spot_key = board['sources'][0]['key']
                else:
                    definition = OG.definitions(args.oracle, [(symbol, market_id, self.product, self.quarter)],
                                                self.terms, hub.oracle_test, live=bool(args.oracle_feed),
                                                boards=boards)[symbol]
            except OG.TermsMismatch as error:
                raise SystemExit(f'{symbol}: {error}') from None
            self.oracle = OG.ChainOracle(self, args.oracle, args.oracle_service, definition, self.shared_falcon)
        if self.weekly and newest:
            WK.select(self, newest['relist'])
        self.house = None
        if args.house_worm is not None and not self.spot:     # the worm quotes futures rows (TC_SPOT refuses it)
            from house_worm import HouseWorm, OnChain
            if not (args.worm_lib and args.worm_model):
                raise SystemExit('--house-worm needs --worm-lib and --worm-model')
            if args.house_worm_chain:
                self.house = OnChain(self, args.house_worm, args.worm_lib.resolve(), args.worm_model.resolve())
            else:
                self.house = HouseWorm(self, args.house_worm, args.worm_lib.resolve(), args.worm_model.resolve(),
                                       (F.OP_LIMIT, F.OP_CANCEL))
        # The test faucet (deposits from a root-signed total: the dev chain's moves into a market) only when
        # asked (--test-faucet; docs/bridge.md). Its flag rides the opening
        # economics, so a sink without them has none. A production sink (TC_TEST_FAUCET=0) refuses the flag.
        self.test_faucet = bool(args.test_faucet) and self.carry_positions
        # Any client (docs/transactions.md): a TC_OPEN_CLIENTS=1 bundle's profile sets
        # TC_TERM_OPEN_CLIENTS (or --set it). The leader then answers each request at its sender, so this gateway
        # is one client among many: it gets only its own replies, and the positions between them that hold other
        # clients' requests are skipped by the replay (commit). TC_TERM_API_BIND_IPV4 (driver) picks the address
        # the leader listens on.
        self.open_clients = environment.get('TC_TERM_OPEN_CLIENTS') == '1'
        if self.open_clients and self.ring > 129:
            # The open leader keeps return addresses by range modulo 128 until the replies leave (the card refuses it too).
            raise ValueError('the range ring with open clients needs R <= 129')
        # Result certificates (decision 3): on unless --no-certificates (a bundle built before them).
        self.certificates = not args.no_certificates
        # Row proofs (docs/receipts.md): set by market_environment from the bundle.
        self.row_proofs = environment.get('TC_TERM_ROW_PROOFS') == '1'
        # Worm VM v2 (a TC_WORM_VM bundle; --set TC_TERM_WORM_VM_OPEN=...): the opening every validator gives its v2
        # bank each term (worm_vm_host.py), from which the gateway's view of the bank starts (service_market.WormVm,
        # ChainLink.worm_vm_model); None: no v2 opening on this market.
        self.worm_vm_spec = environment.get('TC_TERM_WORM_VM_OPEN') or None
        if self.worm_vm_spec:
            try:
                WormVm(self.worm_vm_spec)
            except ValueError as error:
                raise SystemExit(f'{symbol}: TC_TERM_WORM_VM_OPEN: {error}') from None
        # A unified chain's engine bank (--unified-worm; docs/worm.md 6.8, stage 3):
        # TC_TERM_UNIFIED_WORM_VM_OPEN, bound to the chain's own section (its leader's TICK rows name that market).
        unified_spec = environment.get('TC_TERM_UNIFIED_WORM_VM_OPEN') or None
        if unified_spec:
            if not self.unified or self.worm_vm_spec:
                raise SystemExit(f'{symbol}: TC_TERM_UNIFIED_WORM_VM_OPEN is a unified chain\'s opening, alone')
            try:
                vm = WormVm.unified(unified_spec)
            except ValueError as error:
                raise SystemExit(f'{symbol}: TC_TERM_UNIFIED_WORM_VM_OPEN: {error}') from None
            if vm.unified_market != market_id:
                raise SystemExit(f'{symbol}: TC_TERM_UNIFIED_WORM_VM_OPEN binds the bank to section {vm.unified_market}; '
                                 f'the chain\'s TICK rows name its own market {market_id}')
            self.worm_vm_spec = unified_spec
        elif self.unified and self.worm_vm_spec:
            raise SystemExit(f'{symbol}: a unified chain opens its bank from TC_TERM_UNIFIED_WORM_VM_OPEN '
                             '(market;units[;params]), not TC_TERM_WORM_VM_OPEN')
        # Production validator keys (docs/keys-and-identity.md): each validator's key holder makes its keys
        # and keeps them in memory only; the genesis takes their public keys and grants, and each term's drivers
        # take the secrets from their holders (TC_VALIDATOR_KEYS). This process asks for nothing secret.
        self.validator_keys = args.validator_keys
        if self.validator_keys:
            for _, env_of, _, _ in self.formats.values():
                env_of['TC_VALIDATOR_KEYS'] = str(Path(self.validator_keys).resolve())
        self.validator_identities = None   # the last term's validators (Falcon key digests), to log a rotation
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.sock.bind(('127.0.0.1', client_port))
        self.rollover_wanted = threading.Event()

    def bundle_setup(self, args, symbol, market_id, bundle, profile_doc):
        """One bundle's endpoint switches and programs: (bundle, environment, cubin, bridge library)."""
        environment, profile, root = market_environment(args, bundle, market_id, profile_doc)
        # The range ring (docs/runtime.md): --range-ring R, or TC_TERM_RANGE_RING from the profile,
        # an overlay or --set. The term configures exactly R ranges (the bootstrap and R - 1 spares) and reuses
        # them; --spares does not apply.
        if args.range_ring:
            environment['TC_TERM_RANGE_RING'] = str(args.range_ring)
        ring = int(environment.get('TC_TERM_RANGE_RING', '0') or 0)
        if ring:
            if ring < 14:  # the card's floor (docs/runtime.md): MAX_FLIGHT + 3
                raise ValueError('the range ring needs R >= 14')
            environment['TC_TERM_ARRIVAL_SPARE_RANGES'] = str(ring - 1)
        if environment['TC_TERM_EDGE_SIGNATURE'] == '1':
            # Edge admission turned on (--set TC_TERM_EDGE_SIGNATURE=1 ...) starts over an open end that the gateway's
            # end replaces (TC_TERM_EDGE_OPEN_END, docs/runtime.md).
            environment.setdefault('TC_TERM_EDGE_OPEN_END', '1')
        if args.profile:
            refusals = environment_refusals(profile_doc, environment, root)
            if args.roster:
                refusals += multihost_refusals(profile_doc, environment,
                                               MH.Roster.load(args.roster).market(market_id).has_relay())
            if refusals:
                raise SystemExit(f'{symbol}: the {profile_doc["profile"]} profile refuses this environment: ' + '; '.join(refusals))
            transfer = environment.get('TC_TERM_MARKET_TRANSFER') == '1'
            build = profile_doc['build']
            self.session_geometry[transfer] = dict(image_sessions=int(build['TC_TRAFFIC_SESSIONS']),
                                                   falcon_key_pool=int(build.get('TC_FALCON_KEY_POOL', 16384)))
        command = [c.replace('/CORE_B_BUNDLE', root) for c in profile['command']]
        return bundle, environment, Path(command[3]), Path(command[4])

    def supervise(self):
        try:
            number, opening, previous, anchor, mark, link = self.resume_point()
        except StateMismatch as mismatch:
            return self.halt(mismatch)
        weekly = getattr(self, 'weekly', False)
        if weekly and not opening.get('relist'):
            while not self.hub.stop.is_set():
                try:
                    ref = WK.reference(self, 1)
                    if ref:
                        opening['relist'] = ref['contract']
                        break
                except (ValueError, OSError) as error:
                    self.log('weekly-spot-unavailable', error=str(error))
                self.hub.stop.wait(1)
        while not self.hub.stop.is_set():
            try:
                self.start_term(number, opening, previous, anchor, mark, link)
                rejoin_at = time.monotonic() + REJOIN_POLL_S
                reason = None
                while not self.hub.stop.is_set():
                    if self.term.proc.poll() is not None:
                        raise RuntimeError(f'term {number} endpoint exited ({self.term.proc.returncode})')
                    if self.rollover_wanted.wait(0.5):
                        self.rollover_wanted.clear()
                        break
                    if weekly:
                        try:
                            if WK.propose(self):
                                reason = 'weekly-relist'
                                break
                        except (ValueError, OSError) as error:
                            self.log('weekly-spot-unavailable', error=str(error))
                    if self.term.absent and self.validator_keys and time.monotonic() >= rejoin_at:
                        # A validator sits this term out: once its key holder is back and the next set names it, the
                        # term ends (at the leader's close, a range boundary, as any rollover) so the next has all.
                        rejoin_at = time.monotonic() + REJOIN_POLL_S
                        back = self.rejoin_ready(self.term)
                        if back:
                            self.term.rejoin = back
                            self.log('rejoin-rollover', term=number, validators=back)
                            reason = 'rejoin'
                            break
                reason = 'stop' if self.hub.stop.is_set() else reason or 'rollover'
            except StateMismatch as mismatch:
                # Before any process of the term ran (corpus_for: the signed set cannot run a term): halt, never loop.
                return self.halt(mismatch)
            except Exception as error:
                reason = f'failure: {error}'
                self.log('term-failure', term=number, error=str(error), trace=traceback.format_exc(limit=4))
            if self.term is not None and self.term.number == number:
                try:
                    number, opening, previous, anchor, mark, link = self.end_term(reason)
                except StateMismatch as mismatch:
                    return self.halt(mismatch)
            else:
                number += 1
            if reason.startswith('failure'):
                time.sleep(self.args.restart_pause)


QUARTER_SYMBOL = re.compile(r'^([A-Z][A-Z0-9]*)-([0-9]{2})Q([1-4])$')


def market_name(symbol):
    """The product and period a market names. AMBA-WK is weekly. PRODUCT-YYQn is one quarter's contract: product RAMX,
    quarter 2027-Q1 (each card market settles once, so every quarter is a market chain of its own, as Solana listed
    "RAMX Q1 27"); any other symbol (RAMX, the form every market had before 9 December 2026) is its own product, its
    quarter the oracle definition's (oracle_gateway.definitions)."""
    if symbol.upper() == 'AMBA-WK':
        return 'AMBA', 'weekly'
    m = QUARTER_SYMBOL.match(symbol.upper())
    if not m:
        return symbol.upper(), None
    return m.group(1), f'20{m.group(2)}-Q{m.group(3)}'


class MarketSpec(tuple):
    """--market's (symbol, id, bundle, devices, client port), unpacked as five; `spot` when it names the AMBA/USDC
    spot market (service_spot.py); `unified` when it names a unified chain (service_unified.py)."""
    spot = weekly = False
    unified = False


def parse_market(text):
    """SYMBOL=ID:BUNDLE:DEVICES:CLIENT_PORT, e.g. NANDX=2:SERVICE_DIR/bundle-m2:1,2,3,0:9312, or one quarter's contract
    RAMX-27Q1=3:SERVICE_DIR/bundle-m3:0,1,2,3:9412 (market_name); `:spot` after the port names a spot market
    (AMBA=ID:SERVICE_DIR/bundle-mID:0,1,2,3:9314:spot, ID a market id no chain has used:
    docs/markets.md, service_spot.py); `:unified` a unified chain
    (AMBA=ID:SERVICE_DIR/bundle-u:0,1,2,3:9314:unified: ID the chain's MARKET and its first section's market id, a spot
    section whose grid --spot-centre places; the unified contract 14, service_unified.py)."""
    symbol, _, rest = text.partition('=')
    parts = rest.split(':')
    kind = parts.pop() if len(parts) == 5 else None
    if kind not in (None, 'spot', 'weekly', 'unified'):
        raise ValueError(f'--market {text}: the kind after the port is spot, weekly or unified, or omitted')
    market_id, bundle, devices, port = parts
    spec = MarketSpec((symbol.upper(), int(market_id), Path(bundle), devices, int(port)))
    spec.weekly = kind == 'weekly'
    if spec.weekly != (symbol.upper() == 'AMBA-WK') or (spec.weekly and int(market_id) != 6):
        raise ValueError('the AMBA weekly chain is AMBA-WK=6 with :weekly')
    spec.spot = kind == 'spot'
    spec.unified = kind == 'unified'
    return spec


def spot_centres(items, symbols):
    """--spot-centre: {SYMBOL: quote units a lot} from PRICE (every spot market) or SYMBOL=PRICE, a price in USDC per
    AMBA (spot_state.cost_of_usdc_per_amba)."""
    import spot_state as SP
    out = {}
    for item in items:
        symbol, _, price = item.rpartition('=')
        for s in ([symbol.upper()] if symbol else symbols):
            out[s] = SP.cost_of_usdc_per_amba(price)
            if out[s] <= 0:
                raise ValueError(f'--spot-centre {item}: a price above 0')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--market', action='append', required=True, type=parse_market,
                    help='SYMBOL=ID:BUNDLE:DEVICES:CLIENT_PORT, once a market (its leader is the first device); '
                         'SYMBOL PRODUCT-YYQn (RAMX-27Q1) is one quarter\'s contract (product RAMX, 2027-Q1: '
                         'market_name), any other its own product as before; every symbol and id once')
    ap.add_argument('--overlay', type=Path, action='append', default=[], help='profile environment overlays, in order')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--market-set', action='append', default=[], metavar='ID:KEY=VALUE',
                    help='one market\'s host polling (keys: ' + ', '.join(sorted(MARKET_SET_KEYS)) + '), after --set')
    ap.add_argument('--spares', type=int, default=512, help='spare ranges a term (the bundle holds at most its build)')
    ap.add_argument('--range-ring', type=int, default=0, metavar='R',
                    help='the range ring (TC_TERM_RANGE_RING): R range slots reused, so a term runs until an admin '
                         'rollover, a stop or a failure (no automatic rollover; --spares does not apply). R is at '
                         "most the bundle's MAX_RANGES; it needs a bundle built with TC_CB_TERM_RANGE_RING=1")
    ap.add_argument('--accounts', type=int, default=G.ACCOUNTS,
                    help="the bundles' roots (TC_TRAFFIC_ROOTS): 1,024, or 100,000 for a 100k-scale build")
    ap.add_argument('--state-dir', type=Path, required=True)
    ap.add_argument('--http', default='127.0.0.1:4500')
    ap.add_argument('--admin-http', help='the admin socket (POST /v1/l1/admin/...), default the --http host and port + 1000; '
                                         'keep it off every proxy and tunnel')
    ap.add_argument('--start-timeout', type=float, default=240)
    ap.add_argument('--end-timeout', type=float, default=60)
    ap.add_argument('--end-repair-grace', type=float, default=1.0,
                    help="open clients: seconds after the term's end before repairs end (other clients' last replies)")
    ap.add_argument('--restart-pause', type=float, default=5)
    ap.add_argument('--settle-positions', action='store_true',
                    help='for a sink built without TC_SERVICE_OPENING: settle positions at the last price at a term end')
    G.range_arguments(ap)
    ap.add_argument('--shared-card-host', action='store_true',
                    help='run local market endpoints in one CUDA context per physical card')
    ap.add_argument('--fake-chain', action='store_true', help='TEST: fake_chain.py stands in for the cards')
    ap.add_argument('--roster', type=Path,
                    help='validators on separate hosts (pinned/bundle/driver/multihost.py; docs/runtime.md): '
                         'the deployment\'s roster; its hub and every host\'s agent run beside this gateway, on the '
                         'leader\'s host, and --validator-keys names the hub\'s holder proxy. A roster with "markets" '
                         '(service/hosts.py roster) runs every --market it names; a one-market roster one market')
    ap.add_argument('--test-hooks', action='store_true',
                    help='TEST: a file tamper-next-opening in a market directory changes one balance of its next opening')
    ap.add_argument('--recover-checkpoint', action='store_true',
                    help='the manual fallback after a whole-box power loss: a term no quorum of validators left a state '
                         'for opens the next chain from its newest certified checkpoint whose state root checks on the '
                         'host (with --reanchor-chain); decisions after that checkpoint are lost. With none usable, the '
                         "term reopens from its own opening and all its decisions are lost (docs/runtime.md)")
    ap.add_argument('--reanchor-chain', action='store_true',
                    help='open a new chain from a last term end that carries no term-end statements (operator, once)')
    ap.add_argument('--reanchor-bridge-chain-of', type=int, metavar='TERM',
                    help='with --reanchor-chain: pin the bridge recipients under the chain id of TERM\'s end (each '
                         'market\'s own) instead of the last end\'s, for a chain an earlier re-anchor moved without '
                         'keeping them (docs/bridge.md)')
    ap.add_argument('--profile-only', action='store_true', help="the bundle's profile without LATEST_ARRIVAL")
    ap.add_argument('--house-worm', type=int, metavar='ACCOUNT',
                    help='house worm #0 (house_worm.py): the leader runs the model on the card, the gateway places its '
                         'guarded quotes as this account\'s orders; needs a -DTC_WORM_VIEW=1 bundle, --worm-lib, --worm-model')
    ap.add_argument('--house-worm-chain', action='store_true',
                    help='house worm #0 through the worm guard on chain (a TC_WORM_GUARD bundle): WORM sections, '
                         'placed and guarded by the validators')
    ap.add_argument('--worm-lib', type=Path, help='libworm.so (tensor/worm)')
    ap.add_argument('--worm-model', type=Path, help='the model file (AMWORM01), e.g. worm.py house0')
    ap.add_argument('--backed', action='store_true',
                    help='no genesis collateral: every unit on the chain came through the bridge (a new state dir)')
    ap.add_argument('--bridge', metavar='SOURCE',
                    help='USDC/AMBA backed 1:1 on Solana; SOURCE fake:PATH (TEST), devnet:CONFIG or mainnet:CONFIG '
                         '(real money: the validators\' bridge with the key holders and production roots only; '
                         'bridge_solana.py, bridge/carryover/LIVE-BRIDGE.md)')
    ap.add_argument('--market-transfer', nargs='?', const='1', default=os.environ.get('L1SVC_MARKET_TRANSFER'), metavar='GROUP',
                    help='use the validator-approved binary transfer registry with a v7 opening')
    ap.add_argument('--transfer-hold', action='append', metavar='SYMBOL',
                    default=[m for m in os.environ.get('L1SVC_TRANSFER_HOLD', '').split(',') if m],
                    help='with --market-transfer: the named market (repeatable, or L1SVC_TRANSFER_HOLD=A,B) does not '
                         'activate the transfer section: its terms stay on the base format (no activation statement) '
                         'while the others run activated; for a market whose activation cannot be proven yet. A held '
                         'transfer market also takes --recover-checkpoint, and a re-anchored one (--reanchor-chain) '
                         'reopens on the base format when no transfer ever moved (its new chain id is in no registry)')
    ap.add_argument('--transfer-bundle', type=Path, default=os.environ.get('L1SVC_TRANSFER_BUNDLE') or None, metavar='DIR',
                    help='the bundle built with TC_MARKET_TRANSFER=1 that every term with the transfer section runs, '
                         'beside each --market base bundle that runs a term without it (the activating term): a fleet '
                         'activates with one start (the shared-USDC spec); with --profile P it is checked '
                         'against profiles/P-transfer.json')
    ap.add_argument('--bridge-mode', choices=('gateway', 'validators'), default='gateway',
                    help="gateway: the dev phase (the gateway is the cash list and the one attester; needs "
                         "--test-faucet); validators: the validators observe Solana and sign releases, the gateway "
                         "only relays (docs/bridge.md; no faucet)")
    ap.add_argument('--solana-rpc', metavar='SPEC',
                    help="the gateway's Solana endpoint in place of the bridge config's rpc (and the observers' when no "
                         "--bridge-sources): a URL, or keyfile:PROVIDER:PATH (PROVIDER a name in "
                         "bridge_validators.KEYED_RPC, e.g. keyfile:PROVIDER:/path/to/key-file): the API key read "
                         "from that file, kept in memory, never logged; the provider's public endpoint the fallback on 429 or 5xx")
    ap.add_argument('--bridge-sources', metavar='S0,S1,S2,S3',
                    help="validators mode: each validator's own Solana source (fake:PATH | rpc:URL | "
                         "rpc:keyfile:PROVIDER:PATH); an observer never falls back to another endpoint. Default the "
                         "--bridge cluster's (fake: its file; devnet: its RPC endpoint) for all four; mainnet: "
                         "required, four https sources of four different providers")
    ap.add_argument('--no-certificates', action='store_true',
                    help='for a bundle built before result certificates (decision 3): count replies as committed '
                         'without them')
    ap.add_argument('--no-row-proofs', action='store_true',
                    help="row proofs off for a bundle built with them (TC_ROW_PROOFS=1: its profile sets "
                         "TC_TERM_ROW_PROOFS=1): the leader sends none and applied rows count with their certificate alone")
    ap.add_argument('--record-row-proofs', type=int, default=0, metavar='N',
                    help="TEST: write each term's first N verified rows (request, row, proof parts, receipt root) to "
                         "row-proofs.jsonl in its directory (test_row_proofs.py's vectors from the cards)")
    ap.add_argument('--test-faucet', action='store_true',
                    help="TEST: the genesis faucet flag (a deposit credits a root-signed total: the dev bridge's moves "
                         "into a market); a production sink (TC_TEST_FAUCET=0) refuses it. Off by default")
    ap.add_argument('--open-from', type=int,
                    help='account slots from this one on are keyless at genesis: they open on the chain (OPEN with its '
                         'two KEY parts, docs/runtime.md); the gateway holds TEST root keys only below it. '
                         "Taken by a chain's first term (later terms carry it, with the slots opened since)")
    ap.add_argument('--legacy-signing', action=argparse.BooleanOptionalAction, default=False,
                    help="TEST: the gateway signs for accounts with its TEST keys (the old unsigned routes: anyone who "
                         "reaches the gateway acts as any recipe account). Off by default (every request comes signed by "
                         "its account through /v1/l1/submit); dev and the stand-in tests ask for it")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument('--validator-keys', type=Path, metavar='DIR',
                     help="production validator keys: the four key holders' socket directory "
                          '(pinned/bundle/driver/validator_keys.py serve --dir DIR --validator I; keys made from '
                          'getrandom() and held in memory only, docs/keys-and-identity.md)')
    who.add_argument('--test-recipe-validators', action='store_true',
                     help="TEST: the four public recipe validators ('traffic-validator-i'), key files in each genesis")
    ap.add_argument('--test-recipe-roots', action='store_true',
                    help='TEST: genesis account roots from the public recipe, below --open-from (the gateway holds their '
                         'keys: legacy signing). Without it (production) no root comes from a recipe: every slot opens '
                         'on the chain (OPEN) but slot 0, the service account, whose keys each genesis makes and drops '
                         '(genesis.py); needs --no-legacy-signing')
    ap.add_argument('--deprecate', choices=sorted(F.SCHEMES), action='append', default=[],
                    help='a scheme the market starts with deprecated at genesis (its description\'s deprecation section, '
                         'docs/keys-and-identity.md): ed25519 makes the bootstrap and the gateway grant '
                         'Falcon-512 sessions; falcon leaves only paired roots acting')
    ap.add_argument('--validator-identity', action='store_true',
                    help="every term's description takes the validators' SLH-DSA identity keys (their key holders', or "
                         "TEST the recipe's): each term end is SLH-signed, and a deprecation (POST "
                         '/v1/l1/admin/deprecate) is certified by them (docs/keys-and-identity.md)')
    ap.add_argument('--relay', action='store_true',
                    help="tell the site to sign in the browser (/v1/config l1.relay) with legacy signing still on")
    ap.add_argument('--oracle', type=Path, metavar='DIR',
                    help='the oracle and settlement (oracle_gateway.py): the markets\' definitions (DIR/markets.json, made '
                         'once), each validator\'s oracle service and keys, the services\' ring files the drivers post '
                         '(TC_TERM_ORACLE_RING); needs --oracle-service and --open-from')
    ap.add_argument('--oracle-service', type=Path, metavar='BIN', help='tensor-oracle-svc (tensor/model)')
    ap.add_argument('--oracle-feed', metavar='SOURCE',
                    help='LIVE: the index reporter (index_feed.py) feeds each market\'s oracle the SOURCE\'s value '
                         '(solana-api[=URL]: the Solana site\'s index; file:PATH: a JSON {"RAMX": "100.5", ...} the '
                         'owner or a fetcher keeps; fixed:RAMX=100,NANDX=100; board: each market\'s board definition, '
                         'every source by its own fetch kind, --oracle-boards) instead of the test sequencer\'s fake '
                         'prices; a market defined on the fake feed switches to it once (oracle_gateway.definitions)')
    ap.add_argument('--oracle-boards', type=Path, metavar='DIR',
                    help='LIVE: board definitions (amoeba.l1.board.v1 files, tensor/model/boards/): a live market whose '
                         'product has one runs its oracle on it (its items, sources and parameters; '
                         'oracle_gateway.adopt_board), each source fed by its own fetch kind with --oracle-feed board')
    ap.add_argument('--oracle-fetch-every', type=float, default=900.0, metavar='S',
                    help='--oracle-feed board: how often each fetched page (a CFM category page) is read again; the '
                         'inbox is still written every --oracle-feed-every with the newest values; default 900')
    ap.add_argument('--oracle-mark', action='store_true',
                    help='LIVE, a TC_WORM_GUARD bundle that takes the oracle price import (op 5): '
                         'every validator\'s oracle service puts the contract\'s live value in its ring file as oracle '
                         'price rows, on its own host, and the leader\'s service imports the newest: the house worm\'s '
                         'mark. Needs --oracle-feed; not with --mark')
    ap.add_argument('--oracle-mark-max-age', type=int, default=900, metavar='S',
                    help='the leader imports an oracle price only while the source\'s newest print is at most S seconds '
                         'old at its clock (the coordinator, 3 December 2026: "stop posting a stale index"); default '
                         '900 (the reporter\'s 60 s, the 100 s challenge window and margin)')
    ap.add_argument('--oracle-feed-every', type=float, default=60.0, metavar='S',
                    help='how often the reporter reads its source and writes each market\'s inbox (a value, or a '
                         'heartbeat that moves the oracle\'s clock); default 60')
    ap.add_argument('--oracle-test-users', metavar='N,CASH,AMBA',
                    help='TEST (with --oracle-test): accounts 1..N start with this much oracle cash and AMBA in the '
                         "lists' genesis, for users' own oracle calls on the stand-in (oracle_user.py)")
    ap.add_argument('--oracle-test', metavar='EXPIRY_IN_S:SPEED[:SCENARIO]',
                    help='TEST: new markets\' definitions run the oracle\'s log on a test clock at SPEED, so the expiry '
                         'comes EXPIRY_IN_S from now (SCENARIO oracle or fallback)')
    ap.add_argument('--oracle-cash', action='store_true',
                    help='users\' collateral into the oracle and back (docs/oracle.md): the markets\' '
                         'two oracle totals in the opening; needs TC_ORACLE_CASH bundles (and --credit: they follow the '
                         'credit line in every layout)')
    ap.add_argument('--credit', type=Path, metavar='DIR',
                    help='staked AMBA backs the house maker (credit_gateway.py, docs/markets.md): the pool '
                         'log DIR/pool.log, one tensor-credit-svc a validator, their ring files the drivers post '
                         '(TC_TERM_CREDIT_RING), the credit imports; the house worm is the credit owner. Needs a TC_CREDIT '
                         'bundle, --credit-svc, --oracle (the markets\' expiries) and --house-worm with --house-worm-chain')
    ap.add_argument('--credit-svc', type=Path, metavar='BIN', help='tensor-credit-svc (tensor/model)')
    ap.add_argument('--spot-house', action='append', default=[], metavar='SYMBOL=ACCOUNT',
                    help='the operator\'s market maker on unified chain SYMBOL\'s spot section (spot_house.py; the unified '
                         'contract section 21): account ACCOUNT gets the AMBA-backed USDC '
                         'line from the --credit pool (its equal share) and a quoting target that follows the Meteora '
                         'samples (--credit-price-feed, then every spot_house.SAMPLE_S seconds). Needs --credit, '
                         '--credit-svc and a TC_UNIFIED_SPOT_HOUSE bundle; users get nothing new')
    ap.add_argument('--unified-worm', action='store_true',
                    help='the engine\'s worm on the unified chain\'s spot section (docs/worm.md '
                         '6.8): its bundle is profiles/P-unified-house-worm.json\'s (TC_UNIFIED_WORM_VM with '
                         'TC_WORM_VM), the bank opened from --set TC_TERM_UNIFIED_WORM_VM_OPEN=market;units[;params] '
                         '(the market the chain\'s own id) at the first worm-on term and carried after. Needs --spot-house')
    ap.add_argument('--mark', type=Path, metavar='DIR',
                    help='the oracle mark (mark_feed.py): the worm guard\'s reference (a two-sided book moves it one tick) '
                         'Each market\'s index value from DIR/m{MARKET}/index.json '
                         '({"value": V}), its rows in DIR/m{MARKET}/ring-{v}.bin (TC_TERM_MARK_RING), its imports (op 5). '
                         'A TC_WORM_GUARD bundle; one host (not with --roster)')
    ap.add_argument('--mark-test', action='append', default=[], metavar='SYMBOL=VALUE',
                    help='TEST: the index value of market SYMBOL, in place of its index.json')
    ap.add_argument('--credit-test', action='store_true',
                    help='TEST: a new pool log\'s genesis takes test prices and test AMBA (POST /v1/stake/price, '
                         '/v1/stake/test-amba) and lends from its first price (first_hour 0)')
    ap.add_argument('--credit-stakes', type=Path, metavar='SNAPSHOT',
                    help='the carryover snapshot (bridge/carryover/snapshot-2026-12-03.json): a new pool log\'s genesis '
                         'stakes each staked entry under its Solana owner until a claim moves it (carryover.py)')
    ap.add_argument('--credit-price-feed', metavar='RPC',
                    help='the AMBA price from the Meteora AMBA/SOL pool and Pyth SOL/USD (meteora_price.py), read '
                         'read-only from Solana mainnet at RPC (a URL, or keyfile:PROVIDER:PATH); a new pool log\'s '
                         'genesis gets price_feed=meteora')
    ap.add_argument('--credit-feed-s', type=float, default=120.0, metavar='S',
                    help='seconds between price samples (60 to 300; default 120)')
    ap.add_argument('--credit-line-share', type=int, metavar='BPS',
                    help='the share of the pool\'s capacity its lines lend, in bps (1 to 10000; credit.rs '
                         'Event::LineShare): a `line_share` line at start when the log\'s differs. The rest is headroom '
                         'that lets unstakes pay through a small dip in the AMBA price (default: the log\'s; none: all)')
    ap.add_argument('--credit-claims', metavar='PROGRAM[@RPC]',
                    help='read the carryover program\'s claims read-only (bridge_solana.ClaimsReader), where the gateway '
                         'runs no bridge of its own: each claim\'s staked part moves in the pool (RPC default: '
                         '--credit-price-feed\'s)')
    ap.add_argument('--weekly-transfer-bundle', type=Path,
                    default=os.environ.get('L1SVC_WEEKLY_TRANSFER_BUNDLE') or None, metavar='DIR',
                    help="with --market-transfer: the weekly market's (AMBA-WK's) own transfer bundle, a re-listing "
                         "build with TC_MARKET_TRANSFER=1, which its transfer-format terms run while every other futures "
                         "market keeps --transfer-bundle (a fleet whose futures run non-relisting builds); with --profile "
                         "P it is checked against the weekly market's profile's -transfer half")
    ap.add_argument('--spot-transfer-bundle', type=Path, default=os.environ.get('L1SVC_SPOT_TRANSFER_BUNDLE') or None,
                    metavar='DIR',
                    help="with --market-transfer: the spot market's bundle built with TC_MARKET_TRANSFER=1, which every "
                         "term of the spot chain with the transfer section runs (its base bundle runs the base-format "
                         "terms and signs the activation); checked against profiles/P-spot-transfer.json")
    ap.add_argument('--spot-terminal', action='append', default=[], metavar='SYMBOL',
                    help="end the spot market's current term terminal (the unified contract "
                         "16.2, 16.6): its validators sign the adoption digest (TC_TERM_SPOT_TERMINAL=1; the bundle is "
                         "a TC_SPOT_TERMINAL one, checked against profiles/P-spot-terminal.json), the gateway writes the "
                         "unified chain's adoption opening and halts the market (adopted); restart with SYMBOL declared "
                         ":unified to open it")
    ap.add_argument('--spot-centre', action='append', default=[], metavar='[SYMBOL=]USDC_PER_AMBA',
                    help="a spot market's first grid centre (docs/markets.md; the "
                         "opener's placement, read once by whoever opens the market or set by the owner: never a feed), "
                         "taken only by the chain's first term; later terms roll the grid from the chain's own trades")
    ap.add_argument('--weights', help="the validators' consensus weights for the terms this service builds, e.g. "
                                      "1,1,1,1 (quorum 3 of 4: any one validator may fail; the production profile's); "
                                      "default the recorded fixture's 1,2,3,4 (quorum 7 of 10: validator 3 alone halts)")
    ap.add_argument('--profile', choices=sorted(p.stem for p in PROFILES.glob('*.json')),
                    help='a named profile (profiles/NAME.json, e.g. production): its switch table decides every test '
                         'switch, and the service refuses to start on any flag, bundle or switch it does not allow')
    ap.add_argument('--check-profile', action='store_true',
                    help='with --profile: check the flags, bundles and every market\'s switches, print the verdict, exit '
                         '(0 allowed, 2 refused); starts nothing')
    args = ap.parse_args()
    for item in args.market_set:
        mid, _, kv = item.partition(':')
        k, _, v = kv.partition('=')
        if not mid.isdigit() or k not in MARKET_SET_KEYS or not v.isdigit() or not 0 <= int(v) <= 500:
            ap.error(f'--market-set {item}: ID:KEY=VALUE with KEY one of {sorted(MARKET_SET_KEYS)} and 0..500')
    symbols, ids = [m[0] for m in args.market], [m[1] for m in args.market]
    if len(set(symbols)) != len(symbols) or len(set(ids)) != len(ids):
        ap.error(f'--market: every symbol and market id once ({list(zip(symbols, ids))})')
    args.transfer_hold = [h.upper() for h in args.transfer_hold or ()]
    # The AMBA/USDC spot market (service_spot.py): its own engine build (TC_SPOT) with no settlement, credit line, oracle,
    # worm or transfer section; its first term's grid from --spot-centre.
    # AMBA-WK lists from AMBA's spot index (service_api.spot_window): AMBA=5 a spot chain, or a unified chain whose own
    # section is AMBA's spot section (path F: its Chain serves the spot views, its fills carry the section's cost).
    args.weekly_markets = {m[0] for m in args.market if m.weekly}
    if args.weekly_markets and (not args.oracle_boards or not args.oracle or
                                not any((m.spot or m.unified) and m[:2] == ('AMBA', 5) for m in args.market)):
        ap.error('AMBA-WK needs AMBA market 5 (spot, or unified with its spot section), --oracle and --oracle-boards')
    args.spot_markets = {m[0] for m in args.market if getattr(m, 'spot', False)}
    # A unified chain (service_unified.py; contract 14): one engine, every market a section; its first opening's spot
    # section takes its grid from --spot-centre as a spot chain's first term does.
    args.unified_markets = {m[0] for m in args.market if getattr(m, 'unified', False)}
    try:
        args.spot_centre = spot_centres(args.spot_centre, sorted(args.spot_markets | args.unified_markets))
    except (ValueError, ArithmeticError) as error:
        ap.error(str(error))
    if set(args.spot_centre) - args.spot_markets - args.unified_markets:
        ap.error(f'--spot-centre names no spot market: {sorted(set(args.spot_centre) - args.spot_markets)}')
    if args.unified_markets:
        if args.roster:
            ap.error('a unified chain\'s section rows are this gateway\'s TEST sequencer (service_unified.SectionFeed): '
                     'not with --roster')
        if args.settle_positions:
            ap.error('a unified chain carries its rows and sections: not with --settle-positions')
        if args.bridge and args.bridge_mode != 'validators':
            ap.error("a unified chain's bridge is the validators' (--bridge-mode validators)")
        if args.market_transfer and set(args.unified_markets) - set(h.upper() for h in args.transfer_hold or ()):
            ap.error('a unified chain is outside the transfer registry (one chain moves USDC by MOVE): name it in '
                     '--transfer-hold')
    args.spot_terminal = [t.upper() for t in args.spot_terminal or ()]
    if set(args.spot_terminal) - args.spot_markets:
        ap.error(f'--spot-terminal names no spot market: {sorted(set(args.spot_terminal) - args.spot_markets)}')
    if set(args.spot_terminal) - set(args.transfer_hold) and args.market_transfer:
        ap.error('--spot-terminal: step A adopts a held spot chain (--transfer-hold it)')
    if args.spot_markets:
        if args.settle_positions:
            ap.error('a spot market carries its rows and book: not with --settle-positions')
        if args.bridge and args.bridge_mode != 'validators':
            ap.error("a spot market's bridge is the validators' (--bridge-mode validators): the gateway-mode cash "
                     'list moves USDC into futures markets only')
    if getattr(args, 'spot_transfer_bundle', None) and not (args.market_transfer and args.spot_markets):
        ap.error('--spot-transfer-bundle needs --market-transfer and a spot market')
    if args.weekly_transfer_bundle and not (args.market_transfer and args.weekly_markets):
        ap.error('--weekly-transfer-bundle needs --market-transfer and a weekly market')
    if set(args.transfer_hold) - set(symbols):
        ap.error(f'--transfer-hold names no --market: {sorted(set(args.transfer_hold) - set(symbols))}')
    if args.roster:
        if args.fake_chain:
            ap.error('--roster: on the cards (the stand-in runs no endpoints)')
        try:
            roster = MH.Roster.load(args.roster)
            if roster.markets is None and len(args.market) != 1:
                raise ValueError('a one-market roster names one pipeline\'s ports: one --market, or a roster with '
                                 '"markets" (service/hosts.py roster)')
            for _, market_id, _, _, _ in args.market:
                roster.market(market_id)
        except (OSError, ValueError, KeyError) as error:
            ap.error(f'--roster {args.roster}: {error}')
    if args.roster and not args.validator_keys:
        ap.error('--roster: validators on separate hosts take their keys from their own hosts\' key holders '
                 '(--validator-keys DIR, the hub\'s holder proxy); a TEST genesis\'s key files never leave this host')
    G.ACCOUNTS = args.accounts
    if args.check_profile and not args.profile:
        ap.error('--check-profile needs --profile')
    if not args.test_recipe_roots:
        if args.legacy_signing:
            ap.error('production roots (no --test-recipe-roots) hold no key the gateway could sign with: '
                     '--no-legacy-signing')
        if args.open_from not in (None, 1):
            ap.error('production roots: every slot but the service account opens on the chain (--open-from 1)')
        args.open_from = 1
    if args.open_from is not None and not 0 < args.open_from <= args.accounts:
        ap.error('--open-from is a slot above the service account, at most --accounts')
    if args.oracle and (not args.oracle_service or args.open_from is None or args.settle_positions):
        ap.error('--oracle needs --oracle-service (tensor-oracle-svc), --open-from (the services\' note accounts open on '
                 'the chain) and the carried opening (no --settle-positions)')
    if args.oracle_feed and not args.oracle:
        ap.error('--oracle-feed needs --oracle')
    if args.oracle_feed == 'board' and not args.oracle_boards:
        ap.error('--oracle-feed board needs --oracle-boards')
    if args.oracle_mark and not args.oracle_feed:
        ap.error('--oracle-mark needs --oracle-feed (the mark is the fed index)')
    if args.oracle_mark and getattr(args, 'mark', None):
        ap.error('--oracle-mark and --mark both import the mark: one of them')
    if args.oracle_mark and not hasattr(OG, 'apply_mark'):
        ap.error('--oracle-mark needs the worm mark (op 5 in the replay and the bundle)')
    if args.oracle_test and not args.oracle:
        ap.error('--oracle-test needs --oracle')
    # The spot house (spot_house.py): its chain a unified one, its account the configured one.
    import spot_house as SH  # noqa: PLC0415
    try:
        args.spot_house_symbols = dict(SH.parse_spec(item) for item in args.spot_house)
        args.spot_house_roots = {SH.parse_spec(item)[0]: SH.spec_root(item) for item in args.spot_house}
    except ValueError as error:
        ap.error(str(error))
    if not args.test_recipe_roots and any(root is None for root in args.spot_house_roots.values()):
        # Production roots: the house's slot is keyless until its OPEN, which any key funding it first could make.
        ap.error('--spot-house with production roots: SYMBOL=ACCOUNT:ROOT (the house key\'s root hash pinned)')
    unified_ids = {m[0]: m[1] for m in args.market if getattr(m, 'unified', False)}
    if set(args.spot_house_symbols) - set(unified_ids):
        ap.error(f'--spot-house names a unified chain (SYMBOL=ID:BUNDLE:DEVICES:PORT:unified): '
                 f'{sorted(set(args.spot_house_symbols) - set(unified_ids))}')
    args.spot_house_ids = {unified_ids[s] for s in args.spot_house_symbols}
    if args.spot_house and not (args.credit and args.credit_svc):
        ap.error('--spot-house needs --credit DIR and --credit-svc (the pool that backs its line, its services)')
    if args.unified_worm and not args.spot_house:
        ap.error('--unified-worm needs --spot-house (the engine\'s worm is the spot house build\'s: TC_UNIFIED_WORM_VM)')
    futures_markets = [m for m in args.market if not getattr(m, 'spot', False) and not getattr(m, 'unified', False)]
    if args.credit and futures_markets and not (args.credit_svc and args.oracle and args.house_worm is not None and
                                                args.house_worm_chain):
        ap.error('--credit needs --credit-svc (tensor-credit-svc), --oracle (the markets\' expiries) and --house-worm '
                 'ACCOUNT --house-worm-chain (the credit owner quotes through WORM_PLACE only)')
    if args.credit and not futures_markets and not args.spot_house:
        ap.error('--credit backs a futures market or a --spot-house')
    if args.credit_test and not args.credit:
        ap.error('--credit-test needs --credit')
    if args.mark_test and not args.mark:
        ap.error('--mark-test needs --mark')
    if args.mark and getattr(args, 'roster', None):
        ap.error('--mark writes every validator\'s ring file on this host: not with --roster (validators on other '
                 'hosts read the index themselves, mark_feed.py)')
    if (args.credit_stakes or args.credit_price_feed or args.credit_claims) and not args.credit:
        ap.error('--credit-stakes, --credit-price-feed and --credit-claims need --credit')
    if args.spot_house:
        args.credit_feed_s = SH.SAMPLE_S          # the house's target follows each sample (contract 21.8)
    elif args.credit_price_feed and not 60 <= args.credit_feed_s <= 300:
        ap.error('--credit-feed-s is 60 to 300')
    if args.credit_line_share is not None and not (args.credit and 1 <= args.credit_line_share <= 10_000):
        ap.error('--credit-line-share is 1 to 10000 bps and needs --credit')
    if args.open_from is not None and args.settle_positions:
        ap.error('--open-from needs the carried opening (a sink with TC_SERVICE_OPENING, not --settle-positions)')
    G.KEYLESS_FROM = args.open_from
    auto_group = args.market_transfer == '1'
    if args.market_transfer in ('0', ''):
        args.market_transfer = None
    if args.market_transfer:
        args.market_transfer = args.state_dir / 'transfer-group.bin' if auto_group else Path(args.market_transfer)
        if not args.market_transfer.is_file() and not (
                auto_group and args.fake_chain and args.test_recipe_validators and (args.bridge or '').startswith('fake:')):
            ap.error('--market-transfer needs a provisioned binary registry for this fleet')
        args.weights = args.weights or '1,1,1,1'
        weights = args.weights.split(',')
        if len(weights) != 4 or len(set(weights)) != 1 or not weights[0].isdigit() or int(weights[0]) < 1:
            ap.error('--market-transfer needs four equal positive validator weights')
        if args.no_row_proofs or not args.backed:
            ap.error('--market-transfer needs row proofs and a backed market')
        if not args.fake_chain:
            if args.transfer_bundle and not transfer_format(args.transfer_bundle):
                ap.error(f'--transfer-bundle {args.transfer_bundle}: not a TC_MARKET_TRANSFER=1 bundle')
            if args.spot_transfer_bundle and not transfer_format(args.spot_transfer_bundle):
                ap.error(f'--spot-transfer-bundle {args.spot_transfer_bundle}: not a TC_MARKET_TRANSFER=1 bundle')
            if args.weekly_transfer_bundle and not transfer_format(args.weekly_transfer_bundle):
                ap.error(f'--weekly-transfer-bundle {args.weekly_transfer_bundle}: not a TC_MARKET_TRANSFER=1 bundle')
            futures = [m for m in args.market if not m.spot and m[0] not in args.transfer_hold]
            spots = [m for m in args.market if getattr(m, 'spot', False) and m[0] not in args.transfer_hold]
            if any(not transfer_format(m[2]) and not successor_bundle(args, m) for m in futures + spots):
                # A base bundle runs only a term without the transfer section; the activation's next term needs the
                # transfer bundle, or the market would fail every next term.
                ap.error('--market-transfer with a base bundle needs --transfer-bundle (the TC_MARKET_TRANSFER=1 bundle; '
                         'a spot market\'s: --spot-transfer-bundle; a weekly market\'s own: --weekly-transfer-bundle)')
            # The registry fits the transfer bundles' allocation (pinned/build.sh MAX_TRANSFER_MARKETS, profile.json
            # max_transfer_markets): their sinks refuse a larger one at the opening; refuse it here, before any term.
            peers = len(BV.parse_group(args.market_transfer.read_bytes())['peers'])
            used = {m[2] for m in futures + spots if transfer_format(m[2])}
            used.update(b for b in (args.transfer_bundle, args.spot_transfer_bundle, args.weekly_transfer_bundle) if b)
            for bundle in used:
                capacity = json.loads((Path(bundle) / 'profile.json').read_text()).get('max_transfer_markets')
                if not isinstance(capacity, int) or capacity < peers:
                    ap.error(f'{bundle}: built for {capacity} transfer markets, the registry names {peers} '
                             '(rebuild with MAX_TRANSFER_MARKETS at least that)')
    if getattr(args, 'transfer_bundle', None) and not args.market_transfer:
        ap.error('--transfer-bundle needs --market-transfer')
    if args.market_transfer and (not args.bridge or args.bridge_mode != 'validators' or args.legacy_signing or
                                 not args.relay or args.settle_positions or args.no_certificates or args.test_faucet):
        ap.error('--market-transfer requires the validators bridge, relay, no legacy signing and a funded service opening')
    if args.bridge and not args.backed:
        ap.error('--bridge needs --backed: test money that Solana does not hold cannot be withdrawn to it')
    if args.bridge and args.bridge.startswith('mainnet:') and (
            args.bridge_mode != 'validators' or args.validator_keys is None or args.test_recipe_roots):
        # Real money (bridge/carryover/LIVE-BRIDGE.md): the validators sign releases with the key holders' own bridge
        # keys. The gateway bridge's attester is a TEST key, the recipe validators' bridge keys and the recipe roots
        # are public: anyone with this repository could release or withdraw.
        ap.error('--bridge mainnet: needs --bridge-mode validators, --validator-keys (the key holders) and production '
                 'roots (no --test-recipe-roots)')
    if args.bridge and args.bridge.startswith('mainnet:'):
        for refusal in mainnet_source_refusals(args.bridge_sources):
            ap.error(refusal)
    if args.bridge and args.bridge_mode == 'gateway' and not args.test_faucet:
        ap.error('--bridge needs --test-faucet: in the dev phase a move into a market is a faucet deposit')
    if args.bridge_mode == 'validators' and args.bridge and args.test_faucet:
        ap.error('--bridge-mode validators takes no --test-faucet: deposits come only from the validators\' quorum')
    if (args.bridge_mode == 'validators' and args.bridge and args.legacy_signing
            and not args.bridge.startswith('fake:')):
        # The gateway would sign a root withdraw for any recipe account to any destination, and the validators would
        # release it on Solana: refused wherever Solana is real (a fake: source is the stand-in tests').
        ap.error('--legacy-signing with --bridge-mode validators on a real cluster: the gateway would sign withdrawals '
                 'for anyone; use --no-legacy-signing (signed requests through /v1/l1/submit)')
    if args.test_faucet and args.settle_positions:
        ap.error('--test-faucet needs the opening economics (a sink with TC_SERVICE_OPENING, not --settle-positions)')
    if args.profile:
        global PROFILE, PROFILE_BASE, PROFILE_TRANSFER, PROFILE_SPOT, PROFILE_SPOT_TRANSFER, PROFILE_WEEKLY, \
            PROFILE_WEEKLY_TRANSFER, PROFILE_UNIFIED, PROFILE_SPOT_TERMINAL
        PROFILE = json.loads((PROFILES / f'{args.profile}.json').read_text())
        refusals = service_refusals(PROFILE, args)
        # A transfer fleet may stage a held or activating market on the matching base profile.
        base = args.profile.removesuffix('-transfer')
        PROFILE_BASE = None
        if base != args.profile:
            path = PROFILES / f'{base}.json'
            if not path.is_file():
                ap.error(f'--profile {args.profile}: no matching base profile {path.name}')
            PROFILE_BASE = json.loads(path.read_text())
        if args.transfer_bundle or args.weekly_transfer_bundle:
            if PROFILE_BASE:
                PROFILE_TRANSFER = PROFILE
            else:
                path = PROFILES / f'{args.profile}-transfer.json'
                if not path.is_file():
                    ap.error(f'--transfer-bundle with --profile {args.profile}: no {path.name}')
                PROFILE_TRANSFER = json.loads(path.read_text())
        if args.spot_markets:
            spot_transfer = PROFILE_BASE and args.spot_markets.difference(args.transfer_hold)
            base = base.removesuffix('-ranges').removesuffix('-relist')  # spot always uses its own fixed grid
            # A spot market runs its own bundle (TC_SPOT), checked against the profile's spot half as a transfer bundle
            # is against its transfer half (profiles/P-spot.json: docs/markets.md).
            path = PROFILES / f'{base}-spot.json'
            if not path.exists():
                ap.error(f'a spot market with --profile {args.profile}: no {path.name}')
            PROFILE_SPOT = json.loads(path.read_text())
            compact = PROFILE_SPOT['profile'] + '-compact'
            if PROFILE['build'].get('TC_RELIST') == '1' and any(
                    m.spot and (m[2] / f'{compact}.json').is_file() for m in args.market):
                PROFILE_SPOT = dict(PROFILE_SPOT, profile=compact, build=dict(PROFILE_SPOT['build'], TC_COMPACT_STACK='1'))
            if args.spot_transfer_bundle or spot_transfer:
                path = PROFILES / f'{base}-spot-transfer.json'
                if not path.exists():
                    ap.error(f'a spot market\'s transfer bundle with --profile {args.profile}: no {path.name}')
                PROFILE_SPOT_TRANSFER = json.loads(path.read_text())
        weekly = next((m for m in args.market if m.weekly), None)
        if weekly is not None and PROFILE['build'].get('TC_RELIST') != '1':
            # Non-relisting futures beside a weekly market: the weekly market's own profile, by its bundle's marker.
            relist = args.profile.removesuffix('-transfer') + '-relist'
            names = [n for n in (relist + '-ranges', relist) if (PROFILES / f'{n}.json').is_file()]
            name = next((n for n in names if any((b / f'{n}{t}.json').is_file() for b in (weekly[2],)
                                                 for t in ('', '-transfer'))), None)
            if name is None:
                ap.error(f'{weekly[0]}: its bundle {weekly[2]} holds no {" or ".join(names) or relist} marker (a weekly '
                         'market runs a re-listing build)')
            PROFILE_WEEKLY = json.loads((PROFILES / f'{name}.json').read_text())
            if (PROFILES / f'{name}-transfer.json').is_file():
                PROFILE_WEEKLY_TRANSFER = json.loads((PROFILES / f'{name}-transfer.json').read_text())
            if successor_bundle(args, weekly) and PROFILE_WEEKLY_TRANSFER is None:
                ap.error(f'{weekly[0]}: a transfer bundle with the weekly profile {name}: no {name}-transfer.json')
        if args.unified_markets:
            # A unified chain runs its own bundle (TC_UNIFIED), checked against the profile's unified half
            # (profiles/P-unified.json: production-credit-vm-unified.json; P without -transfer, -ranges or -relist);
            # with --spot-house its spot house's (profiles/P-unified-house.json: the same with TC_UNIFIED_SPOT_HOUSE,
            # contract 21).
            ubase = args.profile.removesuffix('-transfer').removesuffix('-ranges').removesuffix('-relist')
            path = PROFILES / (f'{ubase}-unified{"-house" if args.spot_house else ""}'
                               f'{"-worm" if getattr(args, "unified_worm", False) else ""}.json')
            if not path.exists():
                ap.error(f'a unified chain with --profile {args.profile}: no {path.name}')
            PROFILE_UNIFIED = json.loads(path.read_text())
        if any(m.spot and m[0] in args.spot_terminal for m in args.market):
            # The spot chain's last term (contract 16.2): its bundle is the profile's spot half with TC_SPOT_TERMINAL
            # (profiles/P-spot-terminal.json).
            tbase = args.profile.removesuffix('-transfer').removesuffix('-ranges').removesuffix('-relist')
            path = PROFILES / f'{tbase}-spot-terminal.json'
            if not path.exists():
                ap.error(f'--spot-terminal with --profile {args.profile}: no {path.name}')
            PROFILE_SPOT_TERMINAL = json.loads(path.read_text())
        unified_bundles = {m[2] for m in args.market if m.unified}
        if unified_bundles & {m[2] for m in args.market if not m.unified}:
            refusals.append('a unified chain runs its own bundle (TC_UNIFIED), never a single market\'s')
        spot_bundles = {m[2] for m in args.market if m.spot}
        if spot_bundles & {m[2] for m in args.market if not m.spot}:
            refusals.append('a spot market runs its own bundle (TC_SPOT), never a futures market\'s')

        # Verify each artifact once, and its effective environment for every market that will run it.
        bundles = {}
        transfer_profile = futures_bundle_profile(PROFILE_TRANSFER, args.transfer_bundle) if args.transfer_bundle else None
        weekly_transfer = PROFILE_WEEKLY_TRANSFER or (
            futures_bundle_profile(PROFILE_TRANSFER, args.weekly_transfer_bundle) if args.weekly_transfer_bundle else None)
        for bundle, doc in ((args.transfer_bundle, transfer_profile), (args.spot_transfer_bundle, PROFILE_SPOT_TRANSFER),
                            (args.weekly_transfer_bundle, weekly_transfer)):
            if bundle and doc:
                bundles[bundle, doc['profile']] = doc
        for spec in args.market:
            symbol, market_id, bundle, _, _ = spec
            formats = [(bundle, market_spec_profile(args, spec))]
            successor = successor_bundle(args, spec)
            if successor and symbol not in args.transfer_hold and not transfer_format(bundle) and not spec.unified:
                if spec.spot:
                    doc = PROFILE_SPOT_TRANSFER
                elif spec.weekly and (PROFILE_WEEKLY_TRANSFER or args.weekly_transfer_bundle):
                    doc = weekly_transfer
                else:
                    doc = transfer_profile
                formats.append((successor, doc))
            for path, doc in formats:
                bundles[path, doc['profile']] = doc
                environment, _, root = market_environment(args, path, market_id, doc)
                refusals += [f'{symbol}: {r}' for r in environment_refusals(doc, environment, root)]
                if spec.weekly and environment.get('TC_TERM_RELIST') != '1':
                    refusals.append(f'{symbol}: AMBA-WK requires a TC_RELIST futures bundle')
                if args.roster:
                    relay_ports = MH.Roster.load(args.roster).market(market_id).has_relay()
                    refusals += [f'{symbol}: {r}' for r in multihost_refusals(doc, environment, relay_ports)]
        for (bundle, _), doc in bundles.items():
            refusals += bundle_refusals(doc, bundle)
        if PROFILE['build'].get('TC_RELIST') == '1' and not any(
                doc['build'].get('TC_RELIST') == '1' and (bundle / f'{name}.json').is_file()
                for (bundle, name), doc in bundles.items()):
            refusals.append(f'the weekly fleet requires a {args.profile} futures bundle')
        if args.shared_card_host and not args.roster and not args.fake_chain and not refusals:
            try:
                args.card_host_driver = profiled_card_driver([bundle for bundle, _ in bundles])
            except ValueError as error:
                refusals.append(str(error))
        verdict = dict(event='profile-check', profile=args.profile, allowed=not refusals, refusals=refusals)
        if args.check_profile:
            print(json.dumps(verdict, indent=1))
            sys.exit(2 if refusals else 0)
        if refusals:
            ap.error(f'the {args.profile} profile refuses to start: ' + '; '.join(refusals))
    hub = Hub(args.state_dir)
    hub.oracle_dir = args.oracle
    hub.oracle_test = None
    if args.oracle_test:
        expiry_in_s, speed, *scenario = args.oracle_test.split(':')
        # One TEST clock for every market's log (oracle_gateway.definitions): fixed at this start.
        hub.oracle_test = dict(expiry_in_s=int(expiry_in_s), speed=int(speed), scenario=(scenario or ['oracle'])[0],
                               now=int(time.time()))
        if args.oracle_test_users:
            hub.oracle_test['users'] = args.oracle_test_users
    hub.spot_clock = {}
    if args.weekly_markets and hub.oracle_test:
        t = hub.oracle_test
        expiry = WK.first_expiry(t['now'])
        hub.spot_clock = dict(clock=f"test:{t['now']*1000}:{(expiry-t['expiry_in_s']*t['speed'])*1000}:{t['speed']}")
        if offset := os.environ.get('L1SVC_TEST_WEEKLY_OFFSET'):
            hub.spot_clock = dict(clock='test-offset:' + str(Path(offset).resolve()))
    if args.weekly_markets:
        saved = args.oracle / 'amba-weekly.json'
        if saved.exists():
            hub.spot_clock['clock'] = json.loads(saved.read_bytes())['clock']
        if hub.oracle_test:
            hub.oracle_test.update(hub.spot_clock)
    host, port = args.http.rsplit(':', 1)
    hub.spot_gateway = f'http://127.0.0.1:{port}'
    hub.legacy_signing = args.legacy_signing
    hub.profile = args.profile
    if args.profile:
        hub.log('profile-check', profile=args.profile, allowed=True)
    mode = args.state_dir / 'mode.json'
    if mode.exists() and json.loads(mode.read_text()).get('backed') != args.backed:
        ap.error(f'{args.state_dir} was started with backed={not args.backed}; use another --state-dir')
    if not mode.exists():
        mode.write_text(json.dumps(dict(backed=args.backed)) + '\n')
    for symbol, market_id, bundle, devices, port in args.market:
        hub.chains.append(Chain(hub, args, symbol, market_id, bundle, devices, port))
    if args.credit:
        # The credit pool (credit_gateway.py): its log's genesis (the markets' expiries from the oracle's definitions),
        # one service a validator of every market, the import pumps.
        hub.credit = CG.CreditPool(hub, args.credit, args.credit_svc, args.credit_test, stakes=args.credit_stakes,
                                   price_feed=args.credit_price_feed, feed_s=args.credit_feed_s,
                                   line_bps=args.credit_line_share)
        hub.credit.start([c for c in hub.chains if not c.spot and not c.unified],
                         houses=[(c, args.spot_house_symbols[c.symbol]) for c in hub.chains
                                 if c.unified and c.symbol in args.spot_house_symbols])
    if args.mark:
        values = dict(item.split('=', 1) for item in args.mark_test)
        unknown = set(values) - {c.symbol for c in hub.chains}
        if unknown or not all(v.isdigit() for v in values.values()):
            ap.error(f'--mark-test SYMBOL=VALUE (a market symbol, a whole number): {sorted(values.items())}')
        hub.mark = MF.MarkFeed(hub, args.mark, values)
        hub.mark.start([c for c in hub.chains if not c.spot and not c.weekly and not c.unified])
    Handler.api = Api(hub, args.relay)
    host, port = args.http.rsplit(':', 1)
    server = Server((host, int(port)), Handler)
    threading.Thread(target=server.serve_forever, daemon=True, name='http').start()
    admin_host, admin_port = (args.admin_http or f'{host}:{int(port) + 1000}').rsplit(':', 1)
    admin = Server((admin_host, int(admin_port)), AdminHandler)
    threading.Thread(target=admin.serve_forever, daemon=True, name='admin-http').start()
    for c in hub.chains:
        threading.Thread(target=c.receiver, daemon=True, name=f'rx-{c.symbol}').start()
        threading.Thread(target=c.repairer, daemon=True, name=f'repair-{c.symbol}').start()
        if c.house is not None:
            c.house.start()
        if args.credit and getattr(args, 'oracle_cash', False) and c.oracle is not None:
            # The house's revenue into its market's oracle board once the market settled (house_revenue.py).
            from house_revenue import Sweeper
            c.revenue = Sweeper(c)
            c.revenue.start()
    if args.bridge and args.bridge_mode == 'validators':
        # The public recipe validators' bridge keys (TEST keys: anyone with this repository derives them, as the cards
        # do from the recipe, core_b_bridge_sign.cuh v1). Only for two things: the set a new fake Solana starts with
        # (TEST), and to recognise them in a real set so the SetAttesters the service writes retires them key for
        # key (bridge.attester_plan; devnet's set named them until the first production keys). A production set
        # comes from the cards' own reports (`<run>/bridge/v<i>/keys.json`), never from here.
        falcon = F.Falcon(G.falcon_path())
        attesters = [(F.ed25519(BV.bridge_seed(private))[1], 1) for private, _ in F.recipe_validators(falcon)]
        source = B.open_source(args.bridge, None, attesters, 3, rpc=args.solana_rpc)
        if getattr(source, 'cluster', None) == 'mainnet' and source.payer is None:
            raise SystemExit('--bridge mainnet: the config names no payer (the release payer\'s keypair file): the '
                             'validators\' releases could not be sent')
        if args.market_transfer and isinstance(source,B.FakeSolana):
            source = B.WalletFakeSolana(source.path)
        hub.bridge = B.ValidatorBridge(hub, source, hub.root / 'key-cache')
        if args.market_transfer:
            hub.shared = USDC.SharedUsdc(hub.bridge,args.market_transfer)
            hub.bridge.shared = hub.shared
            hub.fixture_transfer_keys = [k for k,_ in attesters] if auto_group and args.fake_chain else None
        hub.bridge.known_keys([public for public, _ in attesters])
        threading.Thread(target=hub.bridge.run, daemon=True, name='bridge').start()
    elif args.bridge:
        hub.bridge = B.Bridge(hub, B.open_source(args.bridge, B.attester_key()[1], rpc=args.solana_rpc), hub.root / 'key-cache')
        threading.Thread(target=hub.bridge.run, daemon=True, name='bridge').start()
    if hub.credit is not None:
        # The carryover (carryover.py): the claims' staked part into the pool (a bridge source with claims: the
        # carryover program is the bridge), the bridge payouts of withdraw_amba.
        gateway_bridge = hub.bridge is not None and getattr(hub.bridge, 'mode', None) != 'validators'
        source = hub.bridge.source if gateway_bridge else None
        if args.credit_claims and args.credit_claims.startswith('fake:') and args.fake_chain:
            source = B.FakeSolana(Path(args.credit_claims[len('fake:'):]))        # TEST: the stand-in's own Solana
        elif args.credit_claims:
            import bridge_solana as BS
            import meteora_price as MP
            program, _, rpc = args.credit_claims.partition('@')
            source = BS.ClaimsReader(program, MP.AMBA_MINT, rpc or args.credit_price_feed or MP.MAINNET_RPC)
        hub.credit.carryover = CO.Carryover(hub.credit, source)
        threading.Thread(target=hub.credit.carryover.run, daemon=True, name='carryover').start()

    if args.oracle_feed or args.weekly_markets:
        import index_feed as IF
        for weekly in (False, True):
            # A slow publisher on a quarterly board must not delay an L1 tile claim.
            chains = [c for c in hub.chains if c.oracle and c.weekly == weekly]
            feed = 'board' if weekly else args.oracle_feed
            if chains and feed:
                src = IF.source(feed, args.oracle_fetch_every)
                if getattr(src, 'per_market', False):
                    src.pages.gateway = hub.spot_gateway
                reporter = IF.Reporter(src, chains, args.oracle_feed_every, log=hub.log, stop=hub.stop)
                threading.Thread(target=reporter.run, daemon=True, name='weekly-feed' if weekly else 'index-feed').start()

    def shutdown(*_):
        hub.stop.set()
        for c in hub.chains:
            c.rollover_wanted.set()
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    hub.log('service-start', http=args.http, markets=[c.key for c in hub.chains])
    supervisors = [threading.Thread(target=c.supervise, name=f'supervise-{c.symbol}') for c in hub.chains]
    with card_hosts(args, hub.chains, hub.stop) as args.card_host_dir:
        for t in supervisors:
            t.start()
        for t in supervisors:
            t.join()
    # The pumps stopped sending when hub.stop was set. Keep receiving certified
    # replies (including the last pieces of oracle notes) until the terms end.
    hub.replies_stop.set()
    for c in hub.chains:
        if c.oracle is not None:
            c.oracle.stop()
    if hub.credit is not None:
        hub.credit.stop()


if __name__ == '__main__':
    main()
