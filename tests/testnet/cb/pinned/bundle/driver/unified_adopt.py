"""The adoption of the AMBA spot chain into the unified engine on the host (the unified contract
section 16, slice U7, step A). Written from section 16, not from the card's code (pinned/sink/tests/core_b_spot_adopt.cuh,
core_b_adoption.cuh, the unified sink's opening check): traffic/unified_adopt_check.py compares them.

The unified chain keeps the spot chain's id and MARKET (16.1): its first unified term is the spot chain's next term, its
opening proved by the spot chain's last term-end statement. That statement is terminal (16.2): it signs the adoption
digest A, never a spot opening, so no later spot term of the chain can open.

- `adopt_state`: the adopted opening's state (16.3), a pure function of the spot terminal export: row a's
  [usdc, amba, usdc_received, usdc_sent, amba_received, amba_sent] = [quote, base, quote_received, quote_sent,
  base_received, base_sent] (the identity slot map), one live spot section (market, executed E, the grid and the roll
  input as they stand, rolls 0, record, credit and oracle words zero) holding the export's orders in book order; the
  engine's executed E.
- `terminal`: everything the cut needs from one agreed spot export: the spot-form next-opening digest the ordinary term
  end would sign (spot_state.opening_hash_of_export, the record's export hash), U (contract 14.5 of the adopted opening:
  cursors carried, no session, the bridge recipients, the deprecated set), the record and A (16.4).
- `opening_fields`: the manifest fields of the adoption term (genesis.opening_of's: the USDC columns, `unified`,
  `executed`, `cursors`, no session, `adoption`), whose opening hash (`manifest_hash`, genesis.opening_hash for a
  manifest with `adoption`) is A again, computed from the manifest alone.
- `check_adoption`: 16.5's equations between the spot export and an adoption opening, each refusal named
  (`AdoptionRefused.equation`).

The manifest's `adoption` entry (JSON): {"predecessors": [{"market", "kind" (1: spot), "roots", "chain" (hex), "genesis"
(hex: the terminal term's), "position" (its end), "exportHash" (hex: the spot-form next opening)}], "section" (the
section's market id), "map" ("identity")}.
"""
import hashlib
import struct

import spot_state as SP
import unified_state as US
import unified_commitment_model as UC

ADOPTION_DOMAIN = b'amoeba/dev-service/adoption/u1'.ljust(32, b'\0')
RECORD_BYTES = 152
KIND_SPOT = 1
MAP_IDENTITY = 0
assert len(ADOPTION_DOMAIN) == 32


class AdoptionRefused(ValueError):
    """An adoption the checks refuse: `equation` names which of contract 16.5's (or the record's shape) failed."""

    def __init__(self, equation, what):
        super().__init__(f'{equation}: {what}')
        self.equation = equation


# ---- 16.4: the record and the wrap ------------------------------------------------------------------------------------
def entry(market, roots, chain, genesis, position, export_hash, section=None):
    """The manifest's `adoption` entry of one spot predecessor (the module docstring)."""
    return dict(predecessors=[dict(market=int(market), kind=KIND_SPOT, roots=int(roots), chain=bytes(chain).hex(),
                                   genesis=bytes(genesis).hex(), position=int(position),
                                   exportHash=bytes(export_hash).hex())],
                section=int(market if section is None else section), map='identity')


def record_of(adoption):
    """The record's bytes (16.4) of an `adoption` entry: P, then the one predecessor, the section and the slot map."""
    preds = adoption.get('predecessors') or []
    if len(preds) != 1 or adoption.get('map') != 'identity':
        raise AdoptionRefused('record', 'step A adopts one predecessor with the identity slot map')
    p = preds[0]
    chain, genesis, export_hash = (bytes.fromhex(p[k]) for k in ('chain', 'genesis', 'exportHash'))
    if any(len(x) != 32 for x in (chain, genesis, export_hash)):
        raise AdoptionRefused('record', 'the chain id, genesis and export hash are 32 bytes each')
    out = (struct.pack('<4Q', 1, int(p['market']), int(p['kind']), int(p['roots'])) + chain + genesis +
           struct.pack('<Q', int(p['position'])) + export_hash +
           struct.pack('<2Q', int(adoption['section']), MAP_IDENTITY))
    assert len(out) == RECORD_BYTES
    return out


def parse_record(raw):
    """The `adoption` entry of a record's bytes (the inverse of record_of)."""
    if len(raw) != RECORD_BYTES:
        raise AdoptionRefused('record', f'{len(raw)} bytes, not {RECORD_BYTES}')
    count, market, kind, roots = struct.unpack_from('<4Q', raw)
    position, = struct.unpack_from('<Q', raw, 96)
    section, mapping = struct.unpack_from('<2Q', raw, 136)
    if count != 1 or mapping != MAP_IDENTITY:
        raise AdoptionRefused('record', 'step A adopts one predecessor with the identity slot map')
    return dict(predecessors=[dict(market=market, kind=kind, roots=roots, chain=raw[32:64].hex(),
                                   genesis=raw[64:96].hex(), position=position, exportHash=raw[104:136].hex())],
                section=section, map='identity')


def wrap(u, record):
    """A = H(pad32('amoeba/dev-service/adoption/u1') || U || record)."""
    return hashlib.sha256(ADOPTION_DOMAIN + bytes(u) + bytes(record)).digest()


def manifest_hash(m):
    """genesis.opening_hash of a manifest (or opening) with an `adoption` entry: its 14.5 digest wrapped with its record."""
    return wrap(US.manifest_digest(m), record_of(m['adoption']))


# ---- 16.3: the adopted state ------------------------------------------------------------------------------------------
def spot_book(raw, accounts):
    """The spot export's resting orders in its own (book) order: [(side, tick, position, account, remaining)]."""
    w = struct.unpack_from('<13Q', raw)
    live = w[2]
    at = 8 * (SP.HEADER_WORDS + SP.GRID_WORDS + SP.ROW_WORDS * accounts)
    out = []
    for i in range(live):
        key, position, account, remaining = struct.unpack_from('<4Q', raw, at + 32 * i)
        out.append((key // 1024, key % 1024, position, account, remaining))
    return out


def adopt_state(spot, book, market, faucet):
    """The adoption opening's UState (16.3) from a parsed spot export (spot_state.parse) and its book (spot_book)."""
    rows = [[int(r[SP.QUOTE]), int(r[SP.BASE]), int(r[SP.QUOTE_RECEIVED]), int(r[SP.QUOTE_SENT]),
             int(r[SP.BASE_RECEIVED]), int(r[SP.BASE_SENT])] for r in spot['rows']]
    lots, ticks = (int(x) for x in spot['roll'])
    sec = UC.Section(market=int(market), kind=US.SPOT, executed=int(spot['executed']), product=0, expiry=0,
                     words=tuple(int(x) for x in spot['grid']), roll_lots=lots, roll_ticks=ticks)
    for side, tick, position, account, remaining in book:
        sec.book.setdefault((side, tick), []).append((int(position), int(account), int(remaining)))
    return US.UState(executed=int(spot['executed']), faucet=int(bool(faucet)), rows=rows,
                     directory=[UC.Entry(int(market), US.SPOT, US.LIVE, sec)], slots=[0])


def terminal(raw, accounts, roots, chain, test_faucet, genesis, position, market, bridge_recipients=None,
             deprecated=None):
    """Everything the cut takes from one agreed spot export `raw` (16.2-16.4): a dict with spot (the parse), book,
    state (the adopted UState), spotHash (the spot-form next opening: the record's export hash), u (14.5 of the adopted
    opening under `chain`), adoption (the entry), record (bytes), hash (A: what the terminal statement signs), and the
    carried authority (cursors, recipients, deprecated). A spot chain with a transfer section is refused (16.5, 6)."""
    raw = bytes(raw)
    spot = SP.parse(raw, accounts, roots)
    if spot.get('transferSection'):
        raise AdoptionRefused('held', 'step A adopts a held spot chain: this export carries a transfer section')
    book = spot_book(raw, accounts)
    deprecated = int(spot.get('deprecated') or 0) if deprecated is None else int(deprecated)
    recipients = dict(bridge_recipients or {})
    spot_hash = SP.opening_hash_of_export(raw, accounts, roots, chain, test_faucet, bridge_recipients=recipients or None,
                                          deprecated=deprecated)
    state = adopt_state(spot, book, market, test_faucet)
    u = US.opening_digest(state, roots, chain, spot['cursors'], [], recipients, deprecated)
    adoption = entry(market, roots, chain, genesis, position, spot_hash)
    record = record_of(adoption)
    return dict(spot=spot, book=book, state=state, spotHash=spot_hash, u=u, adoption=adoption, record=record,
                hash=wrap(u, record), cursors=spot['cursors'], recipients=recipients, deprecated=deprecated)


def terminal_export_hash(raw, accounts, roots, chain, test_faucet, genesis, position, market, bridge_recipients=None,
                         deprecated=None):
    """A, what the terminal statement signs (tc_live_sink_end_terminal; the stand-in's sign_end; the gateway's end_link)."""
    return terminal(raw, accounts, roots, chain, test_faucet, genesis, position, market, bridge_recipients,
                    deprecated)['hash']


def opening_fields(t, symbols=None):
    """The adoption term's opening fields from terminal()'s dict: the USDC columns and `unified` (unified_state
    opening_entry), executed, cursors, no session, the bridge recipients, the deprecated set and `adoption`. The caller
    adds the chain id, the carried root keys (service_terms carried_roots) and the rest a carried opening takes."""
    state = t['state']
    roots = len(state.rows)
    fields = US.opening_entry(state, roots, symbols)
    fields.update(resting=[], executed=state.executed, cursors=t['cursors'], sessions=[], adoption=t['adoption'],
                  **({'bridge_recipients': t['recipients']} if t['recipients'] else {}),
                  **({'deprecated': t['deprecated']} if t['deprecated'] else {}))
    return fields


# ---- 16.5: the checks before the step -----------------------------------------------------------------------------------
# Each equation by name, in the order check_adoption tries them, with 16.5's item it belongs to.
EQUATIONS = (('held', 6), ('shape', 3), ('asset USDC', 1), ('asset AMBA', 1), ('asset bound', 1),
             ('recipient chain', 2), ('recipient rows', 2), ('section', 3), ('book', 3), ('executed', 4), ('grid', 4),
             ('reservation', 3), ('section words', 4), ('cursors', 5), ('sessions', 5), ('deprecated', 5),
             ('record', 5), ('recipient pins', 2))


def adoption_equations(raw, accounts, opening, chain, market, recipients=None, deprecated=None):
    """Every 16.5 equation between the agreed spot export `raw` and an adoption `opening` (check_adoption's
    arguments): [(name, 16.5 item, ok, detail)] in EQUATIONS' order. One that cannot be evaluated because the shape it
    reads is missing fails with that said."""
    raw = bytes(raw)
    out = {}

    def put(name, ok, detail=''):
        out.setdefault(name, (bool(ok), detail))   # the first verdict of a name stands (a row's first difference)
    roots = len(opening['collateral'])
    spot = SP.parse(raw, accounts, roots)
    put('held', not spot.get('transferSection'), 'the spot export carries a transfer section')
    book = spot_book(raw, accounts)
    y = None
    try:
        y = US.state_of_opening(opening)
        put('shape', True)
    except (KeyError, ValueError) as error:
        put('shape', False, f'the opening holds no unified state: {error}')
    x = spot['rows']
    if y is not None:
        # 1. per asset
        put('asset USDC', sum(int(r[0]) for r in y.rows) == sum(int(r[SP.QUOTE]) for r in x) == int(spot['total_quote']),
            f'sum of usdc {y.total_usdc}, of quote {sum(int(r[SP.QUOTE]) for r in x)}, total_quote {spot["total_quote"]}')
        put('asset AMBA', sum(int(r[1]) for r in y.rows) == sum(int(r[SP.BASE]) for r in x) == int(spot['total_base']),
            f'sum of amba {y.total_amba}, of base {sum(int(r[SP.BASE]) for r in x)}, total_base {spot["total_base"]}')
        put('asset bound', y.total_usdc <= US.TOTAL_MAX and y.total_amba <= US.TOTAL_MAX, 'a total above 2^62')
    # 2. per recipient: the chain id, every row's balances and counters (the pins last, as the gateway reads them)
    put('recipient chain', (opening.get('chain') or '') == bytes(chain).hex(),
        'the opening\'s chain id is not the spot chain\'s (recipients would move)')
    pinned = {str(k): v for k, v in (opening.get('bridge_recipients') or {}).items()}
    if y is not None:
        if len(y.rows) != roots:
            put('recipient rows', False, f'{len(y.rows)} rows for {roots} roots')
        for a in range(min(roots, len(y.rows))):
            xa, ya = x[a], y.rows[a]
            want = [xa[SP.QUOTE], xa[SP.BASE], xa[SP.QUOTE_RECEIVED], xa[SP.QUOTE_SENT], xa[SP.BASE_RECEIVED],
                    xa[SP.BASE_SENT]]
            for i, name in enumerate(US.ROW_FIELDS):
                if int(ya[i]) != int(want[i]):
                    put('recipient rows', False, f'recipient {name}: account {a}: {ya[i]} != {want[i]}')
        put('recipient rows', True)
    # 3. the book: every order in priority, the reservations; 4. counts and grid
    sec = None
    if y is not None:
        e = y.directory[0] if len(y.directory) == 1 and y.slots == [0] else None
        if e is None:
            put('section', False, 'the opening holds other entries than the adopted section')
        elif (e.market, e.kind, e.state) != (int(market), US.SPOT, US.LIVE) or e.section is None:
            put('section', False, f'the entry is not the live spot section {market}')
        else:
            put('section', True)
            sec = e.section
    if sec is not None:
        got = [(s_, t, int(p_), int(a), int(r)) for s_, t, p_, a, r in US.book_order(sec)]
        first = next((i for i, (g, w) in enumerate(zip(got, book)) if tuple(g) != tuple(w)), min(len(got), len(book)))
        put('book', got == [tuple(int(v) for v in o) for o in book],
            f'order {first} in book order differs ({len(got)} orders against {len(book)})')
        put('executed', y.executed == sec.executed == int(spot['executed']) and
            int(opening.get('executed') or 0) == y.executed,
            f'engine {y.executed}, section {sec.executed}, spot {spot["executed"]}')
        put('grid', list(sec.words) == [int(v) for v in spot['grid']] and
            (sec.roll_lots, sec.roll_ticks) == tuple(spot['roll']) and not sec.rolls,
            'the grid, the roll input or rolls differ')
        reserved, before = {}, {}
        for s_, t, _, acct, r in got:
            u = reserved.setdefault(acct, [0, 0])
            u[s_] += r * (sec.words[0] + t * sec.words[1]) if s_ == 0 else r * sec.words[2]
        for s_, t, _, acct, r in book:
            u = before.setdefault(int(acct), [0, 0])
            u[s_] += int(r) * SP.cost(spot['grid'], int(t)) if s_ == 0 else int(r) * int(spot['grid'][2])
        for a in sorted(set(reserved) | set(before)):
            if reserved.get(a) != before.get(a):
                put('reservation', False, f'account {a}: reserved {reserved.get(a)} != {before.get(a)}')
            # Each owner's frees stay >= 0 (both sides held them): what it reserves is within what it holds.
            elif a >= roots or before[a][0] > int(x[a][SP.QUOTE]) or before[a][1] > int(x[a][SP.BASE]):
                put('reservation', False, f'account {a}: its orders reserve more than it holds')
        put('reservation', True)
        put('section words', (sec.product, sec.expiry, sec.phase, sec.credit_owner, sec.credit_limit, sec.oracle_in,
                              sec.oracle_out) == (0, 0, 0, US.CREDIT_NONE, 0, 0, 0),
            'the section carries a record, a credit line or oracle words')
    else:
        for name in ('section', 'book', 'executed', 'grid', 'reservation', 'section words'):
            put(name, False, 'not evaluated: no adopted section')
    # 5. the authority
    cursors = {str(k): list(v) for k, v in (opening.get('cursors') or {}).items() if any(v)}
    want = {str(k): list(v) for k, v in (spot.get('cursors') or {}).items() if any(v)}
    put('cursors', cursors == want, 'the root cursors are not carried exactly')
    put('sessions', not opening.get('sessions'), 'an adoption carries no session (16.3)')
    put('deprecated', int(opening.get('deprecated') or 0) ==
        int(spot.get('deprecated') or 0 if deprecated is None else deprecated), 'the deprecated set is not carried')
    adoption = opening.get('adoption') or {}
    preds = adoption.get('predecessors') or [{}]
    put('record', len(preds) == 1 and preds[0].get('chain') == bytes(chain).hex() and
        int(preds[0].get('market') or 0) == market and int(adoption.get('section') or 0) == market,
        'the adoption entry does not name this chain and market')
    put('recipient pins', pinned == {str(k): v for k, v in (recipients or {}).items()},
        'the pinned bridge recipients are not the ones the terminal statement bound')
    for name, _ in EQUATIONS:
        put(name, False, 'not evaluated: the opening holds no unified state')
    return [(name, item, out[name][0], '' if out[name][0] else out[name][1]) for name, item in EQUATIONS]


def check_adoption(raw, accounts, opening, chain, market, recipients=None, deprecated=None):
    """16.5's equations between the agreed spot export `raw` and an adoption `opening` (a manifest or opening dict:
    its USDC columns, `unified`, `executed`, `cursors`, `sessions`, `bridge_recipients`, `deprecated`, `chain`,
    `adoption`), read through unified_state.state_of_opening (the manifest's own path). `recipients`: the pinned bridge
    recipients the terminal statement bound ({account: hex}; service_state.carried_bridge_recipients); `deprecated`:
    the set it bound (the export's with what its validators were asked to add; None: the export's). Raises
    AdoptionRefused naming the first equation that fails (a row's: `recipient FIELD`); returns a summary of what was
    compared."""
    for name, _, ok, detail in adoption_equations(raw, accounts, opening, chain, market, recipients, deprecated):
        if not ok:
            if name == 'recipient rows' and detail.startswith('recipient '):
                field, _, rest = detail.partition(': ')
                raise AdoptionRefused(field, rest)
            raise AdoptionRefused(name, detail)
    y = US.state_of_opening(opening)
    return dict(accounts=len(y.rows), orders=y.orders(), usdc=y.total_usdc, amba=y.total_amba, executed=y.executed,
                pinned=len(opening.get('bridge_recipients') or {}))


def check_record(adoption, chain_field, market, roots, previous_genesis, position, state):
    """The unified sink's reason-14 checks (contract 16.4) on the host (service/opening_check.py): None or why."""
    try:
        p = parse_record(record_of(adoption))['predecessors'][0]
    except (AdoptionRefused, KeyError, ValueError, TypeError) as error:
        return f'the record: {error}'
    if (p['kind'], p['market'], adoption.get('section'), p['roots']) != (KIND_SPOT, market, market, roots):
        return 'the record names another market, kind or roots'
    if p['chain'] != (chain_field or '') or p['genesis'] != previous_genesis or p['position'] != position:
        return 'the record names another chain, previous term or end'
    live = state.live()
    if len(state.directory) != 1 or len(live) != 1 or state.slots != [0]:
        return 'the opening holds more than the adopted section'
    e = state.directory[0]
    if e.market != market or e.kind != US.SPOT or e.section.executed != state.executed:
        return 'the adopted section is not the chain\'s spot section at its count'
    return None


# ---- the rehearsal on a copy of a production state (contract 16.8) --------------------------------------------------------
def _service_path():
    """The gateway's modules (service/: service_wire, service_market) and traffic/ (fixture) on the path, for the CLI."""
    import sys
    from pathlib import Path
    cb = Path(__file__).resolve().parents[3]
    for d in (cb / 'traffic', cb / 'service'):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))


def term_dirs(path, market):
    """[(term, directory, manifest)] of market `market`'s terms under `path`, newest first. `path` is a state directory
    (STATE: markets/SYMBOL/terms/NNNNN/...), one market's directory (SYMBOL: terms/NNNNN/...) or one term's
    (NNNNN: genesis/, run/), as the gateway writes them (service_terms.py)."""
    import json
    from pathlib import Path
    path = Path(path)
    if (path / 'genesis' / 'manifest.json').exists():
        candidates = [path]
    elif (path / 'terms').is_dir():
        candidates = list((path / 'terms').glob('[0-9]*'))
    elif (path / 'markets').is_dir():
        candidates = [d for m in (path / 'markets').iterdir() if (m / 'terms').is_dir() for d in (m / 'terms').glob('[0-9]*')]
    else:
        raise ValueError(f'{path}: no markets/, terms/ or genesis/ (a state, a market or a term directory)')
    out = []
    for d in candidates:
        mf = d / 'genesis' / 'manifest.json'
        if mf.exists():
            m = json.loads(mf.read_text())
            if int(m.get('market') or 0) == int(market):
                out.append((int(m['term']), d, m))
    return sorted(out, key=lambda x: -x[0])


def certified_end(directory, manifest):
    """The term's certified end as the gateway's end_link takes it (service_terms.py chain_state, end_link): the
    validators' exports (service_state.recovery_verdict: four identical, or a quorum by weight at one position), then
    their term-end statements over it: each names this chain, this term's genesis, the export's end position and node,
    and an export hash, under a valid hot-key signature of a granted validator; a weight quorum must sign one hash.
    Which hash says the kind: `terminal` (A: tc_live_sink_end_terminal) or `ordinary` (the spot-form next opening).
    Returns (dict, None, False), or (None, why, hard): `hard` when the term has an agreed export and statements over
    it that do not certify it (a quorum signed another state, or the signatures do not check: a tampered copy), which
    the rehearsal refuses; a term with no agreed export or no statement yet (a running term) is skipped."""
    import struct
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    _service_path()
    import fixture as F
    import service_state as SS
    import service_wire as SW
    if not manifest.get('spot'):
        return None, 'not a spot term' + (' (a unified one: the chain is adopted already)' if manifest.get('unified') else ''), False
    run = directory / 'run'
    authority = (directory / 'genesis' / 'authority.bin').read_bytes()
    roots = int(manifest.get('accounts') or len(manifest['collateral']))
    weights = SW.config_weights(authority, roots)
    if not run.is_dir():
        return None, 'no run directory (no exports, no statements)', False
    verdict = SS.recovery_verdict(run, weights)
    if verdict['status'] not in ('agreed', 'recovered') or verdict['raw'] is None:
        return None, f'no agreed export ({verdict["status"]}: {verdict.get("first_difference")})', \
            verdict['status'] == 'mismatch'
    header, raw = verdict['header'], verdict['raw']
    if header['genesis'] != manifest['genesis']:
        return None, 'the export belongs to another genesis', True
    chain = bytes.fromhex(manifest.get('chain_id') or manifest['genesis'])
    parsed = SS.parse(raw, header['accounts'], roots)
    recipients = SS.carried_bridge_recipients(manifest, parsed, authority, chain)
    statements = SS.read_end_statements(run)
    if not any(v in statements for v in verdict['validators']):
        return None, 'no term-end statement over the agreed export (the term has not ended)', False
    sets = {}
    for v in verdict['validators']:
        if v in statements:
            sets.setdefault(statements[v][0].get('deprecated') or 0, []).append(v)
    deprecated = max(sets, key=lambda d: sum(weights[v] for v in sets[d])) if sets else 0
    markets = struct.unpack_from('<I', authority, 72)[0]
    _, grants, _, _ = F.split_authority(authority, roots, markets)
    faucet = bool(manifest.get('test_faucet'))
    genesis, position, market = bytes.fromhex(manifest['genesis']), header['position'], int(manifest['market'])
    spot_hash = SP.opening_hash_of_export(raw, header['accounts'], roots, chain, faucet,
                                          bridge_recipients=recipients or None, deprecated=deprecated)
    adoption_hash = terminal_export_hash(raw, header['accounts'], roots, chain, faucet, genesis, position, market,
                                         recipients or None, deprecated)
    signed, other = dict(terminal=[], ordinary=[]), []
    for v in verdict['validators']:
        if v not in statements:
            continue
        f, message, signature = statements[v]
        kind = 'terminal' if f['export_hash'] == adoption_hash else 'ordinary' if f['export_hash'] == spot_hash else None
        if kind is None or (f['chain'], f['genesis'].hex(), f['position'], f['node'].hex()) != (
                chain, manifest['genesis'], position, header['node']):
            other.append(v)
            continue
        grant = grants[v * SS.GRANT_BYTES:(v + 1) * SS.GRANT_BYTES]
        try:
            if not any(grant):
                raise InvalidSignature   # validator v sat the term out (no hot-key grant)
            Ed25519PublicKey.from_public_bytes(grant[:32]).verify(signature, message)
        except InvalidSignature:
            other.append(v)
            continue
        signed[kind].append(v)
    kind = max(signed, key=lambda k: sum(weights[v] for v in signed[k]))
    weight, quorum = sum(weights[v] for v in signed[kind]), SS.weight_quorum(weights)
    if weight < quorum:
        return None, (f'the term-end statements over the agreed export do not reach a quorum: terminal '
                      f'{signed["terminal"]}, ordinary {signed["ordinary"]}, others {other} (weights {weights}, '
                      f'quorum {quorum})'), True
    return dict(kind=kind, raw=raw, header=header, accounts=header['accounts'], roots=roots, chain=chain,
                genesis=genesis, position=position, market=market, recipients=recipients, deprecated=deprecated,
                authority=authority, parsed=parsed, spotHash=spot_hash, adoptionHash=adoption_hash,
                signed=dict(validators=signed[kind], weight=weight, quorum=quorum, weights=weights, others=other,
                            exports=verdict['status'], slh='not checked (the sinks check it)'
                            if SS.authority_identity(authority) is not None else 'no identity keys')), None, False


def rehearse(path, market=5, out=None):
    """The adoption of market `market`'s spot chain from a copy of a state (contract 16.8): its newest certified term
    end (certified_end; a newer term without one is skipped and said), the adoption opening the gateway would build
    from it (service_terms.py chain_state: unified_adopt.terminal and opening_fields, the carried roots, no session,
    the record), every 16.5 equation, the manifest's own hash of that opening (A) and the record's reason-14 checks.
    Returns (summary, ok); `out` (a directory): adoption-opening.json, adoption.json (the record's entry),
    adoption-record.bin, summary.json."""
    import json
    from pathlib import Path
    _service_path()
    from service_market import carried_roots
    skipped, found = [], None
    for term, directory, manifest in term_dirs(path, market):
        end, why, hard = certified_end(directory, manifest)
        if end is None and hard:
            return dict(rehearsal='unified adoption, step A', path=str(path), market=market, term=term, ok=False,
                        error=f'term {term}\'s agreed export is not certified: {why}', skipped=skipped), False
        if end is None:
            skipped.append(dict(term=term, why=why))
            continue
        found = (term, directory, manifest, end)
        break
    if found is None:
        return dict(rehearsal='unified adoption, step A', path=str(path), market=market, ok=False,
                    error='no certified term end of a spot chain with this market id', skipped=skipped), False
    term, directory, manifest, e = found
    symbol = directory.parent.parent.name if directory.parent.name == 'terms' else str(market)
    t = terminal(e['raw'], e['accounts'], e['roots'], e['chain'], bool(manifest.get('test_faucet')), e['genesis'],
                 e['position'], e['market'], e['recipients'], e['deprecated'])
    fields = opening_fields(t, {e['market']: symbol})
    # The opening as chain_state builds it for the next term (the economics, the carried authority and roots), then
    # the adoption's own words (no session, the record, the deprecated set the statements signed).
    opening = dict(collateral=fields['collateral'], net=fields['net'], received=fields['received'], sent=fields['sent'],
                   resting=[], unified=fields['unified'], chain=e['chain'].hex(), executed=t['state'].executed,
                   cursors=t['cursors'], sessions=[], keyless_from=manifest.get('keyless_from'),
                   chain_nonce=manifest.get('chain_nonce'), service_root=manifest.get('service_root'), settlement=None,
                   **carried_roots(manifest, e['parsed'], authority=e['authority'], chain_id=e['chain']),
                   adoption=t['adoption'])
    opening.pop('deprecated', None)
    if t['deprecated']:
        opening['deprecated'] = t['deprecated']
    equations = adoption_equations(e['raw'], e['accounts'], opening, e['chain'], e['market'], t['recipients'],
                                   t['deprecated'])
    pins = (opening.get('bridge_recipients') or {}) == t['recipients']
    manifest_ok = manifest_hash(dict(opening, test_faucet=bool(manifest.get('test_faucet')))) == t['hash']
    record_why = check_record(t['adoption'], e['chain'].hex(), e['market'], e['roots'], e['genesis'].hex(),
                              e['position'], US.state_of_opening(opening))
    results = {name: 'pass' if ok else f'fail: {detail}' for name, _, ok, detail in equations}
    results['recipient pins (carried roots)'] = 'pass' if pins else 'fail: the carried roots name other recipients'
    results['manifest hash is A'] = 'pass' if manifest_ok else 'fail: genesis.opening_hash of the opening is not A'
    results['record checks (reason 14)'] = 'pass' if record_why is None else f'fail: {record_why}'
    ok = all(v == 'pass' for v in results.values()) and t['hash'] == e['adoptionHash']
    spot, state = t['spot'], t['state']
    x = spot['rows']
    summary = dict(
        rehearsal='unified adoption, step A', path=str(path), market=e['market'], symbol=symbol, term=term,
        kind=e['kind'],
        kind_means=('a terminal term end: its statements signed A; this is the opening the unified chain opens with'
                    if e['kind'] == 'terminal' else
                    'an ordinary term end: its statements signed the spot-form next opening; A is what a terminal end '
                    'over this same export would sign (its genesis and end position), the adoption it would give'),
        export=dict(position=e['position'], executed=spot['executed'], sha256=e['header']['sha256'],
                    validators=e['signed']['validators']),
        signed=e['signed'], roots=e['roots'], orders=len(t['book']), sessions_dropped=len(spot.get('sessions') or ()),
        pinned_recipients=len(t['recipients']), deprecated=t['deprecated'],
        assets=dict(
            USDC=dict(before=int(spot['total_quote']), after=state.total_usdc,
                      received=sum(int(r[SP.QUOTE_RECEIVED]) for r in x), sent=sum(int(r[SP.QUOTE_SENT]) for r in x)),
            AMBA=dict(before=int(spot['total_base']), after=state.total_amba,
                      received=sum(int(r[SP.BASE_RECEIVED]) for r in x), sent=sum(int(r[SP.BASE_SENT]) for r in x))),
        A=t['hash'].hex(), U=t['u'].hex(), spotHash=e['spotHash'].hex(), equations=results, ok=ok, skipped=skipped)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'adoption-opening.json').write_text(json.dumps(opening) + '\n')
        (out / 'adoption.json').write_text(json.dumps(t['adoption'], indent=1) + '\n')
        (out / 'adoption-record.bin').write_bytes(t['record'])
        (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary, ok


def main(argv=None):
    import argparse
    import json
    import sys
    ap = argparse.ArgumentParser(description='The adoption of a spot chain by the unified engine (contract 16).')
    sub = ap.add_subparsers(dest='command', required=True)
    r = sub.add_parser('rehearse', help='rehearse the adoption on a copy of a state (contract 16.8)')
    r.add_argument('path', help='a copy of a state directory, one market\'s directory or one term\'s')
    r.add_argument('--market', type=int, default=5, help='the spot chain\'s market id (production: 5)')
    r.add_argument('--out', help='write the adoption opening, the record and the summary here')
    args = ap.parse_args(argv)
    try:
        summary, ok = rehearse(args.path, args.market, args.out)
    except (OSError, ValueError, KeyError) as error:
        summary, ok = dict(rehearsal='unified adoption, step A', path=args.path, ok=False, error=str(error)), False
    print(json.dumps(summary, indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
