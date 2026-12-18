"""A live validator's opening words and the run's summary (cb_live_term_gpu.py re-exports these).

The listener roles, the opening's economics (credit, oracle and transfer words, a carried opening) and their bytes,
and add_summary, the comparison of the validators' executed ranges.
"""
import os
import struct

from service_state import CREDIT_WORDS
from service_state import ORACLE_WORDS


def listener_roles(selection):
    roles = range(4) if selection == 'all' else [int(s) for s in selection.split(',')]
    if any(role not in range(4) for role in roles):
        raise ValueError('a live execution listener must belong to a validator')
    return roles


def credit_opening(m):
    """The opening's credit line (docs/markets.md) as its economics words, right after the
    faucet flag: [credit_owner (None or 0xFFFFFFFF: CREDIT_NONE), credit_limit, short_d, short_r] (service_state.
    credit_words), when the manifest names it (the keys CREDIT_FIELDS: credit_owner int or null, the three ints); None
    when it does not (an opening for a sink without TC_CREDIT, unchanged). TC_TERM_CREDIT (the bundle profile's,
    pinned/build.sh TC_CREDIT) must agree when it is set: a TC_CREDIT sink reads the four words, any other does not."""
    from service_state import CREDIT_FIELDS, credit_words
    named = [k for k in CREDIT_FIELDS if k in m]
    if named and len(named) != len(CREDIT_FIELDS):
        raise ValueError(f'the opening names part of the credit line: {named}')
    flag = os.environ.get('TC_TERM_CREDIT')
    if flag in ('0', '1') and (flag == '1') != bool(named):
        raise ValueError('the opening\'s credit line (manifest keys ' + ', '.join(CREDIT_FIELDS) + ') ' +
                         ('is missing for a TC_CREDIT sink' if flag == '1' else 'is for a TC_CREDIT sink; this one has none'))
    return credit_words(m) if named else None


def oracle_opening(m):
    """The opening's oracle totals (docs/oracle.md) as its economics words, right after the
    credit line: [oracle_in, oracle_out] (service_state.oracle_words), when the manifest names them (the keys
    ORACLE_FIELDS, ints); None when it does not (an opening for a sink without TC_ORACLE_CASH, unchanged). Only with the
    credit line (TC_ORACLE_CASH requires TC_CREDIT). TC_TERM_ORACLE_CASH (the bundle profile's, when the build sets it)
    must agree when it is set: a TC_ORACLE_CASH sink reads the two words, any other does not. The card checks the words
    itself (open_carried: opening reason 16 when more was paid out than ever came in)."""
    from service_state import CREDIT_FIELDS, ORACLE_FIELDS, oracle_words
    named = [k for k in ORACLE_FIELDS if k in m]
    if named and len(named) != len(ORACLE_FIELDS):
        raise ValueError(f'the opening names part of the oracle totals: {named}')
    if named and not all(k in m for k in CREDIT_FIELDS):
        raise ValueError('the opening\'s oracle totals come after a credit line it does not name (TC_ORACLE_CASH '
                         'requires TC_CREDIT)')
    flag = os.environ.get('TC_TERM_ORACLE_CASH')
    if flag in ('0', '1') and (flag == '1') != bool(named):
        raise ValueError('the opening\'s oracle totals (manifest keys ' + ', '.join(ORACLE_FIELDS) + ') ' +
                         ('are missing for a TC_ORACLE_CASH sink' if flag == '1' else
                          'are for a TC_ORACLE_CASH sink; this one has none'))
    return oracle_words(m) if named else None


def transfer_opening(m, successor=None):
    """(section X, registry G) of the opening `m`. `successor`: a predecessor term's replay (transfer_replay.restore),
    the registry of the term after it, which this term's end may have upgraded from m's (bridge_validators.
    group_upgrade); the board configuration then names the running term's registry, not m's."""
    from bridge_validators import group_upgrade, parse_group, sha
    from service_state import encode_transfer
    manifest = m.get('marketTransfer')
    enabled = os.environ.get('TC_TERM_MARKET_TRANSFER', '0')
    if enabled not in ('0', '1') or (enabled == '1') != (manifest is not None):
        raise ValueError('transfer opening and bundle profile disagree')
    if manifest is None:
        return b'', b''
    if os.environ.get('TC_SERVICE_OPENING') != '1' or m.get('test_faucet'):
        raise ValueError('transfers require a funded service opening without a faucet')
    from bridge_validators import board_config
    config = board_config()
    group = bytes.fromhex(manifest['group'])
    registry = parse_group(group)
    if successor is not None and successor != group:
        group_upgrade(group, successor)
    if (not config or (successor is None and config.get('transferGroup') != sha(group).hex()) or
            config.get('program') != registry['program'].hex() or config.get('mint') != registry['mint'].hex()):
        raise ValueError('validator bridge configuration disagrees with transfer group')
    base = 6 if 'oracle_in' in m else 5 if 'credit_owner' in m else 4
    market, roots = m['market'], len(m['collateral'])
    if (manifest['baseFormat'] != base or config.get('chainId') != m['chain_id'] or
            (market, roots, bytes.fromhex(m['chain_id'])) not in registry['peers']):
        raise ValueError('transfer opening has another base format or local market')
    section = encode_transfer(manifest, market, roots, m['collateral'],
                              (m.get('settlement') or {}).get('phase') == 2 and m.get('short_d'))
    return section, group


def spot_economics(m, service_opening):
    """A TC_SPOT sink's opening economics (core_b_live_sink/init.cuh, its spot form; spot_state.py's opening): the grid
    [lo, step, LOT] where a futures opening has its terms, each root's quote (the manifest's `collateral`), then in
    service mode each root's base, quote received, quote sent, the faucet flag, base received, base sent, then the
    carried words as the futures'."""
    s = m['spot']
    roots = len(m['collateral'])
    econ = struct.pack(f'<{3 + roots}Q', *[int(x) for x in s['grid']], *m['collateral'])
    if service_opening:
        zeros = [0] * roots
        received, sent = m.get('received') or zeros, m.get('sent') or zeros
        columns = (s['base'], received, sent, s['baseReceived'], s['baseSent'])
        if any(len(c) != roots for c in columns):
            raise ValueError('a spot opening: one base, received and sent of each asset a root')
        econ += struct.pack(f'<{3 * roots + 1}Q', *s['base'], *received, *sent, int(bool(m.get('test_faucet'))))
        econ += struct.pack(f'<{2 * roots}Q', *s['baseReceived'], *s['baseSent'])
        econ += carried_opening(m)
    return econ


def unified_economics(m, service_opening):
    """A TC_UNIFIED sink's opening economics (the unified contract 14.2): the engine part
    (unified_state.engine_economics: the head, R rows, the directory, each live section with a futures section's R
    positions and its orders), then the carried part (carried_opening: T, chain id, E, L = 0, cursors, sessions, the
    engine's worm bank (`worm_vm`: its v2 section, right after the sessions as a futures market's; open_carried's
    worm_uni_install; stage 3) when it carries one, the bridge recipients' block when any; no record: the sections hold
    the records). The manifest's state
    is unified_state.state_of_opening's (its `unified` entry and its USDC columns): a chain's first term from its
    genesis (one spot section at step A, or none: unified_state.first_state), every later term the last export's state
    as it stands (unified_state.next_opening: 14.5, no roll). Checked on the host first (unified_state.check, 14.2's
    rules with the card's reasons)."""
    import unified_state as US
    if not service_opening:
        raise ValueError('a unified sink takes the service opening (TC_SERVICE_OPENING=1)')
    for name in ('spot', 'resting', 'settlement', 'marketTransfer', 'credit_owner', 'oracle_in'):
        if m.get(name):
            raise ValueError(f'a unified opening carries no {name} of its own (its sections hold its markets)')
    if any(m.get('net') or ()):
        raise ValueError('a unified opening holds its positions in its sections')
    roots = len(m['collateral'])
    state = US.check(US.state_of_opening(m), roots, int(os.environ.get('TC_TERM_UNIFIED_SECTIONS') or
                                                         US.SECTIONS_DEFAULT),
                     int(os.environ.get('TC_TERM_UNIFIED_DIRECTORY') or US.DIRECTORY_DEFAULT),
                     future_slots=int(os.environ['TC_TERM_UNIFIED_FUTURE_SLOTS'])
                     if os.environ.get('TC_TERM_UNIFIED_FUTURE_SLOTS') else None)
    if m.get('worm_vm'):
        US.worm_section_check(bytes.fromhex(m['worm_vm']), state)   # the sink refuses it otherwise (100 + reason)
    words = US.engine_economics(state, roots)
    return struct.pack(f'<{len(words)}Q', *words) + carried_opening(dict(m, resting=[], settlement=None))


def opening_economics(m, service_opening, section=b''):
    if m.get('unified'):
        if section:
            raise ValueError('a unified chain has no transfer section')
        return unified_economics(m, service_opening)
    if m.get('spot'):
        if section:
            raise ValueError('a spot market has no transfer section')
        return spot_economics(m, service_opening)
    cash_type = 'q' if 'capped' in m else 'Q'
    econ = struct.pack(f"<3Q{len(m['collateral'])}{cash_type}", *m['terms'], *m['collateral'])
    if service_opening:
        # Service mode: the sink built with TC_SERVICE_OPENING also takes each root's opening position.
        net = m.get('net') or [0] * len(m['collateral'])
        if len(net) != len(m['collateral']) or ('capped' not in m and sum(net)):
            raise ValueError('invalid opening positions')
        econ += struct.pack(f"<{len(net)}q", *net)
        # Then each root's received and sent totals and the test faucet flag (the dev chain's deposits).
        zeros = [0] * len(net)
        received, sent = m.get('received') or zeros, m.get('sent') or zeros
        if len(received) != len(net) or len(sent) != len(net):
            raise ValueError('opening counters: one received and one sent total a root')
        econ += struct.pack(f"<{2 * len(net) + 1}Q", *received, *sent, int(bool(m.get('test_faucet'))))
        # A TC_CREDIT sink's credit line, right after the faucet flag (credit_opening; only when the manifest has it).
        credit = credit_opening(m)
        if credit is not None:
            econ += struct.pack(f'<{CREDIT_WORDS}Q', *credit)
        # A TC_ORACLE_CASH sink's oracle totals, right after the credit line (oracle_opening; only when named).
        oracle = oracle_opening(m)
        if oracle is not None:
            econ += struct.pack(f'<{ORACLE_WORDS}Q', *oracle)
        econ += section + carried_opening(m)   # a TC_MARKET_TRANSFER opening's section (transfer_opening)
    return econ


def carried_opening(m):
    """The carried part of a service term's opening (core_b_live_sink.cu open_carried; docs/runtime.md): [T, chain id
    (4 words), executed, live, resting orders in book order, root cursors, session
    count, sessions, then a TC_WORM_VM market's carried v2 bank (`worm_vm`: its section's words, worm_vm_section.py;
    none without one), then a Closed or Final market's settlement record (service_state.SETTLE_FIELDS; none while
    Open)], from the manifest (genesis.py opening_of's fields; absent: a chain's first term)."""
    from service_state import BRIDGE_RECIPIENTS_MARK, session_carried, settlement_words
    roots = len(m['collateral'])
    chain = bytes.fromhex(m['chain_id']) if m.get('chain_id') else bytes(32)
    resting = sorted(m.get('resting') or [], key=lambda o: (o['side'], o['price'], o['position']))
    words = [*struct.unpack('<4Q', chain), int(m.get('executed') or 0), len(resting)]
    for o in resting:
        words += [o['side'] * 1024 + o['price'], o['position'], o['account'], o['remaining']]
    cursors = [[0, 0, 0] for _ in range(roots)]
    for account, row in (m.get('cursors') or {}).items():
        cursors[int(account)] = list(row)
    for row in cursors:
        words += row
    sessions = m.get('sessions') or []
    words.append(len(sessions))
    for v in sessions:   # 9 words, a Falcon session's key after them (service_state.session_carried; open_carried)
        words += session_carried(v)
    if m.get('worm_vm'):   # Slice 3: the carried v2 bank right after the sessions (open_carried installs it)
        section = bytes.fromhex(m['worm_vm'])
        words += struct.unpack(f'<{len(section) // 8}Q', section)
    if m.get('relist'):
        from service_state import RELIST_MARK, relist_words
        if m.get('terms') != m['relist']['terms'] or m.get('spot'):
            raise ValueError('weekly contract differs from term economics')
        words += [RELIST_MARK, *relist_words(m['relist'])]
    settlement = m.get('settlement')
    if settlement and settlement.get('phase'):
        words += settlement_words(settlement)
    bridge_recipients = m.get('bridge_recipients') or {}
    if bridge_recipients:
        items = sorted(((int(a), bytes.fromhex(r)) for a, r in bridge_recipients.items()), key=lambda x: x[0])
        words += [BRIDGE_RECIPIENTS_MARK, len(items)]
        for a, who in items:
            words += [a, *struct.unpack('<4Q', who)]
    capped = m.get('capped')
    if capped is None and not m.get('spot') and os.environ.get('TC_TERM_RANGES') == '1':
        # A benchmark corpus without range terms opens the compiled bank empty.
        capped = dict(sigma=0, spread_bps=0)
    if capped is not None:
        from service_state import range_block_words
        words += range_block_words(capped, roots, resting)
    return struct.pack(f'<{len(words) + 1}Q', len(words), *words)


def economics_bytes(m, section):
    """The sink's opening economics for this process's build (TC_SERVICE_OPENING), a transfer opening's section
    (transfer_opening) before the carried words."""
    return opening_economics(m, os.environ.get('TC_SERVICE_OPENING') == '1', section)


def add_summary(report, endpoints):
    holders = [(v, e['live_cbx']) for v, e in enumerate(endpoints[:4]) if 'live_cbx' in e]
    if not holders:
        return
    from cb_term_stream_gpu import nearest_rank

    def percentiles(xs):
        return {f'p{p}_ms': round(nearest_rank(xs, p), 4) for p in (50,99)}

    baseline = holders[0][1]
    # The comparison itself is service_state.live_difference: service mode runs it without this report.
    from service_state import live_difference
    difference = live_difference(endpoints)
    if difference:
        raise RuntimeError(difference)
    detail = {}
    for role, trace in holders:
        rows = trace['ranges'][1:]  # exclude bootstrap grants from funded latency
        if not rows:
            continue
        detail[role] = dict(
            accepted_commit_to_execution=percentiles([(r['finish_ns']-r['accepted_ns'])/1e6 for r in rows]),
            canonical_execution=percentiles([(r['finish_ns']-r['start_ns'])/1e6 for r in rows]),
            commit_wire_and_request_copy=percentiles([(r['copied_ns']-r['accepted_ns'])/1e6 for r in rows]),
            later_commit_inside_execution=len(trace['subsequent_commit_during_execution']),
            later_body_inside_execution=len(trace['subsequent_body_during_execution']))
        if 'ready_observed_ns' in rows[0]:
            detail[role].update(
                mailbox_dispatch=percentiles([(r['ready_observed_ns']-r['accepted_ns'])/1e6 for r in rows]),
                commit_check_and_copy=percentiles([(r['copied_ns']-r['ready_observed_ns'])/1e6 for r in rows]))
        if role == 0:
            # Both publication and this listener use the leader's physical GPU globaltimer.
            samples = report['samples'][1:]
            elapsed_ns = rows[-1]['finish_ns']-samples[0]['published_ns']
            overlapped = {sample['end'] for i, row in enumerate(rows) for sample in samples[i+1:]
                          if row['start_ns'] < sample['formed_commit_ns'] < row['finish_ns']}
            detail[role].update(
                first_funded_proposal_to_final_execution_ns=elapsed_ns,
                funded_executed_per_second=round(report['funded_requests']*1e9/elapsed_ns,2),
                later_ranges_reaching_quorum_during_execution=len(overlapped),
                publication_to_execution=percentiles([(r['finish_ns']-s['published_ns'])/1e6
                                                       for r,s in zip(rows,samples,strict=True)]))
    report['live_execution'] = dict(validators=[role for role,_ in holders], stages=detail,
                                    full_state_root=baseline['full_state_root'], independent_fills=baseline['independent_fills'],
                                    receipt_and_rolling_roots_verified=baseline['receipt_and_rolling_roots_verified'],
                                    origin_fields=baseline['origin_fields'])
