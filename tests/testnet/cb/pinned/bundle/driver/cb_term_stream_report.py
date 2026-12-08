"""The stream endpoint's audits and its report (cb_term_stream_gpu.py re-exports these).

The client and vote-journal audits run after the ordering loop (audit_client, audit_wal, audit_wal_ring with the
journal's record hash), the no-disk path's counters (nodisk_report), and the run's summary (stream_report, with
nearest_rank and the receipt latencies).
"""
import ctypes
import math
import os
import hashlib
import struct

from gpu_fixture_driver import U32, U64


def audit_client(gpu, scratch, store, expected, base, final, retain=0):
    """The observer's certificate ledger. `retain` (the range ring): only the last `retain` certificates are
    still held on the card and checked (their files overwritten by index % retain); the first of each phase
    in that tail starts its chain."""
    from cb_term_bridge_process_gpu import push

    result = gpu.alloc(40)
    checked = (U64 * 5)()
    raw = (ctypes.c_ubyte * 4096)()
    ledger = []
    previous = {1: base, 2: base}
    first = max(0, expected - retain) if retain else 0
    if first:
        previous = {1: -1, 2: -1}
    for index in range(first, expected):
        gpu.run('tc_term_stream_certificate', U32(index), scratch)
        gpu.read(raw, scratch, len(raw))
        size, stamp = struct.unpack_from('<IQ', raw)
        assert 32 < size <= len(raw) - 12 and stamp
        record = bytes(raw[12:12+size])
        path = store / f'certificate-{index % retain if retain else index:04}'
        path.write_bytes(record)
        if index == first:
            altered = bytearray(record)
            altered[124] ^= 1  # first signer's signature
            push(gpu, scratch, bytes(altered))
            gpu.run('tc_term_stream_recheck', scratch, U32(size), result)
            gpu.read(checked, result, ctypes.sizeof(checked))
            assert checked[0] == 0
        push(gpu, scratch, path.read_bytes())
        gpu.run('tc_term_stream_recheck', scratch, U32(size), result)
        gpu.read(checked, result, ctypes.sizeof(checked))
        valid, phase, position, signers, suffix = checked
        assert valid == 1 and phase in previous and position > previous[phase]
        previous[phase] = position
        ledger.append(dict(phase=phase, position=position, signers=signers, suffix_ranges=suffix,
                           verified_ns=stamp, sha256=hashlib.sha256(record).hexdigest(), file=path.name))
    gpu.run('tc_term_stream_certificate', U32(expected), scratch)
    gpu.read(raw, scratch, len(raw))
    assert struct.unpack_from('<I', raw)[0] == 0
    assert all(last == final for last in previous.values())
    out = dict(certificate_ledger=ledger, client_has_no_signing_keys=True)
    if retain:
        out['certificate_ledger_from'] = first
    return out


def nodisk_report(gpu, scratch, role, lag_seen, amnesiac):
    """TC_TERM_NODISK counters (docs/runtime.md)."""
    mode = (U64 * 5)()
    gpu.run('tc_term_nodisk_mode', scratch)
    gpu.read(mode, scratch, ctypes.sizeof(mode))
    report = dict(writer_lag_seen_by_loop_records=lag_seen,
                  mode=dict(reference_key_test=mode[1], test_build=mode[2], amnesia_test=mode[4]))
    if role < 4:
        vals = (U64 * 5)()
        gpu.run('tc_term_funded_nodisk_stats', scratch)
        gpu.read(vals, scratch, ctypes.sizeof(vals))
        report['bodies'] = dict(zip(('enabled', 'advanced', 'next_archive', 'posted', 'verified'), vals))
    shares = (U64 * 16)()
    gpu.run('tc_term_nodisk_share_stats', scratch)
    gpu.read(shares, scratch, ctypes.sizeof(shares))
    if role == 0:
        report['leader_shares'] = dict(retained=list(shares[0:4]), bad_signature=list(shares[4:8]),
                                       not_retained=list(shares[8:12]), last_retained_ns=list(shares[12:16]))
    if amnesiac:
        vals = (U64 * 10)()
        gpu.run('tc_term_nodisk_test_amnesia_stats', scratch)
        gpu.read(vals, scratch, ctypes.sizeof(vals))
        report['amnesia'] = dict(zip(('armed', 'fired', 'fresh_key', 'at_range', 'fired_ns', 'lost_locked',
                                      'lost_prepared', 'restored_prepared', 'first_prepare_after',
                                      'first_lock_after'), vals))
    return report


def audit_wal(gpu, scratch, read_vote, durable, final, require_bodies=False, amnesiac=False):
    from cb_term_bridge_process_gpu import push

    verify = gpu.alloc(32)
    checked = (U64 * 4)()
    gpu.run('tc_term_stream_replay', U32(0), scratch, U32(0), verify)
    altered = bytearray(read_vote(1))
    altered[-1] ^= 1
    push(gpu, scratch, bytes(altered))
    gpu.run('tc_term_stream_replay', U32(1), scratch, U32(len(altered)), verify)
    gpu.read(checked, verify, ctypes.sizeof(checked))
    assert checked[0] == 0
    if require_bodies:
        payload = read_vote(1)
        push(gpu, scratch, payload)
        gpu.run('tc_term_stream_replay', U32(3), scratch, U32(len(payload)), verify)
        gpu.read(checked, verify, ctypes.sizeof(checked))
        assert checked[0] == 1 and checked[1] == 0
    for sequence in range(1, durable + 1):
        payload = read_vote(sequence)
        push(gpu, scratch, payload)
        gpu.run('tc_term_stream_replay', U32(1), scratch, U32(len(payload)), verify)
        gpu.read(checked, verify, ctypes.sizeof(checked))
        if amnesiac and checked[0] != 1:
            # TEST (section 14 hazard): the replay refuses the record whose lock or prepared tip went back.
            return dict(wal_replayed=sequence - 1, wal_replay_refused_at=sequence, exact_cursor_and_tips=False)
        assert checked[0] == 1 and checked[1] == sequence
    gpu.run('tc_term_stream_replay', U32(2), scratch, U32(0), verify)
    gpu.read(checked, verify, ctypes.sizeof(checked))
    assert list(checked) == [1, durable, final, final]
    return dict(wal_replayed=durable, exact_cursor_and_tips=True)


JOURNAL_DOMAIN = b'amoeba/tensor/journal/v1'.ljust(32, b'\0')          # protocol/journal.cuh


JOURNAL_HEAD_DOMAIN = b'amoeba/tensor/journal-head/v1'.ljust(32, b'\0')


JOURNAL_HASH_DOMAIN = b'amoeba/tensor/journal-hash/v1'.ljust(32, b'\0')


def journal_record(record, sequence, validator):
    """One vote record's framing (protocol/journal.cuh read()): domain, validator, sequence, header digest,
    length and footer. Returns (previous hash, footer, genesis, market)."""
    if len(record) < 152 + 32 or record[:32] != JOURNAL_DOMAIN:
        raise RuntimeError(f'vote record {sequence} is not a journal record')
    who, market, seq, kind, length = struct.unpack_from('<IIQII', record, 64)
    if who != validator or seq != sequence or not kind or len(record) != 152 + length + 32:
        raise RuntimeError(f'vote record {sequence} names validator {who}, sequence {seq}, {len(record)} bytes')
    if hashlib.sha256(JOURNAL_HEAD_DOMAIN + record[:120]).digest() != record[120:152]:
        raise RuntimeError(f'vote record {sequence} has a damaged header')
    footer = hashlib.sha256(JOURNAL_HASH_DOMAIN + record[:152 + length]).digest()
    if footer != record[152 + length:]:
        raise RuntimeError(f'vote record {sequence} has a damaged body')
    return record[88:120], footer, record[32:64], market


def audit_wal_ring(gpu, scratch, read_vote, durable, final, votes, row, last_footer, role, require_bodies=False,
                   first_kept=None):
    """The range ring's vote-log audit. The file keeps the last 2R records (slot (seq-1) % 2R). While none was
    overwritten (durable <= 2R) the card replays the whole log as before (audit_wal). Beyond that the card's
    replay, which starts at the genesis, cannot run; the host checks the retained tail instead: every record's
    framing, header and footer digests, sequence and validator, the hash chain between consecutive records,
    one genesis and market, and that the last record is the card's stable cursor (its sequence is the card's
    stable sequence and its footer the acknowledgement the card took). Lost against the full replay: the
    semantic checks of the overwritten prefix (vote fields, monotonic prepared and locked tips, the final
    tips from the log alone); the completion test already required the card's own tips at the term's end.
    No disk on the path (TC_TERM_NODISK): `first_kept` is the first record the background writer's file holds after
    the last one it lacks (native_vote.retained_window: a record the card lapped before the writer copied it, the
    oldest retained one included, or one the disk failed); the tail check starts there, and the full replay runs only
    when the file holds every record from the first."""
    first_kept = first_kept or 1
    if durable <= votes.slots and first_kept == 1:
        return dict(audit_wal(gpu, scratch, read_vote, durable, final, require_bodies), wal_retained_from=1)
    if row[11] != durable or last_footer is None:
        raise RuntimeError(f'the card holds vote record {row[11]}, the host acknowledged {durable}')
    first = max(durable - votes.slots + 1, first_kept)
    if first > durable:
        # The disk failed the last record itself: nothing in the file to check against the card (reported, not fatal:
        # the vote file is audit material; the card's own tips were checked at completion).
        return dict(wal_replayed=0, wal_retained_from=first, wal_tail_checked=0, exact_cursor_and_tips=False,
                    tail_chain_and_stable_cursor=False, vote_file_incomplete=True)
    footer = identity = None
    for sequence in range(first, durable + 1):
        previous, mine, genesis, market = journal_record(read_vote(sequence), sequence, role)
        if footer is not None and previous != footer:
            raise RuntimeError(f'vote record {sequence} does not chain from record {sequence - 1}')
        if identity is not None and identity != (genesis, market):
            raise RuntimeError(f'vote record {sequence} names another genesis or market')
        footer, identity = mine, (genesis, market)
    if footer != last_footer:
        raise RuntimeError('the last retained vote record is not the one the card acknowledged')
    return dict(wal_replayed=0, wal_retained_from=first, wal_tail_checked=durable - first + 1,
                exact_cursor_and_tips=False, tail_chain_and_stable_cursor=True,
                vote_file_incomplete=first > max(1, durable - votes.slots + 1))


def nearest_rank(values, percentile):
    return sorted(values)[math.ceil(percentile * len(values) / 100) - 1]


def stream_report(results, roster, n, policy, interval):
    lead, client = results[0], results[4]
    if os.environ.get('TC_TERM_LIVE_RECEIPT_CLIENT') and 'live_receipts' not in client:
        raise RuntimeError('the configured keyless client returned no live receipt audit')
    funded = 'positions' in lead
    external = 'api_device' in lead
    ends = lead['positions'] if funded else [8 + 2*k for k in range(n+1)]
    stats = [r['stats'] for r in results]
    # The range ring (TC_TERM_RANGE_RING): `positions` holds only the term's first and last positions and the
    # receipts only the last ranges the ring still held (export_width), so the ranges the run used are the stats'
    # and the per-range samples are those of the retained ranges.
    ring = funded and os.environ.get('TC_TERM_RANGE_RING', '0') not in ('', '0') and len(ends) == 2
    if ring:
        n = stats[0][1]
    elif funded and os.environ.get('TC_TERM_ARRIVAL_CLOSE') == '1':
        n = len(ends) - 1  # stage B: the ranges the run used (closed early or full), not the schedule's
    clock_fit = None
    convert = int
    if roster[4]['uuid'] != roster[0]['uuid']:
        from cb_live_term_clocks import client_to_leader
        convert, clock_fit = client_to_leader(lead['gpu_clock_samples'], client['gpu_clock_samples'])
    flight_limit = lead.get('flight_limit', 8)
    assert 0 < flight_limit <= 11
    assert all(r.get('flight_limit', 8) == flight_limit for r in results)
    assert stats[0][1] == n and 0 < stats[0][10] <= min(n, flight_limit)
    if not interval and not external:
        assert stats[0][10] == min(n, flight_limit)
    assert all(r[2:5] == [n, n, n] for r in stats)
    assert all(r[5] == n and 0 < r[8] and 0 < r[9] for r in stats[:4])
    assert all(r[8] + r[9] == r[11] for r in stats[:4])
    assert not stats[4][8] and not stats[4][9] and not stats[4][11] and client['client_has_no_signing_keys']
    assert len(client['certificate_ledger']) == stats[4][6] + stats[4][7]
    assert all(r['wal_replayed'] == r['wal'] and r['exact_cursor_and_tips'] for r in results[:4])
    sent = sum(r[12] for r in stats) + lead.get('detached_bulk', {}).get('produced',0)
    if funded:
        assert all(r['positions'] == ends for r in results)
        assert all(r['coalesced_rx'] == lead['coalesced_rx'] for r in results[:4]) and not client['coalesced_rx']
        assert all(r['archive_workers'] == lead['archive_workers'] for r in results[:4]) and not client['archive_workers']
        assert all(r['async_wal'] == lead['async_wal'] for r in results[:4]) and not client['async_wal']
        assert [r['source_body_upload'] for r in results] == [not external, False, False, False, False]
        assert all([row['root'] for row in r['archives']] == [row['root'] for row in lead['archives']] for r in results[:4])
        if not ring:  # (ring: the progress words and the archive list are the retained ranges')
            assert all(r['body_progress'][0:2] == [n, n] for r in results[:4])
        assert client['archives'] == []
        assert not any(r['udp']['send_errors'] or r['udp']['recv_errors'] for r in results)
    else:
        assert sent == sum(r[13] for r in stats)
        assert sent == sum(r['udp']['sent'] for r in results) == sum(r['udp']['received'] for r in results)
    samples = []
    retained = min(len(lead['receipts']), len(client['receipts'])) // 3 if ring else n
    if ring:
        assert 0 < retained <= n
    for k in range(retained):
        start = lead['receipts'][3*k]
        prepare, commit = map(convert, client['receipts'][3*k+1:3*k+3])
        assert 0 < start <= prepare <= commit
        due = lead['offer_origin'] + k*interval if interval else None
        if due is not None:
            assert start >= due
        samples.append(dict(begin=None if ring else ends[k], end=None if ring else ends[k+1],
                            scheduled_ns=due, published_ns=start,
                            offer_lag_ms=round((start-due)/1e6, 4) if due is not None else None,
                            first_prepare_ns=prepare, first_commit_ns=commit,
                            publish_to_prepare_ms=round((prepare-start)/1e6, 4),
                            publish_to_commit_ms=round((commit-start)/1e6, 4),
                            prepare_to_commit_ms=round((commit-prepare)/1e6, 4)))
        if funded:
            formed_prepare, formed_commit = lead['quorum_times'][2*k:2*k+2]
            assert start <= formed_prepare <= formed_commit <= commit and formed_prepare <= prepare
            samples[-1].update(formed_prepare_ns=formed_prepare, formed_commit_ns=formed_commit,
                               publish_to_leader_prepare_ms=round((formed_prepare-start)/1e6, 4),
                               publish_to_leader_commit_ms=round((formed_commit-start)/1e6, 4))
    response = {}
    stages = ('prepare', 'commit', 'leader_prepare', 'leader_commit') if funded else ('prepare', 'commit')
    for phase in stages:
        values = [r[f'publish_to_{phase}_ms'] for r in samples]
        response[phase] = {f'p{p}_ms':nearest_rank(values, p) for p in (50,99)}
    gaps = [r['prepare_to_commit_ms'] for r in samples]
    response['prepare_to_commit'] = {f'p{p}_ms':nearest_rank(gaps, p) for p in (50,99)}
    if interval:
        lags = [r['offer_lag_ms'] for r in samples]
        response['offer_lag'] = {f'p{p}_ms':nearest_rank(lags, p) for p in (50,99)}
    report = dict(one_term=True, processes=5, physical_gpus=len(set(r['uuid'] for r in roster)),
                prepare_policy=policy, scheduled_range_period_ns=interval,
                durable_prepare_votes=[r[8] for r in stats[:4]],
                durable_commit_votes=[r[9] for r in stats[:4]],
                durable_prepare_widths=[{str(k):count for k,count in enumerate(r['durable_prepare_widths']) if count}
                                        for r in results[:4]],
                publish_boundary='first native outbound UDP ring record on leader GPU',
                verification_boundary='accepted checked certificate on independent client GPU context',
                ranges=n, synthetic_records=2*n, max_published_in_flight=stats[0][10], flight_limit=flight_limit, datagrams=sent,
                client_prepare_certificates=stats[4][6], client_commit_certificates=stats[4][7],
                replayed_vote_records=[r['wal_replayed'] for r in results[:4]], client_has_no_signing_keys=True,
                latency=response, samples=samples)
    if clock_fit:
        report['clock_calibration'] = clock_fit

    if funded:
        del report['synthetic_records']
        def spans(values):
            return {f'p{p}_ms': round(nearest_rank(values, p), 4) for p in (50, 99)}
        report['body_stages'] = []
        for r in results[:4]:
            stamps = r['body_stamps']
            report['body_stages'].append(dict(
                received_to_verified=spans([(stamps[4*k+2]-r['received_last_fragment_ns'][k])/1e6 for k in range(n)]),
                verified_to_durable=spans([(stamps[4*k+3]-stamps[4*k+2])/1e6 for k in range(n)]),
                durable_to_post_wal_prepare=spans([(r['post_wal_prepare_ns'][k]-stamps[4*k+3])/1e6 for k in range(n)])))
        report['bulk_first_to_initial_fanout'] = spans([(lead['initial_fanout_ns'][k]-lead['body_stamps'][4*k])/1e6 for k in range(n)])
        report['bulk_first_to_last_publish_including_retries'] = spans([(lead['body_stamps'][4*k+1]-lead['body_stamps'][4*k])/1e6 for k in range(n)])
        report['udp'] = [r['udp'] for r in results]
        if 'bridge_segment_tx' in lead:
            report['bridge_segment_tx'] = lead['bridge_segment_tx']
        if 'detached_bulk' in lead:
            child = lead['detached_bulk']
            report['detached_bulk'] = child
            report['leader_tx_rings'] = dict(ordinary=lead['udp']['sent'], bulk=child['produced'],
                                            total=lead['udp']['sent']+child['produced'])
        if any('multihost_bridge' in r for r in results[:4]):
            report['multihost_bridge'] = [r.get('multihost_bridge') for r in results[:4]]
        if 'detached_replies' in lead:
            report['detached_replies'] = lead['detached_replies']
            rings = report.setdefault('leader_tx_rings', dict(ordinary=lead['udp']['sent'], total=lead['udp']['sent']))
            rings['replies'] = lead['detached_replies']['produced']
            rings['total'] += rings['replies']
        if 'api_reply_repair' in lead:
            report['api_reply_repair'] = lead['api_reply_repair']
        if 'packed_body_fanout' in lead:
            report['packed_body_fanout'] = [r['packed_body_fanout'] for r in results[:4]]
        if external:
            report['api_ingress'] = lead['api_device']
        report.update(funded_requests=ends[-1]-ends[1], bootstrap_requests=ends[1], genesis=lead['funded_genesis'],
                      cooperative_tx=lead['cooperative_tx'], coalesced_rx=lead['coalesced_rx'], tx_budget=lead['tx_budget'],
                      archive_workers=lead['archive_workers'], archive_high_water=[r['archive_high_water'] for r in results[:4]],
                      prepared_archive_paths=lead.get('prepared_archive_paths', False),
                      async_wal=lead['async_wal'], leader_local_delivery=lead['local_delivery'],
                      pinned_wal=lead.get('pinned_wal', False),
                      fixed_genesis_committee=True,
                      body_received_verified_and_fsynced=True,
                      first_body_publication_ns=[lead['body_stamps'][4*k] for k in range(n)],
                      body_frames=[r['body_progress'][4] for r in results[:4]],
                      body_wants=[r['body_progress'][5] for r in results[:4]],
                      body_bytes_per_validator=sum(row['bytes'] for row in lead['archives']),
                      durable_body_acks=[r['body_progress'][1] for r in results[:4]])
    if any('live_cbx' in r for r in results):
        from cb_live_term_gpu import add_summary
        add_summary(report, results)
    if 'live_receipts' in client:
        receipts = client['live_receipts']
        if clock_fit:
            stamps = ('commit_ns', 'quorum_ns', 'membership_ns')
            receipts = dict(receipts, range_samples=[dict(row, **{k: convert(row[k]) for k in stamps})
                                                     for row in receipts['range_samples']])
        report['live_receipts'] = add_receipt_latency(report, receipts, lead.get('source_request_release_ns'))
        for validator in results[:4]:
            if 'live_cbx' in validator:
                final = validator['live_cbx']['ranges'][-1]
                assert (final['ordered'], final['executed'], final['node'], final['rolling_root']) == tuple(
                    client['live_receipts'][k] for k in ('terminal_ordered', 'terminal_applied', 'terminal_anchor',
                                                        'terminal_rolling_root'))
        if all(row.get('host_done_ns') for row in results):
            # All fixture processes share the host's monotonic clock. This
            # includes bootstrap and waits for every validator and the client.
            duration = max(row['host_done_ns'] for row in results) - lead['host_ready_ns']
            report['live_receipts']['all_endpoints_from_host_start_per_second'] = round(
                report['funded_requests'] * 1e9 / duration, 2)
    return report


def add_receipt_latency(report, receipts, released):
    """Measure covering membership on the leader's physical GPU clock."""
    ranges = report['samples']
    audit = receipts['range_samples']
    assert len(ranges) == len(audit) and report['client_has_no_signing_keys']
    publication, scheduled, submitted, after_commit, after_quorum = [], [], [], [], []
    previous = 0
    period = report['scheduled_range_period_ns']
    for k, (source, client) in enumerate(zip(ranges, audit, strict=True)):
        assert source['end'] == client['end'] and source['first_commit_ns'] == client['commit_ns']
        published, committed = source['published_ns'], client['commit_ns']
        certified, verified = client['quorum_ns'], client['membership_ns']
        assert published <= committed <= verified and certified <= verified and verified >= previous
        previous = verified
        if not k:
            continue
        width = source['end'] - source['begin']
        publication.extend([verified - published] * width)
        after_commit.extend([verified - committed] * width)
        after_quorum.extend([verified - certified] * width)
        if period:
            first = source['scheduled_ns'] - period
            scheduled.extend(verified - (first + i * period // width) for i in range(width))
        if released is not None:
            stamps = released[source['begin']:source['end']]
            assert len(stamps) == width and 0 < min(stamps) <= max(stamps) <= published
            submitted.extend(verified - stamp for stamp in stamps)

    def spans(values):
        return {f'p{p}_ms': round(nearest_rank(values, p) / 1e6, 4) for p in (50, 99)}

    assert len(publication) == report['funded_requests']
    rate = len(publication) * 1e9 / (previous - ranges[1]['published_ns'])
    measured = dict(receipts, funded_samples=len(publication), funded_verified_per_second=round(rate, 2),
                    publication_to_membership=spans(publication), commit_to_membership=spans(after_commit),
                    receipt_quorum_to_membership=spans(after_quorum))
    first_verified = audit[1]['membership_ns']
    covered_at_start = max(row['end'] for row in audit if row['membership_ns'] == first_verified)
    if previous > first_verified:
        measured['funded_verified_steady_per_second'] = round(
            (ranges[-1]['end'] - covered_at_start) * 1e9 / (previous - first_verified), 2)
    if scheduled:
        measured.update(scheduled_fixture_arrival_to_membership=spans(scheduled),
                        arrival_boundary='paced fixture arrival before range publication; original signed requests prestaged')
    if submitted:
        measured.update(gateway_release_to_membership=spans(submitted),
                        gateway_release_boundary='GPU releases original prestaged signed requests before publication')
    return measured
