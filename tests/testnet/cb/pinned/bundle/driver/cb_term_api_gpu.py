import tempfile
"""Real socket client integration for the fixed-corpus funded term fixture."""

import argparse
from contextlib import nullcontext
import ctypes
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess

from cb_term_funded_stream_gpu import manifest_rows
from collateral_vectors import Market, T, TICKS
from commitment_v2_model import domain, sha, tree_hash
from core_b_funded_body import requests_from_kept_body
from core_b_funded_oracle import AUTH_HEADER_BYTES, GRANT, Oracle, TRADE

REVOKE = 2  # protocol/auth.cuh request kind; replies carry its control result like a grant's
from gpu_fixture_driver import U32, U64


SAMPLE = struct.Struct('<QQQ32sQ3IBB2x3I4xQ')
EDGE_DENIAL = struct.Struct('<QQQ32sI')
EDGE_DENIALS = 'api-edge-denials.bin'
EDGE_BAD_SIGNATURE = 6


def edge_denials(path, first, total):
    raw = path.read_bytes()
    if len(raw) % EDGE_DENIAL.size:
        raise ValueError('partial edge denial record')
    seen = {}
    for ordinal, sent, received, identity, reason in EDGE_DENIAL.iter_unpack(raw):
        if ordinal in seen or not first <= ordinal < total or not 0 < sent <= received or reason != EDGE_BAD_SIGNATURE:
            raise ValueError(f'invalid edge denial at client ordinal {ordinal}')
        seen[ordinal] = sent, received, identity
    return seen


def check_edge_sample(sample, denial):
    sent, _, returned, identity, *result = sample
    if sent != denial[0] or returned or identity != bytes(32) or any(result):
        raise ValueError('edge denial also carries an ordinary API result')

REQUEST = struct.Struct('<4I')
OUTCOME = struct.Struct('<2I2B3IQ')
TRADE_BODY = struct.Struct('<4B5I3Q')
MERKLE_NODE_DOMAIN = domain('amoeba/tensor/merkle-node/v2')
ROLLING_LEAF_DOMAIN = domain('amoeba/tensor/rolling-leaf/v1')


def original_requests(corpus, row):
    body = (corpus / row['file']).read_bytes()
    if len(body) != row['bytes'] or hashlib.sha256(body).hexdigest() != row['sha256']:
        raise RuntimeError(f'API client corpus mismatch at position {row["begin"]}')
    requests = requests_from_kept_body(body)
    count = row['end'] - row['begin']
    if len(requests) != count or struct.unpack_from(f'<{count}I', body, 8 + 4 * count) != tuple(range(count)):
        raise RuntimeError(f'API client needs original signed order at position {row["begin"]}')
    return zip(struct.unpack_from(f'<{count}I', body, 8), requests, strict=True)


def manifest_digest(corpus):
    return hashlib.sha256((corpus / 'manifest.json').read_bytes()).digest()


class FullyFundedMarket(Market):
    """Independent matcher for a corpus already proved to cover every prefix."""

    def run(self, event, out):
        if event[0] == 'limit':
            self.limit(*event[1:], out)
            return 0
        return super().run(event, out)


def collateral_bound(corpus, manifest, rows):
    # Public arrival slots provide no source bodies. The inline oracle must
    # replay collateral against the actual committed orders in this case.
    if any(row['file'] is None for row in rows):
        return None
    bounds = [0] * len(manifest['collateral'])
    scale = manifest['terms'][2]
    for row in rows:
        for _, raw in original_requests(corpus, row):
            kind, = struct.unpack_from('<I', raw, 64)
            if kind == GRANT:
                continue
            if kind != TRADE:
                return None
            _, op, side, _, _, account, price, qty, *_ = TRADE_BODY.unpack_from(raw, AUTH_HEADER_BYTES)
            if op not in (1, 2) or side not in (0, 1) or price >= TICKS or account >= len(bounds) or (op == 1 and not qty):
                return None
            if op == 1:
                # Each submitted lot can debit at most its limit price at one
                # endpoint in the settlement interval. Sum all debits to cover
                # every executed prefix and the remaining resting reserve.
                bounds[account] += qty * scale * (price if side == 0 else T - price)
    return bounds if all(cash >= bound for cash, bound in zip(manifest['collateral'], bounds, strict=True)) else None


def append_rolling(frontier, leaf):
    level = 0
    while level < len(frontier) and frontier[level] is not None:
        leaf = sha(MERKLE_NODE_DOMAIN + frontier[level] + leaf)
        frontier[level] = None
        level += 1
    if level == len(frontier):
        frontier.append(leaf)
    else:
        frontier[level] = leaf


def rolling_root(frontier):
    tip = None
    for subtree in frontier:
        if subtree is not None:
            tip = subtree if tip is None else sha(MERKLE_NODE_DOMAIN + subtree + tip)
    return tip.hex()


def prepare_reference(corpus, destination, use_funded_bound=False, ranges=None, execution_reference=None):
    manifest = json.loads((corpus / 'manifest.json').read_text())
    oracle = Oracle(manifest['terms'], manifest['collateral'], fixture_arrivals=False)
    rows = [manifest['bootstrap'], *manifest['ranges'][:ranges]]
    if not 1 < len(rows) or (ranges is not None and len(rows) != ranges + 1):
        raise ValueError('reference must cover a positive prefix of funded ranges')
    bounds = collateral_bound(corpus, manifest, rows) if use_funded_bound else None
    if bounds is not None:
        current = oracle.market
        funded = FullyFundedMarket(current.k, current.vpt, current.lo, 0, current.capacity)
        funded.__dict__.update(current.__dict__)
        oracle.market = funded
    frontier, executed = [], []
    with destination.open('xb') as out:
        out.write(manifest_digest(corpus))
        index = 0
        for row in rows:
            receipts = []
            for _, raw in original_requests(corpus, row):
                receipt = oracle.apply(raw, index)
                out.write(OUTCOME.pack(*oracle.last_outcome))
                if execution_reference:
                    receipts.append(receipt)
                    append_rolling(frontier, sha(ROLLING_LEAF_DOMAIN + struct.pack('<QI', index, 0) + sha(raw) + receipt))
                index += 1
            if execution_reference:
                executed.append(dict(begin=row['begin'], end=row['end'], sha256=row['sha256'],
                                     receipt_root=tree_hash(receipts).hex(), rolling_root=rolling_root(frontier)))
    if execution_reference:
        with execution_reference.open('x') as out:
            json.dump(dict(genesis=manifest['genesis'], fills=oracle.fills, state_words=oracle.state_words(), rows=executed), out)
    print(json.dumps(dict(orders=index, independent_fills=oracle.fills, reference=str(destination), funded_bounds=bounds)), flush=True)


def api_timeline(samples, report, leader):
    from cb_live_term_clocks import gpu_to_host

    convert, width = gpu_to_host(leader['gpu_clock_samples'])
    samples.sort()
    points = {}
    api_stamps = leader.get('api_device_stamps')
    for percentile in (50, 99):
        elapsed, position, k, sent = samples[(len(samples) * percentile + 99) // 100 - 1]
        order = report['samples'][k]
        execution = leader['live_cbx']['ranges'][k]
        ready = leader['body_stamps'][4*k:4*k+4]
        stamps = dict(first_body_fragment_queued=ready[0], last_body_fragment_queued=ready[1],
                      leader_body_verified=ready[2], leader_body_durable=ready[3],
                      leader_proposal_published=order['published_ns'], leader_prepare_quorum=order['formed_prepare_ns'],
                      leader_order_quorum=order['formed_commit_ns'], execution_mailbox_ready=execution['accepted_ns'],
                      execution_request_copy_finished=execution['copied_ns'], execution_started=execution['start_ns'],
                      execution_finished=execution['finish_ns'])
        if api_stamps:
            ready, first, last = api_stamps[3*k:3*k+3]
            stamps.update(all_api_requests_received_for_range=ready, first_api_response_queued_for_range=first,
                          last_api_response_queued_for_range=last)
        since_submit = {key: round((convert(value)-sent)/1e6, 4) for key, value in stamps.items() if value}
        since_submit['api_response_received'] = round(elapsed/1e6, 4)
        points[f'p{percentile}'] = dict(position=position, range=k, since_api_submit_ms=since_submit)
    # Select the latency tail by the full client round trip, then attribute the
    # PREPARE interval for those same requests from the leader's GPU clock.
    tail_size = (len(samples) + 99) // 100
    tail = samples[-tail_size:]
    order = report['samples']
    prepare_total = sum(convert(order[k]['formed_prepare_ns']) - convert(order[k]['published_ns'])
                        for _, _, k, _ in tail)
    return dict(host_clock='CLOCK_MONOTONIC', gpu_sample_max_bracket_ns=width, milestones=points,
                slowest_one_percent=dict(requests=len(tail), publication_to_prepare_mean_ms=
                                         round(prepare_total / len(tail) / 1e6, 4)))


class ApiClient:
    def __init__(self, args, directory):
        self.args, self.directory = args, directory
        self.manifest, self.rows = manifest_rows(args, spares=False)  # the client's schedule, no stage B spares
        self.corpus = directory / 'api-requests.bin'
        self.samples = directory / 'api-samples.bin'
        self.summary = directory / 'api-summary.json'
        self.socket = None
        self.scratch = None
        self.scratch_samples = None

    def __enter__(self):
        # This file is read only by the external client. Validators receive the
        # signed bytes over UDP, with only fixed descriptors staged on the GPU.
        input_tmpfs = os.environ.get('TC_TERM_TEST_API_INPUT_TMPFS') == '1'
        if input_tmpfs or os.environ.get('TC_TERM_ARRIVAL_MIXED') == '1':
            self.scratch = tempfile.TemporaryDirectory(prefix='tensor-funded-client-',
                                                       dir='/dev/shm' if input_tmpfs else None)
            self.corpus = Path(self.scratch.name) / self.corpus.name
        if os.environ.get('TC_TERM_TEST_API_SAMPLES_TMPFS') == '1':
            self.scratch_samples = Path(tempfile.mkdtemp(prefix='tensor-fund-samples-', dir='/dev/shm'))
            self.samples = self.scratch_samples / self.samples.name
        try:
            with self.corpus.open('wb') as out:
                for index, row in enumerate(self.rows):
                    for at, (offset, request) in enumerate(original_requests(self.args.funded_corpus, row)):
                        out.write(REQUEST.pack(index, at, offset, len(request)))
                        out.write(request)
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 << 20)
            self.socket.bind(('127.0.0.1', 0))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        if self.socket is not None:
            self.socket.close()
        if self.scratch is not None:
            self.scratch.cleanup()
        if self.scratch_samples is not None:
            if self.samples.is_file():
                self.archive_samples()
                self.samples.unlink()
            self.samples.with_name(EDGE_DENIALS).unlink(missing_ok=True)
            self.scratch_samples.rmdir()

    def archive_samples(self):
        export = os.environ.get('TC_TERM_TEST_API_SAMPLE_EXPORT')
        archive_dir = Path(export) if export else self.directory
        if export:
            archive_dir.mkdir(parents=True, exist_ok=True)
        archive = archive_dir / 'api-samples.bin.gz' 
        pending = archive.with_suffix('.gz.incomplete')
        marker = archive.with_suffix('.gz.sha256')
        digest = hashlib.sha256()
        with self.samples.open('rb') as raw, pending.open('xb') as dest:
            with gzip.GzipFile(fileobj=dest, mode='wb', mtime=0, filename='', compresslevel=1) as zipped:
                for block in iter(lambda: raw.read(1048576), b''):
                    digest.update(block)
                    zipped.write(block)
            dest.flush()
            os.fsync(dest.fileno())
        verified = hashlib.sha256()
        with gzip.open(pending, 'rb') as zipped:
            for block in iter(lambda: zipped.read(1048576), b''):
                verified.update(block)
        if digest.digest() != verified.digest():
            raise RuntimeError(f'bench sample archive differs from {self.samples}')
        pending.replace(archive)
        edge = self.samples.with_name(EDGE_DENIALS)
        if edge.exists() and edge.parent != archive_dir:
            with (archive_dir / EDGE_DENIALS).open('xb') as published:
                published.write(edge.read_bytes())
                published.flush()
                os.fsync(published.fileno())
        with marker.open('x') as checksum:
            checksum.write(f'{digest.hexdigest()}  api-samples.bin\n')
            checksum.flush()
            os.fsync(checksum.fileno())
        fd = os.open(archive_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @property
    def port(self):
        return self.socket.getsockname()[1]

    def start(self):
        leader = json.loads((self.directory / 'public-0.json').read_text())
        port = leader['body_port']
        fd = self.socket.fileno()
        command = [self.args.api_client.resolve(), str(fd), str(port), self.corpus, self.samples, self.summary,
                   str(self.args.api_rate), str(max(1, math.ceil(self.args.timeout)))]
        if self.args.api_retry_ms or self.args.api_wait_bootstrap:
            command.extend(map(str, (self.args.api_group, self.args.api_retry_ms, self.args.api_retries,
                                     int(self.args.api_wait_bootstrap))))
        elif self.args.api_group != 1:
            command.append(str(self.args.api_group))
        environment = os.environ.copy()
        if os.getenv('TC_TERM_EDGE_RELIABLE_DENIAL') == '1':
            environment['TC_TERM_EDGE_ACK_PORT'] = str(leader['repair_port'])
        else:
            environment.pop('TC_TERM_EDGE_ACK_PORT', None)
        return subprocess.Popen(command, pass_fds=(fd,), env=environment)

    def report_arrival(self, stream, leader):
        """The audit from the order actually agreed: every committed reply is compared with the
        independent FIFO/collateral replay of the agreed bodies (the leader's live audit wrote it to
        agreed-order.bin), matched by signed identity; each client request must hold exactly one
        position and no position may hold a request the client did not send."""
        observed = stream['live_execution']
        report = json.loads(self.summary.read_text())
        first, total = self.rows[0]['end'], self.rows[-1]['end']
        expected = total - first
        sidecar = self.samples.with_name(EDGE_DENIALS)
        denials = edge_denials(sidecar, first, total) if sidecar.exists() else None
        denied = len(denials) if denials is not None else 0
        if (('edge_denials' in report) != (denials is not None)
                or (denials is not None and report['edge_denials'] != denied)):
            raise RuntimeError('client summary and edge denial sidecar disagree')
        if (report['expected'] != expected or report['committed_responses'] + denied != expected or report['missing_responses']
                or report['malformed'] or report['send_errno'] or report['receive_errno']
                or report.get('reply_repair_errno') or report['bootstrap_responses'] != self.rows[0]['end']
                or report['position_chain_breaks']):
            raise RuntimeError(f'incomplete or invalid API run: {report}')
        if denials is not None:
            if report['submitted'] != expected:
                raise RuntimeError('edge denial run did not submit the full funded corpus')
            if os.environ.get('TC_TERM_ARRIVAL_AUDIT') != 'defer':
                raise RuntimeError('edge denial runs require the independent arrival archive audit')
            with self.samples.open('rb') as samples:
                for ordinal, denial in denials.items():
                    samples.seek(ordinal * SAMPLE.size)
                    check_edge_sample(SAMPLE.unpack(samples.read(SAMPLE.size)), denial)
        if os.environ.get('TC_TERM_ARRIVAL_AUDIT') == 'defer':
            return dict(report, agreed_order=True, audit_deferred=True, independent_outcomes=None,
                        independent_fills=None, positions_outside_client_order=None, fixed_corpus=False)
        total = self.rows[-1]['end']
        identities = []
        with self.corpus.open('rb') as requests:
            for _ in range(total):
                _, _, _, size = REQUEST.unpack(requests.read(REQUEST.size))
                identities.append(hashlib.sha256(requests.read(size)).digest())
        row = struct.Struct('<32sB' + OUTCOME.format[1:])
        agreed = (self.directory / 'agreed-order.bin').read_bytes()
        if len(agreed) != total * row.size:
            raise RuntimeError(f'the agreed order holds {len(agreed) // row.size} requests; {total} were sent')
        with self.samples.open('rb') as samples:
            data = samples.read()
        ends = [r['end'] for r in self.rows]
        where = None  # identity -> corpus index, built only if the agreed order leaves corpus order
        used = bytearray(total)
        reordered = fills = confirmed_trade = confirmed_cancel = 0
        timings = [] if 'gpu_clock_samples' in leader else None
        k = 0
        for position in range(total):
            identity, op, *truth = row.unpack_from(agreed, position * row.size)
            truth = tuple(truth)
            while position >= ends[k]:
                k += 1
            index = position
            if identities[index] != identity:
                if where is None:
                    where = {value: i for i, value in enumerate(identities)}
                index = where.get(identity)
                if index is None:
                    raise RuntimeError(f'agreed position {position + 1} holds a request no client sent')
                reordered += 1
            if used[index]:
                raise RuntimeError(f'request {index} is ordered twice (again at position {position + 1})')
            used[index] = 1
            sent, _, returned, digest, at, admission, kind, control, *outcome = SAMPLE.unpack_from(
                data, index * SAMPLE.size)
            actual = (kind, control, *outcome)
            if truth[0] == GRANT:
                actual, truth = actual[:2], truth[:2]
            if not 0 < sent <= returned or digest != identity or admission or at != position + 1 or actual != truth:
                raise RuntimeError(f'reply for request {index} differs from the replay of the agreed order at '
                                   f'position {position + 1}: {at=} {admission=} {actual=} expected={truth}')
            if timings is not None and k:
                timings.append((returned - sent, position + 1, k, sent))
            if kind == TRADE:
                fills += outcome[2]
                confirmed_trade += op == 1
                confirmed_cancel += op == 2
        if not all(used):
            raise RuntimeError('a client request holds no agreed position')
        if fills != observed['independent_fills'] or observed['validators'] != [0, 1, 2, 3]:
            raise RuntimeError('API response audit lacks four-validator FIFO and collateral evidence')
        if timings:
            try:
                report['clock_diagnostics'] = api_timeline(timings, stream, leader)
            except RuntimeError as exc:
                report['clock_diagnostics'] = dict(unavailable=str(exc))
        return dict(report, ordered_limit_responses=confirmed_trade, ordered_cancel_responses=confirmed_cancel,
                    independent_outcomes=total, independent_fills=fills, agreed_order=True,
                    positions_outside_client_order=reordered,
                    start='before the external client UDP syscall',
                    finish='external client receives the matching committed execution response over UDP',
                    fixed_corpus=False, signed_identity='SHA256 of the complete signed request bytes')

    def report(self, stream, leader):
        if os.environ.get('TC_TERM_ARRIVAL') == '1':
            return self.report_arrival(stream, leader)
        observed = stream['live_execution']
        report = json.loads(self.summary.read_text())
        expected = self.rows[-1]['end'] - self.rows[0]['end']
        if (report['expected'] != expected or report['submitted'] != expected or report['committed_responses'] != expected
                or report['missing_responses'] or report['malformed'] or report['send_errno'] or report['receive_errno']
                or report.get('retransmission_errno') or report.get('reply_repair_errno')
                or report['bootstrap_responses'] != self.rows[0]['end'] or report['position_chain_breaks']):
            raise RuntimeError(f'incomplete or invalid API run: {report}')
        if self.samples.stat().st_size != self.rows[-1]['end'] * SAMPLE.size:
            raise RuntimeError('API sample stream has wrong length')
        reference = self.args.api_reference
        if reference and reference.stat().st_size < 32 + self.rows[-1]['end'] * OUTCOME.size:
            raise RuntimeError('API oracle reference ends before the submitted stream')
        expected = reference.open('rb') if reference else nullcontext()
        oracle = None if reference else Oracle(self.manifest['terms'], self.manifest['collateral'], fixture_arrivals=False)
        # A corpus with refused requests carries each request's admission code
        # beside the reference (traffic/export_legacy.py --admission-model); without it every request is admitted.
        admission_path = reference.with_name('api-admission.bin') if reference else None
        admissions = admission_path.read_bytes() if admission_path and admission_path.exists() else None
        if admissions is not None and (admissions[:32] != manifest_digest(self.args.funded_corpus)
                                       or len(admissions) != 32 + self.rows[-1]['end']):
            raise RuntimeError('API admission reference belongs to another signed corpus')
        index = refused = funded_refused = revokes = 0
        confirmed_trade = confirmed_cancel = funded_grants = fills = 0
        timings = [] if 'gpu_clock_samples' in leader else None
        with self.corpus.open('rb') as requests, self.samples.open('rb') as samples, expected as cached:
            if cached and cached.read(32) != manifest_digest(self.args.funded_corpus):
                raise RuntimeError('API oracle reference belongs to another signed corpus')
            for k, row in enumerate(self.rows):
                for _ in range(row['end'] - row['begin']):
                    _, _, _, size = REQUEST.unpack(requests.read(REQUEST.size))
                    request = requests.read(size)
                    sent, _, returned, digest, position, admission, kind, control, *outcome = SAMPLE.unpack(samples.read(SAMPLE.size))
                    if cached:
                        truth = OUTCOME.unpack(cached.read(OUTCOME.size))
                    else:
                        oracle.apply(request, index)
                        truth = oracle.last_outcome
                    code = admissions[32 + index] if admissions is not None else 0
                    index += 1
                    actual = (kind, control, *outcome)
                    if truth[0] in (GRANT, REVOKE):
                        # The grant status is its control result. The result
                        # envelope's trade fields are inactive for controls.
                        actual, truth = actual[:2], truth[:2]
                    # A refused request takes no execution position: an applied one sits at its slot less the
                    # refusals before it; a refused one carries its code and nothing else (truth: all zero).
                    at = 0 if code else index - refused
                    if (not 0 < sent <= returned or digest != hashlib.sha256(request).digest() or admission != code
                            or position != at or actual != truth):
                        raise RuntimeError(f'API result differs from the independent oracle at request {index}: '
                                           f'{position=} {admission=} {actual=} expected={truth} '
                                           f'admission={code} position={at}')
                    if code:
                        refused += 1
                        funded_refused += bool(k)
                        continue
                    if timings is not None and k:
                        timings.append((returned - sent, position, k, sent))
                    if kind == TRADE:
                        fills += outcome[2]
                        confirmed_trade += request[AUTH_HEADER_BYTES + 1] == 1
                        confirmed_cancel += request[AUTH_HEADER_BYTES + 1] == 2
                    elif kind == REVOKE:
                        revokes += 1
                    elif k:
                        # A session grant during the run: its
                        # reply was checked above like any other.
                        funded_grants += 1
        if fills != observed['independent_fills'] or observed['validators'] != [0, 1, 2, 3]:
            raise RuntimeError('API response audit lacks four-validator FIFO and collateral evidence')
        if (not confirmed_trade or not confirmed_cancel or report['refused_responses'] != funded_refused
                or confirmed_trade + confirmed_cancel + funded_grants + revokes + funded_refused != report['expected']):
            raise RuntimeError('API confirmations must cover the full mixed order and cancel workload')
        if timings:
            try:
                report['clock_diagnostics'] = api_timeline(timings, stream, leader)
            except RuntimeError as exc:
                report['clock_diagnostics'] = dict(unavailable=str(exc))
        ingress = stream.get('api_ingress', {})
        if 'received_submission_datagrams' in ingress and 'submission_datagrams' in report:
            sent_packets = (report['submission_datagrams'] + report.get('retransmitted_datagrams', 0)
                            + report.get('input_gap_replays', 0) + report.get('terminal_witnesses', 0))
            report['packet_totals'] = dict(client_submitted=sent_packets,
                                          device_received=ingress['received_submission_datagrams'],
                                          device_queued_replies=ingress['queued_reply_datagrams'],
                                          client_received_replies=report['reply_datagrams'])
        syscall = 'sendmsg' if report.get('submission_gso_segments') else 'sendmmsg'
        return dict(report, ordered_limit_responses=confirmed_trade, ordered_cancel_responses=confirmed_cancel,
                    ordered_grant_responses=funded_grants, ordered_revoke_responses=revokes, independent_refusals=refused,
                    independent_outcomes=index, independent_fills=fills,
                    start=f'before the external client UDP {syscall} syscall',
                    finish='external client receives the matching committed execution response over UDP',
                    fixed_corpus=True, signed_identity='SHA256 of the complete signed request bytes')


def attach_outbox(source, sink):
    ranges_per_turn = int(os.environ.get('TC_TERM_API_RESPONSE_RANGES', '1'))
    if ranges_per_turn not in (1, 2, 4):
        raise ValueError('TC_TERM_API_RESPONSE_RANGES must be 1, 2 or 4')
    frame_budget = int(os.environ.get('TC_TERM_API_RESPONSE_FRAMES', '0'))
    if not 0 <= frame_budget < 1 << 32:
        raise ValueError('TC_TERM_API_RESPONSE_FRAMES must be an unsigned 32-bit count')
    rx_multiplier = os.environ.get('TC_TERM_API_RX_BUDGET_MULTIPLIER')
    if rx_multiplier is not None and rx_multiplier not in ('1', '2', '4'):
        raise ValueError('TC_TERM_API_RX_BUDGET_MULTIPLIER must be 1, 2 or 4')
    measure = source.alloc(8)
    count = U64()
    sink.run('tc_term_live_api_outbox_size', measure)
    source.read(ctypes.byref(count), measure, ctypes.sizeof(count))
    if not count.value:
        raise RuntimeError('the API result outbox is unavailable')
    shared = source.alloc(count.value)
    source.clear(shared, 0, count.value)
    sink.run('tc_term_live_api_outbox_attach', shared)
    source.run('tc_term_funded_api_outbox_attach', shared)
    if frame_budget:
        source.run('tc_term_funded_api_response_frame_budget', U32(frame_budget))
    elif ranges_per_turn != 1:
        source.run('tc_term_funded_api_response_budget', U32(ranges_per_turn))
    if rx_multiplier is not None:
        source.run('tc_term_funded_api_rx_budget', U32(int(rx_multiplier)))
    return shared


def outbox_complete(gpu, outbox, ranges):
    cursors = (U32 * 2)()
    gpu.read(cursors, outbox, struct.calcsize('<2I'))
    return tuple(cursors) == (ranges, ranges)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate an independent per-order outcome reference for the socket benchmark')
    parser.add_argument('corpus', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--funded-bound', action='store_true', help='prove complete collateral coverage before exact replay')
    parser.add_argument('--ranges', type=int, help='generate only this prefix of funded ranges')
    parser.add_argument('--execution-reference', type=Path, help='also save per-range receipt roots and final economic state')
    args = parser.parse_args()
    prepare_reference(args.corpus, args.reference, args.funded_bound, args.ranges, args.execution_reference)
