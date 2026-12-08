"""Opaque committed OUT records, indexed across terms. Only the source GPU can re-attest a record."""
import ctypes
from collections import deque
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import struct

from bridge_validators import parse_transfer_fact, sha, XFER_LINK

# A committed OUT record (core_b_bridge_sink.cuh): term genesis 32, position 8, the lane's old tip 32, then the fact F
# (TRANSFER_FACT_BYTES, 184; the shared-USDC spec, section 10: F took the former 8 zero bytes).
RECORD_BYTES = 256
FACT_AT = 72
COPY_ROWS = 64


def outgoing_limits(transfer):
    from bridge_validators import parse_group
    peers = parse_group(bytes.fromhex(transfer['group']))['peers']
    return {dest:int(lane['outSeq']) for (_,_,dest),lane in zip(peers,transfer['lanes'],strict=True)}


class Journal:
    """One database per source validator. A committed range and its lane index are one durable transaction."""

    def __init__(self, path):
        # Only verified GPU segments in this process establish positions for unpublished facts.
        self.positions = {}
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS record (
                    source BLOB NOT NULL, dest BLOB NOT NULL, seq BLOB NOT NULL, request BLOB NOT NULL,
                    node BLOB NOT NULL, data BLOB NOT NULL, published INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (source, dest, seq), UNIQUE (source, request)
                ) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS by_node ON record(node);
                CREATE INDEX IF NOT EXISTS pending ON record(source,dest,seq) WHERE published=0;
            ''')

    def connect(self):
        db = sqlite3.connect(self.path)
        db.execute('PRAGMA synchronous=FULL')
        return db

    def store(self, node, segment):
        if len(node) != 32 or not segment or len(segment) % RECORD_BYTES:
            raise ValueError('invalid transfer journal segment')
        last = 0
        verified = {}
        with self.connect() as db:
            for at in range(0, len(segment), RECORD_BYTES):
                record = segment[at:at+RECORD_BYTES]
                position = struct.unpack_from('<Q', record, 32)[0]
                if position <= last:
                    raise ValueError('invalid transfer journal position')
                last = position
                source, dest, _, _, _, _, seq, amount, after, rid, _ = parse_transfer_fact(record[FACT_AT:])
                if seq == 1 and any(record[40:72]):
                    raise ValueError('the first transfer must extend the zero lane tip')
                key = (source, dest, seq.to_bytes(8, 'big'))
                old = db.execute('SELECT node,data,published FROM record WHERE source=? AND dest=? AND seq=?', key).fetchone()
                if old is not None:
                    if old[:2] != (node, record):
                        raise ValueError('conflicting committed transfer journal record')
                    if not old[2]:
                        verified[key] = sha(node+record)
                    continue
                prev = db.execute('SELECT data FROM record WHERE source=? AND dest=? AND seq=?',
                                  (source, dest, (seq-1).to_bytes(8, 'big'))).fetchone()
                if seq == 1 and amount != after:
                    raise ValueError('invalid first transfer journal record')
                if prev:
                    prev = prev[0]
                    if (record[40:72] != sha(XFER_LINK + prev[40:]) or
                            int.from_bytes(prev[200:216], 'little') + amount != after):
                        raise ValueError('transfer journal prefix disagrees with the committed record')
                db.execute('INSERT INTO record(source,dest,seq,request,node,data) VALUES(?,?,?,?,?,?)', (*key, rid, node, record))
                verified[key] = sha(node+record)
        self.positions.update(verified)

    def positioned(self, source, dest, seq):
        key = (source, dest, seq.to_bytes(8, 'big'))
        with self.connect() as db:
            row = db.execute('SELECT node,data FROM record WHERE source=? AND dest=? AND seq=?', key).fetchone()
        if row and self.positions.get(key) == sha(row[0]+row[1]):
            return row[1]
        return b''

    def needs_positions(self, source, transfer):
        from bridge_validators import parse_group
        peers = parse_group(bytes.fromhex(transfer['group']))['peers']
        with self.connect() as db:
            for lane, (_, _, dest) in zip(transfer['lanes'], peers, strict=True):
                end = int(lane['outSeq']).to_bytes(8,'big')
                for seq,node,data in db.execute('SELECT seq,node,data FROM record WHERE source=? AND dest=? '
                                                'AND seq<=? AND published=0', (source,dest,end)):
                    if self.positions.get((source,dest,seq)) != sha(node+data):
                        return True
        return False

    def lane(self, source, dest, first, last, count=COPY_ROWS):
        with self.connect() as db:
            rows = db.execute('SELECT data FROM record WHERE source=? AND dest=? AND seq>=? AND seq<=? '
                              'ORDER BY seq LIMIT ?', (source, dest, first.to_bytes(8, 'big'),
                                                      last.to_bytes(8, 'big'), count)).fetchall()
        return b''.join(record for record, in rows)

    def covers(self, source, transfer):
        from bridge_validators import parse_group
        peers = parse_group(bytes.fromhex(transfer['group']))['peers']
        with self.connect() as db:
            for lane, (_, _, dest) in zip(transfer['lanes'], peers, strict=True):
                end = int(lane['outSeq'])
                if not end:
                    continue
                records = db.execute('SELECT data FROM record WHERE source=? AND dest=? AND seq<=? ORDER BY seq',
                                     (source, dest, end.to_bytes(8, 'big')))
                tip, total, seq = bytes(32), 0, 0
                for record, in records:
                    f = record[FACT_AT:]
                    seq += 1
                    total += struct.unpack_from('<Q',f,120)[0]
                    if (record[40:72]!=tip or f[32:64]!=source or f[64:96]!=dest or
                            struct.unpack_from('<Q',f,112)[0]!=seq or int.from_bytes(f[128:144],'little')!=total):
                        return False
                    tip = sha(XFER_LINK+tip+f)
                if seq!=end or total!=int(lane['outTo']) or tip.hex()!=lane['outTip']:
                    return False
        return True

    def mark_published(self, source, dest, seq):
        with self.connect() as db:
            db.execute('UPDATE record SET published=1 WHERE source=? AND dest=? AND seq=?',
                       (source, dest, seq.to_bytes(8,'big')))
        self.positions.pop((source,dest,seq.to_bytes(8,'big')), None)

    def pending(self, source):
        with self.connect() as db:
            rows = db.execute('SELECT dest,min(seq) FROM record WHERE source=? AND published=0 GROUP BY dest',
                              (source,)).fetchall()
        return [(dest, int.from_bytes(seq,'big')) for dest,seq in rows]

    def check_files(self, source, directory, key, limits):
        from bridge_validators import verify_signed_fact
        with self.connect() as db:
            for dest,seq,raw,published in db.execute('SELECT dest,seq,data,published FROM record WHERE source=?',
                                                    (source,)):
                number = int.from_bytes(seq,'big')
                if number > limits.get(dest,0):
                    continue  # outside this certified cut
                path = directory/f'xfer-{dest.hex()}-{number}.json'
                try:
                    item = json.loads(path.read_bytes())
                except FileNotFoundError:
                    exists = False
                else:
                    message = bytes.fromhex(item['message'])
                    verify_signed_fact(message+bytes.fromhex(item['signature']), key)
                    exists = True
                    if (message != raw[FACT_AT:] or item['seq'] != str(number) or item['sourceChain'] != source.hex() or
                            item['destChain'] != dest.hex() or item['key'] != key.hex() or
                            item['position'] != str(struct.unpack_from('<Q',raw,32)[0]) or
                            item['requestId'] != message[144:176].hex()):
                        raise ValueError(f'conflicting transfer evidence in {path.name}')
                if exists != bool(published):
                    db.execute('UPDATE record SET published=? WHERE source=? AND dest=? AND seq=?',
                               (int(exists),source,dest,seq))

    def missing_facts(self, source, directory, limits=None):
        with self.connect() as db:
            for dest,seq in db.execute('SELECT dest,seq FROM record WHERE source=? ORDER BY dest,seq', (source,)):
                number = int.from_bytes(seq, 'big')
                if limits is not None and number > limits.get(dest,0):
                    continue
                if not (directory / f'xfer-{dest.hex()}-{number}.json').exists():
                    yield dest, number


class JournalReader:
    """Drain immutable GPU segments on their own copy stream. Acknowledge only after the SQLite commit."""

    def __init__(self, board, allocate, device_address):
        self.board = board
        self.gpu = board.live.source
        self.sink = board.live.sink
        self.store = board.live.transfer_store
        self.stream = self.gpu.stream()
        self.output = self.gpu.alloc(COPY_ROWS*RECORD_BYTES)
        self.info = self.gpu.alloc(56)
        self.host = ctypes.c_void_p()
        allocate(ctypes.byref(self.host), 16, 2)
        self.count = ctypes.c_uint64.from_address(self.host.value)
        self.high_water = ctypes.c_uint64.from_address(self.host.value+8)
        self.count.value = self.high_water.value = 0
        address = ctypes.c_uint64()
        device_address(ctypes.byref(address), self.host, 0)
        self.sink.run('tc_live_sink_transfer_journal', address, ctypes.c_uint64(0), ctypes.c_uint32(0),
                      ctypes.c_uint32(0), self.output, self.info)
        self.acked = self.board_notice = 0
        self.replay_required = False
        self.replayed = 0
        self.error = None
        self.task = None
        self.executor = ThreadPoolExecutor(2, thread_name_prefix='transfer-journal')

    def read(self, ack, first, capacity):
        u32, u64 = ctypes.c_uint32, ctypes.c_uint64
        self.sink.launch_async(self.stream, 'tc_live_sink_transfer_journal', u64(0), u64(ack), u32(first),
                               u32(capacity), self.output, self.info)
        self.gpu.stream_sync(self.stream)
        header = (u64*7)()
        self.gpu.read(header, self.info, 56)
        if header[0]:
            self.replay_required = True
            raise ValueError('source journal requires certified archive replay')
        n = min(capacity, max(0, header[1]-first))
        data = (ctypes.c_ubyte*(n*RECORD_BYTES))()
        if n:
            self.gpu.read(data, self.output, len(data))
        return header[1], bytes(header)[24:56], bytes(data)

    def drain(self):
        self.gpu.api('cuCtxSetCurrent', ctypes.c_void_p)(self.gpu.context)
        while self.acked < self.count.value:
            n, node, data = self.read(0, 0, COPY_ROWS)
            if not n:
                raise RuntimeError('missing published transfer segment')
            buf = bytearray(data)
            for at in range(COPY_ROWS, n, COPY_ROWS):
                count, name, data = self.read(0, at, COPY_ROWS)
                if count != n or node != name:
                    raise RuntimeError('transfer segment changed during copy')
                buf.extend(data)
            self.store.store(node, bytes(buf))
            self.read(self.acked+1, 0, 0)
            self.acked += 1

    def advance(self, stream, retry):
        if self.task is not None:
            if not self.task.done():
                return
            try:
                self.task.result()
                self.error = None
            except (sqlite3.Error, OSError, ValueError, RuntimeError) as error:
                self.error = str(error)
            self.task = None
        if self.replay_required:
            water = self.high_water.value
            if water > self.replayed and (retry or self.error is None):
                self.task = self.executor.submit(self.repair, stream, water)
        elif self.count.value > self.acked:
            self.task = self.executor.submit(self.drain)

    def repair(self, stream, water):
        self.gpu.api('cuCtxSetCurrent', ctypes.c_void_p)(self.gpu.context)
        self.reconcile(stream)
        self.replayed = water

    def published(self):
        now = self.count.value
        if now == self.board_notice:
            return False
        self.board_notice = now
        return True

    def reconcile(self, stream=None):
        """Compare the durable lane index with the checked public bank, repairing missing ranges before rollover."""
        from transfer_replay import current_archives, replay_term
        live = self.board.live
        manifest = live.manifest
        opening = manifest['marketTransfer']
        n = len(opening['lanes'])
        raw = (ctypes.c_ubyte*(96+56*n))()
        device = self.gpu.alloc(len(raw))
        try:
            self.sink.launch_async(stream, 'tc_live_sink_transfer_cut', live.end_pairs, ctypes.c_uint32(n), device)
            self.gpu.stream_sync(stream)
            self.gpu.read(raw, device, len(raw))
        finally:
            self.gpu.free(device)
        raw = bytes(raw)
        ok, ordered, _, deprecated = struct.unpack_from('<4Q', raw)
        if not ok:
            raise ValueError('transfer journal pending: no verified public bank')
        current = dict(opening, lanes=[dict(l) for l in opening['lanes']])
        for i,lane in enumerate(current['lanes']):
            at = 96+56*i
            lane.update(outSeq=str(int.from_bytes(raw[at:at+8],'little')),
                        outTo=str(int.from_bytes(raw[at+8:at+24],'little')), outTip=raw[at+24:at+56].hex())
        source = bytes.fromhex(manifest['chain_id'])
        # A deleted file or a cold database needs the original execution position as well as its lane tip.
        limits = outgoing_limits(current)
        self.store.check_files(source, self.board.facts, self.board.bridge_public, limits)
        if self.store.needs_positions(source,opening):
            from transfer_replay import restore
            restore(live, self.store, manifest, live.verified_opening_proof, self.board.role)
        if not self.store.covers(source,current) or self.store.needs_positions(source,current):
            corpus = live.corpus_dir
            dirs = current_archives(corpus, manifest)
            target = (bytes.fromhex(manifest['genesis']), ordered, raw[32:64], raw[64:96])
            try:
                replay_term(live.sink_image,corpus,manifest,dirs,self.board.role,target,deprecated,self.store)
            finally:
                self.gpu.api('cuCtxSetCurrent', ctypes.c_void_p)(self.gpu.context)
            if not self.store.covers(source,current) or self.store.needs_positions(source,current):
                raise ValueError('transfer journal still differs from the verified public bank')
        return limits

    def finish(self):
        try:
            if self.task is not None:
                self.task.result()
                self.task = None
            if not self.replay_required:
                self.drain()
        except (sqlite3.Error, OSError, ValueError, RuntimeError) as error:
            self.error = str(error)
        return self.reconcile()


class FactRecovery:
    """Feed one lane proof in chunks on the execution stream so the source sink reads a public bank."""

    def __init__(self, reader, source):
        self.reader, self.source = reader, source
        self.gpu, self.sink = reader.gpu, reader.sink
        self.input = self.gpu.alloc(COPY_ROWS*RECORD_BYTES)
        self.output = self.gpu.alloc(16)
        from bridge_validators import parse_group
        peers = parse_group(bytes.fromhex(reader.board.live.manifest['marketTransfer']['group']))['peers']
        self.peers = {chain:i for i,(_,_,chain) in enumerate(peers)}
        self.jobs = {}
        self.limits = None
        self.lanes = deque()
        self.work = None
        self.revision = None
        self.ready = self.pending = False

    def advance(self, stream, retry):
        # Lane proof reads, copies and stream synchronization run off the order submission thread.
        advanced = False
        if self.work is not None:
            if not self.work.done():
                return False
            try:
                advanced = self.work.result()
                self.ready |= advanced or bool(self.lanes)
            except (sqlite3.Error, OSError, ValueError) as error:
                self.reader.error = str(error)
                self.pending = True
            self.work = None
        revision = (self.reader.acked, self.reader.replayed)
        if self.ready or self.revision != revision or (retry and self.pending):
            self.ready = False
            self.revision = revision
            self.work = self.reader.executor.submit(self.step, stream)
        return advanced

    def join(self):
        if self.work is not None:
            try:
                self.work.result()
            except (sqlite3.Error, OSError, ValueError) as error:
                self.reader.error = str(error)
            self.work = None

    def step(self, stream):
        self.gpu.api('cuCtxSetCurrent', ctypes.c_void_p)(self.gpu.context)
        store, board = self.reader.store, self.reader.board
        # Only records a certified checkpoint holds (BoardHost.covered): the others wait in their slots.
        pending = {dest:seq for dest,seq in store.pending(self.source)
                   if dest in self.peers and (self.limits is None or seq <= self.limits.get(dest,0))
                   and board.covered(store.lane(self.source, dest, seq, seq))}
        self.pending = bool(pending)
        for dest,seq in pending.items():
            if dest not in self.jobs:
                self.lanes.append(dest)
            if dest not in self.jobs or self.jobs[dest][0] != seq:
                self.jobs[dest] = (seq, seq, seq)
        # A missing preimage or an obsolete branch on one lane leaves the others available.
        for _ in range(len(self.lanes)):
            dest = self.lanes.popleft()
            first, current, target = self.jobs.pop(dest)
            if pending.get(dest) == first and self.arm(stream, dest, first, current, target):
                return True
        return False

    def arm(self, stream, dest, first, current, target):
        if current == first:
            # F omits the position. Use the record tied to a verified GPU range before reporting it on the board.
            data = self.reader.store.positioned(self.source, dest, first)
        else:
            data = self.reader.store.lane(self.source,dest,current,target) if current <= target else b''
        if current <= target and (not data or struct.unpack_from('<Q',data,184)[0] != current):
            return False
        count = len(data)//RECORD_BYTES
        if data:
            self.gpu.write(self.input, ctypes.c_char_p(data), len(data))
        u32 = ctypes.c_uint32
        self.sink.launch_async(stream, 'tc_live_sink_transfer_recover', u32(self.peers[dest]), u32(current==first),
                               self.input, u32(count), self.output)
        self.gpu.stream_sync(stream)
        status = (ctypes.c_uint64*2)()
        self.gpu.read(status, self.output, 16)
        if not status[0] and status[1]:
            self.jobs[dest] = (first, current+count, status[1])
            self.lanes.append(dest)
        return not status[0]
