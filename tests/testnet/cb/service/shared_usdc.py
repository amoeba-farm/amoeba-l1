"""Validator-mode public transfer relay. All signatures come from the validators or the wallet."""
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import re
import sqlite3
import struct
import threading
import time

from cryptography.exceptions import InvalidSignature
import bridge_validators as BV
import row_proofs as RP
import usdc_slim
import service_state as SS
from oracle import ARITHMETIC_OVERFLOW, TICKS, TOTAL_MAX
import range_book as RB


def hex32(value):
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('expected 32 lowercase hex bytes')
    return bytes.fromhex(value)


def slot(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError('expected a numeric u32 account')
    return value


def uint(value):
    if type(value) not in (str, int) or not re.fullmatch('0|[1-9][0-9]*', str(value)):
        raise ValueError('expected an unsigned decimal integer')
    return int(value)


ZERO_LANE = dict(outSeq='0', inSeq='0', outTo='0', inFrom='0', outTip='00'*32)


def transferable(book, account):
    free = book.free(account)
    if account == book.credit_owner:
        return 0
    if not book.short_d:
        return max(0, free)
    par = book.par.get(account, 0)
    if not 0 <= par <= free:
        raise ValueError('short-settlement par exceeds free collateral')
    return par + ((free-par)*(book.short_r-book.short_d)//book.short_r if book.short_r > book.short_d else 0)


class SharedUsdc:
    def __init__(self, bridge, path):
        self.bridge, self.hub, self.path = bridge, bridge.hub, path
        self.file = self.hub.root / 'shared-usdc.sqlite'
        self.group = self.raw = self.config = None
        self.lock = threading.Lock()
        self.scanned = set()
        self.archives = {}
        self.archived_terms = set()
        self.parents = {}
        self.last_cuts = {}
        self.missing_why = {}   # market key -> why the last cut left it out (balance's missingWhy)
        with self.db() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript("""
                CREATE TABLE IF NOT EXISTS term(chain BLOB, genesis BLOB, directory TEXT,
                    PRIMARY KEY(chain,genesis));
                CREATE TABLE IF NOT EXISTS closed_cut(chain BLOB PRIMARY KEY, data TEXT);
                CREATE TABLE IF NOT EXISTS archive(chain BLOB,genesis BLOB,range_number INTEGER,end_pos TEXT,node BLOB,
                    executed TEXT, PRIMARY KEY(chain,genesis,range_number));
                CREATE TABLE IF NOT EXISTS attempt(chain BLOB, genesis BLOB, position TEXT, frame BLOB,
                    rid BLOB, context BLOB, fact_hash BLOB, success INTEGER, request BLOB, row BLOB,
                    cert BLOB, path TEXT, PRIMARY KEY(chain,genesis,position));
                CREATE INDEX IF NOT EXISTS receipt ON attempt(chain,frame);
                CREATE INDEX IF NOT EXISTS original ON attempt(chain,context);
                CREATE INDEX IF NOT EXISTS credit ON attempt(chain,fact_hash);
                CREATE TABLE IF NOT EXISTS intent(chain BLOB, rid BLOB, request BLOB, refusal TEXT,
                    PRIMARY KEY(chain,rid));
                CREATE TABLE IF NOT EXISTS fact(src BLOB, dst BLOB, seq TEXT, rid BLOB, msg BLOB, pos TEXT,
                    PRIMARY KEY(src,dst,seq), UNIQUE(src,rid));
                CREATE TABLE IF NOT EXISTS withdrawal(chain BLOB, frame BLOB, request BLOB, destination TEXT,
                    wallet TEXT, PRIMARY KEY(chain,frame));
                CREATE TABLE IF NOT EXISTS evidence(src BLOB, dst BLOB, seq TEXT, role INTEGER,
                    msg BLOB, sig BLOB, pos TEXT, PRIMARY KEY(src,dst,seq,role));
            """)
            # The executed position an archived range ends at (verified_archive counts each range's rows from it); a
            # database from before it gains the column, its ranges' left NULL (the next range then counts from its own
            # first row).
            if 'executed' not in {r[1] for r in db.execute('PRAGMA table_info(archive)')}:
                db.execute('ALTER TABLE archive ADD COLUMN executed TEXT')

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.file)
        try:
            with db:
                yield db
        finally:
            db.close()

    def held(self):
        """The fleet's markets held out of the transfers (service.py --transfer-hold)."""
        return {h.upper() for c in self.hub.chains[:1] for h in (getattr(c.args, 'transfer_hold', None) or ())}

    def members(self):
        """The fleet's markets in the transfer registry: its peers once attached, before that every market not held. A
        market outside it (a next quarter's market added before an authenticated registry upgrade names it:
        docs/markets.md) runs on the base format, held (--transfer-hold), with the bridge's
        own deposits, withdrawals and 1:1 check, and takes no part in the shared balance."""
        if self.group:
            peers = {m for m, _, _ in self.group['peers']}
            return [c for c in self.hub.chains if c.market_id in peers]
        held = self.held()
        return [c for c in self.hub.chains if c.symbol not in held]

    def outside(self):
        """The fleet's markets the registry does not name."""
        inside = {c.market_id for c in self.members()}
        return [c for c in self.hub.chains if c.market_id not in inside]

    def joined(self):
        """The members that run on the transfer section: every member but one the registry names that has not
        activated yet (a market an upgraded registry added, before its own activation term end; tensor/docs/
        docs/markets.md). Such a market has never moved a transfer, so until then it keeps
        the bridge's own 1:1 check (backing's `activationPending`), like a market outside the registry."""
        return [c for c in self.members() if not self.activation_pending(c)]

    def activation_pending(self, chain):
        t = chain.term
        return (t is not None and not t.market.transfer and 'marketTransfer' not in t.manifest and
                self.previous_cut(chain) is None)

    def configure(self, chain, term, fixture_keys=None):
        """A bare flag may bootstrap the TEST registry only. Real fleets supply the approved binary."""
        if fixture_keys is not None and not self.path.exists():
            # Genesis is established before group activation. The previous quorum signs the v7 successor.
            chains = self.members()
            manifests = [c.root / 'terms/00001/genesis/manifest.json' for c in chains]
            while not self.hub.stop.is_set():
                try:
                    peers = [(c.market_id, len(m['collateral']), bytes.fromhex(m['genesis']))
                             for c, p in zip(chains, manifests) for m in [json.loads(p.read_bytes())]]
                    break
                except (FileNotFoundError, json.JSONDecodeError):
                    self.hub.stop.wait(.05)
            else:
                raise ValueError('service stopped during registry initialization')
            with self.lock:
                if not self.path.exists():
                    SS.durable_write(self.path, BV.transfer_group(BV.sha(b'FAKE Solana genesis'),
                        self.bridge.source.program(), self.bridge.source.mint(self.bridge.asset), fixture_keys,
                        chains[0].market_id, sorted(peers)))
        raw = self.path.read_bytes()
        g = BV.parse_group(raw)
        peers = {m: (n, cid) for m, n, cid in g['peers']}
        # Every market not held is in the registry, and the registry names only this fleet's markets (a held one may be
        # in it or not: a next quarter's market is outside it until an upgraded registry names it).
        fleet = {c.market_id for c in self.hub.chains}
        unheld = {c.market_id for c in self.hub.chains if c.symbol not in self.held()}
        if (peers.get(chain.market_id) != (len(term.manifest['collateral']), term.chain)
                or not unheld <= set(peers) <= fleet
                or g['program'] != self.bridge.source.program() or g['mint'] != self.bridge.source.mint(self.bridge.asset)
                or self.bridge.attesters() != ({k: 1 for k in g['keys']}, 3)
                or len(set(term.cert_weights)) != 1 or term.cert_weights[0] <= 0):
            raise ValueError('transfer registry differs from the funded fleet')
        if term.market.transfer and term.market.transfer['group'] != raw.hex():
            # An activated chain on the registry the approved one upgrades (only additions: section 2a of
            # docs/markets.md) runs this term on it; its end signs the upgrade.
            try:
                BV.group_upgrade(bytes.fromhex(term.market.transfer['group']), raw)
            except ValueError as error:
                raise ValueError(f'opening has another transfer registry: {error}') from None
        with self.lock:
            if self.raw and self.raw != raw:
                raise ValueError('transfer registry changed while attached')
            from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
            hot = [k.public_bytes(Encoding.Raw, PublicFormat.Raw) for k in term.cert_keys if k is not None]
            if len(set(hot)) != len(hot) or len(hot) < 3 or not all(BV.valid_receipt_key(k) for k in hot):
                raise ValueError('transfer receiver needs distinct canonical granted receipt keys')
            self.raw, self.group = raw, g

    def register(self, term):
        from transfer_replay import predecessor
        directory = term.directory
        genesis = term.genesis
        verified_parents = {}
        # Index the actual parent of each opening. A service started on an existing fleet can
        # serve the whole public ancestry even when it has never relayed on the older terms.
        with self.db() as db:
            while genesis not in self.parents:
                db.execute('INSERT OR IGNORE INTO term VALUES(?,?,?)', (term.chain, genesis, str(directory)))
                if genesis == term.chain:
                    break
                parent_hash, ordered, node, _ = predecessor((directory/'genesis/opening-proof.bin').read_bytes())
                child, genesis = genesis, parent_hash
                parents = sorted((p for p in directory.parent.iterdir() if p.name.isdigit()
                                  and int(p.name) < int(directory.name)), reverse=True)
                for parent in parents:
                    path = parent/'genesis/manifest.json'
                    if path.is_file() and json.loads(path.read_bytes())['genesis'] == genesis.hex():
                        directory = parent
                        verified_parents[child] = genesis, directory, ordered, node
                        break
                else:
                    raise ValueError('missing public term ancestry')
        self.parents.update(verified_parents)

    def capability(self):
        """The advertised group: the registry every activated member runs, once each of that registry's markets in the
        fleet runs it with its public archive read; kept across term changes. During a registry upgrade (tensor/docs/
        docs/markets.md) that is the running registry G until every market runs the approved
        G' (a market G' adds counts once it activated), then G'."""
        if not self.group:
            return self.config
        chains = self.joined()
        if not all(c.term and c.term.open and c.term.market.transfer and self.archives.get(c.term.genesis, (0,))[0] and
                   not getattr(c.term, 'archive_error', None) for c in chains):
            return self.config
        raw = self.running_registry({c.term.market.transfer['group'] for c in chains})
        if raw is None:
            return self.config
        registry = BV.parse_group(raw)
        fleet = {c.market_id for c in self.hub.chains}
        on_it = {c.market_id for c in chains if c.term.market.transfer['group'] == raw.hex()}
        if {m for m, _, _ in registry['peers']} & fleet <= on_it and (
                not self.config or self.config['group'] != raw.hex()):
            self.config = dict(version=1, group=raw.hex(), groupId=BV.sha(raw).hex(),
                               homeMarket=self.hub.chain(registry['home']).key)
        return self.config

    @staticmethod
    def running_registry(groups):
        """The registry the activated members' openings name (hex set): the one, or during a registry upgrade the
        running G that every other one (G') upgrades. A market G' adds activates on G' at its first term end after the
        restart, which can come long before an upgrading member's term end; until that member takes G' the fleet
        still runs G (its markets transfer on it), so G stays advertised, also after a restart, which keeps no
        advertised group (cards, 10 December 2026: sharedUsdc was empty for a whole card term). None when the
        registries are not one upgrade chain."""
        raws = sorted((bytes.fromhex(g) for g in groups), key=len)
        if len(raws) == 1:
            return raws[0]
        for base in raws:
            try:
                if all(r == base or BV.group_upgrade(base, r) for r in raws):
                    return base
            except ValueError:
                continue
        return None

    def record(self, db, term, request, reply, proof, certificate):
        """Archive a full frame only after its kept body, range certificate and receipt have all verified."""
        path = proof.get('path')
        if proof.get('batch'):
            batch, path = proof['batch'], []
            RP.multiproof_root(batch.leaves, batch.known, batch.nodes, proof['leaf'], path)
        parts = RP.encode_parts(reply['range'], reply['row'], proof['leaf'], proof['leaves'], proof['slot'],
                                proof['arrival'], proof['fill_records'], path)
        rid, kind = BV.request_id(request), struct.unpack_from('<I', request, 64)[0]
        context = request[104:136] if kind == 16 else rid
        digest = request[128:160] if request[:32] == BV.XFER_REQUEST else None
        row = reply['raw']
        db.execute('INSERT OR IGNORE INTO attempt VALUES(?,?,?,?,?,?,?,?,?,?,?,?)', (
                term.chain, term.genesis, str(reply['position']), BV.sha(request), rid, context, digest,
                int(row[42] == 0 or (row[42] == 2 and row[56:60] == bytes(4))), request, row,
                certificate, json.dumps([p.hex() for p in parts])))
        if kind == 9 and request[105] == 12:
            db.execute('INSERT INTO intent VALUES(?,?,?,NULL) ON CONFLICT(chain,rid) DO UPDATE SET '
                       'request=excluded.request,refusal=NULL', (term.chain, rid, request))

    def term_link(self, db, chain, genesis):
        row = db.execute('SELECT directory FROM term WHERE chain=? AND genesis=?', (chain, genesis)).fetchone()
        if not row:
            return None
        directory = Path(row[0]) / 'genesis'
        if usdc_slim.current() is not None:
            # /v1/l1/usdc/slim/...: no roots (usdc_slim.py: the full authority is ~180 MB of hex)
            chains = {c.hex() for (c,) in db.execute('SELECT DISTINCT chain FROM term')}
            if usdc_slim.current().account is not None:
                chains |= usdc_slim.known_chains(Path(self.hub.root) / 'markets')
            return usdc_slim.record(genesis, directory, chains)
        manifest = json.loads((directory/'manifest.json').read_bytes())
        return dict(term=str(manifest['term']), termGenesis=genesis.hex(), manifest=manifest,
                    openingProof=(directory/'opening-proof.bin').read_bytes().hex(),
                    authority=(directory/'authority.bin').read_bytes().hex())

    def row_proof(self, db, chain, row):
        genesis, _, request, raw, cert, path = row
        result = self.term_link(db, chain, genesis)
        if result is None:
            return None
        result.pop('manifest', None)
        result.update(request=request.hex(), row=raw.hex(), certificate=cert.hex(), path=json.loads(path))
        return result

    def proof(self, db, chain, frame):
        columns = 'genesis,context,request,row,cert,path'
        row = db.execute(f'SELECT {columns} FROM attempt WHERE chain=? AND frame=? '
                         'ORDER BY success DESC,length(position) DESC,position DESC LIMIT 1', (chain, frame)).fetchone()
        if row is None:
            return None
        _, context, request, raw, _, _ = row
        kind = struct.unpack_from('<I', request, 64)[0]
        final_piece = kind == 16 and struct.unpack_from('<Q', request, 88)[0] == 11
        if not final_piece and (kind not in RP.ROOT_SIGNED_KINDS or raw[44:48] != struct.pack('<I', 4)):
            return self.row_proof(db, chain, row)
        # The final piece proves the economic action. Bind each prior proof to the exact
        # original context, account and nonce; an archive gap leaves that proof pending.
        pieces = []
        for part in db.execute(f'SELECT {columns} FROM attempt WHERE chain=? AND context=? '
                               'ORDER BY length(position),position', (chain, context)):
            original, receipt = part[2:4]
            op = struct.unpack_from('<I', original, 64)[0]
            if original[68:76] != request[68:76] or original[80:88] != request[80:88]:
                continue
            if op in RP.ROOT_SIGNED_KINDS and receipt[44:48] == struct.pack('<I', 4):
                pieces = [part]
            elif pieces and op == 16 and struct.unpack_from('<Q', original, 88)[0] == len(pieces)-1:
                if len(pieces) == 12:
                    if final_piece and part != row:
                        continue
                    result = self.row_proof(db, chain, part)
                    result['backupProofs'] = [self.row_proof(db, chain, p) for p in pieces]
                    return result
                if receipt[44:48] == struct.pack('<I', 4):
                    pieces.append(part)
        return None if final_piece else self.row_proof(db, chain, row)

    def record_debit(self, message, position):
        src, dst, _, _, _, _, seq, _, _, rid, _ = BV.parse_transfer_fact(message)
        with self.db() as db:
            db.execute('INSERT OR IGNORE INTO fact VALUES(?,?,?,?,?,?)', (src, dst, str(seq), rid, message, str(position)))
            existing = db.execute('SELECT msg,pos FROM fact WHERE src=? AND dst=? AND seq=?',
                                  (src, dst, str(seq))).fetchone()
            if existing != (message, str(position)):
                raise ValueError('contradictory certified transfer fact')

    def discover(self):
        if not self.group:
            return
        peers = {m:(n, cid) for m, n, cid in self.group['peers']}
        for chain in self.hub.chains:
            for role, key in enumerate(self.group['keys']):
                for path in (chain.root/'bridge-facts'/f'v{role}').glob('xfer-*.json'):
                    if path in self.scanned:
                        continue
                    try:
                        record = json.loads(path.read_bytes())
                        msg, sig = bytes.fromhex(record['message']), bytes.fromhex(record['signature'])
                        src, dst, sm, dm, a, b, seq, _, _, rid, _ = BV.verify_signed_fact(msg+sig, key)
                        pos = str(uint(record['position']))
                        if (sm != chain.market_id or peers[sm][1] != src or peers[dm][1] != dst
                                or a >= peers[sm][0] or b >= peers[dm][0] or
                                path.name != f'xfer-{dst.hex()}-{seq}.json'):
                            continue
                    except (InvalidSignature, ValueError, KeyError, TypeError, OSError):
                        continue
                    with self.db() as db:
                        lane = (src, dst, str(seq))
                        db.execute('INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?,?,?)', (*lane, role, msg, sig, pos))
                        count = db.execute('SELECT count(*) FROM evidence WHERE src=? AND dst=? AND seq=? '
                                           'AND msg=? AND pos=?', (*lane, msg, pos)).fetchone()[0]
                        if count >= 3:
                            db.execute('INSERT OR IGNORE INTO fact VALUES(?,?,?,?,?,?)', (*lane, rid, msg, pos))
                    self.scanned.add(path)

    @staticmethod
    def verified_archive(chain, term, number, begin, parent, path, executed=None):
        """Bind even signature bytes to the QC's ordered body, then bind every economic result to its receipt root.

        Every archived applied row must verify (row_proofs.verify_row; a Worm VM v2 row with its TC/api-proof/v3
        manifest head, never skipped), and the range's whole receipt tree is rebuilt from them against the certified
        receiptRoot: each row's leaf in position order and, after an applied TICK at P whose tick placed n orders, its
        placements' receipts (positions P + 1 .. P + n, no rows of their own: row_proofs.placement_receipts). Positions
        count from the range's base, `executed` (the executed position the previous range ended at; the term's opening
        `executed` for range 0): each row takes the next one, a TICK 1 + n. With no base given (a caller that does not
        carry it past range 0), the rows only have to follow one another after the opening's."""
        import service
        from core_b_funded_body import requests_from_kept_body
        from transfer_replay import archive_range
        data = json.loads(path.read_bytes())
        payload = bytes.fromhex(data['certificate'])
        cert, why = service.verify_certificate(payload, chain.market_id, term.chain, term.genesis,
                                               term.cert_keys, term.cert_weights)
        if why or cert['range'] != number:
            raise ValueError('invalid archived certificate')
        body = bytes.fromhex(data['body'])
        _, _, end, node = archive_range(body, term.genesis, chain.market_id, begin, parent)
        if end != cert['position'] or node.hex() != cert['node']:
            raise ValueError('range body differs from the certified anchor')
        requests = requests_from_kept_body(body)
        parts = defaultdict(RP.Parts)
        for item in data['parts']:
            packet = bytes.fromhex(item)
            for section, index, part in RP.parse_any(packet) or ():
                if section == number:
                    parts[index].add(part, packet)
        root = bytes.fromhex(cert['receiptRoot'])
        opening = int(term.manifest.get('executed') or 0)
        at = executed if executed is not None else opening if number == 0 else None
        checked, leaves = [], []
        for entry in data['entries']:
            index = slot(entry['index'])
            if index >= len(requests):
                raise ValueError('archived index outside the range')
            if checked and index <= checked[-1][1]:
                raise ValueError('archived rows out of order')
            request, raw = requests[index], bytes.fromhex(entry['row'])
            proof = parts[index].proof()
            if not RP.verify_row(request, raw, proof, root)[0]:
                raise ValueError('invalid archived row')
            position = int.from_bytes(raw[32:40], 'little')
            if position != (at + 1 if at is not None else max(position, opening + 1)):
                raise ValueError('archived position outside its certificate')
            if proof['leaf'] != len(leaves):
                raise ValueError('incomplete receipt tree')
            leaves.append(RP.proven_leaf(request, raw, proof)[0])
            placed = RP.tick_placements(raw)
            leaves += RP.placement_receipts(position, placed, proof['arrival'], proof['slot'])
            at = position + placed
            checked.append((position, index, request, raw, proof))
        if any(proof['leaves'] != len(leaves) for *_, proof in checked) or RP.tree_hash(leaves) != root:
            raise ValueError('incomplete receipt tree')
        return checked, payload, cert

    @staticmethod
    def executed_after(checked, executed):
        """The executed position a verified range (verified_archive's rows) ends at: its last row's, plus the orders an
        applied TICK there placed (they rest inside its event); `executed` when it applied no row."""
        if not checked:
            return executed
        position, _, _, raw, _ = checked[-1]
        return position + RP.tick_placements(raw)

    def import_range(self, c, t, k, checked, payload, cert):
        import service
        entries = []
        with self.db() as db:
            for position, index, request, raw, proof in checked:
                reply = dict(range=k, row=index, position=position, admission=0, ms=int(time.time()*1000),
                             at=time.monotonic(), raw=raw, chain=service.chain_outcome(raw), certificate=cert)
                self.record(db, t, request, reply, proof, payload)
                entries.append((position, request, raw, proof, reply))
        live = c.term is t
        if live:
            c.on_certificate(payload)
        with self.hub.lock:
            live = live and c.term is t
            ready = []
            for position, request, raw, proof, reply in entries:
                if live and t.proven_positions.get(position) == raw[:32] and position <= t.market.position:
                    continue
                if live:
                    t.proven_positions[position] = raw[:32]
                    # The range's last leaf: its last row's, or, after a TICK at P, its last placement's (P + n).
                    placed = RP.tick_placements(raw)
                    if proof['leaf']+1+placed == proof['leaves']:
                        t.cut_position = max(getattr(t, 'cut_position', 0), position+placed)
                    if position > t.market.position:
                        pend = c.pending.get(raw[:32])
                        if pend is None and raw[41] == RP.WORM_TICK:
                            # A TICK whose reply this gateway (its operator) missed: the replay takes it as the ledger's
                            # stand-in for a leader row (positions P .. P + n), as leader_pending registers one.
                            pend = service.Pending(raw[:32], service.leader_row_record(raw[:32], RP.WORM_TICK,
                                                   c.market_id, placed), None, service.LEADER_ROW_WHAT[RP.WORM_TICK])
                            c.pending[pend.identity] = pend
                        elif pend is None:
                            pend = service.Pending(raw[:32], request, struct.unpack_from('<I', request, 72)[0], 'archived')
                            c.pending[pend.identity] = pend
                        if pend.reply is None:
                            pend.reply = reply
                        ready.append(pend)
            if live:
                c.commit(ready)

    def read_term_archive(self, c, t):
        if t.genesis not in self.archives:
            with self.db() as db:
                last = db.execute('SELECT range_number,end_pos,node,executed FROM archive WHERE chain=? AND genesis=? '
                                  'ORDER BY range_number DESC LIMIT 1', (t.chain, t.genesis)).fetchone()
            self.archives[t.genesis] = ((last[0]+1, int(last[1]), last[2], None if last[3] is None else int(last[3]))
                                        if last else (0, 0, t.genesis, int(t.manifest.get('executed') or 0)))
        k, begin, parent, executed = self.archives[t.genesis]
        archive = t.run_dir/'certified-rows'
        # Drain the contiguous prefix already on disk. A busy market can publish
        # faster than verification; its later arrivals belong to the next pass so
        # every other market's archives and bridge deposits are serviced.
        stop = k
        while (archive/f'{stop}.json').is_file():
            stop += 1
        while k < stop:
            path = archive/f'{k}.json'
            checked, payload, cert = self.verified_archive(c, t, k, begin, parent, path, executed)
            self.import_range(c, t, k, checked, payload, cert)
            begin, parent = cert['position'], bytes.fromhex(cert['node'])
            executed = self.executed_after(checked, executed)
            with self.db() as db:
                db.execute('INSERT OR IGNORE INTO archive(chain,genesis,range_number,end_pos,node,executed) '
                           'VALUES(?,?,?,?,?,?)', (t.chain, t.genesis, k, str(begin), parent,
                                                   None if executed is None else str(executed)))
            k += 1
            self.archives[t.genesis] = (k, begin, parent, executed)
        marker = archive/'incomplete.json'
        if marker.exists() and k <= json.loads(marker.read_bytes())['range']:
            raise ValueError('the validator reported incomplete public evidence')

    def read_archives(self):
        import service
        for c in self.hub.chains:
            t = c.term
            if not t or not t.open or not t.market.transfer:
                continue
            errors = []
            genesis = t.genesis
            while genesis in self.parents:
                genesis, directory, expected_end, expected_node = self.parents[genesis]
                if genesis in self.archived_terms:
                    continue
                try:
                    directory = Path(directory)
                    manifest = json.loads((directory/'genesis/manifest.json').read_bytes())
                    if 'marketTransfer' in manifest:
                        authority = (directory/'genesis/authority.bin').read_bytes()
                        with c.falcon_lock:
                            keys, weights = service.certificate_keys(authority, len(manifest['collateral']),
                                                                    genesis, c.shared_falcon())
                        previous = SimpleNamespace(chain=t.chain, genesis=genesis, manifest=manifest, run_dir=directory/'run',
                                                   cert_keys=keys, cert_weights=weights)
                        self.read_term_archive(c, previous)
                        _, ordered, node, _ = self.archives[genesis]
                        if (ordered, node) != (expected_end, expected_node):
                            raise ValueError('public archive has not reached the predecessor anchor')
                    self.archived_terms.add(genesis)
                except (ValueError, TypeError, KeyError, IndexError, OSError, struct.error) as error:
                    errors.append(f'{genesis.hex()}: {error}')
            try:
                self.read_term_archive(c, t)
            except (ValueError, TypeError, KeyError, IndexError, OSError, struct.error) as error:
                errors.append(str(error))
            note = ', '.join(errors) or None
            if note and getattr(t, 'archive_error', None) != note:
                c.log('transfer-archive-incomplete', term=t.number, reason=note)
            t.archive_error = note

    def withdrawal_position(self, chain, request):
        with self.db() as db:
            # Require the exact authorized full frame to have committed. A paired context alone
            # is insufficient; its last piece must have succeeded under that original ID.
            result = db.execute('SELECT context FROM attempt WHERE chain=? AND frame=?',
                                (chain, BV.sha(request))).fetchone()
            if result:
                rows = db.execute('SELECT position,row FROM attempt WHERE chain=? AND context=? AND success=1',
                                  (chain, result[0]))
                for position, raw in rows:
                    if raw[41:43] == bytes((9, 0)) and raw[60:68] == request[144:152]:
                        return int(position)
        return None

    def remember_withdrawal(self, chain, request, destination, wallet):
        with self.db() as db:
            db.execute('INSERT OR IGNORE INTO withdrawal VALUES(?,?,?,?,?)',
                       (chain, BV.sha(request), request, destination, wallet))

    def finish_withdrawals(self):
        from bridge import Refused
        for c in self.hub.chains:
            term = c.term
            if not term or not term.open:
                continue
            with self.db() as db:
                rows = db.execute('SELECT frame,request,destination,wallet FROM withdrawal WHERE chain=?',
                                  (term.chain,)).fetchall()
            for frame, request, destination, wallet in rows:
                position = self.withdrawal_position(term.chain, request)
                if position is None:
                    with self.db() as db:
                        recorded = db.execute('SELECT 1 FROM attempt WHERE chain=? AND frame=?',
                                              (term.chain, frame)).fetchone()
                    with self.hub.lock:
                        in_progress = frame in c.pending
                    if not recorded and not in_progress:
                        c._submit(int.from_bytes(request[72:76], 'little'), request, 'cash-out', wait=0)
                    continue
                try:
                    self.bridge.release_request(c, position, request, destination, wallet=wallet)
                except (Refused, ValueError, RuntimeError, OSError) as error:
                    c.log('withdraw-release-pending', position=position, reason=str(error))
                    continue
                with self.db() as db:
                    db.execute('DELETE FROM withdrawal WHERE chain=? AND frame=?', (term.chain, frame))

    def relay(self):
        self.read_archives()
        self.discover()
        self.finish_withdrawals()
        self.resume_sources()
        for dest in self.hub.chains:
            term = dest.term
            if not term or not term.open or not term.market.transfer:
                continue
            for sm, lane in term.market.lanes.items():
                if sm == dest.market_id:
                    continue
                seq = int(lane['inSeq']) + 1
                src = term.market.peers[sm][1]
                with self.db() as db:
                    rows = db.execute('SELECT role,msg,sig FROM evidence WHERE src=? AND dst=? AND seq=?',
                                      (src, term.chain, str(seq))).fetchall()
                votes = defaultdict(list)
                for role, msg, sig in rows:
                    directory = term.run_dir/'bridge'/f'v{role}'
                    if not directory.is_dir():
                        continue
                    stem = f'xfer-{src.hex()}-{seq}'
                    job = directory/(stem+'.json')
                    if not job.exists() or json.loads(job.read_bytes()).get('signedFact') != (msg+sig).hex():
                        BV.write_whole(job, dict(signedFact=(msg+sig).hex()), durable=True)
                    try:
                        result = json.loads((directory/('signed-'+stem+'.json')).read_bytes())
                        observation = BV.observation_of(msg, term.genesis)
                        key = term.cert_keys[role]
                        if (key is None or result.get('signer') != role or result.get('message') != observation.hex()
                                or result.get('termGenesis') != term.genesis.hex()):
                            continue
                        signature = bytes.fromhex(result['signature'])
                        key.verify(signature, observation)
                    except (OSError, KeyError, ValueError, InvalidSignature):
                        continue
                    votes[msg].append((role, signature))
                for msg, signatures in votes.items():
                    if len(signatures) >= 3:
                        _, dst, _, dm, _, account, _, amount, _, _, tag = BV.parse_transfer_fact(msg)
                        request = BV.transfer_request(dst, dm, account, sm, seq, amount, BV.sha(msg), sorted(signatures),
                                                      tag)
                        dest._submit(account, request, 'transfer-in', wait=0)
                        break

    def status(self, db, src, rid):
        intent = db.execute('SELECT request,refusal FROM intent WHERE chain=? AND rid=?', (src, rid)).fetchone()
        fact = db.execute('SELECT msg,pos FROM fact WHERE src=? AND rid=?', (src, rid)).fetchone()
        if not intent and not fact:
            return None
        sp = dp = seq = ps = pd = reason = None
        tag = 0
        state = 'submitted'
        if intent:
            request, reason = intent
            debit = BV.parse_transfer_out(request)
            dst, a, b, amount, tag = (debit[k] for k in ('dest_chain', 'account', 'dest_account', 'amount', 'tag'))
            result = db.execute('SELECT frame,position,row FROM attempt WHERE chain=? AND context=? '
                                'ORDER BY length(position) DESC,position DESC LIMIT 1', (src, rid)).fetchone()
            if result:
                frame, ps, row = result
                sp = self.proof(db, src, frame)
                if row[42] == 0:
                    state, reason = 'debited', None
                elif row[42] == 1:
                    state, reason = 'refused', str(row[43])
                else:
                    ps = None  # a paired context opened but its economic debit is still pending
            elif reason:
                state = 'refused'
        if fact:
            msg, ps = fact
            _, dst, _, _, a, b, seq, amount, _, _, tag = BV.parse_transfer_fact(msg)
            if sp and (int.from_bytes(bytes.fromhex(sp['row'])[32:40], 'little') != int(ps)
                       or int.from_bytes(bytes.fromhex(sp['row'])[60:68], 'little') != amount):
                sp = None
            state, reason = 'attesting', None
            credit = db.execute('SELECT frame,position,row FROM attempt WHERE chain=? AND fact_hash=? '
                                'ORDER BY success DESC,length(position) DESC,position DESC LIMIT 1',
                                (dst, BV.sha(msg))).fetchone()
            if credit:
                frame, position, row = credit
                proof = self.proof(db, dst, frame)
                fields = BV.parse_transfer_request(bytes.fromhex(proof['request']))
                if (fields[:6] == (dst, int.from_bytes(msg[100:104], 'little'), b, int.from_bytes(msg[96:100], 'little'),
                                   seq, amount) and fields[8] == tag and row[42] == 0 and int.from_bytes(row[60:68], 'little') == amount):
                    dp, pd = proof, position
                    state = 'credited' if sp else 'debited'
                    reason = None if sp else 'source proof pending'
                else:
                    state, reason = 'debited', str(row[43])
        # destAccount: the requested slot; an opening transfer (openTag nonzero) may credit a later one, which
        # free-account?root= names (the keyless slot bound to the tag).
        return dict(sourceChain=src.hex(), requestId=rid.hex(), destChain=dst.hex(), sourceAccount=a, destAccount=b,
                    openTag=str(tag), amount=str(amount), seq=str(seq) if seq else None, sourcePosition=ps, destPosition=pd, state=state,
                    reason=reason, fact=fact[0].hex() if fact else None, sourceProof=sp, destProof=dp)

    def resume_sources(self):
        for c in self.hub.chains:
            t = c.term
            if not t or not t.open or not t.market.transfer:
                continue
            with self.db() as db:
                pending = db.execute('SELECT request FROM intent AS i WHERE chain=? AND refusal IS NULL '
                    'AND NOT EXISTS (SELECT 1 FROM attempt a WHERE a.chain=i.chain AND a.context=i.rid) '
                    'AND NOT EXISTS (SELECT 1 FROM fact f WHERE f.src=i.chain AND f.rid=i.rid)', (t.chain,)).fetchall()
            for request, in pending:
                frame = BV.sha(request)
                with self.hub.lock:
                    if frame in c.pending:
                        continue
                self.submit_source(c, request, 0)

    def submit_source(self, c, request, wait):
        a = BV.parse_transfer_out(request)['account']
        c._submit(a, request, 'transfer-out', **({'wait':wait} if wait is not None else {}))

    def admission_refusal(self, request, admission):
        # A nonce gap may become admissible. An ambiguous replay needs its original receipt.
        if admission not in (2, 3, 4, 5, 6, 19) or len(request) < 170 or request[:32] != BV.AUTH_DOMAIN:
            return
        if struct.unpack_from('<I', request, 64)[0] != BV.CASH_KIND:
            return
        with self.db() as db:
            if request[105] == 12:
                db.execute('UPDATE intent SET refusal=? WHERE chain=? AND rid=? AND request=?',
                           (str(admission), request[32:64], BV.request_id(request), request))
            elif request[105] == 9:
                db.execute('DELETE FROM withdrawal WHERE chain=? AND frame=?', (request[32:64], BV.sha(request)))

    def remember_source(self, request):
        with self.db() as db:
            db.execute('INSERT INTO intent VALUES(?,?,?,NULL) ON CONFLICT(chain,rid) DO UPDATE SET '
                       'request=excluded.request,refusal=NULL WHERE intent.refusal IS NOT NULL AND '
                       'intent.request!=excluded.request', (request[32:64], BV.request_id(request), request))

    def hint(self, chain, request):
        debit = BV.parse_transfer_out(request)
        src, rid = debit['chain'], BV.request_id(request)
        with self.db() as db:
            previous = self.status(db, src, rid)
            if previous and previous['state']=='credited' and chain.market_id==debit['market'] and (
                    self.bridge.chain_id(chain)==src):
                return 200, previous
        term = chain.term
        if not term or not term.open:
            return 503, dict(error='source between terms', code='unavailable')
        if debit['market'] != chain.market_id or term.chain != src:
            raise ValueError('signed debit names a different source')
        self.remember_source(request)
        with self.db() as db:
            status = self.status(db, src, rid)
        if status['state'] == 'submitted' and status['sourceProof'] is None:
            self.submit_source(chain, request, None)
        with self.db() as db:
            status = self.status(db, src, rid)
        return {'credited':200, 'refused':409}.get(status['state'], 202), status

    @staticmethod
    def authority_index(chain):
        term = chain.term
        if not hasattr(term, 'shared_authorities'):
            by_root, by_recipient = defaultdict(list), defaultdict(list)
            for account in range(len(term.market.book.rows)):
                key = chain.root_key(account)
                if key:
                    by_root[BV.sha(key)].append(account)
                # A slot an opening deposit funded is its key's recipient's before its OPEN: its credit is read by it
                # (Bridge.recipient_of), and its counters have an owner in the cut (`cut`).
                if key or account in chain.funding:
                    who = chain.bridge_recipient(account)
                    if who is not None:
                        by_recipient[who].append(account)
            term.shared_authorities = by_root, by_recipient
        return term.shared_authorities

    @staticmethod
    def unready(chain):
        """Why this market's cut is not current (balance's missingWhy), None when it is."""
        t = chain.term
        if not (t and t.open):
            return 'no open term'
        if not t.market.transfer:
            return 'the term has no transfer section'
        for name in ('mismatches', 'foreign', 'dropped'):
            if getattr(t, name, None):
                return f'replay {name}: {getattr(t, name)!r}'[:200]
        if getattr(t, 'archive_error', None):
            return f'archive: {t.archive_error}'[:200]
        if t.certs.get(t.applied_range) is None:
            return f'no certificate for applied range {t.applied_range}'
        if getattr(t, 'cut_position', None) != t.market.position:
            return f'cut position {getattr(t, "cut_position", None)} != replay position {t.market.position}'
        return None

    @staticmethod
    def snapshot(chain):
        t = chain.term
        if not (t and t.open and t.market.transfer and not (t.mismatches or t.foreign or t.dropped or getattr(t, 'archive_error', None))):
            return None
        cert = t.certs.get(t.applied_range)
        if cert is None or getattr(t, 'cut_position', None) != t.market.position:
            return None
        return dict(chainId=t.chain.hex(), termGenesis=t.genesis.hex(), position=str(t.market.position),
                    stateRoot=cert['stateRoot'])

    def retain_cut(self, chain):
        cuts, _ = self.cut()
        cut = cuts.get(chain.market_id)
        if cut and self.snapshot(chain):
            stored = dict(cut, recipients={who.hex():a for who, a in cut['recipients'].items()})
            with self.db() as db:
                db.execute('INSERT OR REPLACE INTO closed_cut VALUES(?,?)', (chain.term.chain, json.dumps(stored)))

    def previous_cut(self, chain):
        if chain.market_id in self.last_cuts:
            return self.last_cuts[chain.market_id]
        if not self.group:
            return None
        cid = next(cid for m, _, cid in self.group['peers'] if m == chain.market_id)
        with self.db() as db:
            row = db.execute('SELECT data FROM closed_cut WHERE chain=?', (cid,)).fetchone()
        if row:
            cut = json.loads(row[0])
            cut['lanes'] = {int(k):v for k, v in cut['lanes'].items()}
            cut['counters'] = {int(k):v for k, v in cut['counters'].items()}
            cut['recipients'] = {bytes.fromhex(k):v for k, v in cut['recipients'].items()}
            self.last_cuts[chain.market_id] = cut
            return cut

    def cut(self):
        """Called under hub.lock. Copy all mutable state before any Solana RPC."""
        from bridge import credit_off_vault
        cuts, missing = {}, []
        self.missing_why = {}
        for c in self.joined():
            snap = self.snapshot(c)
            if not snap:
                missing.append(c.key)
                self.missing_why[c.key] = self.unready(c) or 'no snapshot'
                previous = self.previous_cut(c)
                if previous:
                    cuts[c.market_id] = previous
                continue
            market = c.term.market
            book = market.book
            _, recipients = self.authority_index(c)
            # Each slot's USDC (received, sent): a futures row's, a spot market's quote side (service_spot.py).
            counters = {a: n for a in range(len(book.rows)) for n in [market.counters(a)] if n[0] or n[1]}
            # Include unused keyed recipients so pending deposits are represented as lag. A recipient that names
            # several slots (one root key opened on two slots) leaves those slots out of the cut; the market is left
            # out only when such a slot moved cash (its received/sent counters), which the cut must account for.
            # Before, any such pair left the whole market out of every wallet's balance.
            addresses = {who:slots[0] for who, slots in recipients.items() if len(slots) == 1}
            unaccounted = counters.keys() - set(addresses.values())
            if unaccounted:
                missing.append(c.key)
                self.missing_why[c.key] = f'cash counters without a single recipient: slots {sorted(unaccounted)[:8]}'
            cuts[c.market_id] = dict(snapshot=snap, lanes={m:dict(l) for m, l in market.lanes.items()},
                                      total=market.total('USDC'), oracle=book.oracle_in-book.oracle_out,
                                      off=credit_off_vault(c),
                                      allocation=c.allocation_total, counters=counters, recipients=addresses,
                                      symbol=c.symbol, key=c.key)
        self.last_cuts.update(cuts)
        return cuts, missing

    def lanes(self, cuts, missing, owned=(), tags=()):
        """The cut's lanes. A wallet's in-flight debits: from a slot it owns (`owned`) to a slot it owns, or an opening
        transfer naming one of its keys (open tag in `tags`, funding_tag of its root hashes)."""
        lanes, flight, wallet_flight, ok = [], 0, 0, True
        with self.db() as db:
            for sm, s in cuts.items():
                src = hex32(s['snapshot']['chainId'])
                for dm, d in cuts.items():
                    if sm == dm:
                        continue
                    dst = hex32(d['snapshot']['chainId'])
                    # A lane the source's or destination's registry does not hold yet (an upgrade's new peer, before
                    # that market's term end takes the upgraded registry) has moved nothing.
                    out, inc = s['lanes'].get(dm, ZERO_LANE), d['lanes'].get(sm, ZERO_LANE)
                    os, ot = int(out['outSeq']), int(out['outTo'])
                    ins, it = int(inc['inSeq']), int(inc['inFrom'])
                    flight += ot-it
                    lanes.append(dict(sourceChain=src.hex(), destChain=dst.hex(), outSeq=str(os), outTo=str(ot),
                                      inSeq=str(ins), inFrom=str(it), inFlight=str(ot-it)))
                    ok &= 0 <= ins <= os and 0 <= it <= ot
                    if ins > os:
                        debit = db.execute('SELECT pos FROM fact WHERE src=? AND dst=? AND seq=?',
                                           (src, dst, str(ins))).fetchone()
                        if debit and int(debit[0]) > int(s['snapshot']['position']):
                            missing.append(s['key'])  # this source cut predates an authenticated debit
                    total, tip, count = 0, bytes(32), 0
                    if ins == 0 and it:
                        ok = False
                    for msg, in db.execute('SELECT msg FROM fact WHERE src=? AND dst=? ORDER BY length(seq),seq',
                                           (src, dst)):
                        _, _, _, _, a, b, seq, amount, after, _, tag = BV.parse_transfer_fact(msg)
                        if seq > os:
                            break
                        if seq != count+1:
                            break  # source prefix still being recovered
                        count = seq
                        total += amount
                        ok &= total == after
                        tip = BV.sha(BV.XFER_LINK+tip+msg)
                        if seq == ins:
                            ok &= total == it
                        elif seq > ins and (sm, a) in owned and ((dm, b) in owned or (tag and tag in tags)):
                            wallet_flight += amount
                    if count != os:
                        missing.append(s['key'])
                    else:
                        ok &= total == ot and tip.hex() == out['outTip']
        return lanes, flight, wallet_flight, ok

    def backing(self, refresh=True):
        with self.hub.lock:
            cuts, missing = self.cut()
        lanes, flight, _, ok = self.lanes(cuts, missing)
        markets = {}
        tin = tout = held = expected = vault = 0
        try:
            solana = self.bridge.source.backing(self.bridge.asset)
            ok &= solana['vault'] == solana['depositedTotal']-solana['releasedTotal'] == solana['ledgersOutstanding']
            solana['ledgersOutstandingDerived'] = not hasattr(self.bridge.source, 'locked')
        except (ValueError, RuntimeError, OSError):
            solana = None
            missing.append('solana')
        for s in cuts.values():
            inc = sum(int(l['inFrom']) for l in s['lanes'].values())
            out = sum(int(l['outTo']) for l in s['lanes'].values())
            rec = sum(r for r, _ in s['counters'].values())
            sent = sum(w for _, w in s['counters'].values())
            local = s['total'] + s['oracle'] - s['off']
            base = s['allocation'] + rec - sent
            over, dep, rel = [], 0, 0
            try:
                ledgers = self.bridge.source.ledgers(self.bridge.asset, list(s['recipients']))
                for who, a in s['recipients'].items():
                    deposits, releases = ledgers.get(who, (0, 0))
                    r, w = s['counters'].get(a, (0, 0))
                    if r > deposits or releases > w:
                        over.append(dict(account=a, received=r, deposited=deposits, sent=w, released=releases))
                    dep += deposits
                    rel += releases
            except (ValueError, RuntimeError, OSError):
                missing.append(s['key'])
            check = local == base+inc-out and not over
            ok &= check
            markets[s['symbol']] = dict(**s['snapshot'], totalCollateral=s['total'], notInVault=s['off'],
                inOracle=s['oracle'], allocation=s['allocation'], received=rec, sent=sent, solanaDeposited=dep,
                solanaReleased=rel, inboundLag=dep-rec, pendingReleases=sent-rel, accountsChecked=len(s['recipients']),
                accountsNotBacked=over[:20], accountsNotBackedCount=len(over), transferIn=str(inc), transferOut=str(out),
                ok=bool(check and s['key'] not in missing))
            tin += inc
            tout += out
            held += local
            expected += base
            vault += dep-rel
        if refresh and not ok:
            # Solana finalization or a peer commit may have advanced during the independent reads.
            with self.hub.lock:
                changed = any(self.snapshot(c) != cuts[c.market_id]['snapshot'] for c in self.members()
                              if c.market_id in cuts)
            if changed:
                return self.backing(refresh=False)
        for c in self.joined():
            if c.market_id not in cuts:
                markets[c.symbol] = dict(ok=False, status='incomplete', allocation=c.allocation_total)
        outside, pending = self.outside(), [c for c in self.members() if self.activation_pending(c)]
        if outside or pending:
            # Markets outside the registry, and those an upgraded registry names that have not activated yet: each its
            # own 1:1 check (bridge.ValidatorBridge.market_backing), as without shared USDC; their accounts' Solana
            # ledgers are part of the same vault. A market that joined shows neither mark.
            views, outside_vault, checks = self.bridge.market_backing(outside + pending)
            waiting = {c.symbol for c in pending}
            for symbol, view in views.items():
                markets[symbol] = dict(view, transferIn='0', transferOut='0',
                                       **({'activationPending': True} if symbol in waiting else {'outsideRegistry': True}))
            vault += outside_vault
            ok &= all(checks)
        status = 'incomplete' if missing else 'ok' if ok and held+flight == expected else 'mismatch'
        return {self.bridge.asset:dict(decimals=6, solana=solana, markets=markets, vaultForL1=vault, mode='validators',
            stuckReleases=self.bridge.stuck(), transferIn=str(tin), transferOut=str(tout), lanes=lanes,
            inFlight=str(flight), totalHeld=str(held), totalExpected=str(expected), status=status, ok=status=='ok',
            missing=sorted(set(missing)))}

    def balance(self, body):
        if body['groupId'] != self.config['groupId']:
            raise ValueError('unknown transfer group')
        if not isinstance(body['rootHashes'], list) or not isinstance(body['accounts'], list):
            raise ValueError('rootHashes and accounts must be arrays')
        roots = {hex32(r) for r in body['rootHashes']}
        for hint in body['accounts']:
            if not self.hub.chain(hint['market']):
                raise ValueError('unknown account market')
            slot(hint['account'])
        rows, owned = [], set()
        with self.hub.lock:
            cuts, missing = self.cut()
            for c in self.joined():
                if c.key in missing:
                    continue
                book = c.term.market.book
                by_root, recipients = self.authority_index(c)
                for root in sorted(roots):
                    for a in by_root.get(root, ()):
                        who = c.bridge_recipient(a)
                        if who is None or len(recipients[who]) != 1:
                            missing.append(c.key)
                            self.missing_why[c.key] = f'slot {a}: no single bridge recipient'
                            continue
                        owned.add((c.market_id, a))
                        rows.append(dict(**cuts[c.market_id]['snapshot'], market=c.key, marketId=c.market_id, account=a,
                            phase=('Open', 'Closed', 'Final')[book.phase], free=str(book.free(a)),
                            transferable=str(transferable(book, a)), rootHash=root.hex(), recipient=who.hex()))
        _, _, flight, ok = self.lanes(cuts, missing, owned, {BV.funding_tag(r) for r in roots})
        if not ok:
            missing.extend(c.key for c in self.members())
            for c in self.members():
                self.missing_why.setdefault(c.key, 'transfer lanes not consistent across the cut')
        why = {k: self.missing_why.get(k) for k in sorted(set(missing))}
        return dict(groupId=self.config['groupId'], complete=not missing, markets=rows, missing=sorted(set(missing)),
                    missingWhy=why,
                    available=None if missing else str(sum(int(r['transferable']) for r in rows)),
                    inFlight=None if missing else str(flight))

    def quote(self, c, body):
        a = slot(body['account'])
        side, price, qty = (uint(body[k]) for k in ('side', 'price', 'qty'))
        with self.hub.lock:
            snap = self.snapshot(c)
            if snap is None:
                return 503, dict(error='certified book unavailable', code='incomplete')
            book = c.term.market.book
            if a >= len(book.rows):
                raise ValueError('unknown account')
            free = projected = book.free(a)
            reason = None
            if side > 1 or price >= TICKS or not 0 < qty <= 0xffffffff:
                reason = 'invalid-order'
            elif getattr(c, 'spot', False):
                # A spot market (service_spot.py): a buy holds back q x cost(p) of USDC, a sell no USDC (its AMBA).
                projected = free - (qty * book.cost(price) if side == 0 else 0)
            elif book.phase:
                reason = 'market-closed'
            elif a == book.credit_owner and book.credit_limit:
                reason = 'credit-owner'
            elif isinstance(book, RB.RangeBook):
                lo, hi = uint(body.get('lo', 0)), uint(body.get('hi', TICKS - 1))
                pad = RB.range_pad(lo, hi)
                preview = {}
                why = (RB.BAD_RANGE if a == book.pool and pad else
                       book.limit(a, side, price, qty, None, (lo, hi), preview))
                projected = preview.get('projected', free)
                reason = {RB.BAD_RANGE: 'bad-range', RB.RANGE_BUSY: 'range-busy', RB.POOL_SHORT: 'pool-short',
                          ARITHMETIC_OVERFLOW: 'arithmetic-overflow'}.get(why)
                if reason is None and preview.get('dropped'):
                    reason = 'capacity'
                if reason is None and book.total + max(0, -projected) > TOTAL_MAX:
                    reason = 'collateral-capacity'
            else:
                _, rem, rests, row, projected = book.project_limit(a, side, price, qty)
                if any(not -(1 << 63) <= n < 1 << 63 for n in row[:2]):
                    reason = 'arithmetic-overflow'
                elif rem and not rests:
                    reason = 'capacity'
                elif book.total + max(0, -projected) > TOTAL_MAX:
                    reason = 'collateral-capacity'
            return 200, dict(**snap, free=str(free), requiredFree=str(max(0, free-projected)),
                            shortfall=str(max(0, -projected)), eligible=reason is None, reason=reason)
