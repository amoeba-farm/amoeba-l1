"""Cold materialization from retained native bodies using an isolated keyless sink.

The accepted successor proof supplies the predecessor's genesis, ordered end, node and
opening hash. Nothing enters the role's journal until the ordered bytes reach that
node and replay on the card reproduces the signed successor opening.
"""
import ctypes as c
import json
import os
from pathlib import Path
import struct
import tempfile

from bridge_validators import sha
from core_b_funded_body import kept_body, requests_from_kept_body
from gpu_fixture_driver import Gpu, U32, U64
from service_state import FALCON_PUBLIC, market_orders

RANGE_DOMAIN = b'amoeba/tensor/term-range/v1'.ljust(32, b'\0')


def predecessor(proof):
    at = 72 + 4*(FALCON_PUBLIC + 8)
    if len(proof) < at + 136:
        raise ValueError('transfer recovery needs the verified predecessor proof')
    return proof[8:40], struct.unpack_from('<Q', proof, at)[0], proof[at+8:at+40], proof[at+40:at+72]


def archive_range(data, genesis, market, begin, parent):
    if len(data) < 8:
        raise ValueError('truncated transfer body archive')
    kind, count = struct.unpack_from('<II', data)
    header = 8+8*count
    if kind != 2 or not count or header > len(data):
        raise ValueError('invalid transfer body archive')
    last = struct.unpack_from('<I', data, 8+4*(count-1))[0]
    if last < header or last+4 > len(data):
        raise ValueError('invalid final archived request offset')
    used = last+4+struct.unpack_from('<I', data, last)[0]
    if used > len(data) or any(data[used:]):
        raise ValueError('invalid transfer archive length or padding')
    # BODY_KEPT already holds records in stream order. Its second table holds the
    # origin batch's (uncommitted) slot labels, which need not be dense or begin at zero.
    native, root = kept_body(requests_from_kept_body(data[:used]))
    end = begin+count
    if not 0 <= begin < end < (1 << 64)-1:  # term_range_name's representable range
        raise ValueError('invalid retained range end')
    # core_b_term_stream_fixture.cuh: the funded stream extends term 1.
    node = sha(RANGE_DOMAIN+genesis+struct.pack('<IQQQ', market, 1, begin, end)+parent+bytes.fromhex(root))
    return native, count, end, node


class ReplaySink:
    def __init__(self, gpu, corpus, manifest, role, archives, empty, successor=None):
        from cb_live_term_gpu import economics_bytes, transfer_opening
        self.gpu = self.sink = gpu
        self.info = self.results = gpu.alloc(64)
        self.role = role
        roots = len(manifest['collateral'])
        self.pairs = gpu.alloc(16*market_orders(roots))
        gpu.run('tc_live_sink_transfer_replay_mode', self.info)
        self.expect(1)
        market = manifest['market']
        if gpu.has_function('tc_live_sink_set_market'):
            gpu.run('tc_live_sink_set_market', U32(market), self.info)
            self.expect(market)
        if gpu.has_function('tc_live_sink_bind_genesis'):
            gpu.run('tc_live_sink_bind_genesis', U64(0), U64(0), self.info)
            genesis_bytes, state_bytes = self.words()
            if genesis_bytes:
                gpu.run('tc_live_sink_bind_genesis', gpu.alloc(genesis_bytes), U64(genesis_bytes), self.info)
                self.expect(1)
            if state_bytes:
                gpu.run('tc_live_sink_bind_market_state', U32(0), U32(market), gpu.alloc(state_bytes),
                        U64(state_bytes), self.info)
                self.expect(1)
        section, group = transfer_opening(manifest, successor)
        # The successor's registry when this term's end upgraded it (section 2a of
        # docs/markets.md): the replayed end then hashes the upgraded opening.
        self.upgrade = successor if successor is not None and successor != group else None
        economics = economics_bytes(manifest, section)
        authority = (corpus/'authority.bin').read_bytes()
        genesis = bytes.fromhex(manifest['genesis'])
        gpu.run('tc_live_sink_size', self.info)
        size = self.words()[0]
        queue = gpu.alloc(size)
        gpu.clear(queue, 0, size)
        gpu.run('tc_live_sink_init', queue, U32(role), self.upload(authority), U32(len(authority)),
                self.upload(genesis), self.upload(economics), self.info, U64(len(economics)),
                self.upload(group), U64(len(group)))
        self.expect(0)
        self.proof = (corpus/'opening-proof.bin').read_bytes()
        leaves = gpu.alloc(32*roots)
        gpu.run('tc_live_sink_root_leaves', leaves, threads=128, blocks=256)
        gpu.run('tc_live_sink_check_opening', self.upload(self.proof), U32(len(self.proof)), leaves, self.pairs, self.info)
        self.expect(0)
        if manifest.get('sessions'):
            # tc_live_sink_open_sessions adds its counts onto the result words (atomicAdd), and the opening check left
            # its signers' weight in the second: clear them first, as the live path does (cb_live_term_listener.py).
            gpu.clear(self.info, 0, 16)
            gpu.run('tc_live_sink_open_sessions', self.info, threads=128, blocks=64)
            if self.words() != [len(manifest['sessions']), 0]:
                raise ValueError('transfer replay could not restore the opening sessions')

        if not empty:
            from worm_host import assign_slots
            for directory in archives:
                path = directory/'transfer-opening.json'
                if path.is_file():
                    rules = json.loads(path.read_bytes())
                    if (not isinstance(rules, dict) or
                            (rules.get('genesis'), rules.get('market')) != (manifest['genesis'], market) or
                            not isinstance(rules.get('wormSlots'), str)):
                        raise ValueError('archived slot rules belong to another term')
                    assign_slots(self, rules['wormSlots'])
                    break
            else:
                raise ValueError('missing vote-holder opening rules')

    def words(self, n=2):
        values = (U64*n)()
        self.gpu.read(values, self.info, 8*n)
        return list(values)

    def expect(self, required):
        status, reason = self.words()
        if status != required:
            raise ValueError(f'transfer replay sink refused ({status}, {reason})')

    def upload(self, data):
        ptr = self.gpu.alloc(len(data))
        self.gpu.write(ptr, c.c_char_p(data), len(data))
        return ptr

    def apply(self, native, count, node):
        gpu = self.gpu
        payload, name, records = self.upload(native), self.upload(node), gpu.alloc(256*count)
        try:
            gpu.run('tc_live_sink_transfer_replay_range', payload, U64(len(native)), name, records, U32(count), self.info)
            status, n = self.words()
            if status != 1 or n > count:
                raise ValueError('transfer range replay failed')
            if not n:
                return b''
            raw = (c.c_ubyte*(256*n))()
            gpu.read(raw, records, len(raw))
            return bytes(raw)
        finally:
            for ptr in (payload, name, records):
                gpu.free(ptr)

    def end(self, deprecated):
        group = self.upload(self.upgrade) if self.upgrade else U64(0)
        try:
            self.gpu.run('tc_live_sink_transfer_replay_end', self.pairs, U32(deprecated), self.info, group,
                         U64(len(self.upgrade or b'')))
        finally:
            if self.upgrade:
                self.gpu.free(group)
        digest = (c.c_ubyte*32)()
        self.gpu.read(digest, self.info, 32)
        return bytes(digest)


def replay_term(image, corpus, manifest, mirrors, role, target, deprecated, journal, successor=None):
    genesis, position, anchor, opening = target
    if genesis.hex() != manifest['genesis']:
        raise ValueError('transfer replay archive names another term')
    errors = []
    # Prefer one vote holder's archive, then the others. Each can supply missing
    # ranges of the preferred copy. A corrupt preferred copy gets its own attempt.
    for first in (mirrors or ([corpus] if position == 0 else [])):
        gpu = Gpu(image)
        try:
            sink = ReplaySink(gpu, corpus, manifest, role, (first, *mirrors), not position, successor)
            k, ordered, node = 0, 0, genesis
            with tempfile.TemporaryFile(dir=journal.path.parent) as spool:
                while ordered < position:
                    name = f'body-{k:04}'
                    for directory in dict.fromkeys((first, *mirrors)):
                        try:
                            frame = (directory/name).read_bytes()
                            native, count, end, child = archive_range(frame, genesis, manifest['market'], ordered, node)
                        except (ValueError, OSError):
                            continue
                        if end < position or (end == position and child == anchor):
                            ordered, node = end, child
                            break
                    else:
                        raise ValueError(f'missing or inconsistent retained body {k}')
                    segment = sink.apply(native, count, node)
                    if segment:
                        spool.write(node + struct.pack('<Q', len(segment)) + segment)
                    k += 1
                if node != anchor or sink.end(deprecated) != opening:
                    raise ValueError('range archive differs from the certified successor')
                spool.seek(0)
                while node := spool.read(32):
                    size = struct.unpack('<Q',spool.read(8))[0]
                    journal.store(node, spool.read(size))
            return sink.proof
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(str(error))
        finally:
            gpu.close()
    raise RuntimeError(f'transfer replay pending for {genesis.hex()}: {errors or ["no vote-holder archive"]}')


def mirror_roots():
    return [Path(s) for s in os.environ.get('TC_TRANSFER_REPLAY_ARCHIVES', '').split(os.pathsep) if s]


def archived_terms(roots, chain):
    for root in roots:
        for path in root.rglob('genesis/manifest.json'):
            try:
                candidate = json.loads(path.read_bytes())
            except (ValueError, OSError):
                continue
            if (isinstance(candidate, dict) and candidate.get('chain_id') == chain and
                    isinstance(candidate.get('genesis'), str) and 'marketTransfer' in candidate):
                yield path.parent, candidate


def current_archives(corpus, manifest):
    runs = [corpus.parent/'run']
    runs.extend(directory.parent/'run' for directory, candidate in archived_terms(mirror_roots(), manifest['chain_id'])
                if candidate['genesis'] == manifest['genesis'])
    return list(dict.fromkeys(p.parent for run in runs for p in sorted(run.rglob('body-0000'))))


def restore(live, journal, manifest, proof, role):
    source = bytes.fromhex(manifest['chain_id'])
    if journal.covers(source, manifest['marketTransfer']) and not journal.needs_positions(source, manifest['marketTransfer']):
        return
    dirs = [Path(os.environ['TC_BRIDGE_FACTS']).parent, *mirror_roots()]
    terms = {}
    for directory, candidate in archived_terms(dirs, source.hex()):
        terms.setdefault(candidate['genesis'], []).append((directory, candidate))
    wanted = manifest['marketTransfer']
    successor = bytes.fromhex(wanted['group'])   # the registry of the term after the one replayed next
    seen = set()
    try:
        while (not journal.covers(source, manifest['marketTransfer']) or
               journal.needs_positions(source, manifest['marketTransfer'])):
            target = predecessor(proof)
            term = target[0].hex()
            if term in seen or term not in terms:
                raise RuntimeError(f'transfer replay pending: missing predecessor archive {term}')
            seen.add(term)
            mirrors = [p.parent for cdir, _ in terms[term] for p in sorted((cdir.parent/'run').rglob('body-0000'))]
            errors = []
            for corpus, prior in terms[term]:
                try:
                    proof = replay_term(live.sink_image, corpus, prior, mirrors, role, target,
                                        int(manifest.get('deprecated') or 0), journal, successor)
                    break
                except (KeyError, TypeError, ValueError, OSError, RuntimeError) as error:
                    errors.append(str(error))
            else:
                raise RuntimeError(f'transfer replay pending for {term}: {errors}')
            manifest = prior
            successor = bytes.fromhex(prior['marketTransfer']['group'])
        if not journal.covers(source, wanted) or journal.needs_positions(source, wanted):
            raise RuntimeError('transfer replay pending: journal does not reach the verified opening')
    finally:
        live.source.api('cuCtxSetCurrent', c.c_void_p)(live.source.context)
