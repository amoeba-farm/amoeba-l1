#!/usr/bin/env python3
"""Independent model of the unified engine's commitments (slice U2): the unified contract
section 13, "the format". Plain hashlib and struct, written from that section; it shares no code with the CUDA
(commitment/unified.cuh) and never consumes a hash the card produced, except to compare with it. It takes from
commitment_v2_model the Merkle rules (the node hash, the RFC 6962 tree, the RFC 9162 inclusion check) and the v2 level
leaf, and from chunked_levels_model the v3 level leaf, as the spot model does.

A state is plain data (`Engine`, `Section` below): every row, the directory in listing order (a retired entry with its
final root), each live section's header words, its book {(side, price): [(position, account, remaining)]} in FIFO
order and its positions {account: (net_lots, range)}. Two forms: 'u1' (v2 level leaves) and 'u2' (v3).

  python3 unified_commitment_model.py     the self-checks: the perfect-tree folds and paths against
                                          commitment_v2_model's tree_hash and inclusion_path, every proof of a small
                                          state verifying with commitment_v2_model.verify_inclusion and failing when a
                                          leaf, an index or a root changes, a retired entry's leaf apart from a live
                                          one with the same root, the forms apart
"""
import struct
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chunked_levels_model as v3  # noqa: E402
import commitment_v2_model as v2  # noqa: E402
from commitment_v2_model import domain, sha  # noqa: E402

GROUP = 16
FORMS = ('u1', 'u2')
ACCOUNT_LEAF = domain('amoeba/tensor/account-leaf/u1')
POSITIONS_LEAF = domain('amoeba/tensor/positions-leaf/u1')
DIRECTORY_LEAF = domain('amoeba/tensor/directory-leaf/u1')
SECTION_STATE = {'u1': domain('amoeba/tensor/section-state/u1'), 'u2': domain('amoeba/tensor/section-state/u2')}
ENGINE_STATE = {'u1': domain('amoeba/tensor/engine-state/u1'), 'u2': domain('amoeba/tensor/engine-state/u2')}
ZERO = bytes(32)
LIVE, RETIRED = 1, 2


@dataclass
class Sizes:
    ticks: int = 1024
    orders: int = 4096
    accounts: int = 1024
    sections: int = 8          # TC_UNIFIED_SECTIONS
    directory: int = 256       # TC_UNIFIED_DIRECTORY

    @property
    def committable(self):
        """Whether the format covers these sizes: whole groups and perfect trees (every card build's: ACCOUNTS is a
        power of two from 1,024; a reference run with a handful of accounts has no commitment)."""
        groups = self.accounts // GROUP
        return (self.accounts % GROUP == 0 and groups >= 2 and groups & (groups - 1) == 0 and self.ticks % GROUP == 0 and
                (self.ticks // GROUP) & (self.ticks // GROUP - 1) == 0)

    @property
    def directory_leaves(self):
        """The sections tree's leaves: the least power of two at or above the directory (at least two)."""
        n = 2
        while n < self.directory:
            n *= 2
        return n


@dataclass
class Section:
    """A live section's committed words (contract 13's header order) and its book and positions."""
    market: int
    kind: int
    executed: int
    product: int
    expiry: int
    words: tuple                 # futures lo_value, value_per_tick, k; spot lo, step, lot
    roll_lots: int = 0           # u128
    roll_ticks: int = 0          # u128
    rolls: int = 0
    phase: int = 0
    source: int = 0
    n: int = 0
    value: int = 0
    k: int = 0
    s: int = 0
    credit_owner: int = 0xFFFFFFFF
    credit_limit: int = 0
    short_d: int = 0
    short_r: int = 0
    oracle_in: int = 0
    oracle_out: int = 0
    ed: int = 0
    eu: int = 0
    sigma: int = 0
    spread_bps: int = 0
    # Contract 21.6 (a TC_UNIFIED_SPOT_HOUSE build): (target, ref, ref_n, ref_t, frozen), every section's, after the
    # ranges' words; None in a build without the switch (not hashed at all).
    house: tuple = None
    book: dict = field(default_factory=dict)       # (side, price) -> [(position, account, remaining)], FIFO
    positions: dict = field(default_factory=dict)  # account -> (net_lots, range); absent: (0, 0)

    @property
    def live(self):
        return sum(len(q) for q in self.book.values())


@dataclass
class Entry:
    """A directory entry: a live one names its Section, a retired one keeps its final root."""
    market: int
    kind: int
    state: int
    section: Section = None
    final: bytes = None


@dataclass
class Engine:
    executed: int
    total_usdc: int
    total_amba: int
    faucet: int
    rows: list                   # every slot: (usdc, amba, usdc_received, usdc_sent, amba_received, amba_sent)
    directory: list              # [Entry] in listing order
    sizes: Sizes = field(default_factory=Sizes)


# ---- trees ------------------------------------------------------------------------------------------------------------
node = lru_cache(maxsize=1 << 18)(v2.node)


def folds(leaves):
    """A perfect tree's levels, leaves first, the root last ([root] alone at the top)."""
    assert leaves and len(leaves) & (len(leaves) - 1) == 0, 'every tree of the format is perfect'
    out = [list(leaves)]
    while len(out[-1]) > 1:
        below = out[-1]
        out.append([node(below[i], below[i + 1]) for i in range(0, len(below), 2)])
    return out


def path(levels, index):
    """The audit path of leaf `index`, leaf to root: its sibling at every level."""
    out = []
    for level in levels[:-1]:
        out.append(level[index ^ 1])
        index >>= 1
    return out


# ---- leaves -----------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=1 << 16)
def account_leaf(group, rows):
    """rows: the group's 16 rows, each (usdc, amba, usdc_received, usdc_sent, amba_received, amba_sent)."""
    return sha(ACCOUNT_LEAF + struct.pack('<I', group) + b''.join(struct.pack('<qqQQQQ', *r) for r in rows))


@lru_cache(maxsize=1 << 16)
def positions_leaf(group, positions):
    """positions: the group's 16 (net_lots, range)."""
    return sha(POSITIONS_LEAF + struct.pack('<I', group) + b''.join(struct.pack('<qI', n, r) for n, r in positions))


@lru_cache(maxsize=1 << 16)
def _levels_leaf(form, side, group, levels):
    book = {(side, group * GROUP + i): list(q) for i, q in enumerate(levels) if q}
    return (v2.levels_leaf if form == 'u1' else v3.levels_leaf)(side, group, book)


def levels_leaf(form, side, group, book):
    """Today's level leaf: v2 (u1) or v3 (u2), over the 16 prices of `group` on `side`."""
    return _levels_leaf(form, side, group, tuple(tuple(book.get((side, p), ())) for p in
                                                 range(group * GROUP, (group + 1) * GROUP)))


def directory_leaf(index, market, kind, state, root):
    return sha(DIRECTORY_LEAF + struct.pack('<IIII', index, market, kind, state) + root)


# ---- roots ------------------------------------------------------------------------------------------------------------
def section_header(sec, sizes):
    """Contract 13's section header words and sizes, in order."""
    mask = (1 << 64) - 1
    return (struct.pack('<IIQIQ', sec.market, sec.kind, sec.executed, sec.product, sec.expiry) +
            struct.pack('<3Q', *sec.words) +
            struct.pack('<4Q', sec.roll_lots & mask, sec.roll_lots >> 64, sec.roll_ticks & mask, sec.roll_ticks >> 64) +
            struct.pack('<QIIQQQQ', sec.rolls, sec.phase, sec.source, sec.n, sec.value, sec.k, sec.s) +
            struct.pack('<IQQQQQ', sec.credit_owner, sec.credit_limit, sec.short_d, sec.short_r, sec.oracle_in,
                        sec.oracle_out) +
            struct.pack('<QQII', sec.ed, sec.eu, sec.sigma, sec.spread_bps) +
            (struct.pack('<QQQQI', *sec.house) if sec.house is not None else b'') +
            struct.pack('<IIIII', sizes.ticks, sizes.orders, sizes.accounts, GROUP, sec.live))


def section_seal(form, sec, sizes, bids, asks, positions):
    return sha(SECTION_STATE[form] + section_header(sec, sizes) + bids + asks + positions)


def section_trees(form, sec, sizes):
    """The section's three trees (levels of each) and its root: {'bids', 'asks', 'positions': levels, 'root'}."""
    sides = [folds([levels_leaf(form, side, g, sec.book) for g in range(sizes.ticks // GROUP)]) for side in (0, 1)]
    pos = sec.positions
    leaves = [positions_leaf(g, tuple(pos.get(a, (0, 0)) for a in range(g * GROUP, (g + 1) * GROUP)))
              for g in range(sizes.accounts // GROUP)]
    positions = folds(leaves)
    root = section_seal(form, sec, sizes, sides[0][-1][0], sides[1][-1][0], positions[-1][0])
    return {'bids': sides[0], 'asks': sides[1], 'positions': positions, 'root': root}


def section_root(form, sec, sizes):
    return section_trees(form, sec, sizes)['root']


def engine_seal(form, engine, accounts, sections):
    z = engine.sizes
    return sha(ENGINE_STATE[form] + struct.pack('<QQQII', engine.executed, engine.total_usdc, engine.total_amba,
                                                 engine.faucet, len(engine.directory)) +
               struct.pack('<6I', z.ticks, z.orders, z.accounts, GROUP, z.sections, z.directory) + accounts + sections)


ENGINE_WORM = domain('amoeba/tensor/engine-worm/v1')


def engine_worm_fold(root, manifest_head, subroot):
    """With the engine's worm (TC_UNIFIED_WORM_VM, docs/worm.md 6.8): once the bank
    is open, the engine root is sha256(pad32("amoeba/tensor/engine-worm/v1") || the seal above || the bank's live
    manifest head || its active subroot) (commitment/unified.cuh engine_seal; worm_vm_section.manifest_head, subroot)."""
    return sha(ENGINE_WORM + root + manifest_head + subroot)


class View:
    """One state's commitment in one form: the root, its parts, and the trees the proofs walk."""

    def __init__(self, form, engine):
        self.form, self.engine = form, engine
        z = engine.sizes
        rows = engine.rows
        assert len(rows) == z.accounts and len(engine.directory) <= z.directory
        self.accounts_levels = folds([account_leaf(g, tuple(tuple(r) for r in rows[g * GROUP:(g + 1) * GROUP]))
                                      for g in range(z.accounts // GROUP)])
        self.sections = {}                     # entry index -> section_trees, live entries
        leaves = []
        for i, entry in enumerate(engine.directory):
            if entry.state == LIVE:
                trees = self.sections[i] = section_trees(form, entry.section, z)
                root = trees['root']
            else:
                root = entry.final
            leaves.append(directory_leaf(i, entry.market, entry.kind, entry.state, root))
        leaves += [ZERO] * (z.directory_leaves - len(leaves))
        self.directory_levels = folds(leaves)
        self.accounts = self.accounts_levels[-1][0]
        self.sections_root = self.directory_levels[-1][0]
        self.root = engine_seal(form, engine, self.accounts, self.sections_root)

    # ---- proofs (contract 13) ---------------------------------------------------------------------------------------
    def row_proof(self, account):
        """(group, path) of the account's row."""
        group = account // GROUP
        return group, path(self.accounts_levels, group)

    def position_proof(self, entry, account):
        """(sections path, bids root, asks root, positions root, positions path) of the account's position in the
        live section of directory entry `entry`."""
        trees = self.sections[entry]
        return (path(self.directory_levels, entry), trees['bids'][-1][0], trees['asks'][-1][0],
                trees['positions'][-1][0], path(trees['positions'], account // GROUP))


def engine_root(form, engine):
    return View(form, engine)


# ---- verifying (a holder of the state's leaves) ---------------------------------------------------------------------
def verify_row(engine, account, group, row_path, accounts_root):
    z = engine.sizes
    if group != account // GROUP:
        return False
    rows = tuple(tuple(r) for r in engine.rows[group * GROUP:(group + 1) * GROUP])
    return v2.verify_inclusion(account_leaf(group, rows), group, z.accounts // GROUP, row_path, accounts_root)


def verify_position(form, engine, entry, account, proof, sections_root):
    sections_path, bids, asks, positions, positions_path = proof
    z = engine.sizes
    e = engine.directory[entry]
    if e.state != LIVE:
        return False
    group = account // GROUP
    leaf = positions_leaf(group, tuple(e.section.positions.get(a, (0, 0)) for a in range(group * GROUP,
                                                                                         (group + 1) * GROUP)))
    if not v2.verify_inclusion(leaf, group, z.accounts // GROUP, positions_path, positions):
        return False
    root = section_seal(form, e.section, z, bids, asks, positions)
    return v2.verify_inclusion(directory_leaf(entry, e.market, e.kind, e.state, root), entry, z.directory_leaves,
                               sections_path, sections_root)


# ---- self-checks ------------------------------------------------------------------------------------------------------
def example(sizes):
    """A small state: two live sections (futures with a position and orders, spot with orders), one retired."""
    rows = [(0, 0, 0, 0, 0, 0)] * sizes.accounts
    rows[3] = (5_000_000, 7, 5_000_000, 0, 7, 0)
    rows[40] = (123, 10 ** 13, 0, 0, 0, 0)
    fut = Section(market=17, kind=0, executed=9, product=2, expiry=1 << 40, words=(0, 1000, 2000), credit_owner=40,
                  credit_limit=55, oracle_in=9, oracle_out=4,
                  book={(0, 511): [(3, 3, 2), (5, 40, 1)], (1, 600): [(7, 3, 4)]},
                  positions={3: (-2, 0), 40: (2, 0)})
    spot = Section(market=18, kind=1, executed=4, product=0, expiry=0, words=(976_000, 2_000, 10 ** 13),
                   roll_lots=(1 << 70) + 3, roll_ticks=99, rolls=1, book={(1, 1023): [(2, 40, 1)], (0, 0): [(4, 3, 9)]})
    retired = Section(market=9, kind=0, executed=30, product=1, expiry=5, words=(1, 2, 3), phase=2, source=1, n=8,
                      value=77, k=3, s=21)
    directory = [Entry(9, 0, RETIRED, final=section_root('u1', retired, sizes)), Entry(17, 0, LIVE, fut),
                 Entry(18, 1, LIVE, spot)]
    return Engine(executed=44, total_usdc=5_000_123, total_amba=10 ** 13 + 7, faucet=1, rows=rows,
                  directory=directory, sizes=sizes)


def self_check():
    sizes = Sizes()
    # The perfect-tree folds and paths are commitment_v2_model's RFC 6962 tree and audit paths.
    leaves = [sha(bytes([i])) for i in range(16)]
    levels = folds(leaves)
    assert levels[-1][0] == v2.tree_hash(leaves)
    for i in range(16):
        assert path(levels, i) == v2.inclusion_path(i, leaves)
    engine = example(sizes)
    views = {form: engine_root(form, engine) for form in FORMS}
    assert views['u1'].root != views['u2'].root, 'the forms differ'
    assert views['u1'].accounts == views['u2'].accounts, 'the forms share the account leaves'
    for form, view in views.items():
        for account in (0, 3, 40, 1023):
            group, row_path = view.row_proof(account)
            assert len(row_path) == 6 and verify_row(engine, account, group, row_path, view.accounts)
            assert not verify_row(engine, account ^ 16, group, row_path, view.accounts)
            for entry in (1, 2):
                proof = view.position_proof(entry, account)
                assert len(proof[0]) == 8 and len(proof[4]) == 6
                assert verify_position(form, engine, entry, account, proof, view.sections_root)
                assert not verify_position(form, engine, entry, account ^ 16, proof, view.sections_root)
                assert not verify_position(form, engine, 3 - entry, account, proof, view.sections_root)
            assert engine_seal(form, engine, view.accounts, view.sections_root) == view.root
    # A retired entry's leaf is not a live one's with the same root, and the final root is what it binds.
    root = views['u1'].sections[1]['root']
    assert directory_leaf(1, 17, 0, LIVE, root) != directory_leaf(1, 17, 0, RETIRED, root)
    moved = example(sizes)
    moved.directory[0].final = bytes(32)
    assert engine_root('u1', moved).root != views['u1'].root
    # A change anywhere changes the root: a row counter, a position's range word, an order's place in its queue.
    for change in (lambda e: e.rows.__setitem__(40, (123, 10 ** 13, 0, 0, 0, 1)),
                   lambda e: e.directory[1].section.positions.__setitem__(3, (-2, 1)),
                   lambda e: e.directory[1].section.book.__setitem__((0, 511), [(5, 40, 1), (3, 3, 2)]),
                   lambda e: setattr(e.directory[2].section, 'roll_lots', 3)):
        other = example(sizes)
        change(other)
        assert all(engine_root(form, other).root != views[form].root for form in FORMS)
    return {form: views[form].root.hex() for form in FORMS}


if __name__ == '__main__':
    print(self_check())
