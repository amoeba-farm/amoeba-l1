"""Deliberately broken references: each must make the tests fail (tensor/AGENTS.md:
mutation checks show the checks catch the defect they claim to catch). Each mutation
patches one function of the reference for the duration of one test run."""
import contextlib
import os
import unittest

from slots_model import reference as R

_orig = {name: getattr(R, name) for name in ("guard_quotes", "decide", "decode_section", "guard_valid", "pull",
                                             "outside_mid", "lapsed", "entry_fresh", "slot_epilogue", "rest",
                                             "placement_record", "section_hash", "quote_id",
                                             "placement_order")}


def _guard_no_band(candidate, g, r, net):
    return _orig["guard_quotes"](candidate, R.Guard(**{**g.__dict__, "band": 1023}), r, net)


def _guard_not_cumulative(candidate, g, r, net):
    kept = []
    for q in candidate:
        kept += _orig["guard_quotes"]([q], g, r, net)
    return kept


def _decide_no_reguard(state, slot, entry, refs, d, t, parent, rules):
    status, want, latch = _orig["decide"](state, slot, entry, refs, d, t, parent, rules)
    if status == R.ACTIVE and not (entry is not None and entry.model == state.bank.slots[slot].model[:8]):
        return status, R.resting_quotes(state.market, state.bank.slots[slot]), latch
    return status, want, latch


def _decide_any_model(state, slot, entry, refs, d, t, parent, rules):
    if entry is not None:
        entry = R.Entry(**{**entry.__dict__, "model": state.bank.slots[slot].model[:8]})
    return _orig["decide"](state, slot, entry, refs, d, t, parent, rules)


def _decide_no_latch(state, slot, entry, refs, d, t, parent, rules):
    rec = state.bank.slots[slot]
    saved, rec.latched = rec.latched, 0
    try:
        return _orig["decide"](state, slot, entry, refs, d, t, parent, rules)
    finally:
        rec.latched = saved


def _decode_unsorted(raw, parent, rules=R.DEFAULT_RULES):
    try:
        return _orig["decode_section"](raw, parent, rules)
    except R.NodeInvalid as e:
        if "ascending" not in str(e):
            raise
        return []   # the node is accepted with its section ignored


def _mid_with_slots(m):
    xb, xa = m.best(R.BID), m.best(R.ASK)
    return None if xb is None or xa is None else (xb + xa) // 2


def _pull_deferred(s, slot):
    return [], 0


def _lapse_off_by_one(rec, g, d, t):
    return (t - rec.t_owner > g.lapse) if g.time_unit else (d - rec.d_owner > g.lapse)


def _fresh_ignores_age(e, g, parent, t):
    return True


def _record_without_section(d, shash, changed):
    return _orig["placement_record"](d, bytes(32), changed)


def _guard_valid_lenient(raw, rules=R.DEFAULT_RULES):
    g = R.Guard.decode(raw)
    return g.version == 3


def _descending_order():
    return range(R.SLOT_BANK - 1, -1, -1)


MUTATIONS = {
    "guard skips the band": {"guard_quotes": _guard_no_band},
    "position limit per quote, not cumulative": {"guard_quotes": _guard_not_cumulative},
    "resting quotes not re-guarded": {"decide": _decide_no_reguard},
    "entry with a non-active model applied": {"decide": _decide_any_model},
    "jump latch not kept": {"decide": _decide_no_latch},
    "descending section accepted": {"decode_section": _decode_unsorted},
    "outside mid counts slot quotes": {"outside_mid": _mid_with_slots},
    "pull deferred to the next point": {"pull": _pull_deferred},
    "lapse off by one": {"lapsed": _lapse_off_by_one},
    "max_age ignored": {"entry_fresh": _fresh_ignores_age},
    "section not bound in the digest": {"placement_record": _record_without_section},
    "guard ranges unchecked": {"guard_valid": _guard_valid_lenient},
    "slots placed in descending order": {"placement_order": _descending_order},
}


@contextlib.contextmanager
def patched(patches):
    try:
        for name, fn in patches.items():
            setattr(R, name, fn)
        yield
    finally:
        for name in patches:
            setattr(R, name, _orig[name])


def run_suite(quiet=True):
    os.environ.setdefault("SLOTS_PROPERTY_CASES", "40")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for module in ("test_guard", "test_placement", "test_requests", "test_commitments", "test_properties"):
        suite.addTests(loader.loadTestsFromName(f"slots_model.{module}"))
    with open(os.devnull, "w") as sink:
        result = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
    return result


def check_all():
    """Returns [(name, caught, failures)]."""
    out = []
    for name, patches in MUTATIONS.items():
        with patched(patches):
            result = run_suite()
        bad = len(result.failures) + len(result.errors)
        out.append((name, bad > 0, bad))
    return out
