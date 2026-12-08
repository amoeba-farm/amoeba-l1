"""Test vectors for the GPU guard kernel's differential tests.

Each vector is one placement point: (state, section, node time) -> (valid, new
state bytes, digests). The file tests/slots_vectors.json holds one JSON object a
line:

  name          what the case shows
  node_time     whether nodes carry time (Rules.node_time); t is null without it
  t             the node's time in ms, or null
  state         hex of reference.encode_state(state before the point)
  section       hex of the node's slot section (spec 2 section 4.1)
  valid         false when the node is refused (structure, spec 2 section 4.2);
                then error names the check and the state is unchanged
  after         hex of encode_state(state after the point)
  section_hash  Node::slots
  record        hex of the placement record chained into the digest
  digest        MarketState::digest after the point
  market_root   market-state/v2 root after the point
  bank_root     slot-bank/v1 root after the point
  statuses      {slot: status} for every assigned slot after the point

A runner loads `state` with reference.decode_state (its byte layout is documented
on encode_state), applies `section` on the device and compares every field.
"""
import json
import random
from pathlib import Path

from slots_model import reference as R
from slots_model.fixtures import MODEL_A, MODEL_B, book_state, configure, entry, guard, limit, point, warm
from slots_model.randomized import random_section, random_state
from slots_model.reference import ASK, BID, Entry, Rules

PATH = Path(__file__).resolve().parents[1] / "slots_vectors.json"
TIME = Rules(node_time=True)


def vector(name, s, section, t=None, rules=R.DEFAULT_RULES):
    out = {"name": name, "node_time": rules.node_time, "t": t, "state": R.encode_state(s).hex(),
           "section": section.hex()}
    try:
        s1, res = R.slot_epilogue(s, section, t, rules)
    except R.NodeInvalid as e:
        return {**out, "valid": False, "error": str(e)}
    return {**out, "valid": True, "after": R.encode_state(s1).hex(), "section_hash": res.section_hash.hex(),
            "record": res.record.hex(), "digest": s1.market.digest.hex(), "market_root": R.market_root(s1.market).hex(),
            "bank_root": R.bank_root(s1.bank).hex(),
            "statuses": {str(i): r.status for i, r in enumerate(s1.bank.slots) if r.owner != R.NO_OWNER}}


def directed():
    sec = R.encode_section
    out = []

    s = book_state()
    out.append(vector("empty bank, empty section", s, sec([])))

    s = warm(configure(book_state(), 0, 3))
    out.append(vector("one slot quoting both sides", s, sec([entry(s, 0, bids=((500, 2), (499, 1)), asks=((510, 2),))])))

    s = warm(configure(configure(book_state(), 0, 3), 1, 4))
    out.append(vector("two slots crossing, lower number wins", s,
                      sec([entry(s, 0, bids=((506, 1),)), entry(s, 1, asks=((506, 1), (507, 1)))])))

    s = warm(configure(book_state(), 0, 3))
    out.append(vector("post-only against the outside book and own quote", s,
                      sec([entry(s, 0, bids=((510, 1), (506, 1)), asks=((500, 1), (506, 1)))])))

    s = warm(configure(configure(book_state(capacity=4), 0, 3), 1, 4))
    out.append(vector("capacity", s, sec([entry(s, 0, bids=((503, 1),), asks=((507, 1), (508, 1))),
                                          entry(s, 1, bids=((502, 1),))])))

    s = configure(book_state(asks=((2, 510, 10),)), 0, 3, guard(levels_max=2, band=10, max_size=50,
                                                                position_limit=60))
    limit(s, 3, BID, 510, 5)  # owner long 5; mid stays 505
    s = warm(s)
    out.append(vector("every per-quote test fails once", s, sec([entry(s, 0, bids=(
        (502, 40), (501, 20), (500, 1)), asks=((516, 1), (508, 0), (0, 0)), levels=3)])))

    s = warm(configure(book_state(), 0, 3))
    s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
    out.append(vector("unchanged set, no entry", s, sec([])))
    out.append(vector("unchanged set, same entry", s, sec([entry(s, 0, bids=((500, 2),), output_seq=2)])))
    out.append(vector("wrong model entry ignored", s, sec([entry(s, 0, bids=((499, 2),), model=MODEL_B)])))
    out.append(vector("withdraw flag", s, sec([entry(s, 0, withdraw=True)])))
    out.append(vector("malformed section: descending", s, sec([Entry(5), Entry(2)])))
    out.append(vector("malformed section: input after parent", s,
                      sec([entry(s, 0, input_position=s.market.executed + 1)])))
    out.append(vector("malformed section: trailing byte", s, sec([]) + b"\0"))

    s = warm(configure(book_state(), 0, 3, guard(jump_bound=5)))
    s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
    R.apply_trade(s, R.tx_bytes(R.OP_CANCEL, ASK, 510, 0, 2, target=2))
    limit(s, 5, ASK, 530, 1)
    out.append(vector("jump latches and withdraws", s, sec([entry(s, 0, bids=((501, 2),))])))

    s = warm(configure(book_state(), 0, 3, guard(lapse=2)))
    s, _ = point(s, [entry(s, 0, bids=((500, 2),))])
    out.append(vector("lapse in decisions", s, sec([])))

    g = guard(flags=R.FLAG_ENABLED | R.FLAG_TIME_UNIT, lapse=1000, max_age=100)
    s = warm(configure(book_state(), 0, 3, g, t=5000, rules=TIME), 5000, TIME)
    s, _ = point(s, [entry(s, 0, bids=((500, 2),), input_time=4950)], 5500, TIME)
    out.append(vector("time: entry within max_age", s, sec([entry(s, 0, bids=((499, 2),), input_time=5900)]),
                      5999, TIME))
    out.append(vector("time: lapse after a quiet second", s, sec([]), 6000, TIME))
    out.append(vector("time: below the parent's time", s, sec([]), 5499, TIME))

    s = book_state(bids=((1, 100, 1),), asks=((2, 900, 1),))
    gl = guard(levels_max=8, band=1023, jump_bound=1023, position_limit=2**32 - 1, max_size=2**32 - 1)
    for slot in range(R.SLOT_BANK):
        configure(s, slot, slot, gl, model=MODEL_A)
    s = warm(s)
    out.append(vector("full section at the quote limit", s, sec([
        entry(s, k, bids=tuple((499 - j, 1) for j in range(8)), asks=tuple((501 + j, 1) for j in range(8)))
        for k in range(R.SLOT_BANK)])))
    return out


def randomized(count=40, seed=161116):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        s = random_state(rng, slots=rng.randint(1, 12), capacity=rng.choice([None, None, 16]))
        out.append(vector(f"random {seed}/{i}", s, random_section(rng, s)))
    return out


def malformed(count=8, seed=2611):
    rng = random.Random(seed)
    out = []
    for i in range(count):
        s = random_state(rng, slots=3)
        raw = bytearray(random_section(rng, s, p=1.0))
        if raw[2:]:
            raw[rng.randrange(2, len(raw))] ^= 1 << rng.randrange(8)
        else:
            raw += b"\x01"
        out.append(vector(f"bit flip {seed}/{i}", s, bytes(raw)))
    return out


def all_vectors():
    return directed() + randomized() + malformed()


def render(vectors):
    return "".join(json.dumps(v, sort_keys=True) + "\n" for v in vectors)


def replay(line):
    """Recompute one vector from its own bytes (decode_state, not the generator)."""
    v = json.loads(line)
    rules = Rules(node_time=v["node_time"])
    s = R.decode_state(bytes.fromhex(v["state"]))
    assert R.encode_state(s).hex() == v["state"]
    again = vector(v["name"], s, bytes.fromhex(v["section"]), v["t"], rules)
    return v, again
