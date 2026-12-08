"""Commitment bytes checked against hand encodings written here with hashlib and struct
only (not the reference's encoders), as spec 2 section 12 item 2 asks."""
import hashlib
import struct
import unittest

from slots_model import reference as R
from slots_model.fixtures import MODEL_A, book_state, configure, entry, guard, point, warm


def h(b):
    return hashlib.sha256(b).digest()


def dom(name):
    return name.encode().ljust(32, b"\0")


def merkle(leaves):  # RFC 6962 with the tree's v2 node domain
    if len(leaves) == 1:
        return leaves[0]
    k = 1 << ((len(leaves) - 1).bit_length() - 1)
    return h(dom("amoeba/tensor/merkle-node/v2") + merkle(leaves[:k]) + merkle(leaves[k:]))


EMPTY_RECORD = (struct.pack("<I", 0xFFFFFFFF) + bytes(64) + bytes(24) + bytes(3) + bytes(8) + bytes(12) +
                bytes(1) + bytes(256))


class HandEncodings(unittest.TestCase):
    def test_empty_bank_root(self):
        self.assertEqual(len(EMPTY_RECORD), R.SLOT_RECORD_BYTES)
        leaves = [h(dom("amoeba/tensor/slot-leaf/v1") + struct.pack("<I", g) + EMPTY_RECORD * 16) for g in range(16)]
        fields = struct.pack("<Q", 0) + bytes(3) * 4 + struct.pack("<Q", 0)
        root = h(dom("amoeba/tensor/slot-bank/v1") + struct.pack("<II", 256, 16) + fields + merkle(leaves))
        self.assertEqual(R.bank_root(R.Bank()), root)

    def test_one_quoting_slot(self):
        s = configure(book_state(), 17, 3, guard())
        s = warm(s)
        prior = s.market.digest
        sec = R.encode_section([entry(s, 17, bids=((500, 2),))])
        s2, res = R.slot_epilogue(s, sec)
        qid = (1 << 63) | (17 << 55) | (1 << 4) | 0
        # the section hash
        shash = h(dom("amoeba/tensor/slot-section/v1") + sec)
        self.assertEqual(res.section_hash, shash)
        # the placement record and the digest
        record = (struct.pack("<Q", 2) + shash + struct.pack("<H", 1) +
                  struct.pack("<HQBBB", 17, 1, 7, 0, 0) + struct.pack("<B", 1) +
                  struct.pack("<QBBHI", qid, 0, 0, 500, 2))
        self.assertEqual(res.record, record)
        self.assertEqual(s2.market.digest, h(dom("amoeba/tensor/slot-placement/v1") + prior + record))
        # slot 17's record, its leaf (group 1) and the bank root
        rec = s2.bank.slots[17]
        g = guard().encode()
        raw = (struct.pack("<I", 3) + g + MODEL_A +
               struct.pack("<QQQ", 2, 1, 0) + bytes([7, 0, 0]) + struct.pack("<Q", 1) +
               struct.pack("<QI", rec.act_window, 1) + bytes([1]) + struct.pack("<QBBHI", qid, 0, 0, 500, 2) +
               bytes(15 * 16))
        self.assertEqual(rec.encode(), raw)
        leaves = []
        for grp in range(16):
            recs = b"".join(raw if grp * 16 + i == 17 else EMPTY_RECORD for i in range(16))
            leaves.append(h(dom("amoeba/tensor/slot-leaf/v1") + struct.pack("<I", grp) + recs))
        fields = struct.pack("<QHB", 2, 0, 0) + struct.pack("<HB", 505, 1) + bytes(3) + bytes(3) + bytes(8)
        root = h(dom("amoeba/tensor/slot-bank/v1") + struct.pack("<II", 256, 16) + fields + merkle(leaves))
        self.assertEqual(R.bank_root(s2.bank), root)
        # the state root v3 binds the bank root as a fifth 32-byte input
        g32, m, a, t = b"\1" * 32, R.market_root(s2.market), b"\2" * 32, b"\3" * 32
        self.assertEqual(R.state_root_v3(g32, m, a, t, root), h(dom("amoeba/tensor/auth-state/v3") + g32 + m + a + t + root))

    def test_request_digest(self):
        s = configure(book_state(), 0, 3)
        prior, body = s.market.digest, R.body_disable(0, 9)
        r = R.apply_slot_request(s, 3, R.SLOT_DISABLE, body)
        want = h(dom("amoeba/tensor/slot-request/v1") + prior + struct.pack("<QIII", r.position, 3, 6, 0) + body +
                 b"\0")
        self.assertEqual(s.market.digest, want)

    def test_trade_digest_matches_apply_event(self):
        s = R.State()
        prior = s.market.digest
        self.assertEqual(prior, h(b"amoeba/tensor/v0/market-stream".ljust(32, b"\0") + bytes(4)))
        tx = struct.pack("<BBBBIIIIIQQQQQ", 0, 1, 1, 0, 0, 1, 100, 3, 0, 0, 0, 0, 0, 0)
        R.apply_trade(s, tx)
        self.assertEqual(s.market.digest, h(prior + tx + struct.pack("<QBBBBIIIQ", 1, 0, 0, 0, 0, 0, 0, 3, 0)))
        # same as the tree's frozen example (tests/commitment_v2_model.py, MARKET_TWO_ASKS stream)

    def test_state_bytes_round_trip(self):
        s = configure(book_state(), 3, 7, guard())
        s = warm(s)
        s, _ = point(s, [entry(s, 3, bids=((501, 4),), asks=((509, 1),))])
        raw = R.encode_state(s)
        self.assertEqual(R.decode_state(raw), s)
        self.assertEqual(R.encode_state(R.decode_state(raw)), raw)

    def test_record_round_trip(self):
        rec = R.SlotRecord(5, guard().encode(), MODEL_A, 9, 8, 7, R.ACTIVE, 1, 1, 2**60, 3, 2,
                           [(R.quote_id(1, 2, R.ASK, 7), R.ASK, 7, 1023, 2**32 - 1)] * 16)
        self.assertEqual(R.SlotRecord.decode(rec.encode()), rec)


if __name__ == "__main__":
    unittest.main()
