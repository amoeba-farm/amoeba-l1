"""Cross-language tests. Run with python3 -B tensor/worm_vm_sdk/test_worm_sdk.py -v."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from worm_sdk import CTX, SCRATCH, STATE, WormAsm, compile_mlp_market_maker, compile_tree_strategy, pack_image


TENSOR = Path(__file__).resolve().parents[1]
LAYERS = [
    ([[1., 0., 0., 0.], [-1., 0., 0., 0.], [0., 0.5, -0.25, 1.]], "GELU", None),
    ([[1., -1., 0.5], [-1., 1., -0.5]], "TANH", None),
]


def split(feature, threshold, left, right):
    return {"feature": feature, "threshold": threshold, "left": left, "right": right}


def leaf(value):
    return {"leaf": value}


class SdkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = subprocess.run(["cargo", "build", "-p", "tensor-worm-vm", "--locked",
                                "--message-format=json-render-diagnostics"],
                               cwd=TENSOR, stdout=subprocess.PIPE, text=True, check=True)
        artifacts = (json.loads(line) for line in build.stdout.splitlines())
        cls.cli = next(a["executable"] for a in artifacts if a.get("executable")
                       and a["target"]["name"] == "tensor-worm-vm")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "strategy.wvm"

    def invoke(self, command, *args, valid=True):
        result = subprocess.run([self.cli, command, self.path, *map(str, args)], capture_output=True,
                                text=True)
        self.assertEqual(result.returncode == 0, valid, (result.stdout, result.stderr))
        return json.loads(result.stdout) if result.stdout else None

    def verify(self, image):
        self.path.write_bytes(image)
        summary = self.invoke("verify")
        self.assertTrue(summary["ok"])
        self.assertEqual(len(image), 152 + summary["code_len"] + summary["weights_len"])
        return summary

    def test_float_mlp_softmax(self):
        image = compile_mlp_market_maker(LAYERS, softmax=True, worm_id=8)
        h = self.verify(image)
        self.assertEqual((h["worm_id"], h["tier"], h["state_len"]), (8, 1, 8))
        # The two non-square B matrices are contiguous N rows of K int8 values.
        weights = struct.pack("18b", 64, 0, 0, 0, -64, 0, 0, 0, 0, 32, -16, 64,
                              64, -64, 32, -64, 64, -32)
        self.assertEqual(image[152+h["code_len"]:], weights)
        self.assertEqual(h["weights_hash"], hashlib.sha256(b"amoeba/tensor/worm-weights/v2" + weights).hexdigest())
        for imbalance, quotes in [(32768, [(99, 4), (104, 1)]), (-32768, [(96, 1), (101, 4)])]:
            ticks = self.invoke("run", "--imbalance", imbalance, "--ticks", 3)["ticks"]
            self.assertEqual(len(ticks), 3)
            for n, row in enumerate(ticks, 1):
                self.assertEqual((row["tick"], row["status"], row["return_value"], row["units_used"]),
                                 (n, 0, n, 150))
                state = struct.pack("<Q", n)
                self.assertEqual(row["state_hex"], state.hex())
                self.assertEqual(row["leaf_hash"], hashlib.sha256(
                    b"amoeba/tensor/worm-state/v2" + image[:152] + state).hexdigest())
                for side, intent in enumerate(row["intents"]):
                    self.assertEqual((intent["action"], intent["side"], intent["flags"],
                                      intent["client_order_id"]), (1, side, 1, side + 1))
                self.assertEqual([(i["price"], i["size"]) for i in row["intents"]], quotes)

    def test_core_b_price_grid(self):
        for mid, bid, ask in [(200000, 198000, 202000), (200001, 198000, 204000),
                              (1, 2000, 4000)]:
            for score, price in [(1, bid), (-1, ask)]:
                self.verify(compile_tree_strategy(leaf(score), tick_size=2000))
                row, = self.invoke("run", "--mid", mid)["ticks"]
                self.assertEqual(row["intents"][-1]["price"], price)

        self.verify(compile_mlp_market_maker(LAYERS, softmax=True, tick_size=2000))
        for mid, expected in [(200000, [198000, 208000]), (200001, [198000, 210000]),
                              ((1 << 63) - 1, [9223372036854772000, 9223372036854774000])]:
            row, = self.invoke("run", "--mid", mid, "--imbalance", 32768)["ticks"]
            self.assertEqual([i["price"] for i in row["intents"]], expected)

        for compiler, model in [(compile_mlp_market_maker, LAYERS), (compile_tree_strategy, leaf(1))]:
            with self.assertRaisesRegex(ValueError, "tick_size"):
                compiler(model, tick_size=0)

    def test_singleton_softmax(self):
        with self.assertRaisesRegex(ValueError, "at least two outputs"):
            compile_mlp_market_maker([([[1, 0, 0, 0]], "TANH", 0)], softmax=True)

    def test_three_tree_ensemble(self):
        trees = [
            split(0, -1, leaf(-3), split(0, 0, leaf(0), leaf(3))),
            split(1, 2, leaf(1), leaf(2)),
            split(2, 0, split(3, 0, split(1, 2, split(0, 0, leaf(-1), leaf(-2)),
                                            leaf(-4)), leaf(-8)), leaf(-16)),
        ]
        image = compile_tree_strategy(trees, tier=2)
        self.verify(image)
        for imbalance, score, side in [(1, 2, 0), (-1, -3, 1), (0, 0, None)]:
            row, = self.invoke("run", "--imbalance", imbalance)["ticks"]
            self.assertEqual((row["status"], row["return_value"]), (0, score))
            intents = row["intents"]
            self.assertEqual([(i["action"], i["target_order_id"]) for i in intents[:2]], [(2, 1), (2, 2)])
            self.assertTrue(all(i[k] == 0 for i in intents[:2]
                                for k in ("side", "flags", "price", "size", "client_order_id")))
            expected = [] if side is None else [(1, side, 99 + 2 * side, 1, 1)]
            self.assertEqual([(i["action"], i["side"], i["price"], i["size"], i["flags"])
                              for i in intents[2:]], expected)

    def test_assembled_ema_inventory(self):
        a = WormAsm()
        a.load_const64(1, STATE).emit("LD64", 8, 1, 0).emit("LD64", 9, 14, CTX.MID_PRICE)
        # Smooth toward the inventory-adjusted mid twice per tick. The first tick seeds at mid.
        a.emit("JNZ", 8, "seeded").emit("MOV", 8, 9).label("seeded")
        a.emit("LD64", 10, 14, CTX.POSITION_LOTS).emit("SUB", 9, 9, 10).load_const64(7, 2)
        a.emit("LOOP_BEGIN", 2).emit("SUB", 0, 9, 8).emit("DIV", 0, 0, 7)
        a.emit("ADD", 8, 8, 0).emit("LOOP_END").emit("ST64", 1, 8, 0)
        a.load_const64(15, SCRATCH).load_const64(0, 0x100010001).emit("ST64", 15, 0, 0)
        a.emit("ST64", 15, 8, 16).load_const64(0, 1).emit("ST64", 15, 0, 24)
        a.emit("EMIT_ORDER", 15).emit("MOV", 0, 8).emit("HALT")
        self.verify(pack_image(a, state_len=8))
        rows = self.invoke("run", "--mid", 100, "--position", 16, "--ticks", 3)["ticks"]
        self.assertEqual([r["return_value"] for r in rows], [88, 85, 85])
        for row in rows:
            value = row["return_value"]
            self.assertEqual(row["status"], 0)
            self.assertEqual(row["state_hex"], value.to_bytes(8, "little").hex())
            self.assertEqual(row["intents"][0]["price"], value)

    def test_canonical_context(self):
        fields = [CTX.MID_PRICE, CTX.SPREAD, CTX.IMBALANCE_Q16, CTX.BIDS, CTX.BIDS + 8,
                  CTX.ASKS, CTX.ASKS + 8, CTX.ORACLE_MARK_PRICE, CTX.POSITION_LOTS,
                  CTX.ENTRY_PRICE, CTX.COLLATERAL, CTX.EQUITY, CTX.TICK]
        a = WormAsm().load_const64(1, STATE)
        for n, field in enumerate(fields):
            a.emit("LD64", 0, 14, field).emit("ST64", 1, 0, 8 * n)
        self.verify(pack_image(a.emit("HALT"), state_len=8 * len(fields)))
        for spread, imbalance, bid, ask in [(3, -1, 99, 102), (-3, 65535, 102, 99),
                                           (0, 65536, 100, 0), (0, -65536, 0, 100)]:
            row, = self.invoke("run", "--spread", spread, "--imbalance", imbalance,
                               "--position", -3, "--collateral", -5)["ticks"]
            self.assertEqual(row["status"], 0)
            self.assertEqual(struct.unpack("<13q", bytes.fromhex(row["state_hex"])),
                             (100, spread, imbalance, bid, 65536 + imbalance, ask, 65536 - imbalance,
                              100, -3, 100, -5, -5, 1))
        for mid in (1, (1 << 63) - 1):
            row, = self.invoke("run", "--mid", mid)["ticks"]
            fields = struct.unpack("<13q", bytes.fromhex(row["state_hex"]))
            self.assertEqual(fields[:4], (mid, 0, 0, mid))
        self.assertEqual(self.invoke("run", "--ticks", 0), {"ticks": []})
        for args in [("--imbalance", 65537), ("--spread", 1, "--imbalance", 65536),
                     ("--mid", 0), ("--mid", (1 << 63)-1, "--spread", 3), ("--ticks", -1)]:
            self.invoke("run", *args, valid=False)

    def test_fault_rolls_back(self):
        a = WormAsm().load_const64(1, STATE).emit("LD64", 0, 1, 0)
        a.emit("ST64", 1, 3, 0).emit("JZ", 0, "ok").emit("ST64", 14, 3, 0)
        self.verify(pack_image(a.label("ok").emit("HALT"), state_len=8))
        rows = self.invoke("run", "--ticks", 3)["ticks"]
        self.assertEqual([r["status"] for r in rows], [0, 3, 3])
        self.assertEqual({r["state_hex"] for r in rows}, {"0100000000000000"})
        self.assertEqual(len({r["leaf_hash"] for r in rows}), 1)

    def test_invalid_upload(self):
        good = pack_image(WormAsm().emit("HALT"), b"weights")
        for offset in (48, 80, 144, 152, -1):
            corrupt = bytearray(good)
            corrupt[offset] ^= 1
            self.path.write_bytes(corrupt)
            self.assertFalse(self.invoke("verify", valid=False)["ok"])
        for bad in (good[:-1], good+b"!", good[:151], pack_image(b"\xff" * 8),
                    pack_image(bytes.fromhex("4201000000000000"))):
            self.path.write_bytes(bad)
            self.assertFalse(self.invoke("verify", valid=False)["ok"])
            self.invoke("run", valid=False)

    def test_assembler_and_tier_boundaries(self):
        a = WormAsm().load_const64(0, 0xFEDCBA9880000000).emit("HALT")
        self.verify(pack_image(a))
        self.assertEqual(self.invoke("run")["ticks"][0]["return_value"], 0xFEDCBA9880000000 - 2**64)
        for a in (WormAsm().emit("JMP", "missing"), WormAsm().label("back").emit("JMP", "back"),
                  WormAsm().emit("LOOP_BEGIN", 1).emit("JMP", "out").emit("LOOP_END").label("out")):
            with self.assertRaises(ValueError):
                a.emit("HALT").assemble()
        for tier, cap, state in [(1, 32768, 4096), (2, 262144, 16384)]:
            a = WormAsm().emit("HALT")
            self.verify(pack_image(a, bytes(cap-8), tier=tier, state_len=state))
            for extra_byte, extra_state in [(1, 0), (0, 1)]:
                with self.assertRaises(ValueError):
                    pack_image(a, bytes(cap-8+extra_byte), tier=tier, state_len=state+extra_state)

    def test_all_opcodes_against_reference_verifier(self):
        a = WormAsm().emit("JMP", "finish")
        for op in ("ADD SUB MUL DIV MOD AND OR XOR SHL SHR_U SAR SADD SSUB SMUL Q16_MUL "
                   "CMPEQ CMPNE CMPLT CMPLE CMPGT CMPGE").split():
            a.emit(op, 15, 3, 12)
        a.emit("CLAMP", 4, 5, 6, -7).emit("MOV", 3, 4).emit("MOVI", 5, 6).emit("MOVI_HI", 7, 8)
        for op in ("LD8", "LD8U", "LD16", "LD32", "LD64", "ST8", "ST16", "ST32", "ST64"):
            a.emit(op, 3, 12, -16)
        a.emit("JZ", 0, "finish").emit("JNZ", 15, "finish")
        a.emit("LOOP_BEGIN", 3).emit("PRECOMPILE", 4).emit("LOOP_END").emit("EMIT_ORDER", 8)
        a.label("finish").emit("HALT")
        code = a.assemble()
        self.assertEqual(code[8:16], bytes.fromhex("013f0c0000000000"))
        self.assertIn(bytes.fromhex("10540600f9ffffff"), code)
        self.assertIn(bytes.fromhex("24c30000f0ffffff"), code)
        self.assertIn(bytes.fromhex("28300c00f0ffffff"), code)
        self.assertIn(bytes.fromhex("4100000400000000"), code)
        self.verify(pack_image(a))
        self.assertEqual(self.invoke("run")["ticks"][0]["units_used"], 2)

    def test_depth_and_model_validation(self):
        tree = leaf(7)
        for _ in range(16):
            tree = split(0, 0, tree, leaf(-1))
        self.verify(compile_tree_strategy(tree))
        self.assertEqual(self.invoke("run")["ticks"][0]["return_value"], 7)
        for invalid in ([], split(0, 0, tree, leaf(0)), split(4, 0, leaf(0), leaf(0))):
            with self.assertRaises(ValueError):
                compile_tree_strategy(invalid)
        for layers in ([], [([[1, 2]], "RELU", 0)], [([[0]*4], "TANH", -1)],
                       [([[float("nan")]*4], "RELU", None)]):
            with self.assertRaises(ValueError):
                compile_mlp_market_maker(layers)

    def test_int8_arrays_and_shift_override(self):
        class Array:
            def tolist(self):
                return [[0, 0, -128, 0], [0, 0, 127, 0]]
        for activation in ("RELU", "SILU", "SIGMOID"):
            image = compile_mlp_market_maker([(Array(), activation, 7)])
            self.verify(image)
            self.assertEqual(image[-8:], bytes([0, 0, 128, 0, 0, 0, 127, 0]))
            self.assertEqual(self.invoke("run", "--position", -4)["ticks"][0]["status"], 0)


if __name__ == "__main__":
    unittest.main()
