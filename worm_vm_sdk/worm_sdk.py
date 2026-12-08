"""Offline assembler and strategy compilers for the Worm VM v2 wire format."""

import hashlib
import math
import struct
from enum import IntEnum


WEIGHTS, STATE, SCRATCH = 0x40000000, 0x80000000, 0xC0000000
HEADER = struct.Struct("<Q32sQ32s32sQHBBIIIq8x")
TREE_NODE = struct.Struct("<HHiHHi")
TIERS = {1: (32768, 4096), 2: (262144, 16384)}
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1


class CTX(IntEnum):
    MARKET = TICK = 0
    MARKET_ID = 8
    RESERVED0 = 12
    BLOCK_HASH = 16
    ORACLE_MARK_PRICE = 48
    FUNDING_RATE_BPS = 56
    MID_PRICE = 64
    SPREAD = 72
    IMBALANCE_Q16 = 80
    LAST_TRADE_PRICE = 88
    LAST_TRADE_SIZE = 96
    BID_LEVELS = 104
    ASK_LEVELS = 108
    BIDS = 112
    ASKS = 496
    TRADES = 880
    ACCOUNT = COLLATERAL = 1072
    POSITION_LOTS = 1080
    ENTRY_PRICE = 1088
    EQUITY = 1096
    OPEN_ORDERS = 1104
    ACCOUNT_PAD = 1108


# Operand order is the order of used fields in the ISA table (D, A, B, X, I).
_OPS = {}
for _start, _fields, _names in [
    (0x01, "dab", "ADD SUB MUL DIV MOD AND OR XOR SHL SHR_U SAR SADD SSUB SMUL Q16_MUL"),
    (0x10, "dabi", "CLAMP"), (0x11, "da", "MOV"), (0x12, "di", "MOVI MOVI_HI"),
    (0x14, "dab", "CMPEQ CMPNE CMPLT CMPLE CMPGT CMPGE"),
    (0x20, "dai", "LD8 LD8U LD16 LD32 LD64"), (0x25, "abi", "ST8 ST16 ST32 ST64"),
    (0x30, "i", "JMP"), (0x31, "ai", "JZ JNZ"), (0x33, "i", "LOOP_BEGIN"),
    (0x34, "", "LOOP_END"), (0x40, "a", "EMIT_ORDER"), (0x41, "x", "PRECOMPILE"),
    (0x42, "", "HALT"),
]:
    for _code, _name in enumerate(_names.split(), _start):
        _OPS[_name] = (_code, _fields)


def _integer(value, low, high, name):
    if not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


class WormAsm:
    """emit(opcode, *operands), label(name), load_const64(dst, value), assemble()."""

    def __init__(self):
        self._words = []
        self._labels = {}

    def label(self, name):
        if not isinstance(name, str) or not name or name in self._labels:
            raise ValueError(f"invalid or duplicate label {name!r}")
        self._labels[name] = len(self._words)
        return self

    def emit(self, op, *args):
        op = op.upper()
        if op not in _OPS:
            raise ValueError(f"unknown opcode {op}")
        _, fields = _OPS[op]
        if len(args) != len(fields):
            raise ValueError(f"{op} expects operands {fields!r}")
        for field, value in zip(fields, args):
            if field in "dab":
                _integer(value, 0, 15, "register")
            elif field == "x":
                _integer(value, 1, 4, "precompile id")
            elif not (op in ("JMP", "JZ", "JNZ") and isinstance(value, str)):
                _integer(value, I32_MIN, I32_MAX, "immediate")
        self._words.append((op, dict(zip(fields, args))))
        return self

    def load_const64(self, dst, value):
        _integer(value, -(1 << 63), (1 << 64) - 1, "64-bit constant")
        low, high = struct.unpack("<ii", struct.pack("<Q", value % (1 << 64)))
        self.emit("MOVI", dst, low)
        if high != low >> 31:
            self.emit("MOVI_HI", dst, high)
        return self

    def assemble(self):
        if not self._words or self._words[-1][0] != "HALT":
            raise ValueError("program must end in HALT")
        code, stack, scopes, branches = bytearray(), [], [], []
        for pc, (op, args) in enumerate(self._words):
            imm = args.get("i", 0)
            scopes.append(tuple(stack))
            if op in ("JMP", "JZ", "JNZ"):
                if isinstance(imm, str):
                    if imm not in self._labels:
                        raise ValueError(f"undefined label {imm!r}")
                    imm = self._labels[imm] - pc - 1
                branches.append((pc, pc + 1 + imm))
            elif op == "LOOP_BEGIN":
                if imm < 1 or len(stack) >= 4:
                    raise ValueError("invalid loop count or nesting")
                stack.append(pc)
            elif op == "LOOP_END":
                if not stack:
                    raise ValueError("unmatched LOOP_END")
                stack.pop()
            code.extend(struct.pack("<BBBBi", _OPS[op][0], args.get("d", 0) | args.get("a", 0) << 4,
                                    args.get("b", 0), args.get("x", 0), imm))
        if stack:
            raise ValueError("unmatched LOOP_BEGIN")
        for pc, target in branches:
            if not pc < target < len(scopes) or scopes[pc] != scopes[target]:
                raise ValueError(f"invalid forward branch from {pc} to {target}")
        return bytes(code)


def pack_image(code, weights=b"", *, worm_id=1, tier=1, state_len=0, owner_account=bytes(32),
               staked_amba=0, max_position_notional=(1 << 64) - 1, max_drawdown_bps=10000,
               active=1, peak_equity=0):
    """Pack canonical header || code || weights. Raw code can be checked with the Rust CLI."""
    code = code.assemble() if isinstance(code, WormAsm) else bytes(code)
    weights = bytes(weights)
    _integer(tier, 1, 2, "tier")
    image_limit, state_limit = TIERS[tier]
    if not code or len(code) % 8 or len(code) + len(weights) > image_limit:
        raise ValueError("invalid code length or code + weights over tier limit")
    _integer(state_len, 0, state_limit, "state length")
    _integer(active, 0, 1, "active")
    _integer(max_drawdown_bps, 0, 10000, "max drawdown bps")
    if len(owner_account) != 32:
        raise ValueError("owner account must be 32 bytes")

    def digest(section, data):
        return hashlib.sha256(b"amoeba/tensor/worm-" + section + b"/v2" + data).digest()

    header = HEADER.pack(worm_id, bytes(owner_account), staked_amba, digest(b"code", code),
                         digest(b"weights", weights), max_position_notional, max_drawdown_bps,
                         tier, active, len(code), len(weights), state_len, peak_equity)
    return header + code + weights


# r14 stays zero (context base). r15 addresses the output record. The vectors at
# scratch+0/+256 alternate; scratch+512 holds up to 256 u16 probabilities.
_PLACE = SCRATCH + 1024
_CANCEL = _PLACE + 48


def _features(a, dense):
    a.load_const64(1, SCRATCH)
    a.load_const64(7, -128 if dense else I32_MIN)
    for idx, offset in enumerate((CTX.IMBALANCE_Q16, CTX.SPREAD, CTX.POSITION_LOTS, CTX.MID_PRICE)):
        a.emit("LD64", 8, 14, offset)
        if idx == 0 and dense:
            a.load_const64(9, 2048).emit("DIV", 8, 8, 9)  # Q16 to the LUT's Q5 scale
        if idx == 3:
            a.emit("LD64", 9, 14, CTX.ORACLE_MARK_PRICE).emit("SSUB", 8, 8, 9)
        a.emit("CLAMP", 8, 8, 7, 127 if dense else I32_MAX)
        a.emit("ST8" if dense else "ST32", 1, 8, idx if dense else 4 * idx)


def _cancel_quotes(a):
    a.load_const64(15, _CANCEL).load_const64(12, 2).emit("ST8", 15, 12, 0)
    for order_id in (1, 2):
        a.load_const64(12, order_id).emit("ST64", 15, 12, 8).emit("EMIT_ORDER", 15)


def _place(a, side, tick_size):
    """r8 = price offset, r9 = size. Scratch starts zero, including reserved bytes."""
    a.load_const64(15, _PLACE)
    a.load_const64(12, 1 | side << 8 | 1 << 16 | (1 + side) << 32).emit("ST64", 15, 12, 0)
    a.emit("LD64", 11, 14, CTX.MID_PRICE)
    if tick_size != 1:
        # Work in grid indices so neither scaling the offset nor rounding up can overflow.
        a.load_const64(13, tick_size)
        if side:
            # ceil(mid / tick_size) = (mid - 1) / tick_size + 1 for positive mid.
            a.load_const64(12, 1).emit("SUB", 11, 11, 12)
        a.emit("DIV", 11, 11, 13)
        if side:
            a.emit("ADD", 11, 11, 12)
    a.emit("SADD" if side else "SSUB", 11, 11, 8)
    if not side:
        a.emit("CMPGT", 12, 11, 14).emit("JNZ", 12, "positive_bid")
        a.load_const64(11, 1).label("positive_bid")
    if tick_size != 1:
        if side:
            a.load_const64(12, ((1 << 63) - 1) // tick_size)
            a.emit("CMPGT", 7, 11, 12).emit("JZ", 7, "ask_in_range")
            a.emit("MOV", 11, 12).label("ask_in_range")
        a.emit("MUL", 11, 11, 13)
    a.emit("ST64", 15, 11, 16).emit("ST64", 15, 9, 24).emit("EMIT_ORDER", 15)


_ACTIVATIONS = {"RELU": 0, "GELU": 1, "SILU": 2, "SIGMOID": 3, "TANH": 4}


def _quantize(matrix, inputs):
    if hasattr(matrix, "tolist"):
        matrix = matrix.tolist()
    rows = [list(row) for row in matrix]
    _integer(len(rows), 1, 256, "MATMUL output width")
    if any(len(row) != inputs for row in rows):
        raise ValueError(f"each weight row must have {inputs} inputs")
    values = [x for row in rows for x in row]
    if all(isinstance(x, int) for x in values):
        return bytes(_integer(x, -128, 127, "int8 weight") & 255 for x in values), len(rows), 0
    if any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in values):
        raise ValueError("weights must be finite numbers")
    peak = max(map(abs, values))
    # Largest supported exponent that fits the peak, including subnormal floats.
    shift = 0
    if 0 < peak <= 127:
        while shift < 31 and peak * (1 << (shift + 1)) <= 127:
            shift += 1
    scale = 1 << shift
    blob = bytes(round(max(-127, min(127, x * scale))) & 255 for x in values)
    return blob, len(rows), shift


def compile_mlp_market_maker(layers, *, softmax=False, tick_size: int = 1, **header):
    """Compile (N x K weights, activation, shift override or None) layers into an image."""
    _integer(tick_size, 1, (1 << 63) - 1, "tick_size")
    a, weights = WormAsm(), bytearray()
    _features(a, dense=True)
    inputs, source, dest = 4, SCRATCH, SCRATCH + 256
    for matrix, activation, override in layers:
        blob, outputs, shift = _quantize(matrix, inputs)
        if override is not None:
            shift = _integer(override, 0, 31, "requantization shift")
        activation = activation.upper()
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation}")
        for reg, val in enumerate((source, WEIGHTS + len(weights), dest, 1, outputs, inputs, shift), 1):
            a.load_const64(reg, val)
        a.emit("PRECOMPILE", 1)
        a.load_const64(1, dest).load_const64(2, outputs).load_const64(3, _ACTIVATIONS[activation])
        a.emit("PRECOMPILE", 2)
        weights.extend(blob)
        inputs, source, dest = outputs, dest, source
    if not weights:
        raise ValueError("at least one layer is required")
    if softmax:
        if inputs == 1:
            raise ValueError("softmax requires at least two outputs; a singleton always returns 65535")
        a.load_const64(1, source).load_const64(2, SCRATCH + 512)
        a.load_const64(3, inputs).load_const64(4, 0).emit("PRECOMPILE", 3)
        source = SCRATCH + 512

    a.emit("LD32", 12, 14, CTX.OPEN_ORDERS).emit("JZ", 12, "quotes")
    _cancel_quotes(a)
    a.label("quotes").load_const64(6, source)
    for side in (0, 1):
        index = side if inputs > 1 else 0
        if softmax:
            a.emit("LD16", 8, 6, 2 * index).load_const64(7, 65535).emit("AND", 8, 8, 7)
            a.load_const64(7, 14)
        else:
            a.emit("LD8", 8, 6, index).load_const64(7, 128).emit("ADD", 8, 8, 7)
            a.load_const64(7, 6)
        a.emit("SHR_U", 8, 8, 7)  # score bucket 0..3
        if inputs == 1 and side:
            a.load_const64(7, 3).emit("SUB", 8, 7, 8)
        a.load_const64(7, 1).emit("ADD", 9, 8, 7)
        a.load_const64(7, 4).emit("SUB", 8, 7, 8)
        _place(a, side, tick_size)
    a.load_const64(1, STATE).emit("LD64", 0, 1, 0)
    a.load_const64(7, 1).emit("ADD", 0, 0, 7).emit("ST64", 1, 0, 0).emit("HALT")
    header.setdefault("state_len", 8)
    if header["state_len"] < 8:
        raise ValueError("MLP tick counter requires eight state bytes")
    return pack_image(a, weights, **header)


def _pack_tree(root):
    nodes, depth = [], 0

    def visit(node, level):
        nonlocal depth
        if level > 16 or not isinstance(node, dict):
            raise ValueError("expected a tree node within depth 16")
        index = _integer(len(nodes), 0, 65535, "tree node index")
        nodes.append(None)
        depth = max(depth, level)
        if set(node) == {"leaf"}:
            leaf = _integer(node["leaf"], I32_MIN, I32_MAX, "leaf")
            nodes[index] = TREE_NODE.pack(0, 1, 0, 0, 0, leaf)
        elif set(node) == {"feature", "threshold", "left", "right"}:
            feature = _integer(node["feature"], 0, 3, "feature")
            threshold = _integer(node["threshold"], I32_MIN, I32_MAX, "threshold")
            left = visit(node["left"], level + 1)
            right = visit(node["right"], level + 1)
            nodes[index] = TREE_NODE.pack(feature, 0, threshold, left, right, 0)
        else:
            raise ValueError("expected leaf or feature/threshold/left/right")
        return index

    visit(root, 0)
    return b"".join(nodes), max(depth, 1)


def compile_tree_strategy(trees, *, tick_size: int = 1, **header):
    """Compile one split/leaf dictionary or a sequence of trees. Return the sum in r0."""
    _integer(tick_size, 1, (1 << 63) - 1, "tick_size")
    a, weights = WormAsm(), bytearray()
    _features(a, dense=False)
    a.load_const64(10, 0)
    for root in [trees] if isinstance(trees, dict) else trees:
        blob, depth = _pack_tree(root)
        a.load_const64(2, WEIGHTS + len(weights)).load_const64(3, depth)
        a.emit("PRECOMPILE", 4).emit("ADD", 10, 10, 0)
        weights.extend(blob)
    if not weights:
        raise ValueError("at least one tree is required")
    _cancel_quotes(a)
    a.emit("JZ", 10, "done")
    a.load_const64(8, 1).load_const64(9, 1)
    a.emit("CMPLT", 12, 10, 14).emit("JNZ", 12, "ask")
    _place(a, 0, tick_size)
    a.emit("JMP", "done").label("ask")
    _place(a, 1, tick_size)
    a.label("done").emit("MOV", 0, 10).emit("HALT")
    return pack_image(a, weights, **header)
