"""The AMBA spot market's two production worms (Worm VM v2 on the unified chain's spot section; release/docs/worm.md
section 6.8): the house maker's ladder and the arb.

Both price from the context's mark only: on a spot section `ORACLE_MARK_PRICE` is the grid price nearest the
section's committed Meteora sample (USDC atoms a lot, `lo + mark x step`). Their parameters are their weights, which
the owner replaces with `WORM_CONTROL UPDATE_WEIGHTS` (the house's updater follows Meteora's executable prices that
way; see `house_weights`). Every word is a little-endian i64.

**House ladder** (`house_program`, `house_weights`). Run on the house row (its own sub-account; the chain then bounds
every order of it: post-only, bids at most min(target, ref), asks at least max(target, ref), no bids while the
breaker holds). Up to 8 bid levels (client ids 1-8) and 8 ask levels (ids 9-16), level i at `mark - bid_off[i] x step`
and `mark + ask_off[i] x step`, of `lots[i]`. A tick has 8 intents, so the worm works in four phases, one a tick:

  0 bids PLACE   (only while it holds fewer orders than its levels: a PLACE whose id still rests is rejected,
                  so only the missing levels come back)
  1 MODIFY       (one side whose key, the mark and weights' version of its last MODIFY, is stale)
  2 asks PLACE   (as 0)
  3 MODIFY       (as 1)

A MODIFY phase moves the side moving away from the other first: the asks when the mark rose past their key, else the
bids. Moving the bids up first would cross the house's own asks still at the old prices, and the chain drops a
crossing post-only order.

Every 64th tick forgets both keys, so an order a MODIFY could not move (outside the bounds at that moment) is moved
again. A level whose price is not positive is skipped.

**Arb** (`arb_program`, `arb_weights`). Takes only, immediate-or-cancel: a bid at `mark - buy_edge x step` when the
best ask is at or below it, an ask at `mark + sell_edge x step` when the best bid is at or above it, each at most
`max_lots`, a bid at most what its USDC pays at that limit, an ask at most the AMBA lots it holds. The program raises
an edge below 1 to 1, so every limit is at least one tick through the mark. That keeps it off the house's orders by the
chain's own rules: the mark is the tick nearest `ref` (ties up), so `cost(mark - 1) < ref <= max(target, ref)`, the
least a house ask may be, and `cost(mark + 1) > ref >= min(target, ref)`, the most a house bid may be; a batch fills
nothing beyond its limit. A limit off the grid (weights' step stale after a ROLL rescaled it) is refused at staging.
"""
import hashlib
import struct

from worm_sdk import CTX, SCRATCH, STATE, WEIGHTS, WormAsm, pack_image

LEVELS = 8
POST_ONLY, IOC = 1, 2
PLACE, MODIFY = 1, 3
BID, ASK = 0, 1

# House weights: version, step, levels, then bid offsets, bid lots, ask offsets, ask lots (8 each).
H_VERSION, H_STEP, H_LEVELS = 0, 8, 16
H_BID_OFF, H_BID_LOTS, H_ASK_OFF, H_ASK_LOTS = 24, 24 + 64, 24 + 128, 24 + 192
HOUSE_WEIGHTS_LEN = 24 + 256
# House state: phase counter, bids' (mark, version), asks' (mark, version).
S_PHASE, S_BID_MARK, S_BID_VER, S_ASK_MARK, S_ASK_VER = 0, 8, 16, 24, 32
HOUSE_STATE_LEN = 40

# Arb weights: version, step, buy edge, sell edge, max lots, enabled (bit 0 buy, bit 1 sell).
A_VERSION, A_STEP, A_BUY_EDGE, A_SELL_EDGE, A_MAX_LOTS, A_ENABLED = 0, 8, 16, 24, 32, 40
ARB_WEIGHTS_LEN = 48

# Registers: r14 stays 0 (the context's base), r15 the weights, r13 the intent record in scratch, r12 the state.
INTENT = SCRATCH


def _intent(a, action, side, flags, client, price_reg, size_reg):
    """Write one intent at r13 and emit it. MODIFY targets its own client id (a worm order's id is its client id)."""
    a.load_const64(1, action | side << 8 | flags << 16 | client << 32).emit('ST64', 13, 1, 0)
    a.load_const64(1, client if action == MODIFY else 0).emit('ST64', 13, 1, 8)
    a.emit('ST64', 13, price_reg, 16).emit('ST64', 13, size_reg, 24).emit('EMIT_ORDER', 13)


def house_program():
    a = WormAsm()
    op = a.emit
    a.load_const64(15, WEIGHTS).load_const64(13, INTENT).load_const64(12, STATE)
    # r2 = mark price, r3 = step, r4 = levels (clamped to 0..8), r5 = version.
    op('LD64', 2, 14, CTX.ORACLE_MARK_PRICE).emit('LD64', 3, 15, H_STEP)
    op('LD64', 4, 15, H_LEVELS).emit('CLAMP', 4, 4, 14, LEVELS)
    op('LD64', 5, 15, H_VERSION)
    # r6 = the phase (counter & 3); the counter advances every tick.
    op('LD64', 6, 12, S_PHASE)
    a.load_const64(1, 1).emit('ADD', 7, 6, 1).emit('ST64', 12, 7, S_PHASE)
    # Every 64th tick: forget both keys.
    a.load_const64(1, 63).emit('AND', 1, 6, 1).emit('JNZ', 1, 'keep')
    op('ST64', 12, 14, S_BID_MARK).emit('ST64', 12, 14, S_BID_VER)
    op('ST64', 12, 14, S_ASK_MARK).emit('ST64', 12, 14, S_ASK_VER)
    a.label('keep')
    a.load_const64(1, 3).emit('AND', 6, 6, 1)
    # Odd phases MODIFY. r8 = bids stale, r9 = asks stale.
    a.load_const64(1, 1).emit('AND', 1, 6, 1).emit('JZ', 1, 'place')
    op('LD64', 1, 12, S_BID_MARK).emit('CMPNE', 8, 1, 2)
    op('LD64', 1, 12, S_BID_VER).emit('CMPNE', 1, 1, 5).emit('OR', 8, 8, 1)
    op('LD64', 1, 12, S_ASK_MARK).emit('CMPNE', 9, 1, 2)
    op('LD64', 1, 12, S_ASK_VER).emit('CMPNE', 1, 1, 5).emit('OR', 9, 9, 1)
    # Asks first when they are stale and either the bids are not or the mark rose past the asks' key.
    op('JZ', 9, 'modify_bids_if')
    op('JZ', 8, 'modify_asks')
    op('LD64', 1, 12, S_ASK_MARK).emit('CMPGT', 1, 2, 1).emit('JNZ', 1, 'modify_asks')
    op('JMP', 'modify_bids')
    a.label('modify_bids_if')
    op('JZ', 8, 'done')
    a.label('modify_bids')
    op('ST64', 12, 2, S_BID_MARK).emit('ST64', 12, 5, S_BID_VER)
    _side(a, BID, MODIFY, 'mb')
    op('JMP', 'done')
    a.label('modify_asks')
    op('ST64', 12, 2, S_ASK_MARK).emit('ST64', 12, 5, S_ASK_VER)
    _side(a, ASK, MODIFY, 'ma')
    op('JMP', 'done')
    # Even phases PLACE, only while it holds fewer than 2 x levels orders: phase 0 the bids, 2 the asks.
    a.label('place')
    op('ADD', 8, 4, 4).emit('LD32', 9, 14, CTX.OPEN_ORDERS).emit('CMPLT', 9, 9, 8).emit('JZ', 9, 'done')
    op('JNZ', 6, 'place_asks')
    _side(a, BID, PLACE, 'pb')
    op('JMP', 'done')
    a.label('place_asks')
    _side(a, ASK, PLACE, 'pa')
    a.label('done')
    op('LD64', 0, 12, S_PHASE).emit('HALT')
    return a.assemble()


def _side(a, side, action, tag):
    """One side's levels (r2 mark, r3 step, r4 levels): each with positive lots and a positive price."""
    op = a.emit
    off_at, lots_at = (H_BID_OFF, H_BID_LOTS) if side == BID else (H_ASK_OFF, H_ASK_LOTS)
    for i in range(LEVELS):
        a.load_const64(1, i).emit('CMPLT', 1, 1, 4).emit('JZ', 1, f'{tag}_end')
        op('LD64', 11, 15, lots_at + 8 * i).emit('CMPGT', 1, 11, 14).emit('JZ', 1, f'{tag}_{i}')
        op('LD64', 10, 15, off_at + 8 * i).emit('MUL', 10, 10, 3)
        op('SUB' if side == BID else 'ADD', 10, 2, 10)
        op('CMPGT', 1, 10, 14).emit('JZ', 1, f'{tag}_{i}')
        _intent(a, action, side, POST_ONLY, 1 + i + (LEVELS if side == ASK else 0), 10, 11)
        a.label(f'{tag}_{i}')
    a.label(f'{tag}_end')


def arb_program():
    a = WormAsm()
    op = a.emit
    a.load_const64(15, WEIGHTS).load_const64(13, INTENT)
    # r2 = mark, r3 = step, r4 = enabled bits, r5 = max lots.
    op('LD64', 2, 14, CTX.ORACLE_MARK_PRICE).emit('LD64', 3, 15, A_STEP)
    op('LD64', 4, 15, A_ENABLED).emit('LD64', 5, 15, A_MAX_LOTS)
    op('CMPGT', 1, 3, 14).emit('JZ', 1, 'done')
    op('CMPGT', 1, 5, 14).emit('JZ', 1, 'done')
    a.load_const64(6, 1)                                           # r6 = 1, an edge's floor
    # Buy: limit r10 = mark - max(buy_edge, 1) x step, when the best ask is at or below it.
    op('AND', 1, 4, 6).emit('JZ', 1, 'sell')
    op('LD32', 1, 14, CTX.ASK_LEVELS).emit('JZ', 1, 'sell')
    op('LD64', 10, 15, A_BUY_EDGE).emit('CLAMP', 10, 10, 6, 1 << 20).emit('MUL', 10, 10, 3).emit('SUB', 10, 2, 10)
    op('CMPGT', 1, 10, 14).emit('JZ', 1, 'sell')
    op('LD64', 7, 14, CTX.ASKS).emit('CMPLE', 1, 7, 10).emit('JZ', 1, 'sell')
    # Size: min(max lots, USDC / limit).
    op('LD64', 11, 14, CTX.COLLATERAL).emit('DIV', 11, 11, 10)
    op('CMPLT', 1, 5, 11).emit('JZ', 1, 'buy_size')
    op('MOV', 11, 5)
    a.label('buy_size')
    op('CMPGT', 1, 11, 14).emit('JZ', 1, 'sell')
    _intent(a, PLACE, BID, IOC, 1, 10, 11)
    # Sell: limit r10 = mark + max(sell_edge, 1) x step, when the best bid is at or above it.
    a.label('sell')
    a.load_const64(6, 2)
    op('AND', 1, 4, 6).emit('JZ', 1, 'done')
    a.load_const64(6, 1)
    op('LD32', 1, 14, CTX.BID_LEVELS).emit('JZ', 1, 'done')
    op('LD64', 10, 15, A_SELL_EDGE).emit('CLAMP', 10, 10, 6, 1 << 20).emit('MUL', 10, 10, 3).emit('ADD', 10, 2, 10)
    op('LD64', 7, 14, CTX.BIDS).emit('CMPGE', 1, 7, 10).emit('JZ', 1, 'done')
    # Size: min(max lots, AMBA lots held).
    op('LD64', 11, 14, CTX.POSITION_LOTS)
    op('CMPLT', 1, 5, 11).emit('JZ', 1, 'sell_size')
    op('MOV', 11, 5)
    a.label('sell_size')
    op('CMPGT', 1, 11, 14).emit('JZ', 1, 'done')
    _intent(a, PLACE, ASK, IOC, 2, 10, 11)
    a.label('done').emit('HALT')
    return a.assemble()


def house_weights(version, step, bids, asks):
    """bids, asks: up to 8 (offset ticks from the mark, lots) each, nearest first. `levels` is the longer list's
    length; a level with 0 lots (or none on its side) is skipped there. Give both sides the same count: the PLACE
    phases run while the worm holds fewer than 2 x levels orders, harmless but busier."""
    if len(bids) > LEVELS or len(asks) > LEVELS:
        raise ValueError('at most 8 levels a side')
    if step <= 0 or any(o < 0 or n < 0 for o, n in bids + asks):
        raise ValueError('step must be positive; offsets and lots not negative')
    pad = lambda xs: list(xs) + [(0, 0)] * (LEVELS - len(xs))  # noqa: E731
    b, s = pad(bids), pad(asks)
    words = [version, step, max(len(bids), len(asks))]
    words += [o for o, _ in b] + [n for _, n in b] + [o for o, _ in s] + [n for _, n in s]
    return struct.pack(f'<{len(words)}q', *words)


def arb_weights(version, step, buy_edge, sell_edge, max_lots, buy=True, sell=True):
    if step <= 0 or max_lots <= 0:
        raise ValueError('step and max_lots must be positive')
    return struct.pack('<6q', version, step, buy_edge, sell_edge, max_lots, int(buy) | int(sell) << 1)


def owner_id(chain, market, slot):
    """The header's owner (coreb/registry.rs owner_id): H("amoeba/tensor/worm-owner/v2" || chain id || market u32 ||
    the owner's account u32)."""
    return hashlib.sha256(b'amoeba/tensor/worm-owner/v2' + bytes(chain) + struct.pack('<II', market, slot)).digest()


def house_image(weights, **header):
    return pack_image(house_program(), weights, state_len=HOUSE_STATE_LEN, **header)


def arb_image(weights, **header):
    return pack_image(arb_program(), weights, **header)
