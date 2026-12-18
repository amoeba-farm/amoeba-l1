"""The AMBA price for the credit pool, as the Solana futures program took it (the Meteora
AMBA/SOL pool, as Solana did): a port of futures/programs/futures/src/price_source.rs, read from Solana mainnet
read-only by the gateway and appended to the pool log as `price price=<p> source=meteora slot=<slot>` (credit_gateway;
the pool accepts those lines only with the genesis flag `price_feed=meteora`, docs/markets.md).

- AMBA/SOL: the Meteora DAMM v2 (CP-AMM) pool DxUB19kh..., owned by the DAMM v2 program, token A AMBA (9 decimals),
  token B wrapped SOL. Its sqrt_price is a Q64.64 square root of lamports per AMBA atom. The pool must be trading
  (status 0), active (by slot or by time) and hold liquidity.
- SOL/USD: Pyth's sponsored SOL/USD PriceUpdateV2 account 7UVimffx..., owned by the Pyth Solana Receiver, fully
  verified (every guardian signature), the SOL/USD feed id, its ema_price (Pyth's own ~1 h average), published at most
  PYTH_MAX_AGE = 300 s ago.
- price = sqrt_price^2 * ema * 10^(amba_decimals - 9 + 6 + 6 + exponent) / 2^128, rounded down as the program does
  (USDC atoms per whole AMBA times PRICE_SCALE 10^6).

The pool's own rules are unchanged: the 1 h average, freshness and the first hour (credit.rs §3.3). One sample every
FEED_S seconds (60 to 300; from FEED_S_MIN, 10, with a spot house: its target follows each sample, spot_house.py). What differs from Solana: the program took a sample inside a transaction that held nothing
else; here the gateway reads finalized accounts over RPC (one getMultipleAccounts call a sample), so a sample is what
mainnet finalized at that slot.

  python3 meteora_price.py [RPC]      prints one sample, read-only (default the public mainnet endpoint)
"""
import base64
import json
import sys
import threading
import time
import traceback

DAMM_V2_PROGRAM = 'cpamdpZCGKUy5JxQXB4dcpGPiikHawvSWAd6mEn1sGG'
AMBA_SOL_POOL = 'DxUB19khkvd3FehY8sovQ1FTTcEktPL4CM6yc49coWQH'
AMBA_MINT = 'BxKJN4PKAT2CFhVbsyKzVyCznu5a2n2oVh8Pb2wdDjam'
WSOL_MINT = 'So11111111111111111111111111111111111111112'
PYTH_RECEIVER = 'rec5EKMGg6MxZYaMdyBfgwp4d5rB9T1VQH5pJv5LtFJ'
SOL_USD_FEED = '7UVimffxr9ow1uXYxsr4LHAcV58mLzhmwaeKvJ1pjLiE'
SOL_USD_FEED_ID = bytes.fromhex('ef0d8b6fda2ceba41da15d4095d1da392a0d2f8ed0c6c7bc0f4cfac8c280b56d')
AMBA_DECIMALS, SOL_DECIMALS, USDC_DECIMALS, PRICE_SCALE_DIGITS = 9, 9, 6, 6
PYTH_MAX_AGE = 300
MAINNET_RPC = 'https://api.mainnet-beta.solana.com'

DAMM_POOL_DISCRIMINATOR = bytes([0xf1, 0x9a, 0x6d, 0x04, 0x11, 0xb1, 0x6d, 0xbc])
DAMM_POOL_LEN = 1_112
DAMM_TOKEN_A_MINT, DAMM_TOKEN_B_MINT, DAMM_LIQUIDITY, DAMM_SQRT_PRICE = 168, 200, 360, 456
DAMM_ACTIVATION_POINT, DAMM_ACTIVATION_TYPE, DAMM_POOL_STATUS = 472, 480, 481
PRICE_UPDATE_DISCRIMINATOR = bytes([0x22, 0xf1, 0x23, 0x63, 0x9d, 0x7e, 0xf4, 0xcd])
PRICE_UPDATE_LEN = 134
PYTH_VERIFICATION, PYTH_FULL, PYTH_FEED_ID, PYTH_EXPONENT, PYTH_PUBLISH_TIME, PYTH_EMA_PRICE = 40, 1, 41, 89, 93, 109
U128 = 1 << 128


class Refused(Exception):
    """No sample: an account that is not what it must be, a pool that can't trade, a stale feed."""


def b58(raw):
    import bridge as B
    return B.b58encode(raw)


def read_damm_pool(b):
    if len(b) != DAMM_POOL_LEN or b[:8] != DAMM_POOL_DISCRIMINATOR:
        return None
    return dict(token_a_mint=b58(b[DAMM_TOKEN_A_MINT:DAMM_TOKEN_A_MINT + 32]),
                token_b_mint=b58(b[DAMM_TOKEN_B_MINT:DAMM_TOKEN_B_MINT + 32]),
                liquidity=int.from_bytes(b[DAMM_LIQUIDITY:DAMM_LIQUIDITY + 16], 'little'),
                sqrt_price=int.from_bytes(b[DAMM_SQRT_PRICE:DAMM_SQRT_PRICE + 16], 'little'),
                activation_point=int.from_bytes(b[DAMM_ACTIVATION_POINT:DAMM_ACTIVATION_POINT + 8], 'little'),
                activation_type=b[DAMM_ACTIVATION_TYPE], pool_status=b[DAMM_POOL_STATUS])


def read_pyth(b):
    if len(b) != PRICE_UPDATE_LEN or b[:8] != PRICE_UPDATE_DISCRIMINATOR or b[PYTH_VERIFICATION] != PYTH_FULL:
        return None
    return dict(feed_id=bytes(b[PYTH_FEED_ID:PYTH_FEED_ID + 32]),
                exponent=int.from_bytes(b[PYTH_EXPONENT:PYTH_EXPONENT + 4], 'little', signed=True),
                publish_time=int.from_bytes(b[PYTH_PUBLISH_TIME:PYTH_PUBLISH_TIME + 8], 'little', signed=True),
                ema_price=int.from_bytes(b[PYTH_EMA_PRICE:PYTH_EMA_PRICE + 8], 'little', signed=True))


def mul_div(a, b, d):
    """price_source.rs mul_div: floor(a * b / d), None when d is 0 or the quotient passes u128."""
    if d == 0:
        return None
    q = a * b // d
    return q if q < U128 else None


def amba_price(sqrt_price, amba_decimals, sol_usd, exponent):
    """price_source.rs amba_price: USDC atoms per whole AMBA x 10^6, rounded down; None on overflow or 0."""
    if sol_usd <= 0:
        return None
    e = amba_decimals - SOL_DECIMALS + USDC_DECIMALS + PRICE_SCALE_DIGITS + exponent
    if not -19 <= e <= 19:
        return None
    pow10, q64 = 10 ** abs(e), 1 << 64
    per_atom = mul_div(sqrt_price, sqrt_price, q64)
    if per_atom is None:
        return None
    if e >= 0:
        v = mul_div(per_atom, sol_usd * pow10, q64)
    else:
        v = mul_div(per_atom, sol_usd, q64)
        v = None if v is None else v // pow10
    return v if v is not None and 0 < v < (1 << 64) else None


def sample_accounts(pool_account, feed_account, now, slot):
    """price_source.rs sample over two accounts as getMultipleAccounts returns them ({owner, data: [base64, ...]}):
    the AMBA price, or Refused."""
    if pool_account is None or pool_account.get('owner') != DAMM_V2_PROGRAM:
        raise Refused('the AMBA/SOL pool is not a DAMM v2 account')
    if feed_account is None or feed_account.get('owner') != PYTH_RECEIVER:
        raise Refused('the SOL/USD feed is not the Pyth receiver\'s')
    pool = read_damm_pool(base64.b64decode(pool_account['data'][0]))
    if pool is None:
        raise Refused('not a DAMM v2 pool (length or discriminator)')
    if pool['token_a_mint'] != AMBA_MINT or pool['token_b_mint'] != WSOL_MINT:
        raise Refused('the pool is not AMBA/SOL')
    active = {0: slot >= pool['activation_point'], 1: now >= pool['activation_point']}.get(pool['activation_type'], False)
    if pool['pool_status'] != 0 or not active or pool['liquidity'] == 0:
        raise Refused('the pool can\'t trade (disabled, not active or empty)')
    pyth = read_pyth(base64.b64decode(feed_account['data'][0]))
    if pyth is None:
        raise Refused('not a fully verified PriceUpdateV2')
    if pyth['feed_id'] != SOL_USD_FEED_ID:
        raise Refused('not the SOL/USD feed')
    if now - pyth['publish_time'] > PYTH_MAX_AGE:
        raise Refused(f'the SOL/USD update is {now - pyth["publish_time"]} s old (at most {PYTH_MAX_AGE})')
    price = amba_price(pool['sqrt_price'], AMBA_DECIMALS, pyth['ema_price'], pyth['exponent'])
    if price is None:
        raise Refused('no representable price')
    return dict(price=price, slot=slot, sqrtPrice=str(pool['sqrt_price']), solUsdEma=pyth['ema_price'],
                exponent=pyth['exponent'], publishTime=pyth['publish_time'])


def sample(rpc, now=None):
    """One sample over RPC (bridge_solana.Rpc): the two accounts in one finalized getMultipleAccounts call."""
    result = rpc.call('getMultipleAccounts', [AMBA_SOL_POOL, SOL_USD_FEED],
                      dict(encoding='base64', commitment='finalized'))
    pool_account, feed_account = result['value']
    return sample_accounts(pool_account, feed_account, int(time.time()) if now is None else now,
                           int(result['context']['slot']))


FEED_S_MIN = 10   # a spot house's cadence (spot_house.SAMPLE_S): one getMultipleAccounts call a sample


class Feeder:
    """The gateway's feeder: one sample every `every_s` seconds into the pool log (credit_gateway.PoolLog), a refused
    or failed read logged and skipped (the pool's freshness rule stops lending if the feed stays away)."""

    def __init__(self, pool, rpc_spec, every_s=120.0):
        import bridge_solana as BS
        if not FEED_S_MIN <= every_s <= 300:
            raise SystemExit(f'the price feed samples every {FEED_S_MIN} to 300 s')
        self.pool, self.hub, self.every_s = pool, pool.hub, every_s
        self.rpc = BS.Rpc(rpc_spec)
        self.last, self.errors, self.samples = None, [], 0

    def once(self):
        try:
            s = sample(self.rpc)
        except Exception as error:  # noqa: BLE001 - Refused or an RPC failure: no line this time
            self.errors.append(f'{int(time.time())}: {str(error)[:200]}')
            del self.errors[:-20]
            self.hub.log('credit-feed-skip', error=str(error)[:300])
            return None
        at = self.pool.log.append('price', price=s['price'], source='meteora', slot=s['slot'])
        self.last, self.samples = dict(s, position=at, ms=int(time.time() * 1000)), self.samples + 1
        self.hub.log('credit-feed', pool_position=at, price=s['price'], slot=s['slot'])
        return s

    def run(self):
        while not self.hub.stop.is_set() and not self.pool.stopping:
            try:
                self.once()
            except Exception:  # noqa: BLE001
                self.hub.log('credit-feed-error', trace=traceback.format_exc(limit=3))
            self.hub.stop.wait(self.every_s)

    def view(self):
        return dict(source='meteora', pool=AMBA_SOL_POOL, feed=SOL_USD_FEED, everyS=self.every_s, samples=self.samples,
                    last=self.last, errors=self.errors[-5:])


def start(pool, rpc_spec, every_s):
    feeder = Feeder(pool, rpc_spec, every_s)
    threading.Thread(target=feeder.run, name='credit-feed', daemon=True).start()
    return feeder


if __name__ == '__main__':
    import bridge_solana as BS
    print(json.dumps(sample(BS.Rpc(sys.argv[1] if len(sys.argv) > 1 else MAINNET_RPC))))
