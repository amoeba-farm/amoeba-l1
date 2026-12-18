// Part of tc.cuh, included only from there (inside namespace tc).
// Sizes, reasons, the transaction row, outcomes, fills, orders, the market's state and its scratch.

// Allocation sizes for the skeleton, not market rules.
constexpr uint32_t TICKS = 1024;
#ifndef TC_MARKET_ACCOUNTS
#define TC_MARKET_ACCOUNTS 1024
#endif
// The book's resting-order slots. 4,096
// unless the build asks for more: harden/build-sparse-arrival.sh TC_WIDE_BOOK=1 gives four a market account
// (524,288 at 100,000; the ratio of the 1,024-account image, 4,096 = 4 x 1,024), and pinned/build.sh records the
// size in the bundle's profile (TC_MARKET_ORDERS, read by commitment_v2_model.market_orders). A memory bound the
// same on every validator and bound in the market root's header (ORDERS), never a per-account rule. Above 4,096
// the book is "wide" (TC_WIDE_BOOK): slot links, the cancel index and the book check's jump words take 32 or 64
// bits, and the walking block's index lives in global memory.
#ifndef TC_MARKET_ORDERS
#define TC_MARKET_ORDERS 4096
#endif
#if TC_MARKET_ORDERS < 4096 || TC_MARKET_ORDERS > (1 << 22) || (TC_MARKET_ORDERS & (TC_MARKET_ORDERS - 1))
#error "TC_MARKET_ORDERS: a power of two from 4,096 to 2^22"
#endif
#define TC_WIDE_BOOK (TC_MARKET_ORDERS > 4096)
constexpr uint32_t ORDERS = TC_MARKET_ORDERS;
constexpr uint32_t ACCOUNTS = TC_MARKET_ACCOUNTS;
constexpr uint32_t NIL = 0xffffffffu;
#if TC_WIDE_BOOK
// parallel/book_check.cuh's pointer-jump word: DONE | distance | slot no longer fits 32 bits.
using BookJump = uint64_t;
#else
using BookJump = uint32_t;
#endif

constexpr uint8_t VERSION = 0;
constexpr uint8_t OP_LIMIT = 1;
constexpr uint8_t OP_CANCEL = 2;
constexpr uint8_t BID = 0;
constexpr uint8_t ASK = 1;
constexpr uint8_t STATUS_ACCEPTED = 0;
constexpr uint8_t STATUS_REJECTED = 1;

enum Reason : uint8_t {
  OK = 0,
  BAD_VERSION = 1,
  BAD_FORMAT = 2,
  BAD_MARKET = 3,
  UNKNOWN_OP = 4,
  BAD_ACCOUNT = 5,
  BAD_SIDE = 6,
  BAD_PRICE = 7,
  BAD_QTY = 8,
  NOT_FOUND = 9,
  NOT_OWNER = 10,
  REMAINDER_DROPPED = 11,  // accepted: filled what crossed, no slot to rest the rest
  ARITHMETIC_OVERFLOW = 12, // rejected before any balance or book change
#if TC_COLLATERAL
  // 13 is the slots layer's SLOT_QUOTE, 14 the settlement layer's MARKET_CLOSED.
  COLLATERAL_SHORT = 15,    // the taker's free collateral would go negative: refused whole
#if TC_RANGES
  // 20-22, not 16-18: TC_CREDIT uses 16, and the two must compose.
  BAD_RANGE = 20,           // an OP_LIMIT's pad: a field above T, lo >= hi, or a range on the pool's own order
  RANGE_BUSY = 21,          // the distinct claim or resting reservation cannot fit the eight slots
  POOL_SHORT = 22,          // the pool cannot cover its peak liability, or the fill has no pool
#endif
#endif
#if TC_CREDIT
  // The credit owner's limit order while its market lends it (credit_limit > 0): it quotes through the worm only
  // (WORM_PLACE, with the carry check), so no engine copy of the funded check hands a taker order the credit.
  CREDIT_OWNER = 16,
#endif
#if TC_ORACLE_CASH
  // 17 is the worm guard's MARK_NOT_NEWER. An oracle payout that is not exactly the next one (n - amount != oracle_out)
  // or would pay out more than ever came in (n > oracle_in): refused, its position taken (docs/oracle.md).
  ORACLE_OUT_ORDER = 18,
#endif
};

// One transaction: a 16-lane row of u32, so a run of them is an [n, 16] array.
struct TxVector {
  uint8_t version, op, side, flags;
  uint32_t market, account, price, qty, pad;
  uint64_t nonce;
  uint64_t target;  // Cancel: the position of the order
  uint64_t reserved[3];
};
static_assert(sizeof(TxVector) == 64, "TxVector is one 64-byte row");

struct Outcome {
  uint64_t position;  // 1-based place in the market's stream; rejects take one too
  uint8_t status, reason, pad[2];
  uint32_t fills, filled;
  uint32_t rested;    // Limit: lots left resting. Cancel: lots removed.
  uint64_t notional;
  uint8_t digest[32];  // the stream's digest after this event
};
static_assert(sizeof(Outcome) == 64, "Outcome is one 64-byte row");

struct FillRecord {
  uint64_t maker_position;
  uint32_t maker_account, price, qty, pad;
};
static_assert(sizeof(FillRecord) == 24, "fills hash as 24 bytes");

struct Order {
  uint64_t position;
  uint32_t account, remaining, next, prev;
};
struct Level {
  uint32_t head, tail;
};
// The test faucet: a deposit's total taken from a
// root-signed request credits only in a build with TC_TEST_FAUCET=1 (dev and tests ask for it)
// and a genesis that sets test_faucet. The default, 0, is the production build: every deposit is
// UNKNOWN_OP, whatever the genesis says (deposits then come from the validators' own reads of the
// Solana totals). Safe by default: a build that names nothing has no faucet.
#ifndef TC_TEST_FAUCET
#define TC_TEST_FAUCET 0
#endif
#if TC_COLLATERAL
// Deposit and withdraw (spec section 4.1): the amount, or the cash list's
// outbound total, in reserved[0]; side, price, qty and target zero.
constexpr uint8_t OP_DEPOSIT = 8;
constexpr uint8_t OP_WITHDRAW = 9;
// A deposit the validators observed on Solana (protocol/bridge_chain.cuh, kind 12;
// docs/bridge.md): the account's Solana total in reserved[0], credited as a deposit's is, in every build. It never
// arrives in a request body (auth_wire.cuh parse admits ops 8 and 9 only in a CASH body): only
// auth::apply_bridge_deposit, after a quorum of the validators' signatures, forms it.
constexpr uint8_t OP_BRIDGE_IN = 10;
#if TC_MARKET_TRANSFER
constexpr uint8_t OP_TRANSFER_OUT = 12, OP_TRANSFER_IN = 13;
#endif
#if TC_ORACLE_CASH
// Collateral into the oracle (docs/oracle.md): a CASH request the account's root signs, the
// amount in reserved[0]; amount <= free, the row and the total down by it, oracle_in up by it. Open phase only.
constexpr uint8_t OP_ORACLE_IN = 11;
#endif
#if TC_SPOT
// The spot market's committed row (docs/markets.md): what the account holds of
// the base (AMBA, 10^-9 units) and of the quote (USDC, 10^-6 units), and each asset's bridge counters (received: the
// total a deposit carried, so a resend credits nothing; sent: the withdrawals' total).
struct SpotBalance {
  int64_t base, quote;
  uint64_t base_received, base_sent, quote_received, quote_sent;
};
static_assert(sizeof(SpotBalance) == 48, "the spot row is 48 bytes");
using Balance = SpotBalance;
// A cash op's asset, in its side.
constexpr uint8_t ASSET_QUOTE = 0, ASSET_BASE = 1;
#else
// The committed account row (spec section 2): collateral replaces cash_ticks.
#if !TC_UNIFIED
// (TC_UNIFIED: the row is tc/unified.cuh's uni::Row, and no Balance exists, so every path not yet ported refuses.)
struct Balance {
  int64_t net_lots, collateral;
  uint64_t sent, received;
};
static_assert(sizeof(Balance) == 32, "the collateral row is 32 bytes");
#endif
#endif
// Per account, NOT committed: the sums of its resting orders (bid lots, sum of
// price times lots over bids, the same over asks). A function of the book:
// every path that changes the book keeps them, co_rebuild recomputes them.
struct CoAgg {
  int64_t bid_lots, bid_cost, ask_lots, ask_cost;
};
// k: cash units a tick. RAMX, NANDX and BATX all have k = 2,000 (spec section 2).
constexpr int64_t CO_K = 2000;
constexpr int64_t CO_TOP = TICKS - 1;
constexpr uint64_t CO_TOTAL_MAX = uint64_t(1) << 62;  // a market's total collateral (spec C5)
#if TC_RANGES
#include "../ranges.cuh"
#endif
#else
struct Balance {
  int64_t net_lots, cash_ticks;
};
#endif

// GPU scratch, not economic state. First-touch copies make preflight O(fills),
// without clearing every account for every event. Markers are cleared on both
// success and rejection; they do not depend on a wrapping generation counter.
// Under TC_COLLATERAL=1 overflow preflight is co_admits, so BalancePreflight is unused.
#define TC_HAS_BALANCE_PREFLIGHT (!TC_COLLATERAL || !TC_CB_100K_SCALE)
#if !TC_UNIFIED
// (TC_UNIFIED: the market is a section of tc/unified.cuh's uni::Engine; no MarketState exists.)
struct BalancePreflight {
  Balance projected[ACCOUNTS];
  uint32_t touched[ACCOUNTS], marked[ACCOUNTS];
};

// A market's whole hot state, resident in GPU memory.
#ifndef TC_RELIST
#define TC_RELIST 0
#endif
#ifndef TC_COMPACT_STACK
#define TC_COMPACT_STACK 0
#endif
#if TC_RELIST && (TC_SPOT || !TC_COLLATERAL || !TC_SETTLEMENT)
#error "TC_RELIST requires collateralized futures with settlement"
#endif
struct MarketState {
  uint8_t digest[32];
  uint64_t executed;  // E_m
  uint32_t market, free_head, live, best_bid, best_ask, pad;
  Level levels[2][TICKS];
  Order orders[ORDERS];
  Balance accounts[ACCOUNTS];
#if TC_HAS_BALANCE_PREFLIGHT
  BalancePreflight preflight;
#endif
#if TC_COLLATERAL
  CoAgg agg[ACCOUNTS];        // not committed: the resting sums (co_rebuild)
#if TC_SPOT
  // Committed in the market header: each asset's total (only deposits and withdrawals move them) and the grid, a tick
  // p costing grid_lo + p * grid_step quote units a lot of grid_lot base units (genesis economics).
  uint64_t total_base, total_quote;
  uint64_t grid_lo, grid_step, grid_lot;
  // The term's roll input (committed in the market header): its fills' lots and lots x tick, u128 as [low, high],
  // over every fill but those whose taker and maker are one account (a self fill moves nothing); the opening
  // zeroes them. The term's end rolls the grid on their volume-weighted tick (spot_roll_tick).
  uint64_t roll_lots[2], roll_ticks[2];
#else
#if TC_RELIST
  int64_t k;
  uint64_t k_pad;  // Keep enclosing scan workspaces aligned modulo 16 (parallel/scan.cuh).
#endif
  uint64_t total_collateral;  // committed in the market header
#endif
  uint32_t test_faucet;       // genesis flag (bound by the genesis state's rows, not hashed itself)
  uint32_t co_pad;
#if TC_MARKET_TRANSFER
  uint8_t xh[32];   // raw checkpoint offset total_collateral + 16
  uint32_t xpage, xpad;
  uint64_t last_out;  // last OUT executed in this term (journal scheduling, outside the root)
#endif
#endif
#if TC_CREDIT
  // The credit line (docs/markets.md), committed in the market header after the total.
  // The credit owner's row holds its cash plus credit_limit, so every copy of the funded check reads the line; the
  // market's custody is total_collateral - credit_limit. short_d, short_r: after a settlement that came up short, the
  // shortfall D and R, the payouts owed to everyone but the owner (both 0 otherwise).
  uint32_t credit_owner;      // the account that may borrow; CREDIT_NONE: none
  uint32_t credit_pad;
  uint64_t credit_limit, short_d, short_r;
#endif
#if TC_ORACLE_CASH
  // Oracle cash (docs/oracle.md): every unit ever moved into the oracle and every unit ever
  // paid back; the oracle holds oracle_in - oracle_out. Committed in the market header after the credit line.
  uint64_t oracle_in, oracle_out;
#endif
#if TC_RANGES
  RangeTerms rterms;
  RangeClaim claims[ACCOUNTS][RG_MAX_CLAIMS];
  uint32_t order_range[ORDERS];
  int64_t prem[ACCOUNTS];
  int64_t pool_slope[TICKS], pool_pay_at_0, pool_wg_net;
  uint64_t pool_e_bound;
  uint32_t ranged, ranged_resting;
#endif
};
#if TC_RANGES
static_assert(sizeof(MarketState) % 16 == 0, "range state preserves aligned market copies");
#endif
#if TC_CREDIT
constexpr uint32_t CREDIT_NONE = 0xFFFFFFFFu;
#endif
#endif

#if TC_RELIST
constexpr uint64_t CO_K_MAX = 2000000;
static_assert(uint64_t(UINT32_MAX) * CO_TOP * CO_K_MAX <= INT64_MAX);
TC_FN int64_t market_k(const MarketState& m) { return m.k; }
#else
// Preserve the legacy translation unit, including constant divisions in the margin proofs.
#define market_k(m) CO_K
#endif

// Which balances and which price levels an event wrote, for whoever keeps a
// commitment tree over the state (commitment/market.cuh). Bookkeeping only: no
// rule reads it, nothing hashes it, and passing none changes no result. One bit
// an account; one bit a price on each side.
struct Touched {
  uint64_t accounts[ACCOUNTS / 64];
  uint64_t levels[2][TICKS / 64];
#if TC_RANGES
  uint64_t ranges[ACCOUNTS / 64];  // accounts whose claim slots changed
#endif
};
static_assert(ACCOUNTS % 64 == 0 && TICKS % 64 == 0, "one bit each, in whole words");

// GPU-only self-test boundary. No NIC is registered or attached to this layout;
// a real GPUNetIO receive path still has to be implemented and verified.
struct alignas(128) RingHeader {
  uint64_t head;  // events published, written by the producer
  uint64_t tail;  // events executed, written by the GPU
};

