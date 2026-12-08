#pragma once

#include <stddef.h>
#include <stdint.h>
#include <type_traits>

#if defined(__CUDACC__) && !defined(TC_WORM_VM_HOST_ONLY)
#define WORM_FN __host__ __device__ __forceinline__
#else
#define WORM_FN inline
#endif

namespace tc_worm {

enum class Tier : uint8_t { Tier1 = 1, Tier2 = 2 };
enum class Status : uint8_t {
    OK, FAULT_OUT_OF_GAS, FAULT_MEM_OOB, FAULT_MEM_RO, FAULT_OUTPUT_FULL, FAULT_ARGUMENT
};
enum class Action : uint8_t { NONE, PLACE, CANCEL, MODIFY };
enum class Side : uint8_t { BID, ASK };
enum class Opcode : uint8_t {
    ADD = 0x01, SUB, MUL, DIV, MOD, AND, OR, XOR, SHL, SHR_U, SAR, SADD, SSUB, SMUL,
    Q16_MUL, CLAMP, MOV, MOVI, MOVI_HI, CMPEQ, CMPNE, CMPLT, CMPLE, CMPGT, CMPGE,
    LD8 = 0x20, LD8U, LD16, LD32, LD64, ST8, ST16, ST32, ST64,
    JMP = 0x30, JZ, JNZ, LOOP_BEGIN, LOOP_END,
    EMIT_ORDER = 0x40, PRECOMPILE, HALT
};
enum class PrecompileId : uint8_t { MATMUL_I8 = 1, LUT_ACT, SOFTMAX_Q, TREE_EVAL };
enum class LutId : uint8_t { RELU, GELU, SILU, SIGMOID, TANH };

struct alignas(8) WormHeader {
    uint64_t worm_id;
    uint8_t owner_account[32];
    uint64_t staked_amba;
    uint8_t bytecode_hash[32];
    uint8_t weights_hash[32];
    uint64_t max_position_notional;
    uint16_t max_drawdown_bps;
    uint8_t tier;
    uint8_t active;
    uint32_t code_len;
    uint32_t weights_len;
    uint32_t state_len;
    int64_t peak_equity;
    uint8_t reserved[8];
};
static_assert(std::is_standard_layout_v<WormHeader>);
static_assert(sizeof(WormHeader) == 152 && alignof(WormHeader) == 8);
static_assert(offsetof(WormHeader, worm_id) == 0);
static_assert(offsetof(WormHeader, owner_account) == 8);
static_assert(offsetof(WormHeader, staked_amba) == 40);
static_assert(offsetof(WormHeader, bytecode_hash) == 48);
static_assert(offsetof(WormHeader, weights_hash) == 80);
static_assert(offsetof(WormHeader, max_position_notional) == 112);
static_assert(offsetof(WormHeader, max_drawdown_bps) == 120);
static_assert(offsetof(WormHeader, tier) == 122);
static_assert(offsetof(WormHeader, active) == 123);
static_assert(offsetof(WormHeader, code_len) == 124);
static_assert(offsetof(WormHeader, weights_len) == 128);
static_assert(offsetof(WormHeader, state_len) == 132);
static_assert(offsetof(WormHeader, peak_equity) == 136);
static_assert(offsetof(WormHeader, reserved) == 144);

struct alignas(8) BookLevel {
    int64_t price;
    int64_t size;
    uint32_t order_count;
    uint32_t _pad;
};
static_assert(std::is_standard_layout_v<BookLevel>);
static_assert(sizeof(BookLevel) == 24 && alignof(BookLevel) == 8);
static_assert(offsetof(BookLevel, price) == 0);
static_assert(offsetof(BookLevel, size) == 8);
static_assert(offsetof(BookLevel, order_count) == 16);
static_assert(offsetof(BookLevel, _pad) == 20);

struct alignas(8) TradeEntry {
    int64_t price;
    int64_t size;
    uint8_t side;
    uint8_t _pad[7];
};
static_assert(std::is_standard_layout_v<TradeEntry>);
static_assert(sizeof(TradeEntry) == 24 && alignof(TradeEntry) == 8);
static_assert(offsetof(TradeEntry, price) == 0);
static_assert(offsetof(TradeEntry, size) == 8);
static_assert(offsetof(TradeEntry, side) == 16);
static_assert(offsetof(TradeEntry, _pad) == 17);

struct alignas(8) MarketSnapshot {
    uint64_t tick;
    uint32_t market_id;
    uint32_t reserved0;
    uint8_t block_hash[32];
    int64_t oracle_mark_price;
    int64_t funding_rate_bps;
    int64_t mid_price;
    int64_t spread;
    int64_t imbalance_q16;
    int64_t last_trade_price;
    int64_t last_trade_size;
    uint32_t bid_levels;
    uint32_t ask_levels;
    BookLevel bids[16];
    BookLevel asks[16];
    TradeEntry trades[8];
};
static_assert(std::is_standard_layout_v<MarketSnapshot>);
static_assert(sizeof(MarketSnapshot) == 1072 && alignof(MarketSnapshot) == 8);
static_assert(offsetof(MarketSnapshot, tick) == 0);
static_assert(offsetof(MarketSnapshot, market_id) == 8);
static_assert(offsetof(MarketSnapshot, reserved0) == 12);
static_assert(offsetof(MarketSnapshot, block_hash) == 16);
static_assert(offsetof(MarketSnapshot, oracle_mark_price) == 48);
static_assert(offsetof(MarketSnapshot, funding_rate_bps) == 56);
static_assert(offsetof(MarketSnapshot, mid_price) == 64);
static_assert(offsetof(MarketSnapshot, spread) == 72);
static_assert(offsetof(MarketSnapshot, imbalance_q16) == 80);
static_assert(offsetof(MarketSnapshot, last_trade_price) == 88);
static_assert(offsetof(MarketSnapshot, last_trade_size) == 96);
static_assert(offsetof(MarketSnapshot, bid_levels) == 104);
static_assert(offsetof(MarketSnapshot, ask_levels) == 108);
static_assert(offsetof(MarketSnapshot, bids) == 112);
static_assert(offsetof(MarketSnapshot, asks) == 496);
static_assert(offsetof(MarketSnapshot, trades) == 880);

struct alignas(8) WormAccountView {
    int64_t collateral;
    int64_t position_lots;
    int64_t entry_price;
    int64_t equity;
    uint32_t open_orders;
    uint32_t _pad;
};
static_assert(std::is_standard_layout_v<WormAccountView>);
static_assert(sizeof(WormAccountView) == 40 && alignof(WormAccountView) == 8);
static_assert(offsetof(WormAccountView, collateral) == 0);
static_assert(offsetof(WormAccountView, position_lots) == 8);
static_assert(offsetof(WormAccountView, entry_price) == 16);
static_assert(offsetof(WormAccountView, equity) == 24);
static_assert(offsetof(WormAccountView, open_orders) == 32);
static_assert(offsetof(WormAccountView, _pad) == 36);

struct alignas(8) WormContext {
    MarketSnapshot market;
    WormAccountView account;
};
static_assert(std::is_standard_layout_v<WormContext>);
static_assert(sizeof(WormContext) == 1112 && alignof(WormContext) == 8);
static_assert(offsetof(WormContext, market) == 0);
static_assert(offsetof(WormContext, account) == 1072);

struct alignas(8) OrderIntent {
    uint8_t action;
    uint8_t side;
    uint8_t flags;
    uint8_t _pad;
    uint32_t client_order_id;
    uint64_t target_order_id;
    int64_t price;
    int64_t size;
    uint64_t reserved;
    uint8_t reserved_tail[8];
};
static_assert(std::is_standard_layout_v<OrderIntent>);
static_assert(sizeof(OrderIntent) == 48 && alignof(OrderIntent) == 8);
static_assert(offsetof(OrderIntent, action) == 0);
static_assert(offsetof(OrderIntent, side) == 1);
static_assert(offsetof(OrderIntent, flags) == 2);
static_assert(offsetof(OrderIntent, _pad) == 3);
static_assert(offsetof(OrderIntent, client_order_id) == 4);
static_assert(offsetof(OrderIntent, target_order_id) == 8);
static_assert(offsetof(OrderIntent, price) == 16);
static_assert(offsetof(OrderIntent, size) == 24);
static_assert(offsetof(OrderIntent, reserved) == 32);
static_assert(offsetof(OrderIntent, reserved_tail) == 40);

struct alignas(4) TreeNode {
    uint16_t feature_idx;
    uint16_t flags;
    int32_t threshold;
    uint16_t left;
    uint16_t right;
    int32_t leaf_value;
};
static_assert(std::is_standard_layout_v<TreeNode>);
static_assert(sizeof(TreeNode) == 16 && alignof(TreeNode) == 4);
static_assert(offsetof(TreeNode, feature_idx) == 0);
static_assert(offsetof(TreeNode, flags) == 2);
static_assert(offsetof(TreeNode, threshold) == 4);
static_assert(offsetof(TreeNode, left) == 8);
static_assert(offsetof(TreeNode, right) == 10);
static_assert(offsetof(TreeNode, leaf_value) == 12);

} // namespace tc_worm
