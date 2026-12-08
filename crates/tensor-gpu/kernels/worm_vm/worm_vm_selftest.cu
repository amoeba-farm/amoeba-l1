// Build as C++17 with TC_WORM_VM_HOST_ONLY or with nvcc -arch=sm_89.
// --gpu replays vectors singly and in a batch. --bench-gpu times verified GPU ticks.
// --verify-bundle FILE reads WVMVEC01 records, each ending with count * 48 intent bytes.
#include "worm_vm.cuh"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifndef TC_WORM_VM_HOST_ONLY
#include <cuda_runtime.h>
#endif

namespace {
using namespace tc_worm;
using Bytes = std::vector<uint8_t>;
using Op = Opcode;
constexpr uint64_t W = 0x40000000, P = 0x80000000, T = 0xc0000000;

void require(bool ok, const std::string &description) {
    if (!ok)
        throw std::runtime_error(description);
}

void append_le(Bytes &bytes, uint64_t value, unsigned n) {
    for (unsigned i = 0; i < n; ++i)
        bytes.push_back(uint8_t(value >> (8 * i)));
}

std::string hex(const Bytes &v) {
    constexpr char digits[] = "0123456789abcdef";
    std::string text;
    for (uint8_t b : v) {
        text.push_back(digits[b >> 4]);
        text.push_back(digits[b & 15]);
    }
    return text;
}

// One-shot SHA-256 for the standalone host diagnostics (no crypto link flags).
Bytes digest(Bytes msg) {
    static constexpr uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t h[] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const uint64_t bits = uint64_t(msg.size()) * 8;
    msg.push_back(128);
    while ((msg.size() % 64) != 56)
        msg.push_back(0);
    for (int i = 7; i >= 0; --i)
        msg.push_back(uint8_t(bits >> (8 * i)));
    const auto rot = [](uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); };
    for (size_t base = 0; base < msg.size(); base += 64) {
        uint32_t w[64]{};
        for (unsigned i = 0; i < 64; ++i) {
            if (i < 16) {
                for (unsigned j = 0; j < 4; ++j)
                    w[i] = (w[i] << 8) | msg[base + 4 * i + j];
            } else {
                const uint32_t x = w[i - 15], y = w[i - 2];
                w[i] = w[i - 16] + (rot(x, 7) ^ rot(x, 18) ^ (x >> 3)) + w[i - 7] +
                       (rot(y, 17) ^ rot(y, 19) ^ (y >> 10));
            }
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], z = h[7];
        for (unsigned i = 0; i < 64; ++i) {
            const uint32_t t1 =
                z + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 =
                (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            z = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        const uint32_t v[] = {a, b, c, d, e, f, g, z};
        for (unsigned i = 0; i < 8; ++i)
            h[i] += v[i];
    }
    Bytes result;
    for (uint32_t word : h)
        for (int i = 3; i >= 0; --i)
            result.push_back(uint8_t(word >> (8 * i)));
    return result;
}

unsigned lut_tests() {
    const char *rows[] = {"51c853c1b70c53d9753315903de390efede8ec3af3a46816665ce6a91e9203e8",
                          "b35fd6aa665a71c372e8d9f55ebf5132348761d450295e6a212aa4e7ec48f4f9",
                          "d5de9fcef43440a9e6666a01ef88db35522e10318460ac3cea049c075a4a65ee",
                          "342254ee8821b32cd289d8900f464859e1f61dffbb1d50acc44941f4d1b22215",
                          "dd786027666a1a82536eb252a753b9e480d5180d5d2d51f89a95e8237642e4ca"};
    Bytes combined;
    for (unsigned i = 0; i < 5; ++i) {
        Bytes row(std::begin(LUT_ACT[i]), std::end(LUT_ACT[i]));
        require(hex(digest(row)) == rows[i], "LUT_ACT row " + std::to_string(i));
        combined.insert(combined.end(), row.begin(), row.end());
    }
    require(hex(digest(combined)) ==
                "be4a4e0dbc61d05f82d5aa018be3a2896bf73fefcfd84f59736eb93c95560c0b",
            "LUT_ACT combined");
    Bytes exp;
    for (uint16_t v : EXP2_LUT)
        append_le(exp, v, 2);
    require(hex(digest(exp)) == "cba6082562c32af5fc2b477ebc3a463abc9fee8b0f337b76602f4bb99f2dd0d3",
            "EXP2_LUT");
    return 7;
}

struct Program : Bytes {
    using Bytes::Bytes;
    void op(Op code, unsigned d = 0, unsigned a = 0, unsigned b = 0, uint32_t imm = 0,
            unsigned aux = 0) {
        append_le(*this,
                  uint8_t(code) | (d << 8) | (a << 12) | (b << 16) | (uint64_t(aux) << 24) |
                      (uint64_t(imm) << 32),
                  8);
    }
    void literal(unsigned dst, uint64_t x) {
        op(Op::MOVI, dst, 0, 0, uint32_t(x));
        op(Op::MOVI_HI, dst, 0, 0, uint32_t(x >> 32));
    }
    void call(unsigned id) { op(Op::PRECOMPILE, 0, 0, 0, 0, id); }
    void halt() { op(Op::HALT); }
};

bool verified(const Bytes &code) {
    std::vector<uint32_t> work(code.size() / 8);
    return verify_bytecode(code.data(), uint32_t(code.size()), work.data());
}

unsigned verifier_tests() {
    unsigned count = 0;
    auto test = [&](Program p, bool expected) {
        require(verified(p) == expected, "verifier case " + std::to_string(count));
        ++count;
    };
    test({}, false);
    test({0x42}, false);
    Program p;
    p.op(Op::MOV);
    test(p, false);
    // Independently specify permitted operand bits for each wire opcode.
    struct Encoding {
        unsigned first, last;
        uint64_t mask;
    };
    constexpr Encoding encodings[] = {{1, 15, 0xfff00},
                                      {16, 16, 0xffffffff000fff00},
                                      {17, 17, 0xff00},
                                      {18, 19, 0xffffffff00000f00},
                                      {20, 25, 0xfff00},
                                      {32, 36, 0xffffffff0000ff00},
                                      {37, 40, 0xffffffff000ff000},
                                      {48, 48, 0xffffffff00000000},
                                      {49, 50, 0xffffffff0000f000},
                                      {51, 51, 0xffffffff00000000},
                                      {52, 52, 0},
                                      {64, 64, 0xf000},
                                      {65, 65, 0xff000000},
                                      {66, 66, 0}};
    for (unsigned opcode = 0; opcode < 256; ++opcode) {
        const auto *found =
            std::find_if(std::begin(encodings), std::end(encodings),
                         [&](Encoding e) { return e.first <= opcode && opcode <= e.last; });
        const uint64_t word = opcode | (opcode == 51 ? uint64_t(1) << 32 : 0) |
                              (opcode == 65 ? uint64_t(1) << 24 : 0);
        auto program = [&](uint64_t w) {
            Program q;
            q.halt(); // Invalid unreachable instructions must still reject the upload.
            if (opcode == 52)
                q.op(Op::LOOP_BEGIN, 0, 0, 0, 1);
            append_le(q, w, 8);
            if (opcode == 51)
                q.op(Op::LOOP_END);
            q.halt();
            return q;
        };
        test(program(word), found != std::end(encodings));
        if (found != std::end(encodings)) {
            for (unsigned bit = 8; bit < 64; ++bit)
                if (!(found->mask & (UINT64_C(1) << bit)))
                    test(program(word | (UINT64_C(1) << bit)), false);
        }
    }
    for (unsigned id = 0; id < 256; ++id) {
        p.clear();
        p.call(id);
        p.halt();
        test(p, id >= 1 && id <= 4);
    }
    auto begin = [&](uint32_t n) { p.op(Op::LOOP_BEGIN, 0, 0, 0, n); };
    auto jump = [&](Op op, uint32_t n) { p.op(op, 0, 0, 0, n); };
    p.clear();
    jump(Op::JZ, 1);
    begin(1);
    p.op(Op::LOOP_END);
    p.halt();
    test(p, false);
    p.clear();
    begin(1);
    jump(Op::JMP, 2);
    p.op(Op::LOOP_END);
    begin(1);
    p.op(Op::LOOP_END);
    p.halt();
    test(p, false); // sibling, same depth
    for (uint32_t n : {0u, UINT32_MAX}) {
        p.clear();
        begin(n);
        p.op(Op::LOOP_END);
        p.halt();
        test(p, false);
    }
    for (uint32_t n : {1u, uint32_t(INT32_MAX), UINT32_MAX}) {
        p.clear();
        jump(Op::JMP, n);
        p.halt();
        test(p, false);
    }
    for (unsigned depth : {4, 5}) {
        p.clear();
        for (unsigned i = 0; i < depth; ++i)
            begin(1);
        for (unsigned i = 0; i < depth; ++i)
            p.op(Op::LOOP_END);
        p.halt();
        test(p, depth == 4);
    }
    p.clear();
    begin(1);
    p.halt();
    test(p, false);
    p.clear();
    p.op(Op::LOOP_END);
    p.halt();
    test(p, false);
    p.clear();
    jump(Op::JMP, 0);
    begin(1);
    jump(Op::JNZ, 1);
    p.halt();
    p.op(Op::LOOP_END);
    p.halt();
    test(p, true);
    return count;
}

struct Case {
    std::string name;
    Tier tier = Tier::Tier1;
    uint64_t id = 7;
    bool appendix_b = false;
    Bytes context = Bytes(sizeof(WormContext));
    Program code;
    Bytes weights, initial, final_state, intents;
    Status status = Status::OK;
    int64_t value = 0;
    unsigned used = 0;
    explicit Case(std::string label) : name(std::move(label)) {
        context[offsetof(MarketSnapshot, oracle_mark_price)] = 10;
        context[offsetof(MarketSnapshot, mid_price)] = 10;
    }
};

void check_result(const Case &c, const Result &out, const Bytes &state) {
    require(out.status == c.status, c.name + " status " + std::to_string(unsigned(out.status)));
    require(out.return_value == c.value, c.name + " return " + std::to_string(out.return_value));
    require(out.units_used == c.used, c.name + " units " + std::to_string(out.units_used));
    require(state == c.final_state, c.name + " persistent state");
    if (out.status != Status::OK)
        require(state == c.initial, c.name + " fault rollback");
    require(out.intent_count * sizeof(OrderIntent) == c.intents.size(), c.name + " intent count");
    Bytes slots = c.intents;
    slots.resize(sizeof(out.intents), 0);
    require(std::memcmp(slots.data(), out.intents, slots.size()) == 0, c.name + " intent slots");
}

bool validate_context(const WormContext &context) {
    const auto &m = context.market;
    const auto &a = context.account;
    if (m.oracle_mark_price <= 0 || m.reserved0 || a._pad ||
        (a.position_lots == 0 && a.entry_price != 0))
        return false;

    auto levels_valid = [](const BookLevel (&levels)[16], unsigned count, Side side,
                           __int128 &total) {
        if (count > 16)
            return false;
        for (unsigned i = 0; i < 16; ++i) {
            const auto &l = levels[i];
            if (l._pad)
                return false;
            if (i >= count) {
                if (l.price || l.size || l.order_count)
                    return false;
            } else {
                if (l.price <= 0 || l.order_count == 0 || l.size < int64_t(l.order_count))
                    return false;
                if (i && (side == Side::BID ? levels[i - 1].price <= l.price
                                            : levels[i - 1].price >= l.price))
                    return false;
                total += l.size;
            }
        }
        return true;
    };
    __int128 bids = 0, asks = 0;
    if (!levels_valid(m.bids, m.bid_levels, Side::BID, bids) ||
        !levels_valid(m.asks, m.ask_levels, Side::ASK, asks))
        return false;
    int64_t mid = m.oracle_mark_price, spread = 0;
    if (m.bid_levels && m.ask_levels) {
        mid = int64_t((__int128(m.bids[0].price) + m.asks[0].price) / 2);
        spread = m.asks[0].price - m.bids[0].price;
    }
    const auto imbalance = bids + asks ? 65536 * (bids - asks) / (bids + asks) : 0;
    if (m.mid_price != mid || m.spread != spread || m.imbalance_q16 != imbalance)
        return false;

    bool missing = false;
    for (const auto &t : m.trades) {
        if (std::any_of(std::begin(t._pad), std::end(t._pad), [](uint8_t b) { return b != 0; }))
            return false;
        if (t.price == 0 && t.size == 0 && t.side == 0)
            missing = true;
        else if (missing || t.price <= 0 || t.size <= 0 || t.side > 1)
            return false;
    }
    return m.last_trade_price == m.trades[0].price && m.last_trade_size == m.trades[0].size;
}

void context_tests() {
    WormContext ctx{};
    auto &m = ctx.market;
    m.oracle_mark_price = 10;
    require(!validate_context(ctx), "empty book with mark 10 and mid 0");
    m.bid_levels = 1;
    m.bids[0] = {INT64_MAX, INT64_MAX, 1, 0};
    m.ask_levels = 1;
    m.asks[0] = {INT64_MAX, 1, 1, 0};
    m.mid_price = INT64_MAX;
    m.imbalance_q16 = 65535;
    require(validate_context(ctx), "wide midpoint and imbalance");
    m.asks[0].order_count = 2;
    require(!validate_context(ctx), "two orders in one lot");
}

Result host_reference(const Case &c, Bytes &state, unsigned steps = 1) {
    WormContext context;
    std::memcpy(&context, c.context.data(), sizeof(context));
    require(validate_context(context), c.name + " invalid context");
    require(verified(c.code), c.name + " bytecode failed admission");
    state = c.initial;
    Bytes staging(state.size(), 0xcc), scratch(scratch_size(c.tier), 0xcc);
    Invocation vm{c.id,
                  c.tier,
                  c.code.data(),
                  c.weights.data(),
                  state.data(),
                  staging.data(),
                  uint32_t(c.weights.size()),
                  uint32_t(state.size())};
    Result result;
    std::memset(&result, 0xa5, sizeof(result));
    for (unsigned i = 0; i < steps; ++i)
        execute_worm(vm, c.context.data(), scratch.data(), result);
    return result;
}

void run_host(const Case &c) {
    Bytes state;
    const Result result = host_reference(c, state);
    check_result(c, result, state);
}

std::vector<Case> examples() {
    std::vector<Case> cases;
    Case sample("published six instruction image");
    sample.code = {0x12, 4,    0, 0, 0,   0, 0, 0x80, 0x13, 4,    0, 0, 0, 0, 0, 0,
                   0x12, 5,    0, 0, 255, 0, 0, 0,    0x25, 0x40, 5, 0, 0, 0, 0, 0,
                   0x20, 0x40, 0, 0, 0,   0, 0, 0,    0x42, 0,    0, 0, 0, 0, 0, 0};
    sample.appendix_b = true;
    sample.context[1096] = 100;
    sample.initial = {0, 0, 0};
    sample.final_state = {255, 0, 0};
    sample.value = -1;
    sample.used = 8;
    cases.push_back(sample);

    struct Arithmetic {
        Op op;
        uint64_t a, b;
        int64_t value;
    };
    constexpr uint64_t min = uint64_t(INT64_MIN), max = INT64_MAX, neg = UINT64_MAX;
    const Arithmetic arithmetic[] = {{Op::DIV, min, neg, INT64_MIN},
                                     {Op::MOD, min, neg, 0},
                                     {Op::DIV, 9, 0, 0},
                                     {Op::MOD, 9, 0, 0},
                                     {Op::SAR, uint64_t(-3), 65, -2},
                                     {Op::SHR_U, neg, 63, 1},
                                     {Op::SHL, 1, neg, INT64_MIN},
                                     {Op::SMUL, min, neg, INT64_MAX},
                                     {Op::Q16_MUL, neg, 1, -1},
                                     {Op::CLAMP, 0, 9, -2},
                                     {Op::ADD, max, 1, INT64_MIN},
                                     {Op::SUB, min, 1, INT64_MAX},
                                     {Op::MUL, min, 2, 0},
                                     {Op::SADD, max, max, INT64_MAX},
                                     {Op::SADD, min, min, INT64_MIN},
                                     {Op::SADD, min, max, -1},
                                     {Op::SSUB, min, 1, INT64_MIN},
                                     {Op::SSUB, max, neg, INT64_MAX},
                                     {Op::SSUB, min, min, 0},
                                     {Op::SMUL, min, 1, INT64_MIN},
                                     {Op::SMUL, min, 2, INT64_MIN},
                                     {Op::SMUL, neg, neg, 1},
                                     {Op::Q16_MUL, max, max, INT64_MAX},
                                     {Op::Q16_MUL, min, max, INT64_MIN},
                                     {Op::Q16_MUL, min, 65536, INT64_MIN},
                                     {Op::Q16_MUL, max, 65536, INT64_MAX},
                                     {Op::DIV, uint64_t(-9), 2, -4},
                                     {Op::MOD, uint64_t(-9), 2, -1},
                                     {Op::SAR, min, 64, INT64_MIN},
                                     {Op::AND, 7, 3, 3},
                                     {Op::OR, 5, 2, 7},
                                     {Op::XOR, 5, 3, 6},
                                     {Op::CMPEQ, min, min, 1},
                                     {Op::CMPNE, min, max, 1},
                                     {Op::CMPLT, min, 0, 1},
                                     {Op::CMPLE, neg, neg, 1},
                                     {Op::CMPGT, 0, neg, 1},
                                     {Op::CMPGE, neg, 0, 0}};
    for (const auto &v : arithmetic) {
        Case c("arithmetic " + std::to_string(cases.size()));
        c.code.literal(0, v.a);
        c.code.literal(1, v.b);
        c.code.op(v.op, 0, 0, 1, v.op == Op::CLAMP ? uint32_t(-2) : 0);
        c.code.halt();
        c.value = v.value;
        c.used = 6;
        cases.push_back(c);
    }
    for (unsigned n : {65534, 65535}) {
        Case c("Tier1 exact gas " + std::to_string(n));
        c.code.op(Op::LOOP_BEGIN, 0, 0, 0, n);
        c.code.op(Op::LOOP_END);
        c.code.halt();
        if (n == 65535)
            c.status = Status::FAULT_OUT_OF_GAS;
        c.used = 65536;
        cases.push_back(c);
    }
    auto store = [&](Op op, uint64_t addr, int32_t displacement, Status status) {
        Case c("store precedence " + std::to_string(cases.size()));
        c.code.literal(4, addr);
        c.code.op(op, 0, 4, 0, displacement);
        c.code.halt();
        c.status = status;
        c.used = 4;
        cases.push_back(c);
    };
    store(Op::ST16, 1, 0, Status::FAULT_MEM_OOB);
    store(Op::ST8, 0, 0, Status::FAULT_MEM_RO);
    store(Op::ST8, UINT64_C(0x100000000), 0, Status::FAULT_MEM_OOB);
    store(Op::ST8, W, -1, Status::FAULT_MEM_OOB);

    Case full("ninth EMIT checks capacity before address and rolls back");
    full.initial = Bytes(48, 0xa5);
    full.final_state = full.initial;
    full.code.literal(1, P);
    full.code.op(Op::ST8, 0, 1, 0);
    for (unsigned i = 0; i < 8; ++i)
        full.code.op(Op::EMIT_ORDER, 0, 1);
    full.code.literal(1, UINT64_MAX);
    full.code.op(Op::EMIT_ORDER, 0, 1);
    full.code.halt();
    full.used = 78;
    full.status = Status::FAULT_OUTPUT_FULL;
    cases.push_back(full);

    // These programs share a store and an emission. A clearing rejection after
    // HALT preserves the store. Any execution fault must restore the old byte.
    Case rollback("successful store before over-limit bid");
    rollback.initial.resize(49);
    rollback.initial[0] = 1;
    rollback.initial[16] = 12;
    rollback.initial[24] = 4;
    rollback.context[1080] = 2;
    rollback.initial[48] = 0x99;
    rollback.final_state = rollback.initial;
    rollback.final_state[48] = 7;
    rollback.intents.assign(rollback.initial.begin(), rollback.initial.begin() + 48);
    rollback.code.literal(1, P);
    rollback.code.op(Op::ST8, 0, 1, 2, 48);
    rollback.code.op(Op::EMIT_ORDER, 0, 1);
    Program prefix = rollback.code;
    rollback.code.halt();
    rollback.used = 13;
    cases.push_back(rollback);
    for (const auto status : {Status::FAULT_MEM_OOB, Status::FAULT_MEM_RO, Status::FAULT_ARGUMENT,
                              Status::FAULT_OUT_OF_GAS}) {
        Case c = rollback;
        c.name = "rollback " + std::to_string(unsigned(status));
        c.code = prefix;
        c.final_state = c.initial;
        c.intents.clear();
        c.status = status;
        if (status == Status::FAULT_MEM_OOB) {
            c.code.op(Op::LD16, 0, 1, 0, 49);
            c.used = 14;
        }
        if (status == Status::FAULT_MEM_RO) {
            c.code.op(Op::ST8);
            c.used = 14;
        }
        if (status == Status::FAULT_ARGUMENT) {
            c.code.call(1);
            c.used = 13;
        }
        if (status == Status::FAULT_OUT_OF_GAS) {
            c.code.op(Op::LOOP_BEGIN, 0, 0, 0, 65535);
            c.code.op(Op::LOOP_END);
            c.used = 65536;
        }
        c.code.halt();
        cases.push_back(c);
    }

    // Each scalar/address literal uses exactly two units. The listed call
    // charge is independent of instruction decoding and metering.
    auto pre = [&](const char *name, unsigned id, std::initializer_list<uint64_t> args,
                   Bytes weights, Bytes initial, Bytes expected, unsigned charge,
                   Status status = Status::OK, int64_t value = 0) {
        Case c(name);
        unsigned reg = 1;
        for (auto arg : args)
            c.code.literal(reg++, arg);
        c.code.call(id);
        c.code.halt();
        c.used = 2 * unsigned(args.size()) + charge + (status == Status::OK);
        c.status = status;
        c.value = value;
        c.weights = std::move(weights);
        c.initial = std::move(initial);
        c.final_state = std::move(expected);
        cases.push_back(std::move(c));
    };
    const Bytes ab = {1, 2, 3, 254, 0, 5, 4, 255, 2, 253, 1, 254};
    pre("MATMUL published", 1, {W, W + 6, P, 2, 2, 3, 1}, ab, Bytes(4), {4, 252, 1, 254}, 1);
    // 70 outputs cover three lane iterations, unaligned DP4A loads, a one-byte
    // tail and negative floor. Last B row ends exactly at the allocation end.
    Bytes weights{0xa5};
    for (unsigned m = 0; m < 7; ++m)
        weights.insert(weights.end(), {1, 2, 3, 4, uint8_t(m)});
    for (unsigned n = 0; n < 10; ++n)
        weights.insert(weights.end(), {255, 1, 255, 1, uint8_t(-int(n))});
    Bytes product;
    for (int m = 0; m < 7; ++m)
        for (int n = 0; n < 10; ++n)
            product.push_back(uint8_t((2 - m * n) / 2 - ((2 - m * n) % 2 < 0)));
    pre("MATMUL unaligned and warp stride", 1, {W + 1, W + 36, P, 7, 10, 5, 1}, weights, Bytes(70),
        product, 6);
    pre("MATMUL saturates", 1, {W, W + 2, P, 1, 2, 2, 0}, {127, 127, 127, 127, 128, 128}, Bytes(2),
        {127, 128}, 1);
    pre("MATMUL rejects overlap", 1, {P, P, P, 1, 1, 1, 0}, {}, {3}, {3}, 1,
        Status::FAULT_ARGUMENT);
    pre("MATMUL scalar before pointers", 1, {neg, neg, neg, neg, 1, 1, 0}, {}, {}, {}, 1,
        Status::FAULT_ARGUMENT);
    pre("MATMUL gas before spans", 1, {neg, neg, neg, 256, 256, 4096, 31}, {}, {}, {}, 0,
        Status::FAULT_OUT_OF_GAS);

    pre("LUT published", 2, {P, 4, 0}, {}, {128, 255, 0, 127}, {0, 0, 0, 127}, 1);
    pre("LUT empty writable end", 2, {P + 1, 0, 4}, {}, {7}, {7}, 1);
    pre("LUT empty RO", 2, {W, 0, 0}, {}, {}, {}, 1, Status::FAULT_MEM_RO);
    pre("LUT empty OOB first", 2, {W + 1, 0, 0}, {}, {}, {}, 1, Status::FAULT_MEM_OOB);
    pre("LUT huge cost", 2, {neg, max, 0}, {}, {}, {}, 0, Status::FAULT_OUT_OF_GAS);
    pre("LUT negative len", 2, {neg, neg, 0}, {}, {}, {}, 1, Status::FAULT_ARGUMENT);
    pre("LUT full cost on OOB", 2, {P, 9, 1}, {}, {}, {}, 2, Status::FAULT_MEM_OOB);
    // A device replay also covers every byte of every constant-memory row.
    for (unsigned id = 0; id < 5; ++id) {
        Bytes input, expected;
        for (unsigned i = 0; i < 256; ++i) {
            input.push_back(uint8_t(i ^ 128));
            expected.push_back(uint8_t(LUT_ACT[id][i]));
        }
        pre("LUT all columns", 2, {P, 256, id}, {}, input, expected, 32);
    }
    pre("SOFTMAX published", 3, {W, P, 3, 1}, {32, 0, 224}, Bytes(6),
        {0x48, 0x92, 0x24, 0x49, 0x92, 0x24}, 12);
    pre("SOFTMAX singleton", 3, {W, P, 1, 31}, {128}, Bytes(2), {255, 255}, 4);
    pre("SOFTMAX equal", 3, {W, P, 2, 0}, {9, 9}, Bytes(4), {255, 127, 255, 127}, 8);
    // Maximum denominator, and a partial second warp iteration whose maximum
    // is in lane 2. With a 16-tick gap EXP2_LUT weights are 32768 and 65535.
    Bytes equal_q;
    for (unsigned i = 0; i < 256; ++i)
        append_le(equal_q, 65535 / 256, 2);
    pre("SOFTMAX maximum sum", 3, {W, P, 256, 0}, Bytes(256, 12), Bytes(512), equal_q, 1024);
    Bytes uneven(35, 0), uneven_q;
    uneven.back() = 16;
    for (auto x : uneven)
        append_le(uneven_q, (x ? 65535u : 32768u) * 65535u / (34u * 32768u + 65535u), 2);
    pre("SOFTMAX partial warp tail", 3, {W, P, 35, 0}, uneven, Bytes(70), uneven_q, 140);
    pre("SOFTMAX overlap", 3, {P, P, 2, 0}, {}, Bytes(4), Bytes(4), 8, Status::FAULT_ARGUMENT);
    pre("SOFTMAX misaligned RO", 3, {W, 1, 1, 0}, {0}, {}, {}, 4, Status::FAULT_MEM_OOB);

    Bytes tree(52); // feature at byte 0, tree nodes at 4, 20, 36
    store_le(tree.data(), 4, uint32_t(-2));
    store_le(tree.data() + 8, 4, uint32_t(-2));
    tree[12] = 1;
    tree[14] = 2;
    tree[22] = 1;
    tree[38] = 1;
    store_le(tree.data() + 32, 4, uint32_t(-5));
    tree[48] = 7;
    pre("TREE threshold equality", 4, {W, W + 4, 1}, tree, {}, {}, 2, Status::OK, -5);
    tree[0] = 255;
    pre("TREE right leaf", 4, {W, W + 4, 1}, tree, {}, {}, 2, Status::OK, 7);
    tree[38] = 0;
    tree[36] = 255;
    pre("TREE depth before feature read", 4, {W, W + 4, 1}, tree, {}, {}, 2,
        Status::FAULT_ARGUMENT);
    tree.resize(36);
    tree[0] = 254;
    tree[14] = 255;
    pre("TREE ignores missing right child", 4, {W, W + 4, 16}, tree, {}, {}, 32, Status::OK, -5);
    tree[4] = 255;
    pre("TREE missing visited feature", 4, {W, W + 4, 1}, tree, {}, {}, 2, Status::FAULT_MEM_OOB);
    tree[6] = 1;
    tree[16] = 9;
    pre("TREE leaf with empty features", 4, {W + 36, W + 4, 16}, tree, {}, {}, 32, Status::OK, 9);
    tree[6] = 2;
    pre("TREE invalid flags", 4, {W, W + 4, 1}, tree, {}, {}, 2, Status::FAULT_ARGUMENT);

    Case gas("gas before invalid scalar");
    gas.code.op(Op::LOOP_BEGIN, 0, 0, 0, 65535);
    gas.code.op(Op::LOOP_END);
    gas.code.call(4);
    gas.code.halt();
    gas.used = 65536;
    gas.status = Status::FAULT_OUT_OF_GAS;
    cases.push_back(gas);
    Case join("precompile reads through market/account join");
    join.context[1072] = 3;
    join.initial = {0};
    join.final_state = {15};
    join.weights = {4, 5};
    unsigned reg = 1;
    for (uint64_t arg : std::array<uint64_t, 7>{1071, W, P, 1, 1, 2, 0})
        join.code.literal(reg++, arg);
    join.code.call(1);
    join.code.halt();
    join.used = 16;
    cases.push_back(join);

    Case tier2("Tier2 last aligned scratch word and fresh scratch");
    tier2.tier = Tier::Tier2;
    tier2.context[0] = 123;
    tier2.id = UINT64_MAX;
    tier2.code.literal(1, T + 49152);
    tier2.code.op(Op::LD64, 0, 1, 0, uint32_t(-8));
    tier2.code.op(Op::ADD, 0, 0, 3);
    tier2.code.op(Op::ST64, 0, 1, 0, uint32_t(-8));
    tier2.code.op(Op::LD64, 0, 1, 0, uint32_t(-8));
    tier2.code.op(Op::ADD, 0, 0, 2);
    tier2.code.halt();
    tier2.used = 11;
    tier2.value = 122;
    cases.push_back(tier2);
    Case nested("nested loops, conditional jumps and early HALT");
    nested.code.op(Op::LOOP_BEGIN, 0, 0, 0, 2);
    nested.code.op(Op::LOOP_BEGIN, 0, 0, 0, 3);
    nested.code.op(Op::JZ, 0, 1, 0, 1); // forward over the MOVI
    nested.code.op(Op::MOVI, 0, 0, 0, 99);
    nested.code.op(Op::ADD, 0, 0, 2);
    nested.code.op(Op::LOOP_END);
    nested.code.op(Op::LOOP_END);
    nested.code.op(Op::LOOP_BEGIN, 0, 0, 0, 3);
    nested.code.op(Op::JNZ, 0, 0, 0, 1);
    nested.code.op(Op::MOVI, 0, 0, 0, 99);
    nested.code.halt();
    nested.code.op(Op::LOOP_END);
    nested.code.halt();
    nested.value = 42;
    nested.used = 26;
    cases.push_back(nested);

    Case emitted("ordered EMITs copy all 48 raw bytes, including reserved bytes");
    emitted.code.literal(1, P);
    emitted.initial.resize(48, 0xa5);
    emitted.code.op(Op::EMIT_ORDER, 0, 1);
    emitted.code.op(Op::ST32, 0, 1, 2, 12);
    emitted.code.op(Op::EMIT_ORDER, 0, 1);
    emitted.code.op(Op::LD32, 0, 1, 0, 16);
    emitted.code.halt();
    emitted.final_state = emitted.initial;
    store_le(emitted.final_state.data() + 12, 4, 7);
    emitted.intents = emitted.initial;
    emitted.intents.insert(emitted.intents.end(), emitted.final_state.begin(),
                           emitted.final_state.end());
    emitted.value = -1515870811;
    emitted.used = 23;
    cases.push_back(emitted);
    return cases;
}

Bytes tagged(const std::string &tag, std::initializer_list<Bytes> parts) {
    Bytes input(tag.begin(), tag.end());
    for (const auto &part : parts)
        input.insert(input.end(), part.begin(), part.end());
    return digest(input);
}

// Check the published wire offsets and the successful invocation's state in
// the Appendix B hashes, independently of any enclosing ledger implementation.
unsigned commitment_vectors(const Case &c, const Bytes &state) {
    const Bytes code_hash = tagged("amoeba/tensor/worm-code/v2", {c.code});
    const Bytes weights_hash = tagged("amoeba/tensor/worm-weights/v2", {c.weights});
    require(hex(code_hash) == "8181bab5a1b08a456b3f8ce3026435aa6fc1f948c7de62fa037c76beb5f6458f",
            "code hash");
    require(hex(weights_hash) == "cca3f7cab715710d9e50ff0e711d42864afc20b0452950def26895a81fb6ded3",
            "weights hash");
    const auto leaf = [&](uint64_t id) {
        Bytes hdr(sizeof(WormHeader));
        store_le(hdr.data(), 8, id);
        for (unsigned i = 0; i < 32; ++i)
            hdr[8 + i] = uint8_t(i);
        hdr[40] = 9;
        std::copy(code_hash.begin(), code_hash.end(), hdr.begin() + 48);
        std::copy(weights_hash.begin(), weights_hash.end(), hdr.begin() + 80);
        store_le(hdr.data() + 112, 8, 1000);
        store_le(hdr.data() + 120, 2, 1250);
        hdr[122] = 1;
        hdr[123] = 1;
        hdr[124] = 48;
        hdr[132] = 3;
        hdr[136] = 100;
        return tagged("amoeba/tensor/worm-state/v2", {hdr, state});
    };
    const Bytes a = leaf(7), b = leaf(8), d = leaf(9);
    require(hex(a) == "7eeeedc6d025fb8128537a591e2557fa065c923497302b6b91152b27e638cfcf", "leaf");
    const std::string root = "amoeba/tensor/worm-root/v2";
    const auto pair = [&](const Bytes &l, const Bytes &r) { return tagged(root, {{1}, l, r}); };
    const auto finish = [&](unsigned count, const Bytes &top) {
        Bytes prefix{2};
        append_le(prefix, count, 8);
        return hex(tagged(root, {prefix, top}));
    };
    require(finish(0, Bytes(32)) ==
                "22d06ce5abc4b01963e35e141303531ec5d7abe976425a3e78d68d3ef7e0faf3",
            "empty root");
    require(finish(1, a) == "d35a8299bb9a0e06480ac0f84e47b369f7592312379c4b1a98feb3efcfdde708",
            "singleton root");
    require(finish(3, pair(pair(a, b), pair(d, d))) ==
                "d1b00239e9172419c4de8146ea604d2a3acbbc46ecd20b99650c1486f7bed0be",
            "three-leaf root");
    Bytes tie(32);
    append_le(tie, 7, 8);
    append_le(tie, 2, 4);
    require(hex(tagged("amoeba/tensor/worm-tie/v1", {tie})) ==
                "9f23bae31dcf12e846bdfd82fcbc73a681afb69c59e20c4f7d93e3316293cbd4",
            "tie key");
    return 7;
}

// The evaluator writes its signal to r0. Feed it into the size of each quote
// and keep both the model outputs and the completed orders in persistent state.
void emit_quotes(Case &c, unsigned count) {
    c.code.literal(9, 31);
    c.code.op(Op::AND, 10, 0, 9);
    c.code.literal(9, 1);
    c.code.op(Op::ADD, 10, 10, 9);
    for (unsigned i = 0; i < count; ++i) {
        OrderIntent order{};
        order.action = uint8_t(Action::PLACE);
        order.side = uint8_t(i % 2 ? Side::ASK : Side::BID);
        order.client_order_id = uint32_t(count * c.id + i);
        const auto mid = signed64(load_le(c.context.data() + offsetof(MarketSnapshot, mid_price), 8));
        order.price = mid + (i % 2 ? 1 : -1) * (1 + int(i / 2));
        const size_t offset = c.initial.size();
        c.initial.resize(offset + sizeof(order));
        std::memcpy(c.initial.data() + offset, &order, sizeof(order));
        c.code.literal(8, P + offset);
        c.code.op(Op::ST64, 0, 8, 10, offsetof(OrderIntent, size));
        c.code.op(Op::EMIT_ORDER, 0, 8);
    }
    c.code.halt();
}

void precompile(Program &p, PrecompileId id, std::initializer_list<uint64_t> args) {
    unsigned reg = 1;
    for (auto arg : args)
        p.literal(reg++, arg);
    p.call(unsigned(id));
}

void fill_mlp_weights(Case &c) {
    uint32_t seed = uint32_t(c.id) + 1;
    for (auto &b : c.weights) {
        seed = seed * 1664525u + 1013904223u;
        b = uint8_t(int(seed >> 27) - 16);
    }
}

void mlp_workload(Case &c) {
    const bool large = c.tier == Tier::Tier2;
    const unsigned rows = large ? 4 : 1, hidden = large ? 64 : 32, outputs = hidden / 2;
    const unsigned input_bytes = rows * hidden, logits_bytes = rows * outputs;
    const unsigned second_weights = input_bytes + hidden * hidden;
    c.weights.resize(second_weights + hidden * outputs);
    fill_mlp_weights(c);

    // Exercise the upper end of the tier's scratch window with the hidden layer.
    const uint64_t layer = T + scratch_size(c.tier) - input_bytes;
    precompile(c.code, PrecompileId::MATMUL_I8, {W, W + input_bytes, layer, rows, hidden, hidden, 4});
    precompile(c.code, PrecompileId::LUT_ACT,
               {layer, input_bytes, unsigned(large ? LutId::SILU : LutId::GELU)});
    precompile(c.code, PrecompileId::MATMUL_I8,
               {layer, W + second_weights, P, rows, outputs, hidden, 4});
    if (!large)
        precompile(c.code, PrecompileId::LUT_ACT, {P, outputs, unsigned(LutId::TANH)});

    // Keep every row of logits. The last row supplies this tick's forecast.
    precompile(c.code, PrecompileId::SOFTMAX_Q,
               {P + logits_bytes - outputs, P + logits_bytes, outputs, 1});
    c.initial.resize(logits_bytes + 2 * outputs);
    c.code.literal(8, P + logits_bytes);
    c.code.op(Op::LD16, 0, 8);
    emit_quotes(c, large ? 8 : 4);
}

void lob_mlp_workload(Case &c) {
    // 16 levels per side, with price in ticks from mid and size in lots.
    MarketSnapshot market{};
    market.oracle_mark_price = market.mid_price = 100;
    market.spread = 2;
    market.bid_levels = market.ask_levels = 16;
    for (int i = 0; i < 16; ++i) {
        market.bids[i] = {99 - i, 1 + ((7 * i) % 16), 1, 0};
        market.asks[i] = {101 + i, 1 + ((5 * i) % 16), 1, 0};
    }
    std::memcpy(c.context.data(), &market, sizeof(market));
    c.code.literal(8, 0);
    c.code.op(Op::LD64, 9, 8, 0, offsetof(MarketSnapshot, mid_price));
    c.code.literal(10, T);
    c.code.literal(11, sizeof(BookLevel));
    c.code.literal(12, 2);
    for (auto side : {offsetof(MarketSnapshot, bids), offsetof(MarketSnapshot, asks)}) {
        c.code.literal(8, side);
        c.code.op(Op::LOOP_BEGIN, 0, 0, 0, 16);
        c.code.op(Op::LD64, 13, 8, 0, offsetof(BookLevel, price));
        c.code.op(Op::SUB, 13, 13, 9);
        c.code.op(Op::ST8, 0, 10, 13);
        c.code.op(Op::LD64, 13, 8, 0, offsetof(BookLevel, size));
        c.code.op(Op::ST8, 0, 10, 13, 1);
        c.code.op(Op::ADD, 8, 8, 11);
        c.code.op(Op::ADD, 10, 10, 12);
        c.code.op(Op::LOOP_END);
    }

    constexpr unsigned w2 = 128 * 64, w3 = w2 + 64 * 128, params = w3 + 16 * 64;
    static_assert(params == 17408);
    c.weights.resize(params);
    fill_mlp_weights(c);
    constexpr uint64_t hidden1 = T + 64, hidden2 = hidden1 + 128;
    precompile(c.code, PrecompileId::MATMUL_I8, {T, W, hidden1, 1, 128, 64, 5});
    precompile(c.code, PrecompileId::LUT_ACT, {hidden1, 128, unsigned(LutId::GELU)});
    precompile(c.code, PrecompileId::MATMUL_I8, {hidden1, W + w2, hidden2, 1, 64, 128, 5});
    precompile(c.code, PrecompileId::LUT_ACT, {hidden2, 64, unsigned(LutId::SILU)});
    precompile(c.code, PrecompileId::MATMUL_I8, {hidden2, W + w3, P, 1, 16, 64, 5});
    precompile(c.code, PrecompileId::SOFTMAX_Q, {P, P + 16, 16, 1});
    c.initial.resize(16 + 2 * 16);
    c.code.literal(8, P + 16);
    c.code.op(Op::LD16, 0, 8);
    emit_quotes(c, 4);
}

void tree_workload(Case &c) {
    constexpr unsigned depth = 8, splits = (1u << depth) - 1, leaves = 128;
    // All paths take eight decisions. Sharing terminal scores keeps the four
    // distinct trees and their bytecode inside Tier 1's 32 KiB image.
    for (unsigned f = 0; f < depth; ++f)
        append_le(c.weights, (c.id * 13 + f * 29) % 101, 4);
    c.initial.resize(5 * 8); // EMA followed by the four tree predictions.
    store_le(c.initial.data(), 8, c.id % 47);
    c.code.literal(11, P);
    c.code.literal(12, 0);
    for (unsigned t = 0; t < 4; ++t) {
        const uint64_t tree = W + c.weights.size();
        for (unsigned n = 0; n < splits + leaves; ++n) {
            TreeNode node{};
            if (n < splits) {
                node.feature_idx = (n + t) % depth;
                node.threshold = int32_t((n * 17 + t * 7) % 101);
                const unsigned left = 2 * n + 1;
                node.left = left < splits ? left : splits + (left - splits) % leaves;
                node.right = node.left + 1;
            } else {
                node.flags = 1;
                node.leaf_value = int32_t((n * 19 + t * 23) % 127) - 63;
            }
            const auto *bytes = reinterpret_cast<const uint8_t *>(&node);
            c.weights.insert(c.weights.end(), bytes, bytes + sizeof(node));
        }
        precompile(c.code, PrecompileId::TREE_EVAL, {W, tree, depth});
        c.code.op(Op::ST64, 0, 11, 0, 8 * (t + 1));
        c.code.op(Op::ADD, 12, 12, 0);
    }
    // EMA += (forest_mean - EMA) >> 3, using signed arithmetic shifts.
    c.code.literal(9, 2);
    c.code.op(Op::SAR, 12, 12, 9);
    c.code.op(Op::LD64, 13, 11);
    c.code.op(Op::SUB, 12, 12, 13);
    c.code.literal(9, 3);
    c.code.op(Op::SAR, 12, 12, 9);
    c.code.op(Op::ADD, 0, 13, 12);
    c.code.op(Op::ST64, 0, 11, 0);
    emit_quotes(c, 2);
}

enum class Workload { MlpT1, TreeT1, MlpT2, LobMlpT2 };

void benchmark_reference(Case &c, unsigned expected_intents, unsigned steps) {
    const Result ref = host_reference(c, c.final_state, steps);
    require(ref.status == Status::OK && ref.intent_count == expected_intents,
            c.name + " reference execution");
    c.value = ref.return_value;
    c.used = ref.units_used;
    const auto *slots = reinterpret_cast<const uint8_t *>(ref.intents);
    c.intents.assign(slots, slots + ref.intent_count * sizeof(OrderIntent));
    check_result(c, ref, c.final_state); // Includes zero bytes in every unused slot.
}

Case benchmark_case(Workload workload, unsigned id) {
    const bool tree = workload == Workload::TreeT1, lob = workload == Workload::LobMlpT2;
    const bool large = lob || workload == Workload::MlpT2;
    Case c(lob ? "mlp-15k-t2" : tree ? "tree-t1" : large ? "mlp-t2" : "mlp-t1");
    c.name += " worm " + std::to_string(id);
    c.id = id;
    c.tier = large ? Tier::Tier2 : Tier::Tier1;
    if (lob)
        lob_mlp_workload(c);
    else if (tree)
        tree_workload(c);
    else
        mlp_workload(c);
    require(c.code.size() + c.weights.size() <= (large ? 262144u : 32768u) &&
                c.initial.size() <= (large ? 16384u : 4096u), c.name + " tier limits");
    benchmark_reference(c, tree ? 2 : workload == Workload::MlpT2 ? 8 : 4, 1);
    return c;
}

#ifndef TC_WORM_VM_HOST_ONLY
void cuda_check(cudaError_t err, const char *operation) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(err));
}

template <typename T> struct DeviceBuffer {
    T *ptr = nullptr;
    DeviceBuffer() = default;
    void allocate(size_t n) {
        cuda_check(cudaMalloc(&ptr, std::max<size_t>(1, n) * sizeof(T)), "cudaMalloc");
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    ~DeviceBuffer() { cudaFree(ptr); }
    void upload(const void *src, size_t n, size_t offset = 0) {
        if (n)
            cuda_check(cudaMemcpy(ptr + offset, src, n * sizeof(T), cudaMemcpyHostToDevice),
                       "upload");
    }
    void read(void *dst, size_t n, size_t offset = 0) const {
        if (n)
            cuda_check(cudaMemcpy(dst, ptr + offset, n * sizeof(T), cudaMemcpyDeviceToHost),
                       "readback");
    }
};

void require_cuda_device() {
    int count = 0;
    const auto err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0)
        throw std::runtime_error(std::string("no CUDA device available; GPU execution skipped/unavailable") +
                                 (err == cudaSuccess ? "" : std::string(": ") + cudaGetErrorString(err)));
}

class GpuBatch {
    const std::vector<Case> &cases;
    DeviceBuffer<MarketSnapshot> markets;
    DeviceBuffer<WormAccountView> accounts;
    DeviceBuffer<Invocation> descriptors;
    DeviceBuffer<Result> outputs;
    DeviceBuffer<uint8_t> image, state, staging;
    Bytes initial;
    unsigned shared = 0;
    bool independent_markets = false;

public:
    explicit GpuBatch(const std::vector<Case> &inputs) : cases(inputs) {
        require(!cases.empty(), "empty GPU launch");
        Bytes images;
        std::vector<MarketSnapshot> snapshots(cases.size());
        std::vector<WormAccountView> views(cases.size());
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto &c = cases[i];
            std::memcpy(&snapshots[i], c.context.data(), sizeof(MarketSnapshot));
            std::memcpy(&views[i], c.context.data() + sizeof(MarketSnapshot), sizeof(WormAccountView));
            independent_markets |= std::memcmp(&snapshots[0], &snapshots[i], sizeof(MarketSnapshot)) != 0;
            images.insert(images.end(), c.code.begin(), c.code.end());
            images.insert(images.end(), c.weights.begin(), c.weights.end());
            initial.insert(initial.end(), c.initial.begin(), c.initial.end());
            shared = std::max(shared, scratch_size(c.tier));
        }
        markets.allocate(independent_markets ? cases.size() : 1);
        markets.upload(snapshots.data(), independent_markets ? cases.size() : 1);
        accounts.allocate(cases.size());
        accounts.upload(views.data(), cases.size());
        image.allocate(images.size());
        image.upload(images.data(), images.size());
        state.allocate(initial.size());
        staging.allocate(initial.size());
        descriptors.allocate(cases.size());
        outputs.allocate(cases.size());

        std::vector<Invocation> vms;
        size_t pc = 0, offset = 0;
        for (const auto &c : cases) {
            const auto *code = image.ptr + pc;
            vms.push_back({c.id, c.tier, code, code + c.code.size(), state.ptr + offset,
                           staging.ptr + offset, uint32_t(c.weights.size()), uint32_t(c.initial.size())});
            pc += c.code.size() + c.weights.size();
            offset += c.initial.size();
        }
        descriptors.upload(vms.data(), cases.size());
        if (shared == scratch_size(Tier::Tier2))
            cuda_check(cudaFuncSetAttribute(tc_worm_vm_tick,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)),
                       "Tier 2 dynamic shared memory");
        reset();
    }

    void reset() {
        state.upload(initial.data(), initial.size());
        if (!initial.empty())
            cuda_check(cudaMemset(staging.ptr, 0xcc, initial.size()), "poison staging");
        cuda_check(cudaMemset(outputs.ptr, 0xa5, cases.size() * sizeof(Result)), "poison outputs");
    }

    void launch(size_t first, unsigned blocks, unsigned scratch, cudaStream_t stream = nullptr) const {
        tc_worm_vm_tick<<<blocks, 32, scratch, stream>>>(
            markets.ptr + (independent_markets ? first : 0), accounts.ptr + first,
            descriptors.ptr + first, outputs.ptr + first, independent_markets);
        cuda_check(cudaGetLastError(), "launch tc_worm_vm_tick");
    }

    unsigned dynamic_smem() const { return shared; }

    void launch_batch() const { launch(0, unsigned(cases.size()), shared); }

    void verify() const {
        std::vector<Result> results(cases.size());
        Bytes states(initial.size());
        outputs.read(results.data(), cases.size());
        state.read(states.data(), states.size());
        auto begin = states.cbegin();
        for (size_t i = 0; i < cases.size(); ++i) {
            auto end = begin + cases[i].initial.size();
            const Bytes readback(begin, end);
            check_result(cases[i], results[i], readback);
            if (cases[i].appendix_b)
                commitment_vectors(cases[i], readback);
            begin = end;
        }
    }
};

void verify_gpu(const std::vector<Case> &cases) {
    if (cases.empty())
        return;
    GpuBatch batch(cases);
    batch.launch_batch();
    batch.verify();
    // Reset even the unused output slots. Matching the same complete golden
    // record twice checks geometry parity without comparing C++ struct padding.
    batch.reset();
    for (size_t i = 0; i < cases.size(); ++i)
        batch.launch(i, 1, scratch_size(cases[i].tier));
    batch.verify();
}

struct Event {
    cudaEvent_t event;
    explicit Event(unsigned flags = cudaEventDefault) {
        cuda_check(cudaEventCreateWithFlags(&event, flags), "create event");
    }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { cudaEventDestroy(event); }
    void record(cudaStream_t stream = nullptr) const {
        cuda_check(cudaEventRecord(event, stream), "record event");
    }
    void wait_on(cudaStream_t stream) const {
        cuda_check(cudaStreamWaitEvent(stream, event, 0), "wait for event");
    }
};

struct Stream {
    cudaStream_t stream;
    Stream() {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    ~Stream() { cudaStreamDestroy(stream); }
};

void benchmark(const char *name, unsigned mlp_t1, unsigned tree_t1, unsigned mlp_t2,
               Workload tier2_model = Workload::MlpT2, bool split = false) {
    const unsigned worms = mlp_t1 + tree_t1 + mlp_t2;
    std::vector<Case> cases;
    cases.reserve(worms);
    for (unsigned i = 0; i < worms; ++i) {
        const auto workload = i < mlp_t1 ? Workload::MlpT1 :
                              i < mlp_t1 + tree_t1 ? Workload::TreeT1 : tier2_model;
        cases.push_back(benchmark_case(workload, i));
    }

    GpuBatch batch(cases);
    Stream tier2;
    Event start, stop, tier2_done(cudaEventDisableTiming);
    const unsigned tier1_worms = mlp_t1 + tree_t1;
    auto tick = [&] {
        start.record();
        if (split) {
            // Fork from the timing stream, then join before stopping the clock.
            start.wait_on(tier2.stream);
            batch.launch(0, tier1_worms, scratch_size(Tier::Tier1));
            batch.launch(tier1_worms, mlp_t2, scratch_size(Tier::Tier2), tier2.stream);
            tier2_done.record(tier2.stream);
            tier2_done.wait_on(nullptr);
        } else {
            batch.launch_batch();
        }
        stop.record();
    };
    tick();
    batch.verify();
    // Model images and state stay resident across ticks, including the EMA.
    constexpr unsigned warmups = 5;
    for (unsigned i = 0; i < warmups; ++i)
        tick();
    cuda_check(cudaDeviceSynchronize(), "warmup tc_worm_vm_tick");
    std::array<double, 50> us{};
    for (double &sample : us) {
        tick();
        cuda_check(cudaEventSynchronize(stop.event), "timed tc_worm_vm_tick");
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, start.event, stop.event), "elapsed GPU time");
        sample = 1000.0 * ms;
    }
    // Replay from the opening state after timing. The resident device state
    // includes the initial verification launch, all warmups and every sample.
    uint64_t total_units = 0;
    for (auto &c : cases) {
        benchmark_reference(c, c.intents.size() / sizeof(OrderIntent), 1 + warmups + us.size());
        total_units += c.used;
    }
    batch.verify();

    cudaFuncAttributes attributes{};
    cuda_check(cudaFuncGetAttributes(&attributes, tc_worm_vm_tick), "kernel attributes");
    int active_blocks = 0;
    cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, tc_worm_vm_tick,
                                                             32, batch.dynamic_smem()),
               "kernel occupancy");
    int tier1_blocks = 0;
    if (split)
        cuda_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                       &tier1_blocks, tc_worm_vm_tick, 32, scratch_size(Tier::Tier1)),
                   "Tier 1 kernel occupancy");
    std::sort(us.begin(), us.end());
    const double median = (us[24] + us[25]) / 2;
    const double p95 = us[47]; // Nearest rank: ceil(0.95 * 50).
    const double p99 = us.back(); // Nearest rank: ceil(0.99 * 50).
    require(median > 0, "zero median GPU event duration");
    const char *tier = mlp_t2 == 0 ? "1" : mlp_t2 == worms ? "2" : "mixed";
    std::cout << std::fixed << std::setprecision(3) << name << ',' << tier << ',' << worms
              << ',' << median << ',' << p95 << ',' << p99 << ',' << worms * 1000 / median
              << ',' << double(total_units) / worms << ',' << attributes.numRegs
              << ',' << attributes.sharedSizeBytes << ',' << attributes.localSizeBytes
              << ',';
    if (split)
        std::cout << scratch_size(Tier::Tier1) << '/';
    std::cout << batch.dynamic_smem() << ',';
    if (split)
        std::cout << tier1_blocks << '/';
    std::cout << active_blocks
              << ',' << (p99 <= 2000 ? "true" : "false") << '\n';
}

void benchmark_gpu() {
    std::cout << "workload,tier,worms,median_us,p95_us,p99_us,worms_per_ms,units_per_worm,"
                 "regs,static_smem_bytes,local_size_bytes,dyn_smem_bytes,active_blocks_per_sm,within_2ms_budget\n";
    for (unsigned n : {32, 64, 128, 256})
        benchmark("mlp-t1", n, 0, 0);
    for (unsigned n : {64, 256, 1024})
        benchmark("tree-t1", 0, n, 0);
    for (unsigned n : {16, 64, 128})
        benchmark("mlp-t2", 0, 0, n);
    for (unsigned n : {16, 64, 76, 128})
        benchmark("mlp-15k-t2", 0, 0, n, Workload::LobMlpT2);
    benchmark("mixed-80", 32, 32, 16);
    benchmark("mixed-80-split", 32, 32, 16, Workload::MlpT2, true);
}
#endif

Bytes read_bytes(std::istream &file, size_t n) {
    Bytes bytes(n);
    if (n)
        require(bool(file.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(n))),
                "truncated bundle");
    return bytes;
}

uint64_t field(std::istream &file, unsigned n) { return load_le(read_bytes(file, n).data(), n); }

unsigned verify_bundle(const std::string &path, bool gpu, const Case &appendix) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file), "cannot open " + path);
    const Bytes magic = read_bytes(file, 8);
    require(std::string(magic.begin(), magic.end()) == "WVMVEC01", "bundle magic");
    const unsigned count = unsigned(field(file, 4));
    require(field(file, 4) == 0, "bundle reserved word");
#ifndef TC_WORM_VM_HOST_ONLY
    std::vector<Case> cases;
#else
    (void)gpu;
#endif
    for (unsigned i = 0; i < count; ++i) {
        Case c("bundle case " + std::to_string(i));
        c.tier = Tier(field(file, 1));
        c.status = Status(field(file, 1));
        const unsigned intents = unsigned(field(file, 1));
        require((c.tier == Tier::Tier1 || c.tier == Tier::Tier2) &&
                    c.status <= Status::FAULT_ARGUMENT && intents <= 8 && field(file, 1) == 0,
                c.name + " header");
        c.used = unsigned(field(file, 4));
        c.value = signed64(field(file, 8));
        c.id = field(file, 8);
        const uint64_t context_len = field(file, 4), code_len = field(file, 4);
        const uint64_t weights_len = field(file, 4), state_len = field(file, 4);
        require(context_len == sizeof(WormContext) &&
                    code_len + weights_len <= (c.tier == Tier::Tier1 ? 32768u : 262144u) &&
                    state_len <= (c.tier == Tier::Tier1 ? 4096u : 16384u),
                c.name + " lengths");
        c.context = read_bytes(file, context_len);
        static_cast<Bytes &>(c.code) = read_bytes(file, code_len);
        c.weights = read_bytes(file, weights_len);
        c.initial = read_bytes(file, state_len);
        c.final_state = read_bytes(file, state_len);
        c.intents = read_bytes(file, 48 * intents);
        c.appendix_b = c.id == appendix.id && c.tier == appendix.tier &&
                       c.code == appendix.code && c.weights == appendix.weights &&
                       c.initial == appendix.initial;
        run_host(c);
#ifndef TC_WORM_VM_HOST_ONLY
        if (gpu)
            cases.push_back(std::move(c));
#endif
    }
    require(file.peek() == std::char_traits<char>::eof() && !file.bad(),
            "trailing bundle bytes or read error");
#ifndef TC_WORM_VM_HOST_ONLY
    if (gpu)
        verify_gpu(cases);
#endif
    return count;
}
} // namespace

int main(int argc, char **argv) {
    try {
        bool gpu = false, bench = false;
        std::string bundle;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--gpu")
                gpu = true;
            else if (arg == "--bench-gpu")
                bench = true;
            else if (arg == "--verify-bundle" && i + 1 < argc)
                bundle = argv[++i];
            else
                throw std::runtime_error("usage: worm_vm_selftest [--gpu] [--verify-bundle FILE] [--bench-gpu]");
        }
#ifdef TC_WORM_VM_HOST_ONLY
        require(!gpu && !bench, "no CUDA device available; GPU execution skipped/unavailable (host-only build)");
#else
        if (gpu || bench)
            require_cuda_device();
        if (bench && !gpu && bundle.empty()) {
            benchmark_gpu();
            return 0;
        }
#endif
        const unsigned hashes = lut_tests(), verifier = verifier_tests();
        context_tests();
        const auto cases = examples();
        for (const auto &c : cases)
            run_host(c);
        for (Workload workload : {Workload::MlpT1, Workload::TreeT1, Workload::MlpT2, Workload::LobMlpT2})
            benchmark_case(workload, 0);
        const unsigned roots = commitment_vectors(cases.front(), cases.front().final_state);
        std::cout << "PASS host: " << hashes << " table digests, " << verifier
                  << " verifier cases, 3 context checks, " << cases.size() << " VM invocations, " << roots
                  << " Appendix B commitment digests, 4 benchmark workloads\n";
#ifndef TC_WORM_VM_HOST_ONLY
        if (gpu) {
            verify_gpu(cases);
            std::cout << "PASS CUDA: " << cases.size() << " VM invocations (batch and singletons)\n";
        }
#endif
        if (!bundle.empty()) {
            const unsigned count = verify_bundle(bundle, gpu, cases.front());
            std::cout << "PASS WVMVEC01: " << count << " cases ("
                      << (gpu ? "host, CUDA batch and singletons" : "host") << ")\n";
        }
#ifndef TC_WORM_VM_HOST_ONLY
        if (bench)
            benchmark_gpu();
#endif
        return 0;
    } catch (const std::exception &err) {
        std::cerr << "FAIL: " << err.what() << '\n';
        return 1;
    }
}
