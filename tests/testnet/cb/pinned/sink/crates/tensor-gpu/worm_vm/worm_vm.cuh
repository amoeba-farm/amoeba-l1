#pragma once

#include "worm_precompiles.cuh"

namespace tc_worm {

struct Instruction {
    Opcode op;
    unsigned dst, a, b, aux;
    int32_t imm;
    WORM_FN explicit Instruction(uint64_t word)
        : op(Opcode(uint8_t(word))), dst(unsigned(word >> 8) & 15), a(unsigned(word >> 12) & 15),
          b(unsigned(word >> 16) & 15), aux(uint8_t(word >> 24)),
          imm(signed32(uint32_t(word >> 32))) {}
};

WORM_FN bool canonical(uint64_t word, const Instruction &ins) {
    constexpr uint64_t D = 0xf00, A = 0xf000, B = 0xf0000, X = 0xff000000;
    constexpr uint64_t I = UINT64_C(0xffffffff00000000);
    uint64_t operands;
    switch (ins.op) {
    case Opcode::ADD:
    case Opcode::SUB:
    case Opcode::MUL:
    case Opcode::DIV:
    case Opcode::MOD:
    case Opcode::AND:
    case Opcode::OR:
    case Opcode::XOR:
    case Opcode::SHL:
    case Opcode::SHR_U:
    case Opcode::SAR:
    case Opcode::SADD:
    case Opcode::SSUB:
    case Opcode::SMUL:
    case Opcode::Q16_MUL:
    case Opcode::CMPEQ:
    case Opcode::CMPNE:
    case Opcode::CMPLT:
    case Opcode::CMPLE:
    case Opcode::CMPGT:
    case Opcode::CMPGE:
        operands = D | A | B;
        break;
    case Opcode::CLAMP:
        operands = D | A | B | I;
        break;
    case Opcode::MOV:
        operands = D | A;
        break;
    case Opcode::MOVI:
    case Opcode::MOVI_HI:
        operands = D | I;
        break;
    case Opcode::LD8:
    case Opcode::LD8U:
    case Opcode::LD16:
    case Opcode::LD32:
    case Opcode::LD64:
        operands = D | A | I;
        break;
    case Opcode::ST8:
    case Opcode::ST16:
    case Opcode::ST32:
    case Opcode::ST64:
        operands = A | B | I;
        break;
    case Opcode::JMP:
    case Opcode::LOOP_BEGIN:
        operands = I;
        break;
    case Opcode::JZ:
    case Opcode::JNZ:
        operands = A | I;
        break;
    case Opcode::HALT:
    case Opcode::LOOP_END:
        operands = 0;
        break;
    case Opcode::EMIT_ORDER:
        operands = A;
        break;
    case Opcode::PRECOMPILE:
        if (ins.aux < 1 || ins.aux > 4)
            return false;
        operands = X;
        break;
    default:
        return false;
    }
    return !(word & ~(operands | 0xff));
}

// Admission supplies one u32 per word of temporary space. The innermost
// BEGIN uniquely identifies the entire lexical stack via its fixed ancestry.
WORM_FN bool verify_bytecode(const uint8_t *code, uint32_t len, uint32_t *enclosing) {
    if (!len || len % 8)
        return false;
    const unsigned words = len / 8;
    if (load_le(code + len - 8, 8) != uint8_t(Opcode::HALT))
        return false;
    uint32_t stack[4];
    unsigned depth = 0;
    for (unsigned pc = 0; pc < words; ++pc) {
        const uint64_t word = load_le(code + 8 * pc, 8);
        const Instruction ins(word);
        if (!canonical(word, ins))
            return false;
        enclosing[pc] = depth ? stack[depth - 1] : UINT32_MAX;
        if (ins.op == Opcode::LOOP_BEGIN) {
            if (ins.imm < 1 || depth == 4)
                return false;
            stack[depth++] = pc;
        } else if (ins.op == Opcode::LOOP_END) {
            if (!depth)
                return false;
            --depth;
        }
    }
    if (depth)
        return false;
    for (unsigned pc = 0; pc < words; ++pc) {
        const Instruction ins(load_le(code + 8 * pc, 8));
        if (ins.op == Opcode::JMP || ins.op == Opcode::JZ || ins.op == Opcode::JNZ) {
            if (ins.imm < 0)
                return false;
            const uint64_t target = uint64_t(pc) + 1 + unsigned(ins.imm);
            if (target >= words || enclosing[pc] != enclosing[target])
                return false;
        }
    }
    return true;
}

WORM_FN uint64_t saturating(Opcode op, uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    const uint64_t sign_a = uint64_t(0) - (a >> 63);
    const uint64_t sign_b = uint64_t(0) - (b >> 63);
    uint64_t hi, lo;
    if (op == Opcode::SADD) {
        lo = a + b;
        hi = sign_a + sign_b + (lo < a);
    } else if (op == Opcode::SSUB) {
        lo = a - b;
        hi = sign_a - sign_b - (a < b);
    } else {
        lo = a * b;
        hi = uint64_t(__mul64hi(signed64(a), signed64(b)));
        if (op == Opcode::Q16_MUL) {
            lo = (lo >> 16) | (hi << 48);
            hi = sar64(hi, 16);
        }
    }
    if (hi == uint64_t(0) - (lo >> 63))
        return lo;
    return hi >> 63 ? uint64_t(INT64_MIN) : uint64_t(INT64_MAX);
#else
    const __int128 x = signed64(a), y = signed64(b);
    __int128 exact;
    if (op == Opcode::SADD)
        exact = x + y;
    else if (op == Opcode::SSUB)
        exact = x - y;
    else {
        exact = x * y;
        if (op == Opcode::Q16_MUL)
            exact = exact / 65536 - (exact % 65536 < 0);
    }
    if (exact < INT64_MIN)
        return uint64_t(INT64_MIN);
    if (exact > INT64_MAX)
        return uint64_t(INT64_MAX);
    return uint64_t(exact);
#endif
}

WORM_FN uint64_t alu(const Instruction &ins, uint64_t old, uint64_t a, uint64_t b) {
    const int64_t x = signed64(a), y = signed64(b);
    switch (ins.op) {
    case Opcode::ADD:
        return a + b;
    case Opcode::SUB:
        return a - b;
    case Opcode::MUL:
        return a * b;
    case Opcode::DIV:
    case Opcode::MOD:
        if (!b)
            return 0;
        if (x == INT64_MIN && y == -1)
            return ins.op == Opcode::DIV ? a : 0;
        return uint64_t(ins.op == Opcode::DIV ? x / y : x % y);
    case Opcode::AND:
        return a & b;
    case Opcode::OR:
        return a | b;
    case Opcode::XOR:
        return a ^ b;
    case Opcode::SHL:
        return a << (b & 63);
    case Opcode::SHR_U:
        return a >> (b & 63);
    case Opcode::SAR:
        return sar64(a, unsigned(b));
    case Opcode::SADD:
    case Opcode::SSUB:
    case Opcode::SMUL:
    case Opcode::Q16_MUL:
        return saturating(ins.op, a, b);
    case Opcode::CLAMP: {
        const int64_t lower = x < y ? y : x;
        return uint64_t(lower < ins.imm ? lower : ins.imm);
    }
    case Opcode::MOV:
        return a;
    case Opcode::MOVI:
        return uint64_t(ins.imm);
    case Opcode::MOVI_HI:
        return (old & UINT32_MAX) | (uint64_t(uint32_t(ins.imm)) << 32);
    case Opcode::CMPEQ:
        return a == b;
    case Opcode::CMPNE:
        return a != b;
    case Opcode::CMPLT:
        return x < y;
    case Opcode::CMPLE:
        return x <= y;
    case Opcode::CMPGT:
        return x > y;
    case Opcode::CMPGE:
        return x >= y;
    default:
        return 0; // Caller dispatches verified ALU opcodes only.
    }
}

WORM_FN Status load_store(const Instruction &ins, const Memory &mem, uint64_t address, uint64_t b,
                          uint64_t &dst) {
    const bool write = ins.op >= Opcode::ST8;
    const unsigned base = uint8_t(write ? Opcode::ST8 : Opcode::LD8U);
    const unsigned width = ins.op == Opcode::LD8 ? 1 : 1u << (uint8_t(ins.op) - base);
    Span span;
    const Status s = resolve(mem, address, ins.imm, width, width, write, span);
    if (s != Status::OK)
        return s;
    if (write) {
        store_le(span.write, width, b);
    } else {
        dst = load_le(span.read, width);
        if (ins.op != Opcode::LD8U && width < 8) {
            const uint64_t sign = uint64_t(1) << (width * 8 - 1);
            dst = (dst ^ sign) - sign;
        }
    }
    return Status::OK;
}

WORM_FN uint32_t scratch_size(Tier tier) { return tier == Tier::Tier1 ? 16384 : 49152; }
WORM_FN uint32_t budget(Tier tier) { return tier == Tier::Tier1 ? 65536 : 262144; }

// Private invocation descriptors, not wire records. Bytecode was verified at
// upload; the caller supplies valid tier lengths and disjoint writable slots.
struct Invocation {
    uint64_t worm_id;
    Tier tier;
    const uint8_t *code, *weights;
    uint8_t *state, *private_state;
    uint32_t weights_len, state_len;
};
struct Result {
    Status status;
    uint8_t intent_count;
    uint32_t units_used;
    int64_t return_value;
    OrderIntent intents[8];
};

WORM_FN void clear_intents(Result &out, Workers workers) {
    auto *bytes = reinterpret_cast<uint8_t *>(&out.intents);
    for (unsigned i = workers.lane; i < sizeof(out.intents); i += workers.count)
        bytes[i] = 0;
}

struct LoopFrame {
    unsigned body, remaining;
};
struct VmState {
    uint64_t r[16]; // Raw two's-complement register bits.
    LoopFrame loops[4];
};
static_assert(sizeof(VmState) == 160);

// The leader runs scalar instructions until the warp has work or the tick ends.
// Only the leader owns pc, depth, gas, and the staged intent count.
WORM_FN unsigned advance_scalar(const Invocation &vm, const Memory &mem, VmState &state,
                                Result &out, unsigned &pc, unsigned &depth, unsigned &count,
                                unsigned &used, Status &status) {
    auto &r = state.r;
    auto &loops = state.loops;
    while (true) {
        const uint8_t *word = vm.code + 8 * pc;
        uint64_t bits;
#ifdef __CUDA_ARCH__
        if ((uintptr_t(vm.code) & 7) == 0)
            copy_word64(&bits, word);
        else
#endif
            bits = load_le(word, 8);
        const Instruction ins(bits);
        ++pc;
        const bool memory_op = ins.op >= Opcode::LD8 && ins.op <= Opcode::ST64;
        Charge charge{1, Status::OK};
        if (memory_op)
            charge.cost = 2;
        else if (ins.op == Opcode::EMIT_ORDER)
            charge.cost = 8;
        else if (ins.op == Opcode::PRECOMPILE)
            charge = precompile_charge(PrecompileId(ins.aux), r);
        if (charge.cost > budget(vm.tier) - used) {
            status = Status::FAULT_OUT_OF_GAS;
            break;
        }
        used += unsigned(charge.cost);
        status = charge.pending;
        if (status != Status::OK || ins.op == Opcode::HALT)
            break;

        const uint64_t a = r[ins.a], b = r[ins.b];
        if (ins.op <= Opcode::CMPGE) {
            r[ins.dst] = alu(ins, r[ins.dst], a, b);
        } else if (memory_op) {
            status = load_store(ins, mem, a, b, r[ins.dst]);
        } else
            switch (ins.op) {
            case Opcode::JMP:
            case Opcode::JZ:
            case Opcode::JNZ:
                if (ins.op == Opcode::JMP || ((a == 0) == (ins.op == Opcode::JZ)))
                    pc += unsigned(ins.imm);
                break;
            case Opcode::LOOP_BEGIN:
                loops[depth++] = {pc, unsigned(ins.imm)};
                break;
            case Opcode::LOOP_END:
                if (--loops[depth - 1].remaining)
                    pc = loops[depth - 1].body;
                else
                    --depth;
                break;
            case Opcode::EMIT_ORDER: {
                if (count == 8) {
                    status = Status::FAULT_OUTPUT_FULL;
                    break;
                }
                Span src;
                status = resolve(mem, a, 0, sizeof(OrderIntent), 8, true, src);
                if (status == Status::OK) {
                    auto *dst = reinterpret_cast<uint8_t *>(&out.intents[count++]);
#ifdef __CUDA_ARCH__
                    if ((uintptr_t(src.read) & 7) == 0) {
#pragma unroll
                        for (unsigned i = 0; i < sizeof(OrderIntent); i += 8)
                            copy_word64(dst + i, src.read + i);
                    } else
#endif
                        memcpy(dst, src.read, sizeof(OrderIntent));
                }
                break;
            }
            case Opcode::PRECOMPILE:
                if (PrecompileId(ins.aux) != PrecompileId::TREE_EVAL)
                    return ins.aux;
                status = tree_eval(mem, r, r[0]);
                break;
            default:
                break; // Verified control flow cannot reach any other opcode.
            }
        if (status != Status::OK)
            break;
    }
    return 0;
}

WORM_FN void copy_state(uint8_t *dst, const uint8_t *src, unsigned len, Workers w) {
    unsigned copied = 0;
#ifdef __CUDA_ARCH__
    if (((uintptr_t(dst) | uintptr_t(src)) & 7) == 0) {
        copied = len & ~7u;
        for (unsigned i = 8 * w.lane; i < copied; i += 8 * w.count)
            copy_word64(dst + i, src + i);
    }
#endif
    for (unsigned i = copied + w.lane; i < len; i += w.count)
        dst[i] = src[i];
}

// One lane alone (Workers{0, 1}) on a card: the unified chain's tick (TC_UNIFIED_WORM_VM;
// docs/worm.md 6.8) runs every VM on rank 0 of the execution walk's grid while the other 31 lanes of its
// warp wait at the walk's grid barrier. A full-mask __shfl_sync there waits for those lanes, which wait for it: the
// first card run of the AMBA spot worm hung all four validators at the first TICK that admitted a worm (16 December).
// So on that chain the two broadcasts below run only with a whole warp (count 32); with one lane, lane 0 already holds
// the values. Every other build keeps them as they are (its scalar path is not on the card's walk). Broken build
// (traffic/unified_worm_lanes.py --mutants; service/test_unified_worm_lanes_card.sh): TC_BREAK_UW_LANES.
#if defined(TC_UNIFIED_WORM_VM) && TC_UNIFIED_WORM_VM && !defined(TC_BREAK_UW_LANES)
#define WORM_VM_ONE_LANE_BROADCAST 1
#else
#define WORM_VM_ONE_LANE_BROADCAST 0
#endif
WORM_FN void execute_worm(const Invocation &vm, const uint8_t *context, uint8_t *scratch,
                          Result &out, Workers workers, int8_t *lut_cache, VmState *state) {
    Memory mem{context,        vm.weights,   vm.private_state,     scratch,
               vm.weights_len, vm.state_len, scratch_size(vm.tier)};
    copy_state(mem.state, vm.state, mem.state_len, workers);
#ifdef __CUDA_ARCH__
    auto *vectors = reinterpret_cast<uint4 *>(scratch);
    for (unsigned i = workers.lane; i < mem.scratch_len / sizeof(uint4); i += workers.count)
        vectors[i] = {0, 0, 0, 0};
#else
    memset(scratch, 0, mem.scratch_len);
#endif
    clear_intents(out, workers);
    for (unsigned i = workers.lane; i < 16; i += workers.count)
        state->r[i] = i == 2 ? vm.worm_id : i == 3 ? load_le(context, 8) : 0;
    workers.sync();

    unsigned depth = 0, pc = 0, count = 0, used = 0;
    Status status = Status::OK;
    while (status == Status::OK) {
        unsigned call = 0;
        if (!workers.lane)
            call = advance_scalar(vm, mem, *state, out, pc, depth, count, used, status);
        workers.sync(); // Publish the leader's register, state and scratch writes.
#ifdef __CUDA_ARCH__
#if WORM_VM_ONE_LANE_BROADCAST
        if (workers.count == 32)
#endif
        call = __shfl_sync(0xffffffff, call, 0);
#endif
        if (!call)
            break;
        status = run_parallel_precompile(PrecompileId(call), mem, state->r, workers, lut_cache);
        workers.sync(); // Finish all precompile reads and writes before scalar execution resumes.
    }
#ifdef __CUDA_ARCH__
#if WORM_VM_ONE_LANE_BROADCAST
    if (workers.count == 32)
#endif
    status = Status(__shfl_sync(0xffffffff, unsigned(status), 0));
#endif
    if (status == Status::OK) {
        copy_state(vm.state, mem.state, mem.state_len, workers);
    } else {
        count = 0;
        clear_intents(out, workers);
    }
    if (!workers.lane) {
        out.status = status;
        out.intent_count = uint8_t(count);
        out.units_used = used;
        out.return_value = status == Status::OK ? signed64(state->r[0]) : 0;
    }
}

inline void execute_worm(const Invocation &vm, const uint8_t *context, uint8_t *scratch,
                         Result &out) {
    VmState state;
    execute_worm(vm, context, scratch, out, {0, 1}, nullptr, &state);
}

#if defined(__CUDACC__) && !defined(TC_WORM_VM_HOST_ONLY)
// Launch <<<admitted_count, 32, maximum scratch_size among these invocations>>>.
// Tier2 needs cudaFuncAttributeMaxDynamicSharedMemorySize set to 49152.
// One frozen market normally serves all blocks. A replay of independent ticks
// can supply one frozen market per block. Each index owns its account and slots.
extern "C" __global__ void tc_worm_vm_tick(const MarketSnapshot *market,
                                           const WormAccountView *accounts, const Invocation *vms,
                                           Result *outputs, bool per_worm_market = false) {
    __shared__ WormContext context;
    __shared__ VmState state;
    __shared__ __align__(8) int8_t lut_cache[256];
    extern __shared__ __align__(16) uint8_t scratch[];
    const unsigned i = blockIdx.x, lane = threadIdx.x;
    auto *dst = reinterpret_cast<uint8_t *>(&context);
    const auto *snapshot = reinterpret_cast<const uint8_t *>(&market[per_worm_market ? i : 0]);
    const auto *account = reinterpret_cast<const uint8_t *>(&accounts[i]);
    for (unsigned j = lane * 8; j < sizeof(MarketSnapshot); j += 32 * 8)
        copy_word64(dst + j, snapshot + j);
    if (lane < sizeof(WormAccountView) / 8)
        copy_word64(dst + sizeof(MarketSnapshot) + lane * 8, account + lane * 8);
    __syncwarp();
    execute_worm(vms[i], dst, scratch, outputs[i], {lane, 32}, lut_cache, &state);
}
#endif

} // namespace tc_worm
