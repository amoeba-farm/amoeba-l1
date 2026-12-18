// The worm runtime: maker models on the validator's tensor cores, beside the book (tensor/worm/README.md).
//
// Off consensus (maker-slots amendment A2, A5, A6): floating point, nodes may differ. A model is a declared op
// list (no loops, no branches, no memory of its own) that this runtime interprets: the validator runs its own
// code, never the owner's. All S slots' models are evaluated per op in one launch (grid z or y = slot), and the
// whole evaluation is one CUDA graph. The model's input is the sink's read-only view of the committed book
// (tc_live_sink_worm_view, tests/testnet/cb/pinned/sink/tests/core_b_worm_view.cuh), taken in place on the card
// with no host copy; its output is the slot's mailbox (spec 2 section 5.3 layout). Nothing here waits for the
// chain or is waited for by it: the graph runs on its own low-priority stream, at most one evaluation in flight.
//
// Library (libworm.so, loaded by the bundle driver's worm_host.py in the validator process):
//   worm_init(ctx, models, S, owners, view_fn, notice)  build the bank in the chain's context, capture the graph
//   worm_tick()                                          launch one evaluation if a commit is new and none is running
//   worm_stats(buf, n)                                   JSON counters; worm_mailbox(slot, out) the latest mailbox
//   worm_create(.., &status) -> r, worm_tick_of(r), worm_stats_of(r, ..), worm_mailbox_of(r, ..),
//   worm_device_mailbox_of(r, slot), worm_destroy(r)     the same, one runtime a validator (a process that hosts several)
// CLI (no chain):
//   worm kat <model> <views.bin> <out.bin>               evaluate each 632-byte view, write outputs (known answer)
//   worm bench <model|s|m|l> <S> [iters]                 time per bank evaluation on an idle card
//   worm synth <s|m|l> <out.model> [seed]                write a model of the reference sizes with random weights
// Build: nvcc -O3 -arch=sm_86 -std=c++17 -Xcompiler -fPIC worm.cu -o worm -lcuda
//        nvcc -O3 -arch=sm_86 -std=c++17 -Xcompiler -fPIC -shared -DWORM_LIB worm.cu -o libworm.so -lcuda
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;
typedef unsigned long long u64;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "worm %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)
#define CKV(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "worm %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---------------- the view (TC/worm-view/v2; core_b_worm_view.cuh View, byte for byte) ----------------
constexpr uint32_t NIL = 0xffffffffu, VIEW_VERSION = 2, VIEW_LEVELS = 16;
struct VLevel { uint32_t tick, lots, orders, own_lots; };
struct View {
  u64 seq, publications, executed, applied_position, time_ns;
  uint32_t version, valid, tries, bank, market, owner, live, truncated;
  uint32_t best_bid, best_ask;
  int64_t own_net, own_collateral;
  VLevel bids[VIEW_LEVELS], asks[VIEW_LEVELS];
  uint32_t mark, mark_pad;        // the market's oracle mark tick (NIL: none), as the committed state holds it
  u64 mark_n, mark_position;      // its oracle position and the stream position it was applied at
};
static_assert(sizeof(View) == 632, "TC/worm-view/v2 layout");

// ---------------- mailbox (spec 2 section 5.3; slots_runtime.cu Mailbox and slot_proposer.cuh SlotMailbox) ----------------
struct Quote { unsigned short price, pad; unsigned size; };
struct Mailbox { u64 seq, model, input_position, input_time; unsigned char withdraw, levels, pad[6]; Quote quotes[16];
                 unsigned char digest[32]; };
static_assert(sizeof(Mailbox) == 200, "the chain's SlotMailbox");

// ---------------- the model file (AMWORM01) ----------------
// FileHead, then nops FileOp, then the weight blob (fp16, little-endian). Weights are row-major W[in][out];
// the runtime tiles them for the tensor cores on upload. The model's hash is SHA-256 of the whole file.
enum { OP_LINEAR = 1, OP_RMSNORM = 2, OP_RESIDUAL = 3, OP_HEAD = 4 };
struct FileHead {
  char magic[8];                  // "AMWORM01"
  uint32_t nops, rows, cols, levels;   // rows: feature rows (32 = 16 bid + 16 ask levels); cols: feature width
  float tick_scale, size_scale;   // head output -> ticks away from the reference, -> lots
  uint32_t anchor;                // reference tick when the book has no two-sided touch and the view no oracle mark;
                                  // NIL: withdraw instead
  uint32_t pad[5];
  u64 weight_bytes;
};
struct FileOp {
  uint32_t type, in, out, act;    // act: 1 = ReLU (linear)
  uint32_t src, pad;              // residual: the op whose output is added
  u64 w, b;                       // byte offsets in the weight blob (linear W, b; rmsnorm gamma in w; head W, b)
  float lo, hi;                   // residual clamp
};
static_assert(sizeof(FileHead) == 64 && sizeof(FileOp) == 48, "AMWORM01 layout");
constexpr int HEAD_OUT = 33;      // per side 8 levels x (offset, size), then withdraw
constexpr int FEATURES = 16;      // feature columns written (the rest of cols are zero)

// ---------------- SHA-256 (host: the model hash; device: the output digest, spec 2 Q7) ----------------
static const uint32_t SHA_K_H[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
  0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
  0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
  0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
__device__ __constant__ uint32_t SHA_K[64] = {
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
  0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
  0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
  0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
__host__ __device__ inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
__host__ __device__ inline void sha_block(uint32_t* h, const unsigned char* p, const uint32_t* K) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
    uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}
static void sha256_host(const unsigned char* data, size_t n, unsigned char* out) {
  uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  size_t i = 0; for (; i + 64 <= n; i += 64) sha_block(h, data + i, SHA_K_H);
  unsigned char t[128] = {0}; size_t r = n - i; memcpy(t, data + i, r); t[r] = 0x80;
  size_t L = r + 9 <= 64 ? 64 : 128; u64 bits = (u64)n * 8; for (int k = 0; k < 8; k++) t[L - 1 - k] = (unsigned char)(bits >> (8 * k));
  sha_block(h, t, SHA_K_H); if (L == 128) sha_block(h, t + 64, SHA_K_H);
  for (int k = 0; k < 32; k++) out[k] = (unsigned char)(h[k / 4] >> (24 - 8 * (k % 4)));
}
// output_digest: SHA-256 of the head's 33 raw floats (little-endian) before quantization (slots_runtime.cu).
__device__ __noinline__ void output_digest(const float* o, unsigned char* out) {
  unsigned char msg[192];
  for (int i = 0; i < 192; i++) msg[i] = 0;
  for (int i = 0; i < 33; i++) { unsigned v = __float_as_uint(o[i]); for (int k = 0; k < 4; k++) msg[4 * i + k] = (unsigned char)(v >> (8 * k)); }
  msg[132] = 0x80; const u64 bits = 132ull * 8; for (int k = 0; k < 8; k++) msg[191 - k] = (unsigned char)(bits >> (8 * k));
  uint32_t h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  for (int blk = 0; blk < 3; blk++) sha_block(h, msg + 64 * blk, SHA_K);
  for (int i = 0; i < 32; i++) out[i] = (unsigned char)(h[i / 4] >> (24 - 8 * (i % 4)));
}

// ---------------- the bank: per-slot arenas, one op table ----------------
// Per-slot runtime state at arena offset 0.
// collateral: the owner's collateral in the last valid view; own_lots: its resting lots there (both sides, the view's
// 16 levels a side); pub_collateral: the lowest collateral seen since the last publish (k_head's re-offer rule).
struct Meta { u64 last_seq, pos, time, out_seq, evals, fresh_evals, invalid, stale; int32_t ref; uint32_t fresh, valid, own_lots;
              int64_t collateral, pub_collateral; u64 reoffers; };
struct Op {                         // a FileOp resolved to arena offsets (the same for every slot)
  int type, M, K, N, ksplit, act;
  size_t a, w, b, acc, out, src;
  float lo, hi;
};
struct Shape { int rows, cols, levels; float tick_scale, size_scale; uint32_t anchor; };
// Tiled operand layout: 16x16 tiles, row-major tiles and row-major inside a tile (slots_runtime.cu tidx).
__host__ __device__ inline size_t tidx(int r, int c, int C) { return ((size_t)(r >> 4) * (C >> 4) + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15); }

// Features (validator code; tensor/worm/worm.py features() is the reference): view -> X[rows x cols] fp16, tiled.
__global__ void k_features(char** ar, const View* views, int per_slot, size_t out, Shape sh) {
  const int s = blockIdx.x; char* base = ar[s]; Meta* m = (Meta*)base; const View& v = views[per_slot ? s : 0];
  half* X = (half*)(base + out);
  __shared__ float mid, spread, lb, la; __shared__ int ref, fresh, valid;
  if (threadIdx.x == 0) {
    valid = v.version == VIEW_VERSION && v.valid;
    fresh = valid && v.seq != m->last_seq;
    // The outside touch: the first level from the touch outward holding lots not of the slot's owner (the guard's
    // reference rule, spec 2 section 3.1), so the model's own quotes never move its reference.
    uint32_t ob = NIL, oa = NIL;
    for (int l = 0; l < (int)VIEW_LEVELS && ob == NIL; l++) if (v.bids[l].tick != NIL && v.bids[l].lots > v.bids[l].own_lots) ob = v.bids[l].tick;
    for (int l = 0; l < (int)VIEW_LEVELS && oa == NIL; l++) if (v.asks[l].tick != NIL && v.asks[l].lots > v.asks[l].own_lots) oa = v.asks[l].tick;
    const bool b = ob != NIL, a = oa != NIL;
    // Not two-sided: the market's oracle mark, as the guard (worm.cuh reference; decided 3 December 2026), in place
    // of the model's anchor; with no mark the anchor, else no reference. Two-sided with a mark: the outside mid held to
    // within 1 tick of the mark (worm.cuh reference and ANCHOR_TICKS, security finding 1 of 8 December 2026: two 1-lot
    // outside orders no longer set the house's prices); mid and spread, the model's inputs, stay the book's. With no
    // mark the guard's R is absent, so what the runtime quotes then never rests.
    const uint32_t mark = v.mark < 1024 ? v.mark : (v.mark == NIL ? NIL : 1023u);
    if (b && a) {
      ref = (int)((ob + oa) / 2); mid = 0.5f * (float)(ob + oa); spread = (float)(oa - ob);
      if (mark != NIL) ref = min(max(ref, (int)mark - 1), min((int)mark + 1, 1023));
    }
    else if (mark != NIL) { ref = (int)mark; mid = (float)mark; spread = 64.f; }
    else if (sh.anchor != NIL) { ref = (int)sh.anchor; mid = (float)sh.anchor; spread = 64.f; }
    else { ref = -1; mid = 0.f; spread = 64.f; }
    float sb = 0, sa = 0; for (int l = 0; l < (int)VIEW_LEVELS; l++) { sb += (float)v.bids[l].lots; sa += (float)v.asks[l].lots; }
    lb = sb; la = sa;
    m->valid = valid; m->fresh = fresh; m->ref = ref;
    if (valid) {
      m->last_seq = v.seq; m->pos = v.executed; m->time = v.time_ns; m->collateral = v.own_collateral;
      uint32_t own = 0;
      for (int l = 0; l < (int)VIEW_LEVELS; l++) { if (v.bids[l].tick != NIL) own += v.bids[l].own_lots;
                                                   if (v.asks[l].tick != NIL) own += v.asks[l].own_lots; }
      m->own_lots = own;
    } else ++m->invalid;
    if (valid && !fresh) ++m->stale;
  }
  __syncthreads();
  bool b = false, a = false;
  for (int l = 0; l < (int)VIEW_LEVELS; l++) { b = b || (v.bids[l].tick != NIL && v.bids[l].lots > v.bids[l].own_lots);
                                               a = a || (v.asks[l].tick != NIL && v.asks[l].lots > v.asks[l].own_lots); }
  for (int e = threadIdx.x; e < sh.rows * sh.cols; e += blockDim.x) {
    const int r = e / sh.cols, c = e % sh.cols;
    float x = 0.f;
    if (r < 32 && c < FEATURES) {
      const int side = r >= 16, l = r & 15; const VLevel& L = side ? v.asks[l] : v.bids[l];
      const bool present = L.tick != NIL;
      switch (c) {
        case 0: x = side ? 0.f : 1.f; break;
        case 1: x = side ? 1.f : 0.f; break;
        case 2: x = present ? 1.f : 0.f; break;
        case 3: x = present ? ((float)L.tick - mid) / 32.f : 0.f; break;
        case 4: x = present ? log1pf((float)L.lots) / 8.f : 0.f; break;
        case 5: x = present ? log1pf((float)L.orders) / 4.f : 0.f; break;
        case 6: x = present ? log1pf((float)L.own_lots) / 8.f : 0.f; break;
        case 7: x = (float)l / 16.f; break;
        case 8: x = fminf(8.f, fmaxf(-8.f, (float)v.own_net / 1000.f)); break;
        case 9: x = spread / 32.f; break;
        case 10: x = mid / 1024.f; break;
        case 11: x = b ? 1.f : 0.f; break;
        case 12: x = a ? 1.f : 0.f; break;
        case 13: x = log1pf(lb) / 10.f; break;
        case 14: x = log1pf(la) / 10.f; break;
        case 15: x = (lb - la) / (lb + la + 1.f); break;
      }
    }
    X[tidx(r, c, sh.cols)] = __float2half(x);
  }
}

// Tensor-core matmul: acc[M x N] (row-major fp32) += A[M x K] (tiled fp16) * W[K x N] (tiled fp16). 4 warps a block,
// one 16-wide column tile each, all row tiles (M <= 64); blockIdx.y splits K (atomics when ksplit > 1).
__global__ void __launch_bounds__(128) k_mma(char** ar, Op d) {
  char* b = ar[blockIdx.z];
  const half* A = (const half*)(b + d.a); const half* W = (const half*)(b + d.w); float* acc = (float*)(b + d.acc);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nt = blockIdx.x * 4 + warp; if (nt * 16 >= d.N) return;
  const int k16 = d.K / 16, per = (k16 + d.ksplit - 1) / d.ksplit, k0 = blockIdx.y * per, k1 = min(k16, k0 + per);
  const int Mt = d.M / 16, Nt = d.N / 16;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[4];
#pragma unroll
  for (int m = 0; m < 4; m++) wmma::fill_fragment(c[m], 0.f);
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
  for (int k = k0; k < k1; k++) {
    wmma::load_matrix_sync(fb, W + ((size_t)k * Nt + nt) * 256, 16);
#pragma unroll
    for (int m = 0; m < 4; m++) if (m < Mt) { wmma::load_matrix_sync(fa, A + ((size_t)m * k16 + k) * 256, 16); wmma::mma_sync(c[m], fa, fb, c[m]); }
  }
  __shared__ float sh[4][256];
#pragma unroll
  for (int m = 0; m < 4; m++) if (m < Mt) {
    if (d.ksplit == 1) wmma::store_matrix_sync(acc + (size_t)m * 16 * d.N + nt * 16, c[m], d.N, wmma::mem_row_major);
    else {
      wmma::store_matrix_sync(sh[warp], c[m], 16, wmma::mem_row_major); __syncwarp();
      for (int e = lane; e < 256; e += 32) atomicAdd(acc + (size_t)(m * 16 + e / 16) * d.N + nt * 16 + e % 16, sh[warp][e]);
      __syncwarp();
    }
  }
}
// Epilogue (CUDA cores): out = act(acc + bias), fp16 tiled; clears acc for the next split-K accumulation.
__global__ void k_epi(char** ar, Op d) {
  char* b = ar[blockIdx.y]; float* acc = (float*)(b + d.acc); const half* bias = (const half*)(b + d.b);
  const int n = d.M * d.N;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int r = i / d.N, c = i % d.N; float v = acc[i]; acc[i] = 0.f;
    v += __half2float(bias[c]);
    if (d.act) v = fmaxf(v, 0.f);
    ((half*)(b + d.out))[tidx(r, c, d.N)] = __float2half(v);
  }
}
__global__ void k_rmsnorm(char** ar, Op d) {   // per row: x * rsqrt(mean(x^2) + 1e-5) * gamma
  char* b = ar[blockIdx.y]; const int r = blockIdx.x;
  const half* x = (const half*)(b + d.a); const half* g = (const half*)(b + d.w); half* o = (half*)(b + d.out);
  float s = 0; for (int c = threadIdx.x; c < d.N; c += blockDim.x) { float v = __half2float(x[tidx(r, c, d.N)]); s += v * v; }
  for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffff, s, k);
  __shared__ float red[32]; if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s; __syncthreads();
  if (threadIdx.x == 0) { float t = 0; for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w]; red[0] = rsqrtf(t / d.N + 1e-5f); }
  __syncthreads(); const float inv = red[0];
  for (int c = threadIdx.x; c < d.N; c += blockDim.x) o[tidx(r, c, d.N)] = __float2half(__half2float(x[tidx(r, c, d.N)]) * inv * __half2float(g[c]));
}
__global__ void k_residual(char** ar, Op d) {  // out = clamp(a + src, lo, hi)
  char* b = ar[blockIdx.y]; const int n = d.M * d.N;
  const half* x = (const half*)(b + d.a); const half* y = (const half*)(b + d.src); half* o = (half*)(b + d.out);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    o[i] = __float2half(fminf(fmaxf(__half2float(x[i]) + __half2float(y[i]), d.lo), d.hi));
}
// Head + mailbox: mean over rows -> D, then o = mean . W[D x 33] + b (CUDA cores); quantize to ticks and lots around
// the reference; write the mailbox with its seqlock (seq odd while writing) and its host-mapped mirror.
// Quotes: level l bid at ref - max(1, rint(|o[2l]| * tick_scale)), size rint(max(0, o[2l+1]) * size_scale); asks the
// same from o[16 + 2l] at ref + ...; withdraw when o[32] > 0 or no reference. Size 0 = no quote at that level.
__global__ void k_head(char** ar, Mailbox* mb, Mailbox* mirror, float* raw, Op d, Shape sh, const u64* models) {
  const int s = blockIdx.x; char* b = ar[s]; Meta* m = (Meta*)b;
  const half* x = (const half*)(b + d.a); const half* hw = (const half*)(b + d.w); const half* hb = (const half*)(b + d.b);
  __shared__ float mean[4096]; __shared__ float o[40];
  for (int c = threadIdx.x; c < d.K; c += blockDim.x) { float t = 0; for (int r = 0; r < d.M; r++) t += __half2float(x[tidx(r, c, d.K)]); mean[c] = t / d.M; }
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int j = warp; j < HEAD_OUT; j += blockDim.x >> 5) {
    float t = 0; for (int c = lane; c < d.K; c += 32) t += mean[c] * __half2float(hw[(size_t)c * HEAD_OUT + j]);
    for (int k = 16; k; k >>= 1) t += __shfl_xor_sync(0xffffffff, t, k);
    if (lane == 0) o[j] = t + __half2float(hb[j]);
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  ++m->evals;
  if (!m->valid || !m->fresh) return;              // no new committed state: the last output stands
  ++m->fresh_evals;
  if (raw) for (int j = 0; j < HEAD_OUT; j++) raw[(size_t)s * HEAD_OUT + j] = o[j];
  Mailbox q{};
  const u64 seq = m->out_seq + 2; m->out_seq = seq;
  q.seq = seq; q.model = models[s]; q.input_position = m->pos; q.input_time = m->time;
  const int ref = m->ref;
  q.withdraw = ref < 0 || o[32] > 0.f; q.levels = (unsigned char)sh.levels;
  for (int side = 0; side < 2; side++)
    for (int l = 0; l < 8; l++) {
      Quote& z = q.quotes[side * 8 + l];
      if (l >= sh.levels || q.withdraw) continue;
      const float off = o[side * 16 + 2 * l], sz = o[side * 16 + 2 * l + 1];
      const int dt = max(1, (int)rintf(fabsf(off) * sh.tick_scale));
      const int price = side ? ref + dt : ref - dt;
      const float lots = rintf(fmaxf(0.f, sz) * sh.size_scale);
      if (price < 0 || price > 1023 || lots < 1.f) continue;
      z.price = (unsigned short)price; z.size = (unsigned)fminf(lots, 1e9f);
    }
  output_digest(o, q.digest);
  // Publish only a changed output: the same quotes as the slot's last output make no new section (each placed
  // section makes a commit, and an unchanged republish after it would feed back one section a range).
  // Except the re-offer: the same output is published again when some of its lots do not rest (the guard omitted
  // them, e.g. unfunded before the credit line came) and the owner's collateral has risen above the lowest it was
  // since the last publish, so the guard may now fund them. Without it a fixed reference (the oracle index) keeps
  // the output the same for ever and the omitted quotes never come back (production, 6 December 2026). Placing
  // does not raise collateral, so a re-offer cannot feed back on itself.
  {
    const Mailbox& last = mb[s];
    bool same = last.seq && last.withdraw == q.withdraw && last.levels == q.levels;
    for (int i = 0; same && i < 16; i++) same = last.quotes[i].price == q.quotes[i].price && last.quotes[i].size == q.quotes[i].size;
    if (same) {
      uint32_t published = 0;
      if (!q.withdraw) for (int i = 0; i < 16; i++) published += q.quotes[i].size;
      if (!(m->own_lots < published && m->collateral > m->pub_collateral)) {
        if (m->collateral < m->pub_collateral) m->pub_collateral = m->collateral;
        m->out_seq -= 2; ++m->stale; return;
      }
      ++m->reoffers;
    }
  }
  m->pub_collateral = m->collateral;
  Mailbox* targets[2] = {mb + s, mirror ? mirror + s : nullptr};
  for (Mailbox* t : targets) {
    if (!t) continue;
    volatile u64* vs = &t->seq; *vs = seq - 1; __threadfence_system();
    t->model = q.model; t->input_position = q.input_position; t->input_time = q.input_time; t->withdraw = q.withdraw; t->levels = q.levels;
    for (int i = 0; i < 16; i++) t->quotes[i] = q.quotes[i];
    for (int i = 0; i < 32; i++) t->digest[i] = q.digest[i];
    __threadfence_system(); *vs = seq;
  }
}

// ---------------- loading a model ----------------
struct Model { FileHead head; std::vector<FileOp> ops; std::vector<unsigned char> blob; unsigned char hash[32]; std::string err; };
static bool load_model(const char* path, Model& md) {
  FILE* f = fopen(path, "rb"); if (!f) { md.err = "cannot open"; return false; }
  std::vector<unsigned char> all; unsigned char buf[1 << 16]; size_t n;
  while ((n = fread(buf, 1, sizeof buf, f)) > 0) all.insert(all.end(), buf, buf + n);
  fclose(f);
  sha256_host(all.data(), all.size(), md.hash);
  if (all.size() < sizeof(FileHead)) { md.err = "short"; return false; }
  memcpy(&md.head, all.data(), sizeof(FileHead));
  if (memcmp(md.head.magic, "AMWORM01", 8)) { md.err = "magic"; return false; }
  const size_t ops_at = sizeof(FileHead), blob_at = ops_at + (size_t)md.head.nops * sizeof(FileOp);
  if (md.head.nops < 1 || md.head.nops > 64 || blob_at + md.head.weight_bytes != all.size()) { md.err = "sizes"; return false; }
  md.ops.resize(md.head.nops); memcpy(md.ops.data(), all.data() + ops_at, md.head.nops * sizeof(FileOp));
  md.blob.assign(all.begin() + blob_at, all.end());
  return true;
}
// The declared program's checks: the menu, shapes chain, every tensor inside the blob, the tile multiples.
static std::string check_model(const Model& md) {
  const FileHead& h = md.head;
  if (h.rows != 32 || h.cols % 16 || h.cols < FEATURES || h.cols > 4096 || h.levels < 1 || h.levels > 8) return "shape";
  if (!(h.tick_scale > 0) || !(h.size_scale > 0) || !(h.anchor == NIL || h.anchor < 1024)) return "scales";
  int width = (int)h.cols; bool head = false;
  auto inside = [&](u64 off, u64 bytes) { return off % 2 == 0 && off <= md.blob.size() && bytes <= md.blob.size() - off; };
  std::vector<int> widths;
  for (size_t i = 0; i < md.ops.size(); i++) {
    const FileOp& o = md.ops[i];
    if (head) return "op after head";
    switch (o.type) {
      case OP_LINEAR:
        if ((int)o.in != width || o.out % 64 || o.out < 64 || o.out > 4096 || o.act > 1) return "linear shape";
        if (!inside(o.w, (u64)o.in * o.out * 2) || !inside(o.b, (u64)o.out * 2)) return "linear weights";
        width = o.out; break;
      case OP_RMSNORM:
        if ((int)o.in != width || o.out != o.in || !inside(o.w, (u64)o.in * 2)) return "rmsnorm";
        break;
      case OP_RESIDUAL:
        if (o.src >= i || widths[o.src] != width || (int)o.in != width || !(o.lo < o.hi)) return "residual";
        break;
      case OP_HEAD:
        if ((int)o.in != width || o.out != HEAD_OUT || !inside(o.w, (u64)o.in * HEAD_OUT * 2) || !inside(o.b, HEAD_OUT * 2)) return "head";
        head = true; break;
      default: return "unknown op";
    }
    widths.push_back(width);
  }
  return head ? "" : "no head";
}

struct Bank {
  Shape sh{}; int S = 0; std::vector<Op> ops; Op head{}; size_t feat = 0, stride = 0;
  char* arena = nullptr; char** ar = nullptr; Mailbox* mb = nullptr; Mailbox* mirror = nullptr; Mailbox* mirror_d = nullptr;
  float* raw = nullptr; u64* models = nullptr; View* views = nullptr; uint32_t* owners = nullptr;
  double tc_macs = 0, other_macs = 0, weight_bytes = 0; int sms = 0;
  std::vector<u64> model_ids; std::vector<std::string> hashes;
};
static size_t al(size_t x) { return (x + 255) & ~(size_t)255; }
static int fold_ksplit(int K, int N, int S, int sms) { int blocks = (N / 64) * S, ks = 1; while (blocks * ks < 2 * sms && ks * 2 <= K / 16 / 2) ks *= 2; return ks; }

// Lay out the arena from the first model; every slot's model must have the same shape (one launch per op across
// slots). Upload each slot's weights, tiled.
static int build_bank(Bank& b, std::vector<Model>& models) {
  const Model& m0 = models[0];
  for (auto& md : models) {
    std::string e = check_model(md); if (!e.empty()) { fprintf(stderr, "worm: model refused: %s\n", e.c_str()); return 2; }
    if (md.head.nops != m0.head.nops || md.head.cols != m0.head.cols || memcmp(md.ops.data(), m0.ops.data(), md.ops.size() * sizeof(FileOp)))
      { fprintf(stderr, "worm: every slot's model must have the first one's shape (heterogeneous banks not built)\n"); return 2; }
  }
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0)); b.sms = p.multiProcessorCount;
  b.S = (int)models.size();
  b.sh = {(int)m0.head.rows, (int)m0.head.cols, (int)m0.head.levels, m0.head.tick_scale, m0.head.size_scale, m0.head.anchor};
  const int M = b.sh.rows;
  size_t off = al(sizeof(Meta));
  auto take = [&](size_t bytes) { size_t o = off; off += al(bytes); return o; };
  b.feat = take((size_t)M * b.sh.cols * 2);
  std::vector<size_t> outs; size_t x = b.feat;
  struct Up { size_t arena; u64 file; int rows, cols, tiled; };
  std::vector<Up> ups;
  for (auto& fo : m0.ops) {
    Op o{}; o.type = fo.type; o.M = M; o.K = fo.in; o.N = fo.out; o.a = x; o.act = fo.act; o.lo = fo.lo; o.hi = fo.hi;
    if (fo.type == OP_LINEAR) {
      o.w = take((size_t)o.K * o.N * 2); o.b = take((size_t)o.N * 2); o.acc = take((size_t)M * o.N * 4); o.out = take((size_t)M * o.N * 2);
      o.ksplit = fold_ksplit(o.K, o.N, b.S, b.sms);
      ups.push_back({o.w, fo.w, o.K, o.N, 1}); ups.push_back({o.b, fo.b, 1, o.N, 0});
      b.tc_macs += (double)M * o.K * o.N; b.other_macs += (double)M * o.N; b.weight_bytes += (double)o.K * o.N * 2 + o.N * 2;
    } else if (fo.type == OP_RMSNORM) {
      o.N = fo.in; o.w = take((size_t)o.N * 2); o.out = take((size_t)M * o.N * 2); ups.push_back({o.w, fo.w, 1, o.N, 0});
      b.other_macs += 2.0 * M * o.N; b.weight_bytes += o.N * 2;
    } else if (fo.type == OP_RESIDUAL) {
      o.N = fo.in; o.src = outs[fo.src]; o.out = take((size_t)M * o.N * 2); b.other_macs += (double)M * o.N;
    } else {
      o.K = fo.in; o.N = HEAD_OUT; o.w = take((size_t)o.K * HEAD_OUT * 2); o.b = take(HEAD_OUT * 2);
      ups.push_back({o.w, fo.w, o.K, HEAD_OUT, 0}); ups.push_back({o.b, fo.b, 1, HEAD_OUT, 0});
      b.other_macs += (double)o.K * HEAD_OUT + (double)M * o.K; b.weight_bytes += o.K * HEAD_OUT * 2 + HEAD_OUT * 2;
      b.head = o; outs.push_back(0); continue;
    }
    b.ops.push_back(o); outs.push_back(o.out); x = o.out;
  }
  b.stride = al(off);
  CK(cudaMalloc(&b.arena, b.stride * b.S)); CK(cudaMemset(b.arena, 0, b.stride * b.S));
  std::vector<char*> h(b.S); for (int s = 0; s < b.S; s++) h[s] = b.arena + s * b.stride;
  CK(cudaMalloc(&b.ar, b.S * sizeof(char*))); CK(cudaMemcpy(b.ar, h.data(), b.S * sizeof(char*), cudaMemcpyHostToDevice));
  CK(cudaMalloc(&b.mb, b.S * sizeof(Mailbox))); CK(cudaMemset(b.mb, 0, b.S * sizeof(Mailbox)));
  CK(cudaHostAlloc(&b.mirror, b.S * sizeof(Mailbox), cudaHostAllocMapped)); memset(b.mirror, 0, b.S * sizeof(Mailbox));
  CK(cudaHostGetDevicePointer(&b.mirror_d, b.mirror, 0));
  CK(cudaMalloc(&b.raw, (size_t)b.S * HEAD_OUT * 4)); CK(cudaMemset(b.raw, 0, (size_t)b.S * HEAD_OUT * 4));
  CK(cudaMalloc(&b.views, (size_t)b.S * sizeof(View))); CK(cudaMemset(b.views, 0, (size_t)b.S * sizeof(View)));
  CK(cudaMalloc(&b.owners, (size_t)b.S * 4)); CK(cudaMemset(b.owners, 0, (size_t)b.S * 4));
  for (auto& md : models) {
    u64 id = 0; for (int k = 0; k < 8; k++) id |= (u64)md.hash[k] << (8 * k);   // first 8 bytes of the hash, little-endian
    b.model_ids.push_back(id);
    char hx[65]; for (int k = 0; k < 32; k++) snprintf(hx + 2 * k, 3, "%02x", md.hash[k]); b.hashes.push_back(hx);
  }
  CK(cudaMalloc(&b.models, b.S * 8)); CK(cudaMemcpy(b.models, b.model_ids.data(), b.S * 8, cudaMemcpyHostToDevice));
  std::vector<half> tmp;
  for (int s = 0; s < b.S; s++)
    for (auto& u : ups) {
      const half* src = (const half*)(models[s].blob.data() + u.file);
      const size_t n = (size_t)u.rows * u.cols; tmp.assign(n, __float2half(0.f));
      for (int r = 0; r < u.rows; r++) for (int c = 0; c < u.cols; c++) tmp[u.tiled ? tidx(r, c, u.cols) : (size_t)r * u.cols + c] = src[(size_t)r * u.cols + c];
      CK(cudaMemcpy(b.arena + s * b.stride + u.arena, tmp.data(), n * 2, cudaMemcpyHostToDevice));
    }
  return 0;
}
// One evaluation: [the sink's view kernel] -> features -> ops -> head + mailbox. view == nullptr: b.views is input.
static int enqueue(Bank& b, cudaStream_t st, CUfunction view, int raw) {
  if (view) {
    View* vp = b.views; uint32_t* op = b.owners; uint32_t n = (uint32_t)b.S; u64* info = nullptr;
    void* args[] = {&vp, &op, &n, &info};
    if (cuLaunchKernel(view, 1, 1, 1, 256, 1, 1, 0, (CUstream)st, args, nullptr) != CUDA_SUCCESS) return 1;
  }
  k_features<<<b.S, 256, 0, st>>>(b.ar, b.views, 1, b.feat, b.sh);
  for (auto& o : b.ops) {
    const int n = o.M * o.N; dim3 ge(std::min(64, (n + 255) / 256), b.S);
    if (o.type == OP_LINEAR) { k_mma<<<dim3((o.N + 63) / 64, o.ksplit, b.S), 128, 0, st>>>(b.ar, o); k_epi<<<ge, 256, 0, st>>>(b.ar, o); }
    else if (o.type == OP_RMSNORM) k_rmsnorm<<<dim3(o.M, b.S), 256, 0, st>>>(b.ar, o);
    else k_residual<<<ge, 256, 0, st>>>(b.ar, o);
  }
  k_head<<<b.S, 256, 0, st>>>(b.ar, b.mb, b.mirror_d, raw ? b.raw : nullptr, b.head, b.sh, b.models);
  CK(cudaGetLastError());
  return 0;
}
static void describe(const Bank& b, FILE* out) {
  fprintf(out, "{\"worm_bank\":{\"S\":%d,\"cols\":%d,\"ops\":%zu,\"weight_bytes_per_slot\":%.0f,\"tc_macs_per_eval\":%.0f,"
          "\"other_macs_per_eval\":%.0f,\"tc_mac_share\":%.4f,\"arena_bytes_per_slot\":%zu,\"model\":\"%s\"}}\n",
          b.S, b.sh.cols, b.ops.size() + 2, b.weight_bytes, b.tc_macs, b.other_macs, b.tc_macs / (b.tc_macs + b.other_macs),
          b.stride, b.hashes.empty() ? "" : b.hashes[0].c_str());
}

// ---------------- library: inside the validator process ----------------
// One Runtime a validator endpoint (worm_create .. worm_destroy). The shared card host (the bundle driver's
// card_host.py) runs every market's endpoints on a card in one process, where a library is loaded once: state kept in
// file-scope variables would be one runtime for all of them (12 December: the fifth futures market's validator 1
// shares a card with another market's). worm_init/worm_tick/worm_stats/worm_mailbox/worm_device_mailbox/worm_stop
// remain, on one runtime of the library's own (a process of its own: one validator).
struct Runtime {
  Bank bank; cudaStream_t st = nullptr; cudaGraphExec_t ge = nullptr; cudaEvent_t done = nullptr, t0e = nullptr, t1e = nullptr;
  CUcontext ctx = nullptr; const volatile u64* notice = nullptr; u64 seen = ~0ull;
  u64 ticks = 0, launched = 0, busy = 0, same = 0, odd = 0, timed = 0; double eval_ms = 0, eval_ms_max = 0, t0 = 0;
  int flat = 0, timing = 0;
};
// models: S paths (one per slot; the same shape). owners: S accounts. view_fn: the sink's tc_live_sink_worm_view
// (a CUfunction). notice: host-mapped copy of tc_worm_seq (core_b_exec.cuh), or null; with it an evaluation starts
// only after a new commit (flags bit 0 = flat out instead: evaluate whenever the last one finished).
static int runtime_init(Runtime& r, void* ctx, const char* const* models, int S, const uint32_t* owners, void* view_fn,
                        const volatile u64* notice, int flags) {
  r.ctx = (CUcontext)ctx; if (cuCtxSetCurrent(r.ctx) != CUDA_SUCCESS) return 1;
  std::vector<Model> ms(S);
  for (int s = 0; s < S; s++) if (!load_model(models[s], ms[s])) { fprintf(stderr, "worm: %s: %s\n", models[s], ms[s].err.c_str()); return 2; }
  if (int e = build_bank(r.bank, ms)) return e;
  CK(cudaMemcpy(r.bank.owners, owners, S * 4, cudaMemcpyHostToDevice));
  int lo, hi; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
  CK(cudaStreamCreateWithPriority(&r.st, cudaStreamNonBlocking, lo));     // the lowest priority: chain kernels go first
  cudaGraph_t g; CK(cudaStreamBeginCapture(r.st, cudaStreamCaptureModeThreadLocal));
  if (enqueue(r.bank, r.st, (CUfunction)view_fn, 1)) { cudaStreamEndCapture(r.st, &g); return 3; }
  CK(cudaStreamEndCapture(r.st, &g)); CK(cudaGraphInstantiate(&r.ge, g, 0)); CK(cudaGraphDestroy(g));
  CK(cudaEventCreateWithFlags(&r.done, cudaEventDisableTiming)); CK(cudaEventCreate(&r.t0e)); CK(cudaEventCreate(&r.t1e));
  r.notice = notice; r.flat = flags & 1; r.timing = !(flags & 2); r.t0 = now();
  describe(r.bank, stdout); fflush(stdout);
  return 0;
}
// Called from the validator loop (host gives resources only; it reads no chain data). Returns 1 if it launched.
static int runtime_tick(Runtime& r) {
  if (!r.ge) return 0;
  ++r.ticks;
  if (r.launched && cudaEventQuery(r.done) == cudaErrorNotReady) { ++r.busy; return 0; }
  if (r.launched && r.timing) {                    // the evaluation that just finished (timed every 16th)
    float ms; if (cudaEventElapsedTime(&ms, r.t0e, r.t1e) == cudaSuccess) { r.eval_ms += ms; r.eval_ms_max = std::max(r.eval_ms_max, (double)ms); ++r.timed; }
  }
  if (!r.flat && r.notice) {
    const u64 n = *r.notice;
    if (n & 1) { ++r.odd; return 0; }
    if (n == r.seen) { ++r.same; return 0; }
    r.seen = n;
  }
  const bool timed = r.timing && (r.launched % 16 == 0);
  if (timed) cudaEventRecord(r.t0e, r.st);
  if (cudaGraphLaunch(r.ge, r.st) != cudaSuccess) return -1;
  if (timed) cudaEventRecord(r.t1e, r.st);
  cudaEventRecord(r.done, r.st);
  ++r.launched;
  return 1;
}
// The device mailbox of local slot `slot` (spec 5.3 layout): the validator's ordering module reads it on the card to
// build the slot's signed WORM section on its vote (TC_WORM_GUARD slice 4), with no host copy.
static void* runtime_device_mailbox(Runtime& r, int slot) { return slot >= 0 && slot < r.bank.S ? (void*)(r.bank.mb + slot) : nullptr; }
static int runtime_mailbox(Runtime& r, int slot, Mailbox* out) {
  if (slot < 0 || slot >= r.bank.S) return 1;
  const volatile Mailbox* q = r.bank.mirror + slot;
  for (int tries = 0; tries < 1000; tries++) {
    const u64 a = q->seq; if (a & 1) continue;
    memcpy(out, (const void*)q, sizeof(Mailbox));
    __sync_synchronize();
    if (q->seq == a && out->seq == a) return 0;
  }
  return 2;
}
static int runtime_stats(Runtime& r, char* buf, int n) {
  cuCtxSetCurrent(r.ctx);
  Meta m{}; if (r.bank.S) cudaMemcpyAsync(&m, r.bank.arena, sizeof m, cudaMemcpyDeviceToHost, r.st), cudaStreamSynchronize(r.st);
  const double el = now() - r.t0;
  return snprintf(buf, n, "{\"S\":%d,\"seconds\":%.2f,\"ticks\":%llu,\"launched\":%llu,\"busy\":%llu,\"same_commit\":%llu,\"odd\":%llu,"
                  "\"evals_per_s\":%.1f,\"eval_ms_mean\":%.4f,\"eval_ms_max\":%.4f,\"timed\":%llu,"
                  "\"slot0\":{\"evals\":%llu,\"fresh\":%llu,\"invalid\":%llu,\"stale\":%llu,\"reoffers\":%llu,\"out_seq\":%llu,\"last_seq\":%llu},\"model\":\"%s\"}",
                  r.bank.S, el, r.ticks, r.launched, r.busy, r.same, r.odd, r.launched / std::max(el, 1e-9),
                  r.timed ? r.eval_ms / r.timed : 0.0, r.eval_ms_max, r.timed, m.evals, m.fresh_evals, m.invalid, m.stale, m.reoffers, m.out_seq, m.last_seq,
                  r.bank.hashes.empty() ? "" : r.bank.hashes[0].c_str());
}
static void runtime_stop(Runtime& r) { if (r.ge) { cuCtxSetCurrent(r.ctx); cudaStreamSynchronize(r.st); } }
// Everything the runtime made in the chain's context, after its last evaluation finished: a runtime that stays loaded
// in a process that outlives its validator holds nothing (and no graph that names the validator's unloaded view kernel).
static void runtime_free(Runtime& r) {
  if (r.ctx) cuCtxSetCurrent(r.ctx);
  if (r.st) cudaStreamSynchronize(r.st);
  if (r.ge) cudaGraphExecDestroy(r.ge);
  for (cudaEvent_t e : {r.done, r.t0e, r.t1e}) if (e) cudaEventDestroy(e);
  if (r.st) cudaStreamDestroy(r.st);
  Bank& b = r.bank;
  for (void* p : {(void*)b.arena, (void*)b.ar, (void*)b.mb, (void*)b.raw, (void*)b.views, (void*)b.owners, (void*)b.models})
    if (p) cudaFree(p);
  if (b.mirror) cudaFreeHost(b.mirror);
  r = Runtime{};
}

extern "C" void* worm_create(void* ctx, const char* const* models, int S, const uint32_t* owners, void* view_fn,
                             const volatile u64* notice, int flags, int* status) {
  Runtime* r = new Runtime;
  const int e = runtime_init(*r, ctx, models, S, owners, view_fn, notice, flags);
  if (status) *status = e;
  if (e) { runtime_free(*r); delete r; return nullptr; }
  return r;
}
extern "C" int worm_tick_of(void* r) { return r ? runtime_tick(*static_cast<Runtime*>(r)) : 0; }
extern "C" void* worm_device_mailbox_of(void* r, int slot) { return r ? runtime_device_mailbox(*static_cast<Runtime*>(r), slot) : nullptr; }
extern "C" int worm_mailbox_of(void* r, int slot, Mailbox* out) { return r ? runtime_mailbox(*static_cast<Runtime*>(r), slot, out) : 1; }
extern "C" int worm_stats_of(void* r, char* buf, int n) { return r ? runtime_stats(*static_cast<Runtime*>(r), buf, n) : 0; }
extern "C" void worm_destroy(void* r) { if (r) { runtime_free(*static_cast<Runtime*>(r)); delete static_cast<Runtime*>(r); } }

// The single runtime of a process of its own (the API before worm_create).
static Runtime g_runtime;
extern "C" int worm_init(void* ctx, const char* const* models, int S, const uint32_t* owners, void* view_fn,
                         const volatile u64* notice, int flags) {
  return runtime_init(g_runtime, ctx, models, S, owners, view_fn, notice, flags);
}
extern "C" int worm_tick() { return runtime_tick(g_runtime); }
extern "C" void* worm_device_mailbox(int slot) { return runtime_device_mailbox(g_runtime, slot); }
extern "C" int worm_mailbox(int slot, Mailbox* out) { return runtime_mailbox(g_runtime, slot, out); }
extern "C" int worm_stats(char* buf, int n) { return runtime_stats(g_runtime, buf, n); }
extern "C" void worm_stop() { runtime_stop(g_runtime); }

#ifndef WORM_LIB
// ---------------- CLI ----------------
// synth: the prototype's reference sizes (maker-slots-gpu-measurements section 1), random weights.
static int synth(char size, const char* path, unsigned seed) {
  std::vector<int> d = size == 's' ? std::vector<int>{64, 128, 128, 64} : size == 'm' ? std::vector<int>{256, 512, 512, 256}
                                                                       : std::vector<int>{1024, 2048, 2048, 1024};
  FileHead h{}; memcpy(h.magic, "AMWORM01", 8); h.rows = 32; h.cols = d[0]; h.levels = 8; h.tick_scale = 4.f; h.size_scale = 10.f; h.anchor = 512;
  std::vector<FileOp> ops; std::vector<half> blob;
  unsigned x = seed * 2654435761u + 1;
  auto rnd = [&]() { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (x & 0xffffff) / 16777216.f * 2.f - 1.f; };
  auto put = [&](size_t n, float sc) { u64 at = blob.size() * 2; for (size_t i = 0; i < n; i++) blob.push_back(__float2half(rnd() * sc)); return at; };
  auto putc = [&](size_t n, float v) { u64 at = blob.size() * 2; for (size_t i = 0; i < n; i++) blob.push_back(__float2half(v)); return at; };
  // linear+ReLU, rmsnorm, linear+ReLU, residual(+clamp), linear, head
  FileOp o{};
  o = {}; o.type = OP_LINEAR; o.in = d[0]; o.out = d[1]; o.act = 1; o.w = put((size_t)d[0] * d[1], sqrtf(3.f / d[0]) * 2); o.b = put(d[1], .1f); ops.push_back(o);
  o = {}; o.type = OP_RMSNORM; o.in = o.out = d[1]; o.w = putc(d[1], 1.f); ops.push_back(o);
  o = {}; o.type = OP_LINEAR; o.in = d[1]; o.out = d[2]; o.act = 1; o.w = put((size_t)d[1] * d[2], sqrtf(3.f / d[1]) * 2); o.b = put(d[2], .1f); ops.push_back(o);
  o = {}; o.type = OP_RESIDUAL; o.in = o.out = d[2]; o.src = 1; o.lo = -8; o.hi = 8; ops.push_back(o);
  o = {}; o.type = OP_LINEAR; o.in = d[2]; o.out = d[3]; o.act = 0; o.w = put((size_t)d[2] * d[3], sqrtf(3.f / d[2]) * 2); o.b = put(d[3], .1f); ops.push_back(o);
  o = {}; o.type = OP_HEAD; o.in = d[3]; o.out = HEAD_OUT; o.w = put((size_t)d[3] * HEAD_OUT, sqrtf(3.f / d[3])); o.b = put(HEAD_OUT, .1f); ops.push_back(o);
  h.nops = ops.size(); h.weight_bytes = blob.size() * 2;
  FILE* f = fopen(path, "wb"); if (!f) return 1;
  fwrite(&h, sizeof h, 1, f); fwrite(ops.data(), sizeof(FileOp), ops.size(), f); fwrite(blob.data(), 2, blob.size(), f); fclose(f);
  return 0;
}
static int kat(const char* model, const char* views_path, const char* out_path) {
  std::vector<Model> ms(1); if (!load_model(model, ms[0])) { fprintf(stderr, "worm: %s\n", ms[0].err.c_str()); return 2; }
  FILE* f = fopen(views_path, "rb"); if (!f) return 2;
  std::vector<View> vs; View v; while (fread(&v, sizeof v, 1, f) == 1) vs.push_back(v); fclose(f);
  Bank b; if (int e = build_bank(b, ms)) return e;
  cudaStream_t st; CK(cudaStreamCreate(&st));
  FILE* o = fopen(out_path, "wb"); if (!o) return 2;
  for (size_t i = 0; i < vs.size(); i++) {
    vs[i].seq = 2 * (i + 1);                         // every case is a new commit
    CK(cudaMemcpy(b.views, &vs[i], sizeof(View), cudaMemcpyHostToDevice));
    CK(cudaMemset(b.raw, 0, HEAD_OUT * 4));
    if (enqueue(b, st, nullptr, 1)) return 3;
    CK(cudaStreamSynchronize(st));
    float raw[HEAD_OUT]; Mailbox q; CK(cudaMemcpy(raw, b.raw, sizeof raw, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&q, b.mb, sizeof q, cudaMemcpyDeviceToHost));
    fwrite(raw, 4, HEAD_OUT, o); fwrite(&q, sizeof q, 1, o);
  }
  fclose(o);
  describe(b, stdout);
  printf("{\"kat_cases\":%zu}\n", vs.size());
  return 0;
}
static int bench(const char* what, int S, int iters) {
  std::string path = what;
  if (path.size() == 1) { path = std::string("/tmp/worm-synth-") + what + ".model"; if (synth(what[0], path.c_str(), 7)) return 1; }
  std::vector<Model> ms(S); for (int s = 0; s < S; s++) if (!load_model(path.c_str(), ms[s])) return 2;
  Bank b; if (int e = build_bank(b, ms)) return e;
  View v{}; v.version = VIEW_VERSION; v.valid = 1; v.best_bid = 500; v.best_ask = 502; v.seq = 2; v.mark = NIL;
  for (int l = 0; l < 16; l++) { v.bids[l] = {500u - l, 10u + l, 1, 0}; v.asks[l] = {502u + l, 10u + l, 1, 0}; }
  std::vector<View> vs(S, v); CK(cudaMemcpy(b.views, vs.data(), S * sizeof(View), cudaMemcpyHostToDevice));
  cudaStream_t st; CK(cudaStreamCreate(&st));
  cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  if (enqueue(b, st, nullptr, 0)) return 3;
  CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
  for (int i = 0; i < 10; i++) CK(cudaGraphLaunch(ge, st));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaStreamSynchronize(st));
  CK(cudaEventRecord(e0, st)); for (int i = 0; i < iters; i++) CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
  float ms_; CK(cudaEventElapsedTime(&ms_, e0, e1));
  size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot));
  describe(b, stdout);
  printf("{\"worm_bench\":{\"model\":\"%s\",\"S\":%d,\"iters\":%d,\"ms_per_bank_eval\":%.4f,\"bank_evals_per_s\":%.1f,\"slot_evals_per_s\":%.0f,"
         "\"useful_tflops\":%.3f,\"weights_gbps\":%.1f,\"bank_bytes\":%zu,\"sms\":%d}}\n",
         what, S, iters, ms_ / iters, iters / (ms_ / 1e3), iters / (ms_ / 1e3) * S, 2 * b.tc_macs * S / (ms_ / iters / 1e3) / 1e12,
         b.weight_bytes * S / (ms_ / iters / 1e3) / 1e9, b.stride * S, b.sms);
  return 0;
}
int main(int argc, char** argv) {
  if (argc >= 5 && !strcmp(argv[1], "kat")) return kat(argv[2], argv[3], argv[4]);
  if (argc >= 4 && !strcmp(argv[1], "bench")) return bench(argv[2], atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 200);
  if (argc >= 4 && !strcmp(argv[1], "synth")) return synth(argv[2][0], argv[3], argc > 4 ? atoi(argv[4]) : 7);
  fprintf(stderr, "usage: worm kat <model> <views.bin> <out.bin> | bench <model|s|m|l> <S> [iters] | synth <s|m|l> <out> [seed]\n");
  return 2;
}
#endif
