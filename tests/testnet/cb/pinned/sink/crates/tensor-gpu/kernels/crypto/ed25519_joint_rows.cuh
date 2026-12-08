#pragma once
#include "ed25519_fast.cuh"

namespace tc::crypto::ed25519::joint {
namespace e=tc::crypto::ed25519;
namespace f=e::fast;
namespace r=e::ref10;
using f::ge_p3;
inline constexpr unsigned ENTRIES = 9*17;
inline constexpr unsigned ROWS = f::KeyTable<2>::ROWS;

// A CTA computes one digit row and normalizes each point through the same
// balanced inverse tree. No row reads another row's data.
static __device__ __noinline__ void prepare_row(r::ge_precomp* output,
    const f::KeyTable<2>& key, unsigned row) {
  constexpr unsigned entries=ENTRIES, padded=256;
  __shared__ r::fe products[padded*2];
  for (unsigned i = threadIdx.x; i < padded; i += blockDim.x) {
    if (i < entries) {
      ge_p3 point;
      r::ge_p3_0(&point);
      f::add_digit(point, f::BASE_ROWS[2*row], i / 17);
      f::add_digit(point, key.rows[row], int(i % 17) - 8);
      r::fe_copy(products[padded+i], point.Z);
      r::fe_copy(output[i].yplusx, point.X);
      r::fe_copy(output[i].yminusx, point.Y);
    } else {
      r::fe_1(products[padded+i]);
    }
  }
  __syncthreads();
  for (unsigned width = padded/2; width; width /= 2) {
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      const unsigned node = width + i;
      r::fe_mul(products[node], products[2*node], products[2*node+1]);
    }
    __syncthreads();
  }
  if (!threadIdx.x) r::fe_invert(products[1], products[1]);
  __syncthreads();
  for (unsigned width = 1; width < padded; width *= 2) {
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      const unsigned node = width + i;
      r::fe left, right;
      r::fe_mul(left, products[node], products[2*node+1]);
      r::fe_mul(right, products[node], products[2*node]);
      r::fe_copy(products[2*node], left);
      r::fe_copy(products[2*node+1], right);
    }
    __syncthreads();
  }
  for (unsigned i = threadIdx.x; i < entries; i += blockDim.x) {
    auto& entry = output[i];
    r::fe x, y, xy;
    r::fe_mul(x, entry.yplusx, products[padded+i]);
    r::fe_mul(y, entry.yminusx, products[padded+i]);
    r::fe_mul(xy, x, y);
    r::fe_add(entry.yplusx, y, x);
    r::fe_sub(entry.yminusx, y, x);
    r::fe_mul(entry.xy2d, xy, r::d2);
    uint8_t bytes[32];
    r::fe_tobytes(bytes, entry.yplusx); r::fe_frombytes(entry.yplusx, bytes);
    r::fe_tobytes(bytes, entry.yminusx); r::fe_frombytes(entry.yminusx, bytes);
    r::fe_tobytes(bytes, entry.xy2d); r::fe_frombytes(entry.xy2d, bytes);
  }
  __syncthreads();
}

static __device__ __noinline__ void prepare_key_radix8_row(r::ge_precomp* output,
    const f::KeyTable<2>& key, unsigned row) {
  constexpr unsigned entries=128, padded=128;
  __shared__ r::fe products[padded*2];
  for (unsigned i = threadIdx.x; i < padded; i += blockDim.x) {
    if (i < entries) {
      ge_p3 point;
      r::ge_p3_0(&point);
      // KeyTable<2>::row[r] is the canonical -(256^r)A. Compute
      // (i+1) times this base using two signed radix16 digits.
      const int value=int(i)+1, high=(value+8)/16, low=value-16*high;
      f::add_digit(point,key.rows[row],high);
      f::doublings(point,4);
      f::add_digit(point,key.rows[row],low);
      r::fe_copy(products[padded+i], point.Z);
      r::fe_copy(output[i].yplusx, point.X);
      r::fe_copy(output[i].yminusx, point.Y);
    } else {
      r::fe_1(products[padded+i]);
    }
  }
  __syncthreads();
  for (unsigned width = padded/2; width; width /= 2) {
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      const unsigned node = width + i;
      r::fe_mul(products[node], products[2*node], products[2*node+1]);
    }
    __syncthreads();
  }
  if (!threadIdx.x) r::fe_invert(products[1], products[1]);
  __syncthreads();
  for (unsigned width = 1; width < padded; width *= 2) {
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      const unsigned node = width + i;
      r::fe left, right;
      r::fe_mul(left, products[node], products[2*node+1]);
      r::fe_mul(right, products[node], products[2*node]);
      r::fe_copy(products[2*node], left);
      r::fe_copy(products[2*node+1], right);
    }
    __syncthreads();
  }
  for (unsigned i = threadIdx.x; i < entries; i += blockDim.x) {
    auto& entry = output[i];
    r::fe x, y, xy;
    r::fe_mul(x, entry.yplusx, products[padded+i]);
    r::fe_mul(y, entry.yminusx, products[padded+i]);
    r::fe_mul(xy, x, y);
    r::fe_add(entry.yplusx, y, x);
    r::fe_sub(entry.yminusx, y, x);
    r::fe_mul(entry.xy2d, xy, r::d2);
    uint8_t bytes[32];
    r::fe_tobytes(bytes, entry.yplusx); r::fe_frombytes(entry.yplusx, bytes);
    r::fe_tobytes(bytes, entry.yminusx); r::fe_frombytes(entry.yminusx, bytes);
    r::fe_tobytes(bytes, entry.xy2d); r::fe_frombytes(entry.xy2d, bytes);
  }
  __syncthreads();
}

template<unsigned T>
__device__ __noinline__ bool joint_point(const uint8_t* data, uint32_t length, const uint8_t* sig, uint32_t signature_length,
    e::VerifyScratch& work, const f::KeyTable<2>& key, const r::ge_precomp* table, ge_p3& point) {
  if (e::malformed(32, sig, signature_length)) return false;
  e::challenge(key.key, data, length, sig, work);
  signed char* digits = f::digit_space(work);
  f::digits(work.digest, digits);
  f::digits(sig + 32, digits + 64);
  r::ge_p3_0(&point);
  for (int lane = T - 1; lane >= 0; --lane) {
    if (lane != int(T) - 1) f::doublings(point, 4);
    for (unsigned row = 0; row < 64 / T; ++row) {
      const unsigned i = row*T + lane;
      int s = digits[64+i], h = digits[i];
      const bool negative = s < 0;
      if (negative) { s = -s; h = -h; }
      auto entry = table[153*row + 17*s + h + 8];
      if (negative) {
        for (unsigned k = 0; k < 10; ++k) {
          const int32_t x = entry.yplusx[k];
          entry.yplusx[k] = entry.yminusx[k];
          entry.yminusx[k] = x;
          entry.xy2d[k] = -entry.xy2d[k];
        }
      }
      r::ge_p1p1 sum;
      r::ge_madd(&sum, &point, &entry);
      r::ge_p1p1_to_p3(&point, &sum);
    }
  }
  return true;
}


static __device__ __noinline__ bool verify(const uint8_t* data, uint32_t length,
    const uint8_t* sig, uint32_t signature_length, const f::KeyTable<2>& key,
    const r::ge_precomp* table, e::VerifyScratch& work) {
  ge_p3 point;
  if (!joint_point<2>(data, length, sig, signature_length, work, key, table, point)) return false;
  r::ge_p3_tobytes(work.encoded, &point);
  return e::crypto_verify_32(work.encoded, sig) == 0;
}
} // namespace tc::crypto::ed25519::joint
