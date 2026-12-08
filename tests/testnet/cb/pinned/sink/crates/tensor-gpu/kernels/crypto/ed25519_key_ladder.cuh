// Included inside crypto::ed25519::fast.
#pragma once

struct LadderRow {
  fe y, z;
};

// The same alternating limb widths as ref10. The last carry wraps using
// 2^255 = 19 mod p. The input is a difference of two ref10 squares.
TC_FN void mul121665(fe out, const fe in) {
  int64_t limb[10];
#pragma unroll
  for (uint32_t i = 0; i < 10; ++i) limb[i] = int64_t(in[i]) * 121665;
#pragma unroll
  for (uint32_t i = 0; i < 10; ++i) {
    const uint32_t bits = 26 - (i & 1);
    const int64_t radix = int64_t(1) << bits;
    const int64_t carry = (limb[i] + radix / 2) >> bits;
    limb[i] -= carry * radix;
    if (i != 9) limb[i + 1] += carry;
    else limb[0] += 19 * carry;
  }
  const int64_t carry = (limb[0] + (1 << 25)) >> 26;
  limb[0] -= carry * (1 << 26);
  limb[1] += carry;
#pragma unroll
  for (uint32_t i = 0; i < 10; ++i) out[i] = int32_t(limb[i]);
}

// The Montgomery coordinate (Z+Y):(Z-Y) forgets the sign of x.
// Its doublings produce Edwards y=(u-w)/(u+w) at every step.
template<unsigned T>
static __device__ __noinline__ void key_ladder(const ge_p3& point, LadderRow* states) {
  constexpr uint32_t steps = 4 * T * (KeyTable<T>::ROWS - 1);
  fe u, w;
  ref10::fe_add(u, point.Z, point.Y);
  ref10::fe_sub(w, point.Z, point.Y);
  for (uint32_t i = 0; i <= steps; ++i) {
    fe y, z;
    ref10::fe_sub(y, u, w);
    ref10::fe_add(z, u, w);
    ref10::fe_copy(states[i].y, y);
    ref10::fe_copy(states[i].z, z);
    if (i == steps) break;
    fe aa, bb, e, scaled;
    ref10::fe_sq(aa, z);
    ref10::fe_sq(bb, y);
    ref10::fe_sub(e, aa, bb);
    ref10::fe_mul(u, aa, bb);
    mul121665(scaled, e);
    ref10::fe_add(scaled, scaled, aa);
    ref10::fe_mul(w, e, scaled);
  }
}

// Each half warp owns a field element; lanes 0..9 own ref10's alternating
// 26/25-bit limbs. All 32 lanes participate in every shuffle.
static __device__ __forceinline__ int32_t column_reduce(int64_t sum, unsigned k) {
  const unsigned bits = 26 - (k & 1), prev = k ? k - 1 : 9;
  const int32_t radix = 1 << bits;
  const int32_t wrap = k ? 1 : 19;
  const int64_t biased = sum + radix / 2;
  const int32_t rem = int32_t(uint64_t(biased) & (radix - 1)) - radix / 2;
  // For |input_i| <= 1.02 * radix_i, each convolution sum fits in 60
  // magnitude bits. Rounded carries may exceed 32 bits on pass one.
  // Pass two leaves |limb_i| <= radix_i/2 + 665, including the wrap.
  const auto carry = __shfl_sync(0xffffffffu, (long long)(biased >> bits), prev, 16);
  const int64_t second = rem + carry * wrap + radix / 2;
  const int32_t small = int32_t(second >> bits);
  return int32_t(uint64_t(second) & (radix - 1)) - radix / 2
       + wrap * __shfl_sync(0xffffffffu, small, prev, 16);
}

// 2^255 = 19 mod p. Multiplying two odd limb positions adds one binary
// place because both were rounded up in the alternating radix.
template<bool Square>
static __device__ __forceinline__ int32_t column_product(int32_t a, int32_t b, unsigned k) {
  int64_t sum = 0;
#pragma unroll
  for (unsigned t = 0; t < (Square ? 6 : 10); ++t) {
    unsigned i, j;
    if constexpr (Square) {
      // Reflection about k/2 gives each unordered pair once. Even k has
      // two diagonal terms; odd k has five off-diagonal pairs.
      i = (k / 2 + 10 - t) % 10;
      j = ((k + 1) / 2 + t) % 10;
    } else {
      i = t;
      j = (k + 10 - i) % 10;
    }
    int32_t x = __shfl_sync(0xffffffffu, a, i, 16);
    int32_t y = __shfl_sync(0xffffffffu, b, j, 16);
    const int32_t coefficient = (i + j >= 10 ? 19 : 1) * ((i & j & 1u) ? 2 : 1);
    y *= coefficient;
    if constexpr (Square) {
      if (i != j) x += x;
      if (t == 5 && (k & 1)) x = 0;
    }
    sum += int64_t(x) * y;
  }
  return column_reduce(sum, k);
}

template<unsigned T>
static __device__ __noinline__ void key_ladder_columns(const ge_p3& point, LadderRow* states) {
  constexpr unsigned steps = 4 * T * (KeyTable<T>::ROWS - 1);
  const unsigned lane = threadIdx.x & 31, col = lane & 15, k = col < 10 ? col : 0;
  const bool upper = lane >= 16;
  // The low half owns u and the high half w. Inputs here come from the
  // canonical decoder (Z = 1). Both coordinates stay in ref10 limb bounds.
  int32_t coord = point.Z[k] + (upper ? -point.Y[k] : point.Y[k]);
  for (unsigned i = 0; i <= steps; ++i) {
    const int32_t u = __shfl_sync(0xffffffffu, coord, k);
    const int32_t w = __shfl_sync(0xffffffffu, coord, 16 + k);
    const int32_t value = upper ? u - w : u + w;
    if (col < 10) {
      if (upper) states[i].y[col] = value;
      else states[i].z[col] = value;
    }
    if (i == steps) break;
    const int32_t square = column_product<true>(value, value, k);
    const int32_t aa = __shfl_sync(0xffffffffu, square, k);
    const int32_t bb = __shfl_sync(0xffffffffu, square, 16 + k);
    const int32_t e = aa - bb;
    const int32_t scaled = column_reduce(int64_t(e) * 121665, k);
    coord = column_product<false>(upper ? e : aa, upper ? aa + scaled : bb, k);
  }
}

// If y=Y/Z, the Edwards doubling formula multiplies x by
// [2YZ(Z²+dY²)]/[Z⁴+dY⁴]. Both factors are computable from the ladder,
// including torsion points. Products recover the original signed x.
static __device__ __noinline__ void ladder_ratio(const LadderRow& row, fe n, fe d) {
  fe y2, z2, dy2, inner, yz, z4, dy4;
  ref10::fe_sq(y2, row.y);
  ref10::fe_sq(z2, row.z);
  ref10::fe_mul(dy2, ref10::d, y2);
  ref10::fe_add(inner, z2, dy2);
  ref10::fe_mul(yz, row.y, row.z);
  ref10::fe_mul(n, yz, inner);
  ref10::fe_add(n, n, n);
  ref10::fe_sq(z4, z2);
  ref10::fe_mul(dy4, y2, dy2);
  ref10::fe_add(d, z4, dy4);
}

template<unsigned T>
static __device__ __noinline__ void recover_key_bases(const ge_p3& opening, const LadderRow* states, ge_p3* bases) {
  constexpr uint32_t rows = KeyTable<T>::ROWS, stride = 4 * T;
  static_assert(rows <= 32);
  const uint32_t row = threadIdx.x % 32;
  fe numerator, denominator;
  ref10::fe_1(numerator);
  ref10::fe_1(denominator);
  if (row && row < rows) {
    for (uint32_t i = (row - 1) * stride; i < row * stride; ++i) {
      fe n, d;
      ladder_ratio(states[i], n, d);
      ref10::fe_mul(numerator, numerator, n);
      ref10::fe_mul(denominator, denominator, d);
    }
  }
  for (uint32_t offset = 1; offset < rows; offset <<= 1) {
    fe prev_n, prev_d;
#pragma unroll
    for (uint32_t i = 0; i < 10; ++i) {
      prev_n[i] = __shfl_up_sync(0xffffffff, numerator[i], offset);
      prev_d[i] = __shfl_up_sync(0xffffffff, denominator[i], offset);
    }
    if (row >= offset && row < rows) {
      ref10::fe_mul(numerator, prev_n, numerator);
      ref10::fe_mul(denominator, prev_d, denominator);
    }
  }
  if (row < rows) {
    const auto& y = states[row * stride];
    fe x, z;
    ref10::fe_mul(x, opening.X, numerator);
    ref10::fe_mul(z, opening.Z, denominator);
    auto& base = bases[row];
    ref10::fe_mul(base.X, x, y.z);
    ref10::fe_mul(base.Y, z, y.y);
    ref10::fe_mul(base.Z, z, y.z);
    ref10::fe_mul(base.T, x, y.y);
  }
}
