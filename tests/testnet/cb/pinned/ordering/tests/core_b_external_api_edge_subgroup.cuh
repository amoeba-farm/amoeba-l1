// Included by edge authentication only in the experimental striped build.
namespace edge_crypto {
namespace ed = tc::crypto::ed25519;
namespace fast = ed::fast;

// One thread per signed trade: computes [h](-A) + [S]B in projective
// coordinates using either a hot KeyTable or the Tier-1 decompressed -A point,
// plus the shared radix-10 basepoint table. Canonical encoding is completed
// across the 256-thread block with one balanced Montgomery inversion tree.
#if TC_CB_LAZY_KEY_TABLES
// Tier-2 hot path: identical to the 1,024-account KeyTable<2> + radix-10 kernel.
// Kept completely separate from the cold path so neither h[64] nor point ever
// has its address taken across a call boundary (zero local-memory spills).
__device__ __noinline__ bool project_edge_radix10_hot(
    const uint8_t* bytes, const ia::Table& table, ed::ref10::ge_p2& out) {
  const auto* signature = bytes + auth::HEADER_BYTES + sizeof(TxVector) + 2;
  if (ed::malformed(32, signature, 64)) return false;
  uint8_t digest[64];
  ed::public_sha::digest(signature, table.key, bytes, auth::HEADER_BYTES + sizeof(TxVector), digest);
  ed::scalar_fold::reduce(digest);
  signed char h[64];
  fast::digits(digest, h);
  fast::ge_p3 point;
  ed::ref10::ge_p3_0(&point);
  for (int k = 1; k >= 0; --k) {
    if (k != 1) fast::doublings(point, 4);
    for (unsigned row = 0; row < 32; ++row)
      fast::add_digit(point, table.rows[row], h[2 * row + k]);
  }
  constexpr unsigned Bits = 10, radix = 1u << Bits;
  unsigned carry = 0;
  const uint8_t* scalar = signature + 32;
  for (unsigned row = 0; row < 26; ++row) {
    const unsigned bit = Bits * row, byte = bit >> 3;
    unsigned window = scalar[byte];
    if (byte < 31) window |= unsigned(scalar[byte + 1]) << 8;
    if (byte < 30) window |= unsigned(scalar[byte + 2]) << 16;
    const unsigned value = ((window >> (bit & 7)) & (radix - 1)) + carry;
    carry = (value + (radix >> 1)) >> Bits;
    fast::add_digit(point, fast::RADIX_10_ROWS[row], int(value) - int(carry << Bits));
  }
  ed::ref10::ge_p3_to_p2(&out, &point);
  return true;
}

// Tier-1 cold path for keys beyond the HOT_CAP=8,192 KeyTable<2> pool:
// computes [h](-A) directly from the cached decompressed point key.neg_point
// using a 4-bit signed window, plus [S]B from the shared RADIX_10_ROWS table.
__device__ __noinline__ bool project_edge_radix10_cold(
    const uint8_t* bytes, const ia::Key& key, ed::ref10::ge_p2& out) {
  const auto* signature = bytes + auth::HEADER_BYTES + sizeof(TxVector) + 2;
  if (ed::malformed(32, signature, 64)) return false;
  uint8_t digest[64];
  ed::public_sha::digest(signature, key.key, bytes, auth::HEADER_BYTES + sizeof(TxVector), digest);
  ed::scalar_fold::reduce(digest);
  signed char h[64];
  fast::digits(digest, h);
  fast::ge_p3 point;
  ed::ref10::ge_p3_0(&point);
  ed::ref10::ge_cached mult[8];
  ed::ref10::ge_p3 acc = key.neg_point;
  ed::ref10::ge_p3_to_cached(&mult[0], &acc);
#pragma unroll 1
  for (unsigned m = 1; m < 8; ++m) {
    ed::ref10::ge_p1p1 r;
    ed::ref10::ge_add(&r, &acc, &mult[0]);
    ed::ref10::ge_p1p1_to_p3(&acc, &r);
    ed::ref10::ge_p3_to_cached(&mult[m], &acc);
  }
#pragma unroll 1
  for (int k = 63; k >= 0; --k) {
    if (k != 63) fast::doublings(point, 4);
    const int d = h[k];
    if (d > 0) {
      ed::ref10::ge_p1p1 r; ed::ref10::ge_add(&r, &point, &mult[d - 1]); ed::ref10::ge_p1p1_to_p3(&point, &r);
    } else if (d < 0) {
      ed::ref10::ge_p1p1 r; ed::ref10::ge_sub(&r, &point, &mult[-d - 1]); ed::ref10::ge_p1p1_to_p3(&point, &r);
    }
  }
  constexpr unsigned Bits = 10, radix = 1u << Bits;
  unsigned carry = 0;
  const uint8_t* scalar = signature + 32;
#pragma unroll 1
  for (unsigned row = 0; row < 26; ++row) {
    const unsigned bit = Bits * row, byte = bit >> 3;
    unsigned window = scalar[byte];
    if (byte < 31) window |= unsigned(scalar[byte + 1]) << 8;
    if (byte < 30) window |= unsigned(scalar[byte + 2]) << 16;
    const unsigned value = ((window >> (bit & 7)) & (radix - 1)) + carry;
    carry = (value + (radix >> 1)) >> Bits;
    fast::add_digit(point, fast::RADIX_10_ROWS[row], int(value) - int(carry << Bits));
  }
  ed::ref10::ge_p3_to_p2(&out, &point);
  return true;
}
#else
__device__ __noinline__ bool project_edge_radix10(
    const uint8_t* bytes, const ia::Key& key, ed::ref10::ge_p2& out) {
  const auto& table = key.table;
  const auto* signature = bytes + auth::HEADER_BYTES + sizeof(TxVector) + 2;
  if (ed::malformed(32, signature, 64)) return false;
  uint8_t digest[64];
  ed::public_sha::digest(signature, table.key, bytes, auth::HEADER_BYTES + sizeof(TxVector), digest);
  ed::scalar_fold::reduce(digest);
  signed char h[64];
  fast::digits(digest, h);
  fast::ge_p3 point;
  ed::ref10::ge_p3_0(&point);
  for (int k = 1; k >= 0; --k) {
    if (k != 1) fast::doublings(point, 4);
    for (unsigned row = 0; row < 32; ++row)
      fast::add_digit(point, table.rows[row], h[2 * row + k]);
  }
  constexpr unsigned Bits = 10, radix = 1u << Bits;
  unsigned carry = 0;
  const uint8_t* scalar = signature + 32;
  for (unsigned row = 0; row < 26; ++row) {
    const unsigned bit = Bits * row, byte = bit >> 3;
    unsigned window = scalar[byte];
    if (byte < 31) window |= unsigned(scalar[byte + 1]) << 8;
    if (byte < 30) window |= unsigned(scalar[byte + 2]) << 16;
    const unsigned value = ((window >> (bit & 7)) & (radix - 1)) + carry;
    carry = (value + (radix >> 1)) >> Bits;
    fast::add_digit(point, fast::RADIX_10_ROWS[row], int(value) - int(carry << Bits));
  }
  ed::ref10::ge_p3_to_p2(&out, &point);
  return true;
}
#endif

// Balanced binary Montgomery inversion tree across all 256 threads of a block.
// Every thread in the block must enter this function together. Zero denominators
// are excluded from the tree product and map to zinv = 0, matching fe_invert(0).
__device__ __noinline__ void finish_block_points(
    bool has_point, const ed::ref10::ge_p2& p, EdgeSignature* out,
    ed::ref10::fe (&products)[512]) {
  namespace r = ed::ref10;
  const unsigned tid = threadIdx.x;
  const bool nz = has_point && r::fe_isnonzero(p.Z);
  if (nz) r::fe_copy(products[256 + tid], p.Z);
  else r::fe_1(products[256 + tid]);
  __syncthreads();
  for (unsigned width = 128; width; width >>= 1) {
    if (tid < width) {
      const unsigned node = width + tid;
      r::fe_mul(products[node], products[2 * node], products[2 * node + 1]);
    }
    __syncthreads();
  }
  if (!tid) r::fe_invert(products[1], products[1]);
  __syncthreads();
  for (unsigned width = 1; width < 256; width <<= 1) {
    if (tid < width) {
      const unsigned node = width + tid;
      r::fe left, right;
      r::fe_mul(left, products[node], products[2 * node + 1]);
      r::fe_mul(right, products[node], products[2 * node]);
      r::fe_copy(products[2 * node], left);
      r::fe_copy(products[2 * node + 1], right);
    }
    __syncthreads();
  }
  if (out && out->key) {
    if (has_point) {
      r::fe zinv, x, y;
      if (nz) r::fe_copy(zinv, products[256 + tid]);
      else r::fe_0(zinv);
      r::fe_mul(x, p.X, zinv);
      r::fe_mul(y, p.Y, zinv);
      uint8_t encoded[32];
      r::fe_tobytes(encoded, y);
      encoded[31] ^= r::fe_isnegative(x) << 7;
      out->valid = ed::crypto_verify_32(
          encoded, out->bytes + auth::HEADER_BYTES + sizeof(TxVector) + 2) == 0;
    }
    out->checked_ns = now_ns();
  }
  __syncthreads();
}

} // namespace edge_crypto
