#pragma once
#include "ed25519.cuh"
#include "ed25519_tables.cuh"
#if TC_ED25519_WIDE_BASE
#include "ed25519_wide_base_table.cuh"
#if TC_ED25519_RADIX_SEARCH
#include "ed25519_radix8_table.cuh"
#include "ed25519_radix10_table.cuh"
#endif
#endif

// Ed25519 verification for keys known in advance.
//
// A session key is checked once, at its grant, and then signs many orders; a
// validator's hot key is fixed at genesis. For such a key, `prepare` keeps a
// table of multiples of -A, built once; a verification then needs no
// decompression of the key and almost no doublings: it adds 64 table entries
// for H(R, A, M) and 64 entries of the fixed table of B (ed25519_tables.cuh)
// for S, where ref10's verify_valid_key doubles 253 times.
//
// What is accepted does not change. For every key, message and signature:
//
//   prepare(key) succeeds            <=>  public_key_valid(key)
//   verify_prepared(key, table, ...)  ==   verify(key, ...)   for the table prepare(key) built
//   verify_prepared_warp(...)         ==   verify_prepared(...)
//
// Why: prepare runs public_key_point, the same check verify runs, and fails if
// it fails. The signature's shape is checked by the same `malformed`, and the
// challenge by the same `challenge` over the same bytes. What remains in
// verify is "R equals the encoding of [h](-A) + [S]B". Here that point is
// computed as a sum of table entries, each a multiple of -A or B, over the
// same complete twisted Edwards formulas (ref10's ge_madd, ge_add, ge_p3_dbl,
// ge_p2_dbl: no exceptional inputs on this curve, so any order of additions
// gives the same group element), and encoded by ref10's ge_p3_tobytes, whose
// output is canonical. Equal points, equal bytes, equal answer. The tests
// check this on fixtures, on random and on adversarial inputs (non-canonical
// encodings, small-order and mixed-order points), all on the GPU.
//
// Variable time, like ref10's verifier: never give these a secret.
namespace tc::crypto::ed25519::fast {
using ref10::fe;
using ref10::ge_cached;
using ref10::ge_p1p1;
using ref10::ge_p2;
using ref10::ge_p3;
using ref10::ge_precomp;

// The table of a prepared key. Scalars are written in 64 signed base-16
// digits; digit i is weighted 16^i. Row j holds (k+1) * 16^(T*j) * (-A) for
// k < 8, so digit i = T*j + k' is added at step k' of T steps, with four
// doublings between steps: T = 1 needs no doublings and 64 rows, T = 2 four
// doublings and 32 rows, T = 8 28 doublings and 8 rows. Memory per key:
// 61,440 / T bytes of entries and the 32-byte key.
template<unsigned T> struct KeyTable {
  static_assert(T == 1 || T == 2 || T == 4 || T == 8 || T == 16, "T must divide 64 and leave an even row count");
  static constexpr unsigned ROWS = 64 / T;
  ge_precomp rows[ROWS][8];
  uint8_t key[32];
};
static_assert(sizeof(KeyTable<1>) == 61472 && sizeof(KeyTable<2>) == 30752 && sizeof(KeyTable<4>) == 15392 &&
              sizeof(KeyTable<8>) == 7712 && sizeof(KeyTable<16>) == 3872, "table layout");
static_assert(sizeof(KeyTable<1>) % 16 == 0 && sizeof(KeyTable<2>) % 16 == 0 && sizeof(KeyTable<4>) % 16 == 0 &&
              sizeof(KeyTable<8>) % 16 == 0 && sizeof(KeyTable<16>) % 16 == 0, "a table's size stays a multiple of 16");

// The points and field elements `prepare` works on, kept in the caller's
// scratch rather than on the device stack (912 bytes; prepare's own frame was
// 1,832 bytes with them, and under a grant's admission that passed a runner's
// 8 KiB stack).
struct PrepareWork {
  ge_p3 row, entry;
  ge_cached base;
  ge_p1p1 r;
  fe product, inverse, zinv, x, y, xy;
  uint8_t bytes[32];
};
static_assert(sizeof(PrepareWork) % 16 == 0, "prepare work: keep a multiple of 16");
// Scratch for building a table: the Z coordinates of every entry (inverted
// together), the verifier's scratch for the key check, and the work above.
struct PrepareScratch {
  VerifyScratch verify;
  uint64_t pad; // VerifyScratch is 1,880 bytes
  fe z[512];
  PrepareWork work;
};
static_assert(sizeof(PrepareScratch) % 16 == 0, "prepare scratch: keep a multiple of 16");

// Signed base-16 digits in [-8, 8] of a scalar below 2^255 (ref10's recoding in
// ge_scalarmult_base): sum e[i] 16^i equals the scalar.
template<typename Byte>
TC_FN void digits(const Byte a[32], signed char e[64]) {
  for (unsigned i = 0; i < 32; ++i) { e[2*i] = a[i] & 15; e[2*i+1] = (a[i] >> 4) & 15; }
  signed char carry = 0;
  for (unsigned i = 0; i < 63; ++i) {
    e[i] += carry; carry = (e[i] + 8) >> 4; e[i] -= carry << 4;
  }
  e[63] += carry;
}
// The entry for `digit` of a row: the identity for 0, the negated entry for a
// negative digit. The same instructions whatever the digit, so threads of a
// warp checking different signatures do not wait for one another.
TC_FN void pick(ge_precomp& t, const ge_precomp* row, int digit) {
  int negative = digit < 0, size = negative ? -digit : digit;
  const ge_precomp& q = row[size ? size - 1 : 0];
  for (unsigned i = 0; i < 10; ++i) {
    int32_t plus = size ? q.yplusx[i] : i == 0, minus = size ? q.yminusx[i] : i == 0, xy = size ? q.xy2d[i] : 0;
    t.yplusx[i] = negative ? minus : plus;
    t.yminusx[i] = negative ? plus : minus;
    t.xy2d[i] = negative ? -xy : xy; // fe_neg
  }
}
TC_FN void add_digit(ge_p3& p, const ge_precomp* row, int digit) {
  ge_precomp t; pick(t, row, digit);
  ge_p1p1 r; ref10::ge_madd(&r, &p, &t); ref10::ge_p1p1_to_p3(&p, &r);
}
TC_FN void add_point(ge_p3& p, const ge_p3& q) {
  ge_cached c; ref10::ge_p3_to_cached(&c, &q);
  ge_p1p1 r; ref10::ge_add(&r, &p, &c); ref10::ge_p1p1_to_p3(&p, &r);
}
// p = 2^n p, n >= 1.
TC_FN void doublings(ge_p3& p, unsigned n) {
  ge_p1p1 r; ge_p2 s;
  ref10::ge_p3_dbl(&r, &p);
  for (unsigned i = 1; i < n; ++i) { ref10::ge_p1p1_to_p2(&s, &r); ref10::ge_p2_dbl(&r, &s); }
  ref10::ge_p1p1_to_p3(&p, &r);
}
// The table is for this key: the 32 bytes the caller checks against are the
// ones the table was built from, and the ones the challenge hashes.
template<unsigned T>
TC_FN bool matches(const uint8_t* key, size_t key_len, const KeyTable<T>& table) {
  if (key_len != 32) return false;
  uint8_t difference = 0;
  for (unsigned i = 0; i < 32; ++i) difference |= key[i] ^ table.key[i];
  return difference == 0;
}

// Build the table of `key`. Returns false, and leaves `out` unusable, exactly
// when public_key_valid(key) is false. Costs about one key check and a few
// thousand field multiplications more, once per key.
//
// `z` holds one field element per entry (8 * 64 / T of them); `verify` is the
// key check's scratch; `w` the points and elements it works on. This form lets
// a caller keep only the room its T needs (a session's table at T = 16 needs
// 32 elements, 1,280 bytes, where PrepareScratch holds 512 for any T); the
// form below passes PrepareScratch's.
//
// prepare_point is the part after the key check: `w.row` holds -A, as
// public_key_point(key, w.row, ...) left it for this same key. A caller that
// already made that check (a grant's admission, auth.cuh) builds the table
// with it, so the key check and the table are not nested in one stack.
template<unsigned T>
static __device__ __noinline__ bool prepare_point(const uint8_t key[32], KeyTable<T>& out, fe* z, PrepareWork& w) {
  constexpr unsigned ROWS = KeyTable<T>::ROWS, ENTRIES = ROWS * 8;
  ge_p3& row = w.row; // 16^(T*j) * (-A)
  ge_p3& entry = w.entry; ge_cached& base = w.base; ge_p1p1& r = w.r;
  fe& product = w.product; fe& inverse = w.inverse;
  for (unsigned i = 0; i < 32; ++i) out.key[i] = 0;
  // Projective multiples first: X in yplusx, Y in yminusx, Z in z, and the
  // running product of the Zs in xy2d, so one inversion serves every entry.
  ref10::fe_1(product);
  for (unsigned j = 0; j < ROWS; ++j) {
    ref10::ge_p3_to_cached(&base, &row);
    entry = row;
    for (unsigned k = 0; k < 8; ++k) {
      if (k == 1) { entry = row; doublings(entry, 1); }
      else if (k > 1) { ref10::ge_add(&r, &entry, &base); ref10::ge_p1p1_to_p3(&entry, &r); }
      auto& slot = out.rows[j][k]; auto n = 8*j + k;
      ref10::fe_copy(slot.yplusx, entry.X); ref10::fe_copy(slot.yminusx, entry.Y); ref10::fe_copy(z[n], entry.Z);
      ref10::fe_mul(product, product, entry.Z); ref10::fe_copy(slot.xy2d, product);
    }
    if (j + 1 < ROWS) { row = entry; doublings(row, 4*T - 3); } // 8 * 2^(4T-3) = 16^T
  }
  ref10::fe_invert(inverse, product); // 1 / (Z_0 ... Z_n)
  fe& zinv = w.zinv; fe& x = w.x; fe& y = w.y; fe& xy = w.xy; uint8_t* bytes = w.bytes;
  for (unsigned n = ENTRIES; n-- > 0;) {
    auto& slot = out.rows[n / 8][n % 8];
    if (n) { ref10::fe_mul(zinv, inverse, out.rows[(n-1) / 8][(n-1) % 8].xy2d); ref10::fe_mul(inverse, inverse, z[n]); }
    else ref10::fe_copy(zinv, inverse);
    ref10::fe_mul(x, slot.yplusx, zinv); ref10::fe_mul(y, slot.yminusx, zinv);
    ref10::fe_mul(xy, x, y); ref10::fe_mul(xy, xy, ref10::d2);
    ref10::fe_add(slot.yplusx, y, x); ref10::fe_sub(slot.yminusx, y, x); ref10::fe_copy(slot.xy2d, xy);
    // One representation per value (ref10's fe_frombytes of the canonical
    // bytes), so a table can be compared limb for limb.
    ref10::fe_tobytes(bytes, slot.yplusx); ref10::fe_frombytes(slot.yplusx, bytes);
    ref10::fe_tobytes(bytes, slot.yminusx); ref10::fe_frombytes(slot.yminusx, bytes);
    ref10::fe_tobytes(bytes, slot.xy2d); ref10::fe_frombytes(slot.xy2d, bytes);
  }
  for (unsigned i = 0; i < 32; ++i) out.key[i] = key[i];
  return true;
}
template<unsigned T>
static __device__ __noinline__ bool prepare(const uint8_t key[32], KeyTable<T>& out, VerifyScratch& verify, fe* z,
                                            PrepareWork& w) {
  for (unsigned i = 0; i < 32; ++i) out.key[i] = 0;
  if (!public_key_point(key, w.row, verify)) return false;
  return prepare_point<T>(key, out, z, w);
}
template<unsigned T>
static __device__ __noinline__ bool prepare(const uint8_t key[32], KeyTable<T>& out, PrepareScratch& s) {
  static_assert(KeyTable<T>::ROWS * 8 <= sizeof(s.z) / sizeof(s.z[0]), "room for every entry");
  return prepare<T>(key, out, s.verify, s.z, s.work);
}

// The row bases are a doubling chain. Each row's multiples and
// normalization are independent once its base is available.
template<unsigned T>
static __device__ __noinline__ void prepare_bases(ge_p3* bases, ge_p3& point) {
  for (unsigned row = 0; row < KeyTable<T>::ROWS; ++row) {
    bases[row] = point;
    if (row + 1 < KeyTable<T>::ROWS) doublings(point, 4 * T);
  }
}

#include "ed25519_key_ladder.cuh"

static __device__ __noinline__ void prepare_row(ge_precomp* out, const ge_p3& point) {
  ge_p3 entry = point;
  ge_cached base;
  ref10::ge_p3_to_cached(&base, &point);
  fe z[8], prod[8];
  for (unsigned i = 0; i < 8; ++i) {
    if (i == 1) doublings(entry, 1);
    else if (i > 1) {
      ge_p1p1 r;
      ref10::ge_add(&r, &entry, &base);
      ref10::ge_p1p1_to_p3(&entry, &r);
    }
    ref10::fe_copy(out[i].yplusx, entry.X);
    ref10::fe_copy(out[i].yminusx, entry.Y);
    ref10::fe_copy(z[i], entry.Z);
    if (i) ref10::fe_mul(prod[i], prod[i - 1], entry.Z);
    else ref10::fe_copy(prod[0], entry.Z);
  }
  fe inverse;
  ref10::fe_invert(inverse, prod[7]);
  for (unsigned i = 8; i-- > 0;) {
    fe zinv, x, y, xy;
    if (i) {
      ref10::fe_mul(zinv, inverse, prod[i - 1]);
      ref10::fe_mul(inverse, inverse, z[i]);
    } else ref10::fe_copy(zinv, inverse);
    ref10::fe_mul(x, out[i].yplusx, zinv);
    ref10::fe_mul(y, out[i].yminusx, zinv);
    ref10::fe_mul(xy, x, y);
    ref10::fe_mul(out[i].xy2d, xy, ref10::d2);
    ref10::fe_add(out[i].yplusx, y, x);
    ref10::fe_sub(out[i].yminusx, y, x);
    uint8_t bytes[32];
    ref10::fe_tobytes(bytes, out[i].yplusx); ref10::fe_frombytes(out[i].yplusx, bytes);
    ref10::fe_tobytes(bytes, out[i].yminusx); ref10::fe_frombytes(out[i].yminusx, bytes);
    ref10::fe_tobytes(bytes, out[i].xy2d); ref10::fe_frombytes(out[i].xy2d, bytes);
  }
}

// Exactly [L](-A) using the same rows that will serve order signatures.
// X=0 and Y=Z is the identity in extended projective coordinates.
template<unsigned T>
static __device__ __noinline__ bool prepared_prime_order(const KeyTable<T>& table, signed char* scalar) {
  digits(L, scalar);
  ge_p3 point;
  ref10::ge_p3_0(&point);
  for (int k = T - 1; k >= 0; --k) {
    if (k != int(T) - 1) doublings(point, 4);
    for (unsigned row = 0; row < KeyTable<T>::ROWS; ++row)
      if (scalar[T * row + k]) add_digit(point, table.rows[row], scalar[T * row + k]);
  }
  fe y_minus_z;
  ref10::fe_sub(y_minus_z, point.Y, point.Z);
  return !ref10::fe_isnonzero(point.X) && !ref10::fe_isnonzero(y_minus_z) && ref10::fe_isnonzero(point.Z);
}

// [h](-A) + [S]B from the digits, on one thread: T steps of 128 additions,
// four doublings between steps.
template<unsigned T>
TC_FN void combine(ge_p3& p, const KeyTable<T>& table, const signed char* h, const signed char* s) {
  ref10::ge_p3_0(&p);
  for (int k = T - 1; k >= 0; --k) {
    if (k != int(T) - 1) doublings(p, 4);
    for (unsigned j = 0; j < KeyTable<T>::ROWS; ++j) {
      add_digit(p, table.rows[j], h[T*j + k]);
      add_digit(p, BASE_ROWS[T*j], s[T*j + k]);
    }
  }
}

// The digits of H(R, A, M) and of S live in the caller's scratch (the space
// of VerifyScratch::point, which only the TweetNaCl reference uses), not in
// arrays on the stack: with stack arrays, nvcc 12.9 at -O3 gave the digit
// array and an addition's temporary point the same stack slot inside the
// loop of `combine` (verify_prepared rejected every signature; the PTX shows
// the overlap). In the warp form one copy also serves all 32 lanes.
TC_FN signed char* digit_space(VerifyScratch& s) { return reinterpret_cast<signed char*>(s.point); }
static_assert(sizeof(VerifyScratch::point) >= 128, "room for two scalars' digits");

// The same decision as verify(key, ...) and verify_valid_key(key, ...), for a
// table prepare(key) built. A table built for another key is refused.
template<unsigned T>
static __device__ __noinline__ bool verify_prepared(const uint8_t* key, size_t key_len, const KeyTable<T>& table,
                                                    const uint8_t* message, size_t message_len,
                                                    const uint8_t* signature, size_t signature_len, VerifyScratch& s) {
  if (!matches(key, key_len, table) || malformed(key_len, signature, signature_len)) return false;
#if TC_CB_CHECK_BEFORE_MATCH
  challenge<true, true>(table.key, message, message_len, signature, s);
#else
  challenge(table.key, message, message_len, signature, s);
#endif
  signed char* h = digit_space(s);
  digits(s.digest, h); digits(signature + 32, h + 64);
  ge_p3 p; combine(p, table, h, h + 64);
  ref10::ge_p3_tobytes(s.encoded, &p);
  return crypto_verify_32(s.encoded, signature) == 0;
}

#if TC_ED25519_WIDE_BASE
// The scalar is canonical before this runs. The highest six-bit window
// starts at bit 252, so its signed recoding has no final carry.
template<unsigned T>
static __device__ __noinline__ bool verify_prepared_wide_base(
    const uint8_t* key, size_t key_len, const KeyTable<T>& table,
    const uint8_t* message, size_t message_len, const uint8_t* signature,
    size_t signature_len, VerifyScratch& s) {
  if (!matches(key, key_len, table) || malformed(key_len, signature, signature_len)) return false;
#if TC_CB_CHECK_BEFORE_MATCH
  challenge<true, true>(table.key, message, message_len, signature, s);
#else
  challenge(table.key, message, message_len, signature, s);
#endif
  signed char* h = digit_space(s);
  digits(s.digest, h);
  ge_p3 point;
  ref10::ge_p3_0(&point);
  for (int k = T - 1; k >= 0; --k) {
    if (k != int(T) - 1) doublings(point, 4);
    for (unsigned row = 0; row < KeyTable<T>::ROWS; ++row)
      add_digit(point, table.rows[row], h[T * row + k]);
  }
  const uint8_t* scalar = signature + 32;
  unsigned carry = 0;
  for (unsigned row = 0; row < 43; ++row) {
    const unsigned bit = 6 * row, byte = bit >> 3;
    unsigned bits = scalar[byte];
    if (byte < 31) bits |= unsigned(scalar[byte + 1]) << 8;
    const unsigned value = ((bits >> (bit & 7)) & 63u) + carry;
    carry = (value + 32u) >> 6;
    add_digit(point, WIDE_BASE_ROWS[row], int(value) - int(carry << 6));
  }
  ref10::ge_p3_tobytes(s.encoded, &point);
  return crypto_verify_32(s.encoded, signature) == 0;
}
#if TC_ED25519_RADIX_SEARCH
template<unsigned Bits, unsigned T, typename Table>
static __device__ __noinline__ bool verify_fixed_radix(
    const uint8_t* key, const KeyTable<T>& session, const uint8_t* message, size_t message_len,
    const uint8_t* signature, size_t signature_len, VerifyScratch& s, const Table& table,
    ref10::ge_p2* projection = nullptr) {
  if (!matches(key, 32, session) || malformed(32, signature, signature_len)) return false;
  // The same public SHA-512 and scalar reduction used by the joint verifier.
  challenge<true, true>(session.key, message, message_len, signature, s);
  signed char* h = digit_space(s);
  digits(s.digest, h);
  ge_p3 point;
  ref10::ge_p3_0(&point);
  for (int k=T-1; k>=0; --k) {
    if (k != int(T)-1) doublings(point,4);
    for (unsigned row=0; row<KeyTable<T>::ROWS; ++row)
      add_digit(point,session.rows[row],h[T*row+k]);
  }
  constexpr unsigned radix=1u<<Bits;
  unsigned carry=0;
  const uint8_t* scalar=signature+32;
  for (unsigned row=0; row<(256+Bits-1)/Bits; ++row) {
    const unsigned bit=Bits*row, byte=bit>>3;
    unsigned window=scalar[byte];
    if (byte<31) window|=unsigned(scalar[byte+1])<<8;
    if (byte<30) window|=unsigned(scalar[byte+2])<<16;
    const unsigned value=((window>>(bit&7)) & (radix-1))+carry;
    carry=(value+(radix>>1))>>Bits;
    add_digit(point,table[row],int(value)-int(carry<<Bits));
  }
  if (projection) {
    ref10::ge_p3_to_p2(projection, &point);
    return true;  // the caller still has to compare the encoded point
  }
  ref10::ge_p3_tobytes(s.encoded,&point);
  return crypto_verify_32(s.encoded,signature)==0;
}

// Tier-1 lazy verification directly from the decompressed -A point (160 B),
// without a precomputed KeyTable. Uses 4-bit signed windowing on -A and the
// shared radix-Bits basepoint table for [S]B.
template<unsigned Bits, typename Table>
static __device__ __noinline__ bool verify_fixed_radix_point(
    const uint8_t* key, const ge_p3& neg_point, const uint8_t* message, size_t message_len,
    const uint8_t* signature, size_t signature_len, VerifyScratch& s, const Table& table,
    ref10::ge_p2* projection = nullptr) {
  if (malformed(32, signature, signature_len)) return false;
  challenge<true, true>(key, message, message_len, signature, s);
#if TC_COMPACT_STACK
  signed char* h = s.radix.digits;
  auto& mult = s.radix.multiples;
  digits(s.digest, h);
#else
  signed char* h = digit_space(s);
  digits(s.digest, h);
  ge_cached mult[8];
#endif
  ge_p3 acc = neg_point;
  ref10::ge_p3_to_cached(&mult[0], &acc);
  for (unsigned m = 1; m < 8; ++m) {
    ge_p1p1 r;
    ref10::ge_add(&r, &acc, &mult[0]);
    ref10::ge_p1p1_to_p3(&acc, &r);
    ref10::ge_p3_to_cached(&mult[m], &acc);
  }
  ge_p3 point;
  ref10::ge_p3_0(&point);
  for (int k = 63; k >= 0; --k) {
    if (k != 63) doublings(point, 4);
    const int d = h[k];
    if (d > 0) {
      ge_p1p1 r; ref10::ge_add(&r, &point, &mult[d - 1]); ref10::ge_p1p1_to_p3(&point, &r);
    } else if (d < 0) {
      ge_p1p1 r; ref10::ge_sub(&r, &point, &mult[-d - 1]); ref10::ge_p1p1_to_p3(&point, &r);
    }
  }
  constexpr unsigned radix = 1u << Bits;
  unsigned carry = 0;
  const uint8_t* scalar = signature + 32;
  for (unsigned row = 0; row < (256 + Bits - 1) / Bits; ++row) {
    const unsigned bit = Bits * row, byte = bit >> 3;
    unsigned window = scalar[byte];
    if (byte < 31) window |= unsigned(scalar[byte + 1]) << 8;
    if (byte < 30) window |= unsigned(scalar[byte + 2]) << 16;
    const unsigned value = ((window >> (bit & 7)) & (radix - 1)) + carry;
    carry = (value + (radix >> 1)) >> Bits;
    add_digit(point, table[row], int(value) - int(carry << Bits));
  }
  if (projection) {
    ref10::ge_p3_to_p2(projection, &point);
    return true;
  }
  ref10::ge_p3_tobytes(s.encoded, &point);
  return crypto_verify_32(s.encoded, signature) == 0;
}

template<unsigned Bits, unsigned Arithmetic = 0, unsigned T, typename Table, class Workspace>
static __device__ __noinline__ bool verify_key_radix8(
    const uint8_t* key, const KeyTable<T>& session, const uint8_t* message, size_t message_len,
    const uint8_t* signature, size_t signature_len, Workspace& s, const Table& table, const ge_precomp* wide_key,
    ref10::ge_p2* projection = nullptr) {
  if (!matches(key, 32, session) || malformed(32, signature, signature_len)) return false;
  challenge<(Arithmetic != 0), (Arithmetic == 2)>(session.key, message, message_len, signature, s);
  ge_p3 point; ref10::ge_p3_0(&point);
  unsigned key_carry=0;
  for (unsigned row=0;row<32;++row) {
    const unsigned value=unsigned(s.digest[row])+key_carry;
    key_carry=(value+128u)>>8;
    add_digit(point,wide_key+128*row,int(value)-int(key_carry<<8));
  }
  constexpr unsigned radix=1u<<Bits;
  unsigned carry=0;
  const uint8_t* scalar=signature+32;
  for (unsigned row=0; row<(256+Bits-1)/Bits; ++row) {
    const unsigned bit=Bits*row, byte=bit>>3;
    unsigned window=scalar[byte];
    if (byte<31) window|=unsigned(scalar[byte+1])<<8;
    if (byte<30) window|=unsigned(scalar[byte+2])<<16;
    const unsigned value=((window>>(bit&7)) & (radix-1))+carry;
    carry=(value+(radix>>1))>>Bits;
    add_digit(point,table[row],int(value)-int(carry<<Bits));
  }
  if (projection) {
    ref10::ge_p3_to_p2(projection, &point);
    return true;  // the batch normalizer checks the canonical encoding
  }
  ref10::ge_p3_tobytes(s.encoded,&point);
  return crypto_verify_32(s.encoded,signature)==0;
}
#endif
#endif

// ---- One check across a warp ----------------------------------------------
TC_FN void shuffle(ge_p3& out, const ge_p3& in, unsigned lanes) {
  for (unsigned i = 0; i < 10; ++i) {
    out.X[i] = __shfl_xor_sync(0xffffffffu, in.X[i], lanes);
    out.Y[i] = __shfl_xor_sync(0xffffffffu, in.Y[i], lanes);
    out.Z[i] = __shfl_xor_sync(0xffffffffu, in.Z[i], lanes);
    out.T[i] = __shfl_xor_sync(0xffffffffu, in.T[i], lanes);
  }
}
TC_FN void choose(ge_p3& out, bool first, const ge_p3& a, const ge_p3& b) {
  for (unsigned i = 0; i < 10; ++i) {
    out.X[i] = first ? a.X[i] : b.X[i]; out.Y[i] = first ? a.Y[i] : b.Y[i];
    out.Z[i] = first ? a.Z[i] : b.Z[i]; out.T[i] = first ? a.T[i] : b.T[i];
  }
}
// The same sum as `combine`, by 32 lanes. The 128 terms (64 digits of h on
// rows of -A, 64 of S on rows of B) fall into T groups of 32/T lanes, one
// group per step k; each lane adds four terms. Each group sums its lanes in a
// butterfly (every lane ends with the group's sum Q_k), and the groups are
// then joined in pairs, Q_k + 16^g Q_{k+g}, until every lane holds
// sum_k 16^k Q_k. The latency is four additions, log2(32/T) + log2(T) = 5
// joins, and 4(T-1) doublings, where `combine` takes 128 additions and
// 4(T-1) doublings.
template<unsigned T>
TC_FN void combine_warp(ge_p3& p, const KeyTable<T>& table, const signed char* h, const signed char* s, unsigned lane) {
  constexpr unsigned G = 32 / T; // lanes per group
  static_assert(G >= 2, "a group needs two lanes for its rows");
  const unsigned k = lane / G, j = 2 * (lane % G);
  ref10::ge_p3_0(&p);
  add_digit(p, table.rows[j], h[T*j + k]);
  add_digit(p, BASE_ROWS[T*j], s[T*j + k]);
  add_digit(p, table.rows[j+1], h[T*(j+1) + k]);
  add_digit(p, BASE_ROWS[T*(j+1)], s[T*(j+1) + k]);
  for (unsigned offset = 1; offset < G; offset <<= 1) {
    ge_p3 other; shuffle(other, p, offset); add_point(p, other);
  }
  for (unsigned g = 1; g < T; g <<= 1) {
    ge_p3 other, high, low; shuffle(other, p, G * g);
    bool upper = k & g;
    choose(high, upper, p, other); choose(low, upper, other, p);
    doublings(high, 4 * g); add_point(high, low); p = high;
  }
}
// verify_prepared, by a whole warp: all 32 lanes call it together with the
// same arguments, and all return the same answer. `s` is one scratch for the
// whole warp, in global or shared memory: lane 0 hashes and writes the digits
// there, and every lane reads them.
template<unsigned T>
static __device__ __noinline__ bool verify_prepared_warp(const uint8_t* key, size_t key_len, const KeyTable<T>& table,
                                                         const uint8_t* message, size_t message_len,
                                                         const uint8_t* signature, size_t signature_len,
                                                         VerifyScratch& s) {
  if (!matches(key, key_len, table) || malformed(key_len, signature, signature_len)) return false;
  const unsigned lane = threadIdx.x & 31;
  signed char* h = digit_space(s);
  if (lane == 0) {
#if TC_CB_CHECK_BEFORE_MATCH
    challenge<true, true>(table.key, message, message_len, signature, s);
#else
    challenge(table.key, message, message_len, signature, s);
#endif
    digits(s.digest, h); digits(signature + 32, h + 64);
  }
  __syncwarp();
  ge_p3 p; combine_warp(p, table, h, h + 64, lane);
  __syncwarp(); // every lane has read its digits before the scratch is used again
  uint8_t encoded[32];
  ref10::ge_p3_tobytes(encoded, &p);
  return crypto_verify_32(encoded, signature) == 0;
}
} // namespace tc::crypto::ed25519::fast

#if TC_SIGN_JOB
namespace tc::crypto::ed25519::fast {
// ---- One signature across a warp ---------------------
// sign_expanded's signature, by 32 lanes: the same bytes. Its fixed-base multiplication
// R = r B is ref10's sum over 64 signed digits, sum_pos 16 sel(pos, e[2 pos + 1]) +
// sel(pos, e[2 pos]) on the rows base[pos] = 256^pos B; lane `pos` takes the two terms of row
// `pos` with ref10's own constant-time select (every entry read, the needed one kept by
// conditional moves; the row is the lane's, public), the lanes sum in a butterfly, and the odd
// sum is multiplied by 16. The same group element, so ge_p3_tobytes gives ref10's R. SHA-512 and
// the scalar arithmetic are sign_expanded's, on lane 0. All 32 lanes call it with the same
// arguments; `s` is one scratch for the warp (global memory), erased at the end.
struct WarpSignScratch {
  ExpandedScratch x;
  signed char e[64];
  uint8_t pad[64];
};
static __device__ __noinline__ void sign_expanded_warp(const uint8_t secret[64], const uint8_t public_key[32],
                                                      const uint8_t* message, size_t message_len,
                                                      uint8_t signature[64], WarpSignScratch& s) {
  const unsigned lane = threadIdx.x & 31;
  if (!lane) {
    hash_init(s.x.hash); hash_absorb(s.x.hash, secret + 32, 32);
    hash_absorb(s.x.hash, message, message_len); hash_finish(s.x.hash, s.x.nonce);
    reduce(s.x.nonce);  // r < L < 2^253, as ge_scalarmult_base requires
    digits(s.x.nonce, s.e);  // ref10's recoding (ge_scalarmult_base's)
  }
  __syncwarp();
  ge_p3 odd, even; ge_precomp t; ge_p1p1 r;
  ref10::ge_p3_0(&odd); ref10::select(&t, lane, s.e[2*lane + 1]); ref10::ge_madd(&r, &odd, &t); ref10::ge_p1p1_to_p3(&odd, &r);
  ref10::ge_p3_0(&even); ref10::select(&t, lane, s.e[2*lane]); ref10::ge_madd(&r, &even, &t); ref10::ge_p1p1_to_p3(&even, &r);
  for (unsigned offset = 1; offset < 32; offset <<= 1) {
    ge_p3 other;
    shuffle(other, odd, offset); add_point(odd, other);
    shuffle(other, even, offset); add_point(even, other);
  }
  doublings(odd, 4); add_point(odd, even);
  if (!lane) {
    ref10::ge_p3_tobytes(signature, &odd);
    hash_init(s.x.hash); hash_absorb(s.x.hash, signature, 32); hash_absorb(s.x.hash, public_key, 32);
    hash_absorb(s.x.hash, message, message_len); hash_finish(s.x.hash, s.x.challenge);
    reduce(s.x.challenge);
    for (unsigned i = 0; i < 64; ++i) s.x.product[i] = i < 32 ? s.x.nonce[i] : 0;
    for (unsigned i = 0; i < 32; ++i)
      for (unsigned j = 0; j < 32; ++j) s.x.product[i+j] += s.x.challenge[i] * (i64)secret[j];
    modL(signature + 32, s.x.product);
    erase(&s, sizeof(s));
  }
  // every lane's partial sums are of the nonce: cleared
  erase(&odd, sizeof(odd)); erase(&even, sizeof(even)); erase(&t, sizeof(t));
  __syncwarp();
}
} // namespace tc::crypto::ed25519::fast
#endif
