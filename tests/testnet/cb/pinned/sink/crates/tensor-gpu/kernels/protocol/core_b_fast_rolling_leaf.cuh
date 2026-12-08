#pragma once

// Device words contain the SHA input bytes in little-endian memory order.
// sha_block decodes each compression word in standard big-endian SHA order.
static __device__ __noinline__ void final_words(Sha256& state, const uint32_t block[16],
                                                uint8_t out[32]) {
  sha_block(&state, reinterpret_cast<const uint8_t*>(block));
  #pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const auto word = state.h[i];
    out[4 * i] = uint8_t(word >> 24);
    out[4 * i + 1] = uint8_t(word >> 16);
    out[4 * i + 2] = uint8_t(word >> 8);
    out[4 * i + 3] = uint8_t(word);
  }
}

static __device__ __noinline__ void fixed_trade_frame(const uint8_t* bytes, uint8_t frame[32]) {
  Sha256 h;
  sha_init(&h);
  sha_block(&h, bytes);
  sha_block(&h, bytes + 64);
  sha_block(&h, bytes + 128);
  uint32_t final[16] = {};
  #pragma unroll
  for (uint32_t i = 0; i < 10; ++i) final[i] = auth::read32(bytes + 192 + 4 * i);
  final[10] = uint32_t(bytes[232]) | (uint32_t(bytes[233]) << 8) | (0x80u << 16);
  final[15] = 0x50070000;  // 234 * 8 = 0x0750 bits.
  final_words(h, final, frame);
}

static __device__ __noinline__ void fixed_rolling_leaf(uint64_t position, uint32_t admission,
    const uint8_t frame[32], const uint8_t* receipt, uint8_t out[32]) {
  constexpr uint8_t domain[32] = "amoeba/tensor/rolling-leaf/v1";
  Sha256 h;
  sha_init(&h);
  uint32_t words[16];
  #pragma unroll
  for (uint32_t i = 0; i < 8; ++i) words[i] = auth::read32(domain + 4 * i);
  words[8] = uint32_t(position);
  words[9] = uint32_t(position >> 32);
  words[10] = admission;
  #pragma unroll
  for (uint32_t i = 0; i < 5; ++i) words[11 + i] = auth::read32(frame + 4 * i);
  sha_block(&h, reinterpret_cast<const uint8_t*>(words));
  #pragma unroll
  for (uint32_t i = 0; i < 3; ++i) words[i] = auth::read32(frame + 20 + 4 * i);
  #pragma unroll
  for (uint32_t i = 0; i < 8; ++i) words[3 + i] = receipt ? auth::read32(receipt + 4 * i) : 0;
  words[11] = 0x80;
  words[12] = words[13] = words[14] = 0;
  words[15] = 0x60030000;  // 108 * 8 = 0x0360 bits.
  final_words(h, words, out);
}
