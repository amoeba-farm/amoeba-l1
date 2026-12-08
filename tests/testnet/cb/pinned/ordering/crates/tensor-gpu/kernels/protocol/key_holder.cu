// A validator's key holder on its card (pinned/bundle/driver/validator_keys.py --card).
// The holder keeps the validator's Falcon private key in this card's memory, in a CUDA context that outlives every
// term, and makes each term's hot-key grant here: the hot key is derived on the card (hot_key.cuh hot_derive, as the
// ordering module derives it at the term's start) and only its public half and the Falcon signature over the grant
// statement leave. The host never computes a hot key. Built beside the ordering module (pinned/build.sh):
//   nvcc -cubin -std=c++17 -O3 -arch=sm_86 protocol/key_holder.cu   (from kernels/)
#include "hot_key.cuh"
#include "../crypto/slh_dsa_sign.cuh"
using namespace tc;
using namespace tc::consensus;

namespace key_holder {
__device__ crypto::falcon::SignScratch sign_scratch;
__device__ crypto::falcon::VerifyScratch verify_scratch;
__device__ HotScratch hot_scratch;
__device__ HotKey hot_key;
__device__ uint8_t grant_statement[HOT_STATEMENT_BYTES];
} // namespace key_holder

// out (bytes): [status u32 (0 granted), hot public key (32), signature length u32, signature (713, zero-padded)].
// Refused (status 1) unless `falcon_private` signs a grant `falcon_public` verifies.
extern "C" __global__ void tc_key_holder_grant(const uint8_t* falcon_private, const uint8_t* falcon_public,
                                               const uint8_t* configuration, uint32_t identity, uint64_t purposes,
                                               uint8_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  auth::write32(out, 1);
  for (uint32_t i = 0; i < 32 + 4 + crypto::falcon::SIGNATURE_MAX_BYTES; ++i) out[4 + i] = 0;
  if (!falcon_private || !falcon_public || !configuration || !purposes) return;
  uint8_t config[32];
  copy32(config, configuration);
  hot_derive(falcon_private, config, identity, key_holder::hot_key, key_holder::hot_scratch);
  hot_statement(config, identity, key_holder::hot_key.public_key, purposes, key_holder::grant_statement);
  uint8_t* signature = out + 40;
  const size_t length = crypto::falcon::sign(falcon_private, crypto::falcon::PRIVATE_BYTES, key_holder::grant_statement,
                                             HOT_STATEMENT_BYTES, signature, crypto::falcon::SIGNATURE_MAX_BYTES,
                                             key_holder::sign_scratch);
  const bool ok = length && crypto::falcon::verify(falcon_public, crypto::falcon::PUBLIC_BYTES, key_holder::grant_statement,
                                                   HOT_STATEMENT_BYTES, signature, length,
                                                   key_holder::verify_scratch);
  for (uint32_t i = 0; i < 32; ++i) out[4 + i] = ok ? key_holder::hot_key.public_key[i] : 0;
  crypto::ed25519::erase(&key_holder::hot_key, sizeof(key_holder::hot_key));
  crypto::ed25519::erase(&key_holder::sign_scratch, sizeof(key_holder::sign_scratch));
  if (!ok) {
    for (uint32_t i = 0; i < crypto::falcon::SIGNATURE_MAX_BYTES; ++i) signature[i] = 0;
    return;
  }
  auth::write32(out + 36, uint32_t(length));
  auth::write32(out, 0);
}

// ---- The validator's SLH-DSA identity key -------------------------------
// Made here from 48 seed bytes the holder drew from getrandom() and wrote to `seed` (erased here, as its host pages
// were): the 64-byte secret stays in `secret` on this card for the holder's life; only the public key leaves. One block
// of SLH_THREADS threads; `scratch` crypto::slh_dsa::SIGN_SCRATCH_BYTES of card memory.
constexpr uint32_t SLH_THREADS = 256;   // ~160 registers a thread: 256 x 160 fits a block's 64K (512 would not launch)
// The only messages the identity key signs: term-end statements (core_b_live_sink.cu term_end::message), 232 bytes
// that begin with this domain, under the context "amoeba-l1 validator" (pure SLH-DSA).
constexpr uint32_t TERM_END_BYTES = 232;
TC_CONST uint8_t TERM_END_DOMAIN[32] = "amoeba/tensor/term-end/v1";
TC_CONST uint8_t VALIDATOR_CONTEXT[19] = {'a','m','o','e','b','a','-','l','1',' ','v','a','l','i','d','a','t','o','r'};

// out: [status u32 (0 made), public key 32].
extern "C" __global__ void __launch_bounds__(SLH_THREADS) tc_key_holder_slh_keygen(uint8_t* seed, uint8_t* secret, uint8_t* scratch, uint8_t* out) {
  if (blockIdx.x) return;
  __shared__ uint8_t pk[crypto::slh_dsa::PUBLIC_BYTES];
  if (threadIdx.x == 0) auth::write32(out, 1);
  crypto::slh_dsa::keygen(seed, secret, pk, scratch, threadIdx.x, blockDim.x);
  if (threadIdx.x == 0) {
    crypto::ed25519::erase(seed, crypto::slh_dsa::SEED_BYTES);
    for (uint32_t i = 0; i < crypto::slh_dsa::PUBLIC_BYTES; ++i) out[4 + i] = pk[i];
    auth::write32(out, 0);
  }
}

// out: [status u32 (0 signed), signature SIGNATURE_BYTES]. Refused (status 1) for anything but a term-end message, and
// (status 2) if the signature does not verify under the key's own public half.
extern "C" __global__ void __launch_bounds__(SLH_THREADS) tc_key_holder_slh_sign(const uint8_t* secret, const uint8_t* message, uint32_t length,
                                                  uint8_t* scratch, uint8_t* out) {
  if (blockIdx.x) return;
  __shared__ uint32_t refused;
  if (threadIdx.x == 0) {
    refused = length != TERM_END_BYTES || !message || !equal(message, TERM_END_DOMAIN, 32);
    auth::write32(out, 1);
  }
  __syncthreads();
  if (refused) return;
  crypto::slh_dsa::sign(secret, VALIDATOR_CONTEXT, sizeof(VALIDATOR_CONTEXT), message, length, out + 4, scratch,
                        threadIdx.x, blockDim.x);
  if (threadIdx.x == 0) {
    const bool ok = crypto::slh_dsa::verify(secret + 2 * crypto::slh_dsa::N, message, length, VALIDATOR_CONTEXT,
                                            sizeof(VALIDATOR_CONTEXT), out + 4, crypto::slh_dsa::SIGNATURE_BYTES);
    auth::write32(out, ok ? 0 : 2);
  }
}
