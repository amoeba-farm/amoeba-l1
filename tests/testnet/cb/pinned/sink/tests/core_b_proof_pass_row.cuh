#pragma once
// H("amoeba/tensor/request/v1" || header || body): the request id the engine binds (auth.cuh apply_with).
static __device__ __noinline__ bool proof_request_id(const auth::Request& r, uint8_t* out) {
  if (r.length<auth::HEADER_BYTES) return false;
  const uint32_t body=auth::read32(r.bytes+96);
  if (body>r.length-auth::HEADER_BYTES) return false;
  const char domain[32]="amoeba/tensor/request/v1";
  Sha256 h; sha_init(&h); sha_update(&h,domain,32); sha_update(&h,r.bytes,auth::HEADER_BYTES+body); sha_final(&h,out);
  return true;
}

namespace proof_pass {
struct alignas(8) Row {
  auth::Result result;
  uint64_t number, client;
  uint32_t admission, slot, fill_at, fill_n, id_valid;
  uint8_t request_id[32];

  template<class State> TC_FN void snapshot_id(const auth::Request& r, const State& committed) {
    // Trade and cancel share TRADE. Admission already bound their exact signed
    // bytes in the published receipt, indexed by executed position (refusals
    // and controls make workload.requests' dense trade index differ from i).
    id_valid = 0;
    if (admission != auth::APPLIED || r.length < auth::HEADER_BYTES || r.length > sizeof(r.bytes)) return;
    const uint32_t body = auth::read32(r.bytes + 96);
    if (body > r.length - auth::HEADER_BYTES || body > auth::MAX_SIGNED_BYTES - auth::HEADER_BYTES) return;
    const auto* receipt = result.kind == auth::TRADE && auth::read32(r.bytes + 64) == auth::TRADE
        ? auth::receipt_at(committed, result.position) : nullptr;
    if (receipt) {
      copy32(request_id, receipt->request);
      id_valid = 1;
    } else id_valid = proof_request_id(r, request_id);
  }
  TC_FN bool read_id(uint8_t* out) const {
    if (!id_valid) return false;
    copy32(out, request_id);
    return true;
  }
};
} // namespace proof_pass
