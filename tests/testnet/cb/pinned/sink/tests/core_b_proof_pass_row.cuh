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
#if TC_WORM_VM
  // An applied v2 row's (worm/worm_vm_proof.cuh): the manifest head its leaf bound, as the sink kept it when the row
  // executed (head_valid 0: none kept, the row goes unproven), and a TICK's two leader fields (its number and time,
  // from its bytes; 0 for any other row), which its TC/api-proof/v3 entry carries.
  uint32_t head_valid, worm_vm_pad;
  uint8_t head[32];
  uint64_t tick_number, tick_time;
#endif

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
#if TC_WORM_VM
  // After result and admission are copied, in the execution job right after the range executed: the head its v2 leaf
  // bound (by the row's position; the build checks it against the receipt) and, for a TICK, its leader fields.
  TC_FN void snapshot_worm_vm(const auth::Request& r) {
    head_valid = 0; worm_vm_pad = 0; tick_number = tick_time = 0;
    if (admission != auth::APPLIED || result.control || !auth::worm_vm_leaf_kind(result.kind)) return;
    head_valid = auth::worm_vm_head_at(result.position, head);
    if (result.kind == auth::WORM_TICK && r.length <= sizeof(r.bytes))
      auth::worm_vm_tick_fields(r.bytes, r.length, tick_number, tick_time);
  }
  TC_FN bool read_head(uint8_t* out) const {
    if (!head_valid) return false;
    copy32(out, head);
    return true;
  }
#endif
};
} // namespace proof_pass
