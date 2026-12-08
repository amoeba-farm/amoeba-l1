// Included inside coreb. A bounded, GPU-local memo of the Ed25519 verifier.
// The producer owns a slot until READY. Execution takes an exclusive lease
// for its entire job. Failure to acquire a matching range is an ordinary miss.
#if TC_CB_EXEC_AHEAD_AUTH
#if !TC_VERIFY_ONCE
#error "lookahead verification uses the verify-once exact signature identity"
#endif
namespace ahead_auth {
constexpr uint32_t SLOTS = 2;
enum Phase : uint32_t { EMPTY, WRITING, READY, READING };
struct Fact {
  uint8_t digest[32];     // key, signed bytes, signature and their lengths
  uint32_t answer;        // 0 unavailable, 1 invalid, 2 valid
};
struct Range {
  uint32_t phase, count;
  uint64_t begin;
  Fact facts[TC_HISTORY];
};
__device__ Range ranges[SLOTS];
__device__ uint32_t leased = SLOTS;
__device__ unsigned long long hits, invalid_hits;
TC_FN void acquire(uint64_t begin, uint32_t count) {
  leased = SLOTS;
  for (uint32_t i = 0; i < SLOTS; ++i) {
    auto& row = ranges[i];
    if (atomicCAS(&row.phase, READY, READING) != READY) continue;
    __threadfence();
    if (row.begin == begin && row.count == count) { leased = i; return; }
    __threadfence(); atomicExch(&row.phase, READY);
  }
}
TC_FN void release() {
  if (leased == SLOTS) return;
  __threadfence(); atomicExch(&ranges[leased].phase, READY); leased = SLOTS;
}
TC_FN uint32_t answer(uint64_t position, const uint8_t digest[32]) {
  if (leased == SLOTS) return 0;
  const auto& row = ranges[leased];
  if (position < row.begin || position - row.begin >= row.count) return 0;
  const auto& fact = row.facts[position - row.begin];
  if (!fact.answer || !equal(fact.digest, digest, 32)) return 0;
  atomicAdd(&hits, 1ull);
  if (fact.answer == 1) atomicAdd(&invalid_hits, 1ull);
  return fact.answer;
}
// The key and table are copied from an actually admitted session, or absent.
// Nonce, revocation, retries, and all market state remain with ordered apply.
TC_FN void verify(Fact& result, const uint8_t* bytes, uint32_t length,
                  const auth::Session* sessions, uint32_t count, crypto::ed25519::VerifyScratch& scratch) {
  result.answer = 0;
  auth::Parsed parsed;
  if (!auth::parse(bytes, length, parsed) || parsed.kind != auth::TRADE) return;
  uint32_t index = count;
  for (uint32_t i = 0; i < count; ++i) {
    if (sessions[i].account == parsed.account && sessions[i].id == parsed.session) { index = i; break; }
  }
  if (index == count) return;
  // Real orders interleave different sessions in a warp. After the lookup
  // every matching lane enters the expensive verifier at the same instruction.
  const auto& session = sessions[index];
  // An Ed25519 memo: a Falcon session's request (auth.cuh session_falcon) or a signature that is not 64 bytes gets no
  // answer (0, unavailable); ordered admission checks it by its session's scheme.
  if (!auth::session_ed25519(session) || parsed.signature_len != 64) return;
  parallel::vonce_digest(session.key, 32, bytes, parsed.signed_len, parsed.signature, parsed.signature_len, result.digest);
  const bool valid = crypto::ed25519::fast::verify_prepared<auth::SESSION_TABLE>(
      session.key, 32, session.table, bytes, parsed.signed_len, parsed.signature, parsed.signature_len, scratch);
  result.answer = valid ? 2 : 1;
}
} // namespace ahead_auth
#endif
