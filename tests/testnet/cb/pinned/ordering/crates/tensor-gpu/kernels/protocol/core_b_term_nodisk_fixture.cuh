// TC_TERM_NODISK.
// Included inside stream_fixture after the funded fixture, only when TC_TERM_NODISK is set. What it adds:
// the build's mode for the driver, and, in TEST builds only (TC_TERM_TEST_BUILD), a committee roster
// override for the kill tests and the in-process "restart with an older lock" of the hazard test.
// Nothing here decides a vote, a quorum, a lock or a certificate in a non-TEST build.
#pragma once
#ifndef TC_TEST_TERM_AMNESIA
#define TC_TEST_TERM_AMNESIA 0
#endif
#if TC_TEST_TERM_AMNESIA && !TC_TERM_TEST_BUILD
#error "TC_TEST_TERM_AMNESIA is a deliberately broken TEST build (TC_TERM_TEST_BUILD=1)"
#endif

// [0] 1: TC_TERM_NODISK; [1] the fast key comes from the key file (TEST); [2] TEST build; [3] the grant's
// encoded size; [4] the amnesia test is compiled in; [5] the fast key is derived from the issued Falcon secret
// (TC_TERM_NODISK_ISSUED_KEY: the production key holders).
extern "C" __global__ void tc_term_nodisk_mode(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=1; out[1]=TC_TEST_TERM_REFERENCE_KEY; out[2]=TC_TERM_TEST_BUILD; out[3]=HOT_GRANT_BYTES;
  out[4]=TC_TEST_TERM_AMNESIA; out[5]=TC_TERM_NODISK_ISSUED_KEY;
}

namespace nodisk_test {
// Leader, per signer: shares retained, shares whose signature failed (the signer's key is not the one in
// force), shares verified but not retained (older or repeated tips). Counters only.
__device__ unsigned long long retained[N], bad_signature[N], not_retained[N];
__device__ uint64_t last_retained_at[N];
TC_FN void note_share(uint32_t signer, bool verified, bool kept) {
  if (signer >= N) return;
  if (kept) { ++retained[signer]; last_retained_at[signer]=now_ns(); }
  else if (!verified) ++bad_signature[signer];
  else ++not_retained[signer];
}
extern "C" __global__ void tc_term_nodisk_share_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  for (uint32_t i=0;i<N;++i) {
    out[i]=retained[i]; out[N+i]=bad_signature[i]; out[2*N+i]=not_retained[i]; out[3*N+i]=last_retained_at[i];
  }
}

#if TC_TERM_TEST_BUILD
// TEST: the committee's weights for this run, in place of the genesis description's (the real committee
// stays the genesis's). Before anything is signed or counted. out: the byte
// offsets the driver needs to make the same change in the execution module's copy of the committee
// (pinned/sink is not edited: its committee is a module global of the same layout).
extern "C" __global__ void tc_term_nodisk_test_roster(const uint64_t* weights, uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=0;
  if (!hosted_mask || live.count || live.published) return;
  uint64_t total=0;
  for (uint32_t i=0;i<N;++i) { if (!weights[i] || weights[i]>1000000) return; total+=weights[i]; }
  for (uint32_t i=0;i<N;++i) members.weights[i]=weights[i];
  members.total=total; members.quorum=total-(total-1)/3;
  out[0]=1; out[1]=offsetof(Committee<N>,weights); out[2]=offsetof(Committee<N>,total);
  out[3]=offsetof(Committee<N>,quorum); out[4]=sizeof(Committee<N>); out[5]=members.quorum;
}
#endif

#if TC_TEST_TERM_AMNESIA
// TEST, deliberately broken: the hazard of section 14(a). Once this validator's lock reaches `at_range`, it
// "restarts" in place with the vote state a background writer that had not yet recorded its lock would hold:
// no lock, prepared at the lowest body it still holds. Its journal cursor continues, so the regression is in
// the one vote file (the end-of-run replay refuses it). fresh=0 keeps the key (what a key file gives a
// restarted process); fresh=1 replaces it with one from the host's random seed (what a memory-only key gives:
// the old one is gone), so the others' signature check refuses everything it signs from then on.
__device__ uint32_t armed, fired, fresh_key, at_range;
__device__ uint8_t seed[32];
__device__ uint64_t fired_at, lost_locked, lost_prepared, restored_prepared, first_prepare_after, first_lock_after;
extern "C" __global__ void tc_term_nodisk_test_amnesia_arm(uint32_t range, uint32_t fresh, uint8_t* host_seed,
                                                           uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=0;
  if (live.who>=N || !range || range>=live.count || armed || fresh>1) return;
  at_range=range; fresh_key=fresh;
  for (uint32_t i=0;i<32;++i) { seed[i]=host_seed[i]; host_seed[i]=0; }
  armed=1; out[0]=1;
}
TC_FN void amnesia() {  // owner thread 0, start of a turn
  auto& e=endpoints[live.who];
  auto& v=e.wal.stable.votes;
  if (!fired) {
    if (e.wal.log.pending || held_prepare_ack.sequence) return;
    const uint32_t locked=height(v.locked);
    if (locked>live.count || locked<at_range || live.released>=live.verified_prepare || live.released>=live.count) return;
    lost_locked=locked; lost_prepared=height(v.prepared);
    v.locked=e.base;
    v.prepared=live.released ? live.anchors[live.released] : e.base;
    e.wal.stable.lock_prepare.votes.signers=0; e.wal.stable.lock_prepare.count=0;
    restored_prepared=live.released;
    live.pending_prepare_width=0;
    // A restarted process also starts without the card's per-range "PREPARE signed" stamps, which
    // prepare_after_archive keeps in memory (a second PREPARE for a range is refused, error 25).
    for (uint32_t k=live.released;k<live.count;++k) funded::state.signed_prepare_at[k]=0;
    if (fresh_key) {
      crypto::ed25519::keypair(seed, keys[live.who].secret, keys[live.who].public_key, funded::hot.expanded);
      crypto::ed25519::erase(&funded::hot.expanded, sizeof(funded::hot.expanded));
    }
    crypto::ed25519::erase(seed,32);
    fired=1; fired_at=now_ns();
    return;
  }
  const uint32_t prepared=height(v.prepared), locked=height(v.locked);
  if (!first_prepare_after && prepared<=live.count && prepared>restored_prepared) first_prepare_after=prepared;
  if (!first_lock_after && locked<=live.count && locked) first_lock_after=locked;
}
extern "C" __global__ void tc_term_nodisk_test_amnesia_stats(uint64_t* out) {
  if (blockIdx.x || threadIdx.x) return;
  out[0]=armed; out[1]=fired; out[2]=fresh_key; out[3]=at_range; out[4]=fired_at; out[5]=lost_locked;
  out[6]=lost_prepared; out[7]=restored_prepared; out[8]=first_prepare_after; out[9]=first_lock_after;
}
#else
constexpr uint32_t armed=0;
TC_FN void amnesia() {}
#endif
}  // namespace nodisk_test
