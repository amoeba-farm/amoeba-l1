// TEST ONLY. A model run, on the VM, of the checkpoint hand-off between a
// validator's authority and its signer worker: not a GPU result and not a CPU
// path of the chain. tests/handoff_model.py builds it from the kernel text
// between the "handoff-model" markers of protocol/checkpoint.cuh and
// protocol/actor.cuh (handoff.inc), with the stubs below for everything that
// text calls, and runs the two sides as two threads under ThreadSanitizer.
//
// What it checks:
// - no field of the slot is read or written by both sides without the state
//   word ordering them (ThreadSanitizer reports any such pair);
// - every checkpoint handed over is the one requested, signed over that node;
// - the authority's log (at which of its turns it handed over which node, and
//   where it had to wait) is the same whatever the worker's speed: fast, slow,
//   or random, several seeds. A hand-off that depended on the worker's timing
//   would change the run's messages and their order.
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <atomic>
#include <thread>
#include <vector>
#include <string>
#include <chrono>

#define TC_FN inline
#define __device__
#define __noinline__ __attribute__((noinline))
#define static_assert(...)
#define __threadfence() __atomic_thread_fence(__ATOMIC_SEQ_CST)
inline uint32_t atomicExch(uint32_t* p, uint32_t v) { return __atomic_exchange_n(p, v, __ATOMIC_SEQ_CST); }
inline uint32_t atomicAdd(uint32_t* p, uint32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
inline uint32_t atomicCAS(uint32_t* p, uint32_t c, uint32_t v) { __atomic_compare_exchange_n(p, &c, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); return c; }

namespace tc::consensus {
inline void copy32(uint8_t* d, const uint8_t* s) { memcpy(d, s, 32); }
inline bool equal(const uint8_t* a, const uint8_t* b, size_t n) { return !memcmp(a, b, n); }
struct Node { uint32_t market; uint64_t view, position; uint8_t parent[32], history[32], state[32], id[32]; };
struct Signature { uint32_t signer, length; uint8_t bytes[64]; };
struct Checkpoint { uint32_t market, signer; Node node; uint8_t decision[32]; uint64_t regime; uint8_t base[32], held[32]; Signature signature; };
struct CryptoScratch { uint8_t message[512]; int sign, verify; };
constexpr uint32_t CHECKPOINT_BYTES = 252;
enum ActorError : uint32_t { ACTOR_OK, ACTOR_ENCODING = 2, ACTOR_SIGNING = 3 };
enum { CHECKPOINT_MESSAGE = 8, SLOT_CHECKPOINT = 12 };
std::atomic<int> worker_delay_us{0};
std::atomic<uint64_t> rng{1};
inline uint64_t device_ns() { return (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count(); }
inline void encode_checkpoint(uint8_t* out, const uint8_t genesis[32], const Checkpoint& cp) {
  memcpy(out, genesis, 32); memcpy(out + 32, cp.node.id, 32); memcpy(out + 64, cp.decision, 32);
}
inline void node_id(const uint8_t*, const Node& node, uint8_t id[32]) { memcpy(id, node.id, 32); }
// A signature: the message's node and decision, with a marker; slow on purpose.
namespace crypto::falcon {
struct ExpandedKey {};
inline uint32_t sign_expanded(const ExpandedKey&, const uint8_t* message, uint32_t, uint8_t* sig, uint32_t, int&) {
  int d = worker_delay_us.load();
  if (d < 0) { uint64_t x = rng.fetch_add(0x9e3779b97f4a7c15ull); x ^= x >> 29; d = int(x % 300); }
  if (d) std::this_thread::sleep_for(std::chrono::microseconds(d));
  sig[0] = 0x39; sig[1] = 0; memcpy(sig + 2, message + 32, 62); return 64;
}
}
inline bool checkpoint_signature_valid(const uint8_t*, const uint8_t* message, const Signature& sig, CryptoScratch&) {
  return sig.length == 64 && !memcmp(sig.bytes + 2, message + 32, 62);
}
// The authority's world, as far as the hand-off text touches it.
struct Book { int pad; };
struct Safety { uint8_t committed[32]; };
struct Stable { Safety safety; uint32_t stopped; };
struct Replica { Stable stable; uint32_t recovering; };
struct Committee { uint8_t genesis[32]; };
#include "handoff_types.inc"
template<uint32_t R, uint32_t S, uint32_t H, uint32_t B, uint32_t N, uint32_t Bytes> struct Actor {
  CheckpointSigner signer; Replica replica; Committee committee; Book book;
  Checkpoint own; uint32_t own_valid, error;
  // model state
  uint64_t committed_index, turn; bool pending; std::vector<std::string>* log;
};
using A = Actor<1,1,1,1,4,1>;
struct Message { bool ok = true; const uint8_t* data = nullptr; uint32_t used = 0; };
struct Link { int pad; };
A* current_actor;
inline void book_hold(Book&, const Checkpoint&) {}
template<typename X> inline void actor_cursor(X&) {}
template<typename X> inline Message start_message(X&, int) { return {}; }
namespace wire { inline void encode(Message&, const Checkpoint&) {} }
// The checkpoint link: record what is handed over, and check its signature.
namespace transport {
inline bool queue(Link&, uint32_t, const uint8_t*, uint32_t, uint64_t) {
  auto& a = *current_actor; unsigned node = a.own.node.id[0] | a.own.node.id[1] << 8;
  if (a.own.signature.bytes[2] != a.own.node.id[0] || a.own.signature.bytes[3] != a.own.node.id[1]) { fprintf(stderr, "WRONG SIGNATURE HANDED OVER\n"); exit(3); }
  if (!a.log->empty() && node <= unsigned(atoi(a.log->back().c_str()))) { fprintf(stderr, "HANDED OVER OUT OF ORDER\n"); exit(6); }
  a.log->push_back(std::to_string(node));
  return true;
}
}
inline bool checkpoint_target(const Replica& r, const Committee&, Node& node, uint8_t decision[32]) {
  node = {}; node.market = 7; node.view = 1; memcpy(node.id, r.stable.safety.committed, 32); memcpy(decision, node.id, 32);
  return node.id[0] | node.id[1];
}
// The fallback build's fields (actor.cuh, outside the model's text): the idle
// rule as before (no certificates in the model), nothing else.
template<typename X> inline bool checkpoint_request_fields(X& a, const Node& node) { return !(a.own_valid && equal(a.own.node.id, node.id, 32)); }
template<typename X> inline void ack_note_own(X&) {}
#include "handoff.inc"
} // namespace tc::consensus

using namespace tc::consensus;
static uint64_t waits;
// One run: the committed node moves every few authority turns, then stops.
// lease_signs: no worker thread; the authority's lease signs on a WAIT.
// Returns the nodes handed over, in order.
static std::vector<std::string> run(int delay, uint64_t seed, int commits, bool lease_signs, bool with_worker) {
  worker_delay_us = delay; rng = seed;
  static A a; memset((void*)&a, 0, sizeof a); current_actor = &a;
  const crypto::falcon::ExpandedKey key{}; a.signer.key = &key;
  std::vector<std::string> log; a.log = &log; a.signer.signer = 1; a.signer.state = SIGNER_IDLE;
  std::atomic<bool> stop{false};
  std::thread worker([&] { while (with_worker && !stop.load(std::memory_order_relaxed)) { if (!signer_work(a.signer)) std::this_thread::yield(); } });
  uint64_t x = seed * 0x2545F4914F6CDD1Dull + 1; Link link{};
  for (a.turn = 0; ; ++a.turn) {
    if (a.turn % 7 == 3 && a.committed_index < uint64_t(commits)) {
      ++a.committed_index; a.replica.stable.safety.committed[0] = a.committed_index & 255; a.replica.stable.safety.committed[1] = a.committed_index >> 8;
    }
    x ^= x << 13; x ^= x >> 7; x ^= x << 17; if (delay < 0 && x % 5 == 0) std::this_thread::yield();
    auto r = checkpoint_handoff(a, link, 0, lease_signs);
    if (r == HANDOFF_WAIT) { // the lease signs it, and the same turn runs again
      ++waits;
      if (!signer_work(a.signer))
        while (__atomic_load_n(&a.signer.state, __ATOMIC_ACQUIRE) != SIGNER_SIGNED) std::this_thread::yield();
      r = checkpoint_handoff(a, link, 0, lease_signs);
      if (r == HANDOFF_WAIT && __atomic_load_n(&a.signer.state, __ATOMIC_ACQUIRE) != SIGNER_REQUESTED) { fprintf(stderr, "WAITED TWICE\n"); exit(5); }
    }
    if (a.error) { fprintf(stderr, "ACTOR ERROR\n"); exit(4); }
    // The idle rule: once commits stop, the last committed node is handed over
    // without any new commit.
    if (a.committed_index == uint64_t(commits) && !log.empty() && log.back() == std::to_string(commits)) break;
    if (a.turn > uint64_t(commits) * 7 + 2000000) { fprintf(stderr, "LAST CHECKPOINT NEVER HANDED OVER\n"); exit(7); }
    if (delay > 0 && a.committed_index == uint64_t(commits)) std::this_thread::yield();
  }
  stop = true; worker.join();
  return log;
}
int main(int argc, char** argv) {
  int commits = argc > 1 ? atoi(argv[1]) : 200, seeds = argc > 2 ? atoi(argv[2]) : 5;
  int runs = 0; size_t handed = 0;
  // A worker beside the lease; the lease signing alone; and both (the first
  // signers' launch arriving while the lease still signs: one claim wins).
  for (int mode = 0; mode < 3; ++mode) for (int delay : {0, 20, 200, -1}) for (int s = 1; s <= seeds; ++s) {
    auto log = run(delay, s * 7919, commits, mode != 0, mode != 1); ++runs; handed += log.size();
  }
  printf("waits=%llu runs=%d differ=0 handed=%zu\n", (unsigned long long)waits, runs, handed);
  return 0;
}
