#pragma once
#include "replica.cuh"

namespace tc::consensus {
// TENTATIVE_MESSAGE (one receipt a message) is no longer taken in; a window's
// receipts travel as one TENTATIVE_WINDOW_MESSAGE (docs/receipts.md).
// Since the merge with the catch-up messages (13 November) its kind is 12, after
// them (it was 9 in the receipt-flow work alone).
enum MessageKind : uint32_t { REQUEST = 1, VOTE_MESSAGE, NEW_VIEW_MESSAGE, COMMAND_MESSAGE, FETCH_HISTORY, FINAL_MESSAGE, TENTATIVE_MESSAGE, CHECKPOINT_MESSAGE,
  RESTART_MESSAGE, // a Falcon-signed restart report (restart.cuh)
  // Catch-up from a peer's journal (actor.cuh).
  JOURNAL_REQUEST, JOURNAL_RECORD, NOT_KEPT,
  TENTATIVE_WINDOW_MESSAGE,
  // A self-contained Falcon equivocation proof (checkpoint_statement.cuh,
  // ConflictProof; 14 November): validators only.
  CONFLICT_MESSAGE
#if TC_S5C_WINDOW_ACK
  // S5c: the receipt window pieces a follower holds (actor.cuh window_ack), unsigned.
  , WINDOW_HELD
#endif
#if TC_NODISK
  // A KEY grant (hot_key.cuh KeyGrant; docs/keys-and-identity.md): a rejoining
  // validator's fresh key, Falcon-signed, for the leaders to carry in a node.
  , KEY_MESSAGE
#endif
};
#if TC_NODISK
#if !TC_S5C_WINDOW_ACK
#error "TC_NODISK numbers KEY_MESSAGE after WINDOW_HELD (TC_S5C_WINDOW_ACK)"
#endif
constexpr uint32_t LAST_MESSAGE_KIND = KEY_MESSAGE;
#elif TC_S5C_WINDOW_ACK
constexpr uint32_t LAST_MESSAGE_KIND = WINDOW_HELD;
#endif
TC_FN void message_header(wire::Writer& w, const uint8_t genesis[32], uint32_t market, MessageKind kind) {
  const uint8_t domain[16] = "TC/protocol/v1";
  w.bytes(domain, 16); w.bytes(genesis, 32); w.u32(market); w.u32(kind);
}
TC_FN bool read_header(wire::Reader& r, const uint8_t genesis[32], uint32_t market, uint32_t& kind) {
  const uint8_t domain[16] = "TC/protocol/v1";
  uint8_t d[16], g[32]; r.bytes(d, 16); r.bytes(g, 32);
  auto m = r.u32(); kind = r.u32();
#if TC_S5C_WINDOW_ACK
  return r.ok && equal(d, domain, 16) && equal(g, genesis, 32) && m == market && kind >= REQUEST && kind <= LAST_MESSAGE_KIND;
#else
  return r.ok && equal(d, domain, 16) && equal(g, genesis, 32) && m == market && kind >= REQUEST && kind <= CONFLICT_MESSAGE;
#endif
}
// The second message of a STOP record's checkpoint pair k (forward_evidence,
// actor.cuh; 14 November): with a header path, the whole proof as one
// CONFLICT message, which a peer holding neither node checks
// (conflict_accept); without one, the pair's second checkpoint, as before.
// `scratch` holds the proof while it is encoded.
template<uint32_t N, uint32_t H>
TC_FN MessageKind stop_pair_message(wire::Writer& w, const uint8_t genesis[32], uint32_t market, const Command<N,H>& c,
                                    unsigned k, ConflictProof& scratch) {
  const auto& x = c.evidence[2*k]; const auto& y = c.evidence[2*k+1];
  if (conflict_has_path(x, y, c.paths.pairs[k])) {
    scratch.x = x; scratch.y = y; scratch.path = c.paths.pairs[k];
    message_header(w, genesis, market, CONFLICT_MESSAGE); wire::encode(w, scratch); return CONFLICT_MESSAGE;
  }
  message_header(w, genesis, market, CHECKPOINT_MESSAGE); wire::encode(w, y); return CHECKPOINT_MESSAGE;
}
} // namespace tc::consensus
