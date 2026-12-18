#pragma once
// The bridge board (docs/bridge.md): one
// validator's mapped page of bridge jobs, shared by its host, its keyless execution sink and its ordering
// module, which holds its keys. Byte-identical in both trees (sink/tests and ordering/tests).
//
// The host only moves bytes: it posts a job with what it fetched (a Solana Ledger account's bytes read from
// this validator's own RPC endpoint, or a committed withdraw request with the destination its relayer names),
// then reads the signature back. The sink checks the bytes against the chain (the account's root key, the
// committed receipt) and writes the exact message; the ordering module signs only a message of a known
// domain that the sink checked. Nothing the host computes enters a message.
//
// The board is a host-mapped page, so nothing on it is trusted by the card: the sink copies a posted job's
// inputs into its own device memory before it checks them, and its verdict (the checked message) goes to the
// ordering module through device memory only (Verdicts, a global of the sink module, never host-mapped). The
// ordering module signs the verdict's message, never the board's; a job the host marks CHECKED without a
// verdict is refused (NOT_CHECKED), and the board's message is only the host's copy of what was signed.
//
//   POSTED (host) -> CHECKED (sink, message written) -> SIGNED (ordering module) -> FREE (host, after reading)
//                 \-> REFUSED (sink or ordering module, `status` says why)
// The last FACT_SLOTS slots are the sink's own: a WITHDRAW FACT it writes for every applied withdraw as it
// commits (CHECKED, purpose BRIDGE_FACT), which the ordering module signs with the bridge key and the host keeps
// across terms; a release is later signed from the fact, not from the receipt ring.
#include <stdint.h>
#include <stddef.h>

namespace tc::bridge_board {
#if TC_MARKET_TRANSFER
constexpr uint32_t VERSION=3, TRANSFER_FACT_BYTES=184, MAX_SIGNED_FACT_BYTES=248;   // the fact: 176 + the open tag (8)
#else
constexpr uint32_t VERSION=2;
#endif
constexpr uint32_t SLOTS = 16, FACT_SLOTS = 4, DATA_BYTES = 1152, MESSAGE_BYTES = 208, FACT_BYTES = 128;   // 208: a 200-byte inbound observation (the shared-USDC spec, section 10)
enum State : uint32_t { FREE = 0, POSTED = 1, CHECKED = 2, SIGNED = 3, REFUSED = 4 };
enum Kind : uint32_t { OBSERVE = 1, RELEASE = 2, FACT = 3
#if TC_MARKET_TRANSFER
  , TRANSFER_FACT=4, OBSERVE_TRANSFER=5
#endif
#if TC_WORM_VM || TC_SPOT || TC_UNIFIED
  // (A spot market's base side takes OBSERVE_AMBA too: core_b_bridge_sink.cuh observe_amba, its spot form.)
  // Worm stake from bridged AMBA (docs/worm.md; core_b_bridge_sink.cuh observe_amba and
  // release_amba): an AMBA Ledger (98 bytes) observed into a kind-23 WORM_FUND figure, and an applied FUNDS_OUT
  // (a kind-21 CONTROL, op 7) released from the AMBA vault.
  , OBSERVE_AMBA = 6, RELEASE_AMBA = 7
#endif
};
// Which key signs a checked message: the term's hot key (a deposit observation, checked on the chain against
// the genesis hot keys) or the validator's bridge key (a release, checked by Solana's attester set).
// A withdraw fact is signed by the bridge key too: the validator's own record, checked again by it before a release.
enum Purpose : uint32_t { HOT_DEPOSIT = 1, BRIDGE_RELEASE = 2, BRIDGE_FACT = 3
#if TC_MARKET_TRANSFER
  , BRIDGE_TRANSFER_FACT=4, HOT_TRANSFER_IN=5
#endif
#if TC_WORM_VM || TC_SPOT || TC_UNIFIED
  // An AMBA observation ("amoeba/bridge/deposit-amba/v1", 80 bytes), signed with the term's hot key as a deposit's.
  // An AMBA release is a BRIDGE_RELEASE (the same 176-byte message, the AMBA mint in it).
  , HOT_DEPOSIT_AMBA = 6
#endif
};
// Why a job was refused.
enum Status : uint32_t {
  OK = 0, NOT_CONFIGURED = 1, BAD_JOB = 2, NOT_A_LEDGER = 3, WRONG_MINT = 4, WRONG_RECIPIENT = 5,
  NOTHING_NEW = 6, NOT_A_WITHDRAW = 7, NOT_COMMITTED = 8, WRONG_DESTINATION = 9, TOO_OLD = 10,
  FAUCET_BUILD = 11, NO_KEY = 12, BAD_MESSAGE = 13, NO_STATE = 14, BAD_FACT = 15, NOT_CHECKED = 16
#if TC_MARKET_TRANSFER
  , SEQUENCE_GAP=17
#endif
};
struct alignas(16) Job {
  uint32_t state, kind, account, length;        // length: the bytes of `data`
  uint64_t position, set_version;               // RELEASE: the withdraw's committed position; Solana's set version
  uint8_t data[DATA_BYTES];                     // OBSERVE: the Ledger account's data; RELEASE: the withdraw request,
                                                // then (optional) its signed fact: message (FACT_BYTES), signature (64)
  uint8_t destination[32];                      // RELEASE: the token account it is paid to
  uint8_t message[MESSAGE_BYTES];               // the sink's checked message
  uint32_t message_length, purpose;
  uint64_t total, amount;                       // OBSERVE: deposited; RELEASE: outbound total after, amount
  uint8_t signature[64], signer_key[32];        // the ordering module's
  uint32_t signer, status;
};
static_assert(sizeof(Job) % 16 == 0, "a job keeps a multiple of 16 bytes");
struct alignas(16) Board {
  uint32_t version, slots, sink_turns, sign_turns;
  Job jobs[SLOTS];
};
static_assert(sizeof(Board) % 16 == 0, "the board keeps a multiple of 16 bytes");

// The sink's verdict for a slot (device memory only). A seqlock: the sink makes `sequence` odd while it writes,
// then even; `armed` marks a verdict not yet signed (the ordering module clears it once it signed it).
struct alignas(16) Verdict {
  uint32_t sequence, armed, purpose, message_length;
  uint8_t message[MESSAGE_BYTES];
  // A release from a withdraw fact: the fact the sink checked it against (message, then its bridge-key signature),
  // copied off the board with the job, which the ordering module verifies before it signs the release.
#if TC_MARKET_TRANSFER
  uint32_t fact_length, pad[3];
  uint8_t signed_fact[MAX_SIGNED_FACT_BYTES];
#else
  uint32_t has_fact, pad[3];
  uint8_t fact[FACT_BYTES + 64];
#endif
};
static_assert(sizeof(Verdict) % 16 == 0, "a verdict keeps a multiple of 16 bytes");
struct alignas(16) Verdicts {
  Verdict slots[SLOTS];
};

// The configuration both card modules hold (tc_live_sink_bridge_config, tc_term_bridge_attach): the chain id,
// the bridge program and the collateral mint (32 bytes each).
#if TC_MARKET_TRANSFER
constexpr uint32_t WITHDRAW_FACT_BYTES=FACT_BYTES;
static_assert(sizeof(Job)==1552 && sizeof(Board)==24848 && sizeof(Verdict)==496 && sizeof(Verdicts)==7936);
static_assert(offsetof(Job,data)==32 && offsetof(Job,destination)==1184 && offsetof(Job,message)==1216 &&
              offsetof(Job,message_length)==1424 && offsetof(Job,purpose)==1428 && offsetof(Job,total)==1432 &&
              offsetof(Job,amount)==1440 && offsetof(Job,signature)==1448 && offsetof(Job,signer_key)==1512 &&
              offsetof(Job,signer)==1544 && offsetof(Job,status)==1548 && offsetof(Board,jobs)==16);
static_assert(offsetof(Verdict,message)==16 && offsetof(Verdict,fact_length)==224 && offsetof(Verdict,signed_fact)==240);
struct Registry {
  uint8_t keys[4][32], peers[MAX_TRANSFER_MARKETS][40];
  uint32_t count;
};
#endif
#if TC_WORM_VM || TC_SPOT || TC_UNIFIED
// (A spot market's too: its base side's releases are the AMBA vault's.)
// With the worm VM, the AMBA mint after them (config[96..128]; all zero: no AMBA jobs, NOT_CONFIGURED). The shared-USDC
// custody check stays on bytes 32..96.
constexpr uint32_t CONFIG_BYTES = 128;
#else
constexpr uint32_t CONFIG_BYTES = 96;
#endif

__device__ inline uint32_t load_state(const Job& j) {
  return *reinterpret_cast<const volatile uint32_t*>(&j.state);
}
__device__ inline void publish_state(Job& j, uint32_t state) {
  __threadfence_system();  // everything written before is visible to the host and the other module first
  *reinterpret_cast<volatile uint32_t*>(&j.state) = state;
  __threadfence_system();
}
} // namespace tc::bridge_board
