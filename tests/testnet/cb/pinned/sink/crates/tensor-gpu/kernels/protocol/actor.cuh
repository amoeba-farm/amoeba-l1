// The validator actor: one validator's protocol state machine. Its code is split by topic into the
// headers under actor/, included below in order; each is an exact slice of the former single file.
#pragma once
#include "messages.cuh"
#include "checkpoint.cuh"
#include "fallback.cuh"
#include "peer_transport.cuh"
#include "receipts.cuh"
#if TC_LYING_PROOF
#include "lying_proof.cuh"
#endif
#include "execution.cuh"
#include "catchup.cuh"
#if TC_MAKER_SLOTS
#include "slot_proposer.cuh"
#endif
#if TC_INDEXED_ADMISSION
#include "admission_index.cuh"
#endif
#include "actor/actor_lazy_tentative.cuh"
namespace tc::consensus {
#include "actor/actor_types.cuh"
#include "actor/actor_emit_stage.cuh"
#include "actor/actor_catchup.cuh"
#include "actor/actor_journal_checkpoints.cuh"
#include "actor/actor_init_output.cuh"
#include "actor/actor_intake.cuh"
#include "actor/actor_tail_stream.cuh"
#include "actor/actor_tentative_receipts.cuh"
#include "actor/actor_history_audit.cuh"
#include "actor/actor_held_windows.cuh"
#include "actor/actor_accept_message.cuh"
#include "actor/actor_leader_execution.cuh"
#include "actor/actor_handoff_restart.cuh"
#include "actor/actor_drive.cuh"
} // namespace tc::consensus
#if TC_BATCH_PATH
#include "batch_intake.cuh"
#endif
#if TC_DIAG_FAIL_SITE
#undef ACTOR_STATE
#endif
