#pragma once
#include "auth.cuh"
namespace tc::consensus {
struct ExecutionResult { bool pending;auth::Admission admission; };
struct ScalarTentativeExecution {
  // Requests are checked and pooled as each arrives (add_request), on the
  // calling lane: no grid to batch them on.
  static constexpr bool BATCHED_INTAKE=false;
#if TC_BATCH_EXEC
  static constexpr bool WINDOW_TAKE=false;
  template<typename Actor> TC_FN bool take(Actor&,uint32_t) const { return false; }
#endif
  template<typename Actor>
  TC_FN ExecutionResult operator()(Actor& a,const auth::Request& r,uint32_t,bool follower) const {
    if(follower)a.stream_candidate=a.tentative;
    // The state is about to change in place; its root is no longer known.
    if(follower)a.stream_root_known=0;else {a.tentative_root_known=0;a.receipt_signed=0;}
    auto result=auth::apply(follower?a.stream_candidate:a.tentative,a.genesis,r.bytes,r.length,a.last_result,a.scratch.auth);
    return {false,result};
  }
};
// Whether the last execution asked for left a grid job queued (none here).
TC_FN bool execution_queued(const ScalarTentativeExecution&) { return false; }
} // namespace tc::consensus
