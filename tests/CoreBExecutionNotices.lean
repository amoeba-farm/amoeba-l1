import Std

set_option warningAsError true

namespace IndependentNotices

abbrev Stamps := Fin 4 → Nat

def bounded (seen publisher : Stamps) : Prop :=
  ∀ lane, seen lane ≤ publisher lane

def advance (publisher : Stamps) (lane : Fin 4) : Stamps :=
  fun other => if other = lane then publisher other + 1 else publisher other

theorem advance_monotone (publisher : Stamps) (lane : Fin 4) :
    bounded publisher (advance publisher lane) := by
  intro i
  unfold advance
  split <;> omega

theorem fresh_notice_is_observable (seen publisher : Stamps) (lane : Fin 4)
    (past : bounded seen publisher) :
    seen ≠ advance publisher lane := by
  intro same
  have stamp := congrFun same lane
  have already := past lane
  simp [advance] at stamp
  omega

structure Scheduler where
  seen : Stamps
  queued : Nat
  limit : Nat

noncomputable def poll (s : Scheduler) (snapshot : Stamps) : Scheduler := by
  classical
  exact if s.queued < s.limit ∧ snapshot ≠ s.seen then
    { s with queued := s.queued + 1, seen := snapshot }
  else s

theorem full_queue_keeps_notice (s : Scheduler) (snapshot : Stamps)
    (full : s.queued = s.limit) :
    poll s snapshot = s := by simp [poll, full]

theorem poll_keeps_bound (s : Scheduler) (snapshot : Stamps) (prior : s.queued ≤ s.limit) :
    (poll s snapshot).queued ≤ s.limit := by
  unfold poll
  split
  · rename_i keep
    exact Nat.succ_le_of_lt keep.1
  · exact prior

theorem poll_can_only_record_observed_words (s : Scheduler) (snapshot publisher : Stamps)
    (prior : bounded s.seen publisher) (reads : bounded snapshot publisher) :
    bounded (poll s snapshot).seen publisher := by
  unfold poll
  split
  · exact reads
  · exact prior

-- Reading the four publishers can straddle an arrival. If this lane was
-- already sampled, scheduling with that snapshot still leaves the new stamp
-- outstanding, even when unrelated lanes were sampled after its arrival.
theorem arrival_during_snapshot (s : Scheduler) (snapshot publisher : Stamps)
    (lane : Fin 4) (previous : bounded s.seen publisher)
    (sampledLane : snapshot lane ≤ publisher lane) :
    (poll s snapshot).seen ≠ advance publisher lane := by
  intro equals
  have stamp := congrFun equals lane
  have before : (poll s snapshot).seen lane ≤ publisher lane := by
    unfold poll
    split
    · exact sampledLane
    · exact previous lane
  simp [advance] at stamp
  omega

theorem continuation_after_budget (s : Scheduler) (snapshot publisher : Stamps)
    (prior : bounded s.seen publisher) (reads : bounded snapshot publisher) :
    (poll s snapshot).seen ≠ advance publisher 3 :=
  fresh_notice_is_observable _ _ _ (poll_can_only_record_observed_words s snapshot publisher prior reads)

end IndependentNotices
