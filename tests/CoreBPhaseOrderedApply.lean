import Std

/-! Single-owner scheduling for the fixed-term collector. An entry denotes an
immutable verified job generation. COMMIT acceptance includes successful
mailbox admission with its full proof and all body references, followed by
updating the cursor and collector window. A marked generation stays occupied
until contiguous queue retirement. The model compares phase-local effects.
Cross-phase timings, client evidence order, and interleaved WAL actions are
outside this equivalence. -/
namespace CoreB.PhaseOrderedApply

inductive Phase | prepare | commit deriving DecidableEq
structure Job where
  phase : Phase
  generation : Nat
  deriving DecidableEq

def ofPhase (p : Phase) (xs : List Job) := xs.filter (fun j => j.phase == p)

/-- The owner has checked all crossed jobs and retained their exact
generations. Cross only PREPAREs. Even with duplicate targets, the sequence
of unique job identities processed by each phase agrees with FIFO. -/
theorem same_phase_sequence (pre : List Job) (j : Job) (tail : List Job)
    (hp : ∀ x ∈ pre, x.phase = .prepare) (hc : j.phase = .commit) (p : Phase) :
    ofPhase p (pre ++ j :: tail) = ofPhase p (j :: (pre ++ tail)) := by
  induction pre with
  | nil => rfl
  | cons x xs ih =>
    have hx := hp x (by simp)
    have step := ih (by intro y hy; exact hp y (by simp [hy]))
    cases p <;> simp [ofPhase, hx, hc] at step ⊢ <;> simp [step]

/-- A tombstone stores the processed generation until the queue head passes
it. Reclaiming the contiguous prefix gives the same pending jobs as removing
just the applied COMMIT, including when more items are appended meanwhile. -/
def pending (xs : List (Option Job)) := xs.filterMap id

theorem pending_after_mark (older later incoming : List Job) :
    pending (older.map some ++ [none] ++ later.map some ++ incoming.map some) =
      older ++ later ++ incoming := by
  simp [pending, List.filterMap_map, Function.comp_def]

/-- The owner tests BOTH capacities before publication. A signer endpoint
above the new commit and no further than publication is covered by the
collector's rebuilt path. The body-retention reservation uses its own
retirement cursor, which may lag the commit arbitrarily. Assumes independent
consumer pins survive local retirement. Ordinals are bounded by the fixture's
range count; exact anchor equality is separately checked at each lookup. -/
theorem covered_future_share (commit retired published tip flight storage count : Nat)
    (cap : published ≤ min (min (commit + flight) (retired + storage)) count)
    (fresh : commit < tip) (delivered : tip ≤ published) :
    0 < tip - commit ∧ tip - commit ≤ min (count - commit) flight ∧
      published - retired ≤ storage := by omega

end CoreB.PhaseOrderedApply
