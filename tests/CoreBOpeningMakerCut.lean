import Std
namespace OpeningCut

-- Positive maker width and monotone cumulative demand across cuts. stop is
-- the cumulative taker amount through the first authorized cancel (a zero-take row).
def filled (q enter stop d : Nat) := min q (min stop d-enter)
def removed (q enter stop deadline cut : Nat) :=
  if deadline≤cut then q-filled q enter stop stop else 0
def live (q enter stop deadline cut d : Nat) :=
  q-filled q enter stop d-removed q enter stop deadline cut

theorem filled_mono (q enter stop a b : Nat) (h:a≤b) :
    filled q enter stop a ≤ filled q enter stop b := by simp only [filled];omega

-- The membership of the ordinal deadline in (a,b] owns the cancel delta.
-- A cut with the same cumulative demand may still contain a cancellation.
theorem cut_accounting (q enter stop deadline a b da db : Nat)
    (ab:a≤b) (d:da≤db) :
    live q enter stop deadline a da = live q enter stop deadline b db +
      (filled q enter stop db-filled q enter stop da) +
      (if a<deadline ∧ deadline≤b then q-filled q enter stop stop else 0) := by
  simp only [live,removed,filled]
  split <;> split <;> split <;> omega

-- Retire the slot exactly once: exhaustion and a positive owned cancellation
-- are mutually exclusive, including exhaustion at the exact cancel demand.
theorem retirement (q enter stop deadline t d : Nat) (positive:q>0)
    (after:deadline≤t → stop≤d) :
    (live q enter stop deadline t d=0 ↔
      filled q enter stop d=q ∨ (deadline≤t ∧ filled q enter stop stop<q)) ∧
    ¬ (filled q enter stop d=q ∧ (deadline≤t ∧ filled q enter stop stop<q)) := by
  simp only [live,removed,filled]
  split <;> omega

theorem final_fill_before_cancel (q enter stop previous current : Nat)
    (positive:q>0) (canFill:enter+q≤stop) :
    (filled q enter stop previous<q ∧ filled q enter stop current=q) ↔
    previous<enter+q ∧ enter+q≤current := by simp only [filled];omega

-- Earliest prefix hitting a strictly positive threshold cannot be a plateau
-- event. Thus the owner's cancel row itself cannot tie the physical fill release.
theorem crossing_requires_taker (x before qty : Nat) (below:before<x) (hit:x≤before+qty) :
    0<qty := by omega

theorem cancel_deletes_residual (q enter stop deadline : Nat) :
    removed q enter stop deadline deadline = q-min q (stop-enter) := by simp [removed,filled]

-- Demand alone cannot identify a retirement, reserve release, or slot state.
example : live 3 0 1 2 1 1=2 ∧ live 3 0 1 2 2 1=0 := by decide
-- Zero effective width can mean a previously active maker canceled before its turn.
example : filled 3 6 2 100=0 ∧ removed 3 6 2 4 4=3 := by decide
-- Fully filled exactly at the cancel coordinate. A second release would be wrong.
example : filled 3 2 5 5=3 ∧ removed 3 2 5 9 9=0 := by decide

end OpeningCut
