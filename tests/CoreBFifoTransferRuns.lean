import Std

/-!
A single-price FIFO demand frontier with arbitrary fixed maker deadlines.
The deadline is the cumulative eligible taker demand at a maker's cancel.
Authentication, collateral admission, and price routing must already have
fixed the lifetimes and eligible demand. This model preserves those inputs.

An interval with unit slope maps one-for-one into the next transfer's domain.
Flat intervals need only one output value. This permits each composition
level to lift the right transfer's breakpoints through the left's rising
intervals concurrently. The breakpoint injection bounds the resulting size
by the sum of the operand sizes.
-/
namespace CoreB.FifoTransferRuns

def finish (arrival qty deadline x : Nat) : Nat :=
  let start := max x arrival
  max start (min (start + qty) deadline)

def UnitEdges (f : Nat → Nat) : Prop :=
  ∀ x, f x ≤ f (x+1) ∧ f (x+1) ≤ f x + 1

def Rises (f : Nat → Nat) (x : Nat) : Prop := f (x+1) = f x + 1
def Breakpoint (f : Nat → Nat) (x : Nat) : Prop :=
  ¬ (Rises f x ↔ Rises f (x+1))

theorem maker_unit_edges (arrival qty deadline : Nat) :
    UnitEdges (finish arrival qty deadline) := by
  intro x
  simp only [finish]
  omega

theorem mono (f : Nat → Nat) (unit : UnitEdges f) (x y : Nat) (xy : x ≤ y) :
    f x ≤ f y := by
  induction y with
  | zero => have : x = 0 := by omega
            simp [this]
  | succ y ih =>
      by_cases eq : x = y+1
      · simp [eq]
      · exact Nat.le_trans (ih (by omega)) (unit y).1

theorem join_unit_edges (f g : Nat → Nat) (uf : UnitEdges f) (ug : UnitEdges g) :
    UnitEdges (g ∘ f) := by
  intro x
  have h := uf x
  by_cases same : f (x+1) = f x
  · simp [Function.comp_def, same]
  · have next : f (x+1) = f x + 1 := by omega
    simpa [Function.comp_def, next] using ug (f x)

theorem join_rises (f g : Nat → Nat) (uf : UnitEdges f) (x : Nat) :
    Rises (g ∘ f) x ↔ Rises f x ∧ Rises g (f x) := by
  have h := uf x
  by_cases same : f (x+1) = f x
  · simp [Rises, Function.comp_def, same]
  · have next : f (x+1) = f x + 1 := by omega
    simp [Rises, Function.comp_def, next]

/-- Every new boundary comes from one exact rising edge of the left map
crossing a right-map boundary. Left flat intervals are handled in one piece. -/
theorem lift_breakpoint (f g : Nat → Nat) (uf : UnitEdges f) (x : Nat)
    (joined : Breakpoint (g ∘ f) x) (old : ¬ Breakpoint f x) :
    Rises f x ∧ Breakpoint g (f x) := by
  classical
  have same : Rises f x ↔ Rises f (x+1) := Classical.byContradiction old
  simp only [Breakpoint, join_rises f g uf] at joined
  by_cases rise : Rises f x
  · have later := same.mp rise
    have next : f (x+1) = f x + 1 := rise
    exact ⟨rise, by simpa [rise, later, next, Breakpoint] using joined⟩
  · have later : ¬ Rises f (x+1) := fun h => rise (same.mpr h)
    exact False.elim (joined (by simp [rise, later]))

/-- Two different rising edge positions cannot lift the same breakpoint.
This is the injection used to charge each new boundary to the right map
once even if the left map has long flat sections. -/
theorem rise_position_injective (f : Nat → Nat) (uf : UnitEdges f) (x y : Nat)
    (hx : Rises f x) (hy : Rises f y) (same : f x = f y) : x = y := by
  rcases Nat.lt_trichotomy x y with h | h | h
  · have m := mono f uf (x+1) y (by omega)
    unfold Rises at hx
    omega
  · exact h
  · have m := mono f uf (y+1) x (by omega)
    unfold Rises at hy
    omega

/-- One base value and all edge bits reconstruct the transfer exactly. -/
def reconstruct (f : Nat → Nat) [DecidablePred (Rises f)] : Nat → Nat
  | 0 => f 0
  | x+1 => reconstruct f x + if Rises f x then 1 else 0

theorem reconstruct_exact (f : Nat → Nat) (uf : UnitEdges f)
    [DecidablePred (Rises f)] (x : Nat) : reconstruct f x = f x := by
  induction x with
  | zero => rfl
  | succ x ih =>
      have h := uf x
      simp only [reconstruct, ih]
      unfold Rises at *
      split <;> omega

/-- Upper-bound search in the images returns the right edge of any
plateau. On the rising run beginning there the lift is an exact translation. -/
theorem lift_on_rising_run (f : Nat → Nat) (start width u : Nat)
    (rise : ∀ x, start ≤ x → x ≤ start + width → f x = f start + (x-start))
    (imageLo : f start ≤ u) (imageHi : u ≤ f start + width) :
    f (start + (u-f start)) = u := by
  rw [rise _ (by omega) (by omega)]
  omega

/-- A stable merge can assign each point's output index independently.
A left point goes before a right point with equal location. The counts come
from lower-bound in the right run and upper-bound in the left run. -/
theorem merge_ranks_disjoint (l r leftRank rightRank : Nat) (leftFirst : Bool)
    (before : leftFirst = true → leftRank ≤ r ∧ l < rightRank)
    (after : leftFirst = false → r < leftRank ∧ rightRank ≤ l) :
    l + leftRank ≠ r + rightRank := by
  cases this : leftFirst
  · have h := after this
    omega
  · have h := before this
    omega

#print axioms lift_breakpoint
#print axioms rise_position_injective
#print axioms lift_on_rising_run
#print axioms merge_ranks_disjoint

end CoreB.FifoTransferRuns
