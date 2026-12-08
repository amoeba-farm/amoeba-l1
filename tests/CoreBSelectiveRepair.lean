import Std

/-! Selective retransmission for an immutable body manifest. The index type
encodes the validated fragment count; each fragment includes its exact length.
The local generation ties a repair operation to its kept slot. On the wire an
immutable body ID can name the content; the local owner must validate any saved
slot/generation before dereference. A bitmap is modeled by its set bits.

No per-fragment authentication is assumed. Accepted fresh bytes remain
provisional until the whole-body check. Exact byte equality models successful
verification of the signed body's commitment under the binding assumption,
with wire layout, length, and signing scope validated. A disk ACK is separate.
-/
namespace CoreB.SelectiveRepair

structure Key where
  rangeId : Nat
  slot : Nat
  generation : Nat
  deriving DecidableEq

abbrev Bytes := List UInt8
abbrev Slots (n : Nat) := Fin n → Option Bytes
structure Manifest (n : Nat) where
  key : Key
  bytes : Fin n → Bytes

/-- Original arrivals and retransmissions use the same first-fill assembler. -/
def put (owner token : Key) (s : Slots n) (i : Fin n) (b : Bytes) : Slots n :=
  fun j => if token = owner ∧ j = i ∧ s j = none then some b else s j

theorem stale_ignored (s : Slots n) (i : Fin n) (b : Bytes) (h : token ≠ owner) :
    put owner token s i b = s := by funext j; simp [put,h]

theorem occupied_preserved (m : Manifest n) (s : Slots n) (i : Fin n) (old newBytes : Bytes)
    (filled : s i = some old) : put m.key m.key s i newBytes i = some old := by
  simp [put,filled]

def Good (m : Manifest n) (s : Slots n) := ∀ i, s i = none ∨ s i = some (m.bytes i)
def Authenticated (m : Manifest n) (s : Slots n) := ∀ i, s i = some (m.bytes i)

theorem wrong_bytes_reject (m : Manifest n) (s : Slots n) (i : Fin n) (b : Bytes)
    (wrong : b ≠ m.bytes i) (stored : s i = some b) : ¬ Authenticated m s := by
  intro ok
  exact wrong (Option.some.inj (stored.symm.trans (ok i)))

def deliver (m : Manifest n) (s : Slots n) : List (Fin n) → Slots n
  | [] => s
  | i :: is => deliver m (put m.key m.key s i (m.bytes i)) is

private theorem good_put (m : Manifest n) (s : Slots n) (good : Good m s) (i : Fin n) :
    Good m (put m.key m.key s i (m.bytes i)) := by
  intro j
  by_cases hj : j = i
  · subst j; rcases good i with h | h <;> simp [put,h]
  · simpa [put,hj] using good j

/-- The final cells depend only on set membership. This includes empty,
duplicated and permuted deliveries, and a short last fragment. -/
theorem delivered_cells (m : Manifest n) (s : Slots n) (good : Good m s)
    (xs : List (Fin n)) (j : Fin n) :
    deliver m s xs j = if j ∈ xs then some (m.bytes j) else s j := by
  induction xs generalizing s with
  | nil => simp [deliver]
  | cons i is ih =>
    rw [deliver, ih _ (good_put _ _ good _)]
    by_cases later : j ∈ is
    · simp [later]
    · by_cases eqi : j = i
      · subst j; rcases good i with h | h <;> simp [later,put,h]
      · simp [later,eqi,put]

/-- A single bitmap covers exactly the holes in its ordinal window. -/
def requested (s : Slots n) (base width : Nat) (i : Fin n) : Prop :=
  base ≤ i.val ∧ i.val < base + width ∧ s i = none

theorem window_progress (m : Manifest n) (s : Slots n) (good : Good m s)
    (xs : List (Fin n)) (arrived : ∀ i, requested s base width i → i ∈ xs)
    (i : Fin n) (lo : base ≤ i.val) (hi : i.val < base + width) :
    deliver m s xs i = some (m.bytes i) := by
  rw [delivered_cells _ _ good]
  rcases good i with h | h
  · simp [arrived i ⟨lo,hi,h⟩]
  · simp [h]

theorem same_as_full (m : Manifest n) (s : Slots n) (good : Good m s)
    (xs full : List (Fin n)) (holes : ∀ i, s i = none → i ∈ xs)
    (allIndices : ∀ i, i ∈ full) :
    deliver m s xs = deliver m s full ∧ Authenticated m (deliver m s xs) := by
  have done : Authenticated m (deliver m s xs) := by
    intro i; rw [delivered_cells _ _ good]
    rcases good i with h | h
    · simp [holes i h]
    · simp [h]
  refine ⟨?_,done⟩
  funext i
  simp [done i,delivered_cells _ _ good full,allIndices]

/-- A local durability cursor advances exactly one ordinal after complete
authentication and the exact archive ACK. A sequence of such advances
cannot cross a hole even when later bodies have all been repaired. -/
inductive Drain (ready ack : Nat → Prop) : Nat → Nat → Prop
  | stop (k) : Drain ready ack k k
  | advance {k e} : ready k → ack k → Drain ready ack (k+1) e → Drain ready ack k e

theorem barriers (d : Drain ready ack k e) (lo : k ≤ hole) (hi : hole < e) :
    ready hole ∧ ack hole := by
  induction d with
  | stop => omega
  | @advance k e hr ha _ ih =>
    by_cases h : hole = k
    · simpa [h] using And.intro hr ha
    · exact ih (by omega) hi

theorem incomplete_blocks (d : Drain ready ack k e) (lo : k ≤ hole) (missing : ¬ ready hole) :
    e ≤ hole := by
  apply Nat.le_of_not_gt
  intro pass
  exact missing (barriers d lo pass).1

end CoreB.SelectiveRepair
