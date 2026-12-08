import Std
namespace ExtentRepair

-- A unique payload for a sealed immutable range's native fragment; receipt
-- bits are assigned independent of how the same native bytes reached the store.
def put (s : Nat → Option Nat) (payload : Nat → Nat) (i : Nat) : Nat → Option Nat :=
  fun j => if j=i then (s j).orElse (fun _ => some (payload i)) else s j

theorem repeatIdempotent (s : Nat → Option Nat) (p : Nat → Nat) (i : Nat) :
    put (put s p i) p i = put s p i := by
  funext j
  by_cases h : j=i
  · subst j; cases hi : s i <;> simp [put,hi,Option.orElse]
  · simp [put,h]

theorem reorderExact (s : Nat → Option Nat) (p : Nat → Nat) (i j : Nat) :
    put (put s p i) p j = put (put s p j) p i := by
  by_cases eq : i=j
  · subst j; rfl
  · funext k; by_cases hi : k=i <;> by_cases hj : k=j
    all_goals simp_all [put]

theorem canonicalAfter (s : Nat → Option Nat) (p : Nat → Nat) (i : Nat)
    (ok : ∀ j v, s j = some v → v=p j) :
    ∀ j v, put s p i j = some v → v=p j := by
  intro j v h
  by_cases eq : j=i
  · subst j
    cases hslot : s i with
    | none => simpa [put,hslot,Option.orElse] using h.symm
    | some x =>
      have hx := ok i x hslot
      simpa [put,hslot,hx,Option.orElse] using h.symm
  · exact ok _ _ (by simpa [put,eq] using h)

-- Separate producer state. Only the full-WANT transition can reset bulk;
-- the ordinary owner consumes at most budget pending indices per peer.
structure Owner where
  bulk : Nat
  commit : Nat
  pending : List Nat

def service (budget : Nat) (s : Owner) : Owner :=
  { s with pending := s.pending.drop budget }

theorem independent (budget : Nat) (s : Owner) :
    (service budget s).bulk=s.bulk ∧ (service budget s).commit=s.commit := by simp [service]
theorem bounded (budget : Nat) (s : Owner) :
    (s.pending.take budget).length ≤ budget := by simp; omega

end ExtentRepair
