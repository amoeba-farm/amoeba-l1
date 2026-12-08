import Std
namespace OneSlotOrbit
inductive Event | post (id : Nat) | ownerCancel (id : Nat) | other

-- 'none' is a genuinely free single slot. The caller removes all rows up to
-- the first fixed release if the opening slot is unavailable.
def accepts : Option Nat → List Event → List Nat
  | _, [] => []
  | none, .post p :: xs => p :: accepts (some p) xs
  | some q, .post _ :: xs => accepts (some q) xs
  | none, .ownerCancel _ :: xs => accepts none xs
  | some q, .ownerCancel p :: xs => accepts (if p=q then none else some q) xs
  | slot, .other :: xs => accepts slot xs

def afterRelease (p : Nat) : List Event → List Event
  | [] => []
  | .ownerCancel q :: xs => if q=p then xs else afterRelease p xs
  | _ :: xs => afterRelease p xs

theorem afterRelease_length (p : Nat) (xs : List Event) :
    (afterRelease p xs).length ≤ xs.length := by
  induction xs with
  | nil => simp [afterRelease]
  | cons op xs ih => cases op <;> simp [afterRelease] <;> first | omega | (split <;> omega)

-- Arbitrarily many failed posts and other owners' cancels can be skipped.
theorem occupied_skips_to_release (p : Nat) (xs : List Event) :
    accepts (some p) xs = accepts none (afterRelease p xs) := by
  induction xs with
  | nil => rfl
  | cons op xs ih =>
    cases op with
    | post _ => exact ih
    | other => exact ih
    | ownerCancel q =>
      by_cases same : q=p
      · simp [accepts,afterRelease,same]
      · simpa [accepts,afterRelease,same] using ih

def orbit : (xs : List Event) → List Nat
  | [] => []
  | .post p :: rest => p :: orbit (afterRelease p rest)
  | .ownerCancel _ :: rest => orbit rest
  | .other :: rest => orbit rest
termination_by xs => xs.length
decreasing_by
  · simp; exact Nat.lt_succ_of_le (afterRelease_length p rest)
  · decreasing_trivial
  · decreasing_trivial

theorem exact_orbit (xs : List Event) : accepts none xs = orbit xs := by
  induction xs using orbit.induct with
  | case1 => simp [accepts,orbit]
  | case2 p rest ih => simp [accepts,orbit,occupied_skips_to_release,ih]
  | case3 q rest ih => simpa [accepts,orbit] using ih
  | case4 rest ih => simpa [accepts,orbit] using ih
-- Authoritative slot availability. An entirely occupied opening can acquire its
-- sole permit later from an independently validated fixed opening-maker release.
inductive Raw | row (e : Event) | fixedRelease
inductive Permit | unavailable | free | held (id : Nat)

def runPermit : Permit → List Raw → List Nat
  | _, [] => []
  | .unavailable, .row _ :: xs => runPermit .unavailable xs
  | _, .fixedRelease :: xs => runPermit .free xs
  | .free, .row (.post p) :: xs => p :: runPermit (.held p) xs
  | .free, .row _ :: xs => runPermit .free xs
  | .held p, .row (.ownerCancel q) :: xs => runPermit (if q=p then .free else .held p) xs
  | .held p, .row _ :: xs => runPermit (.held p) xs

def permit : Option Nat → Permit | none => .free | some p => .held p

theorem no_more_fixed (xs : List Event) (s : Option Nat) :
    runPermit (permit s) (xs.map .row) = accepts s xs := by
  induction xs generalizing s with
  | nil => cases s <;> rfl
  | cons e rest ih =>
    cases s with
    | none =>
      cases e with
      | post p => exact congrArg (p :: ·) (ih (some p))
      | ownerCancel q => exact ih none
      | other => exact ih none
    | some p =>
      cases e with
      | post _ => exact ih (some p)
      | other => exact ih (some p)
      | ownerCancel q =>
        by_cases same : q=p
        · simpa [runPermit,accepts,permit,same] using ih none
        · simpa [runPermit,accepts,permit,same] using ih (some p)

theorem unavailable_prefix (xs : List Event) (tail : List Raw) :
    runPermit .unavailable (xs.map .row ++ tail) = runPermit .unavailable tail := by
  induction xs with
  | nil => rfl
  | cons e rest ih => exact ih

theorem delayed_sole_release (blocked rest : List Event) :
    runPermit .unavailable (blocked.map .row ++ (.fixedRelease :: rest.map .row)) = orbit rest := by
  rw [unavailable_prefix]
  exact (no_more_fixed rest none).trans (exact_orbit rest)

theorem no_supply (blocked : List Event) :
    runPermit .unavailable (blocked.map .row) = [] := by
  simpa using unavailable_prefix blocked []

-- The two jump banks and the accepted-path expansion can be computed in the
-- same round. jump_2s[j] = jump_s[jump_s[j]]. Each appended half is exact.
def advance {A : Type} (next : A → A) : Nat → A → A
  | 0, p => p
  | n+1,p => next (advance next n p)

theorem advance_add {A : Type} (next : A → A) (a b : Nat) (p : A) :
    advance next (a+b) p = advance next b (advance next a p) := by
  induction b with
  | zero => rfl
  | succ n ih => exact congrArg next ih

def orbitPrefix {A : Type} (next : A → A) (p : A) (n : Nat) :=
  (List.range n).map fun i => advance next i p

theorem expansion {A : Type} (next : A → A) (p : A) (span : Nat) :
    orbitPrefix next p (span+span) =
      orbitPrefix next p span ++ (orbitPrefix next p span).map (advance next span) := by
  simp only [orbitPrefix,List.range_add,List.map_append,List.map_map]
  congr 1
  apply List.map_congr_left
  intro i _
  change advance next (span+i) p = advance next span (advance next i p)
  rw [Nat.add_comm span i,advance_add]
end OneSlotOrbit
