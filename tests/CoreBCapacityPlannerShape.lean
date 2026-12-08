import Std

namespace CapacityPlannerShape

structure Shape where
  invalid : Bool
  crossesBid : Bool
  crossesAsk : Bool
deriving DecidableEq

def noneFound : Shape := ⟨false, false, false⟩

def merge (a b : Shape) : Shape :=
  ⟨a.invalid || b.invalid, a.crossesBid || b.crossesBid, a.crossesAsk || b.crossesAsk⟩

def flags : List Shape → Shape
  | [] => noneFound
  | h :: t => merge h (flags t)

def eligible (s : Shape) : Bool :=
  !s.invalid && (s.crossesBid != s.crossesAsk)

theorem mergeAssoc (a b c : Shape) : merge (merge a b) c = merge a (merge b c) := by
  cases a
  cases b
  cases c
  simp only [merge, Bool.or_assoc]

theorem mergeIdentity (s : Shape) : merge noneFound s = s := by
  cases s
  simp [merge, noneFound]

theorem append (xs ys : List Shape) : flags (xs ++ ys) = merge (flags xs) (flags ys) := by
  induction xs with
  | nil => exact (mergeIdentity _).symm
  | cons h t ih => simp only [List.cons_append, flags, ih, mergeAssoc]

-- Each row's shape uses immutable opening prices and a global request index.
-- Local chunks may therefore report their shape independently.
theorem combineChunks (chunks : List (List Shape)) :
    flags chunks.flatten = flags (chunks.map flags) := by
  induction chunks with
  | nil => rfl
  | cons h t ih => simp only [List.flatten_cons, append, ih, List.map_cons, flags]

theorem canSkipOnlyRejectedShape (chunks : List (List Shape))
    (valid : eligible (flags chunks.flatten) = true) :
    eligible (flags (chunks.map flags)) = true := by
  rw [← combineChunks, valid]

end CapacityPlannerShape
