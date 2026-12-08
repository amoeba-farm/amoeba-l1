import Std

namespace CoreBBulkPublication

inductive Phase | active | done | requested deriving DecidableEq, Repr
inductive Event | mark | releaseHead | want | nextLease deriving Repr
structure S where
  phase : Phase := .active
  visible : Bool := false
  rewinds : Nat := 0
  cursor : Nat := 17
  deriving Repr, DecidableEq

def step (s : S) : Event → S
  | .mark => if s.phase == .active then {s with phase := .done} else s
  | .releaseHead => {s with visible := true}
  | .want => if s.phase == .done then {s with phase := .requested} else s
  | .nextLease => if s.phase == .requested then
                    {s with phase := .active, rewinds := s.rewinds+1, cursor := 0} else s

def run (events : List Event) := events.foldl step ({} : S)

example : (run [.releaseHead,.want,.mark,.nextLease]).rewinds = 0 := by decide
example : (run [.mark,.releaseHead,.want,.nextLease]).rewinds = 1 := by decide
example : (run [.mark,.want,.releaseHead,.nextLease]).rewinds = 1 := by decide
example : (run [.mark,.want,.want,.releaseHead]).cursor = 17 := by decide
example : (run [.mark,.want,.mark,.releaseHead,.want,.nextLease]).rewinds = 1 := by decide

-- Repeated requests cannot cause cursor mutation while the publishing lease owns it.
theorem wants_preserve_cursor (s : S) (n : Nat) :
  ((List.replicate n Event.want).foldl step s).cursor = s.cursor := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    simp only [List.replicate_succ, List.foldl_cons, ih]
    simp [step]
    split <;> rfl

end CoreBBulkPublication
