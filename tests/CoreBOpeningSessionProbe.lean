import Std

namespace CoreB.OpeningSessionProbe

/-- One finalized probe cell as seen by a particular (account, session) key. -/
inductive Cell where
  | vacant
  | other
  | same (row : Nat)

/-- Outer `none` means the whole probe path was occupied by other keys.
Inner `none` means the query reached a vacant cell. -/
def probe : List Cell → Option (Option Nat)
  | [] => none
  | .vacant :: _ => some none
  | .other :: cells => probe cells
  | .same row :: _ => some (some row)

/-- A given key always walks the same probe path. CAS fills the first vacancy,
and atomicMin keeps the least row for duplicates. -/
def placeSame (row : Nat) : List Cell → List Cell
  | [] => []
  | .vacant :: cells => .same row :: cells
  | .other :: cells => .other :: placeSame row cells
  | .same i :: cells => .same (min row i) :: cells

/-- From the queried key's perspective, any foreign insertion into its path
fills one vacant cell. If it misses this path, the view is unchanged. -/
def placeOther : Nat → List Cell → List Cell
  | _, [] => []
  | 0, .vacant :: cells => .other :: cells
  | 0, cell :: cells => cell :: cells
  | n + 1, cell :: cells => cell :: placeOther n cells

def addRow (row : Nat) : Option Nat → Option Nat
  | none => some row
  | some i => some (min row i)

def Foreign : List Cell → Prop
  | [] => True
  | .same _ :: _ => False
  | _ :: cells => Foreign cells

inductive View : List Cell → Option Nat → Prop where
  | absent (foreign : Foreign cells) : View cells none
  | exhausted : View [] (some row)
  | hit (foreignTail : Foreign cells) : View (.same row :: cells) (some row)
  | occupied (rest : View cells answer) : View (.other :: cells) answer

theorem placeOther_foreign (cells : List Cell) (n : Nat) (h : Foreign cells) :
    Foreign (placeOther n cells) := by
  induction cells generalizing n with
  | nil => cases n <;> trivial
  | cons cell cells ih =>
    cases cell <;> cases n <;> simp_all [Foreign, placeOther]

theorem placeFirst (cells : List Cell) (row : Nat) (h : Foreign cells) :
    View (placeSame row cells) (some row) := by
  induction cells with
  | nil => exact .exhausted
  | cons cell cells ih =>
    cases cell with
    | vacant => exact .hit h
    | other => exact .occupied (ih h)
    | same i => exact False.elim h

theorem placeSame_view (cells : List Cell) (answer : Option Nat)
    (row : Nat) (h : View cells answer) :
    View (placeSame row cells) (addRow row answer) := by
  induction h with
  | absent foreign => exact placeFirst _ _ foreign
  | exhausted => exact .exhausted
  | hit tail => exact .hit tail
  | occupied _ ih => exact .occupied ih

theorem placeOther_view (cells : List Cell) (answer : Option Nat) (position : Nat)
    (h : View cells answer) : View (placeOther position cells) answer := by
  induction h generalizing position with
  | absent foreign => exact .absent (placeOther_foreign _ _ foreign)
  | exhausted => cases position <;> exact .exhausted
  | hit tail =>
    cases position with
    | zero => exact .hit tail
    | succ n => exact .hit (placeOther_foreign _ n tail)
  | occupied rest ih =>
    cases position with
    | zero => exact .occupied rest
    | succ n => exact .occupied (ih n)

theorem foreign_probe (cells : List Cell) (foreign : Foreign cells) :
    probe cells = none ∨ probe cells = some none := by
  induction cells with
  | nil => exact Or.inl rfl
  | cons cell cells ih =>
    cases cell with
    | vacant => exact Or.inr rfl
    | other => exact ih foreign
    | same row => exact False.elim foreign

/-- Only an exhausted local path can require the authoritative scan. A
directory overflow elsewhere does not change a returned result. -/
theorem lookup_exact (cells : List Cell) (answer : Option Nat) (h : View cells answer) :
    (probe cells).getD answer = answer := by
  induction h with
  | absent foreign =>
    rcases foreign_probe _ foreign with hit | hit <;> simp [hit]
  | exhausted => rfl
  | hit => rfl
  | occupied _ ih => exact ih

end CoreB.OpeningSessionProbe
