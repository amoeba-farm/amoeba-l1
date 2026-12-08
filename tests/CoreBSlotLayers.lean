import Std

namespace SlotLayers

structure Interval where
  start : Nat
  release : Nat
deriving DecidableEq, Repr

/-- Choose the first available virtual slot and occupy it until this interval releases. -/
def place (row : Interval) : List Nat → Option Nat × List Nat
  | [] => (none, [])
  | ready :: rest =>
    if ready ≤ row.start then (some 0, row.release :: rest)
    else
      let (owner, after) := place row rest
      (owner.map (· + 1), ready :: after)

def schedule (slots : List Nat) : List Interval → List (Option Nat)
  | [] => []
  | row :: tail =>
    let (owner, next) := place row slots
    owner :: schedule next tail

/-- Earlier virtual slots can accept intervals without consulting later slots.
    Save which rows this slot accepted and pass the rest to the next slot. -/
def peel (ready : Nat) : List Interval → List Bool × List Interval
  | [] => ([], [])
  | row :: tail =>
    if ready ≤ row.start then
      let (picked, rest) := peel row.release tail
      (true :: picked, rest)
    else
      let (picked, rest) := peel ready tail
      (false :: picked, row :: rest)

def merge : List Bool → List (Option Nat) → List (Option Nat)
  | [], _ => []
  | true :: flags, rest => some 0 :: merge flags rest
  | false :: flags, k :: rest => k.map (· + 1) :: merge flags rest
  | false :: flags, [] => none :: merge flags []

theorem peel_exact (rows : List Interval) (ready : Nat) (rest : List Nat) :
    schedule (ready :: rest) rows = merge (peel ready rows).1 (schedule rest (peel ready rows).2) := by
  induction rows generalizing ready rest with
  | nil => rfl
  | cons row tail ih =>
    by_cases h : ready ≤ row.start
    · simpa [schedule, place, peel, h, merge] using
        congrArg (List.cons (some 0)) (ih row.release rest)
    · cases q : place row rest with
      | mk owner next =>
        simpa [schedule, place, peel, h, q, merge] using
          congrArg (List.cons (owner.map (· + 1))) (ih ready next)

end SlotLayers

namespace SlotLayers

/-- Lower priority slots cannot change any choice in the first k slots. -/
def project (k : Nat) (assignment : Option Nat) : Option Nat :=
  assignment.bind fun n => if n < k then some n else none

theorem project_zero (a : Option Nat) : project 0 a = none := by
  cases a <;> simp [project]

theorem project_succ_lift (k : Nat) (a : Option Nat) :
    project (k + 1) (a.map (· + 1)) = (project k a).map (· + 1) := by
  cases a with
  | none => rfl
  | some n =>
    by_cases e : n < k
    · simp [project,e,Nat.add_lt_add_right e 1]
    · have f : ¬n+1 < k+1 := by omega
      simp [project,e,f]

theorem place_prefix (row : Interval) (slots : List Nat) (k : Nat) :
    place row (slots.take k) =
      (project k (place row slots).1, (place row slots).2.take k) := by
  induction slots generalizing k with
  | nil => simp [place,project]
  | cons ready rest ih =>
    cases k with
    | zero => simp [place,project_zero]
    | succ k =>
      by_cases e : ready ≤ row.start
      · simp [place,e,project]
      · cases q : place row rest with
        | mk owner next =>
          have h := ih k
          rw [q] at h
          simp [place,e,h,q,project_succ_lift]

theorem choose_capacity_late (rows : List Interval) (slots : List Nat) (k : Nat) :
    schedule (slots.take k) rows = (schedule slots rows).map (project k) := by
  induction rows generalizing slots with
  | nil => rfl
  | cons row rest ih =>
    simp only [schedule, place_prefix]
    rw [ih]
    cases q : place row slots <;> simp [q]

end SlotLayers
