import Std

/-! A fixed trace supplies the exact posted deltas and tentative checks of a
chunk. Machine representation and both collateral endpoint slacks can each
use this summary. Rejected trials constrain the allowable opening state, but
their tentative arithmetic must never contribute to postedDelta. -/
namespace CoreB.CollateralJoin

structure Chunk where
  postedDelta : Int
  lowerOpening : Int
  upperOpening : Int
  deriving DecidableEq

def accepts (x : Int) (c : Chunk) : Prop := c.lowerOpening ≤ x ∧ x ≤ c.upperOpening

def join (a b : Chunk) : Chunk :=
  ⟨a.postedDelta + b.postedDelta,
   max a.lowerOpening (b.lowerOpening - a.postedDelta),
   min a.upperOpening (b.upperOpening - a.postedDelta)⟩

theorem joins_exact (x : Int) (a b : Chunk) :
    accepts x (join a b) ↔ accepts x a ∧ accepts (x+a.postedDelta) b := by
  simp only [accepts,join,Int.max_le,Int.le_min]
  omega

theorem join_posted (a b : Chunk) :
    (join a b).postedDelta = a.postedDelta + b.postedDelta := rfl

theorem join_assoc (a b c : Chunk) : join (join a b) c = join a (join b c) := by
  cases a; cases b; cases c
  simp only [join, Chunk.mk.injEq]
  omega

def execute : List Chunk → Int → Option Int
  | [], x => some x
  | c::cs, x =>
      if c.lowerOpening ≤ x ∧ x ≤ c.upperOpening
      then execute cs (x+c.postedDelta) else none

theorem replace_adjacent (a b : Chunk) (rest : List Chunk) (x : Int) :
    execute (a::b::rest) x = execute (join a b::rest) x := by
  have h := joins_exact x a b
  change ((join a b).lowerOpening ≤ x ∧ x ≤ (join a b).upperOpening) ↔
    (a.lowerOpening ≤ x ∧ x ≤ a.upperOpening) ∧
    (b.lowerOpening ≤ x + a.postedDelta ∧ x + a.postedDelta ≤ b.upperOpening) at h
  by_cases ha : a.lowerOpening ≤ x ∧ x ≤ a.upperOpening <;>
    by_cases hb : b.lowerOpening ≤ x + a.postedDelta ∧ x + a.postedDelta ≤ b.upperOpening <;>
    simp [execute,ha,hb,h,join_posted,Int.add_assoc]

/-- A binary reduction may choose the grouping. This theorem compares
actual serial checking, including the failure of an infeasible prefix. -/
inductive Tree
  | leaf (c : Chunk)
  | pair (left right : Tree)

def flatten : Tree → List Chunk
  | .leaf c => [c]
  | .pair l r => flatten l ++ flatten r

def reduce : Tree → Chunk
  | .leaf c => c
  | .pair l r => join (reduce l) (reduce r)

theorem append_execute (front back : List Chunk) (x : Int) :
    execute (front++back) x = (execute front x).bind (execute back) := by
  induction front generalizing x with
  | nil => rfl
  | cons c cs ih =>
      change (if c.lowerOpening ≤ x ∧ x ≤ c.upperOpening
        then execute (cs++back) (x+c.postedDelta) else none) = _
      simp only [execute]
      split <;> simp_all [ih]

theorem reduction_exact (t : Tree) (x : Int) :
    execute (flatten t) x = execute [reduce t] x := by
  induction t generalizing x with
  | leaf => rfl
  | pair l r il ir =>
      simp only [flatten,reduce]
      calc
        execute (flatten l ++ flatten r) x = execute ([reduce l] ++ [reduce r]) x := by
          rw [append_execute, append_execute, il]
          cases h : execute [reduce l] x <;> simp [h, ir]
        _ = execute [join (reduce l) (reduce r)] x :=
          replace_adjacent (reduce l) (reduce r) [] x

/-- Net-only validation loses a check on an intermediate collateral draw. -/
example :
    execute [⟨-10,10,100⟩,⟨10,0,100⟩] 5 = none ∧
    execute [⟨0,0,100⟩] 5 = some 5 := by decide

#print axioms joins_exact
#print axioms join_assoc
#print axioms reduction_exact
end CoreB.CollateralJoin
