import Std

namespace PacketCredit

-- Absolute byte offsets are measured in the original physical kept body.
-- A partial first child provides no access to sibling bytes.
def endAt (head first left right : Nat) : Nat :=
  if left = 0 then 0 else if left = first then head + first + right else head + left

def Candidate (a b limit : Nat) : Prop := a < b ∧ b ≤ limit

theorem partial_first_cannot_cross (head first left right a b : Nat)
    (h : left < first) (sent : Candidate a b (endAt head first left right)) :
    b ≤ head + left := by
  unfold Candidate endAt at sent
  by_cases zero : left = 0
  · simp [zero] at sent; omega
  · rw [if_neg zero] at sent
    by_cases eq : left = first
    · rw [if_pos eq] at sent; omega
    · rw [if_neg eq] at sent; omega

theorem boundary_needs_sibling (head first left right a b : Nat)
    (bounded : left ≤ first) (crosses : head + first < b)
    (sent : Candidate a b (endAt head first left right)) :
    left = first ∧ b - (head + first) ≤ right := by
  unfold Candidate endAt at sent
  by_cases zero : left = 0
  · simp [zero] at sent; omega
  · rw [if_neg zero] at sent
    by_cases eq : left = first
    · rw [if_pos eq] at sent; omega
    · rw [if_neg eq] at sent; omega

structure Repair where
  generation : Nat
  child : Nat
  frame : Nat
  byteEnd : Nat

structure Active where
  generation : Nat
  firstUnsent : Nat
  published : Nat
  granted : Nat
  immutableEnd : Nat

def replayable (a : Active) (r : Repair) (provedInsideChild : Prop) : Prop :=
  r.generation = a.generation ∧ r.frame < a.firstUnsent ∧ r.child < a.published ∧
  r.child < a.granted ∧ r.byteEnd ≤ a.immutableEnd ∧ provedInsideChild

inductive Work where | fresh (frames : Nat) | replay
def cursorAfter (a : Active) (w : Work) (accepted : Bool) : Nat :=
  match w with
  | .fresh n => if accepted then a.firstUnsent+n else a.firstUnsent
  | .replay => a.firstUnsent

theorem replay_never_advances (a : Active) (ok : Bool) :
    cursorAfter a .replay ok = a.firstUnsent := rfl
theorem failed_ring_never_advances (a : Active) (w : Work) :
    cursorAfter a w false = a.firstUnsent := by cases w <;> rfl
theorem old_repair_refused (a : Active) (r : Repair) (p : Prop)
    (old : r.generation ≠ a.generation) : ¬ replayable a r p := fun h => old h.1
theorem replay_is_previously_sent_inside (a : Active) (r : Repair) (p : Prop)
    (legal : replayable a r p) : r.frame < a.firstUnsent ∧ p :=
  ⟨legal.2.1,legal.2.2.2.2.2⟩

-- Stock logical bodies expose only whole native frames until their final
-- partial frame is sealed. The exact first physical child boundary is odd
-- in physical native-frame space. Both guards are present in the example.
def childBytes (n rows : Nat) :=
  if rows=0 then 0 else if rows=n then n*238 else
    ((8+8*n+rows*238)/1200)*1200-(8+8*n)
def cap (other : Nat) := (endAt 65544 (2048*238) (childBytes 2048 2048) (childBytes 6144 other))/1200
example : cap 5 = 460 ∧ cap 6 = 461 ∧ cap 10 = 461 ∧ cap 11 = 462 := by decide
example : (2*231*1200) - (65544 + 2048*238) = 1432 := by decide
example : (461*1200) - (65544 + 2048*238) = 232 := by decide

#print axioms partial_first_cannot_cross
#print axioms boundary_needs_sibling
#print axioms replay_is_previously_sent_inside
#print axioms failed_ring_never_advances
end PacketCredit
