import Std

namespace RepairWave
structure State where
  -- Each list contains set-bit indices of that frozen range/word, lowest first.
  tasks : List (List Nat)
  legacy : List Nat
  turn : Nat
  nextTicket : Nat
  room : Nat
  deriving BEq, Repr, DecidableEq
structure Emit where
  slot : Nat
  bit : Nat
  ticket : Nat
  deriving BEq, Repr, DecidableEq

def select (s : State) : Option (Emit × State) := do
  if s.room == 0 then none else
  let i := ((List.range 4).map (fun j => (s.turn + j) % 4)).find?
    (fun j => !(s.tasks[j]?.getD []).isEmpty)
  let slot := i.getD 4
  let bits := if slot == 4 then s.legacy else s.tasks[slot]?.getD []
  let bit ← bits.head?
  let sx := {s with nextTicket := s.nextTicket + 1, room := s.room - 1 }
  let next := if slot == 4 then {sx with legacy := bits.drop 1} else
    {sx with tasks := s.tasks.set slot (bits.drop 1), turn := (slot+1)%4}
  return (⟨slot, bit, s.nextTicket⟩, next)

def plan : Nat → State → List Emit × State
  | 0, s => ([],s)
  | n+1,s => match select s with
    | none => ([],s)
    | some (r,t) => let (rs,u) := plan n t; (r::rs,u)

def thenPlan (a : List Emit × State) (next : State → List Emit × State) : List Emit × State :=
  let r := next a.2; (a.1 ++ r.1, r.2)

theorem stuck (s : State) (h : select s = none) (n : Nat) : plan n s = ([],s) := by
  cases n <;> simp [plan,h]
theorem add (a b : Nat) (s : State) :
    plan (a+b) s = thenPlan (plan a s) (plan b) := by
  induction a generalizing s with
  | zero => simp [plan,thenPlan]
  | succ a ih =>
    rw [Nat.succ_add]
    cases h : select s with
    | none => simp [plan,h,stuck s h b,thenPlan]
    | some pair =>
      obtain ⟨r,t⟩ := pair
      simp only [plan,h,ih t,thenPlan]
      cases plan a t with | mk pre t' =>
        cases plan b t' <;> rfl

def chunks : Nat → State → List Emit × State
  | 0,s => ([],s)
  | n+1,s => thenPlan (plan 8 s) (chunks n)

theorem chunk (n : Nat) (s : State) : chunks n s = plan (8*n) s := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    simp only [chunks,Nat.mul_succ]
    rw [Nat.add_comm (8*n) 8,add]
    simp only [thenPlan,ih]

theorem eight_turns_same (s : State) : chunks 8 s = plan 64 s := chunk 8 s

example : (plan 64 ⟨[[0,3],[5],[],[63]],[7,60],3,14,4⟩).1 =
    [⟨3,63,14⟩,⟨0,0,15⟩,⟨1,5,16⟩,⟨0,3,17⟩] := by native_decide
example : (plan 64 ⟨[[],[],[],[]],[7,60],2,19,1⟩) =
    ([⟨4,7,19⟩], ⟨[[],[],[],[]],[60],2,20,0⟩) := by native_decide
end RepairWave
