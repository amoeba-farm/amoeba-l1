import Std
namespace HighSlots
structure S where
  free : Nat
  half : Bool
  holds : List Bool
  deriving DecidableEq, Repr
inductive Event
  | add (tag : Option Nat)
  | take
  | cancel (tag : Nat)
def step (s : S) : Event → S
  | .take => {s with half := !s.half, free := s.free + (if s.half then 1 else 0)}
  | .add tag =>
    let yes := decide (0<s.free)
    {s with free := s.free-(if yes then 1 else 0),
            holds := match tag with | none => s.holds | some i => s.holds.set i yes}
  | .cancel i =>
    {s with free := s.free+(if s.holds[i]?.getD false then 1 else 0), holds := s.holds.set i false}
def rows : List Event := [
  .add none,.add none,.add (some 0),.add (some 1),
  .take,.take,.add (some 2),.add (some 3),
  .add none,.add none,.cancel 0,.cancel 1,
  .take,.take,.cancel 2,.cancel 3]
def epoch (f : Nat) (half : Bool) :=
  rows.foldl step ⟨f,half,[false,false,false,false]⟩

-- This finite statement exhausts all supported incoming *physical* states.
-- It grants no permission to treat unfunded bidders as successful takers.
theorem exact_high_map : ∀ f : Fin 6, ∀ h : Bool,
   epoch f.val h = ⟨max 2 f.val,h,[false,false,false,false]⟩ := by decide

theorem idempotent (f : Nat) : max 2 (max 2 f) = max 2 f := by omega
end HighSlots
