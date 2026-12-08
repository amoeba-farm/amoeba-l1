import CoreBBilateralTick

/-! A candidate drop/capacity mask has no authority. The GPU computes
remaining quantity and maker releases from its tentative per-tick projection,
then validates all chronological free-capacity states. A dropped hot order
that would fill takes the existing canonical fallback in the additive path. -/
namespace CoreB.BilateralCapacityGate
open CoreB.BilateralTick

structure Trial where
  releasedSlots : Nat
  remainder : Nat
  proposedDrop : Bool

def canonicalDrop (slots : Int) (t : Trial) : Bool :=
  decide (0<t.remainder ∧ slots+t.releasedSlots=0)

def change (t : Trial) : Int :=
  (t.releasedSlots:Int)-(if 0<t.remainder ∧ t.proposedDrop=false then 1 else 0)

def check (cap slots : Int) (t : Trial) : Prop :=
  0≤slots+t.releasedSlots ∧ slots+t.releasedSlots≤cap ∧ t.proposedDrop=canonicalDrop slots t

def canonicalNext (slots : Int) (t : Trial) : Int :=
  slots+t.releasedSlots-(if 0<t.remainder ∧ canonicalDrop slots t=false then 1 else 0)

theorem one_pass (cap slots : Int) (t : Trial) (ok : check cap slots t) :
    t.proposedDrop=canonicalDrop slots t ∧ slots+change t=canonicalNext slots t ∧
    0≤canonicalNext slots t ∧ canonicalNext slots t≤cap := by
  rcases ok with ⟨lo,hi,exactBit⟩
  refine ⟨exactBit,?_,?_⟩
  · simp only [change,canonicalNext,exactBit];omega
  · unfold canonicalNext canonicalDrop
    split <;> simp_all <;> omega

def allChecks (cap slots : Int) : List Trial → Prop
  | [] => True
  | t::ts => check cap slots t ∧ allChecks cap (slots+change t) ts

def result (slots : Int) : List Trial → Int × List Bool
  | [] => (slots,[])
  | t::ts =>
    let tail:=result (canonicalNext slots t) ts
    (tail.1,canonicalDrop slots t::tail.2)

theorem full_gate (cap slots : Int) (ts : List Trial) (okay : allChecks cap slots ts) :
    result slots ts = (ts.foldl (fun s t=>s+change t) slots, ts.map Trial.proposedDrop) := by
  induction ts generalizing slots with
  | nil => rfl
  | cons t ts ih =>
    rcases okay with ⟨ok,rest⟩
    have h:=one_pass cap slots t ok
    simp only [result,List.foldl_cons,List.map_cons,←h.2.1,ih _ rest,←h.1]

theorem native_noop_buy (n : Int) (q : Nat) :
    next (.limit .buy q true) n=n ↔ buyFill n q=0 := by simp only [next];omega
theorem native_noop_sell (n : Int) (q : Nat) :
    next (.limit .sell q true) n=n ↔ sellFill n q=0 := by simp only [next];omega

#print axioms full_gate
#print axioms native_noop_buy
#print axioms native_noop_sell
end CoreB.BilateralCapacityGate
