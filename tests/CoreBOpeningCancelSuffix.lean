import Std

namespace CoreB.OpeningCancelSuffix

/-- A lot includes its maker identity. A filter may delete any subset of the
    untouched suffix while preserving all lots selected by every in-range take. -/
theorem takeExact {α : Type} (before after : List α) (keep : α → Bool)
    (demand : Nat) (covered : demand ≤ before.length) :
    (before ++ after.filter keep).take demand = (before ++ after).take demand := by
  simp only [List.take_append_of_le_length covered]

/-- Exact FIFO intervals inside the common taken-lot sequence are equal. -/
theorem fillInterval {α : Type} (before after : List α) (keep : α → Bool)
    (start stop : Nat) (covered : stop ≤ before.length) :
    ((before ++ after.filter keep).take stop).drop start =
      ((before ++ after).take stop).drop start := by
  rw [takeExact before after keep stop covered]

/-- Choosing which independent cancels actually win distributes over the
    position-ordered list of events. This is the added free-slot prefix term. -/
theorem prefixReleaseAppend (first second : List Nat) (wins : Nat → Bool) :
    ((first ++ second).filter wins).length =
      (first.filter wins).length + (second.filter wins).length := by
  simp

/-- A second owner cancel of a resting maker cannot also win. -/
theorem atMostOneWinner (first second successfulCancel : Nat)
    (a : first = successfulCancel) (b : second = successfulCancel) : first = second := by
  omega

/-- If the canceled maker touches the consumed lots, deleting it can change
    even the first maker identity. -/
example : ([1, 1, 2, 2] : List Nat).take 1 ≠ ([2, 2] : List Nat).take 1 := by decide

#print axioms takeExact
#print axioms fillInterval
#print axioms prefixReleaseAppend
end CoreB.OpeningCancelSuffix
