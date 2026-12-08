import Std

namespace CoreBRepairProgress

def observe (peak range : Nat) := max peak range

theorem later_progress_survives_old_repair (peak oldRange : Nat)
    (laterSeen : oldRange < peak) : oldRange < observe peak oldRange := by
  exact Nat.lt_of_lt_of_le laterSeen (Nat.le_max_left _ _)

theorem combine_independent_receives (peak a b : Nat) :
    observe (observe peak a) b = observe peak (observe a b) := by
  exact Nat.max_assoc _ _ _

theorem repair_reordering_cannot_change_the_witness (peak a b : Nat) :
    observe (observe peak a) b = observe (observe peak b) a := by
  simp only [observe]
  rw [Nat.max_assoc peak a b, Nat.max_assoc peak b a, Nat.max_comm a b]

theorem observe_real_progress (peak incoming oldRange : Nat) (laterSeen : oldRange < incoming) :
    oldRange < observe peak incoming := by
  exact Nat.lt_of_lt_of_le laterSeen (Nat.le_max_right _ _)

#print axioms later_progress_survives_old_repair
#print axioms combine_independent_receives
#print axioms repair_reordering_cannot_change_the_witness
#print axioms observe_real_progress

end CoreBRepairProgress
