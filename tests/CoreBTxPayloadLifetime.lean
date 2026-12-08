namespace CoreBTxPayloadLifetime

/-- A forward byte reference is live until the consumer passes its ticket. -/
def liveReference (tail head reference owner : Nat) : Prop :=
  tail ≤ reference ∧ reference < owner ∧ owner < head

/-- The writer may reserve tickets only inside a window of one ring capacity. -/
theorem owner_cannot_be_reused {tail head reference owner capacity next : Nat}
    (live : liveReference tail head reference owner) (credit : next < tail + capacity) :
    next < owner + capacity := by
  obtain ⟨left, ordered, _⟩ := live
  omega

/-- Any partially retired prefix that leaves a reference live also leaves its
payload slot live. A wrapped physical index follows the same ticket rule. -/
theorem after_partial_drain {tail head reference owner nextTail : Nat}
    (live : liveReference tail head reference owner) (notRetired : nextTail ≤ reference) :
    liveReference nextTail head reference owner := by
  exact ⟨notRetired, live.2.1, live.2.2⟩

/-- The byte pipe's scatter-gather vector emits the same wire list. -/
theorem flatten_header_body {Byte : Type} (header body : List Byte) :
    [header, body].flatten = header ++ body := by simp

theorem live_slots_distinct {tail capacity i j : Nat}
    (notRetired : tail ≤ i) (ordered : i < j) (available : j < tail + capacity) :
    i % capacity ≠ j % capacity := by
  intro sameSlot
  have capacityPositive : 0 < capacity := by omega
  have divides : i / capacity ≤ j / capacity :=
    (Nat.le_div_iff_mul_le capacityPositive).mpr
      (Nat.le_trans (Nat.div_mul_le_self i capacity) (Nat.le_of_lt ordered))
  have iEq := Nat.mod_add_div i capacity
  have jEq := Nat.mod_add_div j capacity
  rw [sameSlot] at iEq
  have separate : i / capacity < j / capacity := by
    by_cases distinct : i / capacity < j / capacity
    · exact distinct
    · have samePage := Nat.le_antisymm divides (Nat.le_of_not_gt distinct)
      rw [samePage] at iEq
      omega
  have extraSlot : capacity * (i / capacity + 1) ≤ capacity * (j / capacity) :=
    Nat.mul_le_mul_left capacity separate
  rw [Nat.mul_add, Nat.mul_one] at extraSlot
  omega

/-- A reservation in the open ring cannot alias the payload's physical slot. -/
theorem owner_has_distinct_slot {tail head reference owner capacity next : Nat}
    (live : liveReference tail head reference owner)
    (newTicket : head ≤ next) (credit : next < tail + capacity) :
    owner % capacity ≠ next % capacity := by
  exact live_slots_distinct (Nat.le_trans live.1 (Nat.le_of_lt live.2.1))
    (Nat.lt_of_lt_of_le live.2.2 newTicket) credit

#print axioms owner_cannot_be_reused
#print axioms owner_has_distinct_slot
#print axioms after_partial_drain
#print axioms flatten_header_body
end CoreBTxPayloadLifetime
