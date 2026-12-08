import Std

namespace SpanPrefix

-- One successful claimant scans from the previously published tile boundary.
def expose (ready : Nat → Bool) : Nat → Nat → Nat
  | 0, start => start
  | fuel + 1, start =>
    if ready start then expose ready fuel (start + 1) else start

theorem publishedPrefix (ready : Nat → Bool) (fuel start : Nat) :
    start ≤ expose ready fuel start ∧ expose ready fuel start ≤ start+fuel ∧
    (∀ i, start ≤ i → i < expose ready fuel start → ready i = true) := by
  induction fuel generalizing start with
  | zero => simp [expose]; omega
  | succ fuel ih =>
    cases h : ready start with
    | false => simp [expose,h]; omega
    | true =>
      obtain ⟨lo,hi,ok⟩ := ih (start+1)
      simp only [expose,h,ite_true]
      refine ⟨by omega,by omega,?_⟩
      intro i lower upper
      by_cases e : i=start
      · simpa [e] using h
      · exact ok i (by omega) upper

-- Prior failed nonblocking claims cannot strand work after the ordered finalizer.
theorem drains (ready : Nat → Bool) (fuel start : Nat)
    (full : ∀ i, start ≤ i → i < start+fuel → ready i = true) :
    expose ready fuel start = start+fuel := by
  induction fuel generalizing start with
  | zero => simp [expose]
  | succ fuel ih =>
    have r := full start (by omega) (by omega)
    simp only [expose,r,ite_true]
    rw [ih (start+1) (by intro i lo hi; exact full i (by omega) (by omega))]
    omega

-- The forward payload owner of a reference must be inside the *same released stripe*.
theorem ownerInStripe (base run peers peer offset : Nat)
    (member : peer < peers) (within : offset < run) :
    base+peer*run+offset ≤ base+(peers-1)*run+offset ∧
    base+(peers-1)*run+offset < base+peers*run := by
  have m : peer ≤ peers-1 := by omega
  have n := Nat.mul_le_mul_right run m
  have e : peers=(peers-1)+1 := by omega
  have last : peers*run=(peers-1)*run+run := by
    conv => lhs; rw [e, Nat.add_mul, Nat.one_mul]
  omega

-- In a batch no greater than one free circumference, each private ticket owns a distinct slot.
def slot (base cap ofs : Nat) : Nat :=
  if base+ofs < cap then base+ofs else base+ofs-cap

theorem slotModulo (b c x : Nat) (base : b<c) (inside : x<c) :
    slot b c x = (b+x)%c := by
  unfold slot
  split
  · rename_i h; exact (Nat.mod_eq_of_lt h).symm
  · rename_i h
    rw [Nat.mod_eq_sub_mod (by omega : c≤b+x), Nat.mod_eq_of_lt (by omega : b+x-c<c)]

theorem privateSlots (b c x y : Nat) (left : x<c) (right : y<c)
    (same : slot b c x=slot b c y) : x=y := by
  unfold slot at same
  split at same <;> split at same <;> omega

end SpanPrefix
