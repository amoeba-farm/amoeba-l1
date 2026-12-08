import Std

namespace OccupancySummary

def word (price : Nat) : Nat := price / 64

def occupied (live : Nat → Prop) (w : Nat) : Prop :=
  ∃ price, live price ∧ word price = w

def openPrice (live : Nat → Prop) (price x : Nat) : Prop :=
  x = price ∨ live x

def closePrice (live : Nat → Prop) (price x : Nat) : Prop :=
  x ≠ price ∧ live x

theorem open_one_word (live : Nat → Prop) (price w : Nat) :
    occupied (openPrice live price) w ↔ w = word price ∨ occupied live w := by
  constructor
  · rintro ⟨p, hp, hw⟩
    rcases hp with rfl | hp
    · exact Or.inl hw.symm
    · exact Or.inr ⟨p, hp, hw⟩
  · rintro (rfl | ⟨p, hp, hw⟩)
    · exact ⟨price, Or.inl rfl, rfl⟩
    · exact ⟨p, Or.inr hp, hw⟩

theorem close_preserves_other_words (live : Nat → Prop) (price w : Nat)
    (different : w ≠ word price) :
    occupied (closePrice live price) w ↔ occupied live w := by
  constructor
  · rintro ⟨p, hp, hw⟩
    exact ⟨p, hp.2, hw⟩
  · rintro ⟨p, hp, hw⟩
    refine ⟨p, ⟨?_, hp⟩, hw⟩
    intro same
    subst p
    exact different hw.symm

theorem smaller_words_precede (p q : Nat) (lt : word p < word q) : p < q := by
  simp only [word] at lt
  omega

theorem first_exact (live : Nat → Prop) (w p : Nat)
    (hp : live p) (in_word : word p = w)
    (first_word : ∀ j, occupied live j → w ≤ j)
    (first_bit : ∀ q, live q → word q = w → p ≤ q) :
    live p ∧ ∀ q, live q → p ≤ q := by
  refine ⟨hp, ?_⟩
  intro q hq
  have h := first_word (word q) ⟨q, hq, rfl⟩
  rcases Nat.eq_or_lt_of_le h with same | after
  · exact first_bit q hq same.symm
  · have lt : word p < word q := in_word ▸ after
    exact Nat.le_of_lt (smaller_words_precede p q lt)

theorem last_exact (live : Nat → Prop) (w p : Nat)
    (hp : live p) (in_word : word p = w)
    (last_word : ∀ j, occupied live j → j ≤ w)
    (last_bit : ∀ q, live q → word q = w → q ≤ p) :
    live p ∧ ∀ q, live q → q ≤ p := by
  refine ⟨hp, ?_⟩
  intro q hq
  have h := last_word (word q) ⟨q, hq, rfl⟩
  rcases Nat.eq_or_lt_of_le h with same | before
  · exact last_bit q hq same
  · have lt : word q < word p := in_word ▸ before
    exact Nat.le_of_lt (smaller_words_precede q p lt)

end OccupancySummary
