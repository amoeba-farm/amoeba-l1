import Std

namespace WordContinuation

structure Stamp where
  range : Nat
  generation : Nat
deriving DecidableEq

def ready (selected : Bool) (old current : Stamp) (w : Nat) (wanted present : Nat → Prop) : Prop :=
  selected = true ∧ old = current ∧ ∀ i, i / 64 = w → wanted i → present i

def eligible (due early : Prop) := due ∨ early

theorem retry_still_eligible (due early : Prop) (h : due) : eligible due early := Or.inl h

theorem lost_bit_keeps_timer (due : Prop) (selected : Bool) (a b : Stamp)
    (w i : Nat) (wanted present : Nat → Prop)
    (wi : i / 64 = w) (req : wanted i) (lost : ¬ present i) :
    eligible due (ready selected a b w wanted present) ↔ due := by
  constructor
  · rintro (h | ⟨_, _, done⟩)
    · exact h
    · exact (lost (done i wi req)).elim
  · exact Or.inl

theorem recycled_keeps_timer (due : Prop) (selected : Bool) (a b : Stamp)
    (different : a ≠ b) (w : Nat) (wanted present : Nat → Prop) :
    eligible due (ready selected a b w wanted present) ↔ due := by
  constructor
  · rintro (h | ⟨_, eq, _⟩)
    · exact h
    · exact (different eq).elim
  · exact Or.inl

-- The first request names every missing valid bit of the earliest missing word.
-- In one generation the receive bitmap only gains bits, including duplicates.
theorem next_word_strict (w i : Nat) (before after : Nat → Prop)
    (earlier : ∀ j, j / 64 < w → before j)
    (monotone : ∀ j, before j → after j)
    (covered : ∀ j, j / 64 = w → ¬ before j → after j)
    (missing : ¬ after i) : w < i / 64 := by
  have lower : ¬ i / 64 < w := fun h => missing (monotone i (earlier i h))
  have unequal : i / 64 ≠ w := fun h => missing (covered i h (fun old => missing (monotone i old)))
  omega

end WordContinuation
