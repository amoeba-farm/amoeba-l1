import Std
namespace WordFlight

-- Modulo-slot reuse across the bounded window cannot clobber a second live word.
theorem no_collision (base i j : Nat) (hi : i < 4) (hj : j < 4)
    (atSameSlot : (base + i) % 4 = (base + j) % 4) : i = j := by omega

def skipUntilRetry (sameWord sameGeneration : Bool) (issued now : Nat) :=
  sameWord = true ∧ sameGeneration = true ∧ now < issued + 200

theorem expired (same gen : Bool) (issued now : Nat) (due : issued + 200 ≤ now) :
    ¬ skipUntilRetry same gen issued now := by
  rintro ⟨_, _, h⟩
  omega

theorem new_word_or_generation (same gen : Bool) (issued now : Nat)
    (fresh : same = false ∨ gen = false) : ¬ skipUntilRetry same gen issued now := by
  rintro ⟨a, b, _⟩
  rcases fresh with h | h <;> simp_all

-- The earliest missing word always gets a place even if all further words drift.
theorem first_in_window (first words : Nat) (live : first < words) :
    first < min words (first+4) := Nat.lt_min.mpr ⟨live, by omega⟩

end WordFlight
