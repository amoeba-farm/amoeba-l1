import Std

namespace CoreB.JointComb

def linear (s h base negKey : Int) := s * base + h * negKey

/-- The two scalar digits can share one table entry. Horner then needs
only the same shift it would have applied to the separate partial sums. -/
theorem combine_column (radix s₀ h₀ s₁ h₁ base negKey : Int) :
    radix * linear s₁ h₁ base negKey + linear s₀ h₀ base negKey =
    linear (radix*s₁+s₀) (radix*h₁+h₀) base negKey := by
  simp only [linear,Int.mul_add,Int.add_mul,Int.mul_assoc]
  omega

theorem simultaneous_negation (s h base negKey : Int) :
    linear (-s) (-h) base negKey = -linear s h base negKey := by
  simp only [linear, Int.neg_mul]
  omega

/-- Signed base-16 digits fit in the 9 by 17 table. Negating both
    digits when the response digit is negative preserves the lookup bound. -/
theorem entry_index (s h : Int) (ls : -8 ≤ s) (us : s ≤ 8)
    (lh : -8 ≤ h) (uh : h ≤ 8) :
    let response := if s < 0 then -s else s
    let challenge := if s < 0 then -h else h
    0 ≤ 17 * response + challenge + 8 ∧ 17 * response + challenge + 8 < 153 := by
  dsimp
  split <;> omega

/-- Independent worker results for even and odd digit columns compose
    componentwise. Apply this while reducing each row of either column. -/
theorem join_columns (e₁ o₁ e₂ o₂ : Int) :
    (16 * o₁ + e₁) + (16 * o₂ + e₂) =
    16 * (o₁ + o₂) + (e₁ + e₂) := by
  omega

#print axioms combine_column
#print axioms simultaneous_negation
#print axioms entry_index
#print axioms join_columns
end CoreB.JointComb
