import Std

namespace SharedNormalization

variable {F : Type} (mul : F → F → F) (one : F)
variable [Std.Associative mul] [Std.Commutative mul]
local infixl:70 " *ₚ " => mul

/-- A shared inverse of a group of products gives the same inverse for one
    denominator as inverting that denominator in isolation. `left` and `right`
    are the products of the other denominators before and after that row. -/
theorem same_inverse
    (identity : ∀ x, one *ₚ x = x)
    (left denominator right shared individual : F)
    (all : (left *ₚ denominator *ₚ right) *ₚ shared = one)
    (single : denominator *ₚ individual = one) :
    left *ₚ shared *ₚ right = individual := by
  calc
    left *ₚ shared *ₚ right = one *ₚ (left *ₚ shared *ₚ right) := (identity _).symm
    _ = (denominator *ₚ individual) *ₚ (left *ₚ shared *ₚ right) := by rw [single]
    _ = ((left *ₚ denominator *ₚ right) *ₚ shared) *ₚ individual := by ac_rfl
    _ = one *ₚ individual := by rw [all]
    _ = individual := identity _

/-- An inactive lane supplies one and therefore doesn't alter its partner's
    product even when it has no projective coordinates. -/
theorem skip_inactive (identity : ∀ x, one *ₚ x = x) (left right : F) :
    left *ₚ one *ₚ right = left *ₚ right := by
  calc
    left *ₚ one *ₚ right = (one *ₚ left) *ₚ right := by ac_rfl
    _ = left *ₚ right := by rw [identity]

end SharedNormalization
