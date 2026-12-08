import Std

namespace ReceiptTiles

def tile (width index : Nat) := index / width

theorem tile_owns_children (width index child : Nat) (childBound : child < 2) :
    tile (width * 2) (index * 2 + child) = tile width index := by
  have low : (index * 2 + child) / 2 = index := by omega
  unfold tile
  rw [Nat.mul_comm width 2, ← Nat.div_div_eq_div_mul, low]

theorem child_in_complete_level (length index child : Nat)
    (bound : index < length / 2) (childBound : child < 2) :
    index * 2 + child < length := by omega

theorem grid_owner_owns_children (width index child blocks : Nat) (childBound : child < 2) :
    tile (width * 2) (index * 2 + child) % blocks = tile width index % blocks := by
  rw [tile_owns_children width index child childBound]

theorem consecutive_tiles_cover (width index : Nat) :
    width * tile width index + index % width = index := by
  exact Nat.div_add_mod index width

/-- If each tile applies the original pair operation to its own two children,
the next layer agrees at every complete index. No algebraic property of mix
is required. The equality also covers an incomplete rightmost tile. -/
theorem step_eq {Hash : Type} (mix : Hash → Hash → Hash)
    (reference cached : Nat → Hash) (length index width : Nat)
    (inLevel : index < length / 2)
    (cachedEq : ∀ child, child < length →
      tile (width * 2) child = tile width index → cached child = reference child) :
    mix (cached (index * 2)) (cached (index * 2 + 1)) =
      mix (reference (index * 2)) (reference (index * 2 + 1)) := by
  have left := tile_owns_children width index 0 (by decide)
  have right := tile_owns_children width index 1 (by decide)
  have leftBound := child_in_complete_level length index 0 inLevel (by decide)
  have rightBound := child_in_complete_level length index 1 inLevel (by decide)
  rw [cachedEq _ (by simpa using leftBound) (by simpa using left),
      cachedEq _ rightBound right]

/-- A globally aligned parent fully covered by [lower, upper) has both of
its children fully covered, even if a range starts partway through a tile. -/
theorem complete_child (lower upper width index child : Nat)
    (low : lower ≤ (index * 2) * width)
    (high : ((index + 1) * 2) * width ≤ upper)
    (childBound : child < 2) :
    lower ≤ (index * 2 + child) * width ∧
      (index * 2 + child + 1) * width ≤ upper := by
  constructor
  · exact Nat.le_trans low (Nat.mul_le_mul_right width (by omega))
  · exact Nat.le_trans (Nat.mul_le_mul_right width (by omega)) high

end ReceiptTiles
