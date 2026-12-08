import Std

namespace CoreBGroupedReplies

def stride (level : Fin 5) : Nat := 2 ^ level.val

def active (level : Fin 5) (lane : Fin 32) : Bool :=
  lane.val % (2 * stride level) == 0 && lane.val + stride level < 32

/-- Each active parent reads its own two digests before writing its left slot.
An active peer writes neither of these two slots in the same wave. -/
theorem disjoint_writes :
    ∀ level : Fin 5, ∀ left right : Fin 32,
      active level left = true → active level right = true → left ≠ right →
        left.val + stride level ≠ right.val ∧ right.val + stride level ≠ left.val := by
  native_decide

/-- A complete group of 32 selects one already-built level-5 body node. -/
theorem body_node_in_bounds (first count : Nat) (aligned : first % 32 = 0)
    (covered : first + 32 ≤ count) :
    first / 32 < count / 32 := by
  omega

theorem body_group_packet_fit : 64 + 32 * 28 ≤ (1200 : Nat) := by decide

/-- In-order positions can be derived from the committed range and row
number when the original capture passes the equality guard. -/
def reconstructPosition (begin first ordinal : Nat) (applied : Bool) : Nat :=
  if applied then begin + first + ordinal + 1 else 0

theorem position_reuse (begin first ordinal position : Nat) (applied : Bool)
    (checked : position = if applied then begin + first + ordinal + 1 else 0) :
    reconstructPosition begin first ordinal applied = position := by
  exact checked.symm

end CoreBGroupedReplies
