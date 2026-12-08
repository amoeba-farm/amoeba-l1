import Std

namespace CoreB.FullHeldRoot

structure Part where
  start : Nat
  count : Nat

def selected (part : Part) (admitted : List Leaf) :=
  (admitted.drop part.start).take part.count

theorem full_selection (part : Part) (admitted : List Leaf)
    (first : part.start = 0) (all : part.count = admitted.length) :
    selected part admitted = admitted := by
  simp [selected, first, all]

theorem verify_full_part (commit : List Leaf → Digest) (part : Part) (admitted : List Leaf)
    (stored wanted : Digest) (verified : stored = commit admitted)
    (start : part.start = 0) (count : part.count = admitted.length) :
    (commit ([selected part admitted].flatten) = wanted) ↔ stored = wanted := by
  simp [full_selection part admitted start count, verified]

inductive Tree where
  | leaf (row : Nat)
  | node (left right : Tree)
  deriving DecidableEq

-- A finalized three-leaf tree has a promoted right edge. Appending a
-- fourth leaf closes that edge beside the third leaf.
theorem finalized_part_append_counterexample :
    let a := Tree.leaf 0
    let b := Tree.leaf 1
    let c := Tree.leaf 2
    let d := Tree.leaf 3
    Tree.node (Tree.node (Tree.node a b) c) d ≠
      Tree.node (Tree.node a b) (Tree.node c d) := by decide

theorem partial_selection_counterexample :
    selected ⟨1, 2⟩ ([10, 20, 30] : List Nat) ≠ [10, 20, 30] := by decide

#print axioms verify_full_part
#print axioms finalized_part_append_counterexample

end CoreB.FullHeldRoot
