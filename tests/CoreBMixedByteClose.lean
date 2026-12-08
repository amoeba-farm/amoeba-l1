import Std
namespace MixedByteClose

-- The held datagram is not popped at sealing. Sealing changes only the
-- partition of earlier accepted records; a subsequent admission appends the
-- packet exactly once to the flattened signed-byte sequence.
def visible {α : Type} (closed : List (List α)) (openRows : List α) :=
  closed.flatten ++ openRows

theorem sealingPreserves {α : Type} (closed : List (List α)) (openRows : List α) :
    visible (closed ++ [openRows]) [] = visible closed openRows := by
  simp [visible]

theorem retryExact {α : Type} (closed : List (List α)) (openRows datagram : List α) :
    visible (closed ++ [openRows]) datagram = visible closed openRows ++ datagram := by
  simp [visible]

-- For a body capacity C, reverse-offset scratch ends at the original payload
-- start. Offsets are materialized immediately before the reverse array.
theorem geometry (a cap n bytes : Nat) (width : n ≤ cap) :
    a + 8*(cap-n) + 8 + 8*n + bytes = a + 8 + 8*cap + bytes ∧
    a + 8*(cap-n) + 8 + 4*n = (a + 8 + 8*cap) - 4*n := by omega

-- Only future source positions move. A predecessor's published and committed
-- anchor coordinates, including the open range's start, remain invariant.
def shifted (positions : Nat → Nat) (k delta : Nat) (i : Nat) :=
  if i ≤ k then positions i else positions i - delta

theorem preservesKnown (positions : Nat → Nat) (k delta i : Nat) (h : i ≤ k) :
    shifted positions k delta i = positions i := by simp [shifted,h]

-- Interpreting this later short range as the next range fails its parent check.
example : (let lastKnown := 100
           let firstShortWidth := 40
           let secondShortWidth := 30
           let laterBegin := lastKnown + firstShortWidth
           let laterEnd := laterBegin + secondShortWidth
           laterEnd < lastKnown + 100 ∧ laterBegin ≠ lastKnown) := by decide

end MixedByteClose
