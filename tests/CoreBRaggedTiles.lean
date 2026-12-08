import CoreBChunkedGrid
open CoreB.ChunkedGrid

namespace RaggedTiles

/-- A full even prefix never pairs a left leaf with the first leaf to its right. -/
theorem pair_append_even (left right : List Shape) (even : left.length % 2 = 0) :
    pairRound (left ++ right) = pairRound left ++ pairRound right := by
  match left with
  | [] => rfl
  | [_] => simp at even
  | a :: b :: xs =>
    have hx : xs.length % 2 = 0 := by
      simp only [List.length_cons] at even
      omega
    simpa [pairRound] using congrArg (List.cons (.node a b)) (pair_append_even xs right hx)

/-- A complete 2^h-leaf subtree is separable from any suffix for all h rounds. -/
theorem rounds_append_full (h : Nat) (left right : List Shape) (full : left.length = 2^h) :
    rounds h (left ++ right) = rounds h left ++ rounds h right := by
  induction h generalizing left right with
  | zero => rfl
  | succ h ih =>
    have half : left.length = 2^h * 2 := by simpa [Nat.pow_succ] using full
    simp only [rounds, pair_append_even left right (by omega)]
    apply ih
    rw [round_count, half]
    omega

/-- A partial tile promoted through h levels yields precisely one subtree. -/
theorem tile_one (h : Nat) (xs : List Shape) (pos : 0 < xs.length) (fits : xs.length ≤ 2^h) :
    (rounds h xs).length = 1 := by
  induction h generalizing xs with
  | zero => simp [rounds]; simp at fits; omega
  | succ h ih =>
    apply ih
    · rw [round_count]; omega
    · rw [round_count]; simp [Nat.pow_succ] at fits; omega

/-- Contains one computed subtree for each complete tile and, if present, the
single computed subtree of the ragged tail. -/
def tileRoots (h : Nat) (full : List (List Shape)) (tail : List Shape) :=
  (full.map (rounds h)).flatten ++ rounds h tail

theorem levels_by_tiles (h : Nat) (full : List (List Shape)) (tail : List Shape)
    (aligned : ∀ xs ∈ full, xs.length = 2^h) :
    rounds h (full.flatten ++ tail) = tileRoots h full tail := by
  induction full with
  | nil => simp [tileRoots]
  | cons t ts ih =>
    simp only [List.flatten_cons, List.append_assoc]
    rw [rounds_append_full h t _ (aligned t (by simp))]
    rw [ih (by intro xs hx; exact aligned xs (by simp [hx]))]
    simp [tileRoots]

theorem finish_reference (h : Nat) (xs : List Shape) : streaming (rounds h xs) = streaming xs := by
  induction h generalizing xs with
  | zero => rfl
  | succ h ih => exact (ih (pairRound xs)).trans (pair_preserves xs).symm

/-- The global root of the independently reduced tiles agrees with the root
of the literal full leaf list, including any final partial tile. -/
theorem same_root (h : Nat) (full : List (List Shape)) (tail : List Shape)
    (aligned : ∀ xs ∈ full, xs.length = 2^h) :
    streaming (tileRoots h full tail) = streaming (full.flatten ++ tail) := by
  rw [← levels_by_tiles h full tail aligned, finish_reference]

/-- Six CUDA levels, ceil(n/64) outputs, arbitrary leaf values and all tails. -/
theorem cuda_tile_count (full : List (List Shape)) (tail : List Shape)
    (aligned : ∀ xs ∈ full, xs.length = 64) (short : tail.length ≤ 64) :
    (tileRoots 6 full tail).length = ((full.flatten ++ tail).length + 63)/64 := by
  induction full with
  | nil =>
    simp [tileRoots]
    cases tail with
    | nil => rfl
    | cons x xs =>
      rw [tile_one 6 _ (by simp) (by simpa using short)]
      simp only [List.length_cons] at short ⊢
      omega
  | cons x xs ih =>
    have hx := aligned x (by simp)
    have prior := ih (by intro y hy; exact aligned y (by simp [hy]))
    have one := tile_one 6 x (by omega) (by simpa using Nat.le_of_eq hx)
    simp [tileRoots, List.length_append, one, hx] at prior ⊢
    omega

/-- The CUDA second-stage pair reducer (at most seven levels) and a
one-shot reference reducer (at most 13) have the same result. -/
theorem cuda_root (full : List (List Shape)) (tail : List Shape)
    (aligned : ∀ xs ∈ full, xs.length = 64) (short : tail.length ≤ 64)
    (fits : (full.flatten ++ tail).length ≤ 8192) :
    (rounds 7 (tileRoots 6 full tail)).head? = (rounds 13 (full.flatten ++ tail)).head? := by
  have bound : (tileRoots 6 full tail).length ≤ 128 := by
    rw [cuda_tile_count full tail aligned short]
    omega
  rw [grid_correct 7 _ (by simpa using bound), grid_correct 13 _ (by simpa using fits)]
  apply same_root
  simpa using aligned

/-- The direct complete-body pin check for any non-power-of-two size: the
wire reducer's checked root has the same digest as a sequential push-by-leaf
into an initially empty stack, followed by the low-to-high finish fold. -/
theorem checked_single_part_root {α : Type} (leaf : Nat → α) (hash : α → α → α)
    (xs : List Shape) (fits : xs.length ≤ 8192) :
    (rounds 13 xs).head?.map (digest leaf hash) =
      (streaming xs).map (digest leaf hash) :=
  congrArg (Option.map (digest leaf hash)) (grid_correct 13 xs (by simpa using fits))

#print axioms checked_single_part_root
#print axioms cuda_root
#print axioms same_root
#print axioms cuda_tile_count
end RaggedTiles
