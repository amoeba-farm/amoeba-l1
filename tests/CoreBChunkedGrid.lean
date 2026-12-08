import Std

/-! Exact tree-shape comparison for every queue length, specialized below to
the 4096-slot FIFO and its 32-record chunks. Leaves retain their distinct FIFO chunk ordinals; nodes retain their
left and right children. No property of the hash function is assumed. -/
namespace CoreB.ChunkedGrid

inductive Shape
  | leaf (ordinal : Nat)
  | node (left right : Shape)
  deriving DecidableEq

/-- The reference's streaming, low-bit-first stack of perfect subtrees. -/
def push (item : Shape) : List (Option Shape) → List (Option Shape)
  | [] => [some item]
  | none :: rest => some item :: rest
  | some older :: rest => none :: push (.node older item) rest

def foldPeak (acc p : Option Shape) : Option Shape :=
  match p, acc with
  | none, _ => acc
  | some t, none => some t
  | some t, some right => some (.node t right)

def streaming (leaves : List Shape) : Option Shape :=
  (leaves.foldl (fun peaks leaf => push leaf peaks) []).foldl foldPeak none

/-- Adjacent child pairs hash at the current height; an odd child advances. -/
def pairRound : List Shape → List Shape
  | a :: b :: rest => (.node a b) :: pairRound rest
  | rest => rest

def rounds : Nat → List Shape → List Shape
  | 0, leaves => leaves
  | r + 1, leaves => rounds r (pairRound leaves)

theorem fold_push (t : Shape) (peaks : List (Option Shape)) :
    (push t peaks).foldl foldPeak none = peaks.foldl foldPeak (some t) := by
  induction peaks generalizing t with
  | nil => rfl
  | cons p ps ih =>
    cases p with
    | none => rfl
    | some older => simpa [push, foldPeak] using ih (.node older t)

def collect (peaks : List (Option Shape)) (leaves : List Shape) :=
  leaves.foldl (fun p t => push t p) peaks

/-- Removing one empty low peak halves the number of equal-width leaves
represented by the remaining peaks. An unpaired final leaf folds last. -/
theorem pair_collect (peaks : List (Option Shape)) (leaves : List Shape) :
    (collect (none :: peaks) leaves).foldl foldPeak none =
    (collect peaks (pairRound leaves)).foldl foldPeak none := by
  match leaves with
  | [] => rfl
  | [a] => exact (fold_push a peaks).symm
  | a :: b :: rest => exact pair_collect (push (.node a b) peaks) rest

theorem pair_preserves (leaves : List Shape) : streaming leaves = streaming (pairRound leaves) := by
  have h := pair_collect [] leaves
  cases leaves with
  | nil => rfl
  | cons a rest => exact h

theorem round_count (leaves : List Shape) : (pairRound leaves).length = (leaves.length + 1) / 2 := by
  match leaves with
  | [] => rfl
  | [a] => simp [pairRound]
  | a :: b :: rest =>
    have h := round_count rest
    simp only [pairRound, List.length_cons]
    omega

theorem grid_correct (r : Nat) (leaves : List Shape) (fits : leaves.length ≤ 2 ^ r) :
    (rounds r leaves).head? = streaming leaves := by
  induction r generalizing leaves with
  | zero =>
    cases leaves with
    | nil => rfl
    | cons a rest =>
      cases rest with
      | nil => rfl
      | cons b rest => simp at fits
  | succ r ih =>
    rw [rounds, pair_preserves leaves]
    exact ih _ (by rw [round_count]; simp only [Nat.pow_succ] at fits; omega)

def grid (leaves : List Shape) : Option Shape := (rounds 7 leaves).head?

def ordinals (count : Nat) : List Shape := (List.range count).map Shape.leaf

/-- Every queue length supported by the engine has the reference parent shape,
including the empty queue and the partial final subtree. -/
theorem equalShapes : ∀ n : Fin 129, grid (ordinals n) = streaming (ordinals n) := by
  intro n
  apply grid_correct
  change (ordinals n).length ≤ 128
  simp [ordinals]
  omega

def digest {α : Type} (chunk : Nat → α) (hash : α → α → α) : Shape → α
  | .leaf i => chunk i
  | .node l r => hash (digest chunk hash l) (digest chunk hash r)

theorem sameQueueRoot {α : Type} (chunk : Nat → α) (hash : α → α → α)
    (n : Fin 129) :
    (grid (ordinals n)).map (digest chunk hash) =
    (streaming (ordinals n)).map (digest chunk hash) :=
  congrArg (Option.map (digest chunk hash)) (equalShapes n)

/-- With a checked head at distance count-1 from the tail, tail distance
determines both the ordinal and offset of every record in that price. -/
theorem recordAddress (count distance : Nat) (inside : distance < count) :
    let r := count - 1 - distance
    r / 32 < (count + 31) / 32 ∧
    r / 32 * 32 + r % 32 = r ∧ r % 32 < 32 ∧ r + distance + 1 = count := by
  dsimp
  omega

end CoreB.ChunkedGrid
