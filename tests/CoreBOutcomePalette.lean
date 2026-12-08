import Std

namespace CoreBOutcomePalette

def decode {α : Type} (get : Nat → Option α) (codes : List Nat) : Option (List α) :=
  codes.mapM get

theorem decode_append {α : Type} (get : Nat → Option α) (left right : List Nat) :
    decode get (left ++ right) =
      (decode get left).bind (fun a => (decode get right).map (fun b => a ++ b)) := by
  induction left with
  | nil =>
    simp [decode]
  | cons c left ih =>
    cases hc : get c with
    | none => simp [decode, List.mapM_cons, hc]
    | some a =>
      cases hl : decode get left with
      | none =>
        have h := ih
        simp [hl] at h
        simp [decode, List.mapM_cons, hc] at hl h ⊢
        simp [h, hl]
      | some l =>
        cases hr : decode get right with
        | none =>
          have h := ih
          simp [hl, hr] at h
          simp [decode, List.mapM_cons, hc] at hl h hr ⊢
          simp [h, hl, hr]
        | some r =>
          have h := ih
          simp [hl, hr] at h
          simp [decode, List.mapM_cons, hc] at hl h hr ⊢
          simp [h, hl, hr]

theorem reindex_preserves_every_outcome {α : Type} (old merged : Nat → Option α)
    (reindex : Nat → Nat) (codes : List Nat)
    (agrees : ∀ code ∈ codes, merged (reindex code) = old code) :
    decode merged (codes.map reindex) = decode old codes := by
  induction codes with
  | nil => rfl
  | cons code rest ih =>
    have h := agrees code (by simp)
    have tail := ih (fun c hc => agrees c (List.mem_cons_of_mem _ hc))
    simp only [decode, List.map_cons, List.mapM_cons] at tail ⊢
    simp [h, tail]

theorem checked_concurrent_join {α : Type} (left right merged : Nat → Option α)
    (a b : List Nat) (lindex rindex : Nat → Nat) (leftRows rightRows : List α)
    (la : ∀ code ∈ a, merged (lindex code) = left code)
    (ra : ∀ code ∈ b, merged (rindex code) = right code)
    (ld : decode left a = some leftRows)
    (rd : decode right b = some rightRows) :
    decode merged (a.map lindex ++ b.map rindex) = some (leftRows ++ rightRows) := by
  rw [decode_append, reindex_preserves_every_outcome left merged lindex a la,
      reindex_preserves_every_outcome right merged rindex b ra, ld, rd]
  rfl


inductive Shape where
  | leaf (index : Nat)
  | node (left right : Shape)
  deriving DecidableEq

-- A lone right fringe advances unchanged at each ragged level.
def level : List Shape → List Shape
  | a :: b :: tail => .node a b :: level tail
  | final => final

def levels : Nat → List Shape → List Shape
  | 0, xs => xs
  | n+1, xs => levels n (level xs)

def leaves (first count : Nat) := (List.range count).map (fun i => Shape.leaf (first+i))

def groupedRoot (n : Nat) : List Shape :=
  let roots := (List.range ((n+31)/32)).flatMap (fun g =>
    levels 5 (leaves (g*32) (min 32 (n-g*32))))
  levels 5 roots

/-- For every legal width, the two-stage cache has precisely the same
ordered hash-expression shape as direct reduction of the signed leaves.
No associativity law for a hash and no special padding value are assumed. -/
theorem all_cached_shapes :
    ∀ k : Fin 1024, groupedRoot (k.val+1) = levels 10 (leaves 0 (k.val+1)) := by
  native_decide

end CoreBOutcomePalette
