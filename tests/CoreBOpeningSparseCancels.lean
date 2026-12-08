import Std

namespace OpeningSparseCancels

structure Maker where
  qty : Nat
  cancel : Option Nat

def consumed (before : Nat) (maker : Maker) : Nat :=
  match maker.cancel with
  | none => maker.qty
  | some deadline => min maker.qty (deadline - before)

def advance (before : Nat) (maker : Maker) : Nat :=
  before + consumed before maker

def ordinary (before : Nat) : List Maker → Nat
  | [] => before
  | maker :: rest => ordinary (advance before maker) rest

structure Tile where
  stockBefore : Nat
  capped : Option (Nat × Nat)

def evaluate (before : Nat) (tile : Tile) : Nat :=
  let start := before + tile.stockBefore
  match tile.capped with
  | none => start
  | some (qty, deadline) => advance start ⟨qty, some deadline⟩

def compact (stockBefore : Nat) : List Maker → List Tile
  | [] => [⟨stockBefore, none⟩]
  | maker :: rest =>
    match maker.cancel with
    | none => compact (stockBefore + maker.qty) rest
    | some deadline => ⟨stockBefore, some (maker.qty, deadline)⟩ :: compact 0 rest

def compactEval (before : Nat) : List Tile → Nat
  | [] => before
  | tile :: rest => compactEval (evaluate before tile) rest

theorem grouped_equal (makers : List Maker) (before stockBefore : Nat) :
    compactEval before (compact stockBefore makers) =
      ordinary (before + stockBefore) makers := by
  induction makers generalizing before stockBefore with
  | nil => rfl
  | cons maker rest ih =>
    rcases maker with ⟨qty, cancel⟩
    cases cancel with
    | none =>
      simp only [compact, ih, ordinary, advance, consumed, Nat.add_assoc]
    | some deadline =>
      simp only [compact, compactEval, evaluate, ih, Nat.add_zero, ordinary]

theorem tile_composition_assoc (a b c : Nat → Nat) :
    (c ∘ b) ∘ a = c ∘ (b ∘ a) := rfl

theorem removed_stock_bound (before : Nat) (m : Maker) : consumed before m ≤ m.qty := by
  cases h : m.cancel <;> simp [consumed, h, Nat.min_le_left]

theorem reconstruct_prefix (before omitted original : Nat) (maker : Maker)
    (consistent : before + omitted = original) :
    advance before maker + (omitted + (maker.qty - consumed before maker)) =
      original + maker.qty := by
  have h := removed_stock_bound before maker
  simp only [advance]
  omega

theorem exact_next_interval (before omitted original : Nat) (maker : Maker)
    (consistent : before + omitted = original) :
    (original - omitted,
      original + maker.qty - (omitted + (maker.qty - consumed before maker))) =
    (before, advance before maker) := by
  have h := reconstruct_prefix before omitted original maker consistent
  congr 1 <;> omega


def canceledMakers : List Maker → Nat
  | [] => 0
  | maker :: rest =>
    (if maker.cancel.isSome then 1 else 0) + canceledMakers rest

theorem tiles_count (makers : List Maker) (stockBefore : Nat) :
    (compact stockBefore makers).length = canceledMakers makers + 1 := by
  induction makers generalizing stockBefore with
  | nil => rfl
  | cons maker rest ih =>
    rcases maker with ⟨qty, cancel⟩
    cases cancel with
    | none => simp [compact, canceledMakers, ih]
    | some deadline =>
      simp [compact, canceledMakers, ih]
      omega

theorem packed_leaf_shape (enter run qty deadline : Nat) :
    let start := enter + run
    advance start ⟨qty, some deadline⟩ =
      if deadline ≤ start then start else
      if start + qty ≤ deadline then start + qty else deadline := by
  dsimp [advance, consumed]
  simp only [Nat.min_def]
  split <;> split <;> (try split) <;> omega

end OpeningSparseCancels
