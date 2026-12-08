import Std
namespace Joint64Guard

structure Generation where
  slot : Nat
  account : Nat
  grant : Nat
  atPosition : Nat
  key : List UInt8
deriving BEq, DecidableEq

structure Lane where
  current : Generation
  snapshot : Generation
  factKey : List UInt8
  active : Bool
  published : Bool
deriving DecidableEq

def Eligible (l : Lane) : Prop := l.active=true ∧ l.published=true ∧
    l.snapshot=l.current ∧ l.factKey=l.current.key
instance (l : Lane) : Decidable (Eligible l) := by unfold Eligible;infer_instance

def agree [Decidable p] (x y : Bool) := if p then x else y

-- Snapshot is bound to the exact grant and fact. The algebraic kernel's
-- finite arithmetic agreement upon eligible arguments is a separate hypothesis.
theorem warp_result (lanes : List Lane) (l : Lane) (mem : l∈lanes)
    (ordinary joint : Lane → Bool)
    (curve : ∀ k, Eligible k → joint k=ordinary k) :
    agree (p:=∀ k∈lanes, Eligible k) (joint l) (ordinary l)=ordinary l := by
  unfold agree
  split
  · rename_i h
    exact curve l (h l mem)
  · rfl

theorem rotated_falls_back (l : Lane) (h : l.snapshot.atPosition≠l.current.atPosition) :
    ¬Eligible l := by
  intro he
  exact h (congrArg Generation.atPosition he.2.2.1)

theorem stale_lane_keeps_whole_warp_ordinary (lanes : List Lane) (l k : Lane)
    (mem : l∈lanes) (stale : ¬Eligible l) (joint ordinary : Lane → Bool) :
    agree (p:=∀ x∈lanes, Eligible x) (joint k) (ordinary k)=ordinary k := by
  have no : ¬∀ x∈lanes, Eligible x := fun h => stale (h l mem)
  simp [agree,no]

-- Publication is a pointer to an immutable completed generation. Publishing
-- another slot changes no bytes inspected by a reader holding this copy.
theorem snapshot_stable {α : Type} (before after : Nat → α) (slot : Nat)
    (noWrite : before slot=after slot) (read : α→Bool) :
    read (before slot)=read (after slot) := congrArg read noWrite

-- A piece has one writer, even across duplicate launches. The publication
-- count covers completed pieces. A claim alone provides no completion credit.
inductive Piece where | empty | owned | complete deriving DecidableEq
def claim : Piece → Piece × Bool
  | .empty => (.owned, true)
  | other => (other, false)
def finish : Piece → Piece × Nat
  | .owned => (.complete, 1)
  | other => (other, 0)

theorem no_second_writer (p : Piece) : (claim (claim p).1).2 = false := by cases p <;> rfl
theorem no_second_credit (p : Piece) : (finish (finish p).1).2 = 0 := by cases p <;> rfl
theorem completed_never_reopened : claim .complete = (.complete,false) := rfl

def finished : List Piece → Nat
  | [] => 0
  | .complete::rest => 1+finished rest
  | _::rest => finished rest

theorem finished_le_length (ps : List Piece) : finished ps ≤ ps.length := by
  induction ps with
  | nil => simp [finished]
  | cons p ps ih => cases p <;> simp [finished] <;> omega

theorem all_finished (ps : List Piece) (full : finished ps=ps.length) :
    ∀ p∈ps, p=Piece.complete := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    have h := finished_le_length ps
    cases p <;> simp [finished] at full ⊢ <;> first | omega | exact ih (by omega)

end Joint64Guard
