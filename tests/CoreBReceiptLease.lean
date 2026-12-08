import Std
namespace ReceiptLease

/- A SHA leaf of an accepted row includes the assigned market position.
   Supply fact → position → digest, allowing control and fill outcomes too. -/
def record (leaf : α → Nat → β) : Nat → List (Option α) → List β
  | _, [] => []
  | pos, none :: xs => record leaf pos xs
  | pos, some a :: xs => leaf a pos :: record leaf (pos+1) xs

def applied : List (Option α) → Nat
  | [] => 0
  | none :: xs => applied xs
  | some _ :: xs => 1 + applied xs

theorem partition_exact (leaf : α → Nat → β) (a b : List (Option α)) (first : Nat) :
    record leaf first (a ++ b) =
      record leaf first a ++ record leaf (first + applied a) b := by
  induction a generalizing first with
  | nil => simp [applied,record]
  | cons h t ih =>
    cases h with
    | none => simp [record,applied,ih]
    | some a =>
      simp [record,applied,ih,Nat.add_assoc]

-- An independently prepared right tile cannot retain its former positions
-- when the left tile loses an admission, even with byte-identical right inputs.
example : record (fun (_ : Unit) p => p) 9 [none,some ()] ≠
    record (fun (_ : Unit) p => p) 10 [some ()] := by decide
end ReceiptLease

namespace ReceiptLease

inductive Row where
  | take | dropAtCapacity
  deriving DecidableEq

/-- A take consumes one unit of the opening FIFO. A capacity-dropped passive
    order still occupies an admitted position but has no book effect. -/
def bookStep (fifo : List Nat) : Option Row → List Nat
  | some .take => fifo.drop 1
  | _ => fifo

/-- Both choices remove one admission in the first tile. Every subsequent
    tile can have the same membership and the same incoming position, while
    the very first common taker still receives a different maker. -/
theorem equal_counts_different_next_maker :
    let left : List (Option Row) := [none, some .dropAtCapacity]
    let right : List (Option Row) := [some .take, none]
    applied left = applied right ∧
      (left.foldl bookStep [41,42]).head? = some 41 ∧
      (right.foldl bookStep [41,42]).head? = some 42 := by decide

theorem equal_prefix_for_common_suffix (a b tail : List (Option α))
    (same : applied a = applied b) (start : Nat) (leaf : α → Nat → β) :
    record leaf (start + applied a) tail = record leaf (start + applied b) tail := by
  rw [same]

end ReceiptLease
