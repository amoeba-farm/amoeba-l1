import Std

namespace AnchoredPrefix

structure View (E : Type) where
  generation : Nat
  history : List E
  signedEnd : Nat
  durableEnd : Nat
  executedEnd : Nat
  receiptEnd : Nat

-- Inputs are previously checked by the existing validator. A checked signed
-- history includes the parent anchor and the exact selected legacy TermRange.
-- Comparing two checked histories requires the same canonical tape witness.
def AgreesThrough (a b : List E) (n : Nat) : Prop :=
  n ≤ a.length ∧ n ≤ b.length ∧ a.take n = b.take n

def publishEnd (v : View E) : Nat :=
  min v.signedEnd (min v.durableEnd (min v.executedEnd v.receiptEnd))

def Released (old cut i : Nat) : Prop := old ≤ i ∧ i < cut

def CanRelease (v : View E) (ownerGeneration previous i : Nat) : Prop :=
  v.generation = ownerGeneration ∧ Released previous (publishEnd v) i

theorem release_exact (v : View E) (g p i : Nat) :
    CanRelease v g p i ↔
      v.generation = g ∧ p ≤ i ∧ i < v.signedEnd ∧ i < v.durableEnd ∧
      i < v.executedEnd ∧ i < v.receiptEnd := by
  simp [CanRelease, Released, publishEnd, Nat.lt_min]

theorem agree_down {a b : List E} {m n : Nat}
    (h : AgreesThrough a b n) (hm : m ≤ n) : AgreesThrough a b m := by
  obtain ⟨ha, hb, eq⟩ := h
  refine ⟨Nat.le_trans hm ha, Nat.le_trans hm hb, ?_⟩
  have s := congrArg (List.take m) eq
  simpa [List.take_take, Nat.min_eq_left hm] using s

-- Receipt projection can run the full canonical state transition on the exact
-- indexed history, so state dependence across tile boundaries stays explicit.
theorem overlapping_receipt_exact (reply : List E → R) (tape : List E) (v w : View E)
    (hv : AgreesThrough v.history tape v.signedEnd)
    (hw : AgreesThrough w.history tape w.signedEnd)
    (g p q i : Nat) (left : CanRelease v g p i) (right : CanRelease w g q i) :
    reply (v.history.take (i+1)) = reply (w.history.take (i+1)) := by
  have lv := (release_exact v g p i).mp left
  have rv := (release_exact w g q i).mp right
  have a := agree_down hv (show i + 1 ≤ v.signedEnd by omega)
  have b := agree_down hw (show i + 1 ≤ w.signedEnd by omega)
  exact congrArg reply (a.2.2.trans b.2.2.symm)

-- Existing receipt frontier u can consume a new proof ending at b even when
-- its physical work overlaps a previous proof. The emitted index sets exactly
-- partition the new prefix, and no receipt in the overlap is emitted twice.
theorem ordered_release_union {u a b i : Nat} (hu : u ≤ a) (ha : a ≤ b) :
    (Released u a i ∨ Released a b i) ↔ Released u b i := by
  unfold Released
  omega

theorem ordered_release_disjoint (u a b i : Nat) :
    ¬ (Released u a i ∧ Released a b i) := by
  unfold Released
  omega

theorem stale_generation {v : View E} {g p i : Nat} (stale : v.generation ≠ g) :
    ¬ CanRelease v g p i := fun h => stale h.1

-- Perfect range with base G+1, internal width d≥2, and ordinal k cannot
-- use a perfect-width d digest on the G-relative grid. This statement is
-- about labeled intervals and uses no cryptographic injectivity axiom.
theorem shifted_perfect_misses_grid (width k : Nat) (h : 1 < width) :
    (1 + width * k) % width ≠ 0 := by
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h]
  decide

#print axioms release_exact
#print axioms overlapping_receipt_exact
#print axioms ordered_release_union
#print axioms ordered_release_disjoint
#print axioms stale_generation
#print axioms shifted_perfect_misses_grid
end AnchoredPrefix
