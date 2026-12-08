import Std

/-! Sparse C2 tree refresh, independent of a particular hash function. Fix a
tree domain (accounts, bids, or asks) and a snapshot. Leaf encodings include
the canonical position and all fields. The parent function receives the
height, position, left digest and right digest in that order; it can implement
the exact domain tags and byte encoding used by the full implementation.

The cache must belong to the matching previous state, and a clean bit must
mean that the encoded leaf is unchanged. A dirty bit may be conservative.
At each level all active child writes must be visible before their parent
reads them. A six-level tree requires 64 logical leaf positions; 32 lanes can
cover these in two groups before reducing their two masks to 32 parents.
-/
namespace CoreB.C2DirtyTree

variable {D : Type}
abbrev Parent (D : Type) := Nat → Nat → D → D → D

def full (join : Parent D) (leaf : Nat → D) : Nat → Nat → D
  | 0, i => leaf i
  | h+1, i => join (h+1) i (full join leaf h (2*i)) (full join leaf h (2*i+1))

def touched (dirty : Nat → Bool) : Nat → Nat → Bool
  | 0, i => dirty i
  | h+1, i => touched dirty h (2*i) || touched dirty h (2*i+1)

/-- Cached values are read only for untouched nodes. -/
def sparse (join : Parent D) (cache : Nat → Nat → D)
    (leaf : Nat → D) (dirty : Nat → Bool) : Nat → Nat → D
  | 0, i => if dirty i then leaf i else cache 0 i
  | h+1, i => if touched dirty (h+1) i then
      join (h+1) i (sparse join cache leaf dirty h (2*i))
                   (sparse join cache leaf dirty h (2*i+1))
    else cache (h+1) i

theorem untouched_eq (join : Parent D) (old fresh : Nat → D) (dirty : Nat → Bool)
    (clean : ∀ i, dirty i = false → old i = fresh i)
    (h i : Nat) (skip : touched dirty h i = false) :
    full join old h i = full join fresh h i := by
  induction h generalizing i with
  | zero => exact clean i skip
  | succ h ih =>
    simp [touched] at skip
    simp [full, ih _ skip.1, ih _ skip.2]

/-- Equality at every cached height and index, for arbitrary ordered,
position-sensitive parent encoding. No injectivity assumption is needed. -/
theorem sparse_eq_full (join : Parent D) (old fresh : Nat → D) (dirty : Nat → Bool)
    (cache : Nat → Nat → D) (valid : ∀ h i, cache h i = full join old h i)
    (clean : ∀ i, dirty i = false → old i = fresh i) (h i : Nat) :
    sparse join cache fresh dirty h i = full join fresh h i := by
  induction h generalizing i with
  | zero =>
    cases bit : dirty i
    · simp [sparse,bit,valid,full,clean i bit]
    · simp [sparse,bit,full]
  | succ h ih =>
    cases bit : touched dirty (h+1) i
    · simpa only [sparse, bit, Bool.false_eq_true, ↓reduceIte, valid] using
        untouched_eq join old fresh dirty clean (h+1) i bit
    · simp [sparse,bit,full,ih]

/-- A leaf path has exactly one binary choice at each internal level. -/
inductive Below : Nat → Nat → Nat → Prop
  | leaf (i) : Below 0 i i
  | left {h i k} : Below h (2*i) k → Below (h+1) i k
  | right {h i k} : Below h (2*i+1) k → Below (h+1) i k

theorem touched_iff (dirty : Nat → Bool) (h i : Nat) :
    touched dirty h i = true ↔ ∃ k, Below h i k ∧ dirty k = true := by
  induction h generalizing i with
  | zero =>
    constructor
    · exact fun bit => ⟨i,.leaf i,bit⟩
    · rintro ⟨k,path,bit⟩; cases path; exact bit
  | succ h ih =>
    simp only [touched, Bool.or_eq_true, ih]
    constructor
    · rintro (⟨k,p,b⟩ | ⟨k,p,b⟩)
      · exact ⟨k,.left p,b⟩
      · exact ⟨k,.right p,b⟩
    · rintro ⟨k,p,b⟩
      cases p with
      | left p => exact Or.inl ⟨_,p,b⟩
      | right p => exact Or.inr ⟨_,p,b⟩

/-- Maximum dependent parent hashes after the leaf digests exist. Independent
child subtrees execute in parallel. A clean subtree uses its cached digest. -/
def parentRounds (dirty : Nat → Bool) : Nat → Nat → Nat
  | 0, _ => 0
  | h+1, i => if touched dirty (h+1) i then
      1 + max (parentRounds dirty h (2*i)) (parentRounds dirty h (2*i+1)) else 0

theorem rounds_le (dirty : Nat → Bool) (h i : Nat) : parentRounds dirty h i ≤ h := by
  induction h generalizing i with
  | zero => simp [parentRounds]
  | succ h ih =>
    simp only [parentRounds]
    split
    · have l := ih (2*i); have r := ih (2*i+1); omega
    · omega

example (dirty : Nat → Bool) : parentRounds dirty 6 0 ≤ 6 := rounds_le _ _ _

end CoreB.C2DirtyTree
