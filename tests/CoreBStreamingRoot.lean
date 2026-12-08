import Std

namespace CoreB.StreamingRoot

-- A globally shaped tree is constructed before arrivals. Its leaves carry
-- canonical record ordinals. Child digests can reside on different CTAs.
inductive Tree where
  | leaf (i : Nat)
  | pair (l r : Tree)
  deriving Repr, DecidableEq

def level : List Tree → List Tree
  | a :: b :: rest => .pair a b :: level rest
  | last => last -- global odd node promoted, exactly as in wire_tree

def reduce : Nat → List Tree → List Tree
  | 0, xs => xs
  | n+1, xs => reduce n (level xs)

def depthHash {D : Type} (hash : D → D → D) (records : Nat → D) : Tree → D
  | .leaf i => records i
  | .pair l r => hash (depthHash hash records l) (depthHash hash records r)

def available {D : Type} (hash : D → D → D) (known : Nat → Option D) : Tree → Option D
  | .leaf i => known i
  | .pair l r => do
    let left ← available hash known l
    let right ← available hash known r
    pure (hash left right)

-- Does not assume injectivity or any other cryptographic property.
theorem early_subtree_exact {D : Type} (hash : D → D → D) (known : Nat → Option D)
    (records : Nat → D) (sound : ∀ i d, known i = some d → records i = d) (t : Tree) (out : D)
    (got : available hash known t = some out) : depthHash hash records t = out := by
  induction t generalizing out with
  | leaf i => exact sound i out got
  | pair l r il ir =>
    cases hl : available hash known l with
    | none => simp [available,hl] at got
    | some lv =>
      cases hr : available hash known r with
      | none => simp [available,hl,hr] at got
      | some rv =>
        simp [available,hl,hr] at got
        simp [depthHash,il lv hl,ir rv hr,got]

-- A pinned immutable record extent may only move from unavailable to ready.
-- Once computed, that subtree can be reused across all further arrivals.
theorem cache_stable {D : Type} (hash : D → D → D) (a b : Nat → Option D)
    (grows : ∀ i x, a i = some x → b i = some x) (t : Tree) (x : D)
    (got : available hash a t = some x) : available hash b t = some x := by
  induction t generalizing x with
  | leaf i => exact grows i x got
  | pair l r il ir =>
    cases hl : available hash a l with
    | none => simp [available,hl] at got
    | some lv =>
      cases hr : available hash a r with
      | none => simp [available,hl,hr] at got
      | some rv =>
        simp [available,hl,hr] at got
        simp [available,il lv hl,ir rv hr,got]

-- Naively reducing each arbitrary packet/CTA shard to one local root changes
-- the shape. The right-edge promotion is legal only in the global tree.
def six := (List.range 6).map Tree.leaf
example : reduce 3 six ≠ level (reduce 2 (six.take 3) ++ reduce 2 (six.drop 3)) := by decide
example : reduce 3 six = level (reduce 2 (six.take 4) ++ reduce 2 (six.drop 4)) := by decide

-- Offset/origin headers are outside the request-leaf hash. A root cannot
-- certify byte-identical storage, signed membership, or an archive ACK.
structure Body where
  records : List Nat
  originTable : List Nat
  deriving DecidableEq
def commitment (b : Body) := b.records
example : let a : Body := ⟨[11,22],[0,1]⟩
          let b : Body := ⟨[11,22],[1,0]⟩
          commitment a = commitment b ∧ a ≠ b := by decide

end CoreB.StreamingRoot
