import Std

/-!
Montgomery batch inversion for the projective Z coordinates of independent
Ed25519 signature jobs. A balanced product tree uses one field inversion
and one multiplication per tree edge during distribution. Padded lanes can
supply one. Zero must be isolated if scalar fe_invert(0)=0 is to be preserved
for each lane, even in a batch with both zero and nonzero inputs. These proofs
are over field values. Ref10 limb bounds, canonical output encoding, point
validation and CUDA synchronization are separate implementation obligations.

Run from tensor/ with Lean 4.19.0: lean tests/CoreBBatchInverse.lean
-/
namespace CoreB.BatchInverse

/-- Only the multiplicative field laws used by the algorithm are needed. -/
structure Ops (F : Type) where
  mul : F → F → F
  zero : F
  one : F
  inv : F → F
  assoc : ∀ x y z, mul (mul x y) z = mul x (mul y z)
  comm : ∀ x y, mul x y = mul y x
  one_mul : ∀ x, mul one x = x
  zero_mul : ∀ x, mul zero x = zero
  one_ne_zero : one ≠ zero
  mul_ne_zero : ∀ {x y}, x ≠ zero → y ≠ zero → mul x y ≠ zero
  inv_mul : ∀ {x}, x ≠ zero → mul (inv x) x = one
  inv_zero : inv zero = zero

inductive Tree (F : Type)
  | leaf (v : F)
  | node (left right : Tree F)
  deriving DecidableEq

def leaves : Tree F → List F
  | .leaf v => [v]
  | .node l r => leaves l ++ leaves r

/-- Internal nodes retain their products so descent does constant field work
per edge. Leaves retain the original coordinate for the final zero mask. -/
inductive Cached (F : Type)
  | leaf (coord factor : F)
  | node (product : F) (left right : Cached F)

def value : Cached F → F
  | .leaf _ v | .node v _ _ => v

def build (a : Ops F) (factor : F → F) : Tree F → Cached F
  | .leaf z => .leaf z (factor z)
  | .node l r =>
    let cl := build a factor l
    let cr := build a factor r
    .node (a.mul (value cl) (value cr)) cl cr

/-- Given the inverse of a node's product, multiply by the sibling product
to obtain each child's inverse. The output tree has the original shape. -/
def descend (a : Ops F) (emit : F → F → F) : Cached F → F → Tree F
  | .leaf z _, incoming => .leaf (emit z incoming)
  | .node _ l r, incoming =>
    .node (descend a emit l (a.mul incoming (value r)))
          (descend a emit r (a.mul incoming (value l)))

def mapTree (f : F → G) : Tree F → Tree G
  | .leaf v => .leaf (f v)
  | .node l r => .node (mapTree f l) (mapTree f r)

private theorem inv_unique (a : Ops F) {x u : F}
    (hx : x ≠ a.zero) (hu : a.mul u x = a.one) : u = a.inv x := by
  calc u = a.mul u a.one := by rw [a.comm, a.one_mul]
       _ = a.mul u (a.mul x (a.inv x)) := by rw [a.comm x, a.inv_mul hx]
       _ = a.inv x := by rw [← a.assoc, hu, a.one_mul]

private theorem child_inverse (a : Ops F) {l r parent : F}
    (hl : l ≠ a.zero) (eq : a.mul parent (a.mul l r) = a.one) :
    a.mul parent r = a.inv l := by
  apply inv_unique a hl
  rw [a.assoc, a.comm r, eq]

private theorem product_nonzero (a : Ops F) (factor : F → F) (t : Tree F)
    (nz : ∀ z ∈ leaves t, factor z ≠ a.zero) : value (build a factor t) ≠ a.zero := by
  induction t with
  | leaf z => exact nz z (by simp [leaves])
  | node l r il ir =>
    exact a.mul_ne_zero (il fun z hz => nz z (by simp [leaves, hz]))
      (ir fun z hz => nz z (by simp [leaves, hz]))

/-- With every input factor nonzero, all leaves receive their factors' exact
scalar inverses. Shape equality also fixes every lane's output order. -/
theorem distribute_exact (a : Ops F) (factor : F → F) (emit : F → F → F) (t : Tree F)
    (nz : ∀ z ∈ leaves t, factor z ≠ a.zero) :
    let tree := build a factor t
    descend a emit tree (a.inv (value tree)) =
      mapTree (fun z => emit z (a.inv (factor z))) t := by
  induction t with
  | leaf => rfl
  | node l r il ir =>
    let L := value (build a factor l)
    let R := value (build a factor r)
    have lnz : ∀ z ∈ leaves l, factor z ≠ a.zero := fun z hz => nz z (by simp [leaves, hz])
    have rnz : ∀ z ∈ leaves r, factor z ≠ a.zero := fun z hz => nz z (by simp [leaves, hz])
    have hl : L ≠ a.zero := product_nonzero a factor l lnz
    have hr : R ≠ a.zero := product_nonzero a factor r rnz
    have eq := a.inv_mul (a.mul_ne_zero hl hr)
    have left := child_inverse a hl eq
    rw [a.comm L R] at eq
    have right := child_inverse a hr eq
    rw [a.comm R L] at right
    change Tree.node (descend a emit (build a factor l) (a.mul (a.inv (a.mul L R)) R))
      (descend a emit (build a factor r) (a.mul (a.inv (a.mul L R)) L)) = _
    rw [left, right]
    change Tree.node (descend a emit (build a factor l) (a.inv (value (build a factor l))))
      (descend a emit (build a factor r) (a.inv (value (build a factor r)))) = _
    rw [il lnz, ir rnz]
    rfl

def maskedFactor [DecidableEq F] (a : Ops F) (z : F) := if z = a.zero then a.one else z
def maskedEmit [DecidableEq F] (a : Ops F) (z inverse : F) := if z = a.zero then a.zero else inverse

/-- Replacing each zero by one in the product and restoring that lane to zero
gives the same totalized inverse in every lane for every mix of coordinates. -/
theorem masked_exact [DecidableEq F] (a : Ops F) (t : Tree F) :
    let tree := build a (maskedFactor a) t
    descend a (maskedEmit a) tree (a.inv (value tree)) = mapTree a.inv t := by
  have nz (z : F) : maskedFactor a z ≠ a.zero := by
    by_cases hz : z = a.zero <;> simp_all [maskedFactor, a.one_ne_zero]
  have point : (fun z => maskedEmit a z (a.inv (maskedFactor a z))) = a.inv := by
    funext z
    by_cases hz : z = a.zero <;> simp [maskedEmit, maskedFactor, hz, a.inv_zero]
  simpa only [point] using distribute_exact a (maskedFactor a) (maskedEmit a) t (fun z _ => nz z)

theorem raw_zero_product (a : Ops F) (t : Tree F) (hz : a.zero ∈ leaves t) :
    value (build a id t) = a.zero := by
  induction t with
  | leaf z => simpa [leaves, build, value, eq_comm] using hz
  | node l r il ir =>
    rcases List.mem_append.mp hz with h | h
    · change a.mul _ _ = _
      rw [il h, a.zero_mul]
    · change a.mul _ _ = _
      rw [ir h, a.comm, a.zero_mul]

private theorem distribute_zero (a : Ops F) (t : Tree F) :
    descend a (fun _ v => v) (build a id t) a.zero = mapTree (fun _ => a.zero) t := by
  induction t with
  | leaf => rfl
  | node l r il ir => simp [build, descend, a.zero_mul, mapTree, il, ir]

/-- Unmasked batch inversion returns zero for *every* lane whenever any
input is zero. Nonzero lane results can therefore change when batching. -/
theorem raw_zero_batch (a : Ops F) (t : Tree F) (hz : a.zero ∈ leaves t) :
    let tree := build a id t
    descend a (fun _ v => v) tree (a.inv (value tree)) = mapTree (fun _ => a.zero) t := by
  dsimp only
  rw [raw_zero_product a t hz, a.inv_zero]
  exact distribute_zero a t

end CoreB.BatchInverse
