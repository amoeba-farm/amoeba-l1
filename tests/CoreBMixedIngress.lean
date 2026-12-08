import Std

/-! Scheduling/address arithmetic of one consecutive mixed-body trade run.
The prefix byte address is supplied by previously stored encoded records.
The stride includes the four-byte record length and every signed trade byte.
Grants are scalar; they may change the next run's byte anchor. -/
namespace MixedIngress

structure Batch where
  first : Nat
  offset : Nat
  count : Nat

/-- Both adjacent endpoints must agree, starting from the anchored prefix. -/
inductive Anchored (stride : Nat) : Nat → Nat → List Batch → Prop
  | nil (index offset) : Anchored stride index offset []
  | next {index offset group rest} (positive : 0 < group.count)
      (first : group.first = index) (start : group.offset = offset)
      (tail : Anchored stride (index + group.count) (offset + group.count*stride) rest) :
      Anchored stride index offset (group :: rest)

def total (groups : List Batch) := (groups.map Batch.count).sum

/-- Ordinal plus the start of its half-open encoded byte interval. -/
def scalarRows (stride : Nat) (index offset : Nat) : Nat → List (Nat × Nat)
  | 0 => []
  | n+1 => (index,offset) :: scalarRows stride (index+1) (offset+stride) n

def groupRows (stride : Nat) (group : Batch) :=
  scalarRows stride group.first group.offset group.count

theorem scalar_append (stride index offset a b : Nat) :
    scalarRows stride index offset (a+b) = scalarRows stride index offset a ++
      scalarRows stride (index+a) (offset+a*stride) b := by
  induction a generalizing index offset with
  | zero => simp [scalarRows]
  | succ a ih =>
    simp only [Nat.succ_add, scalarRows, List.cons_append]
    congr 1
    rw [ih, Nat.succ_mul]
    simp [Nat.add_comm, Nat.add_left_comm, Nat.add_assoc]

/-- The ordered list of all independently written addresses equals the literal
scalar walk, irrespective of the subdivisions chosen by UDP grouping. -/
theorem same_scalar_walk {stride index offset groups} (h : Anchored stride index offset groups) :
    (groups.map (groupRows stride)).flatten = scalarRows stride index offset (total groups) := by
  induction h with
  | nil => rfl
  | @next index offset group rest hp hf ho _ ih =>
    simp only [List.map_cons, List.flatten_cons, groupRows, hf, ho, ih]
    change _ = scalarRows _ _ _ (group.count + total rest)
    rw [scalar_append]

theorem follows_anchor {stride index offset groups g} (h : Anchored stride index offset groups)
    (mem : g ∈ groups) : index ≤ g.first ∧ offset ≤ g.offset := by
  induction h with
  | nil => simp at mem
  | @next index offset x xs hp hf ho tail ih =>
    rcases List.mem_cons.mp mem with eq | member
    · subst g; simp [hf,ho]
    · have zv := ih member
      omega

/-- Adjacent groups share a boundary but never overlap in either the
ordinal interval or the encoded-byte interval. -/
theorem disjoint_groups {stride index offset groups} (h : Anchored stride index offset groups) :
    groups.Pairwise (fun a b => a.first+a.count ≤ b.first ∧ a.offset+a.count*stride ≤ b.offset) := by
  induction h with
  | nil => exact .nil
  | next hp hf ho tail ih =>
    apply List.pairwise_cons.mpr
    exact ⟨fun x member => by simpa [hf,ho] using follows_anchor tail member, ih⟩

theorem address_at {stride index offset n : Nat} (j : Fin n) :
    (scalarRows stride index offset n)[j.val]? = some (index+j.val, offset+j.val*stride) := by
  induction n generalizing index offset with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    rcases j with ⟨j,hj⟩
    cases j with
    | zero => simp [scalarRows]
    | succ j =>
      have h : j < n := by omega
      simpa [scalarRows, Nat.succ_mul, Nat.add_comm, Nat.add_left_comm, Nat.add_assoc]
        using ih (index := index+1) (offset := offset+stride) ⟨j,h⟩

theorem rows_fit {stride width size index offset n i : Nat}
    (row : i < n) (ordLimit : index+n ≤ width) (byteLimit : offset+n*stride ≤ size) :
    index+i < width ∧ offset+i*stride+stride ≤ size := by
  have b := Nat.mul_le_mul_right stride (show i+1 ≤ n by omega)
  rw [Nat.add_mul, Nat.one_mul] at b
  omega

#print axioms same_scalar_walk
#print axioms disjoint_groups
#print axioms address_at
#print axioms rows_fit
end MixedIngress
