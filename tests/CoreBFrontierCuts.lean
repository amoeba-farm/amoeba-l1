import Std

/-! Checkpoints can replay ordered globally aligned subtrees from one frozen
opening frontier. Absent high peaks are implicit zero bits. The node
constructor is fixed but need not have any algebraic or cryptographic law. -/
namespace CoreB.FrontierCuts

abbrev Frontier (D : Type) := List (Option D)

def carry (node : D → D → D) : Frontier D → D → Frontier D
  | [], d => [some d]
  | none :: rest, d => some d :: rest
  | some left :: rest, d => none :: carry node rest (node left d)

def insertAt (node : D → D → D) : Nat → Frontier D → D → Option (Frontier D)
  | 0, peaks, d => some (carry node peaks d)
  | h+1, [], d => (insertAt node h [] d).map (none :: ·)
  | h+1, none :: rest, d => (insertAt node h rest d).map (none :: ·)
  | _+1, some _ :: _, _ => none

def Aligned : Nat → Frontier D → Prop
  | 0, _ => True
  | _+1, [] => True
  | h+1, none :: rest => Aligned h rest
  | _+1, some _ :: _ => False

theorem lift_bind (node : D → D → D) (h : Nat) (f : Option (Frontier D)) (d : D) :
    (f.map (none :: ·) >>= fun next => insertAt node (h+1) next d) =
    (f >>= fun next => insertAt node h next d).map (none :: ·) := by
  cases f <;> rfl

theorem insert_double (node : D → D → D) (h : Nat) (peaks : Frontier D)
    (left right : D) (ok : Aligned (h+1) peaks) :
    (insertAt node h peaks left >>= fun next => insertAt node h next right) =
    insertAt node (h+1) peaks (node left right) := by
  induction h generalizing peaks with
  | zero =>
    cases peaks with
    | nil => rfl
    | cons peak rest =>
      cases peak <;> simp_all [Aligned, insertAt, carry]
  | succ h ih =>
    cases peaks with
    | nil =>
      change ((insertAt node h [] left).map (none :: ·) >>= fun q => insertAt node (h+1) q right) =
        (insertAt node (h+1) [] (node left right)).map (none :: ·)
      rw [lift_bind, ih [] (by cases h <;> trivial)]
    | cons peak rest =>
      cases peak with
      | none =>
        change ((insertAt node h rest left).map (none :: ·) >>= fun q =>
            insertAt node (h+1) q right) =
          (insertAt node (h+1) rest (node left right)).map (none :: ·)
        rw [lift_bind, ih rest (by simpa [Aligned] using ok)]
      | some d => simp [Aligned] at ok

def extend (node : D → D → D) (cut : List (Nat × D)) (opening : Option (Frontier D)) :
    Option (Frontier D) :=
  cut.foldl (fun p job => p >>= fun peaks => insertAt node job.1 peaks job.2) opening

theorem extend_segmentation (node : D → D → D) (a b : List (Nat × D))
    (opening : Option (Frontier D)) :
    extend node (a ++ b) opening = extend node b (extend node a opening) := by
  simp [extend, List.foldl_append]

theorem replace_children (node : D → D → D) (prior suffix : List (Nat × D))
    (opening peaks : Frontier D) (h : Nat) (left right : D)
    (start : extend node prior (some opening) = some peaks) (aligned : Aligned (h+1) peaks) :
    extend node (prior ++ ((h,left) :: (h,right) :: suffix)) (some opening) =
    extend node (prior ++ ((h+1,node left right) :: suffix)) (some opening) := by
  simp only [extend_segmentation, start]
  unfold extend
  simp only [List.foldl_cons, Option.some_bind]
  have eq := insert_double node h peaks left right aligned
  simpa using congrArg
    (fun front => suffix.foldl
      (fun p j => p >>= fun bin => insertAt node j.1 bin j.2) front) eq

def check (node : D → D → D) (emit : Frontier D → R)
    (cut : List (Nat × D)) (opening : Frontier D) : Option R :=
  (extend node cut (some opening)).map emit

theorem independent_cut (node : D → D → D) (emit : Frontier D → R)
    (a b : List (Nat × D)) (opening middle : Frontier D)
    (got : extend node a (some opening) = some middle) :
    check node emit (a ++ b) opening = check node emit b middle := by
  simp [check, extend_segmentation, got]

/-- Accepted positions are increasing. Their latest position before each
cut can be reduced with max independently of frontier hashes. -/
def maxApplied (opening : Nat) (applied : List Nat) : Nat :=
  applied.foldl max opening

theorem apply_segments (a b : List Nat) (opening : Nat) :
    maxApplied opening (a ++ b) = maxApplied (maxApplied opening a) b := by
  simp [maxApplied, List.foldl_append]

theorem ordered_last (opening last : Nat) (a : List Nat)
    (before : opening ≤ last) (monotone : ∀ x ∈ a, x ≤ last) :
    maxApplied opening (a ++ [last]) = last := by
  rw [apply_segments]
  have bound : maxApplied opening a ≤ last := by
    induction a generalizing opening with
    | nil => exact before
    | cons x xs ih =>
      have hx := monotone x (by simp)
      exact ih (max opening x) (by omega)
        (fun y hy => monotone y (by simp [hy]))
  change max (maxApplied opening a) last = last
  omega

/-- A peak wholly in the opening prefix occupies the same height and
aligned ordinal there. The candidate cut and the opening lie in the same
paired span on the high half of that span. -/
theorem old_peak (width block opening cut : Nat)
    (old : block * (2 * width) + width ≤ opening)
    (before : opening ≤ cut) (inside : cut < (block+1) * (2 * width)) :
    opening / (2 * width) = cut / (2 * width) ∧
      block * (2 * width) + width ≤ cut := by
  have lo : block * (2 * width) ≤ opening := by omega
  have lo' : block * (2 * width) ≤ cut := by omega
  refine ⟨?_, by omega⟩
  rw [Nat.div_eq_of_lt_le lo (by omega), Nat.div_eq_of_lt_le lo' inside]

/-- At a given height, every cut with a boundary-crossing peak refers to
the same globally aligned subtree. Its root can be cached once per height. -/
theorem mixed_peak (width block opening : Nat)
    (cross : block * width < opening ∧ opening < (block+1) * width) :
    opening / width = block := Nat.div_eq_of_lt_le (by omega) cross.2

#print axioms insert_double
#print axioms replace_children
#print axioms independent_cut
#print axioms ordered_last
#print axioms old_peak
#print axioms mixed_peak
end CoreB.FrontierCuts
