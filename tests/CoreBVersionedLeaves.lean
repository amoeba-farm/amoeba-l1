import Std

/-! Given the exact ordered outcomes, produce authenticated leaf values for
many cut points without mutating the published state at every cut. This
recognizes reusable changes in immutable tiles. Admission, FIFO, and the
way writes are derived from accepted outcomes are separate requirements. -/
namespace CoreB.VersionedLeaves

structure Write (K V : Type) where
  position : Nat
  key : K
  value : V

def later (a b : Option V) : Option V :=
  match b with | some v => some v | none => a

theorem later_assoc (a b c : Option V) :
    later (later a b) c = later a (later b c) := by
  cases b <;> cases c <;> rfl

def matchWrite [DecidableEq K] (cut : Nat) (key : K) (write : Write K V) : Option V :=
  if write.position ≤ cut ∧ write.key = key then some write.value else none

def select [DecidableEq K] (cut : Nat) (key : K) (writes : List (Write K V)) :
    Option V :=
  writes.foldl (fun v w => later v (matchWrite cut key w)) none

def use [DecidableEq K] (cut : Nat) (state : K → V) (w : Write K V) : K → V :=
  fun key => (matchWrite cut key w).getD (state key)

def replay [DecidableEq K] (cut : Nat) (initial : K → V) (writes : List (Write K V)) : K → V :=
  writes.foldl (use cut) initial

theorem read_exact [DecidableEq K] (cut : Nat) (key : K) (opening : K → V)
    (writes : List (Write K V)) (prior : Option V) :
    (writes.foldl (fun v w => later v (matchWrite cut key w)) prior).getD (opening key) =
    replay cut (fun k => if k = key then prior.getD (opening k) else opening k) writes key := by
  induction writes generalizing prior opening with
  | nil => simp [replay]
  | cons w tail ih =>
    let before := fun k => if k = key then prior.getD (opening k) else opening k
    have h : use cut before w = (fun k =>
        if k = key then (later prior (matchWrite cut key w)).getD (opening k)
        else (use cut before w) k) := by
      funext k
      by_cases keyeq : k = key
      · subst k
        cases matched : matchWrite cut key w <;> simp [use, before, later, matched]
      · simp [keyeq]
    simp only [replay, List.foldl_cons]
    have rec := ih (fun k => if k = key then opening k else (use cut before w) k)
      (later prior (matchWrite cut key w))
    simp only [if_pos rfl] at rec
    have lift : (fun k => if k = key then
           (later prior (matchWrite cut key w)).getD
              (if k = key then opening k else use cut before w k)
         else if k = key then opening k else use cut before w k) = use cut before w := by
      rw [h]
      funext k
      by_cases eq : k = key <;> simp [eq]
    rw [lift] at rec
    exact rec

theorem read_cut [DecidableEq K] (cut : Nat) (opening : K → V)
    (writes : List (Write K V)) : replay cut opening writes =
      fun key => (select cut key writes).getD (opening key) := by
  funext key
  have h := read_exact cut key opening writes none
  simpa [select] using h.symm

theorem fold_later (vals : List (Option V)) (prior : Option V) :
    vals.foldl later prior = later prior (vals.foldl later none) := by
  induction vals generalizing prior with
  | nil => rfl
  | cons head tail ih =>
    simp only [List.foldl_cons]
    rw [ih (later prior head), ih (later none head), later_assoc]
    cases head <;> rfl

theorem compose [DecidableEq K] (cut : Nat) (key : K)
    (a b : List (Write K V)) :
    select cut key (a ++ b) = later (select cut key a) (select cut key b) := by
  simp only [select, List.foldl_append]
  simp only [← List.foldl_map]
  exact fold_later _ _

theorem root_exact [DecidableEq K] (hash : (K → V) → D) (cut : Nat)
    (opening : K → V) (a b : List (Write K V)) :
    hash (replay cut opening (a++b)) =
    hash (fun k => (later (select cut k a) (select cut k b)).getD (opening k)) := by
  simp [read_cut, compose]

/-- Skipping an intermediate checkpoint can preserve the terminal root while
changing what a client should have observed at the earlier prefix. -/
example : let writes : List (Write Nat Nat) := [⟨1,0,33⟩,⟨2,0,41⟩]
  select 1 0 writes ≠ select 2 0 writes := by decide

#print axioms read_cut
#print axioms compose
#print axioms root_exact
end CoreB.VersionedLeaves
