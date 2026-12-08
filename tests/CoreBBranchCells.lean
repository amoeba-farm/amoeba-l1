import Std

/-! Adaptive affordability decisions with fixed noncash opening state. At each
node the effects of the ancestor path are fixed. A check on one account
therefore compares its opening cash to one derived threshold. Future nodes
and thresholds may depend on ALL prior outcomes. -/
namespace CoreB.BranchCells

structure Test where
  account : Nat
  threshold : Int
  yes : Bool

inductive Tree (Out : Type)
  | leaf (output : Out)
  | check (account : Nat) (threshold : Int) (accept refuse : Tree Out)

def run : Tree Out → (Nat → Int) → List Test × Out
  | .leaf out, _ => ([],out)
  | .check a t l r, cash =>
    let yes := decide (t ≤ cash a)
    let next := if yes then run l cash else run r cash
    (⟨a,t,yes⟩::next.1,next.2)

def admits (cash : Nat → Int) (path : List Test) := ∀ c ∈ path, decide (c.threshold ≤ cash c.account) = c.yes

theorem same_path (tree : Tree Out) (seed actual : Nat → Int) :
    admits actual (run tree seed).1 ↔ run tree actual = run tree seed := by
  induction tree with
  | leaf => simp [admits,run]
  | check a t l r il ir =>
    simp only [admits, Prod.ext_iff] at il ir
    by_cases hs : t ≤ seed a <;> by_cases ha : t ≤ actual a <;>
      simp [run,hs,ha,admits,List.mem_cons,forall_eq_or_imp,Prod.ext_iff] <;> assumption

def bounds (a : Nat) (lo hi : Int) : List Test → Int × Int
  | [] => (lo,hi)
  | c::cs =>
    if c.account ≠ a then bounds a lo hi cs
    else if c.yes then bounds a (max lo c.threshold) hi cs
    else bounds a lo (min hi (c.threshold-1)) cs

theorem inside (a : Nat) (x lo hi : Int) (path : List Test) :
    ((bounds a lo hi path).1 ≤ x ∧ x ≤ (bounds a lo hi path).2) ↔
    lo≤x ∧ x≤hi ∧ ∀ c ∈ path, c.account=a → decide (c.threshold≤x)=c.yes := by
  induction path generalizing lo hi with
  | nil => simp [bounds]
  | cons c cs ih =>
    cases c with | mk acct cut yes =>
      have below : x ≤ cut-1 ↔ ¬cut≤x := by omega
      by_cases key : acct=a <;> cases yes <;>
        simp [bounds,key,ih,List.mem_cons,forall_eq_or_imp,Int.le_min,Int.max_le,below,and_assoc,and_left_comm,and_comm]

/-- One exact trace thus describes a Cartesian product of independent cash
intervals, including its closed upper bounds from refusals. -/
theorem box (tree : Tree Out) (seed actual : Nat → Int) (lo hi : Int)
    (feasible : ∀ a, lo≤actual a ∧ actual a≤hi) :
    run tree actual = run tree seed ↔ ∀ a,
      (bounds a lo hi (run tree seed).1).1 ≤ actual a ∧ actual a ≤ (bounds a lo hi (run tree seed).1).2 := by
  rw [← same_path]
  constructor
  · intro h a
    apply (inside _ _ _ _ _).mpr
    refine ⟨(feasible a).1,(feasible a).2,?_⟩
    intro c hc e; simpa [← e] using h c hc
  · intro h c hc
    exact ((inside _ _ _ _ _).mp (h c.account)).2.2 c hc rfl

/-- Worst-case width: try to spend 2^(n-1), ..., 2, 1, paying only if
affordable. Every opening credit in [0,2^n) produces a distinct mask. -/
def greedy : Nat → Nat → List Bool
  | 0, _ => []
  | d+1, x => if 2^d ≤ x then true::greedy d (x-2^d) else false::greedy d x

def decode : Nat → List Bool → Nat
  | d+1, b::bits => (if b then 2^d else 0) + decode d bits
  | _,_ => 0

theorem barcode (d x : Nat) (h : x<2^d) : decode d (greedy d x)=x := by
  induction d generalizing x with
  | zero => simp [greedy,decode]; omega
  | succ d ih =>
    rw [Nat.pow_succ] at h
    by_cases high : 2^d ≤ x
    · simp [greedy,high,decode,ih (x-2^d) (by omega)]
    · simp [greedy,high,decode,ih x (by omega)]

theorem distinct_masks (d x y : Nat) (hx : x<2^d) (hy : y<2^d)
    (eq : greedy d x = greedy d y) : x=y := by
  rw [← barcode d x hx, ← barcode d y hy, eq]

#print axioms box
#print axioms distinct_masks
end CoreB.BranchCells
