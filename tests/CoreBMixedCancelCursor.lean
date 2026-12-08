import CoreBMixedPriceCursor

/-! One-sided trades and arbitrary cancellations of known makers from a fixed
opening FIFO. The coordinate is taken in the current, non-cancelled tape,
which still contains its historical filled prefix. Removing a known interval
is meaningful even when it has already entirely filled: this changes only
the coordinate and emits NOT_FOUND. -/
namespace CoreB.MixedCancelCursor
open CoreB.MixedPriceCursor
inductive Act | take (cap : Int) (q : Nat) | erase (start : Int) (w : Nat)
  deriving DecidableEq

def used (r s : Int) (w : Nat) := min (w:Int) (max 0 (r-s))
def released (r s : Int) (w : Nat) := (w:Int)-used r s w
def step : Act → Int → Int
  | .take cap q,r => advance ⟨cap,q⟩ r
  | .erase s w,r => min r (max s (r-(w:Int)))

def back : Act → Int → Int
  | .take c q,y => upper ⟨c,q⟩ y
  | .erase s w,y => if y<s then y else y+(w:Int)

theorem erase_reindexes (r s : Int) (w : Nat) :
    step (.erase s w) r = r-used r s w ∧
    step (.erase s w) r = min r s + max 0 (r-(s+(w:Int))) := by
  simp only [step,used];omega

theorem cancel_receipt (r s : Int) (w : Nat) (positive : 0<w) :
    released r s w = min (w:Int) (max 0 (s+(w:Int)-r)) ∧
    (0<released r s w ↔ r<s+(w:Int)) := by
  simp only [released,used];omega

theorem step_dual (act : Act) (x y : Int) : step act x ≤ y ↔ x ≤ back act y := by
  cases act with
  | take cap q => exact one_dual ⟨cap,q⟩ x y
  | erase s w => simp only [step,back];split <;> omega

def run (as : List Act) (x : Int) := as.foldl (fun prev a=>step a prev) x
def inverse (as : List Act) (y : Int) := as.foldr back y

theorem dual (as : List Act) (x y : Int) : run as x≤y ↔ x≤inverse as y := by
  induction as generalizing x y with
  | nil => rfl
  | cons a as ih =>
    change run as (step a x)≤y ↔ x≤back a (inverse as y)
    rw [ih,step_dual]

structure Summary where
  bias : Int
  points : List Order

def exactFor (t : Summary) (as : List Act) := ∀ y, inverse as y = y+t.bias-weight t.points y

def atom : Act → Summary
  | .take c q => ⟨0,[⟨c,q⟩]⟩
  | .erase s w => ⟨w,[⟨s,w⟩]⟩

theorem atom_exact (a : Act) : exactFor (atom a) [a] := by
  intro y
  cases a <;> simp only [atom,inverse,List.foldr_cons,List.foldr_nil,back,upper,weight,
    List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,Int.add_zero]
  all_goals split <;> omega

def relocate (as : List Act) (p : Order) : Order := {p with cap:=run as p.cap}

theorem weighted_relocation (ps : List Order) (rs : List Act) (y : Int) :
    weight (ps.map (relocate rs)) y = weight ps (inverse rs y) := by
  induction ps with
  | nil => simp [weight]
  | cons p ps ih =>
    have h : y<run rs p.cap ↔ inverse rs y<p.cap := by have d:=dual rs p.cap y;omega
    have t : (if y<run rs p.cap then (p.qty:Int) else 0)=
        (if inverse rs y<p.cap then (p.qty:Int) else 0) := by
      by_cases q : y<run rs p.cap
      · simp [q,h.mp q]
      · have n : ¬inverse rs y<p.cap := fun z=>q (h.mpr z)
        simp [q,n]
    simp only [List.map_cons,weight,List.sum_cons,relocate] at *
    rw [t,ih]

private theorem sum_append (a b : List Int) : (a++b).sum=a.sum+b.sum := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih,Int.add_assoc]

def combine (l r : Summary) (rs : List Act) : Summary := ⟨l.bias+r.bias,(l.points.map (relocate rs))++r.points⟩

theorem combine_exact (l r : Summary) (ls rs : List Act) (hl : exactFor l ls) (hr : exactFor r rs) :
    exactFor (combine l r rs) (ls++rs) := by
  intro y
  have app : inverse (ls++rs) y = inverse ls (inverse rs y) := by simp [inverse]
  have split : weight ((l.points.map (relocate rs))++r.points) y =
      weight (l.points.map (relocate rs)) y+weight r.points y := by
    simp only [weight,List.map_append,sum_append]
  rw [app,hl];simp only [combine,split,weighted_relocation]
  have z:=hr y;omega

/-- The existing sorted-table search extends to cancellation at zero
extra asymptotic depth: shift the requested initial coordinate by the sum
of all cancellation widths before searching the same nonnegative jumps. -/
theorem seek_mixed (s : Summary) (as : List Act) (cert : exactFor s as)
    (ord : s.points.Pairwise (fun a b=>a.cap≤b.cap)) (x : Int) :
    seek s.points (x-s.bias) = run as x := by
  have allY (y : Int) : seek s.points (x-s.bias)≤y ↔ run as x≤y := by
    rw [seek_dual s.points ord,dual,cert];omega
  have low := (allY (run as x)).mpr (Int.le_refl _)
  have high := (allY (seek s.points (x-s.bias))).mp (Int.le_refl _)
  omega

/-- Fixed-physical-coordinate breakpoint tables fail even with just one
cancelled hole. Two adjacent starting boundaries map to endpoints 1 and 4
if the two live lots occupy original intervals [0,1) and [3,4). -/
example : (1:Int)-0 < 4-1 := by decide

#print axioms erase_reindexes
#print axioms cancel_receipt
#print axioms combine_exact
#print axioms seek_mixed
end CoreB.MixedCancelCursor
