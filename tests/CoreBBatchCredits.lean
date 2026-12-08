import Std
namespace BatchCredits
-- For each candidate post, route[i][j] is the first arrival batch after its
-- first matching owner cancellation; an out-of-range terminal never returns.
structure Tape where
  route : Nat → List Nat
  injected : Nat → Nat

def released (t : Tape) (src dst free : Nat) : Nat :=
  (((t.route src).take free).filter (· == dst)).length

def incoming (t : Tape) (i : Nat) (free : Nat → Nat) : Nat :=
  t.injected i +
  (if i=0 then 0 else free (i-1) - (t.route (i-1)).length) +
  (((List.range i).map (fun p => released t p i (free p))).sum)

theorem incoming_only_earlier (t : Tape) (i : Nat) (f g : Nat → Nat)
    (h : ∀ q, q<i → f q=g q) : incoming t i f = incoming t i g := by
  simp only [incoming]
  have all : (List.range i).map (fun p => released t p i (f p)) =
             (List.range i).map (fun p => released t p i (g p)) := by
    apply List.map_congr_left
    intro q hq
    rw [h q (List.mem_range.mp hq)]
  rw [all]
  by_cases z : i=0
  · simp [z]
  · simp [z,h (i-1) (by omega)]

def history (t : Tape) : Nat → List Nat
  | 0 => []
  | i+1 => let prior := history t i
           prior ++ [incoming t i (fun j => prior[j]?.getD 0)]

def valid (t : Tape) (top : Nat) (f : Nat → Nat) := ∀ i, i<top → f i=incoming t i f

theorem certified_equals_ordered (t : Tape) (n : Nat) (f : Nat → Nat)
    (h : valid t n f) : history t n = (List.range n).map f := by
  induction n with
  | zero => rfl
  | succ k ih =>
    have previous : valid t k f := fun i hi => h i (by omega)
    simp only [history,ih previous,List.range_succ,List.map_append,List.map_cons,List.map_nil]
    have equal := incoming_only_earlier t k (fun j => ((List.range k).map f)[j]?.getD 0) f (by
      intro q small
      simp [List.getElem?_eq_getElem,small])
    rw [equal,←h k (by omega)]

-- No release occurs between these posts in the original event tape. The
-- ordered loop therefore accepts exactly the available prefix and preserves
-- the identities of all accepted posts for later per-cancel receipt lookup.
def batchRows (n : Nat) (free : Nat) : List Bool :=
  match n with
  | 0 => []
  | k+1 => decide (0<free) :: batchRows k (free-1)

theorem batch_prefix (n f : Nat) :
    batchRows n f = List.replicate (min n f) true ++ List.replicate (n-f) false := by
  induction n generalizing f with
  | zero => simp [batchRows]
  | succ n ih =>
    cases f with
    | zero => simp [batchRows,ih,List.replicate_succ]
    | succ f => simp [batchRows,ih,Nat.succ_min_succ,List.replicate_succ]

-- Once the incoming numbers agree, each historical decision is determined
-- even if the provisional successor map assigned particular producer IDs
-- to different future batches. Only the independently recounted exits matter.
theorem unique (t : Tape) (n : Nat) (f g : Nat → Nat) (hf : valid t n f) (hg : valid t n g) :
    (List.range n).map (fun i => batchRows (t.route i).length (f i)) =
    (List.range n).map (fun i => batchRows (t.route i).length (g i)) := by
  have e := (certified_equals_ordered t n f hf).symm.trans (certified_equals_ordered t n g hg)
  apply List.map_congr_left
  intro i hi
  have small := List.mem_range.mp hi
  have vals := congrArg (fun l : List Nat => l[i]?) e
  simp [List.getElem?_eq_getElem,small] at vals
  rw [vals]

-- One sufficient routing shape, checked on the admitted prefix only. Many
-- rejected posts may expire at unrelated future batches. If the batch cannot
-- consume all its free credits, they travel unspent to the immediately
-- following batch, which is also a valid representative successor.
theorem count_uniform (xs : List Nat) (representative dst : Nat)
    (all : ∀ q ∈ xs, q=representative) :
    (xs.filter (· == dst)).length = if representative=dst then xs.length else 0 := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    have hx := all x (by simp)
    have hr := ih (fun q hq => all q (by simp [hq]))
    by_cases eq : representative=dst
    · simp [List.filter,hx,eq] at *
      exact hr
    · have unequal : (representative == dst) = false := by simpa using eq
      simpa only [List.filter,hx,unequal,if_neg eq] using hr

theorem collapse_output (routes : List Nat) (f representative following dst : Nat)
    (admitted : ∀ q ∈ routes.take f, q=representative)
    (idle : f≤routes.length ∨ representative=following) :
    ((routes.take f).filter (· == dst)).length +
      (if following=dst then f-routes.length else 0) =
      (if representative=dst then f else 0) := by
  rw [count_uniform _ _ _ admitted, List.length_take]
  rcases idle with full | next
  · have leftover : f-routes.length=0 := by omega
    simp [leftover,Nat.min_eq_left full]
  · subst following
    by_cases h : representative=dst <;> simp [h] <;> omega
end BatchCredits
