import Std
namespace CreditRouting

def advance (route : Nat → Nat) : Nat → Nat → Nat
  | 0,p => p
  | n+1,p => route (advance route n p)

theorem advance_add (route : Nat → Nat) (a b p : Nat) :
    advance route (a+b) p = advance route b (advance route a p) := by
  induction b with
  | zero => rfl
  | succ k ih => exact congrArg route ih

abbrev Credit := Nat × Nat

def push (route : Nat → Nat) (span : Nat) (x : Credit) : Credit :=
  (advance route span x.1,x.2)

def band (route : Nat → Nat) (sources : List Credit) (span : Nat) :=
  (List.range span).flatMap (fun d => sources.map (push route d))

-- A routed weight packet covers exactly the disjoint distances
-- [0,k) and [k,2k). No credit is multiplied across alternative successors.
theorem two_bands (route : Nat → Nat) (sources : List Credit) (span : Nat) :
    band route sources (span+span) =
      band route sources span ++ (band route sources span).map (push route span) := by
  simp only [band,List.range_add,List.flatMap_append,List.flatMap_map,List.map_flatMap,List.map_map]
  congr 1
  apply congrArg (fun f => (List.range span).flatMap f)
  funext elapsed
  apply List.map_congr_left
  intro p _
  simp only [push,Function.comp_apply]
  rw [Nat.add_comm span elapsed,advance_add]

def weight (dst : Nat) : List Credit → Nat
  | [] => 0
  | (p,k)::rest => (if p=dst then k else 0)+weight dst rest

theorem weight_append (dst : Nat) (a b : List Credit) :
    weight dst (a++b)=weight dst a + weight dst b := by
  induction a with
  | nil => simp [weight]
  | cons h r ih => cases h; simp [weight,ih,Nat.add_assoc]

theorem gather_order (d : Nat) {a b : List Credit} (permuted : a.Perm b) :
    weight d a=weight d b := by
  induction permuted with
  | nil => rfl
  | cons h _ ih => cases h;simp [weight,ih]
  | swap a b r => cases a;cases b;simp [weight];omega
  | trans _ _ h1 h2 => exact h1.trans h2

theorem merge_weights (d p a b : Nat) (tail : List Credit) :
    weight d ((p,a)::(p,b)::tail)=weight d ((p,a+b)::tail) := by
  by_cases eq : p=d <;> simp [weight,eq,Nat.add_assoc]

theorem push_then_merge (route : Nat → Nat) (span d p a b : Nat) (tail : List Credit) :
    weight d (((p,a)::(p,b)::tail).map (push route span)) =
    weight d (((p,a+b)::tail).map (push route span)) := by
  exact merge_weights d (advance route span p) a b (tail.map (push route span))

end CreditRouting
