import CoreBPhysicalStack

/-! Construct symbolic tile transfers from actual chronological alloc/free events,
and bind external frees to preceding tiles' exported allocation tokens. -/
namespace CoreB.StackProgram
open CoreB.PhysicalStack

inductive Op | alloc (id : Nat) | release (id : Nat)

structure S where
  cut : Nat
  stack : List Ref
  location : Nat → Ref
  log : List Ref

structure P where
  stack : List Nat
  location : Nat → Nat
  log : List Nat

def put (old : Nat → α) (k : Nat) (v : α) := fun j => if j=k then v else old j

def sym : Op → S → S
  | .release k,s => {s with stack:=s.location k::s.stack}
  | .alloc k,s =>
    match s.stack with
    | x::rest => ⟨s.cut,rest,put s.location k x,x::s.log⟩
    | [] => ⟨s.cut+1,[],put s.location k (.old s.cut),.old s.cut::s.log⟩

def real : Op → P → Option P
  | .release k,s => some {s with stack:=s.location k::s.stack}
  | .alloc k,s =>
    match s.stack with
    | x::rest => some ⟨rest,put s.location k x,x::s.log⟩
    | [] => none

def evalRef (initial : List Nat) (external : Nat → Nat) : Ref → Nat
  | .old i => initial[i]?.getD 0
  | .literal id => external id

def instantiate (initial : List Nat) (external : Nat → Nat) (s : S) : P :=
  let f := evalRef initial external
  ⟨s.stack.map f ++ initial.drop s.cut, f ∘ s.location, s.log.map f⟩

private theorem map_put (f : α → β) (g : Nat → α) (i : Nat) (r : α) :
    f ∘ put g i r = put (f ∘ g) i (f r) := by
  funext x; by_cases h : x=i <;> simp [put,Function.comp,h]

theorem step_exact (op : Op) (s : S) (initial : List Nat) (external : Nat → Nat)
    (enough : (sym op s).cut ≤ initial.length) :
    real op (instantiate initial external s) = some (instantiate initial external (sym op s)) := by
  cases op with
  | release => simp [sym,real,instantiate,Function.comp]
  | alloc k =>
    cases s with | mk cut stack location log =>
    cases stack with
    | cons r rs => simp [sym,real,instantiate,map_put]
    | nil =>
      have available : cut < initial.length := by simpa [sym] using enough
      have eq := List.drop_eq_getElem_cons available
      simp only [sym,instantiate,List.map_nil,List.nil_append]
      unfold real
      rw [eq]
      simp [map_put, evalRef,List.getElem?_eq_getElem available]

def simulate (s : S) : List Op → S
  | [] => s
  | op::os => simulate (sym op s) os

def direct (s : P) : List Op → Option P
  | [] => some s
  | op::os => (real op s).bind (fun next => direct next os)

theorem grows (s : S) (os : List Op) : s.cut ≤ (simulate s os).cut := by
  induction os generalizing s with
  | nil => exact Nat.le_refl _
  | cons op os ih =>
    apply Nat.le_trans _ (ih (sym op s))
    cases op <;> simp [sym] <;> split <;> simp

theorem chronological_exact (s : S) (os : List Op) (initial : List Nat) (external : Nat → Nat)
    (enough : (simulate s os).cut≤initial.length) :
    direct (instantiate initial external s) os =
      some (instantiate initial external (simulate s os)) := by
  induction os generalizing s with
  | nil => rfl
  | cons op os ih =>
    have one := Nat.le_trans (grows (sym op s) os) enough
    simp only [direct,simulate,step_exact op s initial external one,Option.bind_some]
    exact ih (sym op s) enough

def empty : S := ⟨0,[],Ref.literal,[]⟩

/-- The input frees are identified by logical order ID, independently of its
physical slot. A caller supplies the canonical mapping at actual retirement.
Final locations AND every chronological allocation (in reverse log order) are exact. -/
theorem compiled_tile (os : List Op) (initial : List Nat) (external : Nat → Nat)
    (enough : (simulate empty os).cut≤initial.length) :
    direct ⟨initial,external,[]⟩ os =
      some (instantiate initial external (simulate empty os)) := by
  exact chronological_exact empty os initial external enough

/-- A right-hand external ID means the location exported by the left tile.
Old refs look in the left free stack; external refs read the left export map. -/
def substitute (left : S) : Ref → Ref
  | .literal k => left.location k
  | .old i => match left.stack[i]? with
    | some r => r
    | none => .old (left.cut+(i-left.stack.length))

theorem bind_exports (left : S) (slots : List Nat) (ext : Nat → Nat) (r : Ref) :
    evalRef slots ext (substitute left r) =
      evalRef (instantiate slots ext left).stack (instantiate slots ext left).location r := by
  cases r with
  | literal => rfl
  | old i =>
    by_cases found : i<left.stack.length
    · have h : i<(left.stack.map (evalRef slots ext)).length := by simpa using found
      simp [instantiate,substitute,evalRef,List.getElem?_append_left h,
        List.getElem?_eq_getElem found,List.getElem?_eq_getElem h]
    · have h : (left.stack.map (evalRef slots ext)).length≤i := by simp; omega
      simp [instantiate,substitute,evalRef,List.getElem?_append_right h,
        List.getElem?_eq_none (by omega : left.stack.length≤i), List.getElem?_drop]

#print axioms step_exact
#print axioms compiled_tile
#print axioms bind_exports
end CoreB.StackProgram
