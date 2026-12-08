import CoreBPhysicalStack

/-! First summarize only the free-stack interface, then bind each leaf's exact
input in a downward pass and emit that leaf's allocations in their original
order. Absolute slots at allocation events can be scattered into disjoint
event-index ranges by the caller. Producer identifiers are bound upstream
or dereferenced separately. -/
namespace CoreB.StackBinding
open CoreB.PhysicalStack

/-- Removing one unchanged trailing input reference and one unit of cut
preserves all outputs and the final stack, on any feasible opening. -/
theorem trim_one (need cut : Nat) (p e : List Ref) (s : List Nat) (ok : cut < s.length) :
    free ⟨need,cut+1,p++[.old cut],e⟩ s = free ⟨need,cut,p,e⟩ s ∧
    out ⟨need,cut+1,p++[.old cut],e⟩ s = out ⟨need,cut,p,e⟩ s := by
  refine ⟨?_,rfl⟩
  simp only [free,List.map_append,List.map_cons,List.map_nil,List.append_assoc,List.cons_append,
    List.nil_append,value,List.getElem?_eq_getElem ok,Option.getD_some]
  rw [List.drop_eq_getElem_cons ok]

inductive Tree | leaf (t : Transfer) | branch (l r : Tree)

def interface (t : Transfer) : Transfer := {t with emitted := []}

def up : Tree → Transfer
  | .leaf t => interface t
  | .branch a b => join (up a) (up b)

theorem up_emits_nothing (t : Tree) : (up t).emitted = [] := by
  induction t with
  | leaf => rfl
  | branch l r hl hr => simp [up,join,hl,hr]

def serial : Tree → List Nat → List Nat × List Nat
  | .leaf t,s => (free t s, out t s)
  | .branch a b,s =>
    let first := serial a s
    let next := serial b first.1
    (next.1,first.2++next.2)

theorem up_exact (t : Tree) (s : List Nat) : free (up t) s = (serial t s).1 := by
  induction t generalizing s with
  | leaf => rfl
  | branch a b ha hb =>
    simp only [up,serial,(exact_stack (up a) (up b) s).1,ha,hb]

/-- Each child only needs the stack interface preceding it; the right child's
prefix calculation can overlap the left child's binding and output. -/
def down : Tree → Transfer → List Nat → List Nat
  | .leaf t,pre,s => out t (free pre s)
  | .branch a b,pre,s => down a pre s ++ down b (join pre (up a)) s

theorem down_exact (t : Tree) (pre : Transfer) (s : List Nat) :
    down t pre s = (serial t (free pre s)).2 := by
  induction t generalizing pre with
  | leaf => rfl
  | branch a b ha hb =>
    simp only [down,serial,ha,hb,(exact_stack pre (up a) s).1,up_exact]

def idT : Transfer := ⟨0,0,[],[]⟩

theorem full_result (t : Tree) (s : List Nat) :
    (free (up t) s,down t idT s) = serial t s := by
  rw [up_exact,down_exact]
  simp [free,idT]

#print axioms trim_one
#print axioms up_emits_nothing
#print axioms full_result
end CoreB.StackBinding
