import Std

/-! Compose selected branch cells from adjacent tiles BEFORE their actual
opening resource state is known. The theorem applies to cells of fixed exact
outcomes and additive resource effects. Nonlinear cross-resource tests need a
different representation or a fallback. A finite resource vector gives O(k)
work and storage for each join, excluding the separately emitted receipt list. -/
namespace CoreB.TileDomains

structure Tile (k : Nat) (Receipt : Type) where
  lower : Fin k → Int
  upper : Fin k → Int
  delta : Fin k → Int
  receipts : List Receipt

def valid (t : Tile k R) (initial : Fin k → Int) :=
  ∀ i, t.lower i ≤ initial i ∧ initial i ≤ t.upper i

def finish (t : Tile k R) (initial : Fin k → Int) (i : Fin k) := initial i + t.delta i

def join (a b : Tile k R) : Tile k R where
  lower := fun i => max (a.lower i) (b.lower i-a.delta i)
  upper := fun i => min (a.upper i) (b.upper i-a.delta i)
  delta := fun i => a.delta i+b.delta i
  receipts := a.receipts++b.receipts

theorem combined_guard (a b : Tile k R) (initial : Fin k → Int) :
    valid (join a b) initial ↔ valid a initial ∧ valid b (finish a initial) := by
  constructor
  · intro both
    constructor <;> intro i <;> have h:=both i <;> simp only [join,finish] at * <;> omega
  · rintro ⟨aok,bok⟩ i
    have ha:=aok i; have hb:=bok i
    simp only [join,finish] at *; omega

theorem combined_result (a b : Tile k R) (initial : Fin k → Int) :
    finish (join a b) initial = finish b (finish a initial) ∧
    (join a b).receipts = a.receipts ++ b.receipts := by
  refine ⟨?_,rfl⟩
  funext i; simp [finish,join,Int.add_assoc]

/-- Independent construction of each subtree in a parallel reduction.
This associative equality preserves the entire box, net delta, and ordered
intermediate receipts, including when a path has empty feasible domain. -/
theorem join_assoc (a b c : Tile k R) : join (join a b) c = join a (join b c) := by
  cases a with | mk al ah ad ar =>
  cases b with | mk bl bh bd br =>
  cases c with | mk cl ch cd cr =>
    simp only [join,Tile.mk.injEq,List.append_assoc,Int.add_assoc,and_true]
    constructor <;> funext i <;> omega

/-- A single fixed order requiring one unit has the same final available
balance from zero and from one, but different exact admission receipts.
It works for available collateral and available capacity. -/
def demandOne (available : Nat) : Nat × Bool :=
  if available≥1 then (available-1,true) else (available,false)

theorem terminal_alone_loses_receipt :
    (demandOne 0).1 = (demandOne 1).1 ∧ (demandOne 0).2 ≠ (demandOne 1).2 := by decide

/-- Zero-net reserve-and-release also hides whether its transient requirement
was met. Both candidate transfer functions have zero delta. -/
def postCancel (available : Nat) : Nat × List Bool :=
  if available≥1 then ((available-1)+1,[true,true]) else (available,[false,false])

theorem zero_net_loses_receipt :
    (∀ a, (postCancel a).1=a) ∧ (postCancel 0).2≠(postCancel 1).2 := by
  constructor
  · intro a; simp only [postCancel]; split <;> simp <;> omega
  · decide

#print axioms combined_guard
#print axioms combined_result
#print axioms join_assoc
#print axioms terminal_alone_loses_receipt
#print axioms zero_net_loses_receipt
end CoreB.TileDomains
