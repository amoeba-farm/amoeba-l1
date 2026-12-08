import Std

/-! Symbolic transformations of the canonical physical LIFO free-slot list.
Emit every physical slot needed by a lasting allocation (or by a diagnostic).
Literal slots are known external frees; open-book order lookups and economic
eligibility are upstream obligations. -/
namespace CoreB.PhysicalStack

inductive Ref | old (i : Nat) | literal (slot : Nat) deriving DecidableEq

structure Transfer where
  need : Nat
  cut : Nat
  pushed : List Ref
  emitted : List Ref

def value (slots : List Nat) : Ref → Nat
  | .old i => slots[i]?.getD 0
  | .literal s => s

def free (t : Transfer) (slots : List Nat) := t.pushed.map (value slots) ++ slots.drop t.cut
def out (t : Transfer) (slots : List Nat) := t.emitted.map (value slots)

def subst (left : Transfer) : Ref → Ref
  | .literal s => .literal s
  | .old i => match left.pushed[i]? with
    | some r => r
    | none => .old (left.cut + (i-left.pushed.length))

/-- The right tile sees the left pushed prefix, followed by the untouched
incoming stack starting at left.cut. Compose by reference substitution. -/
def join (l r : Transfer) : Transfer where
  need := max l.need (l.cut + (r.need-l.pushed.length))
  cut := l.cut+(r.cut-l.pushed.length)
  pushed := r.pushed.map (subst l) ++ l.pushed.drop r.cut
  emitted := l.emitted ++ r.emitted.map (subst l)

theorem substitute_value (s : List Nat) (l : Transfer) (r : Ref) :
    value s (subst l r) = value (free l s) r := by
  cases r with
  | literal => rfl
  | old i =>
    by_cases inside : i<l.pushed.length
    · have hm : i<(l.pushed.map (value s)).length := by simpa using inside
      simp [subst,value,free,List.getElem?_append_left hm,List.getElem?_eq_getElem inside,List.getElem?_eq_getElem hm]
    · have hm : (l.pushed.map (value s)).length≤i := by simp; omega
      simp [subst,value,free,List.getElem?_eq_none (by omega : l.pushed.length≤i),
        List.getElem?_append_right hm,List.getElem?_drop]

theorem mapped (rs : List Ref) (s : List Nat) (l : Transfer) :
    (rs.map (subst l)).map (value s) = rs.map (value (free l s)) := by
  induction rs with
  | nil => rfl
  | cons r rs ih => simp [substitute_value, ih]

theorem exact_stack (l r : Transfer) (s : List Nat) :
    free (join l r) s = free r (free l s) ∧
    out (join l r) s = out l s ++ out r (free l s) := by
  constructor
  · simp [free,join,List.map_append,List.drop_append_eq_append_drop,
      List.append_assoc, mapped]
    exact fun a _ => substitute_value s l a
  · simp [out,join,mapped]
    exact fun a _ => substitute_value s l a

def validRef (n : Nat) : Ref → Prop
  | .old i => i<n
  | .literal _ => True

def Safe (t : Transfer) := t.cut ≤ t.need ∧
    (∀ r ∈ t.pushed, validRef t.need r) ∧ ∀ r ∈ t.emitted, validRef t.need r

theorem legal_join (l r : Transfer) (s : List Nat) (cert : Safe l) :
    (join l r).need ≤ s.length ↔ l.need≤s.length ∧ r.need≤(free l s).length := by
  have h:=cert.1
  simp only [join,free,List.length_append,List.length_map,List.length_drop]
  omega

theorem valid_subst (l r : Transfer) (safe : Safe l) (x : Ref) (ok : validRef r.need x) :
    validRef (join l r).need (subst l x) := by
  cases x with
  | literal => trivial
  | old i =>
    change i < r.need at ok
    cases h : l.pushed[i]? with
    | none =>
      have outside := List.getElem?_eq_none_iff.mp h
      simp only [subst,h,validRef,join]; omega
    | some z =>
      have zmem := List.mem_of_getElem? h
      have bound := safe.2.1 z zmem
      cases z <;> simp_all [subst,validRef,join] <;> omega

theorem safe_join (l r : Transfer) (sl : Safe l) (sr : Safe r) : Safe (join l r) := by
  have hl:=sl.1
  have hr:=sr.1
  have lift (z : Ref) (h : validRef l.need z) : validRef (join l r).need z := by
    cases z <;> simp_all [validRef,join] <;> omega
  refine ⟨by simp only [join]; omega,?_,?_⟩
  · intro z hz
    simp only [join,List.mem_append,List.mem_map] at hz
    rcases hz with ⟨x,hx,rfl⟩ | rest
    · exact valid_subst l r sl x (sr.2.1 x hx)
    · have hm : z ∈ l.pushed := by
        rw [← List.take_append_drop r.cut l.pushed]
        exact List.mem_append_right _ rest
      exact lift _ (sl.2.1 _ hm)
  · intro z hz
    simp only [join,List.mem_append,List.mem_map] at hz
    rcases hz with left | ⟨x,hx,rfl⟩
    · exact lift _ (sl.2.2 _ left)
    · exact valid_subst l r sl x (sr.2.2 x hx)

/-- Crossed lifetimes allocate a then b, free a then b. No live book order
remains from the pair, yet the exact physical stack swaps the first two slots. -/
def crossed : Transfer := ⟨2,2,[.old 1,.old 0],[.old 0,.old 1]⟩

theorem crossed_slots (a b : Nat) (tail : List Nat) :
    free crossed (a::b::tail) = b::a::tail ∧ out crossed (a::b::tail) = [a,b] := by
  simp [free,out,crossed,value]

#print axioms exact_stack
#print axioms legal_join
#print axioms safe_join
#print axioms crossed_slots
end CoreB.PhysicalStack
