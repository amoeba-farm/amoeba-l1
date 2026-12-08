import Std

/-! Sufficient boundary checks for the reflected priority-prefix tiles.
Each lot carries its full original maker identity, account and maker price.
The implementation represents runs compactly. Account, capacity and physical
slot replay are separate obligations. -/
namespace CoreB.PriceTileBoundary

/-- An upper support graph classifies every true incident crossing, even
when some candidates failed to rest in a preceding sibling. -/
theorem complete_under_subset {α β : Type} (cross : α → β → Prop)
    (upperBid : α → Prop) (upperAsk : β → Prop)
    (bid : α → Prop) (ask : β → Prop)
    (ub : ∀ b, bid b → upperBid b) (ua : ∀ a, ask a → upperAsk a)
    (complete : ∀ b a, upperBid b → upperAsk a → cross b a)
    (b : α) (a : β) (hb : bid b) (ha : ask a) : cross b a :=
  complete b a (ub b hb) (ua a ha)

private theorem take_head (xs ys : List α) (k : Nat) (h : k≤xs.length) :
    (xs++ys).take k=xs.take k := by
  induction k generalizing xs with
  | zero => simp
  | succ k ih =>
    cases xs with
    | nil => simp at h
    | cons x xs => simp only [List.cons_append,List.take_succ_cons,List.cons.injEq,true_and];exact ih _ (by simp at h;omega)

/-- Registered arrivals interleave with fills, but FIFO inserts only at the
tail. With equal total opening stock, checking through the farthest consumed
opening lot authenticates every requested bound, including intervals that
continue into same-tile makers. -/
theorem checked_prefix (actual guess added : List α) (bound : Nat)
    (len : actual.length=guess.length) (observed : actual.take bound=guess.take bound) :
    (actual++added).take bound=(guess++added).take bound := by
  by_cases h : bound≤actual.length
  · rw [take_head _ _ _ h,take_head _ _ _ (by omega),observed]
  · have a : actual.length ≤ bound := by omega
    have b : guess.length ≤ bound := by omega
    have eq : actual=guess := by simpa only [List.take_of_length_le a,List.take_of_length_le b] using observed
    rw [eq]

/-- All historical fill slices of an accepted boundary prefix agree. -/
theorem checked_slice (actual guess added : List α) (bound lo hi : Nat)
    (len : actual.length=guess.length) (observed : actual.take bound=guess.take bound)
    (within : hi≤bound) :
    (((actual++added).take hi).drop lo)=(((guess++added).take hi).drop lo) := by
  have h:=congrArg (List.take hi) (checked_prefix actual guess added bound len observed)
  simpa only [List.take_take,Nat.min_eq_left within] using congrArg (List.drop lo) h

inductive CancelReceipt | absent | wrongOwner | released (q : Nat) deriving DecidableEq, Repr

def cancel (signer owner qty : Nat) : Nat × CancelReceipt :=
  if qty=0 then (0,.absent) else if signer=owner then (0,.released qty) else (qty,.wrongOwner)

/-- Wrong-owner and never-registered cancels introduce no queue transform.
A wrong-owner receipt still must check historical target liveness. -/
theorem wrong_owner (signer owner qty : Nat) (h : signer≠owner) :
    cancel signer owner qty=(qty,if qty=0 then .absent else .wrongOwner) := by
  by_cases z : qty=0 <;> simp [cancel,z,h]

theorem same_wrong_owner_receipt (signer owner a b : Nat) (h : signer≠owner)
    (live : a=0 ↔ b=0) : (cancel signer owner a).2=(cancel signer owner b).2 := by
  rw [wrong_owner _ _ _ h,wrong_owner _ _ _ h];simp [live]

/-- A level head and aggregate cannot authenticate the next maker, even if
the initial amount and terminal aggregate agree. -/
example : ([1,2]:List Nat).head?=[1,3].head? ∧ ([1,2]:List Nat).length=[1,3].length ∧
    ([1,2]:List Nat).take 2≠[1,3].take 2 := by decide

/-- The prefix supplied by a candidate tile may overstate arrivals and
understate charged demand. This is a conservative upper reflected queue
for every opening below the proposed bound. Ignored partial-cap demand is
represented by zero guaranteed demand. -/
structure BoundStep where
  upperAdd : Nat
  actualAdd : Nat
  certainTake : Nat
  actualTake : Nat

def sound (e : BoundStep) := e.actualAdd≤e.upperAdd ∧ e.certainTake≤e.actualTake

def advance (s : Nat) (add take : Nat) := s+add-take

theorem upper_step (e : BoundStep) (s upper : Nat) (h : s≤upper) (ok : sound e) :
    advance s e.actualAdd e.actualTake≤advance upper e.upperAdd e.certainTake := by
  unfold sound at ok;unfold advance;omega

theorem upper_path (es : List BoundStep) (s upper : Nat) (h : s≤upper)
    (ok : ∀ e∈es, sound e) :
    es.foldl (fun q e=>advance q e.actualAdd e.actualTake) s ≤
    es.foldl (fun q e=>advance q e.upperAdd e.certainTake) upper := by
  induction es generalizing s upper with
  | nil => exact h
  | cons e es ih =>
    apply ih
    · exact upper_step e s upper h (ok e (by simp))
    · intro a ha;exact ok a (by simp [ha])

/-- If a prefix upper bound hits zero, every true price in that prefix is
empty. A particular price remains absent through any later actions that
can only remove its lots. New additions to better prices do not affect it. -/
theorem stays_empty_after_wipe (level exact upper : Nat) (later : List (Nat → Nat))
    (inside : level≤exact) (safe : exact≤upper) (wipe : upper=0)
    (noAdd : ∀ f∈later, ∀ q, f q ≤ q) : later.foldl (fun q f=>f q) level=0 := by
  have z : level=0 := by omega
  subst level
  induction later with
  | nil => rfl
  | cons f fs ih =>
    have le := noAdd f (by simp) 0
    have fz : f 0=0 := by omega
    simp only [List.foldl_cons,fz]
    exact ih (fun g hg=>noAdd g (by simp [hg]))

#print axioms upper_path
#print axioms stays_empty_after_wipe
#print axioms checked_slice
#print axioms wrong_owner
end CoreB.PriceTileBoundary
