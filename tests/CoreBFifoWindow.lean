import Std

namespace CoreBFifoWindow

/-! FIFO units keep maker identity. Tail availability is checked at each
    range before adding its retained lots. A predecessor contributes its
    demand and eventual tail, which can be computed as separate summaries. -/

structure Range (α : Type) where
  demand : Nat
  retained : List α

def ready (supply : Nat) : List (Range α) → Prop
  | [] => True
  | r :: rs => r.demand ≤ supply ∧ ready (supply - r.demand + r.retained.length) rs

def tails : List (Range α) → List α
  | [] => []
  | r :: rs => r.retained ++ tails rs

def demand : List (Range α) → Nat
  | [] => 0
  | r :: rs => r.demand + demand rs

def replay (openers : List α) : List (Range α) → List α × List α
  | [] => ([], openers)
  | r :: rs =>
      let rest := replay (openers.drop r.demand ++ r.retained) rs
      (openers.take r.demand ++ rest.1, rest.2)

theorem replay_flat (openers : List α) (rs : List (Range α))
    (h : ready openers.length rs) :
    replay openers rs =
      ((openers ++ tails rs).take (demand rs), (openers ++ tails rs).drop (demand rs)) := by
  induction rs generalizing openers with
  | nil => simp [replay, tails, demand]
  | cons r rs ih =>
    have first : r.demand ≤ openers.length := h.1
    have more : ready (openers.drop r.demand ++ r.retained).length rs := by
      simpa using h.2
    have part : (openers ++ r.retained ++ tails rs).take r.demand = openers.take r.demand := by
      rw [List.append_assoc, List.take_append_of_le_length first]
    have rest : (openers ++ r.retained ++ tails rs).drop r.demand =
          (openers.drop r.demand ++ r.retained) ++ tails rs := by
      rw [List.append_assoc, List.drop_append_of_le_length first, List.append_assoc]
    simp only [replay, tails, demand]
    rw [ih _ more, ← List.append_assoc, ← part, ← rest]
    simp only [List.take_add, List.drop_drop]

end CoreBFifoWindow

namespace CoreBFifoWindow

structure SupplySummary where
  change : Int
  required : Int
deriving DecidableEq

def SupplySummary.join (a b : SupplySummary) : SupplySummary :=
  ⟨a.change + b.change, max a.required (b.required - a.change)⟩

def SupplySummary.forRange (r : Range α) : SupplySummary :=
  ⟨(r.retained.length : Int) - (r.demand : Int), r.demand⟩

def summarize : List (Range α) → SupplySummary
  | [] => ⟨0, 0⟩
  | r :: rs => (SupplySummary.forRange r).join (summarize rs)

theorem join_associative (a b c : SupplySummary) :
    (a.join b).join c = a.join (b.join c) := by
  cases a
  cases b
  cases c
  simp [SupplySummary.join, Int.add_assoc]
  congr 1
  omega

theorem exact_opening_guard (rs : List (Range α)) (opening : Nat) :
    ready opening rs ↔ (summarize rs).required ≤ (opening : Int) := by
  induction rs generalizing opening with
  | nil => simp [ready, summarize]
  | cons r rs ih =>
    simp only [ready, summarize, SupplySummary.join, SupplySummary.forRange]
    have maxGuard : max (r.demand : Int) ((summarize rs).required -
        ((r.retained.length : Int) - (r.demand : Int))) ≤ (opening : Int) ↔
        (r.demand : Int) ≤ (opening : Int) ∧
        (summarize rs).required - ((r.retained.length : Int) - (r.demand : Int)) ≤ (opening : Int) := by omega
    rw [maxGuard]
    constructor
    · rintro ⟨first, tail⟩
      have rest := (ih (opening - r.demand + r.retained.length)).mp tail
      omega
    · rintro ⟨first, need⟩
      constructor
      · omega
      · apply (ih (opening - r.demand + r.retained.length)).mpr
        omega

def fillQty (mFrom mTo tFrom tTo : Nat) : Nat :=
  min mTo tTo - max mFrom tFrom

theorem maker_boundary (mFrom mTo tFrom tTo : Nat) (h : mTo ≤ tTo) :
    fillQty mFrom mTo tFrom tTo = mTo - max mFrom tFrom := by
  simp [fillQty, Nat.min_eq_left h]

theorem taker_boundary (mFrom mTo tFrom tTo : Nat) (h : tTo < mTo) :
    fillQty mFrom mTo tFrom tTo = tTo - max mFrom tFrom := by
  simp [fillQty, Nat.min_eq_right (Nat.le_of_lt h)]

theorem second_equal_boundary_is_empty (previousTaker sharedEndpoint : Nat) :
    sharedEndpoint - max sharedEndpoint previousTaker = 0 := by omega

theorem endpoints_release_once (ends : List Nat) (before through : Nat) (ordered : before ≤ through) :
    ends.countP (fun endpoint => decide (endpoint ≤ through)) -
       ends.countP (fun endpoint => decide (endpoint ≤ before)) =
    ends.countP (fun endpoint => decide (before < endpoint ∧ endpoint ≤ through)) := by
  induction ends with
  | nil => simp
  | cons head tail ih =>
    have monotone : tail.countP (fun endpoint => decide (endpoint ≤ before)) ≤
        tail.countP (fun endpoint => decide (endpoint ≤ through)) := by
      apply List.countP_mono_left
      intro endpoint _ b
      exact decide_eq_true (Nat.le_trans (of_decide_eq_true b) ordered)
    by_cases l : head ≤ before
    · have r := Nat.le_trans l ordered
      simp [List.countP_cons, l, r, Nat.not_lt_of_ge l] at ih ⊢
      omega
    · by_cases r : head ≤ through
      · have gt := Nat.lt_of_not_ge l
        simp [List.countP_cons, l, r, gt] at ih ⊢
        omega
      · simp [List.countP_cons, l, r] at ih ⊢
        exact ih

end CoreBFifoWindow
