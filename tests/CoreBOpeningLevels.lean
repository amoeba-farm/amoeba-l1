import Std

/-!
Multiple opening FIFO price levels in engine/capacity_trace.cuh's one-sided
regime. The protected opening prefix is flattened best price first, then FIFO
at equal price. The implementation must check the canonical order and the
unique maker IDs and existing collateral/overflow guards. All quantities here
are natural numbers.

A sufficient classifier takes the protected prefix through the last opening
price touched by global demand. New maker-side limits at that price follow
its opening makers by FIFO, and worse prices follow the protected prefix.
Passive actions must not themselves cross, and may only change the suffix.
A cancel of a protected opening maker is excluded, unless separately proved
to have zero effect. A conservative classifier can reject all opening-maker
cancels and permit only earlier range-local passive targets. All crossing
orders take the same side. The guard for EACH taker uses THAT taker's limit.
The mixed-stream theorem allows arbitrary suffix edits under these hypotheses.

Run from tensor/ with Lean 4.19.0: lean tests/CoreBOpeningLevels.lean
-/
namespace CoreB.OpeningLevels

inductive Side | asks | bids deriving DecidableEq

structure Maker where
  id : Nat
  price : Nat
  qty : Nat
  deriving DecidableEq, Repr

structure Taker where
  limit : Nat
  qty : Nat
  deriving DecidableEq

structure Fill where
  maker : Nat
  price : Nat
  qty : Nat
  releaseSlot : Bool
  deriving DecidableEq, Repr

def crosses (side : Side) (price limit : Nat) : Bool :=
  match side with
  | .asks => decide (price ≤ limit)
  | .bids => decide (limit ≤ price)

/-- Supply of the initial contiguous eligible prefix. -/
def eligible (side : Side) (limit : Nat) : List Maker → Nat
  | [] => 0
  | m :: ms => if crosses side m.price limit then m.qty + eligible side limit ms else 0

/-- Residual quantities retain empty placeholders so identities stay aligned.
An emptied maker produces no future fills or additional slot releases. -/
def remaining : List Maker → Nat → List Maker
  | [], _ => []
  | m :: ms, used => {m with qty := m.qty - used} :: remaining ms (used - m.qty)

private theorem remaining_zero (ms : List Maker) : remaining ms 0 = ms := by
  induction ms with
  | nil => rfl
  | cons m ms ih => simp [remaining, ih]

def emitFill (m : Maker) (qty : Nat) (release : Bool) (rest : List Fill) : List Fill :=
  if qty = 0 then rest else ⟨m.id, m.price, qty, release⟩ :: rest

/-- The serial taker checks the current best remaining price and consumes the
available head quantity before moving to the next maker. -/
def take (side : Side) (limit : Nat) : List Maker → Nat → List Fill × List Maker
  | [], _ => ([], [])
  | m :: ms, qty =>
    if qty = 0 then ([], m :: ms)
    else if m.qty = 0 ∨ crosses side m.price limit = true then
      let fill := min m.qty qty
      let (fills, book) := take side limit ms (qty - fill)
      (emitFill m fill (decide (fill = m.qty)) fills, {m with qty := m.qty-fill} :: book)
    else ([], m :: ms)

private theorem take_zero (side : Side) (limit : Nat) (ms : List Maker) :
    take side limit ms 0 = ([], ms) := by cases ms <;> simp [take]

/-- The half-open maker and taker intervals intersect in this many lots. -/
def overlap (start finish before after : Nat) := min finish after - max start before

def intervals : List Maker → Nat → Nat → Nat → List Fill
  | [], _, _, _ => []
  | m :: ms, start, before, after =>
    let finish := start + m.qty
    emitFill m (overlap start finish before after)
      (decide (before < finish ∧ finish ≤ after)) (intervals ms finish before after)

private theorem no_more (ms : List Maker) (s d e : Nat) (h : e ≤ max s d) :
    intervals ms s d e = [] := by
  induction ms generalizing s with
  | nil => rfl
  | cons m ms ih =>
    have z : overlap s (s+m.qty) d e = 0 := by unfold overlap; omega
    simp [intervals, emitFill, z, ih (s+m.qty) (by omega)]

private theorem full_overlap (s q d e : Nat) (has : overlap s (s+q) d e ≠ 0) :
    overlap s (s+q) d e = q - (d-s) ↔ d < s+q ∧ s+q ≤ e := by
  unfold overlap at *
  omega

/-- Serial price-limited matching gives each opening maker its independent
interval intersection at that maker's own price. A taker cannot reach the
arbitrary suffix. The base s allows the induction to move across price levels. -/
theorem take_intersections (side : Side) (limit : Nat) (ms suffix : List Maker)
    (s d e : Nat) (order : d ≤ e) (guard : e-s ≤ eligible side limit ms) :
    take side limit (remaining ms (d-s) ++ suffix) (e - max s d) =
      (intervals ms s d e, remaining ms (e-s) ++ suffix) := by
  induction ms generalizing s with
  | nil =>
    have z : e - max s d = 0 := by simp [eligible] at guard; omega
    simp [remaining, intervals, z, take_zero]
  | cons m ms ih =>
    let finish := s + m.qty
    by_cases empty : e ≤ max s d
    · have unchanged : e-s = d-s := by omega
      simp [Nat.sub_eq_zero_of_le empty, take_zero, no_more _ _ _ _ empty, unchanged]
    · have cross : crosses side m.price limit = true := by
        cases hc : crosses side m.price limit
        · simp [eligible, hc] at guard; omega
        · rfl
      have tailBound : e-finish ≤ eligible side limit ms := by
        simp [eligible, cross] at guard; dsimp [finish]; omega
      have t := ih finish tailBound
      have span : min (m.qty - (d-s)) (e - max s d) = overlap s finish d e := by
        unfold overlap finish; omega
      have restDemand : (e - max s d) - overlap s finish d e = e - max finish d := by
        unfold overlap finish; omega
      have restMaker : (m.qty - (d-s)) - overlap s finish d e = m.qty - (e-s) := by
        unfold overlap finish; omega
      have beforeTail : d-s-m.qty = d-finish := by unfold finish; omega
      have afterTail : e-s-m.qty = e-finish := by unfold finish; omega
      have qpos : ¬ e - max s d = 0 := by omega
      simp only [remaining, List.cons_append, take, if_neg qpos, cross, if_true,
        or_true, span, restDemand, beforeTail, t, restMaker, afterTail]
      change (emitFill _ (overlap s finish d e) _ (intervals ms finish d e), _) =
        (emitFill m (overlap s finish d e) _ (intervals ms finish d e), _)
      by_cases has : overlap s finish d e = 0
      · simp [emitFill, has]
      · have full : overlap s finish d e = m.qty - (d-s) ↔ d < finish ∧ finish ≤ e :=
          full_overlap s m.qty d e has
        simp [emitFill, has, full, finish]

/-- Intervening passive activities must preserve every protected opening
maker. The suffix transformer represents their realized order/cancel result,
including a capacity rejection. The capacity scheduler determines that result. -/
inductive Action
  | taker (t : Taker)
  | passive (editSuffix : List Maker → List Maker)

def Guarded (side : Side) (ms : List Maker) (d : Nat) : List Action → Prop
  | [] => True
  | .taker t :: rest => d + t.qty ≤ eligible side t.limit ms ∧ Guarded side ms (d+t.qty) rest
  | .passive _ :: rest => Guarded side ms d rest

/-- `split` is the persistent count of protected maker identities (including
empty placeholders). The serial interpreter edits only the trailing book. -/
def serial (side : Side) (split : Nat) (book : List Maker) :
    List Action → List (List Fill) × List Maker
  | [] => ([], book)
  | .taker t :: rest =>
    let (fills, next) := take side t.limit book t.qty
    let (later, final) := serial side split next rest
    (fills :: later, final)
  | .passive edit :: rest =>
    let next := book.take split ++ edit (book.drop split)
    let (later, final) := serial side split next rest
    ([] :: later, final)

def schedule (ms suffix : List Maker) (d : Nat) : List Action → List (List Fill) × List Maker
  | [] => ([], remaining ms d ++ suffix)
  | .taker t :: rest =>
    let (later, final) := schedule ms suffix (d+t.qty) rest
    (intervals ms 0 d (d+t.qty) :: later, final)
  | .passive edit :: rest =>
    let (later, final) := schedule ms (edit suffix) d rest
    ([] :: later, final)

private theorem remaining_length (ms : List Maker) (d : Nat) :
    (remaining ms d).length = ms.length := by
  induction ms generalizing d with
  | nil => rfl
  | cons m ms ih => simp [remaining, ih]

/-- All takers may have different limits. Guarded streams preserve the whole
ordered priced fill list, every slot-release flag, and the final book. -/
theorem stream_exact (side : Side) (ms suffix : List Maker) (d : Nat) (xs : List Action)
    (guard : Guarded side ms d xs) :
    serial side ms.length (remaining ms d ++ suffix) xs = schedule ms suffix d xs := by
  induction xs generalizing suffix d with
  | nil => rfl
  | cons x xs ih =>
    cases x with
    | taker t =>
      have step := take_intersections side t.limit ms suffix 0 d (d+t.qty) (by omega) (by simpa using guard.1)
      simp only [Nat.sub_zero, Nat.zero_max, Nat.add_sub_cancel_left] at step
      simp only [serial, step, ih _ _ guard.2, schedule]
    | passive edit =>
      have len := remaining_length ms d
      have takePart : (remaining ms d ++ suffix).take ms.length = remaining ms d := by
        rw [← len, List.take_left]
      have dropPart : (remaining ms d ++ suffix).drop ms.length = suffix := by
        rw [← len, List.drop_left]
      simp only [serial, takePart, dropPart, ih _ _ guard, schedule]

def supply : List Maker → Nat
  | [] => 0
  | m :: ms => m.qty + supply ms

def lots : List Fill → Nat
  | [] => 0
  | x :: xs => x.qty + lots xs

private theorem lots_emit (m : Maker) (q : Nat) (released : Bool) (fs : List Fill) :
    lots (emitFill m q released fs) = q + lots fs := by
  by_cases zero : q = 0 <;> simp [emitFill, zero, lots]

/-- Adjacent maker intervals partition the available fill lots exactly. -/
theorem lots_partition (ms : List Maker) (s d e : Nat) (de : d ≤ e) :
    lots (intervals ms s d e) = overlap s (s+supply ms) d e := by
  induction ms generalizing s with
  | nil => simp [intervals, supply, lots, overlap]; omega
  | cons m ms ih =>
    simp only [intervals, lots_emit, ih, supply, overlap]
    omega

private theorem eligible_le_supply (side : Side) (limit : Nat) (ms : List Maker) :
    eligible side limit ms ≤ supply ms := by
  induction ms with
  | nil => exact Nat.le_refl _
  | cons m ms ih => simp [eligible, supply]; split <;> omega

theorem all_requested_lots (side : Side) (ms : List Maker) (t : Taker) (d : Nat)
    (guard : d+t.qty ≤ eligible side t.limit ms) :
    lots (intervals ms 0 d (d+t.qty)) = t.qty := by
  have := eligible_le_supply side t.limit ms
  rw [lots_partition ms 0 d (d+t.qty) (by omega)]
  simp [overlap]
  omega

/-- IDs of all maker endpoints in (d,e], in their opening-book order. The
positive-quantity guard excludes zero-length intervals from the release set. -/
def endpoints : List Maker → Nat → Nat → Nat → List Nat
  | [], _, _, _ => []
  | m :: ms, s, d, e =>
    let finish := s + m.qty
    let later := endpoints ms finish d e
    if 0 < m.qty ∧ d < finish ∧ finish ≤ e then m.id :: later else later

theorem released_ids (ms : List Maker) (s d e : Nat) :
    ((intervals ms s d e).filter Fill.releaseSlot).map Fill.maker = endpoints ms s d e := by
  induction ms generalizing s with
  | nil => rfl
  | cons m ms ih =>
    let finish := s+m.qty
    by_cases z : overlap s finish d e = 0
    · have none : ¬(0 < m.qty ∧ d < finish ∧ finish ≤ e) := by
        unfold overlap finish at *; omega
      simp [intervals, emitFill, endpoints, ← show finish = s+m.qty from rfl, z, none, ih]
    · have pos : 0 < m.qty := by unfold overlap finish at z; omega
      by_cases bound : d < finish ∧ finish ≤ e <;>
        simp [intervals, emitFill, endpoints, ← show finish = s+m.qty from rfl, z, pos, bound, ih]

/-- Two FIFO makers at 100, followed by one at 103. The first taker consumes
one maker and part of the next. The second finishes both remaining makers at
their respective maker prices. A looser final limit cannot repair a tighter
earlier one which would have left an unfilled remainder. -/
private def exampleBook : List Maker := [⟨1,100,2⟩, ⟨2,100,3⟩, ⟨3,103,4⟩]

example : schedule exampleBook [] 0 [.taker ⟨100,3⟩, .taker ⟨103,6⟩] =
    ([[⟨1,100,2,true⟩, ⟨2,100,1,false⟩], [⟨2,100,2,true⟩, ⟨3,103,4,true⟩]],
      [⟨1,100,0⟩, ⟨2,100,0⟩, ⟨3,103,0⟩]) := by decide

example : ¬Guarded .asks exampleBook 0 [.taker ⟨100,6⟩, .taker ⟨103,3⟩] := by
  simp [Guarded, eligible, crosses, exampleBook]

end CoreB.OpeningLevels
