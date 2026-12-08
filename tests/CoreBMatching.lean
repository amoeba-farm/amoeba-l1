import Std

/-!
Run with Lean 4.19.0: lean tests/CoreBMatching.lean (from tensor/).
These are models of single-price FIFO demand and funded top-tick trading.
The corresponding CUDA routines are engine/contested.cuh::level_pass and
tc.cuh::co_free, co_admits, do_limit, do_cancel.
-/

namespace CoreB.Fifo

/-- One maker at a fixed price. Arrival and cancellation are measured in
cumulative eligible taker demand at their respective event positions. -/
structure Maker where
  arrival : Nat
  qty : Nat
  deadline : Nat

def start (m : Maker) (x : Nat) := max x m.arrival
def finish (m : Maker) (x : Nat) :=
  max (start m x) (min (start m x + m.qty) m.deadline)

/-- Demand beyond the last taker in the range cannot fill a maker here. -/
def filled (h : Nat) (m : Maker) (x : Nat) :=
  min h (finish m x) - min h (start m x)

theorem clip_input (h x : Nat) (m : Maker) :
    min h (finish m (min h x)) = min h (finish m x) := by
  simp only [finish, start]; omega

theorem filled_clip (h x : Nat) (m : Maker) :
    filled h m (min h x) = filled h m x := by
  simp only [filled, clip_input, start]; omega

/-- For a cancel at or beyond the horizon the maker has the same clipped
frontier as a maker with its whole quantity available. -/
theorem late_cancel (h x : Nat) (m : Maker) (late : h ≤ m.deadline) :
    min h (finish m x) = min h (max x m.arrival + m.qty) := by
  simp only [finish, start]; omega

/-- Every individual taker's half-open demand interval ends by h. Clipping
both maker endpoints preserves its overlap, including a tied cancel. Event
positions still determine the identity and validity of a cancel. -/
theorem taker_overlap (h u₀ u₁ x : Nat) (m : Maker) (hu : u₁ ≤ h) :
    min u₁ (min h (finish m (min h x))) - max u₀ (min h (start m (min h x))) =
      min u₁ (finish m x) - max u₀ (start m x) := by
  rw [clip_input]
  simp only [start]; omega

structure Run where
  qty : Nat
  floor : Nat
  deriving DecidableEq

def singleton (m : Maker) : Run := ⟨m.qty, m.arrival + m.qty⟩
def advance (r : Run) (x : Nat) := max (x + r.qty) r.floor
def join (a b : Run) : Run := ⟨a.qty + b.qty, max (a.floor + b.qty) b.floor⟩

theorem join_exact (a b : Run) (x : Nat) :
    advance (join a b) x = advance b (advance a x) := by
  simp only [advance, join]; omega

theorem join_assoc (a b c : Run) : join (join a b) c = join a (join b c) := by
  rcases a with ⟨aq, af⟩; rcases b with ⟨bq, bf⟩; rcases c with ⟨cq, cf⟩
  simp only [join, Run.mk.injEq]; constructor <;> omega

def summarize : List Maker → Run
  | [] => ⟨0, 0⟩
  | m :: ms => join (singleton m) (summarize ms)

def walk : List Maker → Nat → Nat
  | [], x => x
  | m :: ms, x => walk ms (finish m x)

theorem late_run_exact (ms : List Maker) (h x : Nat)
    (late : ∀ m ∈ ms, h ≤ m.deadline) :
    min h (walk ms x) = min h (advance (summarize ms) x) := by
  induction ms generalizing x with
  | nil => simp [walk, summarize, advance]
  | cons m ms ih =>
    have hm := late m (by simp)
    have ht : ∀ z ∈ ms, h ≤ z.deadline := by
      intro z hz; exact late z (by simp [hz])
    simp only [walk, summarize, join_exact, ih _ ht]
    have same := late_cancel h x m hm
    simp only [advance, singleton] at *
    omega

/-- Clipping the input at every maker preserves the entire list of fills. -/
def trace (h : Nat) : List Maker → Nat → List Nat
  | [], _ => []
  | m :: ms, x => filled h m x :: trace h ms (finish m x)

def clippedTrace (h : Nat) : List Maker → Nat → List Nat
  | [], _ => []
  | m :: ms, x =>
    filled h m (min h x) :: clippedTrace h ms (min h (finish m (min h x)))

theorem trace_clip (h : Nat) (ms : List Maker) (x y : Nat) (same : min h x = min h y) :
    clippedTrace h ms x = trace h ms y := by
  induction ms generalizing x y with
  | nil => rfl
  | cons m ms ih =>
    simp only [clippedTrace, trace, same, filled_clip, List.cons.injEq, true_and]
    apply ih
    rw [← Nat.min_assoc, Nat.min_self, clip_input]

end CoreB.Fifo

namespace CoreB.Margin

/-- A fixed execution trace changes one endpoint by a signed amount per
event. Keep the total and the least prefix change, including zero. -/
structure Summary where
  total : Int
  lowest : Int

def append (left right : Summary) : Summary :=
  ⟨left.total + right.total, min left.lowest (left.total + right.lowest)⟩

theorem append_assoc (a b c : Summary) :
    append (append a b) c = append a (append b c) := by
  cases a; cases b; cases c
  simp only [append, Summary.mk.injEq]
  omega

def summarize : List Int → Summary
  | [] => ⟨0, 0⟩
  | delta :: rest => append ⟨delta, min 0 delta⟩ (summarize rest)

theorem lowest_nonpos (deltas : List Int) : (summarize deltas).lowest ≤ 0 := by
  cases deltas <;> simp only [summarize, append] <;> omega

theorem summarize_append (left right : List Int) :
    summarize (left ++ right) = append (summarize left) (summarize right) := by
  induction left with
  | nil =>
    simp only [List.nil_append, summarize, append, Int.zero_add, Int.min_eq_right (lowest_nonpos right)]
  | cons delta rest ih => simp only [List.cons_append, summarize, ih, append_assoc]

def orderedSafe (opening : Int) : List Int → Prop
  | [] => 0 ≤ opening
  | delta :: rest => 0 ≤ opening ∧ orderedSafe (opening + delta) rest

theorem summary_is_exact (opening : Int) (deltas : List Int) :
    orderedSafe opening deltas ↔ 0 ≤ opening + (summarize deltas).lowest := by
  induction deltas generalizing opening with
  | nil => simp [orderedSafe, summarize]
  | cons delta rest ih =>
    simp only [orderedSafe, ih, summarize, append]
    have low := lowest_nonpos rest
    omega

def firstFailure (opening : Int) : List Int → Option Nat
  | [] => if 0 ≤ opening then none else some 0
  | delta :: rest =>
    if 0 ≤ opening then (firstFailure (opening + delta) rest).map Nat.succ else some 0

theorem summary_skips_safe_range (opening : Int) (deltas : List Int) :
    firstFailure opening deltas = none ↔ 0 ≤ opening + (summarize deltas).lowest := by
  rw [← summary_is_exact]
  induction deltas generalizing opening with
  | nil =>
    by_cases openingSafe : 0 ≤ opening <;> simp [firstFailure, orderedSafe, openingSafe]
  | cons delta rest ih =>
    by_cases openingSafe : 0 ≤ opening <;> simp [firstFailure, orderedSafe, openingSafe, ih]

theorem first_failure_in_left (opening : Int) (left right : List Int)
    (leftFails : ¬ orderedSafe opening left) :
    firstFailure opening (left ++ right) = firstFailure opening left := by
  induction left generalizing opening with
  | nil =>
    simp only [orderedSafe] at leftFails
    cases right <;> simp [firstFailure, leftFails]
  | cons delta rest ih =>
    by_cases openingSafe : 0 ≤ opening
    · simp only [orderedSafe, openingSafe, true_and] at leftFails
      simp [firstFailure, openingSafe, ih _ leftFails]
    · simp [firstFailure, openingSafe]

theorem first_failure_in_right (opening : Int) (left right : List Int)
    (safe : orderedSafe opening left) :
    firstFailure opening (left ++ right) =
      (firstFailure (opening + (summarize left).total) right).map (fun i => left.length + i) := by
  induction left generalizing opening with
  | nil => simp [summarize]
  | cons delta rest ih =>
    obtain ⟨openingSafe, restSafe⟩ := safe
    simp only [List.cons_append, firstFailure, if_pos openingSafe]
    rw [ih _ restSafe]
    simp only [summarize, append, List.length_cons, Option.map_map]
    rw [Int.add_assoc]
    apply congrArg (fun f => Option.map f _)
    funext i
    simp only [Function.comp_def]
    omega

/-- A tree node needs only the left summary and opening margin to choose
which child contains the first failing endpoint. -/
theorem first_failure_at_join (opening : Int) (left right : List Int) :
    firstFailure opening (left ++ right) =
      if 0 ≤ opening + (summarize left).lowest then
        (firstFailure (opening + (summarize left).total) right).map (fun i => left.length + i)
      else firstFailure opening left := by
  by_cases leftSafe : 0 ≤ opening + (summarize left).lowest
  · rw [if_pos leftSafe, first_failure_in_right _ _ _ ((summary_is_exact _ _).mpr leftSafe)]
  · rw [if_neg leftSafe, first_failure_in_left _ _ _ (fun h => leftSafe ((summary_is_exact _ _).mp h))]

/-- Amounts measured in k*T units, lots in whole lots. With only top-tick
asks resting, bid_gain=0, ask_gain=ask-max(0,ask-max(0,net)).
This specializes the lock and reservation terms of tc::co_free. -/
def topFree (cash net ask : Int) :=
  cash - (max 0 (-net) + max 0 (-(ask - max 0 (ask - max 0 net))))

theorem top_free_endpoints (cash net ask : Int) (qty : 0 ≤ ask) :
    topFree cash net ask = min cash (cash + net) := by
  simp only [topFree]; omega

/-- A top-tick maker can post even with zero available cash. -/
theorem can_post (cash net q : Int) (c : 0 ≤ cash) (hi : 0 ≤ cash + net) (qty : 0 ≤ q) :
    0 ≤ topFree cash net q := by
  rw [top_free_endpoints _ _ _ qty]; omega

/-- The crossing buyer's bid consumes the whole ask exactly when it can pay. -/
theorem can_buy (cash net q : Int) (hi : 0 ≤ cash + net) :
    0 ≤ topFree (cash - q) (net + q) 0 ↔ q ≤ cash := by
  rw [top_free_endpoints _ _ _ (by decide)]; omega

theorem maker_solvent (cash net q : Int) (c : 0 ≤ cash) (hi : 0 ≤ cash + net) (qty : 0 ≤ q) :
    0 ≤ topFree (cash + q) (net - q) 0 := by
  rw [top_free_endpoints _ _ _ (by decide)]; omega

/-- One destination ask, one equal-size source bid, then destination cancel.
There are distinct owners and at most one live order. On success that maker
has been consumed; on refusal the cancel removes its entire remaining order. -/
def transfer (q source dest : Nat) : Nat × Nat :=
  if q ≤ source then (source - q, dest + q) else (source, dest)

def bit (b : Bool) : Nat := if b then 1 else 0

/-- The first transfer tests the gate threshold; the next two distribute a
unit to each output. `left` and `right` can already contain arbitrary funds. -/
def gate (seed : Nat) (a b : Bool) (left right : Nat) : Nat × Nat :=
  let (_, split) := transfer 2 (seed + bit a + bit b) 0
  let (remaining, l) := transfer 1 split left
  let (_, r) := transfer 1 remaining right
  (l, r)

theorem gate_and (a b : Bool) (left right : Nat) :
    gate 0 a b left right = (left + bit (a && b), right + bit (a && b)) := by
  cases a <;> cases b <;> simp [gate, transfer, bit]

theorem gate_or (a b : Bool) (left right : Nat) :
    gate 1 a b left right = (left + bit (a || b), right + bit (a || b)) := by
  cases a <;> cases b <;> simp [gate, transfer, bit]

theorem gate_copy (a : Bool) (left right : Nat) :
    gate 1 a false left right = (left + bit a, right + bit a) := by
  simpa using gate_or a false left right

end CoreB.Margin

namespace CoreB.Capacity

/-- A guarded tile has a finite table of free-slot outputs and an affine
tail. `limit` can be the tile's number of passive insertions. Above that
count there is a free slot for every insertion, regardless of releases. -/
structure Transfer where
  apply : Int → Int
  limit : Int
  delta : Int
  limit_nonneg : 0 ≤ limit
  enough : ∀ f, limit ≤ f → apply f = f + delta
  debit : -limit ≤ delta

def append (left right : Transfer) : Transfer where
  apply f := right.apply (left.apply f)
  limit := left.limit + right.limit
  delta := left.delta + right.delta
  limit_nonneg := Int.add_nonneg left.limit_nonneg right.limit_nonneg
  enough f h := by
    have leftEnough : left.limit ≤ f := by
      have nonnegative := right.limit_nonneg
      omega
    rw [left.enough f leftEnough]
    have rightEnough : right.limit ≤ f + left.delta := by
      have debit := left.debit
      omega
    rw [right.enough _ rightEnough]
    omega
  debit := by
    have l := left.debit
    have r := right.debit
    omega

/-- The balances reaching a tile are independent of the reduction order. -/
theorem append_apply_assoc (a b c : Transfer) (free : Int) :
    (append (append a b) c).apply free = (append a (append b c)).apply free := rfl

/-- For nonnegative inputs, keep only the values indexed from zero to the
cutoff, exclusive. Every larger input uses the affine tail. -/
def lookup (tile : Transfer) (free : Int) : Int :=
  if free < tile.limit then tile.apply free else free + tile.delta

theorem lookup_exact (tile : Transfer) (free : Int) :
    lookup tile free = tile.apply free := by
  unfold lookup
  split
  · rfl
  · exact (tile.enough free (by omega)).symm

/-- A cut can also carry the admission bits of passive orders that a later
tile can cancel. The bit identities may change between cuts. For a fixed
incoming mask, an opening free count at least the number of insertions
guarantees their allocation. The final mask and net debit are then constant
in that count. -/
structure Frontier (In Out : Type) where
  apply : Int → In → Int × Out
  limit : Int
  delta : In → Int
  tail : In → Out
  limit_nonneg : 0 ≤ limit
  enough : ∀ f bits, limit ≤ f → apply f bits = (f + delta bits, tail bits)
  debit : ∀ bits, -limit ≤ delta bits

/-- Recording a passive insertion consumes one free slot exactly when there
is a slot available. `mark` records either the retained or dropped result. -/
def Frontier.insert {A B : Type} (mark : A → Bool → B) : Frontier A B where
  apply f bits := if 0 < f then (f - 1, mark bits true) else (f, mark bits false)
  limit := 1
  delta _ := -1
  tail bits := mark bits true
  limit_nonneg := by decide
  enough f bits h := by
    have positive : 0 < f := by omega
    simp [positive, Int.sub_eq_add_neg]
  debit _ := by decide

/-- Opening-book fills and passive-order cancels may return slots. A wrong
owner or missing order changes the observation, with zero slots returned. -/
def Frontier.release {A B : Type} (step : A → Nat × B) : Frontier A B where
  apply f bits := (f + (step bits).1, (step bits).2)
  limit := 0
  delta bits := (step bits).1
  tail bits := (step bits).2
  limit_nonneg := by decide
  enough _ _ _ := rfl
  debit _ := Int.ofNat_nonneg _

def Frontier.append {A B C : Type} (left : Frontier A B) (right : Frontier B C) :
    Frontier A C where
  apply f bits :=
    let mid := left.apply f bits
    right.apply mid.1 mid.2
  limit := left.limit + right.limit
  delta bits := left.delta bits + right.delta (left.tail bits)
  tail bits := right.tail (left.tail bits)
  limit_nonneg := Int.add_nonneg left.limit_nonneg right.limit_nonneg
  enough f bits h := by
    have hl : left.limit ≤ f := by
      have hr := right.limit_nonneg
      omega
    rw [left.enough f bits hl]
    have hr : right.limit ≤ f + left.delta bits := by
      have hb := left.debit bits
      omega
    simp only [right.enough _ _ hr, Int.add_assoc]
  debit bits := by
    have hl := left.debit bits
    have hr := right.debit (left.tail bits)
    omega

theorem Frontier.append_apply_assoc {A B C D : Type}
    (a : Frontier A B) (b : Frontier B C) (c : Frontier C D) (free : Int) (bits : A) :
    ((a.append b).append c).apply free bits = (a.append (b.append c)).apply free bits :=
  rfl

def Frontier.lookup {A B : Type} (tile : Frontier A B) (free : Int) (bits : A) : Int × B :=
  if free < tile.limit then tile.apply free bits else (free + tile.delta bits, tile.tail bits)

theorem Frontier.lookup_exact {A B : Type} (tile : Frontier A B) (free : Int) (bits : A) :
    tile.lookup free bits = tile.apply free bits := by
  unfold Frontier.lookup
  split
  · rfl
  · exact (tile.enough free bits (by omega)).symm

end CoreB.Capacity
