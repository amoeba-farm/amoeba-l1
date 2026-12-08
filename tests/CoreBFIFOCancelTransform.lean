import Std

namespace CoreB.FIFOCancelTransform

/-- Each maker receives an interval on the cumulative take axis. If it has a
    cancel, only demand strictly before the cancel's take boundary can fill it. -/
def exitMaker (qty : Nat) (cancelAt : Option Nat) (enter : Nat) : Nat :=
  match cancelAt with
  | none => enter + qty
  | some stop => enter + min qty (stop - enter)

def UnitSlope (f : Nat → Nat) : Prop :=
  ∀ x, f x ≤ f (x + 1) ∧ f (x + 1) ≤ f x + 1

theorem exitMakerUnitSlope (qty : Nat) (cancelAt : Option Nat) :
    UnitSlope (exitMaker qty cancelAt) := by
  intro x
  cases cancelAt with
  | none => simp [exitMaker, Nat.add_assoc, Nat.add_comm 1]
  | some stop =>
    change x + min qty (stop - x) ≤ x + 1 + min qty (stop - (x + 1)) ∧
      x + 1 + min qty (stop - (x + 1)) ≤ x + min qty (stop - x) + 1
    omega

theorem exitMakerQty (qty enter : Nat) (cancelAt : Option Nat) :
    enter ≤ exitMaker qty cancelAt enter ∧ exitMaker qty cancelAt enter ≤ enter + qty := by
  cases cancelAt <;> simp [exitMaker]
  omega

theorem fillWithinCancel (qty stop enter : Nat) (before : enter ≤ stop) :
    exitMaker qty (some stop) enter ≤ stop := by
  simp only [exitMaker]
  omega

theorem expiredMaker (qty stop enter : Nat) (after : stop ≤ enter) :
    exitMaker qty (some stop) enter = enter := by
  simp only [exitMaker]
  omega

def keepOrder (first second : Nat → Nat) (x : Nat) := second (first x)

theorem joinAssociative (a b c : Nat → Nat) :
    keepOrder (keepOrder a b) c = keepOrder a (keepOrder b c) := by rfl

theorem joinUnitSlope (f g : Nat → Nat) (hf : UnitSlope f) (hg : UnitSlope g) :
    UnitSlope (keepOrder f g) := by
  intro x
  obtain ⟨increasing, bounded⟩ := hf x
  have shape : f (x+1) = f x ∨ f (x+1) = f x+1 := by omega
  rcases shape with eq | eq
  · simp [keepOrder, eq]
  · simpa [keepOrder, eq] using hg (f x)

/-- The slope can change at an inner knot or at a pulled-back outer knot. -/
theorem joinRises (f g : Nat → Nat) (hf : UnitSlope f) (x : Nat) :
    keepOrder f g (x+1) = keepOrder f g x + 1 ↔
      f (x+1) = f x + 1 ∧ g (f x+1) = g (f x)+1 := by
  obtain ⟨increasing, bounded⟩ := hf x
  have shape : f (x+1) = f x ∨ f (x+1) = f x+1 := by omega
  rcases shape with eq | eq
  · simp [keepOrder, eq]
  · simp [keepOrder, eq]

/-- Every outer knot can be lifted to one lower-bound search in the inner map.
    Plateaus preserve this equivalence when the first preimage is used. -/
theorem liftOuterKnot (f : Nat → Nat) (threshold lift : Nat)
    (inc : ∀ a b, a ≤ b → f a ≤ f b) (hits : threshold ≤ f lift)
    (first : ∀ x, x < lift → f x < threshold) (x : Nat) :
    threshold ≤ f x ↔ lift ≤ x := by
  constructor
  · intro h
    exact Nat.le_of_not_gt (fun wrong => Nat.not_lt_of_ge h (first x wrong))
  · intro h
    exact Nat.le_trans hits (inc lift x h)

/-- The uncanceled prefix is an additive offset. Only canceled makers
    contribute knots after translating their deadlines by this offset. -/
theorem rankCanceledMakers (qty nearby unconditional residual : Nat) :
    exitMaker qty (some nearby) (unconditional + residual) =
      unconditional + exitMaker qty (some (nearby - unconditional)) residual := by
  simp only [exitMaker]
  omega

def separates (knots : List Nat) (x y : Nat) : Prop :=
  ∀ k ∈ knots, k ≤ x ↔ k ≤ y

def constantSlopeOn (f : Nat → Nat) (knots : List Nat) : Prop :=
  ∀ x y, separates knots x y → (f (x + 1) = f x + 1 ↔ f (y + 1) = f y + 1)

/-- A canceled maker has two possible knots, even when its deadline falls
    before the first lot could have been fully filled. -/
theorem exitMakerKnots (qty deadline : Nat) :
    constantSlopeOn (exitMaker qty (some deadline)) [deadline - qty, deadline] := by
  intro x y h
  have start := h (deadline - qty) (by simp)
  have stop := h deadline (by simp)
  simp only [exitMaker]
  omega

/-- The union of native inner knots and one lifted knot per outer boundary
    describes every change in slope. No knot is duplicated across an interval
    just because the inner function is constant there. -/
theorem compositionKnots (f g : Nat → Nat) (inner outer : List Nat)
    (lift : Nat → Nat) (unit : UnitSlope f)
    (innerValid : constantSlopeOn f inner)
    (outerValid : constantSlopeOn g outer)
    (lowerBound : ∀ k ∈ outer, ∀ x, k ≤ f x ↔ lift k ≤ x) :
    constantSlopeOn (keepOrder f g) (inner ++ outer.map lift) := by
  intro x y h
  have innerSide : separates inner x y := by
    intro k hk
    exact h k (List.mem_append_left _ hk)
  have outerSide : separates outer (f x) (f y) := by
    intro k hk
    have liftedMember : lift k ∈ outer.map lift := List.mem_map_of_mem hk
    have sides := h (lift k) (List.mem_append_right _ liftedMember)
    exact (lowerBound k hk x).trans (sides.trans (lowerBound k hk y).symm)
  have fTwin := innerValid x y innerSide
  have gTwin := outerValid (f x) (f y) outerSide
  rw [joinRises f g unit x, joinRises f g unit y]
  constructor
  · rintro ⟨fx, gx⟩
    have fy := fTwin.mp fx
    exact ⟨fy, by simpa only [fy] using gTwin.mp gx⟩
  · rintro ⟨fy, gy⟩
    have fx := fTwin.mpr fy
    exact ⟨fx, by simpa only [fx] using gTwin.mpr gy⟩

theorem compositionKnotBudget (inner outer : List Nat) (lift : Nat → Nat) :
    (inner ++ outer.map lift).length = inner.length + outer.length := by simp

def applyMakers (makers : List (Nat × Option Nat)) (enter : Nat) : Nat :=
  makers.foldl (fun d maker => exitMaker maker.1 maker.2 d) enter

theorem applyMakersAppend (a b : List (Nat × Option Nat)) (enter : Nat) :
    applyMakers (a ++ b) enter = applyMakers b (applyMakers a enter) := by
  simp [applyMakers, List.foldl_append]

theorem openingPrefix (a b : List (Nat × Option Nat)) (enter : Nat) :
    applyMakers (a ++ b) enter =
      keepOrder (applyMakers a) (applyMakers b) enter := applyMakersAppend a b enter

/-- Arrival clips an incoming take coordinate to the first take that can
    see a newly resting maker. The following cancel cap uses this same start. -/
def arrivingExit (qty arrival : Nat) (cancelAt : Option Nat) (enter : Nat) : Nat :=
  exitMaker qty cancelAt (max arrival enter)

theorem arrivalClipUnitSlope (arrival : Nat) :
    UnitSlope (fun enter => max arrival enter) := by
  intro enter
  change max arrival enter ≤ max arrival (enter + 1) ∧
    max arrival (enter + 1) ≤ max arrival enter + 1
  omega

theorem arrivalClipKnots (arrival : Nat) :
    constantSlopeOn (fun enter => max arrival enter) [arrival] := by
  intro x y same
  have relative := same arrival (by simp)
  change max arrival (x+1) = max arrival x + 1 ↔
    max arrival (y+1) = max arrival y + 1
  omega

theorem arrivingExitUnitSlope (qty arrival : Nat) (cancelAt : Option Nat) :
    UnitSlope (arrivingExit qty arrival cancelAt) :=
  joinUnitSlope _ _ (arrivalClipUnitSlope arrival) (exitMakerUnitSlope qty cancelAt)

def possibleKnots (qty arrival deadline : Nat) : List Nat :=
  [arrival, if deadline - qty ≤ arrival then 0 else deadline - qty,
    if deadline ≤ arrival then 0 else deadline]

/-- Arrivals add one boundary. The two cancel boundaries have a single
    preimage unless the arrival has already passed them, in which case
    every incoming coordinate is on their right. -/
theorem arrivingExitKnots (qty arrival deadline : Nat) :
    constantSlopeOn (arrivingExit qty arrival (some deadline)) (possibleKnots qty arrival deadline) := by
  apply compositionKnots _ _ [arrival] [deadline - qty, deadline]
    (fun k => if k ≤ arrival then 0 else k)
  · exact arrivalClipUnitSlope arrival
  · exact arrivalClipKnots arrival
  · exact exitMakerKnots qty deadline
  · intro k _ x
    change k ≤ max arrival x ↔ (if k ≤ arrival then 0 else k) ≤ x
    split <;> omega

/-- A fixed point of the original effective-stock iteration has this
    transition. The output coordinate depends only on the predecessor,
    arrival, original quantity and first valid cancellation. -/
theorem fitStableStock (qty arrival deadline enter effective : Nat)
    (stable : effective = min qty (deadline - max arrival enter)) :
    max (enter + effective) (arrival + effective) =
      arrivingExit qty arrival (some deadline) enter := by
  simp only [arrivingExit, exitMaker]
  omega

theorem oneLotPerCanceledMaker (maker : Nat) (quantity : Nat) (nonempty : 0 < quantity) :
    arrivingExit quantity 0 (some (maker + 1)) maker = maker + 1 := by
  simp only [arrivingExit, exitMaker]
  omega

structure Maker where
  qty : Nat
  arrival : Nat
  deadline : Option Nat

def serve (rows : List Maker) (enter : Nat) : Nat :=
  rows.foldl (fun coordinate row => arrivingExit row.qty row.arrival row.deadline coordinate) enter

def originalStock (rows : List Maker) : Nat :=
  (rows.map Maker.qty).sum

/-- Every partial map may be evaluated for a coordinate at most total demand
    with an output at most demand plus that subtree's original stock. This
    is the checked bound for the 32-bit device representation. -/
theorem coordinateBound (rows : List Maker) (enter total : Nat)
    (arrivals : ∀ row ∈ rows, row.arrival ≤ total) :
    serve rows enter ≤ max total enter + originalStock rows := by
  induction rows generalizing enter with
  | nil =>
    simp [serve, originalStock]
    omega
  | cons row rest ih =>
    have rowBound := arrivals row (by simp)
    have otherBounds : ∀ candidate ∈ rest, candidate.arrival ≤ total := by
      intro candidate member
      exact arrivals candidate (List.mem_cons_of_mem _ member)
    let next := arrivingExit row.qty row.arrival row.deadline enter
    have effective := (exitMakerQty row.qty (max row.arrival enter) row.deadline).2
    have step : next ≤ max total enter + row.qty := by
      dsimp only [next, arrivingExit]
      omega
    have bounded : max total next ≤ max total enter + row.qty := by omega
    calc
      serve (row :: rest) enter = serve rest next := rfl
      _ ≤ max total next + originalStock rest := ih next otherBounds
      _ ≤ max total enter + originalStock (row :: rest) := by
        have sums : originalStock (row :: rest) = row.qty + originalStock rest := by
          simp [originalStock]
        rw [sums, ← Nat.add_assoc]
        exact Nat.add_le_add_right bounded _

/-- Pulling a boundary through a map that only moves demand forward
    yields an input no later than the boundary itself. -/
theorem pulledKnotBound (f : Nat → Nat) (threshold lifted : Nat)
    (forward : ∀ x, x ≤ f x) (lower : ∀ x, threshold ≤ f x ↔ lifted ≤ x) :
    lifted ≤ threshold := (lower threshold).mp (forward threshold)

/-- Reintroducing every canceled lot gives an upper bound for the exact
    exit coordinate. A new maker whose arrival is later than that bound
    starts an independent FIFO segment. -/
def withoutCancels (rows : List Maker) : List Maker :=
  rows.map (fun row => { row with deadline := none })

theorem noCancelUpper (rows : List Maker) (actual generous : Nat)
    (bounded : actual ≤ generous) :
    serve rows actual ≤ serve (withoutCancels rows) generous := by
  induction rows generalizing actual generous with
  | nil => exact bounded
  | cons row rest ih =>
    have starts : max row.arrival actual ≤ max row.arrival generous :=
      by omega
    have exitBound := (exitMakerQty row.qty (max row.arrival actual) row.deadline).2
    apply ih
    simp only [arrivingExit, exitMaker]
    cases h : row.deadline <;> simp [exitMaker, h] at exitBound ⊢ <;> omega

theorem serveAppend (first second : List Maker) (enter : Nat) :
    serve (first ++ second) enter = serve second (serve first enter) := by
  simp only [serve, List.foldl_append]

theorem arrivalAnchor (row : Maker) (actual : Nat) (safe : actual ≤ row.arrival) :
    arrivingExit row.qty row.arrival row.deadline actual =
    arrivingExit row.qty row.arrival row.deadline 0 := by
  simp only [arrivingExit, Nat.max_eq_left safe, Nat.max_zero]

theorem independentArrivalSuffix (earlier later : List Maker) (row : Maker) (enter : Nat)
    (anchor : serve (withoutCancels earlier) enter ≤ row.arrival) :
    serve (earlier ++ row :: later) enter = serve (row :: later) 0 := by
  rw [serveAppend]
  have bound := Nat.le_trans (noCancelUpper earlier enter enter (Nat.le_refl _)) anchor
  change serve later (arrivingExit row.qty row.arrival row.deadline (serve earlier enter)) =
    serve later (arrivingExit row.qty row.arrival row.deadline 0)
  rw [arrivalAnchor _ _ bound]

#print axioms exitMakerUnitSlope
#print axioms joinRises
#print axioms liftOuterKnot
#print axioms exitMakerKnots
#print axioms compositionKnots
#print axioms rankCanceledMakers
#print axioms openingPrefix
#print axioms independentArrivalSuffix
#print axioms arrivingExitKnots
#print axioms fitStableStock
#print axioms coordinateBound
#print axioms pulledKnotBound

end CoreB.FIFOCancelTransform
