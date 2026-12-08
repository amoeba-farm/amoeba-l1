import Std

/-! A predecessor-independent guard for fixed financial effects. Tick ceiling
1023 and scale 2000 are those of the funded GPU profile. Arithmetic in the
specification is mathematical signed integer arithmetic. -/
namespace CoreB.CollateralSlacks

structure Balance where
  net : Int
  cash : Int
  bidLots : Int
  bidCost : Int
  askLots : Int
  askCost : Int

def Balance.add (s d : Balance) : Balance :=
  ⟨s.net+d.net,s.cash+d.cash,s.bidLots+d.bidLots,s.bidCost+d.bidCost,
    s.askLots+d.askLots,s.askCost+d.askCost⟩

def BookBounds (s : Balance) :=
  0≤s.bidLots ∧ 0≤s.askLots ∧ 0≤s.bidCost ∧ s.bidCost≤1023*s.bidLots ∧
  0≤s.askCost ∧ s.askCost≤1023*s.askLots

def marginTicks (s : Balance) : Int :=
  let short := max 0 (-s.net)
  let long := max 0 s.net
  let bidGain := 1023*(min s.bidLots short)-s.bidCost
  let askGain := s.askCost-1023*(max 0 (s.askLots-long))
  1023*short + max 0 (max (-bidGain) (-askGain))

theorem two_endpoints (s : Balance) (bounds : BookBounds s) :
    marginTicks s = max s.bidCost (1023*(s.askLots-s.net)-s.askCost) := by
  simp only [marginTicks]
  rcases bounds with ⟨_,_,_,_,_,_⟩
  omega

def low (s : Balance) := s.cash - 2000*s.bidCost
def high (s : Balance) := s.cash - 2000*(1023*(s.askLots-s.net)-s.askCost)

theorem solvent_iff (s : Balance) (bounds : BookBounds s) :
    0≤s.cash-2000*marginTicks s ↔ 0≤low s ∧ 0≤high s := by
  rw [two_endpoints s bounds]; unfold low high; omega

theorem low_add (s d : Balance) : low (s.add d) = low s+low d := by
  unfold low Balance.add; dsimp; omega

theorem high_add (s d : Balance) : high (s.add d) = high s+high d := by
  unfold high Balance.add; dsimp; omega

/-- Scalar maximum over a nonempty set of sample obligations. A sample
is the TOTAL delta since the opening state at a required check. -/
def peak (f : α → Int) (first : α) : List α → Int
  | [] => f first
  | x::xs => max (f x) (peak f first xs)

theorem peak_bound (f : α → Int) (first : α) (xs : List α) (limit : Int) :
    peak f first xs ≤ limit ↔ ∀ x ∈ first::xs, f x ≤ limit := by
  induction xs with
  | nil => simp [peak]
  | cons y ys ih =>
    change max (f y) (peak f first ys) ≤ limit ↔ _
    constructor
    · intro h x hx
      have a : f y ≤ limit := by omega
      have b : peak f first ys ≤ limit := by omega
      simp only [List.mem_cons] at hx
      rcases hx with rfl | rfl | hr
      · exact (ih.mp b) _ (by simp)
      · exact a
      · exact (ih.mp b) _ (by simp [hr])
    · intro h
      have a := h y (by simp)
      have b := ih.mpr (fun x hx => h x (by simp only [List.mem_cons] at hx ⊢; exact hx.elim Or.inl (fun z => Or.inr (Or.inr z))))
      omega

def bidNeed := peak (fun d => -(low d))
def askNeed := peak (fun d => -(high d))

/-- The exact all-success guard for any new opening state. Actual opening
net/cash and aggregate values are allowed to differ from the prediction. -/
theorem fixed_plan (s first : Balance) (rest : List Balance)
    (validBook : ∀ d ∈ first::rest, BookBounds (s.add d)) :
    (bidNeed first rest ≤ low s ∧ askNeed first rest ≤ high s) ↔
      ∀ d ∈ first::rest, 0 ≤ (s.add d).cash - 2000*marginTicks (s.add d) := by
  unfold bidNeed askNeed
  rw [peak_bound, peak_bound]
  constructor
  · rintro ⟨lo,hi⟩ d hd
    apply (solvent_iff _ (validBook d hd)).mpr
    rw [low_add,high_add]
    have a:=lo d hd; have b:=hi d hd; omega
  · intro h
    have both (d) (hd : d ∈ first::rest) := (solvent_iff _ (validBook d hd)).mp (h d hd)
    constructor <;> intro d hd <;> have sides := both d hd <;> rw [low_add, high_add] at sides <;> omega

/-- A machine-type range guard is a separate pair of extremes. Use on every
stored field and at each intermediate where the canonical path narrows or
branches on overflow. The sample set can differ by account and field. -/
theorem representable_prefixes (opening lower upper : Int) (first : Int) (rest : List Int) :
    (peak (fun delta => lower-delta) first rest ≤ opening ∧
     peak (fun delta => delta-upper) first rest ≤ -opening) ↔
      ∀ delta ∈ first::rest, lower ≤ opening+delta ∧ opening+delta ≤ upper := by
  rw [peak_bound,peak_bound]
  constructor
  · rintro ⟨lo,hi⟩ d hd; have a:=lo d hd; have b:=hi d hd; omega
  · intro h; constructor <;> intro d hd <;> have r:=h d hd <;> omega

def I64 (x : Int) := -9223372036854775808 ≤ x ∧ x ≤ 9223372036854775807
def I128 (x : Int) := -170141183460469231731687303715884105728 ≤ x ∧
                        x ≤ 170141183460469231731687303715884105727
def Fields64 (s : Balance) :=
  I64 s.net ∧ I64 s.cash ∧ I64 s.bidLots ∧ I64 s.bidCost ∧ I64 s.askLots ∧ I64 s.askCost

/-- This tighter bound keeps both differences of endpoint slacks and their
negations far from the 128-bit limits. Cast each operand before arithmetic. -/
theorem widened_endpoints (s : Balance) (fields : Fields64 s) :
    I128 (s.askLots-s.net) ∧ I128 (1023*(s.askLots-s.net)) ∧
    I128 (1023*(s.askLots-s.net)-s.askCost) ∧
    I128 (2000*(1023*(s.askLots-s.net)-s.askCost)) ∧ I128 (2000*s.bidCost) ∧
    (-2^86 < low s ∧ low s < 2^86) ∧ (-2^86 < high s ∧ high s < 2^86) := by
  simp only [Fields64,I64] at fields
  simp only [I128,low,high]; omega

theorem slack_difference_fits (s t : Balance) (hs : Fields64 s) (ht : Fields64 t) :
    I128 (low s-low t) ∧ I128 (low t-low s) ∧ I128 (high s-high t) ∧ I128 (high t-high s) := by
  have a:=widened_endpoints s hs; have b:=widened_endpoints t ht
  simp only [I128] at *; omega

/-- A rejected collateral candidate needs its own negative witness. Two
positive minima alone prove only that EVERY required check succeeded. -/
theorem rejected_iff (s : Balance) (bounds : BookBounds s) :
    s.cash-2000*marginTicks s < 0 ↔ low s < 0 ∨ high s < 0 := by
  have h:=solvent_iff s bounds; omega

structure Candidate where
  accepted : Bool
  trialFromOpening : Balance

/-- For a refused event d is its *tentative* delta from the chunk opening;
the next candidate must use the rolled-back predecessor. A fixed matching
plan supplies every hypothetical fill and reserve delta independently. -/
def dispositionMatches (s : Balance) (c : Candidate) : Prop :=
  if c.accepted then 0 ≤ (s.add c.trialFromOpening).cash - 2000*marginTicks (s.add c.trialFromOpening)
  else (s.add c.trialFromOpening).cash - 2000*marginTicks (s.add c.trialFromOpening) < 0

def endpointMatches (s : Balance) (c : Candidate) : Prop :=
  if c.accepted then -(low c.trialFromOpening) ≤ low s ∧ -(high c.trialFromOpening) ≤ high s
  else low s < -(low c.trialFromOpening) ∨ high s < -(high c.trialFromOpening)

theorem all_dispositions (s : Balance) (plan : List Candidate)
    (validBook : ∀ c ∈ plan, BookBounds (s.add c.trialFromOpening)) :
    (∀ c ∈ plan, endpointMatches s c) ↔ (∀ c ∈ plan, dispositionMatches s c) := by
  have one (c : Candidate) (hc : c ∈ plan) : endpointMatches s c ↔ dispositionMatches s c := by
    have b := validBook c hc
    cases yes : c.accepted
    · simp [endpointMatches, dispositionMatches, yes, rejected_iff _ b, low_add,high_add]; omega
    · simp [endpointMatches, dispositionMatches, yes, solvent_iff _ b, low_add,high_add]; omega
  exact ⟨fun h c hc => (one c hc).mp (h c hc),fun h c hc => (one c hc).mpr (h c hc)⟩

/-- Among refused-event thresholds, a componentwise larger pair adds no
obligation if a componentwise smaller threshold already fails solvency.
This compresses refusals to their Pareto-minimal frontier. -/
theorem dominated_refusal (openingL openingH lo₁ hi₁ lo₂ hi₂ : Int)
    (a : lo₁ ≤ lo₂) (b : hi₁ ≤ hi₂) (fail : openingL < lo₁ ∨ openingH < hi₁) :
    openingL < lo₂ ∨ openingH < hi₂ := by omega

/-- Accumulate field deltas and compare the old narrow bounds entirely in
i128. A delta certified as a difference of two representable stored values
need not itself fit i64. -/
theorem widen_prefix_guard (real prev next l h : Int) (a : I64 real) (b : I64 prev)
    (c : I64 next) (d : I64 l) (e : I64 h) :
    I128 (next-prev) ∧ I128 (real+(next-prev)) ∧ I128 (l-(next-prev)) ∧
    I128 ((next-prev)-h) ∧ I128 (-real) := by
  simp only [I64,I128] at *; omega

#print axioms all_dispositions
#print axioms dominated_refusal
#print axioms widen_prefix_guard
#print axioms fixed_plan
#print axioms representable_prefixes
#print axioms widened_endpoints
#print axioms slack_difference_fits
#print axioms rejected_iff
end CoreB.CollateralSlacks
