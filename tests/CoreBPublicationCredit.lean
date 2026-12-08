import Std

/-!
A separate publication watermark for the fixed-term stream fixture. A queue
job becomes usable here only AFTER the GPU certificate verifier has accepted
it under the active authority. The scope models all verification domains and
the path supplies the exact local anchor at each range ordinal. `durable` is
the locally available contiguous authenticated body prefix, not a certificate
formation timestamp. The queue snapshot must be immutable during inspection.

This model counts ranges. Implementations with variable sizes must reserve
the corresponding bytes, proof jobs, body pins and generation-tagged storage.
The existing ordered machine owns journal locks, votes, body retirement,
receipts, canonical execution and the frontier used to gather future shares.
Crash safety requires keeping any bytes/proofs needed for replay according to
that machine's durability contract. The lookahead result grants proposal credit.

Run from tensor/ with Lean 4.19.0: lean tests/CoreBPublicationCredit.lean
-/
namespace CoreB.PublicationCredit

inductive Phase | prepare | commit deriving DecidableEq
inductive Status | formed | checking | verified | rejected deriving DecidableEq

structure Job where
  phase : Phase
  status : Status
  scope : Nat
  ordinal : Nat
  anchor : Nat
  deriving DecidableEq

structure Context where
  scope : Nat
  path : Nat → Nat
  durable : Nat
  offered : Nat

def Eligible (c : Context) (j : Job) : Prop :=
  j.phase = .commit ∧ j.status = .verified ∧ j.scope = c.scope ∧
  j.anchor = c.path j.ordinal ∧ j.ordinal ≤ c.durable ∧ j.ordinal ≤ c.offered

instance (c : Context) (j : Job) : Decidable (Eligible c j) := by
  unfold Eligible
  infer_instance

def candidate (c : Context) (j : Job) : Nat := if Eligible c j then j.ordinal else 0

def peak (c : Context) : List Job → Nat
  | [] => 0
  | j :: js => max (candidate c j) (peak c js)

theorem peak_append (c : Context) (xs ys : List Job) :
    peak c (xs ++ ys) = max (peak c xs) (peak c ys) := by
  induction xs with
  | nil => simp [peak]
  | cons _ _ ih => simp [peak, ih, Nat.max_assoc]

theorem peak_bound (c : Context) (jobs : List Job) (k : Nat) :
    peak c jobs ≤ k ↔ ∀ j ∈ jobs, Eligible c j → j.ordinal ≤ k := by
  induction jobs with
  | nil => simp [peak]
  | cons j js ih =>
    simp only [peak, Nat.max_le, ih, List.mem_cons, forall_eq_or_imp]
    by_cases h : Eligible c j <;> simp [candidate, h]

/-- A strict gain has a concrete fully verified COMMIT witness in the snapshot. -/
theorem peak_witness (c : Context) (jobs : List Job) (h : 0 < peak c jobs) :
    ∃ j ∈ jobs, Eligible c j ∧ j.ordinal = peak c jobs := by
  induction jobs with
  | nil => simp [peak] at h
  | cons j js ih =>
    simp only [peak] at h ⊢
    by_cases wins : peak c js ≤ candidate c j
    · rw [Nat.max_eq_left wins] at h ⊢
      by_cases use : Eligible c j
      · exact ⟨j, by simp, use, by simp [candidate, use]⟩
      · simp [candidate, use] at h
    · rw [Nat.max_eq_right (by omega : candidate c j ≤ peak c js)] at h ⊢
      obtain ⟨w, hw, he, hk⟩ := ih h
      exact ⟨w, by simp [hw], he, hk⟩

theorem peak_within (c : Context) (jobs : List Job) :
    peak c jobs ≤ c.durable ∧ peak c jobs ≤ c.offered := by
  constructor <;> apply (peak_bound _ _ _).mpr <;> intro j _ eligible
  · exact eligible.2.2.2.2.1
  · exact eligible.2.2.2.2.2

/-- Ordered owns the actual verifier queue (including its head), locks and all
canonical or durable cursors. A lookahead receives a snapshot of those jobs. -/
structure Pipeline (Ordered : Type) where
  ordered : Ordered
  credit : Nat

def observe (c : Context) (jobs : List Job) (s : Pipeline O) : Pipeline O :=
  {s with credit := max s.credit (peak c jobs)}

theorem gain_justified (c : Context) (jobs : List Job) (s : Pipeline O)
    (gain : s.credit < (observe c jobs s).credit) :
    ∃ j ∈ jobs, Eligible c j ∧ j.ordinal = (observe c jobs s).credit := by
  have h : s.credit < peak c jobs := by
    change s.credit < max s.credit (peak c jobs) at gain
    omega
  simpa [observe, Nat.max_eq_right (Nat.le_of_lt h)] using peak_witness c jobs (by omega)

theorem observation_commutes (c : Context) (xs ys : List Job) (s : Pipeline O) :
    observe c xs (observe c ys s) = observe c ys (observe c xs s) := by
  simp [observe]
  omega

/-- An ordered tick sees precisely the same head, mailbox, vote and execution
state. For a fixed input trace it may wait, fail, or apply that head as usual. -/
inductive Tick (O : Type) where
  | look (context : Context) (snapshot : List Job)
  | orderedStep (step : O → O)

def run (s : Pipeline O) : List (Tick O) → Pipeline O
  | [] => s
  | .look c jobs :: rest => run (observe c jobs s) rest
  | .orderedStep step :: rest => run {s with ordered := step s.ordered} rest

def reference (s : O) : List (Tick O) → O
  | [] => s
  | .look _ _ :: rest => reference s rest
  | .orderedStep step :: rest => reference (step s) rest

theorem ordered_projection (s : Pipeline O) (ticks : List (Tick O)) :
    (run s ticks).ordered = reference s.ordered ticks := by
  induction ticks generalizing s with
  | nil => rfl
  | cons t ts ih => cases t <;> simp [run, reference, ih, observe]

/-- Credit bounds uncommitted publication. A separate reservation bounds
material between retirement and publication, even if execution stalls. -/
def offerEnd (credit flight retired storage : Nat) := min (credit + flight) (retired + storage)

theorem publication_bounds (offered credit flight retired storage width : Nat)
    (h : offered + width ≤ offerEnd credit flight retired storage) :
    offered + width - credit ≤ flight ∧ offered + width - retired ≤ storage := by
  simp [offerEnd] at h
  omega

/-- The simultaneous reservation is exact for any proposed end ordinal. -/
theorem reservation_exact (endPos credit flight retired storage : Nat) :
    endPos ≤ offerEnd credit flight retired storage ↔
      endPos - credit ≤ flight ∧ endPos - retired ≤ storage := by
  simp [offerEnd]
  omega

/-- b retained ordinals have different residues in a ring of b cells. -/
theorem retained_slots_disjoint (retired b i j : Nat)
    (hi : retired ≤ i) (hi' : i < retired+b) (hj : retired ≤ j) (hj' : j < retired+b)
    (collision : i % b = j % b) : i = j := by
  have hb : 0 < b := by omega
  have qi := Nat.mod_add_div i b
  have qj := Nat.mod_add_div j b
  by_cases he : i / b = j / b
  · rw [collision, he] at qi; omega
  · by_cases h : i / b < j / b
    · have hh := Nat.mul_le_mul_left b (show i / b + 1 ≤ j / b by omega)
      rw [Nat.mul_add, Nat.mul_one] at hh
      omega
    · have hh := Nat.mul_le_mul_left b (show j / b + 1 ≤ i / b by omega)
      rw [Nat.mul_add, Nat.mul_one] at hh
      omega

private def exampleCtx : Context := ⟨1, fun i => 10+i, 8, 8⟩
private def blocked : Job := ⟨.prepare, .checking, 1, 4, 14⟩
private def ready : Job := ⟨.commit, .verified, 1, 8, 18⟩

/-- Looking past a pending PREPARE gains credit while the original queue stays intact. -/
example : let queue := [blocked, ready]
    let s : Pipeline (List Job) := ⟨queue, 0⟩
    (observe exampleCtx queue s).credit = 8 ∧ (observe exampleCtx queue s).ordered = queue := by decide

example : candidate exampleCtx {ready with status := .formed} = 0 ∧
    candidate exampleCtx {ready with anchor := 19} = 0 ∧
    candidate {exampleCtx with durable := 7} ready = 0 := by decide

/-- If the unresolved older proof later fails, a lookahead can already have
permitted another proposal. Equivalence of external proposal traces requires
additional scheduling assumptions even when ordered execution is identical. -/
example : let pending := [blocked, ready]
    let completed := [{blocked with status := .rejected}, ready]
    9 ≤ offerEnd (peak exampleCtx pending) 8 0 16 ∧ ¬9 ≤ offerEnd 0 8 0 16 ∧
      (completed.head?).map Job.status = some .rejected := by decide

/-- Eight committed but unretired ranges can already fill an eight-cell ring. -/
example : 9 - 8 ≤ 8 ∧ ¬9 ≤ offerEnd 8 8 0 8 := by decide

end CoreB.PublicationCredit
