import Std

/-! Rebase a speculatively executed exact suffix across an unknown prefix.
Only initial reads not shadowed by a suffix write become validation obligations.
Branching and subsequent read addresses can depend on every earlier value.
Guarded reuse returns the same ordered write log and result as serial execution
on the actual post-prefix state. It never imports an old speculative whole state. -/
namespace CoreB.DynamicSuffix

inductive Program (Key Value Output : Type)
  | halt (output : Output)
  | read (key : Key) (resume : Value → Program Key Value Output)
  | write (key : Key) (value : Value) (next : Program Key Value Output)

abbrev Store (Key Value : Type) := Key → Value
abbrev Log (Key Value : Type) := List (Key × Value)

structure Trace (Key Value Output : Type) where
  observed : Log Key Value
  newestWrites : Log Key Value
  output : Output

variable {K V O : Type} [DecidableEq K]

def lookup (k : K) : Log K V → Option V
  | [] => none
  | (j,v)::xs => if k=j then some v else lookup k xs

def overlay (w : Log K V) (base : Store K V) (k : K) : V :=
  (lookup k w).getD (base k)

def setCell (s : Store K V) (k : K) (v : V) : Store K V := fun j => if j=k then v else s j

theorem overlay_write (base : Store K V) (w : Log K V) (k : K) (v : V) :
    overlay ((k,v)::w) base = setCell (overlay w base) k v := by
  funext j
  by_cases h : j=k <;> simp [overlay, lookup, setCell, h]

def sequential : Program K V O → Store K V → O × Store K V
  | .halt out, s => (out,s)
  | .read k resume, s => sequential (resume (s k)) s
  | .write k v rest, s => sequential rest (setCell s k v)

def predict (base : Store K V) : Program K V O → Log K V → Trace K V O
  | .halt out, w => ⟨[],w,out⟩
  | .read k resume, w =>
    match lookup k w with
    | some v => predict base (resume v) w
    | none =>
      let t := predict base (resume (base k)) w
      {t with observed := (k,base k)::t.observed}
  | .write k v rest, w => predict base rest ((k,v)::w)

/-- Read-only oracles, iteration order, allocation failure, time, etc. must be
modeled as inputs or cells if they influence control flow or returned bytes. -/
def Valid (base : Store K V) (observations : Log K V) : Prop :=
  ∀ k v, (k,v) ∈ observations → base k = v

omit [DecidableEq K] in
theorem valid_cons (base : Store K V) (k : K) (v : V) (xs : Log K V) :
    Valid base ((k,v)::xs) ↔ base k=v ∧ Valid base xs := by
  constructor
  · intro h; exact ⟨h k v (by simp), fun i q hi => h i q (by simp [hi])⟩
  · rintro ⟨hv,hr⟩ j x hx
    rcases List.mem_cons.mp hx with eq | hx
    · cases eq; exact hv
    · exact hr j x hx

/-- The recorded concrete trace is replayable on any state passing just its
own first-read checks. Writes override base state for subsequent reads. -/
theorem predict_rebase (p : Program K V O) (guess real : Store K V) (w : Log K V)
    (ok : Valid real (predict guess p w).observed) :
    predict real p w = predict guess p w := by
  induction p generalizing w with
  | halt => rfl
  | write k v rest ih => exact ih _ ok
  | read k resume ih =>
    cases h : lookup k w with
    | some v =>
      simp only [predict, h] at ok ⊢
      exact ih v w ok
    | none =>
      simp only [predict, h, valid_cons] at ok ⊢
      rw [ok.1, ih (guess k) w ok.2]

/-- Relate the logger to a separate, ordinary exact interpreter. -/
theorem predict_serial (p : Program K V O) (base : Store K V) (w : Log K V) :
    let t := predict base p w
    (t.output, overlay t.newestWrites base) = sequential p (overlay w base) := by
  induction p generalizing w with
  | halt => rfl
  | write k v rest ih =>
    simp only [predict, sequential]
    rw [← overlay_write]; exact ih _
  | read k resume ih =>
    cases h : lookup k w with
    | some v =>
      have val : overlay w base k = v := by simp [overlay,h]
      simp only [predict, h, sequential, val]
      exact ih v w
    | none =>
      have val : overlay w base k = base k := by simp [overlay,h]
      simp only [predict, h, sequential, val]
      exact ih (base k) w

/-- For the actual post-prefix state, a successful footprint validation allows
the entire deterministic suffix to be skipped. The returned cell function and
all receipt/fill output equal serial execution on that actual prefix. -/
theorem reuse_suffix (p : Program K V O) (guess actual : Store K V)
    (ok : Valid actual (predict guess p []).observed) :
    let t := predict guess p []
    (t.output, overlay t.newestWrites actual) = sequential p actual := by
  have same := predict_rebase p guess actual [] ok
  have exactTrace := predict_serial p actual []
  rw [same] at exactTrace
  simpa [overlay,lookup] using exactTrace

structure Chunk (K V O : Type) where
  program : Program K V O
  guess : Store K V

def referenceChunks (chunks : List (Chunk K V O)) (initial : Store K V) : List O × Store K V :=
  match chunks with
  | [] => ([],initial)
  | c::cs =>
    let step := sequential c.program initial
    let tail := referenceChunks cs step.2
    (step.1::tail.1,tail.2)

/-- Each trace can be calculated on a different predicted predecessor. At
retirement try it against the actual predecessor, recomputing only failed
chunks. A failed chunk never invalidates all later independent work by fiat. -/
noncomputable def retireChunks (chunks : List (Chunk K V O)) (initial : Store K V) :
    List O × Store K V := by
  classical
  exact match chunks with
  | [] => ([],initial)
  | c::cs =>
    let t := predict c.guess c.program []
    let step := if Valid initial t.observed then (t.output,overlay t.newestWrites initial)
                else sequential c.program initial
    let tail := retireChunks cs step.2
    (step.1::tail.1,tail.2)

theorem retire_exact (chunks : List (Chunk K V O)) (initial : Store K V) :
    retireChunks chunks initial = referenceChunks chunks initial := by
  induction chunks generalizing initial with
  | nil => simp [retireChunks,referenceChunks]
  | cons c cs ih =>
    simp only [retireChunks, referenceChunks]
    by_cases accept : Valid initial (predict c.guess c.program []).observed
    · simp only [if_pos accept]
      have saved := reuse_suffix c.program c.guess initial accept
      have st := congrArg Prod.snd saved
      have out := congrArg Prod.fst saved
      simp only at st out
      rw [st, out, ih]
    · simp only [if_neg accept, ih]

#print axioms retire_exact
/-- One missing cancellation can change every later FIFO fill. Let the
standing same-price offers have IDs 1..m+2, in time order. Cancellation
of the last offer leaves the suffix buyers' makers 1..m. Cancellation of
the first leaves makers 2..m+1. Both prefixes have one valid cancellation. -/
theorem fifo_amplification (m i : Nat) (h : i<m) :
    (List.range' 1 (m+1))[i]'(by simp; omega) ≠ (List.range' 2 (m+1))[i]'(by simp; omega) := by
  simp [List.getElem_range']

#print axioms predict_rebase
#print axioms reuse_suffix
#print axioms fifo_amplification
end CoreB.DynamicSuffix
