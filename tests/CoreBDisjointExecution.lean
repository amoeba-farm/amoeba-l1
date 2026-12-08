import Std

/-! At a fixed rolling prefix, prepare checked plans from a snapshot. The
writes include every resource that must change, including priority and
settlement fields. The footprint premise includes every input that can change
the plan, including which maker is next and what goes into an exact receipt.
A footprint may be conservative or selected by a separately checked guard. -/
namespace CoreB.DisjointExecution

abbrev State (K V : Type) := K → V

def Agrees (reads : K → Prop) (a b : State K V) : Prop :=
  ∀ k, reads k → a k = b k

structure Job (K V R : Type) where
  reads : K → Prop
  writes : K → Bool
  plan : State K V → State K V × R
  localPlan : ∀ a b, Agrees reads a b → plan a = plan b

def apply (j : Job K V R) (patch s : State K V) : State K V :=
  fun k => if j.writes k then patch k else s k

def Independent (a b : Job K V R) : Prop :=
  (∀ k, a.writes k = true → b.writes k = false ∧ ¬b.reads k) ∧
  (∀ k, b.writes k = true → a.writes k = false ∧ ¬a.reads k)

theorem untouched_reads (a b : Job K V R) (patch s : State K V)
    (h : Independent a b) : Agrees b.reads s (apply a patch s) := by
  intro k hr
  cases hw : a.writes k
  · simp [apply, hw]
  · exact False.elim ((h.1 k hw).2 hr)

theorem apply_commutes (a b : Job K V R) (p q s : State K V)
    (h : Independent a b) : apply b q (apply a p s) = apply a p (apply b q s) := by
  funext k
  cases ha : a.writes k <;> cases hb : b.writes k <;> simp [apply, ha, hb]
  exact False.elim (Bool.noConfusion ((h.1 k ha).1.symm.trans hb))

def serial (jobs : List (Job K V R)) (s : State K V) : State K V × List R :=
  match jobs with
  | [] => (s, [])
  | j :: tail =>
    let (patch, receipt) := j.plan s
    let (next, receipts) := serial tail (apply j patch s)
    (next, receipt :: receipts)

def evaluated (j : Job K V R) (opening : State K V) :
    (State K V → State K V) × R :=
  let (patch, receipt) := j.plan opening
  (apply j patch, receipt)

def independentWave (jobs : List (Job K V R)) (opening current : State K V) :
    State K V × List R :=
  let plans := jobs.map (fun j => evaluated j opening)
  (plans.foldl (fun state plan => plan.1 state) current, plans.map Prod.snd)

def PairwiseIndependent (jobs : List (Job K V R)) :=
  jobs.Pairwise Independent

theorem wave_exact (jobs : List (Job K V R)) (opening current : State K V)
    (disjoint : PairwiseIndependent jobs)
    (valid : ∀ j ∈ jobs, Agrees j.reads opening current) :
    independentWave jobs opening current = serial jobs current := by
  induction jobs generalizing current with
  | nil => rfl
  | cons j tail ih =>
    have pairs := List.pairwise_cons.mp disjoint
    have local_eq : j.plan opening = j.plan current := j.localPlan _ _
      (valid j (by simp))
    cases h : j.plan current with
    | mk patch receipt =>
      have hopen := local_eq.trans h
      have downstream : ∀ m ∈ tail, Agrees m.reads opening (apply j patch current) := by
        intro m hm k hr
        exact (valid m (by simp [hm]) k hr).trans
          (untouched_reads j m patch current (pairs.1 m hm) k hr)
      have rec := ih (apply j patch current) pairs.2 downstream
      simp [independentWave, evaluated, serial, hopen, h] at rec ⊢
      rw [← rec]
      exact ⟨rfl, rfl⟩

/-- Each lane uses its sole owning job for a resource. A sorted resource
index can find that owner directly. No lane needs to read another lane's
patched state or guess an order for a conflicting scatter. -/
def scatter (jobs : List (Job K V R)) (opening current : State K V) : State K V :=
  fun k =>
    match jobs.find? (fun j => j.writes k) with
    | none => current k
    | some j => (j.plan opening).1 k

theorem scatter_congr_at (jobs : List (Job K V R)) (opening s t : State K V)
    (k : K) (h : s k = t k) : scatter jobs opening s k = scatter jobs opening t k := by
  unfold scatter
  split <;> simp [h]

theorem scatter_no_writer (jobs : List (Job K V R)) (opening current : State K V)
    (k : K) (h : ∀ j ∈ jobs, j.writes k = false) :
    scatter jobs opening current k = current k := by
  have none : jobs.find? (fun j => j.writes k) = none := List.find?_eq_none.mpr (by
    intro j hj
    simp [h j hj])
  simp [scatter, none]

theorem scatter_exact (jobs : List (Job K V R)) (opening current : State K V)
    (h : PairwiseIndependent jobs) :
    (independentWave jobs opening current).1 = scatter jobs opening current := by
  induction jobs generalizing current with
  | nil => rfl
  | cons j tail ih =>
    have pairs := List.pairwise_cons.mp h
    have reducer :
        (independentWave (j::tail) opening current).1 =
        (independentWave tail opening (apply j (j.plan opening).1 current)).1 := by
      simp [independentWave, evaluated]
    rw [reducer, ih _ pairs.2]
    funext k
    cases own : j.writes k
    · have eq : apply j (j.plan opening).1 current k = current k := by simp [apply, own]
      rw [scatter_congr_at tail opening _ _ k eq]
      simp [scatter, List.find?_cons, own]
    · have no_other : ∀ m ∈ tail, m.writes k = false :=
        fun m hm => (pairs.1 m hm).1 k own |>.1
      rw [scatter_no_writer _ _ _ _ no_other]
      simp [scatter, List.find?_cons, own, apply]

theorem batch_start (jobs : List (Job K V R)) (opening : State K V)
    (h : PairwiseIndependent jobs) :
    independentWave jobs opening opening = serial jobs opening :=
  wave_exact jobs opening opening h (fun _ _ _ _ => rfl)

/-- A frozen plan can be computed for each independent job on the exact same
opening snapshot, then applied to its resource lanes. Keep receipts in their
original order even when writes are scheduled in the opposite order. -/
theorem two_way (a b : Job K V R) (s : State K V)
    (h : Independent a b) :
    let (pa, ra) := a.plan s
    let (pb, rb) := b.plan s
    serial [a,b] s = (apply a pa (apply b pb s), [ra, rb]) := by
  have p : PairwiseIndependent [a, b] :=
    .cons (by intro j hj; simp at hj; simpa [hj] using h) (.cons (by simp) .nil)
  rw [←batch_start _ _ p]
  cases ha : a.plan s with
  | mk pa ra =>
    cases hb : b.plan s with
    | mk pb rb =>
      simp [independentWave, evaluated, ha, hb, apply_commutes a b pa pb s h]

/-- Same account, two markets, two order requests. Applying the two outcomes
in separate market queues does not validate the shared collateral. -/
def reserveUnit (available : Nat) : Nat × Bool :=
  if available = 0 then (available, false) else (available-1, true)

theorem market_labels_insufficient :
    ((reserveUnit 1).2, (reserveUnit 1).2) ≠
      ((reserveUnit 1).2, (reserveUnit (reserveUnit 1).1).2) := by decide

#print axioms wave_exact
#print axioms scatter_exact
#print axioms two_way
#print axioms market_labels_insufficient
end CoreB.DisjointExecution
