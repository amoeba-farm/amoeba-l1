import Std

/-!
Fixed-scope COMMIT catch-up for the execution mailbox. A later COMMIT may
become body-ready before the ordered PREPARE at the queue head. The producer
uses its last successfully ENQUEUED anchor, the sink its own APPLIED anchor.
The regular queue retains its WAL/credit/receipt transitions and may offer
the same COMMIT for dispatch later.

`verified` means a complete successful quorum/signature/ancestry check under
the pinned authority. `Header` is an abstract exact anchor identity. `body`
denotes the immutable authenticated bytes of a canonical locally sealed range;
equality models the sink's independently checked chain of range commitments.
No cryptographic or memory-synchronization claim is made by these definitions.

Each peer must retain its exact proof and bodies until its own sink has made
a safe copy. The producer can use a durable immutable archive or pin matching
generations. Backpressure on mailbox, results or witnesses must wait. The
ordinary WAL, publication credit and external output gates advance as before.
If an older job later faults or recovery loses an early proof, the original
fail-stop observation time and emitted output history need separate guarantees.
This proof compares valid traces ending at the same committed prefix.
-/
namespace CoreB.EarlyCommitMailbox

inductive Phase | prepare | commit deriving DecidableEq
abbrev Header := Nat

structure Path (B : Type) where
  scope : Nat
  anchor : Nat → Header
  body : Nat → B

structure Cert where
  scope : Nat
  phase : Phase
  verified : Bool
  target : Nat
  anchor : Header
  deriving DecidableEq

structure Frame (B : Type) where
  prior : Nat
  priorAnchor : Header
  cert : Cert
  data : List (Nat × B)

/-- Zero-based range i advances anchor i to anchor i+1. -/
def segment (p : Path B) (i : Nat) : Nat → List (Nat × B)
  | 0 => []
  | n+1 => (i, p.body i) :: segment p (i+1) n

theorem segment_join (p : Path B) (i n m : Nat) :
    segment p i n ++ segment p (i+n) m = segment p i (n+m) := by
  induction n generalizing i with
  | zero => simp [segment]
  | succ n ih =>
    rw [Nat.succ_add]
    simp only [segment, List.cons_append, List.cons.injEq, true_and]
    simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using ih (i+1)

/-- The actual endpoint certificate and every intervening range remain in
the mailbox item. A certificate cannot be relabeled to fit a smaller slot. -/
def Authorized (p : Path B) (durable width : Nat) (x : Frame B) : Prop :=
  x.cert.scope = p.scope ∧ x.cert.phase = .commit ∧ x.cert.verified = true ∧
  x.cert.anchor = p.anchor x.cert.target ∧ x.priorAnchor = p.anchor x.prior ∧
  x.prior < x.cert.target ∧ x.cert.target ≤ durable ∧ x.cert.target-x.prior ≤ width ∧
  x.data = segment p x.prior (x.cert.target-x.prior)

/-- Optional GPU admission. The real caller must also own a FREE generation,
retain the proof and all bytes, and publish READY before moving its frontier. -/
def offer (p : Path B) (enqueued durable width : Nat) (c : Cert) : Option (Frame B) :=
  if c.scope = p.scope ∧ c.phase = .commit ∧ c.verified = true ∧
    c.anchor = p.anchor c.target ∧ enqueued < c.target ∧ c.target ≤ durable ∧
    c.target-enqueued ≤ width then
    some ⟨enqueued, p.anchor enqueued, c, segment p enqueued (c.target-enqueued)⟩
  else none

theorem offer_sound (p : Path B) (atPos durable width : Nat) (c : Cert) (x : Frame B)
    (hit : offer p atPos durable width c = some x) :
    x.prior = atPos ∧ x.cert = c ∧ Authorized p durable width x := by
  unfold offer at hit
  split at hit
  · rename_i ok
    cases hit
    exact ⟨rfl,rfl,ok.1,ok.2.1,ok.2.2.1,ok.2.2.2.1,rfl,
      ok.2.2.2.2.1,ok.2.2.2.2.2.1,ok.2.2.2.2.2.2,rfl⟩
  · contradiction

theorem already_enqueued (p : Path B) (atPos durable width : Nat) (c : Cert)
    (covered : c.target ≤ atPos) : offer p atPos durable width c = none := by
  simp [offer, Nat.not_lt.mpr covered]

/-- The FIFO sink may consume only consecutive validated items, each checked at
its OWN durable frontier and mailbox width. No bound on packet-arrival order is
assumed. Widening the path across terms needs a separate safety argument. -/
inductive Chain (p : Path B) : Nat → List (Frame B) → Nat → Prop
  | empty (i) : Chain p i [] i
  | next {x xs stop durable width} (ready : Authorized p durable width x)
      (rest : Chain p x.cert.target xs stop) : Chain p x.prior (x :: xs) stop

theorem chain_monotone (h : Chain p i xs stop) : i ≤ stop := by
  induction h with
  | empty => omega
  | next ready _ ih =>
    obtain ⟨_,_,_,_,_,forward,_⟩ := ready
    omega

/-- Overlapping certificates emit only the new suffix. Lower intermediate
certificate targets can be omitted entirely if the larger frame fits. -/
theorem contiguous_bytes (h : Chain p i xs stop) :
    xs.flatMap Frame.data = segment p i (stop-i) := by
  induction h with
  | empty => simp [segment]
  | @next x xs stop durable width ready rest ih =>
    obtain ⟨_,_,_,_,_,forward,_,_,data⟩ := ready
    have upper := chain_monotone rest
    have nextPos : x.prior + (x.cert.target-x.prior) = x.cert.target := by omega
    have span : x.cert.target-x.prior + (stop-x.cert.target) = stop-x.prior := by omega
    simp only [List.flatMap_cons, data, ih]
    simpa only [nextPos, span] using segment_join p x.prior (x.cert.target-x.prior) (stop-x.cert.target)

structure Execution (S O : Type) where
  state : S
  rows : List (Nat × O)

/-- step may update arbitrarily coupled book/account state and return all
economic outputs and roots. An existing row prefix is kept at every step. -/
def consume (step : S → B → S × O) (s : Execution S O) (b : Nat × B) : Execution S O :=
  let (next, result) := step s.state b.2
  ⟨next, s.rows ++ [(b.1, result)]⟩

def drain (step : S → B → S × O) (s : Execution S O) : List (Frame B) → Execution S O
  | [] => s
  | x :: xs => drain step (x.data.foldl (consume step) s) xs

private theorem drain_flat (step : S → B → S × O) (s : Execution S O) (xs : List (Frame B)) :
    drain step s xs = (xs.flatMap Frame.data).foldl (consume step) s := by
  induction xs generalizing s with
  | nil => rfl
  | cons x xs ih => simp [drain, ih, List.foldl_append]

theorem canonical_execution (step : S → B → S × O) (s : Execution S O) (h : Chain p i xs stop) :
    drain step s xs = (segment p i (stop-i)).foldl (consume step) s := by
  rw [drain_flat, contiguous_bytes h]

/-- Same opening state and same committed endpoint imply exactly the same
final state AND ordered, indexed output rows across peers or dispatch policies. -/
theorem same_outcomes (step : S → B → S × O) (s : Execution S O)
    (early : Chain p i xs stop) (ordered : Chain p i ys stop) :
    drain step s xs = drain step s ys := by
  rw [canonical_execution step s early, canonical_execution step s ordered]

private theorem segment_labels (p : Path B) (i n : Nat) :
    (segment p i n).map Prod.fst = List.range' i n := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih => simp [segment, List.range', ih]

private theorem fold_labels (step : S → B → S × O) (s : Execution S O) (xs : List (Nat × B)) :
    ((xs.foldl (consume step) s).rows.map Prod.fst) = s.rows.map Prod.fst ++ xs.map Prod.fst := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih => simp [List.foldl_cons, ih, consume, List.append_assoc]

/-- Every ordinal of the extension occurs once in order, even when a lower
COMMIT was first omitted and is subsequently delivered as an already-enqueued job. -/
theorem no_gaps_or_duplicates (step : S → B → S × O) (s : Execution S O) (h : Chain p i xs stop) :
    (drain step s xs).rows.map Prod.fst = s.rows.map Prod.fst ++ List.range' i (stop-i) := by
  rw [canonical_execution step s h, fold_labels, segment_labels]

/-- Scan a contiguous run of checked jobs. A missing proof check stops the
scan before any later job. An unavailable body, oversized extension or full
mailbox stops the first fresh COMMIT. Stale COMMITs retain their original
ordered-queue handling. The input budget counts reserved mailbox cells. -/
private def done (p : Path B) (c : Cert) : Bool :=
  c.verified && decide (c.scope = p.scope) && decide (c.anchor = p.anchor c.target)

def scan (p : Path B) (durable width : Nat) (enqueued room : Nat) :
    List Cert → Nat × List (Frame B)
  | [] => (enqueued, [])
  | c :: cs =>
    if !done p c then (enqueued, [])
    else if c.phase = .prepare ∨ c.target ≤ enqueued then scan p durable width enqueued room cs
    else if room = 0 then (enqueued, [])
    else match offer p enqueued durable width c with
      | none => (enqueued, [])
      | some x =>
        let (last, later) := scan p durable width c.target (room-1) cs
        (last, x :: later)

def bypass (p : Path B) (durable width enqueued room : Nat) :
    List Cert → Nat × List (Frame B)
  | [] => (enqueued, [])
  | head :: tail =>
    if done p head && decide (head.phase = .prepare) && decide (durable < head.target) then
      scan p durable width enqueued room tail
    else (enqueued, [])

theorem scan_ready (p : Path B) (durable width enqueued room : Nat) (jobs : List Cert) :
    let (last, frames) := scan p durable width enqueued room jobs
    Chain p enqueued frames last ∧ frames.length ≤ room := by
  induction jobs generalizing enqueued room with
  | nil => exact ⟨.empty _, Nat.zero_le _⟩
  | cons c cs ih =>
    simp only [scan]
    split
    · exact ⟨.empty _, Nat.zero_le _⟩
    split
    · exact ih _ _
    split
    · exact ⟨.empty _, Nat.zero_le _⟩
    split
    · exact ⟨.empty _, Nat.zero_le _⟩
    next x he =>
      obtain ⟨prior, cert, valid⟩ := offer_sound p enqueued durable width c x he
      have rec := ih c.target (room-1)
      cases result : scan p durable width c.target (room-1) cs with
      | mk last later =>
        simp only [result] at rec ⊢
        rcases rec with ⟨chain, cap⟩
        constructor
        · rw [← prior]
          apply Chain.next valid
          simpa [cert] using chain
        · simp; omega

theorem bypass_ready (p : Path B) (durable width enqueued room : Nat) (jobs : List Cert) :
    let (last, frames) := bypass p durable width enqueued room jobs
    Chain p enqueued frames last ∧ frames.length ≤ room := by
  cases jobs with
  | nil => exact ⟨.empty _, Nat.zero_le _⟩
  | cons head tail =>
    simp only [bypass]
    split
    · exact scan_ready _ _ _ _ _ _
    · exact ⟨.empty _, Nat.zero_le _⟩

private theorem append_chain (left : Chain p i queued mid) (right : Chain p mid fresh stop) :
    Chain p i (queued ++ fresh) stop := by
  induction left with
  | empty => exact right
  | next ready _ ih => exact .next ready (ih right)

/-- Existing queued but not yet applied work stays in front of the new item.
The extension begins at the last enqueued anchor even when the listener lags. -/
theorem mailbox_extension (p : Path B) (durable width enqueued room : Nat)
    (jobs : List Cert) (inflight : Chain p applied pending enqueued) :
    let (last, fresh) := bypass p durable width enqueued room jobs
    Chain p applied (pending ++ fresh) last := by
  have h := bypass_ready p durable width enqueued room jobs
  cases eq : bypass p durable width enqueued room jobs with
  | mk last fresh =>
    simp only [eq] at h
    exact append_chain inflight h.1

private def examplePath : Path Nat := ⟨1, fun k => 10+k, fun k => 100+k⟩
private def prep75 : Cert := ⟨1, .prepare, true, 75, 85⟩
private def commit74 : Cert := ⟨1, .commit, true, 74, 84⟩

/-- The local body through 74 is durable. The checked PREPARE through 75
remains at the queue head. Exactly range 73→74 is dispatched, even if the
COMMIT appears twice. An unchecked intervening job suppresses this bypass. -/
example : let jobs := [prep75, commit74, commit74]
    let result := bypass examplePath 74 8 73 1 jobs
    result.1 = 74 ∧ result.2.flatMap Frame.data = [(73,173)] ∧
    (bypass examplePath 74 8 73 1 [prep75, {prep75 with verified := false}, commit74]).1 = 73 := by
  decide


/-- The queue owner has already handed the execution sink a certified, exact
    prefix through `staged`. A local response also needs its own persisted
    prefix and a verified commit on the same chain. Only whole signed targets
    enter the reduction. A certificate above either limit cannot be clipped. -/
def usable (p : Path B) (staged durable : Nat) (c : Cert) : Bool :=
  decide (c.verified = true ∧ c.phase = .commit ∧ c.scope = p.scope ∧
    c.anchor = p.anchor c.target ∧ c.target ≤ staged ∧ c.target ≤ durable)

def earned (p : Path B) (staged durable : Nat) : List Cert → Nat
  | [] => 0
  | c :: cs => max (if usable p staged durable c then c.target else 0) (earned p staged durable cs)

/-- Worker partitions, reverse ends of a queue and duplicate reads compose
    with max. The actual credit is max of the old credit and this result. -/
theorem earned_append (p : Path B) (s d : Nat) (xs ys : List Cert) :
    earned p s d (xs ++ ys) = max (earned p s d xs) (earned p s d ys) := by
  induction xs with
  | nil => simp [earned]
  | cons x xs ih => simp [earned, ih, Nat.max_assoc]

theorem earned_witness (p : Path B) (s d : Nat) (jobs : List Cert) :
    earned p s d jobs = 0 ∨
      ∃ c ∈ jobs, usable p s d c = true ∧ earned p s d jobs = c.target := by
  induction jobs with
  | nil => exact Or.inl rfl
  | cons a as ih =>
    by_cases h : usable p s d a = true
    · by_cases b : earned p s d as ≤ a.target
      · exact Or.inr ⟨a, by simp, h, by simp [earned, h, Nat.max_eq_left b]⟩
      · have e : earned p s d (a :: as) = earned p s d as := by
          simp [earned, h, Nat.max_eq_right (by omega : a.target ≤ earned p s d as)]
        rcases ih with hz | ⟨c, hm, hc, eq⟩
        · exact Or.inl (e.trans hz)
        · exact Or.inr ⟨c, List.mem_cons_of_mem _ hm, hc, e.trans eq⟩
    · have e : earned p s d (a :: as) = earned p s d as := by simp [earned, h]
      rcases ih with hz | ⟨c, hm, hc, eq⟩
      · exact Or.inl (e.trans hz)
      · exact Or.inr ⟨c, List.mem_cons_of_mem _ hm, hc, e.trans eq⟩

example : earned examplePath 76 74 [prep75, {commit74 with verified := false},
    {commit74 with target := 76, anchor := 86}, commit74] = 74 ∧
    earned examplePath 76 73 [commit74] = 0 := by decide

end CoreB.EarlyCommitMailbox
