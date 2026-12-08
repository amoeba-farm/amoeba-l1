import Std

/-!
Exact free-slot scheduling after the opening-FIFO and collateral guards of
engine/capacity_trace.cuh. Each passive limit has its stream position as ID.
Normalize the first matching owner cancel of a passive limit to `cancel id`.
Demand against the opening FIFO supplies `release count`; other actions which
leave capacity unchanged supply `release 0`. Multiple cancels of one ID must
not be counted twice. Receipt fields are handled by the caller.

Run from tensor/ with Lean 4.19.0: lean tests/CoreBCapacityRounds.lean
-/
namespace CoreB.CapacityRounds

/-- Consume as much of `need` as possible at entry, then return `give` slots. -/
structure Transfer where
  need : Nat
  give : Nat
  deriving DecidableEq

def Transfer.eval (t : Transfer) (f : Nat) := f - t.need + t.give

def join (l r : Transfer) : Transfer :=
  ⟨l.need + (r.need - l.give), r.give + (l.give - r.need)⟩

theorem join_eval (l r : Transfer) (f : Nat) :
    (join l r).eval f = r.eval (l.eval f) := by
  simp [join, Transfer.eval]
  omega

theorem join_assoc (a b c : Transfer) : join (join a b) c = join a (join b c) := by
  cases a; cases b; cases c
  simp [join]
  omega

inductive Event
  | add
  | release (count : Nat)
  | cancel (producer : Nat)
  deriving DecidableEq

abbrev Stream := Nat → Event
abbrev Bits := Nat → Bool

def transfer (kept : Bits) : Event → Transfer
  | .add => ⟨1, 0⟩
  | .release n => ⟨0, n⟩
  | .cancel j => ⟨0, if kept j then 1 else 0⟩

def summary (ev : Stream) (kept : Bits) (start : Nat) : Nat → Transfer
  | 0 => ⟨0, 0⟩
  | n+1 => join (summary ev kept start n) (transfer kept (ev (start + n)))

theorem summary_split (ev : Stream) (kept : Bits) (s n m : Nat) :
    summary ev kept s (n + m) =
      join (summary ev kept s n) (summary ev kept (s + n) m) := by
  induction m with
  | zero => simp [summary, join]
  | succ m ih =>
    change join (summary ev kept s (n + m)) (transfer kept (ev (s + (n + m)))) =
      join (summary ev kept s n) (join (summary ev kept (s + n) m)
        (transfer kept (ev ((s + n) + m))))
    rw [ih, join_assoc, Nat.add_assoc]

def opening (ev : Stream) (f : Nat) (kept : Bits) (i : Nat) :=
  (summary ev kept 0 i).eval f

theorem opening_succ (ev : Stream) (f : Nat) (kept : Bits) (i : Nat) :
    opening ev f kept (i + 1) = (transfer kept (ev i)).eval (opening ev f kept i) := by
  simp [opening, summary, join_eval]

def keepAt (op : Event) (f : Nat) : Bool :=
  match op with
  | .add => decide (0 < f)
  | _ => false

/-- One pass evaluates all prefix openings using the preceding pass's release bits. -/
def pass (ev : Stream) (f : Nat) (kept : Bits) : Bits :=
  fun i => keepAt (ev i) (opening ev f kept i)

def rounds (ev : Stream) (f : Nat) (seed : Bits) : Nat → Bits
  | 0 => seed
  | n+1 => pass ev f (rounds ev f seed n)

/-- Ordered allocator retains each producer bit for later cancel lookups. -/
structure State where
  free : Nat
  kept : Bits

def ordered (ev : Stream) (f : Nat) : Nat → State
  | 0 => ⟨f, fun _ => false⟩
  | i+1 =>
    let s := ordered ev f i
    ⟨match ev i with
      | .add => s.free - 1
      | .release n => s.free + n
      | .cancel j => if s.kept j then s.free + 1 else s.free,
     fun j => if i = j then keepAt (ev i) s.free else s.kept j⟩

def actual (ev : Stream) (f : Nat) : Bits :=
  fun i => keepAt (ev i) (ordered ev f i).free

theorem ordered_lookup (ev : Stream) (f i j : Nat) (h : j < i) :
    (ordered ev f i).kept j = actual ev f j := by
  induction i with
  | zero => omega
  | succ i ih =>
    change (if i = j then _ else _) = _
    by_cases eq : i = j
    · subst j; simp [actual]
    · simp only [if_neg eq]; exact ih (by omega)

/-- Cancel references in this representation must point strictly backward. -/
def Causal (ev : Stream) := ∀ k j, ev k = .cancel j → j < k

theorem exact_opening (ev : Stream) (h : Causal ev) (f i : Nat) :
    opening ev f (actual ev f) i = (ordered ev f i).free := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [opening_succ, ih]
    cases he : ev i with
    | add => simp [transfer, Transfer.eval, ordered, he]
    | release n => simp [transfer, Transfer.eval, ordered, he]
    | cancel j =>
      have hj := ordered_lookup ev f i j (h i j he)
      cases hb : actual ev f j <;> simp [transfer, Transfer.eval, ordered, he, hj, hb]

theorem actual_fixed (ev : Stream) (h : Causal ev) (f : Nat) :
    pass ev f (actual ev f) = actual ev f := by
  funext i
  change keepAt _ (opening ev f (actual ev f) i) = keepAt _ (ordered ev f i).free
  rw [exact_opening ev h]

/-- Only producer bits referenced by cancels before the opening can affect it. -/
def Reads (ev : Stream) (i j : Nat) := ∃ k < i, ev k = .cancel j

theorem opening_congr (ev : Stream) (f i : Nat) (a b : Bits)
    (agree : ∀ j, Reads ev i j → a j = b j) : opening ev f a i = opening ev f b i := by
  induction i with
  | zero => rfl
  | succ i ih =>
    have prev := ih fun j ⟨k, hk, he⟩ => agree j ⟨k, by omega, he⟩
    simp only [opening_succ, prev]
    cases he : ev i with
    | add | release => rfl
    | cancel j => simp [transfer, agree j ⟨i, by omega, he⟩]

/-- A round reaches i when every cancel in its prefix reads a producer
already reached by the preceding round. The bound uses only event positions. -/
def Reached (ev : Stream) : Nat → Nat → Prop
  | 0, _ => False
  | d+1, i => ∀ j, Reads ev i j → Reached ev d j

theorem rounds_exact (ev : Stream) (h : Causal ev) (f : Nat) (seed : Bits)
    (d i : Nat) (covered : Reached ev d i) : rounds ev f seed d i = actual ev f i := by
  induction d generalizing i with
  | zero => exact covered.elim
  | succ d ih =>
    have hg := opening_congr ev f i (rounds ev f seed d) (actual ev f)
      (fun j hj => ih j (covered j hj))
    simp only [rounds, pass, hg, exact_opening ev h, actual]

theorem finite_depth (ev : Stream) (h : Causal ev) (d i : Nat) (hi : i < d) :
    Reached ev d i := by
  induction d generalizing i with
  | zero => omega
  | succ d ih =>
    intro j
    rintro ⟨k, hk, he⟩
    have := h k j he
    exact ih j (by omega)

/-- Two passes suffice throughout a window when each eventual cancel target
was admitted before any release-producing cancel. Adds, takes and cancels can
still interleave later in the window, at arbitrary target distances. -/
theorem two_passes (ev : Stream) (h : Causal ev) (f n : Nat) (seed : Bits)
    (parents : ∀ j, Reads ev n j → ∀ k, ¬Reads ev j k) (i : Nat) (hi : i < n) :
    rounds ev f seed 2 i = actual ev f i := by
  apply rounds_exact ev h
  intro j
  rintro ⟨t, ht, he⟩
  intro k hk
  exact (parents j ⟨t, by omega, he⟩ k) hk

/-- Equality of successive bit vectors on the finite window certifies the
answer immediately, independently of any structural depth estimate. -/
theorem stable_exact (ev : Stream) (h : Causal ev) (f n : Nat) (bits : Bits)
    (stable : ∀ i < n, pass ev f bits i = bits i) (i : Nat) (hi : i < n) :
    bits i = actual ev f i := by
  induction i using Nat.strongRecOn with
  | ind i ih =>
    have hg := opening_congr ev f i bits (actual ev f) (by
      intro j
      rintro ⟨k, hk, he⟩
      have := h k j he
      exact ih j (by omega) (by omega))
    rw [← stable i hi]
    simp [pass, hg, exact_opening ev h, actual]

def Below (a b : Bits) := ∀ i, a i = true → b i = true

theorem opening_mono (ev : Stream) (f i : Nat) {a b : Bits} (ab : Below a b) :
    opening ev f a i ≤ opening ev f b i := by
  induction i with
  | zero => exact Nat.le_refl _
  | succ i ih =>
    simp only [opening_succ]
    cases ev i with
    | add | release => simp [transfer, Transfer.eval]; omega
    | cancel j =>
      have hj := ab j
      cases ha : a j <;> cases hb : b j <;> simp_all [transfer, Transfer.eval] <;> omega

theorem pass_mono (ev : Stream) (f : Nat) {a b : Bits} (ab : Below a b) :
    Below (pass ev f a) (pass ev f b) := by
  intro i
  have hi := opening_mono ev f i ab
  cases he : ev i <;> simp [pass, he, keepAt] <;> omega

def lower : Bits := fun _ => false
def upper : Bits := fun _ => true

/-- A bracket of seed bits encloses the true answers after any number of passes. -/
theorem bracket (ev : Stream) (h : Causal ev) (f d : Nat) :
    Below (rounds ev f lower d) (actual ev f) ∧
      Below (actual ev f) (rounds ev f upper d) := by
  induction d with
  | zero => simp [rounds, Below, lower, upper]
  | succ d ih =>
    have hl := pass_mono ev f ih.1
    have hu := pass_mono ev f ih.2
    rw [actual_fixed ev h f] at hl hu
    exact ⟨hl, hu⟩

/-- With all bits initially retained, only true-to-false changes can occur. -/
theorem descending (ev : Stream) (f d : Nat) :
    Below (rounds ev f upper (d+1)) (rounds ev f upper d) := by
  induction d with
  | zero => simp [Below, rounds, upper]
  | succ d ih => exact pass_mono ev f ih

/-- Equal lower and upper bits can be used before the whole batch stabilizes. -/
theorem coincident_exact (ev : Stream) (h : Causal ev) (f d i : Nat)
    (same : rounds ev f lower d i = rounds ev f upper d i) :
    rounds ev f upper d i = actual ev f i := by
  rcases bracket ev h f d with ⟨hl, hu⟩
  specialize hl i
  specialize hu i
  rw [same] at hl
  cases hr : rounds ev f upper d i <;> cases ha : actual ev f i <;> simp_all

/-- Only bits read by a release-producing cancel need comparing. The output is
the NEW pass, including every unreferenced add whose input bit may be stale. -/
theorem releases_stable_exact (ev : Stream) (h : Causal ev) (f n : Nat) (bits : Bits)
    (stable : ∀ j, Reads ev n j → bits j = pass ev f bits j) (i : Nat) (hi : i < n) :
    pass ev f bits i = actual ev f i := by
  apply stable_exact ev h f n (pass ev f bits) _ i hi
  intro k hk
  have hg := opening_congr ev f k (pass ev f bits) bits (by
    intro j
    rintro ⟨t, ht, he⟩
    exact (stable j ⟨t, by omega, he⟩).symm)
  change keepAt _ (opening _ _ (pass ev f bits) k) = keepAt _ (opening _ _ bits k)
  rw [hg]

/-- With no opening free slots, alternating add/first-authorized-cancel pairs
can propagate one previously optimistic drop per round. -/
def alternating (i : Nat) : Event :=
  if i % 2 = 0 then .add else .cancel (i - 1)

private theorem even_add (i : Nat) : alternating (2*i) = .add := by
  simp [alternating]

private theorem odd_cancel (i : Nat) : alternating (2*i+1) = .cancel (2*i) := by
  simp [alternating, Nat.add_mod]

private theorem even_bound (bits : Bits) (i : Nat) : opening alternating 0 bits (2*i) ≤ 1 := by
  induction i with
  | zero => exact Nat.zero_le _
  | succ i ih =>
    rw [show 2*(i+1) = (2*i+1)+1 by omega, opening_succ, opening_succ, even_add, odd_cancel]
    cases he : bits (2*i) <;> simp [transfer, Transfer.eval, he] <;> omega

private theorem alternating_next (bits : Bits) (i : Nat) :
    pass alternating 0 bits (2*(i+1)) = bits (2*i) := by
  have hb := even_bound bits i
  simp only [pass, even_add, keepAt]
  rw [show 2*(i+1) = (2*i+1)+1 by omega, opening_succ, opening_succ, even_add, odd_cancel]
  cases he : bits (2*i) <;> simp [transfer, Transfer.eval, he] <;> omega

theorem alternating_lag (d i : Nat) :
    rounds alternating 0 upper d (2*i) = decide (d ≤ i) := by
  induction d generalizing i with
  | zero => simp [rounds, upper]
  | succ d ih =>
    cases i with
    | zero => rfl
    | succ i => simp only [rounds, alternating_next, ih, Nat.succ_le_succ_iff]

/-- The range classifier has established an opening FIFO release count for
each take. Cancels may name arbitrary earlier positions, including a take. -/
inductive Raw
  | add
  | take (freed : Nat)
  | cancel (producer : Nat) (atPrice owner : Bool)
  deriving DecidableEq

def kills : Raw → Nat → Bool
  | .cancel k true true, j => decide (k = j)
  | _, _ => false

def closed (raw : Nat → Raw) : Nat → Bits
  | 0 => fun _ => false
  | n+1 => fun j => closed raw n j || kills (raw n) j

def normalize (raw : Nat → Raw) (i : Nat) : Event :=
  match raw i with
  | .add => .add
  | .take n => .release n
  | .cancel j true true => if closed raw i j then .release 0 else .cancel j
  | _ => .release 0

def Earlier (raw : Nat → Raw) :=
  ∀ i j p o, raw i = .cancel j p o → j < i

theorem normalized_causal (raw : Nat → Raw) (h : Earlier raw) : Causal (normalize raw) := by
  intro i j he
  cases hr : raw i with
  | add | take => simp [normalize, hr] at he
  | cancel k p o =>
    cases p <;> cases o <;> simp [normalize, hr] at he
    split at he <;> simp_all [Earlier]

private theorem unclosed_producer (raw : Nat → Raw) (h : Earlier raw) (n j : Nat)
    (future : n ≤ j+1) : closed raw n j = false := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [closed, ih (by omega), Bool.false_or]
    cases hr : raw n with
    | add | take => rfl
    | cancel k p o =>
      have hk := h n k p o hr
      cases p <;> cases o <;> simp [kills] <;> omega

structure RawState where
  free : Nat
  live : Bits

def rawKeep (op : Raw) (f : Nat) : Bool :=
  match op with
  | .add => decide (0 < f)
  | _ => false

/-- Independent stream-order rule. Every matching owner cancel consults the
actual currently live slot and clears it. No first-cancel list is supplied. -/
def rawOrdered (raw : Nat → Raw) (f : Nat) : Nat → RawState
  | 0 => ⟨f, fun _ => false⟩
  | i+1 =>
    let s := rawOrdered raw f i
    let x := raw i
    ⟨match x with
      | .add => s.free - 1
      | .take n => s.free + n
      | .cancel j true true => if s.live j then s.free + 1 else s.free
      | _ => s.free,
     fun j => if i = j then rawKeep x s.free else s.live j && !kills x j⟩

private theorem norm_keep (raw : Nat → Raw) (i f : Nat) :
    keepAt (normalize raw i) f = rawKeep (raw i) f := by
  cases hr : raw i with
  | add | take => simp [normalize, hr, keepAt, rawKeep]
  | cancel k p o =>
    cases p <;> cases o <;> cases hc : closed raw i k <;> simp [normalize, hr, keepAt, rawKeep, hc]

/-- First-authorized-cancel normalization preserves every free count and live
bit of the independent allocator, including duplicate/absent/wrong-owner
and wrong-level cancels. Each order ID is its unique stream position. -/
theorem normalize_exact (raw : Nat → Raw) (h : Earlier raw) (f i : Nat) :
    (rawOrdered raw f i).free = (ordered (normalize raw) f i).free ∧
    ∀ j, (rawOrdered raw f i).live j =
      ((ordered (normalize raw) f i).kept j && !closed raw i j) := by
  induction i with
  | zero => exact ⟨rfl, fun _ => rfl⟩
  | succ i ih =>
    rcases ih with ⟨same, live⟩
    constructor
    · cases hr : raw i with
      | add | take => simp [rawOrdered, ordered, normalize, hr, same]
      | cancel j p o =>
        cases p <;> cases o <;> simp [rawOrdered, ordered, normalize, hr, same, live]
        cases hc : closed raw i j <;> cases hb : (ordered (normalize raw) f i).kept j <;> simp [hb]
    · intro j
      by_cases eq : i = j
      · subst j
        have hc := unclosed_producer raw h (i+1) i (Nat.le_refl _)
        simp [rawOrdered, ordered, hc, norm_keep, same]
      · simp only [rawOrdered, ordered, if_neg eq, live, closed]
        cases (ordered (normalize raw) f i).kept j <;> cases closed raw i j <;>
          cases kills (raw i) j <;> rfl

/-- A scheduled opening computed against the resolved global producer bits is
the free-slot count of the unnormalized serial allocator. -/
theorem raw_opening (raw : Nat → Raw) (h : Earlier raw) (f i : Nat) :
    opening (normalize raw) f (actual (normalize raw) f) i = (rawOrdered raw f i).free := by
  rw [exact_opening _ (normalized_causal _ h)]
  exact (normalize_exact raw h f i).1.symm

/-- End-to-end cutoff for a window: the last scan's free count and fresh keep
bits give the ordinary input to each add and cancel. Comparison is needed only
for producers of possible releases. Even a wrong-owner cancel which never
releases a slot reads the correct live bit. -/
theorem cutoff_trace (raw : Nat → Raw) (h : Earlier raw) (f n : Nat) (guess : Bits)
    (stable : ∀ j, Reads (normalize raw) n j →
      guess j = pass (normalize raw) f guess j) (i : Nat) (hi : i < n) :
    opening (normalize raw) f guess i = (rawOrdered raw f i).free ∧
    ∀ j < i, (pass (normalize raw) f guess j && !closed raw i j) = (rawOrdered raw f i).live j := by
  have causal := normalized_causal raw h
  have exactBit := releases_stable_exact _ causal f n guess stable
  constructor
  · rw [← raw_opening raw h f i]
    apply opening_congr
    intro j
    rintro ⟨k, hk, he⟩
    have hj := causal k j he
    exact (stable j ⟨k, by omega, he⟩).trans (exactBit j (by omega))
  · intro j hj
    rw [exactBit j (by omega), (normalize_exact raw h f i).2 j, ordered_lookup _ f i j hj]

end CoreB.CapacityRounds
