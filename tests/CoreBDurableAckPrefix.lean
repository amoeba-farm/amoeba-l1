import Std

/-!
Fixed-term leader archive, indexed by logical range. A plan entry exists only
for a verified, posted and sealed range whose retained wire generation matches.
The plan and its full wire image stay immutable until all readers finish.
An Echo represents an acquired snapshot after a successful fsync and exact
readback. These storage and lifetime contracts are implementation premises.

The producer release-publishes the completed header and bytes. GPU readers
acquire before reading, join their per-job byte comparisons, then release a
tagged result. The owner acquires it and rechecks its logical identity. Slot
reclamation waits for all readers and writers, including stale workers. Tags
must be unique across physical-slot reuse throughout this observation window.
-/
namespace CoreBDurableAckPrefix

structure Echo where
  term : Nat
  index : Nat
  generation : Nat
  bytes : List UInt8
  deriving DecidableEq

abbrev Plan := Nat → Option Echo

/-- Includes byte length, offsets and original-index table via list equality. -/
def exactEcho (p : Plan) (k : Nat) (e : Echo) : Bool :=
  decide (e.index = k ∧ p k = some e)

theorem exact_match (p : Plan) (k : Nat) (e : Echo) :
    exactEcho p k e = true ↔ e.index = k ∧ p k = some e := by simp [exactEcho]

abbrev Ready := Nat → Bool

/-- Logical effect of a successfully acquired comparator result. -/
def record (p : Plan) (r : Ready) (e : Echo) : Ready :=
  fun k => r k || exactEcho p k e

theorem rejected_unchanged (p : Plan) (r : Ready) (e : Echo)
    (h : p e.index ≠ some e) : record p r e = r := by
  funext k
  by_cases hk : e.index = k
  · subst k; simp [record, exactEcho, h]
  · simp [record, exactEcho, hk]

theorem repeat_same (p : Plan) (r : Ready) (e : Echo) :
    record p (record p r e) e = record p r e := by
  funext k; cases r k <;> cases h : exactEcho p k e <;> simp [record, *]

theorem independent (p : Plan) (r : Ready) (a b : Echo) :
    record p (record p r a) b = record p (record p r b) a := by
  funext k; simp only [record]; rw [Bool.or_assoc, Bool.or_comm (exactEcho p k a), ← Bool.or_assoc]

/-- Parallel classification and OR reduction for each logical index. -/
theorem parallel_equals_serial (p : Plan) (r : Ready) (es : List Echo) (k : Nat) :
    (es.foldl (record p) r) k = (r k || es.any (exactEcho p k)) := by
  induction es generalizing r with
  | nil => simp
  | cons a es ih => simp [ih, record, Bool.or_assoc]

/-- Owner scans at most the number of posted ranges remaining in the term. -/
def frontier (r : Ready) (start : Nat) : Nat → Nat
  | 0 => start
  | n+1 => if r start then frontier r (start+1) n else start

/-- Exact characterization includes the first gap and the finite term end. -/
theorem frontier_spec (r : Ready) (s n : Nat) :
    s ≤ frontier r s n ∧ frontier r s n ≤ s+n ∧
    (∀ k, s ≤ k → k < frontier r s n → r k = true) ∧
    (frontier r s n < s+n → r (frontier r s n) = false) := by
  induction n generalizing s with
  | zero => simp [frontier]; omega
  | succ n ih =>
    cases h : r s with
    | false => simp [frontier, h]; omega
    | true =>
      simp only [frontier, h, if_true]
      obtain ⟨a,b,c,d⟩ := ih (s+1)
      exact ⟨by omega, by omega, fun k lo hi => by
        by_cases eq : k = s
        · simpa [eq] using h
        · exact c k (by omega) hi, fun hi => d (by omega)⟩

theorem frontier_monotone {r t : Ready} (h : ∀ k, r k = true → t k = true)
    (s n : Nat) : frontier r s n ≤ frontier t s n := by
  obtain ⟨_, rb, filled, _⟩ := frontier_spec r s n
  obtain ⟨lo, _, _, gap⟩ := frontier_spec t s n
  apply Nat.le_of_not_lt
  intro smaller
  have yes := h _ (filled _ lo smaller)
  have no := gap (by omega)
  simp_all

/-- A single owner may resume at its prior frontier after more verdicts arrive.
    This gives the same position as rescanning the entire posted window. -/
theorem resume_equals_rescan {r t : Ready} (h : ∀ k, r k = true → t k = true)
    (s n : Nat) :
    frontier t (frontier r s n) (s+n-frontier r s n) = frontier t s n := by
  induction n generalizing s with
  | zero => simp [frontier]
  | succ n ih =>
    cases hr : r s with
    | false => simp [frontier, hr, Nat.add_sub_cancel_left]
    | true =>
      have ht := h s hr
      simp only [frontier, hr, ht, if_true]
      rw [show s + (n+1) = (s+1)+n by omega]
      exact ih (s+1)

/-- Identical final owner position for arbitrary arrival order, retries and
    partial success, compared with the serial guarded ACK fold. -/
theorem final_equivalence (p : Plan) (r : Ready) (es : List Echo) (s n : Nat) :
    frontier (fun k => r k || es.any (exactEcho p k)) s n =
      frontier (es.foldl (record p) r) s n := by
  have eq : (fun k => r k || es.any (exactEcho p k)) = es.foldl (record p) r :=
    funext fun k => (parallel_equals_serial p r es k).symm
  rw [eq]

end CoreBDurableAckPrefix
