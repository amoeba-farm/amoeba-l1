import Std

/-!
One receipt covers an exact, canonical extent of a frozen wire image. It
identifies the range and file generation, the exact file extent and the
partition geometry. The model assumes a receipt follows a durable readback,
the two byte images stayed stable through comparison, and no writer changes
a receipt's storage generation afterwards. Scheduling rounds only group
valid receipts for union. The write, sync, readback and publish ordering
implements the premises.
-/
namespace CoreBDurableExtentReceipts

structure Ticket where
  term : Nat
  range : Nat
  generation : Nat
  fileEpoch : Nat
  bytes : Nat
  extentBytes : Nat
  deriving DecidableEq

structure Receipt where
  ticket : Ticket
  extent : Nat
  deriving DecidableEq

abbrev Image := Ticket → Nat → UInt8
abbrev Ledger := Ticket → Nat → Bool

def extentCount (p : Ticket) : Nat :=
  if p.bytes = 0 then 0 else (p.bytes - 1) / p.extentBytes + 1

def index (events : List Receipt) : Ledger :=
  fun ticket extent => events.any (fun r => decide (r = ⟨ticket, extent⟩))

def merge (left right : Ledger) : Ledger := fun ticket extent =>
  left ticket extent || right ticket extent

theorem mergeAssociative (a b c : Ledger) : merge (merge a b) c = merge a (merge b c) := by
  funext ticket extent
  exact Bool.or_assoc _ _ _

theorem mergeCommutative (a b : Ledger) : merge a b = merge b a := by
  funext ticket extent
  exact Bool.or_comm _ _

theorem mergeIdempotent (a : Ledger) : merge a a = a := by
  funext ticket extent
  simp [merge]

theorem indexAppend (a b : List Receipt) : index (a ++ b) = merge (index a) (index b) := by
  funext ticket extent
  exact List.any_append

def ready (p : Ticket) (ledger : Ledger) : Bool :=
  decide (p.extentBytes > 0) && (List.range (extentCount p)).all (ledger p)

def Exact (p : Ticket) (held disk : Image) : Prop :=
  ∀ offset, offset < p.bytes → held p offset = disk p offset

def Sound (held disk : Image) (events : List Receipt) : Prop :=
  ∀ (receipt : Receipt), receipt ∈ events →
    ∀ offset, offset < receipt.ticket.bytes →
      offset / receipt.ticket.extentBytes = receipt.extent →
      held receipt.ticket offset = disk receipt.ticket offset

theorem soundAppend (held disk : Image) (a b : List Receipt)
    (ha : Sound held disk a) (hb : Sound held disk b) : Sound held disk (a ++ b) := by
  intro r mem
  rcases List.mem_append.mp mem with hm | hm
  · exact ha r hm
  · exact hb r hm

theorem everyByteHasAnExtent (p : Ticket) (positive : 0 < p.extentBytes)
    (offset : Nat) (inside : offset < p.bytes) : offset / p.extentBytes < extentCount p := by
  have nonzero : p.bytes ≠ 0 := by omega
  simp only [extentCount, nonzero, if_false]
  have bound := (Nat.div_lt_iff_lt_mul positive).mp
    (Nat.lt_succ_self ((p.bytes - 1) / p.extentBytes))
  apply (Nat.div_lt_iff_lt_mul positive).mpr
  exact Nat.lt_of_le_of_lt (by omega) bound

theorem readyVerifiesExactExtentUnion (p : Ticket) (held disk : Image) (events : List Receipt)
    (sound : Sound held disk events) (done : ready p (index events) = true) :
    Exact p held disk := by
  simp only [ready, Bool.and_eq_true] at done
  obtain ⟨guard, all⟩ := done
  have positive : 0 < p.extentBytes := of_decide_eq_true guard
  intro offset inside
  have bound := everyByteHasAnExtent p positive offset inside
  have found := List.all_eq_true.mp all _ (List.mem_range.mpr bound)
  obtain ⟨receipt, mem, eq⟩ := List.any_eq_true.mp found
  have identity : receipt = ⟨p, offset / p.extentBytes⟩ := of_decide_eq_true eq
  subst receipt
  exact sound _ mem offset inside rfl

/-- Rounds compose by union with duplicate receipts counted only once. -/
theorem roundsVerifyExactUnion (p : Ticket) (held disk : Image) (a b : List Receipt)
    (ha : Sound held disk a) (hb : Sound held disk b)
    (readyBoth : ready p (merge (index a) (index b)) = true) : Exact p held disk := by
  apply readyVerifiesExactExtentUnion p held disk (a ++ b) (soundAppend held disk a b ha hb)
  simpa [indexAppend] using readyBoth

structure PrefixSummary where
  span : Nat
  contiguous : Nat
  complete : Bool

def combine (a b : PrefixSummary) : PrefixSummary :=
  ⟨a.span + b.span, if a.complete then a.span + b.contiguous else a.contiguous,
   a.complete && b.complete⟩

theorem combineAssociative (a b c : PrefixSummary) : combine (combine a b) c = combine a (combine b c) := by
  cases a with | mk an ap af =>
    cases b with | mk bn bp bf =>
      cases af <;> cases bf <;> simp [combine, Nat.add_assoc]

def unitSummary (ready : Bool) : PrefixSummary := ⟨1, if ready then 1 else 0, ready⟩

def summarize : List Bool → PrefixSummary
  | [] => ⟨0, 0, true⟩
  | ready :: rest => combine (unitSummary ready) (summarize rest)

def leadingReady : List Bool → Nat
  | [] => 0
  | true :: rest => 1 + leadingReady rest
  | false :: _ => 0

theorem prefixSummaryExact (ranges : List Bool) : (summarize ranges).contiguous = leadingReady ranges := by
  induction ranges with
  | nil => rfl
  | cons head rest ih => cases head <;> simp [summarize, unitSummary, combine, leadingReady, ih]

theorem summarizeAppend (a b : List Bool) : summarize (a ++ b) = combine (summarize a) (summarize b) := by
  induction a with
  | nil => simp [summarize, combine]
  | cons head rest ih => simp [summarize, ih, combineAssociative]

/-- All extents in a later range leave an earlier incomplete prefix closed. -/
theorem laterReadyDoesNotOpenGap (ranges : List Bool) :
    (summarize (false :: ranges)).contiguous = 0 := rfl

theorem leadingReadyChecksEachRange (plans : List Ticket) (ledger : Ledger) :
    ∀ p, p ∈ plans.take (leadingReady (plans.map fun plan => ready plan ledger)) →
      ready p ledger = true := by
  induction plans with
  | nil => simp
  | cons head rest ih =>
    intro p member
    cases checked : ready head ledger with
    | false => simp [checked, leadingReady] at member
    | true =>
      have count :
          leadingReady ((head :: rest).map fun plan => ready plan ledger) =
            Nat.succ (leadingReady (rest.map fun plan => ready plan ledger)) := by
        simp [checked, leadingReady, Nat.succ_eq_add_one, Nat.add_comm]
      rw [count, List.take_succ_cons] at member
      rcases List.mem_cons.mp member with rfl | later
      · exact checked
      · exact ih p later

/-- The prefix produced by the ordered reduction includes complete bytes
    only, even when the component receipts arrived in different waves. -/
theorem exactPrefixAfterRounds (plans : List Ticket) (held disk : Image) (a b : List Receipt)
    (ha : Sound held disk a) (hb : Sound held disk b) :
    ∀ p, p ∈ plans.take ((summarize (plans.map fun plan => ready plan (merge (index a) (index b)))).contiguous) →
      Exact p held disk := by
  intro p hp
  rw [prefixSummaryExact] at hp
  exact roundsVerifyExactUnion p held disk a b ha hb (leadingReadyChecksEachRange _ _ p hp)

def oldFile : Ticket := ⟨1, 0, 8, 7, 9, 8⟩
def newFile : Ticket := { oldFile with fileEpoch := 8 }
def sawFirst : Receipt := ⟨newFile, 0⟩
def staleLast : Receipt := ⟨oldFile, 1⟩

/-- Two arrivals can still omit the second distinct extent. -/
theorem receiptCountCanMissExtent :
    [sawFirst, sawFirst].length = extentCount newFile ∧
    ready newFile (index [sawFirst, sawFirst]) = false := by decide

/-- Matching extent indices cannot certify a newer storage generation. -/
theorem untaggedExtentCanMixStorageEpochs :
    [sawFirst, staleLast].map Receipt.extent = [0,1] ∧
    ready newFile (index [sawFirst, staleLast]) = false := by decide

end CoreBDurableExtentReceipts
