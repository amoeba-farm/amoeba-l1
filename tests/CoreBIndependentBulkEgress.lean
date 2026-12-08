import Std

namespace CoreBIndependentBulkEgress

/-- Any two simultaneously resident tickets in one bounded SPSC ring map to distinct slots. -/
theorem distinct_slots (capacity tail a b : Nat) (start : tail ≤ a)
    (lt : a < b) (stop : b < tail + capacity) : a % capacity ≠ b % capacity := by
  intro same
  have ha := Nat.mod_add_div a capacity
  have hb := Nat.mod_add_div b capacity
  by_cases h : b / capacity ≤ a / capacity
  · have := Nat.mul_le_mul_left capacity h
    omega
  · have h' : a / capacity + 1 ≤ b / capacity := by omega
    have hm := Nat.mul_le_mul_left capacity h'
    rw [Nat.mul_add, Nat.mul_one] at hm
    omega

/-- A reference is earlier than its owner, in the same publication. Until the reader
    consumes the referencing slot, a legal later reservation cannot reuse the owner's slot. -/
theorem forward_owner_retained (c tail ref owner head write : Nat)
    (alive : tail ≤ ref) (forward : ref < owner) (released : owner < head)
    (next : head ≤ write) (bounded : write < tail+c) : owner % c ≠ write % c :=
  distinct_slots c tail owner write (by omega) (by omega) bounded

structure Heads where
  control : Nat
  bulk : Nat
  deriving DecidableEq, Repr

def publishControl (s : Heads) (n : Nat) := {s with control := s.control+n}
def publishBulk (s : Heads) (n : Nat) := {s with bulk := s.bulk+n}

/-- The two independent release stores commute. Each drainer owns its matching tail. -/
theorem separate_publications (s : Heads) (x y : Nat) :
    publishControl (publishBulk s x) y = publishBulk (publishControl s y) x := rfl

/-- On a shared FIFO with an unpublished reservation, a control record released past the
    reservation exposes the unfinished bulk record to every reader of the published prefix. -/
theorem shared_hole (bulk control head : Nat) (reserved : bulk < control) (visible : control < head) :
    bulk < head := Nat.lt_trans reserved visible

inductive Phase | active | done | requested deriving DecidableEq, Repr
open Phase
structure Peer where
  epoch : Nat
  cursor : Nat
  phase : Phase
  deriving DecidableEq, Repr

def request (s : Peer) : Peer := if s.phase == done then {s with phase:=requested} else s
def collect (s : Peer) : Peer :=
  if s.phase == requested then ⟨s.epoch+1, 0,active⟩ else s
def finish (s : Peer) (epoch top : Nat) : Peer :=
  if s.epoch == epoch && s.phase == active then ⟨epoch,top,done⟩ else s

/-- A full WANT logically resets a completed send immediately; the previous physical cursor is
    harmless until the sole producing worker collects it before its next take. -/
def logicalCursor (s : Peer) := if s.phase == requested then 0 else s.cursor
def consistent (s : Peer) (top : Nat) : Prop :=
  match s.phase with
  | active => s.cursor < top
  | done | requested => s.cursor = top
def originalWant (top cursor : Nat) := if cursor == top then 0 else cursor

theorem request_refines_inline_rewind (s : Peer) (top : Nat) (valid : consistent s top) :
    logicalCursor (request s) = originalWant top (logicalCursor s) := by
  cases s with
  | mk e i p =>
    cases p with
    | active =>
      simp [consistent] at valid
      simp [logicalCursor,request,originalWant,Nat.ne_of_lt valid]
    | done =>
      simp [consistent] at valid
      simp [logicalCursor,request,originalWant,valid]
    | requested => simp [logicalCursor,request,originalWant]

theorem collect_preserves_logical_cursor (s : Peer) :
    logicalCursor (collect s) = logicalCursor s := by
  cases s with | mk e i p => cases p <;> rfl

theorem collect_before_reserving (s : Peer) (top available budget : Nat)
    (valid : consistent s top) :
    min (available - (collect (request s)).cursor) budget =
      min (available - originalWant top (logicalCursor s)) budget := by
  have h := request_refines_inline_rewind s top valid
  have actual : ∀ t : Peer, (collect t).cursor = logicalCursor t := by
    intro t
    cases t with | mk e i p => cases p <;> rfl
  rw [actual, h]

theorem duplicate_request (s : Peer) : request (request s) = request s := by
  cases s with | mk e i p => cases p <;> rfl

theorem pending_survives_old_completed_mask (e i epoch top : Nat) :
    finish ⟨e,i,requested⟩ epoch top = ⟨e,i,requested⟩ := by simp [finish]

theorem full_replay_exactly_once (e i top : Nat) :
    let once := collect (request ⟨e,i,done⟩)
    collect (request once) = once ∧
    once = ⟨e+1,0,active⟩ ∧ finish once e top = once := by
  simp [request, collect, finish]

/-- A fixed-term released window intersects frozen admission, total range count,
    and physical retention. The same earlier allowance remains sound at any later
    owner cut after both durable cursors advance. -/
def cap (verified released credit count slots : Nat) :=
  min (min (verified+credit) count) (released+slots)

theorem sampled_cap_sound (v v' r r' credit count slots k : Nat)
    (hv : v ≤ v') (hr : r ≤ r') (earlier : k < cap v r credit count slots) :
    k < cap v' r' credit count slots := by
  simp only [cap, Nat.lt_min] at *
  omega

/-- The consumer can rely only on the monotonically published canonical prefix. -/
theorem prefix_slice_immutable {α : Type} (old new : Nat → α) (lo n readyBytes : Nat)
    (published : lo+n ≤ readyBytes) (held : ∀ j, j < readyBytes → old j = new j) :
    ∀ j, j < n → old (lo+j) = new (lo+j) := by
  intro j h
  exact held _ (by omega)

end CoreBIndependentBulkEgress
