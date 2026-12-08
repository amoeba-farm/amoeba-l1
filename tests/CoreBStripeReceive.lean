import Std

namespace CoreB.StripeReceive

-- Claims on canonical native fragments are independent of packet order, source
-- port, or the datagram encoding. Sender and root validation occurs first.
structure Frame where
  source : Nat
  index : Nat
  packed : Bool
def stripe (f : Frame) : Nat := f.index / 64

theorem same_fragment_same_writer (a b : Frame) (h : a.index = b.index) :
    stripe a = stripe b := by simp [stripe,h]

inductive Cell where
  | empty | copying (owner : Nat) | ready (byte : Nat)
  deriving DecidableEq, Repr

def claim (owner : Nat) : Cell → Cell
  | .empty => .copying owner
  | c => c

def publish (owner byte : Nat) : Cell → Cell
  | .copying old => if old = owner then .ready byte else .copying old
  | c => c

def complete : Cell → Bool
  | .ready _ => true
  | _ => false

theorem duplicate_cannot_steal (a b : Nat) :
    claim b (claim a .empty) = .copying a := rfl
theorem published_once (a b x y : Nat) :
    publish b y (publish a x (claim a .empty)) = .ready x := by simp [claim,publish]
theorem copying_is_not_ready (a : Nat) : complete (claim a .empty) = false := rfl

-- A packed pair can overlap a native repair. Dropping the entire pair upon
-- finding either index occupied can strand the other half. Claim per half.
def pairAll (a b : Cell) (w : Nat) : Cell × Cell :=
  if a = .empty ∧ b = .empty then (claim w a, claim w b) else (a,b)
example : (pairAll (.ready 7) .empty 4).2 = .empty := by decide
example : (claim 4 (.ready 7), claim 4 .empty) = (Cell.ready 7, Cell.copying 4) := rfl

-- A generation check only on completion cannot undo a physical byte store.
structure Slot where
  gen : Nat
  bytes : Nat
  ready : Bool
  pins : Nat
  deriving DecidableEq, Repr

def recycle (s : Slot) : Slot :=
  if s.pins = 0 then ⟨s.gen + 1, 0, false, 0⟩ else s
def pin (s : Slot) : Slot := {s with pins := s.pins + 1}
theorem recycle_of_pinned (s : Slot) : recycle (pin s) = pin s := by
  simp [recycle,pin]

def lateCopy (s : Slot) (oldGen payload : Nat) : Slot :=
  let afterWrite := {s with bytes := payload}
  if s.gen = oldGen then {afterWrite with ready := true} else afterWrite

-- Reader of generation 8 already saw ready=true and may have hashed 17.
-- Delayed generation-7 transfer corrupts those bytes even while its own
-- generation-checked completion correctly refrains from setting a ready bit.
example : lateCopy ⟨8,17,true,0⟩ 7 81 = ⟨8,81,true,0⟩ := by decide

abbrev Cells := Nat → Cell
def put (s : Cells) (i : Nat) (c : Cell) : Cells := fun j => if j = i then c else s j

theorem different_fragments_commute (s : Cells) (a b : Nat) (x y : Cell) (h : a ≠ b) :
    put (put s a x) b y = put (put s b y) a x := by
  funext j
  by_cases ha : j = a
  · subst j; simp [put,h]
  · simp [put,ha]

-- Join requires every index published. A count of two claims for index zero
-- (e.g. indexed by source or datagram rather than fragment) says nothing about
-- the other cell.
example : ([0,0] : List Nat).length = 2 ∧ 1 ∉ ([0,0] : List Nat) := by decide

-- Track unique writer tickets, so a second completion cannot release the
-- first writer's loan. A single pin count without per-ticket completion
-- does not withstand duplicate completion notifications.
structure Epoch where
  gen : Nat
  live : List Nat
  deriving DecidableEq
inductive Action where
  | lend (ticket : Nat) | done (ticket : Nat) | reclaim

def step (e : Epoch) : Action → Epoch
  | .lend t => if t ∈ e.live then e else {e with live := t :: e.live}
  | .done t => {e with live := e.live.filter (· != t)}
  | .reclaim => if e.live.isEmpty then ⟨e.gen + 1, []⟩ else e

def otherThanDone (ticket : Nat) : Action → Prop
  | .done t => t ≠ ticket
  | _ => True

theorem held_step (e : Epoch) (t : Nat) (a : Action)
    (held : t ∈ e.live) (keep : otherThanDone t a) :
    (step e a).gen = e.gen ∧ t ∈ (step e a).live := by
  cases a with
  | lend q =>
    simp only [step]
    split <;> simp [held]
  | done q =>
    have different : t ≠ q := Ne.symm keep
    simp [step,held,different]
  | reclaim =>
    have nonempty : e.live.isEmpty = false := by
      cases h : e.live with
      | nil => simp [h] at held
      | cons a as => rfl
    simp [step,nonempty,held]

theorem generation_stable_until_join (es : List Action) (e : Epoch) (t : Nat)
    (held : t ∈ e.live) (keep : ∀ a ∈ es, otherThanDone t a) :
    (es.foldl step e).gen = e.gen ∧ t ∈ (es.foldl step e).live := by
  induction es generalizing e with
  | nil => simp [held]
  | cons a as ih =>
    obtain ⟨gen,still⟩ := held_step e t a held (keep a (by simp))
    obtain ⟨last,present⟩ := ih (step e a) still (fun b hb => keep b (by simp [hb]))
    exact ⟨last.trans gen,present⟩

end CoreB.StripeReceive
