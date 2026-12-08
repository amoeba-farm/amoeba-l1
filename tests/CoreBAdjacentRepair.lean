import Std

namespace CoreBAdjacentRepair

-- Pair of banks owned by a moving archival frontier. Within its two admitted
-- ordinals the parity index is injective. Reassignment still needs key checks.
theorem bank_unique (r a b : Nat) (ha : r ≤ a ∧ a ≤ r+1)
    (hb : r ≤ b ∧ b ≤ r+1) (same : a%2 = b%2) : a = b := by omega

structure Key where
  range : Nat
  slot : Nat
  generation : Nat
  deriving DecidableEq

-- A pending timer for one live bank may be refreshed by its exact key.
-- Rejecting mismatched late metadata preserves the newer timer state.
structure Bank where
  key : Key
  issued : Nat
  deriving DecidableEq

def touch (b : Bank) (k : Key) (now : Nat) : Bank :=
  if b.key = k then {b with issued := now} else b

theorem stale_has_no_effect (b : Bank) (old : Key) (now : Nat)
    (h : old ≠ b.key) : touch b old now = b := by simp [touch, Ne.symm h]

-- Completion flags may arrive in either order and are committed through the
-- existing contiguous durable prefix. All certificates and body/root checks are
-- assumptions of each flag. No timing assumption is used.
structure Gates where
  low : Bool
  high : Bool
  deriving DecidableEq

def durablePrefix {α : Type} (low high : α) (g : Gates) : List α :=
  if g.low then if g.high then [low,high] else [low] else []

def fireLow (g : Gates) : Gates := {g with low := true}
def fireHigh (g : Gates) : Gates := {g with high := true}

theorem early_second_waits {α : Type} (a b : α) (g : Gates) (h : g.low = false) :
    durablePrefix a b (fireHigh g) = [] := by simp [durablePrefix,fireHigh,h]

theorem durable_order {α : Type} (a b : α) (g : Gates) :
    durablePrefix a b (fireLow (fireHigh g)) = [a,b] ∧
    durablePrefix a b (fireLow (fireHigh g)) = durablePrefix a b (fireHigh (fireLow g)) := by
  simp [durablePrefix,fireLow,fireHigh]

-- Physical storage has an independent reclaim predicate. A discovery event only
-- reads the slot. Reclamation can use none of the sibling transport state.
structure Assembly where
  key : Key
  released : Bool
  durable : Bool
  verified : Bool
  held : Bool
  pins : Nat

def reclaimable (a : Assembly) (expected : Key) : Bool :=
  a.key == expected && a.released && a.durable && a.verified && a.held && a.pins == 0

theorem pinned_cannot_reclaim (a : Assembly) (expected : Key) (h : 0 < a.pins) :
    reclaimable a expected = false := by
  simp [reclaimable, Nat.ne_of_gt h]

-- For a single peer with a frozen packed descriptor stream and fixed available
-- ring credit, successive calls pick exactly successive prefixes. This counts
-- descriptors, so a paired record still consumes a single ticket.
def service (budget credit work : Nat) := min budget (min credit work)

theorem two_calls (a b credit work : Nat) :
    let d := service a credit work
    d + service b (credit-d) (work-d) = service (a+b) credit work := by
  dsimp [service]; omega

def chunks : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | n+1, credit, work =>
    let d := service 64 credit work
    d + chunks n (credit-d) (work-d)

theorem chunks_exact (n credit work : Nat) :
    chunks n credit work = service (64*n) credit work := by
  induction n generalizing credit work with
  | zero => simp [chunks,service]
  | succ n ih =>
    simp only [chunks, ih, Nat.mul_succ]
    rw [Nat.add_comm (64*n) 64]
    exact two_calls 64 (64*n) credit work

example (credit work : Nat) :
    chunks 4 credit work = min 256 (min credit work) := chunks_exact 4 credit work

-- With shared ring credit peers may reduce later peers' service. The no-overrun
-- invariant applies to every actual subwave whether or not host tail moved.
theorem preserve_credit (tail head cap budget work : Nat) (ht : tail ≤ head)
    (bounded : head-tail ≤ cap) :
    head + service budget (cap-(head-tail)) work - tail ≤ cap := by
  dsimp [service]; omega

end CoreBAdjacentRepair
