import Std

/-! For a single fixed-term stream, the observed reply prefix can advance
only through certified, locally durable orders with completed exact execution.
Execution may stage a larger private prefix. The model says nothing about
external effects from a copied body or a validator's recovery implementation. -/
namespace CoreB.SpeculativeReplyGate

structure Cursor where
  checked : Nat
  durable : Nat
  executed : Nat

def visible (c : Cursor) : Nat := min c.executed (min c.checked c.durable)
def replies {α : Type} (reference : List α) (c : Cursor) := reference.take (visible c)

theorem reply_requires_every_input (c : Cursor) (i : Nat) (authorized : i < visible c) :
    i < c.checked ∧ i < c.durable ∧ i < c.executed := by
  unfold visible at authorized
  omega

theorem private_stage_stays_behind_durability (checked durable before after : Nat)
    (ready : durable ≤ checked) (previous : durable ≤ before) (ahead : before ≤ after) :
    visible ⟨checked, durable, before⟩ = visible ⟨checked, durable, after⟩ := by
  change min before (min checked durable) = min after (min checked durable)
  omega

theorem same_terminal_replies {α : Type} (reference : List α) (before after : Cursor)
    (proof : before.checked = after.checked)
    (safe : before.durable = after.durable)
    (finishedBefore : min before.checked before.durable ≤ before.executed)
    (finishedAfter : min after.checked after.durable ≤ after.executed) :
    replies reference before = replies reference after := by
  have visible_eq : visible before = visible after := by
    unfold visible
    omega
  simp [replies, visible_eq]

end CoreB.SpeculativeReplyGate
