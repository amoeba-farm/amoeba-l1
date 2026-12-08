/- The parallel commitment check marks a price group dirty if a head changed
   or an opening slot in that group changed its next link or hashed payload.
   This theorem states exactly what an unmarked group can reuse. It assumes
   the opening ownership map satisfies the path invariant checked by the GPU.
   It places no restriction on slots outside those opening paths. -/
namespace CoreBKeptFifoSlots

variable {Slot Value Level : Type}

def fifo (next : Slot → Option Slot) (payload : Slot → Value) :
    Nat → Option Slot → List Value
  | 0, _ => []
  | _ + 1, none => []
  | n + 1, some s => payload s :: fifo next payload n (next s)

theorem unchangedPath (oldNext newNext : Slot → Option Slot)
    (oldValue newValue : Slot → Value) (owns : Slot → Prop)
    (stable : ∀ s, owns s → oldValue s = newValue s ∧ oldNext s = newNext s)
    (closed : ∀ s t, owns s → oldNext s = some t → owns t)
    (depth : Nat) (head : Option Slot) (owned : ∀ s, head = some s → owns s) :
    fifo oldNext oldValue depth head = fifo newNext newValue depth head := by
  induction depth generalizing head with
  | zero => rfl
  | succ n ih =>
    cases head with
    | none => rfl
    | some s =>
      have hs := owned s rfl
      obtain ⟨hv, hn⟩ := stable s hs
      simp only [fifo]
      rw [hv, ← hn, ih (oldNext s) (fun t ht => closed s t hs ht)]

theorem unchangedLeaf (oldHead newHead : Level → Option Slot)
    (oldNext newNext : Slot → Option Slot) (oldValue newValue : Slot → Value)
    (owns : Slot → Prop) (levels : List Level)
    (heads : ∀ l ∈ levels, oldHead l = newHead l)
    (roots : ∀ l ∈ levels, ∀ s, oldHead l = some s → owns s)
    (stable : ∀ s, owns s → oldValue s = newValue s ∧ oldNext s = newNext s)
    (closed : ∀ s t, owns s → oldNext s = some t → owns t)
    (depth : Nat) :
    levels.map (fun l => fifo oldNext oldValue depth (oldHead l)) =
      levels.map (fun l => fifo newNext newValue depth (newHead l)) := by
  apply List.map_congr_left
  intro l hl
  rw [← heads l hl]
  exact unchangedPath oldNext newNext oldValue newValue owns stable closed depth _ (roots l hl)

end CoreBKeptFifoSlots
