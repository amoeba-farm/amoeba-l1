import Std.Tactic

namespace Tensor.CoreBIntervalColorPrefix

abbrev Occupancy := Nat → Option Nat

structure FirstFree (slots : Occupancy) (color : Nat) : Prop where
  free : slots color = none
  earlierOccupied : ∀ other, other < color → slots other ≠ none

def cut (limit : Nat) (slots : Occupancy) : Occupancy :=
  fun color => if color < limit then slots color else none

def write (slots : Occupancy) (color : Nat) (value : Option Nat) : Occupancy :=
  fun id => if id = color then value else slots id

/-- The first free color for an unlimited allocator is a capacity threshold
    for this arrival. All lower colors are full under the same prefix cut. -/
theorem free_within_iff (slots : Occupancy) (color limit : Nat)
    (first : FirstFree slots color) :
    (∃ k, k < limit ∧ slots k = none) ↔ color < limit := by
  constructor
  · rintro ⟨k, hk, empty⟩
    by_cases available : color < limit
    · exact available
    · exact False.elim ((first.earlierOccupied k (by omega)) empty)
  · intro visible
    exact ⟨color,visible,first.free⟩

/-- Both allocation and release write one color. Higher colors are invisible
    to every bounded execution. A release can also target an opening maker
    whose color was occupied at initialization. -/
theorem cut_write (slots : Occupancy) (limit color : Nat) (value : Option Nat) :
    cut limit (write slots color value) =
      if color < limit then write (cut limit slots) color value else cut limit slots := by
  funext k
  by_cases hc : color < limit
  · by_cases hk : k=color <;> simp [cut,write,hc,hk] <;> subst k <;> simp [hc]
  · by_cases hk : k=color <;> simp [cut,write,hc,hk] <;> subst k <;> simp [hc]

/-- Interpreting replay as independently prepared color writes preserves the
    bounded execution after every event. Callers use free_within_iff for the
    agreed first-free allocation step and restrict cancels to the order ID. -/
theorem replay_cut (slots : Occupancy) (limit : Nat) (writes : List (Nat × Option Nat)) :
    cut limit (writes.foldl (fun s (color,value) => write s color value) slots) =
      (writes.filter (fun p => p.1 < limit)).foldl
        (fun s (color,value) => write s color value) (cut limit slots) := by
  induction writes generalizing slots with
  | nil => rfl
  | cons event events ih =>
    rcases event with ⟨color,value⟩
    rw [List.foldl_cons,ih]
    by_cases visible : color < limit
    · simp [visible,cut_write]
    · simp [visible,cut_write]

theorem initial_protected_colors (slots : Occupancy) (opening makers : Nat)
    (reserved : ∀ k, k < makers → slots k ≠ none) :
    ∀ k, k < makers → cut (makers+opening) slots k = slots k ∧ slots k ≠ none := by
  intro k hk
  have seen : k < makers+opening := by omega
  exact ⟨by simp [cut,seen],reserved k hk⟩

end Tensor.CoreBIntervalColorPrefix
