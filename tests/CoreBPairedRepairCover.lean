import Std

namespace PairedRepairCover

-- A logical pair has an aligned even base. The validity mask excludes the
-- nonexistent upper half of an odd-sized body before constructing this cell.
structure Cell where
  low : Bool
  high : Bool
  cacheOK : Bool

inductive Record where
  | low | high | both
  deriving DecidableEq, Repr

def plan (c : Cell) : List Record :=
  if c.low && c.high && c.cacheOK then [.both] else
  (if c.low then [.low] else []) ++ (if c.high then [.high] else [])

def native (base : Nat) : Record → List Nat
  | .low => [base]
  | .high => [base+1]
  | .both => [base,base+1]

def wanted (base : Nat) (c : Cell) : List Nat :=
  (if c.low then [base] else []) ++ (if c.high then [base+1] else [])

theorem exact_cell (base : Nat) (c : Cell) :
    (plan c).flatMap (native base) = wanted base c := by
  rcases c with ⟨l,h,k⟩
  cases l <;> cases h <;> cases k <;> rfl

def fullPair (c : Cell) : Nat := if c.low && c.high && c.cacheOK then 1 else 0

theorem exact_cost (base : Nat) (c : Cell) :
    (plan c).length + fullPair c = (wanted base c).length := by
  rcases c with ⟨l,h,k⟩
  cases l <;> cases h <;> cases k <;> rfl

def run (cs : List (Nat × Cell)) : List (Nat × Record) :=
  cs.flatMap fun (base,c) => (plan c).map (fun r => (base,r))

theorem exact_stream (cs : List (Nat × Cell)) :
    (run cs).flatMap (fun (base,r) => native base r) =
      cs.flatMap (fun (base,c) => wanted base c) := by
  induction cs with
  | nil => rfl
  | cons hd tl ih =>
    obtain ⟨base,c⟩ := hd
    simpa [run,List.flatMap_append, List.flatMap_map, Function.comp_def,exact_cell] using ih

-- In particular every ring reservation for frozen cells can be bounded by
-- this exact cost before publication. Use the same owner and head/tail fence.
theorem stream_cost (cs : List (Nat × Cell)) :
    (run cs).length + (cs.map (fun s => fullPair s.2)).sum =
      (cs.flatMap (fun (base,c) => wanted base c)).length := by
  induction cs with
  | nil => rfl
  | cons hd tl ih =>
    obtain ⟨base,c⟩ := hd
    have one := exact_cost base c
    simp only [run, List.flatMap_cons, List.length_append, List.length_map,
      List.map_cons, List.sum_cons] at ih ⊢
    omega

-- When two true fragments have unique immutable canonical bytes and the
-- receiver only installs into empty cells, order and duplicate delivery are
-- immaterial to the reconstructed map. This says nothing about DMA fences.
def install {α : Type} (canonical : Nat → α) (state : Nat → Option α) (i : Nat) :
    Nat → Option α :=
  fun j => if j = i then (state j).or (some (canonical j)) else state j

theorem install_commutes {α : Type} (b : Nat → α) (s : Nat → Option α) (i j : Nat) :
    install b (install b s i) j = install b (install b s j) i := by
  funext k
  simp only [install]
  split <;> split <;> simp_all

theorem install_idem {α : Type} (b : Nat → α) (s : Nat → Option α) (i : Nat) :
    install b (install b s i) i = install b s i := by
  funext k
  by_cases h : k = i
  · subst k; cases hs : s i <;> simp [install,hs,Option.or]
  · simp [install,h]

-- Rotating by the absolute ticket preserves uniqueness within the bounded
-- interval. Choose tail for start to include both live and newly reserved
-- descriptors. This also covers an interval crossing the physical ring end.
theorem ring_injective (start cap i j : Nat) (hi : i < cap) (hj : j < cap)
    (collision : (start+i)%cap = (start+j)%cap) : i = j := by
  have remainder := Nat.mod_lt start (show 0 < cap by omega)
  have division := Nat.mod_add_div start cap
  let padding := cap - start % cap
  have unrotate (x : Nat) : (start+x+padding)%cap = x%cap := by
    have eq : start + x + padding = (x+cap) + cap*(start/cap) := by
      dsimp [padding]; omega
    rw [eq, Nat.add_mul_mod_self_left, Nat.add_mod_right]
  have shifted := congrArg (fun x => (x+padding)%cap) collision
  simp only [Nat.mod_add_mod, unrotate, Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] at shifted
  exact shifted

end PairedRepairCover
