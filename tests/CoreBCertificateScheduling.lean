import Std

/-! The schedule sees only the owner stream's snapshots. It compares two
schedules on a fixed sequence of verified-share/window changes and output
capacity. Cryptographic admission, packet encoding and execution stay outside
this model. -/
namespace CoreB.CertificateScheduling

structure Machine (Shares : Type) where
  data : Shares
  last : Nat
  changed : Bool

def update (s : Machine S) (data : S) : Machine S :=
  {s with data, changed := true}

def invariant (highest : S → Nat) (s : Machine S) :=
  s.changed = false → highest s.data ≤ s.last

def scan (highest : S → Nat) (space : Bool) (s : Machine S) :
    Machine S × Option Nat :=
  if space then
    let tip := highest s.data
    if s.last < tip then ({s with last := tip, changed := false}, some tip)
    else ({s with changed := false}, none)
  else (s, none)

def gated (highest : S → Nat) (space : Bool) (s : Machine S) :
    Machine S × Option Nat :=
  if s.changed then scan highest space s else (s, none)

theorem update_wakes (highest : S → Nat) (s : Machine S) (data : S) :
    invariant highest (update s data) := by simp [invariant, update]

theorem output_pressure_keeps_work (highest : S → Nat) (s : Machine S) :
    gated highest false s = (s, none) := by
  cases s.changed <;> simp [gated, scan, *]

theorem gating_exact (highest : S → Nat) (space : Bool) (s : Machine S)
    (valid : invariant highest s) :
    gated highest space s = scan highest space s := by
  unfold gated
  split
  · rfl
  · rename_i h
    have clean : s.changed = false := by
      cases eq : s.changed <;> simp_all
    apply have_eq highest space s clean (valid clean)
where
  have_eq (highest : S → Nat) (space : Bool) (s : Machine S)
      (clean : s.changed = false) (done_ : highest s.data ≤ s.last) :
      (s, none) = scan highest space s := by
    cases s with
    | mk data last changed =>
      have closed : changed = false := clean
      subst changed
      cases space <;> simp [scan, Nat.not_lt.mpr done_]

theorem ordinary_keeps_invariant (highest : S → Nat) (space : Bool) (s : Machine S)
    (valid : invariant highest s) : invariant highest (scan highest space s).1 := by
  cases space
  · exact valid
  · unfold scan invariant
    simp only [if_true]
    split
    · simp
    · rename_i h
      simpa using Nat.le_of_not_gt h

inductive Step (S : Type) where
  | observe (data : S)
  | service (space : Bool)

def replay (highest : S → Nat) (gating : Bool) (s : Machine S) :
    List (Step S) → Machine S × List Nat
  | [] => (s, [])
  | .observe data :: rest => replay highest gating (update s data) rest
  | .service space :: rest =>
    let (next, out) := if gating then gated highest space s else scan highest space s
    let (final, tail) := replay highest gating next rest
    (final, out.toList ++ tail)

theorem repeat_exact (highest : S → Nat) (s : Machine S) (steps : List (Step S))
    (valid : invariant highest s) : replay highest true s steps = replay highest false s steps := by
  induction steps generalizing s with
  | nil => rfl
  | cons hd tail ih =>
    cases hd with
    | observe data => simpa [replay] using ih (update s data) (update_wakes highest s data)
    | service room =>
      have same := gating_exact highest room s valid
      simp [replay, same, ih _ (ordinary_keeps_invariant highest room s valid)]

/-- A base capacity and additional PREPARE-controlled capacity are capped by
the original proof and storage reservations, even if PREPARE stalls or jumps. -/
def allowed (offered committed prepared base hard retired storage limit : Nat) : Prop :=
  offered - committed < hard ∧ offered - retired < storage ∧
    (offered - committed < base ∨ offered - prepared < limit)

theorem offer_bounded (offered committed prepared base hard retired storage limit : Nat)
    (ok : allowed offered committed prepared base hard retired storage limit) :
    offered+1-committed ≤ hard ∧ offered+1-retired ≤ storage := by
  unfold allowed at ok
  omega

/-- An idle poll may discard a cached result. An output-full poll must leave a
pending result for the next service event. -/
example : let first : Machine Nat := ⟨5, 3, true⟩
    (gated id false first).2 = none ∧
    (gated id true (gated id false first).1).2 = some 5 := by decide

end CoreB.CertificateScheduling
