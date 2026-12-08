import Std.Tactic

namespace Tensor.CoreBCapacityThresholds

abbrev Live := Nat → Bool

inductive Action
  | add (id : Nat)
  | release (slots : Nat)
  | cancel (id : Nat) (correctOwnerAndPrice : Bool)
  deriving DecidableEq

structure State where
  free : Nat
  live : Live

def Below (l r : State) : Prop :=
  l.free ≤ r.free ∧ ∀ i, l.live i = true → r.live i = true

def admitted (s : State) (a : Action) : Bool :=
  match a with
  | .add _ => decide (s.free > 0)
  | .release _ => true
  | .cancel i check => check && s.live i

def step (s : State) (a : Action) : State :=
  match a with
  | .add i => ⟨s.free - 1, fun k => if k = i then admitted s a else s.live k⟩
  | .release n => ⟨s.free+n, s.live⟩
  | .cancel i check =>
    ⟨s.free + if admitted s a then 1 else 0,
      fun k => if k = i && check then false else s.live k⟩

theorem admitted_mono (l r : State) (h : Below l r) (a : Action)
    (yes : admitted l a = true) : admitted r a = true := by
  cases a with
  | add i =>
    simp [admitted] at yes ⊢
    have hfree := h.1
    omega
  | release n => rfl
  | cancel i check =>
    simp only [admitted, Bool.and_eq_true] at yes ⊢
    exact ⟨yes.1,h.2 i yes.2⟩

/-- For a fixed opening-FIFO release schedule and unit slots, freeing more
    capacity can only add retained IDs or matching successful cancellations. -/
theorem step_mono (l r : State) (h : Below l r) (a : Action) :
    Below (step l a) (step r a) := by
  rcases h with ⟨hle, hbit⟩
  cases a with
  | add i =>
    refine ⟨?_,?_⟩
    · simp only [step]
      omega
    · intro k yes
      by_cases hi : k = i
      · simpa [step, hi] using admitted_mono l r ⟨hle,hbit⟩ (.add i) (by simpa [step, hi] using yes)
      · simpa [step, hi] using hbit k (by simpa [step, hi] using yes)
  | release n =>
    refine ⟨?_,hbit⟩
    simp only [step]
    omega
  | cancel i check =>
    have hc : admitted l (.cancel i check) = true → admitted r (.cancel i check) = true :=
      admitted_mono l r ⟨hle,hbit⟩ (.cancel i check)
    refine ⟨?_,?_⟩
    · simp only [step]
      cases hl : admitted l (.cancel i check) <;> cases hr : admitted r (.cancel i check) <;>
        simp_all <;> omega
    · intro k yes
      cases check <;> by_cases hk : k = i <;> simp [step, hk] at yes ⊢
      all_goals first | exact hbit k yes | exact hbit i yes

theorem replay_mono (l r : State) (h : Below l r) (xs : List Action) :
    Below (xs.foldl step l) (xs.foldl step r) := by
  induction xs generalizing l r with
  | nil => exact h
  | cons a xs ih => exact ih _ _ (step_mono l r h a)

def outcome (opening : Nat) (live : Live) (prior : List Action) (a : Action) : Bool :=
  admitted (prior.foldl step ⟨opening,live⟩) a

theorem outcome_mono (live : Live) (prior : List Action) (a : Action)
    {left right : Nat} (bound : left ≤ right)
    (yes : outcome left live prior a = true) : outcome right live prior a = true := by
  exact admitted_mono _ _
    (replay_mono ⟨left,live⟩ ⟨right,live⟩ ⟨bound,fun _ h => h⟩ prior) a yes

/-- One threshold per output replaces a table or enumeration of all possible
    outcomes. B+1 denotes no acceptance in the finite range 0 through B. -/
theorem finite_threshold (f : Nat → Bool)
    (mono : ∀ {l r}, l ≤ r → f l = true → f r = true) (B : Nat) :
    ∃ threshold, threshold ≤ B+1 ∧
      ∀ n, n ≤ B → (f n = true ↔ threshold ≤ n) := by
  induction B with
  | zero =>
    cases h : f 0
    · exact ⟨1,by omega,fun n hn => by simp [Nat.eq_zero_of_le_zero hn, h]⟩
    · exact ⟨0,by omega,fun n hn => by simp [Nat.eq_zero_of_le_zero hn, h]⟩
  | succ B ih =>
    rcases ih with ⟨k, hk, before⟩
    cases hp : f (B+1)
    · have noBefore : ∀ n, n ≤ B+1 → f n ≠ true :=
        fun n hn h => by have := mono hn h; simp_all
      refine ⟨B+2,by omega,fun n hn => ⟨fun h => False.elim (noBefore n hn h),fun h => by omega⟩⟩
    · refine ⟨k,by omega,fun n hn => ?_⟩
      by_cases old : n ≤ B
      · exact before n old
      · have : n = B+1 := by omega
        subst n
        simp [hp,hk]

theorem action_threshold (live : Live) (prior : List Action) (a : Action) (bound : Nat) :
    ∃ cut, cut ≤ bound+1 ∧
      ∀ n, n ≤ bound → (outcome n live prior a = true ↔ cut ≤ n) :=
  finite_threshold (fun n => outcome n live prior a) (outcome_mono live prior a) bound

def debit (balance price : Nat) : Nat := if price ≤ balance then balance-price else balance

/-- Variable collateral charges do not inherit unit-slot monotonicity.
    With more opening credit, an earlier order can exhaust the balance. -/
example : 3 ≤ 4 ∧ 3 ≤ debit 3 4 ∧ ¬ 3 ≤ debit 4 4 := by decide

end Tensor.CoreBCapacityThresholds
