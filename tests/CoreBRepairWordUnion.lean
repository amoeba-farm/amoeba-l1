import Std

/-! The input list already passed immutable envelope, request identity,
range geometry and committed-release checks. These checks cannot be
replaced by a maximum over unverified packets. Lists here are one intake
turn with no intervening drain or terminal completion. -/
namespace CoreB.RepairWordUnion

structure Control where
  floor : Nat
  range : Nat
  asks : Nat → Prop
  floor_le_range : floor ≤ range

structure Queue where
  floor : Nat
  raw : Nat → Nat → Prop

def pending (q : Queue) (range frame : Nat) :=
  q.floor ≤ range ∧ q.raw range frame

def rawAdd (q : Queue) (c : Control) : Queue :=
  ⟨max q.floor c.floor, fun range frame => q.raw range frame ∨ (range = c.range ∧ c.asks frame)⟩

def orderStep (q : Queue) (c : Control) : Queue :=
  if c.range < q.floor then q else rawAdd q c

theorem step_floor (q : Queue) (c : Control) :
    (orderStep q c).floor = (rawAdd q c).floor := by
  by_cases h : c.range < q.floor
  · have f : c.floor ≤ q.floor := Nat.le_trans c.floor_le_range (Nat.le_of_lt h)
    simp [orderStep,rawAdd,h,Nat.max_eq_left f]
  · simp [orderStep,h]

theorem step_pending (q : Queue) (c : Control) (r f : Nat) :
    pending (orderStep q c) r f ↔ pending (rawAdd q c) r f := by
  by_cases h : c.range < q.floor
  · have fbound : c.floor ≤ q.floor := Nat.le_trans c.floor_le_range (Nat.le_of_lt h)
    simp only [orderStep,h,if_true,pending,rawAdd,Nat.max_eq_left fbound]
    constructor
    · exact fun ⟨hr,hp⟩ => ⟨hr,Or.inl hp⟩
    · rintro ⟨hr,e|⟨same,_⟩⟩
      · exact ⟨hr,e⟩
      · omega
  · simp [orderStep,h]

theorem raw_congr (a b : Queue) (c : Control) (h : a.floor = b.floor)
    (same : ∀ r f, pending a r f ↔ pending b r f) :
    (rawAdd a c).floor = (rawAdd b c).floor ∧
    (∀ r f, pending (rawAdd a c) r f ↔ pending (rawAdd b c) r f) := by
  constructor
  · simp [rawAdd,h]
  · intro r f
    simp only [pending,rawAdd] at *
    rw [h]
    by_cases x : max b.floor c.floor ≤ r
    · have hf : b.floor ≤ r := Nat.le_trans (Nat.le_max_left _ _) x
      have e := same r f
      rw [h] at e
      simp [x,hf] at e ⊢
      rw [e]
    · simp [x]

theorem reduce_exact (cs : List Control) (a b : Queue) (h : a.floor = b.floor)
    (same : ∀ r f, pending a r f ↔ pending b r f) :
    (cs.foldl orderStep a).floor = (cs.foldl rawAdd b).floor ∧
    (∀ r f, pending (cs.foldl orderStep a) r f ↔ pending (cs.foldl rawAdd b) r f) := by
  induction cs generalizing a b with
  | nil => exact ⟨h,same⟩
  | cons c cs ih =>
    simp only [List.foldl_cons]
    have cr := raw_congr a b c h same
    exact ih _ _ ((step_floor a c).trans cr.1)
      (fun r f => (step_pending a c r f).trans (cr.2 r f))

theorem raw_order_irrelevant (q : Queue) (a b : Control) :
    rawAdd (rawAdd q a) b = rawAdd (rawAdd q b) a := by
  simp only [rawAdd,Queue.mk.injEq]
  constructor
  · omega
  · funext r f
    apply propext
    simp [or_left_comm,or_comm,or_assoc]

#print axioms reduce_exact
#print axioms raw_order_irrelevant
end CoreB.RepairWordUnion
