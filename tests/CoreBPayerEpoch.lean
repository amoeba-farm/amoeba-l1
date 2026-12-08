import Std
namespace Payer

-- One unit equals 2,000 currency units; transfer of one lot costs 100 such ticks.
def take (x : Nat) := if 100 ≤ x then x-100 else x

def hold (x b : Nat) (slot : Bool) := if slot && decide (b≤x) then b else 0

def period (x b : Nat) (slots : Bool × Bool) :=
  let a := take (take x)
  let one := hold a b slots.1
  let two := hold (a-one) b slots.2
  take (take (a-one-two)) + one + two

theorem hold_bounds (x b : Nat) (s : Bool) :
    hold x b s ≤ x ∧ hold x b s ≤ b := by
  cases s <;> simp [hold];split <;> omega

theorem take_le (x : Nat) : take x ≤ x := by unfold take;split <;> omega

theorem high (x b : Nat) (slots : Bool × Bool) (hb : b≤65) (hx : 530≤x) :
    period x b slots = x-400 := by
  have ha := hold_bounds (take (take x)) b slots.1
  have hd := hold_bounds (take (take x)-hold (take (take x)) b slots.1) b slots.2
  dsimp only [period]
  generalize he : hold (take (take x)) b slots.1 = e at *
  generalize hf : hold (take (take x)-e) b slots.2 = f at *
  clear he hf
  simp only [take]
  repeat' split
  all_goals omega

theorem spend_two (x b : Nat) (slots : Bool × Bool) :
    period x b slots ≤ take (take x) := by
  have ha := hold_bounds (take (take x)) b slots.1
  have hd := hold_bounds (take (take x)-hold (take (take x)) b slots.1) b slots.2
  dsimp only [period]
  generalize he : hold (take (take x)) b slots.1 = e at *
  generalize hf : hold (take (take x)-e) b slots.2 = f at *
  have h := take_le (take (take (take x)-e-f))
  have h' := take_le (take (take x)-e-f);omega

theorem terminal (x b : Nat) (slots : Bool × Bool) (hx : x<100) :
    period x b slots = x := by
  have ha := hold_bounds (take (take x)) b slots.1
  have hd := hold_bounds (take (take x)-hold (take (take x)) b slots.1) b slots.2
  dsimp only [period]
  generalize he : hold (take (take x)) b slots.1 = e at *
  generalize hf : hold (take (take x)-e) b slots.2 = f at *
  have hh : take (take x) = x := by simp [take,show ¬ 100 ≤ x by omega]
  rw [hh] at ha hd
  clear he hf
  simp only [take]
  repeat' split
  all_goals omega

theorem three_boundary (x b c d : Nat) (sa sb sc : Bool × Bool) (hx : x<530) :
    period (period (period x b sa) c sb) d sc < 100 := by
  have h1 := spend_two x b sa
  have h2 := spend_two (period x b sa) c sb
  have h3 := spend_two (period (period x b sa) c sb) d sc
  have peel (u v : Nat) (hu : v ≤ take (take u)) : v<100 ∨ v+200 ≤ u := by
    by_cases a : 100≤u
    · by_cases b : 100≤u-100 <;> simp_all [take] <;> omega
    · simp_all [take];omega
  have p1:=peel _ _ h1
  have p2:=peel _ _ h2
  have p3:=peel _ _ h3
  omega

abbrev Frame := Nat × (Bool × Bool)
def replay (x : Nat) (frames : List Frame) :=
  frames.foldl (fun s f => period s f.1 f.2) x

theorem skip_high (xs : List Frame) (x : Nat)
    (hfee : ∀ f ∈ xs, f.1 ≤ 65)
    (hcredit : xs ≠ [] → 530+400*(xs.length-1)≤x) :
    replay x xs = x-400*xs.length := by
  induction xs generalizing x with
  | nil => simp [replay]
  | cons f fs ih =>
    have ha := hcredit (by simp)
    have hf := hfee f (by simp)
    have hx : 530≤x := by omega
    change replay (period x f.1 f.2) fs = _
    rw [high _ _ _ hf hx,ih]
    · simp;omega
    · intro a h;exact hfee a (by simp [h])
    · intro hn
      have hg : fs.length>0 := List.length_pos_iff.mpr hn
      simp at ha;omega

-- A loose bound of 400 ignores funded orders still holding collateral at
-- the time of the last takes. Slots alone cannot determine those admissions.
example : period 400 65 (true,true) = 200 ∧ period 400 65 (false,false) = 0 := by decide
-- Remove the upfront guaranteed opportunities and a low balance can persist
-- arbitrarily many periods, despite temporary holds always being refunded.
example : take (take (130-65-65)) + 65+65 = 130 := by decide
end Payer

namespace Payer
theorem low_once (x b : Nat) (s : Bool × Bool) (hx : x<530) (hb : b≤65) :
    period x b s < 230 := by
  have a:=hold_bounds (take (take x)) b s.1
  have d:=hold_bounds (take (take x)-hold (take (take x)) b s.1) b s.2
  dsimp only [period]
  generalize he : hold (take (take x)) b s.1 = e at *
  generalize hf : hold (take (take x)-e) b s.2 = f at *
  clear he hf
  unfold take
  repeat' split
  all_goals omega

theorem two_boundary (x b c : Nat) (s t : Bool × Bool) (hx : x<530) (hb : b≤65) :
    period (period x b s) c t < 100 := by
  have once:=low_once _ _ s hx hb
  have twice:=spend_two (period x b s) c t
  generalize he : period x b s = u at *
  by_cases a : 100≤u
  · by_cases b : 100≤u-100 <;> simp_all [take] <;> omega
  · simp_all [take];omega

example : period 529 65 (true,true)=229 ∧
          period 229 65 (true,true)=29 := by decide
end Payer

namespace Payer
theorem take_mod (x : Nat) : take x % 100 = x % 100 := by
  unfold take;split <;> omega

theorem period_mod (x b : Nat) (s : Bool × Bool) : period x b s % 100 = x % 100 := by
  let a := take (take x)
  let e := hold a b s.1
  let f := hold (a-e) b s.2
  have he : e≤a := (hold_bounds a b s.1).1
  have hf : f≤a-e := (hold_bounds (a-e) b s.2).1
  have hm : a%100=x%100 := by simp [a,take_mod]
  have hn : take (take (a-e-f)) % 100 = (a-e-f)%100 := by simp [take_mod]
  change (take (take (a-e-f))+e+f)%100=x%100
  omega

theorem free_bound (start freed tailAdds finish : Nat) (releases : freed≤2)
    (eq : finish + tailAdds + min 2 start = start + freed) :
    finish ≤ max start 2 := by omega

-- If non-unit takers may consume four makers, five free is no longer invariant:
-- starting free=5, two front adds and four released makers leave seven.
example : (5:Nat) - 2 + 4 > 5 := by decide
end Payer

namespace Payer
theorem terminal_residue (opening b c : Nat) (s t : Bool × Bool)
    (hx : opening<530) (hb : b≤65) :
    period (period opening b s) c t = opening%100 := by
  have hr := two_boundary opening b c s t hx hb
  calc
    _ = (period (period opening b s) c t)%100 := (Nat.mod_eq_of_lt hr).symm
    _ = (period opening b s)%100 := period_mod _ _ _
    _ = opening%100 := period_mod _ _ _

-- Each leaf maps the incoming free-slot/half-lot state to a successor and
-- a consumed-quantity weight. The incoming state affects both results.
abbrev Transfer (α : Type) := α → α × Nat
def compose (left right : Transfer α) : Transfer α := fun start =>
  let (middle,a) := left start
  let (finish,b) := right middle
  (finish,a+b)
theorem compose_assoc (a b c : Transfer α) :
    compose (compose a b) c = compose a (compose b c) := by
  funext x
  simp [compose,Nat.add_assoc]
end Payer
