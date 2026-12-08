import CoreBMixedCancelCursor

/-! A single price level with both limit sides, FIFO and known authenticated
order metadata. Registered nominal quantities include already-consumed lots.
An owner-matching cancel removes the nominal record exactly once even if its
observable receipt is NOT_FOUND. Newly arrived maker IDs append at their own
side's tail. Slot-drop guesses and collateral are guarded separately. -/
namespace CoreB.BilateralTick
open CoreB.MixedPriceCursor
open CoreB.MixedCancelCursor

def bid (n : Int) := max n 0
def ask (n : Int) := max (-n) 0
def buyFill (n : Int) (q : Nat) := min (q:Int) (ask n)
def sellFill (n : Int) (q : Nat) := min (q:Int) (bid n)

theorem buy_exact (n : Int) (q : Nat) :
    bid (n+q)=bid n+q-buyFill n q ∧ ask (n+q)=ask n-buyFill n q := by
  simp only [bid,ask,buyFill];omega

theorem sell_exact (n : Int) (q : Nat) :
    ask (n-q)=ask n+q-sellFill n q ∧ bid (n-q)=bid n-sellFill n q := by
  simp only [bid,ask,sellFill];omega

/-- If w lots belong to the target and h nominal lots follow it, the
remaining suffix of length outstanding intersects the target in this many
lots. This holds even if every one of those later nominal lots has already
traded. It needs a coherent live FIFO and their total nominal width. -/
def residual (outstanding tail : Int) (width : Nat) :=
  min (width:Int) (max 0 (outstanding-tail))

theorem suffix_intersection (total tail outstanding : Int) (width : Nat)
    (_fits : 0≤tail ∧ tail+width≤total) (_active : 0≤outstanding ∧ outstanding≤total) :
    residual outstanding tail width =
    released (total-outstanding) (total-tail-width) width := by
  simp only [residual,released,used];omega

inductive Side | buy | sell deriving DecidableEq
inductive Receipt | absent | wrongOwner | removed (qty : Int) deriving DecidableEq

def cancelReceipt (ownerMatches : Bool) (r : Int) : Receipt :=
  if r≤0 then .absent else if ownerMatches then .removed r else .wrongOwner

def cancel (s : Side) (n tail : Int) (w : Nat) :=
  match s with
  | .buy => n-residual (bid n) tail w
  | .sell => n+residual (ask n) tail w

theorem buy_cancel (n h : Int) (w : Nat) (tail : 0≤h) :
    cancel .buy n h w = step (.erase h w) n := by
  simp only [cancel,residual,bid,MixedCancelCursor.step];omega

theorem sell_cancel (n h : Int) (w : Nat) (tail : 0≤h) :
    cancel .sell n h w = advance ⟨-h,w⟩ n := by
  simp only [cancel,residual,ask,advance];omega

theorem unauthorized (remaining : Int) :
    cancelReceipt false remaining = if remaining≤0 then .absent else .wrongOwner := by
  simp [cancelReceipt]

theorem consumed_cancel (n tail : Int) (width : Nat) (noBid : bid n≤tail) :
    cancel .buy n tail width=n ∧ cancelReceipt true (residual (bid n) tail width)=.absent := by
  have empty : residual (bid n) tail width=0 := by simp only [residual];omega
  simp [cancel,cancelReceipt,empty]

/-- For a buy exhausting its slot budget, the fills still take effect. Treat
the prospective full-width maker as immediately cancelled. Both the pay-on-
fill net change and virtual-cancel implementation equal one capped atom. -/
theorem drop_buy (n : Int) (q : Nat) :
    n+buyFill n q=advance ⟨0,q⟩ n ∧ cancel .buy (n+q) 0 q=advance ⟨0,q⟩ n := by
  simp only [cancel,residual,bid,ask,buyFill,advance];omega

theorem drop_sell (n : Int) (q : Nat) :
    n-sellFill n q=step (.erase 0 q) n ∧ cancel .sell (n-q) 0 q=step (.erase 0 q) n := by
  simp only [cancel,residual,bid,ask,sellFill,MixedCancelCursor.step];omega

inductive Event
  | limit (side : Side) (q : Nat) (drop : Bool)
  | erase (side : Side) (tail : Nat) (width : Nat)
  | noop

def next : Event → Int → Int
  | .limit .buy q false,n => n+q
  | .limit .sell q false,n => n-q
  | .limit .buy q true,n => n+buyFill n q
  | .limit .sell q true,n => n-sellFill n q
  | .erase s h w,n => cancel s n h w
  | .noop,n => n

def row : Event → Summary
  | .limit .buy q false => ⟨-(q:Int),[]⟩
  | .limit .sell q false => ⟨q,[]⟩
  | .limit .buy q true => atom (.take 0 q)
  | .limit .sell q true => atom (.erase 0 q)
  | .erase .buy h w => atom (.erase h w)
  | .erase .sell h w => atom (.take (-(h:Int)) w)
  | .noop => ⟨0,[]⟩

private theorem row_atom (a : Act) (n y : Int) :
    step a n ≤ y ↔ n ≤ y+(atom a).bias-weight (atom a).points y := by
  have z:=atom_exact a y
  change back a y = _ at z
  rw [step_dual,z]

theorem bilateral_row (e : Event) (n y : Int) :
    next e n≤y ↔ n≤y+(row e).bias-weight (row e).points y := by
  cases e with
  | noop => simp [next,row,weight]
  | limit s q drop =>
    cases s <;> cases drop
    · simp [next,row,weight];omega
    · change n+buyFill n q ≤ y ↔ _
      rw [(drop_buy n q).1];exact row_atom (.take 0 q) n y
    · simp [next,row,weight];omega
    · change n-sellFill n q ≤ y ↔ _
      rw [(drop_sell n q).1];exact row_atom (.erase 0 q) n y
  | erase s h w =>
    cases s
    · change cancel .buy n h w ≤ y ↔ _
      rw [buy_cancel n h w (by omega)];exact row_atom (.erase h w) n y
    · change cancel .sell n h w ≤ y ↔ _
      rw [sell_cancel n h w (by omega)];exact row_atom (.take (-↑h) w) n y

def Repr (s : Summary) (f : Int→Int) := ∀ x y, f x≤y ↔ x≤y+s.bias-weight s.points y

def together (l r : Summary) (g : Int→Int) : Summary :=
  ⟨l.bias+r.bias,(l.points.map (fun p=>{p with cap:=g p.cap}))++r.points⟩

private theorem sum_append (a b : List Int) : (a++b).sum=a.sum+b.sum := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih,Int.add_assoc]

/-- Both children are computed without the incoming net. Given a fixed
validated registration and tentative drop trace, all left thresholds relocate
independently through the right child, and its own thresholds stay put. -/
theorem boundary_join (l r : Summary) (f g : Int→Int) (hl : Repr l f) (hr : Repr r g) :
    Repr (together l r g) (g ∘ f) := by
  intro x y
  let inv := y+r.bias-weight r.points y
  have move (ps : List Order) :
      weight (ps.map (fun p=>{p with cap:=g p.cap})) y = weight ps inv := by
    induction ps with
    | nil => simp [weight]
    | cons p ps ih =>
      have d:=hr p.cap y
      have h : y<g p.cap ↔ inv<p.cap := by dsimp [inv];omega
      have t : (if y<g p.cap then (p.qty:Int) else 0)=(if inv<p.cap then (p.qty:Int) else 0) := by
        by_cases k : y<g p.cap
        · simp [k,h.mp k]
        · have t : ¬inv<p.cap := fun hp=>k (h.mpr hp)
          simp [k,t]
      simp only [weight,List.map_cons,List.sum_cons] at *;rw [t,ih]
  have split : weight (together l r g).points y = weight l.points inv+weight r.points y := by
    change weight (_++_) _=_
    simp only [weight,List.map_append,sum_append]
    have eq:=move l.points
    unfold weight at eq;rw [eq]
  have a:=hr (f x) y
  have b:=hl x inv
  change g (f x)≤y ↔ _
  rw [split]
  change g (f x)≤y ↔ x≤y+(l.bias+r.bias)-(weight l.points inv+weight r.points y)
  dsimp [inv] at *;omega

theorem only_hot_crosses (b a hot : Int) (bidAt : b≤hot) (askAt : hot≤a) :
    a≤b ↔ b=hot ∧ a=hot := by omega

#print axioms suffix_intersection
#print axioms bilateral_row
#print axioms consumed_cancel
#print axioms boundary_join
end CoreB.BilateralTick
