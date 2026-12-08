import Std

/-! A one-sided fixed opening FIFO, in cumulative maker-lot order. A taker's
price selects a cumulative executable supply cap, and unfilled demand may rest
outside that supply. Supply caps can go up or down in arbitrary time order.
Account admission, dynamic makers and effective opening cancellations are
upstream obligations. Arithmetic here is signed mathematical integer arithmetic. -/
namespace CoreB.MixedPriceCursor

structure Order where
  cap : Int
  qty : Nat
  deriving DecidableEq

def advance (o : Order) (x : Int) := max x (min (x+(o.qty:Int)) o.cap)
def upper (o : Order) (y : Int) := if y<o.cap then y-(o.qty:Int) else y

/-- A cap exhausted before this order leaves the cursor where it is. -/
theorem one_dual (o : Order) (x y : Int) : advance o x ≤ y ↔ x ≤ upper o y := by
  simp only [advance,upper];split <;> omega

def run (os : List Order) (x : Int) := os.foldl (fun cur o => advance o cur) x
def backwards (os : List Order) (y : Int) := os.foldr upper y

theorem whole_dual (os : List Order) (x y : Int) : run os x ≤ y ↔ x ≤ backwards os y := by
  induction os generalizing x y with
  | nil => rfl
  | cons o os ih =>
    change run os (advance o x) ≤ y ↔ x ≤ upper o (backwards os y)
    rw [ih,one_dual]

/-- One inverse breakpoint contributes qty whenever y is strictly below cap. -/
def weight (points : List Order) (y : Int) : Int :=
  (points.map (fun p => if y<p.cap then (p.qty:Int) else 0)).sum

private theorem sum_append (a b : List Int) : (a++b).sum = a.sum + b.sum := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih,Int.add_assoc]

def certifies (points os : List Order) := ∀ y, backwards os y = y-weight points y

theorem leaf (o : Order) : certifies [o] [o] := by
  intro y;simp [backwards,upper,weight];split <;> omega

def lift (right : List Order) (pt : Order) := {pt with cap := run right pt.cap}

theorem relocate (ps right : List Order) (y : Int) :
    weight (ps.map (lift right)) y = weight ps (backwards right y) := by
  induction ps with
  | nil => simp [weight]
  | cons p ps ih =>
    have h : y < run right p.cap ↔ backwards right y < p.cap := by
      have d:=whole_dual right p.cap y;omega
    simp only [List.map_cons,weight,List.sum_cons,lift] at *
    have trial : (if y<run right p.cap then (p.qty:Int) else 0) =
        (if backwards right y<p.cap then (p.qty:Int) else 0) := by
      by_cases q : y<run right p.cap
      · simp [q,h.mp q]
      · have neg : ¬backwards right y<p.cap := fun h2 => q (h.mpr h2)
        simp [q,neg]
    rw [trial,ih]

/-- Each left breakpoint is relocated independently, using ONLY the right
tile's transfer; the right breakpoints keep their original positions. -/
theorem join (lp rp ls rs : List Order) (left : certifies lp ls) (right : certifies rp rs) :
    certifies ((lp.map (lift rs))++rp) (ls++rs) := by
  intro y
  have app : backwards (ls++rs) y = backwards ls (backwards rs y) := by simp [backwards]
  rw [app,left]
  have moved:=relocate lp rs y
  have split : weight (lp.map (lift rs)++rp) y = weight (lp.map (lift rs)) y+weight rp y := by
    simp only [weight,List.map_append,sum_append]
  rw [split,moved]
  have hr:=right y;omega

/-- Any candidate cursor is pinned by two consecutive inverse comparisons;
equal semantics therefore recovers each event's fill and the next opening. -/
theorem pin (ps os : List Order) (cert : certifies ps os) (x y : Int) :
    run os x=y ↔ x≤y-weight ps y ∧ y-1-weight ps (y-1)<x := by
  have atY:=whole_dual os x y
  have atPrev:=whole_dual os x (y-1)
  rw [cert] at atY atPrev
  omega

theorem filled (o : Order) (x : Int) :
    advance o x-x = min (o.qty:Int) (max 0 (o.cap-x)) := by
  simp only [advance];omega

theorem zero_supply (x : Int) (nonnegative : 0≤x) (q : Nat) :
    advance ⟨0,q⟩ x=x := by simp [advance];omega

/-- In the sorted right table, each row's inverse key lies at its cap
between the two adjacent true inverse values. This certifies each parallel
merge crossing, including arbitrary many duplicated cap values. The
cumulative prefix weights determine precisely where to interleave ties. -/
theorem merge_crossing (rs : List Order) (cap key t : Int)
    (bounds : backwards rs (cap-1) < key ∧ key ≤ backwards rs cap) :
    (t≤key → run rs t≤cap) ∧ (key<t → cap≤run rs t) := by
  have h:=whole_dual rs t cap
  have hprev:=whole_dual rs t (cap-1)
  omega

def mass : List Order → Int
  | [] => 0
  | p::ps => (p.qty:Int)+mass ps

theorem weight_bounds (ps : List Order) (y : Int) : 0≤weight ps y ∧ weight ps y≤mass ps := by
  induction ps with
  | nil => simp [weight,mass]
  | cons p ps ih =>
    simp only [weight,List.map_cons,List.sum_cons,mass] at *
    split <;> omega

theorem all_below (ps : List Order) (y : Int) (below : ∀ p∈ps, y<p.cap) :
    weight ps y = mass ps := by
  induction ps with
  | nil => simp [weight,mass]
  | cons p ps ih =>
    have h:=below p (by simp)
    have tail:=ih (fun q hq => below q (by simp [hq]))
    simp only [weight,List.map_cons,List.sum_cons,mass,if_pos h] at *
    rw [tail]

/-- A sorted table may retain duplicate cap rows. The shifted search key
of a row is its cap minus the cumulative weight strictly after its array
position. This does not require a lookup of the end of an equal-cap run. -/
def seek : List Order → Int → Int
  | [],x => x
  | p::ps,x => if x≤p.cap-mass ps then min p.cap (x+(p.qty:Int)+mass ps) else seek ps x

theorem seek_dual (ps : List Order) (sorted : ps.Pairwise (fun a b => a.cap≤b.cap)) (x y : Int) :
    seek ps x ≤ y ↔ x ≤ y-weight ps y := by
  induction ps with
  | nil => simp [seek,weight]
  | cons p ps ih =>
    have hs:=List.pairwise_cons.mp sorted
    have ht:=ih hs.2
    have bounds:=weight_bounds ps y
    have consWeight : weight (p::ps) y = (if y<p.cap then (p.qty:Int) else 0)+weight ps y := rfl
    rw [consWeight]
    by_cases below : y<p.cap
    · have hmass:=all_below ps y (fun q hq => by have h:=hs.1 q hq;omega)
      rw [if_pos below,hmass]
      simp only [seek]
      split <;> omega
    · rw [if_neg below]
      simp only [seek]
      split <;> omega

/-- Disjoint output addresses for arbitrary nonempty order/maker fill
intersections. Chronological FIFO makes the maker ordinal nondecreasing. -/
theorem fill_address_separates (i j a b : Nat) (ordered : i<j) (maker : a≤b) :
    i+a<j+b := by omega

/-- With two caps, L and H, a repeated pair of quantity-one demands
can create one distinct relocated low breakpoint per pair. -/
def ladder (l h : Int) : Nat → List Order
  | 0 => []
  | n+1 => ⟨l,1⟩ :: ⟨h,1⟩ :: ladder l h n

theorem ladder_run (l h x : Int) (n : Nat) (above : l≤x) (room : x+n≤h) :
    run (ladder l h n) x = x+n := by
  induction n generalizing x with
  | zero => simp [ladder,run]
  | succ n ih =>
    change run (ladder l h n) (advance ⟨h,1⟩ (advance ⟨l,1⟩ x)) = _
    have first : advance ⟨l,1⟩ x=x := by simp [advance];omega
    have next : advance ⟨h,1⟩ x=x+1 := by simp [advance];omega
    rw [first,next,ih (x+1) (by omega) (by omega)];omega

/-- The low breakpoint whose suffix contains k further low/high pairs
relocates to L+1+k. All such k give different integer thresholds. -/
theorem ladder_point (l h : Int) (k : Nat) (room : l+1+k<h) :
    (lift (⟨h,1⟩ :: ladder l h k) ⟨l,1⟩).cap = l+1+k := by
  change run (ladder l h k) (advance ⟨h,1⟩ l)=_
  have first : advance ⟨h,1⟩ l=l+1 := by simp [advance];omega
  rw [first,ladder_run l h (l+1) k (by omega) (by omega)]

/-- With a u32 quantity, 4,096 opening orders and 8,192 takers, the
total, shifted search key and queried cursor all fit signed 64 bits. -/
theorem kernel_bounds (cap x total suffix : Int)
    (hc : 0≤cap ∧ cap≤4096*(2^32-1)) (hx : 0≤x ∧ x≤4096*(2^32-1))
    (hw : 0≤suffix ∧ suffix≤total ∧ total≤8192*(2^32-1)) :
    -2^63<cap-suffix ∧ cap-suffix<2^63 ∧ 0≤x+total ∧ x+total<2^63 := by omega

/-- Point-count can exceed the distinct price-tick count. Two equal low caps
separated by one higher order relocate to distinct output thresholds. -/
example : run [⟨20,1⟩,⟨5,1⟩] 5 = 6 ∧ run ([] : List Order) 5 = 5 := by decide

#print axioms one_dual
#print axioms join
#print axioms pin
#print axioms seek_dual
#print axioms fill_address_separates
#print axioms ladder_point
#print axioms kernel_bounds
end CoreB.MixedPriceCursor
