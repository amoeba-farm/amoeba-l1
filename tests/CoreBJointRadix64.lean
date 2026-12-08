import Std
namespace JointRadix64

-- Each digit represents raw+incoming when combined with the outgoing carry.
def carry (r c : Nat) := (r+c+32)/64
def digit (r c : Nat) : Int := Int.ofNat (r+c) - Int.ofNat (64*carry r c)
theorem split (r c : Nat) : digit r c + (64: Int)*Int.ofNat (carry r c) =
    Int.ofNat r + Int.ofNat c := by simp [digit,Int.ofNat_add,Int.ofNat_mul]

theorem bounds (r c : Nat) (hr:r<64) (hc:c≤1) :
    carry r c≤1 ∧ -32≤digit r c ∧ digit r c≤31 := by
  by_cases low:r+c<32
  · have z : carry r c=0 := by unfold carry; omega
    simp [digit,z,Int.ofNat_add] <;> omega
  · have one : carry r c=1 := by unfold carry; omega
    simp [digit,one,Int.ofNat_add] <;> omega

-- A 256-bit scalar has at most four bits left in row 42. There is no
-- unrepresented carry beyond the 43rd row for either scalar.
theorem finalCarry (r c : Nat) (hr:r<16) (hc:c≤1) : carry r c=0 := by unfold carry;omega

def sIndex (s : Int) := if s<0 then -s else s
def hIndex (s h : Int) := if s<0 then -h else h

theorem tableBounds (s h : Int) (a : -32≤s) (b:s≤31) (c : -32≤h) (d:h≤31) :
    0≤sIndex s ∧ sIndex s≤32 ∧ -32≤hIndex s h ∧ hIndex s h≤32 := by
  unfold sIndex hIndex
  split <;> omega

theorem lookup (s h A B : Int) :
    (if s<0 then -(sIndex s*B+hIndex s h*A) else sIndex s*B+hIndex s h*A) = s*B+h*A := by
  by_cases neg:s<0 <;> simp [sIndex,hIndex,neg,Int.neg_mul] <;> omega

theorem seedShift (j : Nat) (width : Nat) :
    2^(6*j) = 2^(width*((6*j)/width))*2^((6*j)%width) := by
  rw [← Nat.pow_add,Nat.div_add_mod]

example : 43*33*65*8*120=88545600 := by decide

def magnitude : List Nat → Int
  | [] => 0
  | r::rs => Int.ofNat r + 64*magnitude rs

-- The last incoming carry is the residual beyond the represented rows.
def recoded : List Nat → Nat → Int
  | [], c => Int.ofNat c
  | r::rs, c => digit r c + 64*recoded rs (carry r c)

theorem wholeScalar (rs : List Nat) (c : Nat) :
    recoded rs c = magnitude rs + Int.ofNat c := by
  induction rs generalizing c with
  | nil => simp [recoded,magnitude]
  | cons r rs ih =>
    rw [recoded,magnitude,ih]
    have eq := split r c
    omega

-- Given matching digit rows the signed table selects a mixed term. Summing
-- all such choices commutes with separately accumulating the two scalars.
def terms (ds : List (Int × Int)) (A B : Int) : Int :=
  match ds with
  | [] => 0
  | (s,h)::rest =>
      (if s<0 then -(sIndex s*B+hIndex s h*A) else sIndex s*B+hIndex s h*A) +
        terms rest (64*A) (64*B)

def dot (ds : List (Int × Int)) (A B : Int) : Int :=
  match ds with
  | [] => 0
  | (s,h)::rest => (s*B+h*A) + dot rest (64*A) (64*B)

theorem everyMixedRow (ds : List (Int × Int)) (A B : Int) :
    terms ds A B = dot ds A B := by
  induction ds generalizing A B with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨s,h⟩
    simp only [terms,dot,lookup,ih]


-- Exhaust the actual finite seed geometry. A positive high digit indexes a
-- real next source row or the bounded final-row decomposition is available.
def safeSeed (bits rows j size : Nat) : Bool := Id.run do
  let radix := 2^bits
  let half := radix/2
  let col := (6*j)/bits
  let val := size*2^((6*j)%bits)
  let high := (val+half)/radix
  let low := Int.ofNat val-Int.ofNat (radix*high)
  return col<rows && (if high==0 || col+1<rows then
    -Int.ofNat half≤low && low≤Int.ofNat half && high≤half &&
        low+Int.ofNat (radix*high)==Int.ofNat val
    else val≤4*half && (val/half)*half+(val%half)==val)

theorem seedGeometry :
    (List.range 43).all (fun j => (List.range 33).all (fun d =>
      safeSeed 8 32 j d && safeSeed 10 26 j d)) = true := by native_decide
end JointRadix64
