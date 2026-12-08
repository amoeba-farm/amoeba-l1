import Std

/-! Exact recoding of a nonnegative little-endian 256-bit scalar into 43
signed radix-64 digits using the carry rule floor((word+32)/64). The tie at
32 is represented by digit -32 and carry 1. This model assumes a canonical
input integer; it neither reduces noncanonical wire scalars nor changes the
verifier's encoding checks. The group result assumes the original fixed base
and its correct signed window tables. -/
namespace CoreB.SignedRadix64

def carry (s : Nat) := (s+32)/64
def digit (s : Nat) : Int := Int.ofNat s - 64 * Int.ofNat (carry s)

theorem digit_bounds (s : Nat) : -32 ≤ digit s ∧ digit s ≤ 31 := by
  change -32 ≤ (s:Int) - 64*(((s+32)/64:Nat):Int) ∧ (s:Int) - 64*(((s+32)/64:Nat):Int) ≤ 31
  omega

/-- The carry is the sum of the higher unsigned digits and the carry out of
the low six bits. This connects the integer recurrence to bit extraction. -/
theorem low_six_carry (s : Nat) :
    carry s = s / 64 + (s % 64 + 32)/64 ∧
    digit s = Int.ofNat (s % 64) - 64 * Int.ofNat ((s % 64 + 32)/64) := by
  change (s+32)/64 = _ ∧ (s:Int) - 64*(((s+32)/64:Nat):Int) = ((s%64:Nat):Int) - 64*((((s%64+32)/64):Nat):Int)
  omega

def digits : Nat → Nat → List Int
  | 0, _ => []
  | n+1, s => digit s :: digits n (carry s)

def remainder : Nat → Nat → Nat
  | 0, s => s
  | n+1, s => remainder n (carry s)

def decode : List Int → Int
  | [] => 0
  | d::ds => d + 64 * decode ds

theorem decode_including_carry (n s : Nat) :
    decode (digits n s) + (64:Int)^n * Int.ofNat (remainder n s) = Int.ofNat s := by
  induction n generalizing s with
  | zero => simp [decode,digits,remainder]
  | succ n ih =>
    simp only [digits, decode, remainder, Int.pow_succ]
    have h := ih (carry s)
    rw [Int.mul_comm ((64:Int)^n) 64, Int.mul_assoc, Int.add_assoc, ← Int.mul_add, h]
    unfold digit; omega

theorem bounds_all (n s : Nat) :
    (digits n s).length = n ∧ ∀ d ∈ digits n s, -32 ≤ d ∧ d ≤ 31 := by
  induction n generalizing s with
  | zero => simp [digits]
  | succ n ih =>
    obtain ⟨len,bounds⟩ := ih (carry s)
    simp [digits,len,digit_bounds]
    exact bounds

private theorem after_windows (n s : Nat) (h : s ≤ 16*64^n) : remainder n s ≤ 16 := by
  induction n generalizing s with
  | zero => simpa [remainder] using h
  | succ n ih =>
    apply ih
    simp only [Nat.pow_succ] at h
    unfold carry
    omega

private theorem last_carry (n s : Nat) :
    remainder (n+1) s = carry (remainder n s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => exact ih (carry s)

theorem exact_256 (s : Nat) (fits : s < 2^256) :
    (digits 43 s).length = 43 ∧ decode (digits 43 s) = Int.ofNat s ∧
      ∀ d ∈ digits 43 s, -32 ≤ d ∧ d ≤ 31 := by
  obtain ⟨len,bounds⟩ := bounds_all 43 s
  have lim : s ≤ 16*64^42 := by omega
  have small := after_windows 42 s lim
  have zero : remainder 43 s = 0 := by rw [last_carry]; unfold carry; omega
  exact ⟨len, by simpa [zero] using decode_including_carry 43 s, bounds⟩

/-- Terms can be computed independently at their original positional weights.
A binary reduction can group them in any shape, including padding with zero. -/
def weighted : Int → List Int → List Int
  | _, [] => []
  | w, d::ds => (w*d) :: weighted (w*64) ds

theorem weighted_sum (ds : List Int) (w : Int) : (weighted w ds).sum = w * decode ds := by
  induction ds generalizing w with
  | nil => simp [weighted,decode]
  | cons d ds ih => simp [weighted,decode,ih,Int.mul_add,Int.mul_assoc]

inductive SumTree (A : Type)
  | empty | leaf (a : A) | join (l r : SumTree A)

def flat : SumTree A → List A
  | .empty => [] | .leaf a => [a] | .join l r => flat l ++ flat r

def reduce (lift : Int → A) (add : A → A → A) : SumTree Int → A
  | .empty => lift 0 | .leaf x => lift x | .join l r => add (reduce lift add l) (reduce lift add r)

private theorem sum_append (xs ys : List Int) : (xs ++ ys).sum = xs.sum + ys.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih,Int.add_assoc]

private theorem sum_perm (h : (xs : List Int).Perm ys) : xs.sum = ys.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp [Int.add_left_comm]
  | trans _ _ h1 h2 => exact h1.trans h2

theorem grouping (lift : Int → A) (add : A → A → A)
    (hom : ∀ x y, add (lift x) (lift y) = lift (x+y)) (t : SumTree Int) :
    reduce lift add t = lift (flat t).sum := by
  induction t with
  | empty => rfl
  | leaf x => simp [flat,reduce]
  | join l r hl hr => simp [flat,reduce,hl,hr,hom,sum_append]

theorem independent_fixed_base (s : Nat) (fits : s < 2^256) (t : SumTree Int)
    (perm : (flat t).Perm (weighted 1 (digits 43 s)))
    (lift : Int → A) (add : A → A → A)
    (hom : ∀ x y, add (lift x) (lift y) = lift (x+y)) :
    reduce lift add t = lift (Int.ofNat s) := by
  rw [grouping lift add hom t, sum_perm perm, weighted_sum, Int.one_mul, (exact_256 s fits).2.1]

end CoreB.SignedRadix64
