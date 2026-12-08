import Std
namespace RadixIdentity

def carry (v : Nat) := (v+128)/256
def digit (v : Nat) : Int := (v : Int)-256*(carry v : Int)

theorem local_identity (v : Nat) : digit v + 256*(carry v : Int) = (v : Int) := by
  unfold digit; omega

theorem signed_bounds (byte cin : Nat) (hb : byte < 256) (hc : cin ≤ 1) :
    -128 ≤ digit (byte+cin) ∧ digit (byte+cin) ≤ 127 ∧ carry (byte+cin) ≤ 1 := by
  unfold digit carry; omega

-- The reduced Ed25519 challenge is below 2^253, hence top byte ≤31.
theorem final_carry_zero (top cin : Nat) (ht : top ≤ 31) (hc : cin ≤ 1) :
    carry (top+cin) = 0 := by unfold carry; omega

def baseCarry (v : Nat) := (v+512)/1024
def baseDigit (v : Nat) : Int := (v : Int)-1024*(baseCarry v : Int)

theorem base_window (v cin : Nat) (hv : v < 1024) (hc : cin ≤ 1) :
    -512 ≤ baseDigit (v+cin) ∧ baseDigit (v+cin) ≤ 511 ∧
    baseCarry (v+cin) ≤ 1 ∧
    baseDigit (v+cin) + 1024*(baseCarry (v+cin) : Int) = (v : Int) + cin := by
  unfold baseDigit baseCarry; omega

-- The last radix-1024 window starts at bit 250. Canonical S is below 2^253.
theorem base_final_carry_zero (top cin : Nat) (ht : top ≤ 7) (hc : cin ≤ 1) :
    baseCarry (top+cin) = 0 := by unfold baseCarry; omega

def scalar : List Nat → Int
  | [] => 0
  | b::bs => (b : Int)+256*scalar bs

def recoded : List Nat → Nat → Int
  | [], cin => (cin : Int)
  | b::bs, cin => digit (b+cin)+256*recoded bs (carry (b+cin))

theorem same_scalar (bytes : List Nat) (cin : Nat) :
    recoded bytes cin = scalar bytes + (cin : Int) := by
  induction bytes generalizing cin with
  | nil => simp [recoded,scalar]
  | cons b bs ih =>
    simp only [recoded,scalar,ih,digit]
    omega

-- Provision each k=1..128 using two native signed 4-bit digits.
theorem provision (k : Nat) (h : 1 ≤ k ∧ k ≤ 128) :
    let hi := (k+8)/16
    let lo := (k : Int)-16*(hi : Int)
    hi ≤ 8 ∧ -8 ≤ lo ∧ lo ≤ 7 ∧ 16*(hi : Int)+lo = k := by
  dsimp; omega
end RadixIdentity
