import Std
namespace EndpointUpper

-- The certificate is never checked if a nonempty remainder could be dropped.
-- Each element is (quantity, endpoint unit price) of a non-self fill.
def volume : List (Nat × Nat) → Nat
  | [] => 0
  | (qty, _) :: tail => qty + volume tail

def cost : List (Nat × Nat) → Nat
  | [] => 0
  | (qty, ticks) :: tail => qty * ticks + cost tail

theorem minCost (fills : List (Nat × Nat)) (u : Nat)
    (prices : ∀ f ∈ fills, u ≤ f.2) : volume fills * u ≤ cost fills := by
  induction fills with
  | nil => simp [volume,cost]
  | cons f tail ih =>
    rcases f with ⟨q,p⟩
    have h := Nat.mul_le_mul_left q (prices (q,p) (by simp))
    have ht := ih (fun f hf => prices f (by simp [hf]))
    simpa [volume,cost,Nat.add_mul] using Nat.add_le_add h ht

theorem reject (fills : List (Nat × Nat)) (qty self upper rest unit limit room : Nat)
    (accounts : self ≤ upper)
    (noDrop : qty = volume fills + self + rest)
    (prices : ∀ f ∈ fills, unit ≤ f.2) (restPrice : unit ≤ limit)
    (test : room < (qty - upper) * unit) :
    room < cost fills + rest * limit := by
  have counts : qty - upper ≤ volume fills + rest := by omega
  have h := Nat.mul_le_mul_right unit counts
  rw [Nat.add_mul] at h
  exact Nat.lt_of_lt_of_le test
    (Nat.le_trans h (Nat.add_le_add (minCost fills unit prices) (Nat.mul_le_mul_left rest restPrice)))

-- Cancels and self fills reduce real opposite quantity while the high field
-- stays fixed. Distinct maker fills subtract the same quantity from both.
theorem upperTransition (actual upper rested otherRemoved ignoredRemoved : Nat)
    (bound : actual ≤ upper)
    (present : otherRemoved + ignoredRemoved ≤ actual) :
    actual - otherRemoved - ignoredRemoved + rested ≤ upper - otherRemoved + rested := by omega

-- A single signed add updates both fields when the next low word fits.
def word (hi lo : Int) := hi * 137438953472 + lo
theorem addFields (hi lo dhi dlo : Int) :
    word hi lo + (dhi * 137438953472 + dlo) = word (hi+dhi) (lo+dlo) := by
  unfold word
  omega
theorem decodeFields (hi lo : Int) (lower : 0 ≤ lo) (upper : lo < 137438953472) :
    word hi lo / 137438953472 = hi ∧ word hi lo % 137438953472 = lo := by
  unfold word
  omega
-- A prefix of accepted requests cannot fill and rest more than all submitted
-- lots. Every filled maker lot is also a taker fill. Each successful cancel
-- releases either opening quantity or a previously rested submitted lot.
-- "credited" omits negative taker debits, so it bounds growth at every row.
theorem roomBound (submitted opening filled rested maker canceled top openingRoom currentRoom : Nat)
    (split : filled + rested ≤ submitted)
    (makerSubset : maker ≤ filled)
    (cancelSource : canceled ≤ opening + rested)
    (credited : currentRoom ≤ openingRoom + (filled + maker + canceled) * top) :
    currentRoom ≤ openingRoom + (2 * submitted + opening) * top := by
  have volumes : filled + maker + canceled ≤ 2 * submitted + opening := by omega
  exact Nat.le_trans credited (Nat.add_le_add_left (Nat.mul_le_mul_right top volumes) openingRoom)

-- Each new resting lot consumes one unit of submitted quantity, even if
-- the later cancel/self removal is deliberately ignored by the upper field.
theorem packedLots (opening submitted rest decrements : Nat)
    (restedBound : rest ≤ submitted) :
    opening + rest - decrements ≤ opening + submitted := by omega
end EndpointUpper
