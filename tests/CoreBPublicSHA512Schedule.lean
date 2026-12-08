import Std
namespace PublicSHA
def slot (r lane : Nat) : Nat := (lane + 8 - r%8)%8

theorem nextSlot (r lane : Nat) (h : lane<8) :
    slot (r+1) lane = slot r ((lane+7)%8) := by
  unfold slot
  omega

theorem groupReturnsRegisters (r lane : Nat) :
    slot (r+16) lane = slot r lane := by unfold slot; omega

theorem scheduleDependencies (j : Nat) (h:j<16) :
    (16+j-2)%16=(j+14)%16 ∧ (16+j-7)%16=(j+9)%16 ∧
    (16+j-15)%16=(j+1)%16 ∧ (16+j-16)%16=j := by omega

def padded (messageBytes : Nat) : Nat := ((64+messageBytes+17+127)/128)*128
theorem fitsLength (n : Nat) :
    64+n+17 ≤ padded n ∧ padded n < 64+n+17+128 ∧ padded n % 128 = 0 := by
  unfold padded
  omega
theorem twoBlocks (n : Nat) (lo : 48 ≤ n) (hi : n ≤ 175) : padded n = 256 := by
  unfold padded
  omega
end PublicSHA

namespace PublicSHA

/-- At round t, the circular schedule retains the previous sixteen words. -/
def window (words ring : Nat → α) (t : Nat) : Prop :=
  ∀ i, t ≤ i + 16 → i < t → ring (i % 16) = words i

def writeRound (ring : Nat → α) (t : Nat) (word : α) : Nat → α :=
  fun slot => if slot = t % 16 then word else ring slot

theorem writeNext_preserves (words ring : Nat → α) (t : Nat)
    (before : window words ring t) :
    window words (writeRound ring t (words t)) (t + 1) := by
  intro i lower upper
  by_cases current : i = t
  · subst i
    simp [writeRound]
  · have prior : i < t := by omega
    have previousWindow : t ≤ i + 16 := by omega
    have distinct : i % 16 ≠ t % 16 := by omega
    simpa [writeRound, distinct] using before i previousWindow prior

/-- The four reads in a rolling schedule recover exactly the ordinary recurrence.
The abstract combine operation can implement 64-bit wrapping addition and sigma. -/
theorem directWords_equal
    (words ring : Nat → α) (combine : α → α → α → α → α) (t : Nat)
    (start : 16 ≤ t) (before : window words ring t) :
    combine (ring ((t + 14) % 16)) (ring ((t + 9) % 16))
            (ring ((t + 1) % 16)) (ring (t % 16)) =
    combine (words (t - 2)) (words (t - 7)) (words (t - 15)) (words (t - 16)) := by
  have h₂ : (t + 14) % 16 = (t - 2) % 16 := by omega
  have h₇ : (t + 9) % 16 = (t - 7) % 16 := by omega
  have h₁₅ : (t + 1) % 16 = (t - 15) % 16 := by omega
  have h₁₆ : t % 16 = (t - 16) % 16 := by omega
  rw [h₂, h₇, h₁₅, h₁₆, before (t - 2) (by omega) (by omega),
    before (t - 7) (by omega) (by omega), before (t - 15) (by omega) (by omega),
    before (t - 16) (by omega) (by omega)]

theorem recurrenceStep
    (words ring : Nat → α) (combine : α → α → α → α → α) (t : Nat)
    (start : 16 ≤ t) (before : window words ring t)
    (reference : words t =
      combine (words (t - 2)) (words (t - 7)) (words (t - 15)) (words (t - 16))) :
    window words
      (writeRound ring t (combine (ring ((t + 14) % 16)) (ring ((t + 9) % 16))
        (ring ((t + 1) % 16)) (ring (t % 16)))) (t + 1) := by
  rw [directWords_equal words ring combine t start before, ← reference]
  exact writeNext_preserves words ring t before

end PublicSHA
