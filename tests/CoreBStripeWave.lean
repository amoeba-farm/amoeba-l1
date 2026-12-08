import CoreBPackedWave

/-! Ring-slot permutation for the GPU packed body sender. B is the selected
same-peer burst, P the number of contributing peers, M the number of pairs.
All quantities here are natural numbers. The runtime bounds the arithmetic
and reserves P*M consecutive slots before writing. -/
namespace StripeWave

def emit (P B i j : Nat) : Nat := B * (P * (i / B) + j) + i % B
def pairOf (P B t : Nat) : Nat := t / (B*P) * B + t % B
def peerOf (P B t : Nat) : Nat := (t/B) % P

/-- The raw packet and shared-payload paths select the identical pair and peer. -/
theorem decode_emit {P B i j : Nat} (hB : 0 < B) (hj : j < P) :
    (pairOf P B (emit P B i j), peerOf P B (emit P B i j)) = (i,j) := by
  have hP : 0 < P := Nat.zero_lt_of_lt hj
  have hd : emit P B i j / B = P * (i/B) + j := by
    simp [emit, Nat.mul_add_div hB, Nat.div_eq_of_lt (Nat.mod_lt i hB)]
  have hm : emit P B i j % B = i % B := by simp [emit, Nat.mul_add_mod]
  unfold pairOf peerOf
  rw [← Nat.div_div_eq_div_mul, hd, hm]
  simp [Nat.mul_add_div hP, Nat.div_eq_of_lt hj, Nat.mul_add_mod,
        Nat.mod_eq_of_lt hj, Nat.mul_comm (i / B) B, Nat.div_add_mod]

theorem emit_decode {P B t : Nat} (hB : 0 < B) :
    emit P B (pairOf P B t) (peerOf P B t) = t := by
  have hlt := Nat.mod_lt t hB
  unfold emit pairOf peerOf
  rw [← Nat.div_div_eq_div_mul]
  rw [Nat.mul_comm (t/B/P) B]
  simp [Nat.mul_add_div hB, Nat.div_eq_of_lt hlt, Nat.mul_add_mod,
        Nat.div_add_mod]

private theorem digitFits {d r k b : Nat} (hd : d < b) (hr : r < k) :
    b*r + d < b*k := by
  have h := Nat.mul_le_mul_left b (show r+1 ≤ k by omega)
  rw [Nat.mul_add, Nat.mul_one] at h
  omega

/-- Any selected pair and peer writes into the reserved wave, including the last pair. -/
theorem emit_in_wave {P B M i j : Nat} (hB : 0 < B) (hd : B ∣ M)
    (hi : i < M) (hj : j < P) : emit P B i j < M*P := by
  obtain ⟨q, rfl⟩ := hd
  have hq : i/B < q := (Nat.div_lt_iff_lt_mul hB).mpr (by simpa [Nat.mul_comm] using hi)
  have h := digitFits (Nat.mod_lt i hB) (digitFits hj hq)
  simpa [emit, Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm] using h

theorem decode_in_wave {P B M t : Nat} (hP : 0 < P) (hB : 0 < B) (hd : B ∣ M)
    (ht : t < M*P) : pairOf P B t < M ∧ peerOf P B t < P := by
  obtain ⟨q, rfl⟩ := hd
  have hb := Nat.mul_pos hB hP
  have hq : t/(B*P) < q := (Nat.div_lt_iff_lt_mul hb).mpr
    (by simpa [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] using ht)
  exact ⟨by simpa [pairOf, Nat.mul_comm] using digitFits (Nat.mod_lt t hB) hq,
         Nat.mod_lt _ hP⟩

/-- A header-only record points forward to the last peer's complete payload
for this same pair. The owner itself has distance zero. -/
theorem owner_identity {P B i j : Nat} (hj : j < P) :
    emit P B i j + (P-1-j)*B = emit P B i (P-1) := by
  have h : j + (P-1-j) = P-1 := by omega
  unfold emit
  rw [Nat.mul_comm (P-1-j) B, Nat.mul_add, Nat.mul_add]
  have h' := congrArg (fun k => B*k) h
  dsimp at h'
  rw [Nat.mul_add] at h'
  omega

theorem per_peer_order {P B i i' j : Nat} (hB : 0 < B) (hj : j < P) (hi : i < i') :
    emit P B i j < emit P B i' j := by
  have ho : i/B ≤ i'/B := (Nat.le_div_iff_mul_le hB).mpr (Nat.le_trans (Nat.div_mul_le_self i B) (Nat.le_of_lt hi))
  by_cases h : i/B = i'/B
  · have a := Nat.div_add_mod i B
    have b := Nat.div_add_mod i' B
    rw [h] at a
    unfold emit
    rw [h]
    omega
  · exact CoreB.PackedWave.peer_group_order P B (i/B) (i'/B) j (i%B) (i'%B)
      (by omega) (Nat.zero_lt_of_lt hj) (Nat.mod_lt i hB)

/-- Distinct pair/peer cells occupy distinct physical slots at any ring
origin when the wave fits the reserved capacity. -/
theorem distinct_physical_slots {P B M cap head i j i' j' : Nat}
    (hB : 0 < B) (hd : B ∣ M) (fit : M*P ≤ cap)
    (hi : i < M) (hj : j < P) (hi' : i' < M) (hj' : j' < P)
    (different : (i,j) ≠ (i',j')) :
    (head + emit P B i j) % cap ≠ (head + emit P B i' j') % cap := by
  have a := emit_in_wave hB hd hi hj
  have b := emit_in_wave hB hd hi' hj'
  have distinct : emit P B i j ≠ emit P B i' j' := by
    intro eq
    have l := decode_emit (i := i) hB hj
    have r := decode_emit (i := i') hB hj'
    rw [eq] at l
    exact different (l.symm.trans r)
  by_cases before : emit P B i j < emit P B i' j'
  · exact CoreB.PackedWave.ring_distinct cap _ _ (by omega) (by omega)
  · have after : emit P B i' j' < emit P B i j := by omega
    exact Ne.symm (CoreB.PackedWave.ring_distinct cap _ _ (by omega) (by omega))

/-- A referencing ticket's owner is strictly later, still inside this wave. -/
theorem referenced_owner_later {P B M i j : Nat} (hB : 0 < B)
    (hd : B ∣ M) (hi : i < M) (references : j+1 < P) :
    emit P B i j < emit P B i (P-1) ∧ emit P B i (P-1) < M*P := by
  have a := owner_identity (B := B) (i := i) (j := j) (P := P) (by omega)
  have d := Nat.mul_pos (show 0 < P-1-j by omega) hB
  exact ⟨by omega, emit_in_wave hB hd hi (by omega)⟩

#print axioms distinct_physical_slots
#print axioms referenced_owner_later
#print axioms decode_emit
#print axioms emit_decode
#print axioms emit_in_wave
#print axioms decode_in_wave
#print axioms owner_identity
#print axioms per_peer_order

end StripeWave
