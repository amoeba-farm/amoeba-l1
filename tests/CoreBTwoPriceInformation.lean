import CoreBCrossingQuoteCells

/-! A price-priority information bound on legal nonnegative opening
cursors. Optional low-cap demands encode one recoverable bit each even in
the final *function* of the opening cursor. Thus representing all these
two-cap functions requires at least n bits for n independent choices. -/
namespace CoreB.TwoPriceInformation
open CoreB.MixedPriceCursor CoreB.CrossingQuoteCells

theorem count_le (bits : List Bool) (k : Nat) : countAbove k bits≤bits.length := by
  induction bits with
  | nil => simp [countAbove]
  | cons b bs ih => simp only [countAbove,List.length_cons];split <;> omega

theorem unreachable_bit (xs : List Bool) (k : Nat) (past : xs.length≤k) : gapBit k xs=false := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.length_cons] at past
    simp [gapBit,show k≠xs.length by omega,ih (by omega)]

theorem bit_injective (xs ys : List Bool) (same : xs.length=ys.length)
    (equal : ∀k,gapBit k xs=gapBit k ys) : xs=ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all
  | cons x xs ih =>
    cases ys with
    | nil => simp at same
    | cons y ys =>
      have length : xs.length=ys.length := by simpa using same
      have head := equal xs.length
      simp [gapBit,length] at head
      have tail (k : Nat) : gapBit k xs=gapBit k ys := by
        by_cases h : k=xs.length
        · rw [unreachable_bit xs k (by omega),unreachable_bit ys k (by omega)]
        · have h2 : k≠ys.length := by omega
          simpa [gapBit,h,h2] using equal k
      rw [head,ih ys length tail]

theorem physical_function_injective (l h : Int) (xs ys : List Bool)
    (same : xs.length=ys.length) (bottom : 2*(xs.length:Int)≤l)
    (room : l+xs.length<h)
    (equal : ∀x, 0≤x → x≤h → run (orders l h xs) x=run (orders l h ys) x) : xs=ys := by
  have inv (j : Nat) (hj : j≤xs.length) :
      backwards (orders l h xs) (l+j) = backwards (orders l h ys) (l+j) := by
    let gx:=backwards (orders l h xs) (l+j)
    let gy:=backwards (orders l h ys) (l+j)
    have xx:=inverse_code l h xs j (by omega)
    have yy:=inverse_code l h ys j (by omega)
    have cx:=count_le xs j;have cy:=count_le ys j
    have bx : 0≤gx ∧ gx≤h := by dsimp [gx];omega
    have by' : 0≤gy ∧ gy≤h := by dsimp [gy];omega
    have e1:=equal gx bx.1 bx.2
    have e2:=equal gy by'.1 by'.2
    have d1:=whole_dual (orders l h xs) gx (l+j)
    have d2:=whole_dual (orders l h ys) gx (l+j)
    have d3:=whole_dual (orders l h xs) gy (l+j)
    have d4:=whole_dual (orders l h ys) gy (l+j)
    change _ ↔ gx≤gx at d1;change _ ↔ gx≤gy at d2
    change _ ↔ gy≤gx at d3;change _ ↔ gy≤gy at d4
    change gx=gy;omega
  apply bit_injective xs ys same
  intro k
  by_cases past : xs.length≤k
  · rw [unreachable_bit xs k past,unreachable_bit ys k (by omega)]
  · have e0:=inv k (by omega);have e1:=inv (k+1) (by omega)
    have b1:=recover_bit l h xs k (by omega)
    have b2:=recover_bit l h ys k (by omega)
    cases a : gapBit k xs <;> cases b : gapBit k ys <;> simp_all

#print axioms physical_function_injective
end CoreB.TwoPriceInformation
