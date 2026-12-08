import Std
namespace ScalarFold
abbrev B : Int := 7237005577332262213973186563042994240829374041602535252466099000494570602496
abbrev C : Int := 27742317777372353535851937790883648493
abbrev L : Int := 7237005577332262213973186563042994240857116359379907606001950938285454250989
theorem preserved (x h lo po ph qo qh : Int)
    (hx : x = lo + B*h) (hp : h*C = po + B*ph) (hq : ph*C = qo+B*qh) :
    x-(lo-po+qo-qh*C) = (h-ph+qh)*L := by
  dsimp [B,C,L] at *
  omega

theorem intermediateBounds (h ph qh : Int)
    (hh : 0 ≤ h ∧ h < 1852673427797059126777135760139006525652319754650249024631321344126610074238976)
    (hp : ph = (h*C)/B) (hq : qh = (ph*C)/B) :
    0 ≤ h*C ∧ h*C < 78804012392788958424558080200287227610159478540930893335896586808491443542994421222828532509769831281613255980613632 ∧ 0 ≤ ph ∧ ph < 10889035741470030830827987437816582766592 ∧
    0 ≤ ph*C ∧ ph*C < 463168356949264781694283940034751631413079938662562256157830336031652518559744 ∧ 0 ≤ qh ∧ qh < 64 := by
  dsimp [B,C] at *
  omega

theorem residualBounds (lo po qo qh : Int)
    (a : 0≤lo ∧ lo<B) (b : 0≤po ∧ po<B) (c : 0≤qo ∧ qo<B) (d : 0≤qh ∧ qh<64) :
    -2*L < lo-po+qo-qh*C ∧ lo-po+qo-qh*C < 2*L := by
  dsimp [B,C,L] at *
  omega

def canonical (r : Int) :=
  let a := if r<0 then r+L else r
  let b := if a<0 then a+L else a
  if b≥L then b-L else b

theorem corrected (r : Int) (h : -2*L<r ∧ r<2*L) :
    canonical r = r%L := by
  simp only [canonical]
  repeat' split
  all_goals dsimp [L] at * <;> omega

theorem limbProductFits (a b c d e carry : Nat)
    (ha:a<2^56) (hb:b<2^56) (hc:c<2^56) (hd:d<2^56) (he:e<2^56)
    (hx:carry<5*2^28) : a+b+c+d+e+carry < 2^59 := by omega
end ScalarFold

namespace ScalarFold
theorem exactReduction (x h lo po ph qo qh : Int)
    (hx : x = lo + B*h) (hp : h*C = po + B*ph) (hq : ph*C = qo+B*qh)
    (a : 0≤lo ∧ lo<B) (b : 0≤po ∧ po<B) (c : 0≤qo ∧ qo<B) (d : 0≤qh ∧ qh<64) :
    canonical (lo-po+qo-qh*C) = x % L := by
  rw [corrected _ (residualBounds lo po qo qh a b c d)]
  symm
  apply Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
  rw [preserved x h lo po ph qo qh hx hp hq]
  simp
end ScalarFold

namespace ScalarFold
theorem nextLimbCarry (a b c d e carry : Nat)
    (ha:a≤(2^28-1)^2) (hb:b≤(2^28-1)^2) (hc:c≤(2^28-1)^2)
    (hd:d≤(2^28-1)^2) (he:e≤(2^28-1)^2) (hx:carry<5*2^28) :
    (a+b+c+d+e+carry)/2^28 < 5*2^28 := by omega
end ScalarFold
