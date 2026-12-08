import Std

/-! Alternative certificates for the existing fixed, locally authenticated path.
A share comes in after scope, signature, authority, exact ancestry and signer
uniqueness have been checked. Weight arithmetic is mathematical. A bounded
integer implementation must retain the existing committee total checks. -/
namespace CoreB.QuorumWindows

structure Share where
  height : Nat
  weight : Nat

/-- Independently build each tile's weight histogram. A tile represents a
disjoint set of signers. No cryptographic check can use a histogram alone. -/
def histogram (tile : List Share) (height : Nat) : Nat :=
  ((tile.filter (fun share => share.height == height)).map Share.weight).sum

private theorem sum_append (a b : List Nat) : (a ++ b).sum = a.sum + b.sum := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_assoc]

theorem histogram_join (left right : List Share) (height : Nat) :
    histogram (left ++ right) height = histogram left height + histogram right height := by
  simp [histogram, sum_append]

def support : List Share → Nat → Nat → Nat
  | [], _, _ => 0
  | s :: rest, low, high =>
    (if low ≤ s.height ∧ s.height ≤ high then s.weight else 0) + support rest low high

theorem support_join (left right : List Share) (low high : Nat) :
    support (left ++ right) low high = support left low high + support right low high := by
  induction left with
  | nil => simp [support]
  | cons s rest ih => simp [support, ih, Nat.add_assoc]

theorem support_monotone (shares : List Share) (l₁ l₂ h₁ h₂ : Nat)
    (lower : l₁ ≤ l₂) (upper : h₂ ≤ h₁) :
    support shares l₂ h₂ ≤ support shares l₁ h₁ := by
  induction shares with
  | nil => simp [support]
  | cons share rest ih =>
    by_cases small : l₂ ≤ share.height ∧ share.height ≤ h₂
    · have large : l₁ ≤ share.height ∧ share.height ≤ h₁ := by omega
      simp [support, small, large] at ih ⊢
      omega
    · by_cases large : l₁ ≤ share.height ∧ share.height ≤ h₁
      · simp [support, small, large] at ih ⊢
        omega
      · simpa [support, small, large] using ih

/-- The exact interval used to emit the shortest sufficient proof. -/
theorem split_support (shares : List Share) (lo mid hi : Nat)
    (l : lo ≤ mid) (r : mid < hi) :
    support shares lo hi = support shares lo mid + support shares (mid+1) hi := by
  induction shares with
  | nil => simp [support]
  | cons share rest ih =>
    by_cases before : share.height ≤ mid
    · have past : ¬ mid+1 ≤ share.height := by omega
      have absent : ¬ (mid+1 ≤ share.height ∧ share.height ≤ hi) := by omega
      by_cases ge : lo ≤ share.height
      · have whole : lo ≤ share.height ∧ share.height ≤ hi := by omega
        simp [support, whole, before, ge, past, absent] at ih ⊢
        omega
      · have whole : ¬ (lo ≤ share.height ∧ share.height ≤ hi) := by omega
        have left : ¬ (lo ≤ share.height ∧ share.height ≤ mid) := by omega
        simp [support, whole, left, past, absent] at ih ⊢
        omega
    · have absent : ¬ (lo ≤ share.height ∧ share.height ≤ mid) := by omega
      by_cases le : share.height ≤ hi
      · have whole : lo ≤ share.height ∧ share.height ≤ hi := by omega
        have right : mid+1 ≤ share.height ∧ share.height ≤ hi := by omega
        simp [support, whole, before, absent, right] at ih ⊢
        omega
      · have whole : ¬ (lo ≤ share.height ∧ share.height ≤ hi) := by omega
        have right : ¬ (mid+1 ≤ share.height ∧ share.height ≤ hi) := by omega
        simp [support, whole, before, absent, right] at ih ⊢
        omega

def bestTarget (shares : List Share) (quorum top : Nat) : List Nat → Nat
  | [] => 0
  | h::rest => max (if quorum ≤ support shares h top then h else 0)
                    (bestTarget shares quorum top rest)

theorem best_target_join (shares : List Share) (quorum top : Nat) (a b : List Nat) :
    bestTarget shares quorum top (a ++ b) =
      max (bestTarget shares quorum top a) (bestTarget shares quorum top b) := by
  induction a with
  | nil => simp [bestTarget]
  | cons _ _ ih => simp [bestTarget, ih, Nat.max_assoc]

theorem best_target_bound (shares : List Share) (quorum top : Nat)
    (heights : List Nat) (k : Nat) :
    bestTarget shares quorum top heights ≤ k ↔
      ∀ h ∈ heights, quorum ≤ support shares h top → h ≤ k := by
  induction heights with
  | nil => simp [bestTarget]
  | cons h rest ih =>
    simp only [bestTarget, Nat.max_le, ih, List.mem_cons, forall_eq_or_imp]
    by_cases enough : quorum ≤ support shares h top <;> simp [enough]

/-- If removing one signer leaves too little possible weight, a taller vote
from somebody else cannot repair this signer's delayed body. -/
theorem required_signer_cap (others : List Share) (vip : Share)
    (quorum target top : Nat) (tooLittle : support others 0 top < quorum)
    (ahead : vip.height < target) :
    support (vip :: others) target top < quorum := by
  have h := support_monotone others 0 target top top (by omega) (by omega)
  have notVip : ¬ (target ≤ vip.height ∧ vip.height ≤ top) := by omega
  simpa [support, notVip] using (show support others target top < quorum by omega)

/-- A large signer stalled at height eight caps progress despite all other
signers having reached eleven. -/
example : bestTarget [⟨8, 4⟩, ⟨11, 2⟩, ⟨11, 2⟩, ⟨11, 1⟩] 6 11
    [1,2,3,4,5,6,7,8,9,10,11] = 8 := by decide

end CoreB.QuorumWindows
