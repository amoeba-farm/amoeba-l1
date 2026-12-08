import Std

/-! A compact associative summary of windowed nonce use for one active session.
Events are already individually authenticated and in stream order. Exclude the
reserved UINT64_MAX nonce and any event that does not use this session. Root
nonce cursors, grant/revoke barriers and exact retry receipt lookup remain
outside this model. For the funded format `limit=64`, with an implicit bit
for the greatest nonce and 64 preceding bits. -/
namespace CoreB.NoncePrefix

structure Window where
  top : Nat
  used : Nat → Bool

private theorem extensional (a b : Window) (top : a.top = b.top)
    (used : ∀ n, a.used n = b.used n) : a = b := by
  cases a
  cases b
  simp only [Window.mk.injEq]
  exact ⟨top, funext used⟩

def live (limit top nonce : Nat) : Prop := top ≤ nonce + limit + 1

instance (limit top nonce : Nat) : Decidable (live limit top nonce) := by
  unfold live
  infer_instance

def valid (limit : Nat) (w : Window) : Prop :=
  ∀ n, w.used n = true → n < w.top ∧ live limit w.top n

def one (n : Nat) : Window := ⟨n+1, fun x => x == n⟩
def empty : Window := ⟨0,fun _ => false⟩

def join (limit : Nat) (l r : Window) : Window :=
  ⟨max l.top r.top, fun n =>
    decide (live limit (max l.top r.top) n) && (l.used n || r.used n)⟩

theorem join_assoc (limit : Nat) (a b c : Window) :
    join limit (join limit a b) c = join limit a (join limit b c) := by
  let left := max (max a.top b.top) c.top
  let right := max a.top (max b.top c.top)
  have endpoints : left=right := by simp [left,right,Nat.max_assoc]
  have body : ∀ n, (join limit (join limit a b) c).used n =
      (join limit a (join limit b c)).used n := by
    intro n
    by_cases visible : live limit left n
    · have vright : live limit right n := endpoints ▸ visible
      have reduced : live limit (max a.top b.top) n := by
        unfold live at visible ⊢
        change max (max a.top b.top) c.top ≤ n+limit+1 at visible
        exact Nat.le_trans (Nat.le_max_left _ _) visible
      have reduced' : live limit (max b.top c.top) n := by
        unfold live at vright ⊢
        change max a.top (max b.top c.top) ≤ n+limit+1 at vright
        exact Nat.le_trans (Nat.le_max_right _ _) vright
      simp [join, show live limit (max (max a.top b.top) c.top) n from visible,
        show live limit (max a.top (max b.top c.top)) n from vright,
        reduced, reduced', Bool.or_assoc]
    · have hidden : ¬live limit right n := endpoints ▸ visible
      simp [join, show ¬live limit (max (max a.top b.top) c.top) n from visible,
        show ¬live limit (max a.top (max b.top c.top)) n from hidden]
  cases a <;> cases b <;> cases c
  simp only [join, Window.mk.injEq] at *
  exact ⟨endpoints, funext body⟩

theorem join_valid (limit : Nat) (l r : Window)
    (vl : valid limit l) (vr : valid limit r) : valid limit (join limit l r) := by
  intro n used
  simp [join] at used ⊢
  constructor
  · rcases used.2 with hl | hr
    · exact Nat.lt_of_lt_of_le (vl _ hl).1 (Nat.le_max_left _ _)
    · exact Nat.lt_of_lt_of_le (vr _ hr).1 (Nat.le_max_right _ _)
  · exact used.1

theorem one_valid (limit n : Nat) : valid limit (one n) := by
  intro x selected
  simp [one] at selected
  subst x
  simp [one, live]

inductive Status | free | repeated | expired deriving DecidableEq


def status (limit : Nat) (w : Window) (n : Nat) : Status :=
  if ¬live limit w.top n then .expired
  else if w.used n then .repeated
  else .free

theorem next_is_free (limit : Nat) (w : Window) (good : valid limit w) :
    status limit w w.top = .free := by
  have within : live limit w.top w.top := by unfold live; omega
  have unseen : w.used w.top = false := by
    cases seen : w.used w.top
    · rfl
    · exact False.elim (Nat.lt_irrefl _ (good _ seen).1)
  simp [status, within, unseen]

def walkStep (limit : Nat) (w : Window) (n : Nat) : Window :=
  if status limit w n = .free then join limit w (one n) else w

/-- The algebraic update can include every eligible request even if its nonce
is repeated or expired. Those candidates never change the resulting state. -/
theorem walk_join (limit : Nat) (w : Window) (n : Nat) (good : valid limit w) :
    walkStep limit w n = join limit w (one n) := by
  by_cases expiration : live limit w.top n
  · by_cases prior : w.used n = true
    · have ordered : n+1 ≤ w.top := (good _ prior).1
      unfold walkStep status
      simp [expiration,prior,join,one,Nat.max_eq_left ordered]
      refine extensional w _ rfl ?_
      intro k
      by_cases eq : k=n
      · subst k
        simp [prior,expiration]
      · by_cases original : w.used k = true
        · simp [original, (good _ original).2, eq]
        · simp [original, eq]
    · simp [walkStep,status,expiration,prior]
  · have ordered : n+1 ≤ w.top := by unfold live at expiration; omega
    unfold walkStep status
    simp [expiration,join,one,Nat.max_eq_left ordered]
    refine extensional w _ rfl ?_
    intro k
    by_cases eq : k=n
    · subst k
      have old : w.used n = false := by
        cases h : w.used n
        · rfl
        · exact False.elim (expiration (good _ h).2)
      simp [expiration,old]
    · by_cases original : w.used k = true
      · simp [original, (good _ original).2, eq]
      · simp [original, eq]

/-- Balanced merges over candidate pieces give the same opening-dependent
window as executing those pieces in tape order. -/
theorem independent_pair (limit : Nat) (w : Window) (x y : Nat)
    (good : valid limit w) :
    walkStep limit (walkStep limit w x) y = join limit w (join limit (one x) (one y)) := by
  rw [walk_join limit w x good,
      walk_join limit _ y (join_valid limit w (one x) good (one_valid limit x)),
      join_assoc]

def consecutive (limit : Nat) : Nat → Window → Window
  | 0, w => w
  | n+1, w => consecutive limit n (walkStep limit w w.top)

/-- A checked per-session chronological rank admits each next nonce. The
market order of requests across sessions is untouched. -/
theorem consecutive_top (limit n : Nat) (w : Window) (good : valid limit w) :
    (consecutive limit n w).top = w.top+n := by
  induction n generalizing w with
  | zero => simp [consecutive]
  | succ n ih =>
    have step := walk_join limit w w.top good
    have valid' := join_valid limit w (one w.top) good (one_valid limit w.top)
    rw [consecutive, step, ih _ valid']
    have lt : w.top ≤ w.top+1 := by omega
    simp only [join, one, Nat.max_eq_right lt]
    omega

/-- Including unauthenticated entries would move the window and suppress a
later lower valid nonce. The mask must be established before this scan. -/
example : status 64 (join 64 empty (one 1000)) 1 = .expired ∧
    status 64 empty 1 = .free := by decide

/-- A later fragment may shift a repeated nonce out of the live bitmap, but
    neither a used nor an expired nonce becomes free again. -/
theorem unavailableAfterJoin (limit n : Nat) (w fragment : Window)
    (unavailable : status limit w n ≠ .free) :
    status limit (join limit w fragment) n ≠ .free := by
  by_cases visible : live limit (max w.top fragment.top) n
  · have oldVisible : live limit w.top n :=
      Nat.le_trans (Nat.le_max_left _ _) visible
    cases bit : w.used n with
    | false => exact False.elim (unavailable (by simp [status, oldVisible, bit]))
    | true => simp [status, join, visible, bit]
  · simp [status, join, visible]

/-- In one active session with fixed authority, a hash reduction may retain
    the *earliest authenticated ordinal* for each nonce. Only that ordinal
    can have applied, even when there are intervening requests for other
    nonces. The receipt's survival and identity still decide the reply. -/
theorem onlyFirstOccurrenceCanApply (limit n : Nat) (w : Window) (good : valid limit w)
    (later : Window) : status limit (join limit (walkStep limit w n) later) n ≠ .free := by
  apply unavailableAfterJoin
  rw [walk_join limit w n good]
  by_cases visible : live limit (max w.top (n+1)) n <;>
    simp [status, join, one, visible]

end CoreB.NoncePrefix
