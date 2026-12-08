import Std

namespace LegacyCover

-- An abstract digest algebra. No commutativity, associativity, injectivity,
-- collision-freedom or equivalence between the two hash domains is assumed.
variable {D : Type}
def cut (n : Nat) := 2 ^ (n - 1).log2

inductive RFC (leaf : Nat → D) (join : D → D → D) : Nat → Nat → D → Prop where
  | atom (a : Nat) : RFC leaf join a 1 (leaf a)
  | fork {a n : Nat} {l r : D} (hn : 1 < n)
      (left : RFC leaf join a (cut n) l)
      (right : RFC leaf join (a + cut n) (n - cut n) r) :
      RFC leaf join a n (join l r)

theorem rfc_unique {leaf : Nat → D} {join : D → D → D} {a n : Nat} {x y : D}
    (hx : RFC leaf join a n x) (hy : RFC leaf join a n y) : x = y := by
  induction hx generalizing y with
  | atom a => cases hy with
              | atom => rfl
              | fork hn _ _ => omega
  | fork hn _ _ il ir =>
    cases hy with
    | atom => omega
    | fork _ hl hr => rw [il hl, ir hr]

def perfect (leaf : Nat → D) (join : D → D → D) : Nat → Nat → D
  | 0, a => leaf a
  | h+1, a => join (perfect leaf join h a) (perfect leaf join h (a+2^h))

theorem cut_perfect (h : Nat) : cut (2^(h+1)) = 2^h := by
  have pos : 0 < 2^h := Nat.two_pow_pos _
  have nonzero : 2^(h+1)-1 ≠ 0 := by rw [Nat.pow_succ]; omega
  have le : 2^h ≤ 2^(h+1)-1 := by rw [Nat.pow_succ]; omega
  have lt : 2^(h+1)-1 < 2^(h+1) := by omega
  have lower := (Nat.le_log2 nonzero).mpr le
  have upper := (Nat.log2_lt nonzero).mpr lt
  have eq : (2^(h+1)-1).log2 = h := by omega
  exact congrArg (fun z => 2^z) eq

theorem perfect_rfc (leaf : Nat → D) (join : D → D → D) (h a : Nat) :
    RFC leaf join a (2^h) (perfect leaf join h a) := by
  induction h generalizing a with
  | zero => exact RFC.atom a
  | succ h ih =>
    have hp := Nat.two_pow_pos h
    have bigger : 1 < 2^(h+1) := by rw [Nat.pow_succ]; omega
    refine RFC.fork bigger ?_ ?_
    · rw [cut_perfect]; exact ih a
    · rw [cut_perfect]
      have sub : 2^(h+1) - 2^h = 2^h := by rw [Nat.pow_succ]; omega
      rw [sub]
      exact ih _

-- Finite query plan for a positive range. A cache hit names the exact
-- computed perfect subtree at its begin and height. Remaining suffix is
-- joined using the legacy rule, making the incomplete right edge explicit.
inductive Query (leaf : Nat → D) (join : D → D → D) : Nat → Nat → D → Prop where
  | hit (a h : Nat) : Query leaf join a (2^h) (perfect leaf join h a)
  | suffix {a n : Nat} (hn : 1 < n) {r : D}
      (rest : Query leaf join (a+cut n) (n-cut n) r) :
      Query leaf join a n (join (perfect leaf join (n-1).log2 a) r)

theorem query_rfc {leaf : Nat → D} {join : D → D → D} {a n : Nat} {x : D}
    (q : Query leaf join a n x) : RFC leaf join a n x := by
  induction q with
  | hit a h => exact perfect_rfc leaf join h a
  | suffix hn _ ih => exact RFC.fork hn (perfect_rfc leaf join _ _) ih

theorem cache_matches_legacy {leaf : Nat → D} {join : D → D → D}
    {a n : Nat} {x y : D} (q : Query leaf join a n x) (legacy : RFC leaf join a n y) :
    x = y := rfc_unique (query_rfc q) legacy

theorem query_exists (leaf : Nat → D) (join : D → D → D) (n a : Nat) (pos : 0 < n) :
    ∃ x, Query leaf join a n x := by
  induction n using Nat.strongRecOn generalizing a with
  | ind n ih =>
    by_cases single : n = 1
    · subst n; exact ⟨_, Query.hit a 0⟩
    · have hn : 1 < n := by omega
      have cp : 0 < cut n := Nat.two_pow_pos _
      have cb : cut n ≤ n-1 := Nat.log2_self_le (by omega)
      have rr : 0 < n-cut n := by omega
      obtain ⟨x, hx⟩ := ih (n-cut n) (by omega) (a+cut n) rr
      exact ⟨_, Query.suffix hn hx⟩

#print axioms perfect_rfc
#print axioms cache_matches_legacy
#print axioms query_exists
end LegacyCover
