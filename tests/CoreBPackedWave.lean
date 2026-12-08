import Std

/-! All packet workers in a wave write different absolute tickets and
different physical ring slots. Peer runs preserve the order of immutable
packed pairs to each recipient. The owner releases only a completed wave.
This is a scheduling/addressing model, not a CUDA memory-model proof. -/
namespace CoreB.PackedWave

def ticket (peers run group peer lane : Nat) : Nat :=
  run * (peers * group + peer) + lane

def locate (peers run i : Nat) : Nat × Nat × Nat :=
  ((i / run) / peers, (i / run) % peers, i % run)

theorem locate_ticket (peers run group peer lane : Nat)
    (hp : peer < peers) (hr : lane < run) :
    locate peers run (ticket peers run group peer lane) = (group, peer, lane) := by
  have rp : run > 0 := Nat.zero_lt_of_lt hr
  have pp : peers > 0 := Nat.zero_lt_of_lt hp
  simp [locate,ticket,Nat.mul_add_div rp,Nat.mul_add_div pp,Nat.mul_add_mod,
        Nat.mod_eq_of_lt hr,Nat.mod_eq_of_lt hp,Nat.div_eq_of_lt hr,Nat.div_eq_of_lt hp]

theorem unique_ticket (peers run g p l g' p' l' : Nat)
    (hp : p < peers) (hr : l < run) (hp' : p' < peers) (hr' : l' < run)
    (eq : ticket peers run g p l = ticket peers run g' p' l') :
    (g,p,l) = (g',p',l') := by
  have h := congrArg (locate peers run) eq
  rwa [locate_ticket peers run g p l hp hr, locate_ticket peers run g' p' l' hp' hr'] at h

theorem peer_group_order (peers run earlier later peer a b : Nat)
    (hg : earlier < later) (hp : 0 < peers) (ha : a < run) :
    ticket peers run earlier peer a < ticket peers run later peer b := by
  have hnext : peers * (earlier+1) ≤ peers * later := Nat.mul_le_mul_left _ (by omega)
  have hq : (peers * earlier + peer) + 1 ≤ peers * later + peer := by
    rw [Nat.mul_add, Nat.mul_one] at hnext
    omega
  have hs := Nat.mul_le_mul_left run hq
  rw [Nat.mul_add, Nat.mul_one] at hs
  unfold ticket
  omega

theorem ring_distinct (capacity first second : Nat)
    (ordered : first < second) (bounded : second < first + capacity) :
    first % capacity ≠ second % capacity := by
  intro eq
  have hfirst := Nat.mod_add_div first capacity
  have hsecond := Nat.mod_add_div second capacity
  have hprod : capacity * (first / capacity) < capacity * (second / capacity) := by omega
  have hquot : first / capacity + 1 ≤ second / capacity := by
    by_cases h : first / capacity + 1 ≤ second / capacity
    · exact h
    · have h' := Nat.mul_le_mul_left capacity (show second / capacity ≤ first / capacity by omega)
      omega
  have pull := Nat.mul_le_mul_left capacity hquot
  rw [Nat.mul_add, Nat.mul_one] at pull
  omega

/-- The owner retains its old head if any reserved worker is unfinished. -/
def visible (completed : Nat → Bool) (issued : List Nat) (old next : Nat) : Nat :=
  if issued.all completed then next else old

theorem wait_for_every_writer (completed : Nat → Bool) (issued : List Nat) (old next : Nat)
    (unfinished : ∃ i ∈ issued, completed i = false) :
    visible completed issued old next = old := by
  rcases unfinished with ⟨i, hi, pending⟩
  unfold visible
  split
  · rename_i all
    have h := List.all_eq_true.mp all i hi
    simp [pending] at h
  · rfl

#print axioms locate_ticket
#print axioms peer_group_order
#print axioms ring_distinct
#print axioms wait_for_every_writer
end CoreB.PackedWave
