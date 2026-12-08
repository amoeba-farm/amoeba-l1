import Std

namespace MixedIngressScan

/-- C(t) sums scalar native row strides, each including its four-byte length field. -/
def byteAt (rows : List Nat) (t : Nat) : Nat := (rows.take t).sum

private theorem add_sum (a b : List Nat) : (a ++ b).sum = a.sum + b.sum := by
  induction a with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_assoc]

theorem byteAt_mono (rows : List Nat) {lo hi : Nat} (h : lo ≤ hi) :
    byteAt rows lo ≤ byteAt rows hi := by
  obtain ⟨delta, rfl⟩ := Nat.exists_eq_add_of_le h
  simp [byteAt, List.take_add, add_sum]

/-- Inclusive packet-end interpolation used by wide_byte_at, including at both seams.
    'prior' and 'later' can contain arbitrary validated singleton or batch strides. -/
theorem packet_endpoint (prior later : List Nat) (n stride t : Nat) (ht : t ≤ n) :
    byteAt (prior ++ (List.replicate n stride ++ later)) (prior.length + t) =
      (prior.sum + n * stride) - (n-t) * stride := by
  have hlen : t ≤ (List.replicate n stride).length := by simpa using ht
  have hprod := Nat.mul_le_mul_right stride ht
  simp only [byteAt, List.take_append, List.take_append_of_le_length hlen, List.take_replicate,
             Nat.min_eq_left ht, add_sum, List.sum_replicate_nat, Nat.sub_mul]
  omega

/-- CUDA stores used + local_end - (hi-lo)*stride. This is precisely scalar append
    at the row lo, including when a variable-width prefix precedes the split batch,
    when L is inside this packet, and when this packet crosses multiple ranges. -/
theorem split_native_offset (prior later : List Nat) (n stride u v rangeStart used : Nat)
    (huv : u ≤ v) (hvn : v ≤ n) (hbase : rangeStart ≤ prior.length + u) :
    let rows := prior ++ (List.replicate n stride ++ later)
    let packetEndBytes := prior.sum + n * stride
    let localEnd := packetEndBytes - (n-v)*stride - byteAt rows rangeStart
    used + localEnd - (v-u)*stride =
      used + (byteAt rows (prior.length+u) - byteAt rows rangeStart) := by
  dsimp only
  have hun : u ≤ n := Nat.le_trans huv hvn
  have h1 := packet_endpoint prior later n stride u hun
  have h2 := packet_endpoint prior later n stride v hvn
  have h3 := byteAt_mono (prior ++ (List.replicate n stride ++ later)) hbase
  have h4 := Nat.mul_le_mul_right stride huv
  have h5 := Nat.mul_le_mul_right stride hvn
  rw [Nat.sub_mul] at h1 h2
  rw [Nat.sub_mul n v, Nat.sub_mul v u]
  omega

/-- The worker-failure list records whole datagram indices, with an arbitrary absolute base. -/
def failed {α : Type} (ok : α → Bool) : Nat → List α → List Nat
  | _, [] => []
  | base, x :: xs =>
    if ok x then failed ok (base+1) xs else base :: failed ok (base+1) xs

def minimum (sentinel : Nat) : List Nat → Nat
  | [] => sentinel
  | x :: xs => min x (minimum sentinel xs)

theorem minimum_perm {a b : List Nat} (h : a.Perm b) (end_ : Nat) :
    minimum end_ a = minimum end_ b := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [minimum, ih]
  | swap x y tail => simp only [minimum]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

theorem minimum_is_cut {α : Type} (ok : α → Bool) (xs : List α) (base : Nat) :
    minimum (base+xs.length) (failed ok base xs) = base + xs.findIdx (fun x => !ok x) := by
  induction xs generalizing base with
  | nil => simp [minimum, failed]
  | cons x xs ih =>
    have eqend : base + (x::xs).length = base+1+xs.length := by simp; omega
    rw [eqend]
    cases hx : ok x <;> simp [failed, hx, minimum, ih, List.findIdx_cons] <;> omega

/-- AtomicMin in any worker order yields exactly the scalar stopped packet list.
    A false validity flag in a later segment excludes the entire crossing datagram. -/
theorem parallel_clip {α : Type} (ok : α → Bool) (xs : List α) (workers : List Nat)
    (complete : workers.Perm (failed ok 0 xs)) :
    xs.take (minimum xs.length workers) = xs.takeWhile ok := by
  rw [minimum_perm complete]
  have h := minimum_is_cut ok xs 0
  simp only [Nat.zero_add] at h
  rw [h, ← List.takeWhile_eq_take_findIdx_not]

#print axioms split_native_offset
#print axioms parallel_clip

end MixedIngressScan
