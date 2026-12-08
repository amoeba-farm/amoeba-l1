import Std

namespace PendingReplacement

structure Row where
  position : Nat
  owner : Nat
  quantity : Nat
  prev : Option Nat
  next : Option Nat

structure Base where
  raw : Nat → Row
  head : Nat → Option Nat
  tail : Nat → Option Nat
  free : List Nat
  live : Nat

def put {α : Type} (m : Nat → α) (k : Nat) (v : α) (j : Nat) :=
  if j = k then v else m j

theorem put_overwrite {α : Type} (m : Nat → α) (k : Nat) (u v : α) :
    put (put m k u) k v = put m k v := by
  funext j
  by_cases e : j = k <;> simp [put,e]

theorem restore {α : Type} (m : Nat → α) (k : Nat) (v : α) :
    put (put m k v) k (m k) = m := by
  funext j
  by_cases e : j = k <;> simp_all [put]

def birth (b : Base) (level slot : Nat) (tail : List Nat) (o : Row) : Base :=
  { raw := put b.raw slot o, head := put b.head level (some slot),
    tail := put b.tail level (some slot), free := tail, live := b.live+1 }

def retire (b : Base) (level slot : Nat) (o : Row) : Base :=
  { raw := put b.raw slot o, head := put b.head level none,
    tail := put b.tail level none, free := slot :: b.free, live := b.live-1 }

/-- After the established free chain lends h, retiring a strict singleton returns h.
The next birth reuses h. Even arbitrary dead bytes at h disappear at that birth. -/
theorem first_retire_rebirth (b : Base) (la lb h : Nat) (f : List Nat) (a dead c : Row)
    (freeAt : b.free = h :: f) (noHead : b.head la = none) (noTail : b.tail la = none) :
    (retire (birth b la h f a) la h dead).free = b.free ∧
    birth (retire (birth b la h f a) la h dead) lb h f c = birth b lb h f c := by
  constructor
  · exact freeAt.symm
  · have hh := restore b.head la (some h)
    have ht := restore b.tail la (some h)
    rw [noHead] at hh
    rw [noTail] at ht
    simp [birth, retire, put_overwrite, hh, ht]

/-- Endpoint arithmetic for a self fill eliminates exactly the filled notional.
Only the posted remainder spends the incoming side's room. -/
theorem self_debit (room filledValue reserve : Int) :
    room + (filledValue - filledValue - reserve) = room - reserve := by omega

end PendingReplacement
