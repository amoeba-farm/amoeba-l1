import Std

/-! A fixed-side price-priority execution when every active opposing limit
crosses every active maker quote. The bilateral net supplies each event's
total demand and posted quantity. Each ordered price prefix may then be
evaluated independently. Cancellations of a known quantity can first be
removed from available stock; establishing that quantity is a separate
obligation. -/
namespace CoreB.PriorityPrefixQueues

def stock : List Nat → Nat
  | [] => 0
  | q::qs => q+stock qs

/-- Remaining stock at each level after serving the order best first. -/
def consume : List Nat → Nat → List Nat
  | [],_ => []
  | q::qs,d => (q-d)::consume qs (d-q)

theorem conserved (levels : List Nat) (d : Nat) :
    stock (consume levels d)=stock levels-d := by
  induction levels generalizing d with
  | nil => simp [consume,stock]
  | cons q qs ih => simp only [consume,stock,ih];omega

/-- The head block of price levels behaves like a single queue, regardless
of the stock or prices in the suffix. This applies to all overlapping
prefixes of one ordered ladder simultaneously. -/
theorem independent_prefix (front rest : List Nat) (d : Nat) :
    consume (front++rest) d = consume front d ++ consume rest (d-stock front) := by
  induction front generalizing d with
  | nil => simp [consume,stock]
  | cons q qs ih =>
    simp only [List.cons_append,consume,stock,ih,List.cons.injEq,true_and]
    have h : d-q-stock qs=d-(q+stock qs) := by omega
    rw [h]

/-- The amount filled at this particular price is the difference of the
aggregate fills for two adjacent best-price prefixes. -/
theorem level_fill (best level demand : Nat) :
    min demand (best+level)-min demand best = min (demand-best) level := by omega

structure Tile where
  delta : Int
  floor : Int

def eval (t : Tile) (opening : Int) := max t.floor (opening+t.delta)
def atom (added demanded : Int) : Tile := ⟨added-demanded,0⟩
def join (l r : Tile) : Tile := ⟨l.delta+r.delta,max r.floor (l.floor+r.delta)⟩

theorem reflected_atom (s a d : Nat) :
    eval (atom a d) s = ((s+a-d:Nat):Int) := by
  simp only [eval,atom];omega

theorem join_exact (l r : Tile) (x : Int) : eval (join l r) x=eval r (eval l x) := by
  simp only [eval,join];omega

theorem assoc (a b c : Tile) : join (join a b) c=join a (join b c) := by
  cases a;cases b;cases c;simp only [join,Tile.mk.injEq];omega

/-- A model of one event's price-priority stock update, allowing arbitrary
known additions to every level before it consumes the total demand. -/
def add (s a : List Nat) := List.zipWith Nat.add s a

private theorem add_append (s a tail more : List Nat) (same : s.length=a.length) :
    add (s++tail) (a++more) = add s a++add tail more := by
  induction s generalizing a with
  | nil => cases a <;> simp_all [add]
  | cons x xs ih =>
    cases a with
    | nil => simp at same
    | cons y ys =>
      have len : xs.length=ys.length := by simpa using same
      simpa only [add,List.cons_append,List.zipWith_cons_cons,List.cons.injEq,true_and] using ih ys len

private theorem add_stock (s a : List Nat) (same : s.length=a.length) :
    stock (add s a)=stock s+stock a := by
  induction s generalizing a with
  | nil => cases a <;> simp_all [add,stock]
  | cons x xs ih =>
    cases a with
    | nil => simp at same
    | cons y ys =>
      have len : xs.length=ys.length := by simpa using same
      change x+y+stock (add xs ys)=x+stock xs+(y+stock ys)
      rw [ih ys len];omega

theorem prefix_update (s a tail more : List Nat) (same : s.length=a.length) (d : Nat) :
    consume (add (s++tail) (a++more)) d =
      consume (add s a) d ++ consume (add tail more) (d-(stock s+stock a)) ∧
    stock (consume (add s a) d) = stock s+stock a-d := by
  rw [add_append s a tail more same]
  constructor
  · rw [independent_prefix,add_stock s a same]
  · rw [conserved,add_stock s a same]

#print axioms prefix_update
#print axioms level_fill
#print axioms join_exact
end CoreB.PriorityPrefixQueues
