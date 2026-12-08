import Std

/-! Classify valid limits and the actual opening extrema. The no-bid and
no-ask sentinels are below and above the valid tick domain. Cancellation
metadata never widens the support; pass-through orders still consume
physical slots, carry reservations and receive ordinary cancel receipts. -/
namespace CoreB.DynamicTickSupport

structure Bounds where
  maxBid : Int
  minAsk : Int
  deriving DecidableEq

def join (a b : Bounds) : Bounds := ⟨max a.maxBid b.maxBid,min a.minAsk b.minAsk⟩

def supported (bd : Bounds) (bid ask : Int) := bid≤bd.maxBid ∧ bd.minAsk≤ask

theorem join_assoc (a b c : Bounds) : join (join a b) c=join a (join b c) := by
  cases a;cases b;cases c;simp [join,Int.max_assoc,Int.min_assoc]

theorem join_comm (a b : Bounds) : join a b=join b a := by
  cases a;cases b;simp [join,Int.max_comm,Int.min_comm]

theorem widen_left (a b : Bounds) (bid ask : Int) (h : supported a bid ask) :
    supported (join a b) bid ask := by simp only [supported,join] at *;omega

theorem no_cross (bd : Bounds) (separate : bd.maxBid<bd.minAsk) (bid ask : Int)
    (h : supported bd bid ask) : ¬ask≤bid := by simp only [supported] at h;omega

theorem unique_cross (bd : Bounds) (touch : bd.maxBid=bd.minAsk) (bid ask : Int)
    (h : supported bd bid ask) : ask≤bid ↔ bid=bd.maxBid ∧ ask=bd.maxBid := by
  simp only [supported] at h;omega

/-- Two different legal execution price levels fit the same true overlap.
The extrema alone cannot pick a single touch under this condition. -/
theorem overlapping_example :
    supported ⟨101,100⟩ 101 100 ∧ supported ⟨101,100⟩ 101 101 ∧
    (100:Int)≤101 ∧ (101:Int)≤101 ∧ (100:Int)≠101 := by unfold supported;decide

inductive Tag | opening (slot : Nat) | incoming (event : Nat) deriving DecidableEq
structure Entry where
  id : Nat
  tag : Tag
  deriving DecidableEq

def lookup (target : Nat) : List Entry → Option Entry
  | [] => none
  | e::es => if target=e.id then some e else lookup target es

theorem absent (target : Nat) (es : List Entry) (different : ∀e∈es,e.id≠target) :
    lookup target es=none := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    have h : target≠e.id := fun eq=>different e (by simp) eq.symm
    simp [lookup,h,ih (fun a ha=>different a (by simp [ha]))]

theorem lookup_append (target : Nat) (a b : List Entry) :
    lookup target (a++b) = (lookup target a).orElse (fun _=>lookup target b) := by
  induction a with
  | nil => rfl
  | cons x xs ih =>
    by_cases h : target=x.id
    · simp only [List.cons_append,lookup,if_pos h];rfl
    · simpa only [List.cons_append,lookup,if_neg h] using ih

/-- Each returned value is the original registration including its physical
tag. Older opening orders and earlier in-window events occupy disjoint
position domains. The caller additionally tests liveness, side/price and
owner on that exact record. -/
theorem partition (first target : Nat) (opening incoming : List Entry)
    (older : ∀e∈opening,e.id<first) (later : ∀e∈incoming,first≤e.id) :
    lookup target (opening++incoming) =
      if target<first then lookup target opening else lookup target incoming := by
  rw [lookup_append]
  by_cases h : target<first
  · have hn:=absent target incoming (fun e he=>by have d:=later e he;omega)
    simp only [if_pos h,hn]
    cases lookup target opening <;> rfl
  · have hn:=absent target opening (fun e he=>by have d:=older e he;omega)
    simp only [if_neg h,hn];rfl

/-- Reusing a physical slot under a fresh order identity never revives an
old target. This checks both old and new queries on the same slot. -/
theorem reused_slot (old fresh slot : Nat) (distinct : old≠fresh) :
    lookup old [⟨fresh,.opening slot⟩]=none ∧
    lookup fresh [⟨fresh,.opening slot⟩]=some ⟨fresh,.opening slot⟩ := by
  simp [lookup,distinct]

#print axioms unique_cross
#print axioms partition
#print axioms reused_slot
end CoreB.DynamicTickSupport
