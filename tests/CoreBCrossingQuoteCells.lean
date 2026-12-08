import CoreBBilateralTick

/-! A positive two-price class and a lower bound when its price-priority
restriction is relaxed. All incident and opening bids are at B or below A,
all asks at A or above B, where the inequalities outside the two quotes
are strict and A≤B. Any actual crossing therefore uses B bid vs A ask.
FIFO matching still executes the earlier maker's side-specific price. -/
namespace CoreB.CrossingQuoteCells
open CoreB.BilateralTick
open CoreB.MixedPriceCursor

theorem only_quote_pair (a b bid ask : Int) (ordered : a≤b)
    (bidSupport : bid=b ∨ bid<a) (askSupport : ask=a ∨ b<ask) :
    ask≤bid ↔ bid=b ∧ ask=a := by omega

inductive Receipt | rest (bid : Bool) | fill (makerPrice : Int) deriving DecidableEq

def buyReceipt (a n : Int) := if n<0 then Receipt.fill a else .rest true
def sellReceipt (b n : Int) := if 0<n then Receipt.fill b else .rest false

def pair (a b n : Int) := (n+1-1,[buyReceipt a n,sellReceipt b (n+1)])

theorem partition_pair (a b n : Int) :
    pair a b n=(n, if n<0 then [.fill a,.rest false] else [.rest true,.fill b]) := by
  by_cases h : n<0
  · have h2 : ¬0<n+1 := by omega
    simp [pair,buyReceipt,sellReceipt,h,h2]
  · have h2 : 0<n+1 := by omega
    simp [pair,buyReceipt,sellReceipt,h,h2]

def repeatPairs (a b : Int) (n : Int) : Nat → Int × List (List Receipt)
  | 0 => (n,[])
  | k+1 => let r:=pair a b n; let more:=repeatPairs a b r.1 k; (more.1,r.2::more.2)

theorem two_cells (a b n : Int) (k : Nat) :
    repeatPairs a b n k=(n,List.replicate k (if n<0 then [.fill a,.rest false] else [.rest true,.fill b])) := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [repeatPairs,partition_pair,ih,List.replicate_succ]

/-- General receipts, beyond the repeated example: variable quantities
decide fill, post, and notional from the same signed incoming net. The
correct price for a taker is always the opposing side's quote. -/
def buyNotional (a n : Int) (q : Nat) := a*buyFill n q
def sellNotional (b n : Int) (q : Nat) := b*sellFill n q

/-- A buy at B can take either price once a second opening ask at B is
allowed. Equal total net then fails to determine even one receipt. -/
example : (100:Int)*1 ≠ 101*1 := by decide

/-- With two accessible price caps l and h, n high-cap quantity-one
orders and an optional low-cap order preceding each high generate
arbitrary independent inverse-table jumps, indexed from the right. -/
def orders (l h : Int) : List Bool → List Order
  | [] => []
  | flag::bs => (if flag then [⟨l,1⟩] else []) ++ ⟨h,1⟩ :: orders l h bs

def countAbove (gap : Nat) : List Bool → Nat
  | [] => 0
  | flag::bs => (if gap<bs.length+1 ∧ flag then 1 else 0)+countAbove gap bs

theorem beyond (bs : List Bool) (gap : Nat) (h : bs.length≤gap) : countAbove gap bs=0 := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    simp only [List.length_cons] at h
    have no : ¬(gap<bs.length+1 ∧ b) := by omega
    simp [countAbove,no,ih (by omega)]

theorem inverse_code (l h : Int) (bs : List Bool) (k : Nat) (room : l+k<h) :
    backwards (orders l h bs) (l+k)=l+k-bs.length-countAbove k bs := by
  induction bs with
  | nil => simp [orders,backwards,countAbove]
  | cons b bs ih =>
    have z : l+k-(bs.length:Int)-(countAbove k bs:Int)<h := by omega
    cases b with
    | false =>
      simp only [orders,Bool.false_eq_true,if_false,List.nil_append,backwards,List.foldr_cons] at *
      simp only [upper,ih,if_pos z]
      simp [countAbove];omega
    | true =>
      simp only [orders,if_true,List.cons_append,List.nil_append,backwards,List.foldr_cons] at *
      simp only [upper,ih,if_pos z]
      by_cases short : k<bs.length+1
      · have low : l+k-(bs.length:Int)-(countAbove k bs:Int)-1<l := by omega
        simp [low,countAbove,short];omega
      · have n:=beyond bs k (by omega)
        have high : ¬l+k-(bs.length:Int)-(countAbove k bs:Int)-1<l := by omega
        simp [high,countAbove,short,n];omega

def gapBit (gap : Nat) : List Bool → Bool
  | [] => false
  | b::bs => if gap=bs.length then b else gapBit gap bs

theorem count_jump (bs : List Bool) (k : Nat) :
    countAbove k bs=countAbove (k+1) bs+(if gapBit k bs then 1 else 0) := by
  induction bs with
  | nil => simp [countAbove,gapBit]
  | cons b bs ih =>
    by_cases same : k=bs.length
    · subst k
      have prev:=beyond bs bs.length (Nat.le_refl _)
      have later:=beyond bs (bs.length+1) (by omega)
      cases b <;> simp [countAbove,gapBit,prev,later]
    · by_cases before : k<bs.length
      · have next : k+1<bs.length+1 := by omega
        have now : k<bs.length+1 := by omega
        cases b <;> simp [countAbove,gapBit,same,before,next,now] <;> omega
      · have a : ¬k<bs.length+1 := by omega
        have b' : ¬k+1<bs.length+1 := by omega
        simp [countAbove,gapBit,same,a,b',ih]

/-- Adjacent inverse queries recover the independently chosen bit at
every gap. This is an information bound for predicting all possible
opening cursors: all bit patterns have distinct inverse functions. For
nonnegative physical openings choose l≥2*bs.length and h>l+bs.length. -/
theorem recover_bit (l h : Int) (bs : List Bool) (k : Nat) (room : l+(k+1:Nat)<h) :
    backwards (orders l h bs) (l+(k+1:Nat))-backwards (orders l h bs) (l+k)
      =1+(if gapBit k bs then (1:Int) else 0) := by
  rw [inverse_code l h bs (k+1) room,inverse_code l h bs k (by omega)]
  have jump:=count_jump bs k
  cases hbit : gapBit k bs <;> simp [hbit] at * <;> omega

#print axioms only_quote_pair
#print axioms two_cells
#print axioms recover_bit
end CoreB.CrossingQuoteCells
