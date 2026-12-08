import Std

/-! A body-only bound for the liquidity consumed by a sequence of signed limit
orders and cancels. It requires neither the maker identities nor their remaining
quantities. Exact matching, admission and wire-width checks remain separate.
All endpoint changes below are in ticks before multiplying by the positive
market scale. -/
namespace CoreB.CollateralHeadroom

structure Endpoints where
  low : Int
  high : Int

def Endpoints.add (a b : Endpoints) : Endpoints := ⟨a.low+b.low,a.high+b.high⟩
def Endpoints.solvent (e : Endpoints) : Prop := 0 ≤ e.low ∧ 0 ≤ e.high

structure Change where
  position : Int
  cash : Int
  bidCost : Int
  askLots : Int
  askCost : Int

def Change.endpoints (e : Change) : Endpoints :=
  ⟨e.cash-e.bidCost, e.cash-1023*(e.askLots-e.position)+e.askCost⟩

def activeBuy (q value rest limit : Int) : Change :=
  ⟨q, -value, limit*rest, 0, 0⟩

def activeSell (q value rest limit : Int) : Change :=
  ⟨-q, value, 0, rest, limit*rest⟩

def retireBid (_q value : Int) : Change := ⟨0, 0, -value, 0, 0⟩
def retireAsk (q value : Int) : Change := ⟨0, 0, 0, -q, -value⟩

def filledBid (q value : Int) : Change := ⟨q, -value, -value, 0, 0⟩
def filledAsk (q value : Int) : Change := ⟨-q, value, 0, -q, -value⟩

theorem filled_bid_neutral_low (q value : Int) :
    (filledBid q value).endpoints.low = 0 := by simp [filledBid,Change.endpoints]

theorem filled_ask_neutral_high (q value : Int) :
    (filledAsk q value).endpoints.high = 0 := by
  simp [filledAsk,Change.endpoints]; omega

theorem passive_bid_safe (q value : Int) (upper : value ≤ 1023*q) :
    (filledBid q value).endpoints.solvent := by
  simp [filledBid,Change.endpoints,Endpoints.solvent]; omega

theorem passive_ask_safe (q value : Int) (lower : 0 ≤ value) :
    (filledAsk q value).endpoints.solvent := by
  simp [filledAsk,Change.endpoints,Endpoints.solvent]; omega

theorem retire_bid_safe (q value : Int) (lower : 0 ≤ value) :
    (retireBid q value).endpoints.solvent := by
  simp [retireBid,Change.endpoints,Endpoints.solvent]; omega

theorem retire_ask_safe (q value : Int) (upper : value ≤ 1023*q) :
    (retireAsk q value).endpoints.solvent := by
  simp [retireAsk,Change.endpoints,Endpoints.solvent]; omega

/-- This also permits self fills. Count the external size and resting remainder;
a self fill retires the opposite order and adds a solvent change above. -/
theorem buy_debit (q value rest limit qty : Int)
    (limitLow : 0 ≤ limit) (limitHigh : limit ≤ 1023) (size : 0 ≤ q)
    (price : value ≤ limit*q) (conserved : q+rest ≤ qty) :
    -(limit*qty) ≤ (activeBuy q value rest limit).endpoints.low ∧
       0 ≤ (activeBuy q value rest limit).endpoints.high := by
  have budget := Int.mul_le_mul_of_nonneg_left conserved limitLow
  rw [Int.mul_add] at budget
  have cap := Int.mul_le_mul_of_nonneg_right limitHigh size
  simp [activeBuy,Change.endpoints]
  omega

theorem sell_debit (q value rest limit qty : Int)
    (limitLow : 0 ≤ limit) (limitHigh : limit ≤ 1023) (size : 0 ≤ q)
    (price : limit*q ≤ value) (conserved : q+rest ≤ qty) :
    0 ≤ (activeSell q value rest limit).endpoints.low ∧
       -((1023-limit)*qty) ≤ (activeSell q value rest limit).endpoints.high := by
  have budget := Int.mul_le_mul_of_nonneg_left conserved (show 0 ≤ 1023-limit by omega)
  rw [Int.mul_add] at budget
  simp only [Int.sub_mul,activeSell,Change.endpoints] at *
  have lower := Int.mul_nonneg limitLow size
  constructor <;> omega

def covers (debit actual : Endpoints) : Prop :=
  -debit.low ≤ actual.low ∧ -debit.high ≤ actual.high

theorem covers_add (a b x y : Endpoints)
    (hx : covers a x) (hy : covers b y) : covers (a.add b) (x.add y) := by
  simp [covers, Endpoints.add] at *
  omega

theorem covers_scale (scale : Int) (debit actual : Endpoints)
    (positive : 0 ≤ scale) (bound : covers debit actual) :
    covers ⟨scale*debit.low,scale*debit.high⟩ ⟨scale*actual.low,scale*actual.high⟩ := by
  rcases bound with ⟨lo,hi⟩
  exact ⟨by simpa [Int.mul_neg] using Int.mul_le_mul_of_nonneg_left lo positive,
         by simpa [Int.mul_neg] using Int.mul_le_mul_of_nonneg_left hi positive⟩

def summed : List Endpoints → Endpoints
  | [] => ⟨0,0⟩
  | e::es => e.add (summed es)

theorem summed_add (a b : List Endpoints) : summed (a++b) = (summed a).add (summed b) := by
  induction a with
  | nil => simp [summed, Endpoints.add]
  | cons x xs ih =>
    simp [summed,ih,Endpoints.add,Int.add_assoc]

/-- Give every same-wallet event a nonnegative cap, with zero caps for passive
fills and cancels. A full-body cap also covers every arbitrarily chosen prefix. -/
theorem solvent_prefix (pairs : List (Endpoints × Endpoints)) (opening : Endpoints)
    (nonnegative : ∀ p ∈ pairs, p.1.solvent)
    (step : ∀ p ∈ pairs, covers p.1 p.2)
    (enough : (summed (pairs.map Prod.fst)).low ≤ opening.low ∧
              (summed (pairs.map Prod.fst)).high ≤ opening.high) :
    ∀ n, (opening.add (summed ((pairs.take n).map Prod.snd))).solvent := by
  induction pairs generalizing opening with
  | nil =>
    simpa [summed,Endpoints.add,Endpoints.solvent] using enough
  | cons p ps ih =>
    intro n
    have hp := nonnegative p (by simp)
    have hq := step p (by simp)
    have tailnon : ∀ x ∈ ps, x.1.solvent := fun x h => nonnegative x (by simp [h])
    have tailstep : ∀ x ∈ ps, covers x.1 x.2 := fun x h => step x (by simp [h])
    have sum_nonneg : (summed (ps.map Prod.fst)).solvent := by
      clear ih enough hq hp tailstep step nonnegative opening p n
      induction ps with
      | nil => simp [summed,Endpoints.solvent]
      | cons q qs ih =>
        have h1 := tailnon q (by simp)
        have h2 := ih (fun x h => tailnon x (by simp [h]))
        simp [summed,Endpoints.solvent,Endpoints.add] at *
        omega
    cases n with
    | zero =>
      simp [summed,Endpoints.solvent,Endpoints.add] at *
      omega
    | succ n =>
      have e : (summed (ps.map Prod.fst)).low ≤ (opening.add p.2).low ∧
          (summed (ps.map Prod.fst)).high ≤ (opening.add p.2).high := by
        simp [summed,Endpoints.add,covers] at enough hq ⊢
        omega
      have h := ih (opening.add p.2) tailnon tailstep e n
      simpa [summed,Endpoints.add,Endpoints.solvent,Int.add_assoc] using h

#print axioms buy_debit
#print axioms sell_debit
#print axioms covers_scale
#print axioms solvent_prefix

end CoreB.CollateralHeadroom
