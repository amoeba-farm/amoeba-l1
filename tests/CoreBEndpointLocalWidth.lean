import Std

namespace LocalWidth

/-- In one prefix, the only positive room postings are opposite-side taker fills,
non-self maker fills of previously resting opposite lots, and same-side cancellations.
The two conservation equations account for both opening and later resting orders. -/
theorem growth (initial maxPrice sameOpen oppOpen sameQ oppQ sameRest oppRest : Nat)
    (liveSame liveOpp fillsSame fillsOpp cancelSame cancelOpp makerCred takerOpp : Nat)
    (roomNow : Nat)
    (sameBalance : sameOpen + sameRest = liveSame + fillsSame + cancelSame)
    (oppBalance : oppOpen + oppRest = liveOpp + fillsOpp + cancelOpp)
    (sr : sameRest ≤ sameQ) (orr : oppRest ≤ oppQ) (mr : makerCred ≤ fillsOpp) (tr : takerOpp ≤ oppQ)
    (post : roomNow ≤ initial + maxPrice * (makerCred + takerOpp + cancelSame)) :
    roomNow ≤ initial + maxPrice * (2*(sameQ+oppQ) + sameOpen + oppOpen) := by
  have q : makerCred + takerOpp + cancelSame ≤ 2*(sameQ+oppQ) + sameOpen + oppOpen := by omega
  exact Nat.le_trans post (Nat.add_le_add_left (Nat.mul_le_mul_left maxPrice q) initial)

/-- Upper lots increase only from rests on this account, and every decrement is nonnegative. -/
theorem upper (opening rested removed ownQ boundNow : Nat) (rest : rested ≤ ownQ)
    (balance : boundNow + removed = opening + rested) : boundNow ≤ opening + ownQ := by omega

end LocalWidth
