import Std

namespace CoreB.WalDeliveryOrder
structure Token where
  sequence : Nat
  footer : List UInt8
  deriving DecidableEq

structure Pending where
  stable : Nat
  expected : Token
  wantsBody : Bool
  bodyReady : Bool
  receipt : Option Token
  deriving DecidableEq

def offerBody (p : Pending) := {p with bodyReady := true}
def publishFooter (p : Pending) (t : Token) :=
  if t = p.expected ∧ t.sequence = p.stable+1 then {p with receipt:=some t} else p

def releasable (p : Pending) : Bool :=
  p.receipt == some p.expected && p.expected.sequence == p.stable+1 && (!p.wantsBody || p.bodyReady)

theorem completionAndBodyCommute (p : Pending) (t : Token) :
    offerBody (publishFooter p t) = publishFooter (offerBody p) t := by
  unfold publishFooter offerBody
  split <;> rename_i h
  · simp [h]
  · simp [h]

theorem staleStaysOut (p : Pending) (t : Token) (bad : t ≠ p.expected ∨ t.sequence ≠ p.stable+1) :
    publishFooter p t = p := by
  unfold publishFooter
  split
  · rename_i h; rcases bad with a|b; exact False.elim (a h.1);exact False.elim (b h.2)
  · rfl

theorem releaseNeedsBoth (p : Pending) (ok : releasable p = true) :
    p.receipt = some p.expected ∧ p.expected.sequence = p.stable+1 ∧
    (p.wantsBody = false ∨ p.bodyReady = true) := by
  simpa [releasable,and_assoc] using ok

/-- A storage worker which got the footer first cannot advance a held PREPARE.
 After the exact body arrives it may publish exactly the next stable sequence. -/
theorem earlyToken (p : Pending) (next : p.expected.sequence=p.stable+1)
    (prepare : p.wantsBody=true) (notYet : p.bodyReady=false) :
    releasable (publishFooter p p.expected)=false ∧
    releasable (offerBody (publishFooter p p.expected))=true := by
  simp [releasable,publishFooter,offerBody,next,prepare,notYet]

#print axioms completionAndBodyCommute
#print axioms releaseNeedsBoth
end CoreB.WalDeliveryOrder
