/- The private state machine prepares signatures ahead of the journal and body gates.
   The canonical owner checks the entire vote identity before selecting that signature. -/
namespace CoreBVotePresign

inductive Gate where
  | idle | publishing | ready | working | signed
  deriving DecidableEq, Repr

def beginPublish : Gate → Gate
  | .idle | .ready | .signed => .publishing
  | other => other

def releaseTicket : Gate → Gate
  | .publishing => .ready
  | other => other

def claimWork : Gate → Gate
  | .ready => .working
  | other => other

def releaseSignature : Gate → Gate
  | .working => .signed
  | other => other

def observedSignature : Gate → Bool
  | .signed => true
  | _ => false

theorem cannotOverwriteDuringSigning :
    beginPublish .working = .working := rfl

theorem cannotSignDuringPublication :
    claimWork .publishing = .publishing := rfl

theorem notReadableWhileMutating :
    observedSignature .working = false ∧
    observedSignature .publishing = false := by decide

theorem signatureReadableAfterRelease :
    observedSignature (releaseSignature (claimWork (releaseTicket (beginPublish .idle)))) = true := rfl

structure Identity where
  sequence : Nat
  phase : Nat
  anchor : List UInt8
  publicKey : List UInt8
  transcript : List UInt8
  deriving DecidableEq

def choice {Signature : Type} (signer : Identity → Signature)
    (authorized cache : Identity) (gate : Gate) : Signature :=
  if observedSignature gate && decide (cache = authorized) then signer cache else signer authorized

theorem identicalAuthorizedOutput {Signature : Type} (signer : Identity → Signature)
    (authorized cache : Identity) (gate : Gate) :
    choice signer authorized cache gate = signer authorized := by
  by_cases h : cache = authorized
  · subst cache
    unfold choice
    split <;> rfl
  · simp [choice, h]

def emit {Signature : Type} (signer : Identity → Signature)
    (authorized cache : Identity) (gate : Gate) (walAndBodyAccepted : Bool) : Option Signature :=
  if walAndBodyAccepted then some (choice signer authorized cache gate) else none

theorem noReleaseWithoutAck {Signature : Type} (signer : Identity → Signature)
    (authorized cache : Identity) (gate : Gate) :
    emit signer authorized cache gate false = none := rfl

theorem releasedResultEquivalent {Signature : Type} (signer : Identity → Signature)
    (authorized cache : Identity) (gate : Gate) :
    emit signer authorized cache gate true = some (signer authorized) := by
  simpa [emit] using congrArg some (identicalAuthorizedOutput signer authorized cache gate)

end CoreBVotePresign
