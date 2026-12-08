import Std

/-! Workers may produce candidate signature bytes for a frozen journal intent.
Only the owner can publish an already authorized vote. Exact journal
sequence and digest, body readiness, and the complete vote domain are
distinct dependencies. Ed25519 agreement between the two implementations
and the atomic slot handoff are tested separately. -/
namespace CoreB.DeferredVotes

structure Vote where
  chain : Nat
  term : Nat
  market : Nat
  signer : Nat
  phase : Nat
  exactAnchor : Nat
  deriving DecidableEq

structure Token where
  sequence : Nat
  recordHash : Nat
  deriving DecidableEq

structure Request where
  token : Token
  vote : Vote
  deriving DecidableEq

structure Cached (Signature : Type) where
  request : Request
  signature : Signature

def exact (sign : Vote → S) (cache : Option (Cached S)) : Prop :=
  ∀ c, cache = some c → c.signature = sign c.request.vote

def candidate (sign : Vote → S) (cache : Option (Cached S)) (request : Request) : S :=
  match cache with
  | some c => if c.request = request then c.signature else sign request.vote
  | none => sign request.vote

def emit (sign : Vote → S) (cache : Option (Cached S))
    (pending : Request) (received : Token) (bodyDurable : Bool) : Option (Vote × S) :=
  if received = pending.token ∧ bodyDurable = true then
    some (pending.vote, candidate sign cache pending)
  else none

theorem cache_exact (sign : Vote → S) (cache : Option (Cached S)) (pending : Request)
    (sound : exact sign cache) :
    candidate sign cache pending = sign pending.vote := by
  cases cache with
  | none => rfl
  | some c =>
    by_cases same : c.request = pending
    · have signed := sound c rfl
      simp only [candidate, same, if_pos, signed]
    · simp [candidate, same]

theorem overlap_exact (sign : Vote → S) (cache : Option (Cached S))
    (pending : Request) (received : Token) (bodyDurable : Bool)
    (sound : exact sign cache) :
    emit sign cache pending received bodyDurable =
    emit sign none pending received bodyDurable := by
  unfold emit
  rw [cache_exact sign cache pending sound]
  rfl

theorem early_worker_cannot_publish (sign : Vote → S) (cache : Option (Cached S))
    (pending : Request) (received : Token) (bodyDurable : Bool)
    (waiting : received ≠ pending.token ∨ bodyDurable = false) :
    emit sign cache pending received bodyDurable = none := by
  rcases waiting with bad | early
  · simp [emit, bad]
  · simp [emit, early]

/-- Same tip alone may alias a different signed phase. The exact vote
still identifies scope, phase, signer, and anchor. -/
def prepared : Vote := ⟨1,7,2,3,1,45⟩
def committed : Vote := ⟨1,7,2,3,2,45⟩
example : prepared.exactAnchor = committed.exactAnchor ∧ prepared ≠ committed :=
  by decide

#print axioms cache_exact
#print axioms overlap_exact
#print axioms early_worker_cannot_publish
end CoreB.DeferredVotes
