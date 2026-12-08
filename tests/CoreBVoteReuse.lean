namespace CoreBVoteReuse

/-- The verifier domain is fixed to term votes. The rest of its input is explicit. -/
structure Vote where
  genesis : Nat
  grant : Nat
  market : Nat
  signer : Nat
  phase : Nat
  term : Nat
  tipPosition : Nat
  tipDigest : Nat
  publicKey : Nat
  signature : Nat
  deriving DecidableEq

structure Approval (verify : Vote → Bool) where
  vote : Vote
  accepted : verify vote = true

/-- A stale approval performs the ordinary check. A hit is bound to the full vote. -/
def withApproval (verify : Vote → Bool) (cached : Option (Approval verify)) (vote : Vote) : Bool :=
  match cached with
  | none => verify vote
  | some approval => if approval.vote = vote then true else verify vote

theorem withApproval_eq (verify : Vote → Bool) (cached : Option (Approval verify)) (vote : Vote) :
    withApproval verify cached vote = verify vote := by
  cases cached with
  | none => rfl
  | some approval =>
    by_cases same : approval.vote = vote
    · simp [withApproval, same, ← approval.accepted]
    · simp [withApproval, same]

/-- Independent certificate workers can mix hits and misses before reducing quorum weight. -/
theorem weighted_eq (verify : Vote → Bool) (pick : Vote → Option (Approval verify))
    (votes : List Vote) (weight : Vote → Nat) :
    (votes.map fun vote => if withApproval verify (pick vote) vote then weight vote else 0).sum =
      (votes.map fun vote => if verify vote then weight vote else 0).sum := by
  simp only [withApproval_eq]

#print axioms weighted_eq
end CoreBVoteReuse
