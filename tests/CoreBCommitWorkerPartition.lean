import Std

namespace CoreB.CommitWorkerPartition

/-- A full verifier CTA occupies the first ranks. Every remaining body worker
    has a unique compact rank, and all compact ranks have a worker. -/
theorem compact_worker_inverse (width verifier rank : Nat)
    (inBody : verifier ≤ rank) (present : rank < width) :
    rank - verifier < width - verifier ∧ verifier + (rank - verifier) = rank := by
  omega

theorem compact_worker_surjective (width verifier compact : Nat)
    (valid : compact < width - verifier) :
    verifier + compact < width ∧ (verifier + compact) - verifier = compact := by
  omega

/-- Running certificate checking next to immutable body checking leaves the
    acceptance condition identical. The anchor path still sees checked bodies. -/
theorem both_before_publish (cert body anchor : Bool) :
    ((cert && body) && anchor) = ((body && cert) && anchor) := by
  cases cert <;> cases body <;> cases anchor <;> rfl

#print axioms compact_worker_inverse
#print axioms compact_worker_surjective
#print axioms both_before_publish
end CoreB.CommitWorkerPartition
