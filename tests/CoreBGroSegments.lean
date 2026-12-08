import Std

namespace CoreB.GroSegments

-- Each successive UDP segment consumes its reported number of remaining bytes.
def splitLengths (bytes : List α) : List Nat → List (List α)
  | [] => []
  | n :: ns => bytes.take n :: splitLengths (bytes.drop n) ns

theorem exactBoundaries (frames : List (List α)) :
    splitLengths frames.flatten (frames.map List.length) = frames := by
  induction frames with
  | nil => rfl
  | cons x xs ih => simp [splitLengths, ih]

theorem validateSegments (frames : List (List α)) (initial : S) (observe : S → List α → S) :
    (splitLengths frames.flatten (frames.map List.length)).foldl observe initial =
    frames.foldl observe initial := by rw [exactBoundaries]

-- Every full stride and a possible short final datagram have the original
-- length vector. Reordered or duplicate frames remain in their observed order.
theorem shortTail (full : List (List α)) (tail : List α) (stride : Nat)
    (uniform : full.map List.length = List.replicate full.length stride) :
    splitLengths (full ++ [tail]).flatten (List.replicate full.length stride ++ [tail.length]) =
    full ++ [tail] := by
  have h := exactBoundaries (full ++ [tail])
  simpa [uniform] using h

#print axioms exactBoundaries
#print axioms shortTail

end CoreB.GroSegments
