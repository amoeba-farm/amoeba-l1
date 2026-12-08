import Std
import Std.Tactic.BVDecide

namespace CoreBDirectPackedOwner

-- When offset is nonzero, the vector path reads five aligned words.
-- The guard leaves their complete extent inside the retained byte span.
theorem valid_aligned_load (first sector ending offset : Nat)
    (interior : first + 3 ≤ sector) (complete : sector + 16 + 3 ≤ ending)
    (positive : 0 < offset) (word : offset < 4) :
    first ≤ sector - offset ∧ sector - offset + 20 ≤ ending := by omega

theorem valid_aligned_sector (first sector ending : Nat)
    (interior : first + 3 ≤ sector) (complete : sector + 16 + 3 ≤ ending) :
    first ≤ sector ∧ sector + 16 ≤ ending := by omega

-- The initial mixed sector starts sector byte 96. Each writer owns a disjoint
-- interval, and together they cover every byte of the UDP packet.
theorem exact_header_payload_split (offset ending : Nat) (inside : offset < ending) :
    (offset < 98 ∧ ¬ (98 ≤ offset ∧ offset < ending)) ∨
    (98 ≤ offset ∧ offset < ending ∧ ¬ offset < 98) := by omega

def joinedWord (shift : Nat) (low high : BitVec 32) : BitVec 32 :=
  (low >>> shift) ||| (high <<< (32 - shift))

-- Little endian halves of the two adjacent aligned loads, cut through
-- each of the only three possible unaligned byte offsets.
example (low high : BitVec 32) : joinedWord 8 low high =
    BitVec.extractLsb' 8 32 (high ++ low) := by unfold joinedWord; bv_decide
example (low high : BitVec 32) : joinedWord 16 low high =
    BitVec.extractLsb' 16 32 (high ++ low) := by unfold joinedWord; bv_decide
example (low high : BitVec 32) : joinedWord 24 low high =
    BitVec.extractLsb' 24 32 (high ++ low) := by unfold joinedWord; bv_decide

#print axioms valid_aligned_load
#print axioms exact_header_payload_split
end CoreBDirectPackedOwner
