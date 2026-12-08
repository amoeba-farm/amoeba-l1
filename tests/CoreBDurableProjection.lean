import Std

namespace CoreBDurableProjection

variable {Byte : Type}

def restore (literal : Nat → Byte) (projection : Nat → Option Nat)
    (stored : Nat → Byte) (i : Nat) : Byte :=
  match projection i with
  | none => literal i
  | some slot => stored slot

theorem exact_readback
    (original literal stored : Nat → Byte) (projection : Nat → Option Nat)
    (omitted : ∀ i, projection i = none → original i = literal i)
    (retained : ∀ i j, projection i = some j → original i = stored j) :
    restore literal projection stored = original := by
  funext i
  cases point : projection i with
  | none => simpa [restore, point] using (omitted i point).symm
  | some j => simpa [restore, point] using (retained i j point).symm

theorem tiles_independently_recover
    (literal stored : Nat → Byte) (projection : Nat → Option Nat)
    (first width rank : Nat) (before : rank < width) :
    (List.range width |>.map (fun i => restore literal projection stored (first+i)))[rank]? =
      some (restore literal projection stored (first+rank)) := by
  simp [List.getElem?_map, List.getElem?_range, before]

theorem retained_writes_disjoint
    (projection : Nat → Option Nat)
    (injection : ∀ i j k, projection i = some k → projection j = some k → i = j)
    {i j k l : Nat} (different : i ≠ j)
    (left : projection i = some k) (right : projection j = some l) : k ≠ l := by
  intro equalSlot
  subst l
  exact different (injection i j k left right)

-- The six retained intervals in body_pack::position, restricted to one
-- 238-byte signed record.
def retainedField (field : Nat) : Option Nat :=
  if 174 ≤ field ∧ field < 238 then some (field - 124)
  else if 132 ≤ field ∧ field < 148 then some (field - 98)
  else if 116 ≤ field ∧ field < 128 then some (field - 94)
  else if 109 ≤ field ∧ field < 111 then some (field - 89)
  else if 84 ≤ field ∧ field < 100 then some (field - 80)
  else if 76 ≤ field ∧ field < 80 then some (field - 76)
  else none

theorem retained_field_bound {field slot : Nat}
    (kept : retainedField field = some slot) : slot < 114 := by
  unfold retainedField at kept
  split at kept <;> first | (injection kept with h; omega) | skip
  split at kept <;> first | (injection kept with h; omega) | skip
  split at kept <;> first | (injection kept with h; omega) | skip
  split at kept <;> first | (injection kept with h; omega) | skip
  split at kept <;> first | (injection kept with h; omega) | skip
  split at kept <;> first | (injection kept with h; omega) | contradiction

theorem retained_field_piece {field slot : Nat} (kept : retainedField field = some slot) :
    (174 ≤ field ∧ field < 238 ∧ slot + 124 = field) ∨
    (132 ≤ field ∧ field < 148 ∧ slot + 98 = field) ∨
    (116 ≤ field ∧ field < 128 ∧ slot + 94 = field) ∨
    (109 ≤ field ∧ field < 111 ∧ slot + 89 = field) ∨
    (84 ≤ field ∧ field < 100 ∧ slot + 80 = field) ∨
    (76 ≤ field ∧ field < 80 ∧ slot + 76 = field) := by
  unfold retainedField at kept
  split at kept
  · left; injection kept with e; omega
  · right; split at kept
    · left; injection kept with e; omega
    · right; split at kept
      · left; injection kept with e; omega
      · right; split at kept
        · left; injection kept with e; omega
        · right; split at kept
          · left; injection kept with e; omega
          · right; split at kept
            · injection kept with e; omega
            · contradiction

theorem retained_field_unique {left right slot : Nat}
    (a : retainedField left = some slot) (b : retainedField right = some slot) : left = right := by
  rcases retained_field_piece a with ⟨al,ah,ae⟩ | ⟨al,ah,ae⟩ | ⟨al,ah,ae⟩ |
     ⟨al,ah,ae⟩ | ⟨al,ah,ae⟩ | ⟨al,ah,ae⟩ <;>
   rcases retained_field_piece b with ⟨bl,bh,be⟩ | ⟨bl,bh,be⟩ | ⟨bl,bh,be⟩ |
     ⟨bl,bh,be⟩ | ⟨bl,bh,be⟩ | ⟨bl,bh,be⟩ <;> omega

theorem retained_record_slot_unique {lRow rRow lField rField lSlot rSlot : Nat}
    (left : retainedField lField = some lSlot) (right : retainedField rField = some rSlot)
    (sameSlot : 114*lRow+lSlot = 114*rRow+rSlot) :
    lRow = rRow ∧ lField = rField := by
  have lBound := retained_field_bound left
  have rBound := retained_field_bound right
  have rows : lRow = rRow := by omega
  have slots : lSlot = rSlot := by omega
  subst rSlot
  exact ⟨rows, retained_field_unique left right⟩

#print axioms exact_readback
#print axioms tiles_independently_recover
#print axioms retained_writes_disjoint
#print axioms retained_record_slot_unique

def restoreBody (head : Nat) (table literal cache : Nat → Byte) (i : Nat) : Byte :=
  if i < head then table i
  else
    let offset := i - head
    match retainedField (offset % 238) with
    | none => literal (offset % 238)
    | some kept => cache (offset / 238 * 114 + kept)

def RowExact (native literal cache : Nat → Byte) (head row : Nat) : Prop :=
  ∀ field, field < 238 →
    native (head + row * 238 + field) =
      match retainedField field with
      | none => literal field
      | some kept => cache (row * 114 + kept)

-- The transport pair may begin and end in different native rows. Once
-- the canonical table and every intersecting row agree, each reconstructed
-- byte is identical to the ordinary fixed-layout pair.
theorem exact_slice (head first stop : Nat) (native table literal cache : Nat → Byte)
    (header : ∀ i, i < head → native i = table i)
    (projected : ∀ row, (max head first - head) / 238 ≤ row →
      row ≤ (stop - 1 - head) / 238 → RowExact native literal cache head row) :
    ∀ i, first ≤ i → i < stop → restoreBody head table literal cache i = native i := by
  intro i lo hi
  by_cases before : i < head
  · simpa [restoreBody, before] using (header i before).symm
  have lower : (max head first - head) / 238 ≤ (i - head) / 238 := by omega
  have upper : (i - head) / 238 ≤ (stop - 1 - head) / 238 := by omega
  have pos : head + ((i - head) / 238) * 238 + (i - head) % 238 = i := by omega
  have exactByte := projected ((i - head) / 238) lower upper ((i - head) % 238) (by omega)
  rw [pos] at exactByte
  simpa [restoreBody, before] using exactByte.symm

-- The byte plans for operation and side straddle two native halfwords.
-- They occupy two distinct packed bytes and preserve the adjacent literals.
example : (List.range 4).map (fun i => retainedField (108 + i)) =
    [none, some 20, some 21, none] := by decide


#print axioms exact_slice

end CoreBDurableProjection
