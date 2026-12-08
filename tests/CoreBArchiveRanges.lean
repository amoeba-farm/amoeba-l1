import Std

/-! Independent opaque extent writes followed by one persistence barrier.
The execution lower bound assumes each selected write returned successfully
before the barrier was issued, and the storage contract guarantees those bytes
survive the barrier. The model does not certify POSIX or a particular device. -/
namespace CoreB.ArchiveRanges

abbrev Bytes := Nat → UInt8

structure Extent where
  start : Nat
  length : Nat
  data : Bytes

def covers (e : Extent) (offset : Nat) :=
  e.start ≤ offset ∧ offset < e.start + e.length

instance (e : Extent) (offset : Nat) : Decidable (covers e offset) := by
  unfold covers
  infer_instance

def put (file : Bytes) (e : Extent) : Bytes :=
  fun offset => if covers e offset then e.data (offset-e.start) else file offset

def independent (a b : Extent) :=
  ∀ p, covers a p → ¬ covers b p

theorem separated (a b : Extent) (h : a.start+a.length ≤ b.start) :
    independent a b := by
  unfold independent covers
  omega

theorem independent_symmetric (a b : Extent) (h : independent a b) :
    independent b a := fun p hb ha => h p ha hb

theorem identical_readback (file : Bytes) (e : Extent) (i : Nat) (h : i < e.length) :
    put file e (e.start+i) = e.data i := by
  have inside : covers e (e.start+i) := by unfold covers; omega
  have select : e.start + i - e.start = i := by omega
  simp [put, inside, select]

theorem parallel_put (file : Bytes) (a b : Extent) (h : independent a b) :
    put (put file a) b = put (put file b) a := by
  funext p
  by_cases ha : covers a p
  · simp [put, ha, h p ha]
  · by_cases hb : covers b p <;> simp [put, ha, hb]

def execute (file : Bytes) (job : List Extent) := job.foldl put file

theorem disjoint_readback (file : Bytes) (es : List Extent) (e : Extent)
    (h : ∀ x ∈ es, independent e x) (offset : Nat) (he : covers e offset) :
    execute file es offset = file offset := by
  induction es generalizing file with
  | nil => rfl
  | cons head tail ih =>
    unfold execute
    rw [List.foldl_cons]
    have nodiff : ¬ covers head offset := h head (by simp) offset he
    have tail_ok : ∀ x ∈ tail, independent e x := fun x hx => h x (List.mem_cons_of_mem head hx)
    show execute (put file head) tail offset = file offset
    rw [ih _ tail_ok]
    simp [put, nodiff]

/-- An opaque successful group can read each member independently, by exact
offset and extent length. A later generation still needs its own checked ACK. -/
theorem burst_readback (file : Bytes) (first : List Extent) (e : Extent) (later : List Extent)
    (disjoint : ∀ x ∈ later, independent e x) (i : Nat) (hi : i < e.length) :
    execute file (first ++ e :: later) (e.start+i) = e.data i := by
  have inside : covers e (e.start+i) := by unfold covers; omega
  unfold execute
  rw [List.foldl_append, List.foldl_cons]
  show execute (put (execute file first) e) later (e.start+i) = e.data i
  rw [disjoint_readback _ _ _ disjoint _ inside]
  exact identical_readback _ _ _ hi

/-- Sharing a file does not justify overlapping write reservations. -/
example :
    let a : Extent := ⟨0, 2, fun _ => 1⟩
    let b : Extent := ⟨1, 1, fun _ => 2⟩
    put (put (fun _ => 0) a) b 1 ≠ put (put (fun _ => 0) b) a 1 := by decide

end CoreB.ArchiveRanges
