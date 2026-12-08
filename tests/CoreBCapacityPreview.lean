import Std

/-!
Exact validation of a proposed retained/dropped bit per passive order in
engine/capacity_trace.cuh's opening-FIFO regime. Takes and their slot releases
are fixed by that FIFO. A cancel names an earlier range-local order and carries
the result of comparing its side, price and owner. The proposal may be wrong.

Run from tensor/ with Lean 4.19.0: lean tests/CoreBCapacityPreview.lean
-/
namespace CoreB.CapacityPreview

abbrev Live := Nat → Bool

inductive Action
  | add (id : Nat) (keep : Bool)
  | take (released : Nat)
  | cancel (id : Nat) (atPrice owner : Bool)
  deriving DecidableEq

inductive Effect
  | retained | dropped | released (slots : Nat) | absent | otherOwner | removed
  deriving DecidableEq

/-- A matched owner's cancel clears the bit even when it was already clear. -/
def write (id : Nat) : Action → Option Bool
  | .add k keep => if k = id then some keep else none
  | .cancel k true true => if k = id then some false else none
  | _ => none

def after (live : Live) (a : Action) : Live :=
  fun id => (write id a).getD (live id)

/-- Summaries for a single id contain its last write, or none for no write. -/
def lastWrite (id : Nat) : List Action → Option Bool
  | [] => none
  | a :: rest => (lastWrite id rest).or (write id a)

theorem lastWrite_append (id : Nat) (xs ys : List Action) :
    lastWrite id (xs ++ ys) = (lastWrite id ys).or (lastWrite id xs) := by
  induction xs with
  | nil => simp only [List.nil_append, lastWrite]; cases lastWrite id ys <;> rfl
  | cons a xs ih =>
    simp only [List.cons_append, lastWrite, ih]
    cases lastWrite id ys <;> rfl

/-- A cancel can look up its opening bit independently of free-slot replay.
For a unique producer this is its proposed bit until a matching owner cancel. -/
theorem predecessor_exact (id : Nat) (live : Live) (xs : List Action) :
    (xs.foldl after live) id = (lastWrite id xs).getD (live id) := by
  induction xs generalizing live with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.foldl_cons, ih, lastWrite, after]
    cases lastWrite id xs <;> rfl

def effect (live : Live) : Action → Effect
  | .add _ keep => if keep then .retained else .dropped
  | .take n => .released n
  | .cancel id atPrice owner =>
    if atPrice && live id then (if owner then .removed else .otherOwner) else .absent

def change : Effect → Int
  | .retained => -1
  | .released n => n
  | .removed => 1
  | _ => 0

def predict (live : Live) : List Action → List Effect
  | [] => []
  | a :: rest => effect live a :: predict (after live a) rest

/-- The ordered allocator decides retention using its actual opening count. -/
def choose (free : Int) : Action → Action
  | .add id _ => .add id (decide (0 < free))
  | a => a

def ordered (free : Int) (live : Live) : List Action → List Effect
  | [] => []
  | a :: rest =>
    let actual := choose free a
    let e := effect live actual
    e :: ordered (free + change e) (after live actual) rest

structure Interval where
  delta : Int
  low : Int
  high : Option Int
  deriving DecidableEq

def under (x : Int) : Option Int → Prop
  | none => True
  | some h => x ≤ h

def Interval.accepts (s : Interval) (opening : Int) : Prop :=
  s.low ≤ opening ∧ under opening s.high

def tighter : Option Int → Option Int → Option Int
  | some a, some b => some (min a b)
  | none, b => b
  | a, none => a

def join (l r : Interval) : Interval :=
  ⟨l.delta + r.delta, max l.low (r.low - l.delta),
    tighter l.high (r.high.map (fun h => h - l.delta))⟩

/-- Both inequalities refer to the opening free count of the left range. -/
theorem join_exact (l r : Interval) (f : Int) :
    (join l r).accepts f ↔ l.accepts f ∧ r.accepts (f + l.delta) := by
  rcases l with ⟨d, low, high⟩
  rcases r with ⟨d', low', high'⟩
  cases high <;> cases high' <;> simp [join, Interval.accepts, tighter, under] <;> omega

theorem join_assoc (a b c : Interval) : join (join a b) c = join a (join b c) := by
  rcases a with ⟨da, la, ha⟩
  rcases b with ⟨db, lb, hb⟩
  rcases c with ⟨dc, lc, hc⟩
  cases ha <;> cases hb <;> cases hc <;>
    simp [join, tighter, Int.add_assoc] <;> omega

def one (e : Effect) : Interval :=
  ⟨change e, if e = .retained then 1 else 0, if e = .dropped then some 0 else none⟩

def summarize : List Effect → Interval
  | [] => ⟨0, 0, none⟩
  | e :: es => join (one e) (summarize es)

private theorem agrees (f : Int) (live : Live) (a : Action) (hf : 0 ≤ f) :
    effect live (choose f a) = effect live a ↔ (one (effect live a)).accepts f := by
  cases a with
  | add id keep =>
    cases keep <;> by_cases h : 0 < f <;>
      simp [choose, effect, one, Interval.accepts, under, h] <;> omega
  | take n => simp [choose, effect, one, Interval.accepts, under, hf]
  | cancel id atPrice owner =>
    cases atPrice <;> cases owner <;> cases h : live id <;>
      simp [choose, effect, one, Interval.accepts, under, h, hf]

private theorem action_agrees (f : Int) (live : Live) (a : Action)
    (h : effect live (choose f a) = effect live a) : choose f a = a := by
  cases a with
  | add id keep =>
    cases keep <;> by_cases hpos : 0 < f <;> simp_all [choose, effect]
  | take => rfl
  | cancel => rfl

private theorem enough (e : Effect) (f : Int) (h : (one e).accepts f) : 0 ≤ f + change e := by
  cases e <;> simp_all [one, Interval.accepts, under, change] <;> omega

/-- Accepting the single interval is necessary and sufficient for every
proposed outcome, including capacity drops, wrong owners and repeated cancels.
There is no restriction on how many tile boundaries a cancel crosses. -/
theorem exact_range (f : Int) (live : Live) (xs : List Action) (hf : 0 ≤ f) :
    ordered f live xs = predict live xs ↔ (summarize (predict live xs)).accepts f := by
  induction xs generalizing f live with
  | nil => simp [ordered, predict, summarize, Interval.accepts, under, hf]
  | cons a xs ih =>
    simp only [ordered, predict, List.cons.injEq, summarize, join_exact]
    constructor
    · rintro ⟨he, tail⟩
      have ha := (agrees _ _ _ hf).mp he
      rw [action_agrees _ _ _ he] at tail
      exact ⟨ha, (ih _ _ (enough _ _ ha)).mp tail⟩
    · rintro ⟨ha, tail⟩
      have he := (agrees _ _ _ hf).mpr ha
      exact ⟨he, by rw [action_agrees _ _ _ he]; exact (ih _ _ (enough _ _ ha)).mpr tail⟩

private theorem low_nonneg (es : List Effect) : 0 ≤ (summarize es).low := by
  cases es with
  | nil => decide
  | cons e rest =>
    cases e <;> simp [summarize, join, one] <;> omega

theorem summarize_append (xs ys : List Effect) :
    summarize (xs ++ ys) = join (summarize xs) (summarize ys) := by
  induction xs with
  | nil =>
    have hn := low_nonneg ys
    simp only [List.nil_append, summarize, join, Int.zero_add, Int.sub_zero,
      Int.max_eq_right hn, tighter]
    cases summarize ys with
    | mk d l h => cases h <;> rfl
  | cons x xs ih => simp only [List.cons_append, summarize, ih, join_assoc]

private theorem predict_append (live : Live) (xs ys : List Action) :
    predict live (xs ++ ys) = predict live xs ++ predict (xs.foldl after live) ys := by
  induction xs generalizing live with
  | nil => rfl
  | cons x xs ih => simp [predict, ih]

/-- Independent tiles can gather their incoming live bits by id from candidate
actions. Their interval summaries compose before the opening free count arrives. -/
theorem split_range (f : Int) (live : Live) (xs ys : List Action) (hf : 0 ≤ f) :
    let left := predict live xs
    let right := predict (fun id => (lastWrite id xs).getD (live id)) ys
    ordered f live (xs ++ ys) = left ++ right ↔
      (join (summarize left) (summarize right)).accepts f := by
  dsimp only
  have hl : xs.foldl after live = fun id => (lastWrite id xs).getD (live id) :=
    funext (fun id => predecessor_exact id live xs)
  simpa only [predict_append, hl, summarize_append] using exact_range f live (xs ++ ys) hf

/-- With every passive order predicted retained, the feasible interval has no
upper bound. This case needs only the minimum opening count. -/
theorem all_retained (es : List Effect) (h : .dropped ∉ es) (f : Int) :
    (summarize es).accepts f ↔ (summarize es).low ≤ f := by
  have noUpper : (summarize es).high = none := by
    induction es with
    | nil => rfl
    | cons e es ih =>
      have he : e ≠ .dropped := by intro he; exact h (by simp [he])
      have ht : .dropped ∉ es := by intro ht; exact h (by simp [ht])
      simp [summarize, join, one, he, ih ht, tighter]
  simp [Interval.accepts, noUpper, under]

/-- One predicted capacity drop fixes the only possible opening count. -/
theorem drop_pins_opening (before rest : List Effect) (f g : Int)
    (hf : (summarize (before ++ .dropped :: rest)).accepts f)
    (hg : (summarize (before ++ .dropped :: rest)).accepts g) : f = g := by
  simp only [summarize_append, summarize, join_exact] at hf hg
  have ef := hf.2.1
  have eg := hg.2.1
  simp only [one, Interval.accepts, under, reduceCtorEq, if_false, if_true] at ef eg
  omega

end CoreB.CapacityPreview
