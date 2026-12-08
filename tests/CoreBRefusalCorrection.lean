/- A signed trade first authenticates, then attempts a state-dependent nonce
   and market transition. Replayed requests may return a previous receipt.
   This model keeps the entire state and reply abstract so the result covers
   every following fill and balance, as well as the refused row's reply. -/
namespace CoreBRefusalCorrection

inductive Decision (State Reply : Type) where
  | accepted (next : State) (reply : Reply)
  | refused (reply : Reply)

structure Event (State Reply : Type) where
  valid : Bool
  attempt : State → Decision State Reply

variable {State Reply : Type}

def next (s : State) : Decision State Reply → State
  | .accepted t _ => t
  | .refused _ => s

def answer : Decision State Reply → Reply
  | .accepted _ r => r
  | .refused r => r

def execute (bad : Reply) : List (Event State Reply) → State → State × List Reply
  | [], s => (s, [])
  | e :: es, s =>
    let d := if e.valid then e.attempt s else .refused bad
    let tail := execute bad es (next s d)
    (tail.1, answer d :: tail.2)

def speculate : List (Event State Reply) → State → State × List (Bool × Decision State Reply)
  | [], s => (s, [])
  | e :: es, s =>
    let d := e.attempt s
    let tail := speculate es (next s d)
    (tail.1, (e.valid, d) :: tail.2)

def correct (bad : Reply) : List (Bool × Decision State Reply) → Option (List Reply)
  | [] => some []
  | (true, d) :: ds => (correct bad ds).map (answer d :: ·)
  | (false, .refused _) :: ds => (correct bad ds).map (bad :: ·)
  | (false, .accepted _ _) :: _ => none

def joinReplies : Option (List Reply) → Option (List Reply) → Option (List Reply)
  | some left, some right => some (left ++ right)
  | _, _ => none

/-- Contiguous pieces may check their negative verdicts independently. A
    failure anywhere requires fallback, and successful pieces retain order. -/
theorem correctAppend (bad : Reply) (left right : List (Bool × Decision State Reply)) :
    correct bad (left ++ right) = joinReplies (correct bad left) (correct bad right) := by
  induction left with
  | nil => cases h : correct bad right <;> simp [correct, joinReplies, h]
  | cons row rest ih =>
    rcases row with ⟨valid, d⟩
    cases valid <;> cases d <;>
      cases h : correct bad rest <;> cases k : correct bad right <;>
      simp [correct, joinReplies, ih, h, k]

/-- If every negative signature was already a state-preserving refusal, the
    speculative final state and corrected replies equal ordered exact replay. -/
theorem exactAfterCorrection (bad : Reply) (events : List (Event State Reply)) (s : State)
    (replies : List Reply) (ok : correct bad (speculate events s).2 = some replies) :
    execute bad events s = ((speculate events s).1, replies) := by
  induction events generalizing s replies with
  | nil =>
    have empty : replies = [] := by simpa [speculate, correct] using ok
    simp [execute, speculate, empty]
  | cons e es ih =>
    cases valid : e.valid <;> cases dec : e.attempt s <;>
      simp [speculate, correct, valid, dec, next, answer] at ok <;>
      obtain ⟨rs, h, rfl⟩ := ok <;>
      simp [execute, speculate, valid, dec, next, answer, ih _ rs h]


/-- A scheduling hint selects rows for exact authentication before matching.
    Only a verified negative changes the provisional attempt. -/
def precheck (bad : Reply) (selectRow : Event State Reply → Bool) (e : Event State Reply) :
    Event State Reply :=
  if selectRow e && !e.valid then {e with attempt := fun _ => .refused bad} else e

theorem executePrechecked (bad : Reply) (selectRow : Event State Reply → Bool)
    (es : List (Event State Reply)) (s : State) :
    execute bad (es.map (precheck bad selectRow)) s = execute bad es s := by
  induction es generalizing s with
  | nil => rfl
  | cons e es ih =>
    cases selected : selectRow e <;> cases valid : e.valid <;>
      simp [precheck, selected, valid, execute, ih]

/-- Missed contenders may still require replay. Successful correction after
    any selection of early checks preserves every reply and the final state. -/
theorem exactAfterPrecheckAndCorrection (bad : Reply) (selectRow : Event State Reply → Bool)
    (es : List (Event State Reply)) (s : State) (replies : List Reply)
    (ok : correct bad (speculate (es.map (precheck bad selectRow)) s).2 = some replies) :
    execute bad es s = ((speculate (es.map (precheck bad selectRow)) s).1, replies) := by
  rw [← executePrechecked bad selectRow es s]
  exact exactAfterCorrection bad _ s replies ok

/-- Authentication of a future tile can run before this function receives the
    tile's exact opening market state. Matching and publication use that state. -/
def settleTile (bad : Reply) (tile : List (Event State Reply)) (s : State) :
    (State × List Reply) × Nat :=
  let proposal := speculate tile s
  match correct bad proposal.2 with
  | some replies => ((proposal.1, replies), 0)
  | none => (execute bad tile s, tile.length)

theorem settleTileExact (bad : Reply) (tile : List (Event State Reply)) (s : State) :
    (settleTile bad tile s).1 = execute bad tile s := by
  cases h : correct bad (speculate tile s).2 with
  | none => simp [settleTile, h]
  | some replies => simpa [settleTile, h] using (exactAfterCorrection bad tile s replies h).symm

theorem settleTileCost (bad : Reply) (tile : List (Event State Reply)) (s : State) :
    (settleTile bad tile s).2 = 0 ∨ (settleTile bad tile s).2 = tile.length := by
  cases h : correct bad (speculate tile s).2 <;> simp [settleTile, h]

theorem executeAppend (bad : Reply) (left right : List (Event State Reply)) (s : State) :
    execute bad (left ++ right) s =
      let a := execute bad left s
      let b := execute bad right a.1
      (b.1, a.2 ++ b.2) := by
  induction left generalizing s with
  | nil => simp [execute]
  | cons e es ih => simp [execute, ih]

/-- A repaired tile supplies the exact opening for its successor. Track both
    redone rows and the number of tiles with nonzero rework. -/
def settleTiles (bad : Reply) : List (List (Event State Reply)) → State →
    (State × List Reply) × (Nat × Nat)
  | [], s => ((s, []), (0, 0))
  | tile :: rest, s =>
    let head := settleTile bad tile s
    let tail := settleTiles bad rest head.1.1
    ((tail.1.1, head.1.2 ++ tail.1.2),
     (head.2 + tail.2.1, (if head.2 == 0 then 0 else 1) + tail.2.2))

theorem settleTilesExact (bad : Reply) (tiles : List (List (Event State Reply))) (s : State) :
    (settleTiles bad tiles s).1 = execute bad tiles.flatten s := by
  induction tiles generalizing s with
  | nil => rfl
  | cons tile rest ih =>
    simp [settleTiles, List.flatten_cons, executeAppend, ← ih, settleTileExact]

theorem boundedTileRework (bad : Reply) (tiles : List (List (Event State Reply))) (s : State)
    (width : Nat) (bound : ∀ tile ∈ tiles, tile.length ≤ width) :
    (settleTiles bad tiles s).2.1 ≤ width * (settleTiles bad tiles s).2.2 := by
  induction tiles generalizing s with
  | nil => simp [settleTiles]
  | cons tile rest ih =>
    have each : tile.length ≤ width := bound tile (by simp)
    have tail := ih (settleTile bad tile s).1.1 (fun t ht => bound t (by simp [ht]))
    by_cases zero : (settleTile bad tile s).2 = 0
    · simpa [settleTiles, zero] using tail
    · have actual := (settleTileCost bad tile s).resolve_left zero
      simpa [settleTiles, zero, Nat.mul_add] using
        Nat.add_le_add (actual ▸ each : (settleTile bad tile s).2 ≤ width) tail

/-- The GPU policy pays for canonical verification on a clean range while
    previously observed replay cost remains. Subtraction saturates at zero.
    Promoted ranges do no new verification and contribute no charge. -/
def cleanVerificationWork : Nat → List Nat → Nat
  | _, [] => 0
  | 0, _ :: _ => 0
  | credit + 1, cost :: rest => cost + cleanVerificationWork (credit + 1 - cost) rest

theorem noCleanWorkAtZero (costs : List Nat) : cleanVerificationWork 0 costs = 0 := by
  cases costs <;> rfl

/-- After the last invalid signature, only the final wave can overspend the
    remaining credit. This bounds the measured verification work scheduled
    on the clean tail, independently of where the burst lay in the stream.
    It puts no bound on queueing, disk, or socket latency. -/
theorem cleanTailBudget (costs : List Nat) (credit maxWave : Nat)
    (bounded : ∀ c ∈ costs, c ≤ maxWave) :
    cleanVerificationWork credit costs ≤ credit + maxWave := by
  induction costs generalizing credit with
  | nil => simp [cleanVerificationWork]
  | cons c rest ih =>
    have hc := bounded c (by simp)
    have hr : ∀ k ∈ rest, k ≤ maxWave := fun k hk => bounded k (by simp [hk])
    cases credit with
    | zero => simp [cleanVerificationWork]
    | succ b =>
      simp only [cleanVerificationWork]
      by_cases exhausted : b + 1 ≤ c
      · have zero : b + 1 - c = 0 := Nat.sub_eq_zero_of_le exhausted
        rw [zero, noCleanWorkAtZero]
        omega
      · have tail := ih (b + 1 - c) hr
        omega

end CoreBRefusalCorrection
