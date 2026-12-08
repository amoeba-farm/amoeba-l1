import Std

/-! A fixture receiver already holds independently checked immutable range
links. An indexed certificate transmits the exact target, signed descendant
indices, and signatures. It reconstructs the full suffix and invokes the
existing verifier. Cryptography, quorum weights, persistence, and the process
that established the local path are outside this representation lemma. -/
namespace CoreB.IndexedCertificates

structure Scope where
  chain : Nat
  market : Nat
  term : Nat
  deriving DecidableEq

structure Header where
  scope : Scope
  target : Nat
  ancestor : Nat
  deriving DecidableEq

structure LocalPath (Link : Type) where
  scope : Scope
  anchors : List Nat
  links : List Link

structure Index where
  header : Header
  count : Nat
  votes : List (Nat × Nat)
  deriving DecidableEq

def reify (known : LocalPath T) (frame : Index) : Option (List T) :=
  if known.scope = frame.header.scope ∧
      known.anchors[frame.header.target]? = some frame.header.ancestor ∧
      frame.header.target + frame.count ≤ known.links.length then
    some ((known.links.drop frame.header.target).take frame.count)
  else none

def verify (check : Header → List T → List (Nat × Nat) → Bool)
    (known : LocalPath T) (frame : Index) : Bool :=
  match reify known frame with
  | none => false
  | some path => check frame.header path frame.votes

theorem equivalent (check : Header → List T → List (Nat × Nat) → Bool)
    (known : LocalPath T) (frame : Index) (sent : List T)
    (scope : known.scope = frame.header.scope)
    (target : known.anchors[frame.header.target]? = some frame.header.ancestor)
    (within : frame.header.target + frame.count ≤ known.links.length)
    (exactLinks : (known.links.drop frame.header.target).take frame.count = sent) :
    verify check known frame = check frame.header sent frame.votes := by
  simp [verify, reify, scope, target, within, exactLinks]

theorem refuses_other_scope (known : LocalPath T) (frame : Index)
    (apart : known.scope ≠ frame.header.scope) : reify known frame = none := by
  simp [reify, apart]

theorem refuses_overrun (known : LocalPath T) (frame : Index)
    (overrun : known.links.length < frame.header.target+frame.count) :
    reify known frame = none := by
  unfold reify
  split
  · rename_i h
    omega
  · rfl

def bytes (signers count : Nat) (full : Bool) : Nat :=
  108+12+68*signers + if full then 80*count else 0

theorem compact_four_fits (signers count : Nat) (h : signers ≤ 4) :
    bytes signers count false ≤ 1200 := by
  simp [bytes]
  omega

example : bytes 4 13 true > 1200 ∧ bytes 4 13 false = 392 := by decide

end CoreB.IndexedCertificates
