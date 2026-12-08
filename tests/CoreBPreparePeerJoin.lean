import Std

namespace CoreB.PreparePeerJoin

inductive Phase | prepare | commit deriving BEq, DecidableEq

/-- One immutable signed endpoint. Domain includes genesis, configuration,
market, signer authorization and key generation as in term_vote_message. -/
structure Share (Domain Label Sig : Type) where
  domain : Domain
  phase : Phase
  term : Nat
  signer : Nat
  tip : List Label
  sig : Sig

structure Certificate (Label : Type) where
  target : List Label
  path : List Label
  leftIndex : Nat
  rightIndex : Nat

variable {D L S : Type}

def atIndex (c : Certificate L) (n : Nat) := c.target ++ c.path.take n

/-- Relevant conditions of the ordinary prefix verifier. Endpoints are
recovered through the *same* canonical range path and retain unique signers. -/
def normal (auth : Share D L S → Prop) (weight : Nat → Nat) (quorum maxSuffix : Nat)
    (d : D) (t : Nat) (x y : Share D L S) (c : Certificate L) : Prop :=
  x.domain=d ∧ y.domain=d ∧ x.phase=.prepare ∧ y.phase=.prepare ∧
  x.term=t ∧ y.term=t ∧ x.signer ≠ y.signer ∧ auth x ∧ auth y ∧
  quorum ≤ weight x.signer + weight y.signer ∧ c.path.length ≤ maxSuffix ∧
  c.leftIndex ≤ c.path.length ∧ c.rightIndex ≤ c.path.length ∧
  atIndex c c.leftIndex=x.tip ∧ atIndex c c.rightIndex=y.tip

/-- The leader and peer can see the two shares in either order. If x's exact
endpoint precedes y's on a single checked chain, rebasing does not change
the signed endpoint, signer, domain or phase of either share. -/
theorem exact_join (auth : Share D L S → Prop) (weight : Nat → Nat) (quorum bound : Nat)
    (d : D) (t : Nat) (x y : Share D L S) (suffix : List L)
    (domains : x.domain=d ∧ y.domain=d) (phases : x.phase=.prepare ∧ y.phase=.prepare)
    (terms : x.term=t ∧ y.term=t) (distinct : x.signer≠y.signer)
    (verified : auth x ∧ auth y) (weightOK : quorum≤weight x.signer+weight y.signer)
    (chain : y.tip=x.tip++suffix) (bounded : suffix.length≤bound) :
    normal auth weight quorum bound d t x y ⟨x.tip,suffix,0,suffix.length⟩ ∧
    normal auth weight quorum bound d t y x ⟨x.tip,suffix,suffix.length,0⟩ := by
  rcases domains with ⟨xd,yd⟩; rcases phases with ⟨xp,yp⟩
  rcases terms with ⟨xt,yt⟩; rcases verified with ⟨xs,ys⟩
  constructor
  · simp [normal,atIndex,xd,yd,xp,yp,xt,yt,distinct,xs,ys,weightOK,bounded,chain]
  · have rev : quorum≤weight y.signer+weight x.signer := by omega
    simp [normal,atIndex,xd,yd,xp,yp,xt,yt,Ne.symm distinct,xs,ys,rev,bounded,chain]

/-- Neither copying the same signer through two transports nor joining two
different signed terms yields any admissible ordinary certificate. -/
theorem same_signer_or_mixed_term_excluded
    {auth : Share D L S → Prop} {weight : Nat → Nat} {quorum bound t : Nat}
    {d : D} {x y : Share D L S} (bad : x.signer=y.signer ∨ x.term≠y.term) :
    ¬ ∃ c, normal auth weight quorum bound d t x y c := by
  rintro ⟨c, _, _, _, _, xt, yt, distinct, _⟩
  rcases bad with duplicate | mixed
  · exact distinct duplicate
  · exact mixed (xt.trans yt.symm)

/-- Same length and same predecessor do not establish compatible signed
endpoints. One normal certificate cannot encode these two forked tips. -/
theorem equal_depth_same_endpoint (c : Certificate L) (i j : Nat)
    (hi : i≤c.path.length) (hj : j≤c.path.length)
    (h : (atIndex c i).length=(atIndex c j).length) :
    atIndex c i=atIndex c j := by
  simp [atIndex,List.length_take,Nat.min_eq_left hi,Nat.min_eq_left hj] at h
  rw [h]

example : ¬ ∃ (c : Certificate Nat) (i j : Nat),
    i≤c.path.length ∧ j≤c.path.length ∧ atIndex c i=[7,11] ∧ atIndex c j=[7,13] := by
  rintro ⟨c,i,j,hi,hj,li,rj⟩
  have e := equal_depth_same_endpoint c i j hi hj (by rw [li,rj];rfl)
  rw [li,rj] at e
  contradiction

/-- Local signer transitions distinguish a durable PREPARE share from the
second durable lock intent. A failed or duplicate acknowledgement does not
advance the abstract signer. The receipt is a normal independently checked
certificate for a compatible target covered by the owned PREPARE. -/
structure Signer where
  prepared : Bool := false
  sentPrepare : Bool := false
  gotProof : Bool := false
  locked : Bool := false
  sentCommit : Bool := false
  deriving DecidableEq

inductive Event | prepareAck | sendPrepare | verifiedProof | commitAck | sendCommit
def step (s : Signer) : Event → Signer
  | .prepareAck => {s with prepared:=true}
  | .sendPrepare => {s with sentPrepare:=s.prepared}
  | .verifiedProof => {s with gotProof:=true}
  | .commitAck => {s with locked:=s.prepared && s.gotProof}
  | .sendCommit => {s with sentCommit:=s.locked}

def legal (s : Signer) : Prop :=
  (s.sentPrepare=true → s.prepared=true) ∧
  (s.locked=true → s.prepared=true ∧ s.gotProof=true) ∧
  (s.sentCommit=true → s.locked=true)

theorem step_legal (s : Signer) (e : Event) (v : legal s) : legal (step s e) := by
  rcases s with ⟨a,b,c,d,f⟩
  cases a <;> cases b <;> cases c <;> cases d <;> cases f <;> cases e <;>
    simp_all [legal,step]

theorem trace_legal (evs : List Event) (s : Signer) (v : legal s) :
    legal (evs.foldl step s) := by
  induction evs generalizing s with
  | nil => exact v
  | cons e tail ih => exact ih (step s e) (step_legal s e v)

theorem independent_acks (left right : List Event) (a b : Signer)
    (va : legal a) (vb : legal b)
    (sa : (left.foldl step a).sentPrepare=true)
    (sb : (right.foldl step b).sentPrepare=true) :
    (left.foldl step a).prepared=true ∧ (right.foldl step b).prepared=true :=
  ⟨(trace_legal left a va).1 sa,(trace_legal right b vb).1 sb⟩

theorem committed_needs_durable_lock (evs : List Event) (s : Signer) (v : legal s)
    (emitted : (evs.foldl step s).sentCommit=true) :
    (evs.foldl step s).locked=true ∧ (evs.foldl step s).gotProof=true := by
  have inv:=trace_legal evs s v
  have lock:=inv.2.2 emitted
  exact ⟨lock,(inv.2.1 lock).2⟩

example : (([Event.prepareAck,.sendPrepare,.verifiedProof,.sendCommit]).foldl step {}).sentCommit=false := by decide

end CoreB.PreparePeerJoin
