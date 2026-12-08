import Std

namespace CoreB.FixedTile

-- A height-h tile encodes exactly 2^h ordered leaves and its absolute
-- boundary; no local odd promotion can occur inside such a tile.
inductive Tile (D : Type) : Nat → Type where
  | leaf (digest : D) : Tile D 0
  | node (left right : Tile D h) : Tile D (h+1)

def flatten : Tile D h → List D
  | .leaf x => [x]
  | .node l r => flatten l ++ flatten r

def root (hash : D → D → D) : Tile D h → D
  | .leaf x => x
  | .node l r => hash (root hash l) (root hash r)

def level (hash : D → D → D) : List D → List D
  | a :: b :: more => hash a b :: level hash more
  | last => last

def pass (hash : D → D → D) : Nat → List D → List D
  | 0, xs => xs
  | h+1, xs => pass hash h (level hash xs)

def bottom (hash : D → D → D) : {h : Nat} → Tile D (h+1) → Tile D h
  | 0, .node (.leaf l) (.leaf r) => .leaf (hash l r)
  | _+1, .node l r => .node (bottom hash l) (bottom hash r)

theorem root_bottom (hash : D → D → D) (h : Nat) (t : Tile D (h+1)) :
    root hash (bottom hash t) = root hash t := by
  induction h with
  | zero =>
    cases t with | node l r => cases l; cases r; rfl
  | succ n ih =>
    cases t with | node l r => simp [bottom,root,ih]

theorem consume_tile (hash : D → D → D) (h : Nat) (t : Tile D (h+1)) (tail : List D) :
    level hash (flatten t ++ tail) = flatten (bottom hash t) ++ level hash tail := by
  induction h generalizing tail with
  | zero => cases t with | node l r => cases l; cases r; rfl
  | succ n ih =>
    cases t with
    | node l r =>
      simp only [flatten,bottom,List.append_assoc]
      rw [ih l (flatten r ++ tail),ih r tail]

theorem consume_forest (hash : D → D → D) (h : Nat) (ts : List (Tile D (h+1))) :
    level hash (ts.flatMap flatten) = (ts.map (bottom hash)).flatMap flatten := by
  induction ts with
  | nil => rfl
  | cons top rest ih =>
    simp only [List.flatMap_cons,List.map_cons]
    rw [consume_tile,ih]

-- Complete 64-leaf tiles (h=6) computed independently may replace the first
-- six reference levels for every number of tiles, including zero/odd counts.
-- All subsequent global odd promotions and the empty root can run unchanged.
theorem fixed_tiles_are_exact (hash : D → D → D) (h : Nat) (ts : List (Tile D h)) :
    pass hash h (ts.flatMap flatten) = ts.map (root hash) := by
  induction h with
  | zero =>
    induction ts with
    | nil => rfl
    | cons x xs ih =>
      cases x
      simpa [flatten,root,pass] using ih
  | succ n ih =>
    rw [pass,consume_forest,ih,List.map_map]
    simp [Function.comp_def,root_bottom]

end CoreB.FixedTile
