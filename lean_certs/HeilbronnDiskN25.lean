/-!
# Formal Lower-Bound Certificate for Heilbronn's Triangle Problem in the Closed Unit Disk
(Erdős Problem #507 — Radius R = 1, Area = π)

- **Points:** n = 25
- **Method / Symmetry:** C5(m=5)
- **Exact Scale:** S = 1000000000000
- **Exact Certified Minimum Double-Area Determinant:** B = 47899760869703267982636
- **Certified Rational Lower Bound:**
    α_disk(25) ≥ 47899760869703267982636 / 2000000000000000000000000
                ≈ 0.023949880434852
                ≥ 0.023949880434
    (Unit-area normalized: α_disk(25) / π ≈ 0.007623483715)

Zero external dependencies (pure Lean 4 core, no Mathlib required).
Every coordinate is strictly inside the closed unit disk: X_i² + Y_i² ≤ S².
Every triple 0 ≤ i < j < k < 25 satisfies |det(p_i, p_j, p_k)| ≥ B.
-/

namespace HeilbronnDiskN25

/-- Integer grid scale S = 10^12 so real coordinate is (x / S, y / S). -/
def S : Int := 1000000000000

/-- S² = 10^24. -/
def S2 : Int := S * S

/-- Certified integer lower bound on 2 * S² * Area(p_i, p_j, p_k). -/
def B : Nat := 47899760869703267982636

/-- Explicit certified integer point set (p_i = (X_i, Y_i)). -/
def pts : List (Int × Int) := [
  (994918078949, 99956412890),
  (212382396580, 977111552444),
  (-863658539250, 503931737320),
  (-746152728511, -665664610771),
  (402510792231, -915335091884),
  (745265366992, 108712642845),
  (126907796338, 742383537790),
  (-666832035418, 350105616197),
  (-539032659014, -526006367328),
  (333691531101, -675195429505),
  (591950893014, 805974032000),
  (-583603969321, 812038427041),
  (-952637982024, -304106683917),
  (-5158682543, -999986693908),
  (949449740875, -313919081215),
  (384880056700, 335976849009),
  (-200598493258, 469865241977),
  (-508856743625, -45584159335),
  (-113892269706, -498037801795),
  (438467449891, -262220129856),
  (-324623464604, 925922893015),
  (-980919168324, -22609351932),
  (-281617921636, -939896240972),
  (806869720912, -558278470887),
  (780290833653, 594861170776)
]

/-- Twice the scaled triangle area |det(p_j - p_i, p_k - p_i)| as a Nat. -/
def detAbs (p q r : Int × Int) : Nat :=
  ((q.1 - p.1) * (r.2 - p.2) - (q.2 - p.2) * (r.1 - p.1)).natAbs

/-- Check that a point lies in the closed disk X² + Y² ≤ S². -/
def inDisk (p : Int × Int) : Bool :=
  decide (p.1 * p.1 + p.2 * p.2 ≤ S2)

/-- Recursive check: every point in `l` lies in the closed unit disk. -/
def allInDisk : List (Int × Int) → Bool
  | [] => true
  | p :: rest => inDisk p && allInDisk rest

/-- Check `detAbs p q r ≥ B` for all `r` in `rest`. -/
def checkThird (p q : Int × Int) : List (Int × Int) → Bool
  | [] => true
  | r :: rest => decide (B ≤ detAbs p q r) && checkThird p q rest

/-- Check all pairs `(q, r)` with `q` before `r` in `rest` against `p`. -/
def checkPairs (p : Int × Int) : List (Int × Int) → Bool
  | [] => true
  | q :: rest => checkThird p q rest && checkPairs p rest

/-- Check all triples `(p, q, r)` in order from `l`. -/
def allTriplesGe : List (Int × Int) → Bool
  | [] => true
  | p :: rest => checkPairs p rest && allTriplesGe rest

/-- Safe 0-indexed list lookup (zero external dependencies, works on all Lean 4 versions). -/
def nth {α : Type} : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n + 1 => nth xs n

theorem nth_mem {α : Type} : ∀ (l : List α) (k : Nat) (x : α), nth l k = some x → x ∈ l
  | [], _, _, h => by cases h
  | _ :: _, 0, _, h => by cases h; exact List.Mem.head _
  | _ :: xs, k + 1, x, h => List.Mem.tail _ (nth_mem xs k x h)

/-! ### Soundness Proofs (Pure Core Lean 4 — Zero `sorry`, Zero Mathlib) -/

theorem allInDisk_sound : ∀ l : List (Int × Int),
    allInDisk l = true → ∀ p, p ∈ l → p.1 * p.1 + p.2 * p.2 ≤ S2
  | [], _, _, h => by cases h
  | _ :: xs, h, p, hp => by
    simp [allInDisk, inDisk, Bool.and_eq_true] at h
    cases hp with
    | head => exact h.1
    | tail _ hmem => exact allInDisk_sound xs h.2 p hmem

theorem checkThird_sound (p q : Int × Int) : ∀ l : List (Int × Int),
    checkThird p q l = true → ∀ r, r ∈ l → B ≤ detAbs p q r
  | [], _, _, h => by cases h
  | _ :: xs, h, r, hr => by
    simp [checkThird, Bool.and_eq_true] at h
    cases hr with
    | head => exact h.1
    | tail _ hmem => exact checkThird_sound p q xs h.2 r hmem

theorem checkPairs_sound (p : Int × Int) : ∀ l : List (Int × Int),
    checkPairs p l = true →
      ∀ (j k : Nat) (q r : Int × Int),
        j < k → nth l j = some q → nth l k = some r → B ≤ detAbs p q r
  | [], _, _, _, _, _, _, hj, _ => by cases hj
  | x :: xs, h, j, k, q, r, hjk, hj, hk => by
    simp [checkPairs, Bool.and_eq_true] at h
    cases j with
    | zero =>
      cases hj
      cases k with
      | zero => exact absurd hjk (Nat.lt_irrefl 0)
      | succ k' => exact checkThird_sound p x xs h.1 r (nth_mem xs k' r hk)
    | succ j' =>
      cases k with
      | zero => exact absurd hjk (Nat.not_lt_zero _)
      | succ k' => exact checkPairs_sound p xs h.2 j' k' q r (Nat.lt_of_succ_lt_succ hjk) hj hk

theorem allTriplesGe_sound : ∀ l : List (Int × Int),
    allTriplesGe l = true →
      ∀ (i j k : Nat) (p q r : Int × Int),
        i < j → j < k →
        nth l i = some p → nth l j = some q → nth l k = some r →
        B ≤ detAbs p q r
  | [], _, _, _, _, _, _, _, _, _, hi, _, _ => by cases hi
  | x :: xs, h, i, j, k, p, q, r, hij, hjk, hi, hj, hk => by
    simp [allTriplesGe, Bool.and_eq_true] at h
    cases i with
    | zero =>
      cases hi
      cases j with
      | zero => exact absurd hij (Nat.lt_irrefl 0)
      | succ j' =>
        cases k with
        | zero => exact absurd hjk (Nat.not_lt_zero _)
        | succ k' => exact checkPairs_sound x xs h.1 j' k' q r (Nat.lt_of_succ_lt_succ hjk) hj hk
    | succ i' =>
      cases j with
      | zero => exact absurd hij (Nat.not_lt_zero _)
      | succ j' =>
        cases k with
        | zero => exact absurd hjk (Nat.not_lt_zero _)
        | succ k' =>
          exact allTriplesGe_sound xs h.2 i' j' k' p q r
            (Nat.lt_of_succ_lt_succ hij) (Nat.lt_of_succ_lt_succ hjk) hi hj hk

/-! ### Machine-Checked Certificate Theorems for n = 25 -/

theorem pts_length : pts.length = 25 := by rfl

theorem check_disk_ok : allInDisk pts = true := by decide

theorem check_triples_ok : allTriplesGe pts = true := by decide

/-- Every point of `pts` lies strictly inside the closed unit disk `X² + Y² ≤ S²`. -/
theorem all_points_in_unit_disk :
    ∀ p, p ∈ pts → p.1 * p.1 + p.2 * p.2 ≤ S2 :=
  allInDisk_sound pts check_disk_ok

/-- Every triangle formed by 3 distinct points of `pts` has scaled double-area ≥ B. -/
theorem all_triangles_lower_bound :
    ∀ (i j k : Nat) (p q r : Int × Int),
      i < j → j < k →
      nth pts i = some p → nth pts j = some q → nth pts k = some r →
      B ≤ detAbs p q r :=
  allTriplesGe_sound pts check_triples_ok

end HeilbronnDiskN25
