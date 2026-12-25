"""
Export verified Heilbronn Unit Disk JSON certificates to self-contained,
zero-dependency Lean 4 formal proof files (.lean).

Every exported .lean file contains:
1. Exact arbitrary-precision integer coordinates scaled by S = 10^12
2. Soundness theorems (proved purely in core Lean 4, zero `sorry`, zero Mathlib!)
   linking the decidable boolean checkers to universal `∀ p ∈ pts` and `∀ i < j < k`
   mathematical propositions:
     - Disk containment (`all_points_in_unit_disk`): X_i^2 + Y_i^2 <= S^2
     - Triangle lower bound (`all_triangles_lower_bound`): |det(p_i, p_j, p_k)| >= B
3. Machine-checked `check_disk_ok` and `check_triples_ok` via `by decide` (pure kernel!).
"""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal, ROUND_DOWN, getcontext
from pathlib import Path
from typing import List, Tuple

getcontext().prec = 60


def _recompute_min_det(int_pts: List[Tuple[int, int]], scale: int) -> Tuple[int, bool]:
    """Recompute exact integer min |det| and verify every point satisfies X^2 + Y^2 <= S^2."""
    S2 = scale * scale
    for x, y in int_pts:
        if x * x + y * y > S2:
            return 0, False
    n = len(int_pts)
    min_det = None
    for i in range(n):
        x0, y0 = int_pts[i]
        for j in range(i + 1, n):
            dx1, dy1 = int_pts[j][0] - x0, int_pts[j][1] - y0
            for k in range(j + 1, n):
                dx2, dy2 = int_pts[k][0] - x0, int_pts[k][1] - y0
                d = abs(dx1 * dy2 - dy1 * dx2)
                if min_det is None or d < min_det:
                    min_det = d
    assert min_det is not None
    return min_det, True


def generate_lean4_disk_proof(json_path: Path, out_lean_path: Path) -> dict:
    """Generate a self-contained Lean 4 proof file from a verified disk JSON certificate."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    n = int(data["n"])
    scale = int(data["scale"])
    int_pts = [(int(x), int(y)) for x, y in data["int_points"]]
    assert len(int_pts) == n

    min_det, ok_disk = _recompute_min_det(int_pts, scale)
    if not ok_disk:
        raise ValueError(f"{json_path} contains a point outside X^2 + Y^2 <= S^2!")

    denom = 2 * scale * scale
    exact_float = min_det / denom
    # Compute exact downward-truncated decimal lower bound (guaranteed <= min_det / denom)
    val_dec = Decimal(min_det) / Decimal(denom)
    dec_12_str = str(val_dec.quantize(Decimal("0.000000000001"), rounding=ROUND_DOWN))
    tag = data.get("tag") or data.get("source") or "gpu_slp"

    pts_lines = ",\n  ".join(f"({x}, {y})" for x, y in int_pts)

    lean_code = f"""/-!
# Formal Lower-Bound Certificate for Heilbronn's Triangle Problem in the Closed Unit Disk
(Erdős Problem #507 — Radius R = 1, Area = π)

- **Points:** n = {n}
- **Method / Symmetry:** {tag}
- **Exact Scale:** S = {scale}
- **Exact Certified Minimum Double-Area Determinant:** B = {min_det}
- **Certified Rational Lower Bound:**
    α_disk({n}) ≥ {min_det} / {denom}
                ≈ {exact_float:.15f}
                ≥ {dec_12_str}
    (Unit-area normalized: α_disk({n}) / π ≈ {exact_float / math.pi:.12f})

Zero external dependencies (pure Lean 4 core, no Mathlib required).
Every coordinate is strictly inside the closed unit disk: X_i² + Y_i² ≤ S².
Every triple 0 ≤ i < j < k < {n} satisfies |det(p_i, p_j, p_k)| ≥ B.
-/

namespace HeilbronnDiskN{n}

/-- Integer grid scale S = 10^12 so real coordinate is (x / S, y / S). -/
def S : Int := {scale}

/-- S² = 10^24. -/
def S2 : Int := S * S

/-- Certified integer lower bound on 2 * S² * Area(p_i, p_j, p_k). -/
def B : Nat := {min_det}

/-- Explicit certified integer point set (p_i = (X_i, Y_i)). -/
def pts : List (Int × Int) := [
  {pts_lines}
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
def nth {{α : Type}} : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n + 1 => nth xs n

theorem nth_mem {{α : Type}} : ∀ (l : List α) (k : Nat) (x : α), nth l k = some x → x ∈ l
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

/-! ### Machine-Checked Certificate Theorems for n = {n} -/

theorem pts_length : pts.length = {n} := by rfl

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

end HeilbronnDiskN{n}
"""
    out_lean_path.parent.mkdir(parents=True, exist_ok=True)
    out_lean_path.write_text(lean_code, encoding="utf-8")
    return {
        "n": n,
        "min_det": min_det,
        "denom": denom,
        "exact_float": exact_float,
        "floor_12": dec_12_str,
        "lean_path": str(out_lean_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Export verified Heilbronn disk JSON certificates to Lean 4.")
    parser.add_argument("--results-dir", type=str, default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "lean_certs"))
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)

    # Pick the best verified disk JSON for each n automatically!
    best_by_n: dict[int, Tuple[float, Path]] = {}
    for jf in sorted(res_dir.glob("disk*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            if "int_points" not in d or "scale" not in d:
                continue
            n_val = int(d["n"])
            ef = float(d["exact_float"])
            if n_val not in best_by_n or ef > best_by_n[n_val][0]:
                best_by_n[n_val] = (ef, jf)
        except Exception:
            continue

    print(f"Found best verified disk certificates for {len(best_by_n)} values of n: {sorted(best_by_n.keys())}")
    for n_val in sorted(best_by_n.keys()):
        _, jf = best_by_n[n_val]
        out_lean = out_dir / f"HeilbronnDiskN{n_val}.lean"
        info = generate_lean4_disk_proof(jf, out_lean)
        print(
            f"  [n={n_val:2d}] {jf.name:24s} -> {out_lean.name:24s} | "
            f"alpha_disk >= {info['floor_12']} (n^2*A={info['exact_float']*n_val*n_val:.4f})"
        )


if __name__ == "__main__":
    main()
