"""
Zero-dependency independent verifier for generated Lean 4 Heilbronn Unit Disk certificates (.lean).

Enforces full canonical template integrity (zero tampering, zero expression tricks such as
`B := X / X`, zero `sorry`/`axiom`/`native_decide`/meta commands) and verifies using Python's
arbitrary-precision integer arithmetic:
  1. Manifest check: verifies exact coverage of n = 14..30 (17 certificates) unless --allow-subset is set.
  2. Full canonical structure match: after stripping comments, the ENTIRE file must match the
     single audited pure-kernel Lean 4 proof template with strictly literal `S`, `B`, and `pts`.
  3. Exact scale S = 10^12, positive bound B > 0, `len(pts) == n`, pairwise distinctness,
     and strict disk containment X^2 + Y^2 <= S^2 for every point.
  4. Exact triangle determinant check over all C(n, 3) triples verifying `min |det| == B`
     (exact tightness, rejecting weakened bounds).
  5. Strict monotonicity of certified lower bounds across consecutive n.
"""

from __future__ import annotations

import argparse
import math
import re
from decimal import Decimal, ROUND_DOWN, getcontext
from fractions import Fraction
from pathlib import Path
from typing import List, Tuple

getcontext().prec = 60
PI_DEC = Decimal("3.14159265358979323846264338327950288419716939937510")
EXPECTED_NS = list(range(14, 31))

# Audited canonical proof body following `def pts : List (Int × Int) := [...]`
CANONICAL_BODY_TEMPLATE = """
def detAbs (p q r : Int × Int) : Nat :=
  ((q.1 - p.1) * (r.2 - p.2) - (q.2 - p.2) * (r.1 - p.1)).natAbs

def inDisk (p : Int × Int) : Bool :=
  decide (p.1 * p.1 + p.2 * p.2 ≤ S2)

def allInDisk : List (Int × Int) → Bool
  | [] => true
  | p :: rest => inDisk p && allInDisk rest

def checkThird (p q : Int × Int) : List (Int × Int) → Bool
  | [] => true
  | r :: rest => decide (B ≤ detAbs p q r) && checkThird p q rest

def checkPairs (p : Int × Int) : List (Int × Int) → Bool
  | [] => true
  | q :: rest => checkThird p q rest && checkPairs p rest

def allTriplesGe : List (Int × Int) → Bool
  | [] => true
  | p :: rest => checkPairs p rest && allTriplesGe rest

def nth {α : Type} : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, n + 1 => nth xs n

theorem nth_mem {α : Type} : ∀ (l : List α) (k : Nat) (x : α), nth l k = some x → x ∈ l
  | [], _, _, h => by cases h
  | _ :: _, 0, _, h => by cases h; exact List.Mem.head _
  | _ :: xs, k + 1, x, h => List.Mem.tail _ (nth_mem xs k x h)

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

theorem pts_length : pts.length = {N} := by rfl

theorem check_disk_ok : allInDisk pts = true := by decide

theorem check_triples_ok : allTriplesGe pts = true := by decide

theorem all_points_in_unit_disk :
    ∀ p, p ∈ pts → p.1 * p.1 + p.2 * p.2 ≤ S2 :=
  allInDisk_sound pts check_disk_ok

theorem all_triangles_lower_bound :
    ∀ (i j k : Nat) (p q r : Int × Int),
      i < j → j < k →
      nth pts i = some p → nth pts j = some q → nth pts k = some r →
      B ≤ detAbs p q r :=
  allTriplesGe_sound pts check_triples_ok

end HeilbronnDiskN{N}
"""


def _strip_lean_comments(text: str) -> str:
    """Strip nested Lean block comments `/- ... -/` and `-- ...` line comments."""
    out: List[str] = []
    i = 0
    length = len(text)
    depth = 0
    while i < length:
        if depth > 0:
            if text[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif text[i : i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                i += 1
        else:
            if text[i : i + 2] == "/-":
                depth = 1
                i += 2
            elif text[i : i + 2] == "--":
                nl = text.find("\n", i)
                i = length if nl == -1 else nl
            else:
                out.append(text[i])
                i += 1
    if depth != 0:
        raise ValueError("Unterminated Lean block comment '/-'!")
    return "".join(out)


def _normalize_ws(s: str) -> str:
    return " ".join(s.split())


def verify_lean_file(lean_path: Path, expected_scale: int | None = 10**12) -> dict:
    text = lean_path.read_text(encoding="utf-8")
    code = _strip_lean_comments(text)

    # 1. Static safety checks outside comments
    forbidden = re.search(
        r"(^|[^A-Za-z0-9_])(sorry|axiom|native_decide|unsafe|partial|extern|implemented_by)([^A-Za-z0-9_]|$)"
        r"|#(eval|print|check|reduce)([^A-Za-z0-9_]|$)",
        code,
    )
    if forbidden:
        raise ValueError(f"{lean_path.name}: contains forbidden token '{forbidden.group(0).strip()}'!")

    # 2. Full canonical structure match (strictly literal S, B, pts — rejects ANY expression such as `B := X / X`)
    header_re = re.compile(
        r"^\s*namespace\s+HeilbronnDiskN(\d+)\s+"
        r"def\s+S\s*:\s*Int\s*:=\s*(\d+)\s+"
        r"def\s+S2\s*:\s*Int\s*:=\s*S\s*\*\s*S\s+"
        r"def\s+B\s*:\s*Nat\s*:=\s*(\d+)\s+"
        r"def\s+pts\s*:\s*List\s*\(Int\s*×\s*Int\)\s*:=\s*\[(.*?)\]\s+"
        r"(def\s+detAbs.*)$",
        flags=re.S,
    )
    m = header_re.fullmatch(code)
    if not m:
        raise ValueError(f"{lean_path.name}: file does not match canonical pure-kernel certificate template!")

    n_ns = int(m.group(1))
    S = int(m.group(2))
    B = int(m.group(3))
    pts_inner = m.group(4)
    body_rest = m.group(5)

    # Validate filename matches namespace
    m_fn = re.fullmatch(r"HeilbronnDiskN(\d+)\.lean", lean_path.name)
    if m_fn and int(m_fn.group(1)) != n_ns:
        raise ValueError(f"{lean_path.name}: namespace HeilbronnDiskN{n_ns} does not match filename!")

    # Validate pts list consists STRICTLY of integer pair literals (no expressions/operators)
    pts_list_re = re.compile(r"^\s*\(\s*-?\d+\s*,\s*-?\d+\s*\)(?:\s*,\s*\(\s*-?\d+\s*,\s*-?\d+\s*\))*\s*$")
    if not pts_list_re.fullmatch(pts_inner):
        raise ValueError(f"{lean_path.name}: pts contains non-literal tokens or invalid syntax!")

    # Validate ENTIRE proof body matches the audited canonical template token-for-token
    expected_body = CANONICAL_BODY_TEMPLATE.replace("{N}", str(n_ns))
    if _normalize_ws(body_rest) != _normalize_ws(expected_body):
        raise ValueError(f"{lean_path.name}: proof body deviates from audited canonical Lean 4 template!")

    if S <= 0:
        raise ValueError(f"{lean_path.name}: non-positive scale S={S}!")
    if expected_scale is not None and S != expected_scale:
        raise ValueError(f"{lean_path.name}: unexpected scale S={S} (expected {expected_scale})!")
    if B <= 0:
        raise ValueError(f"{lean_path.name}: non-positive lower bound B={B}!")

    S2 = S * S
    pts: List[Tuple[int, int]] = [
        (int(x), int(y)) for x, y in re.findall(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", pts_inner)
    ]
    n = len(pts)
    if n < 3 or n != n_ns:
        raise ValueError(f"{lean_path.name}: point count {n} does not match n={n_ns}!")
    if len(set(pts)) != n:
        raise ValueError(f"{lean_path.name}: duplicate points detected!")

    # 3. Exact integer disk containment check
    for idx, (x, y) in enumerate(pts):
        if x * x + y * y > S2:
            raise ValueError(f"{lean_path.name}: point {idx} = ({x}, {y}) outside X^2 + Y^2 <= S^2!")

    # 4. Exact integer triangle determinant check over all C(n, 3) triples
    min_det = None
    triples_checked = 0
    for i in range(n):
        x0, y0 = pts[i]
        for j in range(i + 1, n):
            dx1, dy1 = pts[j][0] - x0, pts[j][1] - y0
            for k in range(j + 1, n):
                dx2, dy2 = pts[k][0] - x0, pts[k][1] - y0
                d = abs(dx1 * dy2 - dy1 * dx2)
                triples_checked += 1
                if min_det is None or d < min_det:
                    min_det = d
                if d < B:
                    raise ValueError(f"{lean_path.name}: triple ({i},{j},{k}) has det={d} < B={B}!")

    assert min_det is not None
    if triples_checked != math.comb(n, 3):
        raise ValueError(f"{lean_path.name}: checked {triples_checked} triples, expected {math.comb(n, 3)}!")
    if min_det != B:
        raise ValueError(f"{lean_path.name}: bound B={B} does not equal exact min |det|={min_det}!")

    frac = Fraction(B, 2 * S2)
    val_dec = Decimal(B) / Decimal(2 * S2)
    floor14 = str(val_dec.quantize(Decimal("0.00000000000001"), rounding=ROUND_DOWN))
    ua10 = str((val_dec / PI_DEC).quantize(Decimal("0.0000000001"), rounding=ROUND_DOWN))
    val = float(frac)
    return {
        "file": lean_path.name,
        "n": n,
        "scale": S,
        "triples": triples_checked,
        "B": B,
        "min_det": min_det,
        "exact_fraction": frac,
        "exact_float": val,
        "floor14": floor14,
        "ua10_floor": ua10,
        "unit_area_float": val / math.pi,
        "n2_area": val * n * n,
        "ok": True,
    }


def verify_directory(cert_dir: Path, allow_subset: bool = False) -> List[dict]:
    files = sorted(
        cert_dir.glob("*.lean"),
        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0,
    )
    if not files:
        raise ValueError(f"No .lean files found in {cert_dir}")

    if not allow_subset:
        expected_names = [f"HeilbronnDiskN{n}.lean" for n in EXPECTED_NS]
        actual_names = [f.name for f in files]
        if actual_names != expected_names:
            raise ValueError(
                f"Manifest mismatch in {cert_dir}: expected {len(expected_names)} files "
                f"(HeilbronnDiskN14.lean..HeilbronnDiskN30.lean), got {actual_names}"
            )

    results: List[dict] = []
    prev_n = None
    prev_frac = None
    for f in files:
        res = verify_lean_file(f)
        if prev_frac is not None and res["n"] > prev_n and not (res["exact_fraction"] < prev_frac):
            raise ValueError(
                f"Non-monotone certified bounds: n={prev_n} ({prev_frac}) vs n={res['n']} ({res['exact_fraction']})"
            )
        prev_n = res["n"]
        prev_frac = res["exact_fraction"]
        results.append(res)
    return results


def main():
    parser = argparse.ArgumentParser(description="Independent exact-integer verifier for Lean 4 Heilbronn certificates.")
    parser.add_argument(
        "cert_dir",
        nargs="?",
        default=str(Path(__file__).resolve().parent / "lean_certs"),
        help="Directory containing HeilbronnDiskN<n>.lean files.",
    )
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Allow verifying a subset of n instead of enforcing the full n=14..30 manifest.",
    )
    args = parser.parse_args()

    try:
        results = verify_directory(Path(args.cert_dir), allow_subset=args.allow_subset)
    except ValueError as exc:
        raise SystemExit(f"FAIL: {exc}")

    print(f"=== Independent Exact Integer Verification of {len(results)} Lean 4 Certificates ===")
    print(f"{'File':26s} | {'n':>2s} | {'Triples':>7s} | {'alpha_disk >= (floor)':>21s} | {'alpha/pi >=':>13s} | {'n^2*A':>7s} | Status")
    print("-" * 100)
    for res in results:
        print(
            f"{res['file']:26s} | {res['n']:2d} | {res['triples']:7d} | "
            f"{res['floor14']:>21s} | {res['ua10_floor']:>13s} | {res['n2_area']:7.3f} | PASS (0 sorry)"
        )
    print("-" * 100)
    print("ALL LEAN 4 CERTIFICATES PASSED 100% EXACT INTEGER VERIFICATION!")


if __name__ == "__main__":
    main()
