"""
Zero-dependency independent verifier for generated Lean 4 Heilbronn Unit Disk certificates (.lean).

Parses `S`, `B`, and `pts` directly out of each `.lean` file and checks using Python's
arbitrary-precision integer arithmetic:
  1. Every point satisfies X^2 + Y^2 <= S^2 strictly.
  2. Every triple 0 <= i < j < k < n satisfies |det(p_i, p_j, p_k)| >= B strictly.
  3. No `sorry` or `axiom` appears anywhere in the Lean proof file.
"""

from __future__ import annotations

import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import List, Tuple


def verify_lean_file(lean_path: Path) -> dict:
    text = lean_path.read_text(encoding="utf-8")

    # Safety check: no sorry / axiom outside comments
    code_no_comments = re.sub(r"/-.*?-/", "", text, flags=re.S)
    code_no_comments = re.sub(r"--.*", "", code_no_comments)
    if re.search(r"\b(sorry|axiom)\b", code_no_comments):
        raise ValueError(f"{lean_path.name}: contains forbidden 'sorry' or 'axiom'!")

    m_s = re.search(r"def\s+S\s*:\s*Int\s*:=\s*(\d+)", code_no_comments)
    m_b = re.search(r"def\s+B\s*:\s*Nat\s*:=\s*(\d+)", code_no_comments)
    m_pts = re.search(r"def\s+pts\s*:\s*List\s*\(Int\s*×\s*Int\)\s*:=\s*\[(.*?)\]", code_no_comments, flags=re.S)
    if not (m_s and m_b and m_pts):
        raise ValueError(f"{lean_path.name}: could not parse S, B, or pts!")

    S = int(m_s.group(1))
    B = int(m_b.group(1))
    S2 = S * S

    pts: List[Tuple[int, int]] = [
        (int(x), int(y)) for x, y in re.findall(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", m_pts.group(1))
    ]
    n = len(pts)
    if n < 3:
        raise ValueError(f"{lean_path.name}: fewer than 3 points ({n})")

    # 1. Exact integer disk check
    for idx, (x, y) in enumerate(pts):
        if x * x + y * y > S2:
            raise ValueError(f"{lean_path.name}: point {idx} = ({x}, {y}) outside X^2 + Y^2 <= S^2!")

    # 2. Exact integer triangle determinant check over all C(n, 3) triples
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
    frac = Fraction(B, 2 * S2)
    val = float(frac)
    return {
        "file": lean_path.name,
        "n": n,
        "triples": triples_checked,
        "B": B,
        "min_det": min_det,
        "exact_float": val,
        "unit_area_float": val / math.pi,
        "n2_area": val * n * n,
        "ok": True,
    }


def main():
    cert_dir = Path(sys.argv[1]) if len(sys.argv) >= 2 else (Path(__file__).resolve().parent / "lean_certs")
    files = sorted(cert_dir.glob("*.lean"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0)
    if not files:
        print(f"No .lean files found in {cert_dir}")
        raise SystemExit(1)

    print(f"=== Independent Exact Integer Verification of {len(files)} Lean 4 Certificates ===")
    print(f"{'File':26s} | {'n':>2s} | {'Triples':>7s} | {'alpha_disk (R=1)':>17s} | {'alpha/pi':>13s} | {'n^2*A':>7s} | Status")
    print("-" * 92)
    for f in files:
        res = verify_lean_file(f)
        print(
            f"{res['file']:26s} | {res['n']:2d} | {res['triples']:7d} | "
            f"{res['exact_float']:17.14f} | {res['unit_area_float']:13.10f} | {res['n2_area']:7.3f} | PASS (0 sorry)"
        )
    print("-" * 92)
    print("ALL LEAN 4 CERTIFICATES PASSED 100% EXACT INTEGER VERIFICATION!")


if __name__ == "__main__":
    main()
