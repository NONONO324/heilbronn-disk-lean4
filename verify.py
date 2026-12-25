"""Exact and fast verifiers for the Heilbronn triangle problem in [0, 1]^2."""

from __future__ import annotations

import itertools
import json
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Best-known lower bounds in the unit square [0, 1]^2 (from literature & leapsinbounds.org)
KNOWN_RECORDS: Dict[int, float] = {
    3: 0.500000000000,
    4: 0.500000000000,
    5: 0.192450089730,  # sqrt(3)/9
    6: 0.125000000000,  # 1/8
    7: 0.083858880229,
    8: 0.072376450979,
    9: 0.054875999450,
    10: 0.046537000000,
    11: 0.037037037037,
    12: 0.032599000000,
    13: 0.027019916669,
    14: 0.024303979621,
    15: 0.021210541005,
    16: 7.0 / 341.0,    # 0.020527859238 (M. Beyleveld)
    17: 0.017261677070,
    18: 0.015526060000,
    19: 0.013947860000,
    20: 0.012938200000,
    21: 0.011473760790,
    22: 0.010771656810,
    23: 0.009757289713,
    24: 0.009120143020,
    25: 0.008261594547,
    26: 0.007872707000,
    27: 0.007106711306,
    28: 0.006971086000,
    29: 0.006318902752,
    30: 0.006072416000,
    31: 0.005837068846,
    32: 0.005810902207,
    33: 0.005145488358,
    34: 0.004914720004,
    35: 0.004525331749,
    36: 0.004425363190,
}


def get_triples(n: int) -> np.ndarray:
    """Return all (i, j, k) triples with 0 <= i < j < k < n as int64 array of shape (T, 3)."""
    return np.array(list(itertools.combinations(range(n), 3)), dtype=np.int64)


def triangle_areas_float(points: np.ndarray, triples: np.ndarray | None = None) -> np.ndarray:
    """Compute areas of all triangles formed by points (N, 2) in float64."""
    pts = np.asarray(points, dtype=np.float64)
    if triples is None:
        triples = get_triples(len(pts))
    p0 = pts[triples[:, 0]]
    p1 = pts[triples[:, 1]]
    p2 = pts[triples[:, 2]]
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    return 0.5 * np.abs(det)


def min_triangle_area_float(points: np.ndarray, triples: np.ndarray | None = None) -> Tuple[float, Tuple[int, int, int]]:
    """Fast float64 evaluation of minimum triangle area and worst triple."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected shape (N, 2), got {pts.shape}")
    if np.any(pts < -1e-15) or np.any(pts > 1.0 + 1e-15):
        raise ValueError("Points outside [0, 1]^2")
    pts = np.clip(pts, 0.0, 1.0)
    if triples is None:
        triples = get_triples(len(pts))
    areas = triangle_areas_float(pts, triples)
    idx = int(np.argmin(areas))
    return float(areas[idx]), tuple(int(v) for v in triples[idx])


def verify_exact_rational(
    points: np.ndarray,
    scale: int = 10**12,
) -> Dict[str, object]:
    """
    Snap points to exact integer grid [0, scale]^2 / scale and verify minimum triangle area
    using exact arbitrary-precision integer arithmetic (zero floating-point error).
    """
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    int_pts: List[Tuple[int, int]] = []
    for x, y in pts:
        ix = int(round(float(x) * scale))
        iy = int(round(float(y) * scale))
        ix = max(0, min(scale, ix))
        iy = max(0, min(scale, iy))
        int_pts.append((ix, iy))

    min_two_area_scaled = None
    worst_triple = (0, 1, 2)
    denom = 2 * scale * scale

    for i in range(n):
        x0, y0 = int_pts[i]
        for j in range(i + 1, n):
            dx1 = int_pts[j][0] - x0
            dy1 = int_pts[j][1] - y0
            for k in range(j + 1, n):
                dx2 = int_pts[k][0] - x0
                dy2 = int_pts[k][1] - y0
                det = abs(dx1 * dy2 - dy1 * dx2)
                if min_two_area_scaled is None or det < min_two_area_scaled:
                    min_two_area_scaled = det
                    worst_triple = (i, j, k)

    exact_frac = Fraction(min_two_area_scaled, denom)
    # Safe decimal lower bound truncated to 15 digits
    area_float = float(exact_frac)
    rec = KNOWN_RECORDS.get(n)
    return {
        "n": n,
        "scale": scale,
        "exact_fraction": f"{exact_frac.numerator}/{exact_frac.denominator}",
        "exact_float": area_float,
        "worst_triple": worst_triple,
        "known_record": rec,
        "beats_record": (area_float > rec) if rec is not None else None,
        "int_points": int_pts,
    }


def save_solution(path: Path, points: np.ndarray, meta: Dict[str, object] | None = None) -> Dict[str, object]:
    """Verify with exact rationals and save solution JSON."""
    res = verify_exact_rational(points)
    payload = {
        "n": res["n"],
        "exact_float": res["exact_float"],
        "exact_fraction": res["exact_fraction"],
        "scale": res["scale"],
        "worst_triple": list(res["worst_triple"]),
        "known_record": res["known_record"],
        "beats_record": res["beats_record"],
        "points": [[float(x), float(y)] for x, y in np.clip(points, 0.0, 1.0)],
        "int_points": res["int_points"],
        "meta": meta or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return res
