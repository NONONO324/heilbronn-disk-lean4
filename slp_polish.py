"""Trust-Region Sequential Linear Programming (SLP) exact minimax polisher for Heilbronn."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from verify import get_triples, triangle_areas_float


def slp_polish(
    points: np.ndarray,
    max_iters: int = 250,
    init_radius: float = 0.03,
    min_radius: float = 1e-11,
    active_k: int | None = None,
    triples: np.ndarray | None = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, float]:
    """
    Maximize min_{i<j<k} Area(p_i, p_j, p_k) over p in [0, 1]^2 using Trust-Region SLP.

    Linearizes the smallest active triangles at each step and solves a minimax LP via HiGHS.
    """
    pts = np.clip(np.asarray(points, dtype=np.float64).copy(), 0.0, 1.0)
    n = len(pts)
    if triples is None:
        triples = get_triples(n)
    num_triples = len(triples)
    if active_k is None:
        active_k = min(num_triples, max(200, 18 * n))

    def eval_all(p: np.ndarray):
        p0 = p[triples[:, 0]]
        p1 = p[triples[:, 1]]
        p2 = p[triples[:, 2]]
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        return det, 0.5 * np.abs(det)

    det, areas = eval_all(pts)
    best_area = float(np.min(areas))
    radius = init_radius

    # Objective: minimize -t (last variable index = 2*n)
    c = np.zeros(2 * n + 1, dtype=np.float64)
    c[-1] = -1.0

    for it in range(max_iters):
        if radius < min_radius:
            break

        # Pick active triangles: smallest active_k triangles
        if active_k < num_triples:
            act_idx = np.argpartition(areas, active_k - 1)[:active_k]
        else:
            act_idx = np.arange(num_triples)

        act_tri = triples[act_idx]
        act_det = det[act_idx]
        act_area = areas[act_idx]
        signs = np.where(act_det >= 0.0, 0.5, -0.5)

        i_idx = act_tri[:, 0]
        j_idx = act_tri[:, 1]
        k_idx = act_tri[:, 2]

        xi, yi = pts[i_idx, 0], pts[i_idx, 1]
        xj, yj = pts[j_idx, 0], pts[j_idx, 1]
        xk, yk = pts[k_idx, 0], pts[k_idx, 1]

        # Gradient of A_ijk = 0.5 * s * det wrt (xi, yi, xj, yj, xk, yk)
        g_xi = signs * (yj - yk)
        g_yi = signs * (xk - xj)
        g_xj = signs * (yk - yi)
        g_yj = signs * (xi - xk)
        g_xk = signs * (yi - yj)
        g_yk = signs * (xj - xi)

        m = len(act_idx)
        rows = np.repeat(np.arange(m, dtype=np.int32), 7)
        cols = np.empty(7 * m, dtype=np.int32)
        vals = np.empty(7 * m, dtype=np.float64)

        # Constraint: -grad . delta + t <= A_ijk(p)
        cols[0::7] = 2 * i_idx
        vals[0::7] = -g_xi
        cols[1::7] = 2 * i_idx + 1
        vals[1::7] = -g_yi
        cols[2::7] = 2 * j_idx
        vals[2::7] = -g_xj
        cols[3::7] = 2 * j_idx + 1
        vals[3::7] = -g_yj
        cols[4::7] = 2 * k_idx
        vals[4::7] = -g_xk
        cols[5::7] = 2 * k_idx + 1
        vals[5::7] = -g_yk
        cols[6::7] = 2 * n
        vals[6::7] = 1.0

        A_ub = csc_matrix((vals, (rows, cols)), shape=(m, 2 * n + 1))
        b_ub = act_area

        # Box + trust-region bounds on delta
        lb = np.maximum(-radius, -pts.reshape(-1))
        ub = np.minimum(radius, 1.0 - pts.reshape(-1))
        bounds = [(float(lb[d]), float(ub[d])) for d in range(2 * n)] + [(0.0, None)]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            radius *= 0.5
            continue

        delta = res.x[: 2 * n].reshape(n, 2)
        cand = np.clip(pts + delta, 0.0, 1.0)
        cand_det, cand_areas = eval_all(cand)
        cand_min = float(np.min(cand_areas))

        if cand_min > best_area + 1e-16:
            improvement = cand_min - best_area
            pts = cand
            det = cand_det
            areas = cand_areas
            best_area = cand_min
            # Adapt trust region
            step_norm = float(np.max(np.abs(delta)))
            if step_norm >= 0.9 * radius:
                radius = min(0.15, radius * 1.35)
            elif improvement < 1e-13 and radius < 1e-9:
                break
        else:
            radius *= 0.5

        if verbose and (it % 25 == 0):
            print(f"  [SLP it={it:3d}] area={best_area:.12f} radius={radius:.2e}")

    return pts, best_area


def slp_basin_hop(
    points: np.ndarray,
    hops: int = 12,
    kick_scale: float = 0.04,
    seed: int = 0,
    triples: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Run iterative kick + SLP polish to escape shallow local optima."""
    rng = np.random.default_rng(seed)
    n = len(points)
    if triples is None:
        triples = get_triples(n)

    best_pts, best_val = slp_polish(points, max_iters=180, active_k=240, triples=triples)
    cur_pts, cur_val = best_pts.copy(), best_val

    for h in range(hops):
        cand = cur_pts.copy()
        mode = h % 3
        if mode == 0:
            # Perturb 1-3 points involved in the smallest triangles
            areas = triangle_areas_float(cand, triples)
            worst_tri = triples[int(np.argmin(areas))]
            idx = rng.choice(worst_tri, size=rng.integers(1, 3), replace=False)
            cand[idx] = np.clip(cand[idx] + rng.normal(0.0, kick_scale * 2.0, size=(len(idx), 2)), 0.0, 1.0)
        elif mode == 1:
            # Global mild Gaussian kick
            cand = np.clip(cand + rng.normal(0.0, kick_scale * 0.6, size=(n, 2)), 0.0, 1.0)
        else:
            # Teleport one random point to a random position
            idx = int(rng.integers(0, n))
            cand[idx] = rng.random(2)

        pol_pts, pol_val = slp_polish(cand, max_iters=160, init_radius=0.05, active_k=240, triples=triples)
        if pol_val > best_val:
            best_pts, best_val = pol_pts, pol_val
            cur_pts, cur_val = pol_pts, pol_val
        elif pol_val > cur_val * 0.985:
            cur_pts, cur_val = pol_pts, pol_val

    # Final ultra-tight polish
    best_pts, best_val = slp_polish(best_pts, max_iters=400, init_radius=0.01, min_radius=1e-13, triples=triples)
    return best_pts, best_val


def polish_worker(args):
    """Top-level multiprocessing worker (imports only numpy/scipy, no torch!)."""
    pts, max_iters, init_radius, active_k = args
    return slp_polish(pts, max_iters=max_iters, init_radius=init_radius, active_k=active_k)


def basinhop_worker(args):
    """Top-level multiprocessing worker for basin-hopping (no torch!)."""
    pts, hops, kick_scale, seed = args
    return slp_basin_hop(pts, hops=hops, kick_scale=kick_scale, seed=seed)

