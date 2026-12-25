"""
4th-Generation C4-Symmetric Heilbronn Record Hunter!

Exploits 90-degree rotational symmetry C4 for n = 4m points in [0, 1]^2:
Each generator g_r = (u_r, v_r) in [0, 1]^2 generates 4 points:
  rot 0: (u, v)
  rot 1: (1 - v, u)
  rot 2: (1 - u, 1 - v)
  rot 3: (v, 1 - u)

This cuts dimensionality by 4x (e.g., n=36 -> only 9 generator points = 18 vars!),
enabling exact C4-SLP in milliseconds + ultra-dense GPU C4-orbit teleportation!
Also supports optional final symmetry breaking (freeing all 4m points for asymmetric SLP).
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from slp_polish import slp_polish
from verify import KNOWN_RECORDS, get_triples, save_solution, triangle_areas_float


def expand_c4(gens: np.ndarray) -> np.ndarray:
    """Expand m generator points (m, 2) into n = 4m points (4m, 2) with C4 symmetry."""
    u = gens[:, 0]
    v = gens[:, 1]
    p0 = np.stack([u, v], axis=-1)
    p1 = np.stack([1.0 - v, u], axis=-1)
    p2 = np.stack([1.0 - u, 1.0 - v], axis=-1)
    p3 = np.stack([v, 1.0 - u], axis=-1)
    # Interleave so index 4*r + rot belongs to generator r, rotation rot
    out = np.empty((len(gens) * 4, 2), dtype=np.float64)
    out[0::4] = p0
    out[1::4] = p1
    out[2::4] = p2
    out[3::4] = p3
    return out


def slp_polish_c4(
    gens: np.ndarray,
    max_iters: int = 250,
    init_radius: float = 0.05,
    min_radius: float = 1e-12,
    active_k: int | None = None,
    triples: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """
    Trust-Region SLP directly in the 2m-dimensional C4 generator space!
    Only 2m + 1 LP variables -> blazingly fast even for n = 36 or 40!
    """
    g = np.clip(np.asarray(gens, dtype=np.float64).copy(), 0.0, 1.0)
    m = len(g)
    n = 4 * m
    if triples is None:
        triples = get_triples(n)
    num_triples = len(triples)
    if active_k is None:
        active_k = min(num_triples, max(240, 20 * m))

    # Precompute Jacobian mapping from (gx, gy) of point idx = 4*r + rot to generator r's (du, dv):
    # rot 0: p=(u, v)       -> dA/du = gx,  dA/dv = gy
    # rot 1: p=(1-v, u)     -> dA/du = gy,  dA/dv = -gx
    # rot 2: p=(1-u, 1-v)   -> dA/du = -gx, dA/dv = -gy
    # rot 3: p=(v, 1-u)     -> dA/du = -gy, dA/dv = gx
    def eval_all(g_cur: np.ndarray):
        pts = expand_c4(g_cur)
        p0 = pts[triples[:, 0]]
        p1 = pts[triples[:, 1]]
        p2 = pts[triples[:, 2]]
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        return pts, det, 0.5 * np.abs(det)

    pts, det, areas = eval_all(g)
    best_area = float(np.min(areas))
    radius = init_radius

    c = np.zeros(2 * m + 1, dtype=np.float64)
    c[-1] = -1.0

    def map_point_grad_to_gen(idx_arr: np.ndarray, gx_arr: np.ndarray, gy_arr: np.ndarray):
        gen_id = idx_arr >> 2
        rot = idx_arr & 3
        du = np.where(rot == 0, gx_arr, np.where(rot == 1, gy_arr, np.where(rot == 2, -gx_arr, -gy_arr)))
        dv = np.where(rot == 0, gy_arr, np.where(rot == 1, -gx_arr, np.where(rot == 2, -gy_arr, gx_arr)))
        return gen_id, du, dv

    for _ in range(max_iters):
        if radius < min_radius:
            break

        if active_k < num_triples:
            act_idx = np.argpartition(areas, active_k - 1)[:active_k]
        else:
            act_idx = np.arange(num_triples)

        act_tri = triples[act_idx]
        act_det = det[act_idx]
        act_area = areas[act_idx]
        signs = np.where(act_det >= 0.0, 0.5, -0.5)

        i_idx, j_idx, k_idx = act_tri[:, 0], act_tri[:, 1], act_tri[:, 2]
        xi, yi = pts[i_idx, 0], pts[i_idx, 1]
        xj, yj = pts[j_idx, 0], pts[j_idx, 1]
        xk, yk = pts[k_idx, 0], pts[k_idx, 1]

        g_xi, g_yi = signs * (yj - yk), signs * (xk - xj)
        g_xj, g_yj = signs * (yk - yi), signs * (xi - xk)
        g_xk, g_yk = signs * (yi - yj), signs * (xj - xi)

        ri, dui, dvi = map_point_grad_to_gen(i_idx, g_xi, g_yi)
        rj, duj, dvj = map_point_grad_to_gen(j_idx, g_xj, g_yj)
        rk, duk, dvk = map_point_grad_to_gen(k_idx, g_xk, g_yk)

        # Build dense A_ub (tiny: act_k x (2m+1), e.g., 240 x 19!)
        K = len(act_idx)
        A = np.zeros((K, 2 * m + 1), dtype=np.float64)
        row_arange = np.arange(K)
        np.add.at(A, (row_arange, 2 * ri), -dui)
        np.add.at(A, (row_arange, 2 * ri + 1), -dvi)
        np.add.at(A, (row_arange, 2 * rj), -duj)
        np.add.at(A, (row_arange, 2 * rj + 1), -dvj)
        np.add.at(A, (row_arange, 2 * rk), -duk)
        np.add.at(A, (row_arange, 2 * rk + 1), -dvk)
        A[:, 2 * m] = 1.0

        lb = np.maximum(-radius, -g.reshape(-1))
        ub = np.minimum(radius, 1.0 - g.reshape(-1))
        bounds = [(float(lb[d]), float(ub[d])) for d in range(2 * m)] + [(0.0, None)]

        res = linprog(c, A_ub=csc_matrix(A), b_ub=act_area, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            radius *= 0.5
            continue

        delta = res.x[: 2 * m].reshape(m, 2)
        cand = np.clip(g + delta, 0.0, 1.0)
        cand_pts, cand_det, cand_areas = eval_all(cand)
        cand_min = float(np.min(cand_areas))

        if cand_min > best_area + 1e-16:
            improvement = cand_min - best_area
            g = cand
            pts, det, areas = cand_pts, cand_det, cand_areas
            best_area = cand_min
            if float(np.max(np.abs(delta))) >= 0.9 * radius:
                radius = min(0.18, radius * 1.35)
            elif improvement < 1e-13 and radius < 1e-10:
                break
        else:
            radius *= 0.5

    return g, best_area


def c4_polish_worker(args):
    """Multiprocessing worker for C4 SLP polish (no torch import!)."""
    gens, max_iters, init_radius, active_k = args
    return slp_polish_c4(gens, max_iters=max_iters, init_radius=init_radius, active_k=active_k)


def gpu_c4_mass_screen(
    m: int,
    batch_size: int = 2048,
    steps: int = 1200,
    seed: int = 2026,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ultra-fast zero-autograd cuBLAS GPU optimizer directly in C4 generator space (B, m, 2)!
    Screens thousands of independent C4 topologies at target n = 4m in ~2-4 seconds on RTX 3080.
    """
    import math
    import torch

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n = 4 * m
    tri_np = np.array(list(itertools.combinations(range(n), 3)), dtype=np.int64)
    T = len(tri_np)
    ii = torch.tensor(tri_np[:, 0], device=dev, dtype=torch.long)
    jj = torch.tensor(tri_np[:, 1], device=dev, dtype=torch.long)
    kk = torch.tensor(tri_np[:, 2], device=dev, dtype=torch.long)

    arange_t = torch.arange(T, device=dev)
    Ei = torch.zeros((T, n), device=dev, dtype=torch.float32)
    Ej = torch.zeros((T, n), device=dev, dtype=torch.float32)
    Ek = torch.zeros((T, n), device=dev, dtype=torch.float32)
    Ei[arange_t, ii] = 1.0
    Ej[arange_t, jj] = 1.0
    Ek[arange_t, kk] = 1.0

    rng = np.random.default_rng(seed)
    init_g = rng.uniform(0.0, 0.5, size=(batch_size, m, 2)).astype(np.float32)
    # Bias 1 generator onto the boundary for half the batch
    init_g[: batch_size // 2, 0, 1] = 0.0

    with torch.no_grad():
        g = torch.tensor(init_g, device=dev, dtype=torch.float32)
        m_buf = torch.zeros_like(g)
        v_buf = torch.zeros_like(g)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        est_area = 5.2 / (n * n)
        beta_start = 4.0 / est_area
        beta_end = 450.0 / est_area

        best_areas = torch.full((batch_size,), -1.0, device=dev, dtype=torch.float32)
        best_g = g.clone()

        pts = torch.empty((batch_size, n, 2), device=dev, dtype=torch.float32)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            lr = 0.0005 + 0.5 * (0.025 - 0.0005) * (1.0 + math.cos(math.pi * frac))
            beta = beta_start * ((beta_end / beta_start) ** frac)

            u = g[:, :, 0]
            v = g[:, :, 1]
            pts[:, 0::4, 0] = u
            pts[:, 0::4, 1] = v
            pts[:, 1::4, 0] = 1.0 - v
            pts[:, 1::4, 1] = u
            pts[:, 2::4, 0] = 1.0 - u
            pts[:, 2::4, 1] = 1.0 - v
            pts[:, 3::4, 0] = v
            pts[:, 3::4, 1] = 1.0 - u

            xi, yi = pts[:, ii, 0], pts[:, ii, 1]
            xj, yj = pts[:, jj, 0], pts[:, jj, 1]
            xk, yk = pts[:, kk, 0], pts[:, kk, 1]

            det = (xj - xi) * (yk - yi) - (yj - yi) * (xk - xi)
            areas = 0.5 * torch.abs(det)

            min_a = areas.min(dim=1).values
            weights = torch.softmax(-beta * (areas - min_a.unsqueeze(1)), dim=1)
            w = weights * torch.where(det >= 0.0, 0.5, -0.5)

            gx = (w * (yj - yk)) @ Ei + (w * (yk - yi)) @ Ej + (w * (yi - yj)) @ Ek
            gy = (w * (xk - xj)) @ Ei + (w * (xi - xk)) @ Ej + (w * (xj - xi)) @ Ek

            # Exact chain rule from 4 rotated points back to generator (u, v)
            du = gx[:, 0::4] + gy[:, 1::4] - gx[:, 2::4] - gy[:, 3::4]
            dv = gy[:, 0::4] - gx[:, 1::4] - gy[:, 2::4] + gx[:, 3::4]
            grad = torch.stack([du, dv], dim=-1)

            m_buf.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            v_buf.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            step_size = lr / (1.0 - beta1**step)
            denom = (v_buf.sqrt() / math.sqrt(1.0 - beta2**step)).add_(eps)
            g.addcdiv_(m_buf, denom, value=step_size)
            g.clamp_(0.0, 1.0)

            if step % 25 == 0 or step == steps:
                improved = min_a > best_areas
                if improved.any():
                    best_areas[improved] = min_a[improved]
                    best_g[improved] = g[improved]

        return best_g.cpu().numpy().astype(np.float64), best_areas.cpu().numpy().astype(np.float64)


def run_c4_hunt(
    n: int = 20,
    grid_res: int = 129,
    beam_width: int = 6,
    rounds: int = 30,
    seed: int = 2026,
    break_sym_final: bool = True,
) -> None:
    assert n % 4 == 0, "C4 symmetry requires n to be a multiple of 4!"
    import torch
    from visualize import plot_configuration

    t0 = time.time()
    m_target = n // 4
    rec = KNOWN_RECORDS.get(n)
    workers = max(1, min(os.cpu_count() or 4, 12))
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== 4th-Gen C4-Symmetric Heilbronn Hunter | n={n} (m={m_target} generators) | workers={workers} ===", flush=True)
    if rec:
        print(f"Target world record: {rec:.12f} (H({n})*{n}^2 = {rec * n * n:.4f})", flush=True)

    # Fundamental domain for C4 is [0, 0.5] x [0, 0.5] (every C4 orbit has 1 representative in [0, 0.5] x [0, 0.5]
    # EXCEPT wait: (u, v) in [0, 0.5] x [0, 0.5] maps to:
    # rot 0: [0,0.5]x[0,0.5], rot 1: [0.5,1]x[0,0.5], rot 2: [0.5,1]x[0.5,1], rot 3: [0,0.5]x[0.5,1]!
    # That covers ALL of [0, 1]^2 cleanly with zero overlap!)
    xs = torch.linspace(0.0, 0.5, grid_res, device=dev, dtype=torch.float32)
    gx, gy = torch.meshgrid(xs, xs, indexing="ij")
    gx_flat = gx.reshape(-1)  # (G^2,)
    gy_flat = gy.reshape(-1)
    num_grid = gx_flat.shape[0]

    @torch.no_grad()
    def scan_c4_orbit_pockets(
        existing_gens: np.ndarray,
        top_k: int = 8,
        min_sep: float = 0.03,
        soft_beta: float = 0.0,
    ) -> List[Tuple[float, np.ndarray]]:
        """
        Scan [0, 0.5]^2 on GPU to find the best new C4 generator q=(u, v) whose 4-point orbit
        maximizes min triangle area (or soft-min if soft_beta > 0) with existing_gens!
        """
        step = 0.5 / (grid_res - 1)
        dx = float(rng.uniform(-0.45 * step, 0.45 * step))
        dy = float(rng.uniform(-0.45 * step, 0.45 * step))
        u = (gx_flat + dx).clamp(0.0, 0.5)
        v = (gy_flat + dy).clamp(0.0, 0.5)

        # Orbit of candidate q: q0=(u,v), q1=(1-v,u), q2=(1-u,1-v), q3=(v,1-u)
        # 1) Intra-orbit triangle (q0, q1, q2): area = (u - 0.5)^2 + (v - 0.5)^2
        best_score = (u - 0.5) ** 2 + (v - 0.5) ** 2

        if len(existing_gens) > 0:
            ex_pts = expand_c4(existing_gens)
            ex_t = torch.tensor(ex_pts, device=dev, dtype=torch.float32)  # (P, 2)
            P = ex_t.shape[0]

            # 2) Two new points + 1 old point: by C4 symmetry, check (q0, q1, p) and (q0, q2, p) for all p in ex_pts
            # Area(q0, q1, p) = 0.5 * |(q1x - q0x)(py - q0y) - (q1y - q0y)(px - q0x)|
            q0x, q0y = u, v
            q1x, q1y = 1.0 - v, u
            q2x, q2y = 1.0 - u, 1.0 - v

            d1x, d1y = q1x - q0x, q1y - q0y
            d2x, d2y = q2x - q0x, q2y - q0y

            # Chunk over grid
            chunk = 2048
            # Pairs of existing points for (q0, p_a, p_b)
            pairs = np.array(list(itertools.combinations(range(P), 2)), dtype=np.int64)
            pa = ex_t[torch.tensor(pairs[:, 0], device=dev, dtype=torch.long)]
            pb = ex_t[torch.tensor(pairs[:, 1], device=dev, dtype=torch.long)]
            A = -(pb[:, 1] - pa[:, 1])
            B = pb[:, 0] - pa[:, 0]
            C = pa[:, 0] * pb[:, 1] - pb[:, 0] * pa[:, 1]

            min_all = best_score.clone()
            for s in range(0, num_grid, chunk):
                e = min(num_grid, s + chunk)
                # (chunk, P) for (q0, q1, p)
                a01 = 0.5 * torch.abs(
                    d1x[s:e, None] * (ex_t[None, :, 1] - q0y[s:e, None])
                    - d1y[s:e, None] * (ex_t[None, :, 0] - q0x[s:e, None])
                )
                # (chunk, P) for (q0, q2, p)
                a02 = 0.5 * torch.abs(
                    d2x[s:e, None] * (ex_t[None, :, 1] - q0y[s:e, None])
                    - d2y[s:e, None] * (ex_t[None, :, 0] - q0x[s:e, None])
                )
                # (chunk, num_pairs) for (q0, pa, pb)
                a_pair = 0.5 * torch.abs(q0x[s:e, None] * A[None, :] + q0y[s:e, None] * B[None, :] + C[None, :])

                m_chunk = torch.minimum(
                    min_all[s:e],
                    torch.minimum(a01.min(dim=1).values, torch.minimum(a02.min(dim=1).values, a_pair.min(dim=1).values)),
                )
                if soft_beta > 0.0:
                    # Slight tie-break bonus using smooth softmin over smallest triangles
                    all_cat = torch.cat([a01, a02, a_pair], dim=1)
                    sm = m_chunk - torch.logsumexp(-soft_beta * (all_cat - m_chunk.unsqueeze(1)), dim=1) / soft_beta
                    min_all[s:e] = 0.7 * m_chunk + 0.3 * sm
                else:
                    min_all[s:e] = m_chunk
            best_score = min_all

        cand_count = min(num_grid, max(top_k * 80, 500))
        top_vals, top_idx = torch.topk(best_score, cand_count)
        tv = top_vals.cpu().numpy()
        tu = u[top_idx].cpu().numpy()
        tv_y = v[top_idx].cpu().numpy()

        chosen: List[Tuple[float, np.ndarray]] = []
        min_sep_sq = min_sep * min_sep
        for val, ux, vy in zip(tv, tu, tv_y):
            pos = np.array([float(ux), float(vy)], dtype=np.float64)
            if all(np.sum((pos - cp) ** 2) >= min_sep_sq for _, cp in chosen):
                chosen.append((float(val), pos))
                if len(chosen) >= top_k:
                    break
        return chosen

    # --- Stage 1: C4 Beam Build-up from m=1 (n=4) -> m_target (n=4*m_target) ---
    print(f"\n[Stage 1] C4 Beam Build-up (n=4 -> n={n}, beam={beam_width})...", flush=True)
    # Start with several distinct m=1 seeds (corner + boundary + interior)
    beam: List[Tuple[float, np.ndarray]] = [
        (0.5, np.array([[0.0, 0.0]], dtype=np.float64)),
        (0.32, np.array([[0.1, 0.0]], dtype=np.float64)),
        (0.25, np.array([[0.25, 0.0]], dtype=np.float64)),
    ]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for m in range(2, m_target + 1):
            k_pts = 4 * m
            act_k = min(len(get_triples(k_pts)), max(220, 24 * m))
            tasks = []
            for _, g_base in beam:
                spots = scan_c4_orbit_pockets(g_base, top_k=6, min_sep=0.035)
                for _, pos in spots:
                    cand = np.vstack([g_base, pos[None, :]])
                    tasks.append((cand, 180 if m < m_target else 280, 0.05, act_k))
            results = list(ex.map(c4_polish_worker, tasks))
            results.sort(key=lambda x: -x[1])

            new_beam: List[Tuple[float, np.ndarray]] = []
            for g_pol, val in results:
                if all(abs(val - b_val) > 1e-7 for b_val, _ in new_beam):
                    new_beam.append((val, g_pol))
                    if len(new_beam) >= beam_width:
                        break
            beam = new_beam if new_beam else [(v, g) for g, v in results[:beam_width]]
            rec_k = KNOWN_RECORDS.get(k_pts)
            rec_s = f" (rec={rec_k:.9f}, {(beam[0][0]/rec_k - 1)*100:+.2f}%)" if rec_k else ""
            print(f"  [C4 Buildup m={m:2d} -> n={k_pts:2d}] best={beam[0][0]:.10f}{rec_s}", flush=True)

        # --- Stage 1B: Mass Random GPU C4 Screening directly at target n = 4m ---
        triples_n = get_triples(n)
        act_k_fast = min(len(triples_n), max(240, 26 * m_target))
        act_k_full = min(len(triples_n), max(400, 40 * m_target))

        screen_batch = 2048 if n <= 28 else 1024
        print(f"\n[Stage 1B] GPU C4 Mass Screening ({screen_batch} random topologies directly at n={n})...", flush=True)
        ts = time.time()
        gpu_g, gpu_v = gpu_c4_mass_screen(m_target, batch_size=screen_batch, steps=1200, seed=seed + 77)
        ord_g = np.argsort(-gpu_v)
        print(f"  GPU screen done in {time.time() - ts:.1f}s | GPU top1={gpu_v[ord_g[0]]:.10f}", flush=True)

        screen_tasks = [(gpu_g[ord_g[i]], 240, 0.05, act_k_fast) for i in range(min(36, screen_batch))]
        screen_res = list(ex.map(c4_polish_worker, screen_tasks))
        screen_res.sort(key=lambda x: -x[1])
        rec_s = f" ({(screen_res[0][1]/rec - 1)*100:+.2f}%)" if rec else ""
        print(f"  Top GPU-screened C4 after SLP: {screen_res[0][1]:.10f}{rec_s}", flush=True)

        # Merge buildup + GPU-screened elites!
        combined = [(v, g.copy()) for v, g in beam] + [(v, g.copy()) for g, v in screen_res]
        combined.sort(key=lambda x: -x[0])
        elites: List[Tuple[float, np.ndarray]] = []
        for v, g in combined:
            if all(abs(v - ev) > 1e-7 for ev, _ in elites):
                elites.append((v, g))
                if len(elites) >= 10:
                    break
        best_val, best_gens = elites[0][0], elites[0][1].copy()

        out_dir = Path(__file__).resolve().parent / "results"
        sol_path = out_dir / f"c4_n{n}.json"
        img_path = out_dir / f"c4_n{n}.png"

        def save_ckpt(pts_full: np.ndarray, tag: str):
            res = save_solution(sol_path, pts_full, meta={"method": "c4_hunter", "tag": tag})
            plot_configuration(pts_full, img_path, title_extra=f"| C4-{tag}")
            return res

        save_ckpt(expand_c4(best_gens), "stage1")
        print(f"\n[Stage 2] Parallel C4 Ruin-and-Recreate ({rounds} rounds) | start={best_val:.12f}", flush=True)

        stagnation = 0
        cur_val, cur_gens = best_val, best_gens.copy()

        for r in range(1, rounds + 1):
            r_t0 = time.time()
            pts_cur = expand_c4(cur_gens)
            areas = triangle_areas_float(pts_cur, triples_n)
            tight_k = min(16, len(areas) - 1)
            tight_tris = triples_n[np.argpartition(areas, tight_k)[:tight_k]]
            hot_gens = list(dict.fromkeys(int(x) >> 2 for x in tight_tris.reshape(-1)))

            batch_cands: List[np.ndarray] = []
            if stagnation < 2:
                mode = "1-orb-tp"
                for g_drop in hot_gens:
                    rem = np.delete(cur_gens, g_drop, axis=0)
                    spots = scan_c4_orbit_pockets(rem, top_k=6, min_sep=0.03)
                    # Fold old_pos into [0,0.5]^2 via C4 rotation for true anti-return distance
                    ox, oy = cur_gens[g_drop]
                    rot_pts = np.array([[ox, oy], [1 - oy, ox], [1 - ox, 1 - oy], [oy, 1 - ox]])
                    far = [s for s in spots if np.min(np.linalg.norm(rot_pts - s[1], axis=1)) > 0.045]
                    for _, pos in (far[:3] if far else spots[:2]):
                        batch_cands.append(np.vstack([rem, pos[None, :]]))
                        if len(batch_cands) >= workers:
                            break
                    if len(batch_cands) >= workers:
                        break
            else:
                k_ruin = 2 if stagnation < 5 else min(3, m_target - 1)
                mode = f"{k_ruin}-orb-ruin"
                for w_i in range(workers):
                    base_g = cur_gens if (w_i < workers - 4 or len(elites) < 2) else elites[w_i % len(elites)][1]
                    drop_set = [int(rng.choice(hot_gens[: min(4, len(hot_gens))]))] if w_i % 3 != 2 else [int(rng.integers(0, m_target))]
                    pool = [idx for idx in range(m_target) if idx not in drop_set]
                    extra = rng.choice(pool, size=k_ruin - 1, replace=False)
                    drop_set.extend(int(x) for x in extra)
                    old_removed = base_g[drop_set]
                    rem = np.delete(base_g, drop_set, axis=0)

                    s_beta = (40.0 * n * n / 5.0) if (w_i % 2 == 1) else 0.0
                    for step_ins in range(k_ruin):
                        if w_i >= workers - 2 and step_ins == 0:
                            # Pure random jump for 2 workers to discover completely new basins
                            pos = rng.uniform(0.0, 0.5, size=2)
                        else:
                            spots = scan_c4_orbit_pockets(rem, top_k=6, min_sep=0.03, soft_beta=s_beta)
                            if w_i % 2 == 0:
                                # Anti-return filter: avoid dropping back on removed orbit
                                far_s = [
                                    s for s in spots
                                    if all(
                                        min(
                                            np.linalg.norm(s[1] - np.array([ox, oy])),
                                            np.linalg.norm(s[1] - np.array([1 - oy, ox])),
                                            np.linalg.norm(s[1] - np.array([1 - ox, 1 - oy])),
                                            np.linalg.norm(s[1] - np.array([oy, 1 - ox])),
                                        ) > 0.04
                                        for ox, oy in old_removed
                                    )
                                ]
                                use_s = far_s if far_s else spots
                            else:
                                use_s = spots
                            pick = 0 if (w_i < 2) else int(rng.integers(0, min(4, len(use_s))))
                            pos = use_s[pick][1]
                        rem = np.vstack([rem, pos[None, :]])
                    batch_cands.append(rem)

            # Also add 2 perturbed-elite candidates every round for extra exploration
            while len(batch_cands) < workers:
                base_g = elites[int(rng.integers(0, len(elites)))][1].copy()
                base_g = np.clip(base_g + rng.normal(0.0, 0.04, size=base_g.shape), 0.0, 1.0)
                batch_cands.append(base_g)

            tasks = [(c, 220, 0.05, act_k_fast) for c in batch_cands[:workers]]
            results = list(ex.map(c4_polish_worker, tasks))
            results.sort(key=lambda x: -x[1])
            top_gens, top_val = results[0]

            # Update elite archive
            for g_res, v_res in results[:3]:
                if all(abs(v_res - ev) > 1e-7 for ev, _ in elites):
                    elites.append((v_res, g_res.copy()))
            elites.sort(key=lambda x: -x[0])
            elites = elites[:8]

            improved = False
            if top_val > best_val + 1e-11:
                top_gens, top_val = slp_polish_c4(top_gens, max_iters=450, init_radius=0.015, active_k=act_k_full, triples=triples_n)
                best_val, best_gens = top_val, top_gens.copy()
                cur_val, cur_gens = top_val, top_gens.copy()
                stagnation = 0
                improved = True
                save_ckpt(expand_c4(best_gens), f"r{r}_{mode}")
            elif top_val > cur_val + 1e-11:
                cur_val, cur_gens = top_val, top_gens.copy()
                stagnation = 0
            else:
                stagnation += 1
                if stagnation >= 4 and top_val > best_val * 0.94:
                    cur_val, cur_gens = top_val, top_gens.copy()
                elif stagnation >= 10:
                    # Switch trajectory to another elite or restart from best
                    pick_e = elites[int(rng.integers(0, min(4, len(elites))))]
                    cur_val, cur_gens = pick_e[0], pick_e[1].copy()
                    stagnation = 2

            gap = f" ({(best_val / rec - 1) * 100:+.3f}% vs rec)" if rec else ""
            star = " *** NEW BEST ***" if improved else ""
            beat = " [!!! WORLD RECORD !!!]" if (rec and best_val > rec) else ""
            print(
                f"  [Round {r:2d}/{rounds} | {mode:10s} | {time.time() - r_t0:4.1f}s] "
                f"top={top_val:.10f} | best={best_val:.10f}{gap}{star}{beat}",
                flush=True,
            )

    # Final ultra-tight C4 polish
    best_gens, best_val = slp_polish_c4(best_gens, max_iters=600, init_radius=0.01, min_radius=1e-13, active_k=act_k_full, triples=triples_n)
    final_pts = expand_c4(best_gens)
    final_val = best_val

    # Optional Stage 3: Break C4 symmetry & polish all 4m points freely!
    if break_sym_final:
        print(f"\n[Stage 3] Breaking C4 symmetry -> Free asymmetric SLP polish on all {n} points...", flush=True)
        free_pts, free_val = slp_polish(final_pts, max_iters=500, init_radius=0.015, min_radius=1e-13, triples=triples_n)
        if free_val > final_val + 1e-12:
            print(f"  Asymmetric freedom gained +{(free_val / final_val - 1) * 100:.4f}% -> {free_val:.12f}!", flush=True)
            final_pts, final_val = free_pts, free_val
        else:
            print(f"  C4 symmetric optimum is already locally optimal under asymmetric perturbations.", flush=True)

    exact_res = save_ckpt(final_pts, "final")
    print("\n================ FINAL VERIFIED RESULT ================", flush=True)
    print(f"n            : {n}")
    print(f"exact_float  : {exact_res['exact_float']:.15f}")
    print(f"known_record : {exact_res['known_record']}")
    print(f"beats_record : {exact_res['beats_record']}")
    if rec:
        print(f"diff vs rec  : {(exact_res['exact_float'] / rec - 1) * 100:+.4f}%")
    print(f"elapsed      : {time.time() - t0:.1f}s")
    print(f"saved JSON   : {sol_path.resolve()}")
    print(f"saved PNG    : {img_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--grid", type=int, default=129)
    parser.add_argument("--beam", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    run_c4_hunt(n=args.n, grid_res=args.grid, beam_width=args.beam, rounds=args.rounds, seed=args.seed)
