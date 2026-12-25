"""
6th-Generation Klein Four-Group Symmetry (V4_diag & V4_axis) GPU Sweep + Exact SLP!

Exploits the two reflectional 4-fold symmetry groups of the unit square [0, 1]^2:
1) V4_diag: (u, v), (v, u), (1-u, 1-v), (1-v, 1-u)  [tilted 45-deg rectangles!]
   - For n = 4m: m free generators (2m variables!)
   - For n = 4m + 2: m free generators + 1 diagonal pair (t, t), (1-t, 1-t) (2m + 1 variables!)
2) V4_axis: (u, v), (1-u, v), (u, 1-v), (1-u, 1-v)  [axis-aligned rectangles!]
   - For n = 4m: m free generators (2m variables!)
   - For n = 4m + 2: m free generators + 1 axis pair (0.5, t), (0.5, 1-t) (2m + 1 variables!)
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from slp_polish import slp_polish
from verify import KNOWN_RECORDS, get_triples, save_solution


def expand_v4(params: np.ndarray, n: int, group: str) -> np.ndarray:
    """Expand parameter vector of length (2m) or (2m+1) into n points."""
    m = n // 4
    has_pair = (n % 4) == 2
    g = params[: 2 * m].reshape(m, 2)
    u, v = g[:, 0], g[:, 1]
    out = np.empty((n, 2), dtype=np.float64)
    if group == "v4_diag":
        out[0 : 4 * m : 4] = np.stack([u, v], axis=-1)
        out[1 : 4 * m : 4] = np.stack([v, u], axis=-1)
        out[2 : 4 * m : 4] = np.stack([1.0 - u, 1.0 - v], axis=-1)
        out[3 : 4 * m : 4] = np.stack([1.0 - v, 1.0 - u], axis=-1)
        if has_pair:
            t = float(params[2 * m])
            out[4 * m] = [t, t]
            out[4 * m + 1] = [1.0 - t, 1.0 - t]
    else:  # v4_axis
        out[0 : 4 * m : 4] = np.stack([u, v], axis=-1)
        out[1 : 4 * m : 4] = np.stack([1.0 - u, v], axis=-1)
        out[2 : 4 * m : 4] = np.stack([u, 1.0 - v], axis=-1)
        out[3 : 4 * m : 4] = np.stack([1.0 - u, 1.0 - v], axis=-1)
        if has_pair:
            t = float(params[2 * m])
            out[4 * m] = [0.5, t]
            out[4 * m + 1] = [0.5, 1.0 - t]
    return out


def slp_polish_v4(
    params: np.ndarray,
    n: int,
    group: str,
    max_iters: int = 260,
    init_radius: float = 0.05,
    min_radius: float = 1e-12,
    active_k: int | None = None,
    triples: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    p = np.clip(np.asarray(params, dtype=np.float64).copy(), 0.0, 1.0)
    m = n // 4
    has_pair = (n % 4) == 2
    D = 2 * m + (1 if has_pair else 0)
    if triples is None:
        triples = get_triples(n)
    num_triples = len(triples)
    if active_k is None:
        active_k = min(num_triples, max(240, 26 * m))

    def eval_all(p_cur: np.ndarray):
        pts = expand_v4(p_cur, n, group)
        p0 = pts[triples[:, 0]]
        p1 = pts[triples[:, 1]]
        p2 = pts[triples[:, 2]]
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        return pts, det, 0.5 * np.abs(det)

    pts, det, areas = eval_all(p)
    best_area = float(np.min(areas))
    radius = init_radius

    c = np.zeros(D + 1, dtype=np.float64)
    c[-1] = -1.0

    def add_grad(A_mat: np.ndarray, rows: np.ndarray, idx_arr: np.ndarray, gx: np.ndarray, gy: np.ndarray):
        in_quad = idx_arr < 4 * m
        if np.any(in_quad):
            r_q = rows[in_quad]
            id_q = idx_arr[in_quad]
            gx_q, gy_q = gx[in_quad], gy[in_quad]
            orb = id_q >> 2
            rot = id_q & 3
            if group == "v4_diag":
                # 0:(u,v), 1:(v,u), 2:(1-u,1-v), 3:(1-v,1-u)
                du = np.where(rot == 0, gx_q, np.where(rot == 1, gy_q, np.where(rot == 2, -gx_q, -gy_q)))
                dv = np.where(rot == 0, gy_q, np.where(rot == 1, gx_q, np.where(rot == 2, -gy_q, -gx_q)))
            else:
                # 0:(u,v), 1:(1-u,v), 2:(u,1-v), 3:(1-u,1-v)
                du = np.where((rot == 0) | (rot == 2), gx_q, -gx_q)
                dv = np.where((rot == 0) | (rot == 1), gy_q, -gy_q)
            np.add.at(A_mat, (r_q, 2 * orb), -du)
            np.add.at(A_mat, (r_q, 2 * orb + 1), -dv)
        if has_pair:
            in_pair = ~in_quad
            if np.any(in_pair):
                r_p = rows[in_pair]
                id_p = idx_arr[in_pair]
                gx_p, gy_p = gx[in_pair], gy[in_pair]
                sgn = np.where(id_p == 4 * m, 1.0, -1.0)
                if group == "v4_diag":
                    dt = sgn * (gx_p + gy_p)
                else:
                    dt = sgn * gy_p
                np.add.at(A_mat, (r_p, 2 * m), -dt)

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

        K = len(act_idx)
        A = np.zeros((K, D + 1), dtype=np.float64)
        rows = np.arange(K)
        add_grad(A, rows, i_idx, signs * (yj - yk), signs * (xk - xj))
        add_grad(A, rows, j_idx, signs * (yk - yi), signs * (xi - xk))
        add_grad(A, rows, k_idx, signs * (yi - yj), signs * (xj - xi))
        A[:, D] = 1.0

        lb = np.maximum(-radius, -p)
        ub = np.minimum(radius, 1.0 - p)
        bounds = [(float(lb[d]), float(ub[d])) for d in range(D)] + [(0.0, None)]

        res = linprog(c, A_ub=csc_matrix(A), b_ub=act_area, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            radius *= 0.5
            continue

        delta = res.x[:D]
        cand = np.clip(p + delta, 0.0, 1.0)
        cand_pts, cand_det, cand_areas = eval_all(cand)
        cand_min = float(np.min(cand_areas))
        if cand_min > best_area + 1e-16:
            improvement = cand_min - best_area
            p = cand
            pts, det, areas = cand_pts, cand_det, cand_areas
            best_area = cand_min
            if float(np.max(np.abs(delta))) >= 0.9 * radius:
                radius = min(0.18, radius * 1.35)
            elif improvement < 1e-13 and radius < 1e-10:
                break
        else:
            radius *= 0.5

    return p, best_area


def v4_polish_worker(args):
    params, n, group, max_iters, init_radius, active_k = args
    return slp_polish_v4(params, n, group, max_iters=max_iters, init_radius=init_radius, active_k=active_k)


def gpu_v4_batch(
    n: int,
    group: str,
    batch_size: int = 2048,
    steps: int = 1600,
    seed: int = 1,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    m = n // 4
    has_pair = (n % 4) == 2
    D = 2 * m + (1 if has_pair else 0)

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
    init_p = rng.uniform(0.0, 1.0, size=(batch_size, D)).astype(np.float32)
    # Put 1-2 generators on boundary for half the batch
    init_p[batch_size // 3 : (2 * batch_size) // 3, 1] = 0.0
    if m >= 2:
        init_p[(2 * batch_size) // 3 :, 1] = 0.0
        init_p[(2 * batch_size) // 3 :, 3] = 0.0

    with torch.no_grad():
        p = torch.tensor(init_p, device=dev, dtype=torch.float32)
        m_buf = torch.zeros_like(p)
        v_buf = torch.zeros_like(p)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        est_area = 5.3 / (n * n)
        beta_start = 3.5 / est_area
        beta_end = 800.0 / est_area

        best_areas = torch.full((batch_size,), -1.0, device=dev, dtype=torch.float32)
        best_p = p.clone()
        pts = torch.empty((batch_size, n, 2), device=dev, dtype=torch.float32)
        grad = torch.empty_like(p)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            lr = 0.0003 + 0.5 * (0.025 - 0.0003) * (1.0 + math.cos(math.pi * frac))
            beta = beta_start * ((beta_end / beta_start) ** frac)

            u = p[:, 0 : 2 * m : 2]
            v = p[:, 1 : 2 * m : 2]
            if group == "v4_diag":
                pts[:, 0 : 4 * m : 4, 0] = u
                pts[:, 0 : 4 * m : 4, 1] = v
                pts[:, 1 : 4 * m : 4, 0] = v
                pts[:, 1 : 4 * m : 4, 1] = u
                pts[:, 2 : 4 * m : 4, 0] = 1.0 - u
                pts[:, 2 : 4 * m : 4, 1] = 1.0 - v
                pts[:, 3 : 4 * m : 4, 0] = 1.0 - v
                pts[:, 3 : 4 * m : 4, 1] = 1.0 - u
                if has_pair:
                    t = p[:, 2 * m]
                    pts[:, 4 * m, 0] = t
                    pts[:, 4 * m, 1] = t
                    pts[:, 4 * m + 1, 0] = 1.0 - t
                    pts[:, 4 * m + 1, 1] = 1.0 - t
            else:
                pts[:, 0 : 4 * m : 4, 0] = u
                pts[:, 0 : 4 * m : 4, 1] = v
                pts[:, 1 : 4 * m : 4, 0] = 1.0 - u
                pts[:, 1 : 4 * m : 4, 1] = v
                pts[:, 2 : 4 * m : 4, 0] = u
                pts[:, 2 : 4 * m : 4, 1] = 1.0 - v
                pts[:, 3 : 4 * m : 4, 0] = 1.0 - u
                pts[:, 3 : 4 * m : 4, 1] = 1.0 - v
                if has_pair:
                    t = p[:, 2 * m]
                    pts[:, 4 * m, 0] = 0.5
                    pts[:, 4 * m, 1] = t
                    pts[:, 4 * m + 1, 0] = 0.5
                    pts[:, 4 * m + 1, 1] = 1.0 - t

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

            if group == "v4_diag":
                du = gx[:, 0 : 4 * m : 4] + gy[:, 1 : 4 * m : 4] - gx[:, 2 : 4 * m : 4] - gy[:, 3 : 4 * m : 4]
                dv = gy[:, 0 : 4 * m : 4] + gx[:, 1 : 4 * m : 4] - gy[:, 2 : 4 * m : 4] - gx[:, 3 : 4 * m : 4]
                grad[:, 0 : 2 * m : 2] = du
                grad[:, 1 : 2 * m : 2] = dv
                if has_pair:
                    grad[:, 2 * m] = (gx[:, 4 * m] + gy[:, 4 * m]) - (gx[:, 4 * m + 1] + gy[:, 4 * m + 1])
            else:
                du = gx[:, 0 : 4 * m : 4] - gx[:, 1 : 4 * m : 4] + gx[:, 2 : 4 * m : 4] - gx[:, 3 : 4 * m : 4]
                dv = gy[:, 0 : 4 * m : 4] + gy[:, 1 : 4 * m : 4] - gy[:, 2 : 4 * m : 4] - gy[:, 3 : 4 * m : 4]
                grad[:, 0 : 2 * m : 2] = du
                grad[:, 1 : 2 * m : 2] = dv
                if has_pair:
                    grad[:, 2 * m] = gy[:, 4 * m] - gy[:, 4 * m + 1]

            m_buf.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            v_buf.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            step_size = lr / (1.0 - beta1**step)
            denom = (v_buf.sqrt() / math.sqrt(1.0 - beta2**step)).add_(eps)
            p.addcdiv_(m_buf, denom, value=step_size)
            p.clamp_(0.0, 1.0)

            if step % 30 == 0 or step == steps:
                improved = min_a > best_areas
                if improved.any():
                    best_areas[improved] = min_a[improved]
                    best_p[improved] = p[improved]

        return best_p.cpu().numpy().astype(np.float64), best_areas.cpu().numpy().astype(np.float64)


def run_v4_sweep(ns: List[int], batches: int = 4, batch_size: int = 2048, steps: int = 1600, seed: int = 5000):
    from visualize import plot_configuration

    workers = max(1, min(os.cpu_count() or 4, 12))
    out_dir = Path(__file__).resolve().parent / "results"

    for n in ns:
        assert n % 2 == 0
        rec = KNOWN_RECORDS.get(n)
        triples_n = get_triples(n)
        act_k = min(len(triples_n), max(240, 26 * (n // 4)))
        print(f"\n================ V4 SWEEP n={n} (rec={rec}) ================", flush=True)

        best_overall_val = -1.0
        best_overall_pts = None
        best_overall_tag = ""

        for group in ["v4_diag", "v4_axis"]:
            t0 = time.time()
            pool_p, pool_v = [], []
            for b in range(batches):
                p_out, v_out = gpu_v4_batch(n, group, batch_size=batch_size, steps=steps, seed=seed + n * 101 + b * 7919 + (0 if group == "v4_diag" else 555))
                ord_b = np.argsort(-v_out)
                for k in range(16):
                    pool_p.append(p_out[ord_b[k]])
                    pool_v.append(float(v_out[ord_b[k]]))

            ord_all = np.argsort(-np.array(pool_v))
            tasks = [(pool_p[i], n, group, 260, 0.05, act_k) for i in ord_all[:36]]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                res = list(ex.map(v4_polish_worker, tasks))
            res.sort(key=lambda x: -x[1])
            top_p, top_v = slp_polish_v4(res[0][0], n, group, max_iters=500, init_radius=0.01, min_radius=1e-13, triples=triples_n)
            pts_full = expand_v4(top_p, n, group)
            # Also try free asymmetric SLP!
            pts_free, val_free = slp_polish(pts_full, max_iters=400, init_radius=0.015, min_radius=1e-13, triples=triples_n)
            tag = group
            if val_free > top_v + 1e-12:
                top_v, pts_full, tag = val_free, pts_free, f"{group}+free"

            gap = f" ({(top_v / rec - 1) * 100:+.4f}%)" if rec else ""
            mark = " *** WORLD RECORD!!! ***" if (rec and top_v > rec) else ""
            print(f"  [{group:7s} | {time.time()-t0:4.1f}s] best={top_v:.12f}{gap}{mark}", flush=True)
            if top_v > best_overall_val:
                best_overall_val, best_overall_pts, best_overall_tag = top_v, pts_full, tag

        assert best_overall_pts is not None
        sol_path = out_dir / f"v4_n{n}.json"
        img_path = out_dir / f"v4_n{n}.png"
        exact = save_solution(sol_path, best_overall_pts, meta={"method": "v4_sweep", "tag": best_overall_tag})
        plot_configuration(best_overall_pts, img_path, title_extra=f"| {best_overall_tag}")
        if exact["beats_record"]:
            print(f"  >>> !!! EXACT RATIONAL WORLD RECORD FOR n={n}: {exact['exact_float']:.15f} > {rec} !!!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=int, nargs="+", default=[16, 18, 20, 22, 24, 26])
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1600)
    args = parser.parse_args()
    run_v4_sweep(args.ns, batches=args.batches, batch_size=args.batch_size, steps=args.steps)
