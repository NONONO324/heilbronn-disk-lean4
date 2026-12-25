"""
5th-Generation C2-Symmetric (180-degree rotational) Heilbronn Hunter!

For ANY even n = 2m points in [0, 1]^2:
Each generator g_r = (u_r, v_r) generates 2 points:
  rot 0: (u_r, v_r)
  rot 1: (1 - u_r, 1 - v_r)

Key advantage over C4:
- Works for ALL even n (16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40...)
- Strictly generalizes C4 (allows diagonal/rectangular shear & stretching!)
- Cuts dimension in HALF (2m vars instead of 4m) -> blazingly fast C2-SLP + GPU mass sweep!
- Includes BOTH GPU C2 mass screening AND GPU C2-orbit Ruin-and-Recreate!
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
from verify import KNOWN_RECORDS, get_triples, save_solution, triangle_areas_float


def expand_c2(gens: np.ndarray) -> np.ndarray:
    """Expand m generator points (m, 2) into n = 2m points (2m, 2) with C2 symmetry."""
    out = np.empty((len(gens) * 2, 2), dtype=np.float64)
    out[0::2] = gens
    out[1::2] = 1.0 - gens
    return out


def slp_polish_c2(
    gens: np.ndarray,
    max_iters: int = 260,
    init_radius: float = 0.05,
    min_radius: float = 1e-12,
    active_k: int | None = None,
    triples: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Trust-Region SLP directly in 2m-dimensional C2 generator space."""
    g = np.clip(np.asarray(gens, dtype=np.float64).copy(), 0.0, 1.0)
    m = len(g)
    n = 2 * m
    if triples is None:
        triples = get_triples(n)
    num_triples = len(triples)
    if active_k is None:
        active_k = min(num_triples, max(240, 22 * m))

    def eval_all(g_cur: np.ndarray):
        pts = expand_c2(g_cur)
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

        # rot 0 (even idx): +1; rot 1 (odd idx): -1
        si = np.where((i_idx & 1) == 0, 1.0, -1.0)
        sj = np.where((j_idx & 1) == 0, 1.0, -1.0)
        sk = np.where((k_idx & 1) == 0, 1.0, -1.0)

        ri, rj, rk = i_idx >> 1, j_idx >> 1, k_idx >> 1

        K = len(act_idx)
        A = np.zeros((K, 2 * m + 1), dtype=np.float64)
        row_arange = np.arange(K)
        np.add.at(A, (row_arange, 2 * ri), -si * g_xi)
        np.add.at(A, (row_arange, 2 * ri + 1), -si * g_yi)
        np.add.at(A, (row_arange, 2 * rj), -sj * g_xj)
        np.add.at(A, (row_arange, 2 * rj + 1), -sj * g_yj)
        np.add.at(A, (row_arange, 2 * rk), -sk * g_xk)
        np.add.at(A, (row_arange, 2 * rk + 1), -sk * g_yk)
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


def c2_polish_worker(args):
    gens, max_iters, init_radius, active_k = args
    return slp_polish_c2(gens, max_iters=max_iters, init_radius=init_radius, active_k=active_k)


def gpu_c2_batch(
    m: int,
    batch_size: int = 2048,
    steps: int = 1800,
    seed: int = 1,
    init_override: np.ndarray | None = None,
    lr_start: float = 0.025,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-autograd cuBLAS SGEMM GPU optimizer directly in C2 generator space (B, m, 2)."""
    import torch

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n = 2 * m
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

    if init_override is not None:
        init_g = init_override.astype(np.float32)
        batch_size = len(init_g)
    else:
        rng = np.random.default_rng(seed)
        init_g = rng.uniform(0.0, 1.0, size=(batch_size, m, 2)).astype(np.float32)
        # Keep generators in lower half y <= 0.5 initially for canonical spread
        init_g[:, :, 1] *= 0.5
        # Boundary-biased mix: put 1-3 generators on bottom/left edges
        q1 = batch_size // 4
        q2 = batch_size // 2
        q3 = (batch_size * 3) // 4
        init_g[q1:q2, 0, 1] = 0.0
        if m >= 2:
            init_g[q2:q3, 0, 1] = 0.0
            init_g[q2:q3, 1, 0] = 0.0
        if m >= 3:
            init_g[q3:, 0, 1] = 0.0
            init_g[q3:, 1, 1] = 0.0
            init_g[q3:, 2, 0] = 0.0

    with torch.no_grad():
        g = torch.tensor(init_g, device=dev, dtype=torch.float32)
        m_buf = torch.zeros_like(g)
        v_buf = torch.zeros_like(g)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        est_area = 5.3 / (n * n)
        beta_start = 3.5 / est_area
        beta_end = 850.0 / est_area

        best_areas = torch.full((batch_size,), -1.0, device=dev, dtype=torch.float32)
        best_g = g.clone()
        pts = torch.empty((batch_size, n, 2), device=dev, dtype=torch.float32)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            lr = 0.00025 + 0.5 * (lr_start - 0.00025) * (1.0 + math.cos(math.pi * frac))
            beta = beta_start * ((beta_end / beta_start) ** frac)

            pts[:, 0::2, :] = g
            pts[:, 1::2, :] = 1.0 - g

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

            du = gx[:, 0::2] - gx[:, 1::2]
            dv = gy[:, 0::2] - gy[:, 1::2]
            grad = torch.stack([du, dv], dim=-1)

            m_buf.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            v_buf.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            step_size = lr / (1.0 - beta1**step)
            denom = (v_buf.sqrt() / math.sqrt(1.0 - beta2**step)).add_(eps)
            g.addcdiv_(m_buf, denom, value=step_size)
            g.clamp_(0.0, 1.0)

            if step % 30 == 0 or step == steps:
                improved = min_a > best_areas
                if improved.any():
                    best_areas[improved] = min_a[improved]
                    best_g[improved] = g[improved]

        return best_g.cpu().numpy().astype(np.float64), best_areas.cpu().numpy().astype(np.float64)


def sweep_c2(
    n: int,
    num_batches: int = 8,
    batch_size: int = 2048,
    gpu_steps: int = 1800,
    evo_rounds: int = 2,
    top_polish: int = 48,
    seed: int = 3000,
) -> None:
    from visualize import plot_configuration

    assert n % 2 == 0
    m = n // 2
    rec = KNOWN_RECORDS.get(n)
    workers = max(1, min(os.cpu_count() or 4, 12))
    triples_n = get_triples(n)
    act_k_fast = min(len(triples_n), max(240, 26 * m))
    act_k_full = min(len(triples_n), max(450, 40 * m))
    out_dir = Path(__file__).resolve().parent / "results"
    rng = np.random.default_rng(seed)

    t0 = time.time()
    print(f"\n=======================================================", flush=True)
    print(f"5th-Gen C2 SWEEP | n={n} (m={m} pairs) | {num_batches*batch_size:,} seeds | workers={workers}", flush=True)
    if rec:
        print(f"World record to beat: {rec:.12f} (H({n})*{n}^2 = {rec*n*n:.4f})", flush=True)

    pool_g: List[np.ndarray] = []
    pool_v: List[float] = []

    for b_idx in range(num_batches):
        tb = time.time()
        g_out, v_out = gpu_c2_batch(m, batch_size=batch_size, steps=gpu_steps, seed=seed + b_idx * 7919)
        ord_b = np.argsort(-v_out)
        for k in range(min(24, batch_size)):
            pool_g.append(g_out[ord_b[k]])
            pool_v.append(float(v_out[ord_b[k]]))
        cur_max = max(pool_v)
        gap = f" ({(cur_max / rec - 1) * 100:+.3f}%)" if rec else ""
        print(
            f"  [Batch {b_idx + 1:2d}/{num_batches} | {time.time() - tb:4.1f}s] "
            f"batch_top={v_out[ord_b[0]]:.10f} | running_gpu_best={cur_max:.10f}{gap}",
            flush=True,
        )

    order_all = np.argsort(-np.array(pool_v))
    to_polish = [pool_g[i] for i in order_all[: min(top_polish, len(pool_g))]]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        pol_res = list(ex.map(c2_polish_worker, [(g, 260, 0.05, act_k_fast) for g in to_polish]))
        pol_res.sort(key=lambda x: -x[1])

        elites: List[Tuple[float, np.ndarray]] = []
        for g_p, v_p in pol_res:
            if all(abs(v_p - ev) > 1e-7 for ev, _ in elites):
                elites.append((v_p, g_p))
                if len(elites) >= 12:
                    break

        print(f"  After Stage 1 C2-SLP | Top 5 unique C2 optima:", flush=True)
        for rank, (ev, _) in enumerate(elites[:5], 1):
            gap = f" ({(ev / rec - 1) * 100:+.4f}%)" if rec else ""
            mark = " *** BEATS WORLD RECORD! ***" if (rec and ev > rec) else ""
            print(f"    #{rank}: {ev:.12f}{gap}{mark}", flush=True)

        # Stage 2: Evolutionary GPU C2 Teleport/Mutation bursts from top elites!
        for er in range(1, evo_rounds + 1):
            te = time.time()
            evo_init = np.empty((batch_size, m, 2), dtype=np.float64)
            for b in range(batch_size):
                _, base = elites[b % len(elites)]
                cand = base.copy()
                mode = b % 4
                if mode == 0:
                    # Teleport 1 generator pair completely randomly!
                    idx = int(rng.integers(0, m))
                    cand[idx] = rng.random(2)
                elif mode == 1:
                    # Teleport 2 generator pairs!
                    picks = rng.choice(m, size=min(2, m), replace=False)
                    cand[picks] = rng.random((len(picks), 2))
                elif mode == 2:
                    # Medium global shake + 1 point strong kick
                    cand = np.clip(cand + rng.normal(0.0, 0.04, size=(m, 2)), 0.0, 1.0)
                    idx = int(rng.integers(0, m))
                    cand[idx] = np.clip(cand[idx] + rng.normal(0.0, 0.18, size=2), 0.0, 1.0)
                else:
                    # Diagonal / shear stretch (C2-preserving!)
                    sx, sy = rng.uniform(0.92, 1.08, size=2)
                    sh = rng.uniform(-0.08, 0.08)
                    c0 = cand - 0.5
                    cand = np.clip(np.stack([sx * c0[:, 0] + sh * c0[:, 1], sy * c0[:, 1]], axis=-1) + 0.5, 0.0, 1.0)
                evo_init[b] = cand

            eg_out, ev_out = gpu_c2_batch(m, steps=gpu_steps, init_override=evo_init, lr_start=0.02)
            ord_e = np.argsort(-ev_out)
            evo_tasks = [(eg_out[ord_e[i]], 260, 0.05, act_k_fast) for i in range(min(36, batch_size))]
            evo_res = list(ex.map(c2_polish_worker, evo_tasks))
            for g_p, v_p in evo_res:
                if all(abs(v_p - ev) > 1e-7 for ev, _ in elites):
                    elites.append((v_p, g_p))
            elites.sort(key=lambda x: -x[0])
            elites = elites[:12]
            gap = f" ({(elites[0][0] / rec - 1) * 100:+.4f}%)" if rec else ""
            mark = " *** BEATS WORLD RECORD! ***" if (rec and elites[0][0] > rec) else ""
            print(f"  [Evo Burst {er}/{evo_rounds} | {time.time() - te:4.1f}s] best={elites[0][0]:.12f}{gap}{mark}", flush=True)

    # Final ultra-tight C2 polish + asymmetric symmetry break on top 3
    best_val, best_pts, best_mode = -1.0, None, "c2"
    for idx_e, (_, eg) in enumerate(elites[:3]):
        eg_t, ev_t = slp_polish_c2(eg, max_iters=600, init_radius=0.01, min_radius=1e-13, active_k=act_k_full, triples=triples_n)
        pts_c2 = expand_c2(eg_t)
        if ev_t > best_val:
            best_val, best_pts, best_mode = ev_t, pts_c2, f"c2_elite{idx_e+1}"
        pts_free, val_free = slp_polish(pts_c2, max_iters=450, init_radius=0.015, min_radius=1e-13, triples=triples_n)
        if val_free > best_val + 1e-12:
            print(f"  [Symmetry Break elite #{idx_e+1}] {ev_t:.12f} -> {val_free:.12f}!", flush=True)
            best_val, best_pts, best_mode = val_free, pts_free, f"free_from_c2_elite{idx_e+1}"

    assert best_pts is not None
    sol_path = out_dir / f"c2_n{n}.json"
    img_path = out_dir / f"c2_n{n}.png"
    exact = save_solution(
        sol_path,
        best_pts,
        meta={"method": "c2_sweep", "mode": best_mode, "elapsed_sec": round(time.time() - t0, 2)},
    )
    plot_configuration(best_pts, img_path, title_extra=f"| {best_mode}")
    gap = f" ({(exact['exact_float'] / rec - 1) * 100:+.4f}%)" if rec else ""
    print(f"  >>> VERIFIED n={n}: {exact['exact_float']:.15f}{gap} | beats_record={exact['beats_record']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=int, nargs="+", default=[16, 18, 20])
    parser.add_argument("--batches", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--evo", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3000)
    args = parser.parse_args()

    for n_val in args.ns:
        bs = args.batch_size if n_val <= 26 else min(args.batch_size, 1024)
        sweep_c2(n=n_val, num_batches=args.batches, batch_size=bs, gpu_steps=args.steps, evo_rounds=args.evo, seed=args.seed + n_val * 43)
