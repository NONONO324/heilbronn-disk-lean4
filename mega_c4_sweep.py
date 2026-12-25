"""
Mega GPU C4 Mass-Sweep + Asymmetric Symmetry-Breaking + Drop-1 Odd-n Attack!

Leverages RTX 3080 cuBLAS SGEMM to screen 16,384+ independent C4 topologies in ~25 seconds,
polishes top unique candidates across 12 CPU cores with exact C4-SLP,
tests asymmetric symmetry breaking (freeing all n points),
and automatically attacks (n - 1) by dropping 1 point from the best C4(n) champions!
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

from c4_hunter import c4_polish_worker, expand_c4, slp_polish_c4
from slp_polish import polish_worker, slp_polish
from verify import KNOWN_RECORDS, get_triples, min_triangle_area_float, save_solution


def gpu_c4_batch_diverse(
    m: int,
    batch_size: int = 2048,
    steps: int = 1800,
    seed: int = 1,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    """Diverse multi-strategy GPU C4 optimizer (zero-autograd cuBLAS SGEMM)."""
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

    # Strategy mix across batch:
    # 0..25%: pure uniform [0, 0.5]^2
    # 25..55%: 1 generator on boundary y=0, rest uniform
    q1 = batch_size // 4
    q2 = (batch_size * 55) // 100
    q3 = (batch_size * 80) // 100
    init_g[q1:q2, 0, 1] = 0.0
    # 55..80%: 2 generators on boundary y=0 (different x), rest uniform
    if m >= 2:
        init_g[q2:q3, 0, 1] = 0.0
        init_g[q2:q3, 1, 1] = 0.0
    # 80..100%: stratified radii from center (0.5, 0.5) in quadrant [0, 0.5]^2
    n_rad = batch_size - q3
    if n_rad > 0:
        radii = np.linspace(0.08, 0.65, m, dtype=np.float32)[None, :] + rng.uniform(-0.04, 0.04, size=(n_rad, m)).astype(np.float32)
        angles = rng.uniform(0.0, 0.5 * math.pi, size=(n_rad, m)).astype(np.float32)
        ux = np.clip(0.5 - radii * np.cos(angles), 0.0, 0.5)
        vy = np.clip(0.5 - radii * np.sin(angles), 0.0, 0.5)
        init_g[q3:, :, 0] = ux
        init_g[q3:, :, 1] = vy

    with torch.no_grad():
        g = torch.tensor(init_g, device=dev, dtype=torch.float32)
        m_buf = torch.zeros_like(g)
        v_buf = torch.zeros_like(g)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        est_area = 5.3 / (n * n)
        beta_start = 3.5 / est_area
        beta_end = 800.0 / est_area

        best_areas = torch.full((batch_size,), -1.0, device=dev, dtype=torch.float32)
        best_g = g.clone()
        pts = torch.empty((batch_size, n, 2), device=dev, dtype=torch.float32)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            lr = 0.00025 + 0.5 * (0.025 - 0.00025) * (1.0 + math.cos(math.pi * frac))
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

            du = gx[:, 0::4] + gy[:, 1::4] - gx[:, 2::4] - gy[:, 3::4]
            dv = gy[:, 0::4] - gx[:, 1::4] - gy[:, 2::4] + gx[:, 3::4]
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


def sweep_n(
    n: int,
    num_batches: int = 8,
    batch_size: int = 2048,
    gpu_steps: int = 1800,
    top_polish: int = 48,
    also_attack_drop1: bool = True,
    seed: int = 1000,
) -> None:
    from visualize import plot_configuration

    assert n % 4 == 0
    m = n // 4
    rec = KNOWN_RECORDS.get(n)
    workers = max(1, min(os.cpu_count() or 4, 12))
    triples_n = get_triples(n)
    act_k_fast = min(len(triples_n), max(240, 28 * m))
    act_k_full = min(len(triples_n), max(420, 42 * m))
    out_dir = Path(__file__).resolve().parent / "results"

    t0 = time.time()
    total_seeds = num_batches * batch_size
    print(f"\n=======================================================", flush=True)
    print(f"MEGA C4 SWEEP | n={n} (m={m}) | {total_seeds:,} topologies | workers={workers}", flush=True)
    if rec:
        print(f"World record to beat: {rec:.12f} (H({n})*{n}^2 = {rec*n*n:.4f})", flush=True)

    pool_g: List[np.ndarray] = []
    pool_v: List[float] = []

    for b_idx in range(num_batches):
        tb = time.time()
        g_out, v_out = gpu_c4_batch_diverse(m, batch_size=batch_size, steps=gpu_steps, seed=seed + b_idx * 9973)
        ord_b = np.argsort(-v_out)
        # Keep top 20 from each batch
        keep = min(20, batch_size)
        for k in range(keep):
            pool_g.append(g_out[ord_b[k]])
            pool_v.append(float(v_out[ord_b[k]]))
        cur_max = max(pool_v)
        gap = f" ({(cur_max / rec - 1) * 100:+.3f}%)" if rec else ""
        print(
            f"  [Batch {b_idx + 1:2d}/{num_batches} | {time.time() - tb:4.1f}s] "
            f"batch_top={v_out[ord_b[0]]:.10f} | running_gpu_best={cur_max:.10f}{gap}",
            flush=True,
        )

    # Sort all GPU survivors and polish top_polish in parallel!
    order_all = np.argsort(-np.array(pool_v))
    to_polish = [pool_g[i] for i in order_all[: min(top_polish, len(pool_g))]]
    print(f"  Polishing top {len(to_polish)} C4 candidates on {workers} CPU cores...", flush=True)

    tp_t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pol_res = list(ex.map(c4_polish_worker, [(g, 260, 0.05, act_k_fast) for g in to_polish]))
    pol_res.sort(key=lambda x: -x[1])

    # Deduplicate top elites
    elites: List[Tuple[float, np.ndarray]] = []
    for g_p, v_p in pol_res:
        if all(abs(v_p - ev) > 1e-7 for ev, _ in elites):
            elites.append((v_p, g_p))
            if len(elites) >= 12:
                break

    print(f"  C4 SLP done in {time.time() - tp_t0:.1f}s | Top 5 unique C4 local optima:", flush=True)
    for rank, (ev, _) in enumerate(elites[:5], 1):
        gap = f" ({(ev / rec - 1) * 100:+.4f}%)" if rec else ""
        mark = " *** BEATS WORLD RECORD! ***" if (rec and ev > rec) else ""
        print(f"    #{rank}: {ev:.12f}{gap}{mark}", flush=True)

    # Tight C4 polish + asymmetric freedom check on top 3 elites!
    best_val = -1.0
    best_pts = None
    best_mode = "c4"
    for idx_e, (ev, eg) in enumerate(elites[:3]):
        eg_tight, ev_tight = slp_polish_c4(eg, max_iters=600, init_radius=0.01, min_radius=1e-13, active_k=act_k_full, triples=triples_n)
        pts_c4 = expand_c4(eg_tight)
        if ev_tight > best_val:
            best_val, best_pts, best_mode = ev_tight, pts_c4, f"c4_elite{idx_e+1}"

        # Also try breaking C4 symmetry!
        pts_free, val_free = slp_polish(pts_c4, max_iters=450, init_radius=0.015, min_radius=1e-13, triples=triples_n)
        if val_free > best_val + 1e-12:
            print(f"  [Symmetry Break on elite #{idx_e+1}] {ev_tight:.12f} -> {val_free:.12f}!", flush=True)
            best_val, best_pts, best_mode = val_free, pts_free, f"free_from_c4_elite{idx_e+1}"

    assert best_pts is not None
    sol_path = out_dir / f"mega_c4_n{n}.json"
    img_path = out_dir / f"mega_c4_n{n}.png"
    exact = save_solution(
        sol_path,
        best_pts,
        meta={"method": "mega_c4_sweep", "mode": best_mode, "seeds": total_seeds, "elapsed_sec": round(time.time() - t0, 2)},
    )
    plot_configuration(best_pts, img_path, title_extra=f"| {best_mode}")
    gap = f" ({(exact['exact_float'] / rec - 1) * 100:+.4f}%)" if rec else ""
    print(f"  >>> VERIFIED n={n}: {exact['exact_float']:.15f}{gap} | beats_record={exact['beats_record']}", flush=True)

    # --- Bonus Attack: Drop 1 point from top C4(n) elites to attack (n - 1)! ---
    if also_attack_drop1:
        n_odd = n - 1
        rec_odd = KNOWN_RECORDS.get(n_odd)
        triples_odd = get_triples(n_odd)
        act_odd = min(len(triples_odd), max(220, 16 * n_odd))
        print(f"\n  [Bonus Drop-1 Attack] Attacking odd n={n_odd} (record={rec_odd}) from top {min(4, len(elites))} C4({n}) elites...", flush=True)
        drop_tasks = []
        for _, eg in elites[:4]:
            pts_full = expand_c4(eg)
            # Only need to try dropping 1 representative per orbit (m choices)
            for orb in range(m):
                p_sub = np.delete(pts_full, 4 * orb, axis=0)
                drop_tasks.append((p_sub, 260, 0.04, act_odd))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            drop_res = list(ex.map(polish_worker, drop_tasks))
        drop_res.sort(key=lambda x: -x[1])
        best_odd_pts, best_odd_val = slp_polish(drop_res[0][0], max_iters=500, init_radius=0.015, min_radius=1e-13, triples=triples_odd)
        sol_odd = out_dir / f"mega_drop1_n{n_odd}.json"
        img_odd = out_dir / f"mega_drop1_n{n_odd}.png"
        exact_odd = save_solution(sol_odd, best_odd_pts, meta={"method": f"c4_{n}_drop1", "elapsed_sec": round(time.time() - t0, 2)})
        plot_configuration(best_odd_pts, img_odd, title_extra=f"| C4({n})-drop1")
        gap_odd = f" ({(exact_odd['exact_float'] / rec_odd - 1) * 100:+.4f}%)" if rec_odd else ""
        print(f"  >>> VERIFIED n={n_odd}: {exact_odd['exact_float']:.15f}{gap_odd} | beats_record={exact_odd['beats_record']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=int, nargs="+", default=[20, 24, 28])
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    for n_val in args.ns:
        bs = args.batch_size if n_val <= 28 else min(args.batch_size, 1024)
        sweep_n(n=n_val, num_batches=args.batches, batch_size=bs, gpu_steps=args.steps, seed=args.seed + n_val * 31)
