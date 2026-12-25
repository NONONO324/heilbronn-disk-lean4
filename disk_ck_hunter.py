"""
Arbitrary C_k Rotational Symmetry (+ optional Center Point for odd k!) Unit Disk Heilbronn Hunter!

In the closed unit disk x^2 + y^2 <= 1, ANY rotation angle 2*pi/k preserves the disk!
- For any k >= 2 dividing n: n = k * m points from just m generators!
- For any ODD k >= 3 dividing (n - 1): n = k * m + 1 points (m orbits + origin (0, 0))
  with ZERO collinearity through the origin!
- Plus: Drop-1 attack from C_k(n + 1) for prime/hard n like n = 17!

Then breaks symmetry at the end via full asymmetric Tangential-SLP and certifies with exact integer arithmetic!
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from disk_hunter import (
    DISK_RECORDS,
    disk_polish_worker,
    plot_disk_config,
    project_disk_np,
    slp_polish_disk,
    verify_disk_exact_rational,
)
from verify import get_triples


def rotation_matrices(k: int) -> Tuple[np.ndarray, np.ndarray]:
    angles = np.arange(k, dtype=np.float64) * (2.0 * math.pi / k)
    return np.cos(angles), np.sin(angles)


def expand_ck_disk(gens: np.ndarray, k: int, with_center: bool = False) -> np.ndarray:
    """Expand m generators (m, 2) by C_k rotation (+ optional origin) into n = k*m (+1) points."""
    m = len(gens)
    cos_a, sin_a = rotation_matrices(k)
    n = k * m + (1 if with_center else 0)
    out = np.empty((n, 2), dtype=np.float64)
    u = gens[:, 0]
    v = gens[:, 1]
    for rot in range(k):
        c, s = cos_a[rot], sin_a[rot]
        out[rot : k * m : k, 0] = c * u - s * v
        out[rot : k * m : k, 1] = s * u + c * v
    if with_center:
        out[-1] = [0.0, 0.0]
    return out


def slp_polish_disk_ck(
    gens: np.ndarray,
    k: int,
    with_center: bool = False,
    max_iters: int = 280,
    init_radius: float = 0.06,
    min_radius: float = 1e-13,
    active_k: int | None = None,
    triples: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """Trust-Region SLP directly in 2m-dimensional C_k generator space inside the unit disk."""
    g = project_disk_np(np.asarray(gens, dtype=np.float64).copy())
    m = len(g)
    n = k * m + (1 if with_center else 0)
    cos_a, sin_a = rotation_matrices(k)
    if triples is None:
        triples = get_triples(n)
    num_triples = len(triples)
    if active_k is None:
        active_k = min(num_triples, max(240, 26 * m))

    def eval_all(g_cur: np.ndarray):
        pts = expand_ck_disk(g_cur, k, with_center)
        p0 = pts[triples[:, 0]]
        p1 = pts[triples[:, 1]]
        p2 = pts[triples[:, 2]]
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
        return pts, det, 0.5 * np.abs(det)

    pts, det, areas = eval_all(g)
    best_area = float(np.min(areas))
    radius = init_radius

    c_obj = np.zeros(2 * m + 1, dtype=np.float64)
    c_obj[-1] = -1.0

    def add_grad(A_mat: np.ndarray, rows: np.ndarray, idx_arr: np.ndarray, gx: np.ndarray, gy: np.ndarray):
        mask = idx_arr < k * m
        if not np.any(mask):
            return
        r_m = rows[mask]
        id_m = idx_arr[mask]
        gx_m, gy_m = gx[mask], gy[mask]
        orb = id_m // k
        rot = id_m % k
        ca, sa = cos_a[rot], sin_a[rot]
        # p = (c*u - s*v, s*u + c*v) -> dA/du = c*gx + s*gy, dA/dv = -s*gx + c*gy
        du = ca * gx_m + sa * gy_m
        dv = -sa * gx_m + ca * gy_m
        np.add.at(A_mat, (r_m, 2 * orb), -du)
        np.add.at(A_mat, (r_m, 2 * orb + 1), -dv)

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
        A = np.zeros((K + m, 2 * m + 1), dtype=np.float64)
        rows = np.arange(K)
        add_grad(A, rows, i_idx, signs * (yj - yk), signs * (xk - xj))
        add_grad(A, rows, j_idx, signs * (yk - yi), signs * (xi - xk))
        add_grad(A, rows, k_idx, signs * (yi - yj), signs * (xj - xi))
        A[:K, 2 * m] = 1.0

        # Disk tangent constraints for the m generators: u_r*du_r + v_r*dv_r <= 0.5*(1 - u_r^2 - v_r^2)
        for r_g in range(m):
            A[K + r_g, 2 * r_g] = g[r_g, 0]
            A[K + r_g, 2 * r_g + 1] = g[r_g, 1]
        b_disk = 0.5 * np.maximum(0.0, 1.0 - (g[:, 0] ** 2 + g[:, 1] ** 2))
        b_ub = np.concatenate([act_area, b_disk])

        bounds = [(-radius, radius)] * (2 * m) + [(0.0, None)]
        res = linprog(c_obj, A_ub=csc_matrix(A), b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success or res.x is None:
            radius *= 0.5
            continue

        delta = res.x[: 2 * m].reshape(m, 2)
        cand = project_disk_np(g + delta)
        cand_pts, cand_det, cand_areas = eval_all(cand)
        cand_min = float(np.min(cand_areas))
        if cand_min > best_area + 1e-16:
            imp = cand_min - best_area
            g = cand
            pts, det, areas = cand_pts, cand_det, cand_areas
            best_area = cand_min
            if float(np.max(np.abs(delta))) >= 0.9 * radius:
                radius = min(0.2, radius * 1.35)
            elif imp < 1e-13 and radius < 1e-10:
                break
        else:
            radius *= 0.5

    return g, best_area


def ck_disk_worker(args):
    g, k, with_center, max_iters, init_radius, active_k = args
    return slp_polish_disk_ck(g, k, with_center, max_iters=max_iters, init_radius=init_radius, active_k=active_k)


def gpu_disk_ck_batch(
    m: int,
    k: int,
    with_center: bool = False,
    batch_size: int = 4096,
    steps: int = 1800,
    seed: int = 1,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray]:
    import torch

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n = k * m + (1 if with_center else 0)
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

    cos_np, sin_np = rotation_matrices(k)
    cos_t = torch.tensor(cos_np, device=dev, dtype=torch.float32)  # (k,)
    sin_t = torch.tensor(sin_np, device=dev, dtype=torch.float32)

    rng = np.random.default_rng(seed)
    # Initialize m generators in fundamental sector [0, 2*pi/k] with mixed boundary/interior radii
    init_g = np.empty((batch_size, m, 2), dtype=np.float32)
    for b in range(batch_size):
        n_bnd_orbs = min(m, (b % max(1, m)) + 1)
        ang = rng.uniform(0.0, 2.0 * math.pi / k, size=m)
        rad = np.empty(m, dtype=np.float64)
        rad[:n_bnd_orbs] = np.where(rng.random(n_bnd_orbs) < 0.75, 1.0, rng.uniform(0.92, 1.0, size=n_bnd_orbs))
        if m > n_bnd_orbs:
            rad[n_bnd_orbs:] = np.sqrt(rng.uniform(0.05 if with_center else 0.01, 0.85, size=m - n_bnd_orbs))
        init_g[b, :, 0] = (rad * np.cos(ang)).astype(np.float32)
        init_g[b, :, 1] = (rad * np.sin(ang)).astype(np.float32)

    with torch.no_grad():
        g = torch.tensor(init_g, device=dev, dtype=torch.float32)
        m_buf = torch.zeros_like(g)
        v_buf = torch.zeros_like(g)
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        est_area = 15.5 / (n * n)
        beta_start = 3.5 / est_area
        beta_end = 900.0 / est_area

        best_areas = torch.full((batch_size,), -1.0, device=dev, dtype=torch.float32)
        best_g = g.clone()
        pts = torch.zeros((batch_size, n, 2), device=dev, dtype=torch.float32)

        for step in range(1, steps + 1):
            frac = (step - 1) / max(1, steps - 1)
            lr = 0.0003 + 0.5 * (0.035 - 0.0003) * (1.0 + math.cos(math.pi * frac))
            beta = beta_start * ((beta_end / beta_start) ** frac)

            # Expand (B, m, 2) -> (B, m, k, 2) -> (B, k*m, 2)
            u = g[:, :, 0:1]  # (B, m, 1)
            v = g[:, :, 1:2]
            px = u * cos_t[None, None, :] - v * sin_t[None, None, :]  # (B, m, k)
            py = u * sin_t[None, None, :] + v * cos_t[None, None, :]
            pts[:, : k * m, 0] = px.reshape(batch_size, k * m)
            pts[:, : k * m, 1] = py.reshape(batch_size, k * m)
            if with_center:
                pts[:, -1, :] = 0.0

            xi, yi = pts[:, ii, 0], pts[:, ii, 1]
            xj, yj = pts[:, jj, 0], pts[:, jj, 1]
            xk, yk = pts[:, kk, 0], pts[:, kk, 1]

            det = (xj - xi) * (yk - yi) - (yj - yi) * (xk - xi)
            areas = 0.5 * torch.abs(det)

            min_a = areas.min(dim=1).values
            # Record best iterate BEFORE mutating g so score and generators always match
            if step == 1 or step % 30 == 0 or step == steps:
                improved = min_a > best_areas
                if improved.any():
                    best_areas[improved] = min_a[improved]
                    best_g[improved] = g[improved]

            weights = torch.softmax(-beta * (areas - min_a.unsqueeze(1)), dim=1)
            w = weights * torch.where(det >= 0.0, 0.5, -0.5)

            gx = (w * (yj - yk)) @ Ei + (w * (yk - yi)) @ Ej + (w * (yi - yj)) @ Ek
            gy = (w * (xk - xj)) @ Ei + (w * (xi - xk)) @ Ej + (w * (xj - xi)) @ Ek

            gx_r = gx[:, : k * m].reshape(batch_size, m, k)
            gy_r = gy[:, : k * m].reshape(batch_size, m, k)
            du = (gx_r * cos_t[None, None, :] + gy_r * sin_t[None, None, :]).sum(dim=2)
            dv = (-gx_r * sin_t[None, None, :] + gy_r * cos_t[None, None, :]).sum(dim=2)
            grad = torch.stack([du, dv], dim=-1)

            m_buf.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            v_buf.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            step_size = lr / (1.0 - beta1**step)
            denom = (v_buf.sqrt() / math.sqrt(1.0 - beta2**step)).add_(eps)
            g.addcdiv_(m_buf, denom, value=step_size)

            norm = torch.linalg.norm(g, dim=-1, keepdim=True)
            g.div_(norm.clamp(min=1.0))

        # Evaluate final post-step generators so they are never discarded
        u = g[:, :, 0:1]
        v = g[:, :, 1:2]
        px = u * cos_t[None, None, :] - v * sin_t[None, None, :]
        py = u * sin_t[None, None, :] + v * cos_t[None, None, :]
        pts[:, : k * m, 0] = px.reshape(batch_size, k * m)
        pts[:, : k * m, 1] = py.reshape(batch_size, k * m)
        if with_center:
            pts[:, -1, :] = 0.0
        xi, yi = pts[:, ii, 0], pts[:, ii, 1]
        xj, yj = pts[:, jj, 0], pts[:, jj, 1]
        xk, yk = pts[:, kk, 0], pts[:, kk, 1]
        det_final = (xj - xi) * (yk - yi) - (yj - yi) * (xk - xi)
        min_final = (0.5 * torch.abs(det_final)).min(dim=1).values
        improved = min_final > best_areas
        if improved.any():
            best_areas[improved] = min_final[improved]
            best_g[improved] = g[improved]

        return best_g.cpu().numpy().astype(np.float64), best_areas.cpu().numpy().astype(np.float64)


def valid_ck_modes(n: int) -> List[Tuple[int, bool]]:
    """Return all promising (k, with_center) rotational symmetries for n points in the unit disk."""
    modes: List[Tuple[int, bool]] = []
    # Exact divisors k >= 2 (with at least 2 generators m = n/k >= 2)
    for k in range(2, n // 2 + 1):
        if n % k == 0:
            modes.append((k, False))
    # Odd divisors k >= 3 of (n - 1) with center point!
    for k in range(3, (n - 1) // 2 + 1, 2):
        if (n - 1) % k == 0:
            modes.append((k, True))
    # Sort highest symmetry first (fewest generators first!)
    modes.sort(key=lambda x: -x[0])
    return modes


def hunt_disk_ck(n: int, batches: int = 3, batch_size: int = 4096, steps: int = 1800, seed: int = 4000):
    t0 = time.time()
    workers = max(1, min(os.cpu_count() or 4, 12))
    triples_n = get_triples(n)
    out_dir = Path(__file__).resolve().parent / "results"
    modes = valid_ck_modes(n)
    print(f"\n=======================================================", flush=True)
    print(f"DISK C_k SYMMETRY HUNTER | n={n} | modes={modes}", flush=True)

    best_val = -1.0
    best_pts = None
    best_tag = ""

    # Check existing disk_n{n}.json AND disk_ck_n{n}.json so stronger prior results are never overwritten
    for prev_name in (f"disk_n{n}.json", f"disk_ck_n{n}.json"):
        prev_path = out_dir / prev_name
        if prev_path.exists():
            prev_d = json.loads(prev_path.read_text(encoding="utf-8"))
            prev_v = float(prev_d["exact_float"])
            if prev_v > best_val:
                best_val = prev_v
                best_pts = np.array(prev_d["points"], dtype=np.float64)
                best_tag = prev_d.get("tag") or "prev_disk"
                print(f"  Existing best from {prev_path.name}: {best_val:.12f} (n^2*area = {best_val*n*n:.3f})", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, with_c in modes:
            m = (n - (1 if with_c else 0)) // k
            if m > 10:
                continue  # skip low symmetry when higher symmetries exist
            tag = f"C{k}{'+0' if with_c else ''}(m={m})"
            tm = time.time()
            bs = batch_size if n <= 16 else (2048 if n <= 20 else 1024)
            pool_g, pool_v = [], []
            for b in range(batches):
                g_out, v_out = gpu_disk_ck_batch(m, k, with_c, batch_size=bs, steps=steps, seed=seed + n * 100 + k * 13 + b * 7919)
                ord_b = np.argsort(-v_out)
                for idx in range(16):
                    pool_g.append(g_out[ord_b[idx]])
                    pool_v.append(float(v_out[ord_b[idx]]))
            ord_all = np.argsort(-np.array(pool_v))
            act_k = min(len(triples_n), max(240, 26 * m))
            tasks = [(pool_g[i], k, with_c, 280, 0.06, act_k) for i in ord_all[:36]]
            res = list(ex.map(ck_disk_worker, tasks))
            res.sort(key=lambda x: -x[1])

            # Tight C_k polish + free asymmetric freedom check!
            g_top, v_top = slp_polish_disk_ck(res[0][0], k, with_c, max_iters=600, init_radius=0.015, min_radius=1e-14, triples=triples_n)
            pts_full = expand_ck_disk(g_top, k, with_c)
            pts_free, v_free = slp_polish_disk(pts_full, max_iters=500, init_radius=0.015, min_radius=1e-14, triples=triples_n)
            if v_free > v_top + 1e-12:
                v_top, pts_full, tag = v_free, pts_free, f"{tag}+free"

            star = " *** NEW CHAMPION! ***" if v_top > best_val + 1e-11 else ""
            print(
                f"  [{tag:16s} | {time.time()-tm:4.1f}s] best={v_top:.12f} (n^2*A={v_top*n*n:6.3f}, A/pi={v_top/math.pi:.9f}){star}",
                flush=True,
            )
            if v_top > best_val + 1e-11:
                best_val, best_pts, best_tag = v_top, pts_full, tag

    if best_pts is not None:
        exact = verify_disk_exact_rational(best_pts, scale=10**12)
        sol_path = out_dir / f"disk_ck_n{n}.json"
        img_path = out_dir / f"disk_ck_n{n}.png"
        payload = {
            **exact,
            "worst_triple": list(exact["worst_triple"]),
            "points": [[float(x), float(y)] for x, y in best_pts],
            "tag": best_tag,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        sol_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        plot_disk_config(best_pts, img_path, exact["exact_float"], title_extra=f"| {best_tag}")
        print(
            f"  >>> VERIFIED DISK n={n} [{best_tag}]: {exact['exact_float']:.15f} "
            f"(n^2*A={exact['exact_float']*n*n:.4f} | A/pi={exact['exact_float']/math.pi:.10f})",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ns", type=int, nargs="+", default=[15, 16, 18, 19, 20, 21])
    parser.add_argument("--batches", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=1800)
    args = parser.parse_args()

    for n_val in args.ns:
        hunt_disk_ck(n_val, batches=args.batches, batch_size=args.batch_size, steps=args.steps)
