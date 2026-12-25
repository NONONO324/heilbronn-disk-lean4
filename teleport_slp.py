"""
Global Grid-Teleport + Sequential Build-up + Trust-Region SLP solver for Heilbronn Triangle Problem.

Key insight: Continuous gradient/SLP optimizers cannot cross collinearity walls (Area = 0),
getting trapped in poor topological order types for n >= 12.
By evaluating a dense G x G grid on GPU (in <1ms) to globally relocate points across
collinearity walls, then polishing with Trust-Region SLP, we jump freely across order types!
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from slp_polish import slp_polish
from verify import KNOWN_RECORDS, get_triples, min_triangle_area_float, save_solution, triangle_areas_float
from visualize import plot_configuration


class GPUTeleporter:
    """Fast GPU evaluator for finding the best position in [0, 1]^2 to insert/relocate 1 point."""

    def __init__(self, grid_res: int = 129, device: str = "cuda"):
        self.dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.grid_res = grid_res
        xs = torch.linspace(0.0, 1.0, grid_res, device=self.dev, dtype=torch.float32)
        gx, gy = torch.meshgrid(xs, xs, indexing="ij")
        self.gx = gx.reshape(-1)  # (G^2,)
        self.gy = gy.reshape(-1)  # (G^2,)
        self.num_grid = self.gx.shape[0]
        self._pair_cache = {}

    def _get_pairs(self, m: int):
        if m not in self._pair_cache:
            pairs = np.array(list(itertools.combinations(range(m), 2)), dtype=np.int64)
            self._pair_cache[m] = (
                torch.tensor(pairs[:, 0], device=self.dev, dtype=torch.long),
                torch.tensor(pairs[:, 1], device=self.dev, dtype=torch.long),
            )
        return self._pair_cache[m]

    @torch.no_grad()
    def best_insertion_positions(
        self,
        existing_pts: np.ndarray,
        top_k: int = 8,
        min_sep: float = 0.04,
        jitter_grid: bool = True,
        rng: np.random.Generator | None = None,
    ) -> List[Tuple[float, np.ndarray]]:
        """
        Evaluate all G^2 grid points for inserting 1 new point alongside existing_pts (m, 2).
        Returns top_k spatially separated candidate (area, [x, y]) pairs.
        """
        m = len(existing_pts)
        ii, jj = self._get_pairs(m)
        pts_t = torch.tensor(existing_pts, device=self.dev, dtype=torch.float32)
        p0 = pts_t[ii]  # (P, 2)
        p1 = pts_t[jj]  # (P, 2)

        # Area(p0, p1, q) = 0.5 * |(p1x - p0x)*(qy - p0y) - (p1y - p0y)*(qx - p0x)|
        # = 0.5 * |A*qx + B*qy + C|
        A = -(p1[:, 1] - p0[:, 1])  # (P,)
        B = p1[:, 0] - p0[:, 0]  # (P,)
        C = p0[:, 0] * p1[:, 1] - p1[:, 0] * p0[:, 1]  # (P,)

        gx = self.gx
        gy = self.gy
        if jitter_grid and rng is not None:
            step = 1.0 / (self.grid_res - 1)
            dx = float(rng.uniform(-0.45 * step, 0.45 * step))
            dy = float(rng.uniform(-0.45 * step, 0.45 * step))
            gx = (gx + dx).clamp(0.0, 1.0)
            gy = (gy + dy).clamp(0.0, 1.0)

        # Evaluate in chunks if P is large to keep peak VRAM tiny and L2 cache hot
        chunk = 4096
        min_areas = torch.empty(self.num_grid, device=self.dev, dtype=torch.float32)
        for s in range(0, self.num_grid, chunk):
            e = min(self.num_grid, s + chunk)
            # (chunk, P)
            vals = torch.abs(gx[s:e, None] * A[None, :] + gy[s:e, None] * B[None, :] + C[None, :])
            min_areas[s:e] = 0.5 * vals.min(dim=1).values

        # Take top candidates with spatial non-maximum suppression
        cand_count = min(self.num_grid, max(top_k * 80, 400))
        top_vals, top_idx = torch.topk(min_areas, cand_count)
        tv = top_vals.cpu().numpy()
        tx = gx[top_idx].cpu().numpy()
        ty = gy[top_idx].cpu().numpy()

        chosen: List[Tuple[float, np.ndarray]] = []
        min_sep_sq = min_sep * min_sep
        for val, x, y in zip(tv, tx, ty):
            pos = np.array([float(x), float(y)], dtype=np.float64)
            if all(np.sum((pos - c_pos) ** 2) >= min_sep_sq for _, c_pos in chosen):
                chosen.append((float(val), pos))
                if len(chosen) >= top_k:
                    break
        return chosen


def greedy_buildup(
    target_n: int,
    teleporter: GPUTeleporter,
    beam_width: int = 4,
    seed: int = 42,
) -> List[Tuple[float, np.ndarray]]:
    """
    Build up from n=4 -> target_n by inserting 1 point at a time at GPU-optimal grid pockets,
    polishing with SLP at each size, keeping a beam of best configurations.
    """
    rng = np.random.default_rng(seed)
    # Start from unit square corners (n=4, area=0.5) + slight variations
    beam: List[Tuple[float, np.ndarray]] = [
        (0.5, np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64))
    ]

    for k in range(5, target_n + 1):
        tri_k = get_triples(k)
        next_cands: List[Tuple[float, np.ndarray]] = []
        for _, base_pts in beam:
            spots = teleporter.best_insertion_positions(base_pts, top_k=4, min_sep=0.06, rng=rng)
            for _, pos in spots:
                cand = np.vstack([base_pts, pos[None, :]])
                pol_pts, pol_val = slp_polish(
                    cand,
                    max_iters=140 if k < target_n else 260,
                    init_radius=0.04,
                    active_k=min(len(tri_k), max(150, 14 * k)),
                    triples=tri_k,
                )
                next_cands.append((pol_val, pol_pts))

        next_cands.sort(key=lambda x: -x[0])
        # Keep diverse beam (avoid exact duplicates)
        new_beam: List[Tuple[float, np.ndarray]] = []
        for val, pts in next_cands:
            if all(abs(val - b_val) > 1e-7 for b_val, _ in new_beam):
                new_beam.append((val, pts))
                if len(new_beam) >= beam_width:
                    break
        beam = new_beam if new_beam else next_cands[:beam_width]
        rec = KNOWN_RECORDS.get(k)
        rec_s = f" (rec={rec:.7f}, {(beam[0][0]/rec - 1)*100:+.2f}%)" if rec else ""
        print(f"  [Buildup n={k:2d}] best={beam[0][0]:.9f}{rec_s}", flush=True)

    return beam


def iterative_teleport_search(
    init_pts: np.ndarray,
    teleporter: GPUTeleporter,
    iterations: int = 80,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, float]:
    """
    Iteratively pick a point involved in the tightest triangles (or random point),
    teleport it across collinearity walls to the best GPU-scanned pocket, and SLP-polish!
    Uses mild Simulated Annealing acceptance to cross deep basins.
    """
    rng = np.random.default_rng(seed)
    n = len(init_pts)
    triples = get_triples(n)
    act_k = min(len(triples), max(180, 16 * n))

    cur_pts, cur_val = slp_polish(init_pts, max_iters=220, init_radius=0.04, active_k=act_k, triples=triples)
    best_pts, best_val = cur_pts.copy(), cur_val
    rec = KNOWN_RECORDS.get(n)

    no_improve = 0
    for it in range(1, iterations + 1):
        areas = triangle_areas_float(cur_pts, triples)
        # Focus on points participating in the smallest 5 triangles most of the time
        if rng.random() < 0.78:
            worst_idx = np.argpartition(areas, min(5, len(areas) - 1))[:5]
            involved = np.unique(triples[worst_idx])
            drop_i = int(rng.choice(involved))
        else:
            drop_i = int(rng.integers(0, n))

        # Occasionally do a 2-point simultaneous teleport when stuck!
        if no_improve >= 12 and rng.random() < 0.45:
            drop_j = int(rng.integers(0, n - 1))
            rem1 = np.delete(cur_pts, drop_i, axis=0)
            rem2 = np.delete(rem1, drop_j, axis=0)
            spots1 = teleporter.best_insertion_positions(rem2, top_k=3, min_sep=0.05, rng=rng)
            pos1 = spots1[int(rng.integers(0, len(spots1)))][1]
            rem1_new = np.vstack([rem2, pos1[None, :]])
            spots2 = teleporter.best_insertion_positions(rem1_new, top_k=3, min_sep=0.05, rng=rng)
            best_cand_pts, best_cand_val = None, -1.0
            for _, pos2 in spots2[:2]:
                cand = np.vstack([rem1_new, pos2[None, :]])
                p_pts, p_val = slp_polish(cand, max_iters=180, init_radius=0.045, active_k=act_k, triples=triples)
                if p_val > best_cand_val:
                    best_cand_val, best_cand_pts = p_val, p_pts
        else:
            rem = np.delete(cur_pts, drop_i, axis=0)
            spots = teleporter.best_insertion_positions(rem, top_k=5, min_sep=0.05, rng=rng)
            # Evaluate top 2 pockets with SLP (excluding current point's own location sometimes)
            best_cand_pts, best_cand_val = None, -1.0
            old_pos = cur_pts[drop_i]
            # Prefer pockets actually away from old_pos to force topological jumps
            far_spots = [s for s in spots if np.linalg.norm(s[1] - old_pos) > 0.04]
            use_spots = (far_spots[:2] if far_spots else spots[:2])
            for _, pos in use_spots:
                cand = np.vstack([rem, pos[None, :]])
                p_pts, p_val = slp_polish(cand, max_iters=180, init_radius=0.04, active_k=act_k, triples=triples)
                if p_val > best_cand_val:
                    best_cand_val, best_cand_pts = p_val, p_pts

        assert best_cand_pts is not None
        # Acceptance criterion: always accept better; allow mild uphill/sideways exploration when stuck
        temp = best_val * (0.015 + 0.025 * min(1.0, no_improve / 20.0))
        accept = best_cand_val >= cur_val - 1e-12 or (rng.random() < np.exp((best_cand_val - cur_val) / max(temp, 1e-12)))

        if accept:
            cur_pts, cur_val = best_cand_pts, best_cand_val

        if best_cand_val > best_val + 1e-12:
            best_pts, best_val = best_cand_pts.copy(), best_cand_val
            no_improve = 0
            if verbose:
                gap = f" ({(best_val/rec - 1)*100:+.3f}% vs rec)" if rec else ""
                print(f"  [Iter {it:3d}] NEW BEST = {best_val:.12f}{gap}", flush=True)
        else:
            no_improve += 1
            if no_improve >= 25:
                # Restart from best with a random 2-point kick
                cur_pts, cur_val = best_pts.copy(), best_val
                no_improve = 0

    # Final ultra-tight SLP polish
    best_pts, best_val = slp_polish(best_pts, max_iters=500, init_radius=0.008, min_radius=1e-13, triples=triples)
    return best_pts, best_val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=13)
    parser.add_argument("--grid", type=int, default=129)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--iters", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    rec = KNOWN_RECORDS.get(args.n)
    print(f"=== GPU Teleport + SLP Search for Heilbronn Square n={args.n} ===", flush=True)
    if rec:
        print(f"Target world record: {rec:.12f} (H({args.n})*{args.n}^2 = {rec*args.n*args.n:.4f})", flush=True)

    tp = GPUTeleporter(grid_res=args.grid, device="cuda")

    print("\n[Stage 1] Beam Greedy Build-up (n=4 -> target)...", flush=True)
    beam = greedy_buildup(args.n, tp, beam_width=args.beam, seed=args.seed)

    print(f"\n[Stage 2] Iterative Global Teleport + SLP ({args.iters} iters per top beam)...", flush=True)
    best_val, best_pts = beam[0]
    for b_idx, (b_val, b_pts) in enumerate(beam[:2]):
        print(f"--- Refining beam #{b_idx + 1} (start={b_val:.10f}) ---", flush=True)
        pts_ref, val_ref = iterative_teleport_search(b_pts, tp, iterations=args.iters, seed=args.seed + b_idx * 1000)
        if val_ref > best_val:
            best_val, best_pts = val_ref, pts_ref

    out_dir = Path(__file__).resolve().parent / "results"
    sol_path = out_dir / f"teleport_n{args.n}.json"
    img_path = out_dir / f"teleport_n{args.n}.png"
    exact_res = save_solution(
        sol_path,
        best_pts,
        meta={"method": "gpu_teleport_slp", "elapsed_sec": round(time.time() - t0, 2)},
    )
    plot_configuration(best_pts, img_path, title_extra="| GPU-Teleport+SLP")

    print("\n================ FINAL VERIFIED RESULT ================", flush=True)
    print(f"n            : {args.n}")
    print(f"exact_float  : {exact_res['exact_float']:.15f}")
    print(f"known_record : {exact_res['known_record']}")
    print(f"beats_record : {exact_res['beats_record']}")
    if rec:
        print(f"diff vs rec  : {(exact_res['exact_float'] / rec - 1) * 100:+.4f}%")
    print(f"elapsed      : {time.time() - t0:.1f}s")
    print(f"saved JSON   : {sol_path.resolve()}")
    print(f"saved PNG    : {img_path.resolve()}")


if __name__ == "__main__":
    main()
