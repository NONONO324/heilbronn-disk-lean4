"""GPU-accelerated batched global search + Trust-Region SLP polisher for Heilbronn triangle problem."""

from __future__ import annotations

import argparse
import itertools
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from slp_polish import slp_basin_hop, slp_polish
from verify import KNOWN_RECORDS, get_triples, save_solution
from visualize import plot_configuration


def _next_prime(m: int) -> int:
    def is_prime(x: int) -> bool:
        if x < 2:
            return False
        for d in range(2, int(x**0.5) + 1):
            if x % d == 0:
                return False
        return True

    p = m
    while not is_prime(p):
        p += 1
    return p


def build_initial_batch(n: int, batch_size: int, seed: int = 42, symmetry: str = "none") -> np.ndarray:
    """Generate diverse initial point sets of shape (B, n, 2) in [0, 1]^2."""
    rng = np.random.default_rng(seed)
    pts = np.empty((batch_size, n, 2), dtype=np.float64)
    p = _next_prime(n)

    for b in range(batch_size):
        kind = b % 5
        if kind == 0:
            # Uniform random
            arr = rng.random((n, 2))
        elif kind == 1:
            # Erdos modular parabola (k/p, (a*k^2 + c) mod p / p) + jitter
            a = int(rng.integers(1, p))
            c = int(rng.integers(0, p))
            ks = np.arange(n)
            xs = (ks + rng.uniform(0.0, 1.0, size=n)) / p
            ys = ((a * ks * ks + c) % p + rng.uniform(0.0, 1.0, size=n)) / p
            arr = np.stack([xs, ys], axis=-1)
            # Random rotation/reflection of square
            if rng.random() < 0.5:
                arr = arr[:, ::-1]
            arr = np.clip(arr + rng.normal(0.0, 0.04, size=(n, 2)), 0.0, 1.0)
        elif kind == 2:
            # Boundary-biased + interior points (Heilbronn optima love boundary points!)
            n_bnd = int(rng.integers(max(4, n // 4), max(5, n // 2)))
            t = np.linspace(0, 4, n_bnd, endpoint=False) + rng.uniform(0, 4 / n_bnd, size=n_bnd)
            t = t % 4.0
            bnd = np.zeros((n_bnd, 2))
            for idx, tv in enumerate(t):
                if tv < 1:
                    bnd[idx] = [tv, 0.0]
                elif tv < 2:
                    bnd[idx] = [1.0, tv - 1.0]
                elif tv < 3:
                    bnd[idx] = [3.0 - tv, 1.0]
                else:
                    bnd[idx] = [0.0, 4.0 - tv]
            interior = rng.uniform(0.05, 0.95, size=(n - n_bnd, 2))
            arr = np.vstack([bnd, interior])
        elif kind == 3:
            # Concentric rings / Vogel spiral scaled to unit square
            k = np.arange(n)
            r = 0.49 * np.sqrt((k + 0.5) / n)
            theta = k * (2.0 * math.pi * 0.618033988749895) + rng.uniform(0, 2 * math.pi)
            arr = np.stack([0.5 + r * np.cos(theta), 0.5 + r * np.sin(theta)], axis=-1)
            arr = np.clip(arr + rng.normal(0.0, 0.06, size=(n, 2)), 0.0, 1.0)
        else:
            # Stratified jittered grid
            g = int(math.ceil(math.sqrt(n)))
            cells = rng.permutation(g * g)[:n]
            gx = (cells % g + rng.random(n)) / g
            gy = (cells // g + rng.random(n)) / g
            arr = np.stack([gx, gy], axis=-1)

        if symmetry == "c2" and n % 2 == 0:
            half = n // 2
            h = arr[:half]
            arr = np.vstack([h, 1.0 - h])
        elif symmetry == "mirror_x":
            half = n // 2
            h = arr[:half]
            h[:, 0] = np.clip(h[:, 0] * 0.5, 0.0, 0.495)
            mir = np.stack([1.0 - h[:, 0], h[:, 1]], axis=-1)
            if n % 2 == 1:
                mid = np.array([[0.5, float(rng.random())]])
                arr = np.vstack([h, mir, mid])
            else:
                arr = np.vstack([h, mir])
        elif symmetry == "mirror_diag":
            half = n // 2
            h = arr[:half]
            # Put below diagonal x > y
            x_hi = np.maximum(h[:, 0], h[:, 1])
            y_lo = np.minimum(h[:, 0], h[:, 1])
            h = np.stack([x_hi, y_lo], axis=-1)
            mir = h[:, ::-1]
            if n % 2 == 1:
                v = float(rng.random())
                arr = np.vstack([h, mir, [[v, v]]])
            else:
                arr = np.vstack([h, mir])

        pts[b] = np.clip(arr, 0.0, 1.0)
    return pts


@torch.no_grad()
def gpu_optimize_batch(
    init_pts: np.ndarray,
    steps: int = 1500,
    lr_start: float = 0.025,
    lr_end: float = 0.0005,
    device: str = "cuda",
    symmetry: str = "none",
    use_fp64: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ultra-fast zero-autograd cuBLAS SGEMM GPU optimizer for Heilbronn triangle problem.
    Maximizes annealed LogSumExp soft-min of triangle areas across B parallel configurations.
    """
    dtype = torch.float64 if use_fp64 else torch.float32
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    B, n, _ = init_pts.shape

    tri_np = np.array(list(itertools.combinations(range(n), 3)), dtype=np.int64)
    T = len(tri_np)
    ii = torch.tensor(tri_np[:, 0], device=dev, dtype=torch.long)
    jj = torch.tensor(tri_np[:, 1], device=dev, dtype=torch.long)
    kk = torch.tensor(tri_np[:, 2], device=dev, dtype=torch.long)

    # Incidence matrices for fast cuBLAS matmul gradient accumulation (avoids atomicAdd bottleneck!)
    arange_t = torch.arange(T, device=dev)
    Ei = torch.zeros((T, n), device=dev, dtype=dtype)
    Ej = torch.zeros((T, n), device=dev, dtype=dtype)
    Ek = torch.zeros((T, n), device=dev, dtype=dtype)
    Ei[arange_t, ii] = 1.0
    Ej[arange_t, jj] = 1.0
    Ek[arange_t, kk] = 1.0

    pts = torch.tensor(init_pts, device=dev, dtype=dtype)

    # Manual Adam state (gradient ascent on softmin)
    m_buf = torch.zeros_like(pts)
    v_buf = torch.zeros_like(pts)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    est_area = 5.0 / (n * n)
    beta_start = 4.0 / est_area
    beta_end = 500.0 / est_area

    best_areas = torch.full((B,), -1.0, device=dev, dtype=dtype)
    best_pts = pts.clone()

    for step in range(1, steps + 1):
        frac = (step - 1) / max(1, steps - 1)
        lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * frac))
        beta = beta_start * ((beta_end / beta_start) ** frac)

        xi, yi = pts[:, ii, 0], pts[:, ii, 1]
        xj, yj = pts[:, jj, 0], pts[:, jj, 1]
        xk, yk = pts[:, kk, 0], pts[:, kk, 1]

        det = (xj - xi) * (yk - yi) - (yj - yi) * (xk - xi)
        areas = 0.5 * torch.abs(det)

        # Stable softmax(-beta * areas)
        min_a = areas.min(dim=1).values
        weights = torch.softmax(-beta * (areas - min_a.unsqueeze(1)), dim=1)
        w = weights * torch.where(det >= 0.0, 0.5, -0.5)

        gx = (w * (yj - yk)) @ Ei + (w * (yk - yi)) @ Ej + (w * (yi - yj)) @ Ek
        gy = (w * (xk - xj)) @ Ei + (w * (xi - xk)) @ Ej + (w * (xj - xi)) @ Ek
        grad = torch.stack([gx, gy], dim=-1)

        # Project gradient onto symmetry subspace if enabled
        if symmetry == "c2" and n % 2 == 0:
            half = n // 2
            g_sym = 0.5 * (grad[:, :half, :] - grad[:, half:, :])
            grad[:, :half, :] = g_sym
            grad[:, half:, :] = -g_sym
        elif symmetry == "mirror_x":
            half = n // 2
            gx_s = 0.5 * (grad[:, :half, 0] - grad[:, half : 2 * half, 0])
            gy_s = 0.5 * (grad[:, :half, 1] + grad[:, half : 2 * half, 1])
            grad[:, :half, 0] = gx_s
            grad[:, half : 2 * half, 0] = -gx_s
            grad[:, :half, 1] = gy_s
            grad[:, half : 2 * half, 1] = gy_s
            if n % 2 == 1:
                grad[:, -1, 0] = 0.0
        elif symmetry == "mirror_diag":
            half = n // 2
            gx_s = 0.5 * (grad[:, :half, 0] + grad[:, half : 2 * half, 1])
            gy_s = 0.5 * (grad[:, :half, 1] + grad[:, half : 2 * half, 0])
            grad[:, :half, 0] = gx_s
            grad[:, :half, 1] = gy_s
            grad[:, half : 2 * half, 0] = gy_s
            grad[:, half : 2 * half, 1] = gx_s
            if n % 2 == 1:
                avg = 0.5 * (grad[:, -1, 0] + grad[:, -1, 1])
                grad[:, -1, 0] = avg
                grad[:, -1, 1] = avg

        # Adam ascent step
        m_buf.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        v_buf.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        bc1 = 1.0 - beta1**step
        bc2 = 1.0 - beta2**step
        step_size = lr / bc1
        denom = (v_buf.sqrt() / math.sqrt(bc2)).add_(eps)
        pts.addcdiv_(m_buf, denom, value=step_size)
        pts.clamp_(0.0, 1.0)

        # Exact symmetry enforcement after clamping
        if symmetry == "c2" and n % 2 == 0:
            half = n // 2
            pts[:, half:, :] = 1.0 - pts[:, :half, :]
        elif symmetry == "mirror_x":
            half = n // 2
            pts[:, :half, 0].clamp_(0.0, 0.5)
            pts[:, half : 2 * half, 0] = 1.0 - pts[:, :half, 0]
            pts[:, half : 2 * half, 1] = pts[:, :half, 1]
            if n % 2 == 1:
                pts[:, -1, 0] = 0.5
        elif symmetry == "mirror_diag":
            half = n // 2
            pts[:, half : 2 * half, 0] = pts[:, :half, 1]
            pts[:, half : 2 * half, 1] = pts[:, :half, 0]
            if n % 2 == 1:
                avg = 0.5 * (pts[:, -1, 0] + pts[:, -1, 1])
                pts[:, -1, 0] = avg
                pts[:, -1, 1] = avg

        if step % 25 == 0 or step == steps:
            improved = min_a > best_areas
            if improved.any():
                best_areas[improved] = min_a[improved]
                best_pts[improved] = pts[improved]

    return best_pts.detach().cpu().numpy(), best_areas.detach().cpu().numpy()


def run_experiment(
    n: int,
    batch_size: int = 512,
    gpu_steps: int = 1500,
    rounds: int = 3,
    top_polish: int = 24,
    hops: int = 10,
    symmetry: str = "none",
    seed: int = 42,
    out_dir: Path = Path("results"),
) -> None:
    t0 = time.time()
    rec = KNOWN_RECORDS.get(n)
    triples = get_triples(n)
    rng = np.random.default_rng(seed)

    print(f"=== Heilbronn Square n={n} | T={len(triples)} triangles | symmetry={symmetry} ===")
    if rec is not None:
        print(f"Target world record: {rec:.12f} (H(n)*n^2 = {rec * n * n:.4f})")

    elites: List[Tuple[float, np.ndarray]] = []
    global_best_val = -1.0
    global_best_pts: np.ndarray | None = None

    for r in range(rounds):
        r_t0 = time.time()
        init_pts = build_initial_batch(n, batch_size, seed=seed + r * 997, symmetry=symmetry)

        # Inject mutated elites into half the batch after round 0 (evolutionary exploration!)
        if elites:
            n_inject = min(batch_size // 2, batch_size - 16)
            for idx in range(n_inject):
                _, base = elites[idx % len(elites)]
                cand = base.copy()
                mtype = idx % 4
                if mtype == 0:
                    # Mild global shake
                    cand = np.clip(cand + rng.normal(0.0, 0.035, size=(n, 2)), 0.0, 1.0)
                elif mtype == 1:
                    # Strong shake on 2-4 random points
                    pick = rng.choice(n, size=min(n, int(rng.integers(2, 5))), replace=False)
                    cand[pick] = np.clip(cand[pick] + rng.normal(0.0, 0.14, size=(len(pick), 2)), 0.0, 1.0)
                elif mtype == 2:
                    # Teleport 1-2 points completely
                    pick = rng.choice(n, size=int(rng.integers(1, 3)), replace=False)
                    cand[pick] = rng.random((len(pick), 2))
                else:
                    # Small affine shear / zoom + clip
                    scale_xy = rng.uniform(0.95, 1.05, size=2)
                    shift_xy = rng.uniform(-0.03, 0.03, size=2)
                    cand = np.clip((cand - 0.5) * scale_xy + 0.5 + shift_xy, 0.0, 1.0)
                init_pts[idx] = cand

        gpu_pts, gpu_vals = gpu_optimize_batch(
            init_pts,
            steps=gpu_steps,
            device="cuda",
            symmetry=symmetry,
        )
        gpu_dt = time.time() - r_t0
        order = np.argsort(-gpu_vals)
        print(
            f"[Round {r + 1}/{rounds}] GPU ({batch_size}x{gpu_steps} steps, {gpu_dt:.1f}s) "
            f"top1={gpu_vals[order[0]]:.9f}, top5={gpu_vals[order[min(4, batch_size - 1)]]:.9f}"
        )

        # Polish top candidates with Trust-Region SLP on CPU
        p_t0 = time.time()
        round_best = -1.0
        for rank in range(min(top_polish, batch_size)):
            cand_pts = gpu_pts[order[rank]]
            pol_pts, pol_val = slp_polish(cand_pts, max_iters=220, init_radius=0.03, triples=triples)
            elites.append((pol_val, pol_pts))
            if pol_val > round_best:
                round_best = pol_val
            if pol_val > global_best_val:
                global_best_val = pol_val
                global_best_pts = pol_pts.copy()

        # Keep top 16 diverse elites
        elites.sort(key=lambda x: -x[0])
        elites = elites[:16]

        # Run basin-hopping on the top 3 elites
        for e_idx in range(min(3, len(elites))):
            bh_pts, bh_val = slp_basin_hop(
                elites[e_idx][1],
                hops=hops,
                kick_scale=0.035,
                seed=seed + r * 100 + e_idx,
                triples=triples,
            )
            if bh_val > elites[e_idx][0]:
                elites[e_idx] = (bh_val, bh_pts)
            if bh_val > global_best_val:
                global_best_val = bh_val
                global_best_pts = bh_pts.copy()

        elites.sort(key=lambda x: -x[0])
        pol_dt = time.time() - p_t0
        gap_str = f" ({(global_best_val / rec - 1) * 100:+.3f}% vs record)" if rec else ""
        print(
            f"  -> After SLP+BasinHop ({pol_dt:.1f}s): "
            f"best={global_best_val:.12f}{gap_str}"
        )

    assert global_best_pts is not None
    sol_path = out_dir / f"heilbronn_n{n}.json"
    img_path = out_dir / f"heilbronn_n{n}.png"
    exact_res = save_solution(
        sol_path,
        global_best_pts,
        meta={
            "batch_size": batch_size,
            "gpu_steps": gpu_steps,
            "rounds": rounds,
            "symmetry": symmetry,
            "elapsed_sec": round(time.time() - t0, 2),
        },
    )
    plot_configuration(global_best_pts, img_path)

    print("\n=== EXACT RATIONAL VERIFICATION ===")
    print(f"n            : {exact_res['n']}")
    print(f"exact_float  : {exact_res['exact_float']:.15f}")
    print(f"known_record : {exact_res['known_record']}")
    print(f"beats_record : {exact_res['beats_record']}")
    print(f"worst_triple : {exact_res['worst_triple']}")
    print(f"saved JSON   : {sol_path.resolve()}")
    print(f"saved PNG    : {img_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=13, help="Number of points")
    parser.add_argument("--batch", type=int, default=512, help="GPU parallel batch size")
    parser.add_argument("--steps", type=int, default=1200, help="GPU Adam steps per round")
    parser.add_argument("--rounds", type=int, default=3, help="Evolutionary rounds")
    parser.add_argument("--top-polish", type=int, default=20, help="Top GPU candidates to polish with SLP")
    parser.add_argument("--hops", type=int, default=10, help="Basin-hopping kicks per top elite")
    parser.add_argument("--symmetry", type=str, default="none", choices=["none", "c2", "mirror_x", "mirror_diag"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_experiment(
        n=args.n,
        batch_size=args.batch,
        gpu_steps=args.steps,
        rounds=args.rounds,
        top_polish=args.top_polish,
        hops=args.hops,
        symmetry=args.symmetry,
        seed=args.seed,
        out_dir=Path(__file__).resolve().parent / "results",
    )
