"""Focused world-record attack on Heilbronn Square n=27 (and general odd n) using RTX 3080 + C2(n+1) drop-1 + parallel SLP."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np

from slp_polish import basinhop_worker, polish_worker, slp_polish
from verify import KNOWN_RECORDS, get_triples, min_triangle_area_float, save_solution


def attack_odd_n(
    n: int = 27,
    batch_c2: int = 1024,
    batch_direct: int = 1024,
    gpu_steps: int = 2000,
    top_c2: int = 16,
    top_direct: int = 24,
    hops: int = 16,
    seed: int = 2026,
    out_dir: Path = Path("results"),
) -> None:
    from gpu_search import build_initial_batch, gpu_optimize_batch
    from visualize import plot_configuration

    t0 = time.time()
    rec = KNOWN_RECORDS.get(n)
    workers = max(1, min(os.cpu_count() or 4, 12))
    print(f"=== ATTACK Heilbronn Square n={n} | CPU workers={workers} ===")
    if rec:
        print(f"World record to beat: {rec:.12f} (H({n})*{n}^2 = {rec*n*n:.4f})")

    triples_n = get_triples(n)
    candidates: List[Tuple[float, np.ndarray, str]] = []

    # --- Phase 1: Optimize (n+1) with C2 symmetry on GPU, then drop 1 point ---
    if n % 2 == 1:
        n_even = n + 1
        print(f"\n[Phase 1] GPU optimizing n={n_even} with C2 symmetry ({batch_c2} x {gpu_steps} steps)...")
        t1 = time.time()
        init_c2 = build_initial_batch(n_even, batch_c2, seed=seed, symmetry="c2")
        pts_c2, vals_c2 = gpu_optimize_batch(init_c2, steps=gpu_steps, device="cuda", symmetry="c2")
        order_c2 = np.argsort(-vals_c2)
        print(
            f"  Done in {time.time() - t1:.1f}s | C2({n_even}) top1={vals_c2[order_c2[0]]:.9f}, "
            f"top10={vals_c2[order_c2[min(9, batch_c2 - 1)]]:.9f}"
        )

        # For each top C2(n+1) configuration, try dropping each of the (n+1)//2 unique orbit points
        # Pick the best drop-1 seeds before SLP polishing
        drop_seeds: List[Tuple[float, np.ndarray]] = []
        for rank in range(min(top_c2, batch_c2)):
            p_even = pts_c2[order_c2[rank]]
            # Polish n+1 slightly first? No, directly evaluate dropping each of first half points
            best_drop_val = -1.0
            best_drop_pts = None
            for d in range(n_even // 2):
                p_sub = np.delete(p_even, d, axis=0)
                val, _ = min_triangle_area_float(p_sub, triples_n)
                if val > best_drop_val:
                    best_drop_val = val
                    best_drop_pts = p_sub
            assert best_drop_pts is not None
            drop_seeds.append((best_drop_val, best_drop_pts))

        print(f"  Polishing {len(drop_seeds)} drop-1 seeds in parallel...")
        t_p = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(polish_worker, [(p, 200, 0.04, 240) for _, p in drop_seeds]))
        for pol_pts, pol_val in results:
            candidates.append((pol_val, pol_pts, f"c2_{n_even}_drop1"))
        candidates.sort(key=lambda x: -x[0])
        gap = f" ({(candidates[0][0] / rec - 1) * 100:+.3f}%)" if rec else ""
        print(f"  Phase 1 best after SLP ({time.time() - t_p:.1f}s): {candidates[0][0]:.12f}{gap}")

    # --- Phase 2: Direct asymmetric GPU search + mirror_x + mirror_diag ---
    for sym_name, b_sz in [("none", batch_direct), ("mirror_x", batch_direct // 2), ("mirror_diag", batch_direct // 2)]:
        print(f"\n[Phase 2 - {sym_name}] GPU optimizing n={n} ({b_sz} x {gpu_steps} steps)...")
        t2 = time.time()
        init_p = build_initial_batch(n, b_sz, seed=seed + hash(sym_name) % 10000, symmetry=sym_name)
        pts_out, vals_out = gpu_optimize_batch(init_p, steps=gpu_steps, device="cuda", symmetry=sym_name)
        ord_p = np.argsort(-vals_out)
        print(f"  Done in {time.time() - t2:.1f}s | GPU top1={vals_out[ord_p[0]]:.9f}")

        k_pol = top_direct if sym_name == "none" else max(8, top_direct // 2)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(polish_worker, [(pts_out[ord_p[i]], 200, 0.035, 240) for i in range(min(k_pol, b_sz))]))
        for pol_pts, pol_val in results:
            candidates.append((pol_val, pol_pts, sym_name))
        candidates.sort(key=lambda x: -x[0])
        gap = f" ({(candidates[0][0] / rec - 1) * 100:+.3f}%)" if rec else ""
        print(f"  Overall best so far: {candidates[0][0]:.12f} [{candidates[0][2]}]{gap}")

    # --- Phase 3: Evolutionary GPU refinement from top elites + Parallel Basin-Hopping ---
    print(f"\n[Phase 3] Evolutionary GPU burst from top elites...")
    rng = np.random.default_rng(seed + 777)
    elites = candidates[:16]
    evo_init = np.empty((batch_direct, n, 2), dtype=np.float64)
    for b in range(batch_direct):
        _, base, _ = elites[b % len(elites)]
        cand = base.copy()
        mode = b % 5
        if mode == 0:
            cand = np.clip(cand + rng.normal(0.0, 0.025, size=(n, 2)), 0.0, 1.0)
        elif mode == 1:
            cand = np.clip(cand + rng.normal(0.0, 0.06, size=(n, 2)), 0.0, 1.0)
        elif mode == 2:
            pick = rng.choice(n, size=3, replace=False)
            cand[pick] = np.clip(cand[pick] + rng.normal(0.0, 0.15, size=(3, 2)), 0.0, 1.0)
        elif mode == 3:
            idx = int(rng.integers(0, n))
            cand[idx] = rng.random(2)
        else:
            # Slight rotation/stretch around center
            ang = rng.uniform(-0.12, 0.12)
            ca, sa = np.cos(ang), np.sin(ang)
            R = np.array([[ca, -sa], [sa, ca]])
            cand = np.clip((cand - 0.5) @ R.T * rng.uniform(0.97, 1.04) + 0.5, 0.0, 1.0)
        evo_init[b] = cand

    t3 = time.time()
    evo_pts, evo_vals = gpu_optimize_batch(evo_init, steps=gpu_steps, lr_start=0.015, lr_end=0.0003, device="cuda")
    ord_e = np.argsort(-evo_vals)
    print(f"  Evo GPU done in {time.time() - t3:.1f}s | GPU top1={evo_vals[ord_e[0]]:.9f}")

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(polish_worker, [(evo_pts[ord_e[i]], 220, 0.03, 240) for i in range(top_direct)]))
    for pol_pts, pol_val in results:
        candidates.append((pol_val, pol_pts, "evo"))
    candidates.sort(key=lambda x: -x[0])

    print(f"\n[Phase 4] Parallel Basin-Hopping on top {min(workers, len(candidates))} elites ({hops} hops each)...")
    t4 = time.time()
    top_for_bh = candidates[: min(workers, len(candidates))]
    bh_tasks = [(p, hops, 0.03, seed + 5000 + i) for i, (_, p, _) in enumerate(top_for_bh)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        bh_results = list(ex.map(basinhop_worker, bh_tasks))
    for i, (bh_pts, bh_val) in enumerate(bh_results):
        candidates.append((bh_val, bh_pts, f"bh_{top_for_bh[i][2]}"))
    candidates.sort(key=lambda x: -x[0])
    print(f"  Basin-hopping done in {time.time() - t4:.1f}s")

    best_val, best_pts, best_src = candidates[0]
    # Final ultra-precision SLP polish
    best_pts, best_val = slp_polish(best_pts, max_iters=500, init_radius=0.005, min_radius=1e-13, triples=triples_n)

    sol_path = out_dir / f"heilbronn_n{n}_best.json"
    img_path = out_dir / f"heilbronn_n{n}_best.png"
    exact_res = save_solution(
        sol_path,
        best_pts,
        meta={
            "source": best_src,
            "elapsed_sec": round(time.time() - t0, 2),
        },
    )
    plot_configuration(best_pts, img_path, title_extra=f"| src={best_src}")

    print("\n================ FINAL VERIFIED RESULT ================")
    print(f"n            : {n}")
    print(f"best_source  : {best_src}")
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
    parser.add_argument("--n", type=int, default=27)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--hops", type=int, default=14)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    attack_odd_n(
        n=args.n,
        batch_c2=args.batch,
        batch_direct=args.batch,
        gpu_steps=args.steps,
        hops=args.hops,
        seed=args.seed,
        out_dir=Path(__file__).resolve().parent / "results",
    )
