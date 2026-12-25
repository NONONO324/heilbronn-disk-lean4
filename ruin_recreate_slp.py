"""
Parallel GPU Global Teleport + Multi-Point Ruin-and-Recreate (LNS) + Trust-Region SLP
for breaking world records on the Heilbronn Triangle Problem in [0, 1]^2.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np

from slp_polish import polish_worker, slp_polish
from verify import KNOWN_RECORDS, get_triples, save_solution, triangle_areas_float


def run_ruin_recreate(
    n: int = 27,
    grid_res: int = 129,
    beam_width: int = 3,
    rounds: int = 25,
    seed: int = 2026,
    init_json: Path | None = None,
) -> None:
    # Lazy imports so Windows spawned workers never load torch or matplotlib!
    import json
    from teleport_slp import GPUTeleporter, greedy_buildup
    from visualize import plot_configuration

    t0 = time.time()
    rec = KNOWN_RECORDS.get(n)
    workers = max(1, min(os.cpu_count() or 4, 12))
    triples = get_triples(n)
    act_k_fast = min(len(triples), max(180, 14 * n))
    act_k_full = min(len(triples), max(280, 20 * n))
    rng = np.random.default_rng(seed)

    print(f"=== Parallel Ruin-and-Recreate + GPU Teleport + SLP | n={n} | workers={workers} ===", flush=True)
    if rec:
        print(f"Target world record: {rec:.12f} (H({n})*{n}^2 = {rec * n * n:.4f})", flush=True)

    tp = GPUTeleporter(grid_res=grid_res, device="cuda")

    if init_json is not None and init_json.exists():
        data = json.loads(init_json.read_text(encoding="utf-8"))
        start_pts = np.array(data["points"], dtype=np.float64)
        cur_pts, cur_val = slp_polish(start_pts, max_iters=250, active_k=act_k_full, triples=triples)
        print(f"Loaded initial seed from {init_json.name}: area={cur_val:.12f}", flush=True)
    else:
        print("\n[Stage 1] Fast GPU Beam Greedy Build-up (n=4 -> target)...", flush=True)
        beam = greedy_buildup(n, tp, beam_width=beam_width, seed=seed)
        cur_val, cur_pts = beam[0]

    best_pts, best_val = cur_pts.copy(), cur_val
    gap0 = f" ({(best_val / rec - 1) * 100:+.3f}%)" if rec else ""
    print(f"\n[Stage 2] Parallel Steepest-Teleport + Ruin-and-Recreate ({rounds} rounds) | start={best_val:.12f}{gap0}", flush=True)

    out_dir = Path(__file__).resolve().parent / "results"
    sol_path = out_dir / f"lns_n{n}.json"
    img_path = out_dir / f"lns_n{n}.png"

    def checkpoint(pts_save: np.ndarray, tag: str):
        exact = save_solution(sol_path, pts_save, meta={"method": "parallel_lns_teleport_slp", "tag": tag})
        plot_configuration(pts_save, img_path, title_extra=f"| {tag}")
        return exact

    stagnation = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in range(1, rounds + 1):
            r_t0 = time.time()
            areas = triangle_areas_float(cur_pts, triples)
            # Identify points involved in the tightest triangles
            tight_k = min(12, len(areas) - 1)
            tight_tris = triples[np.argpartition(areas, tight_k)[:tight_k]]
            hot_pts = list(dict.fromkeys(int(x) for x in tight_tris.reshape(-1)))

            batch_cands: List[np.ndarray] = []

            if stagnation < 2:
                # Mode A: Parallel 1-point exhaustive teleport across hot points
                mode_name = "1-pt-teleport"
                for drop_i in hot_pts[: workers]:
                    rem = np.delete(cur_pts, drop_i, axis=0)
                    spots = tp.best_insertion_positions(rem, top_k=4, min_sep=0.045, rng=rng)
                    old_pos = cur_pts[drop_i]
                    far = [s for s in spots if np.linalg.norm(s[1] - old_pos) > 0.035]
                    pick_spots = far[:2] if far else spots[:1]
                    for _, pos in pick_spots:
                        batch_cands.append(np.vstack([rem, pos[None, :]]))
                        if len(batch_cands) >= workers:
                            break
                    if len(batch_cands) >= workers:
                        break
            else:
                # Mode B: Parallel k-point Ruin-and-Recreate (k = 2, 3, or 4 points)
                k_ruin = 2 if stagnation < 5 else (3 if stagnation < 9 else 4)
                mode_name = f"{k_ruin}-pt-ruin"
                for w_i in range(workers):
                    # Always ruin at least 1 hot point, plus k_ruin-1 others
                    drop_set = [int(rng.choice(hot_pts[: min(8, len(hot_pts))]))]
                    # Half the time ruin spatially nearby points (cluster ruin), half random
                    if w_i % 2 == 0:
                        dists = np.linalg.norm(cur_pts - cur_pts[drop_set[0]], axis=1)
                        near = np.argsort(dists)[1 : min(n, k_ruin + 3)]
                        extra = rng.choice(near, size=k_ruin - 1, replace=False)
                    else:
                        pool = [idx for idx in range(n) if idx not in drop_set]
                        extra = rng.choice(pool, size=k_ruin - 1, replace=False)
                    drop_set.extend(int(x) for x in extra)

                    rem = np.delete(cur_pts, drop_set, axis=0)
                    # Sequentially re-insert k_ruin points using GPU global grid scan
                    for step_ins in range(k_ruin):
                        spots = tp.best_insertion_positions(rem, top_k=4, min_sep=0.04, rng=rng)
                        # Softly sample among top 3 pockets for diversity across workers
                        pick_idx = 0 if (w_i < 3) else int(rng.integers(0, min(3, len(spots))))
                        rem = np.vstack([rem, spots[pick_idx][1][None, :]])
                    batch_cands.append(rem)

            # Polish all candidate configurations in parallel on CPU!
            tasks = [(c, 200, 0.045, act_k_fast) for c in batch_cands]
            results = list(ex.map(polish_worker, tasks))
            results.sort(key=lambda x: -x[1])
            top_pts, top_val = results[0]

            improved_global = False
            if top_val > best_val + 1e-11:
                # Tighter polish on new global champion
                top_pts, top_val = slp_polish(top_pts, max_iters=400, init_radius=0.015, active_k=act_k_full, triples=triples)
                best_pts, best_val = top_pts.copy(), top_val
                cur_pts, cur_val = top_pts.copy(), top_val
                stagnation = 0
                improved_global = True
                checkpoint(best_pts, f"r{r}_{mode_name}")
            elif top_val > cur_val + 1e-11:
                cur_pts, cur_val = top_pts.copy(), top_val
                stagnation = 0
            else:
                stagnation += 1
                # Accept slightly worse move on deep stagnation to escape basin
                if stagnation >= 4 and top_val > best_val * 0.96:
                    cur_pts, cur_val = top_pts.copy(), top_val
                elif stagnation >= 12:
                    cur_pts, cur_val = best_pts.copy(), best_val
                    stagnation = 2

            gap = f" ({(best_val / rec - 1) * 100:+.3f}% vs rec)" if rec else ""
            star = " *** NEW BEST ***" if improved_global else ""
            print(
                f"  [Round {r:2d}/{rounds} | {mode_name:13s} | {time.time() - r_t0:4.1f}s] "
                f"round_top={top_val:.10f} | best={best_val:.10f}{gap}{star}",
                flush=True,
            )

    # Final ultra-tight exact polish & verification
    best_pts, best_val = slp_polish(best_pts, max_iters=600, init_radius=0.008, min_radius=1e-13, active_k=act_k_full, triples=triples)
    exact_res = checkpoint(best_pts, "final")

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
    parser.add_argument("--n", type=int, default=27)
    parser.add_argument("--grid", type=int, default=129)
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--init", type=str, default="")
    args = parser.parse_args()

    run_ruin_recreate(
        n=args.n,
        grid_res=args.grid,
        beam_width=args.beam,
        rounds=args.rounds,
        seed=args.seed,
        init_json=Path(args.init) if args.init else None,
    )
