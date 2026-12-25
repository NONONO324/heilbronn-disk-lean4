"""
Master Reproducible Discovery & Lean 4 Certification Pipeline
for Heilbronn's Triangle Problem in the Closed Unit Disk (Erdős Problem #507).

Usage examples:
  # 1) Full C_k rotational symmetry search + Drop-1 odd-n expansion + Lean 4 export + verification:
  python run_pipeline.py --ns 16 18 20 24 25 28 30 --mode ck --batches 4 --drop1

  # 2) Asymmetric evolutionary GPU + Tangential-SLP search (like n=14 world record):
  python run_pipeline.py --ns 14 15 17 --mode free --batches 8 --evo 16

  # 3) Export & verify Lean 4 certificates from all existing results without re-running GPU:
  python run_pipeline.py --export-only
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from disk_ck_hunter import hunt_disk_ck, valid_ck_modes
from disk_hunter import hunt_disk, plot_disk_config, slp_polish_disk, verify_disk_exact_rational
from export_lean4 import generate_lean4_disk_proof
from verify_all_certs import verify_lean_file


def run_drop1_from_results(res_dir: Path, ns_source: list[int]) -> None:
    """For each source n in ns_source, drop 1 point from its best result and polish (n-1)."""
    for src_n in ns_source:
        ck_file = res_dir / f"disk_ck_n{src_n}.json"
        if not ck_file.exists():
            continue
        d = json.loads(ck_file.read_text(encoding="utf-8"))
        pts = np.array(d["points"], dtype=np.float64)
        n_odd = src_n - 1
        # Sample up to 8 distinct points (covers all orbits for C_k symmetries)
        step = max(1, src_n // 8)
        best_v, best_p = -1.0, None
        for idx in range(0, src_n, step):
            sub = np.delete(pts, idx, axis=0)
            p_pol, v_pol = slp_polish_disk(sub, max_iters=500, init_radius=0.05, min_radius=1e-14)
            if v_pol > best_v:
                best_v, best_p = v_pol, p_pol
        assert best_p is not None
        exact = verify_disk_exact_rational(best_p, scale=10**12)
        out_j = res_dir / f"disk_drop1_n{n_odd}.json"
        out_p = res_dir / f"disk_drop1_n{n_odd}.png"
        # Only overwrite if better than existing drop1
        if out_j.exists():
            old_v = float(json.loads(out_j.read_text(encoding="utf-8"))["exact_float"])
            if exact["exact_float"] <= old_v:
                continue
        out_j.write_text(
            json.dumps(
                {
                    **exact,
                    "worst_triple": list(exact["worst_triple"]),
                    "points": best_p.tolist(),
                    "source": f"drop1_from_n{src_n}",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        plot_disk_config(best_p, out_p, exact["exact_float"], title_extra=f"| drop1(n={src_n})")
        ef = exact["exact_float"]
        print(f"  [Drop-1 n={src_n} -> {n_odd}] exact={ef:.12f} | n^2*A={ef*n_odd*n_odd:.4f} | A/pi={ef/math.pi:.9f}", flush=True)


def export_and_verify_all(res_dir: Path, lean_dir: Path) -> None:
    """Export best verified JSON for every n into pure Lean 4 certificates and verify them."""
    best_by_n: dict[int, tuple[float, Path]] = {}
    for jf in sorted(res_dir.glob("disk*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            if "int_points" not in d or "scale" not in d:
                continue
            n_val = int(d["n"])
            ef = float(d["exact_float"])
            if n_val not in best_by_n or ef > best_by_n[n_val][0]:
                best_by_n[n_val] = (ef, jf)
        except Exception:
            continue

    print(f"\n=== Exporting & Verifying {len(best_by_n)} Pure Lean 4 Certificates ===", flush=True)
    print(f"{'n':>3s} | {'Source JSON':26s} | {'alpha_disk (R=1)':>17s} | {'alpha/pi':>13s} | {'n^2*A':>7s} | Lean 4 File")
    print("-" * 100)
    for n_val in sorted(best_by_n.keys()):
        _, jf = best_by_n[n_val]
        lean_file = lean_dir / f"HeilbronnDiskN{n_val}.lean"
        generate_lean4_disk_proof(jf, lean_file)
        ver = verify_lean_file(lean_file)
        print(
            f"{n_val:3d} | {jf.name:26s} | {ver['exact_float']:17.14f} | "
            f"{ver['unit_area_float']:13.10f} | {ver['n2_area']:7.3f} | {lean_file.name} [OK]"
        )


def main():
    parser = argparse.ArgumentParser(description="Heilbronn Unit Disk Discovery + Lean 4 Certification Pipeline")
    parser.add_argument("--ns", type=int, nargs="+", default=[14, 15, 16, 18, 20, 22, 24, 25, 26, 28, 30])
    parser.add_argument("--mode", choices=["ck", "free", "both"], default="ck")
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--evo", type=int, default=12)
    parser.add_argument("--drop1", action="store_true", help="Also derive (n-1) solutions by dropping 1 point")
    parser.add_argument("--export-only", action="store_true", help="Skip GPU search; export & verify Lean 4 certs")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    res_dir = base_dir / "results"
    lean_dir = base_dir / "lean_certs"

    if not args.export_only:
        for n_val in args.ns:
            if args.mode in ("ck", "both") and valid_ck_modes(n_val):
                hunt_disk_ck(n_val, batches=args.batches, batch_size=args.batch_size, steps=args.steps)
            if args.mode in ("free", "both") or not valid_ck_modes(n_val):
                bs = min(args.batch_size, 4096 if n_val <= 15 else 2048)
                hunt_disk(n=n_val, num_batches=args.batches, batch_size=bs, gpu_steps=args.steps, evo_rounds=args.evo)
        if args.drop1:
            print("\n=== Running Drop-1 Expansion ===", flush=True)
            run_drop1_from_results(res_dir, args.ns)

    export_and_verify_all(res_dir, lean_dir)


if __name__ == "__main__":
    main()
