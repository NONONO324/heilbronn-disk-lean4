"""
Master Reproducible Discovery & Lean 4 Certification Pipeline
for Heilbronn's Triangle Problem in the Closed Unit Disk (Erdős Problem #507).

Usage examples:
  # 1) Full C_k rotational symmetry search + iterative Drop-m expansion (depth 3 covers 28->27->26->25 & 22->21):
  python run_pipeline.py --ns 16 18 20 22 24 25 26 28 30 --mode ck --batches 4 --drop1 --drop-depth 3

  # 2) Asymmetric evolutionary GPU + Tangential-SLP search (reproduces n=14 record):
  python run_pipeline.py --ns 14 15 17 --mode free --batches 10 --evo 18

  # 3) Export & verify Lean 4 certificates from existing JSON results (add --verify-lean to also run Lean 4):
  python run_pipeline.py --export-only --verify-lean
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from disk_ck_hunter import hunt_disk_ck, valid_ck_modes
from disk_hunter import hunt_disk, plot_disk_config, slp_polish_disk, verify_disk_exact_rational
from export_lean4 import generate_lean4_disk_proof
from verify_all_certs import verify_directory, verify_lean_file


def _best_disk_json_for_n(res_dir: Path, n_val: int) -> Path | None:
    best_v, best_p = -1.0, None
    for jf in sorted(res_dir.glob("disk*.json")):
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            if int(d.get("n", -1)) != n_val or "points" not in d:
                continue
            ef = float(d["exact_float"])
            if ef > best_v:
                best_v, best_p = ef, jf
        except Exception:
            continue
    return best_p


def run_drop_cascade_from_results(res_dir: Path, ns_source: list[int], drop_depth: int = 1) -> None:
    """
    For each source n in ns_source, iteratively drop 1 point up to `drop_depth` times
    (e.g., depth=3 derives 27, 26, 25 from C_7(28), and depth>=1 derives 21 from (C_7+0)(22))
    and polish each child with full asymmetric Tangential-SLP.
    """
    for src_n in sorted(set(ns_source), reverse=True):
        cur_n = src_n
        cur_file = _best_disk_json_for_n(res_dir, cur_n)
        if cur_file is None:
            continue
        origin_tag = json.loads(cur_file.read_text(encoding="utf-8")).get("tag") or f"n{src_n}"
        local_drop = 0

        for d_step in range(1, drop_depth + 1):
            n_child = cur_n - 1
            if n_child < 14:
                break
            local_drop += 1
            d = json.loads(cur_file.read_text(encoding="utf-8"))
            pts = np.array(d["points"], dtype=np.float64)
            # Check every single-point deletion for complete coverage of orbits
            best_v, best_p = -1.0, None
            for idx in range(len(pts)):
                sub = np.delete(pts, idx, axis=0)
                p_pol, v_pol = slp_polish_disk(sub, max_iters=500, init_radius=0.05, min_radius=1e-14)
                if v_pol > best_v:
                    best_v, best_p = v_pol, p_pol
            assert best_p is not None
            exact = verify_disk_exact_rational(best_p, scale=10**12)
            out_j = res_dir / f"disk_drop1_n{n_child}.json"
            out_p = res_dir / f"disk_drop1_n{n_child}.png"
            tag = f"{origin_tag}-drop{local_drop}"

            # Only overwrite if strictly better than any existing drop file for n_child
            if out_j.exists():
                old_v = float(json.loads(out_j.read_text(encoding="utf-8"))["exact_float"])
                if exact["exact_float"] <= old_v:
                    cur_n = n_child
                    cur_file = _best_disk_json_for_n(res_dir, n_child)
                    if cur_file is None:
                        break
                    origin_tag = json.loads(cur_file.read_text(encoding="utf-8")).get("tag") or f"n{n_child}"
                    local_drop = 0
                    continue

            out_j.write_text(
                json.dumps(
                    {
                        **exact,
                        "worst_triple": list(exact["worst_triple"]),
                        "points": best_p.tolist(),
                        "source": tag,
                        "tag": tag,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            plot_disk_config(best_p, out_p, exact["exact_float"], title_extra=f"| {tag}")
            ef = exact["exact_float"]
            print(
                f"  [Drop-{d_step} n={src_n} -> {n_child}] exact={ef:.12f} | "
                f"n^2*A={ef*n_child*n_child:.4f} | A/pi={ef/math.pi:.9f}",
                flush=True,
            )
            cur_n = n_child
            cur_file = out_j


def export_and_verify_all(res_dir: Path, lean_dir: Path, verify_lean: bool = False) -> None:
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

    expected_ns = list(range(14, 31))
    if not best_by_n:
        raise SystemExit(f"Error: no verified disk*.json files found in {res_dir}")
    missing_ns = [n_req for n_req in expected_ns if n_req not in best_by_n]
    if missing_ns:
        raise SystemExit(f"Error: missing verified disk*.json sources for n={missing_ns} in {res_dir}")

    print(f"\n=== Exporting & Verifying {len(best_by_n)} Pure Lean 4 Certificates (Python Exact-Integer) ===", flush=True)
    print(f"{'n':>3s} | {'Source JSON':26s} | {'alpha_disk >= (floor)':>21s} | {'alpha/pi >=':>13s} | {'n^2*A':>7s} | Lean 4 File")
    print("-" * 105)
    for n_val in sorted(best_by_n.keys()):
        _, jf = best_by_n[n_val]
        lean_file = lean_dir / f"HeilbronnDiskN{n_val}.lean"
        generate_lean4_disk_proof(jf, lean_file)
        ver = verify_lean_file(lean_file)
        print(
            f"{n_val:3d} | {jf.name:26s} | {ver['floor14']:>21s} | "
            f"{ver['ua10_floor']:>13s} | {ver['n2_area']:7.3f} | {lean_file.name} [OK]"
        )

    # Aggregate manifest & strict monotonicity validation across the exported certificate directory
    verify_directory(lean_dir, allow_subset=False)

    if verify_lean:
        base_dir = Path(__file__).resolve().parent
        print("\n=== Running Lean 4 Kernel + Axiom Verification ===", flush=True)
        if os.name == "nt":
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(base_dir / "verify_lean_all.ps1")]
        else:
            cmd = ["bash", str(base_dir / "verify_lean_all.sh")]
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            raise SystemExit(rc)


def main():
    parser = argparse.ArgumentParser(description="Heilbronn Unit Disk Discovery + Lean 4 Certification Pipeline")
    parser.add_argument("--ns", type=int, nargs="+", default=[14, 15, 16, 18, 20, 22, 24, 25, 26, 28, 30])
    parser.add_argument("--mode", choices=["ck", "free", "both"], default="ck")
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--evo", type=int, default=12)
    parser.add_argument("--drop1", action="store_true", help="Derive (n-1..n-drop_depth) solutions by iterative point deletion")
    parser.add_argument("--drop-depth", type=int, default=1, help="Iterative drop depth when --drop1 is enabled (use 3 for 28->27->26->25)")
    parser.add_argument("--export-only", action="store_true", help="Skip GPU search; export & verify Lean 4 certs")
    parser.add_argument("--verify-lean", action="store_true", help="Also run Lean 4 kernel + axiom audit script after Python verification")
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
            print(f"\n=== Running Iterative Drop Expansion (depth={args.drop_depth}) ===", flush=True)
            run_drop_cascade_from_results(res_dir, args.ns, drop_depth=args.drop_depth)

    export_and_verify_all(res_dir, lean_dir, verify_lean=args.verify_lean)


if __name__ == "__main__":
    main()
