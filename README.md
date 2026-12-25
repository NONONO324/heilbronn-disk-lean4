# Certified Lean 4 Lower Bounds for Heilbronn's Triangle Problem in the Closed Unit Disk ($14 \le n \le 30$)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25631935.svg)](https://doi.org/10.5281/zenodo.25631935)
[![Lean 4 Verification](https://img.shields.io/badge/Lean%204-4.37.1%20Pure%20Kernel%20(decide)-brightgreen)](lean_certs/)
[![Axioms](https://img.shields.io/badge/Axioms-propext%20only%20(0%20sorry)-blue)](lean_certs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Complete suite of 17 zero-dependency, pure-kernel Lean 4 formal lower-bound certificates** covering **every integer $14 \le n \le 30$** for **Heilbronn's Triangle Problem in the Closed Unit Disk** ($x^2 + y^2 \le 1$, radius $R = 1$, Erdős Problem #507), discovered via GPU-accelerated batched optimization (zero-autograd cuBLAS SGEMM) and Tangential-Linearized Trust-Region Sequential Linear Programming (SLP).

---

## Highlights

* **100% Pure Lean 4 Kernel Proofs (`by decide`) with Automated Axiom Audit:** All **17** files in [`lean_certs/`](lean_certs/) compile under stock **Lean 4.37.1** with **zero external libraries (no Mathlib)**, **zero `sorry`**, **zero `native_decide`**, and depend **only on `[propext]`** — enforced automatically by `#print axioms` inside [`verify_lean_all.ps1`](verify_lean_all.ps1) and [`verify_lean_all.sh`](verify_lean_all.sh).
* **Complete Coverage of $14 \le n \le 30$ (No Gaps):** Every integer from $n = 14$ through $n = 30$ is formally certified and strictly monotone decreasing ($\alpha_{\text{disk}}(14) > \alpha_{\text{disk}}(15) > \dots > \alpha_{\text{disk}}(30)$).
* **8 Certificates Matching December 2026 Best-Known Values (to 11–12 Significant Digits):**
  * **$n = 14$ (Asymmetric / $C_1$):** $\alpha_{\text{disk}}(14) \ge 0.07671588577013$ — independently reproduces Hanyu Yang's August 2026 bound ([Zenodo DOI: 10.5281/zenodo.22091169](https://doi.org/10.5281/zenodo.22091169), proven optimal by Rhys Chappell in December 2026) as a standalone pure-kernel Lean 4 theorem.
  * **$n = 15$ ($D_1$) & $n = 16$ ($D_4$):** $\alpha_{\text{disk}}(15) \ge 0.07003952212759$, $\alpha_{\text{disk}}(16) \ge 0.06613476431031$ — match David Cantrell's 2006–2007 records.
  * **$n = 17$ ($C_1$), $n = 18$ ($D_6$), $n = 20$ ($D_5$):** $\alpha_{\text{disk}}(17) \ge 0.05339787545473$, $\alpha_{\text{disk}}(18) \ge 0.05320886610401$, $\alpha_{\text{disk}}(20) \ge 0.04185110442551$ — match Ethan Hendren's December 2026 records.
  * **$n = 27$ ($D_1$) & $n = 28$ ($D_7$):** $\alpha_{\text{disk}}(27) \ge 0.02347117601396$, $\alpha_{\text{disk}}(28) \ge 0.02291024704176$ ($n^2\alpha = 17.962$) — match Nathan Sudermann-Merx's December 2026 records.

---

## Visual Gallery

| $n = 14$ ($C_1$ asymmetric, 8 bnd + 6 int) | $n = 16$ ($D_4$, 8 bnd + 8 int) |
| :---: | :---: |
| ![n=14](results/disk_n14.png) | ![n=16](results/disk_n16.png) |
| **$n = 18$ ($D_6$, 12 bnd + 6 int)** | **$n = 28$ ($D_7$, 14 bnd + 14 int)** |
| ![n=18](results/disk_ck_n18.png) | ![n=28](results/disk_ck_n28.png) |

---

## Certified Lower-Bound Table ($R = 1$ Closed Unit Disk)

All certificates use exact integer coordinates $(X_i, Y_i)$ at scale $S = 10^{12}$ satisfying $X_i^2 + Y_i^2 \le S^2$ and $|(X_j - X_i)(Y_k - Y_i) - (Y_j - Y_i)(X_k - X_i)| \ge B$ for all $0 \le i < j < k < n$, rigorously certifying $\alpha_{\text{disk}}(n) \ge \frac{B}{2 S^2}$. All decimal bounds below are **truncated downward** so each displayed number is a strict lower bound.

| $n$ | Realized Symmetry / Method | $\alpha_{\text{disk}}(n) \ge$ ($R = 1$) | $\alpha_{\text{disk}}(n) / \pi \ge$ (Unit Area) | $n^2 \cdot \alpha$ | Triples $\binom{n}{3}$ | Lean 4 Kernel Time | Status vs. Dec 2026 Records | Certificate |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **14** | $C_1$ asymmetric (8 bnd + 6 int) | `0.07671588577013` | `0.0244194248` | `15.036` | 364 | 2.79s | Matches proven opt. (Yang / Chappell) | [`HeilbronnDiskN14.lean`](lean_certs/HeilbronnDiskN14.lean) |
| **15** | $D_1$ / Free (6 bnd + 9 int) | `0.07003952212759` | `0.0222942723` | `15.759` | 455 | 1.43s | Matches record (Cantrell) | [`HeilbronnDiskN15.lean`](lean_certs/HeilbronnDiskN15.lean) |
| **16** | $D_4$ (8 bnd + 8 int) | `0.06613476431031` | `0.0210513493` | `16.930` | 560 | 1.42s | Matches record (Cantrell) | [`HeilbronnDiskN16.lean`](lean_certs/HeilbronnDiskN16.lean) |
| **17** | $C_1$ / $C_6(18)$ drop-1 + SLP | `0.05339787545473` | `0.0169970716` | `15.432` | 680 | 1.45s | Matches record (Hendren) | [`HeilbronnDiskN17.lean`](lean_certs/HeilbronnDiskN17.lean) |
| **18** | $D_6$ (12 bnd + 6 int) | `0.05320886610401` | `0.0169369081` | `17.240` | 816 | 1.59s | Matches record (Hendren) | [`HeilbronnDiskN18.lean`](lean_certs/HeilbronnDiskN18.lean) |
| **19** | $C_1$ / $C_5(20)$ drop-1 + SLP | `0.04185110442583` | `0.0133216202` | `15.108` | 969 | 1.67s | Certified floor (-4.93%) | [`HeilbronnDiskN19.lean`](lean_certs/HeilbronnDiskN19.lean) |
| **20** | $D_5$ (10 bnd + 10 int) | `0.04185110442551` | `0.0133216202` | `16.740` | 1,140 | 1.74s | Matches record (Hendren) | [`HeilbronnDiskN20.lean`](lean_certs/HeilbronnDiskN20.lean) |
| **21** | $C_1$ / $(C_7{+}0)(22)$ drop-1 + SLP | `0.03435243438684` | `0.0109347194` | `15.149` | 1,330 | 1.89s | Certified floor (-7.03%) | [`HeilbronnDiskN21.lean`](lean_certs/HeilbronnDiskN21.lean) |
| **22** | $D_7{+}0$ (14 bnd + 8 int) | `0.03391892969433` | `0.0107967306` | `16.417` | 1,540 | 1.98s | Certified floor (-1.62%) | [`HeilbronnDiskN22.lean`](lean_certs/HeilbronnDiskN22.lean) |
| **23** | $D_1$ / $C_6(24)$ drop-1 + SLP | `0.02720250659911` | `0.0086588267` | `14.390` | 1,771 | 2.12s | Certified floor (-11.90%) | [`HeilbronnDiskN23.lean`](lean_certs/HeilbronnDiskN23.lean) |
| **24** | $D_6$ (12 bnd + 12 int) | `0.02586993574297` | `0.0082346563` | `14.901` | 2,024 | 2.48s | Certified floor (-11.94%) | [`HeilbronnDiskN24.lean`](lean_certs/HeilbronnDiskN24.lean) |
| **25** | $C_1$ / $C_7(28)$ drop-3 + SLP | `0.02558309244966` | `0.0081433512` | `15.989` | 2,300 | 2.42s | Certified floor (-2.87%) | [`HeilbronnDiskN25.lean`](lean_certs/HeilbronnDiskN25.lean) |
| **26** | $C_1$ / $C_7(28)$ drop-2 + SLP | `0.02481936271994` | `0.0079002485` | `16.778` | 2,600 | 2.74s | Certified floor (-1.83%) | [`HeilbronnDiskN26.lean`](lean_certs/HeilbronnDiskN26.lean) |
| **27** | $D_1$ / $C_7(28)$ drop-1 + SLP | `0.02347117601396` | `0.0074711073` | `17.110` | 2,925 | 3.11s | Matches record (Sudermann-Merx) | [`HeilbronnDiskN27.lean`](lean_certs/HeilbronnDiskN27.lean) |
| **28** | $D_7$ (14 bnd + 14 int) | `0.02291024704176` | `0.0072925581` | `17.962` | 3,276 | 2.99s | Matches record (Sudermann-Merx) | [`HeilbronnDiskN28.lean`](lean_certs/HeilbronnDiskN28.lean) |
| **29** | $C_1$ / $C_6(30)$ drop-1 + SLP | `0.01674124788635` | `0.0053289047` | `14.079` | 3,654 | 3.34s | Certified floor (-19.76%) | [`HeilbronnDiskN29.lean`](lean_certs/HeilbronnDiskN29.lean) |
| **30** | $C_6$ (6 bnd + 24 int) | `0.01653929700616` | `0.0052646217` | `14.885` | 4,060 | 3.83s | Certified floor (-19.28%) | [`HeilbronnDiskN30.lean`](lean_certs/HeilbronnDiskN30.lean) |

> **Scope & Attribution Note:** This repository certifies explicit finite-$n$ lower bounds (existence proofs of point sets), not asymptotic bounds as $n \to \infty$ and not new world records. Record comparisons above are cross-checked against [Tej Stead's Heilbronn Triangle Problem tables](https://math.tejstead.com/heilbronn) (December 2026 canonical circle dataset, incorporating results by David Cantrell, Hanyu Yang, Rhys Chappell, Ethan Hendren, and Nathan Sudermann-Merx). "Matches" indicates agreement to 11–12 significant digits (differing only by $\sim 10^{-13}$ due to $S = 10^{12}$ inward integer snapping).

---

## Quick Verification (No GPU Required)

### Option A: Verify All 17 Proofs + Strict `#print axioms` Audit with Lean 4
```powershell
# Windows (PowerShell)
powershell -NoProfile -ExecutionPolicy Bypass -File .\verify_lean_all.ps1
```
```bash
# Linux / macOS
bash verify_lean_all.sh
```
Both scripts compile every `.lean` certificate under Lean 4 and verify via `#print axioms` that `pts_length`, `check_disk_ok`, `check_triples_ok`, `all_points_in_unit_disk`, and `all_triangles_lower_bound` use **zero `sorryAx`**, **zero compiler-trust axioms (`Lean.ofReduceBool`/`Lean.trustCompiler`)**, and **at most `[propext]`**.

You can also paste any file from `lean_certs/` directly into [live.lean-lang.org](https://live.lean-lang.org/) to verify it in your browser in ~2 seconds.

### Option B: Independent Zero-Dependency Python Integer Verifier
```bash
python verify_all_certs.py
```

---

## Reproducing the GPU + SLP Search

Install Python dependencies (`numpy`, `scipy`, `torch`, `matplotlib`):
```bash
pip install -r requirements.txt
```

Run the master pipeline:
```bash
# C_k rotational symmetry sweep + Drop-1 expansion + Lean 4 export & verification
python run_pipeline.py --ns 16 18 20 22 24 25 26 28 30 --mode ck --batches 4 --drop1

# Free asymmetric GPU evolutionary search + Tangential-SLP (reproduces n=14 record)
python run_pipeline.py --ns 14 15 17 --mode free --batches 10 --evo 18

# Export & verify Lean 4 certificates from existing JSON results only
python run_pipeline.py --export-only
```

---

## Repository Structure

```text
heilbronn_lab/
├── lean_certs/              # 17 standalone pure-kernel Lean 4 proof certificates (n=14..30)
├── results/                 # Certified disk JSON coordinate files + visualizations (.png)
├── run_pipeline.py          # Master reproducible search -> Lean 4 export -> verify pipeline
├── disk_hunter.py           # Asymmetric GPU cuBLAS Soft-Min + Tangential-SLP for Unit Disk
├── disk_ck_hunter.py        # Arbitrary C_k rotational symmetry (+ odd-k center) Disk Hunter
├── export_lean4.py          # Pure Core Lean 4 proof generator (zero Mathlib, zero sorry)
├── verify_all_certs.py      # Standalone Python exact-integer verifier parsing .lean files
├── verify_lean_all.ps1      # One-click Windows Lean 4 verification + strict #print axioms audit
├── verify_lean_all.sh       # One-click Linux/macOS Lean 4 verification + strict #print axioms audit
├── REPORT.md                # Technical note describing methodology, proofs, and results
├── CITATION.cff             # Machine-readable citation metadata (GitHub / Zenodo)
└── ci/verify-lean.yml       # Ready-to-use GitHub Actions Lean 4 CI workflow template
```

---

## Further Reading & Technical Note

See [`REPORT.md`](REPORT.md) for the mathematical formulation, GPU/SLP optimization architecture, Lean 4 soundness proof overview, and exact integer bounds $B$ for all 17 values $14 \le n \le 30$.

## License

MIT License — see [`LICENSE`](LICENSE).
