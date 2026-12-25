# Certified Lean 4 Lower Bounds for Heilbronn's Triangle Problem in the Closed Unit Disk ($14 \le n \le 30$)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25631935.svg)](https://doi.org/10.5281/zenodo.25631935)
[![Lean 4 Verification](https://img.shields.io/badge/Lean%204-4.37.1%20Pure%20Kernel%20(decide)-brightgreen)](lean_certs/)
[![Axioms](https://img.shields.io/badge/Axioms-propext%20only%20(0%20sorry)-blue)](lean_certs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Complete suite of 17 zero-dependency, pure-kernel Lean 4 formal lower-bound certificates** covering **every integer $14 \le n \le 30$** for **Heilbronn's Triangle Problem in the Closed Unit Disk** ($x^2 + y^2 \le 1$, radius $R = 1$, Erdős Problem #507), discovered via GPU-accelerated batched optimization (zero-autograd cuBLAS SGEMM) and Tangential-Linearized Trust-Region Sequential Linear Programming (SLP).

---

## Highlights

* **100% Pure Lean 4 Kernel Proofs (`by decide`) with Strict Whole-Output Axiom Audit:** All **17** files in [`lean_certs/`](lean_certs/) compile under stock **Lean 4.37.1** with **zero external libraries (no Mathlib)**, **zero `sorry`**, **zero `native_decide`**, and depend **only on `[propext]`** — enforced via full `14..30` manifest verification, static source screening, and exact 5-line `#print axioms` output matching in [`verify_lean_all.ps1`](verify_lean_all.ps1) and [`verify_lean_all.sh`](verify_lean_all.sh).
* **Complete Coverage of $14 \le n \le 30$ (No Gaps):** Every integer from $n = 14$ through $n = 30$ is formally certified, and the 17 certified lower bounds decrease strictly with $n$.
* **8 Certificates Near-Matching December 2026 Best-Known Values (within $2.19\times 10^{-13}$ to $1.31\times 10^{-12}$ in radius-1 area):**
  * **$n = 14$ (Asymmetric / $C_1$):** $\alpha_{\text{disk}}(14) \ge 0.07671588577013$ — independently reproduces Hanyu Yang's August 2026 bound ([Zenodo DOI: 10.5281/zenodo.22091169](https://doi.org/10.5281/zenodo.22091169), within $8.98\times 10^{-13}$; optimality proof announced by Rhys Chappell, [Zenodo 25134829](https://zenodo.org/records/25134829), independent review pending) as a standalone pure-kernel Lean 4 theorem.
  * **$n = 15$ ($D_1$ approx.) & $n = 16$ ($D_4$ approx.):** $\alpha_{\text{disk}}(15) \ge 0.07003952212759$, $\alpha_{\text{disk}}(16) \ge 0.06613476431031$ — match David Cantrell's 2006–2007 records (within approx. $8.08\times 10^{-13}$ and $6.38\times 10^{-13}$).
  * **$n = 17$ ($C_1$), $n = 18$ ($D_6$ approx.), $n = 20$ ($D_5$ approx.):** $\alpha_{\text{disk}}(17) \ge 0.05339787545473$, $\alpha_{\text{disk}}(18) \ge 0.05320886610401$, $\alpha_{\text{disk}}(20) \ge 0.04185110442551$ — match Ethan Hendren's December 2026 records (within approx. $4.10\times 10^{-13}$ to $1.31\times 10^{-12}$).
  * **$n = 27$ ($D_1$ approx.) & $n = 28$ ($D_7$ approx.):** $\alpha_{\text{disk}}(27) \ge 0.02347117601396$, $\alpha_{\text{disk}}(28) \ge 0.02291024704176$ ($n^2\alpha = 17.962$) — match Nathan Sudermann-Merx's December 2026 records (within approx. $1.28\times 10^{-12}$ and $2.19\times 10^{-13}$).

---

## Visual Gallery

| $n = 14$ ($C_1$ asymmetric, 8 bnd + 6 int) | $n = 16$ ($D_4$, 8 bnd + 8 int) |
| :---: | :---: |
| ![n=14](results/disk_n14.png) | ![n=16](results/disk_n16.png) |
| **$n = 18$ ($D_6$, 12 bnd + 6 int)** | **$n = 28$ ($D_7$, 14 bnd + 14 int)** |
| ![n=18](results/disk_ck_n18.png) | ![n=28](results/disk_ck_n28.png) |

---

## Certified Lower-Bound Table ($R = 1$ Closed Unit Disk)

All certificates use exact integer coordinates $(X_i, Y_i)$ at scale $S = 10^{12}$ satisfying $X_i^2 + Y_i^2 \le S^2$ (strictly interior after inward snapping) and $|(X_j - X_i)(Y_k - Y_i) - (Y_j - Y_i)(X_k - X_i)| \ge B$ for all $0 \le i < j < k < n$, rigorously certifying $\alpha_{\text{disk}}(n) \ge \frac{B}{2 S^2}$. All decimal bounds below are **truncated downward** so each displayed number is a strict lower bound. Symmetry labels and boundary (`r > 0.999`) counts describe the **approximate / pre-snap** geometry (exact origin-preserving symmetries after integer snapping are $C_4$ for $n=16$, $C_2$ for $n=18, 24, 30$, and $C_1$ otherwise; $n=22$ includes the origin).

| $n$ | Approx. Symmetry / Method | $\alpha_{\text{disk}}(n) \ge$ ($R = 1$) | $\alpha_{\text{disk}}(n) / \pi \ge$ (Unit Area) | $n^2 \cdot \alpha$ | Triples $\binom{n}{3}$ | Lean 4 Kernel Time | Status vs. Dec 2026 Records | Certificate |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **14** | $C_1$ asymmetric (8 bnd + 6 int) | `0.07671588577013` | `0.0244194248` | `15.036` | 364 | 2.79s | Near-match (`-8.98e-13`, Yang / Chappell*) | [`HeilbronnDiskN14.lean`](lean_certs/HeilbronnDiskN14.lean) |
| **15** | $D_1$ / Free (6 bnd + 9 int) | `0.07003952212759` | `0.0222942723` | `15.759` | 455 | 1.43s | Near-match (`-8.08e-13`, Cantrell) | [`HeilbronnDiskN15.lean`](lean_certs/HeilbronnDiskN15.lean) |
| **16** | $D_4$ (8 bnd + 8 int) | `0.06613476431031` | `0.0210513493` | `16.930` | 560 | 1.42s | Near-match (`≈ -6.38e-13`, Cantrell) | [`HeilbronnDiskN16.lean`](lean_certs/HeilbronnDiskN16.lean) |
| **17** | $C_1$ / $C_6(18)$ drop-1 + SLP | `0.05339787545473` | `0.0169970716` | `15.432` | 680 | 1.45s | Near-match (`≈ -4.10e-13`, Hendren) | [`HeilbronnDiskN17.lean`](lean_certs/HeilbronnDiskN17.lean) |
| **18** | $D_6$ (12 bnd + 6 int) | `0.05320886610401` | `0.0169369081` | `17.240` | 816 | 1.59s | Near-match (`≈ -7.36e-13`, Hendren) | [`HeilbronnDiskN18.lean`](lean_certs/HeilbronnDiskN18.lean) |
| **19** | $C_1$ / $C_5(20)$ drop-1 + SLP | `0.04185110442583` | `0.0133216202` | `15.108` | 969 | 1.67s | Certified floor (-4.93%) | [`HeilbronnDiskN19.lean`](lean_certs/HeilbronnDiskN19.lean) |
| **20** | $D_5$ (10 bnd + 10 int) | `0.04185110442551` | `0.0133216202` | `16.740` | 1,140 | 1.74s | Near-match (`-1.31e-12`, Hendren) | [`HeilbronnDiskN20.lean`](lean_certs/HeilbronnDiskN20.lean) |
| **21** | $C_1$ / $(C_7{+}0)(22)$ drop-1 + SLP | `0.03435243438684` | `0.0109347194` | `15.149` | 1,330 | 1.89s | Certified floor (-7.03%) | [`HeilbronnDiskN21.lean`](lean_certs/HeilbronnDiskN21.lean) |
| **22** | $D_7{+}0$ (14 bnd + 8 int) | `0.03391892969433` | `0.0107967306` | `16.417` | 1,540 | 1.98s | Certified floor (-1.62%) | [`HeilbronnDiskN22.lean`](lean_certs/HeilbronnDiskN22.lean) |
| **23** | $D_1$ / $C_6(24)$ drop-1 + SLP | `0.02720250659911` | `0.0086588267` | `14.390` | 1,771 | 2.12s | Certified floor (-11.90%) | [`HeilbronnDiskN23.lean`](lean_certs/HeilbronnDiskN23.lean) |
| **24** | $D_6$ (12 bnd + 12 int) | `0.02586993574297` | `0.0082346563` | `14.901` | 2,024 | 2.48s | Certified floor (-11.94%) | [`HeilbronnDiskN24.lean`](lean_certs/HeilbronnDiskN24.lean) |
| **25** | $C_1$ / $C_7(28)$ drop-3 + SLP | `0.02558309244966` | `0.0081433512` | `15.989` | 2,300 | 2.42s | Certified floor (-2.87%) | [`HeilbronnDiskN25.lean`](lean_certs/HeilbronnDiskN25.lean) |
| **26** | $D_1$ / $C_7(28)$ drop-2 + SLP | `0.02481936271994` | `0.0079002485` | `16.778` | 2,600 | 2.74s | Certified floor (-1.83%) | [`HeilbronnDiskN26.lean`](lean_certs/HeilbronnDiskN26.lean) |
| **27** | $D_1$ / $C_7(28)$ drop-1 + SLP | `0.02347117601396` | `0.0074711073` | `17.110` | 2,925 | 3.11s | Near-match (`-1.28e-12`, Sudermann-Merx) | [`HeilbronnDiskN27.lean`](lean_certs/HeilbronnDiskN27.lean) |
| **28** | $D_7$ (14 bnd + 14 int) | `0.02291024704176` | `0.0072925581` | `17.962` | 3,276 | 2.99s | Near-match (`-2.19e-13`, Sudermann-Merx) | [`HeilbronnDiskN28.lean`](lean_certs/HeilbronnDiskN28.lean) |
| **29** | $C_1$ / $C_6(30)$ drop-1 + SLP | `0.01674124788635` | `0.0053289047` | `14.079` | 3,654 | 3.34s | Certified floor (-19.76%) | [`HeilbronnDiskN29.lean`](lean_certs/HeilbronnDiskN29.lean) |
| **30** | $C_6$ (6 bnd + 24 int) | `0.01653929700616` | `0.0052646217` | `14.885` | 4,060 | 3.83s | Certified floor (-19.28%) | [`HeilbronnDiskN30.lean`](lean_certs/HeilbronnDiskN30.lean) |

> **Scope & Attribution Note:** This repository certifies explicit finite-$n$ lower bounds (existence proofs of point sets), not asymptotic bounds as $n \to \infty$ and not new world records. Record comparisons above are cross-checked against [Tej Stead's Heilbronn Triangle Problem tables](https://math.tejstead.com/heilbronn) (December 2026 canonical circle dataset, incorporating results by David Cantrell, Hanyu Yang, Rhys Chappell, Ethan Hendren, and Nathan Sudermann-Merx). "Near-match" indicates trailing the reference construction by $2.19\times 10^{-13}$ to $1.31\times 10^{-12}$ in radius-1 area due to $S = 10^{12}$ inward integer snapping. \*Rhys Chappell's December 2026 optimality proof for $n=14$ ([Zenodo 25134829](https://zenodo.org/records/25134829)) notes that independent review is pending.

---

## Quick Verification (No GPU Required)

> **Recommended Full Verification Gate:** Run **both** `verify_all_certs.py` (which verifies exact canonical proof-template integrity, exact `min |det| == B` tightness, and strict monotonicity) **and** the Lean 4 kernel + `#print axioms` script below (just as [`ci/verify-lean.yml`](ci/verify-lean.yml) does).

### Step 1: Independent Zero-Dependency Python Exact-Integer & Template Verifier
```bash
python verify_all_certs.py
```

### Step 2: Verify All 17 Proofs + Exact `#print axioms` Audit with Lean 4
```powershell
# Windows (PowerShell)
powershell -NoProfile -ExecutionPolicy Bypass -File .\verify_lean_all.ps1
```
```bash
# Linux / macOS
bash verify_lean_all.sh
```
Both Lean 4 scripts enforce the full `n = 14..30` manifest, verify literal `S`/`S2`/`B` headers via Lean `example ... := by decide`, compile every `.lean` certificate under Lean 4, and require Lean's entire output to equal **exactly** the 5 expected `#print axioms` lines (**zero `sorryAx`**, **zero compiler-trust axioms**, and **at most `[propext]`**).

You can also paste any file from `lean_certs/` directly into [live.lean-lang.org](https://live.lean-lang.org/) to verify it in your browser in ~2 seconds.

---

## Reproducing the GPU + SLP Search

Install Python dependencies (`numpy`, `scipy`, `torch`, `matplotlib`):
```bash
pip install -r requirements.txt
```

Run the master pipeline:
```bash
# C_k rotational symmetry sweep + iterative Drop-m expansion (depth 3 covers 28->27->26->25 and 22->21)
python run_pipeline.py --ns 16 18 20 22 24 25 26 28 30 --mode ck --batches 4 --drop1 --drop-depth 3

# Free asymmetric GPU evolutionary search + Tangential-SLP (reproduces n=14 record)
python run_pipeline.py --ns 14 15 17 --mode free --batches 10 --evo 18

# Export & verify Lean 4 certificates from existing JSON results (Python + Lean 4 kernel)
python run_pipeline.py --export-only --verify-lean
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
├── verify.py                # Shared triple enumeration and triangle area helpers
├── export_lean4.py          # Pure Core Lean 4 proof generator (zero Mathlib, zero sorry)
├── verify_all_certs.py      # Standalone Python exact-integer verifier + manifest & tightness check
├── verify_lean_all.ps1      # One-click Windows Lean 4 verification + exact 5-line axiom audit
├── verify_lean_all.sh       # Portable Linux/macOS Lean 4 verification + exact 5-line axiom audit
├── REPORT.md                # Technical note describing methodology, proofs, and results
├── CITATION.cff             # Machine-readable citation metadata (GitHub / Zenodo)
└── ci/verify-lean.yml       # Ready-to-use GitHub Actions Lean 4 CI workflow template
```

---

## Further Reading & Technical Note

See [`REPORT.md`](REPORT.md) for the mathematical formulation, GPU/SLP optimization architecture, Lean 4 soundness proof overview, and exact integer bounds $B$ for all 17 values $14 \le n \le 30$.

## License

MIT License — see [`LICENSE`](LICENSE).
