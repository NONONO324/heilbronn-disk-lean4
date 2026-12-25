# Certified Lean 4 Lower Bounds for Heilbronn's Triangle Problem in the Closed Unit Disk ($14 \le n \le 30$)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25631936.svg)](https://doi.org/10.5281/zenodo.25631936)
[![Lean 4 Verification](https://img.shields.io/badge/Lean%204-4.37.1%20Pure%20Kernel%20(decide)-brightgreen)](lean_certs/)
[![Axioms](https://img.shields.io/badge/Axioms-propext%20only%20(0%20sorry)-blue)](lean_certs/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Zero-dependency, pure-kernel Lean 4 formal lower-bound certificates** for **Heilbronn's Triangle Problem in the Closed Unit Disk** ($x^2 + y^2 \le 1$, radius $R = 1$, Erdős Problem #507), discovered via GPU-accelerated batched optimization (zero-autograd cuBLAS SGEMM) and Tangential-Linearized Trust-Region Sequential Linear Programming (SLP).

---

## Highlights

* **100% Pure Lean 4 Kernel Proofs (`by decide`):** Every file in [`lean_certs/`](lean_certs/) compiles under stock **Lean 4.37.1** with **zero external libraries (no Mathlib)**, **zero `sorry`**, **zero `native_decide`**, and depends **only on `[propext]`**.
* **Independent Reproduction & Pure-Kernel Formalization of $n = 14$:** Independently reproduces the August 2026 lower bound $\alpha_{\text{disk}}(14) \ge 0.076715885770\dots$ (Hanyu Yang, [Zenodo DOI: 10.5281/zenodo.22091169](https://doi.org/10.5281/zenodo.22091169), improving upon David Cantrell's 2007 value $\approx 0.0758$) as a standalone pure-kernel Lean 4 theorem.
* **14 Additional Certified Constructions up to $n = 30$:** High-density rotational crystals discovered via arbitrary $C_k$ disk symmetry and Drop-1 expansion, including:
  * **$n = 16$ ($C_4$):** $\alpha_{\text{disk}}(16) \ge 0.066134764310$ ($n^2 \alpha = 16.930$, unit-area $\alpha/\pi = 0.021051$)
  * **$n = 18$ ($C_6$):** $\alpha_{\text{disk}}(18) \ge 0.053208866104$ ($n^2 \alpha = 17.240$, unit-area $\alpha/\pi = 0.016937$)
  * **$n = 20$ ($C_5$):** $\alpha_{\text{disk}}(20) \ge 0.041851104426$ ($n^2 \alpha = 16.740$, unit-area $\alpha/\pi = 0.013322$)
  * **$n = 27$ ($C_7(28)$ drop-1):** $\alpha_{\text{disk}}(27) \ge 0.023471176014$ ($n^2 \alpha = 17.110$, unit-area $\alpha/\pi = 0.007471$)
  * **$n = 28$ ($C_7$):** $\alpha_{\text{disk}}(28) \ge 0.022910247042$ ($n^2 \alpha = 17.962$, unit-area $\alpha/\pi = 0.007293$)

---

## Visual Gallery

| $n = 14$ ($C_2$, 8 bnd + 6 int) | $n = 16$ ($C_4$, 8 bnd + 8 int) |
| :---: | :---: |
| ![n=14](results/disk_n14.png) | ![n=16](results/disk_n16.png) |
| **$n = 18$ ($C_6$, 12 bnd + 6 int)** | **$n = 28$ ($C_7$, 14 bnd + 14 int)** |
| ![n=18](results/disk_ck_n18.png) | ![n=28](results/disk_ck_n28.png) |

---

## Certified Lower-Bound Table ($R = 1$ Closed Unit Disk)

All certificates use exact integer coordinates $(X_i, Y_i)$ at scale $S = 10^{12}$ satisfying $X_i^2 + Y_i^2 \le S^2$ and $|(X_j - X_i)(Y_k - Y_i) - (Y_j - Y_i)(X_k - X_i)| \ge B$ for all $0 \le i < j < k < n$, certifying $\alpha_{\text{disk}}(n) \ge \frac{B}{2 S^2}$.

| $n$ | Symmetry / Method | $\alpha_{\text{disk}}(n)$ ($R = 1$) | $\alpha_{\text{disk}}(n) / \pi$ (Unit Area) | $n^2 \cdot \alpha$ | Triples $\binom{n}{3}$ | Lean 4 Kernel Time | Certificate |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **14** | $C_2$ (8 bnd + 6 int) | `0.07671588577013` | `0.0244194249` | `15.036` | 364 | 1.25s | [`HeilbronnDiskN14.lean`](lean_certs/HeilbronnDiskN14.lean) |
| **15** | Free (6 bnd + 9 int) | `0.07003952212760` | `0.0222942723` | `15.759` | 455 | 1.28s | [`HeilbronnDiskN15.lean`](lean_certs/HeilbronnDiskN15.lean) |
| **16** | $C_4$ (8 bnd + 8 int) | `0.06613476431031` | `0.0210513493` | `16.930` | 560 | 1.29s | [`HeilbronnDiskN16.lean`](lean_certs/HeilbronnDiskN16.lean) |
| **17** | $C_6(18)$ drop-1 + SLP | `0.05339787545474` | `0.0169970717` | `15.432` | 680 | 1.41s | [`HeilbronnDiskN17.lean`](lean_certs/HeilbronnDiskN17.lean) |
| **18** | $C_6$ (12 bnd + 6 int) | `0.05320886610401` | `0.0169369081` | `17.240` | 816 | 1.51s | [`HeilbronnDiskN18.lean`](lean_certs/HeilbronnDiskN18.lean) |
| **19** | $C_5(20)$ drop-1 + SLP | `0.04185110442583` | `0.0133216203` | `15.108` | 969 | 1.85s | [`HeilbronnDiskN19.lean`](lean_certs/HeilbronnDiskN19.lean) |
| **20** | $C_5$ (10 bnd + 10 int) | `0.04185110442552` | `0.0133216203` | `16.740` | 1,140 | 1.87s | [`HeilbronnDiskN20.lean`](lean_certs/HeilbronnDiskN20.lean) |
| **21** | $C_7$ (3 heptagons) | `0.03391892969412` | `0.0107967307` | `14.958` | 1,330 | 1.92s | [`HeilbronnDiskN21.lean`](lean_certs/HeilbronnDiskN21.lean) |
| **23** | $C_6(24)$ drop-1 + SLP | `0.02720250659911` | `0.0086588268` | `14.390` | 1,771 | 2.21s | [`HeilbronnDiskN23.lean`](lean_certs/HeilbronnDiskN23.lean) |
| **24** | $C_6$ (4 hexagons) | `0.02586993574297` | `0.0082346563` | `14.901` | 2,024 | 2.26s | [`HeilbronnDiskN24.lean`](lean_certs/HeilbronnDiskN24.lean) |
| **25** | $C_5$ (5 pentagons) | `0.02394988043485` | `0.0076234837` | `14.969` | 2,300 | 2.63s | [`HeilbronnDiskN25.lean`](lean_certs/HeilbronnDiskN25.lean) |
| **27** | $C_7(28)$ drop-1 + SLP | `0.02347117601397` | `0.0074711074` | `17.110` | 2,925 | 2.97s | [`HeilbronnDiskN27.lean`](lean_certs/HeilbronnDiskN27.lean) |
| **28** | $C_7$ (14 bnd + 14 int) | `0.02291024704177` | `0.0072925581` | `17.962` | 3,276 | 3.28s | [`HeilbronnDiskN28.lean`](lean_certs/HeilbronnDiskN28.lean) |
| **29** | $C_6(30)$ drop-1 + SLP | `0.01674124788635` | `0.0053289047` | `14.079` | 3,654 | 3.46s | [`HeilbronnDiskN29.lean`](lean_certs/HeilbronnDiskN29.lean) |
| **30** | $C_6$ (5 hexagons) | `0.01653929700616` | `0.0052646217` | `14.885` | 4,060 | 3.75s | [`HeilbronnDiskN30.lean`](lean_certs/HeilbronnDiskN30.lean) |

> **Scope & Attribution Note:** This repository certifies explicit finite-$n$ lower bounds (existence proofs of point sets), not asymptotic bounds as $n \to \infty$. Our $n = 14$ configuration independently reproduces Hanyu Yang's August 2026 lower bound (`0.07671588577...`) with an independent pure-kernel Lean 4 certificate. For $n \ge 15$, cross-checks against historical archives (Erich Friedman's *Heilbronn Problem for Circles*, David Cantrell, and Tej Stead's tables) are welcome via Pull Request or Issue.

---

## Quick Verification (No GPU Required)

### Option A: Verify All 15 Proofs with Lean 4
```powershell
# Windows (PowerShell)
.\verify_lean_all.ps1
```
```bash
# Linux / macOS
bash verify_lean_all.sh
```
Or paste any file from `lean_certs/` directly into [live.lean-lang.org](https://live.lean-lang.org/) to verify in your browser in ~2 seconds.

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
python run_pipeline.py --ns 16 18 20 24 25 28 30 --mode ck --batches 4 --drop1

# Free asymmetric GPU evolutionary search + Tangential-SLP (reproduces n=14 world record)
python run_pipeline.py --ns 14 15 17 --mode free --batches 10 --evo 18

# Export & verify Lean 4 certificates from existing JSON results only
python run_pipeline.py --export-only
```

---

## Repository Structure

```text
heilbronn_lab/
├── lean_certs/              # 15 standalone pure-kernel Lean 4 proof certificates (n=14..30)
├── results/                 # Certified JSON coordinate files + high-res visualizations (.png)
├── run_pipeline.py          # Master reproducible search -> Lean 4 export -> verify pipeline
├── disk_hunter.py           # Asymmetric GPU cuBLAS Soft-Min + Tangential-SLP for Unit Disk
├── disk_ck_hunter.py        # Arbitrary C_k rotational symmetry (+ odd-k center) Disk Hunter
├── export_lean4.py          # Pure Core Lean 4 proof generator (zero Mathlib, zero sorry)
├── verify_all_certs.py      # Standalone Python exact-integer verifier parsing .lean files
├── verify_lean_all.ps1      # One-click Windows Lean 4 verification + axiom check
├── verify_lean_all.sh       # One-click Linux/macOS Lean 4 verification + axiom check
├── REPORT.md                # Technical note describing methodology, proofs, and results
├── CITATION.cff             # Machine-readable citation metadata (GitHub / Zenodo)
└── ci/verify-lean.yml       # Ready-to-use GitHub Actions Lean 4 CI workflow template
```

---

## Further Reading & Technical Note

See [`REPORT.md`](REPORT.md) for the mathematical formulation, GPU/SLP optimization architecture, and Lean 4 soundness proof overview.

## License

MIT License — see [`LICENSE`](LICENSE).
