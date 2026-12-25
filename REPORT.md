# Pure-Kernel Lean 4 Lower-Bound Certificates for Heilbronn's Triangle Problem in the Closed Unit Disk ($14 \le n \le 30$)

- **Author:** Yeonjun Roh
- **Date:** December 2026 (v1.1.1)
- **Problem Reference:** Erdős Problem #507 (Heilbronn's Triangle Problem in the Closed Unit Disk)

---

## Abstract

Heilbronn's triangle problem asks for the placement of $n$ points $p_1, \dots, p_n$ inside a compact region $K \subset \mathbb{R}^2$ maximizing the minimum area among all $\binom{n}{3}$ triangles formed by triples of those points. Focusing on the closed unit disk $D = \{(x, y) \in \mathbb{R}^2 : x^2 + y^2 \le 1\}$ (radius $R = 1$, area $\pi$), we present a reproducible discovery and formal certification pipeline combining:

1. **Zero-autograd cuBLAS GPU batched Soft-Min optimization** (exploring tens of thousands of candidate topologies in seconds on a single consumer GPU, RTX 3080),
2. **Exact Tangential-Linearized Trust-Region Sequential Linear Programming (SLP)** via HiGHS to converge non-smooth minimax configurations to machine precision,
3. **Arbitrary $C_k$ rotational symmetry reduction** ($k \mid n$, or odd $k \mid (n-1)$ with an origin point) plus Drop-$m$ asymmetric expansion, and
4. **Pure-kernel Lean 4 formal certification** using exact arbitrary-precision integer arithmetic at scale $S = 10^{12}$, requiring zero external libraries (no Mathlib), zero `sorry`, and zero compiler-trust axioms (`by decide`, depending solely on `[propext]`).

We provide a complete suite of **17 machine-checked Lean 4 certificates** covering **every integer $14 \le n \le 30$**. Cross-checked against the December 2026 canonical circle record tables (Tej Stead's Heilbronn Triangle Problem repository), 8 certificates ($n = 14, 15, 16, 17, 18, 20, 27, 28$) near-match the best-known values within $2.19\times 10^{-13}$ to $1.31\times 10^{-12}$ in radius-1 area — including an independent reproduction and pure-kernel Lean 4 formalization of Hanyu Yang's $n = 14$ construction ($\alpha_{\text{disk}}(14) \ge 0.076715885770131$, trailing Yang's $10^{33}$-grid value by $8.98\times 10^{-13}$; Zenodo `10.5281/zenodo.22091169`; optimality proof announced by Rhys Chappell, Zenodo `25134829`, independent review pending) and the high-density $D_7$ configuration at $n = 28$ ($n^2 \alpha_{\text{disk}}(28) \approx 17.962$) — while the remaining 9 values provide certified pure-kernel lower-bound floors.

---

## 1. Mathematical Formulation & Exact Certification

Let $D = \{(x, y) \in \mathbb{R}^2 : x^2 + y^2 \le 1\}$ denote the closed unit disk of radius $1$. Define:
$$\alpha_{\text{disk}}(n) = \sup_{p_1, \dots, p_n \in D} \min_{1 \le i < j < k \le n} \mathrm{Area}(p_i, p_j, p_k)$$
where
$$\mathrm{Area}(p_i, p_j, p_k) = \frac{1}{2}\left|(x_j - x_i)(y_k - y_i) - (y_j - y_i)(x_k - x_i)\right|.$$

To eliminate all floating-point rounding ambiguity, every candidate configuration $\{p_i\}_{i=1}^n$ is snapped to exact rational coordinates $p_i = (X_i / S, Y_i / S)$ with integer scale $S = 10^{12}$ by truncating toward the origin (guaranteeing inward rounding) and strictly verifying:
1. **Disk containment:** $X_i^2 + Y_i^2 \le S^2$ for all $0 \le i < n$.
2. **Minimum triangle bound:** $|(X_j - X_i)(Y_k - Y_i) - (Y_j - Y_i)(X_k - X_i)| \ge B$ for all $0 \le i < j < k < n$.

Since $B > 0$ and $n \ge 3$, condition (2) automatically implies that all $n$ points are pairwise distinct (any duplicate pair would yield a zero determinant). Together, (1) and (2) rigorously imply:
$$\alpha_{\text{disk}}(n) \ge \frac{B}{2 S^2}.$$

For comparisons with unit-area conventions (e.g., the unit square $[0,1]^2$ or Tej Stead's unit-area disk table), dividing by $\mathrm{Area}(D) = \pi$ gives the unit-area normalized bound $\alpha_{\text{disk}}(n) / \pi$.

---

## 2. Optimization Methodology

### 2.1 Zero-Autograd cuBLAS Soft-Min GPU Search
Direct optimization of $\min_t A_t$ is non-smooth and prone to trapping behind collinearity walls ($A_t = 0$). We first optimize a smooth Log-Sum-Exp approximation across $B \in [1024, 4096]$ parallel configurations on GPU:
$$\mathrm{softmin}_\beta(A) = -\frac{1}{\beta} \ln \sum_{t=1}^{\binom{n}{3}} e^{-\beta A_t}$$
annealing $\beta$ geometrically as the learning rate follows a cosine schedule. Computing gradients via explicit incidence matrix contractions `(B, T) @ (T, n)` inside `torch.no_grad()` eliminates PyTorch `index_add_` atomic contention, yielding a $>30\times$ speedup over standard autograd.

### 2.2 Tangential-Linearized Trust-Region SLP
Near local minimax optima, $16$ to $40+$ triangles simultaneously tie at the minimum area. To push all active tight triangles upward simultaneously, we solve a sequence of small linear programs (via SciPy HiGHS) at each iterate $p$:
$$\max_{\delta, t} \; t \quad \text{s.t.} \quad \begin{cases} A_{ijk}(p) + \nabla A_{ijk}(p) \cdot \delta \ge t & \forall (i,j,k) \in \mathcal{A}(p), \\ x_i \delta_{ix} + y_i \delta_{iy} \le \frac{1}{2}(1 - x_i^2 - y_i^2) & \forall i \in \{0,\dots,n-1\}, \\ \|\delta\|_\infty \le \epsilon, \end{cases}$$
followed by exact radial projection onto $D$ and adaptive trust-region updates. This routinely converges to $\sim 10^{-13}$ precision within a fraction of a second.

### 2.3 Arbitrary $C_k$ Rotational Symmetry & Drop-$m$ Expansion
Unlike the unit square (which permits only $C_2$ and $C_4$ rotational symmetries), the unit disk admits arbitrary $k$-fold rotational symmetry $C_k$ for any divisor $k \mid n$ (reducing dimension by $k\times$), as well as $C_k$ plus an origin point $(0, 0)$ whenever $k$ is odd and $k \mid (n - 1)$ (avoiding collinear triples through the origin). After optimizing in the $2m$-dimensional generator space, symmetry constraints are released for final asymmetric SLP polishing. For odd or composite $n$ where symmetric families trail (such as $n = 17, 19, 21, 23, 25, 26, 27, 29$), deleting one or more points from a high-density parent crystal (e.g., $C_7(28)$ or $(C_7{+}0)(22)$) and applying asymmetric SLP yields strong, strictly monotone lower bounds.

---

## 3. Pure-Kernel Lean 4 Formalization Architecture

Each certificate `lean_certs/HeilbronnDiskN<n>.lean` is completely self-contained in **Core Lean 4** (tested on **Lean 4.37.1**):
* **No Mathlib or external packages required.**
* **Explicit soundness proofs (`allInDisk_sound`, `allTriplesGe_sound`)** proved structurally by induction over `List` with zero `sorry`, linking decidable recursive boolean checks to universally quantified propositions over all indices $0 \le i < j < k < n$.
* **Pure kernel evaluation (`by decide`) with strict whole-output axiom checking:** Both `check_disk_ok` and `check_triples_ok` are discharged directly by Lean's kernel without `native_decide`. Both `verify_lean_all.ps1` and `verify_lean_all.sh` enforce the full $14 \le n \le 30$ manifest, reject forbidden keywords/commands (`sorry`, `axiom`, `native_decide`, `unsafe`, `partial`, `extern`, `implemented_by`, `#eval`, `#print`, `#check`, `#reduce`) outside comments, append `#print axioms` for all five exported theorems, and require Lean's entire output to equal **exactly** those 5 expected axiom lines (zero extra lines or warnings). Every certificate depends on zero axioms for the computational checks and exclusively on `[propext]` for the universally quantified theorems.

All 17 certificates compile and pass the strict `#print axioms` audit in **~39 seconds total** on a standard desktop CPU (1.4s–3.8s per certificate).

---

## 4. Summary of Certified Results ($14 \le n \le 30$)

All decimal values in the fourth column are **truncated downward** at 15 decimal places so each entry is a strict lower bound $\le B / (2 S^2)$. Symmetry labels and boundary (`r > 0.999`) counts describe the approximate / pre-snap geometry; every snapped integer point lies strictly inside the disk ($X_i^2 + Y_i^2 < S^2$), and exact origin-preserving symmetries after integer snapping are $C_4$ ($n=16$), $C_2$ ($n=18, 24, 30$), and $C_1$ otherwise ($n=22$ contains the origin).

| $n$ | Approx. Symmetry / Structure | Exact Bound $B$ ($S = 10^{12}$) | $\alpha_{\text{disk}}(n) \ge$ (15-dp floor) | $n^2 \cdot \alpha$ | Vs. Dec 2026 Records |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 14 | $C_1$ asymmetric (8 bnd + 6 int) | `153431771540262121034901` | `0.076715885770131` | `15.036` | Near-match (`-8.98e-13`, Yang / Chappell*) |
| 15 | $D_1$ / Free (6 bnd + 9 int) | `140079044255198132673369` | `0.070039522127599` | `15.759` | Near-match (`-8.08e-13`, Cantrell) |
| 16 | $D_4$ (8 bnd + 8 int) | `132269528620627073326499` | `0.066134764310313` | `16.930` | Near-match (`≈ -6.38e-13`, Cantrell) |
| 17 | $C_1$ / $C_6(18)$ drop-1 | `106795750909470821962509` | `0.053397875454735` | `15.432` | Near-match (`≈ -4.10e-13`, Hendren) |
| 18 | $D_6$ (12 bnd + 6 int) | `106417732208023775396440` | `0.053208866104011` | `17.240` | Near-match (`≈ -7.36e-13`, Hendren) |
| 19 | $C_1$ / $C_5(20)$ drop-1 | `83702208851664242135948` | `0.041851104425832` | `15.108` | Floor (-4.93% vs. Sudermann-Merx) |
| 20 | $D_5$ (10 bnd + 10 int) | `83702208851031693930349` | `0.041851104425515` | `16.740` | Near-match (`-1.31e-12`, Hendren) |
| 21 | $C_1$ / $(C_7{+}0)(22)$ drop-1 | `68704868773681331133737` | `0.034352434386840` | `15.149` | Floor (-7.03% vs. Sudermann-Merx) |
| 22 | $D_7{+}0$ (14 bnd + 8 int) | `67837859388663717158022` | `0.033918929694331` | `16.417` | Floor (-1.62% vs. Sudermann-Merx) |
| 23 | $D_1$ / $C_6(24)$ drop-1 | `54405013198222217714516` | `0.027202506599111` | `14.390` | Floor (-11.90% vs. Sudermann-Merx) |
| 24 | $D_6$ (12 bnd + 12 int) | `51739871485945838840520` | `0.025869935742972` | `14.901` | Floor (-11.94% vs. Sudermann-Merx) |
| 25 | $C_1$ / $C_7(28)$ drop-3 | `51166184899326584424338` | `0.025583092449663` | `15.989` | Floor (-2.87% vs. Sudermann-Merx) |
| 26 | $D_1$ / $C_7(28)$ drop-2 | `49638725439884026067384` | `0.024819362719942` | `16.778` | Floor (-1.83% vs. Sudermann-Merx) |
| 27 | $D_1$ / $C_7(28)$ drop-1 | `46942352027932515837704` | `0.023471176013966` | `17.110` | Near-match (`-1.28e-12`, Sudermann-Merx) |
| 28 | $D_7$ (14 bnd + 14 int) | `45820494083537454857525` | `0.022910247041768` | `17.962` | Near-match (`-2.19e-13`, Sudermann-Merx) |
| 29 | $C_1$ / $C_6(30)$ drop-1 | `33482495772709797137689` | `0.016741247886354` | `14.079` | Floor (-19.76% vs. Sudermann-Merx) |
| 30 | $C_6$ (6 bnd + 24 int) | `33078594012321855318201` | `0.016539297006160` | `14.885` | Floor (-19.28% vs. Sudermann-Merx) |

*(Exact integer values of `B` are embedded directly in each corresponding `.lean` file and checked by `verify_all_certs.py` and `verify_lean_all.ps1` / `.sh`. \*Chappell's $n=14$ optimality proof notes independent review is pending.)*

---

## 5. Changelog

### v1.1.0 → v1.1.1 (Post-Audit Hardening)
* **Verification script hardening:** Upgraded `verify_lean_all.ps1`, `verify_lean_all.sh`, and `verify_all_certs.py` to enforce the full `n = 14..30` manifest, static comment-stripped source screening, exact 5-line whole-output `#print axioms` matching (preventing spoofed-output/custom-axiom bypasses), exact `min |det| == B` tightness, and macOS/POSIX portability (removed `sort -V` and `date +%s.%N`).
* **Search & baseline bug fixes:** Fixed `gpu_disk_batch` and `gpu_disk_ck_batch` so the recorded `best_areas` always match the returned `best_pts`/`best_g` iterates; updated `DISK_RECORDS` to December 2026 baselines and regenerated all `results/disk*.json` and `results/disk*.png` (removing the false "+1.7458%" banner on `disk_n16.png`); switched `export_lean4.py` CLI output to exact downward floor formatting; added iterative `--drop-depth` and `--verify-lean` to `run_pipeline.py`; prevented `disk_ck_hunter.py` from overwriting stronger prior `disk_ck_n{n}.json` files.
* **Documentation & repository hygiene:** Corrected `n = 26` approximate symmetry label to $D_1$, clarified approximate vs. post-snap symmetries and absolute gaps vs. December 2026 records, updated `CITATION.cff` `type: software`, and removed 10 unused unit-square scripts from the repository root.

### v1.0.0 → v1.1.0

* **Complete $14 \le n \le 30$ coverage:** Added pure-kernel Lean 4 certificates for `n = 22` ($D_7{+}0$, `0.033918929694331`) and `n = 26` ($C_7(28)$ drop-2, `0.024819362719942`), and improved `n = 21` (`0.034352434386840`) and `n = 25` (`0.025583092449663`) so all 17 bounds are strictly monotone decreasing.
* **Strict `#print axioms` audit in verification scripts:** Upgraded `verify_lean_all.ps1` and `verify_lean_all.sh` to enforce zero `sorryAx`, zero `Lean.ofReduceBool`/`Lean.trustCompiler`, and `[propext]`-only axioms on all five exported theorems of every certificate.
* **Documentation & numerical accuracy fixes:** Corrected the $n = 14$ symmetry label from `$C_2$` to asymmetric `$C_1$`, fixed 15th-digit transcription/rounding errors in `n = 27` and `n = 29` so all reported decimal lower bounds are strictly truncated downward ($\le B/(2S^2)$), and added explicit cross-checks against December 2026 circle records.
* **Repository hygiene:** Removed 42 unrelated unit-square artifacts from `results/` so the release archive contains exclusively unit-disk data.

---

## 6. References

1. H. Yang (2026). *Heilbronn's triangle problem in the disk: a certified $n = 14$ construction, with a census for $7 \le n \le 16$*. Zenodo, DOI: `10.5281/zenodo.22091169`.
2. R. Chappell (2026). *Rigid cores and free points in the Heilbronn problem for a disk* (December 2026, Zenodo `25134829`; optimality proof for $n = 14$, independent review pending).
3. T. Stead (2026). *Heilbronn Triangle Problem* canonical record tables (`https://math.tejstead.com/heilbronn`, `github.com/tejstead/heilbronn-site`), compiling circle records by D. W. Cantrell, H. Yang, E. Hendren, and N. Sudermann-Merx.
4. E. Friedman. *The Heilbronn Problem for Circles* (Erich's Packing Center archives, including configurations by D. W. Cantrell, 2006–2007).
5. J. Komlós, J. Pintz, E. Szemerédi (1982). *A lower bound for Heilbronn's problem*. Journal of the London Mathematical Society, s2-25(1):13–24.
6. Lean 4 Theorem Prover (`leanprover/lean4`, v4.37.1).
