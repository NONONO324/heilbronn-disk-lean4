# Pure-Kernel Lean 4 Lower-Bound Certificates for Heilbronn's Triangle Problem in the Closed Unit Disk ($14 \le n \le 30$)

**Author:** Yeonjun Roh  
**Date:** December 2026  
**Problem Reference:** Erdős Problem #507 (Heilbronn's Triangle Problem in the Closed Unit Disk)

---

## Abstract

Heilbronn's triangle problem asks for the placement of $n$ points $p_1, \dots, p_n$ inside a compact region $K \subset \mathbb{R}^2$ maximizing the minimum area among all $\binom{n}{3}$ triangles formed by triples of those points. Focusing on the closed unit disk $D = \{(x, y) \in \mathbb{R}^2 : x^2 + y^2 \le 1\}$ (radius $R = 1$, area $\pi$), we present a reproducible discovery and formal certification pipeline combining:

1. **Zero-autograd cuBLAS GPU batched Soft-Min optimization** (exploring tens of thousands of candidate topologies in seconds on a single consumer GPU, RTX 3080),
2. **Exact Tangential-Linearized Trust-Region Sequential Linear Programming (SLP)** via HiGHS to converge non-smooth minimax configurations to machine precision,
3. **Arbitrary $C_k$ rotational symmetry reduction** ($k \mid n$, or odd $k \mid (n-1)$ with an origin point) plus Drop-1 asymmetric expansion, and
4. **Pure-kernel Lean 4 formal certification** using exact arbitrary-precision integer arithmetic at scale $S = 10^{12}$, requiring zero external libraries (no Mathlib), zero `sorry`, and zero compiler-trust axioms (`by decide`, depending solely on `[propext]`).

We provide 15 machine-checked Lean 4 certificates spanning $14 \le n \le 30$, including an independent reproduction and pure-kernel Lean 4 formalization of the August 2026 lower bound for $n = 14$ ($\alpha_{\text{disk}}(14) \ge 0.076715885770\dots$, Hanyu Yang, Zenodo `10.5281/zenodo.22091169`) and high-density symmetric constructions for $n = 16$ ($C_4$), $n = 18$ ($C_6$), $n = 20$ ($C_5$), $n = 27$ ($C_7(28)$ drop-1), and $n = 28$ ($C_7$, achieving $n^2 \alpha_{\text{disk}}(28) \approx 17.962$).

---

## 1. Mathematical Formulation & Exact Certification

Let $D = \{(x, y) \in \mathbb{R}^2 : x^2 + y^2 \le 1\}$ denote the closed unit disk of radius $1$. Define:
$$\alpha_{\text{disk}}(n) = \sup_{p_1, \dots, p_n \in D} \min_{1 \le i < j < k \le n} \mathrm{Area}(p_i, p_j, p_k)$$
where
$$\mathrm{Area}(p_i, p_j, p_k) = \frac{1}{2}\left|(x_j - x_i)(y_k - y_i) - (y_j - y_i)(x_k - x_i)\right|.$$

To eliminate all floating-point rounding ambiguity, every candidate configuration $\{p_i\}_{i=1}^n$ is snapped to exact rational coordinates $p_i = (X_i / S, Y_i / S)$ with integer scale $S = 10^{12}$ by truncating toward the origin (guaranteeing inward rounding) and strictly verifying:
1. **Disk containment:** $X_i^2 + Y_i^2 \le S^2$ for all $0 \le i < n$.
2. **Minimum triangle bound:** $|(X_j - X_i)(Y_k - Y_i) - (Y_j - Y_i)(X_k - X_i)| \ge B$ for all $0 \le i < j < k < n$.

These two exact integer statements rigorously imply:
$$\alpha_{\text{disk}}(n) \ge \frac{B}{2 S^2}.$$

For comparisons with unit-area conventions (e.g., the unit square $[0,1]^2$), dividing by $\mathrm{Area}(D) = \pi$ gives the unit-area normalized bound $\alpha_{\text{disk}}(n) / \pi$.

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

### 2.3 Arbitrary $C_k$ Rotational Symmetry & Drop-1 Expansion
Unlike the unit square (which permits only $C_2$ and $C_4$ rotational symmetries), the unit disk admits arbitrary $k$-fold rotational symmetry $C_k$ for any divisor $k \mid n$ (reducing dimension by $k\times$), as well as $C_k$ plus an origin point $(0, 0)$ whenever $k$ is odd and $k \mid (n - 1)$ (avoiding collinear triples through the origin). After optimizing in the $2m$-dimensional generator space, symmetry constraints are released for final asymmetric SLP polishing. For odd or prime $n$ (such as $n = 17, 19, 27$), deleting one representative point from a high-density $C_k(n+1)$ crystal and applying asymmetric SLP yields strong odd-$n$ configurations.

---

## 3. Pure-Kernel Lean 4 Formalization Architecture

Each certificate `lean_certs/HeilbronnDiskN<n>.lean` is completely self-contained in **Core Lean 4** (tested on **Lean 4.37.1**):
* **No Mathlib or external packages required.**
* **Explicit soundness proofs (`allInDisk_sound`, `allTriplesGe_sound`)** proved structurally by induction over `List` with zero `sorry`, linking decidable recursive boolean checks to universally quantified propositions over all indices $0 \le i < j < k < n$.
* **Pure kernel evaluation (`by decide`):** Both `check_disk_ok` and `check_triples_ok` are discharged directly by Lean's kernel without `native_decide`. Running `#print axioms` confirms that both main theorems (`all_points_in_unit_disk` and `all_triangles_lower_bound`) depend exclusively on `[propext]`.

All 15 certificates compile and verify in **33 seconds total** on a standard desktop CPU (1.25s for $n=14$ up to 3.75s for $n=30$).

---

## 4. Summary of Certified Results

| $n$ | Structure | Exact Bound $B$ ($S = 10^{12}$) | $\alpha_{\text{disk}}(n) \ge B / (2S^2)$ | $n^2 \cdot \alpha$ |
| :-: | :--- | :--- | :---: | :---: |
| 14 | $C_2$ (8 bnd + 6 int) | `153431771540262121034901` | `0.076715885770131` | `15.036` |
| 15 | Free (6 bnd + 9 int) | `140079044255198132673369` | `0.070039522127599` | `15.759` |
| 16 | $C_4$ (8 bnd + 8 int) | `132269528620627073326499` | `0.066134764310314` | `16.930` |
| 17 | $C_6(18)$ drop-1 | `106795750909470821962509` | `0.053397875454735` | `15.432` |
| 18 | $C_6$ (12 bnd + 6 int) | `106417732208023775396440` | `0.053208866104012` | `17.240` |
| 19 | $C_5(20)$ drop-1 | `83702208851664242135948` | `0.041851104425832` | `15.108` |
| 20 | $C_5$ (10 bnd + 10 int) | `83702208851031693930349` | `0.041851104425516` | `16.740` |
| 21 | $C_7$ (3 heptagons) | `67837859388239161667534` | `0.033918929694120` | `14.958` |
| 23 | $C_6(24)$ drop-1 | `54405013198222217714516` | `0.027202506599111` | `14.390` |
| 24 | $C_6$ (4 hexagons) | `51739871485945838840520` | `0.025869935742973` | `14.901` |
| 25 | $C_5$ (5 pentagons) | `47899760869703267982636` | `0.023949880434852` | `14.969` |
| 27 | $C_7(28)$ drop-1 | `46942352027932515837704` | `0.023471176013970` | `17.110` |
| 28 | $C_7$ (14 bnd + 14 int) | `45820494083537454857525` | `0.022910247041769` | `17.962` |
| 29 | $C_6(30)$ drop-1 | `33482495772709797137689` | `0.016741247886353` | `14.079` |
| 30 | $C_6$ (5 hexagons) | `33078594012321855318201` | `0.016539297006161` | `14.885` |

*(Exact values of `B` are embedded directly in each corresponding `.lean` file and checked by `verify_all_certs.py` and `verify_lean_all.ps1` / `.sh`.)*

---

## 5. References

1. H. Yang (2026). *Heilbronn's triangle problem in the disk: a certified $n = 14$ construction, with a census for $7 \le n \le 16$*. Zenodo, DOI: `10.5281/zenodo.22091169`.
2. E. Friedman. *The Heilbronn Problem for Circles* (Erich's Packing Center archives, including configurations by D. W. Cantrell, 2007).
3. J. Komlós, J. Pintz, E. Szemerédi (1982). *A lower bound for Heilbronn's problem*. Journal of the London Mathematical Society, s2-25(1):13–24.
4. Lean 4 Theorem Prover (`leanprover/lean4`, v4.37.1).
