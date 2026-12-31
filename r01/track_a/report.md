# Round 1 Track A Report — Algebraic & Parametric Analysis of 5×5 Bimagic Variety $V$

## Executive Summary
- **No 25-distinct-entry rational/integer 5×5 bimagic square was found** in Track A's bounded-height and linear-subspace searches (highest exact integer solution found has **6 distinct entries** at $M=6, S_2=54$ on a $\mathbb{P}^1$ discovered from $M=1$ Orbit 23).
- **Positive Real-Geometric Result (No Real Collision Obstruction)**: Both full $V_0$ (14D, 10 forms) and all three $G_{32}$-involution classes (`inv_15_minus` = $V_{\text{skew}}$, `inv_4_minus`/`inv_11_minus`, and `inv_5_minus`/`inv_10_minus`) contain **smooth 1D curves / 3-folds that escape the entry-collision locus to 25 distinct entries** at 2nd-order Taylor expansion over $\mathbb{Q}$ (and numerically at $\sim 10^{-12}$ residual via multi-start Gauss–Newton).
- **Arithmetic / Height Obstruction Phenomenon**: Despite abundant smooth 25-distinct real branches, exhaustive C++ searches in the involution subspaces found **zero** solutions with $> 5$ distinct entries in $V_{\text{skew}}$ ($M \le 25$: 21,200 grids, max distinct = 5), **zero** solutions with $> 5$ distinct entries in `inv_4_minus` ($M \le 20$: 544 grids, max distinct = 5), and **zero** primitive solutions for $2 \le M \le 25$ in `inv_5_minus` ($M \le 25$: 400 grids, max distinct = 3, strictly scalar multiples $1\dots 25$ of the 16 $M=1$ grids).

---

## 1. Small-Height Degenerate Solutions $P \in V$
Using `find_small_seeds.cpp`, `search_skew_and_inv5.cpp`, `search_inv4.cpp`, and `classify_seeds.py`:

### Exhaustive Census in $[-1,1]^{25}$ and $[-2,2]^{25}$ (Full $V_0$)
- **$M = 1$ ($\{-1,0,1\}^{25}$)**: **704** exact nonzero grids (160 with $S_2=2$, 544 with $S_2=4$), forming **37** $G_{32}$ orbits, all with `distinct_entries = 3`.
- **$M = 2$ ($\{-2,-1,0,1,2\}^{25}$)**: **5,024** exact nonzero grids forming **257** $G_{32}$ orbits (**142** $G_{32} \times \{\pm 1\}$ orbits).
  - By `(max_abs, gcd, S2, distinct_entries)`:
    - `(1, 1, 2, 3)`: 9 orbits (160 grids)
    - `(1, 1, 4, 3)`: 28 orbits (544 grids)
    - `(2, 1, 6, 3)`: 56 orbits (1,088 grids)
    - `(2, 1, 8, 3)`: 18 orbits
    - `(2, 1, 8, 4)`: 8 orbits
    - `(2, 2, 8, 3)`: 9 orbits ($2\times M=1, S_2=2$)
    - `(2, 1, 10, 5)`: 45 orbits (960 grids)
    - `(2, 1, 14, 3)`: 56 orbits (1,088 grids)
    - `(2, 2, 16, 3)`: 28 orbits ($2\times M=1, S_2=4$)
  - **Jacobian rank on $V_0$ (14D, 10 forms)** across the 257 orbits:
    - `jrank_v0 = 10` (smooth, `tan_dim = 4`): **149** orbits
    - `jrank_v0 = 9` (`tan_dim = 5`): **46** orbits
    - `jrank_v0 = 8` (`tan_dim = 6`): **58** orbits
    - `jrank_v0 = 7` (`tan_dim = 7`): **4** orbits (e.g. Orbit 5 with $M=1, S_2=2$ in $V_{\text{skew}}$)
  - **In $V_{\text{skew}}$ (8D, 6 forms)**: **13** of the 257 orbits lie in $V_{\text{skew}}$, with `jrank_skew`: `6` (3 orbits, e.g. Orbit 28, 154, 248), `5` (8 orbits, e.g. Orbit 26, 30, 35, 153, 160), `4` (2 orbits: Orbit 5, 112).

### Exhaustive Higher-Height Subspace Searches
- **`V_skew` ($M \le 25$)**: **21,200** grids, `max_distinct = 5`.
- **`inv_5_minus` ($M \le 25$)**: **400** grids, `max_distinct = 3` (all 400 are $k \cdot P$ for $k=1\dots 25$ from the 16 $M=1$ grids).
- **`inv_4_minus` ($M \le 20$)**: **544** grids, `max_distinct = 5` (320 with 3 distinct, 224 with 5 distinct).

---

## 2. Line-Orthogonal Subspace Search ($\mathbb{P}^k \subset V$)
Using `tangent_and_subspaces.py` and `task2_3_4_finish.py` across all 257 $M \le 2$ orbit representatives $P$:
- **Full-tangent $\mathbb{P}^3 \subset V$ (`q_rank_on_W == 0`)**: **79** smooth orbits have all 10 quadratic forms vanishing identically on $T_P(V)$ (dim 4), collapsing to **8** distinct $\mathbb{P}^3 \subset V$. Every one of these 8 $\mathbb{P}^3$ subspaces is a **diagonal 5×5 Latin square** subspace (forcing `max_distinct = 5`).
- **Clique $\mathbb{P}^2$ and $\mathbb{P}^3$ (`q_rank_on_W > 0`)**: Found **49** additional subspaces (**29** $\mathbb{P}^3$ with `max_distinct = 5`, **5** $\mathbb{P}^2$ with `max_distinct = 5`, **15** $\mathbb{P}^2$ with `max_distinct = 4`). All 29 clique $\mathbb{P}^3$s are also diagonal 5×5 Latin square subspaces.
- **Projective lines $\mathbb{P}^1 \subset V$**: Discovered **4,234** distinct $\mathbb{P}^1$s (`3,058` with `max_distinct = 5`, `1,115` with `max_distinct = 4`, `60` with `max_distinct = 3`, and **1** with `max_distinct = 6` from `seed = 23`).
  - The `seed = 23` line `span(P23, B23)` has $S_2(P_{23}) = 4$, $S_2(B_{23}) = 54$, line dot product $-6$, and $B_{23}$ is a smooth point of $V$ (`jrank_v0 = 10`, `tan_dim_v0 = 4`, `tan_max_distinct = 25`, `q_rank_on_W = 4`).
- **Graeco-Latin / MODLS Obstruction over $\mathbb{Q}$**: For cyclic orthogonal diagonal Latin squares $L_1, L_2$ over $\mathbb{Z}_5$, line-orthogonality of $f(L_1)$ and $g(L_2)$ across all shifts forces the cyclic DFT convolution $\hat{f}(\omega)\overline{\hat{g}(\omega)} = 0$ for $\omega \in \{1,2,3,4\}$. Since $\Phi_5(x) = 1+x+x^2+x^3+x^4$ is irreducible over $\mathbb{Q}$, rational $f,g$ with $\sum f = \sum g = 0$ force $f=0$ or $g=0$.

---

## 3. Stereographic / Secant Projection & Escaping Curves
Using `check_escapes.py`, `inspect_skew_and_quad_curves.py`, `trace_orbit30_branch1.py`, `curve_degree_and_secants.py`, and `check_inv4_inv5.py`:
- **Secant directions $v \in V$**: Since $Q_m(P + tv) = 2t Q_m(P,v) + t^2 Q_m(v) = 2t Q_m(P,v)$ whenever $P, v \in V$, any secant direction $v \in V$ yields another point of $V$ at $t \ne 0$ iff $Q_m(P,v) = 0$ for all $m$, i.e. $v \in T_P(V) \cap V$ (Task 2's $\mathbb{P}^1$ lines).
- **Smooth $V_0$ Escape Theorem**: Out of 149 smooth $M \le 2$ orbits (`jrank_v0 = 10`), **0** have `tan_max_distinct = 25` at 1st order; however, **all 30** smooth orbits with 1st-order `tan_max_distinct >= 21` (21, 22, or 23) **escape all forced collision pairs at 2nd order** ($P + t v_1 + t^2 v_2$ attains `25` distinct entries). Thus $V$ has genuine 3-dimensional components over $\mathbb{R}$ and $\mathbb{Q}_p$ not trapped in any collision hyperplane.
- **Curve Branch Escaping to 25 Distinct Entries in $V_{\text{skew}}$ (Orbit 30, Branch 1)**:
  - At Orbit 30 (`jrank_skew = 5`, `tan_dim_skew = 3`), the singular cokernel quadratic form restricted to $W_{\text{sk}} \cong \mathbb{P}^1$ is $-8s^2 - 12st$ (discriminant $36 = 6^2$, two rational tangent branches).
  - Branch 1 (`root = (12, -8)`) is non-linear (`1st_dist = 15`), passes $O(t^2)$ and $O(t^3)$ smoothness compatibility (`Q_sing(v1, tan8) != 0`), and **reaches 25 distinct entries at 2nd order**.
  - At Orbit 28 (`jrank_skew = 6`, smooth in $V_{\text{skew}}$), `1st_dist = 15` and `2nd_dist = 25`.
- **Curve Escaping to 25 Distinct Entries in `inv_10_minus` (Orbit 28)**:
  - Orbit 28 is also a smooth point inside `inv_10_minus` (`jrank = 5`, `tan_dim = 2`), where `1st_dist = 11` and `2nd_dist = 25`.
- **Curve Degrees**: Mod-$p$ ($p = 1000003$) power-series algebraic-relation checks up to $N=80$ (`(dy+1)*(dt+1) < 75`) show both Orbit 30 Branch 1 (in $V_{\text{skew}}$) and Orbit 28 (in `inv_10_minus`) have algebraic degree $> 8$ over $\mathbb{Q}(t)$.
- **Multi-start Real Gauss–Newton (100 trials each)**:
  - `inv_10_minus`: 53/100 converged (`best_res = 2.14e-12`), **30** with 25 distinct real entries.
  - `inv_4_minus`: 100/100 converged (`best_res = 2.07e-12`), **77** with 25 distinct real entries.
  - `inv_15_minus` ($V_{\text{skew}}$): 100/100 converged (`best_res = 2.02e-12`), **39** with 25 distinct real entries.

---

## 4. Classification of the 5 $G_{32}$ Involution $-1$ Eigenspaces Allowing 25 Distinct Entries
Using `analyze_involutions.py`, `analyze_inv5_deep.py`, and `task2_3_4_finish.py`, the 5 eigenspaces partition into **3** $G_{32}$ conjugacy classes (where $\sigma = (0\;1)(3\;4)(2)$ and $\rho = (0\;4)(1\;3)(2)$):

1. **Class `[15]` (`inv_15_minus`, $V_{\text{skew}}$)**: action $(\rho, \rho)$ (central inversion). Linear dim **8**, quad rank **6**, expected proj dim **1**. Five line diffs vanish identically ($R_4-R_0, R_3-R_1, C_4-C_0, C_3-C_1, D_1-D_0$).
2. **Class `[4, 11]` (`inv_4_minus`, `inv_11_minus`)**: actions $(\sigma, \sigma)$ and $(\sigma\rho, \sigma\rho)$, conjugated by 16 elements of $G_{32}$. Linear dim **8**, quad rank **6**, expected proj dim **1**.
   - Splits under centralizer `perm 15` ($\rho, \rho$) into **dim(+1) = 4** and **dim(-1) = 4**.
   - Four `p15`-even forms ($R_0+R_3-2R_2$, $C_0+C_3-2C_2$, $D_0-R_2$, $D_1-R_2$) are strictly $4+4$ block-diagonal, with $D_0-R_2$ and $D_1-R_2$ having matrix rank **4** (signature $(2+,2-,4_0)$).
   - Two `p15`-odd forms ($R_0-R_3$, $C_0-C_3$) are purely $4\times 4$ bilinear (signature $(4+,4-,0_0)$).
3. **Class `[5, 10]` (`inv_5_minus`, `inv_10_minus`)**: actions $(\sigma, \sigma\rho)$ and $(\sigma\rho, \sigma)$, conjugated by 16 elements of $G_{32}$. Linear dim **7**, quad rank **5**, expected proj dim **1**.
   - Five line diffs vanish identically ($R_1-R_0$, $R_4-R_3$, $C_3-C_0$, $C_4-C_1$, $D_1-D_0$), plus one linear relation $2R_0+R_2+2R_3 = 2C_0+2C_1+C_2$.
   - Splits under centralizer `perm 15` into **dim(+1) = 3** ($u_0, u_1, u_2$) and **dim(-1) = 4** ($u_3, u_4, u_5, u_6$).
   - Three `p15`-even forms (`E1: R0+R3-2*R2`, `E2: C0+C1-2*C2`, `E3: D0-R2`) block-diagonalize cleanly into $(3\times 3) \oplus (4\times 4)$; notably `E1 - E2` reduces to **rank 4**:
     $$2 u_2 (u_0 + 2 u_2) + (u_5 + u_6)(u_4 + u_5 + u_6) = 0,$$
     and $u_1$ drops out of the $+1$ block of `E3`.
   - Two `p15`-odd forms (`O1: R0-R3`, `O2: C0-C1`) are purely $3\times 4$ bilinear, with $u_6$ absent from `O1`.

---

## Round 2 Hypotheses & Recommendations
1. **Why did `inv_5_minus` have zero primitive solutions for $2 \le M \le 25$?** The smooth 25-distinct real curve through Orbit 28 in `inv_10_minus` has degree $> 8$, so any rational points other than Orbit 28 / Orbit 4 either have height $M > 25$ or the curve has genus $\ge 1$ with finite Mordell–Weil group. **Track B** should Hensel-lift Orbit 28 ($p$-adically for $p=3,5,7,11,\dots$) along its unique smooth tangent branch in `inv_10_minus` and apply LLL to test if a medium-height rational point exists on that curve!
2. **Smooth 3-fold through $B_{23}$ and Orbit 15/28**: Unlike `inv_5_minus` (a curve), full $V_0$ has smooth 3-folds passing through `B23` (already `dist=6`, `tan_max_distinct = 25` at 1st order!) and Orbit 15/20/28. **Track B/C** should lift `B23` and Orbit 28/30 Branch 1 $p$-adically and search for small-height LLL vectors, while **Track D** should test `inv_5_minus` mod $p^k$ / bounded-height SAT/CP-SAT to see if `inv_5_minus` has a local or global obstruction to 25 distinct rational entries.
