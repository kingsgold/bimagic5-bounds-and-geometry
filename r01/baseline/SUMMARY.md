# Round 1 Exact Local Algebra Baseline

- `verify.py --self-test`: `SELF_TEST_PASS`
- Full zero-sum ($S_1=0$) space $V_0$: **dim 14** (rank 11 linear constraints; $\sum R_r = \sum C_c$).
- Independent quadratic forms on $V_0$: **10** ($C_4 - R_0$ exact linear combination verified: `True`).
- Symmetry group $G_{32}$: order **32**, **4** cell orbits, **19** involutions.

## Cell Orbits under $G_{32}$
- size 1: (2,2)
- size 8: (0,0), (0,4), (1,1), (1,3), (3,1), (3,3), (4,0), (4,4)
- size 8: (0,1), (0,3), (1,0), (1,4), (3,0), (3,4), (4,1), (4,3)
- size 8: (0,2), (1,2), (2,0), (2,1), (2,3), (2,4), (3,2), (4,2)

## Subspace Analysis
| Subspace | Linear Dim | Quad Rank | Expected Proj Dim | Max Distinct |
|---|---:|---:|---:|---:|
| Full V0 (S1=0) | 14 | 10 | 3 | 25 |
| Skew-centrosymmetric (x_{4-r,4-c} = -x_{r,c}) | 8 | 6 | 1 | 25 |
| Centrosymmetric (x_{4-r,4-c} = x_{r,c}) | 6 | 5 | 0 | 13 |
| Symmetric (A^T = A) | 8 | 6 | 1 | 15 |
| Skew-symmetric (A^T = -A) | 6 | 6 | -1 | 21 |
| Persymmetric (anti-transpose +1) | 8 | 6 | 1 | 15 |
| Skew-persymmetric (anti-transpose -1) | 6 | 6 | -1 | 21 |
| Ring-swap +1 eigenspace | 6 | 6 | -1 | 13 |
| Ring-swap -1 eigenspace | 8 | 6 | 1 | 25 |
| Vertical-flip +1 eigenspace | 7 | 7 | -1 | 15 |
| Vertical-flip -1 eigenspace | 7 | 7 | -1 | 21 |
| Skew-centro AND Ring-swap +1 | 4 | 4 | -1 | 13 |
| Skew-centro AND Ring-swap -1 | 4 | 4 | -1 | 13 |
| Skew-centro AND Symmetric | 4 | 4 | -1 | 13 |
| Symmetric AND Persymmetric | 4 | 3 | 0 | 9 |

## All $G_{32}$ Involution Eigenspaces Allowing 25 Distinct Entries (5 found)
| Eigenspace | Linear Dim | Quad Rank | Expected Proj Dim |
|---|---:|---:|---:|
| inv_4_minus | 8 | 6 | 1 |
| inv_5_minus | 7 | 5 | 1 |
| inv_10_minus | 7 | 5 | 1 |
| inv_11_minus | 8 | 6 | 1 |
| inv_15_minus | 8 | 6 | 1 |
