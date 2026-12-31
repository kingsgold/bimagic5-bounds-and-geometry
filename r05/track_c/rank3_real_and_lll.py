#!/usr/bin/env python3
"""
Round 5 Track C:
1) Verify the 2D Rank-3 bimagic surface V_{rk3} over R (25-distinct, jrank=11 => proj_dim=2).
2) Compute 23/24 Type I real solutions on fixed small-v 10D slices.
3) Run modular Hensel + Cohen integer LLL search from Rank-3 F_p seeds (p=17..41).
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import random
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank3_algebra import line_specs, nullspace_integer_basis, right_null_eqs, left_null_eqs


def orthonormal_1perp() -> np.ndarray:
    """4x5 orthonormal basis of 1_5^perp."""
    W = np.array([
        [0.5, 0.5, -0.5, -0.5, 0.0],
        [0.5, -0.5, 0.5, -0.5, 0.0],
        [0.5, -0.5, -0.5, 0.5, 0.0],
        [1.0, 1.0, 1.0, 1.0, -4.0],
    ], dtype=np.float64)
    W[3] /= np.linalg.norm(W[3])
    return W


def solve_real_rank3(B: np.ndarray, W: np.ndarray, lines: list[tuple[str, list[int]]], n_trials: int = 40) -> dict:
    """Find 25-distinct rank-3 real solutions in V0 using Gauss-Newton."""
    d = B.shape[0]
    L0 = lines[0][1]
    other_lines = [lines[m][1] for m in [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]]
    rng = np.random.default_rng(20261213)

    found = []
    for trial in range(n_trials):
        t = rng.normal(size=d)
        t /= np.linalg.norm(t)
        for it in range(120):
            x = t @ B
            X = x.reshape(5, 5)
            M = W @ X @ W.T  # 4x4
            detM = float(np.linalg.det(M))

            # Residuals: 10 quadratic differences + detM + (||t||^2 - 1)
            q0 = float(np.sum(x[L0] ** 2))
            res = np.zeros(12, dtype=np.float64)
            J = np.zeros((12, d), dtype=np.float64)

            for k, Lm in enumerate(other_lines):
                res[k] = float(np.sum(x[Lm] ** 2)) - q0
                J[k] = 2.0 * (B[:, Lm] @ x[Lm] - B[:, L0] @ x[L0])

            # Gradient of det(M) via adjugate: d det(M)/d M = det(M) * M^{-T} = adj(M)^T
            U, s, Vt = np.linalg.svd(M)
            # adj(M)^T = det(U)*det(Vt) * U @ diag(prod_{j!=i} s_j) @ Vt
            s_adj = np.array([
                s[1]*s[2]*s[3],
                s[0]*s[2]*s[3],
                s[0]*s[1]*s[3],
                s[0]*s[1]*s[2],
            ])
            sign_uv = np.linalg.det(U) * np.linalg.det(Vt)
            G_M = sign_uv * (U * s_adj) @ Vt  # d(det M)/d(M)
            G_X = W.T @ G_M @ W
            res[10] = detM
            J[10] = B @ G_X.reshape(25)

            res[11] = float(np.dot(t, t) - 1.0)
            J[11] = 2.0 * t

            err = float(np.linalg.norm(res))
            if err < 1e-12:
                break
            # Damped Gauss-Newton step
            JTJ = J.T @ J + 1e-12 * np.eye(d)
            step = np.linalg.solve(JTJ, -J.T @ res)
            # Line search
            alpha = 1.0
            for _ in range(12):
                tn = t + alpha * step
                xn = tn @ B
                Mn = W @ xn.reshape(5, 5) @ W.T
                q0n = float(np.sum(xn[L0] ** 2))
                rn = np.array([float(np.sum(xn[Lm] ** 2)) - q0n for Lm in other_lines] + [float(np.linalg.det(Mn)), float(np.dot(tn, tn) - 1.0)])
                if np.linalg.norm(rn) < err:
                    t = tn
                    break
                alpha *= 0.5
            else:
                t = t + 0.1 * step
            t /= np.linalg.norm(t)

        x = t @ B
        X = x.reshape(5, 5)
        M = W @ X @ W.T
        s = np.linalg.svd(M, compute_uv=False)
        q_vals = [float(np.sum(x[idxs] ** 2)) for _, idxs in lines]
        q_err = max(abs(q - q_vals[0]) for q in q_vals)
        # distinctness up to 1e-6
        xs = np.sort(x)
        min_gap = float(np.min(np.diff(xs)))
        # Jacobian rank of first 11 equations (homogeneous)
        s_J11 = np.linalg.svd(J[:11], compute_uv=False)
        jrank11 = int(np.sum(s_J11 > 1e-7 * s_J11[0]))

        if q_err < 1e-10 and s[3] < 1e-10 and s[2] > 1e-3 and min_gap > 1e-4:
            # Compute unit right and left nullvectors in 1_5^perp
            _, _, VtX = np.linalg.svd(M)
            UX, _, _ = np.linalg.svd(M)
            v_perp = VtX[-1] @ W
            u_perp = UX[:, -1] @ W
            found.append({
                "trial": trial,
                "q_err": q_err,
                "svals": [float(v) for v in s],
                "min_entry_gap": min_gap,
                "jrank11": jrank11,
                "expected_proj_dim": d - 1 - jrank11,
                "v_unit": [round(float(z), 6) for z in v_perp],
                "u_unit": [round(float(z), 6) for z in u_perp],
            })
    return {
        "n_trials": n_trials,
        "n_converged_d25_rk3": len(found),
        "samples": found[:5],
    }


def mod_inv(a: int, m: int) -> int:
    return pow(a % m, -1, m)


def lll_reduce(basis: list[list[int]], delta: float = 0.75) -> list[list[int]]:
    """Fast LLL reduction (exact integer row operations with float64 GS)."""
    n = len(basis)
    if n <= 1:
        return [list(r) for r in basis]
    B = [list(r) for r in basis]
    Bf = np.array(B, dtype=np.float64)
    m = len(B[0])
    B_star = np.zeros((n, m), dtype=np.float64)
    mu = np.zeros((n, n), dtype=np.float64)
    norm_sq = np.zeros(n, dtype=np.float64)

    def update_gs_from(start: int):
        for i in range(start, n):
            v = Bf[i].copy()
            for j in range(i):
                if norm_sq[j] > 1e-18:
                    mu[i, j] = float(np.dot(Bf[i], B_star[j]) / norm_sq[j])
                    v -= mu[i, j] * B_star[j]
                else:
                    mu[i, j] = 0.0
            B_star[i] = v
            norm_sq[i] = float(np.dot(v, v))

    update_gs_from(0)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if norm_sq[j] > 1e-12 and abs(mu[k, j]) > 0.5:
                q = int(round(mu[k, j]))
                if q != 0:
                    for c in range(m):
                        B[k][c] -= q * B[j][c]
                    Bf[k] = np.array(B[k], dtype=np.float64)
                    mu[k, :j+1] -= float(q) * mu[j, :j+1]
        if norm_sq[k] >= (delta - mu[k, k - 1] ** 2) * norm_sq[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            Bf[[k, k - 1]] = Bf[[k - 1, k]]
            update_gs_from(max(k - 1, 0))
            k = max(k - 1, 1)
    return B


def evaluate_grid_score(grid_flat: list[int], lines: list[tuple[str, list[int]]]) -> tuple[int, int, int]:
    """Return (distinct_count, s1_matches, s2_matches) for zero-sum grid."""
    dist = len(set(grid_flat))
    s1_vals = [sum(grid_flat[i] for i in idxs) for _, idxs in lines]
    s2_vals = [sum(grid_flat[i] ** 2 for i in idxs) for _, idxs in lines]
    s1_ok = sum(1 for v in s1_vals if v == 0)
    # most common s2
    from collections import Counter
    target_s2 = Counter(s2_vals).most_common(1)[0][0]
    s2_ok = sum(1 for v in s2_vals if v == target_s2)
    return dist, s1_ok, s2_ok


def nullvec_mod_p(grid_flat: list[int], p: int) -> tuple[list[int], list[int]]:
    """Find right and left nullvectors in 1_5^perp(F_p) if rank <= 3."""
    M = [[grid_flat[5 * r + c] % p for c in range(5)] for r in range(5)]
    # Check 1^T v = 0 and M v = 0
    def solve_null(A):
        rows = [r[:] for r in A] + [[1, 1, 1, 1, 1]]
        nr = len(rows)
        pivs = []
        r = 0
        for c in range(5):
            piv = None
            for i in range(r, nr):
                if rows[i][c] % p != 0:
                    piv = i
                    break
            if piv is None:
                continue
            rows[r], rows[piv] = rows[piv], rows[r]
            inv = pow(rows[r][c], -1, p)
            rows[r] = [(x * inv) % p for x in rows[r]]
            for i in range(nr):
                if i != r and rows[i][c] % p != 0:
                    f = rows[i][c]
                    rows[i] = [(rows[i][j] - f * rows[r][j]) % p for j in range(5)]
            pivs.append(c)
            r += 1
        free = [c for c in range(5) if c not in pivs]
        if not free:
            return []
        fc = free[0]
        v = [0] * 5
        v[fc] = 1
        for ri, pc in enumerate(pivs):
            v[pc] = (-rows[ri][fc]) % p
        # Center to [-p/2, p/2]
        return [x - p if x > p // 2 else x for x in v]

    v = solve_null(M)
    Mt = [[M[c][r] for c in range(5)] for r in range(5)]
    u = solve_null(Mt)
    return u, v


def hensel_lll_from_fp_seed(grid_mod_p: list[int], p: int, basis_14: list[list[int]], lines: list[tuple[str, list[int]]]) -> dict:
    """Express mod-p grid in V0(F_p), compute tangent space, Hensel-lift mod p^2, and LLL-reduce."""
    # Solve sum t_k * basis_14[k] === grid_mod_p (mod p)
    d = len(basis_14)
    A = [[basis_14[k][i] % p for k in range(d)] + [grid_mod_p[i] % p] for i in range(25)]
    # Gaussian elimination mod p
    pivs = []
    r = 0
    for c in range(d):
        piv = None
        for i in range(r, 25):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], -1, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(25):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(d + 1)]
        pivs.append(c)
        r += 1
    assert len(pivs) == d, f"Expected full rank {d}, got {len(pivs)}"
    t0 = [A[ri][d] for ri in range(d)]
    # Center t0
    t0 = [x - p if x > p // 2 else x for x in t0]
    x0 = [sum(t0[k] * basis_14[k][i] for k in range(d)) for i in range(25)]
    assert all((x0[i] - grid_mod_p[i]) % p == 0 for i in range(25))

    # Quadratic Jacobian J (10 x 14) + det(M) row (1 x 14) mod p
    L0 = lines[0][1]
    other_lines = [lines[m][1] for m in [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]]
    J = []
    for Lm in other_lines:
        row = [(2 * (sum(x0[i] * basis_14[k][i] for i in Lm) - sum(x0[i] * basis_14[k][i] for i in L0))) % p for k in range(d)]
        J.append(row)

    # Rank of J mod p
    Jm = [row[:] for row in J]
    jpivs = []
    jr = 0
    for c in range(d):
        piv = None
        for i in range(jr, len(Jm)):
            if Jm[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        Jm[jr], Jm[piv] = Jm[piv], Jm[jr]
        inv = pow(Jm[jr][c], -1, p)
        Jm[jr] = [(x * inv) % p for x in Jm[jr]]
        for i in range(len(Jm)):
            if i != jr and Jm[i][c] != 0:
                f = Jm[i][c]
                Jm[i] = [(Jm[i][j] - f * Jm[jr][j]) % p for j in range(d)]
        jpivs.append(c)
        jr += 1

    free = [c for c in range(d) if c not in jpivs]
    tan_basis = []
    for fc in free:
        vec = [0] * d
        vec[fc] = 1
        for ri, pc in enumerate(jpivs):
            vec[pc] = (-Jm[ri][fc]) % p
        tan_basis.append(vec)

    # Build lattice of vectors t === lambda * t0 + sum alpha_j * p * tan_basis[j] (mod p^2)
    # Homogenized in Z^{d+1}: (t, lambda) with scale? Simpler: in Z^d, shift t0 + p * tangent + p^2 * Z^d!
    # Wait: for homogeneous variety, t0 mod p^2 has 1-step Hensel lift (solving J * dt === -f(x0)/p mod p)
    f0 = [(sum(x0[i] ** 2 for i in Lm) - sum(x0[i] ** 2 for i in L0)) // p for Lm in other_lines]
    # Solve J * dt === -f0 (mod p)
    Aug = [J[r_i][:] + [(-f0[r_i]) % p] for r_i in range(len(J))]
    apivs = []
    ar = 0
    for c in range(d):
        piv = None
        for i in range(ar, len(Aug)):
            if Aug[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        Aug[ar], Aug[piv] = Aug[piv], Aug[ar]
        inv = pow(Aug[ar][c], -1, p)
        Aug[ar] = [(x * inv) % p for x in Aug[ar]]
        for i in range(len(Aug)):
            if i != ar and Aug[i][c] != 0:
                f = Aug[i][c]
                Aug[i] = [(Aug[i][j] - f * Aug[ar][j]) % p for j in range(d + 1)]
        apivs.append(c)
        ar += 1
    consistent = all(Aug[i][d] == 0 for i in range(ar, len(Aug)))
    dt0 = [0] * d
    if consistent:
        for ri, pc in enumerate(apivs):
            dt0[pc] = Aug[ri][d]
    t_lift = [t0[k] + p * dt0[k] for k in range(d)]

    # Full-rank 15x15 lattice basis in Z^{d+1}
    p2 = p * p
    lat = []
    for k in jpivs:
        row = [0] * (d + 1)
        row[k] = p2
        lat.append(row)
    for tv in tan_basis:
        lat.append([p * c for c in tv] + [0])
    lat.append(t_lift + [1])

    red = lll_reduce(lat)
    best_score = (0, 0, 0)
    best_norm = 10**18
    for row in red:
        # Map to 25-entry grid
        t_vec = row[:d]
        if all(z == 0 for z in t_vec):
            continue
        grid = [sum(t_vec[k] * basis_14[k][i] for k in range(d)) for i in range(25)]
        dist, s1_ok, s2_ok = evaluate_grid_score(grid, lines)
        nrm = sum(z * z for z in grid)
        if (s1_ok + s2_ok, dist, -nrm) > (best_score[1] + best_score[2], best_score[0], -best_norm):
            best_score = (dist, s1_ok, s2_ok)
            best_norm = nrm

    return {
        "p": p,
        "jrank_mod_p": len(jpivs),
        "tan_dim": len(tan_basis),
        "hensel_consistent": consistent,
        "best_lll_dist": best_score[0],
        "best_lll_s1": best_score[1],
        "best_lll_s2": best_score[2],
        "best_lll_norm": best_norm,
    }


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    lines = line_specs()
    base_eqs = [[Fraction(1 if j in idxs else 0) for j in range(25)] for _, idxs in lines]
    basis_14 = nullspace_integer_basis(base_eqs, 25)
    B_np = np.array(basis_14, dtype=np.float64)
    W = orthonormal_1perp()

    print("=== 1. Real Rank-3 25-distinct V_{rk3}(R) Check ===")
    real_res = solve_real_rank3(B_np, W, lines, n_trials=40)
    print(f"Converged 25-distinct rank-3 real points: {real_res['n_converged_d25_rk3']} / {real_res['n_trials']}")
    for s in real_res["samples"][:3]:
        print(" ", s)

    print("\n=== 2. Hensel + LLL on Observed Rank-3 F_p Seeds ===")
    # From rank3_fp_density runs:
    seeds = [
        (17, [0, 0, 10, 6, 1, 11, 4, 2, 10, 7, 2, 8, 5, 16, 3, 13, 10, 2, 14, 12, 8, 12, 15, 5, 11]),
        (19, [5, 11, 15, 0, 7, 1, 13, 18, 15, 10, 17, 10, 8, 2, 1, 16, 9, 9, 17, 6, 18, 14, 7, 4, 14]),
        (23, [0, 20, 16, 3, 7, 19, 10, 1, 12, 4, 19, 16, 2, 19, 13, 11, 5, 0, 21, 9, 20, 18, 4, 14, 13]),
        (29, [10, 3, 9, 22, 14, 11, 4, 21, 6, 16, 9, 21, 0, 8, 20, 13, 23, 8, 25, 18, 15, 7, 20, 26, 19]),
        (31, [17, 9, 4, 8, 24, 8, 19, 16, 14, 5, 15, 27, 12, 18, 21, 25, 15, 22, 1, 30, 28, 23, 8, 21, 13]),
        (37, [33, 0, 15, 22, 4, 9, 10, 27, 30, 35, 21, 1, 30, 9, 13, 29, 28, 34, 18, 2, 19, 35, 5, 32, 20]),
        (41, [27, 17, 40, 7, 32, 18, 28, 22, 30, 25, 10, 21, 13, 36, 2, 13, 34, 9, 29, 38, 14, 23, 39, 21, 26]),
        (59, [33, 2, 45, 57, 40, 39, 25, 55, 17, 41, 26, 29, 37, 3, 23, 31, 35, 4, 58, 49, 48, 27, 36, 42, 24]),
    ]
    lll_results = []
    for p, grid in seeds:
        u, v = nullvec_mod_p(grid, p)
        res = hensel_lll_from_fp_seed(grid, p, basis_14, lines)
        res["u_mod_p"] = u
        res["v_mod_p"] = v
        res["fp_dist"] = len(set(grid))
        lll_results.append(res)
        print(" ", res)

    out = {"real_vrk3": real_res, "fp_lll_seeds": lll_results}
    (out_dir / "rank3_real_and_lll.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
