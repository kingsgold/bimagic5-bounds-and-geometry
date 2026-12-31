#!/usr/bin/env python3
"""Inspect the eliminated P^3 generators of inv_5_minus, check for linear/quadric factors,
and count F_p points (total and 25-distinct) on inv_5_minus."""

from __future__ import annotations
import json
from pathlib import Path
import time

from explore_inv5 import BASELINE_PATH
from inv5_elim import build_inv5_basis_and_forms, poly_str
from inv5_elim_exact import block_key, buchberger_block

def eval_quad_modp(M: list[list[int]], u: list[int], p: int) -> int:
    s = 0
    for i in range(7):
        ui = u[i]
        if ui == 0:
            continue
        row = M[i]
        s += ui * ui * row[i]
        for j in range(i + 1, 7):
            s += 2 * ui * u[j] * row[j]
    return s % p

def count_inv5_fp(p: int, B: list[list[int]], mats: dict[str, list[list[int]]]) -> dict:
    # Solve O1=0, O2=0 for (u0,u1,u2) for each w=(u3,u4,u5,u6) in P^3(F_p)!
    # Number of points in P^3(F_p) is (p^4 - 1)/(p - 1) = p^3 + p^2 + p + 1.
    # Normalize first nonzero coordinate of w to 1!
    # Wait: also check w = (0,0,0,0) (then u0,u1,u2 in P^2 satisfying E1^+=E2^+=E3^+=0).
    E_mats = [mats["E1"], mats["E2"], mats["E3"]]
    O_mats = [mats["O1"], mats["O2"]]

    def solve_3x2_null(A: list[list[int]]) -> list[list[int]]:
        # A is 2x3 over F_p, return basis of right nullspace
        M = [[x % p for x in row] for row in A]
        pivots = []
        r = 0
        for c in range(3):
            piv = next((i for i in range(r, 2) if M[i][c] != 0), None)
            if piv is None:
                continue
            M[r], M[piv] = M[piv], M[r]
            inv = pow(M[r][c], p - 2, p)
            M[r] = [(x * inv) % p for x in M[r]]
            for i in range(2):
                if i != r and M[i][c] != 0:
                    f = M[i][c]
                    M[i] = [(M[i][j] - f * M[r][j]) % p for j in range(3)]
            pivots.append(c)
            r += 1
        free = [c for c in range(3) if c not in pivots]
        basis = []
        for fc in free:
            v = [0, 0, 0]
            v[fc] = 1
            for ri, pc in enumerate(pivots):
                v[pc] = (-M[ri][fc]) % p
            basis.append(v)
        return basis

    def eval_block_plus(M, u3):
        s = 0
        for i in range(3):
            s += u3[i] * u3[i] * M[i][i]
            for j in range(i + 1, 3):
                s += 2 * u3[i] * u3[j] * M[i][j]
        return s % p

    def eval_block_minus(M, w4):
        s = 0
        for i in range(4):
            s += w4[i] * w4[i] * M[3 + i][3 + i]
            for j in range(i + 1, 4):
                s += 2 * w4[i] * w4[j] * M[3 + i][3 + j]
        return s % p

    # Precompute square roots mod p
    sqrt_map: dict[int, list[int]] = {}
    for x in range(p):
        sqrt_map.setdefault((x * x) % p, []).append(x)

    proj_pts = 0
    dist25_pts = 0
    max_dist = 0
    p3_image_pts = 0

    def record_pt(u7: list[int]):
        nonlocal proj_pts, dist25_pts, max_dist
        proj_pts += 1
        grid = [sum(u7[k] * B[k][c] for k in range(7)) % p for c in range(25)]
        dc = len(set(grid))
        if dc > max_dist:
            max_dist = dc
        if dc == 25:
            dist25_pts += 1

    # Case w = (0,0,0,0): u_+ in P^2
    for lead in range(3):
        # u_+ has lead coord = 1, earlier 0
        ranges = [[0]] * lead + [[1]] + [range(p)] * (2 - lead)
        for u0 in ranges[0]:
            for u1 in ranges[1]:
                for u2 in ranges[2]:
                    u3 = [u0, u1, u2]
                    if all(eval_block_plus(Em, u3) == 0 for Em in E_mats):
                        record_pt([u0, u1, u2, 0, 0, 0, 0])

    # Case w != 0 in P^3(F_p)
    for lead in range(4):
        ranges = [[0]] * lead + [[1]] + [range(p)] * (3 - lead)
        for u3 in ranges[0]:
            for u4 in ranges[1]:
                for u5 in ranges[2]:
                    for u6 in ranges[3]:
                        w4 = [u3, u4, u5, u6]
                        A = [
                            [sum(O_mats[r][j][3 + k] * w4[k] for k in range(4)) % p for j in range(3)]
                            for r in range(2)
                        ]
                        ns = solve_3x2_null(A)
                        Bvals = [eval_block_minus(Em, w4) for Em in E_mats]
                        if len(ns) == 1:
                            v = ns[0]
                            Avals = [eval_block_plus(Em, v) for Em in E_mats]
                            # Need lambda^2 * A_k + B_k = 0 for k=0,1,2
                            lam_cands = None
                            if all(a == 0 for a in Avals):
                                if all(b == 0 for b in Bvals):
                                    # Whole P^1 of lambdas!
                                    for lam in range(p):
                                        record_pt([(lam * v[0]) % p, (lam * v[1]) % p, (lam * v[2]) % p, u3, u4, u5, u6])
                                    p3_image_pts += 1
                            else:
                                k0 = next(k for k in range(3) if Avals[k] != 0)
                                rhs = (-Bvals[k0] * pow(Avals[k0], p - 2, p)) % p
                                if rhs in sqrt_map:
                                    lams = sqrt_map[rhs]
                                    ok_all = all((rhs * Avals[k] + Bvals[k]) % p == 0 for k in range(3))
                                    if ok_all:
                                        p3_image_pts += 1
                                        for lam in lams:
                                            record_pt([(lam * v[0]) % p, (lam * v[1]) % p, (lam * v[2]) % p, u3, u4, u5, u6])
                        elif len(ns) == 2:
                            # Twisted cubic! u_+ = s*v0 + t*v1
                            v0, v1 = ns
                            hit_here = False
                            for s in range(p):
                                for t in range(p):
                                    u_plus = [(s * v0[j] + t * v1[j]) % p for j in range(3)]
                                    if all((eval_block_plus(Em, u_plus) + Bvals[k]) % p == 0 for k, Em in enumerate(E_mats)):
                                        record_pt(u_plus + w4)
                                        hit_here = True
                            if hit_here:
                                p3_image_pts += 1
                        else:
                            # rank 0 (3D nullspace)
                            for u0 in range(p):
                                for u1 in range(p):
                                    for u2 in range(p):
                                        u_plus = [u0, u1, u2]
                                        if all((eval_block_plus(Em, u_plus) + Bvals[k]) % p == 0 for k, Em in enumerate(E_mats)):
                                            record_pt(u_plus + w4)
    return {
        "p": p,
        "proj_pts": proj_pts,
        "p3_image_pts": p3_image_pts,
        "max_dist": max_dist,
        "dist25_pts": dist25_pts,
    }

def main() -> None:
    B, mats = build_inv5_basis_and_forms()
    print("Counting F_p points on inv_5_minus (P^6) and its P^3 projection:")
    for p in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]:
        t0 = time.time()
        res = count_inv5_fp(p, B, mats)
        dt = time.time() - t0
        print(f"  p={p:2d}: #C(F_p)={res['proj_pts']:4d}, #C_P3(F_p)={res['p3_image_pts']:4d}, max_dist={res['max_dist']:2d}, dist25_pts={res['dist25_pts']:4d} ({dt:.2f}s)")

if __name__ == "__main__":
    main()
