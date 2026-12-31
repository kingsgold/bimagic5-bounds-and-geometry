#!/usr/bin/env python3
"""Check inv_5_minus 7D semi-bimagic surface (E1=E2=O1=O2=0): Hilbert series, components, and F_p dist25."""

from __future__ import annotations
import json
from pathlib import Path

from inv5_elim import build_inv5_basis_and_forms
from hilbert_gb import buchberger_grevlex, hilbert_numerator, hilbert_poly_info, poly_from_dict_modp

def main() -> None:
    B, mats = build_inv5_basis_and_forms()
    p_mod = 1000003
    gens = []
    for name in ["E1", "E2", "O1", "O2"]:
        M = mats[name]
        d = {}
        for i in range(7):
            for j in range(i, 7):
                c = M[i][j] if i == j else 2 * M[i][j]
                if c % p_mod != 0:
                    exp = [0] * 7
                    exp[i] += 1
                    exp[j] += 1
                    d[tuple(exp)] = c % p_mod
        gens.append(poly_from_dict_modp(d, p_mod))

    G, ok = buchberger_grevlex(gens, p_mod, max_deg=14)
    leads = [g[0][0] for g in G]
    info = hilbert_poly_info(hilbert_numerator(leads, 7), 7)
    print(f"inv_5_minus 7D semi-bimagic surface (E1,E2,O1,O2) over F_{p_mod}: complete={ok}, |G|={len(G)}, info={info}")

    # Check F_p points for small primes p = 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41
    E_mats = [mats["E1"], mats["E2"]]
    O_mats = [mats["O1"], mats["O2"]]

    def eval_block_plus(M, u3, p):
        s = 0
        for i in range(3):
            s += u3[i] * u3[i] * M[i][i]
            for j in range(i + 1, 3):
                s += 2 * u3[i] * u3[j] * M[i][j]
        return s % p

    def eval_block_minus(M, w4, p):
        s = 0
        for i in range(4):
            s += w4[i] * w4[i] * M[3 + i][3 + i]
            for j in range(i + 1, 4):
                s += 2 * w4[i] * w4[j] * M[3 + i][3 + j]
        return s % p

    def solve_3x2_null(A, p):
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

    for p in [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]:
        sqrt_map = {}
        for x in range(p):
            sqrt_map.setdefault((x * x) % p, []).append(x)
        proj_pts = 0
        dist25_pts = 0
        max_dist = 0
        for lead in range(4):
            ranges = [[0]] * lead + [[1]] + [range(p)] * (3 - lead)
            for u3 in ranges[0]:
                for u4 in ranges[1]:
                    for u5 in ranges[2]:
                        for u6 in ranges[3]:
                            w4 = [u3, u4, u5, u6]
                            A = [[sum(O_mats[r][j][3 + k] * w4[k] for k in range(4)) % p for j in range(3)] for r in range(2)]
                            ns = solve_3x2_null(A, p)
                            Bvals = [eval_block_minus(Em, w4, p) for Em in E_mats]
                            if len(ns) == 1:
                                v = ns[0]
                                Avals = [eval_block_plus(Em, v, p) for Em in E_mats]
                                if Avals[0] == 0 and Avals[1] == 0:
                                    if Bvals[0] == 0 and Bvals[1] == 0:
                                        for lam in range(p):
                                            u7 = [(lam * v[0]) % p, (lam * v[1]) % p, (lam * v[2]) % p, u3, u4, u5, u6]
                                            proj_pts += 1
                                            dc = len(set(sum(u7[k] * B[k][c] for k in range(7)) % p for c in range(25)))
                                            if dc > max_dist: max_dist = dc
                                            if dc == 25: dist25_pts += 1
                                else:
                                    k0 = 0 if Avals[0] != 0 else 1
                                    rhs = (-Bvals[k0] * pow(Avals[k0], p - 2, p)) % p
                                    if rhs in sqrt_map and (rhs * Avals[1 - k0] + Bvals[1 - k0]) % p == 0:
                                        for lam in sqrt_map[rhs]:
                                            u7 = [(lam * v[0]) % p, (lam * v[1]) % p, (lam * v[2]) % p, u3, u4, u5, u6]
                                            proj_pts += 1
                                            dc = len(set(sum(u7[k] * B[k][c] for k in range(7)) % p for c in range(25)))
                                            if dc > max_dist: max_dist = dc
                                            if dc == 25: dist25_pts += 1
                            elif len(ns) == 2:
                                v0, v1 = ns
                                for s in range(p):
                                    for t in range(p):
                                        u_plus = [(s * v0[j] + t * v1[j]) % p for j in range(3)]
                                        if all((eval_block_plus(Em, u_plus, p) + Bvals[k]) % p == 0 for k, Em in enumerate(E_mats)):
                                            u7 = u_plus + w4
                                            proj_pts += 1
                                            dc = len(set(sum(u7[k] * B[k][c] for k in range(7)) % p for c in range(25)))
                                            if dc > max_dist: max_dist = dc
                                            if dc == 25: dist25_pts += 1
        print(f"  p={p:2d}: #Surface(F_p)={proj_pts:6d}, max_dist={max_dist:2d}, dist25={dist25_pts:4d}")

if __name__ == "__main__":
    main()
