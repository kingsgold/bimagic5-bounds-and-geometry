#!/usr/bin/env python3
"""Analyze the eliminated P^3 curve of inv_5_minus: minors M0,M1,M2, rank-drop locus, and sextic system."""

from __future__ import annotations
import time

from inv5_elim import (
    build_inv5_basis_and_forms,
    poly_add,
    poly_mul,
    poly_primitive_int,
    poly_scale,
    poly_str,
    poly_var,
    poly_zero,
)
from hilbert_gb import (
    buchberger_grevlex,
    hilbert_numerator,
    hilbert_poly_info,
    poly_from_dict_modp,
)

def main() -> None:
    p_mod = 1000003
    B, mats = build_inv5_basis_and_forms()
    w_names = ["u3", "u4", "u5", "u6"]
    w = [poly_var(i, 4) for i in range(4)]

    L = [[poly_zero() for _ in range(3)] for _ in range(2)]
    for r, oname in enumerate(["O1", "O2"]):
        M = mats[oname]
        for j in range(3):
            p = poly_zero()
            for k in range(4):
                c = M[j][3 + k]
                if c != 0:
                    p = poly_add(p, poly_scale(w[k], c))
            L[r][j] = p

    M0 = poly_add(poly_mul(L[0][1], L[1][2]), poly_mul(L[0][2], L[1][1]), -1)
    M1 = poly_add(poly_mul(L[0][2], L[1][0]), poly_mul(L[0][0], L[1][2]), -1)
    M2 = poly_add(poly_mul(L[0][0], L[1][1]), poly_mul(L[0][1], L[1][0]), -1)
    M_vec = [poly_primitive_int(M0)[0], poly_primitive_int(M1)[0], poly_primitive_int(M2)[0]]

    # 1. Rank-drop locus <M0, M1, M2> in P^3
    m_gens = [poly_from_dict_modp({k: int(v) for k, v in m.items()}, p_mod) for m in M_vec]
    G_m, ok_m = buchberger_grevlex(m_gens, p_mod, max_deg=15)
    info_m = hilbert_poly_info(hilbert_numerator([g[0][0] for g in G_m], 4), 4)
    print(f"Rank-drop locus <M0, M1, M2> in P^3: complete={ok_m}, |G|={len(G_m)}, info={info_m}")

    # 2. Compute A_k, B_k and S_{ij}
    A_polys, B_polys = [], []
    for ename in ["E1", "E2", "E3"]:
        Mat = mats[ename]
        A_k = poly_zero()
        for i in range(3):
            for j in range(3):
                if Mat[i][j] != 0:
                    A_k = poly_add(A_k, poly_scale(poly_mul(M_vec[i], M_vec[j]), Mat[i][j]))
        B_k = poly_zero()
        for i in range(4):
            for j in range(4):
                if Mat[3 + i][3 + j] != 0:
                    B_k = poly_add(B_k, poly_scale(poly_mul(w[i], w[j]), Mat[3 + i][3 + j]))
        A_polys.append(A_k)
        B_polys.append(B_k)

    S12 = poly_primitive_int(poly_add(poly_mul(A_polys[0], B_polys[1]), poly_mul(A_polys[1], B_polys[0]), -1))[0]
    S13 = poly_primitive_int(poly_add(poly_mul(A_polys[0], B_polys[2]), poly_mul(A_polys[2], B_polys[0]), -1))[0]
    S23 = poly_primitive_int(poly_add(poly_mul(A_polys[1], B_polys[2]), poly_mul(A_polys[2], B_polys[1]), -1))[0]

    # Wait: in (u0, u1, u2, w) with E1, E2, E3, O1, O2, what is the elimination ideal directly in Q[u3,u4,u5,u6]?
    # Let's run grevlex? No, block elimination in F_p: first compute Hilbert info of <S12, S13, S23> in P^3!
    t0 = time.time()
    s_gens = [poly_from_dict_modp({k: int(v) for k, v in s.items()}, p_mod) for s in (S12, S13, S23)]
    G_s, ok_s = buchberger_grevlex(s_gens, p_mod, max_deg=18)
    dt = time.time() - t0
    info_s = hilbert_poly_info(hilbert_numerator([g[0][0] for g in G_s], 4), 4)
    print(f"<S12, S13, S23> in P^3: complete={ok_s}, |G|={len(G_s)}, time={dt:.3f}s, info={info_s}")

    # 3. Also compute the EXACT elimination ideal of inv_5_minus into P^3(u3,u4,u5,u6) using lex/block order!
    # We can check how many points over small F_p lie on inv_5_minus vs <S12, S13, S23>
    # Actually, let's check if S12, S13, S23 vanish on the rank-drop locus (they do since M0=M1=M2=0 => A_k=0 => S_ij=0)!
    # Notice: if rank-drop locus is a twisted cubic (deg 3, dim 1 in P^3!), let's see what info_m gives!

if __name__ == "__main__":
    main()
