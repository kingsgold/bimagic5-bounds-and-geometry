#!/usr/bin/env python3
"""
Lift Track A's exact smooth point B23 mod p^k for p in {5, 7} (where jrank_mod_p = 9 < 10)
using exact rational power-series expansion t(s) = t_B23 + s*v1 + s^2*v2 + ... over Q
evaluated p-adically at s = p^r * u (and tangent-cone compatible directions s = p * u),
followed by exact integer LLL in 14D V0.
"""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import random
import subprocess
import time
import numpy as np

from symmetry_breaking_14d import (
    ROOT,
    OUT_DIR,
    compute_unimodular_v0_basis,
    lll_int_exact,
    eval_q_forms,
    build_projective_lattice,
    score_lattice_vectors,
    verify_if_high,
)


def exact_q_right_inverse(M10_Z: list, t_B23: list[int]) -> tuple[list[int], list[list[Fraction]], list[list[int]]]:
    """Compute exact Q-right-inverse of 10x14 Jacobian J(t_B23) and integer 4D tangent basis."""
    J = [[Fraction(sum(M[i][j] * t_B23[j] for j in range(14))) for i in range(14)] for M in M10_Z]
    aug = [J[r][:] + [Fraction(1 if r == i else 0) for i in range(10)] for r in range(10)]
    pivs = []
    rk = 0
    for c in range(14):
        if rk == 10:
            break
        piv = next((r for r in range(rk, 10) if aug[r][c] != 0), None)
        if piv is None:
            continue
        aug[rk], aug[piv] = aug[piv], aug[rk]
        inv = Fraction(1, 1) / aug[rk][c]
        aug[rk] = [x * inv for x in aug[rk]]
        for r in range(10):
            if r != rk and aug[r][c] != 0:
                f = aug[r][c]
                aug[r] = [aug[r][j] - f * aug[rk][j] for j in range(24)]
        pivs.append(c)
        rk += 1
    assert rk == 10
    inv_P = [row[14:] for row in aug]
    free = [c for c in range(14) if c not in pivs]
    tan_Q = []
    for fc in free:
        v = [Fraction(0)] * 14
        v[fc] = Fraction(1)
        for ri, pc in enumerate(pivs):
            v[pc] = -aug[ri][fc]
        lcm = math.lcm(*[x.denominator for x in v])
        vi = [int(x * lcm) for x in v]
        g = math.gcd(*[abs(x) for x in vi])
        tan_Q.append([x // g for x in vi])
    return pivs, inv_P, tan_Q


def q_bilinear(M10_Z: list, u: list[Fraction], v: list[Fraction]) -> list[Fraction]:
    out = []
    for M in M10_Z:
        s = Fraction(0)
        for i in range(14):
            ui = u[i]
            if ui == 0:
                continue
            rs = sum(Fraction(M[i][j]) * v[j] for j in range(14))
            s += ui * rs
        out.append(s)
    return out


def padic_val(fr: Fraction, p: int) -> int:
    if fr == 0:
        return 10**9
    v = 0
    d = fr.denominator
    while d % p == 0:
        d //= p
        v -= 1
    n = abs(fr.numerator)
    while n % p == 0:
        n //= p
        v += 1
    return v


def build_taylor_curve(
    t_B23: list[int],
    v1: list[int],
    free_coeffs_seq: list[list[int]],
    M10_Z: list,
    pivs: list[int],
    inv_P: list[list[Fraction]],
    tan_Q: list[list[int]],
    order: int,
) -> list[list[Fraction]]:
    """Build exact power series t(s) = sum_{r=0}^order v_r s^r in V(Q[[s]])."""
    vs = [[Fraction(x) for x in t_B23], [Fraction(x) for x in v1]]
    for r in range(2, order + 1):
        rhs = [Fraction(0)] * 10
        for a in range(1, r):
            b = r - a
            bil = q_bilinear(M10_Z, vs[a], vs[b])
            for q in range(10):
                rhs[q] -= bil[q] / 2
        vr = [Fraction(0)] * 14
        for ri, pc in enumerate(pivs):
            vr[pc] = sum(inv_P[ri][q] * rhs[q] for q in range(10))
        # Add optional tangent freedom
        if r - 2 < len(free_coeffs_seq):
            fc = free_coeffs_seq[r - 2]
            for c, w in zip(fc, tan_Q):
                if c != 0:
                    for i in range(14):
                        vr[i] += Fraction(c * w[i])
        vs.append(vr)
    return vs


def main():
    t0 = time.time()
    alg = json.loads((ROOT / "r01/baseline/baseline_algebra.json").read_text())
    res_a = json.loads((ROOT / "r01/track_a/results.json").read_text())
    lines_idx = [l["indices"] for l in alg["lines"]]
    B14_Z = compute_unimodular_v0_basis(lines_idx).tolist()
    B14_np = np.array(B14_Z, dtype=np.int64)
    q_idx = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
    M10_Z = []
    for qi in q_idx:
        D = np.zeros(25, dtype=np.int64)
        for c in lines_idx[qi]:
            D[c] += 1
        for c in lines_idx[0]:
            D[c] -= 1
        M10_Z.append((B14_np @ np.diag(D) @ B14_np.T).tolist())

    B23_grid = res_a["task2_linear_subspaces_in_V"]["top_P1_seed23"]["B_grid"]
    B23_flat = np.array([x for r in B23_grid for x in r], dtype=np.int64)
    t_B23 = np.rint(np.linalg.lstsq(B14_np.T.astype(float), B23_flat.astype(float), rcond=None)[0]).astype(np.int64).tolist()

    pivs, inv_P, tan_Q = exact_q_right_inverse(M10_Z, t_B23)
    inv_P_den_lcm = math.lcm(*[x.denominator for row in inv_P for x in row])
    print(f"inv_P denominator LCM = {inv_P_den_lcm} (v_5={padic_val(Fraction(1, inv_P_den_lcm), 5)}, v_7={padic_val(Fraction(1, inv_P_den_lcm), 7)})", flush=True)

    # Collect short 1st-order 25-distinct Q-tangent dirs
    tan_grids = [(np.array(v, dtype=np.int64) @ B14_np).tolist() for v in tan_Q]
    d25_dirs = []
    for c0 in range(-2, 3):
        for c1 in range(-2, 3):
            for c2 in range(-2, 3):
                for c3 in range(-2, 3):
                    if c0 == 0 and c1 == 0 and c2 == 0 and c3 == 0:
                        continue
                    v = [c0 * tan_Q[0][i] + c1 * tan_Q[1][i] + c2 * tan_Q[2][i] + c3 * tan_Q[3][i] for i in range(14)]
                    g_v = [c0 * tan_grids[0][k] + c1 * tan_grids[1][k] + c2 * tan_grids[2][k] + c3 * tan_grids[3][k] for k in range(25)]
                    if len(set(zip(B23_flat.tolist(), g_v))) == 25:
                        d25_dirs.append((sum(x * x for x in v), v))
    d25_dirs.sort(key=lambda x: x[0])
    print(f"Found {len(d25_dirs)} 1st-order 25-distinct Q-tangent dirs (min norm^2={d25_dirs[0][0]})", flush=True)

    rng = random.Random(20261212)
    results = []

    curves = []
    order = 12
    for d_idx in range(6):
        _, v1 = d25_dirs[d_idx]
        for trial in range(2):
            free_seq = [[0, 0, 0, 0] if trial == 0 else [rng.randint(-1, 1) for _ in range(4)] for _ in range(order)]
            vs = build_taylor_curve(t_B23, v1, free_seq, M10_Z, pivs, inv_P, tan_Q, order)
            curves.append((d_idx, trial, vs))
    print(f"Precomputed {len(curves)} Q-Taylor curves up to order {order} in {time.time()-t0:.2f}s", flush=True)

    for p, max_k in [(5, 9), (7, 8)]:
        t_s = time.time()
        best_overall = None
        exact_d25 = 0
        total_lll = 0
        d25_mod_pk = 0
        max_d_seen = 0
        mod_k = p ** max_k

        for d_idx, trial, vs in curves:
            for r_pow in [1, 2, 3]:
                for u in ([1, 2] if r_pow < 3 else [1, 2]):
                    s_val = Fraction(u * (p ** r_pow), 1)
                    ok_int = True
                    vec_fr = [Fraction(0)] * 14
                    for r in range(order + 1):
                        sr = s_val ** r
                        for i in range(14):
                            term = vs[r][i] * sr
                            if padic_val(term, p) < 0:
                                ok_int = False
                                break
                            vec_fr[i] += term
                        if not ok_int:
                            break
                    if not ok_int:
                        continue

                    t_mod = []
                    for i in range(14):
                        num_i = vec_fr[i].numerator
                        den_i = vec_fr[i].denominator
                        t_mod.append((num_i * pow(den_i, -1, mod_k)) % mod_k)

                    qs_exact = eval_q_forms(M10_Z, t_mod)
                    k_valid = max_k
                    while k_valid > 0 and any(q % (p ** k_valid) != 0 for q in qs_exact):
                        k_valid -= 1
                    if k_valid < 4:
                        continue

                    for k_sub in ([4, 6, k_valid] if (d_idx < 3 and trial == 0) else [k_valid]):
                        if k_sub > k_valid:
                            continue
                        mk = p ** k_sub
                        tk = [x % mk for x in t_mod]
                        G_mod = (np.array(tk, dtype=np.int64) @ B14_np) % mk
                        d_mod = len(set(G_mod.tolist()))
                        if d_mod > max_d_seen:
                            max_d_seen = d_mod
                        if d_mod == 25:
                            d25_mod_pk += 1
                        if d_mod < 25:
                            continue
                        lat = build_projective_lattice(tk, mk)
                        red = lll_int_exact(lat)
                        total_lll += 1
                        info = score_lattice_vectors(red, B14_Z, M10_Z, lines_idx)
                        bd = info["best_d25"]
                        exact_d25 += info["exact_d25"]
                        if bd is not None:
                            if best_overall is None or (bd["total_matches"], -bd["max_q_res"], -bd["norm"]) > (
                                best_overall["total_matches"], -best_overall["max_q_res"], -best_overall["norm"]
                            ):
                                best_overall = {**bd, "depth": k_sub, "modulus": mk, "r_pow": r_pow}
                            verify_if_high(bd, f"b23_sing_p{p}_k{k_sub}")

        dt = time.time() - t_s
        rec_out = {
            "p": p,
            "max_k": max_k,
            "final_modulus": p ** max_k,
            "max_d_mod_pk": max_d_seen,
            "d25_checks": d25_mod_pk,
            "total_lll_calls": total_lll,
            "exact_d25": exact_d25,
            "best_overall": {k: v for k, v in best_overall.items() if k != "grid"} if best_overall else None,
            "elapsed_sec": round(dt, 3),
        }
        results.append(rec_out)
        bo = rec_out["best_overall"]
        bo_s = f"matches={bo['total_matches']}/24 norm={bo['norm']} k={bo['depth']} max_q={bo['max_q_res']}" if bo else "none"
        print(f"[B23 SING p={p}] max_d={max_d_seen} d25_hits={d25_mod_pk} lll={total_lll} time={dt:.2f}s | exact_d25={exact_d25} | best=({bo_s})", flush=True)

    (OUT_DIR / "b23_p5_p7_results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'b23_p5_p7_results.json'} in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
