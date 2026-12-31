#!/usr/bin/env python3
"""
1. Find exact emergence depth k where 25-distinctness emerges mod p^k for small primes.
2. Exhaustive 41-adic V_skew LLL search through depth k=3 (all 6,724 branches, mod 41^3 = 68,921).
3. Non-degenerate (25-distinct-focused) LLL beam search on V_skew and V_0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import time
import numpy as np

from hensel_lll import (
    ROOT,
    OUT_DIR,
    compute_unimodular_v0_basis,
    lll_int_exact,
    eval_q_forms,
    jacobian_mod_p,
    solve_linear_system_mod_p,
    projective_tangent_basis,
    hensel_step,
    build_projective_lattice,
    evaluate_grid_exact,
)
from hensel_beam_lll import g32_orbit_reps, score_lattice_vectors


def check_distinct_emergence(survey: dict, B8: list[list[int]], B8_np: np.ndarray, M6: list, perms: list) -> list[dict]:
    """Check max distinctness mod p^k for k=1,2,3 across all G32 orbits of smooth V_skew seeds."""
    out = []
    for p, max_k in [(3, 4), (5, 3), (7, 3), (11, 2), (13, 2), (17, 2), (19, 2), (23, 2), (29, 2), (31, 2), (37, 2)]:
        rec = next(r for r in survey["skew"] if r["p"] == p)
        seeds = rec["sample_smooth"]
        reps = g32_orbit_reps(seeds, B8_np, p, perms)
        # BFS up to max_k
        frontier = []
        for t0 in reps:
            J = jacobian_mod_p(M6, t0, p)
            piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, p)
            proj_t = projective_tangent_basis(t0, null_vecs, p)
            frontier.append((list(t0), piv_cols, inv_P, proj_t))

        max_d_by_k = {1: max(len(set((np.array(t) @ B8_np % p).tolist())) for t, *_ in frontier)}
        d25_by_k = {1: 0}
        p_pow = p
        for k in range(2, max_k + 1):
            next_mod = p_pow * p
            nxt = []
            max_d = 0
            d25_cnt = 0
            for t, piv_cols, inv_P, proj_t in frontier:
                for a in range(p):
                    t_nxt = hensel_step(t, p, p_pow, M6, piv_cols, inv_P, proj_t, [a])
                    G_mod = [sum(t_nxt[i] * B8[i][c] for i in range(8)) % next_mod for c in range(25)]
                    d = len(set(G_mod))
                    if d > max_d:
                        max_d = d
                    if d == 25:
                        d25_cnt += 1
                    if len(nxt) < 5000:
                        nxt.append((t_nxt, piv_cols, inv_P, proj_t))
            frontier = nxt
            p_pow = next_mod
            max_d_by_k[k] = max_d
            d25_by_k[k] = d25_cnt
        out.append({"p": p, "orbits_in_sample": len(reps), "max_distinct_by_k": max_d_by_k, "d25_branches_by_k": d25_by_k})
        print(f"    [EMERGENCE p={p:2d}] orbits={len(reps)} max_d_by_k={max_d_by_k} d25_by_k={d25_by_k}", flush=True)
    return out


def exhaustive_41adic_k3(reps41: list[list[int]], B8: list[list[int]], M6: list, lines_idx: list) -> dict:
    """Exhaustive LLL over all 4 * 41^2 = 6,724 smooth 41-adic branches mod 41^3 = 68,921."""
    t_start = time.time()
    frontier = []
    for t0 in reps41:
        J = jacobian_mod_p(M6, t0, 41)
        piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, 41)
        proj_t = projective_tangent_basis(t0, null_vecs, 41)
        frontier.append((list(t0), piv_cols, inv_P, proj_t))

    # Step 1->2 (mod 41^2 = 1681)
    lvl2 = []
    for t, piv_cols, inv_P, proj_t in frontier:
        for a in range(41):
            lvl2.append((hensel_step(t, 41, 41, M6, piv_cols, inv_P, proj_t, [a]), piv_cols, inv_P, proj_t))

    # Step 2->3 (mod 41^3 = 68,921)
    mod3 = 41**3
    best_d25 = None
    best_by_q = None
    exact_d25 = 0
    min_d25_norm = 10**100
    checked = 0

    for t2, piv_cols, inv_P, proj_t in lvl2:
        for a in range(41):
            t3 = hensel_step(t2, 41, 41 * 41, M6, piv_cols, inv_P, proj_t, [a])
            lat = build_projective_lattice(t3, mod3)
            red = lll_int_exact(lat)
            checked += 1
            info = score_lattice_vectors(red, B8, M6, lines_idx)
            bd = info["best_d25"]
            if bd is not None:
                if bd["norm"] < min_d25_norm:
                    min_d25_norm = bd["norm"]
                if bd["exact_zero"]:
                    exact_d25 += 1
                if best_d25 is None or (bd["total_matches"], -bd["max_q_res"], -bd["norm"]) > (
                    best_d25["total_matches"], -best_d25["max_q_res"], -best_d25["norm"]
                ):
                    best_d25 = bd
                if best_by_q is None or (-bd["max_q_res"], bd["total_matches"]) > (-best_by_q["max_q_res"], best_by_q["total_matches"]):
                    best_by_q = bd

    dt = time.time() - t_start
    return {
        "orbits": len(reps41),
        "branches_checked": checked,
        "modulus": mod3,
        "min_d25_norm": min_d25_norm,
        "exact_d25": exact_d25,
        "best_d25_by_matches": {k: v for k, v in best_d25.items() if k != "grid"} if best_d25 else None,
        "best_d25_grid": best_d25["grid"] if best_d25 else None,
        "best_d25_by_q_res": {k: v for k, v in best_by_q.items() if k != "grid"} if best_by_q else None,
        "elapsed_sec": round(dt, 3),
    }


def nondeg_beam_skew(
    p: int,
    reps: list[list[int]],
    max_k: int,
    beam_width: int,
    B8: list[list[int]],
    M6: list,
    lines_idx: list,
) -> dict:
    """Beam search ranking ONLY by 25-distinct short vectors (ignoring <25-distinct attractors)."""
    t_start = time.time()
    beam = []
    for t0 in reps:
        J = jacobian_mod_p(M6, t0, p)
        piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, p)
        proj_t = projective_tangent_basis(t0, null_vecs, p)
        beam.append((list(t0), piv_cols, inv_P, proj_t))

    best_d25 = None
    best_by_q = None
    exact_d25 = 0
    total_lll = 0
    p_pow = p

    for step in range(1, max_k):
        next_mod = p_pow * p
        children = []
        for t, piv_cols, inv_P, proj_t in beam:
            for a in range(p):
                t_nxt = hensel_step(t, p, p_pow, M6, piv_cols, inv_P, proj_t, [a])
                # Skip branch if mod next_mod already has many collisions when next_mod >= 100
                G_mod = [sum(t_nxt[i] * B8[i][c] for i in range(8)) % next_mod for c in range(25)]
                d_mod = len(set(G_mod))
                if next_mod >= 100 and d_mod < 21:
                    continue

                lat = build_projective_lattice(t_nxt, next_mod)
                red = lll_int_exact(lat)
                total_lll += 1
                info = score_lattice_vectors(red, B8, M6, lines_idx)
                bd = info["best_d25"]
                if bd is not None:
                    if bd["exact_zero"]:
                        exact_d25 += 1
                    if best_d25 is None or (bd["total_matches"], -bd["max_q_res"], -bd["norm"]) > (
                        best_d25["total_matches"], -best_d25["max_q_res"], -best_d25["norm"]
                    ):
                        best_d25 = {**bd, "depth": step + 1, "modulus": next_mod}
                    if best_by_q is None or (-bd["max_q_res"], bd["total_matches"]) > (-best_by_q["max_q_res"], best_by_q["total_matches"]):
                        best_by_q = {**bd, "depth": step + 1, "modulus": next_mod}

                # Rank purely by 25-distinct quality (or d_mod if no 25-distinct vector yet)
                if bd is not None:
                    rank_key = (1, d_mod, -bd["norm"], bd["total_matches"], -bd["max_q_res"])
                else:
                    rank_key = (0, d_mod, -info["min_norm"], info["best_any"]["total_matches"], 0)
                children.append((rank_key, t_nxt, piv_cols, inv_P, proj_t))

        if not children:
            break
        children.sort(key=lambda x: x[0], reverse=True)
        beam = [(x[1], x[2], x[3], x[4]) for x in children[:beam_width]]
        p_pow = next_mod

    dt = time.time() - t_start
    return {
        "p": p,
        "max_k": max_k,
        "final_modulus": p_pow,
        "total_lll_calls": total_lll,
        "exact_d25": exact_d25,
        "best_d25": {k: v for k, v in best_d25.items() if k != "grid"} if best_d25 else None,
        "best_d25_grid": best_d25["grid"] if best_d25 else None,
        "best_by_q": {k: v for k, v in best_by_q.items() if k != "grid"} if best_by_q else None,
        "elapsed_sec": round(dt, 3),
    }


def main():
    alg = json.loads((ROOT / "r01/baseline/baseline_algebra.json").read_text())
    survey = json.loads((OUT_DIR / "prime_survey.json").read_text())
    lines_idx = [l["indices"] for l in alg["lines"]]
    perms = alg["g32"]["perms"]
    B8 = alg["skew_centrosymmetric"]["basis_8x25"]
    B8_np = np.array(B8, dtype=np.int64)
    M6 = [q["matrix"] for q in alg["skew_centrosymmetric"]["quadratic_forms_6"]]

    print("=== [1] Distinctness emergence mod p^k in V_skew ===", flush=True)
    em = check_distinct_emergence(survey, B8, B8_np, M6, perms)

    print("=== [2] Exhaustive 41-adic V_skew search mod 41^3 = 68,921 ===", flush=True)
    rec41 = next(r for r in survey["skew"] if r["p"] == 41)
    reps41 = g32_orbit_reps(rec41["sample_smooth_distinct25"], B8_np, 41, perms)
    ex41 = exhaustive_41adic_k3(reps41, B8, M6, lines_idx)
    print(f"    41^3 done in {ex41['elapsed_sec']}s: checked={ex41['branches_checked']}, min_d25_norm={ex41['min_d25_norm']}, exact_d25={ex41['exact_d25']}, best={ex41['best_d25_by_matches']}", flush=True)

    print("=== [3] Non-degenerate 25-distinct beam search on V_skew ===", flush=True)
    nondeg = []
    for p, max_k, bw in [(5, 10, 30), (7, 9, 25), (11, 8, 25), (13, 8, 25), (41, 7, 25)]:
        rec = next(r for r in survey["skew"] if r["p"] == p)
        seeds = rec["sample_smooth_distinct25"] if p == 41 else rec["sample_smooth"]
        reps = g32_orbit_reps(seeds, B8_np, p, perms)
        res = nondeg_beam_skew(p, reps, max_k, bw, B8, M6, lines_idx)
        nondeg.append({k: v for k, v in res.items() if k != "best_d25_grid"})
        bd = res["best_d25"]
        bq = res["best_by_q"]
        print(f"    [NONDEG p={p:2d}] k={max_k} lll={res['total_lll_calls']} time={res['elapsed_sec']}s | exact_d25={res['exact_d25']} | best_matches={bd['total_matches'] if bd else None}/24 (norm={bd['norm'] if bd else None}, max_q={bd['max_q_res'] if bd else None}) | min_q_res={bq['max_q_res'] if bq else None}", flush=True)
        if bd and bd["total_matches"] >= 22:
            cand_path = OUT_DIR / f"cand_nondeg_p{p}.json"
            g5 = [res["best_d25_grid"][r * 5 : (r + 1) * 5] for r in range(5)]
            cand_path.write_text(json.dumps(g5) + "\n")
            proc = subprocess.run(["python3", str(ROOT / "verify.py"), "--lift", "--print-lifted", str(cand_path)], capture_output=True, text=True)
            print("    verify.py:", proc.stdout.strip(), flush=True)

    out = {
        "distinct_emergence": em,
        "exhaustive_41adic_k3": {k: v for k, v in ex41.items() if k != "best_d25_grid"},
        "nondeg_beam_skew": nondeg,
    }
    (OUT_DIR / "nondeg_41adic_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'nondeg_41adic_results.json'}", flush=True)


if __name__ == "__main__":
    main()
