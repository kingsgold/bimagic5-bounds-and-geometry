#!/usr/bin/env python3
"""
Final Track B experiments:
1. Non-degenerate beam search on V_skew for p in {11, 13, 17, 23, 29, 31, 37} (fixing d_mod threshold to next_mod >= 1000).
2. Non-degenerate beam search on 14D V_0 for p in {3, 5, 7, 11, 13, 41} (filtering out degenerate attractors).
3. Multi-prime CRT over 25-distinct-emerging branches from p in {17^2, 23^2, 29^2, 31^2, 37^2, 41^2}.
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
    crt_combine,
)
from hensel_beam_lll import g32_orbit_reps, score_lattice_vectors


def nondeg_beam(
    p: int,
    seeds: list[list[int]],
    max_k: int,
    beam_width: int,
    n_branch_samples: int | None,
    B: list[list[int]],
    Ms: list[list[list[int]]],
    lines_idx: list[list[int]],
    rng: random.Random,
) -> dict:
    t_start = time.time()
    d = len(B)
    beam = []
    for t0_raw in seeds:
        t0 = [x % p for x in t0_raw]
        J = jacobian_mod_p(Ms, t0, p)
        try:
            piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, p)
        except AssertionError:
            continue
        proj_t = projective_tangent_basis(t0, null_vecs, p)
        beam.append((t0, piv_cols, inv_P, proj_t))

    n_proj_t = len(beam[0][3])
    best_d25 = None
    best_by_q = None
    exact_d25 = 0
    total_lll = 0
    p_pow = p
    final_d25_branches = []

    for step in range(1, max_k):
        next_mod = p_pow * p
        children = []
        for t, piv_cols, inv_P, proj_t in beam:
            if n_branch_samples is None:
                alpha_list = [[a] for a in range(p)]
            else:
                alpha_list = [[0] * n_proj_t]
                while len(alpha_list) < n_branch_samples:
                    alpha_list.append([rng.randrange(p) for _ in range(n_proj_t)])

            for alphas in alpha_list:
                t_nxt = hensel_step(t, p, p_pow, Ms, piv_cols, inv_P, proj_t, alphas)
                G_mod = [sum(t_nxt[i] * B[i][c] for i in range(d)) % next_mod for c in range(25)]
                d_mod = len(set(G_mod))
                if next_mod >= 1000 and d_mod < 22:
                    continue

                lat = build_projective_lattice(t_nxt, next_mod)
                red = lll_int_exact(lat)
                total_lll += 1
                info = score_lattice_vectors(red, B, Ms, lines_idx)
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

                if bd is not None:
                    rank_key = (1, d_mod, -bd["norm"], bd["total_matches"], -bd["max_q_res"])
                else:
                    rank_key = (0, d_mod, -info["min_norm"], info["best_any"]["total_matches"], 0)
                children.append((rank_key, t_nxt, piv_cols, inv_P, proj_t, d_mod))

        if not children:
            break
        children.sort(key=lambda x: x[0], reverse=True)
        beam = [(x[1], x[2], x[3], x[4]) for x in children[:beam_width]]
        if step + 1 == 2:
            final_d25_branches = [(x[1], next_mod) for x in children if x[5] == 25][:10]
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
        "d25_k2_branches": final_d25_branches,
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

    rng = random.Random(20261213)
    out = {"skew_medium_primes_nondeg": [], "v0_nondeg_beam": [], "crt_d25_skew": []}

    print("=== [1] Non-degenerate beam search on V_skew for p in {11, 13, 17, 23, 29, 31, 37} ===", flush=True)
    d25_k2_pool = {}
    for p, max_k, bw in [(11, 8, 20), (17, 7, 20), (23, 7, 20), (29, 7, 16), (31, 7, 16), (37, 7, 16)]:
        rec = next(r for r in survey["skew"] if r["p"] == p)
        reps = g32_orbit_reps(rec["sample_smooth"], B8_np, p, perms)[:6]
        res = nondeg_beam(p, reps, max_k, bw, None, B8, M6, lines_idx, rng)
        d25_k2_pool[p] = res.pop("d25_k2_branches")
        grid = res.pop("best_d25_grid")
        out["skew_medium_primes_nondeg"].append(res)
        bd = res["best_d25"]
        print(f"    [SKEW nondeg p={p:2d}] k={max_k} (M={res['final_modulus']:.2e}) lll={res['total_lll_calls']} time={res['elapsed_sec']}s | d25_k2={len(d25_k2_pool[p])} | exact_d25={res['exact_d25']} | best_matches={bd['total_matches'] if bd else None}/24 (norm={bd['norm'] if bd else None}, max_q={bd['max_q_res'] if bd else None})", flush=True)
        if bd and bd["total_matches"] >= 22:
            cand_path = OUT_DIR / f"cand_skew_nondeg_p{p}.json"
            cand_path.write_text(json.dumps([grid[r*5:(r+1)*5] for r in range(5)]) + "\n")
            proc = subprocess.run(["python3", str(ROOT / "verify.py"), "--lift", "--print-lifted", str(cand_path)], capture_output=True, text=True)
            print("    verify.py:", proc.stdout.strip(), flush=True)

    # Also grab 41^2 d25 branches from p=41
    rec41 = next(r for r in survey["skew"] if r["p"] == 41)
    reps41 = g32_orbit_reps(rec41["sample_smooth_distinct25"], B8_np, 41, perms)
    d25_k2_pool[41] = []
    for t0 in reps41[:2]:
        J = jacobian_mod_p(M6, t0, 41)
        piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, 41)
        proj_t = projective_tangent_basis(t0, null_vecs, 41)
        for a in range(5):
            d25_k2_pool[41].append((hensel_step(t0, 41, 41, M6, piv_cols, inv_P, proj_t, [a]), 41**2))

    print("=== [2] Multi-prime CRT of 25-distinct mod p^2 branches (17^2 * 23^2 * 29^2 * 31^2 * 37^2 * 41^2) ===", flush=True)
    t_s = time.time()
    best_crt = None
    crt_tested = 0
    primes_crt = [p for p in [17, 23, 29, 31, 37, 41] if d25_k2_pool.get(p)]
    for _ in range(100):
        chosen = [rng.choice(d25_k2_pool[p]) for p in primes_crt]
        t_c, M_c = crt_combine(chosen)
        lat = build_projective_lattice(t_c, M_c)
        red = lll_int_exact(lat)
        crt_tested += 1
        info = score_lattice_vectors(red, B8, M6, lines_idx)
        bd = info["best_d25"]
        if bd is not None:
            if best_crt is None or (bd["total_matches"], -bd["max_q_res"], -bd["norm"]) > (
                best_crt["total_matches"], -best_crt["max_q_res"], -best_crt["norm"]
            ):
                best_crt = bd
    dt = time.time() - t_s
    print(f"    CRT tested={crt_tested} in {dt:.2f}s (primes={primes_crt}, M={math.prod(p*p for p in primes_crt):.2e}) | best_d25={ {k:v for k,v in best_crt.items() if k!='grid'} if best_crt else None }", flush=True)
    if best_crt:
        out["crt_d25_skew"].append({"primes": primes_crt, "modulus": math.prod(p*p for p in primes_crt), "tested": crt_tested, "elapsed_sec": round(dt, 3), "best_d25": {k: v for k, v in best_crt.items() if k != "grid"}})

    print("=== [3] Non-degenerate 14D V_0 beam search ===", flush=True)
    v0_seeds_by_p = {}
    f3 = next(r for r in survey["full_v0_exact"] if r["p"] == 3)
    v0_seeds_by_p[3] = f3["sample_points"][:8]
    if (OUT_DIR / "v0_general_seeds.json").exists():
        for rec in json.loads((OUT_DIR / "v0_general_seeds.json").read_text())["seeds"]:
            if rec["rk"] == 10:
                v0_seeds_by_p.setdefault(rec["p"], []).append(rec["t_full_z"])
    T_Z = np.rint(np.linalg.lstsq(B14_np.T.astype(float), B8_np.T.astype(float), rcond=None)[0]).T.astype(np.int64)
    for s in rec41["sample_smooth_distinct25"][:8]:
        v0_seeds_by_p.setdefault(41, []).append(((np.array(s, dtype=np.int64) @ T_Z) % 41).tolist())

    for p, max_k, bw, n_br in [(3, 12, 10, 9), (5, 10, 10, 10), (7, 8, 10, 10), (11, 7, 10, 10), (13, 7, 10, 10), (41, 7, 8, 12)]:
        seeds = v0_seeds_by_p.get(p, [])[:6]
        if not seeds:
            continue
        res = nondeg_beam(p, seeds, max_k, bw, n_br, B14_Z, M10_Z, lines_idx, rng)
        res.pop("d25_k2_branches")
        grid = res.pop("best_d25_grid")
        out["v0_nondeg_beam"].append(res)
        bd = res["best_d25"]
        print(f"    [V0 nondeg p={p:2d}] k={max_k} (M={res['final_modulus']:.2e}) lll={res['total_lll_calls']} time={res['elapsed_sec']}s | exact_d25={res['exact_d25']} | best_matches={bd['total_matches'] if bd else None}/24 (norm={bd['norm'] if bd else None}, max_q={bd['max_q_res'] if bd else None})", flush=True)
        if bd and bd["total_matches"] >= 22:
            cand_path = OUT_DIR / f"cand_v0_nondeg_p{p}.json"
            cand_path.write_text(json.dumps([grid[r*5:(r+1)*5] for r in range(5)]) + "\n")
            proc = subprocess.run(["python3", str(ROOT / "verify.py"), "--lift", "--print-lifted", str(cand_path)], capture_output=True, text=True)
            print("    verify.py:", proc.stdout.strip(), flush=True)

    (OUT_DIR / "final_experiments.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'final_experiments.json'}", flush=True)


if __name__ == "__main__":
    main()
