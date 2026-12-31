#!/usr/bin/env python3
"""
Track B: LLL-Guided Beam Search Hensel Steering + Exhaustive Shallow p-adic Tree.
Uses exact de Weger integer LLL on projective congruence lattices.
"""

from __future__ import annotations

from collections import Counter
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


def g32_orbit_reps(seeds: list[list[int]], B: np.ndarray, p: int, perms: list[list[int]]) -> list[list[int]]:
    """Return one representative t per G32-projective orbit."""
    seen = set()
    reps = []

    def canon(g):
        nz = next((int(x) for x in g if x != 0), None)
        if nz is None:
            return None
        inv = pow(nz, -1, p)
        return tuple((int(x) * inv) % p for x in g)

    for t in seeds:
        G = (np.array(t, dtype=np.int64) @ B) % p
        cg = canon(G)
        if cg is None or cg in seen:
            continue
        reps.append(list(t))
        for perm in perms:
            gp = [G[perm[i]] for i in range(25)]
            seen.add(canon(gp))
    return reps


def score_lattice_vectors(
    red: list[list[int]],
    B: list[list[int]],
    Ms: list[list[list[int]]],
    lines_idx: list[list[int]],
) -> dict:
    """Inspect LLL-reduced basis vectors + small combos; return best stats and beam score."""
    d = len(B)
    cands = [row for row in red if any(x != 0 for x in row)]
    cands.sort(key=lambda r: sum(x * x for x in r))
    shortest = cands[0]
    min_norm_sq = sum(x * x for x in shortest)
    min_norm = math.isqrt(min_norm_sq)

    # Also test small combos of shortest 2
    if len(cands) >= 2:
        for c0 in (-1, 0, 1):
            for c1 in (-1, 0, 1):
                if c0 == 0 and c1 == 0:
                    continue
                if abs(c0) + abs(c1) > 1:
                    cands.append([c0 * cands[0][i] + c1 * cands[1][i] for i in range(d)])

    exact_zeros_all = 0
    exact_zeros_d25 = 0
    best_d25 = None
    best_any = None

    for v in cands:
        if all(x == 0 for x in v):
            continue
        qs = eval_q_forms(Ms, v)
        is_zero = all(q == 0 for q in qs)
        ev = evaluate_grid_exact(v, B, lines_idx)
        nrm = math.isqrt(sum(x * x for x in v))
        max_q = max(abs(q) for q in qs)
        rec = {
            "t": v,
            "grid": ev["grid"],
            "distinct": ev["distinct"],
            "s1_matches": ev["s1_matches"],
            "s2_matches": ev["s2_matches"],
            "total_matches": ev["total_matches"],
            "norm": nrm,
            "max_abs": ev["max_abs"],
            "max_q_res": max_q,
            "exact_zero": is_zero,
        }
        if is_zero:
            exact_zeros_all += 1
            if ev["distinct"] == 25:
                exact_zeros_d25 += 1
        if ev["distinct"] == 25:
            if best_d25 is None or (rec["total_matches"], -rec["max_q_res"], -rec["norm"]) > (
                best_d25["total_matches"], -best_d25["max_q_res"], -best_d25["norm"]
            ):
                best_d25 = rec
        if best_any is None or (rec["total_matches"], rec["distinct"], -rec["norm"]) > (
            best_any["total_matches"], best_any["distinct"], -best_any["norm"]
        ):
            best_any = rec

    return {
        "min_norm": min_norm,
        "min_norm_sq": min_norm_sq,
        "exact_zeros_all": exact_zeros_all,
        "exact_zeros_d25": exact_zeros_d25,
        "best_d25": best_d25,
        "best_any": best_any,
    }


def beam_search_skew(
    p: int,
    reps: list[list[int]],
    max_k: int,
    beam_width: int,
    B8: list[list[int]],
    M6: list[list[list[int]]],
    lines_idx: list[list[int]],
) -> dict:
    """Run LLL-guided beam search on V_skew over F_p up to mod p^max_k."""
    t_start = time.time()
    # Initialize beam with orbit reps
    beam = []
    for t0 in reps:
        J = jacobian_mod_p(M6, t0, p)
        piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, p)
        proj_t = projective_tangent_basis(t0, null_vecs, p)
        beam.append((list(t0), piv_cols, inv_P, proj_t))

    best_d25_overall = None
    best_any_overall = None
    exact_d25_found = []
    exact_degenerate_examples = []
    seen_exact_deg = set()
    total_lll_calls = 0

    p_pow = p
    for step in range(1, max_k):
        next_mod = p_pow * p
        scored_children = []
        for t, piv_cols, inv_P, proj_t in beam:
            for a in range(p):
                t_nxt = hensel_step(t, p, p_pow, M6, piv_cols, inv_P, proj_t, [a])
                lat = build_projective_lattice(t_nxt, next_mod)
                red = lll_int_exact(lat)
                total_lll_calls += 1
                info = score_lattice_vectors(red, B8, M6, lines_idx)

                if info["best_d25"] is not None:
                    bd = info["best_d25"]
                    if best_d25_overall is None or (bd["total_matches"], -bd["max_q_res"], -bd["norm"]) > (
                        best_d25_overall["total_matches"], -best_d25_overall["max_q_res"], -best_d25_overall["norm"]
                    ):
                        best_d25_overall = {**bd, "depth": step + 1, "modulus": next_mod}
                    if bd["exact_zero"]:
                        exact_d25_found.append({**bd, "depth": step + 1})

                ba = info["best_any"]
                if best_any_overall is None or (ba["total_matches"], ba["distinct"], -ba["norm"]) > (
                    best_any_overall["total_matches"], best_any_overall["distinct"], -best_any_overall["norm"]
                ):
                    best_any_overall = {**ba, "depth": step + 1, "modulus": next_mod}

                if ba["exact_zero"] and len(exact_degenerate_examples) < 5:
                    key = tuple(ba["t"])
                    if key not in seen_exact_deg:
                        seen_exact_deg.add(key)
                        exact_degenerate_examples.append({
                            "t": ba["t"], "distinct": ba["distinct"], "norm": ba["norm"], "depth": step + 1
                        })

                # Beam ranking key: prefer smaller min_norm_sq (locks onto small-height integer vectors!),
                # breaking ties by best_d25 match count and best_any match count.
                d25_m = info["best_d25"]["total_matches"] if info["best_d25"] else 0
                # Check if 25-distinct mod next_mod!
                G_mod = [sum(t_nxt[i] * B8[i][c] for i in range(8)) % next_mod for c in range(25)]
                d_mod = len(set(G_mod))
                rank_key = (
                    -info["min_norm_sq"],
                    1 if d_mod == 25 else 0,
                    d25_m,
                    info["best_any"]["total_matches"],
                )
                scored_children.append((rank_key, t_nxt, piv_cols, inv_P, proj_t))

        scored_children.sort(key=lambda x: x[0], reverse=True)
        beam = [(x[1], x[2], x[3], x[4]) for x in scored_children[:beam_width]]
        p_pow = next_mod

    dt = time.time() - t_start
    return {
        "p": p,
        "orbits_started": len(reps),
        "max_k": max_k,
        "final_modulus": p**max_k,
        "beam_width": beam_width,
        "total_lll_calls": total_lll_calls,
        "elapsed_sec": round(dt, 3),
        "exact_d25_found": len(exact_d25_found),
        "exact_degenerate_examples": exact_degenerate_examples,
        "best_d25": {k: v for k, v in best_d25_overall.items() if k != "grid"} if best_d25_overall else None,
        "best_d25_grid": best_d25_overall["grid"] if best_d25_overall else None,
        "best_any": {k: v for k, v in best_any_overall.items() if k != "grid"} if best_any_overall else None,
    }


def exhaustive_3adic_skew(
    reps: list[list[int]],
    max_k: int,
    B8: list[list[int]],
    M6: list[list[list[int]]],
    lines_idx: list[list[int]],
) -> dict:
    """
    Exhaustively enumerate ALL smooth 3-adic branches of V_skew up to mod 3^max_k,
    running exact LLL at max_k (3^7 = 2187 lattices for max_k=8!).
    """
    t_start = time.time()
    frontier = []
    for t0 in reps:
        J = jacobian_mod_p(M6, t0, 3)
        piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, 3)
        proj_t = projective_tangent_basis(t0, null_vecs, 3)
        frontier.append((list(t0), piv_cols, inv_P, proj_t))

    p_pow = 3
    for step in range(1, max_k):
        nxt = []
        for t, piv_cols, inv_P, proj_t in frontier:
            for a in range(3):
                t_nxt = hensel_step(t, 3, p_pow, M6, piv_cols, inv_P, proj_t, [a])
                nxt.append((t_nxt, piv_cols, inv_P, proj_t))
        frontier = nxt
        p_pow *= 3

    mod = 3**max_k
    best_d25 = None
    best_any = None
    min_norm_seen = 10**100
    exact_deg = []
    seen_deg = set()
    exact_d25_count = 0

    for t, _, _, _ in frontier:
        lat = build_projective_lattice(t, mod)
        red = lll_int_exact(lat)
        info = score_lattice_vectors(red, B8, M6, lines_idx)
        if info["min_norm"] < min_norm_seen:
            min_norm_seen = info["min_norm"]
        if info["best_d25"] is not None:
            bd = info["best_d25"]
            if best_d25 is None or (bd["total_matches"], -bd["max_q_res"], -bd["norm"]) > (
                best_d25["total_matches"], -best_d25["max_q_res"], -best_d25["norm"]
            ):
                best_d25 = bd
            if bd["exact_zero"]:
                exact_d25_count += 1
        ba = info["best_any"]
        if best_any is None or (ba["total_matches"], ba["distinct"], -ba["norm"]) > (
            best_any["total_matches"], best_any["distinct"], -best_any["norm"]
        ):
            best_any = ba
        if ba["exact_zero"] and len(exact_deg) < 10:
            key = tuple(ba["t"])
            if key not in seen_deg:
                seen_deg.add(key)
                exact_deg.append({"t": ba["t"], "distinct": ba["distinct"], "norm": ba["norm"]})

    dt = time.time() - t_start
    return {
        "max_k": max_k,
        "modulus": mod,
        "branches_enumerated": len(frontier),
        "min_norm_across_all_branches": min_norm_seen,
        "exact_d25_count": exact_d25_count,
        "exact_degenerate_found": exact_deg,
        "best_d25": {k: v for k, v in best_d25.items() if k != "grid"} if best_d25 else None,
        "best_any": {k: v for k, v in best_any.items() if k != "grid"} if best_any else None,
        "elapsed_sec": round(dt, 3),
    }


def beam_search_v0(
    p: int,
    seeds: list[list[int]],
    max_k: int,
    beam_width: int,
    n_branch_samples: int,
    B14_Z: list[list[int]],
    M10_Z: list[list[list[int]]],
    lines_idx: list[list[int]],
    rng: random.Random,
) -> dict:
    """Run LLL-guided beam search on 14D V0 over F_p (3D projective tangent steering)."""
    t_start = time.time()
    beam = []
    for t0_raw in seeds[:8]:
        t0 = [x % p for x in t0_raw]
        J = jacobian_mod_p(M10_Z, t0, p)
        try:
            piv_cols, inv_P, null_vecs = solve_linear_system_mod_p(J, p)
        except AssertionError:
            continue
        proj_t = projective_tangent_basis(t0, null_vecs, p)
        beam.append((t0, piv_cols, inv_P, proj_t))

    best_d25 = None
    best_any = None
    exact_d25_count = 0
    exact_deg = []
    seen_deg = set()
    total_lll = 0

    p_pow = p
    for step in range(1, max_k):
        next_mod = p_pow * p
        children = []
        for t, piv_cols, inv_P, proj_t in beam:
            # Sample n_branch_samples tangent steering vectors in F_p^3 (always include 0)
            trials = [[0, 0, 0]]
            while len(trials) < n_branch_samples:
                trials.append([rng.randrange(p) for _ in range(3)])
            for alphas in trials:
                t_nxt = hensel_step(t, p, p_pow, M10_Z, piv_cols, inv_P, proj_t, alphas)
                lat = build_projective_lattice(t_nxt, next_mod)
                red = lll_int_exact(lat)
                total_lll += 1
                info = score_lattice_vectors(red, B14_Z, M10_Z, lines_idx)

                if info["best_d25"] is not None:
                    bd = info["best_d25"]
                    if best_d25 is None or (bd["total_matches"], -bd["max_q_res"], -bd["norm"]) > (
                        best_d25["total_matches"], -best_d25["max_q_res"], -best_d25["norm"]
                    ):
                        best_d25 = {**bd, "depth": step + 1, "modulus": next_mod}
                    if bd["exact_zero"]:
                        exact_d25_count += 1
                ba = info["best_any"]
                if best_any is None or (ba["total_matches"], ba["distinct"], -ba["norm"]) > (
                    best_any["total_matches"], best_any["distinct"], -best_any["norm"]
                ):
                    best_any = {**ba, "depth": step + 1, "modulus": next_mod}
                if ba["exact_zero"] and len(exact_deg) < 5:
                    key = tuple(ba["t"])
                    if key not in seen_deg:
                        seen_deg.add(key)
                        exact_deg.append({"t": ba["t"], "distinct": ba["distinct"], "norm": ba["norm"], "depth": step + 1})

                d25_m = info["best_d25"]["total_matches"] if info["best_d25"] else 0
                rank_key = (-info["min_norm_sq"], d25_m, info["best_any"]["total_matches"])
                children.append((rank_key, t_nxt, piv_cols, inv_P, proj_t))

        children.sort(key=lambda x: x[0], reverse=True)
        beam = [(x[1], x[2], x[3], x[4]) for x in children[:beam_width]]
        p_pow = next_mod

    dt = time.time() - t_start
    return {
        "p": p,
        "max_k": max_k,
        "final_modulus": p**max_k,
        "beam_width": beam_width,
        "total_lll_calls": total_lll,
        "elapsed_sec": round(dt, 3),
        "exact_d25_found": exact_d25_count,
        "exact_degenerate_examples": exact_deg,
        "best_d25": {k: v for k, v in best_d25.items() if k != "grid"} if best_d25 else None,
        "best_d25_grid": best_d25["grid"] if best_d25 else None,
        "best_any": {k: v for k, v in best_any.items() if k != "grid"} if best_any else None,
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

    out = {"exhaustive_3adic_skew": None, "beam_skew": [], "beam_v0": []}

    # 1. Exhaustive 3-adic V_skew tree up to 3^8 = 6561 (all 2187 branches of the 1 orbit!)
    rec3 = next(r for r in survey["skew"] if r["p"] == 3)
    reps3 = g32_orbit_reps(rec3["sample_smooth"], B8_np, 3, perms)
    print(f"=== [1] Exhaustive 3-adic V_skew tree ({len(reps3)} G32 orbit, depth k=8 -> 3^8=6561) ===", flush=True)
    ex3 = exhaustive_3adic_skew(reps3, 8, B8, M6, lines_idx)
    out["exhaustive_3adic_skew"] = ex3
    print(f"    Done in {ex3['elapsed_sec']}s: branches={ex3['branches_enumerated']}, min_norm={ex3['min_norm_across_all_branches']}, exact_d25={ex3['exact_d25_count']}, exact_deg={len(ex3['exact_degenerate_found'])}, best_d25={ex3['best_d25']}", flush=True)

    # 2. LLL-guided beam search on V_skew for p in {3, 5, 7, 11, 13, 41}
    print("=== [2] LLL-guided beam search on V_skew ===", flush=True)
    configs_skew = [
        (3, 14, 30),
        (5, 10, 30),
        (7, 9, 25),
        (11, 8, 20),
        (13, 8, 20),
        (41, 7, 16),
    ]
    for p, max_k, bw in configs_skew:
        rec = next(r for r in survey["skew"] if r["p"] == p)
        seeds = rec["sample_smooth_distinct25"] if p == 41 else rec["sample_smooth"]
        reps = g32_orbit_reps(seeds, B8_np, p, perms)
        res = beam_search_skew(p, reps, max_k, bw, B8, M6, lines_idx)
        out["beam_skew"].append({k: v for k, v in res.items() if k != "best_d25_grid"})
        bd = res["best_d25"]
        bd_str = f"matches={bd['total_matches']}/24 norm={bd['norm']} max_q={bd['max_q_res']}" if bd else "none"
        print(f"    [SKEW beam p={p}] k={max_k} (M={p**max_k:.2e}) lll={res['total_lll_calls']} time={res['elapsed_sec']}s | exact_d25={res['exact_d25_found']} exact_deg={len(res['exact_degenerate_examples'])} best_d25=({bd_str})", flush=True)
        if bd and bd["total_matches"] >= 22:
            cand_path = OUT_DIR / f"cand_skew_p{p}.json"
            g5 = [res["best_d25_grid"][r * 5 : (r + 1) * 5] for r in range(5)]
            cand_path.write_text(json.dumps(g5) + "\n")
            proc = subprocess.run(["python3", str(ROOT / "verify.py"), "--lift", "--print-lifted", str(cand_path)], capture_output=True, text=True)
            print("    verify.py:", proc.stdout.strip(), flush=True)

    # 3. LLL-guided beam search on 14D V_0
    print("=== [3] LLL-guided beam search on 14D V_0 ===", flush=True)
    rng = random.Random(20261212)
    v0_seeds_by_p = {}
    f3 = next(r for r in survey["full_v0_exact"] if r["p"] == 3)
    v0_seeds_by_p[3] = f3["sample_points"]
    if (OUT_DIR / "v0_general_seeds.json").exists():
        for rec in json.loads((OUT_DIR / "v0_general_seeds.json").read_text())["seeds"]:
            if rec["rk"] == 10:
                v0_seeds_by_p.setdefault(rec["p"], []).append(rec["t_full_z"])
    # Also embed p=41 25-distinct skew seeds into 14D
    T_Z = np.rint(np.linalg.lstsq(B14_np.T.astype(float), B8_np.T.astype(float), rcond=None)[0]).T.astype(np.int64)
    rec41 = next(r for r in survey["skew"] if r["p"] == 41)
    for s in rec41["sample_smooth_distinct25"][:10]:
        v0_seeds_by_p.setdefault(41, []).append(((np.array(s, dtype=np.int64) @ T_Z) % 41).tolist())

    for p, max_k, bw, n_br in [(3, 14, 12, 9), (5, 10, 12, 10), (7, 9, 10, 10), (41, 7, 8, 12)]:
        seeds = v0_seeds_by_p.get(p, [])
        if not seeds:
            continue
        res = beam_search_v0(p, seeds, max_k, bw, n_br, B14_Z, M10_Z, lines_idx, rng)
        out["beam_v0"].append({k: v for k, v in res.items() if k != "best_d25_grid"})
        bd = res["best_d25"]
        bd_str = f"matches={bd['total_matches']}/24 norm={bd['norm']} max_q={bd['max_q_res']}" if bd else "none"
        print(f"    [V0 beam p={p}] k={max_k} (M={p**max_k:.2e}) lll={res['total_lll_calls']} time={res['elapsed_sec']}s | exact_d25={res['exact_d25_found']} exact_deg={len(res['exact_degenerate_examples'])} best_d25=({bd_str})", flush=True)
        if bd and bd["total_matches"] >= 22:
            cand_path = OUT_DIR / f"cand_v0_p{p}.json"
            g5 = [res["best_d25_grid"][r * 5 : (r + 1) * 5] for r in range(5)]
            cand_path.write_text(json.dumps(g5) + "\n")
            proc = subprocess.run(["python3", str(ROOT / "verify.py"), "--lift", "--print-lifted", str(cand_path)], capture_output=True, text=True)
            print("    verify.py:", proc.stdout.strip(), flush=True)

    (OUT_DIR / "beam_lll_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved {OUT_DIR / 'beam_lll_results.json'}", flush=True)


if __name__ == "__main__":
    main()
