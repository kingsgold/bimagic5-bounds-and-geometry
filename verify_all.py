#!/usr/bin/env python3
"""Self-contained cold verifier and destructive negative-control harness for bimagic5 v1.0.0."""

from __future__ import annotations

import argparse
from decimal import Decimal, getcontext
from fractions import Fraction
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import verify  # noqa: E402


def _line_specs() -> list[tuple[str, list[int]]]:
    lines: list[tuple[str, list[int]]] = []
    for r in range(5):
        lines.append((f"R{r}", [5 * r + c for c in range(5)]))
    for c in range(5):
        lines.append((f"C{c}", [5 * r + c for r in range(5)]))
    lines.append(("D0", [5 * i + i for i in range(5)]))
    lines.append(("D1", [5 * i + (4 - i) for i in range(5)]))
    return lines


def _hnf_rows(mat: list[list[int]]) -> list[list[int]]:
    if not mat:
        return []
    m, n = len(mat), len(mat[0])
    A = [row[:] for row in mat]
    r = 0
    for c in range(n):
        while True:
            nz = [(abs(A[i][c]), i) for i in range(r, m) if A[i][c] != 0]
            if not nz:
                break
            nz.sort()
            piv = nz[0][1]
            A[r], A[piv] = A[piv], A[r]
            if A[r][c] < 0:
                A[r] = [-x for x in A[r]]
            changed = False
            for i in range(r + 1, m):
                if A[i][c] != 0:
                    q = A[i][c] // A[r][c]
                    if q != 0:
                        A[i] = [A[i][j] - q * A[r][j] for j in range(n)]
                    if A[i][c] != 0:
                        changed = True
            if not changed:
                break
        if A[r][c] != 0:
            for i in range(r):
                if A[i][c] != 0:
                    q = A[i][c] // A[r][c]
                    A[i] = [A[i][j] - q * A[r][j] for j in range(n)]
            r += 1
            if r == m:
                break
    return [row for row in A if any(x != 0 for x in row)]


def _lll_reduce(basis: list[list[int]], delta_num: int = 3, delta_den: int = 4) -> list[list[int]]:
    d = len(basis)
    if d <= 1:
        return [b[:] for b in basis]
    B = [b[:] for b in basis]
    n = len(B[0])

    def compute_gso():
        ortho = [[Fraction(x) for x in b] for b in B]
        mu = [[Fraction(0)] * d for _ in range(d)]
        norm2 = [Fraction(0)] * d
        for i in range(d):
            for j in range(i):
                if norm2[j] != 0:
                    mu[i][j] = sum(ortho[i][k] * ortho[j][k] for k in range(n)) / norm2[j]
                    for k in range(n):
                        ortho[i][k] -= mu[i][j] * ortho[j][k]
            norm2[i] = sum(x * x for x in ortho[i])
        return mu, norm2

    mu, norm2 = compute_gso()
    k = 1
    while k < d:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                num, den = mu[k][j].numerator, mu[k][j].denominator
                q = (2 * num + den) // (2 * den) if num >= 0 else -((-2 * num + den) // (2 * den))
                if q != 0:
                    B[k] = [B[k][c] - q * B[j][c] for c in range(n)]
                    mu, norm2 = compute_gso()
        if norm2[k] >= (Fraction(delta_num, delta_den) - mu[k][k - 1] ** 2) * norm2[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, norm2 = compute_gso()
            k = max(k - 1, 1)
    return B


def _saturated_integer_kernel(eqs: list[list[int]], n: int) -> list[list[int]]:
    m = len(eqs)
    aug = [[eqs[j][i] for j in range(m)] + [1 if k == i else 0 for k in range(n)] for i in range(n)]
    r = 0
    for c in range(m):
        while True:
            nz = [(abs(aug[i][c]), i) for i in range(r, n) if aug[i][c] != 0]
            if not nz:
                break
            nz.sort()
            piv = nz[0][1]
            aug[r], aug[piv] = aug[piv], aug[r]
            if aug[r][c] < 0:
                aug[r] = [-x for x in aug[r]]
            changed = False
            for i in range(r + 1, n):
                if aug[i][c] != 0:
                    q = aug[i][c] // aug[r][c]
                    if q != 0:
                        aug[i] = [aug[i][j] - q * aug[r][j] for j in range(m + n)]
                    if aug[i][c] != 0:
                        changed = True
            if not changed:
                break
        if aug[r][c] != 0:
            r += 1
            if r == n:
                break
    basis = [row[m:] for row in aug if all(x == 0 for x in row[:m])]
    return _lll_reduce(_hnf_rows(basis))


def _solve_linear_dec(A_in: list[list[Decimal]], b_in: list[Decimal]) -> list[Decimal]:
    n = len(b_in)
    A = [row[:] + [b_in[i]] for i, row in enumerate(A_in)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        if abs(A[piv][c]) == 0:
            raise ZeroDivisionError("Singular Jacobian in Decimal Newton")
        A[c], A[piv] = A[piv], A[c]
        inv = Decimal(1) / A[c][c]
        for j in range(c, n + 1):
            A[c][j] *= inv
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                for j in range(c, n + 1):
                    A[r][j] -= f * A[c][j]
    return [A[i][n] for i in range(n)]


def _eval_f11_j11_dec(
    u: list[Decimal], B_dec: list[list[Decimal]], line_indices: list[list[int]]
) -> tuple[list[Decimal], list[list[Decimal]], list[Decimal], list[list[Decimal]], Decimal]:
    Xf = [sum(u[a] * B_dec[a][t] for a in range(14)) for t in range(25)]
    Xm = [Xf[r * 5 : (r + 1) * 5] for r in range(5)]
    s_r0 = sum(Xf[t] * Xf[t] for t in line_indices[0])
    d01 = sum(Xm[r][0] * Xm[r][1] for r in range(5))
    F: list[Decimal] = []
    J: list[list[Decimal]] = []
    two = Decimal(2)
    for li in (10, 11):
        s_li = sum(Xf[t] * Xf[t] for t in line_indices[li])
        F.append(s_li - s_r0)
        row = []
        for a in range(14):
            dv = sum(Xf[t] * B_dec[a][t] for t in line_indices[li]) - sum(
                Xf[t] * B_dec[a][t] for t in line_indices[0]
            )
            row.append(two * dv)
        J.append(row)
    for i in range(5):
        for j in range(i + 1, 5):
            if i == 0 and j == 1:
                continue
            dij = sum(Xm[r][i] * Xm[r][j] for r in range(5))
            F.append(dij - d01)
            row = []
            for a in range(14):
                dc = sum(
                    Xm[r][i] * B_dec[a][r * 5 + j]
                    + B_dec[a][r * 5 + i] * Xm[r][j]
                    - Xm[r][0] * B_dec[a][r * 5 + 1]
                    - B_dec[a][r * 5 + 0] * Xm[r][1]
                    for r in range(5)
                )
                row.append(dc)
            J.append(row)
    return F, J, Xf, Xm, -d01


def _build_b14_dec() -> tuple[list[list[Decimal]], list[list[int]]]:
    lines = _line_specs()
    line_indices = [idxs for _, idxs in lines]
    line_eqs = [[1 if j in idxs else 0 for j in range(25)] for idxs in line_indices]
    B14 = _saturated_integer_kernel(line_eqs, 25)
    assert len(B14) == 14
    B_dec = [[Decimal(int(B14[a][k])) for k in range(25)] for a in range(14)]
    return B_dec, line_indices


def check_a_verify_py() -> dict:
    cp = subprocess.run(
        [sys.executable, "-B", str(ROOT / "verify.py"), "--self-test"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if cp.returncode != 0 or "SELF_TEST_PASS" not in cp.stdout:
        raise AssertionError(f"verify.py --self-test failed: rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
    out = cp.stdout.strip()
    print(f"[a] verify.py --self-test: {out}")
    return {"rc": cp.returncode, "output": out}


def check_b_manifest_and_claims() -> dict:
    cp = subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools" / "verify_manifest.py"), "--verify"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if cp.returncode != 0 or "MANIFEST_VERIFY_PASS" not in cp.stdout:
        raise AssertionError(f"manifest verify failed: rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")

    manifest = json.loads((ROOT / "release_manifest_v1.0.0.json").read_text(encoding="utf-8"))
    assert manifest["tracked_file_count"] == 45
    assert len(manifest["tracked_files"]) == 45

    audit_r13 = json.loads((ROOT / "r13/lead_audit/audit_r13.json").read_text(encoding="utf-8"))
    assert audit_r13["all_passed"] is True

    cr = manifest["certified_results_v1_0_0"]
    assert cr["bounty_solved"] is False
    assert cr["global_impossibility_proved"] is False

    r13_tb = json.loads((ROOT / "r13/track_b/unified_r13.json").read_text(encoding="utf-8"))["unified_24_24_bound"]
    assert r13_tb["s2_centered_min"] == 375000.8
    assert r13_tb["forbidden_box_max"] == 560
    assert r13_tb["min_max_entry"] == 561

    r13_td_full = json.loads((ROOT / "r13/track_d/frontier_r13.json").read_text(encoding="utf-8"))
    r13_td = r13_td_full["certified_bounds"]
    assert r13_td["min_S2_lower_bound"] == 582302
    assert r13_td["excluded_symmetric_box_M"] == 347
    assert r13_td["min_max_abs_entry"] == 348
    assert r13_td_full["sweep_summary"]["total_skels"] == 5132459266
    assert r13_td_full["sweep_summary"]["total_solutions"] == 0

    r08_23 = json.loads((ROOT / "r08/track_c/hunt_23_unified.json").read_text(encoding="utf-8"))["unified_23_24_bound"]
    assert r08_23["impossible_positive_range"] == [1, 167]
    assert r08_23["unconditional_min_S2_centered"] == 30202

    r13_23 = json.loads((ROOT / "r13/track_c/hunt_23_s5_62k.json").read_text(encoding="utf-8"))["sweep_54002_62000"]
    assert r13_23["updated_s5_23_24_lower_bound"] == 62002
    assert r13_23["tot_t1_orbits"] == 0 and r13_23["tot_t2_orbits"] == 0 and r13_23["tot_24_orbits"] == 0

    r13_c = json.loads((ROOT / "r13/track_c/climb_v9_summary.json").read_text(encoding="utf-8"))["sweep_210002_245000"]
    assert r13_c["updated_v0_dist16_lower_bound"] == 245002
    assert r13_c["total_skels"] == 9062155558
    assert r13_c["total_sols"] == 0

    r13_t = json.loads((ROOT / "r13/track_c/top10_16M_32M.json").read_text(encoding="utf-8"))["exhaustive_top10_sweep"]
    assert r13_t["targets_tested"] == 10
    assert r13_t["total_skels"] == 5809051894
    assert r13_t["total_solutions"] == 0

    r05_deg = json.loads((ROOT / "r05/track_d/v5_p4_degree_results.json").read_text(encoding="utf-8"))
    assert r05_deg["deg_V5"] == 1024
    assert r05_deg["num_latin_P3s"] == 8
    assert r05_deg["num_U_pi_3folds"] == 2
    assert r05_deg["deg_V_nondeg"] == 956

    r06_geo = json.loads((ROOT / "r06/track_d/vnondeg_geometry_results.json").read_text(encoding="utf-8"))
    for entry in r06_geo["field_audits"]:
        assert entry["c1024_p_a"] == 4097
        assert entry["c30_hilbert"]["p_a"] == 41
        assert entry["c956_deduced_p_a"] == 3639
        assert entry["c956_geometric_genus_upper_bound"] == 3627

    r07_a = json.loads((ROOT / "r07/track_a/results.json").read_text(encoding="utf-8"))
    r08_a = json.loads((ROOT / "r08/track_a/inv4_68_summary.json").read_text(encoding="utf-8"))["exhaustive_H6_search"]
    r09_a = json.loads((ROOT / "r09/track_a/inv5_analyzed.json").read_text(encoding="utf-8"))
    r10_a = json.loads((ROOT / "r10/track_a/inv5_H6_summary.json").read_text(encoding="utf-8"))
    assert r07_a["all_three_splits_combined_Q_hits"] == 7648
    assert r07_a["all_three_splits_strictly_outside_latin_union_Upi"] == 0
    assert r08_a["exact_Q_hits"] == 6148
    assert r08_a["strictly_outside_latin_union_Upi"] == 0
    assert r09_a["closed_form_stats"]["exact_Q_hits"] == 15557
    assert r09_a["strictly_outside_latin_union_Upi"] == 0
    assert r10_a["closed_form_stats"]["exact_Q_hits"] == 11546
    assert r10_a["strictly_outside_latin_union_Upi"] == 0
    assert 7648 + 6148 + 15557 + 11546 == 40899

    r10_p5 = json.loads((ROOT / "r10/track_a/p5_mod25_complete_proof.json").read_text(encoding="utf-8"))["closure_verdict"]
    assert r10_p5["unclosed_nonsingular_orbits"] == 0
    assert r10_p5["unclosed_out_of_latin_upi_k4_orbits_after_k5"] == 0
    assert r10_p5["counterexample_found"] is False

    r10_n5 = json.loads((ROOT / "r10/track_a/normal_subvariety.json").read_text(encoding="utf-8"))["primes"]
    for p_str in ("1000003", "1000033"):
        assert r10_n5[p_str]["V_sym_cap_V5"]["degree"] == 20
        assert r10_n5[p_str]["N5_slices"]["codim_2"]["hilbert"]["degree"] == 180
        assert r10_n5[p_str]["O_perp_slices"]["codim_2"]["hilbert"]["degree"] == 160

    r11_op = json.loads((ROOT / "r11/track_a/operp_decomp.json").read_text(encoding="utf-8"))["degree_equations"]
    assert r11_op["O_perp_cap_V5_total"] == 160
    assert r11_op["O_plus_total"] == 80 and r11_op["O_minus_total"] == 80
    assert r11_op["O_minus_decomp"]["W80_in_P13"] == 56

    r11_w80 = json.loads((ROOT / "r11/track_a/operp_w80_audit.json").read_text(encoding="utf-8"))
    assert r11_w80["any_local_obstruction_p_2_to_29"] is False
    expected_primes = ["2", "3", "5", "7", "11", "13", "17", "19", "23", "29"]
    assert sorted(r11_w80["primes"].keys(), key=int) == expected_primes
    assert all(r11_w80["primes"][p]["W80_Qp_nonempty"] is True for p in expected_primes)
    assert sum(len(r11_w80["primes"][p]["witnesses"]) for p in expected_primes) == 37

    r11_rk3 = json.loads((ROOT / "r11/track_a/rank3_audit.json").read_text(encoding="utf-8"))
    for p_str in ("1000003", "1000033"):
        dd = r11_rk3["primes"][p_str]["degree_decomposition"]
        assert dd["Vrk3_total"] == 4096
        assert dd["Vrk3_Latin8"] == 32
        assert dd["Vrk3_strict_U44"] == 120
        assert dd["Vrk3_strict_U75"] == 120
        assert dd["Vrk3_nondeg"] == 3824
    assert len(r11_rk3["padic_audit"]["certified_witnesses"]) == 22

    r12_w80 = json.loads((ROOT / "r12/track_a/w80_geometry.json").read_text(encoding="utf-8"))
    assert r12_w80["verdict"]["C56_smooth_over_Fbar_both_primes"] is True
    assert r12_w80["verdict"]["p_a_C56"] == 61
    assert r12_w80["verdict"]["lines_on_W80_through_smooth_d25_pts"] is False
    assert r12_w80["verdict"]["conics_on_W80_through_smooth_d25_pts"] is False
    assert r12_w80["fano_lines_and_conics_F1000003"]["num_points_tested"] == 8

    r12_eig = json.loads((ROOT / "r12/track_a/w80_eigenvector_hunt.json").read_text(encoding="utf-8"))["summary_H_100"]
    assert r12_eig["orth_pairs"] == 1733326
    assert r12_eig["exact_24_total"] + r12_eig["exact_24_non221"] == 9996
    assert r12_eig["exact_24_d25"] == 0
    assert r12_eig["exact_22_d25"] == 9296

    r13_rk3 = json.loads((ROOT / "r13/track_a/rank3_nullvec_hunt.json").read_text(encoding="utf-8"))["canonical_orbit_hunt_h6"]
    assert r13_rk3["total_canonical_orbits"] == 1089
    assert r13_rk3["nonempty_hit_count"] == 65
    assert r13_rk3["deg1_outside_Latin8_U120_count"] == 4
    assert r13_rk3["max_dist_among_all_deg1_points"] == 20
    assert r13_rk3["deg1_dist25_count"] == 0
    assert r13_rk3["exact_rank3_Q_solution_dist25_found"] is False

    r13_sa = json.loads((ROOT / "r13/track_a/direct_14d_search.json").read_text(encoding="utf-8"))
    assert r13_sa["total_starts"] == 3251
    assert r13_sa["total_evals"] == 412004070
    assert r13_sa["best_score_d25"] == 17

    msg = cp.stdout.strip()
    print(f"[b] {msg} (all headline bounds and geometry certificates cross-checked)")
    return {"manifest_status": msg, "verified_files": 45, "g32_q_points": 40899}


def check_c_witnesses() -> tuple[dict, list[list[Decimal]], list[list[int]]]:
    best22_path = ROOT / "r05" / "track_c" / "best_22_m5551_6000.json"
    grid = json.loads(best22_path.read_text(encoding="utf-8"))
    raw = verify.evaluate_bimagic5(grid, require_positive_int=False)
    assert raw["ok"] is False
    assert raw["s1"] == 0 and raw["s1_matches"] == 12
    assert raw["s2"] == 115420 and raw["s2_matches"] == 10
    assert raw["total_matches"] == 22
    assert raw["bad_s2"] == {"diag_main": 115114, "diag_anti": 115004}
    rel_gap = (abs(115114 - 115420) + abs(115004 - 115420)) / 115420
    assert abs(rel_gap - 0.006255415006064807) < 1e-12

    lifted = verify.lift_rational_to_positive(grid)
    res_lifted = verify.evaluate_bimagic5(lifted, require_positive_int=True)
    assert res_lifted["total_matches"] == 22
    assert res_lifted["s1"] == 1080 and res_lifted["s2"] == 348700
    assert res_lifted["min"] == 1 and res_lifted["max"] == 439
    print(
        f"[c1] best_22_m5551_6000.json: 22/24, 25 distinct, S1=0 (lifted 1080), "
        f"S2=115420 (lifted 348700), rel_diag_gap={rel_gap * 100:.3f}%"
    )

    getcontext().prec = 160
    B_dec, line_indices = _build_b14_dec()
    w80_data = json.loads((ROOT / "r13" / "track_a" / "w80_real_audit.json").read_text(encoding="utf-8"))
    assert w80_data["w80_real_verdict"] == "NON_EMPTY"
    assert w80_data["w80_real_summary"]["total_starts"] == 20000
    assert w80_data["w80_real_summary"]["d25_converged"] == 8917
    wits = w80_data["polished_120digit_witnesses"]
    assert len(wits) == 3

    R_mat = [[1, -1, 0, 0, 0], [0, 1, -1, 0, 0], [0, 0, 1, -1, 0], [0, 0, 0, 1, -1]]
    perms4 = [
        (1 if sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j]) % 2 == 0 else -1, perm)
        for perm in itertools.permutations(range(4))
    ]

    w80_results = []
    for w in wits:
        assert Decimal(w["max_F11_residual"]) <= Decimal("2e-139")
        u = [Decimal(s) for s in w["u14_120digits"]]
        assert len(u) == 14

        F11_raw, J11_raw, Xf_raw, Xm_raw, _ = _eval_f11_j11_dec(u, B_dec, line_indices)
        max_f11_raw = max(abs(x) for x in F11_raw)
        assert max_f11_raw <= Decimal("1e-120"), f"Raw residual too high: {max_f11_raw}"

        best_res = max_f11_raw
        for gauge_cols in ([0, 1, 2], [3, 4, 5], [6, 7, 8]):
            try:
                gauge_rows = [[Decimal(1 if a == col else 0) for a in range(14)] for col in gauge_cols]
                du = _solve_linear_dec(J11_raw + gauge_rows, [-x for x in F11_raw] + [Decimal(0)] * 3)
                u_cand = [u[a] + du[a] for a in range(14)]
                F11_pol, _, Xf_pol, Xm_pol, _ = _eval_f11_j11_dec(u_cand, B_dec, line_indices)
                res_pol = max(abs(x) for x in F11_pol)
                if res_pol < best_res:
                    best_res = res_pol
                    Xf_raw, Xm_raw = Xf_pol, Xm_pol
                if best_res <= Decimal("2e-139"):
                    break
            except ZeroDivisionError:
                continue
        assert best_res <= Decimal("2e-139"), f"160-digit Newton polish failed: {best_res}"

        s1_vals = [sum(Xf_raw[idx] for idx in line_indices[m]) for m in range(12)]
        s2_vals = [sum(Xf_raw[idx] * Xf_raw[idx] for idx in line_indices[m]) for m in range(12)]
        assert max(abs(x) for x in s1_vals) <= Decimal("1e-150")
        assert max(abs(x - s2_vals[0]) for x in s2_vals) <= Decimal("2e-139")

        xt_x = [[sum(Xm_raw[k][i] * Xm_raw[k][j] for k in range(5)) for j in range(5)] for i in range(5)]
        tr = sum(xt_x[i][i] for i in range(5))
        max_operp = max(
            abs(xt_x[i][j] - (Decimal(4) if i == j else Decimal(-1)) * tr / Decimal(20))
            for i in range(5)
            for j in range(5)
        )
        assert max_operp <= Decimal("2e-139")

        M4 = [
            [
                sum(Decimal(R_mat[a][i]) * Xm_raw[i][j] * Decimal(R_mat[b][j]) for i in range(5) for j in range(5))
                for b in range(4)
            ]
            for a in range(4)
        ]
        det_M4 = sum(Decimal(sgn) * M4[0][p[0]] * M4[1][p[1]] * M4[2][p[2]] * M4[3][p[3]] for sgn, p in perms4)
        assert det_M4 < 0
        p_minus = abs(Decimal(16) * det_M4 + Decimal(5) * tr * tr)
        assert p_minus <= Decimal("2e-139")

        sx = sorted(Xf_raw)
        min_gap = min(sx[k + 1] - sx[k] for k in range(24))
        assert min_gap > Decimal("1e-4")
        w80_results.append(
            {
                "candidate_id": w["candidate_id"],
                "raw_122d_res": f"{float(max_f11_raw):.3e}",
                "polish_160d_res": f"{float(best_res):.3e}",
                "min_gap": round(float(min_gap), 6),
            }
        )
        print(
            f"[c2] W_80(R) witness #{w['candidate_id']}: raw_122d_res={float(max_f11_raw):.3e}, "
            f"160d_polish_res={float(best_res):.3e}, det_perp<0, min_gap={float(min_gap):.6f}"
        )

    return {"best_22_rel_gap": rel_gap, "w80_witnesses": w80_results}, B_dec, line_indices


def check_d_and_e(
    B_dec: list[list[Decimal]], line_indices: list[list[int]], run_cpp: bool, compile_timeout: int = 600
) -> tuple[dict, dict]:
    cpp_results: dict[str, dict] = {}
    neg_results: dict[str, dict] = {}

    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    arch_flags = ["-mavx2", "-mbmi2"] if platform.machine() in {"x86_64", "AMD64"} else []

    with tempfile.TemporaryDirectory(prefix="bimagic5_cold_") as td:
        td_path = Path(td)
        bins: dict[str, Path] = {}

        if run_cpp:
            if shutil.which("g++") is None:
                raise RuntimeError("g++ not found in PATH")

            specs = [
                {
                    "src": "r13/track_b/mod5_exact_v13.cpp",
                    "self_test_tokens": ["SELF_TEST_PASS"],
                    "replays": [
                        (["1mod5", "9374870", "9374970", "100"], ["EXHAUSTED 1mod5", "sols=0"]),
                        (["2mod5", "9374880", "9374980", "100"], ["EXHAUSTED 2mod5", "sols=0"]),
                    ],
                },
                {
                    "src": "r13/track_d/general_s2_fast_v14.cpp",
                    "self_test_tokens": [
                        "SELF_TEST_NWORDS24 S2=10 (repeats allowed): tuples=1 skels=18 nodes=18 solutions=36"
                    ],
                    "replays": [
                        (["582290", "582300", "100"], ["0 solutions"]),
                    ],
                },
                {
                    "src": "r13/track_c/climb_v0_distinct_v9.cpp",
                    "self_test_tokens": ["SELF_TEST_PASS"],
                    "replays": [
                        (["442", "244996", "245000", "16"], ["sols=0"]),
                    ],
                },
                {
                    "src": "r13/track_c/general_s2_fast_v13_w160.cpp",
                    "self_test_tokens": ["SELF_TEST_NWORDS160 S2=10 (repeats allowed):", "solutions=36", "SELF_TEST_PASS"],
                    "replays": [],
                },
                {
                    "src": "r08/track_c/hunt_23_mod5_v3.cpp",
                    "self_test_tokens": ["SELF_TEST_PASS"],
                    "replays": [
                        (["all", "61996", "62000", "-", "100"], ["tot_t1_orbits=0 tot_t2_orbits=0 tot_24_orbits=0"]),
                    ],
                },
            ]

            for spec in specs:
                rel_src = spec["src"]
                src_path = ROOT / rel_src
                bin_path = td_path / src_path.stem
                t0 = time.time()
                comp = subprocess.run(
                    ["g++", "-O2", "-std=c++20", *arch_flags, str(src_path), "-o", str(bin_path)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=compile_timeout,
                )
                if comp.returncode != 0:
                    raise AssertionError(f"Compile failed for {rel_src}:\n{comp.stderr}")
                dt_c = time.time() - t0
                bins[src_path.stem] = bin_path

                t1 = time.time()
                st = subprocess.run(
                    [str(bin_path), "--self-test"],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=300,
                )
                dt_st = time.time() - t1
                if st.returncode != 0 or not all(tok in st.stdout for tok in spec["self_test_tokens"]):
                    raise AssertionError(
                        f"Self-test failed for {rel_src}: rc={st.returncode}\n{st.stdout}\n{st.stderr}"
                    )

                replay_logs = []
                for args, tokens in spec["replays"]:
                    tr0 = time.time()
                    rp = subprocess.run(
                        [str(bin_path), *args],
                        cwd=ROOT,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=300,
                    )
                    dt_rp = time.time() - tr0
                    if rp.returncode != 0 or not all(tok in rp.stdout for tok in tokens):
                        raise AssertionError(
                            f"Frontier micro-replay failed for {rel_src} {args}: rc={rp.returncode}\n{rp.stdout}\n{rp.stderr}"
                        )
                    replay_logs.append({"args": args, "rc": rp.returncode, "elapsed_s": round(dt_rp, 3)})
                    print(f"[d] {rel_src} {' '.join(args)}: PASS (run={dt_rp:.2f}s)")

                cpp_results[rel_src] = {
                    "arch_flags": arch_flags,
                    "compile_s": round(dt_c, 3),
                    "self_test_rc": st.returncode,
                    "self_test_s": round(dt_st, 3),
                    "replays": replay_logs,
                }
                print(f"[d] {rel_src} --self-test: PASS (compile={dt_c:.2f}s, run={dt_st:.2f}s)")

        # Stage [e]: Destructive negative controls (6/6 must reject)
        # 1. Duplicate entry
        dup_grid = json.loads((ROOT / "r05/track_c/best_22_m5551_6000.json").read_text(encoding="utf-8"))
        dup_grid[0][1] = dup_grid[0][0]
        dup_file = td_path / "neg_dup.json"
        dup_file.write_text(json.dumps(dup_grid), encoding="utf-8")
        c1 = subprocess.run(
            [sys.executable, "-B", str(ROOT / "verify.py"), "--lift", str(dup_file)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        ok1 = c1.returncode != 0 and "distinct" in (c1.stdout + c1.stderr)
        assert ok1, f"neg_verify_duplicate_entry failed to reject: rc={c1.returncode} {c1.stdout} {c1.stderr}"
        neg_results["neg_verify_duplicate_entry"] = {"rejected": True, "rc": c1.returncode}

        # 2. Non-positive grid without --lift
        np_grid = [[r * 5 + c for c in range(5)] for r in range(5)]
        np_file = td_path / "neg_nonpos.json"
        np_file.write_text(json.dumps(np_grid), encoding="utf-8")
        c2 = subprocess.run(
            [sys.executable, "-B", str(ROOT / "verify.py"), str(np_file)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        ok2 = c2.returncode != 0 and "Non-positive" in (c2.stdout + c2.stderr)
        assert ok2, f"neg_verify_nonpositive failed to reject: rc={c2.returncode} {c2.stdout} {c2.stderr}"
        neg_results["neg_verify_nonpositive"] = {"rejected": True, "rc": c2.returncode}

        # 3. Normal magic square (not bimagic)
        siamese = [
            [17, 24, 1, 8, 15],
            [23, 5, 7, 14, 16],
            [4, 6, 13, 20, 22],
            [10, 12, 19, 21, 3],
            [11, 18, 25, 2, 9],
        ]
        sm_file = td_path / "neg_magic.json"
        sm_file.write_text(json.dumps(siamese), encoding="utf-8")
        c3 = subprocess.run(
            [sys.executable, "-B", str(ROOT / "verify.py"), str(sm_file)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        ok3 = c3.returncode != 0 and "EXACT_BIMAGIC5_FAIL" in (c3.stdout + c3.stderr)
        assert ok3, f"neg_verify_magic_not_bimagic failed to reject: rc={c3.returncode} {c3.stdout} {c3.stderr}"
        neg_results["neg_verify_magic_not_bimagic"] = {"rejected": True, "rc": c3.returncode}

        # 4. Tamper 1 byte in a temporary mirror of the bundle -> manifest verifier must reject
        mirror = td_path / "manifest_mirror"
        shutil.copytree(ROOT, mirror)
        target = mirror / "r13" / "track_d" / "frontier_r13.json"
        raw_bytes = bytearray(target.read_bytes())
        raw_bytes[0] = ord("{") if raw_bytes[0] != ord("{") else ord(" ")
        target.write_bytes(bytes(raw_bytes))
        c4 = subprocess.run(
            [sys.executable, "-B", str(mirror / "tools" / "verify_manifest.py"), "--verify"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        ok4 = c4.returncode != 0 and "checksum/size mismatch" in (c4.stdout + c4.stderr)
        assert ok4, f"neg_manifest_tamper_byte failed to reject: rc={c4.returncode} {c4.stdout} {c4.stderr}"
        neg_results["neg_manifest_tamper_byte"] = {"rejected": True, "rc": c4.returncode}

        # 5. Perturb W_80(R) witness #1 coordinate u[0] by +1e-6
        getcontext().prec = 160
        w0 = json.loads((ROOT / "r13/track_a/w80_real_audit.json").read_text(encoding="utf-8"))["polished_120digit_witnesses"][0]
        u_bad = [Decimal(s) for s in w0["u14_120digits"]]
        u_bad[0] += Decimal("1e-6")
        F_bad, _, _, _, _ = _eval_f11_j11_dec(u_bad, B_dec, line_indices)
        bad_res = max(abs(x) for x in F_bad)
        ok5 = bad_res > Decimal("1e-120")
        assert ok5, f"neg_w80_witness_perturb failed to reject: bad_res={bad_res}"
        neg_results["neg_w80_witness_perturb"] = {"rejected": True, "residual": f"{float(bad_res):.3e}"}

        # 6. Invalid CLI mode rejected by C++20 exhaustors
        if run_cpp:
            c6a = subprocess.run(
                [str(bins["mod5_exact_v13"]), "3mod5", "100", "200"],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            c6b = subprocess.run(
                [str(bins["hunt_23_mod5_v3"]), "badmode", "10", "20"],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            ok6 = (
                c6a.returncode == 2
                and "Unknown mode" in (c6a.stdout + c6a.stderr)
                and c6b.returncode == 2
                and "Unknown mode" in (c6b.stdout + c6b.stderr)
            )
            assert ok6, (
                f"neg_cpp_invalid_mode failed: mod5 rc={c6a.returncode} {c6a.stderr}; "
                f"hunt23 rc={c6b.returncode} {c6b.stderr}"
            )
            neg_results["neg_cpp_invalid_mode"] = {
                "rejected": True,
                "mod5_rc": c6a.returncode,
                "hunt23_rc": c6b.returncode,
            }
        else:
            neg_results["neg_cpp_invalid_mode"] = {"rejected": None, "skipped": "skip-cpp"}

        total_neg = 6 if run_cpp else 5
        passed_neg = sum(1 for v in neg_results.values() if v.get("rejected") is True)
        print(f"[e] Destructive negative controls rejected: {passed_neg}/{total_neg}")

    return cpp_results, neg_results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cold-verify bimagic5-bounds-and-geometry v1.0.0.")
    p.add_argument("--skip-cpp", action="store_true", help="Skip C++20 compilation, self-tests, and micro-replays")
    p.add_argument("--compile-timeout", type=int, default=600, help="Per-file C++20 compile timeout in seconds (default: 600)")
    p.add_argument("--json-out", help="Optional path to write structured verification receipt JSON")
    args = p.parse_args(argv)

    t0 = time.time()
    res_a = check_a_verify_py()
    res_b = check_b_manifest_and_claims()
    res_c, B_dec, line_indices = check_c_witnesses()
    res_d, res_e = check_d_and_e(
        B_dec, line_indices, run_cpp=not args.skip_cpp, compile_timeout=args.compile_timeout
    )
    elapsed = round(time.time() - t0, 3)

    if args.json_out:
        receipt = {
            "status": "PASS",
            "elapsed_s": elapsed,
            "verify_py": res_a,
            "manifest_and_claims": res_b,
            "witnesses": res_c,
            "cpp_exhaustors": res_d,
            "negative_controls": res_e,
        }
        Path(args.json_out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"ALL_VERIFY_PASS (elapsed={elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
