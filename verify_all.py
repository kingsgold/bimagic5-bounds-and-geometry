#!/usr/bin/env python3
"""Self-contained cold verifier for bimagic5_release (v1.0.0)."""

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


def check_a_verify_py() -> None:
    cp = subprocess.run(
        [sys.executable, "-B", str(ROOT / "verify.py"), "--self-test"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if cp.returncode != 0 or "SELF_TEST_PASS" not in cp.stdout:
        raise AssertionError(f"verify.py --self-test failed: rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
    print(f"[a] verify.py --self-test: {cp.stdout.strip()}")


def check_b_manifest() -> None:
    cp = subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools" / "build_release_manifest.py"), "--verify"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if cp.returncode != 0 or "MANIFEST_VERIFY_PASS" not in cp.stdout:
        raise AssertionError(f"manifest verify failed: rc={cp.returncode}\n{cp.stdout}\n{cp.stderr}")
    manifest = json.loads((ROOT / "release_manifest_v1.0.0.json").read_text(encoding="utf-8"))
    assert manifest["tracked_file_count"] == 819
    assert len(manifest["round_audits"]) == 13
    assert all(v.get("all_passed") is True for v in manifest["round_audits"].values())

    cr = manifest["certified_results_v1_0_0"]
    assert cr["bounty_solved"] is False
    assert cr["global_impossibility_proved"] is False

    r13_tb = json.loads((ROOT / "r13/track_b/unified_r13.json").read_text())["unified_24_24_bound"]
    assert cr["positive_integer_24_24"]["min_s2_centered"] == r13_tb["s2_centered_min"] == 375000.8
    assert cr["positive_integer_24_24"]["forbidden_box"] == [1, 560]
    assert cr["positive_integer_24_24"]["min_max_entry"] == 561

    r13_td = json.loads((ROOT / "r13/track_d/frontier_r13.json").read_text())["certified_bounds"]
    assert cr["zero_sum_5_div_S1_24_24"]["min_s2"] == r13_td["min_S2_lower_bound"] == 582302
    assert cr["zero_sum_5_div_S1_24_24"]["forbidden_box"] == [-347, 347]

    r08_23 = json.loads((ROOT / "r08/track_c/hunt_23_unified.json").read_text())["unified_23_24_bound"]
    r13_23 = json.loads((ROOT / "r13/track_c/hunt_23_s5_62k.json").read_text())["sweep_54002_62000"]
    assert r08_23["impossible_positive_range"] == [1, 167]
    assert r08_23["unconditional_min_S2_centered"] == 30202
    assert r13_23["updated_s5_23_24_lower_bound"] == 62002

    r13_c = json.loads((ROOT / "r13/track_c/climb_v9_summary.json").read_text())["sweep_210002_245000"]
    assert r13_c["updated_v0_dist16_lower_bound"] == 245002

    r10_p5 = json.loads((ROOT / "r10/track_a/p5_mod25_complete_proof.json").read_text())["closure_verdict"]
    assert r10_p5["unclosed_nonsingular_orbits"] == 0
    assert r10_p5["unclosed_out_of_latin_upi_k4_orbits_after_k5"] == 0
    assert r10_p5["counterexample_found"] is False

    r12_w80 = json.loads((ROOT / "r12/track_a/w80_geometry.json").read_text())["verdict"]
    assert r12_w80["C56_smooth_over_Fbar_both_primes"] is True
    assert r12_w80["p_a_C56"] == 61

    print(f"[b] {cp.stdout.strip()} (certified bounds cross-checked)")


def check_c_witnesses() -> None:
    # 1. Best 22/24 near-miss (r05/track_c/best_22_m5551_6000.json)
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

    # 2. 160-digit Decimal verification of the 3 W_80(R) witnesses in r13/track_a/w80_real_audit.json
    getcontext().prec = 160
    lines = _line_specs()
    line_indices = [idxs for _, idxs in lines]
    line_eqs = [[1 if j in idxs else 0 for j in range(25)] for idxs in line_indices]
    B14 = _saturated_integer_kernel(line_eqs, 25)
    assert len(B14) == 14
    B_dec = [[Decimal(int(B14[a][k])) for k in range(25)] for a in range(14)]

    w80_data = json.loads((ROOT / "r13" / "track_a" / "w80_real_audit.json").read_text(encoding="utf-8"))
    assert w80_data["w80_real_verdict"] == "NON_EMPTY"
    wits = w80_data["polished_120digit_witnesses"]
    assert len(wits) == 3

    R_mat = [[1, -1, 0, 0, 0], [0, 1, -1, 0, 0], [0, 0, 1, -1, 0], [0, 0, 0, 1, -1]]
    perms4 = [
        (1 if sum(1 for i in range(4) for j in range(i + 1, 4) if perm[i] > perm[j]) % 2 == 0 else -1, perm)
        for perm in itertools.permutations(range(4))
    ]

    for w in wits:
        assert Decimal(w["max_F11_residual"]) <= Decimal("2e-139")
        u = [Decimal(s) for s in w["u14_120digits"]]
        assert len(u) == 14

        # Check stored 122-digit serialized witness directly
        F11_raw, J11_raw, Xf_raw, Xm_raw, _ = _eval_f11_j11_dec(u, B_dec, line_indices)
        max_f11_raw = max(abs(x) for x in F11_raw)
        assert max_f11_raw <= Decimal("1e-120"), f"Raw residual too high: {max_f11_raw}"

        # Perform one 160-digit Newton refinement step fixing 3 well-conditioned coordinates
        best_res = max_f11_raw
        u_pol = u
        for gauge_cols in ([0, 1, 2], [3, 4, 5], [6, 7, 8]):
            try:
                gauge_rows = [[Decimal(1 if a == col else 0) for a in range(14)] for col in gauge_cols]
                du = _solve_linear_dec(J11_raw + gauge_rows, [-x for x in F11_raw] + [Decimal(0)] * 3)
                u_cand = [u[a] + du[a] for a in range(14)]
                F11_pol, _, Xf_pol, Xm_pol, _ = _eval_f11_j11_dec(u_cand, B_dec, line_indices)
                res_pol = max(abs(x) for x in F11_pol)
                if res_pol < best_res:
                    best_res = res_pol
                    u_pol, Xf_raw, Xm_raw = u_cand, Xf_pol, Xm_pol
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
            [sum(Decimal(R_mat[a][i]) * Xm_raw[i][j] * Decimal(R_mat[b][j]) for i in range(5) for j in range(5)) for b in range(4)]
            for a in range(4)
        ]
        det_M4 = sum(Decimal(sgn) * M4[0][p[0]] * M4[1][p[1]] * M4[2][p[2]] * M4[3][p[3]] for sgn, p in perms4)
        assert det_M4 < 0
        p_minus = abs(Decimal(16) * det_M4 + Decimal(5) * tr * tr)
        assert p_minus <= Decimal("2e-139")

        sx = sorted(Xf_raw)
        min_gap = min(sx[k + 1] - sx[k] for k in range(24))
        assert min_gap > Decimal("1e-4")
        print(
            f"[c2] W_80(R) witness #{w['candidate_id']}: raw_122d_res={float(max_f11_raw):.3e}, "
            f"160d_polish_res={float(best_res):.3e}, det_perp<0, min_gap={float(min_gap):.6f}"
        )


def check_d_cpp_exhaustors() -> None:
    if shutil.which("g++") is None:
        raise RuntimeError("g++ not found in PATH")

    arch_flags = ["-mavx2", "-mbmi2"] if platform.machine() in {"x86_64", "AMD64"} else []
    targets = [
        ("r13/track_b/mod5_exact_v13.cpp", "SELF_TEST_PASS"),
        ("r13/track_d/general_s2_fast_v14.cpp", "SELF_TEST_NWORDS24 S2=10 (repeats allowed): tuples=1 skels=18 nodes=18 solutions=36"),
        ("r13/track_c/climb_v0_distinct_v9.cpp", "SELF_TEST_PASS"),
    ]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"

    with tempfile.TemporaryDirectory(prefix="bimagic5_cpp_verify_") as td:
        for rel_src, expected_token in targets:
            src_path = ROOT / rel_src
            bin_path = Path(td) / src_path.stem
            try:
                t0 = time.time()
                comp = subprocess.run(
                    ["g++", "-O2", "-std=c++20", *arch_flags, str(src_path), "-o", str(bin_path)],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if comp.returncode != 0:
                    raise AssertionError(f"Compile failed for {rel_src}:\n{comp.stderr}")
                dt_c = time.time() - t0

                t1 = time.time()
                run = subprocess.run(
                    [str(bin_path), "--self-test"],
                    cwd=ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                dt_r = time.time() - t1
                if run.returncode != 0 or expected_token not in run.stdout:
                    raise AssertionError(
                        f"Self-test failed for {rel_src}: rc={run.returncode}\n{run.stdout}\n{run.stderr}"
                    )
                print(f"[d] {rel_src} --self-test: PASS (compile={dt_c:.2f}s, run={dt_r:.2f}s)")
            finally:
                if bin_path.exists():
                    bin_path.unlink()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cold-verify bimagic5_release v1.0.0.")
    p.add_argument("--skip-cpp", action="store_true", help="Skip C++20 compilation and --self-test")
    args = p.parse_args(argv)

    t0 = time.time()
    check_a_verify_py()
    check_b_manifest()
    check_c_witnesses()
    if not args.skip_cpp:
        check_d_cpp_exhaustors()
    print(f"ALL_VERIFY_PASS (elapsed={time.time() - t0:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
