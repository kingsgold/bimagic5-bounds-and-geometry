#!/usr/bin/env python3
"""Save exact rational dual PD certificates and inspect rank-2 affine forms & minimal rank in full_v0."""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import numpy as np

from pencil_analysis import (
    BASELINE_JSON,
    OUT_DIR,
    build_all_line_forms,
    exact_congruence_diag,
    nullspace_integer_basis,
    rref,
)


def main() -> int:
    data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    lines = data["lines"]
    base_eqs = [[Fraction(1 if j in ln["indices"] else 0) for j in range(25)] for ln in lines]
    perms = data["g32"]["perms"]

    # Reconstruct spaces
    basis_14 = data["full_v0"]["basis_14x25"]
    v0_all = dict(build_all_line_forms(basis_14, lines))
    v0_diffs = [q["matrix"] for q in data["full_v0"]["quadratic_forms_10"]]
    v0_names = [q["name"] for q in data["full_v0"]["quadratic_forms_10"]]

    basis_skew = data["skew_centrosymmetric"]["basis_8x25"]
    skew_all = dict(build_all_line_forms(basis_skew, lines))
    skew_diffs = [q["matrix"] for q in data["skew_centrosymmetric"]["quadratic_forms_6"]]
    skew_names = [q["name"] for q in data["skew_centrosymmetric"]["quadratic_forms_6"]]

    def build_inv_minus(idx: int):
        p = perms[idx]
        eqs = []
        for i in range(25):
            if i <= p[i]:
                row = [Fraction(0)] * 25
                row[i] += 1
                row[p[i]] += 1
                eqs.append(row)
        basis = nullspace_integer_basis(base_eqs + eqs, 25)
        all_ln = build_all_line_forms(basis, lines)
        ln_map = dict(all_ln)
        d = len(basis)
        sym_idx = [(i, j) for i in range(d) for j in range(i, d)]
        rows_q: list[list[Fraction]] = []
        diffs, dnames = [], []
        for ln_name, mat in all_ln[1:]:
            dmat = [[mat[i][j] - ln_map["R0"][i][j] for j in range(d)] for i in range(d)]
            vec = [Fraction(dmat[i][j]) for i, j in sym_idx]
            _, pivs_b = rref(rows_q) if rows_q else ([], [])
            _, pivs_a = rref(rows_q + [vec])
            if len(pivs_a) > len(pivs_b):
                rows_q.append(vec)
                diffs.append(dmat)
                dnames.append(f"{ln_name}-R0")
        return basis, ln_map, diffs, dnames

    b_inv5, map_inv5, diffs_inv5, names_inv5 = build_inv_minus(5)
    b_inv10, map_inv10, diffs_inv10, names_inv10 = build_inv_minus(10)

    # 1. Inspect affine rank-2 forms on inv_5_minus and inv_10_minus
    print("=== Involution eigenspaces rank-2 line forms ===")
    for label, idx, basis, ln_map in [
        ("inv_5_minus", 5, b_inv5, map_inv5),
        ("inv_10_minus", 10, b_inv10, map_inv10),
    ]:
        p = perms[idx]
        # Print fixed cell and cell orbits of involution p
        pairs = [(i, p[i]) for i in range(25) if i <= p[i]]
        # Check rank of each of the 12 individual line forms!
        line_ranks = []
        for ln in lines:
            lname = ln["name"]
            _, np_, nn_, nz_ = exact_congruence_diag(ln_map[lname])
            line_ranks.append((lname, np_ + nn_))
        print(f"{label} (perm {idx}): individual line form ranks = {line_ranks}")

    # 2. Check if full_v0 has any combination of lines (in diff_pencil) of rank < 6
    # Try pairwise differences among ALL 12 line forms Q_{Li} - Q_{Lj}
    min_pair_rk = 99
    pair_rks = {}
    for i in range(12):
        for j in range(i + 1, 12):
            n1, n2 = lines[i]["name"], lines[j]["name"]
            mat = [[v0_all[n1][r][c] - v0_all[n2][r][c] for c in range(14)] for r in range(14)]
            _, np_, nn_, _ = exact_congruence_diag(mat)
            rk = np_ + nn_
            pair_rks[(n1, n2)] = (rk, np_, nn_)
            if rk < min_pair_rk:
                min_pair_rk = rk
    print(f"\nfull_v0 all 66 pairwise line differences Q_Li - Q_Lj: min_rank={min_pair_rk}")
    low_pairs = [(k, v) for k, v in pair_rks.items() if v[0] <= 6]
    print(f"  pairs with rank <= 6 (count={len(low_pairs)}): {low_pairs[:10]}")

    # 3. Export explicit dual PD rational certificates for all 4 spaces
    certs = {}
    for label, diffs in [
        ("full_v0", v0_diffs),
        ("skew_centrosymmetric", skew_diffs),
        ("inv_5_minus", diffs_inv5),
        ("inv_10_minus", diffs_inv10),
    ]:
        K = len(diffs)
        d = len(diffs[0])
        Ms = np.array(diffs, dtype=np.float64)
        sym_idx = [(i, j) for i in range(d) for j in range(i, d)]
        A_sym = np.zeros((K, len(sym_idx)))
        for k in range(K):
            for idx, (i, j) in enumerate(sym_idx):
                A_sym[k, idx] = Ms[k, i, j] * (1.0 if i == j else 2.0)
        _, _, Vt = np.linalg.svd(A_sym, full_matrices=True)
        null_basis = Vt[K:]

        def vec_to_mat(u):
            M = np.zeros((d, d))
            for idx, (i, j) in enumerate(sym_idx):
                M[i, j] = u[idx]
                M[j, i] = u[idx]
            return M

        def mat_to_vec(M):
            return np.array([M[i, j] for i, j in sym_idx])

        c = null_basis @ mat_to_vec(np.eye(d))
        step = 0.1
        best_lmin = -1e9
        X_best = None
        for it in range(3000):
            X_curr = vec_to_mat(null_basis.T @ c)
            tr = np.trace(X_curr)
            if abs(tr) > 1e-12:
                X_curr *= (d / tr)
                c *= (d / tr)
            evals, evecs = np.linalg.eigh(X_curr)
            if evals[0] > best_lmin:
                best_lmin = float(evals[0])
                X_best = X_curr.copy()
            v0 = evecs[:, 0]
            g_sym = np.array([v0[i] * v0[j] * (1.0 if i == j else 2.0) for i, j in sym_idx])
            g_c = null_basis @ g_sym
            tr_vec = null_basis @ mat_to_vec(np.eye(d))
            if np.linalg.norm(tr_vec) > 1e-12:
                tr_unit = tr_vec / np.linalg.norm(tr_vec)
                g_c -= np.dot(g_c, tr_unit) * tr_unit
            gn = np.linalg.norm(g_c)
            if gn > 1e-12:
                c += step * (g_c / gn)
            if it % 500 == 499:
                step *= 0.6

        denom = 10000
        X_rat = [[Fraction(int(round(X_best[i, j] * denom)), denom) for j in range(d)] for i in range(d)]
        for i in range(d):
            for j in range(i + 1, d):
                avg = (X_rat[i][j] + X_rat[j][i]) / 2
                X_rat[i][j] = avg
                X_rat[j][i] = avg
        G = [[Fraction(sum(diffs[a][r][c] * diffs[b][r][c] for r in range(d) for c in range(d)))
              for b in range(K)] for a in range(K)]
        rhs = [Fraction(sum(diffs[a][r][c] * X_rat[r][c] for r in range(d) for c in range(d)))
               for a in range(K)]
        aug = [G[i] + [rhs[i]] for i in range(K)]
        R, pivs = rref(aug)
        assert len(pivs) == K
        alpha = [R[i][K] for i in range(K)]
        for r in range(d):
            for c in range(d):
                X_rat[r][c] -= sum(alpha[k] * diffs[k][r][c] for k in range(K))
        for k in range(K):
            assert sum(X_rat[r][c] * diffs[k][r][c] for r in range(d) for c in range(d)) == 0
        lcm_x = math.lcm(*[X_rat[r][c].denominator for r in range(d) for c in range(d)])
        X_int = [[int(X_rat[r][c] * lcm_x) for c in range(d)] for r in range(d)]
        diag, np_, nn_, nz_ = exact_congruence_diag(X_int)
        assert np_ == d and nn_ == 0 and nz_ == 0
        print(f"Certificate {label}: dim={d}, exact PD verified (Sylvester diag all > 0, min_diag_float={float(min(diag)/lcm_x):.6f})")
        certs[label] = {
            "dim": d,
            "num_forms": K,
            "scale_lcm": lcm_x,
            "X_int_matrix_bits": max(abs(v).bit_length() for row in X_int for v in row),
            "sylvester_pos_neg_zero": [np_, nn_, nz_],
            "X_rat_str": [[str(X_rat[r][c]) for c in range(d)] for r in range(d)],
        }

    (OUT_DIR / "pencil_certs.json").write_text(json.dumps(certs, indent=2), encoding="utf-8")
    print("Saved pencil_certs.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
