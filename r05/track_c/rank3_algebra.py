#!/usr/bin/env python3
"""Exact algebraic investigation of the Rank-3 bimagic slice V_{rk3} subset V_0."""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import random
import sys


def line_specs() -> list[tuple[str, list[int]]]:
    lines: list[tuple[str, list[int]]] = []
    for r in range(5):
        lines.append((f"R{r}", [5 * r + c for c in range(5)]))
    for c in range(5):
        lines.append((f"C{c}", [5 * r + c for r in range(5)]))
    lines.append(("D0", [5 * i + i for i in range(5)]))
    lines.append(("D1", [5 * i + (4 - i) for i in range(5)]))
    return lines


def rref(mat: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    A = [[Fraction(v) for v in row] for row in mat]
    if not A:
        return [], []
    m, n = len(A), len(A[0])
    pivots: list[int] = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = Fraction(1, 1) / A[r][c]
        A[r] = [v * inv for v in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [A[i][j] - f * A[r][j] for j in range(n)]
        pivots.append(c)
        r += 1
    return A, pivots


def nullspace_integer_basis(eqs: list[list[Fraction]], n_vars: int = 25) -> list[list[int]]:
    R, pivs = rref(eqs)
    free = [c for c in range(n_vars) if c not in pivs]
    basis: list[list[int]] = []
    for fcol in free:
        vec = [Fraction(0)] * n_vars
        vec[fcol] = Fraction(1)
        for r_idx, pcol in enumerate(pivs):
            vec[pcol] = -R[r_idx][fcol]
        denoms = [v.denominator for v in vec]
        lcm_d = math.lcm(*denoms) if denoms else 1
        ivec = [int(v * lcm_d) for v in vec]
        g = math.gcd(*[abs(v) for v in ivec if v != 0])
        if g > 1:
            ivec = [v // g for v in ivec]
        for v in ivec:
            if v != 0:
                if v < 0:
                    ivec = [-u for u in ivec]
                break
        basis.append(ivec)
    return basis


def right_null_eqs(v: list[int]) -> list[list[Fraction]]:
    """Equations X * v = 0 for 5x5 matrix X flattened row-major."""
    assert len(v) == 5 and sum(v) == 0
    eqs: list[list[Fraction]] = []
    for r in range(5):
        row = [Fraction(0)] * 25
        for c in range(5):
            row[5 * r + c] = Fraction(v[c])
        eqs.append(row)
    return eqs


def left_null_eqs(u: list[int]) -> list[list[Fraction]]:
    """Equations u^T * X = 0 for 5x5 matrix X flattened row-major."""
    assert len(u) == 5 and sum(u) == 0
    eqs: list[list[Fraction]] = []
    for c in range(5):
        row = [Fraction(0)] * 25
        for r in range(5):
            row[5 * r + c] = Fraction(u[r])
        eqs.append(row)
    return eqs


def build_quadratic_forms(
    basis: list[list[int]],
    lines: list[tuple[str, list[int]]],
    subset_indices: list[int],
) -> list[tuple[str, list[list[int]]]]:
    d = len(basis)
    L0 = set(lines[0][1])
    forms = []
    for m in subset_indices:
        name, idxs = lines[m]
        Lm = set(idxs)
        mat = [[0] * d for _ in range(d)]
        for a in range(d):
            for b in range(a, d):
                val = sum(basis[a][i] * basis[b][i] for i in Lm) - sum(basis[a][i] * basis[b][i] for i in L0)
                mat[a][b] = val
                mat[b][a] = val
        forms.append((f"{name}-R0", mat))
    return forms


def qform_pencil_dim(qforms: list[tuple[str, list[list[int]]]]) -> int:
    """Dimension of the linear span of the symmetric quadratic form matrices."""
    if not qforms:
        return 0
    d = len(qforms[0][1])
    vecs = []
    for _, mat in qforms:
        v = [Fraction(mat[i][j]) for i in range(d) for j in range(i, d)]
        vecs.append(v)
    _, pivs = rref(vecs)
    return len(pivs)


def analyze_slice(
    name: str,
    extra_eqs: list[list[Fraction]],
    base_eqs: list[list[Fraction]],
    lines: list[tuple[str, list[int]]],
    rng: random.Random,
    n_trials: int = 6,
) -> dict[str, object]:
    basis = nullspace_integer_basis(base_eqs + extra_eqs, 25)
    d = len(basis)
    if d == 0:
        return {
            "name": name,
            "linear_dim": 0,
            "qform_span_dim": 0,
            "quad_rank": 0,
            "expected_proj_dim": -1,
            "max_distinct_entries": 1,
        }
    qforms = build_quadratic_forms(basis, lines, [1, 2, 3, 4, 5, 6, 7, 8, 10, 11])
    span_dim = qform_pencil_dim(qforms)

    ranks = []
    max_distinct = 0
    L0 = lines[0][1]
    for _ in range(n_trials):
        t = [Fraction(rng.randint(-10000, 10000)) for _ in range(d)]
        if all(v == 0 for v in t):
            t[0] = Fraction(1)
        x = [sum(t[k] * basis[k][i] for k in range(d)) for i in range(25)]
        max_distinct = max(max_distinct, len(set(x)))
        J = []
        for m in [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]:
            Lm = lines[m][1]
            J.append([sum(x[i] * basis[k][i] for i in Lm) - sum(x[i] * basis[k][i] for i in L0) for k in range(d)])
        _, jpivs = rref(J)
        ranks.append(len(jpivs))
    qrank = max(ranks)
    return {
        "name": name,
        "linear_dim": d,
        "qform_span_dim": span_dim,
        "quad_rank_trials": ranks,
        "quad_rank": qrank,
        "expected_proj_dim": d - 1 - qrank,
        "max_distinct_entries": max_distinct,
    }


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    lines = line_specs()
    base_eqs = [[Fraction(1 if j in idxs else 0) for j in range(25)] for _, idxs in lines]
    rng = random.Random(20261213)

    v0_info = analyze_slice("Full V0 (S1=0)", [], base_eqs, lines, rng)
    print("V0:", v0_info)

    rep_vs = [
        (-2, -1, 0, 1, 2),
        (-3, -1, 0, 1, 3),
        (-4, 1, 1, 1, 1),
        (-3, -2, 0, 1, 4),
        (-2, 0, 0, 1, 1),
        (-1, -1, 0, 1, 1),
        (-3, -1, 1, 1, 2),
        (-4, -1, 0, 2, 3),
        (-5, 0, 1, 2, 2),
        (-4, -2, 1, 2, 3),
        (-2, -1, -1, 1, 3),
        (-1, 0, 0, 0, 1),
        (-2, 0, 1, 1, 0),
        (1, -2, 0, 2, -1),
        (0, -1, 2, -1, 0),
    ]

    right_slices = []
    print("\n--- Right-nullvector slices (X v = 0) ---")
    for v in rep_vs:
        info = analyze_slice(f"X*v=0 v={list(v)}", right_null_eqs(list(v)), base_eqs, lines, rng)
        info["v"] = list(v)
        right_slices.append(info)
        print(
            f"  v={str(list(v)):22s} lin_dim={info['linear_dim']:2d} "
            f"qspan={info['qform_span_dim']:2d} qrank={info['quad_rank']:2d} "
            f"proj_dim={info['expected_proj_dim']:2d} max_dist={info['max_distinct_entries']:2d}"
        )

    uv_pairs = [
        ((-2, -1, 0, 1, 2), (-2, -1, 0, 1, 2)),
        ((-2, -1, 0, 1, 2), (2, 1, 0, -1, -2)),
        ((-2, -1, 0, 1, 2), (-3, -1, 0, 1, 3)),
        ((-2, -1, 0, 1, 2), (-3, -2, 0, 1, 4)),
        ((-3, -1, 0, 1, 3), (-3, -1, 0, 1, 3)),
        ((-3, -2, 0, 1, 4), (-3, -2, 0, 1, 4)),
        ((-3, -2, 0, 1, 4), (-4, -1, 0, 2, 3)),
        ((-4, 1, 1, 1, 1), (-2, -1, 0, 1, 2)),
        ((-4, 1, 1, 1, 1), (-4, 1, 1, 1, 1)),
        ((-2, 0, 0, 1, 1), (-2, 0, 0, 1, 1)),
        ((-1, -1, 0, 1, 1), (-2, 0, 0, 1, 1)),
        ((-1, 0, 0, 0, 1), (-1, 0, 0, 0, 1)),
        ((-1, 0, 0, 0, 1), (-2, -1, 0, 1, 2)),
        ((1, -2, 0, 2, -1), (1, -2, 0, 2, -1)),
        ((0, -1, 2, -1, 0), (-2, -1, 0, 1, 2)),
    ]

    both_slices = []
    print("\n--- Two-sided nullvector slices (u^T X = 0, X v = 0) ---")
    for u, v in uv_pairs:
        info = analyze_slice(
            f"u={list(u)}, v={list(v)}",
            left_null_eqs(list(u)) + right_null_eqs(list(v)),
            base_eqs,
            lines,
            rng,
        )
        info["u"] = list(u)
        info["v"] = list(v)
        both_slices.append(info)
        print(
            f"  u={str(list(u)):18s} v={str(list(v)):18s} lin_dim={info['linear_dim']:2d} "
            f"qspan={info['qform_span_dim']:2d} qrank={info['quad_rank']:2d} "
            f"proj_dim={info['expected_proj_dim']:2d} max_dist={info['max_distinct_entries']:2d}"
        )

    out = {
        "v0": v0_info,
        "right_slices": right_slices,
        "both_slices": both_slices,
    }
    (out_dir / "rank3_algebra_slices.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
