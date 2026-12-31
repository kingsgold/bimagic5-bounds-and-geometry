#!/usr/bin/env python3
"""Exact A4-lattice Eisenstein sieve for S2 in [100k, 500k] (all) and [2.5M, 5M] (1mod5, 2mod5)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np


def chi5(n: int) -> int:
    r = n % 5
    if r == 0:
        return 0
    return 1 if (r == 1 or r == 4) else -1


def sieve_a4_eisenstein(n_max: int) -> np.ndarray:
    """
    Compute the exact weight-2 Eisenstein series coefficients for A4 theta series:
    Theta_{A4}(q) = 1 + sum_{n>=1} r_{A4}(2n) q^n.
    Using r_{A4}(2n) = c1 * sum_{d|n} d * chi5(n/d) + c2 * sum_{d|n} d * chi5(d)
    Wait: we verify (c1, c2) directly against brute-force r_{A4}(2n) for n=1..15!
    """
    # Brute-force n=1..12 for (x0+x1+x2+x3+x4=0, sum x_i^2 = 2n)
    r_exact = [0] * 16
    for x0 in range(-6, 7):
        for x1 in range(-6, 7):
            for x2 in range(-6, 7):
                for x3 in range(-6, 7):
                    x4 = -(x0 + x1 + x2 + x3)
                    s2 = x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4
                    n = s2 // 2
                    if 1 <= n <= 15:
                        r_exact[n] += 1

    def s_a(n: int) -> int:
        # sum_{d|n} d * chi5(n//d)
        tot = 0
        for d in range(1, n + 1):
            if n % d == 0:
                tot += d * chi5(n // d)
        return tot

    def s_b(n: int) -> int:
        # sum_{d|n} d * chi5(d)
        tot = 0
        for d in range(1, n + 1):
            if n % d == 0:
                tot += d * chi5(d)
        return tot

    # Solve c1 * s_a(n) + c2 * s_b(n) = r_exact[n] from n=1,2
    a1, b1, y1 = s_a(1), s_b(1), r_exact[1]
    a2, b2, y2 = s_a(2), s_b(2), r_exact[2]
    det = a1 * b2 - a2 * b1
    c1 = (y1 * b2 - y2 * b1) // det
    c2 = (a1 * y2 - a2 * y1) // det
    for n in range(1, 16):
        pred = c1 * s_a(n) + c2 * s_b(n)
        assert pred == r_exact[n], f"Mismatch at n={n}: pred={pred} != exact={r_exact[n]}"

    print(f"Verified exact A4 theta identity: r_A4(2n) = {c1}*sum(d*chi5(n/d)) + {c2}*sum(d*chi5(d))")

    # Sieve up to n_max using numpy
    # Notice c1*d*chi5(n/d) + c2*d*chi5(d): for each divisor d, step m = k*d contributes d*(c1*chi5(k) + c2*chi5(d))
    scores = np.zeros(n_max + 1, dtype=np.int64)
    chi5_tbl = np.array([0, 1, -1, -1, 1], dtype=np.int64)
    for d in range(1, n_max + 1):
        cd = c2 * chi5_tbl[d % 5]
        # multiples k*d for k = 1 .. n_max // d
        m_max = n_max // d
        ks = np.arange(1, m_max + 1, dtype=np.int64)
        contrib = d * (c1 * chi5_tbl[ks % 5] + cd)
        scores[d : d * m_max + 1 : d] += contrib
    return scores


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    # Max n = S2/2:
    # For all [100k, 500k]: S2 <= 500,000 => n <= 250,000
    # For 1mod5/2mod5 [2.5M, 5M]: S2(X) <= 5,000,000 => n = S2(X)/2 <= 2,500,000
    # Wait: for mod5, tuples have x_i === r (mod 5)!
    # A 5-tuple (5k_i + r) has sum x_i = 0 <=> sum k_i = -r, and sum x_i^2 = S2(X).
    # What is the A4 density of S2(X) itself vs K2? Notice S2(X) = 5*(5*K2 - r^2),
    # and for x_i === r (mod 5), every vector in A4 with x_i === r (mod 5) has norm S2(X),
    # which is well-approximated by r_A4(S2(X)) (actually all A4 vectors with x === r*1 mod 5 lie in the coset r*w mod 5A4).
    # We'll rank by r_A4(S2) AND verify exact tuple counts in C++!
    scores = sieve_a4_eisenstein(2_500_000)

    # 1. Top S2 in [100k, 500k] (even S2)
    ns_all = np.arange(50_000, 250_001)
    vals_all = scores[ns_all]
    top_idx = np.argsort(vals_all)[-20:][::-1]
    top_all = [{"s2": int(2 * ns_all[i]), "r_A4": int(vals_all[i]), "ratio": float(vals_all[i]) / (2 * ns_all[i])} for i in top_idx]

    ratios_all = vals_all / (2.0 * ns_all)
    top_rat_idx = np.argsort(ratios_all)[-12:][::-1]
    top_all_ratio = [{"s2": int(2 * ns_all[i]), "r_A4": int(vals_all[i]), "ratio": float(ratios_all[i])} for i in top_rat_idx]

    # 2. 1mod5 S2 === 70 (mod 100) in [2.5M, 5M] => n = S2/2 === 35 (mod 50)
    ns_1m5 = np.arange(1_250_035, 2_500_000, 50)
    vals_1m5 = scores[ns_1m5]
    top_1m5_idx = np.argsort(vals_1m5)[-20:][::-1]
    top_1m5 = [{"s2": int(2 * ns_1m5[i]), "K2": int((2 * ns_1m5[i] + 5) // 25), "r_A4": int(vals_1m5[i]), "ratio": float(vals_1m5[i]) / (2 * ns_1m5[i])} for i in top_1m5_idx]

    ratios_1m5 = vals_1m5 / (2.0 * ns_1m5)
    top_1m5_rat_idx = np.argsort(ratios_1m5)[-10:][::-1]
    top_1m5_ratio = [{"s2": int(2 * ns_1m5[i]), "K2": int((2 * ns_1m5[i] + 5) // 25), "r_A4": int(vals_1m5[i]), "ratio": float(ratios_1m5[i])} for i in top_1m5_rat_idx]

    # 3. 2mod5 S2 === 30 (mod 100) in [2.5M, 5M] => n = S2/2 === 15 (mod 50)
    ns_2m5 = np.arange(1_250_015, 2_500_000, 50)
    vals_2m5 = scores[ns_2m5]
    top_2m5_idx = np.argsort(vals_2m5)[-20:][::-1]
    top_2m5 = [{"s2": int(2 * ns_2m5[i]), "K2": int((2 * ns_2m5[i] + 20) // 25), "r_A4": int(vals_2m5[i]), "ratio": float(vals_2m5[i]) / (2 * ns_2m5[i])} for i in top_2m5_idx]

    ratios_2m5 = vals_2m5 / (2.0 * ns_2m5)
    top_2m5_rat_idx = np.argsort(ratios_2m5)[-10:][::-1]
    top_2m5_ratio = [{"s2": int(2 * ns_2m5[i]), "K2": int((2 * ns_2m5[i] + 20) // 25), "r_A4": int(vals_2m5[i]), "ratio": float(ratios_2m5[i])} for i in top_2m5_rat_idx]

    out = {
        "all_100k_500k": {"top_count": top_all, "top_ratio": top_all_ratio},
        "1mod5_2.5M_5M": {"top_count": top_1m5, "top_ratio": top_1m5_ratio},
        "2mod5_2.5M_5M": {"top_count": top_2m5, "top_ratio": top_2m5_ratio},
    }
    (out_dir / "s2_ranking_r05.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("Top all [100k, 500k] count:", [x["s2"] for x in top_all[:8]])
    print("Top all [100k, 500k] ratio:", [x["s2"] for x in top_all_ratio[:8]])
    print("Top 1mod5 [2.5M, 5M] count:", [x["s2"] for x in top_1m5[:8]])
    print("Top 1mod5 [2.5M, 5M] ratio:", [x["s2"] for x in top_1m5_ratio[:8]])
    print("Top 2mod5 [2.5M, 5M] count:", [x["s2"] for x in top_2m5[:8]])
    print("Top 2mod5 [2.5M, 5M] ratio:", [x["s2"] for x in top_2m5_ratio[:8]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
