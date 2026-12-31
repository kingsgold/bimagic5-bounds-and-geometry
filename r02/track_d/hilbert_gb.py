#!/usr/bin/env python3
"""Exact grevlex Groebner basis and Hilbert series over F_p for inv_5_minus, eliminated P^3, and V_skew."""

from __future__ import annotations
import json
import math
from pathlib import Path
import time

from explore_inv5 import BASELINE_PATH
from inv5_elim import build_inv5_basis_and_forms, poly_add, poly_mul, poly_scale, poly_var, poly_zero

# Represent multivariate polynomial over F_p as sorted list of (monomial_tuple, coeff)
# ordered DESCENDING by grevlex!
# grevlex: compare (sum(a), tuple(-x for x in reversed(a)))? Wait:
# Standard grevlex: deg(a) > deg(b), or deg(a)==deg(b) and the LAST nonzero entry of (a - b) is NEGATIVE!
# i.e. key(a) = (sum(a), tuple(-x for x in reversed(a))) -> larger key is greater in grevlex!
# Let's verify: for n=3 (x,y,z):
# x=(1,0,0) -> (1, (0,0,-1))
# y=(0,1,0) -> (1, (0,-1,0))
# z=(0,0,1) -> (1, (-1,0,0))
# Since (0,0,-1) > (0,-1,0) > (-1,0,0), we have x > y > z.
# And for deg 2: x^2=(2,0,0,-2), xy=(2,0,-1,-1), y^2=(2,0,-2,0), xz=(2,-1,0,-1), yz=(2,-1,-1,0), z^2=(2,-2,0,0)
# Wait: xy=(2, (0,-1,-1)) vs x^2=(2, (0,0,-2)): (0,0,-2) > (0,-1,-1) => x^2 > xy.
# y^2=(2, (0,-2,0)) vs xz=(2, (-1,0,-1)): (0,-2,0) > (-1,0,-1) => y^2 > xz! That IS exact grevlex!

def grevlex_key(m: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    return (sum(m), tuple(-x for x in reversed(m)))

def mon_lcm(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(max(x, y) for x, y in zip(a, b))

def mon_divides(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """True if a divides b."""
    return all(x <= y for x, y in zip(a, b))

def mon_div(b: tuple[int, ...], a: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(y - x for x, y in zip(a, b))

def mon_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(x + y for x, y in zip(a, b))

def mon_coprime(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    return all(x == 0 or y == 0 for x, y in zip(a, b))

def poly_from_dict_modp(d: dict[tuple[int, ...], int], p: int) -> list[tuple[tuple[int, ...], int]]:
    items = [(m, int(c) % p) for m, c in d.items() if int(c) % p != 0]
    items.sort(key=lambda kv: grevlex_key(kv[0]), reverse=True)
    return items

def make_monic(poly: list[tuple[tuple[int, ...], int]], p: int) -> list[tuple[tuple[int, ...], int]]:
    if not poly:
        return []
    inv = pow(poly[0][1], p - 2, p)
    return [(m, (c * inv) % p) for m, c in poly]

def poly_sub_scaled_mon(
    a: list[tuple[tuple[int, ...], int]],
    b: list[tuple[tuple[int, ...], int]],
    mon_scale: tuple[int, ...],
    c_scale: int,
    p: int,
) -> list[tuple[tuple[int, ...], int]]:
    """Compute a - c_scale * mon_scale * b mod p."""
    res: list[tuple[tuple[int, ...], int]] = []
    i, j = 0, 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        ma, ca = a[i]
        mb = mon_mul(b[j][0], mon_scale)
        cb = (b[j][1] * c_scale) % p
        ka = grevlex_key(ma)
        kb = grevlex_key(mb)
        if ka > kb:
            res.append((ma, ca))
            i += 1
        elif kb > ka:
            nc = (-cb) % p
            if nc != 0:
                res.append((mb, nc))
            j += 1
        else:
            nc = (ca - cb) % p
            if nc != 0:
                res.append((ma, nc))
            i += 1
            j += 1
    while i < na:
        res.append(a[i])
        i += 1
    while j < nb:
        mb = mon_mul(b[j][0], mon_scale)
        nc = (-b[j][1] * c_scale) % p
        if nc != 0:
            res.append((mb, nc))
        j += 1
    return res

def poly_reduce(
    f: list[tuple[tuple[int, ...], int]],
    G: list[list[tuple[tuple[int, ...], int]]],
    p: int,
) -> list[tuple[tuple[int, ...], int]]:
    """Full reduction (not just top-reduction) modulo G."""
    rem: list[tuple[tuple[int, ...], int]] = []
    cur = list(f)
    while cur:
        lm, lc = cur[0]
        reduced = False
        for g in G:
            glm = g[0][0]
            if mon_divides(glm, lm):
                # g is monic
                scale_m = mon_div(lm, glm)
                cur = poly_sub_scaled_mon(cur, g, scale_m, lc, p)
                reduced = True
                break
        if not reduced:
            rem.append((lm, lc))
            cur = cur[1:]
    return rem

def spol_reduce(
    g1: list[tuple[tuple[int, ...], int]],
    g2: list[tuple[tuple[int, ...], int]],
    G: list[list[tuple[tuple[int, ...], int]]],
    p: int,
) -> list[tuple[tuple[int, ...], int]]:
    m1 = g1[0][0]
    m2 = g2[0][0]
    L = mon_lcm(m1, m2)
    s1 = mon_div(L, m1)
    s2 = mon_div(L, m2)
    # Since g1, g2 are monic, top term cancels:
    # s1 * g1[1:] - s2 * g2[1:]
    a = [(mon_mul(m, s1), c) for m, c in g1[1:]]
    sp = poly_sub_scaled_mon(a, g2[1:], s2, 1, p)
    return poly_reduce(sp, G, p)

def buchberger_grevlex(
    gens: list[list[tuple[tuple[int, ...], int]]],
    p: int,
    max_deg: int = 20,
) -> tuple[list[list[tuple[tuple[int, ...], int]]], bool]:
    """Gebauer-Moeller Buchberger algorithm for homogeneous ideals in grevlex."""
    G: list[list[tuple[tuple[int, ...], int]]] = []
    # pairs stored as (lcm_deg, lcm_mon, i, j)
    import heapq
    pairs: list[tuple[int, tuple[int, ...], int, int]] = []

    def add_poly(f):
        f = make_monic(f, p)
        if not f:
            return
        t = len(G)
        lt_t = f[0][0]
        # Gebauer-Moeller update!
        # B_new: filter existing pairs (i, j) where lt_t | lcm(i, j) and lcm(i,t) != lcm(i,j) and lcm(j,t) != lcm(i,j)
        new_pairs = []
        for deg, L, i, j in pairs:
            if mon_divides(lt_t, L):
                Li = mon_lcm(G[i][0][0], lt_t)
                Lj = mon_lcm(G[j][0][0], lt_t)
                if Li != L and Lj != L:
                    continue
            new_pairs.append((deg, L, i, j))
        pairs.clear()
        for item in new_pairs:
            heapq.heappush(pairs, item)

        # New pairs (i, t)
        cand = []
        for i in range(t):
            L = mon_lcm(G[i][0][0], lt_t)
            cand.append((sum(L), L, i, mon_coprime(G[i][0][0], lt_t)))

        # Filter cand by Buchberger criteria
        keep = []
        for idx, (deg, L, i, cop) in enumerate(cand):
            # Drop if another k has L_kt dividing L (and if equal, k < i or coprime priority)
            drop = False
            for idx2, (deg2, L2, i2, cop2) in enumerate(cand):
                if idx2 == idx:
                    continue
                if mon_divides(L2, L):
                    if L2 != L or (cop2 and not cop) or (cop2 == cop and i2 < i):
                        drop = True
                        break
            if not drop and not cop:
                keep.append((deg, L, i, t))

        G.append(f)
        for deg, L, i, j in keep:
            heapq.heappush(pairs, (deg, L, i, j))

    # Sort generators by degree
    for g in sorted([make_monic(x, p) for x in gens if x], key=lambda f: sum(f[0][0])):
        r = poly_reduce(g, G, p)
        if r:
            add_poly(r)

    complete = True
    while pairs:
        deg, L, i, j = heapq.heappop(pairs)
        if deg > max_deg:
            complete = False
            break
        r = spol_reduce(G[i], G[j], G, p)
        if r:
            add_poly(r)

    if not complete:
        return G, False

    # Minimalize and inter-reduce G
    minimal: list[list[tuple[tuple[int, ...], int]]] = []
    for i, g in enumerate(G):
        lm = g[0][0]
        if any(j != i and mon_divides(G[j][0][0], lm) for j in range(len(G))):
            continue
        minimal.append(g)
    minimal.sort(key=lambda f: grevlex_key(f[0][0]))

    reduced: list[list[tuple[tuple[int, ...], int]]] = []
    for i, g in enumerate(minimal):
        others = [minimal[j] for j in range(len(minimal)) if j != i]
        r = make_monic(poly_reduce(g, others, p), p)
        reduced.append(r)
    return reduced, True

def hilbert_numerator(lead_mons: list[tuple[int, ...]], nvars: int) -> list[int]:
    """Compute numerator H(t) of Hilbert series H(t)/(1-t)^nvars for monomial ideal <lead_mons>.
    Uses recursive exact inclusion/splitting: I + <m> => HS(I) - t^deg(m) HS(I : m).
    """
    # Minimize monomial generators
    mons = sorted(set(lead_mons), key=lambda m: (sum(m), m))
    min_mons: list[tuple[int, ...]] = []
    for m in mons:
        if not any(mon_divides(x, m) for x in min_mons):
            min_mons.append(m)

    def poly_add_int(a: list[int], b: list[int], sign: int = 1, shift: int = 0) -> list[int]:
        n = max(len(a), len(b) + shift)
        res = [0] * n
        for i, v in enumerate(a):
            res[i] += v
        for i, v in enumerate(b):
            res[i + shift] += sign * v
        while res and res[-1] == 0:
            res.pop()
        return res

    def hs_num(gens: list[tuple[int, ...]]) -> list[int]:
        if not gens:
            return [1]
        if any(sum(m) == 0 for m in gens):
            return []
        # Check if all generators are pure powers or single variables -> fast base case!
        if all(sum(1 for e in m if e > 0) <= 1 for m in gens):
            # Product of (1 - t^{d_i}) for each variable with pure power x_i^{d_i}
            num = [1]
            for v in range(nvars):
                degs = [m[v] for m in gens if m[v] > 0]
                if degs:
                    d = min(degs)
                    # multiply num by (1 - t^d)
                    num = poly_add_int(num, num, sign=-1, shift=d)
            return num
        # Pick pivot variable appearing in most monomials (or smallest power)
        # Standard Bayer-Stillman pivot: take a non-pure-power monomial m, split by (gens without m) vs (colon by m)
        # Or split on variable x_v: gens = gens_without_xv + xv * ... Wait:
        # Splitting on last monomial m: hs(gens) = hs(gens[:-1]) - t^deg(m) * hs(colon(gens[:-1], m))
        # Better: pick a variable v that divides at least 2 generators (or appears with non-minimal exponent),
        # or split on a variable x_v: hs(I) = hs(I|_{x_v=0})? No: exact sequence 0 -> R/(I:x_v)(-1) -> R/I -> R/(I + <x_v>) -> 0
        # Wait: HS(R/I) = HS(R/(I + <x_v>)) + t * HS(R/(I : x_v))!
        # That's Bayer-Stillman! When x_v is chosen, (I + <x_v>) drops all monomials with x_v > 0 and leaves x_v in gens;
        # Wait: for I + <x_v>, in R/(I+<x_v>) it's (1 - t) * HS in (nvars-1) variables!
        # Let's just use m-splitting when len(gens) is small, or x_v splitting!
        # Actually, m-splitting: I = I' + <m>:
        # I' : m has generators { lcm(g, m)/m : g in I' }, minimized!
        m = gens[-1]
        rest = gens[:-1]
        # compute colon = minimal(lcm(g, m)/m for g in rest)
        colon_raw = [tuple(max(g[k], m[k]) - m[k] for k in range(nvars)) for g in rest]
        colon_raw.sort(key=lambda x: (sum(x), x))
        colon = []
        for c in colon_raw:
            if not any(mon_divides(x, c) for x in colon):
                colon.append(c)
        return poly_add_int(hs_num(rest), hs_num(colon), sign=-1, shift=sum(m))

    return hs_num(min_mons)

def hilbert_poly_info(num: list[int], nvars: int) -> dict:
    """From H(t)/(1-t)^nvars, simplify (1-t)^k factors and extract dim, deg, arithmetic genus."""
    # Divide num(t) by (1 - t) as many times as possible
    p = list(num)
    k = 0
    while p and sum(p) == 0:
        # Synthetic division by (t - 1), wait: divide by (1 - t) = -(t - 1)
        # If p(t) = (1 - t) q(t), then q[0] = p[0], q[i] = p[i] + q[i-1]
        q = []
        carry = 0
        for c in p[:-1]:
            carry = c + carry
            q.append(carry)
        assert p[-1] + carry == 0
        while q and q[-1] == 0:
            q.pop()
        p = q
        k += 1
    krull_dim = nvars - k  # affine Krull dim; projective dim = krull_dim - 1
    proj_dim = krull_dim - 1
    deg = sum(p)
    # Hilbert series is p(t) / (1 - t)^krull_dim
    # For projective dim d = proj_dim: Hilbert polynomial P(z) = sum_{i=0..len(p)-1} p[i] * C(z - i + d, d)
    # Evaluate P(0) = (-1)^d * arith_genus? Wait: chi(O_X) = P(0), and for a curve (d=1), p_a = 1 - P(0)!
    def comb(n: int, r: int) -> int:
        if r < 0:
            return 0
        if r == 0:
            return 1
        num_c = 1
        den_c = 1
        for i in range(r):
            num_c *= (n - i)
            den_c *= (i + 1)
        return num_c // den_c
    p0 = sum(c * comb(-i + proj_dim, proj_dim) for i, c in enumerate(p)) if proj_dim >= 0 else 0
    return {
        "numerator_full": num,
        "reduced_numerator": p,
        "affine_dim": krull_dim,
        "proj_dim": proj_dim,
        "degree": deg,
        "hilbert_poly_at_0": p0,
        "arith_genus_if_curve": (1 - p0) if proj_dim == 1 else None,
    }

def main() -> None:
    p_mod = 1000003
    B, mats = build_inv5_basis_and_forms()
    # 1. inv_5_minus: 5 quadrics in P^6
    inv5_gens = []
    for name in ["E1", "E2", "E3", "O1", "O2"]:
        M = mats[name]
        d = {}
        for i in range(7):
            for j in range(i, 7):
                c = M[i][j] if i == j else 2 * M[i][j]
                if c % p_mod != 0:
                    exp = [0] * 7
                    exp[i] += 1
                    exp[j] += 1
                    d[tuple(exp)] = c % p_mod
        inv5_gens.append(poly_from_dict_modp(d, p_mod))

    t0 = time.time()
    G_inv5, ok = buchberger_grevlex(inv5_gens, p_mod, max_deg=20)
    dt = time.time() - t0
    leads = [g[0][0] for g in G_inv5]
    num = hilbert_numerator(leads, 7)
    info = hilbert_poly_info(num, 7)
    print(f"inv_5_minus over F_{p_mod}: complete={ok}, |G|={len(G_inv5)}, max_deg={max(sum(m) for m in leads)}, time={dt:.3f}s")
    print("  Hilbert info:", info)

    # 2. Check V_skew: 6 quadrics in P^7 (from skew_core_analysis or baseline)
    base = json.loads(BASELINE_PATH.read_text())
    lines = [ln["indices"] for ln in base["lines"]]
    # Use V_skew basis from baseline_algebra.json
    skew_basis = base["skew_centrosymmetric"]["basis_8x25"]
    # Independent lines in V_skew: R0, R1, R2, C0, C1, C2, D0, D1 (8 lines -> 7 diffs, rank 6)
    # 6 independent diff forms: R0-R2, R1-R2, C0-R2, C1-R2, D0-R2, D1-R2 (plus C2-R2 is dependent)
    skew_diffs = [(0, 2), (1, 2), (5, 2), (6, 2), (7, 2), (10, 2), (11, 2)]
    skew_gens = []
    for l1, l2 in skew_diffs:
        d = {}
        for i in range(8):
            for j in range(i, 8):
                val = sum(skew_basis[i][c] * skew_basis[j][c] for c in lines[l1]) - sum(skew_basis[i][c] * skew_basis[j][c] for c in lines[l2])
                c = val if i == j else 2 * val
                if c % p_mod != 0:
                    exp = [0] * 8
                    exp[i] += 1
                    exp[j] += 1
                    d[tuple(exp)] = c % p_mod
        skew_gens.append(poly_from_dict_modp(d, p_mod))

    t0 = time.time()
    G_skew, ok_s = buchberger_grevlex(skew_gens, p_mod, max_deg=14)
    dt = time.time() - t0
    leads_s = [g[0][0] for g in G_skew]
    num_s = hilbert_numerator(leads_s, 8)
    info_s = hilbert_poly_info(num_s, 8)
    print(f"\nV_skew over F_{p_mod}: complete={ok_s}, |G|={len(G_skew)}, max_deg={max(sum(m) for m in leads_s)}, time={dt:.3f}s")
    print("  Hilbert info:", info_s)

if __name__ == "__main__":
    main()
