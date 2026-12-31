#!/usr/bin/env python3
"""Compute the exact elimination ideal of inv_5_minus in F_p[u3,u4,u5,u6] via block grevlex,
check the twisted cubic rank-drop locus, and count F_p points / 25-distinct points."""

from __future__ import annotations
import heapq
import time

from inv5_elim import build_inv5_basis_and_forms
from hilbert_gb import (
    hilbert_numerator,
    hilbert_poly_info,
    make_monic,
    mon_coprime,
    mon_div,
    mon_divides,
    mon_lcm,
    mon_mul,
)

def block_key(m: tuple[int, ...]) -> tuple[int, tuple[int, ...], int, tuple[int, ...]]:
    """Block elimination order: grevlex on (u0,u1,u2), then grevlex on (u3,u4,u5,u6)."""
    a = m[:3]
    b = m[3:]
    return (sum(a), tuple(-x for x in reversed(a)), sum(b), tuple(-x for x in reversed(b)))

def sub_scaled_block(a, b, mon_scale, c_scale, p):
    res = []
    i, j = 0, 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        ma, ca = a[i]
        mb = mon_mul(b[j][0], mon_scale)
        cb = (b[j][1] * c_scale) % p
        ka = block_key(ma)
        kb = block_key(mb)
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

def reduce_block(f, G, p):
    rem = []
    cur = list(f)
    while cur:
        lm, lc = cur[0]
        reduced = False
        for g in G:
            glm = g[0][0]
            if mon_divides(glm, lm):
                cur = sub_scaled_block(cur, g, mon_div(lm, glm), lc, p)
                reduced = True
                break
        if not reduced:
            rem.append((lm, lc))
            cur = cur[1:]
    return rem

def buchberger_block(gens, p, max_deg=20):
    G = []
    pairs = []
    def add_poly(f):
        f = make_monic(f, p)
        if not f:
            return
        t = len(G)
        lt_t = f[0][0]
        new_pairs = []
        for deg, L, i, j in pairs:
            if mon_divides(lt_t, L):
                if mon_lcm(G[i][0][0], lt_t) != L and mon_lcm(G[j][0][0], lt_t) != L:
                    continue
            new_pairs.append((deg, L, i, j))
        pairs.clear()
        for item in new_pairs:
            heapq.heappush(pairs, item)
        cand = []
        for i in range(t):
            L = mon_lcm(G[i][0][0], lt_t)
            cand.append((sum(L), L, i, mon_coprime(G[i][0][0], lt_t)))
        keep = []
        for idx, (deg, L, i, cop) in enumerate(cand):
            drop = False
            for idx2, (deg2, L2, i2, cop2) in enumerate(cand):
                if idx2 != idx and mon_divides(L2, L):
                    if L2 != L or (cop2 and not cop) or (cop2 == cop and i2 < i):
                        drop = True
                        break
            if not drop and not cop:
                keep.append((deg, L, i, t))
        G.append(f)
        for deg, L, i, j in keep:
            heapq.heappush(pairs, (deg, L, i, j))

    for g in gens:
        r = reduce_block(make_monic(g, p), G, p)
        if r:
            add_poly(r)
    complete = True
    while pairs:
        deg, L, i, j = heapq.heappop(pairs)
        if deg > max_deg:
            complete = False
            break
        g1, g2 = G[i], G[j]
        m1, m2 = g1[0][0], g2[0][0]
        s1, s2 = mon_div(L, m1), mon_div(L, m2)
        a = [(mon_mul(m, s1), c) for m, c in g1[1:]]
        sp = sub_scaled_block(a, g2[1:], s2, 1, p)
        r = reduce_block(sp, G, p)
        if r:
            add_poly(r)
    return G, complete

def main() -> None:
    p_mod = 1000003
    B, mats = build_inv5_basis_and_forms()
    gens = []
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
        items = sorted(d.items(), key=lambda kv: block_key(kv[0]), reverse=True)
        gens.append(items)

    t0 = time.time()
    G, ok = buchberger_block(gens, p_mod, max_deg=14)
    dt = time.time() - t0
    print(f"Block elimination over F_{p_mod}: complete={ok}, |G|={len(G)}, time={dt:.3f}s")

    elim = [g for g in G if all(m[0] == 0 and m[1] == 0 and m[2] == 0 for m, _ in g)]
    print(f"Eliminated basis in F_p[u3,u4,u5,u6]: {len(elim)} generators")
    for idx, g in enumerate(elim):
        degs = sorted({sum(m) for m, _ in g})
        print(f"  elim[{idx}]: deg={degs}, terms={len(g)}, lead={g[0][0][3:]}")

    # Compute Hilbert series of elim in P^3
    if ok:
        leads4 = [g[0][0][3:] for g in elim]
        num4 = hilbert_numerator(leads4, 4)
        info4 = hilbert_poly_info(num4, 4)
        print("Eliminated curve in P^3 Hilbert info:", info4)

    # Also check intersection of inv_5_minus with the twisted cubic locus (<M0,M1,M2>)!
    # We can check directly by adding M0, M1, M2 to inv5_gens!
    # Wait: let's check if ANY point on the twisted cubic lies in inv_5_minus!
    # Let's build M0, M1, M2 in 7 variables:
    from inv5_elim import poly_add, poly_mul, poly_scale, poly_var, poly_zero, poly_primitive_int
    w = [poly_var(3 + i, 7) for i in range(4)]
    L = [[poly_zero() for _ in range(3)] for _ in range(2)]
    for r, oname in enumerate(["O1", "O2"]):
        M = mats[oname]
        for j in range(3):
            p = poly_zero()
            for k in range(4):
                c = M[j][3 + k]
                if c != 0:
                    p = poly_add(p, poly_scale(w[k], c))
            L[r][j] = p
    M0 = poly_primitive_int(poly_add(poly_mul(L[0][1], L[1][2]), poly_mul(L[0][2], L[1][1]), -1))[0]
    M1 = poly_primitive_int(poly_add(poly_mul(L[0][2], L[1][0]), poly_mul(L[0][0], L[1][2]), -1))[0]
    M2 = poly_primitive_int(poly_add(poly_mul(L[0][0], L[1][1]), poly_mul(L[0][1], L[1][0]), -1))[0]

    tc_gens = list(gens)
    for mp in (M0, M1, M2):
        d = {k: int(v) % p_mod for k, v in mp.items() if int(v) % p_mod != 0}
        tc_gens.append(sorted(d.items(), key=lambda kv: block_key(kv[0]), reverse=True))
    G_tc, ok_tc = buchberger_block(tc_gens, p_mod, max_deg=12)
    # Check Hilbert info of G_tc (note: block_key is also a valid monomial order!)
    from hilbert_gb import buchberger_grevlex, poly_from_dict_modp
    tc_grev = [poly_from_dict_modp(dict(g), p_mod) for g in tc_gens]
    G_tc_g, ok_tc_g = buchberger_grevlex(tc_grev, p_mod, max_deg=12)
    info_tc = hilbert_poly_info(hilbert_numerator([g[0][0] for g in G_tc_g], 7), 7)
    print(f"\nIntersection of inv_5_minus with rank-drop twisted cubic: complete={ok_tc_g}, info={info_tc}")

if __name__ == "__main__":
    main()
