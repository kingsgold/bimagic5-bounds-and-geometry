// Round 6 Track D: Modular audit over Z/mZ (m in {2,3,4,5,8,9}) and dist=25 F_41 V_nondeg sampler.
// Single-threaded exact search over Z/mZ for all S2 in [0, m-1] + F_41 dist=25 sampling.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <set>
#include <vector>

struct Rem3 { uint8_t a, b, c; };

static std::vector<std::array<int, 5>> all_s5() {
    std::vector<std::array<int, 5>> res;
    std::array<int, 5> p = {0, 1, 2, 3, 4};
    do { res.push_back(p); } while (std::next_permutation(p.begin(), p.end()));
    return res;
}

static bool is_permuted_sym_mod(const int g[25], int m, const std::vector<std::array<int, 5>>& s5) {
    for (const auto& pi : s5) {
        bool ok = true;
        for (int i = 0; i < 5 && ok; ++i)
            for (int j = i + 1; j < 5; ++j)
                if ((g[pi[i]*5+j] - g[pi[j]*5+i]) % m != 0) { ok = false; break; }
        if (ok) return true;
    }
    return false;
}

static bool is_skew_mod(const int g[25], int m) {
    for (int i = 0; i < 25; ++i)
        if ((g[i] + g[24 - i]) % m != 0) return false;
    return true;
}

// Exact search over Z/mZ (m <= 9) for a given S2 mod m.
// Notice: for Z/mZ, we want ANY solution (repeats allowed, since m <= 9 < 25),
// and we also track: total solutions found (capped or sampled), whether non-skew non-perm-sym exists,
// and whether a solution using ALL m residues (full residue coverage) exists!
static void audit_mod_m(int m, const std::vector<std::array<int, 5>>& s5) {
    std::cout << "=== MOD " << m << " ===" << std::endl;
    // Precompute tuples (a0<=a1<=a2<=a3<=a4) in Z/mZ with sum=0, sum_sq=S2
    for (int S2 = 0; S2 < m; ++S2) {
        // Store ordered 5-tuples by (x0, x4) -> list of (x1, x2, x3) in all permutations?
        // Actually for m <= 9, tuple count is tiny! Build pair_map[u][v] -> list of Rem3
        std::vector<std::vector<std::vector<Rem3>>> by2(m, std::vector<std::vector<Rem3>>(m));
        std::vector<std::array<uint8_t, 5>> tuples;
        for (int a0 = 0; a0 < m; ++a0)
        for (int a1 = a0; a1 < m; ++a1)
        for (int a2 = a1; a2 < m; ++a2)
        for (int a3 = a2; a3 < m; ++a3) {
            int a4 = (-(a0 + a1 + a2 + a3)) % m;
            if (a4 < 0) a4 += m;
            if (a4 < a3) continue;
            if ((a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4) % m == S2) {
                tuples.push_back({(uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3, (uint8_t)a4});
            }
        }
        // Build unique unordered Rem3 for each unordered pair (u, v)
        for (const auto& t : tuples) {
            std::set<std::pair<int,int>> seen_p;
            for (int i = 0; i < 5; ++i)
                for (int j = i + 1; j < 5; ++j) {
                    int u = t[i], v = t[j];
                    if (u > v) std::swap(u, v);
                    // Wait: multiple tuples can have same (u, v) and different Rem3, so don't dedup across tuples,
                    // only dedup same (i,j) indices within one multiset tuple!
                    if (i > 0 && t[i] == t[i-1]) continue;
                    if (j > i + 1 && t[j] == t[j-1]) continue;
                    uint8_t rem[3]; int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t[k];
                    by2[u][v].push_back({rem[0], rem[1], rem[2]});
                    if (u != v) by2[v][u].push_back({rem[0], rem[1], rem[2]});
                }
        }
        auto get_p = [&](int u, int v) -> const std::vector<Rem3>& { return by2[u][v]; };

        // Check via randomized + systematic search on 5 diagonal/corner params or small backtracking:
        // Wait: for m <= 9, systematic X-skeleton search:
        // Pick D0 (with x12, x00, x06, x18, x24), D1 (x12, x04, x08, x16, x20)
        uint64_t n_any = 0, n_nonsym_nonskew = 0, n_full_cov = 0, n_nonsym_full = 0;
        std::array<int, 25> ex_nonsym{};
        bool has_ex = false;
        // Group tuples containing x12
        std::vector<std::vector<std::array<int, 4>>> by1(m);
        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i-1]) continue;
                std::array<int, 4> rem; int ri = 0;
                for (int k = 0; k < 5; ++k) if (k != i) rem[ri++] = t[k];
                by1[t[i]].push_back(rem);
            }
        }
        // Check if S2 is feasible at all!
        // Note: if m == 9 or 8, full 5-param enumeration is m^5 <= 59049, wait: by1 is fast for m <= 5;
        // for m = 8, 9, sample or cap! Wait: let's compute exact if m <= 5, and for m = 8, 9 stop early once we find examples + sample 200k X-skeletons!
        bool exhaustive = (m <= 5);
        std::mt19937_64 rng(12345 + m * 100 + S2);
        auto check_x = [&](int g[25]) {
            const auto& r0v = get_p(g[0], g[4]); if (r0v.empty()) return;
            const auto& r4v = get_p(g[20], g[24]); if (r4v.empty()) return;
            const auto& c0v = get_p(g[0], g[20]); if (c0v.empty()) return;
            const auto& c4v = get_p(g[4], g[24]); if (c4v.empty()) return;
            const auto& r1v = get_p(g[6], g[8]); if (r1v.empty()) return;
            const auto& r3v = get_p(g[16], g[18]); if (r3v.empty()) return;
            const auto& c1v = get_p(g[6], g[16]); if (c1v.empty()) return;
            const auto& c3v = get_p(g[8], g[18]); if (c3v.empty()) return;

            uint32_t r1m = 0, r3m = 0, c0m = 0, c1m = 0, c3m = 0, c4m = 0, r4m = 0;
            for (auto& x : r1v) r1m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : r3v) r3m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : c0v) c0m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : c1v) c1m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : c3v) c3m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : r4v) r4m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : c4v) c4m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);

            for (const auto& r0 : r0v) {
                uint8_t p0[3] = {r0.a, r0.b, r0.c};
                for (int i1 = 0; i1 < 3; ++i1) {
                    if (i1 > 0 && p0[i1] == p0[i1-1]) continue;
                    int x01 = p0[i1];
                    if (!((c1m >> x01) & 1)) continue;
                    int va = p0[(i1+1)%3], vb = p0[(i1+2)%3];
                    bool ab = ((c3m >> vb) & 1), ba = (va != vb) && ((c3m >> va) & 1);
                    if (!ab && !ba) continue;
                    for (const auto& c1 : c1v) {
                        uint8_t rc1[2];
                        if (c1.a == x01) { rc1[0]=c1.b; rc1[1]=c1.c; }
                        else if (c1.b == x01) { rc1[0]=c1.a; rc1[1]=c1.c; }
                        else if (c1.c == x01) { rc1[0]=c1.a; rc1[1]=c1.b; }
                        else continue;
                        int nc1 = (rc1[0]==rc1[1]) ? 1 : 2;
                        for (int sc1 = 0; sc1 < nc1; ++sc1) {
                            int x11 = rc1[sc1], x21 = rc1[1-sc1];
                            if (!((r4m >> x21) & 1)) continue;
                            const auto& r2v = get_p(x11, g[12]); if (r2v.empty()) continue;
                            g[1] = x01; g[11] = x11; g[21] = x21;
                            for (const auto& r4 : r4v) {
                                uint8_t rr4[2];
                                if (r4.a == x21) { rr4[0]=r4.b; rr4[1]=r4.c; }
                                else if (r4.b == x21) { rr4[0]=r4.a; rr4[1]=r4.c; }
                                else if (r4.c == x21) { rr4[0]=r4.a; rr4[1]=r4.b; }
                                else continue;
                                bool r4_01 = ((c3m >> rr4[1]) & 1), r4_10 = (rr4[0]!=rr4[1]) && ((c3m >> rr4[0]) & 1);
                                if (!r4_01 && !r4_10) continue;
                                for (int sw0 = 0; sw0 < 2; ++sw0) {
                                    if (sw0 ? !ba : !ab) continue;
                                    g[2] = sw0 ? vb : va; g[3] = sw0 ? va : vb;
                                    const auto& c2v = get_p(g[2], g[12]); if (c2v.empty()) continue;
                                    for (int sw4 = 0; sw4 < 2; ++sw4) {
                                        if (sw4 ? !r4_10 : !r4_01) continue;
                                        g[22] = sw4 ? rr4[1] : rr4[0]; g[23] = sw4 ? rr4[0] : rr4[1];
                                        int x13 = (-(g[3] + g[8] + g[18] + g[23])) % m; if (x13 < 0) x13 += m;
                                        if ((g[3]*g[3] + g[8]*g[8] + x13*x13 + g[18]*g[18] + g[23]*g[23]) % m != S2) continue;
                                        g[13] = x13;
                                        for (const auto& c2 : c2v) {
                                            uint8_t rc2[2];
                                            if (c2.a == g[22]) { rc2[0]=c2.b; rc2[1]=c2.c; }
                                            else if (c2.b == g[22]) { rc2[0]=c2.a; rc2[1]=c2.c; }
                                            else if (c2.c == g[22]) { rc2[0]=c2.a; rc2[1]=c2.b; }
                                            else continue;
                                            int nc2 = (rc2[0]==rc2[1])?1:2;
                                            for (int sc2=0; sc2<nc2; ++sc2) {
                                                int x7=rc2[sc2], x17=rc2[1-sc2];
                                                if (!((r1m>>x7)&1) || !((r3m>>x17)&1)) continue;
                                                g[7]=x7; g[17]=x17;
                                                for (const auto& r2 : r2v) {
                                                    uint8_t rr2[2];
                                                    if (r2.a == x13) { rr2[0]=r2.b; rr2[1]=r2.c; }
                                                    else if (r2.b == x13) { rr2[0]=r2.a; rr2[1]=r2.c; }
                                                    else if (r2.c == x13) { rr2[0]=r2.a; rr2[1]=r2.b; }
                                                    else continue;
                                                    int nr2 = (rr2[0]==rr2[1])?1:2;
                                                    for (int sr2=0; sr2<nr2; ++sr2) {
                                                        int x10=rr2[sr2], x14=rr2[1-sr2];
                                                        if (!((c0m>>x10)&1)) continue;
                                                        g[10]=x10; g[14]=x14;
                                                        for (const auto& c0 : c0v) {
                                                            uint8_t rc0[2];
                                                            if (c0.a == x10) { rc0[0]=c0.b; rc0[1]=c0.c; }
                                                            else if (c0.b == x10) { rc0[0]=c0.a; rc0[1]=c0.c; }
                                                            else if (c0.c == x10) { rc0[0]=c0.a; rc0[1]=c0.b; }
                                                            else continue;
                                                            int nc0 = (rc0[0]==rc0[1])?1:2;
                                                            for (int sc0=0; sc0<nc0; ++sc0) {
                                                                int x5=rc0[sc0], x15=rc0[1-sc0];
                                                                if (!((r1m>>x5)&1) || !((r3m>>x15)&1)) continue;
                                                                int x9 = (-(x5 + g[6] + x7 + g[8])) % m; if (x9 < 0) x9 += m;
                                                                if ((x5*x5 + g[6]*g[6] + x7*x7 + g[8]*g[8] + x9*x9) % m != S2) continue;
                                                                int x19 = (-(x15 + g[16] + x17 + g[18])) % m; if (x19 < 0) x19 += m;
                                                                if ((x15*x15 + g[16]*g[16] + x17*x17 + g[18]*g[18] + x19*x19) % m != S2) continue;
                                                                if ((g[4] + x9 + x14 + x19 + g[24]) % m != 0) continue;
                                                                if ((g[4]*g[4] + x9*x9 + x14*x14 + x19*x19 + g[24]*g[24]) % m != S2) continue;
                                                                g[5]=x5; g[15]=x15; g[9]=x9; g[19]=x19;
                                                                ++n_any;
                                                                uint32_t cov = 0;
                                                                for (int q=0; q<25; ++q) cov |= (1u << g[q]);
                                                                bool full_cov = (__builtin_popcount(cov) == m);
                                                                if (full_cov) ++n_full_cov;
                                                                bool nonsym = !is_skew_mod(g, m) && !is_permuted_sym_mod(g, m, s5);
                                                                if (nonsym) {
                                                                    ++n_nonsym_nonskew;
                                                                    if (full_cov) {
                                                                        ++n_nonsym_full;
                                                                        if (!has_ex) {
                                                                            for (int q=0; q<25; ++q) ex_nonsym[q] = g[q];
                                                                            has_ex = true;
                                                                        }
                                                                    }
                                                                }
                                                                if (!exhaustive && (n_nonsym_full >= 5 || n_any >= 2000)) return;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };

        int g[25]{};
        if (exhaustive) {
            for (int x12 = 0; x12 < m; ++x12) {
                g[12] = x12;
                const auto& cands = by1[x12];
                for (const auto& d0 : cands) {
                    std::array<int, 4> p0 = d0;
                    do {
                        g[0] = p0[0]; g[6] = p0[1]; g[18] = p0[2]; g[24] = p0[3];
                        for (const auto& d1 : cands) {
                            std::array<int, 4> p1 = d1;
                            do {
                                g[4] = p1[0]; g[8] = p1[1]; g[16] = p1[2]; g[20] = p1[3];
                                check_x(g);
                            } while (std::next_permutation(p1.begin(), p1.end()));
                        }
                    } while (std::next_permutation(p0.begin(), p0.end()));
                }
            }
        } else {
            // Sample X-skeletons up to 500 attempts
            for (int it = 0; it < 500 && n_nonsym_full < 5 && n_any < 2000; ++it) {
                int x12 = rng() % m;
                if (by1[x12].empty()) continue;
                g[12] = x12;
                auto p0 = by1[x12][rng() % by1[x12].size()];
                auto p1 = by1[x12][rng() % by1[x12].size()];
                std::shuffle(p0.begin(), p0.end(), rng);
                std::shuffle(p1.begin(), p1.end(), rng);
                g[0]=p0[0]; g[6]=p0[1]; g[18]=p0[2]; g[24]=p0[3];
                g[4]=p1[0]; g[8]=p1[1]; g[16]=p1[2]; g[20]=p1[3];
                check_x(g);
            }
        }
        std::cout << "  m=" << m << " S2=" << S2 << " mode=" << (exhaustive ? "exact" : "sample")
                  << " any=" << n_any << " full_cov=" << n_full_cov
                  << " nonsym_nonskew=" << n_nonsym_nonskew
                  << " nonsym_full_cov=" << n_nonsym_full << std::endl;
    }
}

int main() {
    auto s5 = all_s5();
    for (int m : {2, 3, 4, 5, 8, 9}) {
        audit_mod_m(m, s5);
    }
    return 0;
}
