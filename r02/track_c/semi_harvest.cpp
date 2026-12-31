#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

struct PairUV {
    int16_t u;
    int16_t v;
};

struct Mask120 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    inline void set(int idx) {
        if (idx < 64) lo |= (1ULL << idx);
        else hi |= (1ULL << (idx - 64));
    }
    inline bool test(int idx) const {
        if (idx < 64) return (lo >> idx) & 1ULL;
        return (hi >> (idx - 64)) & 1ULL;
    }
    inline bool any() const { return (lo | hi) != 0; }
};

struct TransversalTables {
    std::array<std::array<int, 5>, 120> perms{};
    std::array<Mask120, 120> adj_221{}; // 1 fixed point + two 2-cycles (mappable to D0, D1)
    std::array<Mask120, 120> adj_41{};  // 1 fixed point + one 4-cycle
};

static TransversalTables build_transversal_tables() {
    TransversalTables T;
    std::array<int, 5> p = {0, 1, 2, 3, 4};
    int idx = 0;
    do {
        T.perms[idx++] = p;
    } while (std::next_permutation(p.begin(), p.end()));

    for (int i = 0; i < 120; ++i) {
        for (int j = 0; j < 120; ++j) {
            if (i == j) continue;
            int inv2[5];
            for (int r = 0; r < 5; ++r) inv2[T.perms[j][r]] = r;
            int q[5];
            int fp = 0;
            for (int r = 0; r < 5; ++r) {
                q[r] = inv2[T.perms[i][r]];
                if (q[r] == r) fp++;
            }
            if (fp != 1) continue;
            bool is_involution = true;
            for (int r = 0; r < 5; ++r) {
                if (q[q[r]] != r) {
                    is_involution = false;
                    break;
                }
            }
            if (is_involution) T.adj_221[i].set(j);
            else T.adj_41[i].set(j);
        }
    }
    return T;
}

static void permute_221_to_diags(const TransversalTables& T, int i, int j,
                                 const int64_t g[5][5], int64_t out[5][5]) {
    const auto& p1 = T.perms[i];
    const auto& p2 = T.perms[j];
    int inv2[5];
    for (int r = 0; r < 5; ++r) inv2[p2[r]] = r;
    int q[5];
    for (int r = 0; r < 5; ++r) q[r] = inv2[p1[r]];

    int r_star = -1;
    int cyc_a[2], cyc_b[2], nc = 0;
    bool used[5] = {false};
    for (int r = 0; r < 5; ++r) {
        if (q[r] == r) {
            r_star = r;
            used[r] = true;
        } else if (!used[r]) {
            cyc_a[nc] = r;
            cyc_b[nc] = q[r];
            used[r] = true;
            used[q[r]] = true;
            nc++;
        }
    }
    int row_p[5] = {cyc_a[0], cyc_a[1], r_star, cyc_b[1], cyc_b[0]};
    int col_p[5];
    for (int r = 0; r < 5; ++r) col_p[r] = p1[row_p[r]];

    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c)
            out[r][c] = g[row_p[r]][col_p[c]];
}

static bool check_25_distinct(const int64_t g[5][5]) {
    int64_t vals[25];
    int k = 0;
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c)
            vals[k++] = g[r][c];
    std::sort(vals, vals + 25);
    for (int i = 1; i < 25; ++i)
        if (vals[i] == vals[i - 1]) return false;
    return true;
}

static int64_t grid_gcd(const int64_t g[5][5]) {
    int64_t d = 0;
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c)
            d = std::gcd(d, std::abs(g[r][c]));
    return d;
}

static bool verify_semi_bimagic_exact(const int64_t g[5][5], int64_t S2) {
    for (int r = 0; r < 5; ++r) {
        int64_t s1 = 0, s2 = 0;
        for (int c = 0; c < 5; ++c) { s1 += g[r][c]; s2 += g[r][c] * g[r][c]; }
        if (s1 != 0 || s2 != S2) return false;
    }
    for (int c = 0; c < 5; ++c) {
        int64_t s1 = 0, s2 = 0;
        for (int r = 0; r < 5; ++r) { s1 += g[r][c]; s2 += g[r][c] * g[r][c]; }
        if (s1 != 0 || s2 != S2) return false;
    }
    return true;
}

// Check if any symmetry equivalent in the inv_4 orbit yields an inv_5_minus (dim 7) grid
static bool has_inv5_dim7_in_orbit(int64_t a, int64_t b, int64_t d, int64_t e,
                                   int64_t h, int64_t iv, int64_t k, int64_t l) {
    // Symmetries on (a,b,d,e,h,i,k,l):
    // C0<->C1: a<->b, h<->i
    // C3<->C4: d<->e, k<->l
    // R3<->R4: (h,i,k,l) -> (-i,-h,-l,-k)
    // R0<->R1: (a,b,d,e) -> (-b,-a,-e,-d)
    // inv5 D0 condition: x00 - x11 + x33 - x44 = 0, which after col(0,3,2,1,4) is a - e + i - k = 0
    // Also transpose swaps (b<->-b?, actually T maps (a,b,d,e,h,i,k,l) -> (a,d,b,e,h,k,i,l)?)
    // Wait: let's check both direct and transposed!
    for (int tr = 0; tr < 2; ++tr) {
        int64_t ta = a, tb = tr ? -b : b, td = tr ? h : d, te = tr ? -iv : e;
        int64_t th = tr ? d : h, ti = tr ? -e : iv, tk = k, tl = tr ? -l : l;
        for (int s0 = 0; s0 < 2; ++s0) {
            int64_t A = s0 ? tb : ta;
            int64_t I0 = s0 ? th : ti;
            for (int s1 = 0; s1 < 2; ++s1) {
                int64_t E = s1 ? td : te;
                int64_t K = s1 ? tl : tk;
                for (int r01 = 0; r01 < 2; ++r01) {
                    int64_t A2 = r01 ? - (s0 ? ta : tb) : A;
                    int64_t E2 = r01 ? - (s1 ? te : td) : E;
                    for (int r34 = 0; r34 < 2; ++r34) {
                        int64_t I2 = r34 ? - (s0 ? ti : th) : I0;
                        int64_t K2 = r34 ? - (s1 ? tk : tl) : K;
                        if (A2 - E2 + I2 - K2 == 0) return true;
                    }
                }
            }
        }
    }
    return false;
}

static std::string grid_to_json(const int64_t g[5][5]) {
    std::ostringstream oss;
    oss << "[";
    for (int r = 0; r < 5; ++r) {
        oss << "[";
        for (int c = 0; c < 5; ++c) oss << g[r][c] << (c < 4 ? "," : "");
        oss << "]" << (r < 4 ? "," : "");
    }
    oss << "]";
    return oss.str();
}

struct HitGrid {
    int matches;
    int s1_matches;
    int s2_matches;
    int64_t N;
    int64_t S2;
    int64_t gap;
    int p1;
    int p2;
    std::array<std::array<int64_t, 5>, 5> permuted_grid;
    std::array<std::array<int64_t, 5>, 5> raw_inv4_grid;
};

int main(int argc, char** argv) {
    int64_t N_MAX = 100000;
    if (argc >= 2) N_MAX = std::stoll(argv[1]);
    std::string out_json = "semi_harvest_results.json";
    if (argc >= 3) out_json = argv[2];
    bool unbroken = false;
    if (argc >= 4 && std::string(argv[3]) == "--unbroken") unbroken = true;

    auto t0 = std::chrono::steady_clock::now();
    const TransversalTables T = build_transversal_tables();

    const int64_t M_MAX = 4 * N_MAX;
    std::vector<int32_t> cnt(M_MAX + 1, 0);
    int32_t lim_uv = (int32_t)std::sqrt((double)M_MAX) + 1;
    for (int32_t u = 0; u <= lim_uv; ++u) {
        int64_t u2 = (int64_t)u * u;
        if (2 * u2 > M_MAX) break;
        for (int32_t v = u; ; ++v) {
            int64_t s = u2 + (int64_t)v * v;
            if (s > M_MAX) break;
            cnt[s]++;
        }
    }
    std::vector<int32_t> offset(M_MAX + 2, 0);
    for (int64_t m = 0; m <= M_MAX; ++m) offset[m + 1] = offset[m] + cnt[m];
    std::vector<PairUV> pairs_uv(offset[M_MAX + 1]);
    std::vector<int32_t> cur_pos = offset;
    for (int32_t u = 0; u <= lim_uv; ++u) {
        int64_t u2 = (int64_t)u * u;
        if (2 * u2 > M_MAX) break;
        for (int32_t v = u; ; ++v) {
            int64_t s = u2 + (int64_t)v * v;
            if (s > M_MAX) break;
            pairs_uv[cur_pos[s]++] = {(int16_t)u, (int16_t)v};
        }
    }

    std::vector<int32_t> sq_root(M_MAX + 1, -1);
    for (int32_t r = 0; (int64_t)r * r <= M_MAX; ++r) sq_root[(int64_t)r * r] = r;

    int64_t n_with_ge2_reps = 0;
    int64_t semi_total = 0;
    int64_t semi_prim = 0;
    int64_t semi_inv5_dim7 = 0;
    int64_t count_24 = 0;
    int64_t count_23 = 0;
    int64_t count_23_41 = 0;
    int64_t count_22_221_prim = 0;

    std::vector<HitGrid> hits_24;
    std::vector<HitGrid> hits_23;
    std::vector<HitGrid> hits_23_41;
    std::vector<HitGrid> top_22_prim; // lowest gap primitive 22/24 (2,2,1)
    const size_t MAX_TOP_22 = 500;
    int64_t best_22_gap = (1LL << 60);

    std::vector<std::string> prim_semi_json; // collect diverse primitive semi-bimagic squares (up to 300)

    for (int64_t N = 1; N <= N_MAX; ++N) {
        std::vector<PairUV> pos_pairs;
        for (int32_t idx = offset[N]; idx < offset[N + 1]; ++idx) {
            const auto& pr = pairs_uv[idx];
            if (pr.u > 0 && pr.u < pr.v) pos_pairs.push_back(pr);
        }
        int kp = (int)pos_pairs.size();
        if (kp < 2) continue;
        n_with_ge2_reps++;

        int64_t S2 = 2 * N;
        struct Cfg { int64_t Ac, Aj, Af, Ag; };
        std::vector<Cfg> cfgs;
        if (!unbroken) {
            for (int p0 = 0; p0 < kp; ++p0) {
                for (int p1 = p0 + 1; p1 < kp; ++p1) {
                    cfgs.push_back({pos_pairs[p0].u, pos_pairs[p0].v, pos_pairs[p1].u, pos_pairs[p1].v});
                }
            }
        } else {
            for (int p0 = 0; p0 < kp; ++p0) {
                for (int p1 = 0; p1 < kp; ++p1) {
                    if (p0 == p1) continue;
                    for (int sw0 = 0; sw0 < 2; ++sw0) {
                        int64_t u0 = sw0 ? pos_pairs[p0].v : pos_pairs[p0].u;
                        int64_t v0 = sw0 ? pos_pairs[p0].u : pos_pairs[p0].v;
                        for (int sw1 = 0; sw1 < 2; ++sw1) {
                            int64_t u1 = sw1 ? pos_pairs[p1].v : pos_pairs[p1].u;
                            int64_t v1 = sw1 ? pos_pairs[p1].u : pos_pairs[p1].v;
                            for (int sc : {1, -1})
                                for (int sj : {1, -1})
                                    for (int sf : {1, -1})
                                        for (int sg : {1, -1})
                                            cfgs.push_back({sc * u0, sj * v0, sf * u1, sg * v1});
                        }
                    }
                }
            }
        }

        for (const auto& cfg : cfgs) {
            int64_t Ac = cfg.Ac, Aj = cfg.Aj, Af = cfg.Af, Ag = cfg.Ag;
            int64_t lim_m = 2 * (N + Aj * Aj);
            int64_t rhs_s2 = 2 * (N + Ag * Ag);
            int64_t rhs_s3 = 2 * (N + Af * Af);

            int64_t s0_lim = (int64_t)std::sqrt((double)lim_m) + 1;
            for (int64_t s0 = -s0_lim; s0 <= s0_lim; ++s0) {
                int64_t s1 = -Ac - s0;
                int64_t M1 = lim_m - s0 * s0 - s1 * s1;
                if (M1 < 0) continue;
                int32_t beg = offset[M1], end = offset[M1 + 1];
                if (beg == end) continue;

                int p_s0 = (int)(s0 & 1);
                int p_s1 = (int)(s1 & 1);

                for (int32_t ri = beg; ri < end; ++ri) {
                    int64_t u = pairs_uv[ri].u;
                    int64_t v = pairs_uv[ri].v;
                    int nsw = (u == v) ? 1 : 2;
                    for (int sw = 0; sw < nsw; ++sw) {
                        int64_t ad0 = sw ? v : u;
                        int64_t ad1 = sw ? u : v;
                        if ((ad0 & 1) != p_s0 || (ad1 & 1) != p_s1) continue;

                        int64_t d0_cands[2] = {ad0, -ad0};
                        int nd0 = (ad0 == 0) ? 1 : 2;
                        int64_t d1_cands[2] = {ad1, -ad1};
                        int nd1 = (ad1 == 0) ? 1 : 2;

                        for (int i0 = 0; i0 < nd0; ++i0) {
                            int64_t d0 = d0_cands[i0];
                            int64_t d2 = -Af - d0;
                            int64_t s2_sq = rhs_s2 - s0 * s0 - d0 * d0 - d2 * d2;
                            if (s2_sq < 0 || s2_sq > M_MAX) continue;
                            int32_t s2_abs = sq_root[s2_sq];
                            if (s2_abs < 0) continue;
                            if ((s2_abs & 1) != (d2 & 1)) continue;

                            for (int i1 = 0; i1 < nd1; ++i1) {
                                int64_t d1 = d1_cands[i1];
                                int64_t d3 = -Ag - d1;
                                int64_t s2_cands[2] = {s2_abs, -s2_abs};
                                int ns2 = (s2_abs == 0) ? 1 : 2;
                                for (int i2 = 0; i2 < ns2; ++i2) {
                                    int64_t s2 = s2_cands[i2];
                                    int64_t s3 = -Aj - s2;
                                    if ((s3 & 1) != (d3 & 1)) continue;
                                    if (s1 * s1 + d1 * d1 + s3 * s3 + d3 * d3 != rhs_s3) continue;

                                    int64_t a = (s0 + d0) >> 1, b = (s0 - d0) >> 1;
                                    int64_t d = (s1 + d1) >> 1, e = (s1 - d1) >> 1;
                                    int64_t h = (s2 + d2) >> 1, iv = (s2 - d2) >> 1;
                                    int64_t k = (s3 + d3) >> 1, l = (s3 - d3) >> 1;

                                    int64_t ab[12] = {
                                        std::abs(a), std::abs(b), std::abs(Ac), std::abs(d), std::abs(e),
                                        std::abs(Af), std::abs(Ag), std::abs(h), std::abs(iv), std::abs(Aj), std::abs(k), std::abs(l)
                                    };
                                    std::sort(ab, ab + 12);
                                    if (ab[0] == 0) continue;
                                    bool ok12 = true;
                                    for (int z = 1; z < 12; ++z) {
                                        if (ab[z] == ab[z - 1]) { ok12 = false; break; }
                                    }
                                    if (!ok12) continue;

                                    int64_t g[5][5] = {
                                        {a, b, Ac, d, e},
                                        {-b, -a, -Ac, -e, -d},
                                        {Af, -Af, 0, Ag, -Ag},
                                        {h, iv, Aj, k, l},
                                        {-iv, -h, -Aj, -l, -k}
                                    };
                                    if (!check_25_distinct(g)) continue;
                                    if (!verify_semi_bimagic_exact(g, S2)) continue;

                                    semi_total++;
                                    bool is_prim = (grid_gcd(g) == 1);
                                    if (!is_prim) continue;
                                    semi_prim++;

                                    if (has_inv5_dim7_in_orbit(a, b, d, e, h, iv, k, l)) semi_inv5_dim7++;

                                    if (!unbroken && prim_semi_json.size() < 1000) {
                                        std::ostringstream oss;
                                        oss << "{\"N\":" << N << ",\"S2\":" << S2 << ",\"grid\":" << grid_to_json(g) << "}";
                                        prim_semi_json.push_back(oss.str());
                                    }
                                    if (unbroken) continue;

                                    // 120-transversal evaluation
                                    int64_t g2[5][5];
                                    for (int r = 0; r < 5; ++r)
                                        for (int c = 0; c < 5; ++c)
                                            g2[r][c] = g[r][c] * g[r][c];

                                    int64_t ts1[120], ts2[120];
                                    Mask120 m_s1, m_s2, m_both;
                                    for (int t = 0; t < 120; ++t) {
                                        const auto& pm = T.perms[t];
                                        int64_t s1v = g[0][pm[0]] + g[1][pm[1]] + g[2][pm[2]] + g[3][pm[3]] + g[4][pm[4]];
                                        int64_t s2v = g2[0][pm[0]] + g2[1][pm[1]] + g2[2][pm[2]] + g2[3][pm[3]] + g2[4][pm[4]];
                                        ts1[t] = s1v;
                                        ts2[t] = s2v;
                                        if (s1v == 0) m_s1.set(t);
                                        if (s2v == S2) m_s2.set(t);
                                        if (s1v == 0 && s2v == S2) m_both.set(t);
                                    }

                                    // Check 24/24 and 23/24 on (2,2,1) pairs
                                    for (int t1 = 0; t1 < 120; ++t1) {
                                        if (!m_both.test(t1)) continue;
                                        if ((m_both.lo & T.adj_221[t1].lo) | (m_both.hi & T.adj_221[t1].hi)) {
                                            for (int t2 = t1 + 1; t2 < 120; ++t2) {
                                                if (m_both.test(t2) && T.adj_221[t1].test(t2)) {
                                                    count_24++;
                                                    HitGrid hg;
                                                    hg.matches = 24; hg.s1_matches = 12; hg.s2_matches = 12;
                                                    hg.N = N; hg.S2 = S2; hg.gap = 0; hg.p1 = t1; hg.p2 = t2;
                                                    for (int r = 0; r < 5; ++r)
                                                        for (int c = 0; c < 5; ++c)
                                                            hg.raw_inv4_grid[r][c] = g[r][c];
                                                    permute_221_to_diags(T, t1, t2, g, (int64_t(*)[5])hg.permuted_grid.data());
                                                    hits_24.push_back(hg);
                                                    std::cout << "FOUND_24_OF_24 N=" << N << " S2=" << S2
                                                              << " grid=" << grid_to_json((const int64_t(*)[5])hg.permuted_grid.data()) << std::endl;
                                                }
                                            }
                                        }
                                        if ((m_s1.lo & T.adj_221[t1].lo) | (m_s1.hi & T.adj_221[t1].hi)) {
                                            for (int t2 = 0; t2 < 120; ++t2) {
                                                if (m_s1.test(t2) && !m_both.test(t2) && T.adj_221[t1].test(t2)) {
                                                    count_23++;
                                                    HitGrid hg;
                                                    hg.matches = 23; hg.s1_matches = 12; hg.s2_matches = 11;
                                                    hg.N = N; hg.S2 = S2; hg.gap = std::abs(ts2[t2] - S2); hg.p1 = t1; hg.p2 = t2;
                                                    for (int r = 0; r < 5; ++r)
                                                        for (int c = 0; c < 5; ++c)
                                                            hg.raw_inv4_grid[r][c] = g[r][c];
                                                    permute_221_to_diags(T, t1, t2, g, (int64_t(*)[5])hg.permuted_grid.data());
                                                    if (hits_23.size() < 200) hits_23.push_back(hg);
                                                    std::cout << "FOUND_23_OF_24 (12S1+11S2) N=" << N << " S2=" << S2
                                                              << " gap=" << hg.gap << " grid=" << grid_to_json((const int64_t(*)[5])hg.permuted_grid.data()) << std::endl;
                                                }
                                            }
                                        }
                                        if ((m_s2.lo & T.adj_221[t1].lo) | (m_s2.hi & T.adj_221[t1].hi)) {
                                            for (int t2 = 0; t2 < 120; ++t2) {
                                                if (m_s2.test(t2) && !m_both.test(t2) && T.adj_221[t1].test(t2)) {
                                                    count_23++;
                                                    HitGrid hg;
                                                    hg.matches = 23; hg.s1_matches = 11; hg.s2_matches = 12;
                                                    hg.N = N; hg.S2 = S2; hg.gap = std::abs(ts1[t2]); hg.p1 = t1; hg.p2 = t2;
                                                    for (int r = 0; r < 5; ++r)
                                                        for (int c = 0; c < 5; ++c)
                                                            hg.raw_inv4_grid[r][c] = g[r][c];
                                                    permute_221_to_diags(T, t1, t2, g, (int64_t(*)[5])hg.permuted_grid.data());
                                                    if (hits_23.size() < 200) hits_23.push_back(hg);
                                                    std::cout << "FOUND_23_OF_24 (11S1+12S2) N=" << N << " S2=" << S2
                                                              << " s1_gap=" << hg.gap << " grid=" << grid_to_json((const int64_t(*)[5])hg.permuted_grid.data()) << std::endl;
                                                }
                                            }
                                        }
                                        if (((m_s1.lo | m_s2.lo) & T.adj_41[t1].lo) | ((m_s1.hi | m_s2.hi) & T.adj_41[t1].hi)) {
                                            for (int t2 = 0; t2 < 120; ++t2) {
                                                if ((m_s1.test(t2) || m_s2.test(t2)) && T.adj_41[t1].test(t2)) {
                                                    count_23_41++;
                                                    if (hits_23_41.size() < 20) {
                                                        HitGrid hg;
                                                        hg.matches = (m_both.test(t2) ? 24 : 23);
                                                        hg.s1_matches = 11 + (m_s1.test(t2) ? 1 : 0);
                                                        hg.s2_matches = 11 + (m_s2.test(t2) ? 1 : 0);
                                                        hg.N = N; hg.S2 = S2;
                                                        hg.gap = std::abs(ts2[t2] - S2);
                                                        hg.p1 = t1; hg.p2 = t2;
                                                        for (int r = 0; r < 5; ++r)
                                                            for (int c = 0; c < 5; ++c)
                                                                hg.raw_inv4_grid[r][c] = g[r][c];
                                                        hg.permuted_grid = hg.raw_inv4_grid;
                                                        hits_23_41.push_back(hg);
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    // Check 22/24 (12 S1 + 10 S2) on (2,2,1) pairs
                                    int64_t min_grid_gap = (1LL << 60);
                                    int best_t1 = -1, best_t2 = -1;
                                    for (int t1 = 0; t1 < 120; ++t1) {
                                        if (!m_s1.test(t1)) continue;
                                        if (!((m_s1.lo & T.adj_221[t1].lo) | (m_s1.hi & T.adj_221[t1].hi))) continue;
                                        for (int t2 = t1 + 1; t2 < 120; ++t2) {
                                            if (m_s1.test(t2) && T.adj_221[t1].test(t2)) {
                                                int64_t gp = std::abs(ts2[t1] - S2) + std::abs(ts2[t2] - S2);
                                                if (gp < min_grid_gap) {
                                                    min_grid_gap = gp;
                                                    best_t1 = t1;
                                                    best_t2 = t2;
                                                }
                                            }
                                        }
                                    }
                                    if (best_t1 >= 0) {
                                        count_22_221_prim++;
                                        if (min_grid_gap < best_22_gap) {
                                            best_22_gap = min_grid_gap;
                                            std::cout << "NEW_BEST_22_GAP=" << min_grid_gap
                                                      << " N=" << N << " S2=" << S2 << std::endl;
                                        }
                                        if (top_22_prim.size() < MAX_TOP_22 || min_grid_gap < top_22_prim.back().gap) {
                                            HitGrid hg;
                                            hg.matches = 22; hg.s1_matches = 12; hg.s2_matches = 10;
                                            hg.N = N; hg.S2 = S2; hg.gap = min_grid_gap;
                                            hg.p1 = best_t1; hg.p2 = best_t2;
                                            for (int r = 0; r < 5; ++r)
                                                for (int c = 0; c < 5; ++c)
                                                    hg.raw_inv4_grid[r][c] = g[r][c];
                                            permute_221_to_diags(T, best_t1, best_t2, g, (int64_t(*)[5])hg.permuted_grid.data());
                                            top_22_prim.push_back(hg);
                                            std::sort(top_22_prim.begin(), top_22_prim.end(), [](const HitGrid& a, const HitGrid& b) {
                                                if (a.gap != b.gap) return a.gap < b.gap;
                                                return a.N < b.N;
                                            });
                                            if (top_22_prim.size() > MAX_TOP_22) top_22_prim.pop_back();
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

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "SEMI_HARVEST_DONE N_MAX=" << N_MAX
              << (unbroken ? " [UNBROKEN]" : " [SYM_BROKEN]")
              << " elapsed=" << elapsed << "s\n";
    std::cout << "n_ge2=" << n_with_ge2_reps
              << " semi_total=" << semi_total
              << " semi_prim=" << semi_prim
              << " semi_inv5_dim7=" << semi_inv5_dim7
              << " hits_24=" << count_24
              << " hits_23=" << count_23
              << " hits_23_41=" << count_23_41
              << " best_22_gap=" << best_22_gap << "\n";

    if (!out_json.empty() && out_json != "none") {
        auto write_hit = [](std::ostream& os, const HitGrid& hg) {
            os << "{\"matches\":" << hg.matches
               << ",\"s1_matches\":" << hg.s1_matches
               << ",\"s2_matches\":" << hg.s2_matches
               << ",\"N\":" << hg.N
               << ",\"S2\":" << hg.S2
               << ",\"gap\":" << hg.gap
               << ",\"p1\":" << hg.p1
               << ",\"p2\":" << hg.p2
               << ",\"grid\":" << grid_to_json((const int64_t(*)[5])hg.permuted_grid.data())
               << ",\"raw_inv4_grid\":" << grid_to_json((const int64_t(*)[5])hg.raw_inv4_grid.data())
               << "}";
        };
        std::ofstream ofs(out_json);
        ofs << "{\n";
        ofs << "  \"N_max\": " << N_MAX << ",\n";
        ofs << "  \"S2_max\": " << 2 * N_MAX << ",\n";
        ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
        ofs << "  \"n_with_ge2_reps\": " << n_with_ge2_reps << ",\n";
        ofs << "  \"semi_total_sym_broken\": " << semi_total << ",\n";
        ofs << "  \"semi_prim_sym_broken\": " << semi_prim << ",\n";
        ofs << "  \"semi_inv5_dim7_prim\": " << semi_inv5_dim7 << ",\n";
        ofs << "  \"hits_24_count\": " << count_24 << ",\n";
        ofs << "  \"hits_23_count\": " << count_23 << ",\n";
        ofs << "  \"hits_23_41_count\": " << count_23_41 << ",\n";
        ofs << "  \"prim_grids_with_22_221\": " << count_22_221_prim << ",\n";
        ofs << "  \"best_22_gap\": " << best_22_gap << ",\n";
        ofs << "  \"hits_24\": [";
        for (size_t i = 0; i < hits_24.size(); ++i) { ofs << (i ? "," : "") << "\n    "; write_hit(ofs, hits_24[i]); }
        ofs << (hits_24.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"hits_23\": [";
        for (size_t i = 0; i < hits_23.size(); ++i) { ofs << (i ? "," : "") << "\n    "; write_hit(ofs, hits_23[i]); }
        ofs << (hits_23.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"hits_23_cycle41\": [";
        for (size_t i = 0; i < hits_23_41.size(); ++i) { ofs << (i ? "," : "") << "\n    "; write_hit(ofs, hits_23_41[i]); }
        ofs << (hits_23_41.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"top_22_prim\": [";
        for (size_t i = 0; i < top_22_prim.size(); ++i) { ofs << (i ? "," : "") << "\n    "; write_hit(ofs, top_22_prim[i]); }
        ofs << (top_22_prim.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"prim_semi_sample\": [";
        for (size_t i = 0; i < prim_semi_json.size(); ++i) { ofs << (i ? "," : "") << "\n    " << prim_semi_json[i]; }
        ofs << (prim_semi_json.empty() ? "" : "\n  ") << "]\n";
        ofs << "}\n";
    }
    return 0;
}
