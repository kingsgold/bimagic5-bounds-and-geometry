// Round 9 Track A - Task 2 helper:
// 1. Independent exhaustive re-verification of p=5 S2 in {10,15} (mod 25) proof (mode: p5_proof)
// 2. 5 not| S1 (1mod5 & 2mod5, S1(Y)=-1,-2) K2 mod 5 and mod 25 audit (mode: p5_nondiv_s1)
// 3. S1=0 deeper moduli: p=5 mod 125 above {0,5,20} mod 25 (mode: p5_mod125)
// 4. S1=0 deeper moduli: p=2 mod 64 (32 even residues) (mode: p2_mod64)
// 5. S1=0 p in {17, 19, 23} mod p smooth dist=25 lifts to p^6 (mode: p17 / p19 / p23)
// Strictly single-threaded.

#include "v0_tables.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

using namespace v0tab;
using i128 = __int128_t;
using Vec14 = std::array<int64_t, 14>;
using Grid25 = std::array<int64_t, 25>;

struct Vec14Hash {
    size_t operator()(const Vec14& v) const noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 14; ++i) {
            uint64_t x = (uint64_t)v[i];
            h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return (size_t)h;
    }
};

static inline int64_t mod_pos(i128 a, int64_t m) {
    int64_t r = (int64_t)(a % m);
    return r < 0 ? r + m : r;
}

static int64_t inv_mod_egcd(int64_t a, int64_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = m, newr = mod_pos(a, m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (t < 0) t += m;
    return t;
}

static int64_t mod_pow_m(i128 a, int64_t e, int64_t m) {
    i128 r = 1 % m;
    a = mod_pos(a, m);
    while (e > 0) {
        if (e & 1) r = (r * a) % m;
        a = (a * a) % m;
        e >>= 1;
    }
    return (int64_t)r;
}

static Grid25 eval_grid_affine(const Vec14& u, int r_y, int64_t m) {
    Grid25 g{};
    for (int k = 0; k < 25; ++k) {
        i128 s = (i128)r_y * Y_PART_Z[k];
        for (int i = 0; i < 14; ++i) s += (i128)u[i] * B14_Z[i][k];
        g[k] = mod_pos(s, m);
    }
    return g;
}

static Grid25 eval_grid(const Vec14& u, int64_t m) {
    return eval_grid_affine(u, 0, m);
}

static Vec14 grid_to_u_affine(const Grid25& g, int r_y, int64_t m) {
    Vec14 u{};
    for (int j = 0; j < 14; ++j) {
        i128 s = 0;
        for (int k = 0; k < 25; ++k) s += (i128)(g[k] - (int64_t)r_y * Y_PART_Z[k]) * P_INV_Z[k][j];
        u[j] = mod_pos(s, m);
    }
    return u;
}

static Vec14 grid_to_u(const Grid25& g, int64_t m) {
    return grid_to_u_affine(g, 0, m);
}

static bool in_latin_mod(const Grid25& g) {
    for (int li = 0; li < 8; ++li) {
        int64_t sym[5];
        bool seen[5]{};
        bool ok = true;
        for (int k = 0; k < 25; ++k) {
            int s = LATINS_8[li][k];
            if (!seen[s]) { seen[s] = true; sym[s] = g[k]; }
            else if (sym[s] != g[k]) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

// Helper: classify which U_pi permutations match grid g mod m.
// pi_type bitmask: bit 0 = matches dim-9 U_pi ({1,4,2,0,3} or {3,0,2,4,1}), bit 1 = matches dim-8 U_pi (other 118).
static int classify_upi_mod(const Grid25& g) {
    int mask = 0;
    for (int pi = 0; pi < 120; ++pi) {
        const auto& p = S5_PERMS[pi];
        bool ok = true;
        for (int i = 0; i < 5 && ok; ++i) {
            for (int j = i + 1; j < 5; ++j) {
                if (g[p[i] * 5 + j] != g[p[j] * 5 + i]) { ok = false; break; }
            }
        }
        if (ok) {
            bool is_dim9 = ((p[0]==1 && p[1]==4 && p[2]==2 && p[3]==0 && p[4]==3) ||
                            (p[0]==3 && p[1]==0 && p[2]==2 && p[3]==4 && p[4]==1));
            mask |= (is_dim9 ? 1 : 2);
        }
    }
    return mask;
}

static bool in_upi_mod(const Grid25& g) {
    return classify_upi_mod(g) != 0;
}

static int count_distinct_grid(const Grid25& g) {
    Grid25 tmp = g;
    std::sort(tmp.begin(), tmp.end());
    return (int)(std::unique(tmp.begin(), tmp.end()) - tmp.begin());
}

static int64_t s2_line(const Grid25& g, int li, int64_t mod) {
    i128 s = 0;
    for (int j = 0; j < 5; ++j) s += (i128)g[LINE_IDX[li][j]] * g[LINE_IDX[li][j]];
    return mod_pos(s, mod);
}

static Vec14 apply_g32_pm(const Vec14& u, int gp_idx, int64_t m) {
    int g = gp_idx >> 1;
    bool neg = (gp_idx & 1) != 0;
    Vec14 v{};
    for (int i = 0; i < 14; ++i) {
        int64_t s = 0;
        for (int j = 0; j < 14; ++j) s += (int64_t)G32_MATS[g][i][j] * u[j];
        int64_t r = s % m;
        if (r < 0) r += m;
        if (neg && r != 0) r = m - r;
        v[i] = r;
    }
    return v;
}

static std::vector<int> stabilizer_g32_pm(const Vec14& u, int64_t m) {
    std::vector<int> stab;
    for (int gp = 0; gp < 64; ++gp) {
        if (apply_g32_pm(u, gp, m) == u) stab.push_back(gp);
    }
    return stab;
}

static Vec14 canon_with_stab(const Vec14& u, const std::vector<int>& stab, int64_t m) {
    if (stab.size() == 1) return u;
    Vec14 best = u;
    for (int gp : stab) {
        if (gp == 0) continue;
        int g = gp >> 1;
        bool neg = (gp & 1) != 0;
        Vec14 v{};
        bool worse = false;
        for (int i = 0; i < 14; ++i) {
            int64_t s = 0;
            for (int j = 0; j < 14; ++j) s += (int64_t)G32_MATS[g][i][j] * u[j];
            int64_t r = s % m;
            if (r < 0) r += m;
            if (neg && r != 0) r = m - r;
            v[i] = r;
            if (r != best[i]) {
                if (r > best[i]) { worse = true; break; }
                for (int ii = i + 1; ii < 14; ++ii) {
                    int64_t s2 = 0;
                    for (int j = 0; j < 14; ++j) s2 += (int64_t)G32_MATS[g][ii][j] * u[j];
                    int64_t r2 = s2 % m;
                    if (r2 < 0) r2 += m;
                    if (neg && r2 != 0) r2 = m - r2;
                    v[ii] = r2;
                }
                best = v;
                break;
            }
        }
        (void)worse;
    }
    return best;
}

static Vec14 canon_g32(const Vec14& u, int64_t m) {
    Vec14 best = u;
    for (int g = 0; g < 32; ++g) {
        for (int neg = 0; neg < 2; ++neg) {
            if (g == 0 && neg == 0) continue;
            Vec14 v{};
            for (int i = 0; i < 14; ++i) {
                int64_t s = 0;
                for (int j = 0; j < 14; ++j) s += (int64_t)G32_MATS[g][i][j] * u[j];
                int64_t r = s % m;
                if (r < 0) r += m;
                if (neg && r != 0) r = m - r;
                v[i] = r;
                if (r != best[i]) {
                    if (r > best[i]) break;
                    for (int ii = i + 1; ii < 14; ++ii) {
                        int64_t s2 = 0;
                        for (int j = 0; j < 14; ++j) s2 += (int64_t)G32_MATS[g][ii][j] * u[j];
                        int64_t r2 = s2 % m;
                        if (r2 < 0) r2 += m;
                        if (neg && r2 != 0) r2 = m - r2;
                        v[ii] = r2;
                    }
                    best = v;
                    break;
                }
            }
        }
    }
    return best;
}

static std::array<i128, 10> eval_f_exact_affine(const Vec14& u, int r_y) {
    if (r_y == 0) {
        std::array<i128, 10> out{};
        for (int q = 0; q < 10; ++q) {
            i128 s = 0;
            for (int i = 0; i < 14; ++i) {
                if (u[i] == 0) continue;
                s += (i128)(M10_Z[q][i][i] / 2) * u[i] * u[i];
                for (int j = i + 1; j < 14; ++j) s += (i128)M10_Z[q][i][j] * u[i] * u[j];
            }
            out[q] = s;
        }
        return out;
    }
    i128 g[25];
    for (int k = 0; k < 25; ++k) {
        i128 s = (i128)r_y * Y_PART_Z[k];
        for (int i = 0; i < 14; ++i) s += (i128)u[i] * B14_Z[i][k];
        g[k] = s;
    }
    i128 s0 = 0;
    for (int j = 0; j < 5; ++j) { i128 v = g[LINE_IDX[0][j]]; s0 += v * v; }
    static const int q_idx[10] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11};
    std::array<i128, 10> out{};
    for (int q = 0; q < 10; ++q) {
        i128 sq = 0;
        for (int j = 0; j < 5; ++j) { i128 v = g[LINE_IDX[q_idx[q]][j]]; sq += v * v; }
        out[q] = (sq - s0) / 2;
    }
    return out;
}

static std::array<i128, 10> eval_f_exact(const Vec14& u) {
    return eval_f_exact_affine(u, 0);
}

static void eval_jac_affine(const Vec14& u, int r_y, int64_t J_out[10][14], int64_t mod) {
    if (r_y == 0) {
        for (int q = 0; q < 10; ++q) {
            for (int i = 0; i < 14; ++i) {
                i128 s = 0;
                for (int j = 0; j < 14; ++j) s += (i128)M10_Z[q][i][j] * u[j];
                J_out[q][i] = mod_pos(s, mod);
            }
        }
        return;
    }
    i128 g[25];
    for (int k = 0; k < 25; ++k) {
        i128 s = (i128)r_y * Y_PART_Z[k];
        for (int i = 0; i < 14; ++i) s += (i128)u[i] * B14_Z[i][k];
        g[k] = s;
    }
    static const int q_idx[10] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 11};
    for (int q = 0; q < 10; ++q) {
        for (int a = 0; a < 14; ++a) {
            i128 s = 0;
            for (int j = 0; j < 5; ++j) {
                int kq = LINE_IDX[q_idx[q]][j];
                int k0 = LINE_IDX[0][j];
                s += (i128)B14_Z[a][kq] * g[kq] - (i128)B14_Z[a][k0] * g[k0];
            }
            J_out[q][a] = mod_pos(s, mod);
        }
    }
}

static int jrank_mod_p_affine(const Vec14& u, int r_y, int64_t p) {
    int64_t A[10][14]{};
    eval_jac_affine(u, r_y, A, p);
    int rk = 0;
    for (int c = 0; c < 14 && rk < 10; ++c) {
        int piv = -1;
        for (int r = rk; r < 10; ++r) if (A[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = c; j < 14; ++j) std::swap(A[rk][j], A[piv][j]);
        int64_t inv = mod_pow_m(A[rk][c], p - 2, p);
        for (int j = c; j < 14; ++j) A[rk][j] = (int64_t)(((i128)A[rk][j] * inv) % p);
        for (int r = 0; r < 10; ++r) {
            if (r == rk || A[r][c] == 0) continue;
            int64_t f = A[r][c];
            for (int j = c; j < 14; ++j) A[r][j] = mod_pos((i128)A[r][j] - (i128)f * A[rk][j], p);
        }
        ++rk;
    }
    return rk;
}

static int jrank_mod_p(const Vec14& u, int64_t p) {
    return jrank_mod_p_affine(u, 0, p);
}

static bool odd_solve_step_affine(const Vec14& u, int r_y, int64_t p, int k_from, std::vector<Vec14>& nexts, int max_branch = 0) {
    int64_t pk = 1;
    for (int i = 0; i < k_from; ++i) pk *= p;
    int64_t pk1 = pk * p;
    auto fs = eval_f_exact_affine(u, r_y);
    int64_t Jp[10][14]{};
    eval_jac_affine(u, r_y, Jp, p);
    int64_t A[10][15]{};
    for (int q = 0; q < 10; ++q) {
        if (fs[q] % pk != 0) return false;
        for (int i = 0; i < 14; ++i) A[q][i] = Jp[q][i];
        A[q][14] = mod_pos(-(fs[q] / pk), p);
    }
    int piv_cols[10]{};
    int rk = 0;
    for (int c = 0; c < 14 && rk < 10; ++c) {
        int piv = -1;
        for (int r = rk; r < 10; ++r) if (A[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = c; j < 15; ++j) std::swap(A[rk][j], A[piv][j]);
        int64_t inv = mod_pow_m(A[rk][c], p - 2, p);
        for (int j = c; j < 15; ++j) A[rk][j] = (int64_t)(((i128)A[rk][j] * inv) % p);
        for (int r = 0; r < 10; ++r) {
            if (r == rk || A[r][c] == 0) continue;
            int64_t f = A[r][c];
            for (int j = c; j < 15; ++j) A[r][j] = mod_pos((i128)A[r][j] - (i128)f * A[rk][j], p);
        }
        piv_cols[rk++] = c;
    }
    for (int r = rk; r < 10; ++r) if (A[r][14] != 0) return false;

    int64_t part[14]{};
    bool is_piv[14]{};
    for (int r = 0; r < rk; ++r) { is_piv[piv_cols[r]] = true; part[piv_cols[r]] = A[r][14]; }
    std::vector<Vec14> ns;
    for (int fc = 0; fc < 14; ++fc) {
        if (is_piv[fc]) continue;
        Vec14 v{}; v[fc] = 1;
        for (int r = 0; r < rk; ++r) v[piv_cols[r]] = mod_pos(-A[r][fc], p);
        ns.push_back(v);
    }
    int d = (int)ns.size();
    int64_t total = 1;
    for (int i = 0; i < d; ++i) {
        if (total > 100000000LL) break;
        total *= p;
    }
    if (max_branch > 0 && total > max_branch) total = max_branch;
    nexts.clear();
    nexts.reserve((size_t)total);
    for (int64_t idx = 0; idx < total; ++idx) {
        int64_t t = idx;
        Vec14 v{};
        for (int i = 0; i < 14; ++i) v[i] = part[i];
        for (int b = 0; b < d; ++b) {
            int64_t c = t % p;
            t /= p;
            if (c) for (int i = 0; i < 14; ++i) v[i] += c * ns[b][i];
        }
        Vec14 un{};
        for (int i = 0; i < 14; ++i) un[i] = mod_pos((i128)u[i] + (i128)pk * v[i], pk1);
        nexts.push_back(un);
    }
    return true;
}

static bool odd_solve_step(const Vec14& u, int64_t p, int k_from, std::vector<Vec14>& nexts, int max_branch = 0) {
    return odd_solve_step_affine(u, 0, p, k_from, nexts, max_branch);
}

static bool hensel_lift_odd_to_6_affine(
    const Vec14& u0, int r_y, int64_t p, int k_start, Vec14& u6_out, std::mt19937_64& rng
) {
    if (jrank_mod_p_affine(u0, r_y, p) != 10) return false;
    Vec14 u = u0;
    int64_t pk = 1;
    for (int i = 0; i < k_start; ++i) pk *= p;
    for (int k = k_start; k < 6; ++k) {
        int64_t pk1 = pk * p;
        auto fs = eval_f_exact_affine(u, r_y);
        int64_t Jp[10][14]{};
        eval_jac_affine(u, r_y, Jp, p);
        int64_t A[10][15]{};
        for (int q = 0; q < 10; ++q) {
            if (fs[q] % pk != 0) return false;
            for (int i = 0; i < 14; ++i) A[q][i] = Jp[q][i];
            A[q][14] = mod_pos(-(fs[q] / pk), p);
        }
        int piv_cols[10]{};
        int rk = 0;
        for (int c = 0; c < 14 && rk < 10; ++c) {
            int piv = -1;
            for (int r = rk; r < 10; ++r) if (A[r][c] != 0) { piv = r; break; }
            if (piv < 0) continue;
            if (piv != rk) for (int j = c; j < 15; ++j) std::swap(A[rk][j], A[piv][j]);
            int64_t inv = mod_pow_m(A[rk][c], p - 2, p);
            for (int j = c; j < 15; ++j) A[rk][j] = (int64_t)(((i128)A[rk][j] * inv) % p);
            for (int r = 0; r < 10; ++r) {
                if (r == rk || A[r][c] == 0) continue;
                int64_t f = A[r][c];
                for (int j = c; j < 15; ++j) A[r][j] = mod_pos((i128)A[r][j] - (i128)f * A[rk][j], p);
            }
            piv_cols[rk++] = c;
        }
        if (rk != 10) return false;
        int64_t part[14]{};
        bool is_piv[14]{};
        for (int r = 0; r < 10; ++r) { is_piv[piv_cols[r]] = true; part[piv_cols[r]] = A[r][14]; }
        std::vector<Vec14> ns;
        for (int fc = 0; fc < 14; ++fc) {
            if (is_piv[fc]) continue;
            Vec14 v{}; v[fc] = 1;
            for (int r = 0; r < 10; ++r) v[piv_cols[r]] = mod_pos(-A[r][fc], p);
            ns.push_back(v);
        }
        Vec14 v{};
        for (int i = 0; i < 14; ++i) v[i] = part[i];
        for (int b = 0; b < 4; ++b) {
            int64_t c = rng() % p;
            if (c) for (int i = 0; i < 14; ++i) v[i] += c * ns[b][i];
        }
        for (int i = 0; i < 14; ++i) u[i] = mod_pos((i128)u[i] + (i128)pk * v[i], pk1);
        pk = pk1;
    }
    auto fs = eval_f_exact_affine(u, r_y);
    for (int q = 0; q < 10; ++q) if (fs[q] % pk != 0) return false;
    u6_out = u;
    return true;
}

static bool snf_zp_fast(
    const Vec14& u, int64_t p, int E,
    std::array<int, 10>& evals,
    int64_t U[10][10],
    int64_t V[14][14]
) {
    int64_t PE = 1;
    for (int i = 0; i < E; ++i) PE *= p;
    int64_t A[10][14]{};
    for (int q = 0; q < 10; ++q) {
        for (int i = 0; i < 14; ++i) {
            int64_t s = 0;
            for (int j = 0; j < 14; ++j) s += (int64_t)M10_Z[q][i][j] * u[j];
            int64_t r = s % PE;
            A[q][i] = r < 0 ? r + PE : r;
        }
    }
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 10; ++j) U[i][j] = (i == j) ? 1 : 0;
    for (int i = 0; i < 14; ++i) for (int j = 0; j < 14; ++j) V[i][j] = (i == j) ? 1 : 0;
    auto val_p = [&](int64_t x) -> int {
        if (x == 0) return E;
        int v = 0;
        while (x % p == 0) { x /= p; ++v; }
        return v;
    };
    auto mpos64 = [&](int64_t x) -> int64_t {
        int64_t r = x % PE;
        return r < 0 ? r + PE : r;
    };
    for (int r = 0; r < 10; ++r) {
        int best_v = E, bi = -1, bj = -1;
        for (int i = r; i < 10; ++i) {
            for (int j = r; j < 14; ++j) {
                int64_t val = A[i][j];
                if (val == 0) continue;
                int v = val_p(val);
                if (v < best_v) { best_v = v; bi = i; bj = j; if (v == 0) break; }
            }
            if (best_v == 0) break;
        }
        if (bi < 0 || best_v >= E - 2) return false;
        if (bi != r) {
            for (int j = 0; j < 14; ++j) std::swap(A[r][j], A[bi][j]);
            for (int j = 0; j < 10; ++j) std::swap(U[r][j], U[bi][j]);
        }
        if (bj != r) {
            for (int i = 0; i < 10; ++i) std::swap(A[i][r], A[i][bj]);
            for (int i = 0; i < 14; ++i) std::swap(V[i][r], V[i][bj]);
        }
        evals[r] = best_v;
        int64_t pv = 1; for (int i = 0; i < best_v; ++i) pv *= p;
        int64_t inv_u = inv_mod_egcd(A[r][r] / pv, PE);
        for (int j = r; j < 14; ++j) A[r][j] = mpos64(A[r][j] * inv_u);
        for (int j = 0; j < 10; ++j) U[r][j] = mpos64(U[r][j] * inv_u);
        for (int i = r + 1; i < 10; ++i) if (A[i][r] != 0) {
            int64_t q = A[i][r] / pv;
            for (int j = r; j < 14; ++j) A[i][j] = mpos64(A[i][j] - q * A[r][j]);
            for (int j = 0; j < 10; ++j) U[i][j] = mpos64(U[i][j] - q * U[r][j]);
        }
        for (int j = r + 1; j < 14; ++j) if (A[r][j] != 0) {
            int64_t q = A[r][j] / pv;
            for (int i = r; i < 10; ++i) A[i][j] = mpos64(A[i][j] - q * A[i][r]);
            for (int i = 0; i < 14; ++i) V[i][j] = mpos64(V[i][j] - q * V[i][r]);
        }
    }
    return true;
}

static bool snf_zp(
    const Vec14& u, int64_t p, int E,
    std::array<int, 10>& evals,
    std::vector<std::vector<int64_t>>& U,
    std::vector<std::vector<int64_t>>& V
) {
    int64_t PE = 1;
    for (int i = 0; i < E; ++i) PE *= p;
    int64_t A[10][14]{};
    eval_jac_affine(u, 0, A, PE);
    U.assign(10, std::vector<int64_t>(10, 0));
    V.assign(14, std::vector<int64_t>(14, 0));
    for (int i = 0; i < 10; ++i) U[i][i] = 1;
    for (int i = 0; i < 14; ++i) V[i][i] = 1;
    auto val_p = [&](int64_t x) -> int {
        if (x == 0) return E;
        int v = 0;
        while (x % p == 0) { x /= p; ++v; }
        return v;
    };
    for (int r = 0; r < 10; ++r) {
        int best_v = E, bi = -1, bj = -1;
        for (int i = r; i < 10; ++i) {
            for (int j = r; j < 14; ++j) {
                int64_t val = A[i][j];
                if (val == 0) continue;
                int v = val_p(val);
                if (v < best_v) { best_v = v; bi = i; bj = j; if (v == 0) break; }
            }
            if (best_v == 0) break;
        }
        if (bi < 0 || best_v >= E - 2) return false;
        if (bi != r) {
            for (int j = 0; j < 14; ++j) std::swap(A[r][j], A[bi][j]);
            for (int j = 0; j < 10; ++j) std::swap(U[r][j], U[bi][j]);
        }
        if (bj != r) {
            for (int i = 0; i < 10; ++i) std::swap(A[i][r], A[i][bj]);
            for (int i = 0; i < 14; ++i) std::swap(V[i][r], V[i][bj]);
        }
        evals[r] = best_v;
        int64_t pv = 1; for (int i = 0; i < best_v; ++i) pv *= p;
        int64_t inv_u = inv_mod_egcd(A[r][r] / pv, PE);
        for (int j = r; j < 14; ++j) A[r][j] = mod_pos((i128)A[r][j] * inv_u, PE);
        for (int j = 0; j < 10; ++j) U[r][j] = mod_pos((i128)U[r][j] * inv_u, PE);
        for (int i = r + 1; i < 10; ++i) if (A[i][r] != 0) {
            int64_t q = A[i][r] / pv;
            for (int j = r; j < 14; ++j) A[i][j] = mod_pos((i128)A[i][j] - (i128)q * A[r][j], PE);
            for (int j = 0; j < 10; ++j) U[i][j] = mod_pos((i128)U[i][j] - (i128)q * U[r][j], PE);
        }
        for (int j = r + 1; j < 14; ++j) if (A[r][j] != 0) {
            int64_t q = A[r][j] / pv;
            for (int i = r; i < 10; ++i) A[i][j] = mod_pos((i128)A[i][j] - (i128)q * A[i][r], PE);
            for (int i = 0; i < 14; ++i) V[i][j] = mod_pos((i128)V[i][j] - (i128)q * V[i][r], PE);
        }
    }
    return true;
}

static bool hensel_snf_lift(
    const Vec14& u_start, int64_t p, int E, int k_start, int k_target,
    Vec14& u_out, std::array<int, 10>& evals_out, std::mt19937_64& rng
) {
    Vec14 u = u_start;
    int k = k_start;
    int64_t PE = 1; for (int i = 0; i < E; ++i) PE *= p;
    for (int iter = 0; iter < 12; ++iter) {
        std::array<int, 10> evals{};
        std::vector<std::vector<int64_t>> U, V;
        if (!snf_zp(u, p, E, evals, U, V)) return false;
        int emax = *std::max_element(evals.begin(), evals.end());
        if (k < 2 * emax + 1) return false;
        evals_out = evals;
        if (k >= k_target) { u_out = u; return true; }
        auto fs = eval_f_exact(u);
        int64_t pk = 1; for (int i = 0; i < k; ++i) pk *= p;
        for (int q = 0; q < 10; ++q) if (fs[q] % pk != 0) return false;
        int k_next = std::min(k_target, 2 * (k - emax));
        if (k_next <= k) return false;
        int64_t mod_next = 1; for (int i = 0; i < k_next; ++i) mod_next *= p;
        int64_t delta[14]{};
        for (int i = 0; i < 10; ++i) {
            i128 uf = 0;
            for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fs[q], PE);
            int64_t uf_mod = mod_pos(uf, PE);
            if (uf_mod % pk != 0) return false;
            int64_t d = (uf_mod == 0) ? 0 : (PE - uf_mod);
            int64_t pei = 1; for (int z = 0; z < evals[i]; ++z) pei *= p;
            delta[i] = d / pei;
        }
        int64_t free_shift = 1; for (int z = 0; z < k - emax; ++z) free_shift *= p;
        for (int i = 10; i < 14; ++i) delta[i] = (int64_t)(rng() % p) * free_shift;
        Vec14 u_next{};
        for (int r = 0; r < 14; ++r) {
            i128 s = u[r];
            for (int c = 0; c < 14; ++c) s += (i128)V[r][c] * delta[c];
            u_next[r] = mod_pos(s, mod_next);
        }
        auto fsn = eval_f_exact(u_next);
        for (int q = 0; q < 10; ++q) if (fsn[q] % mod_next != 0) return false;
        u = u_next; k = k_next;
    }
    return false;
}

// Exhaustive X-skeleton enumeration mod p for sum_L Y_k == -r_y (mod p), sum_L Y_k^2 == S2 (mod p)
struct Rem3 { uint8_t a, b, c; };

template <typename Callback>
static void enumerate_xskeleton_fp(int64_t p, int r_y, int S2, Callback&& cb) {
    int target_s1 = (int)mod_pos(-r_y, p);
    std::vector<std::array<uint8_t, 5>> tuples;
    for (int a0 = 0; a0 < p; ++a0)
    for (int a1 = a0; a1 < p; ++a1)
    for (int a2 = a1; a2 < p; ++a2)
    for (int a3 = a2; a3 < p; ++a3) {
        int a4 = (int)mod_pos(target_s1 - (a0 + a1 + a2 + a3), p);
        if (a4 < a3) continue;
        if ((a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4) % p == S2) {
            tuples.push_back({(uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3, (uint8_t)a4});
        }
    }
    std::vector<std::vector<std::vector<Rem3>>> by2(p, std::vector<std::vector<Rem3>>(p));
    for (const auto& t : tuples) {
        for (int i = 0; i < 5; ++i) {
            if (i > 0 && t[i] == t[i - 1]) continue;
            for (int j = i + 1; j < 5; ++j) {
                if (j > i + 1 && t[j] == t[j - 1]) continue;
                int u = t[i], v = t[j];
                uint8_t rem[3]; int ri = 0;
                for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[ri++] = t[k];
                by2[u][v].push_back({rem[0], rem[1], rem[2]});
                if (u != v) by2[v][u].push_back({rem[0], rem[1], rem[2]});
            }
        }
    }
    std::vector<std::vector<std::array<int, 4>>> by1(p);
    for (const auto& t : tuples) {
        for (int i = 0; i < 5; ++i) {
            if (i > 0 && t[i] == t[i - 1]) continue;
            std::array<int, 4> rem{}; int ri = 0;
            for (int k = 0; k < 5; ++k) if (k != i) rem[ri++] = t[k];
            by1[t[i]].push_back(rem);
        }
    }

    auto check_x = [&](int g[25]) -> bool {
        const auto& r0v = by2[g[0]][g[4]]; if (r0v.empty()) return false;
        const auto& r4v = by2[g[20]][g[24]]; if (r4v.empty()) return false;
        const auto& c0v = by2[g[0]][g[20]]; if (c0v.empty()) return false;
        const auto& c4v = by2[g[4]][g[24]]; if (c4v.empty()) return false;
        const auto& r1v = by2[g[6]][g[8]]; if (r1v.empty()) return false;
        const auto& r3v = by2[g[16]][g[18]]; if (r3v.empty()) return false;
        const auto& c1v = by2[g[6]][g[16]]; if (c1v.empty()) return false;
        const auto& c3v = by2[g[8]][g[18]]; if (c3v.empty()) return false;

        uint32_t r1m = 0, r3m = 0, c0m = 0, c1m = 0, c3m = 0, r4m = 0;
        for (auto& x : r1v) r1m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
        for (auto& x : r3v) r3m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
        for (auto& x : c0v) c0m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
        for (auto& x : c1v) c1m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
        for (auto& x : c3v) c3m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
        for (auto& x : r4v) r4m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);

        for (const auto& r0 : r0v) {
            uint8_t p0[3] = {r0.a, r0.b, r0.c};
            for (int i1 = 0; i1 < 3; ++i1) {
                if (i1 > 0 && p0[i1] == p0[i1 - 1]) continue;
                int x01 = p0[i1];
                if (!((c1m >> x01) & 1)) continue;
                int va = p0[(i1 + 1) % 3], vb = p0[(i1 + 2) % 3];
                bool ab = ((c3m >> vb) & 1), ba = (va != vb) && ((c3m >> va) & 1);
                if (!ab && !ba) continue;
                for (const auto& c1 : c1v) {
                    uint8_t rc1[2];
                    if (c1.a == x01) { rc1[0] = c1.b; rc1[1] = c1.c; }
                    else if (c1.b == x01) { rc1[0] = c1.a; rc1[1] = c1.c; }
                    else if (c1.c == x01) { rc1[0] = c1.a; rc1[1] = c1.b; }
                    else continue;
                    int nc1 = (rc1[0] == rc1[1]) ? 1 : 2;
                    for (int sc1 = 0; sc1 < nc1; ++sc1) {
                        int x11 = rc1[sc1], x21 = rc1[1 - sc1];
                        if (!((r4m >> x21) & 1)) continue;
                        const auto& r2v = by2[x11][g[12]]; if (r2v.empty()) continue;
                        g[1] = x01; g[11] = x11; g[21] = x21;
                        for (const auto& r4 : r4v) {
                            uint8_t rr4[2];
                            if (r4.a == x21) { rr4[0] = r4.b; rr4[1] = r4.c; }
                            else if (r4.b == x21) { rr4[0] = r4.a; rr4[1] = r4.c; }
                            else if (r4.c == x21) { rr4[0] = r4.a; rr4[1] = r4.b; }
                            else continue;
                            bool r4_01 = ((c3m >> rr4[1]) & 1), r4_10 = (rr4[0] != rr4[1]) && ((c3m >> rr4[0]) & 1);
                            if (!r4_01 && !r4_10) continue;
                            for (int sw0 = 0; sw0 < 2; ++sw0) {
                                if (sw0 ? !ba : !ab) continue;
                                g[2] = sw0 ? vb : va; g[3] = sw0 ? va : vb;
                                const auto& c2v = by2[g[2]][g[12]]; if (c2v.empty()) continue;
                                for (int sw4 = 0; sw4 < 2; ++sw4) {
                                    if (sw4 ? !r4_10 : !r4_01) continue;
                                    g[22] = sw4 ? rr4[1] : rr4[0]; g[23] = sw4 ? rr4[0] : rr4[1];
                                    int x13 = (int)mod_pos(target_s1 - (g[3] + g[8] + g[18] + g[23]), p);
                                    if ((g[3]*g[3] + g[8]*g[8] + x13*x13 + g[18]*g[18] + g[23]*g[23]) % p != S2) continue;
                                    g[13] = x13;
                                    for (const auto& c2 : c2v) {
                                        uint8_t rc2[2];
                                        if (c2.a == g[22]) { rc2[0] = c2.b; rc2[1] = c2.c; }
                                        else if (c2.b == g[22]) { rc2[0] = c2.a; rc2[1] = c2.c; }
                                        else if (c2.c == g[22]) { rc2[0] = c2.a; rc2[1] = c2.b; }
                                        else continue;
                                        int nc2 = (rc2[0] == rc2[1]) ? 1 : 2;
                                        for (int sc2 = 0; sc2 < nc2; ++sc2) {
                                            int x7 = rc2[sc2], x17 = rc2[1 - sc2];
                                            if (!((r1m >> x7) & 1) || !((r3m >> x17) & 1)) continue;
                                            g[7] = x7; g[17] = x17;
                                            for (const auto& r2 : r2v) {
                                                uint8_t rr2[2];
                                                if (r2.a == x13) { rr2[0] = r2.b; rr2[1] = r2.c; }
                                                else if (r2.b == x13) { rr2[0] = r2.a; rr2[1] = r2.c; }
                                                else if (r2.c == x13) { rr2[0] = r2.a; rr2[1] = r2.b; }
                                                else continue;
                                                int nr2 = (rr2[0] == rr2[1]) ? 1 : 2;
                                                for (int sr2 = 0; sr2 < nr2; ++sr2) {
                                                    int x10 = rr2[sr2], x14 = rr2[1 - sr2];
                                                    if (!((c0m >> x10) & 1)) continue;
                                                    g[10] = x10; g[14] = x14;
                                                    for (const auto& c0 : c0v) {
                                                        uint8_t rc0[2];
                                                        if (c0.a == x10) { rc0[0] = c0.b; rc0[1] = c0.c; }
                                                        else if (c0.b == x10) { rc0[0] = c0.a; rc0[1] = c0.c; }
                                                        else if (c0.c == x10) { rc0[0] = c0.a; rc0[1] = c0.b; }
                                                        else continue;
                                                        int nc0 = (rc0[0] == rc0[1]) ? 1 : 2;
                                                        for (int sc0 = 0; sc0 < nc0; ++sc0) {
                                                            int x5 = rc0[sc0], x15 = rc0[1 - sc0];
                                                            if (!((r1m >> x5) & 1) || !((r3m >> x15) & 1)) continue;
                                                            int x9 = (int)mod_pos(target_s1 - (x5 + g[6] + x7 + g[8]), p);
                                                            if ((x5*x5 + g[6]*g[6] + x7*x7 + g[8]*g[8] + x9*x9) % p != S2) continue;
                                                            int x19 = (int)mod_pos(target_s1 - (x15 + g[16] + x17 + g[18]), p);
                                                            if ((x15*x15 + g[16]*g[16] + x17*x17 + g[18]*g[18] + x19*x19) % p != S2) continue;
                                                            if (mod_pos(g[4] + x9 + x14 + x19 + g[24], p) != target_s1) continue;
                                                            if ((g[4]*g[4] + x9*x9 + x14*x14 + x19*x19 + g[24]*g[24]) % p != S2) continue;
                                                            g[5] = x5; g[15] = x15; g[9] = x9; g[19] = x19;
                                                            if (!cb(g)) return true;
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
        return false;
    };

    int g[25]{};
    for (int x12 = 0; x12 < p; ++x12) {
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
                        if (check_x(g)) return;
                    } while (std::next_permutation(p1.begin(), p1.end()));
                }
            } while (std::next_permutation(p0.begin(), p0.end()));
        }
    }
}

// 1. Independent exhaustive re-verification of p=5 S2 in {10,15} (mod 25) proof
static void run_p5_proof(int which_mode = 0) { // 0=both, 1=rk9 only, 2=rk78 only
    auto t0 = std::chrono::steady_clock::now();
    std::set<Vec14> orb5_rem;
    std::map<std::tuple<int, bool, bool>, int> f5_pts_strat;
    std::set<Vec14> orb5_all, orb5_j0, orb5_lat_sm;
    int nz_cnt = 0;
    enumerate_xskeleton_fp(5, 0, 0, [&](const int g_arr[25]) -> bool {
        bool nz = false;
        for (int k = 0; k < 25; ++k) if (g_arr[k] != 0) { nz = true; break; }
        if (!nz) return true;
        ++nz_cnt;
        Grid25 g{}; for (int k = 0; k < 25; ++k) g[k] = g_arr[k];
        Vec14 u = grid_to_u(g, 5);
        int rk = jrank_mod_p(u, 5);
        bool il = in_latin_mod(g);
        bool iu = in_upi_mod(g);
        f5_pts_strat[{rk, il, iu}]++;
        Vec14 cu = canon_g32(u, 5);
        orb5_all.insert(cu);
        if (rk == 0) orb5_j0.insert(cu);
        else if (rk == 10 && il) orb5_lat_sm.insert(cu);
        else orb5_rem.insert(cu);
        return true;
    });
    std::cout << "P5_F5_S0 nz=" << nz_cnt << " orbs=" << orb5_all.size()
              << " j0_orbs=" << orb5_j0.size() << " lat_sm_orbs=" << orb5_lat_sm.size()
              << " rem_orbs=" << orb5_rem.size() << std::endl;
    for (const auto& [k, v] : f5_pts_strat) {
        auto [rk, il, iu] = k;
        std::cout << "P5_F5_STRAT rk=" << rk << " il=" << il << " iu=" << iu << " cnt=" << v << std::endl;
    }

    // Lift orb5_rem exhaustively to mod 25 keeping S2 in {10, 15}
    std::unordered_set<Vec14, Vec14Hash> set25;
    for (const auto& u5 : orb5_rem) {
        auto stab5 = stabilizer_g32_pm(u5, 5);
        std::vector<Vec14> nexts;
        if (!odd_solve_step(u5, 5, 1, nexts)) continue;
        for (const auto& u25 : nexts) {
            auto g25 = eval_grid(u25, 25);
            int s2 = (int)s2_line(g25, 0, 25);
            if (s2 == 10 || s2 == 15) set25.insert(canon_with_stab(u25, stab5, 25));
        }
    }
    std::vector<Vec14> orb25(set25.begin(), set25.end());
    std::sort(orb25.begin(), orb25.end());
    std::cout << "P5_MOD25 orbits=" << orb25.size() << " dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;

    std::map<int, int> rk25_cnt, rk25_cons;
    for (const auto& u25 : orb25) {
        int rk5 = jrank_mod_p(u25, 5);
        rk25_cnt[rk5]++;
        // check consistency only without enumerating all 5^d!
        auto fs = eval_f_exact(u25);
        int64_t Jp[10][14]{};
        eval_jac_affine(u25, 0, Jp, 5);
        int64_t A[10][15]{};
        for (int q = 0; q < 10; ++q) {
            for (int i = 0; i < 14; ++i) A[q][i] = Jp[q][i];
            A[q][14] = mod_pos(-(fs[q] / 25), 5);
        }
        int rk = 0;
        for (int c = 0; c < 14 && rk < 10; ++c) {
            int piv = -1; for (int r = rk; r < 10; ++r) if (A[r][c] != 0) { piv = r; break; }
            if (piv < 0) continue;
            if (piv != rk) for (int j = c; j < 15; ++j) std::swap(A[rk][j], A[piv][j]);
            int64_t inv = mod_pow_m(A[rk][c], 3, 5);
            for (int j = c; j < 15; ++j) A[rk][j] = (A[rk][j] * inv) % 5;
            for (int r = 0; r < 10; ++r) if (r != rk && A[r][c] != 0) {
                int64_t f = A[r][c];
                for (int j = c; j < 15; ++j) A[r][j] = mod_pos(A[r][j] - f * A[rk][j], 5);
            }
            ++rk;
        }
        bool ok = true;
        for (int r = rk; r < 10; ++r) if (A[r][14] != 0) ok = false;
        if (ok) rk25_cons[rk5]++;
    }
    for (auto [rk, c] : rk25_cnt) {
        std::cout << "  rk25=" << rk << " total=" << c << " cons125=" << rk25_cons[rk] << std::endl;
    }

    // Exact linear consistency check mod 625 for each consistent u25:
    // f(u25 + 25*v) = f(u25) + 25*J(u25)*v (mod 625) -> J(u25)*v = -(f(u25)/25) (mod 25)
    std::map<std::tuple<bool, bool, int>, int> cons625_strat;
    std::vector<Vec14> orb25_cons625;
    for (const auto& u25 : orb25) {
        auto fs = eval_f_exact(u25);
        int64_t J25[10][14]{};
        eval_jac_affine(u25, 0, J25, 25);
        // Check consistency mod 5 first
        bool ok5 = true;
        for (int q = 0; q < 10; ++q) if (fs[q] % 25 != 0) { ok5 = false; break; }
        if (!ok5) continue;
        // SNF of J25 mod 25 (E = 2)
        // Quick Z/25Z linear solve:
        // Use snf_zp with E=4 (mod 625) — if any eval >= 2, fallback to E=8
        std::array<int, 10> ev{};
        std::vector<std::vector<int64_t>> U, V;
        int E_use = 4;
        if (!snf_zp(u25, 5, E_use, ev, U, V)) {
            E_use = 8;
            if (!snf_zp(u25, 5, E_use, ev, U, V)) {
                std::cout << "SNF_FAIL_U25" << std::endl; continue;
            }
        }
        int64_t PE = 1; for (int i = 0; i < E_use; ++i) PE *= 5;
        bool ok625 = true;
        for (int i = 0; i < 10; ++i) {
            i128 uf = 0;
            for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fs[q], PE);
            int64_t uf_mod = mod_pos(uf, PE);
            // need uf_mod + 25 * 5^{ev[i]} * delta_i == 0 (mod 625) -> (uf_mod / 25) divisible by 5^{min(1, ev[i])}
            int req = 2 + std::min(2, ev[i]); // mod 5^{min(4, 2 + ev[i])} == 0! Wait: 25 * 5^{ev[i]} * delta_i is 0 mod 5^{min(4, 2+ev[i])}!
            int64_t mreq = 1; for (int z = 0; z < std::min(4, 2 + ev[i]); ++z) mreq *= 5;
            if (uf_mod % mreq != 0) { ok625 = false; break; }
        }
        if (ok625) {
            auto g25 = eval_grid(u25, 25);
            bool il25 = in_latin_mod(g25), iu25 = in_upi_mod(g25);
            int rk5 = jrank_mod_p(u25, 5);
            cons625_strat[{il25, iu25, rk5}]++;
            orb25_cons625.push_back(u25);
        }
    }
    std::cout << "P5_U25_CONS625 total=" << orb25_cons625.size() << std::endl;
    for (const auto& [k, v] : cons625_strat) {
        auto [il, iu, rk] = k;
        std::cout << "  il25=" << il << " iu25=" << iu << " rk5=" << rk << " cnt=" << v << std::endl;
    }

    // Check SNF evals mod 25 and exact mod 3125 consistency for the 60 (il25=0, iu25=0) orbits
    // using f(u25 + 25*v0 + 125*v1) == f(u25 + 25*v0) + 125*J(u25)*v1 (mod 3125)!
    std::map<std::array<int, 10>, int> both0_ev_hist;
    int both0_cons3125 = 0;
    for (const auto& u25 : orb25_cons625) {
        auto g25 = eval_grid(u25, 25);
        if (in_latin_mod(g25) || in_upi_mod(g25)) continue;
        std::array<int, 10> ev{};
        std::vector<std::vector<int64_t>> U, V;
        snf_zp(u25, 5, 8, ev, U, V);
        both0_ev_hist[ev]++;

        // Solve J(u25)*v == -f(u25)/25 (mod 25) in delta = V^{-1} v:
        // For ev[i]==0: delta[i] mod 25 is uniquely fixed!
        // For ev[i]==1: delta[i] mod 5 is uniquely fixed, delta[i] = d0[i] + 5*d1[i] where d1[i] is free mod 5 (for 3125, 125*5*d1[i] = 625*d1[i] fixes row i mod 3125!)
        // For ev[i]>=2: delta[i] mod 5 (d0[i]) is free mod 5, and d1[i] does NOT affect mod 3125!
        auto fs = eval_f_exact(u25);
        int64_t PE = 390625LL; // 5^8
        int64_t d_base[14]{};
        std::vector<int> free_d0;
        std::vector<int> rows_ge2, rows_e1;
        for (int i = 0; i < 10; ++i) {
            i128 uf = 0;
            for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fs[q], PE);
            int64_t uf_mod = mod_pos(uf, PE);
            if (ev[i] == 0) {
                d_base[i] = mod_pos(-(uf_mod / 25), 25);
            } else if (ev[i] == 1) {
                d_base[i] = mod_pos(-(uf_mod / 125), 5);
                rows_e1.push_back(i);
            } else {
                free_d0.push_back(i);
                rows_ge2.push_back(i);
            }
        }
        for (int i = 10; i < 14; ++i) free_d0.push_back(i);

        // Enumerate all d0 in {0..4}^{free_d0.size()}
        int nf = (int)free_d0.size();
        int64_t tot = 1; for (int z = 0; z < nf; ++z) tot *= 5;
        Vec14 v_base{};
        for (int r = 0; r < 14; ++r) {
            i128 s = 0; for (int c = 0; c < 14; ++c) s += (i128)V[r][c] * d_base[c];
            v_base[r] = mod_pos(s, 25);
        }
        std::vector<Vec14> cols_v(nf);
        for (int fi = 0; fi < nf; ++fi) {
            int col = free_d0[fi];
            for (int r = 0; r < 14; ++r) cols_v[fi][r] = mod_pos(V[r][col], 5);
        }
        for (int64_t idx = 0; idx < tot; ++idx) {
            int64_t t = idx;
            Vec14 u = u25;
            for (int r = 0; r < 14; ++r) u[r] += 25 * v_base[r];
            for (int fi = 0; fi < nf; ++fi) {
                int c = (int)(t % 5); t /= 5;
                if (c) for (int r = 0; r < 14; ++r) u[r] += 25 * c * cols_v[fi][r];
            }
            for (int r = 0; r < 14; ++r) u[r] %= 625;
            auto fsu = eval_f_exact(u);
            bool ok = true;
            for (int i : rows_e1) {
                i128 uf = 0; for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fsu[q], 3125);
                if (mod_pos(uf, 625) != 0) { ok = false; break; }
            }
            if (!ok) continue;
            for (int i : rows_ge2) {
                i128 uf = 0; for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fsu[q], 3125);
                if (mod_pos(uf, 3125) != 0) { ok = false; break; }
            }
            if (ok) ++both0_cons3125;
        }
    }
    std::cout << "BOTH0 cons3125=" << both0_cons3125 << std::endl;
    for (const auto& [ev, c] : both0_ev_hist) {
        std::cout << "  both0 snf=[";
        for (int i = 0; i < 10; ++i) std::cout << ev[i] << (i < 9 ? "," : "");
        std::cout << "] cnt=" << c << std::endl;
    }
    // Now run the EXACT same SNF quadratic expansion mod 3125 across ALL 4,260 remaining u25 orbits
    // (500 iu1_only + 3,760 both1) and collect ALL surviving u125 / u625 / u3125 states!
    auto t_rem = std::chrono::steady_clock::now();
    std::map<std::tuple<int, bool, bool>, uint64_t> rem_v0_pass_strat;
    std::map<std::pair<int, std::array<int, 10>>, int> rem_ev_hist;
    std::vector<Vec14> v0_surv_rk78;
    std::unordered_set<Vec14, Vec14Hash> seen_u125_rk78, seen_u125_rk9;
    uint64_t rk9_v0_pass = 0, rk9_v0_out125 = 0;

    for (const auto& u25 : orb25_cons625) {
        auto g25 = eval_grid(u25, 25);
        bool il25 = in_latin_mod(g25), iu25 = in_upi_mod(g25);
        if (!il25 && !iu25) continue;
        int rk5 = jrank_mod_p(u25, 5);
        if (which_mode == 1 && rk5 != 9) continue;
        if ((which_mode == 2 || which_mode == 3 || which_mode == 4) && rk5 == 9) continue;
        std::array<int, 10> ev{};
        std::vector<std::vector<int64_t>> U, V;
        snf_zp(u25, 5, 8, ev, U, V);
        rem_ev_hist[{rk5, ev}]++;

        auto fs = eval_f_exact(u25);
        int64_t PE = 390625LL;
        int64_t d_base[14]{};
        std::vector<int> free_d0, rows_ge2, rows_e1;
        for (int i = 0; i < 10; ++i) {
            i128 uf = 0;
            for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fs[q], PE);
            int64_t uf_mod = mod_pos(uf, PE);
            if (ev[i] == 0) {
                d_base[i] = mod_pos(-(uf_mod / 25), 25);
            } else if (ev[i] == 1) {
                d_base[i] = mod_pos(-(uf_mod / 125), 5);
                rows_e1.push_back(i);
            } else {
                free_d0.push_back(i);
                rows_ge2.push_back(i);
            }
        }
        for (int i = 10; i < 14; ++i) free_d0.push_back(i);

        int nf = (int)free_d0.size();
        int64_t tot = 1; for (int z = 0; z < nf; ++z) tot *= 5;
        Vec14 v_base{};
        for (int r = 0; r < 14; ++r) {
            i128 s = 0; for (int c = 0; c < 14; ++c) s += (i128)V[r][c] * d_base[c];
            v_base[r] = mod_pos(s, 25);
        }
        std::vector<Vec14> cols_v(nf);
        for (int fi = 0; fi < nf; ++fi) {
            int col = free_d0[fi];
            for (int r = 0; r < 14; ++r) cols_v[fi][r] = mod_pos(V[r][col], 5);
        }
        // Precompute U[i] * f(u_base + 25 * sum c_fi * cols_v[fi]) mod 3125 for i in rows_e1 U rows_ge2!
        Vec14 u_base = u25;
        for (int r = 0; r < 14; ++r) u_base[r] = mod_pos(u_base[r] + 25 * v_base[r], 625);
        auto f_b = eval_f_exact(u_base);

        std::vector<int> check_rows;
        std::vector<int64_t> check_mods;
        for (int i : rows_e1) { check_rows.push_back(i); check_mods.push_back(625); }
        for (int i : rows_ge2) { check_rows.push_back(i); check_mods.push_back(3125); }
        int nc = (int)check_rows.size();

        // For each row r_idx in 0..nc-1:
        // val = const_c[r_idx] + sum_a lin_c[r_idx][a] * c_a + sum_{a<=b} quad_c[r_idx][a][b] * c_a * c_b (mod 3125)
        //Wait: 25 * J(u_base) * cols_v is multiple of 25 (in fact 125 for e1, 625 for ge2? Wait: J(u_base) = J(u25) + 25*J(v_base), so U_i*J(u_base)*cols_v is divisible by 5^{min(ev[i], 1)}*25? No: cols_v has ev>=2, so U_i*J(u25)*cols_v == 0 mod 25! Wait: 25 * 25 = 625!)
        // Compute directly mod 3125 using exact integer dot products!
        std::vector<int64_t> const_c(nc, 0);
        std::vector<std::vector<int64_t>> lin_c(nc, std::vector<int64_t>(nf, 0));
        std::vector<std::vector<std::vector<int64_t>>> quad_c(nc, std::vector<std::vector<int64_t>>(nf, std::vector<int64_t>(nf, 0)));
        // M_comb[ri][a][b] = sum_q U[i][q] * M10_Z[q][a][b] (mod 3125)
        std::vector<std::array<std::array<int64_t, 14>, 14>> M_comb(nc);
        for (int ri = 0; ri < nc; ++ri) {
            int i_row = check_rows[ri];
            i128 s0 = 0;
            for (int q = 0; q < 10; ++q) s0 += (i128)U[i_row][q] * mod_pos(f_b[q], 3125);
            const_c[ri] = mod_pos(s0, 3125);
            for (int a = 0; a < 14; ++a) {
                for (int b = 0; b < 14; ++b) {
                    i128 sm = 0;
                    for (int q = 0; q < 10; ++q) sm += (i128)U[i_row][q] * M10_Z[q][a][b];
                    M_comb[ri][a][b] = mod_pos(sm, 3125);
                }
            }
            for (int fi = 0; fi < nf; ++fi) {
                int64_t sl = 0;
                for (int a = 0; a < 14; ++a) {
                    for (int b = 0; b < 14; ++b) {
                        sl += 25LL * u_base[a] * M_comb[ri][a][b] * cols_v[fi][b];
                    }
                }
                lin_c[ri][fi] = mod_pos(sl, 3125);
                for (int fj = fi; fj < nf; ++fj) {
                    int64_t sq = 0;
                    if (fi == fj) {
                        // 625 * (1/2) * cols_v^T M_comb cols_v: compute via exact sum_q U[i][q] * f(cols_v)
                        auto fv = eval_f_exact(cols_v[fi]);
                        i128 sf = 0;
                        for (int q = 0; q < 10; ++q) sf += (i128)U[i_row][q] * mod_pos(fv[q], 3125);
                        sq = mod_pos(625 * sf, 3125);
                    } else {
                        for (int a = 0; a < 14; ++a)
                            for (int b = 0; b < 14; ++b)
                                sq += 625LL * cols_v[fi][a] * M_comb[ri][a][b] * cols_v[fj][b];
                    }
                    quad_c[ri][fi][fj] = mod_pos(sq, 3125);
                }
            }
        }

        for (int64_t idx = 0; idx < tot; ++idx) {
            int64_t t = idx;
            int cv[14]{};
            for (int fi = 0; fi < nf; ++fi) { cv[fi] = (int)(t % 5); t /= 5; }
            bool ok = true;
            for (int ri = 0; ri < nc; ++ri) {
                int64_t val = const_c[ri];
                for (int fi = 0; fi < nf; ++fi) {
                    int c = cv[fi];
                    if (!c) continue;
                    val += c * lin_c[ri][fi];
                    for (int fj = fi; fj < nf; ++fj) {
                        if (cv[fj]) val += c * cv[fj] * quad_c[ri][fi][fj];
                    }
                }
                if (val % check_mods[ri] != 0) { ok = false; break; }
            }
            if (!ok) continue;

            Vec14 u = u_base;
            for (int fi = 0; fi < nf; ++fi) {
                int c = cv[fi];
                if (c) for (int r = 0; r < 14; ++r) u[r] += 25 * c * cols_v[fi][r];
            }
            for (int r = 0; r < 14; ++r) u[r] %= 625;
            // u mod 125 (and partial mod 625 for ev==0) is consistent mod 3125!
            auto g125 = eval_grid(u, 125);
            bool il125 = in_latin_mod(g125), iu125 = in_upi_mod(g125);
            rem_v0_pass_strat[{rk5, il125, iu125}]++;
            if (rk5 == 9) {
                ++rk9_v0_pass;
                if (!il125 && !iu125) ++rk9_v0_out125;
                seen_u125_rk9.insert(canon_g32(u, 125));
            } else {
                Vec14 u125_c = u;
                for (int r = 0; r < 14; ++r) u125_c[r] %= 125;
                if (seen_u125_rk78.insert(canon_g32(u125_c, 125)).second) {
                    v0_surv_rk78.push_back(u125_c);
                }
            }
        }
    }
    std::cout << "REM_V0_PASS dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_rem).count()
              << "s rk9_v0_pass=" << rk9_v0_pass << " rk9_v0_out125=" << rk9_v0_out125
              << " rk9_u125_orbs=" << seen_u125_rk9.size()
              << " rk78_u125_orbs=" << v0_surv_rk78.size() << std::endl;
    for (const auto& [k, v] : rem_v0_pass_strat) {
        auto [rk, il, iu] = k;
        std::cout << "  v0_pass rk5=" << rk << " il125=" << il << " iu125=" << iu << " cnt=" << v << std::endl;
    }
    for (const auto& [k, c] : rem_ev_hist) {
        std::cout << "  rem rk5=" << k.first << " snf=[";
        for (int i = 0; i < 10; ++i) std::cout << k.second[i] << (i < 9 ? "," : "");
        std::cout << "] cnt=" << c << std::endl;
    }
    // Check 1: Test ALL rk9_u125_orbs (1,562,500) for consistency mod 5^6 and check g5 (3125) + lifted g6 (5^6) + g10 (5^{10})!
    std::mt19937_64 rng(20260909);
    if (which_mode == 0 || which_mode == 1) {
    auto t_check6 = std::chrono::steady_clock::now();
    uint64_t rk9_cons6 = 0, rk9_esc5 = 0, rk9_esc6 = 0, rk9_esc10 = 0, rk9_snf_fail = 0;
    uint64_t rk9_idx = 0;
    for (const auto& u125 : seen_u125_rk9) {
        auto fs = eval_f_exact(u125);
        std::array<int, 10> ev{};
        int64_t U[10][10], V[14][14];
        int E_u = 6;
        if (!snf_zp_fast(u125, 5, 6, ev, U, V)) {
            E_u = 10;
            if (!snf_zp_fast(u125, 5, 10, ev, U, V)) { ++rk9_snf_fail; continue; }
        }
        int64_t PE = 1;
        for (int z = 0; z < E_u; ++z) PE *= 5;
        bool ok6 = true;
        int64_t d_fix[14]{};
        for (int i = 0; i < 10; ++i) {
            i128 uf = 0;
            for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fs[q], PE);
            int64_t uf_mod = mod_pos(uf, PE);
            int64_t mreq = 1; for (int z = 0; z < std::min(6, 3 + ev[i]); ++z) mreq *= 5;
            if (uf_mod % mreq != 0) { ok6 = false; break; }
            if (ev[i] <= 2) {
                int64_t pei = 125; for (int z = 0; z < ev[i]; ++z) pei *= 5;
                d_fix[i] = mod_pos(-(uf_mod / pei), 125);
            }
        }
        if (!ok6) continue;
        ++rk9_cons6;
        Vec14 u5 = u125;
        for (int r = 0; r < 14; ++r) {
            i128 s = 0; for (int c = 0; c < 10; ++c) s += (i128)V[r][c] * d_fix[c];
            u5[r] = mod_pos(u5[r] + 125 * s, 3125);
        }
        auto g5 = eval_grid(u5, 3125);
        bool out5 = (!in_latin_mod(g5) && !in_upi_mod(g5));
        if (out5) ++rk9_esc5;
        if (rk9_idx < 5) {
            auto fs5 = eval_f_exact(u5);
            std::cout << "DBG_RK9 idx=" << rk9_idx << " out5=" << out5 << " fs5[0]%3125=" << mod_pos(fs5[0], 3125)
                      << " fs5[9]%3125=" << mod_pos(fs5[9], 3125) << " s2_25=" << s2_line(g5, 0, 25) << std::endl;
        }
        if (rk9_idx % 200000 == 199999) {
            std::cout << "DBG_RK9_PROG idx=" << rk9_idx << " cons6=" << rk9_cons6 << " esc5=" << rk9_esc5 << std::endl;
        }
        if ((out5 && rk9_esc5 <= 20) || (rk9_idx % 500 == 0)) {
            Vec14 u10{}; std::array<int, 10> ev10{};
            if (hensel_snf_lift(u5, 5, 10, 5, 10, u10, ev10, rng)) {
                auto g6 = eval_grid(u10, 15625);
                if (!in_latin_mod(g6) && !in_upi_mod(g6)) ++rk9_esc6;
                auto g10 = eval_grid(u10, 9765625LL);
                if (!in_latin_mod(g10) && !in_upi_mod(g10)) ++rk9_esc10;
            }
        }
        ++rk9_idx;
    }
    std::cout << "RK9_CHECK6 dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_check6).count()
              << "s cons6=" << rk9_cons6 << " snf_fail=" << rk9_snf_fail
              << " esc5=" << rk9_esc5 << " esc6_sampled=" << rk9_esc6 << " esc10_sampled=" << rk9_esc10 << std::endl;
    }

    if (which_mode == 3) {
        // Fast deep audit of ALL il125=0 (out125 + iu1_only) from rk78:
        // 1. Filter v0_surv_rk78 to il125=0 (takes < 1s)
        // 2. Check cons6 on all out125 (400,000) and sample iu1 (50,000) -> ~15s!
        // 3. Exhaustively lift ALL out125 cons6 (6,500) to 5^4 -> 5^5 -> 5^6 -> ... -> 5^{10},
        //    and test iu1_e2 / iu1_e3 for escape to 5^{12}!
        auto t_d0 = std::chrono::steady_clock::now();
        std::vector<Vec14> out125_all, iu1_all;
        for (const auto& u125 : v0_surv_rk78) {
            auto g125 = eval_grid(u125, 125);
            if (in_latin_mod(g125)) continue;
            if (!in_upi_mod(g125)) out125_all.push_back(u125);
            else if (iu1_all.size() < 20000) iu1_all.push_back(u125);
        }
        std::cout << "DEEP3_FILTER out125_raw=" << out125_all.size() << " iu1_sample=" << iu1_all.size() << std::endl;

        std::vector<Vec14> out125_cons6, iu1_e2, iu1_e3;
        const int64_t PE6 = 15625;
        auto filter_cons6 = [&](const std::vector<Vec14>& src, std::vector<Vec14>& dst, bool collect_iu1) {
            for (const auto& u125 : src) {
                auto fs = eval_f_exact(u125);
                std::array<int, 10> ev{}; int64_t U[10][10], V[14][14];
                int E_u = 6;
                if (!snf_zp_fast(u125, 5, 6, ev, U, V)) {
                    E_u = 10;
                    if (!snf_zp_fast(u125, 5, 10, ev, U, V)) {
                        if (!collect_iu1) dst.push_back(u125);
                        continue;
                    }
                }
                int64_t PE = (E_u == 6) ? PE6 : 9765625LL;
                bool ok6 = true;
                for (int i = 0; i < 10; ++i) {
                    int64_t uf = 0;
                    for (int q = 0; q < 10; ++q) {
                        int64_t fq = (int64_t)(fs[q] % PE); if (fq < 0) fq += PE;
                        uf += U[i][q] * fq;
                    }
                    int64_t uf_mod = uf % PE; if (uf_mod < 0) uf_mod += PE;
                    int64_t mreq = 1; for (int z = 0; z < std::min(6, 3 + ev[i]); ++z) mreq *= 5;
                    if (uf_mod % mreq != 0) { ok6 = false; break; }
                }
                if (ok6) {
                    if (!collect_iu1) dst.push_back(u125);
                    else {
                        int em = *std::max_element(ev.begin(), ev.end());
                        if (em == 2 && iu1_e2.size() < 200) iu1_e2.push_back(u125);
                        if (em == 3 && iu1_e3.size() < 200) iu1_e3.push_back(u125);
                    }
                }
            }
        };
        filter_cons6(out125_all, out125_cons6, false);
        filter_cons6(iu1_all, iu1_e2, true);
        std::cout << "DEEP3_CONS6 out125_cons6=" << out125_cons6.size()
                  << " iu1_e2=" << iu1_e2.size() << " iu1_e3=" << iu1_e3.size()
                  << " dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_d0).count() << "s" << std::endl;

        // Exhaustive check on ALL 6,500 out125_cons6 using exact quadratic expansion mod 5^7!
        // Since ev = [0..0, 1, 3, 3..5], d[0..6] fixed mod 125, d[7] fixed mod 25 (d0[7] fixed),
        // ONLY 6 coords d0[8..13] mod 5 (5^6 = 15,625) vary at 5^4, and rows 8, 9 (ev>=3) are independent of d1 at mod 5^7!
        const int64_t PE7 = 78125;
        uint64_t out_pass7 = 0, out_pass10 = 0;
        std::vector<Vec14> out_u6_surv;
        for (const auto& u125 : out125_cons6) {
            std::array<int, 10> ev{}; int64_t U[10][10], V[14][14];
            if (!snf_zp_fast(u125, 5, 10, ev, U, V)) continue;
            int64_t PE10 = 9765625LL;
            auto fs = eval_f_exact(u125);
            int64_t d_fix[14]{};
            for (int i = 0; i < 8; ++i) {
                int64_t uf = 0;
                for (int q = 0; q < 10; ++q) { int64_t fq = (int64_t)(fs[q] % PE10); if (fq < 0) fq += PE10; uf += U[i][q] * fq; }
                int64_t uf_mod = mod_pos(uf, PE10);
                if (ev[i] == 0) d_fix[i] = mod_pos(-(uf_mod / 125), 125);
                else if (ev[i] == 1) d_fix[i] = mod_pos(-(uf_mod / 625), 25);
            }
            Vec14 u_base = u125;
            for (int r = 0; r < 14; ++r) {
                int64_t s = 0; for (int c = 0; c < 8; ++c) s += V[r][c] * d_fix[c];
                u_base[r] = mod_pos(u_base[r] + 125 * s, 3125);
            }
            // Also fix d1[7] at 5^6? No: rows 8, 9 have ev >= 3, so 625*J(u)*v1 == 0 (mod 5^7) for ALL v1!
            // Precompute quadratic polys in c_0..c_5 = d0[8..13] mod 5 for rows 8 and 9 mod 5^7!
            Vec14 cols_v[6];
            for (int fi = 0; fi < 6; ++fi) {
                for (int r = 0; r < 14; ++r) cols_v[fi][r] = mod_pos(V[r][8 + fi], 5);
            }
            auto fb = eval_f_exact(u_base);
            int64_t const_c[2]{}, lin_c[2][6]{}, quad_c[2][6][6]{};
            for (int ri = 0; ri < 2; ++ri) {
                int i_row = 8 + ri;
                int64_t s0 = 0;
                for (int q = 0; q < 10; ++q) { int64_t fq = (int64_t)(fb[q] % PE7); if (fq < 0) fq += PE7; s0 += U[i_row][q] * fq; }
                const_c[ri] = mod_pos(s0, PE7);
                int64_t M_comb[14][14]{};
                for (int a = 0; a < 14; ++a) for (int b = 0; b < 14; ++b) {
                    int64_t sm = 0;
                    for (int q = 0; q < 10; ++q) sm += U[i_row][q] * M10_Z[q][a][b];
                    M_comb[a][b] = mod_pos(sm, PE7);
                }
                for (int fi = 0; fi < 6; ++fi) {
                    int64_t sl = 0;
                    for (int a = 0; a < 14; ++a) for (int b = 0; b < 14; ++b) sl += 125LL * u_base[a] * M_comb[a][b] * cols_v[fi][b];
                    lin_c[ri][fi] = mod_pos(sl, PE7);
                    for (int fj = fi; fj < 6; ++fj) {
                        int64_t sq = 0;
                        if (fi == fj) {
                            auto fv = eval_f_exact(cols_v[fi]);
                            int64_t sf = 0;
                            for (int q = 0; q < 10; ++q) { int64_t fq = (int64_t)(fv[q] % PE7); if (fq < 0) fq += PE7; sf += U[i_row][q] * fq; }
                            sq = mod_pos(15625LL * sf, PE7);
                        } else {
                            for (int a = 0; a < 14; ++a) for (int b = 0; b < 14; ++b) sq += 15625LL * cols_v[fi][a] * M_comb[a][b] * cols_v[fj][b];
                        }
                        quad_c[ri][fi][fj] = mod_pos(sq, PE7);
                    }
                }
            }
            for (int idx = 0; idx < 15625; ++idx) {
                int t = idx; int cv[6];
                for (int fi = 0; fi < 6; ++fi) { cv[fi] = t % 5; t /= 5; }
                bool ok7 = true;
                for (int ri = 0; ri < 2; ++ri) {
                    int64_t val = const_c[ri];
                    for (int fi = 0; fi < 6; ++fi) {
                        int c = cv[fi]; if (!c) continue;
                        val += c * lin_c[ri][fi];
                        for (int fj = fi; fj < 6; ++fj) if (cv[fj]) val += c * cv[fj] * quad_c[ri][fi][fj];
                    }
                    if (val % PE7 != 0) { ok7 = false; break; }
                }
                if (!ok7) continue;
                ++out_pass7;
                Vec14 u4 = u_base;
                for (int fi = 0; fi < 6; ++fi) if (cv[fi]) for (int r = 0; r < 14; ++r) u4[r] = mod_pos(u4[r] + 125 * cv[fi] * cols_v[fi][r], 625);
                if (out_u6_surv.size() < 50000) out_u6_surv.push_back(u4);
            }
        }
        std::cout << "DEEP3_OUT125_PASS7 out_pass7=" << out_pass7 << " dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_d0).count() << "s" << std::endl;

        // If out_pass7 > 0, test lifting survivors to 5^{10}
        if (out_pass7 > 0) {
            std::unordered_set<Vec14, Vec14Hash> cur_set;
            for (const auto& u4 : out_u6_surv) cur_set.insert(canon_g32(u4, 625));
            std::vector<Vec14> cur(cur_set.begin(), cur_set.end());
            std::cout << "  out_u4_orbs=" << cur.size() << std::endl;
            int64_t pk = 625;
            for (int k_from = 4; k_from < 10; ++k_from) {
                int64_t pk1 = pk * 5;
                std::unordered_set<Vec14, Vec14Hash> nxt;
                int out_c = 0;
                for (const auto& u : cur) {
                    auto stab = stabilizer_g32_pm(u, pk);
                    std::vector<Vec14> nexts;
                    if (!odd_solve_step(u, 5, k_from, nexts, 0)) continue;
                    for (const auto& un : nexts) {
                        if (nxt.insert(canon_with_stab(un, stab, pk1)).second) {
                            auto gn = eval_grid(un, pk1);
                            if (!in_latin_mod(gn) && !in_upi_mod(gn)) ++out_c;
                        }
                    }
                }
                cur.assign(nxt.begin(), nxt.end());
                std::cout << "  out125 lift k=" << (k_from + 1) << " orbs=" << cur.size() << " outside_orbs=" << out_c << std::endl;
                pk = pk1;
                if (cur.empty()) break;
            }
            out_pass10 = cur.size();
        }
        std::cout << "DEEP3_OUT125_FINAL pass10=" << out_pass10 << std::endl;

        // Also test iu1_e2 and iu1_e3 escape to 5^{12} via Hensel-SNF!
        for (const auto& [label, grp] : std::vector<std::pair<std::string, std::vector<Vec14>>>{{"iu1_e2", iu1_e2}, {"iu1_e3", iu1_e3}}) {
            int cons4 = 0, cons5 = 0, snf12_ok = 0, esc10 = 0, esc12 = 0;
            for (const auto& u125 : grp) {
                std::vector<Vec14> l4;
                if (!odd_solve_step(u125, 5, 3, l4, 2000)) continue;
                ++cons4;
                std::shuffle(l4.begin(), l4.end(), rng);
                bool got5 = false, got12 = false;
                for (size_t i4 = 0; i4 < l4.size() && i4 < 20 && !got12; ++i4) {
                    std::vector<Vec14> l5;
                    if (!odd_solve_step(l4[i4], 5, 4, l5, 2000)) continue;
                    got5 = true;
                    std::shuffle(l5.begin(), l5.end(), rng);
                    for (size_t i5 = 0; i5 < l5.size() && i5 < 20 && !got12; ++i5) {
                        Vec14 u12{}; std::array<int, 10> ev12{};
                        if (hensel_snf_lift(l5[i5], 5, 13, 5, 12, u12, ev12, rng)) {
                            ++snf12_ok; got12 = true;
                            auto g10 = eval_grid(u12, 9765625LL);
                            if (!in_latin_mod(g10) && !in_upi_mod(g10)) ++esc10;
                            auto g12 = eval_grid(u12, 244140625LL);
                            if (!in_latin_mod(g12) && !in_upi_mod(g12)) {
                                ++esc12;
                                if (esc12 <= 5) {
                                    std::cout << "ALERT_IU1_ESCAPE " << label << " snf=[";
                                    for (int i=0;i<10;++i) std::cout<<ev12[i]<<(i<9?",":"");
                                    std::cout << "] u12=[";
                                    for (int i=0;i<14;++i) std::cout<<u12[i]<<(i<13?",":"");
                                    std::cout << "]" << std::endl;
                                }
                            }
                        }
                    }
                }
                if (got5) ++cons5;
            }
            std::cout << "DEEP3_IU1 " << label << " tested=" << grp.size() << " cons4=" << cons4
                      << " cons5=" << cons5 << " snf12_ok=" << snf12_ok << " esc10=" << esc10 << " esc12=" << esc12 << std::endl;
        }
        return;
    }
    if (which_mode == 4) {
        // Exhaustive audit of ALL U_pi orbits (il25=0,iu25=1; il125=0,iu125=1; il125=1,iu125=1),
        // separating dim=9 U_44 / U_75 from the 118 dim=8 U_pi 3-folds, and lifting to 5^{16}!
        auto t4 = std::chrono::steady_clock::now();
        std::map<std::tuple<int, bool, bool, int>, int> orb25_upi_strat;
        for (const auto& u25 : orb25_cons625) {
            auto g25 = eval_grid(u25, 25);
            bool il = in_latin_mod(g25);
            int um = classify_upi_mod(g25);
            if (!il && um == 0) continue;
            orb25_upi_strat[{jrank_mod_p(u25, 5), il, um != 0, um}]++;
        }
        for (const auto& [k, c] : orb25_upi_strat) {
            auto [rk, il, iu, um] = k;
            std::cout << "AUDIT_U25 rk5=" << rk << " il25=" << il << " iu25=" << iu << " upi_mask=" << um << " cnt=" << c << std::endl;
        }
        std::map<std::tuple<int, bool, int>, uint64_t> u125_upi_strat, u125_cons6_upi_strat;
        std::vector<Vec14> iu1_rk7_e2, iu1_rk7_e3, iu1_rk8_e2, iu1_dim8_cons6, both1_cands;
        const int64_t PE6 = 15625;
        for (const auto& u125 : v0_surv_rk78) {
            auto g125 = eval_grid(u125, 125);
            bool il = in_latin_mod(g125);
            int um = classify_upi_mod(g125);
            int rk5 = jrank_mod_p(u125, 5);
            u125_upi_strat[{rk5, il, um}]++;
            bool check_cons6 = (!il && um != 0);
            if (check_cons6) {
                auto fs = eval_f_exact(u125);
                std::array<int, 10> ev{}; int64_t U[10][10], V[14][14];
                int E_u = 6;
                bool snf_ok = snf_zp_fast(u125, 5, 6, ev, U, V);
                if (!snf_ok) { E_u = 10; snf_ok = snf_zp_fast(u125, 5, 10, ev, U, V); }
                bool ok6 = true;
                if (snf_ok) {
                    int64_t PE = (E_u == 6) ? PE6 : 9765625LL;
                    for (int i = 0; i < 10; ++i) {
                        int64_t uf = 0;
                        for (int q = 0; q < 10; ++q) {
                            int64_t fq = (int64_t)(fs[q] % PE); if (fq < 0) fq += PE;
                            uf += U[i][q] * fq;
                        }
                        int64_t uf_mod = uf % PE; if (uf_mod < 0) uf_mod += PE;
                        int64_t mreq = 1; for (int z = 0; z < std::min(6, 3 + ev[i]); ++z) mreq *= 5;
                        if (uf_mod % mreq != 0) { ok6 = false; break; }
                    }
                }
                if (ok6) {
                    u125_cons6_upi_strat[{rk5, il, um}]++;
                    if (um == 2) iu1_dim8_cons6.push_back(u125);
                    int em = *std::max_element(ev.begin(), ev.end());
                    if (rk5 == 7 && em == 2 && iu1_rk7_e2.size() < 300) iu1_rk7_e2.push_back(u125);
                    if (rk5 == 7 && em == 3 && iu1_rk7_e3.size() < 300) iu1_rk7_e3.push_back(u125);
                    if (rk5 == 8 && em == 2 && iu1_rk8_e2.size() < 300) iu1_rk8_e2.push_back(u125);
                }
            }
            if (il && um != 0 && both1_cands.size() < 300) both1_cands.push_back(u125);
        }
        for (const auto& [k, c] : u125_upi_strat) {
            auto [rk, il, um] = k;
            std::cout << "AUDIT_U125 rk5=" << rk << " il125=" << il << " upi_mask=" << um << " cnt=" << c << std::endl;
        }
        for (const auto& [k, c] : u125_cons6_upi_strat) {
            auto [rk, il, um] = k;
            std::cout << "AUDIT_U125_CONS6 rk5=" << rk << " il125=" << il << " upi_mask=" << um << " cnt=" << c << std::endl;
        }
        std::cout << "AUDIT_DIM8_CONS6 count=" << iu1_dim8_cons6.size() << std::endl;
        auto lift16_test = [&](const std::string& label, const std::vector<Vec14>& grp) {
            int tested = 0, snf16_ok = 0, esc_cert = 0, esc_dim9 = 0, dist16_gt15 = 0;
            for (const auto& u125 : grp) {
                ++tested;
                std::vector<Vec14> l4; if (!odd_solve_step(u125, 5, 3, l4, 1000)) continue;
                std::shuffle(l4.begin(), l4.end(), rng);
                bool done = false;
                for (size_t i4 = 0; i4 < l4.size() && i4 < 10 && !done; ++i4) {
                    std::vector<Vec14> l5; if (!odd_solve_step(l4[i4], 5, 4, l5, 1000)) continue;
                    std::shuffle(l5.begin(), l5.end(), rng);
                    for (size_t i5 = 0; i5 < l5.size() && i5 < 10 && !done; ++i5) {
                        Vec14 u16{}; std::array<int, 10> ev16{};
                        if (hensel_snf_lift(l5[i5], 5, 17, 5, 16, u16, ev16, rng)) {
                            ++snf16_ok; done = true;
                            int em = *std::max_element(ev16.begin(), ev16.end());
                            int k_cert = 16 - em;
                            int64_t mcert = 1; for (int z = 0; z < k_cert; ++z) mcert *= 5;
                            auto gc = eval_grid(u16, mcert);
                            if (!in_latin_mod(gc) && !in_upi_mod(gc)) ++esc_cert;
                            if ((classify_upi_mod(gc) & 1) == 0 && !in_latin_mod(gc)) ++esc_dim9;
                            if (count_distinct_grid(gc) > 15) ++dist16_gt15;
                        }
                    }
                }
            }
            std::cout << "AUDIT_LIFT16 " << label << " tested=" << tested << " snf16_ok=" << snf16_ok
                      << " esc_cert=" << esc_cert << " esc_dim9_or_lat=" << esc_dim9
                      << " dist_gt15=" << dist16_gt15 << std::endl;
        };
        lift16_test("iu1_rk7_e2", iu1_rk7_e2);
        lift16_test("iu1_rk7_e3", iu1_rk7_e3);
        lift16_test("iu1_rk8_e2", iu1_rk8_e2);
        lift16_test("iu1_dim8_cons6", iu1_dim8_cons6);
        lift16_test("both1", both1_cands);
        std::cout << "AUDIT_IU1_DONE dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count() << "s" << std::endl;
        return;
    }
    // Check 2: Test ALL rk78_u125_orbs (2,032,000) for consistency mod 5^6!
    if (which_mode == 0 || which_mode == 2) {
    auto t_78_6 = std::chrono::steady_clock::now();
    std::vector<Vec14> rk78_cons6;
    std::map<std::tuple<int, bool, bool, std::array<int, 10>>, int> rk78_cons6_strat;
    uint64_t rk78_idx = 0;
    const int64_t PE6 = 15625;
    for (const auto& u125 : v0_surv_rk78) {
        if (rk78_idx % 500000 == 499999) {
            std::cout << "DBG_RK78_PROG idx=" << rk78_idx << " cons6=" << rk78_cons6.size() << std::endl;
        }
        ++rk78_idx;
        auto fs = eval_f_exact(u125);
        std::array<int, 10> ev{};
        int64_t U[10][10], V[14][14];
        // Run SNF mod 5^6; if remaining entries are 0 mod 5^4 (best_v >= 4), rows r..9 have mreq = 5^6!
        int E_u = 6;
        if (!snf_zp_fast(u125, 5, 6, ev, U, V)) {
            E_u = 10;
            if (!snf_zp_fast(u125, 5, 10, ev, U, V)) {
                rk78_cons6.push_back(u125);
                continue;
            }
        }
        int64_t PE = (E_u == 6) ? PE6 : 9765625LL;
        bool ok6 = true;
        for (int i = 0; i < 10; ++i) {
            int64_t uf = 0;
            for (int q = 0; q < 10; ++q) {
                int64_t fq = (int64_t)(fs[q] % PE);
                if (fq < 0) fq += PE;
                uf += U[i][q] * fq;
            }
            int64_t uf_mod = uf % PE;
            if (uf_mod < 0) uf_mod += PE;
            int64_t mreq = 1; for (int z = 0; z < std::min(6, 3 + ev[i]); ++z) mreq *= 5;
            if (uf_mod % mreq != 0) { ok6 = false; break; }
        }
        if (ok6) {
            rk78_cons6.push_back(u125);
            auto g125 = eval_grid(u125, 125);
            rk78_cons6_strat[{jrank_mod_p(u125, 5), in_latin_mod(g125), in_upi_mod(g125), ev}]++;
        }
    }
    std::cout << "RK78_CONS6 dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_78_6).count()
              << "s cons6_u125_orbs=" << rk78_cons6.size() << std::endl;
    for (const auto& [k, c] : rk78_cons6_strat) {
        auto [rk, il, iu, ev] = k;
        std::cout << "  rk78_cons6 rk5=" << rk << " il125=" << il << " iu125=" << iu << " snf=[";
        for (int i = 0; i < 10; ++i) std::cout << ev[i] << (i < 9 ? "," : "");
        std::cout << "] cnt=" << c << std::endl;
    }
    if (which_mode == 2) {
        // Test lifting ALL 6,500 (il125=0, iu125=0) cons6 u125 orbits + random samples of (il125=0, iu125=1) to 5^5 -> 5^{10} -> 5^{12}!
        auto t_deep = std::chrono::steady_clock::now();
        std::vector<Vec14> out125_cands, iu1_e2_cands, iu1_e3_cands;
        for (const auto& u125 : rk78_cons6) {
            auto g125 = eval_grid(u125, 125);
            bool il = in_latin_mod(g125), iu = in_upi_mod(g125);
            if (!il && !iu) out125_cands.push_back(u125);
            else if (!il && iu) {
                std::array<int, 10> ev{}; int64_t U[10][10], V[14][14];
                if (snf_zp_fast(u125, 5, 6, ev, U, V)) {
                    int em = *std::max_element(ev.begin(), ev.end());
                    if (em == 2 && iu1_e2_cands.size() < 200) iu1_e2_cands.push_back(u125);
                    if (em == 3 && iu1_e3_cands.size() < 200) iu1_e3_cands.push_back(u125);
                }
            }
        }
        std::cout << "DEEP_CHECK out125=" << out125_cands.size() << " iu1_e2=" << iu1_e2_cands.size() << " iu1_e3=" << iu1_e3_cands.size() << std::endl;

        // Lift ALL out125_cands from 5^3 -> 5^4 -> 5^5 -> ... -> 5^{10} using odd_solve_step (or SNF)!
        // Wait: for out125_cands, ev = [0,0,0,0,0,0,0,1,3, 3..5], so let's lift 5^3 -> 5^4 -> 5^5 -> 5^6 -> 5^7 -> 5^8 -> 5^9 -> 5^{10}
        //Wait: 6,500 * 5^7 would be large if we didn't use SNF! With f(u125 + 125 v) == 0 (mod 5^6):
        // At u125, ev = [0..0, 1, 3, 3..5]: 5^3 -> 5^6 ONLY varies d[7] mod 25 (25 choices), d[8] mod 125 (125), d[9] mod 125 (125), d[10..13] mod 125!
        //Wait: let's first test 100 out125_cands + all iu1_e2 + iu1_e3 via odd_solve_step (with max_branch=0? No, test exact 5^3 -> 5^4 -> 5^5 count on 20 of them first!)
        auto test_group = [&](const std::string& label, const std::vector<Vec14>& grp, size_t max_n) {
            int cons4 = 0, cons5 = 0, cons6 = 0, snf12_ok = 0, esc12 = 0, esc10 = 0;
            for (size_t gi = 0; gi < grp.size() && gi < max_n; ++gi) {
                const auto& u125 = grp[gi];
                // Lift 125 -> 625 -> 3125 via random DFS / exact small solve + hensel_snf_lift
                std::vector<Vec14> l4;
                if (!odd_solve_step(u125, 5, 3, l4, 5000)) continue;
                ++cons4;
                std::shuffle(l4.begin(), l4.end(), rng);
                bool got5 = false, got6 = false;
                for (size_t i4 = 0; i4 < l4.size() && i4 < 50; ++i4) {
                    std::vector<Vec14> l5;
                    if (!odd_solve_step(l4[i4], 5, 4, l5, 5000)) continue;
                    got5 = true;
                    std::shuffle(l5.begin(), l5.end(), rng);
                    for (size_t i5 = 0; i5 < l5.size() && i5 < 20; ++i5) {
                        std::vector<Vec14> l6;
                        if (odd_solve_step(l5[i5], 5, 5, l6, 500)) got6 = true;
                        Vec14 u12{}; std::array<int, 10> ev12{};
                        if (hensel_snf_lift(l5[i5], 5, 13, 5, 12, u12, ev12, rng)) {
                            ++snf12_ok;
                            auto g10 = eval_grid(u12, 9765625LL);
                            if (!in_latin_mod(g10) && !in_upi_mod(g10)) ++esc10;
                            auto g12 = eval_grid(u12, 244140625LL);
                            if (!in_latin_mod(g12) && !in_upi_mod(g12)) {
                                ++esc12;
                                if (esc12 <= 5) {
                                    std::cout << "ALERT_DEEP_ESCAPE " << label << " u12=[";
                                    for (int i=0;i<14;++i) std::cout<<u12[i]<<(i<13?",":"");
                                    std::cout << "] s2_25=" << s2_line(g12, 0, 25) << std::endl;
                                }
                            }
                            break;
                        }
                    }
                    if (snf12_ok > 0 && label != "iu1_e2") break;
                }
                if (got5) ++cons5;
                if (got6) ++cons6;
            }
            std::cout << "DEEP_RES " << label << " tested=" << std::min(grp.size(), max_n)
                      << " cons4=" << cons4 << " cons5=" << cons5 << " cons6=" << cons6
                      << " snf12_ok=" << snf12_ok << " esc10=" << esc10 << " esc12=" << esc12 << std::endl;
        };
        test_group("out125", out125_cands, 200);
        test_group("iu1_e2", iu1_e2_cands, 200);
        test_group("iu1_e3", iu1_e3_cands, 200);
        std::cout << "DEEP_DONE dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t_deep).count() << "s" << std::endl;
    }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "P5_PROOF_DONE time_s=" << std::chrono::duration<double>(t1 - t0).count() << std::endl;
}

// 2. 5 not| S1 (r_y in {1, 2}, S1(Y) = -r_y) K2 mod 5 and mod 25 audit
static void run_p5_nondiv_s1() {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(20260501);
    for (int r_y : {1, 2}) {
        for (int K2_5 = 0; K2_5 < 5; ++K2_5) {
            std::vector<Vec14> smooth_samples, sing_samples;
            std::set<Vec14> seen;
            uint64_t total_nz = 0, nonlat = 0, nonlat_sm = 0, strict_sm = 0;
            enumerate_xskeleton_fp(5, r_y, K2_5, [&](const int g_arr[25]) -> bool {
                Grid25 g{}; for (int k = 0; k < 25; ++k) g[k] = g_arr[k];
                Vec14 u = grid_to_u_affine(g, r_y, 5);
                ++total_nz;
                if (in_latin_mod(g)) return true;
                ++nonlat;
                int rk = jrank_mod_p_affine(u, r_y, 5);
                bool iu = in_upi_mod(g);
                if (rk == 10) {
                    ++nonlat_sm;
                    if (!iu) ++strict_sm;
                    if (smooth_samples.size() < 300) {
                        if (seen.insert(u).second) smooth_samples.push_back(u);
                    }
                } else {
                    if (sing_samples.size() < 100) {
                        if (seen.insert(u).second) sing_samples.push_back(u);
                    }
                }
                return true;
            });
            std::cout << "PNONDIV r_y=" << r_y << " K2_5=" << K2_5
                      << " total=" << total_nz << " nonlat=" << nonlat
                      << " nonlat_sm=" << nonlat_sm << " strict_sm=" << strict_sm
                      << " sm_samples=" << smooth_samples.size() << " sing_samples=" << sing_samples.size() << "\n";

            // Lift smooth_samples to mod 25 -> K2 mod 25, then Hensel lift to 5^6 with dist=25 outside Latin_8 U U_pi!
            std::map<int, Vec14> wit25;
            for (const auto& u0 : smooth_samples) {
                std::vector<Vec14> nexts;
                if (!odd_solve_step_affine(u0, r_y, 5, 1, nexts, 5000)) continue;
                for (const auto& u2 : nexts) {
                    auto g2 = eval_grid_affine(u2, r_y, 25);
                    if (in_latin_mod(g2) || in_upi_mod(g2)) continue;
                    int k2_25 = (int)s2_line(g2, 0, 25);
                    if (!wit25.count(k2_25)) wit25[k2_25] = u2;
                }
                if (wit25.size() == 5) break;
            }
            for (int d = 0; d < 5; ++d) {
                int k2_25 = K2_5 + 5 * d;
                if (!wit25.count(k2_25)) {
                    std::cout << "PNONDIV_NO_WITNESS r_y=" << r_y << " K2_25=" << k2_25 << "\n";
                    continue;
                }
                Vec14 u6{};
                bool ok25 = false;
                for (int att = 0; att < 500; ++att) {
                    if (hensel_lift_odd_to_6_affine(wit25[k2_25], r_y, 5, 2, u6, rng)) {
                        auto g6 = eval_grid_affine(u6, r_y, 15625);
                        if (count_distinct_grid(g6) == 25 && !in_latin_mod(g6) && !in_upi_mod(g6)) {
                            ok25 = true; break;
                        }
                    }
                }
                std::cout << "PNONDIV_WITNESS r_y=" << r_y << " K2_5=" << K2_5 << " K2_25=" << k2_25
                          << " dist25_5p6=" << ok25;
                if (ok25) {
                    std::cout << " u6=[";
                    for (int i = 0; i < 14; ++i) std::cout << u6[i] << (i < 13 ? "," : "");
                    std::cout << "]";
                }
                std::cout << "\n";
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "PNONDIV_DONE time_s=" << std::chrono::duration<double>(t1 - t0).count() << "\n";
}

// 3. S1=0 p=5 mod 125 above {0, 5, 20} mod 25 (15 residues)
static void run_p5_mod125() {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(202605125);
    std::vector<Vec14> sm_s0;
    std::set<Vec14> seen;
    enumerate_xskeleton_fp(5, 0, 0, [&](const int g_arr[25]) -> bool {
        bool nz = false;
        for (int k = 0; k < 25; ++k) if (g_arr[k] != 0) { nz = true; break; }
        if (!nz) return true;
        Grid25 g{}; for (int k = 0; k < 25; ++k) g[k] = g_arr[k];
        if (in_latin_mod(g) || in_upi_mod(g)) return true;
        Vec14 u = grid_to_u(g, 5);
        if (jrank_mod_p(u, 5) == 10) {
            Vec14 cu = canon_g32(u, 5);
            if (seen.insert(cu).second) sm_s0.push_back(u);
        }
        return true;
    });
    std::cout << "P5_125 smooth_s0_orbs=" << sm_s0.size() << "\n";
    std::map<int, Vec14> wit125;
    for (const auto& u0 : sm_s0) {
        std::vector<Vec14> l25;
        if (!odd_solve_step(u0, 5, 1, l25)) continue;
        for (const auto& u2 : l25) {
            auto g2 = eval_grid(u2, 25);
            int s2_25 = (int)s2_line(g2, 0, 25);
            if (s2_25 != 0 && s2_25 != 5 && s2_25 != 20) continue;
            std::vector<Vec14> l125;
            if (!odd_solve_step(u2, 5, 2, l125, 0)) continue;
            for (const auto& u3 : l125) {
                auto g3 = eval_grid(u3, 125);
                if (in_latin_mod(g3) || in_upi_mod(g3)) continue;
                int s2_125 = (int)s2_line(g3, 0, 125);
                if (!wit125.count(s2_125)) wit125[s2_125] = u3;
            }
            if (wit125.size() == 15) break;
        }
        if (wit125.size() == 15) break;
    }
    // Fallback: if any residue still missing (e.g. if all s2_25=0 smooth lifts hit 0,25,100), check ALL smooth u0 without breaking early on u2
    if (wit125.size() < 15) {
        std::cout << "P5_125_PASS1_MISSING count=" << (15 - wit125.size()) << " — scanning all smooth u0 lifts" << std::endl;
        for (const auto& u0 : sm_s0) {
            std::vector<Vec14> l25;
            if (!odd_solve_step(u0, 5, 1, l25)) continue;
            for (const auto& u2 : l25) {
                auto g2 = eval_grid(u2, 25);
                int s2_25 = (int)s2_line(g2, 0, 25);
                if (s2_25 != 0 && s2_25 != 5 && s2_25 != 20) continue;
                std::vector<Vec14> l125;
                if (!odd_solve_step(u2, 5, 2, l125, 0)) continue;
                for (const auto& u3 : l125) {
                    int s2_125 = (int)s2_line(eval_grid(u3, 125), 0, 125);
                    if (wit125.count(s2_125)) continue;
                    auto g3 = eval_grid(u3, 125);
                    if (in_latin_mod(g3) || in_upi_mod(g3)) continue;
                    wit125[s2_125] = u3;
                }
            }
        }
    }
    // Pass 2 (singular orbits) is handled cleanly by mode `p5_mod125_50_75`!
    if (wit125.size() < 15) {
        std::cout << "P5_125_SMOOTH_MISSING count=" << (15 - wit125.size()) << " (see p5_mod125_50_75 for singular witnesses)" << std::endl;
    }
    for (int base : {0, 5, 20}) {
        for (int d = 0; d < 5; ++d) {
            int s2_125 = base + 25 * d;
            if (!wit125.count(s2_125)) {
                std::cout << "P5_125_NO_WITNESS s2_125=" << s2_125 << "\n";
                continue;
            }
            Vec14 u6{};
            bool ok25 = false;
            for (int att = 0; att < 500; ++att) {
                if (hensel_lift_odd_to_6_affine(wit125[s2_125], 0, 5, 3, u6, rng)) {
                    auto g6 = eval_grid(u6, 15625);
                    if (count_distinct_grid(g6) == 25 && !in_latin_mod(g6) && !in_upi_mod(g6)) { ok25 = true; break; }
                }
            }
            std::cout << "P5_125_WITNESS s2_25=" << base << " s2_125=" << s2_125 << " dist25_5p6=" << ok25;
            if (ok25) {
                std::cout << " u6=[";
                for (int i = 0; i < 14; ++i) std::cout << u6[i] << (i < 13 ? "," : "");
                std::cout << "]";
            }
            std::cout << "\n";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "P5_125_DONE time_s=" << std::chrono::duration<double>(t1 - t0).count() << "\n";
}

// 3b. Exact exhaustive scan for S2 in {50, 75} (mod 125) on ALL S2=0 mod 5 orbits (both rk5=10 and rk5<10)
static void run_p5_mod125_50_75() {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(202605126);
    std::set<Vec14> s0_orbs;
    enumerate_xskeleton_fp(5, 0, 0, [&](const int g_arr[25]) -> bool {
        bool nz = false;
        for (int k = 0; k < 25; ++k) if (g_arr[k] != 0) { nz = true; break; }
        if (!nz) return true;
        Grid25 g{}; for (int k = 0; k < 25; ++k) g[k] = g_arr[k];
        Vec14 u = grid_to_u(g, 5);
        s0_orbs.insert(canon_g32(u, 5));
        return true;
    });
    std::cout << "P5_125_50_75 f5_s0_orbs=" << s0_orbs.size() << std::endl;

    std::set<Vec14> orb25_s0;
    for (const auto& u5 : s0_orbs) {
        int rk5 = jrank_mod_p(u5, 5);
        if (rk5 == 0) continue; // Proven algebraically: rk5=0 => S2(u5+5v) == -5*c^2 in {5,20} (mod 25) != 0!
        auto stab5 = stabilizer_g32_pm(u5, 5);
        std::vector<Vec14> l25;
        if (!odd_solve_step(u5, 5, 1, l25, 0)) continue;
        for (const auto& u25 : l25) {
            if (s2_line(eval_grid(u25, 25), 0, 25) == 0) {
                orb25_s0.insert(canon_with_stab(u25, stab5, 25));
            }
        }
    }
    std::map<int, int> rk_hist_25;
    for (const auto& u25 : orb25_s0) rk_hist_25[jrank_mod_p(u25, 5)]++;
    std::cout << "P5_125_50_75 orb25_s2_0=" << orb25_s0.size() << " dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s rk5_hist:";
    for (const auto& [r, c] : rk_hist_25) std::cout << " " << r << ":" << c;
    std::cout << std::endl;

    // Helper: solve J(u25)*v == -f(u25)/25 (mod 5) AND 2*sum_{L0} g25*(B*v) == (s2_t - s2(u25))/25 (mod 5)
    auto solve_u25_s2 = [&](const Vec14& u25, int s2_t, std::vector<Vec14>& out) {
        auto fs = eval_f_exact(u25);
        auto g125 = eval_grid(u25, 125);
        int64_t s2_0 = s2_line(g125, 0, 125);
        if (s2_0 % 25 != 0) return;
        int64_t rhs10 = mod_pos((s2_t - s2_0) / 25, 5);
        int A[11][15]{};
        for (int q = 0; q < 10; ++q) {
            for (int c = 0; c < 14; ++c) {
                i128 s = 0; for (int k = 0; k < 14; ++k) s += (i128)M10_Z[q][c][k] * u25[k];
                A[q][c] = (int)mod_pos(s, 5);
            }
            A[q][14] = (int)mod_pos(-(fs[q] / 25), 5);
        }
        for (int c = 0; c < 14; ++c) {
            i128 s = 0;
            for (int idx = 0; idx < 5; ++idx) {
                int cell = LINE_IDX[0][idx];
                s += (i128)g125[cell] * B14_Z[c][cell];
            }
            A[10][c] = (int)mod_pos(2 * s, 5);
        }
        A[10][14] = (int)rhs10;
        int piv_col[11]{}; std::fill(std::begin(piv_col), std::end(piv_col), -1);
        int r = 0;
        for (int c = 0; c < 14 && r < 11; ++c) {
            int sel = -1;
            for (int i = r; i < 11; ++i) if (A[i][c] != 0) { sel = i; break; }
            if (sel < 0) continue;
            if (sel != r) for (int k = c; k < 15; ++k) std::swap(A[r][k], A[sel][k]);
            int x = A[r][c] % 5;
            int inv = (x == 1 ? 1 : (x == 2 ? 3 : (x == 3 ? 2 : 4)));
            for (int k = c; k < 15; ++k) A[r][k] = (A[r][k] * inv) % 5;
            for (int i = 0; i < 11; ++i) {
                if (i != r && A[i][c] != 0) {
                    int fac = A[i][c];
                    for (int k = c; k < 15; ++k) A[i][k] = (A[i][k] - fac * A[r][k] + 25) % 5;
                }
            }
            piv_col[r] = c; ++r;
        }
        for (int i = r; i < 11; ++i) if (A[i][14] != 0) return;
        std::vector<int> free_c;
        for (int c = 0; c < 14; ++c) {
            bool is_p = false; for (int i = 0; i < r; ++i) if (piv_col[i] == c) { is_p = true; break; }
            if (!is_p) free_c.push_back(c);
        }
        int nf = (int)free_c.size();
        int64_t tot = 1; for (int z = 0; z < nf; ++z) tot *= 5;
        for (int64_t m = 0; m < tot; ++m) {
            int64_t v[14]{};
            int64_t t = m;
            for (int z = 0; z < nf; ++z) { v[free_c[z]] = t % 5; t /= 5; }
            for (int i = 0; i < r; ++i) {
                int64_t val = A[i][14];
                for (int fc : free_c) val -= (int64_t)A[i][fc] * v[fc];
                v[piv_col[i]] = mod_pos(val, 5);
            }
            Vec14 u125{};
            for (int c = 0; c < 14; ++c) u125[c] = u25[c] + 25 * v[c];
            out.push_back(u125);
        }
    };

    std::vector<Vec14> orb25_cons625;
    for (const auto& u25 : orb25_s0) {
        auto fs = eval_f_exact(u25);
        bool ok25 = true;
        for (int q = 0; q < 10; ++q) if (fs[q] % 25 != 0) { ok25 = false; break; }
        if (!ok25) continue;
        std::array<int, 10> ev{};
        std::vector<std::vector<int64_t>> U, V;
        int E_use = 4;
        if (!snf_zp(u25, 5, E_use, ev, U, V)) {
            E_use = 8;
            if (!snf_zp(u25, 5, E_use, ev, U, V)) {
                orb25_cons625.push_back(u25);
                continue;
            }
        }
        int64_t PE = 1; for (int i = 0; i < E_use; ++i) PE *= 5;
        bool ok625 = true;
        for (int i = 0; i < 10; ++i) {
            i128 uf = 0;
            for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * mod_pos(fs[q], PE);
            int64_t uf_mod = mod_pos(uf, PE);
            int64_t mreq = 1; for (int z = 0; z < std::min(4, 2 + ev[i]); ++z) mreq *= 5;
            if (uf_mod % mreq != 0) { ok625 = false; break; }
        }
        if (ok625) orb25_cons625.push_back(u25);
    }
    std::map<int, int> rk_hist_c625;
    for (const auto& u25 : orb25_cons625) rk_hist_c625[jrank_mod_p(u25, 5)]++;
    std::cout << "P5_125_50_75 orb25_cons625=" << orb25_cons625.size()
              << " dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s rk5_c625:";
    for (const auto& [r, c] : rk_hist_c625) std::cout << " " << r << ":" << c;
    std::cout << std::endl;

    // Check rk5=10 exhaustively first, then rk5=9, 8, 7 without storing millions of u125 orbits!
    std::map<int, int> wit_found;
    uint64_t rk10_50_cand = 0, rk10_75_cand = 0, rk10_50_out = 0, rk10_75_out = 0;
    for (int target_rk : {10, 9, 8, 7}) {
        if (wit_found.count(50) && wit_found.count(75)) break;
        std::cout << "P5_125_50_75 scanning rk5=" << target_rk
                  << " dt=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << "s" << std::endl;
        for (const auto& u25 : orb25_cons625) {
            if (jrank_mod_p(u25, 5) != target_rk) continue;
            if (target_rk < 10 && wit_found.count(50) && wit_found.count(75)) break;
            for (int s2t : {50, 75}) {
                if (target_rk < 10 && wit_found.count(s2t)) continue;
                std::vector<Vec14> l125;
                solve_u25_s2(u25, s2t, l125);
                if (target_rk == 10) {
                    if (s2t == 50) rk10_50_cand += l125.size();
                    else rk10_75_cand += l125.size();
                }
                for (const auto& u125 : l125) {
                    auto g125 = eval_grid(u125, 125);
                    bool il = in_latin_mod(g125);
                    int um = classify_upi_mod(g125);
                    if (il || um != 0) continue;
                    if (target_rk == 10) {
                        if (s2t == 50) ++rk10_50_out;
                        else ++rk10_75_out;
                    }
                    if (wit_found.count(s2t)) continue;
                    // Quick mod 5^4 / 5^6 consistency via odd_solve_step (up to 50 branches) + SNF lift to 5^{10}
                    std::vector<Vec14> l4;
                    if (!odd_solve_step(u125, 5, 3, l4, 50)) continue;
                    std::shuffle(l4.begin(), l4.end(), rng);
                    for (size_t i4 = 0; i4 < l4.size() && i4 < 10 && !wit_found.count(s2t); ++i4) {
                        std::vector<Vec14> l5;
                        if (!odd_solve_step(l4[i4], 5, 4, l5, 50)) continue;
                        std::shuffle(l5.begin(), l5.end(), rng);
                        for (size_t i5 = 0; i5 < l5.size() && i5 < 10 && !wit_found.count(s2t); ++i5) {
                            Vec14 u10{}; std::array<int, 10> ev10{};
                            if (hensel_snf_lift(l5[i5], 5, 11, 5, 10, u10, ev10, rng)) {
                                int em = *std::max_element(ev10.begin(), ev10.end());
                                int64_t mcert = 1; for (int z = 0; z < 10 - em; ++z) mcert *= 5;
                                auto gc = eval_grid(u10, mcert);
                                auto g6 = eval_grid(u10, 15625);
                                if ((int)s2_line(g6, 0, 125) == s2t &&
                                    count_distinct_grid(gc) == 25 && count_distinct_grid(g6) == 25 &&
                                    !in_latin_mod(gc) && !in_upi_mod(gc) &&
                                    !in_latin_mod(g6) && !in_upi_mod(g6)) {
                                    wit_found[s2t] = target_rk;
                                    std::cout << "P5_125_50_75_WITNESS s2_125=" << s2t << " src_rk5=" << target_rk
                                              << " emax=" << em << " cert_pow=" << (10 - em) << " u10=[";
                                    for (int i = 0; i < 14; ++i) std::cout << u10[i] << (i < 13 ? "," : "");
                                    std::cout << "]" << std::endl;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (target_rk == 10) {
            std::cout << "P5_125_50_75_RK10_EXHAUSTED s50_cands=" << rk10_50_cand << " s50_out=" << rk10_50_out
                      << " s75_cands=" << rk10_75_cand << " s75_out=" << rk10_75_out
                      << " wit50=" << wit_found.count(50) << " wit75=" << wit_found.count(75) << std::endl;
        }
    }
    std::cout << "P5_125_50_75_DONE time_s=" << std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() << std::endl;
}

// 4. S1=0 p=2 mod 64 (32 even residues)
static std::vector<Vec14> lift_p2_step(const Vec14& u, int k_from) {
    int64_t pk = 1LL << k_from;
    int64_t pk1 = pk << 1;
    auto fs = eval_f_exact(u);
    uint16_t rows[10]{};
    for (int q = 0; q < 10; ++q) {
        if (fs[q] % pk != 0) return {};
        uint16_t mask = 0;
        for (int i = 0; i < 14; ++i) {
            int s = 0;
            for (int j = 0; j < 14; ++j) s += M10_Z[q][i][j] * (int)(u[j] & 1);
            if (s & 1) mask |= (1u << i);
        }
        int rhs = (int)((fs[q] / pk) & 1);
        if (rhs < 0) rhs += 2;
        if (rhs & 1) mask |= (1u << 14);
        rows[q] = mask;
    }
    int piv_cols[10]{};
    int rk = 0;
    for (int c = 0; c < 14 && rk < 10; ++c) {
        int piv = -1;
        for (int r = rk; r < 10; ++r) if ((rows[r] >> c) & 1) { piv = r; break; }
        if (piv < 0) continue;
        std::swap(rows[rk], rows[piv]);
        for (int r = 0; r < 10; ++r) if (r != rk && ((rows[r] >> c) & 1)) rows[r] ^= rows[rk];
        piv_cols[rk++] = c;
    }
    for (int r = rk; r < 10; ++r) if ((rows[r] >> 14) & 1) return {};
    int part[14]{};
    bool is_piv[14]{};
    for (int r = 0; r < rk; ++r) { is_piv[piv_cols[r]] = true; part[piv_cols[r]] = (rows[r] >> 14) & 1; }
    std::vector<Vec14> ns;
    for (int fc = 0; fc < 14; ++fc) {
        if (is_piv[fc]) continue;
        Vec14 v{}; v[fc] = 1;
        for (int r = 0; r < rk; ++r) v[piv_cols[r]] = (rows[r] >> fc) & 1;
        ns.push_back(v);
    }
    std::vector<Vec14> out;
    int d = (int)ns.size();
    out.reserve(1 << d);
    for (int mask = 0; mask < (1 << d); ++mask) {
        Vec14 v{};
        for (int i = 0; i < 14; ++i) v[i] = part[i];
        for (int b = 0; b < d; ++b) if ((mask >> b) & 1) for (int i = 0; i < 14; ++i) v[i] ^= ns[b][i];
        Vec14 un{};
        for (int i = 0; i < 14; ++i) un[i] = (u[i] + pk * v[i]) % pk1;
        out.push_back(un);
    }
    return out;
}

static uint64_t inv_mod_pow2(uint64_t a, int bits) {
    uint64_t x = 1;
    for (int i = 0; i < 6; ++i) x = x * (2ULL - a * x);
    if (bits < 64) x &= ((1ULL << bits) - 1ULL);
    return x;
}

static bool snf_z2(const Vec14& u, std::array<int, 10>& evals, uint64_t U[10][10], uint64_t V[14][14]) {
    const int BITS = 30;
    const uint64_t MASK = (1ULL << BITS) - 1ULL;
    uint64_t A[10][14]{};
    for (int q = 0; q < 10; ++q) {
        for (int i = 0; i < 14; ++i) {
            i128 s = 0;
            for (int j = 0; j < 14; ++j) s += (i128)M10_Z[q][i][j] * u[j];
            A[q][i] = (uint64_t)mod_pos(s, 1LL << BITS);
        }
    }
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 10; ++j) U[i][j] = (i == j) ? 1ULL : 0ULL;
    for (int i = 0; i < 14; ++i) for (int j = 0; j < 14; ++j) V[i][j] = (i == j) ? 1ULL : 0ULL;
    for (int r = 0; r < 10; ++r) {
        int best_v = BITS, bi = -1, bj = -1;
        for (int i = r; i < 10; ++i) {
            for (int j = r; j < 14; ++j) {
                uint64_t val = A[i][j] & MASK;
                if (!val) continue;
                int v = __builtin_ctzll(val);
                if (v < best_v) { best_v = v; bi = i; bj = j; if (v == 0) break; }
            }
            if (best_v == 0) break;
        }
        if (bi < 0 || best_v >= 16) return false;
        if (bi != r) {
            for (int j = 0; j < 14; ++j) std::swap(A[r][j], A[bi][j]);
            for (int j = 0; j < 10; ++j) std::swap(U[r][j], U[bi][j]);
        }
        if (bj != r) {
            for (int i = 0; i < 10; ++i) std::swap(A[i][r], A[i][bj]);
            for (int i = 0; i < 14; ++i) std::swap(V[i][r], V[i][bj]);
        }
        evals[r] = best_v;
        uint64_t odd_part = (A[r][r] >> best_v) & MASK;
        uint64_t inv_odd = inv_mod_pow2(odd_part, BITS);
        for (int j = r; j < 14; ++j) A[r][j] = (A[r][j] * inv_odd) & MASK;
        for (int j = 0; j < 10; ++j) U[r][j] = (U[r][j] * inv_odd) & MASK;
        for (int i = r + 1; i < 10; ++i) if (A[i][r] & MASK) {
            uint64_t q = ((A[i][r] & MASK) >> best_v) & MASK;
            for (int j = r; j < 14; ++j) A[i][j] = (A[i][j] - q * A[r][j]) & MASK;
            for (int j = 0; j < 10; ++j) U[i][j] = (U[i][j] - q * U[r][j]) & MASK;
        }
        for (int j = r + 1; j < 14; ++j) if (A[r][j] & MASK) {
            uint64_t q = ((A[r][j] & MASK) >> best_v) & MASK;
            for (int i = r; i < 10; ++i) A[i][j] = (A[i][j] - q * A[i][r]) & MASK;
            for (int i = 0; i < 14; ++i) V[i][j] = (V[i][j] - q * V[i][r]) & MASK;
        }
    }
    return true;
}

static bool hensel_lift_p2_to_16(const Vec14& u_start, int k_start, Vec14& u_out, std::array<int, 10>& evals_out, std::mt19937_64& rng) {
    Vec14 u = u_start;
    int k = k_start;
    const uint64_t MASK30 = (1ULL << 30) - 1ULL;
    for (int iter = 0; iter < 8; ++iter) {
        std::array<int, 10> evals{};
        uint64_t U[10][10]{}, V[14][14]{};
        if (!snf_z2(u, evals, U, V)) return false;
        int emax = *std::max_element(evals.begin(), evals.end());
        if (k < 2 * emax + 1) return false;
        evals_out = evals;
        if (k >= 16) { u_out = u; return true; }
        auto fs = eval_f_exact(u);
        for (int q = 0; q < 10; ++q) if (mod_pos(fs[q], 1LL << k) != 0) return false;
        int k_next = std::min(16, 2 * (k - emax));
        if (k_next <= k) return false;
        uint64_t delta[14]{};
        for (int i = 0; i < 10; ++i) {
            i128 uf = 0;
            for (int q = 0; q < 10; ++q) uf += (i128)U[i][q] * (fs[q] % (1LL << 30));
            int64_t uf_mod = mod_pos(uf, 1LL << 30);
            if (uf_mod % (1LL << k) != 0) return false;
            int64_t d = (uf_mod == 0) ? 0 : (int64_t)((1ULL << 30) - (uint64_t)uf_mod);
            delta[i] = ((uint64_t)d >> evals[i]) & MASK30;
        }
        int64_t free_shift = 1LL << (k - emax);
        for (int i = 10; i < 14; ++i) delta[i] = ((uint64_t)(rng() % 8) * (uint64_t)free_shift) & MASK30;
        int64_t mod_next = 1LL << k_next;
        Vec14 u_next{};
        for (int r = 0; r < 14; ++r) {
            i128 s = u[r];
            for (int c = 0; c < 14; ++c) s += (i128)V[r][c] * (int64_t)delta[c];
            u_next[r] = mod_pos(s, mod_next);
        }
        auto fs_n = eval_f_exact(u_next);
        for (int q = 0; q < 10; ++q) if (mod_pos(fs_n[q], mod_next) != 0) return false;
        u = u_next; k = k_next;
    }
    return false;
}

static bool try_dfs_lift_p2(const Vec14& u, int k_cur, int depth_left, Vec14& u16_out, std::array<int, 10>& evals_out, int& tries_left, std::mt19937_64& rng) {
    if (tries_left <= 0) return false;
    std::array<int, 10> ev{};
    uint64_t U[10][10]{}, V[14][14]{};
    if (snf_z2(u, ev, U, V)) {
        int emax = *std::max_element(ev.begin(), ev.end());
        if (k_cur >= 2 * emax + 1) {
            for (int att = 0; att < 8; ++att) {
                Vec14 cand16{};
                if (hensel_lift_p2_to_16(u, k_cur, cand16, evals_out, rng)) {
                    auto g16 = eval_grid(cand16, 1LL << 16);
                    if (count_distinct_grid(g16) == 25 && !in_latin_mod(g16) && !in_upi_mod(g16)) {
                        u16_out = cand16; return true;
                    }
                }
            }
        }
    }
    if (depth_left == 0) { --tries_left; return false; }
    auto kids = lift_p2_step(u, k_cur);
    if (kids.empty()) { --tries_left; return false; }
    std::shuffle(kids.begin(), kids.end(), rng);
    for (const auto& kd : kids) {
        if (try_dfs_lift_p2(kd, k_cur + 1, depth_left - 1, u16_out, evals_out, tries_left, rng)) return true;
        if (tries_left <= 0) break;
    }
    return false;
}

static void run_p2_mod64() {
    auto t0 = std::chrono::steady_clock::now();
    std::set<Vec14> orb2;
    for (int mask = 1; mask < (1 << 14); ++mask) {
        Vec14 u{};
        for (int i = 0; i < 14; ++i) u[i] = (mask >> i) & 1;
        auto fs = eval_f_exact(u);
        bool ok = true;
        for (int q = 0; q < 10; ++q) if (fs[q] & 1) { ok = false; break; }
        if (ok) orb2.insert(canon_g32(u, 2));
    }
    auto expand = [&](const std::set<Vec14>& prev, int k_from) {
        int64_t pk1 = 1LL << (k_from + 1);
        std::unordered_set<Vec14, Vec14Hash> nxt;
        for (const auto& u : prev) for (const auto& un : lift_p2_step(u, k_from)) nxt.insert(canon_g32(un, pk1));
        std::set<Vec14> s(nxt.begin(), nxt.end());
        return s;
    };
    auto orb4 = expand(orb2, 1);
    auto orb8 = expand(orb4, 2);
    std::mt19937_64 rng(20260264);
    std::map<int64_t, Vec14> wit64;
    std::map<int64_t, std::array<int, 10>> snf64;

    // Sample lifts from orb8 -> 2^5 -> 2^8 -> SNF to 2^16 covering all 32 even residues mod 64
    std::vector<Vec14> orb8_v(orb8.begin(), orb8.end());
    std::shuffle(orb8_v.begin(), orb8_v.end(), rng);
    for (int round = 0; round < 5 && wit64.size() < 32; ++round) {
        for (const auto& u8 : orb8_v) {
            if (wit64.size() == 32) break;
            auto l16 = lift_p2_step(u8, 3);
            std::shuffle(l16.begin(), l16.end(), rng);
            size_t lim4 = (round == 0 ? 4ULL : (round == 1 ? 16ULL : l16.size()));
            for (size_t i4 = 0; i4 < l16.size() && i4 < lim4 && wit64.size() < 32; ++i4) {
                auto g16 = eval_grid(l16[i4], 16);
                if (in_latin_mod(g16) || in_upi_mod(g16)) continue;
                auto l32 = lift_p2_step(l16[i4], 4);
                std::shuffle(l32.begin(), l32.end(), rng);
                size_t lim5 = (round <= 1 ? 8ULL : l32.size());
                for (size_t i5 = 0; i5 < l32.size() && i5 < lim5 && wit64.size() < 32; ++i5) {
                    int64_t s2_64 = s2_line(eval_grid(l32[i5], 32), 0, 64);
                    if (wit64.count(s2_64)) continue;
                    Vec14 u16{}; std::array<int, 10> evals{};
                    int tries = (round <= 1 ? 32 : 128);
                    if (try_dfs_lift_p2(l32[i5], 5, 5, u16, evals, tries, rng)) {
                        int emax = *std::max_element(evals.begin(), evals.end());
                        auto gc = eval_grid(u16, 1LL << (16 - emax));
                        auto gf = eval_grid(u16, 1LL << 16);
                        if (s2_line(gf, 0, 64) == s2_64 && count_distinct_grid(gc) == 25 && !in_latin_mod(gc) && !in_upi_mod(gc)) {
                            wit64[s2_64] = u16;
                            snf64[s2_64] = evals;
                        }
                    }
                }
            }
        }
    }
    for (int64_t s2 = 0; s2 < 64; s2 += 2) {
        if (wit64.count(s2)) {
            std::cout << "P2_64_WITNESS s2_64=" << s2 << " snf=[";
            for (int i = 0; i < 10; ++i) std::cout << snf64[s2][i] << (i < 9 ? "," : "");
            std::cout << "] u16=[";
            for (int i = 0; i < 14; ++i) std::cout << wit64[s2][i] << (i < 13 ? "," : "");
            std::cout << "]\n";
        } else {
            std::cout << "P2_64_NO_WITNESS s2_64=" << s2 << "\n";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "P2_64_DONE found=" << wit64.size() << "/32 time_s=" << std::chrono::duration<double>(t1 - t0).count() << "\n";
}

// 5. p in {17, 19, 23} mod p smooth dist=25 lifts to p^6
static void run_podd_modp(int64_t p) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(20260900 + p);
    int found_cnt = 0;
    for (int S2 = 0; S2 < p; ++S2) {
        std::vector<std::array<uint8_t, 5>> tuples;
        for (int a0 = 0; a0 < p; ++a0)
        for (int a1 = a0; a1 < p; ++a1)
        for (int a2 = a1; a2 < p; ++a2)
        for (int a3 = a2; a3 < p; ++a3) {
            int a4 = (int)mod_pos(-(a0 + a1 + a2 + a3), p);
            if (a4 < a3) continue;
            if ((a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4) % p == S2) {
                tuples.push_back({(uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3, (uint8_t)a4});
            }
        }
        std::vector<std::vector<std::vector<Rem3>>> by2(p, std::vector<std::vector<Rem3>>(p));
        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t[j] == t[j - 1]) continue;
                    int u = t[i], v = t[j];
                    uint8_t rem[3]; int ri = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[ri++] = t[k];
                    by2[u][v].push_back({rem[0], rem[1], rem[2]});
                    if (u != v) by2[v][u].push_back({rem[0], rem[1], rem[2]});
                }
            }
        }
        std::vector<std::vector<std::array<int, 4>>> by1(p);
        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                std::array<int, 4> rem{}; int ri = 0;
                for (int k = 0; k < 5; ++k) if (k != i) rem[ri++] = t[k];
                by1[t[i]].push_back(rem);
            }
        }

        Vec14 wit6{};
        bool got_wit = false;
        int64_t p6 = p * p * p * p * p * p;

        auto try_grid = [&](const int g_arr[25]) -> bool {
            bool nz = false;
            for (int k = 0; k < 25; ++k) if (g_arr[k] != 0) { nz = true; break; }
            if (!nz) return true;
            Grid25 g{}; for (int k = 0; k < 25; ++k) g[k] = g_arr[k];
            if (in_latin_mod(g) || in_upi_mod(g)) return true;
            Vec14 u = grid_to_u(g, p);
            if (jrank_mod_p(u, p) != 10) return true;
            for (int att = 0; att < 50; ++att) {
                Vec14 u6{};
                if (hensel_lift_odd_to_6_affine(u, 0, p, 1, u6, rng)) {
                    auto g6 = eval_grid(u6, p6);
                    if (count_distinct_grid(g6) == 25 && !in_latin_mod(g6) && !in_upi_mod(g6)) {
                        wit6 = u6; got_wit = true; return false;
                    }
                }
            }
            return true;
        };

        auto check_x = [&](int g[25]) -> bool {
            const auto& r0v = by2[g[0]][g[4]]; if (r0v.empty()) return false;
            const auto& r4v = by2[g[20]][g[24]]; if (r4v.empty()) return false;
            const auto& c0v = by2[g[0]][g[20]]; if (c0v.empty()) return false;
            const auto& c4v = by2[g[4]][g[24]]; if (c4v.empty()) return false;
            const auto& r1v = by2[g[6]][g[8]]; if (r1v.empty()) return false;
            const auto& r3v = by2[g[16]][g[18]]; if (r3v.empty()) return false;
            const auto& c1v = by2[g[6]][g[16]]; if (c1v.empty()) return false;
            const auto& c3v = by2[g[8]][g[18]]; if (c3v.empty()) return false;
            uint32_t r1m = 0, r3m = 0, c0m = 0, c1m = 0, c3m = 0, r4m = 0;
            for (auto& x : r1v) r1m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : r3v) r3m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : c0v) c0m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : c1v) c1m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : c3v) c3m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (auto& x : r4v) r4m |= (1u<<x.a)|(1u<<x.b)|(1u<<x.c);
            for (const auto& r0 : r0v) {
                uint8_t p0[3] = {r0.a, r0.b, r0.c};
                for (int i1 = 0; i1 < 3; ++i1) {
                    if (i1 > 0 && p0[i1] == p0[i1 - 1]) continue;
                    int x01 = p0[i1];
                    if (!((c1m >> x01) & 1)) continue;
                    int va = p0[(i1 + 1) % 3], vb = p0[(i1 + 2) % 3];
                    bool ab = ((c3m >> vb) & 1), ba = (va != vb) && ((c3m >> va) & 1);
                    if (!ab && !ba) continue;
                    for (const auto& c1 : c1v) {
                        uint8_t rc1[2];
                        if (c1.a == x01) { rc1[0] = c1.b; rc1[1] = c1.c; }
                        else if (c1.b == x01) { rc1[0] = c1.a; rc1[1] = c1.c; }
                        else if (c1.c == x01) { rc1[0] = c1.a; rc1[1] = c1.b; }
                        else continue;
                        int nc1 = (rc1[0] == rc1[1]) ? 1 : 2;
                        for (int sc1 = 0; sc1 < nc1; ++sc1) {
                            int x11 = rc1[sc1], x21 = rc1[1 - sc1];
                            if (!((r4m >> x21) & 1)) continue;
                            const auto& r2v = by2[x11][g[12]]; if (r2v.empty()) continue;
                            g[1] = x01; g[11] = x11; g[21] = x21;
                            for (const auto& r4 : r4v) {
                                uint8_t rr4[2];
                                if (r4.a == x21) { rr4[0] = r4.b; rr4[1] = r4.c; }
                                else if (r4.b == x21) { rr4[0] = r4.a; rr4[1] = r4.c; }
                                else if (r4.c == x21) { rr4[0] = r4.a; rr4[1] = r4.b; }
                                else continue;
                                bool r4_01 = ((c3m >> rr4[1]) & 1), r4_10 = (rr4[0] != rr4[1]) && ((c3m >> rr4[0]) & 1);
                                if (!r4_01 && !r4_10) continue;
                                for (int sw0 = 0; sw0 < 2; ++sw0) {
                                    if (sw0 ? !ba : !ab) continue;
                                    g[2] = sw0 ? vb : va; g[3] = sw0 ? va : vb;
                                    const auto& c2v = by2[g[2]][g[12]]; if (c2v.empty()) continue;
                                    for (int sw4 = 0; sw4 < 2; ++sw4) {
                                        if (sw4 ? !r4_10 : !r4_01) continue;
                                        g[22] = sw4 ? rr4[1] : rr4[0]; g[23] = sw4 ? rr4[0] : rr4[1];
                                        int x13 = (int)mod_pos(-(g[3] + g[8] + g[18] + g[23]), p);
                                        if ((g[3]*g[3] + g[8]*g[8] + x13*x13 + g[18]*g[18] + g[23]*g[23]) % p != S2) continue;
                                        g[13] = x13;
                                        for (const auto& c2 : c2v) {
                                            uint8_t rc2[2];
                                            if (c2.a == g[22]) { rc2[0] = c2.b; rc2[1] = c2.c; }
                                            else if (c2.b == g[22]) { rc2[0] = c2.a; rc2[1] = c2.c; }
                                            else if (c2.c == g[22]) { rc2[0] = c2.a; rc2[1] = c2.b; }
                                            else continue;
                                            int nc2 = (rc2[0] == rc2[1]) ? 1 : 2;
                                            for (int sc2 = 0; sc2 < nc2; ++sc2) {
                                                int x7 = rc2[sc2], x17 = rc2[1 - sc2];
                                                if (!((r1m >> x7) & 1) || !((r3m >> x17) & 1)) continue;
                                                g[7] = x7; g[17] = x17;
                                                for (const auto& r2 : r2v) {
                                                    uint8_t rr2[2];
                                                    if (r2.a == x13) { rr2[0] = r2.b; rr2[1] = r2.c; }
                                                    else if (r2.b == x13) { rr2[0] = r2.a; rr2[1] = r2.c; }
                                                    else if (r2.c == x13) { rr2[0] = r2.a; rr2[1] = r2.b; }
                                                    else continue;
                                                    int nr2 = (rr2[0] == rr2[1]) ? 1 : 2;
                                                    for (int sr2 = 0; sr2 < nr2; ++sr2) {
                                                        int x10 = rr2[sr2], x14 = rr2[1 - sr2];
                                                        if (!((c0m >> x10) & 1)) continue;
                                                        g[10] = x10; g[14] = x14;
                                                        for (const auto& c0 : c0v) {
                                                            uint8_t rc0[2];
                                                            if (c0.a == x10) { rc0[0] = c0.b; rc0[1] = c0.c; }
                                                            else if (c0.b == x10) { rc0[0] = c0.a; rc0[1] = c0.c; }
                                                            else if (c0.c == x10) { rc0[0] = c0.a; rc0[1] = c0.b; }
                                                            else continue;
                                                            int nc0 = (rc0[0] == rc0[1]) ? 1 : 2;
                                                            for (int sc0 = 0; sc0 < nc0; ++sc0) {
                                                                int x5 = rc0[sc0], x15 = rc0[1 - sc0];
                                                                if (!((r1m >> x5) & 1) || !((r3m >> x15) & 1)) continue;
                                                                int x9 = (int)mod_pos(-(x5 + g[6] + x7 + g[8]), p);
                                                                if ((x5*x5 + g[6]*g[6] + x7*x7 + g[8]*g[8] + x9*x9) % p != S2) continue;
                                                                int x19 = (int)mod_pos(-(x15 + g[16] + x17 + g[18]), p);
                                                                if ((x15*x15 + g[16]*g[16] + x17*x17 + g[18]*g[18] + x19*x19) % p != S2) continue;
                                                                if ((g[4] + x9 + x14 + x19 + g[24]) % p != 0) continue;
                                                                if ((g[4]*g[4] + x9*x9 + x14*x14 + x19*x19 + g[24]*g[24]) % p != S2) continue;
                                                                g[5] = x5; g[15] = x15; g[9] = x9; g[19] = x19;
                                                                if (!try_grid(g)) return true;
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
            return false;
        };

        int g[25]{};
        for (int it = 0; it < 200000 && !got_wit; ++it) {
            int x12 = (int)(rng() % p);
            if (by1[x12].empty()) continue;
            g[12] = x12;
            auto p0 = by1[x12][rng() % by1[x12].size()];
            auto p1 = by1[x12][rng() % by1[x12].size()];
            std::shuffle(p0.begin(), p0.end(), rng);
            std::shuffle(p1.begin(), p1.end(), rng);
            g[0] = p0[0]; g[6] = p0[1]; g[18] = p0[2]; g[24] = p0[3];
            g[4] = p1[0]; g[8] = p1[1]; g[16] = p1[2]; g[20] = p1[3];
            check_x(g);
        }
        if (got_wit) ++found_cnt;
        std::cout << "PODD_P_WITNESS p=" << p << " s2_p=" << S2 << " dist25_p6=" << got_wit;
        if (got_wit) {
            std::cout << " u6=[";
            for (int i = 0; i < 14; ++i) std::cout << wit6[i] << (i < 13 ? "," : "");
            std::cout << "]";
        }
        std::cout << "\n";
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "PODD_P_DONE p=" << p << " found=" << found_cnt << "/" << p << " time_s=" << std::chrono::duration<double>(t1 - t0).count() << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: certify_p5_helper <p5_proof|p5_nondiv_s1|p5_mod125|p2_mod64|p17|p19|p23>\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "p5_proof") run_p5_proof(0);
    else if (mode == "p5_proof_rk9") run_p5_proof(1);
    else if (mode == "p5_proof_rk78") run_p5_proof(2);
    else if (mode == "p5_proof_deep") run_p5_proof(3);
    else if (mode == "p5_proof_iu1_audit") run_p5_proof(4);
    else if (mode == "p5_nondiv_s1") run_p5_nondiv_s1();
    else if (mode == "p5_mod125") run_p5_mod125();
    else if (mode == "p5_mod125_50_75") run_p5_mod125_50_75();
    else if (mode == "p2_mod64") run_p2_mod64();
    else if (mode == "p17") run_podd_modp(17);
    else if (mode == "p19") run_podd_modp(19);
    else if (mode == "p23") run_podd_modp(23);
    else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}
