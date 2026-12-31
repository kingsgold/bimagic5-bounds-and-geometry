// Round 8 Track A - Task 1 helper:
// Exact p-adic structure strictly on V_nondeg(Q_p) \ (Latin_8 U Union_{pi in S_5} U_pi)
// for p in {2, 3, 5, 7, 11, 13}.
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

static int64_t mod_pow_p(int64_t a, int64_t e, int64_t p) {
    return mod_pow_m(a, e, p);
}

static Grid25 eval_grid(const Vec14& u, int64_t m) {
    Grid25 g{};
    for (int k = 0; k < 25; ++k) {
        i128 s = 0;
        for (int i = 0; i < 14; ++i) s += (i128)u[i] * B14_Z[i][k];
        g[k] = mod_pos(s, m);
    }
    return g;
}

static Vec14 grid_to_u(const Grid25& g, int64_t m) {
    Vec14 u{};
    for (int j = 0; j < 14; ++j) {
        i128 s = 0;
        for (int k = 0; k < 25; ++k) s += (i128)g[k] * P_INV_Z[k][j];
        u[j] = mod_pos(s, m);
    }
    return u;
}

static bool in_latin_mod(const Grid25& g) {
    for (int li = 0; li < 8; ++li) {
        int64_t sym[5];
        bool seen[5]{};
        bool ok = true;
        for (int k = 0; k < 25; ++k) {
            int s = LATINS_8[li][k];
            if (!seen[s]) {
                seen[s] = true;
                sym[s] = g[k];
            } else if (sym[s] != g[k]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

static bool in_upi_mod(const Grid25& g) {
    for (int pi = 0; pi < 120; ++pi) {
        const auto& p = S5_PERMS[pi];
        bool ok = true;
        for (int i = 0; i < 5 && ok; ++i) {
            for (int j = i + 1; j < 5; ++j) {
                if (g[p[i] * 5 + j] != g[p[j] * 5 + i]) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) return true;
    }
    return false;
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

static Vec14 canon_g32(const Vec14& u, int64_t m) {
    Vec14 best{};
    bool has = false;
    for (int g = 0; g < 32; ++g) {
        Vec14 v{}, vn{};
        for (int i = 0; i < 14; ++i) {
            i128 s = 0;
            for (int j = 0; j < 14; ++j) s += (i128)G32_MATS[g][i][j] * u[j];
            int64_t r = mod_pos(s, m);
            v[i] = r;
            vn[i] = (r == 0) ? 0 : (m - r);
        }
        if (!has || v < best) { best = v; has = true; }
        if (vn < best) best = vn;
    }
    return best;
}

// f_q(u) = (u^T M10_Z[q] u) / 2
static std::array<i128, 10> eval_f_exact(const Vec14& u) {
    std::array<i128, 10> out{};
    for (int q = 0; q < 10; ++q) {
        i128 s = 0;
        for (int i = 0; i < 14; ++i) {
            if (u[i] == 0) continue;
            s += (i128)(M10_Z[q][i][i] / 2) * u[i] * u[i];
            for (int j = i + 1; j < 14; ++j) {
                s += (i128)M10_Z[q][i][j] * u[i] * u[j];
            }
        }
        out[q] = s;
    }
    return out;
}

static int jrank_mod_p(const Vec14& u, int64_t p) {
    int64_t A[10][14]{};
    for (int q = 0; q < 10; ++q) {
        for (int i = 0; i < 14; ++i) {
            i128 s = 0;
            for (int j = 0; j < 14; ++j) s += (i128)M10_Z[q][i][j] * u[j];
            A[q][i] = mod_pos(s, p);
        }
    }
    int rk = 0;
    for (int c = 0; c < 14 && rk < 10; ++c) {
        int piv = -1;
        for (int r = rk; r < 10; ++r) if (A[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = c; j < 14; ++j) std::swap(A[rk][j], A[piv][j]);
        int64_t inv = mod_pow_p(A[rk][c], p - 2, p);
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

// ---------------- P = 2 Exact Lifting & Z_2 SNF Newton-Hensel ----------------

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
    for (int r = 0; r < rk; ++r) {
        int pc = piv_cols[r];
        is_piv[pc] = true;
        part[pc] = (rows[r] >> 14) & 1;
    }
    std::vector<Vec14> ns;
    for (int fc = 0; fc < 14; ++fc) {
        if (is_piv[fc]) continue;
        Vec14 v{};
        v[fc] = 1;
        for (int r = 0; r < rk; ++r) v[piv_cols[r]] = (rows[r] >> fc) & 1;
        ns.push_back(v);
    }
    std::vector<Vec14> out;
    int d = (int)ns.size();
    out.reserve(1 << d);
    for (int mask = 0; mask < (1 << d); ++mask) {
        Vec14 v{};
        for (int i = 0; i < 14; ++i) v[i] = part[i];
        for (int b = 0; b < d; ++b) if ((mask >> b) & 1) {
            for (int i = 0; i < 14; ++i) v[i] ^= ns[b][i];
        }
        Vec14 u_next{};
        for (int i = 0; i < 14; ++i) u_next[i] = (u[i] + pk * v[i]) % pk1;
        out.push_back(u_next);
    }
    return out;
}

static uint64_t inv_mod_pow2(uint64_t a, int bits) {
    uint64_t x = 1;
    for (int i = 0; i < 6; ++i) x = x * (2ULL - a * x);
    if (bits < 64) x &= ((1ULL << bits) - 1ULL);
    return x;
}

static int ctz_u64(uint64_t x, int cap) {
    if (x == 0) return cap;
    int c = __builtin_ctzll(x);
    return c > cap ? cap : c;
}

// Compute 2-adic SNF of J_f(u) mod 2^30: U * J * V = diag(2^{e_0}, ..., 2^{e_9})
// Returns false if any diagonal valuation >= 20 (rank deficient or too singular).
static bool snf_z2(
    const Vec14& u,
    std::array<int, 10>& evals,
    uint64_t U[10][10],
    uint64_t V[14][14])
{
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
                if (val == 0) continue;
                int v = ctz_u64(val, BITS);
                if (v < best_v) {
                    best_v = v; bi = i; bj = j;
                    if (v == 0) break;
                }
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
        // Normalize row r of A and U by inv_odd so A[r][r] == 2^{best_v}
        for (int j = r; j < 14; ++j) A[r][j] = (A[r][j] * inv_odd) & MASK;
        for (int j = 0; j < 10; ++j) U[r][j] = (U[r][j] * inv_odd) & MASK;

        // Eliminate column r below r
        for (int i = r + 1; i < 10; ++i) {
            uint64_t val = A[i][r] & MASK;
            if (val == 0) continue;
            uint64_t q = (val >> best_v) & MASK; // exact since v2(val) >= best_v
            for (int j = r; j < 14; ++j) A[i][j] = (A[i][j] - q * A[r][j]) & MASK;
            for (int j = 0; j < 10; ++j) U[i][j] = (U[i][j] - q * U[r][j]) & MASK;
        }
        // Eliminate row r right of r
        for (int j = r + 1; j < 14; ++j) {
            uint64_t val = A[r][j] & MASK;
            if (val == 0) continue;
            uint64_t q = (val >> best_v) & MASK;
            for (int i = r; i < 10; ++i) A[i][j] = (A[i][j] - q * A[i][r]) & MASK;
            for (int i = 0; i < 14; ++i) V[i][j] = (V[i][j] - q * V[i][r]) & MASK;
        }
    }
    return true;
}

static bool hensel_lift_p2_to_16(
    const Vec14& u_start,
    int k_start,
    Vec14& u_out,
    std::array<int, 10>& evals_out,
    std::mt19937_64& rng)
{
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
        if (k >= 16) {
            u_out = u;
            return true;
        }
        auto fs = eval_f_exact(u);
        for (int q = 0; q < 10; ++q) {
            if (mod_pos(fs[q], 1LL << k) != 0) return false;
        }
        int k_next = std::min(16, 2 * (k - emax));
        if (k_next <= k) return false;
        // Delta in V-coords: Delta[i] = -(U * f(u))_i / 2^{evals[i]}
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
        for (int i = 10; i < 14; ++i) {
            delta[i] = ((uint64_t)(rng() % 8) * (uint64_t)free_shift) & MASK30;
        }
        int64_t mod_next = 1LL << k_next;
        Vec14 u_next{};
        for (int r = 0; r < 14; ++r) {
            i128 s = u[r];
            for (int c = 0; c < 14; ++c) s += (i128)V[r][c] * (int64_t)delta[c];
            u_next[r] = mod_pos(s, mod_next);
        }
        auto fs_n = eval_f_exact(u_next);
        for (int q = 0; q < 10; ++q) {
            if (mod_pos(fs_n[q], mod_next) != 0) return false;
        }
        u = u_next;
        k = k_next;
    }
    return false;
}

static bool try_dfs_lift_p2_to_16(
    const Vec14& u4,
    int k_cur,
    int depth_left,
    Vec14& u16_out,
    std::array<int, 10>& evals_out,
    int& tries_left,
    std::mt19937_64& rng)
{
    if (tries_left <= 0) return false;
    std::array<int, 10> ev{};
    uint64_t U[10][10]{}, V[14][14]{};
    if (snf_z2(u4, ev, U, V)) {
        int emax = *std::max_element(ev.begin(), ev.end());
        if (k_cur >= 2 * emax + 1) {
            for (int att = 0; att < 8; ++att) {
                Vec14 cand16{};
                if (hensel_lift_p2_to_16(u4, k_cur, cand16, evals_out, rng)) {
                    auto g16 = eval_grid(cand16, 1LL << 16);
                    if (count_distinct_grid(g16) == 25 && !in_latin_mod(g16) && !in_upi_mod(g16)) {
                        u16_out = cand16;
                        return true;
                    }
                }
            }
        }
    }
    if (depth_left == 0) {
        --tries_left;
        return false;
    }
    auto kids = lift_p2_step(u4, k_cur);
    if (kids.empty()) {
        --tries_left;
        return false;
    }
    std::shuffle(kids.begin(), kids.end(), rng);
    for (const auto& kd : kids) {
        if (try_dfs_lift_p2_to_16(kd, k_cur + 1, depth_left - 1, u16_out, evals_out, tries_left, rng)) {
            return true;
        }
        if (tries_left <= 0) break;
    }
    return false;
}

static void run_p2() {
    auto t0 = std::chrono::steady_clock::now();
    std::set<Vec14> orb2;
    int f2_total = 0;
    std::map<std::tuple<int, bool, bool, int>, int> f2_prim_stats;
    for (int mask = 0; mask < (1 << 14); ++mask) {
        Vec14 u{};
        for (int i = 0; i < 14; ++i) u[i] = (mask >> i) & 1;
        auto fs = eval_f_exact(u);
        bool ok = true;
        for (int q = 0; q < 10; ++q) if ((fs[q] & 1) != 0) { ok = false; break; }
        if (!ok) continue;
        ++f2_total;
        if (mask == 0) continue;
        int rk = jrank_mod_p(u, 2);
        auto g = eval_grid(u, 2);
        bool il = in_latin_mod(g);
        bool iu = in_upi_mod(g);
        auto l4 = lift_p2_step(u, 1);
        f2_prim_stats[{rk, il, iu, l4.empty() ? 0 : 1}]++;
        orb2.insert(canon_g32(u, 2));
    }
    std::cout << "P2_F2 total=" << f2_total << " prim_nonzero=" << (f2_total - 1)
              << " prim_orbits=" << orb2.size() << "\n";
    for (const auto& [k, v] : f2_prim_stats) {
        auto [rk, il, iu, lifts] = k;
        std::cout << "P2_F2_STRAT rk=" << rk << " il=" << il << " iu=" << iu << " lifts4=" << lifts << " cnt=" << v << "\n";
    }

    auto expand_orbits = [&](const std::set<Vec14>& prev, int k_from, std::vector<Vec14>& out_nondeg) {
        int64_t pk1 = 1LL << (k_from + 1);
        std::unordered_set<Vec14, Vec14Hash> nxt;
        nxt.reserve(prev.size() * 8 + 1024);
        for (const auto& u : prev) {
            for (const auto& un : lift_p2_step(u, k_from)) {
                nxt.insert(canon_g32(un, pk1));
            }
        }
        std::map<std::tuple<bool, bool, int64_t>, int> st;
        std::set<Vec14> sorted_nxt(nxt.begin(), nxt.end());
        out_nondeg.clear();
        for (const auto& un : sorted_nxt) {
            auto g = eval_grid(un, pk1);
            bool il = in_latin_mod(g);
            bool iu = in_upi_mod(g);
            int64_t s2 = s2_line(g, 0, 2 * pk1);
            st[{il, iu, s2}]++;
            if (!il && !iu) out_nondeg.push_back(un);
        }
        std::cout << "P2_LEVEL k=" << (k_from + 1) << " mod=" << pk1 << " s2_mod=" << (2 * pk1)
                  << " orbits=" << sorted_nxt.size() << " outside=" << out_nondeg.size() << "\n";
        for (const auto& [key, cnt] : st) {
            auto [il, iu, s2] = key;
            std::cout << "P2_STAT k=" << (k_from + 1) << " il=" << il << " iu=" << iu << " s2=" << s2 << " cnt=" << cnt << "\n";
        }
        return sorted_nxt;
    };

    std::vector<Vec14> nd4, nd8, nd16;
    auto orb4 = expand_orbits(orb2, 1, nd4);
    auto orb8 = expand_orbits(orb4, 2, nd8);
    auto orb16 = expand_orbits(orb8, 3, nd16);

    // Group nondeg mod 16 orbits by s2 mod 32, and find certified Q_2 Newton-Hensel lifts to 2^16 with dist=25!
    std::map<int64_t, std::vector<Vec14>> by_s2_32;
    for (const auto& u : nd16) {
        auto g = eval_grid(u, 16);
        int64_t s2_32 = s2_line(g, 0, 32);
        by_s2_32[s2_32].push_back(u);
    }

    std::mt19937_64 rng(20260202);
    std::map<int64_t, Vec14> p2_wits;
    std::map<int64_t, std::array<int, 10>> p2_snfs;
    for (int64_t s2_32 = 0; s2_32 < 32; s2_32 += 2) {
        const auto& cands = by_s2_32[s2_32];
        for (size_t idx = 0; idx < cands.size() && idx < 40; ++idx) {
            int tries = 200;
            Vec14 wit16{};
            std::array<int, 10> evals{};
            if (try_dfs_lift_p2_to_16(cands[idx], 4, 4, wit16, evals, tries, rng)) {
                int emax = *std::max_element(evals.begin(), evals.end());
                auto gc = eval_grid(wit16, 1LL << (16 - emax));
                auto gf = eval_grid(wit16, 1LL << 16);
                if (s2_line(gf, 0, 32) == s2_32 && count_distinct_grid(gc) == 25 && !in_latin_mod(gc) && !in_upi_mod(gc)) {
                    p2_wits[s2_32] = wit16;
                    p2_snfs[s2_32] = evals;
                    break;
                }
            }
        }
    }
    if ((int)p2_wits.size() < 16) {
        std::vector<Vec14> l16, l32, l64, l128;
        for (const auto& u8 : orb8) {
            if ((int)p2_wits.size() == 16) break;
            l16 = lift_p2_step(u8, 3);
            std::shuffle(l16.begin(), l16.end(), rng);
            for (const auto& u16 : l16) {
                auto g16 = eval_grid(u16, 16);
                if (in_latin_mod(g16) || in_upi_mod(g16)) continue;
                int64_t s2_32 = s2_line(g16, 0, 32);
                if (p2_wits.count(s2_32)) continue;
                l32 = lift_p2_step(u16, 4);
                if (l32.empty()) continue;
                std::shuffle(l32.begin(), l32.end(), rng);
                bool got = false;
                for (size_t i5 = 0; i5 < l32.size() && i5 < 8 && !got; ++i5) {
                    l64 = lift_p2_step(l32[i5], 5);
                    if (l64.empty()) continue;
                    std::shuffle(l64.begin(), l64.end(), rng);
                    for (size_t i6 = 0; i6 < l64.size() && i6 < 8 && !got; ++i6) {
                        l128 = lift_p2_step(l64[i6], 6);
                        if (l128.empty()) continue;
                        std::shuffle(l128.begin(), l128.end(), rng);
                        for (size_t i7 = 0; i7 < l128.size() && i7 < 8 && !got; ++i7) {
                            Vec14 u16_fin{};
                            std::array<int, 10> evals{};
                            int tries = 8;
                            if (try_dfs_lift_p2_to_16(l128[i7], 7, 0, u16_fin, evals, tries, rng)) {
                                int emax = *std::max_element(evals.begin(), evals.end());
                                auto gc = eval_grid(u16_fin, 1LL << (16 - emax));
                                auto gf = eval_grid(u16_fin, 1LL << 16);
                                if (s2_line(gf, 0, 32) == s2_32 && count_distinct_grid(gc) == 25 && !in_latin_mod(gc) && !in_upi_mod(gc)) {
                                    p2_wits[s2_32] = u16_fin;
                                    p2_snfs[s2_32] = evals;
                                    got = true;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (int64_t s2_32 = 0; s2_32 < 32; s2_32 += 2) {
        if (p2_wits.count(s2_32)) {
            const auto& wit16 = p2_wits[s2_32];
            const auto& evals = p2_snfs[s2_32];
            auto g16 = eval_grid(wit16, 1LL << 16);
            int64_t s2_16 = s2_line(g16, 0, 16);
            int64_t s2_32_chk = s2_line(g16, 0, 32);
            int64_t s2_64_chk = s2_line(g16, 0, 64);
            int64_t s2_17 = s2_line(g16, 0, 1LL << 17);
            for (int li = 1; li < 12; ++li) {
                if (s2_line(g16, li, 1LL << 17) != s2_17) {
                    std::cerr << "ERROR line mismatch mod 2^17\n";
                    std::exit(1);
                }
            }
            std::cout << "P2_WITNESS s2_16=" << s2_16 << " s2_32=" << s2_32_chk << " s2_64=" << s2_64_chk
                      << " dist=" << count_distinct_grid(g16)
                      << " snf=[";
            for (int i = 0; i < 10; ++i) std::cout << evals[i] << (i < 9 ? "," : "");
            std::cout << "] u16=[";
            for (int i = 0; i < 14; ++i) std::cout << wit16[i] << (i < 13 ? "," : "");
            std::cout << "]\n";
        } else {
            std::cout << "P2_NO_WITNESS s2_32=" << s2_32 << " cands=" << by_s2_32[s2_32].size() << "\n";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "P2_DONE time_s=" << std::chrono::duration<double>(t1 - t0).count() << "\n";
}

// ---------------- Odd Primes Hensel Lifting ----------------

static bool odd_solve_step(const Vec14& u, int64_t p, int k_from, std::vector<Vec14>& nexts, int max_branch = 0) {
    int64_t pk = 1;
    for (int i = 0; i < k_from; ++i) pk *= p;
    int64_t pk1 = pk * p;
    auto fs = eval_f_exact(u);
    int64_t A[10][15]{};
    for (int q = 0; q < 10; ++q) {
        if (fs[q] % pk != 0) return false;
        for (int i = 0; i < 14; ++i) {
            i128 s = 0;
            for (int j = 0; j < 14; ++j) s += (i128)M10_Z[q][i][j] * u[j];
            A[q][i] = mod_pos(s, p);
        }
        // f(u + pk * v) = f(u) + pk * (J * v) mod pk1
        // => J * v = -(f(u)/pk) mod p
        A[q][14] = mod_pos(-(fs[q] / pk), p);
    }
    int piv_cols[10]{};
    int rk = 0;
    for (int c = 0; c < 14 && rk < 10; ++c) {
        int piv = -1;
        for (int r = rk; r < 10; ++r) if (A[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = c; j < 15; ++j) std::swap(A[rk][j], A[piv][j]);
        int64_t inv = mod_pow_p(A[rk][c], p - 2, p);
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
    for (int r = 0; r < rk; ++r) {
        int pc = piv_cols[r];
        is_piv[pc] = true;
        part[pc] = A[r][14];
    }
    std::vector<Vec14> ns;
    for (int fc = 0; fc < 14; ++fc) {
        if (is_piv[fc]) continue;
        Vec14 v{};
        v[fc] = 1;
        for (int r = 0; r < rk; ++r) v[piv_cols[r]] = mod_pos(-A[r][fc], p);
        ns.push_back(v);
    }
    int d = (int)ns.size();
    int64_t total = 1;
    for (int i = 0; i < d; ++i) total *= p;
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

static bool hensel_lift_odd_to_6(
    const Vec14& u0,
    int64_t p,
    int k_start,
    Vec14& u6_out,
    std::mt19937_64& rng)
{
    if (jrank_mod_p(u0, p) != 10) return false;
    Vec14 u = u0;
    int64_t pk = 1;
    for (int i = 0; i < k_start; ++i) pk *= p;
    for (int k = k_start; k < 6; ++k) {
        int64_t pk1 = pk * p;
        auto fs = eval_f_exact(u);
        int64_t A[10][15]{};
        for (int q = 0; q < 10; ++q) {
            if (fs[q] % pk != 0) return false;
            for (int i = 0; i < 14; ++i) {
                i128 s = 0;
                for (int j = 0; j < 14; ++j) s += (i128)M10_Z[q][i][j] * u[j];
                A[q][i] = mod_pos(s, p);
            }
            A[q][14] = mod_pos(-(fs[q] / pk), p);
        }
        int piv_cols[10]{};
        int rk = 0;
        for (int c = 0; c < 14 && rk < 10; ++c) {
            int piv = -1;
            for (int r = rk; r < 10; ++r) if (A[r][c] != 0) { piv = r; break; }
            if (piv < 0) continue;
            if (piv != rk) for (int j = c; j < 15; ++j) std::swap(A[rk][j], A[piv][j]);
            int64_t inv = mod_pow_p(A[rk][c], p - 2, p);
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
        Vec14 v = {};
        for (int i = 0; i < 14; ++i) v[i] = part[i];
        for (int b = 0; b < 4; ++b) {
            int64_t c = rng() % p;
            if (c) for (int i = 0; i < 14; ++i) v[i] += c * ns[b][i];
        }
        for (int i = 0; i < 14; ++i) u[i] = mod_pos((i128)u[i] + (i128)pk * v[i], pk1);
        pk = pk1;
    }
    auto fs = eval_f_exact(u);
    for (int q = 0; q < 10; ++q) if (fs[q] % pk != 0) return false;
    u6_out = u;
    return true;
}

static bool snf_zp(
    const Vec14& u, int64_t p, int E,
    std::array<int, 10>& evals,
    std::vector<std::vector<int64_t>>& U,
    std::vector<std::vector<int64_t>>& V)
{
    int64_t PE = 1;
    for (int i = 0; i < E; ++i) PE *= p;
    int64_t phi_PE = (PE / p) * (p - 1);
    int64_t A[10][14]{};
    for (int q = 0; q < 10; ++q) {
        for (int i = 0; i < 14; ++i) {
            i128 s = 0; for (int j = 0; j < 14; ++j) s += (i128)M10_Z[q][i][j] * u[j];
            A[q][i] = mod_pos(s, PE);
        }
    }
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
        int64_t inv_u = mod_pow_m(A[r][r] / pv, phi_PE - 1, PE);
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
    Vec14& u_out, std::array<int, 10>& evals_out, std::mt19937_64& rng)
{
    Vec14 u = u_start;
    int k = k_start;
    int64_t PE = 1; for (int i = 0; i < E; ++i) PE *= p;
    for (int iter = 0; iter < 10; ++iter) {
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

static void run_p3() {
    auto t0 = std::chrono::steady_clock::now();
    std::set<Vec14> orb3;
    std::map<std::tuple<int, int, bool, bool>, int> f3_stats;
    int total3 = 0;
    Vec14 u{};
    for (int64_t idx = 0; idx < 4782969; ++idx) {
        if (idx > 0) {
            auto fs = eval_f_exact(u);
            bool ok = true;
            for (int q = 0; q < 10; ++q) if (fs[q] % 3 != 0) { ok = false; break; }
            if (ok) {
                ++total3;
                int rk = jrank_mod_p(u, 3);
                auto g = eval_grid(u, 3);
                bool il = in_latin_mod(g);
                bool iu = in_upi_mod(g);
                int s2 = (int)s2_line(g, 0, 3);
                f3_stats[{s2, rk, il, iu}]++;
                orb3.insert(canon_g32(u, 3));
            }
        } else {
            ++total3; // zero vector
        }
        for (int i = 0; i < 14; ++i) {
            u[i]++;
            if (u[i] < 3) break;
            u[i] = 0;
        }
    }
    std::cout << "P3_F3 total=" << total3 << " prim_nonzero=" << (total3 - 1) << " prim_orbits=" << orb3.size() << "\n";
    for (const auto& [key, cnt] : f3_stats) {
        auto [s2, rk, il, iu] = key;
        std::cout << "P3_F3_STRAT s2=" << s2 << " rk=" << rk << " il=" << il << " iu=" << iu << " cnt=" << cnt << "\n";
    }

    // Exhaustively lift EVERY orbit mod 3 to mod 9!
    std::set<Vec14> orb9_nondeg_smooth, orb9_nondeg_sing;
    std::map<std::tuple<int, int, bool, bool>, int> f9_orb_stats;
    std::map<int, Vec14> wit_s2_9;
    std::set<Vec14> orb9_all;
    for (const auto& u3 : orb3) {
        std::vector<Vec14> nexts;
        if (!odd_solve_step(u3, 3, 1, nexts)) continue;
        for (const auto& u9 : nexts) orb9_all.insert(canon_g32(u9, 9));
    }
    for (const auto& u9 : orb9_all) {
        auto g9 = eval_grid(u9, 9);
        bool il = in_latin_mod(g9);
        bool iu = in_upi_mod(g9);
        int rk3 = jrank_mod_p(u9, 3);
        int s2_9 = (int)s2_line(g9, 0, 9);
        f9_orb_stats[{s2_9, rk3, il, iu}]++;
        if (!il && !iu) {
            if (rk3 == 10) {
                orb9_nondeg_smooth.insert(u9);
                if (!wit_s2_9.count(s2_9)) wit_s2_9[s2_9] = u9;
            } else {
                orb9_nondeg_sing.insert(u9);
            }
        }
    }
    std::cout << "P3_F9 orbits=" << orb9_all.size()
              << " nondeg_smooth_orbs=" << orb9_nondeg_smooth.size()
              << " nondeg_sing_orbs=" << orb9_nondeg_sing.size() << "\n";
    for (const auto& [key, cnt] : f9_orb_stats) {
        auto [s2_9, rk3, il, iu] = key;
        std::cout << "P3_F9_STRAT s2_9=" << s2_9 << " rk3=" << rk3 << " il=" << il << " iu=" << iu << " cnt=" << cnt << "\n";
    }

    // Check singular nondeg mod 9 orbits for whether ANY lifts to mod 27 / mod 81 with jrank_Q == 10!
    // Group orb9_nondeg_sing by (s2_9, rk3) and test:
    // - For rk3 in {7,8,9}, check if ANY u9 has a valid lift mod 27; if rk3==4 (all come from Latin_8 mod 3),
    //   sample / test whether any lift to mod 27 exists and has rank > 4 in J mod 9!
    std::map<std::pair<int, int>, std::vector<Vec14>> sing_by_s2_rk;
    for (const auto& u9 : orb9_nondeg_sing) {
        auto g9 = eval_grid(u9, 9);
        int s2_9 = (int)s2_line(g9, 0, 9);
        int rk3 = jrank_mod_p(u9, 3);
        sing_by_s2_rk[{s2_9, rk3}].push_back(u9);
    }
    for (const auto& [key, vecs] : sing_by_s2_rk) {
        auto [s2_9, rk3] = key;
        int lifts_27_found = 0;
        int lifts_27_nondeg_q10 = 0;
        std::set<int> s2_27_seen;
        // For rk3 >= 8, check ALL up to 300 orbs (full if <=300); for rk3<=7, check up to 200 orbs, max_branch 729
        size_t lim = (rk3 >= 8 && vecs.size() <= 500) ? vecs.size() : std::min<size_t>(vecs.size(), 200);
        int mb = (rk3 >= 8) ? 0 : 729;
        for (size_t i = 0; i < lim; ++i) {
            std::vector<Vec14> nexts;
            if (!odd_solve_step(vecs[i], 3, 2, nexts, mb)) continue;
            for (const auto& u27 : nexts) {
                auto g27 = eval_grid(u27, 27);
                if (in_latin_mod(g27) || in_upi_mod(g27)) continue;
                ++lifts_27_found;
                s2_27_seen.insert((int)s2_line(g27, 0, 27));
                if (jrank_mod_p(u27, 1000003) == 10) ++lifts_27_nondeg_q10;
            }
        }
        std::cout << "P3_SING_CHECK s2_9=" << s2_9 << " rk3=" << rk3 << " orbs=" << vecs.size()
                  << " checked=" << lim << " lifts27=" << lifts_27_found
                  << " jrank_Fp10=" << lifts_27_nondeg_q10 << " s2_27_cnt=" << s2_27_seen.size() << "\n";
    }

    // Check smooth nondeg lifts mod 27 (all 27) and lift each to 3^6 = 729 with dist=25!
    std::mt19937_64 rng(20260303);
    std::map<int, Vec14> wit27;
    for (const auto& u9 : orb9_nondeg_smooth) {
        std::vector<Vec14> nexts;
        if (odd_solve_step(u9, 3, 2, nexts)) {
            for (const auto& u27 : nexts) {
                auto g27 = eval_grid(u27, 27);
                int s2_27 = (int)s2_line(g27, 0, 27);
                if (!wit27.count(s2_27)) wit27[s2_27] = u27;
            }
        }
    }
    std::cout << "P3_SMOOTH_ATTAINABLE_S2_27 count=" << wit27.size() << "\n";
    for (const auto& [s2_27, u27] : wit27) {
        Vec14 u729{};
        bool ok25 = false;
        for (int att = 0; att < 500; ++att) {
            if (hensel_lift_odd_to_6(u27, 3, 3, u729, rng)) {
                auto g729 = eval_grid(u729, 729);
                if (count_distinct_grid(g729) == 25 && !in_latin_mod(g729) && !in_upi_mod(g729)) {
                    ok25 = true;
                    break;
                }
            }
        }
        std::cout << "P3_WITNESS s2_9=" << (s2_27 % 9) << " s2_27=" << s2_27 << " dist25_3p6=" << ok25;
        if (ok25) {
            std::cout << " u729=[";
            for (int i = 0; i < 14; ++i) std::cout << u729[i] << (i < 13 ? "," : "");
            std::cout << "]";
        }
        std::cout << "\n";
    }

    // Also find certified SNF witnesses (to 3^10 = 59049) for ALL 18 singular s2_27 residues (s2_9 in {0,2,3,5,6,8})!
    std::map<int, std::vector<Vec14>> sing_by_s2_9;
    for (const auto& u9 : orb9_nondeg_sing) {
        int s2_9 = (int)s2_line(eval_grid(u9, 9), 0, 9);
        if (s2_9 % 3 != 1) sing_by_s2_9[s2_9].push_back(u9);
    }
    for (auto& [s2_9, vecs] : sing_by_s2_9) {
        std::map<int, Vec14> sing_wit27;
        std::map<int, std::array<int, 10>> sing_snf27;
        std::sort(vecs.begin(), vecs.end(), [](const Vec14& a, const Vec14& b) {
            return jrank_mod_p(a, 3) > jrank_mod_p(b, 3);
        });
        for (size_t idx = 0; idx < vecs.size() && idx < 400 && sing_wit27.size() < 3; ++idx) {
            std::vector<Vec14> l27;
            if (!odd_solve_step(vecs[idx], 3, 2, l27, 2187)) continue;
            std::shuffle(l27.begin(), l27.end(), rng);
            for (size_t i3 = 0; i3 < l27.size() && i3 < 30 && sing_wit27.size() < 3; ++i3) {
                int s2_27 = (int)s2_line(eval_grid(l27[i3], 27), 0, 27);
                if (sing_wit27.count(s2_27)) continue;
                std::vector<Vec14> l81, l243;
                if (!odd_solve_step(l27[i3], 3, 3, l81, 243)) continue;
                std::shuffle(l81.begin(), l81.end(), rng);
                bool got = false;
                for (size_t i4 = 0; i4 < l81.size() && i4 < 10 && !got; ++i4) {
                    if (!odd_solve_step(l81[i4], 3, 4, l243, 243)) continue;
                    std::shuffle(l243.begin(), l243.end(), rng);
                    for (size_t i5 = 0; i5 < l243.size() && i5 < 10 && !got; ++i5) {
                        Vec14 u10{};
                        std::array<int, 10> evals{};
                        if (hensel_snf_lift(l243[i5], 3, 16, 5, 10, u10, evals, rng)) {
                            int emax = *std::max_element(evals.begin(), evals.end());
                            int64_t mod_cert = 1;
                            for (int z = 0; z < 10 - emax; ++z) mod_cert *= 3;
                            auto gc = eval_grid(u10, mod_cert);
                            auto gf = eval_grid(u10, 59049);
                            if (s2_line(gf, 0, 27) == s2_27 && count_distinct_grid(gc) == 25 && !in_latin_mod(gc) && !in_upi_mod(gc)) {
                                sing_wit27[s2_27] = u10;
                                sing_snf27[s2_27] = evals;
                                got = true;
                            }
                        }
                    }
                }
            }
        }
        for (const auto& [s2_27, u10] : sing_wit27) {
            std::cout << "P3_SING_WITNESS s2_9=" << s2_9 << " s2_27=" << s2_27 << " snf=[";
            for (int i = 0; i < 10; ++i) std::cout << sing_snf27[s2_27][i] << (i < 9 ? "," : "");
            std::cout << "] u3p10=[";
            for (int i = 0; i < 14; ++i) std::cout << u10[i] << (i < 13 ? "," : "");
            std::cout << "]\n";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "P3_DONE time_s=" << std::chrono::duration<double>(t1 - t0).count() << "\n";
}

// ---------------- Odd Primes p >= 5 via X-Skeleton ----------------

struct Rem3 { uint8_t a, b, c; };

static void run_podd(int64_t p, bool exhaustive_flag) {
    auto t0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(20260000 + p);

    // Collect F_p solutions stratified by s2_mod_p
    for (int S2 = 0; S2 < p; ++S2) {
        std::vector<std::array<uint8_t, 5>> tuples;
        for (int a0 = 0; a0 < p; ++a0)
        for (int a1 = a0; a1 < p; ++a1)
        for (int a2 = a1; a2 < p; ++a2)
        for (int a3 = a2; a3 < p; ++a3) {
            int a4 = (int)mod_pos(-(a0 + a1 + a2 + a3), p);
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

        uint64_t cnt_total = 0, cnt_nonlat = 0, cnt_nonlat_smooth = 0, cnt_strict_nondeg_smooth = 0;
        std::vector<Vec14> nonlat_smooth_samples;
        std::vector<Vec14> nonlat_sing_samples;
        std::set<Vec14> seen_orbs;

        auto record_grid = [&](const int g_arr[25]) {
            bool nz = false;
            for (int k = 0; k < 25; ++k) if (g_arr[k] != 0) { nz = true; break; }
            if (!nz) return;
            Grid25 g{};
            for (int k = 0; k < 25; ++k) g[k] = g_arr[k];
            Vec14 u = grid_to_u(g, p);
            ++cnt_total;
            bool il = in_latin_mod(g);
            if (il) return;
            ++cnt_nonlat;
            int rk = jrank_mod_p(u, p);
            bool iu = in_upi_mod(g);
            if (rk == 10) {
                ++cnt_nonlat_smooth;
                if (!iu) ++cnt_strict_nondeg_smooth;
                if (nonlat_smooth_samples.size() < 200) {
                    Vec14 cu = canon_g32(u, p);
                    if (seen_orbs.insert(cu).second) nonlat_smooth_samples.push_back(u);
                }
            } else {
                if (nonlat_sing_samples.size() < 200) {
                    Vec14 cu = canon_g32(u, p);
                    if (seen_orbs.insert(cu).second) nonlat_sing_samples.push_back(u);
                }
            }
        };

        auto check_x = [&](int g[25]) {
            const auto& r0v = by2[g[0]][g[4]]; if (r0v.empty()) return;
            const auto& r4v = by2[g[20]][g[24]]; if (r4v.empty()) return;
            const auto& c0v = by2[g[0]][g[20]]; if (c0v.empty()) return;
            const auto& c4v = by2[g[4]][g[24]]; if (c4v.empty()) return;
            const auto& r1v = by2[g[6]][g[8]]; if (r1v.empty()) return;
            const auto& r3v = by2[g[16]][g[18]]; if (r3v.empty()) return;
            const auto& c1v = by2[g[6]][g[16]]; if (c1v.empty()) return;
            const auto& c3v = by2[g[8]][g[18]]; if (c3v.empty()) return;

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
                                                                record_grid(g);
                                                                if (!exhaustive_flag && cnt_strict_nondeg_smooth >= 20 && nonlat_smooth_samples.size() >= 20) return;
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
        if (exhaustive_flag) {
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
                                check_x(g);
                            } while (std::next_permutation(p1.begin(), p1.end()));
                        }
                    } while (std::next_permutation(p0.begin(), p0.end()));
                }
            }
        } else {
            for (int it = 0; it < 200000 && !(cnt_strict_nondeg_smooth >= 20 && nonlat_smooth_samples.size() >= 20); ++it) {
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
        }

        std::cout << "PODD p=" << p << " S2=" << S2 << " mode=" << (exhaustive_flag ? "exact" : "sample")
                  << " total_nz=" << cnt_total << " nonlat=" << cnt_nonlat
                  << " nonlat_smooth=" << cnt_nonlat_smooth
                  << " strict_nondeg_smooth=" << cnt_strict_nondeg_smooth
                  << " smooth_orbs=" << nonlat_smooth_samples.size()
                  << " sing_orbs=" << nonlat_sing_samples.size() << "\n";

        // Lift smooth non-Latin samples to p^2 (tracking all S2 mod p^2) and to p^6 with dist=25!
        std::map<int64_t, Vec14> wit_p2;
        int64_t p2 = p * p, p6 = p2 * p2 * p2;
        for (const auto& u0 : nonlat_smooth_samples) {
            std::vector<Vec14> nexts;
            if (!odd_solve_step(u0, p, 1, nexts, 5000)) continue;
            for (const auto& u2 : nexts) {
                auto g2 = eval_grid(u2, p2);
                if (in_latin_mod(g2) || in_upi_mod(g2)) continue;
                int64_t s2_2 = s2_line(g2, 0, p2);
                if (!wit_p2.count(s2_2)) wit_p2[s2_2] = u2;
            }
            if ((int)wit_p2.size() == (int)p) break;
        }
        // Also if wit_p2 < p, lift nonlat_sing_samples to see if any singular point escapes!
        if (nonlat_smooth_samples.empty() && !nonlat_sing_samples.empty()) {
            int sing_esc = 0;
            for (const auto& u0 : nonlat_sing_samples) {
                std::vector<Vec14> nexts;
                if (!odd_solve_step(u0, p, 1, nexts, 10000)) continue;
                for (const auto& u2 : nexts) {
                    auto g2 = eval_grid(u2, p2);
                    if (!in_latin_mod(g2) && !in_upi_mod(g2)) {
                        ++sing_esc;
                        int64_t s2_2 = s2_line(g2, 0, p2);
                        if (!wit_p2.count(s2_2)) wit_p2[s2_2] = u2;
                    }
                }
            }
            std::cout << "PODD_SING_CHECK p=" << p << " S2=" << S2 << " sing_esc_mod_p2=" << sing_esc << "\n";
        }

        for (const auto& [s2_2, u2] : wit_p2) {
            Vec14 u6{};
            bool ok25 = false;
            for (int att = 0; att < 500; ++att) {
                if (hensel_lift_odd_to_6(u2, p, 2, u6, rng)) {
                    auto g6 = eval_grid(u6, p6);
                    if (count_distinct_grid(g6) == 25 && !in_latin_mod(g6) && !in_upi_mod(g6)) {
                        ok25 = true;
                        break;
                    }
                }
            }
            std::cout << "PODD_WITNESS p=" << p << " s2_p=" << S2 << " s2_p2=" << s2_2
                      << " dist25_p6=" << ok25;
            if (ok25) {
                std::cout << " u6=[";
                for (int i = 0; i < 14; ++i) std::cout << u6[i] << (i < 13 ? "," : "");
                std::cout << "]";
            }
            std::cout << "\n";
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "PODD_DONE p=" << p << " time_s=" << std::chrono::duration<double>(t1 - t0).count() << "\n";
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: vnondeg_p_helper <p2|p3|p5|p7|p11|p13>\n";
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "p2") run_p2();
    else if (mode == "p3") run_p3();
    else if (mode == "p5") run_podd(5, true);
    else if (mode == "p7") run_podd(7, true);
    else if (mode == "p11") run_podd(11, false);
    else if (mode == "p13") run_podd(13, false);
    else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}
