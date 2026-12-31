// Round 5 Track D: Exact C++20 FGLM + DDF + Cantor-Zassenhaus root & point extractor (MAXV=16).
// Reads a 0-dimensional grevlex Groebner basis (e.g. from f4_gb16 DUMP_*),
// computes multiplication matrix M_L for a generic linear form L, Krylov minimal polynomial,
// distinct-degree factorization (DDF), and extracts all F_p-rational points via Hessenberg eigenvectors.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr int MAXV = 16;

struct Mon {
    uint8_t e[MAXV];
    uint16_t deg;
    inline bool operator==(const Mon& o) const {
        uint64_t a0, a1, b0, b1;
        __builtin_memcpy(&a0, e, 8);
        __builtin_memcpy(&a1, e + 8, 8);
        __builtin_memcpy(&b0, o.e, 8);
        __builtin_memcpy(&b1, o.e + 8, 8);
        return a0 == b0 && a1 == b1;
    }
};

struct MonHash {
    size_t operator()(const Mon& m) const noexcept {
        uint64_t a0, a1;
        __builtin_memcpy(&a0, m.e, 8);
        __builtin_memcpy(&a1, m.e + 8, 8);
        uint64_t h = a0 ^ (a1 * 0x9e3779b97f4a7c15ULL);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return (size_t)h;
    }
};

static inline bool grevlex_gt(const Mon& a, const Mon& b, int nvars) {
    if (a.deg != b.deg) return a.deg > b.deg;
    for (int i = nvars - 1; i >= 0; --i) {
        if (a.e[i] != b.e[i]) return a.e[i] < b.e[i];
    }
    return false;
}

static inline bool mon_divides(const Mon& a, const Mon& b, int nvars) {
    for (int i = 0; i < nvars; ++i) if (a.e[i] > b.e[i]) return false;
    return true;
}

static inline Mon mon_mul(const Mon& a, const Mon& b, int nvars) {
    Mon r{};
    r.deg = a.deg + b.deg;
    for (int i = 0; i < nvars; ++i) r.e[i] = a.e[i] + b.e[i];
    return r;
}

static inline Mon mon_div(const Mon& b, const Mon& a, int nvars) {
    Mon r{};
    r.deg = b.deg - a.deg;
    for (int i = 0; i < nvars; ++i) r.e[i] = b.e[i] - a.e[i];
    return r;
}

struct Term { Mon m; uint32_t c; };
using Poly = std::vector<Term>;
using UPoly = std::vector<uint32_t>;

static uint32_t mod_pow(uint64_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1;
    a %= p;
    while (e) {
        if (e & 1) r = (r * a) % p;
        a = (a * a) % p;
        e >>= 1;
    }
    return (uint32_t)r;
}

// Univariate polynomial helpers
static void trim(UPoly& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}

static UPoly up_mod(UPoly a_in, const UPoly& b, uint32_t p) {
    trim(a_in);
    if (a_in.size() < b.size()) return a_in;
    uint32_t inv = mod_pow(b.back(), p - 2, p);
    std::vector<uint64_t> a(a_in.begin(), a_in.end());
    size_t bs = b.size();
    for (int k = (int)a.size() - (int)bs; k >= 0; --k) {
        uint32_t c = (uint32_t)(a[k + bs - 1] % p);
        if (!c) continue;
        uint64_t f = ((uint64_t)c * inv) % p;
        uint64_t pf = p - f;
        for (size_t j = 0; j < bs; ++j) {
            a[k + j] += pf * b[j];
        }
        // Keep well below 2^64 (only needed if deg > 10000, safe anyway)
        if ((k & 1023) == 0) {
            for (int t = 0; t < k + (int)bs; ++t) a[t] %= p;
        }
    }
    UPoly out(bs - 1);
    for (size_t i = 0; i + 1 < bs; ++i) out[i] = (uint32_t)(a[i] % p);
    trim(out);
    return out;
}

static UPoly up_div(UPoly a_in, const UPoly& b, uint32_t p) {
    trim(a_in);
    if (a_in.size() < b.size()) return {};
    size_t bs = b.size();
    UPoly q(a_in.size() - bs + 1, 0);
    uint32_t inv = mod_pow(b.back(), p - 2, p);
    std::vector<uint64_t> a(a_in.begin(), a_in.end());
    for (int k = (int)a.size() - (int)bs; k >= 0; --k) {
        uint32_t c = (uint32_t)(a[k + bs - 1] % p);
        if (!c) continue;
        uint64_t f = ((uint64_t)c * inv) % p;
        q[k] = (uint32_t)f;
        uint64_t pf = p - f;
        for (size_t j = 0; j < bs; ++j) {
            a[k + j] += pf * b[j];
        }
        if ((k & 1023) == 0) {
            for (int t = 0; t < k + (int)bs; ++t) a[t] %= p;
        }
    }
    trim(q);
    return q;
}

static UPoly up_mul_mod(const UPoly& a, const UPoly& b, const UPoly& m, uint32_t p) {
    if (a.empty() || b.empty()) return {};
    std::vector<uint64_t> tmp(a.size() + b.size() - 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i]) continue;
        for (size_t j = 0; j < b.size(); ++j) {
            tmp[i + j] += (uint64_t)a[i] * b[j];
            if (tmp[i + j] >= (1ULL << 61)) tmp[i + j] %= p;
        }
    }
    UPoly r(tmp.size());
    for (size_t i = 0; i < tmp.size(); ++i) r[i] = (uint32_t)(tmp[i] % p);
    return up_mod(std::move(r), m, p);
}

static UPoly up_gcd(UPoly a, UPoly b, uint32_t p) {
    trim(a); trim(b);
    while (!b.empty()) {
        UPoly r = up_mod(std::move(a), b, p);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty()) {
        uint32_t inv = mod_pow(a.back(), p - 2, p);
        for (auto& x : a) x = (uint32_t)(((uint64_t)x * inv) % p);
    }
    return a;
}

static UPoly up_powmod(UPoly base, uint64_t e, const UPoly& m, uint32_t p) {
    UPoly res = {1};
    UPoly cur = up_mod(std::move(base), m, p);
    while (e) {
        if (e & 1) res = up_mul_mod(res, cur, m, p);
        e >>= 1;
        if (e) cur = up_mul_mod(cur, cur, m, p);
    }
    return res;
}

static void extract_roots_edf(const UPoly& f, uint32_t p, std::mt19937_64& rng, std::vector<uint32_t>& roots) {
    int deg = (int)f.size() - 1;
    if (deg <= 0) return;
    if (deg == 1) {
        // f[0] + f[1] * t = 0 => t = -f[0] / f[1]
        uint32_t r = (uint32_t)(((uint64_t)(p - f[0] % p) * mod_pow(f[1], p - 2, p)) % p);
        roots.push_back(r);
        return;
    }
    UPoly cur = f;
    // Check t = 0
    if (cur[0] == 0) {
        roots.push_back(0);
        cur = up_div(cur, {0, 1}, p);
    }
    if ((int)cur.size() - 1 <= 1) {
        extract_roots_edf(cur, p, rng, roots);
        return;
    }
    while ((int)cur.size() - 1 > 1) {
        uint32_t a = (uint32_t)(rng() % p);
        UPoly pw = up_powmod({a, 1}, (p - 1) / 2, cur, p);
        if (pw.empty()) pw = {0};
        pw[0] = (pw[0] + p - 1) % p;
        UPoly g = up_gcd(pw, cur, p);
        int gdeg = (int)g.size() - 1;
        if (gdeg > 0 && gdeg < (int)cur.size() - 1) {
            extract_roots_edf(g, p, rng, roots);
            cur = up_div(cur, g, p);
        }
    }
    extract_roots_edf(cur, p, rng, roots);
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string label;
    int nvars, ngens;
    uint32_t p;
    while (std::cin >> label >> nvars >> p >> ngens) {
        std::vector<uint32_t> L_coeff(nvars);
        for (int v = 0; v < nvars; ++v) {
            int64_t lc;
            std::cin >> lc;
            lc %= (int64_t)p;
            if (lc < 0) lc += p;
            L_coeff[v] = (uint32_t)lc;
        }
        std::vector<Poly> G(ngens);
        for (int g = 0; g < ngens; ++g) {
            int nterms;
            std::cin >> nterms;
            G[g].resize(nterms);
            for (int t = 0; t < nterms; ++t) {
                Mon m{}; m.deg = 0;
                for (int v = 0; v < nvars; ++v) {
                    int ev; std::cin >> ev;
                    m.e[v] = (uint8_t)ev;
                    m.deg += (uint16_t)ev;
                }
                int64_t c; std::cin >> c;
                c %= (int64_t)p; if (c < 0) c += p;
                G[g][t] = {m, (uint32_t)c};
            }
            std::sort(G[g].begin(), G[g].end(), [&](const Term& a, const Term& b) {
                return grevlex_gt(a.m, b.m, nvars);
            });
            // Ensure monic
            if (!G[g].empty() && G[g][0].c != 1) {
                uint32_t inv = mod_pow(G[g][0].c, p - 2, p);
                for (auto& t : G[g]) t.c = (uint32_t)(((uint64_t)t.c * inv) % p);
            }
        }
        std::sort(G.begin(), G.end(), [&](const Poly& a, const Poly& b) {
            if (a[0].m.deg != b[0].m.deg) return a[0].m.deg < b[0].m.deg;
            return a.size() < b.size();
        });

        auto t0 = std::chrono::steady_clock::now();

        // BFS standard monomials
        std::vector<Mon> basis;
        std::unordered_map<Mon, int, MonHash> mon2idx;
        Mon one{}; one.deg = 0;
        std::vector<Mon> queue = {one};
        mon2idx[one] = 0;
        for (size_t qi = 0; qi < queue.size(); ++qi) {
            Mon cur = queue[qi];
            bool div = false;
            for (const auto& g : G) {
                if (mon_divides(g[0].m, cur, nvars)) { div = true; break; }
            }
            if (div) continue;
            int id = (int)basis.size();
            basis.push_back(cur);
            mon2idx[cur] = id;
            if (basis.size() > 4096) break;
            for (int v = 0; v < nvars; ++v) {
                Mon nxt = cur;
                nxt.e[v]++; nxt.deg++;
                if (mon2idx.find(nxt) == mon2idx.end()) {
                    bool ndiv = false;
                    for (const auto& g : G) if (mon_divides(g[0].m, nxt, nvars)) { ndiv = true; break; }
                    if (!ndiv) {
                        mon2idx[nxt] = -1;
                        queue.push_back(nxt);
                    }
                }
            }
        }
        int D = (int)basis.size();
        std::sort(basis.begin(), basis.end(), [&](const Mon& a, const Mon& b) {
            return grevlex_gt(b, a, nvars); // ascending grevlex: basis[0] = 1
        });
        mon2idx.clear();
        for (int i = 0; i < D; ++i) mon2idx[basis[i]] = i;

        // Memoized monomial reduction modulo G -> sparse vector of (basis_idx, coeff)
        using SparseVec = std::vector<std::pair<int, uint32_t>>;
        std::unordered_map<Mon, SparseVec, MonHash> red_cache;
        for (int i = 0; i < D; ++i) red_cache[basis[i]] = {{i, 1}};

        std::vector<uint32_t> acc(D, 0);
        std::vector<int> nz_acc;

        auto reduce_mon = [&](auto& self, const Mon& m) -> const SparseVec& {
            auto it = red_cache.find(m);
            if (it != red_cache.end()) return it->second;

            // Find reducer in G
            int gi_found = -1;
            for (int gi = 0; gi < (int)G.size(); ++gi) {
                if (mon_divides(G[gi][0].m, m, nvars)) { gi_found = gi; break; }
            }
            if (gi_found < 0) {
                // Must be in basis (should already be cached)
                int id = mon2idx[m];
                return red_cache.emplace(m, SparseVec{{id, 1}}).first->second;
            }
            Mon sm = mon_div(m, G[gi_found][0].m, nvars);
            // m == -sum_{k>=1} G[gi][k].c * (sm * G[gi][k].m)
            // First recursively reduce each term before touching shared acc!
            std::vector<std::pair<const SparseVec*, uint32_t>> parts;
            parts.reserve(G[gi_found].size() - 1);
            for (size_t k = 1; k < G[gi_found].size(); ++k) {
                Mon pm = mon_mul(G[gi_found][k].m, sm, nvars);
                uint32_t neg_c = (p - G[gi_found][k].c) % p;
                parts.push_back({&self(self, pm), neg_c});
            }
            nz_acc.clear();
            for (const auto& [sv_ptr, mult] : parts) {
                for (auto [idx, c] : *sv_ptr) {
                    if (acc[idx] == 0) nz_acc.push_back(idx);
                    acc[idx] = (uint32_t)((acc[idx] + (uint64_t)mult * c) % p);
                }
            }
            SparseVec out;
            for (int idx : nz_acc) {
                if (acc[idx] != 0) out.push_back({idx, acc[idx]});
                acc[idx] = 0;
            }
            return red_cache.emplace(m, std::move(out)).first->second;
        };

        // Precompute reduction of each single variable x_v
        std::vector<SparseVec> x_vecs(nvars);
        for (int v = 0; v < nvars; ++v) {
            Mon mv{}; mv.e[v] = 1; mv.deg = 1;
            x_vecs[v] = reduce_mon(reduce_mon, mv);
        }

        // Build M_L (D x D)
        std::vector<std::vector<uint32_t>> M(D, std::vector<uint32_t>(D, 0));
        for (int j = 0; j < D; ++j) {
            for (int v = 0; v < nvars; ++v) {
                uint32_t lc = L_coeff[v];
                if (!lc) continue;
                Mon mv = basis[j];
                mv.e[v]++; mv.deg++;
                const auto& sv = reduce_mon(reduce_mon, mv);
                for (auto [i, c] : sv) {
                    M[i][j] = (uint32_t)((M[i][j] + (uint64_t)lc * c) % p);
                }
            }
        }

        auto t_ml = std::chrono::steady_clock::now();
        // Krylov minimal polynomial
        std::vector<std::vector<uint32_t>> krylov(D + 1, std::vector<uint32_t>(D, 0));
        for (int i = 0; i < D; ++i) krylov[0][i] = (uint32_t)((1234567ULL * (i + 1) + 891011ULL) % p);
        for (int k = 1; k <= D; ++k) {
            for (int i = 0; i < D; ++i) {
                uint64_t sum = 0;
                for (int j = 0; j < D; ++j) {
                    if (M[i][j]) sum += (uint64_t)M[i][j] * krylov[k - 1][j];
                    if (sum >= (1ULL << 61)) sum %= p;
                }
                krylov[k][i] = (uint32_t)(sum % p);
            }
        }

        std::vector<std::vector<uint32_t>> basis_vecs, coeffs_in_k;
        std::vector<int> piv_col;
        UPoly minpoly;
        std::vector<uint64_t> vec64(D), comb64(D + 1);
        for (int k = 0; k <= D; ++k) {
            for (int i = 0; i < D; ++i) vec64[i] = krylov[k][i];
            for (int i = 0; i <= k; ++i) comb64[i] = 0;
            comb64[k] = 1;
            for (size_t b = 0; b < basis_vecs.size(); ++b) {
                int pc = piv_col[b];
                uint32_t v_pc = (uint32_t)(vec64[pc] % p);
                if (v_pc != 0) {
                    uint64_t pf = p - v_pc;
                    const uint32_t* bv = basis_vecs[b].data();
                    const uint32_t* cv = coeffs_in_k[b].data();
                    size_t csz = coeffs_in_k[b].size();
                    for (int i = 0; i < D; ++i) vec64[i] += pf * bv[i];
                    for (size_t i = 0; i < csz; ++i) comb64[i] += pf * cv[i];
                    if ((b & 255) == 255) {
                        for (int i = 0; i < D; ++i) vec64[i] %= p;
                        for (int i = 0; i <= k; ++i) comb64[i] %= p;
                    }
                }
            }
            std::vector<uint32_t> vec(D);
            int pc = -1;
            for (int i = 0; i < D; ++i) {
                vec[i] = (uint32_t)(vec64[i] % p);
                if (pc == -1 && vec[i] != 0) pc = i;
            }
            if (pc == -1) {
                minpoly.resize(k + 1);
                for (int i = 0; i <= k; ++i) minpoly[i] = (uint32_t)(comb64[i] % p);
                break;
            }
            std::vector<uint32_t> comb(k + 1);
            uint32_t inv = mod_pow(vec[pc], p - 2, p);
            for (int i = 0; i < D; ++i) vec[i] = (uint32_t)(((uint64_t)vec[i] * inv) % p);
            for (int i = 0; i <= k; ++i) comb[i] = (uint32_t)(((comb64[i] % p) * inv) % p);
            basis_vecs.push_back(std::move(vec));
            coeffs_in_k.push_back(std::move(comb));
            piv_col.push_back(pc);
        }

        auto t_kry = std::chrono::steady_clock::now();
        // Squarefree check & Frobenius-accelerated DDF
        trim(minpoly);
        UPoly df;
        for (size_t i = 1; i < minpoly.size(); ++i) {
            df.push_back((uint32_t)(((uint64_t)i * minpoly[i]) % p));
        }
        UPoly sqf_g = up_gcd(minpoly, df, p);
        int sqf_gdeg = std::max(0, (int)sqf_g.size() - 1);
        UPoly cur_init = (sqf_gdeg > 0) ? up_div(minpoly, sqf_g, p) : minpoly;
        UPoly cur = cur_init;
        int d_frob = (int)cur_init.size() - 1;

        std::vector<std::pair<int, int>> ddf_list;
        UPoly deg1_factor;
        if (d_frob >= 2) {
            UPoly h1 = up_powmod({0, 1}, p, cur_init, p);
            // Build Frobenius matrix FrobT[j][i] = coeff of x^i in (h1^j mod cur_init)
            std::vector<std::vector<uint32_t>> FrobT(d_frob, std::vector<uint32_t>(d_frob, 0));
            FrobT[0][0] = 1;
            UPoly hk = {1};
            for (int j = 1; j < d_frob; ++j) {
                hk = up_mul_mod(hk, h1, cur_init, p);
                for (size_t i = 0; i < hk.size(); ++i) FrobT[j][i] = hk[i];
            }
            UPoly h = {0, 1};
            int d = 1;
            while ((int)cur.size() - 1 >= 2 * d) {
                // h <- h^p mod cur_init = Frob * h, then mod cur
                std::vector<uint64_t> nh(d_frob, 0);
                for (int j = 0; j < (int)h.size(); ++j) {
                    uint64_t hj = h[j];
                    if (!hj) continue;
                    const uint32_t* fj = FrobT[j].data();
                    for (int i = 0; i < d_frob; ++i) {
                        nh[i] += fj[i] * hj;
                    }
                    if ((j & 1023) == 1023) {
                        for (int i = 0; i < d_frob; ++i) nh[i] %= p;
                    }
                }
                UPoly nhp(d_frob);
                for (int i = 0; i < d_frob; ++i) nhp[i] = (uint32_t)(nh[i] % p);
                h = up_mod(std::move(nhp), cur, p);

                UPoly hx = h;
                if (hx.size() < 2) hx.resize(2, 0);
                hx[1] = (hx[1] + p - 1) % p;
                UPoly gd = up_gcd(hx, cur, p);
                int gd_deg = (int)gd.size() - 1;
                if (gd_deg > 0) {
                    ddf_list.push_back({d, gd_deg / d});
                    if (d == 1) deg1_factor = gd;
                    cur = up_div(cur, gd, p);
                    h = up_mod(h, cur, p);
                }
                ++d;
            }
        }
        if ((int)cur.size() - 1 > 0) {
            int rem_deg = (int)cur.size() - 1;
            ddf_list.push_back({rem_deg, 1});
            if (rem_deg == 1) deg1_factor = cur;
        }

        auto t_ddf = std::chrono::steady_clock::now();
        std::mt19937_64 rng(987654321ULL);
        std::vector<uint32_t> roots;
        if (!deg1_factor.empty()) {
            extract_roots_edf(deg1_factor, p, rng, roots);
            std::sort(roots.begin(), roots.end());
        }

        // Extract eigenvectors for all degree-1 roots via Hessenberg reduction of M^T
        std::vector<std::vector<uint32_t>> points;
        if (!roots.empty() && label.rfind("NOEIG_", 0) != 0) {
            std::vector<std::vector<uint32_t>> H(D, std::vector<uint32_t>(D, 0));
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) H[i][j] = M[j][i]; // H = M^T

            std::vector<std::vector<uint32_t>> P(D, std::vector<uint32_t>(D, 0));
            for (int i = 0; i < D; ++i) P[i][i] = 1;

            for (int k = 0; k <= D - 3; ++k) {
                int piv = -1;
                for (int i = k + 1; i < D; ++i) {
                    if (H[i][k] != 0) { piv = i; break; }
                }
                if (piv == -1) continue;
                if (piv != k + 1) {
                    std::swap(H[k + 1], H[piv]);
                    for (int i = 0; i < D; ++i) std::swap(H[i][k + 1], H[i][piv]);
                    for (int i = 0; i < D; ++i) std::swap(P[i][k + 1], P[i][piv]);
                }
                uint32_t inv = mod_pow(H[k + 1][k], p - 2, p);
                for (int i = k + 2; i < D; ++i) {
                    if (H[i][k] == 0) continue;
                    uint32_t f = (uint32_t)(((uint64_t)H[i][k] * inv) % p);
                    for (int j = k; j < D; ++j) {
                        uint64_t sub = ((uint64_t)f * H[k + 1][j]) % p;
                        H[i][j] = (H[i][j] >= sub) ? (uint32_t)(H[i][j] - sub) : (uint32_t)(H[i][j] + p - sub);
                    }
                    for (int r = 0; r < D; ++r) {
                        H[r][k + 1] = (uint32_t)((H[r][k + 1] + (uint64_t)f * H[r][i]) % p);
                        P[r][k + 1] = (uint32_t)((P[r][k + 1] + (uint64_t)f * P[r][i]) % p);
                    }
                }
            }

            // For each root r, solve (H - rI) y = 0 (upper Hessenberg -> O(D^2)!)
            for (uint32_t r : roots) {
                std::vector<std::vector<uint32_t>> A = H;
                for (int i = 0; i < D; ++i) A[i][i] = (A[i][i] >= r) ? (A[i][i] - r) : (A[i][i] + p - r);

                std::vector<int> piv_c;
                std::vector<int> piv_r;
                int row = 0;
                for (int c = 0; c < D && row < D; ++c) {
                    int p_row = -1;
                    // For upper Hessenberg, nonzero entries in col c are only at rows <= c + 1!
                    int max_r = std::min(D - 1, c + 1);
                    for (int rr = row; rr <= max_r; ++rr) {
                        if (A[rr][c] != 0) { p_row = rr; break; }
                    }
                    if (p_row == -1) continue;
                    if (p_row != row) std::swap(A[row], A[p_row]);
                    uint32_t inv = mod_pow(A[row][c], p - 2, p);
                    for (int j = c; j < D; ++j) A[row][j] = (uint32_t)(((uint64_t)A[row][j] * inv) % p);
                    // Only rows up to max_r can be nonzero in column c!
                    for (int rr = row + 1; rr <= max_r; ++rr) {
                        if (A[rr][c] != 0) {
                            uint32_t f = A[rr][c];
                            for (int j = c; j < D; ++j) {
                                uint64_t sub = ((uint64_t)f * A[row][j]) % p;
                                A[rr][j] = (A[rr][j] >= sub) ? (uint32_t)(A[rr][j] - sub) : (uint32_t)(A[rr][j] + p - sub);
                            }
                        }
                    }
                    piv_c.push_back(c);
                    piv_r.push_back(row);
                    ++row;
                }
                if (D - (int)piv_c.size() != 1) continue; // non-simple eigenspace
                std::vector<uint8_t> is_piv(D, 0);
                for (int c : piv_c) is_piv[c] = 1;
                int free_c = -1;
                for (int c = 0; c < D; ++c) if (!is_piv[c]) { free_c = c; break; }
                std::vector<uint32_t> y(D, 0);
                y[free_c] = 1;
                for (int idx = (int)piv_c.size() - 1; idx >= 0; --idx) {
                    int pc = piv_c[idx];
                    int pr = piv_r[idx];
                    uint64_t sum = 0;
                    for (int j = pc + 1; j < D; ++j) {
                        if (A[pr][j] && y[j]) sum += (uint64_t)A[pr][j] * y[j];
                        if (sum >= (1ULL << 61)) sum %= p;
                    }
                    uint32_t s = (uint32_t)(sum % p);
                    y[pc] = s ? (p - s) : 0;
                }
                // w = P * y
                std::vector<uint32_t> w(D, 0);
                for (int i = 0; i < D; ++i) {
                    uint64_t sum = 0;
                    for (int j = 0; j < D; ++j) {
                        if (P[i][j] && y[j]) sum += (uint64_t)P[i][j] * y[j];
                        if (sum >= (1ULL << 61)) sum %= p;
                    }
                    w[i] = (uint32_t)(sum % p);
                }
                if (w[0] == 0) continue;
                uint32_t inv_w0 = mod_pow(w[0], p - 2, p);
                for (int i = 0; i < D; ++i) w[i] = (uint32_t)(((uint64_t)w[i] * inv_w0) % p);

                std::vector<uint32_t> pt(nvars, 0);
                for (int v = 0; v < nvars; ++v) {
                    uint64_t val = 0;
                    for (auto [idx, c] : x_vecs[v]) {
                        val = (val + (uint64_t)c * w[idx]) % p;
                    }
                    pt[v] = (uint32_t)val;
                }
                points.push_back(std::move(pt));
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        std::cerr << "[FGLM] " << label
                  << " ml=" << std::chrono::duration<double>(t_ml - t0).count()
                  << " kry=" << std::chrono::duration<double>(t_kry - t_ml).count()
                  << " ddf=" << std::chrono::duration<double>(t_ddf - t_kry).count()
                  << " eig=" << std::chrono::duration<double>(t1 - t_ddf).count()
                  << "s" << std::endl;

        std::cout << "FGLM_RESULT " << label << " p=" << p << " quot_dim=" << D
                  << " minpoly_deg=" << ((int)minpoly.size() - 1)
                  << " sqf_gcd_deg=" << sqf_gdeg
                  << " n_roots=" << roots.size()
                  << " n_points=" << points.size()
                  << " time=" << dt << "\n";
        std::cout << "DDF";
        for (auto [fd, fc] : ddf_list) std::cout << " " << fd << ":" << fc;
        std::cout << "\n";
        for (const auto& pt : points) {
            std::cout << "PT";
            for (uint32_t x : pt) std::cout << " " << x;
            std::cout << "\n";
        }
        std::cout << "END_FGLM\n";
    }
    return 0;
}
