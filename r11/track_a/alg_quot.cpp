// Round 11 Track A: Exact 0-dim quotient algebra operator & saturation rank / DDF tool.
// Reads a complete DRL Groebner basis from f4_r11 and computes M_{x_v}, exact rank(M_h^k) for linear-form products,
// and exact DDF of a generic linear form restricted to im(M_h^k).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr int MAXV = 24;

struct Mon {
    uint8_t e[MAXV];
    uint16_t deg;
    inline bool operator==(const Mon& o) const { return std::memcmp(e, o.e, MAXV) == 0; }
};

struct MonHash {
    size_t operator()(const Mon& m) const noexcept {
        uint64_t a0, a1, a2;
        std::memcpy(&a0, m.e, 8);
        std::memcpy(&a1, m.e + 8, 8);
        std::memcpy(&a2, m.e + 16, 8);
        uint64_t h = a0 ^ (a1 * 0x9e3779b97f4a7c15ULL) ^ (a2 * 0xbf58476d1ce4e5b9ULL);
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return (size_t)h;
    }
};

static inline bool mon_gt(const Mon& a, const Mon& b, int nvars) {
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
    Mon r{}; r.deg = a.deg + b.deg;
    for (int i = 0; i < nvars; ++i) r.e[i] = a.e[i] + b.e[i];
    return r;
}

static inline Mon mon_div(const Mon& b, const Mon& a, int nvars) {
    Mon r{}; r.deg = b.deg - a.deg;
    for (int i = 0; i < nvars; ++i) r.e[i] = b.e[i] - a.e[i];
    return r;
}

static uint32_t mod_pow(uint64_t a, uint64_t e, uint32_t p) {
    uint64_t r = 1; a %= p;
    while (e) { if (e & 1) r = (r * a) % p; a = (a * a) % p; e >>= 1; }
    return (uint32_t)r;
}

struct Term { Mon m; uint32_t c; };
using Poly = std::vector<Term>;

// Dense row-major D x D matrix mod p
static std::vector<uint32_t> mat_mul(const std::vector<uint32_t>& A, const std::vector<uint32_t>& B, int D, uint32_t p) {
    std::vector<uint32_t> C((size_t)D * D, 0);
    // Transpose B for cache locality
    std::vector<uint32_t> BT((size_t)D * D, 0);
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            BT[(size_t)j * D + i] = B[(size_t)i * D + j];
    const uint64_t lim = (1ULL << 62);
    for (int i = 0; i < D; ++i) {
        const uint32_t* ai = &A[(size_t)i * D];
        uint32_t* ci = &C[(size_t)i * D];
        for (int j = 0; j < D; ++j) {
            const uint32_t* bj = &BT[(size_t)j * D];
            uint64_t sum = 0;
            for (int k = 0; k < D; ++k) {
                sum += (uint64_t)ai[k] * bj[k];
                if (sum >= lim) sum %= p;
            }
            ci[j] = (uint32_t)(sum % p);
        }
    }
    return C;
}

// Returns row-echelon basis vectors (r x D) and rank r (with deferred % p)
static int rref_basis(std::vector<std::vector<uint32_t>>& rows_in, int D, uint32_t p) {
    int nrows = (int)rows_in.size();
    std::vector<std::vector<uint64_t>> rows(nrows, std::vector<uint64_t>(D));
    for (int i = 0; i < nrows; ++i)
        for (int j = 0; j < D; ++j)
            rows[i][j] = rows_in[i][j];
    const uint64_t lim = (1ULL << 62);
    int rk = 0;
    for (int c = 0; c < D && rk < nrows; ++c) {
        int piv = -1;
        for (int r = rk; r < nrows; ++r) {
            uint32_t v = (uint32_t)(rows[r][c] % p);
            rows[r][c] = v;
            if (v != 0) { piv = r; break; }
        }
        if (piv < 0) continue;
        if (piv != rk) std::swap(rows[rk], rows[piv]);
        uint32_t inv = mod_pow((uint32_t)rows[rk][c], p - 2, p);
        for (int k = c; k < D; ++k) rows[rk][k] = (rows[rk][k] % p * inv) % p;
        for (int r = 0; r < nrows; ++r) {
            if (r == rk) continue;
            uint32_t rc = (uint32_t)(rows[r][c] % p);
            if (rc == 0) { rows[r][c] = 0; continue; }
            uint64_t mul = p - rc;
            for (int k = c; k < D; ++k) {
                rows[r][k] += mul * rows[rk][k];
                if (rows[r][k] >= lim) rows[r][k] %= p;
            }
        }
        ++rk;
    }
    return rk;
}

static int mat_rank(const std::vector<uint32_t>& A, int D, uint32_t p) {
    std::vector<std::vector<uint32_t>> rows(D, std::vector<uint32_t>(D));
    for (int i = 0; i < D; ++i)
        std::memcpy(rows[i].data(), &A[(size_t)i * D], (size_t)D * sizeof(uint32_t));
    return rref_basis(rows, D, p);
}

// Compute DDF / Berlekamp factor count on im(M_mask)
using FPoly = std::vector<uint32_t>;

static FPoly fpoly_trim(FPoly a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
    return a;
}

static FPoly fpoly_mul(const FPoly& a, const FPoly& b, uint32_t p) {
    if (a.empty() || b.empty()) return {};
    std::vector<uint64_t> acc(a.size() + b.size() - 1, 0);
    const uint64_t lim = (1ULL << 62);
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i]) continue;
        uint64_t ai = a[i];
        for (size_t j = 0; j < b.size(); ++j) {
            acc[i + j] += ai * b[j];
            if (acc[i + j] >= lim) acc[i + j] %= p;
        }
    }
    FPoly r(acc.size());
    for (size_t i = 0; i < acc.size(); ++i) r[i] = (uint32_t)(acc[i] % p);
    return fpoly_trim(std::move(r));
}

static FPoly fpoly_mod(const FPoly& a_in, const FPoly& mod, uint32_t p) {
    if (mod.empty()) return fpoly_trim(a_in);
    int dm = (int)mod.size() - 1;
    std::vector<uint64_t> a(a_in.begin(), a_in.end());
    while (!a.empty() && a.back() % p == 0) a.pop_back();
    uint32_t inv_lc = mod_pow(mod.back(), p - 2, p);
    const uint64_t lim = (1ULL << 62);
    while ((int)a.size() - 1 >= dm) {
        int shift = (int)a.size() - 1 - dm;
        uint32_t lead = (uint32_t)(a.back() % p);
        if (lead != 0) {
            uint64_t coeff = ((uint64_t)lead * inv_lc) % p;
            uint64_t mul = p - coeff;
            for (int i = 0; i < dm; ++i) {
                a[i + shift] += mul * mod[i];
                if (a[i + shift] >= lim) a[i + shift] %= p;
            }
        }
        a.pop_back();
        while (!a.empty() && (a.back() % p) == 0) a.pop_back();
    }
    FPoly r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = (uint32_t)(a[i] % p);
    return fpoly_trim(std::move(r));
}

static FPoly fpoly_gcd(FPoly a, FPoly b, uint32_t p) {
    a = fpoly_trim(std::move(a));
    b = fpoly_trim(std::move(b));
    while (!b.empty()) {
        a = fpoly_mod(std::move(a), b, p);
        std::swap(a, b);
    }
    if (!a.empty()) {
        uint32_t inv = mod_pow(a.back(), p - 2, p);
        for (auto& x : a) x = (uint32_t)(((uint64_t)x * inv) % p);
    }
    return a;
}

static FPoly fpoly_div(FPoly a, const FPoly& b, uint32_t p) {
    int db = (int)b.size() - 1;
    uint32_t inv = mod_pow(b.back(), p - 2, p);
    if ((int)a.size() - 1 < db) return {};
    FPoly q(a.size() - db, 0);
    for (int i = (int)a.size() - 1; i >= db; --i) {
        if (i >= (int)a.size()) continue;
        uint32_t c = (uint32_t)(((uint64_t)a[i] * inv) % p);
        q[i - db] = c;
        if (c) {
            for (int j = 0; j <= db; ++j) {
                uint64_t sub = ((uint64_t)c * b[j]) % p;
                a[i - db + j] = (a[i - db + j] >= sub) ? (a[i - db + j] - (uint32_t)sub) : (a[i - db + j] + p - (uint32_t)sub);
            }
        }
    }
    return fpoly_trim(std::move(q));
}

static FPoly fpoly_powmod(FPoly base, uint64_t exp, const FPoly& mod, uint32_t p) {
    FPoly res{1};
    base = fpoly_mod(std::move(base), mod, p);
    while (exp) {
        if (exp & 1) res = fpoly_mod(fpoly_mul(res, base, p), mod, p);
        base = fpoly_mod(fpoly_mul(base, base, p), mod, p);
        exp >>= 1;
    }
    return res;
}

static FPoly minpoly_on_vec(const std::vector<uint32_t>& M, int D, const std::vector<uint32_t>& v0, uint32_t p) {
    std::vector<std::vector<uint32_t>> basis;
    std::vector<int> piv_cols;
    std::vector<std::vector<uint32_t>> coeffs;
    std::vector<uint32_t> cur = v0;
    const uint64_t lim = (1ULL << 62);
    for (int step = 0; step <= D; ++step) {
        std::vector<uint64_t> row(cur.begin(), cur.end());
        std::vector<uint64_t> comb(step + 1, 0);
        comb[step] = 1;
        for (size_t r = 0; r < basis.size(); ++r) {
            int pc = piv_cols[r];
            uint32_t c = (uint32_t)(row[pc] % p);
            if (c) {
                uint64_t mul = p - c;
                for (int k = pc; k < D; ++k) {
                    row[k] += mul * basis[r][k];
                    if (row[k] >= lim) row[k] %= p;
                }
                for (size_t j = 0; j < coeffs[r].size(); ++j) {
                    comb[j] += mul * coeffs[r][j];
                    if (comb[j] >= lim) comb[j] %= p;
                }
            }
        }
        int pc = -1;
        for (int k = 0; k < D; ++k) {
            uint32_t v = (uint32_t)(row[k] % p);
            row[k] = v;
            if (v != 0 && pc < 0) pc = k;
        }
        if (pc < 0) {
            FPoly out(step + 1);
            for (int j = 0; j <= step; ++j) out[j] = (uint32_t)(comb[j] % p);
            return fpoly_trim(std::move(out));
        }
        uint32_t inv = mod_pow((uint32_t)row[pc], p - 2, p);
        std::vector<uint32_t> brow(D, 0);
        for (int k = pc; k < D; ++k) brow[k] = (uint32_t)((row[k] * inv) % p);
        std::vector<uint32_t> bcomb(step + 1);
        for (int j = 0; j <= step; ++j) bcomb[j] = (uint32_t)(((comb[j] % p) * inv) % p);
        basis.push_back(std::move(brow));
        piv_cols.push_back(pc);
        coeffs.push_back(std::move(bcomb));

        std::vector<uint32_t> nxt(D, 0);
        for (int i = 0; i < D; ++i) {
            const uint32_t* mi = &M[(size_t)i * D];
            uint64_t s = 0;
            for (int j = 0; j < D; ++j) {
                s += (uint64_t)mi[j] * cur[j];
                if (s >= lim) s %= p;
            }
            nxt[i] = (uint32_t)(s % p);
        }
        cur.swap(nxt);
    }
    return {};
}

static int berlekamp_num_factors(const FPoly& g, uint32_t p) {
    int m = (int)g.size() - 1;
    if (m <= 1) return m;
    FPoly xp = fpoly_powmod(FPoly{0, 1}, p, g, p);
    std::vector<std::vector<uint32_t>> QmI(m, std::vector<uint32_t>(m, 0));
    FPoly cur{1};
    for (int i = 0; i < m; ++i) {
        for (size_t j = 0; j < cur.size() && (int)j < m; ++j) QmI[i][j] = cur[j];
        QmI[i][i] = (QmI[i][i] >= 1) ? (QmI[i][i] - 1) : (p - 1);
        if (i + 1 < m) cur = fpoly_mod(fpoly_mul(cur, xp, p), g, p);
    }
    int rk = rref_basis(QmI, m, p);
    return m - rk;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int nvars, ngb;
    uint32_t p;
    if (!(std::cin >> nvars >> p >> ngb)) return 1;
    std::vector<Poly> G(ngb);
    for (int i = 0; i < ngb; ++i) {
        int nt; std::cin >> nt;
        G[i].resize(nt);
        for (int t = 0; t < nt; ++t) {
            Mon m{}; m.deg = 0;
            for (int v = 0; v < nvars; ++v) {
                int ev; std::cin >> ev;
                m.e[v] = (uint8_t)ev; m.deg += ev;
            }
            uint32_t c; std::cin >> c;
            G[i][t] = {m, c % p};
        }
        std::sort(G[i].begin(), G[i].end(), [&](const Term& a, const Term& b) {
            return mon_gt(a.m, b.m, nvars);
        });
    }

    // Build standard monomial basis B via BFS
    std::unordered_map<Mon, int, MonHash> bmap;
    std::vector<Mon> B;
    Mon zero{};
    bmap[zero] = 0;
    B.push_back(zero);
    size_t head = 0;
    while (head < B.size()) {
        Mon m = B[head++];
        for (int v = 0; v < nvars; ++v) {
            Mon nm = m;
            nm.e[v]++; nm.deg++;
            if (bmap.count(nm)) continue;
            bool div = false;
            for (const auto& g : G) {
                if (mon_divides(g[0].m, nm, nvars)) { div = true; break; }
            }
            if (!div) {
                bmap[nm] = (int)B.size();
                B.push_back(nm);
            }
        }
    }
    int D = (int)B.size();
    std::cout << "QUOT_DIM " << D << "\n";

    // Memoized normal form in B-coordinates
    std::unordered_map<Mon, std::vector<std::pair<int, uint32_t>>, MonHash> nf_cache;
    for (int i = 0; i < D; ++i) {
        nf_cache[B[i]] = {{i, 1}};
    }

    auto get_nf = [&](auto& self, const Mon& m) -> const std::vector<std::pair<int, uint32_t>>& {
        auto it = nf_cache.find(m);
        if (it != nf_cache.end()) return it->second;
        int gi = -1;
        for (int i = 0; i < ngb; ++i) {
            if (mon_divides(G[i][0].m, m, nvars)) { gi = i; break; }
        }
        if (gi < 0) {
            // Should not happen
            static const std::vector<std::pair<int, uint32_t>> empty;
            return empty;
        }
        Mon sm = mon_div(m, G[gi][0].m, nvars);
        // -sum_{k>=1} c_k * NF(sm * G[gi][k].m)
        std::vector<uint64_t> acc(D, 0);
        for (size_t k = 1; k < G[gi].size(); ++k) {
            Mon tm = mon_mul(sm, G[gi][k].m, nvars);
            uint64_t sub = p - G[gi][k].c;
            const auto& red = self(self, tm);
            for (auto [idx, val] : red) {
                acc[idx] += sub * val;
            }
        }
        std::vector<std::pair<int, uint32_t>> res;
        for (int idx = 0; idx < D; ++idx) {
            uint32_t v = (uint32_t)(acc[idx] % p);
            if (v) res.push_back({idx, v});
        }
        auto [ins_it, _] = nf_cache.emplace(m, std::move(res));
        return ins_it->second;
    };

    // Build Mx[v] where column j is NF(x_v * B[j]), i.e., Mx[v][i * D + j]
    std::vector<std::vector<uint32_t>> Mx(nvars, std::vector<uint32_t>((size_t)D * D, 0));
    for (int v = 0; v < nvars; ++v) {
        for (int j = 0; j < D; ++j) {
            Mon xm = B[j];
            xm.e[v]++; xm.deg++;
            const auto& nf = get_nf(get_nf, xm);
            for (auto [i, val] : nf) {
                Mx[v][(size_t)i * D + j] = val;
            }
        }
    }

    auto make_lin_mat = [&](const std::vector<uint32_t>& coeffs) {
        // coeffs[0] = const, coeffs[1..nvars] = linear
        std::vector<uint32_t> M((size_t)D * D, 0);
        for (int i = 0; i < D; ++i) M[(size_t)i * D + i] = coeffs[0] % p;
        for (int v = 0; v < nvars; ++v) {
            uint64_t cv = coeffs[v + 1] % p;
            if (!cv) continue;
            for (size_t idx = 0; idx < (size_t)D * D; ++idx) {
                M[idx] = (uint32_t)((M[idx] + cv * Mx[v][idx]) % p);
            }
        }
        return M;
    };

    int n_queries;
    std::cin >> n_queries;
    for (int qi = 0; qi < n_queries; ++qi) {
        std::string qname;
        int n_factors, power_k, do_ddf;
        std::cin >> qname >> n_factors >> power_k >> do_ddf;
        std::vector<uint32_t> Mh((size_t)D * D, 0);
        for (int i = 0; i < D; ++i) Mh[(size_t)i * D + i] = 1;
        for (int fi = 0; fi < n_factors; ++fi) {
            std::vector<uint32_t> cs(nvars + 1);
            for (int v = 0; v <= nvars; ++v) std::cin >> cs[v];
            auto ML = make_lin_mat(cs);
            Mh = mat_mul(Mh, ML, D, p);
        }
        std::vector<uint32_t> Mpow = Mh;
        for (int pk = 1; pk <= power_k; ++pk) {
            if (pk > 1) Mpow = mat_mul(Mpow, Mh, D, p);
            int rk = mat_rank(Mpow, D, p);
            std::cout << "RANK " << qname << " pow=" << pk << " rank=" << rk << "\n";
        }
        if (do_ddf) {
            std::vector<uint32_t> cs_rand(nvars + 1);
            for (int v = 0; v <= nvars; ++v) std::cin >> cs_rand[v];
            auto Mrand = make_lin_mat(cs_rand);
            std::mt19937_64 rng(12345 + qi);
            std::vector<uint32_t> rv(D), v0(D, 0);
            for (int i = 0; i < D; ++i) rv[i] = (uint32_t)(rng() % p);
            for (int i = 0; i < D; ++i) {
                uint64_t s = 0;
                for (int j = 0; j < D; ++j) s += (uint64_t)Mpow[(size_t)i * D + j] * rv[j];
                v0[i] = (uint32_t)(s % p);
            }
            FPoly f = minpoly_on_vec(Mrand, D, v0, p);
            int mp_deg = (int)f.size() - 1;
            FPoly fp(f.size() > 1 ? f.size() - 1 : 0);
            for (size_t i = 1; i < f.size(); ++i) fp[i - 1] = (uint32_t)(((uint64_t)i * f[i]) % p);
            fp = fpoly_trim(std::move(fp));
            FPoly rad = fpoly_gcd(f, fp, p);
            FPoly g = fpoly_div(f, rad, p);
            std::cout << "MINPOLY_DEG " << qname << " " << mp_deg << " SQF_DEG " << ((int)g.size() - 1) << "\n";
            int nfac = berlekamp_num_factors(g, p);
            std::cout << "BERLEKAMP_FACTORS " << qname << " " << nfac << "\n";
            if (do_ddf >= 2) {
                FPoly xp{0, 1};
                std::vector<std::pair<int, int>> ddf;
                int found_fac = 0;
                int dmax = (do_ddf == 2) ? 35 : 100000;
                for (int d = 1; d <= dmax && (int)g.size() - 1 >= 2 * d && found_fac + 1 < nfac; ++d) {
                    xp = fpoly_powmod(xp, p, g, p);
                    FPoly xpmx = xp;
                    if (xpmx.size() < 2) xpmx.resize(2, 0);
                    xpmx[1] = (xpmx[1] >= 1) ? (xpmx[1] - 1) : (p - 1);
                    FPoly h = fpoly_gcd(g, xpmx, p);
                    int hd = (int)h.size() - 1;
                    if (hd > 0) {
                        int cnt = hd / d;
                        ddf.push_back({d, cnt});
                        found_fac += cnt;
                        g = fpoly_div(std::move(g), h, p);
                        xp = fpoly_mod(std::move(xp), g, p);
                    }
                }
                if ((int)g.size() - 1 > 0) {
                    int rem_cnt = (nfac > found_fac) ? (nfac - found_fac) : 1;
                    ddf.push_back({(int)g.size() - 1, rem_cnt});
                }
                std::cout << "DDF " << qname;
                for (auto [d, cnt] : ddf) std::cout << " " << d << ":" << cnt;
                std::cout << "\n";
            }
        }
    }
    return 0;
}
