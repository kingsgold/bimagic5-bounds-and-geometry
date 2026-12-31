// Round 2 Track D: Exact C++20 affine grevlex Groebner basis + standard monomials + Krylov minimal polynomial
// for generic hyperplane sections of 1D projective curves (inv_5_minus, V_skew, inv_4_minus).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>

static constexpr int MAXV = 8;

struct Mon {
    uint8_t e[MAXV];
    uint16_t deg;
    bool operator==(const Mon& o) const {
        for (int i = 0; i < MAXV; ++i) if (e[i] != o.e[i]) return false;
        return true;
    }
    bool operator<(const Mon& o) const {
        if (deg != o.deg) return deg < o.deg;
        for (int i = 0; i < MAXV; ++i) if (e[i] != o.e[i]) return e[i] < o.e[i];
        return false;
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

static inline Mon mon_lcm(const Mon& a, const Mon& b, int nvars) {
    Mon r{};
    uint16_t d = 0;
    for (int i = 0; i < nvars; ++i) {
        r.e[i] = std::max(a.e[i], b.e[i]);
        d += r.e[i];
    }
    r.deg = d;
    return r;
}

static inline bool mon_coprime(const Mon& a, const Mon& b, int nvars) {
    for (int i = 0; i < nvars; ++i) if (a.e[i] && b.e[i]) return false;
    return true;
}

struct Term { Mon m; uint32_t c; };
using Poly = std::vector<Term>;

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

static void make_monic(Poly& f, uint32_t p) {
    if (f.empty()) return;
    uint32_t inv = mod_pow(f[0].c, p - 2, p);
    for (auto& t : f) t.c = (uint32_t)(((uint64_t)t.c * inv) % p);
}

static Poly sub_scaled_mon(const Poly& a, const Poly& b, const Mon& ms, uint32_t cs, uint32_t p, int nvars) {
    Poly res;
    res.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        Mon mb = mon_mul(b[j].m, ms, nvars);
        if (a[i].m == mb) {
            uint64_t cb = ((uint64_t)b[j].c * cs) % p;
            uint32_t nc = (a[i].c >= cb) ? (uint32_t)(a[i].c - cb) : (uint32_t)(a[i].c + p - cb);
            if (nc) res.push_back({mb, nc});
            ++i; ++j;
        } else if (grevlex_gt(a[i].m, mb, nvars)) {
            res.push_back(a[i++]);
        } else {
            uint32_t cb = (uint32_t)(((uint64_t)b[j].c * cs) % p);
            uint32_t nc = cb ? (p - cb) : 0;
            if (nc) res.push_back({mb, nc});
            ++j;
        }
    }
    while (i < a.size()) res.push_back(a[i++]);
    while (j < b.size()) {
        Mon mb = mon_mul(b[j].m, ms, nvars);
        uint32_t cb = (uint32_t)(((uint64_t)b[j].c * cs) % p);
        uint32_t nc = cb ? (p - cb) : 0;
        if (nc) res.push_back({mb, nc});
        ++j;
    }
    return res;
}

static Poly reduce_poly(Poly cur, const std::vector<Poly>& G, uint32_t p, int nvars) {
    Poly rem;
    while (!cur.empty()) {
        const Mon lm = cur[0].m;
        const uint32_t lc = cur[0].c;
        bool reduced = false;
        for (const auto& g : G) {
            if (mon_divides(g[0].m, lm, nvars)) {
                cur = sub_scaled_mon(cur, g, mon_div(lm, g[0].m, nvars), lc, p, nvars);
                reduced = true;
                break;
            }
        }
        if (!reduced) {
            rem.push_back({lm, lc});
            cur.erase(cur.begin());
        }
    }
    return rem;
}

struct Pair { uint16_t deg; Mon lcm; int i, j; };
struct PairCmp {
    int nvars;
    bool operator()(const Pair& a, const Pair& b) const {
        if (a.deg != b.deg) return a.deg > b.deg;
        if (!(a.lcm == b.lcm)) return grevlex_gt(a.lcm, b.lcm, nvars);
        if (a.i != b.i) return a.i > b.i;
        return a.j > b.j;
    }
};

static std::vector<Poly> buchberger_affine(std::vector<Poly> gens, uint32_t p, int nvars) {
    std::vector<Poly> G;
    std::vector<Pair> pairs;
    PairCmp cmp{nvars};

    auto add_poly = [&](Poly f) {
        make_monic(f, p);
        if (f.empty()) return;
        int t = (int)G.size();
        const Mon lt_t = f[0].m;
        std::vector<Pair> new_pairs;
        for (const auto& pr : pairs) {
            if (mon_divides(lt_t, pr.lcm, nvars)) {
                Mon Li = mon_lcm(G[pr.i][0].m, lt_t, nvars);
                Mon Lj = mon_lcm(G[pr.j][0].m, lt_t, nvars);
                if (!(Li == pr.lcm) && !(Lj == pr.lcm)) continue;
            }
            new_pairs.push_back(pr);
        }
        pairs.swap(new_pairs);
        struct Cand { uint16_t deg; Mon L; int i; bool cop; };
        std::vector<Cand> cand;
        for (int i = 0; i < t; ++i) {
            Mon L = mon_lcm(G[i][0].m, lt_t, nvars);
            cand.push_back({L.deg, L, i, mon_coprime(G[i][0].m, lt_t, nvars)});
        }
        for (size_t idx = 0; idx < cand.size(); ++idx) {
            bool drop = false;
            for (size_t idx2 = 0; idx2 < cand.size(); ++idx2) {
                if (idx2 != idx && mon_divides(cand[idx2].L, cand[idx].L, nvars)) {
                    if (!(cand[idx2].L == cand[idx].L) ||
                        (cand[idx2].cop && !cand[idx].cop) ||
                        (cand[idx2].cop == cand[idx].cop && cand[idx2].i < cand[idx].i)) {
                        drop = true; break;
                    }
                }
            }
            if (!drop && !cand[idx].cop) pairs.push_back({cand[idx].deg, cand[idx].L, cand[idx].i, t});
        }
        std::make_heap(pairs.begin(), pairs.end(), cmp);
        G.push_back(std::move(f));
    };

    for (auto& g : gens) {
        make_monic(g, p);
        Poly r = reduce_poly(std::move(g), G, p, nvars);
        if (!r.empty()) add_poly(std::move(r));
    }
    while (!pairs.empty()) {
        std::pop_heap(pairs.begin(), pairs.end(), cmp);
        Pair pr = pairs.back();
        pairs.pop_back();
        const Poly& g1 = G[pr.i];
        const Poly& g2 = G[pr.j];
        Mon s1 = mon_div(pr.lcm, g1[0].m, nvars);
        Mon s2 = mon_div(pr.lcm, g2[0].m, nvars);
        Poly tail1;
        for (size_t k = 1; k < g1.size(); ++k) tail1.push_back({mon_mul(g1[k].m, s1, nvars), g1[k].c});
        Poly tail2(g2.begin() + 1, g2.end());
        Poly sp = sub_scaled_mon(tail1, tail2, s2, 1, p, nvars);
        Poly r = reduce_poly(std::move(sp), G, p, nvars);
        if (!r.empty()) add_poly(std::move(r));
    }
    // Minimalize and inter-reduce
    std::vector<Poly> minimal;
    for (size_t i = 0; i < G.size(); ++i) {
        bool red = false;
        for (size_t j = 0; j < G.size(); ++j) {
            if (j != i && mon_divides(G[j][0].m, G[i][0].m, nvars)) { red = true; break; }
        }
        if (!red) minimal.push_back(G[i]);
    }
    std::vector<Poly> reduced;
    for (size_t i = 0; i < minimal.size(); ++i) {
        std::vector<Poly> others;
        for (size_t j = 0; j < minimal.size(); ++j) if (j != i) others.push_back(minimal[j]);
        Poly r = reduce_poly(minimal[i], others, p, nvars);
        make_monic(r, p);
        reduced.push_back(std::move(r));
    }
    return reduced;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string label;
    int nvars, ngens;
    uint32_t p;
    while (std::cin >> label >> nvars >> p >> ngens) {
        std::vector<uint32_t> L_coeff(nvars);
        for (int v = 0; v < nvars; ++v) std::cin >> L_coeff[v];
        std::vector<Poly> gens(ngens);
        for (int g = 0; g < ngens; ++g) {
            int nterms;
            std::cin >> nterms;
            gens[g].resize(nterms);
            for (int t = 0; t < nterms; ++t) {
                Mon m{}; m.deg = 0;
                for (int v = 0; v < nvars; ++v) {
                    int ev; std::cin >> ev;
                    m.e[v] = (uint8_t)ev;
                    m.deg += (uint16_t)ev;
                }
                int64_t c; std::cin >> c;
                c %= (int64_t)p; if (c < 0) c += p;
                gens[g][t] = {m, (uint32_t)c};
            }
            std::sort(gens[g].begin(), gens[g].end(), [&](const Term& a, const Term& b) {
                return grevlex_gt(a.m, b.m, nvars);
            });
        }

        auto G = buchberger_affine(std::move(gens), p, nvars);
        // Compute standard monomials via BFS
        std::vector<Mon> basis;
        std::map<Mon, int> mon2idx;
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
            if (basis.size() > 500) break;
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
        // Re-index basis cleanly
        mon2idx.clear();
        for (int i = 0; i < D; ++i) mon2idx[basis[i]] = i;

        // Build matrix M_L (D x D)
        std::vector<std::vector<uint32_t>> M(D, std::vector<uint32_t>(D, 0));
        for (int j = 0; j < D; ++j) {
            Poly prod;
            for (int v = 0; v < nvars; ++v) {
                if (L_coeff[v] == 0) continue;
                Mon mv = basis[j]; mv.e[v]++; mv.deg++;
                prod.push_back({mv, L_coeff[v]});
            }
            std::sort(prod.begin(), prod.end(), [&](const Term& a, const Term& b) {
                return grevlex_gt(a.m, b.m, nvars);
            });
            Poly red = reduce_poly(std::move(prod), G, p, nvars);
            for (const auto& t : red) {
                int i = mon2idx[t.m];
                M[i][j] = (M[i][j] + t.c) % p;
            }
        }

        // Compute Krylov sequence v, Mv, ..., M^D v for v = e_0 = 1 (or deterministic pseudo-random vector)
        std::vector<std::vector<uint32_t>> krylov(D + 1, std::vector<uint32_t>(D, 0));
        for (int i = 0; i < D; ++i) krylov[0][i] = (uint32_t)((1234567ULL * (i + 1) + 891011ULL) % p);
        for (int k = 1; k <= D; ++k) {
            for (int i = 0; i < D; ++i) {
                uint64_t sum = 0;
                for (int j = 0; j < D; ++j) sum = (sum + (uint64_t)M[i][j] * krylov[k - 1][j]) % p;
                krylov[k][i] = (uint32_t)sum;
            }
        }

        // Solve linear dependency among krylov[0..k] via incremental Gaussian elimination
        std::vector<std::vector<uint32_t>> basis_vecs;
        std::vector<std::vector<uint32_t>> coeffs_in_k;
        std::vector<int> piv_col;
        std::vector<uint32_t> minpoly;
        for (int k = 0; k <= D; ++k) {
            std::vector<uint32_t> vec = krylov[k];
            std::vector<uint32_t> comb(D + 1, 0);
            comb[k] = 1;
            for (size_t b = 0; b < basis_vecs.size(); ++b) {
                int pc = piv_col[b];
                if (vec[pc] != 0) {
                    uint32_t f = vec[pc];
                    for (int i = 0; i < D; ++i) {
                        uint64_t sub = ((uint64_t)f * basis_vecs[b][i]) % p;
                        vec[i] = (vec[i] >= sub) ? (uint32_t)(vec[i] - sub) : (uint32_t)(vec[i] + p - sub);
                    }
                    for (int i = 0; i <= k; ++i) {
                        uint64_t sub = ((uint64_t)f * coeffs_in_k[b][i]) % p;
                        comb[i] = (comb[i] >= sub) ? (uint32_t)(comb[i] - sub) : (uint32_t)(comb[i] + p - sub);
                    }
                }
            }
            int pc = -1;
            for (int i = 0; i < D; ++i) if (vec[i] != 0) { pc = i; break; }
            if (pc == -1) {
                minpoly.assign(comb.begin(), comb.begin() + k + 1);
                break;
            }
            uint32_t inv = mod_pow(vec[pc], p - 2, p);
            for (int i = 0; i < D; ++i) vec[i] = (uint32_t)(((uint64_t)vec[i] * inv) % p);
            for (int i = 0; i <= k; ++i) comb[i] = (uint32_t)(((uint64_t)comb[i] * inv) % p);
            basis_vecs.push_back(std::move(vec));
            coeffs_in_k.push_back(std::move(comb));
            piv_col.push_back(pc);
        }

        std::cout << "FGLM " << label << " p=" << p << " quot_dim=" << D
                  << " minpoly_deg=" << ((int)minpoly.size() - 1) << "\n";
        std::cout << "POLY";
        for (uint32_t c : minpoly) std::cout << " " << c;
        std::cout << "\n";
    }
    return 0;
}
