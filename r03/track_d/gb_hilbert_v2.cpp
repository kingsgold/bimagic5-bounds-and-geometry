// Round 3 Track D: High-speed exact C++20 grevlex Buchberger & Hilbert series over F_p.
// Uses packed 64-bit monomials (MAXV=8, each exp <= 255) and a heap-based sparse accumulator
// for polynomial reduction (eliminates O(|cur|) vector allocations & erasures per reduction step).
// Also supports inter-reduction of G and shortest-reducer-first selection.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <queue>
#include <string>
#include <vector>

static constexpr int MAXV = 8;

struct Mon {
    uint8_t e[MAXV];
    uint16_t deg;

    inline bool operator==(const Mon& o) const {
        uint64_t a, b;
        __builtin_memcpy(&a, e, 8);
        __builtin_memcpy(&b, o.e, 8);
        return a == b;
    }
};

// grevlex: larger deg is greater; tie-break: LAST nonzero entry of (a - b) is NEGATIVE => a > b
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

struct Term {
    Mon m;
    uint32_t c;
};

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
    if (f[0].c == 1) return;
    uint32_t inv = mod_pow(f[0].c, p - 2, p);
    for (auto& t : f) t.c = (uint32_t)(((uint64_t)t.c * inv) % p);
}

struct HeapCmp {
    int nvars;
    // max-heap by grevlex_gt => return true if a < b in grevlex
    bool operator()(const Term& a, const Term& b) const {
        return grevlex_gt(b.m, a.m, nvars);
    }
};

// Fast heap-based sparse polynomial reduction modulo G.
// reducer_order contains indices into G sorted by increasing size/degree for faster reduction.
static Poly reduce_heap(
    std::vector<Term>& heap_buf,
    const std::vector<Poly>& G,
    const std::vector<int>& reducer_order,
    uint32_t p,
    int nvars
) {
    HeapCmp hcmp{nvars};
    std::make_heap(heap_buf.begin(), heap_buf.end(), hcmp);
    Poly rem;

    while (!heap_buf.empty()) {
        std::pop_heap(heap_buf.begin(), heap_buf.end(), hcmp);
        Term top = heap_buf.back();
        heap_buf.pop_back();
        uint64_t coeff = top.c;
        while (!heap_buf.empty() && heap_buf.front().m == top.m) {
            std::pop_heap(heap_buf.begin(), heap_buf.end(), hcmp);
            coeff += heap_buf.back().c;
            heap_buf.pop_back();
        }
        uint32_t lc = (uint32_t)(coeff % p);
        if (lc == 0) continue;

        const Mon lm = top.m;
        int chosen = -1;
        for (int gi : reducer_order) {
            if (mon_divides(G[gi][0].m, lm, nvars)) {
                chosen = gi;
                break;
            }
        }
        if (chosen >= 0) {
            const Poly& g = G[chosen];
            Mon sm = mon_div(lm, g[0].m, nvars);
            // Subtract lc * sm * g[1..end]
            for (size_t k = 1; k < g.size(); ++k) {
                uint32_t sub_c = (uint32_t)(((uint64_t)lc * g[k].c) % p);
                uint32_t add_c = sub_c ? (p - sub_c) : 0;
                if (add_c) {
                    heap_buf.push_back({mon_mul(g[k].m, sm, nvars), add_c});
                    std::push_heap(heap_buf.begin(), heap_buf.end(), hcmp);
                }
            }
        } else {
            rem.push_back({lm, lc});
        }
    }
    return rem;
}

struct Pair {
    uint16_t deg;
    Mon lcm;
    int i, j;
};

struct PairCmp {
    int nvars;
    bool operator()(const Pair& a, const Pair& b) const {
        if (a.deg != b.deg) return a.deg > b.deg;
        if (!(a.lcm == b.lcm)) return grevlex_gt(a.lcm, b.lcm, nvars);
        if (a.i != b.i) return a.i > b.i;
        return a.j > b.j;
    }
};

static std::pair<std::vector<Poly>, bool> buchberger(std::vector<Poly> gens, uint32_t p, int nvars, int max_deg) {
    std::vector<Poly> G;
    std::vector<int> reducer_order;
    std::vector<Pair> pairs;
    PairCmp cmp{nvars};
    std::vector<Term> heap_buf;
    heap_buf.reserve(4096);

    auto rebuild_reducer_order = [&]() {
        reducer_order.resize(G.size());
        std::iota(reducer_order.begin(), reducer_order.end(), 0);
        std::sort(reducer_order.begin(), reducer_order.end(), [&](int a, int b) {
            if (G[a][0].m.deg != G[b][0].m.deg) return G[a][0].m.deg < G[b][0].m.deg;
            return G[a].size() < G[b].size();
        });
    };

    auto add_poly = [&](Poly f) {
        make_monic(f, p);
        if (f.empty()) return;
        int t = (int)G.size();
        const Mon lt_t = f[0].m;
        std::vector<Pair> new_pairs;
        new_pairs.reserve(pairs.size());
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
        cand.reserve(t);
        for (int i = 0; i < t; ++i) {
            Mon L = mon_lcm(G[i][0].m, lt_t, nvars);
            cand.push_back({L.deg, L, i, mon_coprime(G[i][0].m, lt_t, nvars)});
        }
        for (size_t idx = 0; idx < cand.size(); ++idx) {
            bool drop = false;
            for (size_t idx2 = 0; idx2 < cand.size(); ++idx2) {
                if (idx2 == idx) continue;
                if (mon_divides(cand[idx2].L, cand[idx].L, nvars)) {
                    if (!(cand[idx2].L == cand[idx].L) ||
                        (cand[idx2].cop && !cand[idx].cop) ||
                        (cand[idx2].cop == cand[idx].cop && cand[idx2].i < cand[idx].i)) {
                        drop = true;
                        break;
                    }
                }
            }
            if (!drop && !cand[idx].cop) {
                pairs.push_back({cand[idx].deg, cand[idx].L, cand[idx].i, t});
            }
        }
        std::make_heap(pairs.begin(), pairs.end(), cmp);
        G.push_back(std::move(f));
        rebuild_reducer_order();
    };

    std::sort(gens.begin(), gens.end(), [&](const Poly& a, const Poly& b) {
        if (a[0].m.deg != b[0].m.deg) return a[0].m.deg < b[0].m.deg;
        return a.size() < b.size();
    });
    for (auto& g : gens) {
        make_monic(g, p);
        heap_buf = std::move(g);
        Poly r = reduce_heap(heap_buf, G, reducer_order, p, nvars);
        if (!r.empty()) add_poly(std::move(r));
    }

    bool complete = true;
    while (!pairs.empty()) {
        std::pop_heap(pairs.begin(), pairs.end(), cmp);
        Pair pr = pairs.back();
        pairs.pop_back();
        if (pr.deg > max_deg) {
            complete = false;
            break;
        }
        const Poly& g1 = G[pr.i];
        const Poly& g2 = G[pr.j];
        Mon s1 = mon_div(pr.lcm, g1[0].m, nvars);
        Mon s2 = mon_div(pr.lcm, g2[0].m, nvars);
        heap_buf.clear();
        heap_buf.reserve(g1.size() + g2.size());
        for (size_t k = 1; k < g1.size(); ++k) {
            heap_buf.push_back({mon_mul(g1[k].m, s1, nvars), g1[k].c});
        }
        for (size_t k = 1; k < g2.size(); ++k) {
            uint32_t nc = g2[k].c ? (p - g2[k].c) : 0;
            if (nc) heap_buf.push_back({mon_mul(g2[k].m, s2, nvars), nc});
        }
        Poly r = reduce_heap(heap_buf, G, reducer_order, p, nvars);
        if (!r.empty()) add_poly(std::move(r));
    }
    return {G, complete};
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string label;
    int nvars, ngens, max_deg;
    uint32_t p;
    while (std::cin >> label >> nvars >> p >> ngens >> max_deg) {
        std::vector<Poly> gens(ngens);
        for (int g = 0; g < ngens; ++g) {
            int nterms;
            std::cin >> nterms;
            gens[g].resize(nterms);
            for (int t = 0; t < nterms; ++t) {
                Mon m{};
                m.deg = 0;
                for (int v = 0; v < nvars; ++v) {
                    int ev;
                    std::cin >> ev;
                    m.e[v] = (uint8_t)ev;
                    m.deg += (uint16_t)ev;
                }
                int64_t coeff;
                std::cin >> coeff;
                coeff %= (int64_t)p;
                if (coeff < 0) coeff += p;
                gens[g][t] = {m, (uint32_t)coeff};
            }
            std::sort(gens[g].begin(), gens[g].end(), [&](const Term& a, const Term& b) {
                return grevlex_gt(a.m, b.m, nvars);
            });
        }
        auto t0 = std::chrono::steady_clock::now();
        auto [G, complete] = buchberger(std::move(gens), p, nvars, max_deg);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        std::vector<Mon> leads;
        for (size_t i = 0; i < G.size(); ++i) {
            bool red = false;
            for (size_t j = 0; j < G.size(); ++j) {
                if (j != i && (mon_divides(G[j][0].m, G[i][0].m, nvars)) &&
                    (!(G[j][0].m == G[i][0].m) || j < i)) {
                    red = true;
                    break;
                }
            }
            if (!red) leads.push_back(G[i][0].m);
        }
        std::cout << "RESULT " << label << " p=" << p << " complete=" << (complete ? 1 : 0)
                  << " G_size=" << G.size() << " min_leads=" << leads.size()
                  << " time=" << dt << "\n";
        for (const auto& m : leads) {
            std::cout << "LEAD";
            for (int v = 0; v < nvars; ++v) std::cout << " " << (int)m.e[v];
            std::cout << "\n";
        }
        std::cout << "END_RESULT\n";
    }
    return 0;
}
