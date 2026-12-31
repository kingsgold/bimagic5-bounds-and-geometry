// Round 3 Track D: Exact C++20 Faugere F4 Groebner basis solver over F_p (MAXV=8).
// Supports standard grevlex (elim_vars=0) and block-grevlex elimination (elim_vars > 0).
// Uses Gebauer-Moeller pair selection + degree-batch symbolic preprocessing + dense-accumulator sparse RREF.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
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

struct MonHash {
    size_t operator()(const Mon& m) const noexcept {
        uint64_t a;
        __builtin_memcpy(&a, m.e, 8);
        a ^= a >> 33;
        a *= 0xff51afd7ed558ccdULL;
        a ^= a >> 33;
        a *= 0xc4ceb9fe1a85ec53ULL;
        a ^= a >> 33;
        return (size_t)a;
    }
};

// Block-grevlex: block 0 is vars [0 .. elim_vars-1], block 1 is vars [elim_vars .. nvars-1].
// If elim_vars == 0, pure grevlex on [0 .. nvars-1].
static inline bool mon_gt(const Mon& a, const Mon& b, int nvars, int elim_vars) {
    if (elim_vars > 0) {
        uint16_t da = 0, db = 0;
        for (int i = 0; i < elim_vars; ++i) { da += a.e[i]; db += b.e[i]; }
        if (da != db) return da > db;
        for (int i = elim_vars - 1; i >= 0; --i) {
            if (a.e[i] != b.e[i]) return a.e[i] < b.e[i];
        }
        uint16_t da2 = a.deg - da, db2 = b.deg - db;
        if (da2 != db2) return da2 > db2;
        for (int i = nvars - 1; i >= elim_vars; --i) {
            if (a.e[i] != b.e[i]) return a.e[i] < b.e[i];
        }
        return false;
    }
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

struct Pair {
    uint16_t deg;
    Mon lcm;
    int i, j;
};

struct PairCmp {
    int nvars, elim_vars;
    bool operator()(const Pair& a, const Pair& b) const {
        if (a.deg != b.deg) return a.deg > b.deg;
        if (!(a.lcm == b.lcm)) return mon_gt(a.lcm, b.lcm, nvars, elim_vars);
        if (a.i != b.i) return a.i > b.i;
        return a.j > b.j;
    }
};

struct SparseRow {
    std::vector<std::pair<int, uint32_t>> terms; // sorted by col ascending (0 = largest mon)
};

static std::pair<std::vector<Poly>, bool> f4_gb(
    std::vector<Poly> gens, uint32_t p, int nvars, int elim_vars, int max_deg
) {
    std::vector<Poly> G;
    std::vector<int> reducer_order;
    std::vector<Pair> pairs;
    PairCmp pcmp{nvars, elim_vars};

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
        std::make_heap(pairs.begin(), pairs.end(), pcmp);
        G.push_back(std::move(f));
        rebuild_reducer_order();
    };

    // Sort input generators by lead deg/size
    std::sort(gens.begin(), gens.end(), [&](const Poly& a, const Poly& b) {
        if (a[0].m.deg != b[0].m.deg) return a[0].m.deg < b[0].m.deg;
        return a.size() < b.size();
    });

    // Helper: run F4 reduction on a batch of shifted polynomials (already expanded into Poly)
    auto f4_reduce_batch = [&](std::vector<Poly>& batch) {
        if (batch.empty()) return;

        std::unordered_map<Mon, int, MonHash> mon_to_id;
        std::vector<Mon> id_to_mon;
        std::vector<uint8_t> processed;
        std::vector<std::vector<std::pair<int, uint32_t>>> raw_rows;
        std::vector<uint8_t> is_reducer_row;

        auto get_mon_id = [&](const Mon& m) -> int {
            auto it = mon_to_id.find(m);
            if (it != mon_to_id.end()) return it->second;
            int id = (int)id_to_mon.size();
            mon_to_id.emplace(m, id);
            id_to_mon.push_back(m);
            processed.push_back(0);
            return id;
        };

        for (const auto& f : batch) {
            std::vector<std::pair<int, uint32_t>> r;
            r.reserve(f.size());
            for (const auto& t : f) r.push_back({get_mon_id(t.m), t.c});
            raw_rows.push_back(std::move(r));
            is_reducer_row.push_back(0);
        }

        // Symbolic preprocessing: expand monomials divisible by lt(G)
        size_t cursor = 0;
        while (cursor < id_to_mon.size()) {
            size_t end_cur = id_to_mon.size();
            for (; cursor < end_cur; ++cursor) {
                if (processed[cursor]) continue;
                processed[cursor] = 1;
                const Mon m = id_to_mon[cursor];
                for (int gi : reducer_order) {
                    if (mon_divides(G[gi][0].m, m, nvars)) {
                        Mon sm = mon_div(m, G[gi][0].m, nvars);
                        std::vector<std::pair<int, uint32_t>> r;
                        r.reserve(G[gi].size());
                        for (const auto& t : G[gi]) {
                            r.push_back({get_mon_id(mon_mul(t.m, sm, nvars)), t.c});
                        }
                        raw_rows.push_back(std::move(r));
                        is_reducer_row.push_back(1);
                        break;
                    }
                }
            }
        }

        // Sort monomials descending by mon_gt => col 0 is largest monomial
        int ncols = (int)id_to_mon.size();
        std::vector<int> col_order(ncols);
        std::iota(col_order.begin(), col_order.end(), 0);
        std::sort(col_order.begin(), col_order.end(), [&](int a, int b) {
            return mon_gt(id_to_mon[a], id_to_mon[b], nvars, elim_vars);
        });
        std::vector<int> id_to_col(ncols);
        for (int c = 0; c < ncols; ++c) id_to_col[col_order[c]] = c;

        // Remap rows to sorted col indices
        std::vector<SparseRow> reducers;
        std::vector<SparseRow> targets;
        for (size_t ri = 0; ri < raw_rows.size(); ++ri) {
            SparseRow sr;
            sr.terms.reserve(raw_rows[ri].size());
            for (auto [mid, coeff] : raw_rows[ri]) {
                sr.terms.push_back({id_to_col[mid], coeff});
            }
            std::sort(sr.terms.begin(), sr.terms.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            if (is_reducer_row[ri]) reducers.push_back(std::move(sr));
            else targets.push_back(std::move(sr));
        }

        // Pivot table: piv_row[col] -> index in reduced_rows (-1 if none)
        std::vector<SparseRow> piv_storage;
        std::vector<int> piv_idx(ncols, -1);

        // Register all symbolic reducer rows (their leading columns are guaranteed distinct!)
        for (auto& r : reducers) {
            int pcol = r.terms[0].first;
            if (piv_idx[pcol] == -1) {
                piv_idx[pcol] = (int)piv_storage.size();
                piv_storage.push_back(std::move(r));
            } else {
                // Should not happen if reducer selection is unique per monomial, but handle safely
                targets.push_back(std::move(r));
            }
        }

        // Dense accumulator for fast sparse row reduction mod p
        std::vector<uint64_t> acc(ncols, 0);
        std::vector<int> nonzero_cols;
        std::vector<int> new_piv_cols;

        // Sort targets by increasing lead col (or largest lead col first? Doesn't matter, smallest lead col first is standard)
        for (auto& tr : targets) {
            if (tr.terms.empty()) continue;
            nonzero_cols.clear();
            for (auto [col, coeff] : tr.terms) {
                if (acc[col] == 0) nonzero_cols.push_back(col);
                acc[col] += coeff;
            }
            int cur_col_scan = tr.terms[0].first;
            // Maintain a min-heap of active columns in nonzero_cols, or scan if small?
            // Actually, min-heap over active columns in `acc` is O(nnz log nnz) even for 100k columns!
            std::make_heap(nonzero_cols.begin(), nonzero_cols.end(), std::greater<int>());

            SparseRow out;
            while (!nonzero_cols.empty()) {
                std::pop_heap(nonzero_cols.begin(), nonzero_cols.end(), std::greater<int>());
                int col = nonzero_cols.back();
                nonzero_cols.pop_back();
                // Deduplicate in case pushed twice
                while (!nonzero_cols.empty() && nonzero_cols.front() == col) {
                    std::pop_heap(nonzero_cols.begin(), nonzero_cols.end(), std::greater<int>());
                    nonzero_cols.pop_back();
                }
                uint32_t c = (uint32_t)(acc[col] % p);
                acc[col] = 0;
                if (c == 0) continue;

                int pidx = piv_idx[col];
                if (pidx >= 0) {
                    const SparseRow& pr = piv_storage[pidx];
                    // pr is monic at col; subtract c * pr[1:]
                    for (size_t k = 1; k < pr.terms.size(); ++k) {
                        int ncol = pr.terms[k].first;
                        uint32_t sub = (uint32_t)(((uint64_t)c * pr.terms[k].second) % p);
                        if (sub) {
                            uint32_t add = p - sub;
                            if (acc[ncol] == 0) {
                                nonzero_cols.push_back(ncol);
                                std::push_heap(nonzero_cols.begin(), nonzero_cols.end(), std::greater<int>());
                            }
                            acc[ncol] += add;
                        }
                    }
                } else {
                    out.terms.push_back({col, c});
                }
            }

            if (!out.terms.empty()) {
                // Make monic
                uint32_t lc = out.terms[0].second;
                if (lc != 1) {
                    uint32_t inv = mod_pow(lc, p - 2, p);
                    for (auto& t : out.terms) t.second = (uint32_t)(((uint64_t)t.second * inv) % p);
                }
                int pcol = out.terms[0].first;
                piv_idx[pcol] = (int)piv_storage.size();
                piv_storage.push_back(std::move(out));
                new_piv_cols.push_back(pcol);
            }
        }

        // Convert newly discovered pivot rows into Polys and add to G
        // Add in increasing order of lead monomial (largest col first, smallest mon first)
        std::sort(new_piv_cols.begin(), new_piv_cols.end(), std::greater<int>());
        for (int pcol : new_piv_cols) {
            const SparseRow& sr = piv_storage[piv_idx[pcol]];
            Poly np;
            np.reserve(sr.terms.size());
            for (auto [col, coeff] : sr.terms) {
                np.push_back({id_to_mon[col_order[col]], coeff});
            }
            add_poly(std::move(np));
        }
    };

    // Reduce input generators incrementally (or in one batch if homogeneous)
    for (auto& g : gens) {
        make_monic(g, p);
        std::vector<Poly> b;
        b.push_back(std::move(g));
        f4_reduce_batch(b);
    }

    bool complete = true;
    while (!pairs.empty()) {
        uint16_t cur_deg = pairs.front().deg;
        if (cur_deg > max_deg) {
            complete = false;
            break;
        }
        std::vector<Poly> batch;
        while (!pairs.empty() && pairs.front().deg == cur_deg) {
            std::pop_heap(pairs.begin(), pairs.end(), pcmp);
            Pair pr = pairs.back();
            pairs.pop_back();
            const Poly& g1 = G[pr.i];
            const Poly& g2 = G[pr.j];
            Mon s1 = mon_div(pr.lcm, g1[0].m, nvars);
            Mon s2 = mon_div(pr.lcm, g2[0].m, nvars);
            Poly sp;
            sp.reserve(g1.size() + g2.size());
            // Form s1*g1[1:] - s2*g2[1:] (leading terms cancel since monic)
            size_t i1 = 1, i2 = 1;
            while (i1 < g1.size() && i2 < g2.size()) {
                Mon m1 = mon_mul(g1[i1].m, s1, nvars);
                Mon m2 = mon_mul(g2[i2].m, s2, nvars);
                if (m1 == m2) {
                    uint32_t c = (g1[i1].c >= g2[i2].c) ? (g1[i1].c - g2[i2].c) : (g1[i1].c + p - g2[i2].c);
                    if (c) sp.push_back({m1, c});
                    ++i1; ++i2;
                } else if (mon_gt(m1, m2, nvars, elim_vars)) {
                    sp.push_back({m1, g1[i1].c});
                    ++i1;
                } else {
                    uint32_t c = g2[i2].c ? (p - g2[i2].c) : 0;
                    if (c) sp.push_back({m2, c});
                    ++i2;
                }
            }
            while (i1 < g1.size()) {
                sp.push_back({mon_mul(g1[i1].m, s1, nvars), g1[i1].c});
                ++i1;
            }
            while (i2 < g2.size()) {
                uint32_t c = g2[i2].c ? (p - g2[i2].c) : 0;
                if (c) sp.push_back({mon_mul(g2[i2].m, s2, nvars), c});
                ++i2;
            }
            if (!sp.empty()) batch.push_back(std::move(sp));
        }
        f4_reduce_batch(batch);
    }
    return {G, complete};
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string label;
    int nvars, ngens, max_deg;
    uint32_t p;
    // Note: if label contains "@E<k>", elim_vars = k (e.g. "W_sat@E1")
    while (std::cin >> label >> nvars >> p >> ngens >> max_deg) {
        int elim_vars = 0;
        auto pos = label.find("@E");
        if (pos != std::string::npos) {
            elim_vars = std::atoi(label.c_str() + pos + 2);
        }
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
                return mon_gt(a.m, b.m, nvars, elim_vars);
            });
        }
        auto t0 = std::chrono::steady_clock::now();
        auto [G, complete] = f4_gb(std::move(gens), p, nvars, elim_vars, max_deg);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        std::vector<Mon> leads;
        for (size_t i = 0; i < G.size(); ++i) {
            if (elim_vars > 0) {
                bool has_elim = false;
                for (int v = 0; v < elim_vars; ++v) if (G[i][0].m.e[v] > 0) has_elim = true;
                if (has_elim) continue;
            }
            bool red = false;
            for (size_t j = 0; j < G.size(); ++j) {
                if (j == i) continue;
                if (elim_vars > 0) {
                    bool j_elim = false;
                    for (int v = 0; v < elim_vars; ++v) if (G[j][0].m.e[v] > 0) j_elim = true;
                    if (j_elim) continue;
                }
                if (mon_divides(G[j][0].m, G[i][0].m, nvars) &&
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
            for (int v = elim_vars; v < nvars; ++v) std::cout << " " << (int)m.e[v];
            std::cout << "\n";
        }
        if (label.rfind("DUMP_", 0) == 0) {
            for (size_t i = 0; i < G.size(); ++i) {
                if (elim_vars > 0) {
                    bool has_elim = false;
                    for (int v = 0; v < elim_vars; ++v) if (G[i][0].m.e[v] > 0) has_elim = true;
                    if (has_elim) continue;
                }
                bool red = false;
                for (size_t j = 0; j < G.size(); ++j) {
                    if (j == i) continue;
                    if (elim_vars > 0) {
                        bool j_elim = false;
                        for (int v = 0; v < elim_vars; ++v) if (G[j][0].m.e[v] > 0) j_elim = true;
                        if (j_elim) continue;
                    }
                    if (mon_divides(G[j][0].m, G[i][0].m, nvars) &&
                        (!(G[j][0].m == G[i][0].m) || j < i)) {
                        red = true;
                        break;
                    }
                }
                if (red) continue;
                std::cout << "POLY " << G[i].size();
                for (const auto& term : G[i]) {
                    for (int v = elim_vars; v < nvars; ++v) std::cout << " " << (int)term.m.e[v];
                    std::cout << " " << term.c;
                }
                std::cout << "\n";
            }
        }
        std::cout << "END_RESULT\n";
    }
    return 0;
}
