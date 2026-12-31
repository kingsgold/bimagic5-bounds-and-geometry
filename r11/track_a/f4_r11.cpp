// Round 11 Track A: Optimized single-threaded F4 Groebner basis solver over F_p (MAXV=24).
// Uses A^{-1}B reducer pre-reduction, deferred modulo uint64 accumulators, and flat open-addressing monomial hash map.
// Drop-in stdin/stdout compatible with r05/track_d/f4_gb16.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

static constexpr int MAXV = 24;

struct Mon {
    uint8_t e[MAXV];
    uint16_t deg;

    inline bool operator==(const Mon& o) const {
        return std::memcmp(e, o.e, MAXV) == 0;
    }
};

static inline uint64_t hash_mon(const Mon& m) noexcept {
    uint64_t a0, a1, a2;
    std::memcpy(&a0, m.e, 8);
    std::memcpy(&a1, m.e + 8, 8);
    std::memcpy(&a2, m.e + 16, 8);
    uint64_t h = a0 ^ (a1 * 0x9e3779b97f4a7c15ULL) ^ (a2 * 0xbf58476d1ce4e5b9ULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

class FlatMonMap {
    struct Slot {
        Mon key;
        uint64_t h;
        int val; // -1 = empty
    };
    std::vector<Slot> tab_;
    size_t mask_ = 0;
    size_t size_ = 0;

    void rehash(size_t new_cap) {
        std::vector<Slot> ntab(new_cap);
        for (auto& s : ntab) s.val = -1;
        size_t nmask = new_cap - 1;
        for (const auto& s : tab_) {
            if (s.val >= 0) {
                size_t idx = (size_t)s.h & nmask;
                while (ntab[idx].val >= 0) idx = (idx + 1) & nmask;
                ntab[idx] = s;
            }
        }
        tab_.swap(ntab);
        mask_ = nmask;
    }

public:
    explicit FlatMonMap(size_t init_cap = 4096) {
        size_t cap = 16;
        while (cap < init_cap) cap <<= 1;
        tab_.resize(cap);
        for (auto& s : tab_) s.val = -1;
        mask_ = cap - 1;
    }

    int get_or_insert(const Mon& m, int next_id, bool& inserted) {
        if ((size_ + 1) * 10 >= tab_.size() * 7) rehash(tab_.size() * 2);
        uint64_t h = hash_mon(m);
        size_t idx = (size_t)h & mask_;
        while (tab_[idx].val >= 0) {
            if (tab_[idx].h == h && tab_[idx].key == m) {
                inserted = false;
                return tab_[idx].val;
            }
            idx = (idx + 1) & mask_;
        }
        tab_[idx] = {m, h, next_id};
        ++size_;
        inserted = true;
        return next_id;
    }
};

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
    if (f.empty() || f[0].c == 1) return;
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
    std::vector<std::pair<int, uint32_t>> terms;
};

static std::pair<std::vector<Poly>, bool> f4_gb(
    std::vector<Poly> gens, uint32_t p, int nvars, int elim_vars, int max_deg
) {
    std::vector<Poly> G;
    std::vector<int> reducer_order;
    std::vector<Pair> pairs;
    PairCmp pcmp{nvars, elim_vars};
    const uint64_t acc_lim = (1ULL << 62);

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

    std::sort(gens.begin(), gens.end(), [&](const Poly& a, const Poly& b) {
        if (a[0].m.deg != b[0].m.deg) return a[0].m.deg < b[0].m.deg;
        return a.size() < b.size();
    });

    auto f4_reduce_batch = [&](std::vector<Poly>& batch) {
        if (batch.empty()) return;

        FlatMonMap mon_to_id(8192);
        std::vector<Mon> id_to_mon;
        std::vector<uint8_t> processed;
        std::vector<std::vector<std::pair<int, uint32_t>>> raw_rows;
        std::vector<uint8_t> is_reducer_row;

        auto get_mon_id = [&](const Mon& m) -> int {
            bool ins = false;
            int id = mon_to_id.get_or_insert(m, (int)id_to_mon.size(), ins);
            if (ins) {
                id_to_mon.push_back(m);
                processed.push_back(0);
            }
            return id;
        };

        for (const auto& f : batch) {
            std::vector<std::pair<int, uint32_t>> r;
            r.reserve(f.size());
            for (const auto& t : f) r.push_back({get_mon_id(t.m), t.c});
            raw_rows.push_back(std::move(r));
            is_reducer_row.push_back(0);
        }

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

        int ncols = (int)id_to_mon.size();
        std::vector<int> col_order(ncols);
        std::iota(col_order.begin(), col_order.end(), 0);
        std::sort(col_order.begin(), col_order.end(), [&](int a, int b) {
            return mon_gt(id_to_mon[a], id_to_mon[b], nvars, elim_vars);
        });
        std::vector<int> id_to_col(ncols);
        for (int c = 0; c < ncols; ++c) id_to_col[col_order[c]] = c;

        std::vector<SparseRow> piv_storage;
        std::vector<int> red_piv_idx(ncols, -1);
        std::vector<int> red_pcols;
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
            if (sr.terms.empty()) continue;
            if (is_reducer_row[ri]) {
                int pcol = sr.terms[0].first;
                if (red_piv_idx[pcol] == -1) {
                    uint32_t lc = sr.terms[0].second;
                    if (lc != 1) {
                        uint32_t inv = mod_pow(lc, p - 2, p);
                        for (auto& tm : sr.terms) tm.second = (uint32_t)(((uint64_t)tm.second * inv) % p);
                    }
                    red_piv_idx[pcol] = (int)piv_storage.size();
                    piv_storage.push_back(std::move(sr));
                    red_pcols.push_back(pcol);
                } else {
                    targets.push_back(std::move(sr));
                }
            } else {
                targets.push_back(std::move(sr));
            }
        }

        std::vector<uint64_t> acc(ncols, 0);
        std::vector<uint8_t> mark(ncols, 0);
        std::vector<int> touched;
        touched.reserve(1024);

        // Step 1: Back-reduce reducers (A^{-1} B) in descending pivot order so every reducer tail has only non-reducer columns
        std::sort(red_pcols.begin(), red_pcols.end(), std::greater<int>());
        for (int pcol : red_pcols) {
            SparseRow& rr = piv_storage[red_piv_idx[pcol]];
            bool has_red = false;
            for (size_t k = 1; k < rr.terms.size(); ++k) {
                if (red_piv_idx[rr.terms[k].first] >= 0) { has_red = true; break; }
            }
            if (!has_red) continue;
            touched.clear();
            for (size_t k = 1; k < rr.terms.size(); ++k) {
                int col = rr.terms[k].first;
                uint32_t coeff = rr.terms[k].second;
                int ridx = red_piv_idx[col];
                if (ridx >= 0) {
                    const SparseRow& pr = piv_storage[ridx];
                    uint64_t mul = p - coeff;
                    for (size_t j = 1; j < pr.terms.size(); ++j) {
                        int nc = pr.terms[j].first;
                        if (!mark[nc]) { mark[nc] = 1; touched.push_back(nc); }
                        acc[nc] += mul * pr.terms[j].second;
                        if (acc[nc] >= acc_lim) acc[nc] %= p;
                    }
                } else {
                    if (!mark[col]) { mark[col] = 1; touched.push_back(col); }
                    acc[col] += coeff;
                    if (acc[col] >= acc_lim) acc[col] %= p;
                }
            }
            std::sort(touched.begin(), touched.end());
            rr.terms.resize(1);
            for (int nc : touched) {
                uint32_t v = (uint32_t)(acc[nc] % p);
                acc[nc] = 0;
                mark[nc] = 0;
                if (v) rr.terms.push_back({nc, v});
            }
        }

        // Step 2: Reduce targets against pre-reduced reducers (no heap), then against new pivots
        std::vector<int> new_piv_idx(ncols, -1);
        std::vector<int> new_piv_cols;
        std::vector<int> piv_heap;
        std::vector<int> out_cols;

        // Sort targets by leading column ascending for cache/pivot locality
        std::sort(targets.begin(), targets.end(), [](const SparseRow& a, const SparseRow& b) {
            return a.terms[0].first < b.terms[0].first;
        });

        for (auto& tr : targets) {
            if (tr.terms.empty()) continue;
            piv_heap.clear();
            out_cols.clear();

            for (auto [col, coeff] : tr.terms) {
                int ridx = red_piv_idx[col];
                if (ridx >= 0) {
                    const SparseRow& pr = piv_storage[ridx];
                    uint64_t mul = p - coeff;
                    for (size_t j = 1; j < pr.terms.size(); ++j) {
                        int nc = pr.terms[j].first;
                        if (!mark[nc]) {
                            mark[nc] = 1;
                            if (new_piv_idx[nc] >= 0) {
                                piv_heap.push_back(nc);
                                std::push_heap(piv_heap.begin(), piv_heap.end(), std::greater<int>());
                            } else {
                                out_cols.push_back(nc);
                            }
                        }
                        acc[nc] += mul * pr.terms[j].second;
                        if (acc[nc] >= acc_lim) acc[nc] %= p;
                    }
                } else {
                    if (!mark[col]) {
                        mark[col] = 1;
                        if (new_piv_idx[col] >= 0) {
                            piv_heap.push_back(col);
                            std::push_heap(piv_heap.begin(), piv_heap.end(), std::greater<int>());
                        } else {
                            out_cols.push_back(col);
                        }
                    }
                    acc[col] += coeff;
                    if (acc[col] >= acc_lim) acc[col] %= p;
                }
            }

            while (!piv_heap.empty()) {
                std::pop_heap(piv_heap.begin(), piv_heap.end(), std::greater<int>());
                int col = piv_heap.back();
                piv_heap.pop_back();
                uint32_t c = (uint32_t)(acc[col] % p);
                acc[col] = 0;
                mark[col] = 0;
                if (c == 0) continue;

                const SparseRow& pr = piv_storage[new_piv_idx[col]];
                uint64_t mul = p - c;
                for (size_t k = 1; k < pr.terms.size(); ++k) {
                    int nc = pr.terms[k].first;
                    if (!mark[nc]) {
                        mark[nc] = 1;
                        if (new_piv_idx[nc] >= 0) {
                            piv_heap.push_back(nc);
                            std::push_heap(piv_heap.begin(), piv_heap.end(), std::greater<int>());
                        } else {
                            out_cols.push_back(nc);
                        }
                    }
                    acc[nc] += mul * pr.terms[k].second;
                    if (acc[nc] >= acc_lim) acc[nc] %= p;
                }
            }

            SparseRow out;
            out.terms.reserve(out_cols.size());
            std::sort(out_cols.begin(), out_cols.end());
            for (int nc : out_cols) {
                uint32_t v = (uint32_t)(acc[nc] % p);
                acc[nc] = 0;
                mark[nc] = 0;
                if (v) out.terms.push_back({nc, v});
            }

            if (!out.terms.empty()) {
                uint32_t lc = out.terms[0].second;
                if (lc != 1) {
                    uint32_t inv = mod_pow(lc, p - 2, p);
                    for (auto& t : out.terms) t.second = (uint32_t)(((uint64_t)t.second * inv) % p);
                }
                int pcol = out.terms[0].first;
                new_piv_idx[pcol] = (int)piv_storage.size();
                piv_storage.push_back(std::move(out));
                new_piv_cols.push_back(pcol);
            }
        }

        std::sort(new_piv_cols.begin(), new_piv_cols.end(), std::greater<int>());
        for (int pcol : new_piv_cols) {
            const SparseRow& sr = piv_storage[new_piv_idx[pcol]];
            Poly np;
            np.reserve(sr.terms.size());
            for (auto [col, coeff] : sr.terms) {
                np.push_back({id_to_mon[col_order[col]], coeff});
            }
            add_poly(std::move(np));
        }
    };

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
    while (std::cin >> label >> nvars >> p >> ngens >> max_deg) {
        if (nvars > MAXV) {
            std::cerr << "Error: nvars=" << nvars << " > MAXV=" << MAXV << "\n";
            return 2;
        }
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
