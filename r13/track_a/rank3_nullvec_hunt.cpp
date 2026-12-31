// Round 13 Track A - Task 2:
// Fast single-threaded mod-p F4 solver for Rank-3 nullvector subspaces V_v cap V_5.
// Uses 64-bit packed monomials (9 variables x 6-bit lanes + 10-bit deg = 64 bits),
// branchless grevlex comparison, bit-parallel mon_divides, deferred-mod sparse-dense F4,
// and immediate exit upon deriving 1 (unit ideal).
//
// Also tests ALL canonical primitive v in [-6, 6]^5 (sum(v)=0) modulo column-symmetry D4 x {+/-1}.
// Build: g++ -O3 -std=c++17 -march=native rank3_nullvec_hunt.cpp -o rank3_nullvec_hunt

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// 64-bit packed monomial for <= 9 variables:
// Bits 0..53: 9 x 6-bit lanes (e[i] in 0..31, bit 5 of each lane is guard bit 0)
// Bits 54..63: total degree (0..1023)
// Note: lane i is at bit offset 6*i.
static constexpr uint64_t LANE_EXP_MASK = 0x003FFFFFFFFFFFFFULL;
static constexpr uint64_t GUARD_MASK =
    (1ULL << 5) | (1ULL << 11) | (1ULL << 17) | (1ULL << 23) | (1ULL << 29) |
    (1ULL << 35) | (1ULL << 41) | (1ULL << 47) | (1ULL << 53);

static inline uint64_t pack_mon(const int e[9]) {
    uint64_t m = 0;
    uint64_t d = 0;
    for (int i = 0; i < 9; ++i) {
        m |= ((uint64_t)e[i] << (6 * i));
        d += (uint64_t)e[i];
    }
    return m | (d << 54);
}

static inline uint16_t mon_deg(uint64_t m) {
    return (uint16_t)(m >> 54);
}

static inline int mon_exp(uint64_t m, int i) {
    return (int)((m >> (6 * i)) & 63ULL);
}

static inline bool mon_gt(uint64_t a, uint64_t b) {
    return (a ^ LANE_EXP_MASK) > (b ^ LANE_EXP_MASK);
}

static inline bool mon_divides(uint64_t a, uint64_t b) {
    // Assumes a.deg <= b.deg and each exponent <= 31 (guard bit 0)
    return (((b - a) & (GUARD_MASK | (1ULL << 63))) == 0);
}

static inline uint64_t mon_lcm(uint64_t a, uint64_t b) {
    uint64_t m = 0;
    uint64_t d = 0;
    for (int i = 0; i < 9; ++i) {
        uint64_t ea = (a >> (6 * i)) & 31ULL;
        uint64_t eb = (b >> (6 * i)) & 31ULL;
        uint64_t em = ea > eb ? ea : eb;
        m |= (em << (6 * i));
        d += em;
    }
    return m | (d << 54);
}

static inline bool mon_coprime(uint64_t a, uint64_t b) {
    for (int i = 0; i < 9; ++i) {
        if (((a >> (6 * i)) & 31ULL) && ((b >> (6 * i)) & 31ULL)) return false;
    }
    return true;
}

static inline uint64_t hash64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

class FlatU64Map {
    struct Slot { uint64_t key; int val; };
    vector<Slot> tab_;
    size_t mask_ = 0;
    size_t size_ = 0;
    static constexpr uint64_t EMPTY_KEY = UINT64_MAX;

    void rehash(size_t ncap) {
        vector<Slot> ntab(ncap, {EMPTY_KEY, -1});
        size_t nmask = ncap - 1;
        for (const auto& s : tab_) {
            if (s.key != EMPTY_KEY) {
                size_t idx = (size_t)hash64(s.key) & nmask;
                while (ntab[idx].key != EMPTY_KEY) idx = (idx + 1) & nmask;
                ntab[idx] = s;
            }
        }
        tab_.swap(ntab);
        mask_ = nmask;
    }

public:
    explicit FlatU64Map(size_t init_cap = 8192) {
        size_t cap = 16;
        while (cap < init_cap) cap <<= 1;
        tab_.assign(cap, {EMPTY_KEY, -1});
        mask_ = cap - 1;
    }

    int get_or_insert(uint64_t k, int next_id, bool& ins) {
        if ((size_ + 1) * 10 >= tab_.size() * 7) rehash(tab_.size() * 2);
        size_t idx = (size_t)hash64(k) & mask_;
        while (tab_[idx].key != EMPTY_KEY) {
            if (tab_[idx].key == k) { ins = false; return tab_[idx].val; }
            idx = (idx + 1) & mask_;
        }
        tab_[idx] = {k, next_id};
        ++size_;
        ins = true;
        return next_id;
    }
};

struct Term { uint64_t m; uint32_t c; };
using Poly = vector<Term>;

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
    uint64_t lcm;
    int i, j;
};

struct PairCmp {
    bool operator()(const Pair& a, const Pair& b) const {
        if (a.deg != b.deg) return a.deg > b.deg;
        if (a.lcm != b.lcm) return mon_gt(a.lcm, b.lcm);
        if (a.i != b.i) return a.i > b.i;
        return a.j > b.j;
    }
};

struct SparseRow { vector<pair<int, uint32_t>> terms; };

struct F4Result {
    bool is_unit = false;
    bool complete = false;
    int g_size = 0;
    vector<Poly> min_leads_polys;
};

static F4Result f4_solve9(vector<Poly> gens, uint32_t p, int max_deg = 25) {
    vector<Poly> G;
    vector<int> reducer_order;
    vector<Pair> pairs;
    PairCmp pcmp;
    const uint64_t acc_lim = (1ULL << 62);
    bool unit_found = false;

    auto rebuild_reducer_order = [&]() {
        reducer_order.resize(G.size());
        iota(reducer_order.begin(), reducer_order.end(), 0);
        sort(reducer_order.begin(), reducer_order.end(), [&](int a, int b) {
            uint16_t da = mon_deg(G[a][0].m), db = mon_deg(G[b][0].m);
            if (da != db) return da < db;
            return G[a].size() < G[b].size();
        });
    };

    auto add_poly = [&](Poly f, bool do_gm) {
        make_monic(f, p);
        if (f.empty()) return;
        if (mon_deg(f[0].m) == 0) {
            unit_found = true;
            G.push_back(std::move(f));
            return;
        }
        int t = (int)G.size();
        uint64_t lt_t = f[0].m;
        if (do_gm) {
            vector<Pair> new_pairs;
            new_pairs.reserve(pairs.size());
            for (const auto& pr : pairs) {
                if (mon_divides(lt_t, pr.lcm)) {
                    uint64_t Li = mon_lcm(G[pr.i][0].m, lt_t);
                    uint64_t Lj = mon_lcm(G[pr.j][0].m, lt_t);
                    if (Li != pr.lcm && Lj != pr.lcm) continue;
                }
                new_pairs.push_back(pr);
            }
            pairs.swap(new_pairs);

            struct Cand { uint16_t deg; uint64_t L; int i; bool cop; };
            vector<Cand> cand;
            cand.reserve(t);
            for (int i = 0; i < t; ++i) {
                uint64_t L = mon_lcm(G[i][0].m, lt_t);
                cand.push_back({mon_deg(L), L, i, mon_coprime(G[i][0].m, lt_t)});
            }
            for (size_t idx = 0; idx < cand.size(); ++idx) {
                bool drop = false;
                for (size_t idx2 = 0; idx2 < cand.size(); ++idx2) {
                    if (idx2 == idx) continue;
                    if (mon_divides(cand[idx2].L, cand[idx].L)) {
                        if (cand[idx2].L != cand[idx].L ||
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
        }
        G.push_back(std::move(f));
    };

    sort(gens.begin(), gens.end(), [&](const Poly& a, const Poly& b) {
        uint16_t da = mon_deg(a[0].m), db = mon_deg(b[0].m);
        if (da != db) return da < db;
        return a.size() < b.size();
    });

    auto f4_reduce_batch = [&](vector<Poly>& batch) {
        if (batch.empty() || unit_found) return;
        FlatU64Map mon_to_id(8192);
        vector<uint64_t> id_to_mon;
        vector<uint8_t> processed;
        vector<vector<pair<int, uint32_t>>> raw_rows;
        vector<uint8_t> is_reducer_row;

        auto get_mon_id = [&](uint64_t m) -> int {
            bool ins = false;
            int id = mon_to_id.get_or_insert(m, (int)id_to_mon.size(), ins);
            if (ins) { id_to_mon.push_back(m); processed.push_back(0); }
            return id;
        };

        for (const auto& f : batch) {
            vector<pair<int, uint32_t>> r;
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
                uint64_t m = id_to_mon[cursor];
                for (int gi : reducer_order) {
                    if (mon_divides(G[gi][0].m, m)) {
                        uint64_t sm = m - G[gi][0].m;
                        vector<pair<int, uint32_t>> r;
                        r.reserve(G[gi].size());
                        for (const auto& t : G[gi]) r.push_back({get_mon_id(t.m + sm), t.c});
                        raw_rows.push_back(std::move(r));
                        is_reducer_row.push_back(1);
                        break;
                    }
                }
            }
        }

        int ncols = (int)id_to_mon.size();
        vector<int> col_order(ncols);
        iota(col_order.begin(), col_order.end(), 0);
        sort(col_order.begin(), col_order.end(), [&](int a, int b) {
            return mon_gt(id_to_mon[a], id_to_mon[b]);
        });
        vector<int> id_to_col(ncols);
        for (int c = 0; c < ncols; ++c) id_to_col[col_order[c]] = c;

        vector<SparseRow> piv_storage;
        vector<int> red_piv_idx(ncols, -1);
        vector<int> red_pcols;
        vector<SparseRow> targets;
        for (size_t ri = 0; ri < raw_rows.size(); ++ri) {
            SparseRow sr;
            sr.terms.reserve(raw_rows[ri].size());
            for (auto [mid, coeff] : raw_rows[ri]) sr.terms.push_back({id_to_col[mid], coeff});
            sort(sr.terms.begin(), sr.terms.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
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

        vector<uint64_t> acc(ncols, 0);
        vector<uint8_t> mark(ncols, 0);
        vector<int> touched;
        touched.reserve(1024);

        sort(red_pcols.begin(), red_pcols.end(), greater<int>());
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
            sort(touched.begin(), touched.end());
            rr.terms.resize(1);
            for (int nc : touched) {
                uint32_t v = (uint32_t)(acc[nc] % p);
                acc[nc] = 0;
                mark[nc] = 0;
                if (v) rr.terms.push_back({nc, v});
            }
        }

        vector<int> new_piv_idx(ncols, -1);
        vector<int> new_piv_cols;
        vector<int> piv_heap;
        vector<int> out_cols;

        sort(targets.begin(), targets.end(), [](const SparseRow& a, const SparseRow& b) {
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
                                push_heap(piv_heap.begin(), piv_heap.end(), greater<int>());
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
                            push_heap(piv_heap.begin(), piv_heap.end(), greater<int>());
                        } else {
                            out_cols.push_back(col);
                        }
                    }
                    acc[col] += coeff;
                    if (acc[col] >= acc_lim) acc[col] %= p;
                }
            }
            while (!piv_heap.empty()) {
                pop_heap(piv_heap.begin(), piv_heap.end(), greater<int>());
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
                            push_heap(piv_heap.begin(), piv_heap.end(), greater<int>());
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
            sort(out_cols.begin(), out_cols.end());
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
                if (id_to_mon[col_order[pcol]] == 0ULL) {
                    unit_found = true;
                    return;
                }
            }
        }

        sort(new_piv_cols.begin(), new_piv_cols.end(), greater<int>());
        for (int pcol : new_piv_cols) {
            const SparseRow& sr = piv_storage[new_piv_idx[pcol]];
            Poly np;
            np.reserve(sr.terms.size());
            for (auto [col, coeff] : sr.terms) np.push_back({id_to_mon[col_order[col]], coeff});
            add_poly(std::move(np), true);
            if (unit_found) return;
        }
        if (!new_piv_cols.empty()) {
            make_heap(pairs.begin(), pairs.end(), pcmp);
            rebuild_reducer_order();
        }
    };

    for (auto& g : gens) {
        make_monic(g, p);
        vector<Poly> b;
        b.push_back(std::move(g));
        f4_reduce_batch(b);
        if (unit_found) return {true, true, (int)G.size(), {}};
    }

    bool complete = true;
    while (!pairs.empty()) {
        uint16_t cur_deg = pairs.front().deg;
        if (cur_deg > max_deg) { complete = false; break; }
        vector<Poly> batch;
        while (!pairs.empty() && pairs.front().deg == cur_deg) {
            pop_heap(pairs.begin(), pairs.end(), pcmp);
            Pair pr = pairs.back();
            pairs.pop_back();
            const Poly& g1 = G[pr.i];
            const Poly& g2 = G[pr.j];
            uint64_t s1 = pr.lcm - g1[0].m;
            uint64_t s2 = pr.lcm - g2[0].m;
            Poly sp;
            sp.reserve(g1.size() + g2.size());
            size_t i1 = 1, i2 = 1;
            while (i1 < g1.size() && i2 < g2.size()) {
                uint64_t m1 = g1[i1].m + s1;
                uint64_t m2 = g2[i2].m + s2;
                if (m1 == m2) {
                    uint32_t c = (g1[i1].c >= g2[i2].c) ? (g1[i1].c - g2[i2].c) : (g1[i1].c + p - g2[i2].c);
                    if (c) sp.push_back({m1, c});
                    ++i1; ++i2;
                } else if (mon_gt(m1, m2)) {
                    sp.push_back({m1, g1[i1].c});
                    ++i1;
                } else {
                    uint32_t c = g2[i2].c ? (p - g2[i2].c) : 0;
                    if (c) sp.push_back({m2, c});
                    ++i2;
                }
            }
            while (i1 < g1.size()) { sp.push_back({g1[i1].m + s1, g1[i1].c}); ++i1; }
            while (i2 < g2.size()) {
                uint32_t c = g2[i2].c ? (p - g2[i2].c) : 0;
                if (c) sp.push_back({g2[i2].m + s2, c});
                ++i2;
            }
            if (!sp.empty()) batch.push_back(std::move(sp));
        }
        f4_reduce_batch(batch);
        if (unit_found) return {true, true, (int)G.size(), {}};
    }

    F4Result res;
    res.is_unit = false;
    res.complete = complete;
    res.g_size = (int)G.size();
    for (size_t i = 0; i < G.size(); ++i) {
        bool red = false;
        for (size_t j = 0; j < G.size(); ++j) {
            if (j == i) continue;
            if (mon_deg(G[j][0].m) <= mon_deg(G[i][0].m) &&
                mon_divides(G[j][0].m, G[i][0].m) &&
                (G[j][0].m != G[i][0].m || j < i)) {
                red = true; break;
            }
        }
        if (!red) res.min_leads_polys.push_back(G[i]);
    }
    return res;
}

// B14 and LINES loaded from stdin or hardcoded? Let's pass B14, LINES, and canonical v's from Python via stdin, or benchmark!
int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    int idx_start = 0, idx_end = -1;
    string hits_out;
    for (int i = 1; i < argc; ++i) {
        string a = argv[i];
        if (a == "--start" && i + 1 < argc) idx_start = stoi(argv[++i]);
        else if (a == "--end" && i + 1 < argc) idx_end = stoi(argv[++i]);
        else if (a == "--hits" && i + 1 < argc) hits_out = argv[++i];
    }

    uint32_t p;
    int max_deg;
    if (!(cin >> p >> max_deg)) return 0;

    int B14[14][25];
    for (int a = 0; a < 14; ++a)
        for (int k = 0; k < 25; ++k)
            cin >> B14[a][k];

    int LINES[12][5];
    for (int m = 0; m < 12; ++m)
        for (int t = 0; t < 5; ++t)
            cin >> LINES[m][t];

    int n_vecs;
    cin >> n_vecs;
    vector<array<int, 5>> vecs(n_vecs);
    for (int i = 0; i < n_vecs; ++i)
        for (int c = 0; c < 5; ++c)
            cin >> vecs[i][c];

    if (idx_end < 0 || idx_end > n_vecs) idx_end = n_vecs;

    auto t0 = chrono::steady_clock::now();
    mt19937_64 rng(20261213ULL + (uint64_t)idx_start * 1315423911ULL);
    int n_unit = 0, n_nonempty = 0;
    const int chosen[10] = {1,2,3,4,5,6,7,8,10,11};
    vector<array<int, 5>> hit_vecs;

    for (int vi = idx_start; vi < idx_end; ++vi) {
        const auto& v = vecs[vi];
        // Build 4x14 matrix M: row r has M[r][a] = sum_c B14[a][5*r+c]*v[c] mod p
        uint32_t M[4][14];
        for (int r = 0; r < 4; ++r) {
            for (int a = 0; a < 14; ++a) {
                int64_t s = 0;
                for (int c = 0; c < 5; ++c) s += (int64_t)B14[a][r*5 + c] * v[c];
                s %= (int64_t)p;
                if (s < 0) s += p;
                M[r][a] = (uint32_t)s;
            }
        }
        // RREF of M (4x14)
        int pivs[4];
        int rk = 0;
        for (int c = 0; c < 14 && rk < 4; ++c) {
            int pv = -1;
            for (int r = rk; r < 4; ++r) if (M[r][c] != 0) { pv = r; break; }
            if (pv < 0) continue;
            if (pv != rk) for (int j = c; j < 14; ++j) swap(M[rk][j], M[pv][j]);
            uint32_t inv = mod_pow(M[rk][c], p - 2, p);
            for (int j = c; j < 14; ++j) M[rk][j] = (uint32_t)(((uint64_t)M[rk][j] * inv) % p);
            for (int r = 0; r < 4; ++r) {
                if (r != rk && M[r][c] != 0) {
                    uint64_t f = M[r][c];
                    for (int j = c; j < 14; ++j) {
                        uint64_t sub = (f * M[rk][j]) % p;
                        M[r][j] = (M[r][j] >= sub) ? (M[r][j] - (uint32_t)sub) : (M[r][j] + p - (uint32_t)sub);
                    }
                }
            }
            pivs[rk++] = c;
        }
        assert(rk == 4);
        bool is_piv[14] = {};
        for (int r = 0; r < 4; ++r) is_piv[pivs[r]] = true;
        uint32_t b10[10][14] = {};
        int bi = 0;
        for (int fc = 0; fc < 14; ++fc) {
            if (is_piv[fc]) continue;
            b10[bi][fc] = 1;
            for (int r = 0; r < 4; ++r)
                b10[bi][pivs[r]] = M[r][fc] ? (p - M[r][fc]) : 0;
            ++bi;
        }
        assert(bi == 10);

        // Compute b25[10][25]
        uint32_t b25[10][25];
        for (int i = 0; i < 10; ++i) {
            for (int k = 0; k < 25; ++k) {
                uint64_t s = 0;
                for (int a = 0; a < 14; ++a) {
                    if (b10[i][a]) {
                        int64_t val = (int64_t)b10[i][a] * B14[a][k];
                        val %= (int64_t)p;
                        if (val < 0) val += p;
                        s += (uint64_t)val;
                    }
                }
                b25[i][k] = (uint32_t)(s % p);
            }
        }

        // Generic affine chart: take 10 random linear combinations of b25 -> aff[25][10] (const = col 0)
        uint32_t aff[25][10] = {};
        for (int row = 0; row < 10; ++row) {
            uint32_t cs[10];
            for (int i = 0; i < 10; ++i) cs[i] = (uint32_t)(1 + (rng() % (p - 1)));
            for (int k = 0; k < 25; ++k) {
                uint64_t s = 0;
                for (int i = 0; i < 10; ++i) s += (uint64_t)cs[i] * b25[i][k];
                aff[k][row] = (uint32_t)(s % p);
            }
        }

        // Build 10 inhomogeneous quadrics in 9 variables (vars 0..8 correspond to aff cols 1..9, const is col 0)
        // Monomial index table: 55 terms (const=0, linear=1..9, quad=10..54)
        vector<Poly> gens;
        gens.reserve(10);
        // Precompute line squared polynomials in 55-slot array
        auto build_line_quad = [&](int li, uint64_t coeff_arr[55]) {
            fill(coeff_arr, coeff_arr + 55, 0ULL);
            for (int t = 0; t < 5; ++t) {
                int k = LINES[li][t];
                for (int a = 0; a < 10; ++a) {
                    uint64_t va = aff[k][a];
                    if (!va) continue;
                    coeff_arr[a == 0 ? 0 : (a == 0 ? 0 : 0)];
                }
            }
        };
        (void)build_line_quad;

        // Precompute packed monomials for the 55 quadratic/linear/const terms
        uint64_t mon55[55];
        int slot_idx[10][10];
        int cnt = 0;
        {
            int e[9] = {};
            mon55[0] = pack_mon(e);
            slot_idx[0][0] = 0;
            cnt = 1;
            for (int a = 1; a <= 9; ++a) {
                fill(e, e + 9, 0); e[a - 1] = 1;
                mon55[cnt] = pack_mon(e);
                slot_idx[0][a] = slot_idx[a][0] = cnt++;
            }
            for (int a = 1; a <= 9; ++a) {
                for (int b = a; b <= 9; ++b) {
                    fill(e, e + 9, 0); e[a - 1]++; e[b - 1]++;
                    mon55[cnt] = pack_mon(e);
                    slot_idx[a][b] = slot_idx[b][a] = cnt++;
                }
            }
        }
        assert(cnt == 55);

        uint64_t l0[55] = {};
        for (int t = 0; t < 5; ++t) {
            int k = LINES[0][t];
            for (int a = 0; a < 10; ++a) {
                uint64_t va = aff[k][a];
                if (!va) continue;
                for (int b = a; b < 10; ++b) {
                    uint64_t vb = aff[k][b];
                    if (!vb) continue;
                    uint64_t f = (a == b) ? 1ULL : 2ULL;
                    l0[slot_idx[a][b]] += (f * va * vb) % p;
                }
            }
        }
        for (int qi = 0; qi < 10; ++qi) {
            int li = chosen[qi];
            uint64_t lq[55] = {};
            for (int t = 0; t < 5; ++t) {
                int k = LINES[li][t];
                for (int a = 0; a < 10; ++a) {
                    uint64_t va = aff[k][a];
                    if (!va) continue;
                    for (int b = a; b < 10; ++b) {
                        uint64_t vb = aff[k][b];
                        if (!vb) continue;
                        uint64_t f = (a == b) ? 1ULL : 2ULL;
                        lq[slot_idx[a][b]] += (f * va * vb) % p;
                    }
                }
            }
            Poly poly;
            poly.reserve(55);
            for (int s = 0; s < 55; ++s) {
                int64_t diff = (int64_t)(lq[s] % p) - (int64_t)(l0[s] % p);
                if (diff < 0) diff += p;
                if (diff) poly.push_back({mon55[s], (uint32_t)diff});
            }
            sort(poly.begin(), poly.end(), [](const Term& a, const Term& b) { return mon_gt(a.m, b.m); });
            gens.push_back(std::move(poly));
        }

        F4Result res = f4_solve9(std::move(gens), p, max_deg);
        if (res.is_unit) {
            n_unit++;
        } else {
            n_nonempty++;
            hit_vecs.push_back(v);
            cout << "HIT idx=" << vi << " v=[" << v[0] << "," << v[1] << "," << v[2] << "," << v[3] << "," << v[4]
                 << "] complete=" << res.complete << " g_size=" << res.g_size << "\n";
        }
    }

    if (!hits_out.empty()) {
        ofstream ofs(hits_out);
        for (const auto& v : hit_vecs) {
            ofs << v[0] << " " << v[1] << " " << v[2] << " " << v[3] << " " << v[4] << "\n";
        }
    }
    int n_run = max(0, idx_end - idx_start);
    double elapsed = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    cout << "SUMMARY start=" << idx_start << " end=" << idx_end << " total=" << n_run << " unit=" << n_unit << " nonempty=" << n_nonempty
         << " elapsed=" << elapsed << "s (" << (elapsed / max(1, n_run) * 1000.0) << " ms/vec)\n";
    return 0;
}
