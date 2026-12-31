// Round 6 Track A - Mission 2:
// Global 6+8 Small-Centro / Unbounded-Skew Hunter in P^5 = P(V_centro).
// Enumerates primitive A in [-H, H]^6 modulo the 16 projective G32 centralizer symmetries,
// computes W_4(A) = ker M(A) subset Q^8, filters by max_dist(A, W_4(A)) == 25,
// applies lossless R-definiteness filter (fast double screening + __float128 certification)
// on the 6 block-diagonal 5x5 matrices diag(W^T Q_k^- W, Q_k^+(A)),
// runs lossless dense Macaulay deg-3/deg-4 mod-p pre-filter + exact in-process 4-variable F4
// over F_1000003 (c0 = 1). Also logs rank-drop orbits (rank M(A) <= 3).

#include "split68_tables.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <vector>

using i128 = __int128_t;

static i128 gcd128(i128 a, i128 b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        i128 r = a % b;
        a = b;
        b = r;
    }
    return a;
}

// ---------------- In-process 4-variable F4 over F_p ----------------
static constexpr int F4_MAXV = 4;

struct Mon4 {
    uint8_t e[F4_MAXV];
    uint16_t deg;
    inline bool operator==(const Mon4& o) const {
        return e[0] == o.e[0] && e[1] == o.e[1] && e[2] == o.e[2] && e[3] == o.e[3];
    }
};

struct Mon4Hash {
    size_t operator()(const Mon4& m) const noexcept {
        uint32_t v;
        std::memcpy(&v, m.e, 4);
        uint64_t a = v;
        a ^= a >> 16;
        a *= 0x45d9f3bULL;
        a ^= a >> 16;
        return (size_t)a;
    }
};

static inline bool mon_gt(const Mon4& a, const Mon4& b) {
    if (a.deg != b.deg) return a.deg > b.deg;
    for (int i = F4_MAXV - 1; i >= 0; --i) {
        if (a.e[i] != b.e[i]) return a.e[i] < b.e[i];
    }
    return false;
}

static inline bool mon_divides(const Mon4& a, const Mon4& b) {
    return a.e[0] <= b.e[0] && a.e[1] <= b.e[1] && a.e[2] <= b.e[2] && a.e[3] <= b.e[3];
}

static inline Mon4 mon_mul(const Mon4& a, const Mon4& b) {
    return {{(uint8_t)(a.e[0] + b.e[0]), (uint8_t)(a.e[1] + b.e[1]),
             (uint8_t)(a.e[2] + b.e[2]), (uint8_t)(a.e[3] + b.e[3])},
            (uint16_t)(a.deg + b.deg)};
}

static inline Mon4 mon_div(const Mon4& b, const Mon4& a) {
    return {{(uint8_t)(b.e[0] - a.e[0]), (uint8_t)(b.e[1] - a.e[1]),
             (uint8_t)(b.e[2] - a.e[2]), (uint8_t)(b.e[3] - a.e[3])},
            (uint16_t)(b.deg - a.deg)};
}

static inline Mon4 mon_lcm(const Mon4& a, const Mon4& b) {
    uint8_t e0 = std::max(a.e[0], b.e[0]);
    uint8_t e1 = std::max(a.e[1], b.e[1]);
    uint8_t e2 = std::max(a.e[2], b.e[2]);
    uint8_t e3 = std::max(a.e[3], b.e[3]);
    return {{e0, e1, e2, e3}, (uint16_t)(e0 + e1 + e2 + e3)};
}

static inline bool mon_coprime(const Mon4& a, const Mon4& b) {
    return !((a.e[0] && b.e[0]) || (a.e[1] && b.e[1]) || (a.e[2] && b.e[2]) || (a.e[3] && b.e[3]));
}

struct Term4 {
    Mon4 m;
    uint32_t c;
};
using Poly4 = std::vector<Term4>;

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

// ---------------- Fast Dense Macaulay Deg-3 & Deg-4 Pre-Filter ----------------
// 70 monomials of deg <= 4 in 4 vars, sorted by mon_gt descending (so deg 4 -> col 0..34, deg 3 -> 35..54, ..., const -> col 69).
// Wait: deg <= 3 has 35 monomials (indices 35..69 in deg<=4 table)!
struct MacaulayTables {
    Mon4 mons[70];
    // For quadric coefs indexed 0..10: 10 deg-2 monomials (in mon_gt order) + constant (index 10).
    // Multiplier monomials m of deg <= 2: 15 monomials (index 0 = const 1, 1..4 = deg 1, 5..14 = deg 2).
    int mul_col[15][11];
    int q_col[11];
    MacaulayTables() {
        std::vector<Mon4> all;
        for (uint8_t e0 = 0; e0 <= 4; ++e0)
            for (uint8_t e1 = 0; e1 <= 4 - e0; ++e1)
                for (uint8_t e2 = 0; e2 <= 4 - e0 - e1; ++e2)
                    for (uint8_t e3 = 0; e3 <= 4 - e0 - e1 - e2; ++e3)
                        all.push_back({{e0, e1, e2, e3}, (uint16_t)(e0 + e1 + e2 + e3)});
        std::sort(all.begin(), all.end(), mon_gt);
        for (int i = 0; i < 70; ++i) mons[i] = all[i];

        auto find_col = [&](const Mon4& m) -> int {
            for (int i = 0; i < 70; ++i) if (mons[i] == m) return i;
            return -1;
        };

        // 11 quadric terms: i<=j for i,j in 0..3 (10 terms) + const (index 10)
        std::vector<Mon4> qm(11);
        int qi = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = i; j < 4; ++j) {
                Mon4 m{}; m.e[i] += 1; m.e[j] += 1; m.deg = 2;
                qm[qi++] = m;
            }
        qm[10] = {{0,0,0,0}, 0};
        for (int k = 0; k < 11; ++k) q_col[k] = find_col(qm[k]);

        // 15 multipliers: 1, t0..t3, 10 deg-2 monomials
        std::vector<Mon4> mults;
        mults.push_back({{0,0,0,0}, 0});
        for (int i = 0; i < 4; ++i) {
            Mon4 m{}; m.e[i] = 1; m.deg = 1;
            mults.push_back(m);
        }
        for (int i = 0; i < 4; ++i)
            for (int j = i; j < 4; ++j) {
                Mon4 m{}; m.e[i] += 1; m.e[j] += 1; m.deg = 2;
                mults.push_back(m);
            }
        for (int mi = 0; mi < 15; ++mi)
            for (int qj = 0; qj < 11; ++qj)
                mul_col[mi][qj] = find_col(mon_mul(mults[mi], qm[qj]));
    }
};
static const MacaulayTables MAC_TAB;

// Returns true iff 1 is proved in <q_dense[0..5]> at degree <= 4 over F_p!
static bool macaulay_deg4_proves_unit(const uint32_t q_dense[6][11], uint32_t p) {
    // Stage 1: Degree <= 3 (cols 35..69 -> 35 cols, col 69 is constant 1, shifted by -35 -> 0..34)
    {
        uint32_t piv[35][35]{};
        bool has_piv[35]{};
        for (int mi = 0; mi < 5; ++mi) {
            for (int k = 0; k < 6; ++k) {
                uint64_t row[35]{};
                for (int qj = 0; qj < 11; ++qj) {
                    if (q_dense[k][qj]) {
                        row[MAC_TAB.mul_col[mi][qj] - 35] = q_dense[k][qj];
                    }
                }
                for (int c = 0; c < 35; ++c) {
                    uint32_t v = (uint32_t)(row[c] % p);
                    if (!v) continue;
                    if (has_piv[c]) {
                        uint64_t f = p - v;
                        const uint32_t* pr = piv[c];
                        for (int j = c + 1; j < 35; ++j) {
                            row[j] += f * pr[j];
                        }
                    } else {
                        if (c == 34) return true; // Unit ideal at deg <= 3!
                        uint32_t inv = mod_pow(v, p - 2, p);
                        piv[c][c] = 1;
                        for (int j = c + 1; j < 35; ++j) {
                            uint32_t rj = (uint32_t)(row[j] % p);
                            piv[c][j] = rj ? (uint32_t)(((uint64_t)rj * inv) % p) : 0;
                        }
                        has_piv[c] = true;
                        break;
                    }
                }
            }
        }
    }

    // Stage 2: Degree <= 4 (cols 0..69 -> 70 cols, col 69 is constant 1)
    {
        uint32_t piv[70][70]{};
        bool has_piv[70]{};
        for (int mi = 0; mi < 15; ++mi) {
            for (int k = 0; k < 6; ++k) {
                uint64_t row[70]{};
                for (int qj = 0; qj < 11; ++qj) {
                    if (q_dense[k][qj]) {
                        row[MAC_TAB.mul_col[mi][qj]] = q_dense[k][qj];
                    }
                }
                for (int c = 0; c < 70; ++c) {
                    uint32_t v = (uint32_t)(row[c] % p);
                    if (!v) continue;
                    if (has_piv[c]) {
                        uint64_t f = p - v;
                        const uint32_t* pr = piv[c];
                        for (int j = c + 1; j < 70; ++j) {
                            row[j] += f * pr[j];
                        }
                    } else {
                        if (c == 69) return true; // Unit ideal at deg <= 4!
                        uint32_t inv = mod_pow(v, p - 2, p);
                        piv[c][c] = 1;
                        for (int j = c + 1; j < 70; ++j) {
                            uint32_t rj = (uint32_t)(row[j] % p);
                            piv[c][j] = rj ? (uint32_t)(((uint64_t)rj * inv) % p) : 0;
                        }
                        has_piv[c] = true;
                        break;
                    }
                }
            }
        }
    }
    return false;
}

static void make_monic(Poly4& f, uint32_t p) {
    if (f.empty() || f[0].c == 1) return;
    uint32_t inv = mod_pow(f[0].c, p - 2, p);
    for (auto& t : f) t.c = (uint32_t)(((uint64_t)t.c * inv) % p);
}

struct Pair4 {
    uint16_t deg;
    Mon4 lcm;
    int i, j;
};

struct Pair4Cmp {
    bool operator()(const Pair4& a, const Pair4& b) const {
        if (a.deg != b.deg) return a.deg > b.deg;
        if (!(a.lcm == b.lcm)) return mon_gt(a.lcm, b.lcm);
        if (a.i != b.i) return a.i > b.i;
        return a.j > b.j;
    }
};

struct SparseRow4 {
    std::vector<std::pair<int, uint32_t>> terms;
};

struct F4Result {
    bool is_unit_ideal;
    bool complete;
    int g_size;
    int min_leads;
};

static F4Result f4_check_solvable(std::vector<Poly4> gens, uint32_t p, int max_deg) {
    std::vector<Poly4> G;
    std::vector<int> reducer_order;
    std::vector<Pair4> pairs;
    Pair4Cmp pcmp;
    bool hit_unit = false;

    auto rebuild_reducer_order = [&]() {
        reducer_order.resize(G.size());
        std::iota(reducer_order.begin(), reducer_order.end(), 0);
        std::sort(reducer_order.begin(), reducer_order.end(), [&](int a, int b) {
            if (G[a][0].m.deg != G[b][0].m.deg) return G[a][0].m.deg < G[b][0].m.deg;
            return G[a].size() < G[b].size();
        });
    };

    auto add_poly = [&](Poly4 f) {
        make_monic(f, p);
        if (f.empty()) return;
        if (f[0].m.deg == 0) {
            hit_unit = true;
            G.push_back(std::move(f));
            return;
        }
        int t = (int)G.size();
        const Mon4 lt_t = f[0].m;
        std::vector<Pair4> new_pairs;
        new_pairs.reserve(pairs.size());
        for (const auto& pr : pairs) {
            if (mon_divides(lt_t, pr.lcm)) {
                Mon4 Li = mon_lcm(G[pr.i][0].m, lt_t);
                Mon4 Lj = mon_lcm(G[pr.j][0].m, lt_t);
                if (!(Li == pr.lcm) && !(Lj == pr.lcm)) continue;
            }
            new_pairs.push_back(pr);
        }
        pairs.swap(new_pairs);

        struct Cand { uint16_t deg; Mon4 L; int i; bool cop; };
        std::vector<Cand> cand;
        cand.reserve(t);
        for (int i = 0; i < t; ++i) {
            Mon4 L = mon_lcm(G[i][0].m, lt_t);
            cand.push_back({L.deg, L, i, mon_coprime(G[i][0].m, lt_t)});
        }
        for (size_t idx = 0; idx < cand.size(); ++idx) {
            bool drop = false;
            for (size_t idx2 = 0; idx2 < cand.size(); ++idx2) {
                if (idx2 == idx) continue;
                if (mon_divides(cand[idx2].L, cand[idx].L)) {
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

    for (auto& g : gens) {
        std::sort(g.begin(), g.end(), [](const Term4& a, const Term4& b) { return mon_gt(a.m, b.m); });
    }
    std::sort(gens.begin(), gens.end(), [](const Poly4& a, const Poly4& b) {
        if (a.empty()) return true;
        if (b.empty()) return false;
        if (a[0].m.deg != b[0].m.deg) return a[0].m.deg < b[0].m.deg;
        return a.size() < b.size();
    });

    auto f4_reduce_batch = [&](std::vector<Poly4>& batch) {
        if (batch.empty() || hit_unit) return;
        std::unordered_map<Mon4, int, Mon4Hash> mon_to_id;
        std::vector<Mon4> id_to_mon;
        std::vector<uint8_t> processed;
        std::vector<std::vector<std::pair<int, uint32_t>>> raw_rows;
        std::vector<uint8_t> is_reducer_row;

        auto get_mon_id = [&](const Mon4& m) -> int {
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

        size_t cursor = 0;
        while (cursor < id_to_mon.size()) {
            size_t end_cur = id_to_mon.size();
            for (; cursor < end_cur; ++cursor) {
                if (processed[cursor]) continue;
                processed[cursor] = 1;
                const Mon4 m = id_to_mon[cursor];
                for (int gi : reducer_order) {
                    if (mon_divides(G[gi][0].m, m)) {
                        Mon4 sm = mon_div(m, G[gi][0].m);
                        std::vector<std::pair<int, uint32_t>> r;
                        r.reserve(G[gi].size());
                        for (const auto& t : G[gi]) r.push_back({get_mon_id(mon_mul(t.m, sm)), t.c});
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
            return mon_gt(id_to_mon[a], id_to_mon[b]);
        });
        std::vector<int> id_to_col(ncols);
        for (int c = 0; c < ncols; ++c) id_to_col[col_order[c]] = c;

        std::vector<SparseRow4> reducers, targets;
        for (size_t ri = 0; ri < raw_rows.size(); ++ri) {
            SparseRow4 sr;
            sr.terms.reserve(raw_rows[ri].size());
            for (auto [mid, coeff] : raw_rows[ri]) sr.terms.push_back({id_to_col[mid], coeff});
            std::sort(sr.terms.begin(), sr.terms.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            if (is_reducer_row[ri]) reducers.push_back(std::move(sr));
            else targets.push_back(std::move(sr));
        }

        std::vector<SparseRow4> piv_storage;
        std::vector<int> piv_idx(ncols, -1);
        for (auto& r : reducers) {
            int pcol = r.terms[0].first;
            if (piv_idx[pcol] == -1) {
                piv_idx[pcol] = (int)piv_storage.size();
                piv_storage.push_back(std::move(r));
            } else {
                targets.push_back(std::move(r));
            }
        }

        std::vector<uint64_t> acc(ncols, 0);
        std::vector<int> nonzero_cols, new_piv_cols;

        for (auto& tr : targets) {
            if (tr.terms.empty()) continue;
            nonzero_cols.clear();
            for (auto [col, coeff] : tr.terms) {
                if (acc[col] == 0) nonzero_cols.push_back(col);
                acc[col] += coeff;
            }
            std::make_heap(nonzero_cols.begin(), nonzero_cols.end(), std::greater<int>());
            SparseRow4 out;
            while (!nonzero_cols.empty()) {
                std::pop_heap(nonzero_cols.begin(), nonzero_cols.end(), std::greater<int>());
                int col = nonzero_cols.back();
                nonzero_cols.pop_back();
                while (!nonzero_cols.empty() && nonzero_cols.front() == col) {
                    std::pop_heap(nonzero_cols.begin(), nonzero_cols.end(), std::greater<int>());
                    nonzero_cols.pop_back();
                }
                uint32_t c = (uint32_t)(acc[col] % p);
                acc[col] = 0;
                if (c == 0) continue;
                int pidx = piv_idx[col];
                if (pidx >= 0) {
                    const SparseRow4& pr = piv_storage[pidx];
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

        std::sort(new_piv_cols.begin(), new_piv_cols.end(), std::greater<int>());
        for (int pcol : new_piv_cols) {
            const SparseRow4& sr = piv_storage[piv_idx[pcol]];
            Poly4 np;
            np.reserve(sr.terms.size());
            for (auto [col, coeff] : sr.terms) np.push_back({id_to_mon[col_order[col]], coeff});
            add_poly(std::move(np));
            if (hit_unit) return;
        }
    };

    for (auto& g : gens) {
        if (g.empty()) continue;
        make_monic(g, p);
        std::vector<Poly4> b;
        b.push_back(std::move(g));
        f4_reduce_batch(b);
        if (hit_unit) return {true, true, (int)G.size(), 1};
    }

    bool complete = true;
    while (!pairs.empty()) {
        uint16_t cur_deg = pairs.front().deg;
        if (cur_deg > max_deg) { complete = false; break; }
        std::vector<Poly4> batch;
        while (!pairs.empty() && pairs.front().deg == cur_deg) {
            std::pop_heap(pairs.begin(), pairs.end(), pcmp);
            Pair4 pr = pairs.back();
            pairs.pop_back();
            const Poly4& g1 = G[pr.i];
            const Poly4& g2 = G[pr.j];
            Mon4 s1 = mon_div(pr.lcm, g1[0].m);
            Mon4 s2 = mon_div(pr.lcm, g2[0].m);
            Poly4 sp;
            sp.reserve(g1.size() + g2.size());
            size_t i1 = 1, i2 = 1;
            while (i1 < g1.size() && i2 < g2.size()) {
                Mon4 m1 = mon_mul(g1[i1].m, s1);
                Mon4 m2 = mon_mul(g2[i2].m, s2);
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
            while (i1 < g1.size()) { sp.push_back({mon_mul(g1[i1].m, s1), g1[i1].c}); ++i1; }
            while (i2 < g2.size()) {
                uint32_t c = g2[i2].c ? (p - g2[i2].c) : 0;
                if (c) sp.push_back({mon_mul(g2[i2].m, s2), c});
                ++i2;
            }
            if (!sp.empty()) batch.push_back(std::move(sp));
        }
        f4_reduce_batch(batch);
        if (hit_unit) return {true, true, (int)G.size(), 1};
    }

    int min_leads = 0;
    for (size_t i = 0; i < G.size(); ++i) {
        bool red = false;
        for (size_t j = 0; j < G.size(); ++j) {
            if (j == i) continue;
            if (mon_divides(G[j][0].m, G[i][0].m) && (!(G[j][0].m == G[i][0].m) || j < i)) {
                red = true; break;
            }
        }
        if (!red) ++min_leads;
    }
    return {false, complete, (int)G.size(), min_leads};
}

// ---------------- Kernel & Lossless R-Definiteness Filter ----------------
static int kernel_mod_p(const int M_A[4][8], int p, int W[4][8]) {
    int A[4][8];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 8; ++c) {
            int v = M_A[r][c] % p;
            if (v < 0) v += p;
            A[r][c] = v;
        }
    }
    int piv_cols[4];
    int rk = 0;
    for (int c = 0; c < 8 && rk < 4; ++c) {
        int piv = -1;
        for (int r = rk; r < 4; ++r) if (A[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = 0; j < 8; ++j) std::swap(A[rk][j], A[piv][j]);
        int iv = (int)mod_pow((uint64_t)A[rk][c], (uint64_t)(p - 2), (uint32_t)p);
        for (int j = 0; j < 8; ++j) A[rk][j] = (int)(((uint64_t)A[rk][j] * iv) % p);
        for (int r = 0; r < 4; ++r) {
            if (r != rk && A[r][c] != 0) {
                int f = A[r][c];
                for (int j = 0; j < 8; ++j) {
                    int v = (int)(((int64_t)A[r][j] - (int64_t)f * A[rk][j]) % p);
                    if (v < 0) v += p;
                    A[r][j] = v;
                }
            }
        }
        piv_cols[rk++] = c;
    }
    if (rk < 4) return rk;
    bool is_piv[8]{};
    for (int r = 0; r < 4; ++r) is_piv[piv_cols[r]] = true;
    int wi = 0;
    for (int c = 0; c < 8; ++c) {
        if (is_piv[c]) continue;
        for (int j = 0; j < 8; ++j) W[wi][j] = 0;
        W[wi][c] = 1;
        for (int r = 0; r < 4; ++r) {
            W[wi][piv_cols[r]] = A[r][c] ? (p - A[r][c]) : 0;
        }
        wi++;
    }
    return 4;
}

template <typename F>
static bool is_strictly_pd4_and_pos_T(const F A[4][4], F q_val, F eps, F* witness_v5 = nullptr) {
    F max_abs = q_val < 0 ? -q_val : q_val;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            F v = A[i][j] < 0 ? -A[i][j] : A[i][j];
            if (v > max_abs) max_abs = v;
        }
    if (max_abs == 0) return false;
    F M[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = A[i][j];
    for (int k = 0; k < 4; ++k) {
        if (M[k][k] <= max_abs * eps) {
            if (witness_v5) {
                witness_v5[4] = 0;
                for (int i = k + 1; i < 4; ++i) witness_v5[i] = 0;
                witness_v5[k] = 1.0;
                for (int i = k - 1; i >= 0; --i) {
                    F s = 0;
                    for (int j = i + 1; j <= k; ++j) s += M[i][j] * witness_v5[j];
                    witness_v5[i] = -s / M[i][i];
                }
            }
            return false;
        }
        for (int i = k + 1; i < 4; ++i) {
            F f = M[i][k] / M[k][k];
            for (int j = k + 1; j < 4; ++j) M[i][j] -= f * M[k][j];
        }
    }
    if (q_val <= max_abs * eps) {
        if (witness_v5) {
            for (int i = 0; i < 4; ++i) witness_v5[i] = 0;
            witness_v5[4] = 1.0;
        }
        return false;
    }
    return true;
}

static bool certify_definite5_f128_lazy(
    const i128 M[4][8], const int piv_cols[4], const int free_cols[8],
    const int64_t qp[6], const double lam[6]
) {
    __float128 W_raw[4][8]{};
    for (int i = 0; i < 4; ++i) {
        int fc = free_cols[i];
        W_raw[i][fc] = 1.0;
        for (int r = 0; r < 4; ++r) {
            W_raw[i][piv_cols[r]] = -(__float128)M[r][fc] / (__float128)M[r][piv_cols[r]];
        }
    }
    __float128 M4[4][4]{}, qv = 0;
    for (int k = 0; k < 6; ++k) {
        if (lam[k] == 0.0) continue;
        __float128 l = (__float128)lam[k];
        qv += l * (__float128)qp[k];
        for (int i = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) {
                __float128 s = 0;
                for (int b1 = 0; b1 < 8; ++b1)
                    for (int b2 = 0; b2 < 8; ++b2)
                        s += W_raw[i][b1] * (__float128)Q_MINUS[k][b1][b2] * W_raw[j][b2];
                M4[i][j] += l * s;
            }
        }
    }
    for (int i = 0; i < 4; ++i) for (int j = 0; j < i; ++j) M4[i][j] = M4[j][i];
    if (is_strictly_pd4_and_pos_T<__float128>(M4, qv, (__float128)1e-18)) return true;
    __float128 neg[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) neg[i][j] = -M4[i][j];
    return is_strictly_pd4_and_pos_T<__float128>(neg, -qv, (__float128)1e-18);
}

// Fast exact kernel + lossless R-definiteness filter (double screen + lazy __float128 certify)
static int exact_kernel_and_real_filter(
    const int M_A[4][8], const int A_vec[6], const int64_t qp[6],
    int min_md, int& out_rk, int& out_max_dist
) {
    i128 M[4][8];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 8; ++c)
            M[r][c] = M_A[r][c];
    int piv_cols[4];
    int rk = 0;
    for (int c = 0; c < 8 && rk < 4; ++c) {
        int piv = -1;
        for (int r = rk; r < 4; ++r) if (M[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = 0; j < 8; ++j) std::swap(M[rk][j], M[piv][j]);
        for (int r = 0; r < 4; ++r) {
            if (r != rk && M[r][c] != 0) {
                i128 piv_v = M[rk][c];
                i128 f = M[r][c];
                for (int j = 0; j < 8; ++j) M[r][j] = M[r][j] * piv_v - f * M[rk][j];
            }
        }
        piv_cols[rk++] = c;
    }
    out_rk = rk;

    bool is_piv[8]{};
    for (int r = 0; r < rk; ++r) is_piv[piv_cols[r]] = true;
    int free_cols[8];
    int dim_w = 0;
    for (int c = 0; c < 8; ++c) if (!is_piv[c]) free_cols[dim_w++] = c;

    if (min_md > 0 || rk < 4) {
        i128 W_int[8][8]{};
        for (int i = 0; i < dim_w; ++i) {
            int fc = free_cols[i];
            i128 prod = 1;
            for (int r = 0; r < rk; ++r) {
                if (M[r][fc] != 0) {
                    i128 d = M[r][piv_cols[r]];
                    if (d < 0) d = -d;
                    i128 g = gcd128(prod, d);
                    prod = (prod / g) * d;
                }
            }
            W_int[i][fc] = prod;
            for (int r = 0; r < rk; ++r) {
                if (M[r][fc] != 0) {
                    W_int[i][piv_cols[r]] = -M[r][fc] * (prod / M[r][piv_cols[r]]);
                }
            }
        }
        std::array<std::array<i128, 9>, 25> sigs{};
        for (int cell = 0; cell < 25; ++cell) {
            i128 sa = 0;
            for (int a = 0; a < 6; ++a) sa += (i128)A_vec[a] * V_CENTRO_BASIS[a][cell];
            sigs[cell][0] = sa;
            for (int i = 0; i < dim_w; ++i) {
                i128 sb = 0;
                for (int b = 0; b < 8; ++b) sb += W_int[i][b] * V_SKEW_BASIS[b][cell];
                sigs[cell][1 + i] = sb;
            }
        }
        std::sort(sigs.begin(), sigs.end());
        out_max_dist = (int)(std::unique(sigs.begin(), sigs.end()) - sigs.begin());
        if (rk < 4) return -1;
        if (out_max_dist < min_md) return 0;
    } else {
        out_max_dist = 25;
    }

    // Build double versions of H_k
    double W_d[4][8]{};
    for (int i = 0; i < 4; ++i) {
        int fc = free_cols[i];
        W_d[i][fc] = 1.0;
        for (int r = 0; r < 4; ++r) {
            W_d[i][piv_cols[r]] = -(double)M[r][fc] / (double)M[r][piv_cols[r]];
        }
    }

    double D4[6][4][4]{}, Dq[6]{};
    for (int k = 0; k < 6; ++k) {
        Dq[k] = (double)qp[k];
        double tmp[8]{};
        for (int i = 0; i < 4; ++i) {
            for (int b1 = 0; b1 < 8; ++b1) {
                double s = 0;
                for (int b2 = 0; b2 < 8; ++b2) s += (double)Q_MINUS[k][b1][b2] * W_d[i][b2];
                tmp[b1] = s;
            }
            for (int j = i; j < 4; ++j) {
                double s = 0;
                for (int b1 = 0; b1 < 8; ++b1) s += W_d[j][b1] * tmp[b1];
                D4[k][i][j] = D4[k][j][i] = s;
            }
        }
        double lam[6]{}; lam[k] = 1.0;
        double neg[4][4];
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) neg[i][j] = -D4[k][i][j];
        if (is_strictly_pd4_and_pos_T<double>(D4[k], Dq[k], 1e-12) ||
            is_strictly_pd4_and_pos_T<double>(neg, -Dq[k], 1e-12)) {
            if (certify_definite5_f128_lazy(M, piv_cols, free_cols, qp, lam)) return 0;
        }
    }

    // Fast double pairwise screening + lazy __float128 certification
    static const int C_PAIR[6][2] = {{1,1},{1,-1},{1,2},{1,-2},{2,1},{2,-1}};
    for (int a = 0; a < 6; ++a) {
        for (int b = a + 1; b < 6; ++b) {
            for (int ci = 0; ci < 6; ++ci) {
                double comb[4][4], neg[4][4];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) {
                        comb[i][j] = C_PAIR[ci][0] * D4[a][i][j] + C_PAIR[ci][1] * D4[b][i][j];
                        neg[i][j] = -comb[i][j];
                    }
                double cq = C_PAIR[ci][0] * Dq[a] + C_PAIR[ci][1] * Dq[b];
                if (is_strictly_pd4_and_pos_T<double>(comb, cq, 1e-12) ||
                    is_strictly_pd4_and_pos_T<double>(neg, -cq, 1e-12)) {
                    double lam[6]{};
                    lam[a] = C_PAIR[ci][0];
                    lam[b] = C_PAIR[ci][1];
                    if (certify_definite5_f128_lazy(M, piv_cols, free_cols, qp, lam)) return 0;
                }
            }
        }
    }

    // Fast double Cholesky-witness perceptron + lazy __float128 certification
    double N4[6][4][4]{}, Nq[6]{};
    for (int k = 0; k < 6; ++k) {
        double fn2 = Dq[k] * Dq[k];
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) fn2 += D4[k][i][j] * D4[k][i][j];
        double fn = std::sqrt(fn2);
        if (fn > 0) {
            double inv = 1.0 / fn;
            Nq[k] = Dq[k] * inv;
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) N4[k][i][j] = D4[k][i][j] * inv;
        }
    }
    double lam[6]{};
    for (int k = 0; k < 6; ++k) lam[k] = (Nq[k] >= 0 ? 1.0 : -1.0);
    for (int iter = 0; iter < 24; ++iter) {
        double cur4[4][4]{}, curq = 0;
        for (int k = 0; k < 6; ++k) {
            curq += lam[k] * Nq[k];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) cur4[i][j] += lam[k] * N4[k][i][j];
        }
        double w[5]{};
        if (is_strictly_pd4_and_pos_T<double>(cur4, curq, 1e-12, w)) {
            double lam_orig[6]{};
            for (int k = 0; k < 6; ++k) {
                double fn2 = Dq[k] * Dq[k];
                for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) fn2 += D4[k][i][j] * D4[k][i][j];
                double fn = std::sqrt(fn2);
                lam_orig[k] = (fn > 0) ? (lam[k] / fn) : 0.0;
            }
            if (certify_definite5_f128_lazy(M, piv_cols, free_cols, qp, lam_orig)) return 0;
            break;
        }
        double wn2 = 0;
        for (int i = 0; i < 5; ++i) wn2 += w[i] * w[i];
        double invw = 1.0 / wn2;
        double lnorm2 = 0;
        for (int k = 0; k < 6; ++k) {
            double val = w[4] * w[4] * Nq[k];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    val += w[i] * N4[k][i][j] * w[j];
            lam[k] += val * invw;
            lnorm2 += lam[k] * lam[k];
        }
        if (lnorm2 > 0) {
            double invl = 1.0 / std::sqrt(lnorm2);
            for (int k = 0; k < 6; ++k) lam[k] *= invl;
        }
    }
    return 1;
}

static bool is_canonical_A(const int A[6]) {
    int max_a = 0, sum_a = 0;
    for (int i = 0; i < 6; ++i) {
        int a = std::abs(A[i]);
        if (a > max_a) max_a = a;
        sum_a += a;
    }
    for (int g = 0; g < NUM_CENT_A; ++g) {
        int img[6];
        for (int i = 0; i < 6; ++i) {
            int s = 0;
            for (int j = 0; j < 6; ++j) s += CENT_A_MATS[g][i][j] * A[j];
            img[i] = s;
        }
        int fnz = 0;
        for (int i = 0; i < 6; ++i) if (img[i] != 0) { fnz = img[i]; break; }
        if (fnz < 0) for (int i = 0; i < 6; ++i) img[i] = -img[i];

        int imax = 0, isum = 0;
        for (int i = 0; i < 6; ++i) {
            int a = std::abs(img[i]);
            if (a > imax) imax = a;
            isum += a;
        }
        if (imax != max_a) { if (imax < max_a) return false; continue; }
        if (isum != sum_a) { if (isum < sum_a) return false; continue; }
        for (int i = 0; i < 6; ++i) {
            if (img[i] != A[i]) {
                if (img[i] < A[i]) return false;
                break;
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    int H = (argc > 1) ? std::atoi(argv[1]) : 6;
    int min_md = (argc > 2) ? std::atoi(argv[2]) : 25;
    int min_H = (argc > 3) ? std::atoi(argv[3]) : 0;
    uint32_t p_f4 = (argc > 4) ? (uint32_t)std::atoi(argv[4]) : 1000003U;
    int max_deg = (argc > 5) ? std::atoi(argv[5]) : 12;
    int log_rd = (argc > 6) ? std::atoi(argv[6]) : 1;

    auto t0 = std::chrono::steady_clock::now();

    uint64_t total_prim = 0, total_canon = 0, cnt_rank_drop = 0;
    uint64_t cnt_md_rej = 0, cnt_real_rej = 0, cnt_mac_rej = 0, cnt_f4_ran = 0, cnt_candidates = 0;

    for (int a0 = 0; a0 <= H; ++a0) {
        for (int a1 = -H; a1 <= H; ++a1) {
            if (a0 == 0 && a1 < 0) continue;
            for (int a2 = -H; a2 <= H; ++a2) {
                if (a0 == 0 && a1 == 0 && a2 < 0) continue;
                for (int a3 = -H; a3 <= H; ++a3) {
                    if (a0 == 0 && a1 == 0 && a2 == 0 && a3 < 0) continue;
                    for (int a4 = -H; a4 <= H; ++a4) {
                        if (a0 == 0 && a1 == 0 && a2 == 0 && a3 == 0 && a4 < 0) continue;
                        for (int a5 = -H; a5 <= H; ++a5) {
                            if (a0 == 0 && a1 == 0 && a2 == 0 && a3 == 0 && a4 == 0 && a5 <= 0) continue;
                            if (min_H > 0) {
                                int ma = std::max({a0, std::abs(a1), std::abs(a2), std::abs(a3), std::abs(a4), std::abs(a5)});
                                if (ma < min_H) continue;
                            }
                            int g = std::gcd(a0, std::gcd(std::abs(a1), std::gcd(std::abs(a2), std::gcd(std::abs(a3), std::gcd(std::abs(a4), std::abs(a5))))));
                            if (g != 1) continue;
                            ++total_prim;

                            int A[6] = {a0, a1, a2, a3, a4, a5};
                            if (!is_canonical_A(A)) continue;
                            ++total_canon;

                            int M_A[4][8];
                            for (int r = 0; r < 4; ++r) {
                                for (int b = 0; b < 8; ++b) {
                                    int s = 0;
                                    for (int a = 0; a < 6; ++a) s += M_LIN[r][b][a] * A[a];
                                    M_A[r][b] = s;
                                }
                            }

                            int64_t qp[6];
                            for (int k = 0; k < 6; ++k) {
                                int64_t s = 0;
                                for (int i = 0; i < 6; ++i)
                                    for (int j = 0; j < 6; ++j)
                                        s += (int64_t)A[i] * Q_PLUS[k][i][j] * A[j];
                                qp[k] = s;
                            }

                            int rk = 0, md = 0;
                            int r_res = exact_kernel_and_real_filter(M_A, A, qp, min_md, rk, md);
                            if (r_res < 0) {
                                ++cnt_rank_drop;
                                if (log_rd >= 2 || (log_rd == 1 && md >= min_md)) {
                                    std::cout << "RANK_DROP A=[" << a0 << "," << a1 << "," << a2 << "," << a3 << "," << a4 << "," << a5
                                              << "] rk=" << rk << " md=" << md << "\n";
                                }
                                continue;
                            }
                            if (r_res == 0) {
                                if (md < min_md) ++cnt_md_rej;
                                else ++cnt_real_rej;
                                continue;
                            }

                            int W_fp[4][8];
                            if (kernel_mod_p(M_A, (int)p_f4, W_fp) < 4) {
                                ++cnt_candidates;
                                std::cout << "CANDIDATE_RANK_MOD_P A=[" << a0 << "," << a1 << "," << a2 << "," << a3 << "," << a4 << "," << a5 << "] md=" << md << "\n";
                                continue;
                            }

                            // Build dense 6 x 11 quadrics over F_p
                            uint32_t q_dense[6][11]{};
                            for (int k = 0; k < 6; ++k) {
                                int qi = 0;
                                int64_t tmp[8]{};
                                for (int i = 0; i < 4; ++i) {
                                    for (int b1 = 0; b1 < 8; ++b1) {
                                        int64_t s = 0;
                                        for (int b2 = 0; b2 < 8; ++b2) s += (int64_t)Q_MINUS[k][b1][b2] * W_fp[i][b2];
                                        tmp[b1] = s % p_f4;
                                    }
                                    for (int j = i; j < 4; ++j) {
                                        int64_t s = 0;
                                        for (int b1 = 0; b1 < 8; ++b1) s += (int64_t)W_fp[j][b1] * tmp[b1];
                                        if (i != j) s *= 2;
                                        s %= p_f4;
                                        if (s < 0) s += p_f4;
                                        q_dense[k][qi++] = (uint32_t)s;
                                    }
                                }
                                int64_t qpv = qp[k] % p_f4;
                                if (qpv < 0) qpv += p_f4;
                                q_dense[k][10] = (uint32_t)qpv;
                            }

                            // Fast lossless Macaulay deg<=4 pre-filter
                            if (macaulay_deg4_proves_unit(q_dense, p_f4)) {
                                ++cnt_mac_rej;
                                continue;
                            }

                            // Fallback to exact F4
                            ++cnt_f4_ran;
                            std::vector<Poly4> gens(6);
                            for (int k = 0; k < 6; ++k) {
                                Poly4 poly;
                                int qi = 0;
                                for (int i = 0; i < 4; ++i) {
                                    for (int j = i; j < 4; ++j) {
                                        uint32_t c = q_dense[k][qi++];
                                        if (c) {
                                            Mon4 m{}; m.e[i] += 1; m.e[j] += 1; m.deg = 2;
                                            poly.push_back({m, c});
                                        }
                                    }
                                }
                                if (q_dense[k][10]) {
                                    Mon4 m{}; m.deg = 0;
                                    poly.push_back({m, q_dense[k][10]});
                                }
                                gens[k] = std::move(poly);
                            }

                            F4Result res = f4_check_solvable(std::move(gens), p_f4, max_deg);
                            if (!res.is_unit_ideal) {
                                ++cnt_candidates;
                                std::cout << "CANDIDATE A=[" << a0 << "," << a1 << "," << a2 << "," << a3 << "," << a4 << "," << a5 << "]"
                                          << " md=" << md
                                          << " complete=" << (res.complete ? 1 : 0)
                                          << " G=" << res.g_size << " min_leads=" << res.min_leads
                                          << " Qp=[" << qp[0] << "," << qp[1] << "," << qp[2] << "," << qp[3] << "," << qp[4] << "," << qp[5] << "]\n";
                            }
                        }
                    }
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "DONE H=" << H << " min_H=" << min_H << " min_md=" << min_md << " p_f4=" << p_f4 << " time=" << dt << "s\n"
              << "  total_prim=" << total_prim << " canon_orbits=" << total_canon
              << " rank_drop=" << cnt_rank_drop
              << " md_rej=" << cnt_md_rej << " real_rej=" << cnt_real_rej
              << " mac_rej=" << cnt_mac_rej << " f4_ran=" << cnt_f4_ran
              << " CANDIDATES=" << cnt_candidates << "\n";
    return 0;
}
