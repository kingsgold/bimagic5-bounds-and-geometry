// Round 5 Track A - Task 2:
// Small-B / Unbounded-A Constructive Hunter in P^4 = P(U_pi^-).
// Enumerates symmetry-broken primitive B in [-H, H]^5 (mod 16-elem centralizer C_{G32}(tau_pi)),
// skips rank-drop (rank M_col(B) <= 4) and L1/L2 (Q^-(B) == 0),
// computes W_4(B) = ker M_col(B), applies lossless R-definiteness and F_3/F_5 filters,
// then runs exact in-process F4 Groebner basis over F_1000003 for c0 = 1 (4 variables, 5 quadrics).
// Any B where 1 is NOT in <Q_k^W(t) + q_k^-> is printed as a CANDIDATE for exact Q-solving!

#include "split95_tables.hpp"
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
    return {{(uint8_t)(a.e[0]+b.e[0]), (uint8_t)(a.e[1]+b.e[1]),
             (uint8_t)(a.e[2]+b.e[2]), (uint8_t)(a.e[3]+b.e[3])},
            (uint16_t)(a.deg + b.deg)};
}

static inline Mon4 mon_div(const Mon4& b, const Mon4& a) {
    return {{(uint8_t)(b.e[0]-a.e[0]), (uint8_t)(b.e[1]-a.e[1]),
             (uint8_t)(b.e[2]-a.e[2]), (uint8_t)(b.e[3]-a.e[3])},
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
    std::vector<Mon4> leads;
};

// Returns true as soon as 1 is found in ideal (is_unit_ideal = true)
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
        if (hit_unit) return {true, true, (int)G.size(), 1, {Mon4{{0,0,0,0}, 0}}};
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
        if (hit_unit) return {true, true, (int)G.size(), 1, {Mon4{{0,0,0,0}, 0}}};
    }

    std::vector<Mon4> leads;
    for (size_t i = 0; i < G.size(); ++i) {
        bool red = false;
        for (size_t j = 0; j < G.size(); ++j) {
            if (j == i) continue;
            if (mon_divides(G[j][0].m, G[i][0].m) && (!(G[j][0].m == G[i][0].m) || j < i)) {
                red = true; break;
            }
        }
        if (!red) leads.push_back(G[i][0].m);
    }
    return {false, complete, (int)G.size(), (int)leads.size(), std::move(leads)};
}

// ---------------- Mod-p Kernel & Pre-filters ----------------
static int kernel_mod_p(const int M_colB[5][9], int p, int W[4][9]) {
    int inv[64];
    int A[5][9];
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 9; ++c) {
            int v = M_colB[r][c] % p;
            if (v < 0) v += p;
            A[r][c] = v;
        }
    }
    int piv_cols[5];
    int rk = 0;
    for (int c = 0; c < 9 && rk < 5; ++c) {
        int piv = -1;
        for (int r = rk; r < 5; ++r) if (A[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = 0; j < 9; ++j) std::swap(A[rk][j], A[piv][j]);
        int iv = (int)mod_pow((uint64_t)A[rk][c], (uint64_t)(p - 2), (uint32_t)p);
        for (int j = 0; j < 9; ++j) A[rk][j] = (int)(((uint64_t)A[rk][j] * iv) % p);
        for (int r = 0; r < 5; ++r) {
            if (r != rk && A[r][c] != 0) {
                int f = A[r][c];
                for (int j = 0; j < 9; ++j) {
                    int v = (int)(((int64_t)A[r][j] - (int64_t)f * A[rk][j]) % p);
                    if (v < 0) v += p;
                    A[r][j] = v;
                }
            }
        }
        piv_cols[rk++] = c;
    }
    if (rk < 5) return rk;
    bool is_piv[9]{};
    for (int r = 0; r < 5; ++r) is_piv[piv_cols[r]] = true;
    int wi = 0;
    for (int c = 0; c < 9; ++c) {
        if (is_piv[c]) continue;
        for (int j = 0; j < 9; ++j) W[wi][j] = 0;
        W[wi][c] = 1;
        for (int r = 0; r < 5; ++r) {
            int v = A[r][c] ? (p - A[r][c]) : 0;
            W[wi][piv_cols[r]] = v;
        }
        wi++;
    }
    (void)inv;
    return 5;
}

static bool has_fp_solution(const int M_colB[5][9], const int64_t qm[5], int p) {
    int W[4][9];
    if (kernel_mod_p(M_colB, p, W) < 5) return true; // lossless skip if rank drops mod p

    int QW[5][4][4];
    int qm_p[5];
    for (int k = 0; k < 5; ++k) {
        int qmv = (int)(qm[k] % p);
        if (qmv < 0) qmv += p;
        qm_p[k] = qmv;
        for (int i = 0; i < 4; ++i) {
            int tmp[9]{};
            for (int a1 = 0; a1 < 9; ++a1) {
                int s = 0;
                for (int a2 = 0; a2 < 9; ++a2) s += Q_PLUS[k][a1][a2] * W[i][a2];
                tmp[a1] = s % p;
            }
            for (int j = i; j < 4; ++j) {
                int s = 0;
                for (int a1 = 0; a1 < 9; ++a1) s += W[j][a1] * tmp[a1];
                s %= p; if (s < 0) s += p;
                QW[k][i][j] = QW[k][j][i] = s;
            }
        }
    }

    // Iterate all points in P^4(F_p): (t0, t1, t2, t3, c0)
    for (int lead = 0; lead < 5; ++lead) {
        int x[5] = {0,0,0,0,0};
        x[lead] = 1;
        bool found = false;
        auto rec = [&](auto& self, int idx) -> void {
            if (found) return;
            if (idx == 5) {
                int c0sq = (x[4] * x[4]) % p;
                for (int k = 0; k < 5; ++k) {
                    int val = (qm_p[k] * c0sq) % p;
                    for (int i = 0; i < 4; ++i) {
                        val += (QW[k][i][i] * x[i] * x[i]);
                        for (int j = i + 1; j < 4; ++j) {
                            val += 2 * QW[k][i][j] * x[i] * x[j];
                        }
                    }
                    if (val % p != 0) return;
                }
                found = true;
                return;
            }
            for (int v = 0; v < p; ++v) {
                x[idx] = v;
                self(self, idx + 1);
                if (found) return;
            }
        };
        rec(rec, lead + 1);
        if (found) return true;
    }
    return false;
}

// Check if a 4x4 real symmetric matrix is strictly positive definite (conservative __float128 Sylvester minors)
static bool is_strictly_pd(__float128 A[4][4]) {
    __float128 max_abs = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            __float128 v = A[i][j] < 0 ? -A[i][j] : A[i][j];
            if (v > max_abs) max_abs = v;
        }
    if (max_abs == 0) return false;

    // Leading principal minors via bare Gaussian pivot without row swaps
    __float128 M[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = A[i][j];
    for (int k = 0; k < 4; ++k) {
        if (M[k][k] <= max_abs * (__float128)1e-18) return false;
        for (int i = k + 1; i < 4; ++i) {
            __float128 f = M[i][k] / M[k][k];
            for (int j = k + 1; j < 4; ++j) M[i][j] -= f * M[k][j];
        }
    }
    return true;
}

static bool real_definite_obstructed(const int M_colB[5][9], const int64_t qm[5]) {
    // Compute exact __int128 kernel basis W[4][9] over Q via integer Gaussian elimination
    i128 A[5][9];
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 9; ++c)
            A[r][c] = M_colB[r][c];
    int piv_cols[5];
    int rk = 0;
    for (int c = 0; c < 9 && rk < 5; ++c) {
        int piv = -1;
        for (int r = rk; r < 5; ++r) if (A[r][c] != 0) { piv = r; break; }
        if (piv < 0) continue;
        if (piv != rk) for (int j = 0; j < 9; ++j) std::swap(A[rk][j], A[piv][j]);
        for (int r = 0; r < 5; ++r) {
            if (r != rk && A[r][c] != 0) {
                i128 piv_v = A[rk][c];
                i128 f = A[r][c];
                for (int j = 0; j < 9; ++j) A[r][j] = A[r][j] * piv_v - f * A[rk][j];
            }
        }
        piv_cols[rk++] = c;
    }
    if (rk < 5) return false;

    bool is_piv[9]{};
    for (int r = 0; r < 5; ++r) is_piv[piv_cols[r]] = true;
    __float128 W[4][9]{};
    int wi = 0;
    for (int c = 0; c < 9; ++c) {
        if (is_piv[c]) continue;
        W[wi][c] = 1.0;
        for (int r = 0; r < 5; ++r) {
            W[wi][piv_cols[r]] = -(__float128)A[r][c] / (__float128)A[r][piv_cols[r]];
        }
        wi++;
    }

    for (int k = 0; k < 5; ++k) {
        if (qm[k] == 0) continue;
        __float128 sgn = (qm[k] > 0) ? 1.0 : -1.0;
        __float128 S[4][4]{};
        for (int i = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) {
                __float128 val = 0;
                for (int a1 = 0; a1 < 9; ++a1)
                    for (int a2 = 0; a2 < 9; ++a2)
                        val += W[i][a1] * (__float128)Q_PLUS[k][a1][a2] * W[j][a2];
                S[i][j] = S[j][i] = sgn * val;
            }
        }
        if (is_strictly_pd(S)) return true;
    }
    return false;
}

// ---------------- Canonical Centralizer Check ----------------
static bool is_canonical_B(const int B[5]) {
    int max_a = 0, sum_a = 0;
    for (int i = 0; i < 5; ++i) {
        int a = std::abs(B[i]);
        if (a > max_a) max_a = a;
        sum_a += a;
    }
    for (int g = 0; g < 16; ++g) {
        int img[5];
        for (int i = 0; i < 5; ++i) {
            int s = 0;
            for (int j = 0; j < 5; ++j) s += CENT_B_MATS[g][i][j] * B[j];
            img[i] = s;
        }
        // Orient first nonzero > 0
        int fnz = 0;
        for (int i = 0; i < 5; ++i) if (img[i] != 0) { fnz = img[i]; break; }
        if (fnz < 0) for (int i = 0; i < 5; ++i) img[i] = -img[i];

        int imax = 0, isum = 0;
        for (int i = 0; i < 5; ++i) {
            int a = std::abs(img[i]);
            if (a > imax) imax = a;
            isum += a;
        }
        if (imax != max_a) { if (imax < max_a) return false; continue; }
        if (isum != sum_a) { if (isum < sum_a) return false; continue; }
        for (int i = 0; i < 5; ++i) {
            if (img[i] != B[i]) {
                if (img[i] < B[i]) return false;
                break;
            }
        }
    }
    return true;
}

int main(int argc, char** argv) {
    int H = (argc > 1) ? std::atoi(argv[1]) : 10;
    uint32_t p_f4 = (argc > 2) ? (uint32_t)std::atoi(argv[2]) : 1000003U;
    int max_deg = (argc > 3) ? std::atoi(argv[3]) : 12;

    auto t0 = std::chrono::steady_clock::now();

    uint64_t total_prim = 0;
    uint64_t total_canon = 0;
    uint64_t cnt_rank_drop = 0;
    uint64_t cnt_l1_l2 = 0;
    uint64_t cnt_real_rej = 0;
    uint64_t cnt_f3_rej = 0;
    uint64_t cnt_f5_rej = 0;
    uint64_t cnt_f4_ran = 0;
    uint64_t cnt_candidates = 0;

    for (int b0 = 0; b0 <= H; ++b0) {
        for (int b1 = -H; b1 <= H; ++b1) {
            if (b0 == 0 && b1 < 0) continue;
            for (int b2 = -H; b2 <= H; ++b2) {
                if (b0 == 0 && b1 == 0 && b2 < 0) continue;
                for (int b3 = -H; b3 <= H; ++b3) {
                    if (b0 == 0 && b1 == 0 && b2 == 0 && b3 < 0) continue;
                    for (int b4 = -H; b4 <= H; ++b4) {
                        if (b0 == 0 && b1 == 0 && b2 == 0 && b3 == 0 && b4 <= 0) continue;
                        int g = std::gcd(std::abs(b0), std::gcd(std::abs(b1), std::gcd(std::abs(b2), std::gcd(std::abs(b3), std::abs(b4)))));
                        if (g != 1) continue;
                        ++total_prim;

                        int B[5] = {b0, b1, b2, b3, b4};
                        if (!is_canonical_B(B)) continue;
                        ++total_canon;

                        // Build M_col(B)
                        int M_colB[5][9];
                        for (int r = 0; r < 5; ++r) {
                            for (int a = 0; a < 9; ++a) {
                                int s = 0;
                                for (int c = 0; c < 5; ++c) s += M_COL[r][a][c] * B[c];
                                M_colB[r][a] = s;
                            }
                        }

                        // Compute q_minus(B)
                        int64_t qm[5];
                        bool all_qm_zero = true;
                        for (int k = 0; k < 5; ++k) {
                            int64_t s = 0;
                            for (int i = 0; i < 5; ++i)
                                for (int j = 0; j < 5; ++j)
                                    s += (int64_t)B[i] * Q_MINUS[k][i][j] * B[j];
                            qm[k] = s;
                            if (s != 0) all_qm_zero = false;
                        }
                        if (all_qm_zero) { ++cnt_l1_l2; continue; }

                        // Kernel mod p_f4 (and rank check)
                        int W_fp[4][9];
                        int rk_fp = kernel_mod_p(M_colB, (int)p_f4, W_fp);
                        if (rk_fp < 5) {
                            // Check exact integer rank via second prime 1000033 to distinguish true rank-drop vs mod p_f4 luck
                            int W2[4][9];
                            if (kernel_mod_p(M_colB, 1000033, W2) < 5) {
                                ++cnt_rank_drop;
                                continue;
                            }
                            // Rare case where p_f4 divides all 5x5 minors: fall through as candidate!
                            ++cnt_candidates;
                            std::cout << "CANDIDATE_RANK_MOD_P B=[" << b0 << "," << b1 << "," << b2 << "," << b3 << "," << b4 << "]\n";
                            continue;
                        }

                        // Filter 1: F_3 lossless check
                        if (!has_fp_solution(M_colB, qm, 3)) { ++cnt_f3_rej; continue; }
                        // Filter 2: F_5 lossless check
                        if (!has_fp_solution(M_colB, qm, 5)) { ++cnt_f5_rej; continue; }
                        // Filter 3: R-definiteness lossless check
                        if (real_definite_obstructed(M_colB, qm)) { ++cnt_real_rej; continue; }

                        // Build 5 quadrics mod p_f4 for c0 = 1
                        ++cnt_f4_ran;
                        std::vector<Poly4> gens(5);
                        for (int k = 0; k < 5; ++k) {
                            Poly4 poly;
                            for (int i = 0; i < 4; ++i) {
                                int64_t tmp[9]{};
                                for (int a1 = 0; a1 < 9; ++a1) {
                                    int64_t s = 0;
                                    for (int a2 = 0; a2 < 9; ++a2) s += (int64_t)Q_PLUS[k][a1][a2] * W_fp[i][a2];
                                    tmp[a1] = s % p_f4;
                                }
                                for (int j = i; j < 4; ++j) {
                                    int64_t s = 0;
                                    for (int a1 = 0; a1 < 9; ++a1) s += (int64_t)W_fp[j][a1] * tmp[a1];
                                    if (i != j) s *= 2;
                                    s %= p_f4;
                                    if (s < 0) s += p_f4;
                                    if (s != 0) {
                                        Mon4 m{};
                                        m.e[i] += 1; m.e[j] += 1; m.deg = 2;
                                        poly.push_back({m, (uint32_t)s});
                                    }
                                }
                            }
                            int64_t qmv = qm[k] % p_f4;
                            if (qmv < 0) qmv += p_f4;
                            if (qmv != 0) {
                                Mon4 m{}; m.deg = 0;
                                poly.push_back({m, (uint32_t)qmv});
                            }
                            gens[k] = std::move(poly);
                        }

                        F4Result res = f4_check_solvable(std::move(gens), p_f4, max_deg);
                        if (!res.is_unit_ideal) {
                            ++cnt_candidates;
                            std::cout << "CANDIDATE B=[" << b0 << "," << b1 << "," << b2 << "," << b3 << "," << b4 << "]"
                                      << " complete=" << (res.complete ? 1 : 0)
                                      << " G=" << res.g_size << " min_leads=" << res.min_leads
                                      << " Qm=[" << qm[0] << "," << qm[1] << "," << qm[2] << "," << qm[3] << "," << qm[4] << "]\n";
                        }
                    }
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "DONE H=" << H << " p_f4=" << p_f4 << " time=" << dt << "s\n"
              << "  total_prim=" << total_prim << " canon_orbits=" << total_canon
              << " rank_drop=" << cnt_rank_drop << " L1_L2=" << cnt_l1_l2
              << " f3_rej=" << cnt_f3_rej << " f5_rej=" << cnt_f5_rej
              << " real_rej=" << cnt_real_rej << " f4_ran=" << cnt_f4_ran
              << " CANDIDATES=" << cnt_candidates << "\n";
    return 0;
}
