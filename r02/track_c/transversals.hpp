#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

struct Mask120 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    inline void set(int idx) {
        if (idx < 64) lo |= (1ULL << idx);
        else hi |= (1ULL << (idx - 64));
    }
    inline bool test(int idx) const {
        if (idx < 64) return (lo >> idx) & 1ULL;
        return (hi >> (idx - 64)) & 1ULL;
    }
    inline bool any() const { return (lo | hi) != 0; }
};

struct TransversalTables {
    std::array<std::array<int, 5>, 120> perms{};
    std::array<Mask120, 120> adj_221{};
    std::array<Mask120, 120> adj_41{};
    // List of (i, j) pairs with i < j and adj_221[i].test(j) -> 120 * 15 / 2 = 900 pairs
    std::vector<std::pair<int, int>> pairs_221;
};

inline TransversalTables build_transversal_tables() {
    TransversalTables T;
    std::array<int, 5> p = {0, 1, 2, 3, 4};
    int idx = 0;
    do {
        T.perms[idx++] = p;
    } while (std::next_permutation(p.begin(), p.end()));

    for (int i = 0; i < 120; ++i) {
        for (int j = 0; j < 120; ++j) {
            if (i == j) continue;
            int inv2[5];
            for (int r = 0; r < 5; ++r) inv2[T.perms[j][r]] = r;
            int q[5];
            int fp = 0;
            for (int r = 0; r < 5; ++r) {
                q[r] = inv2[T.perms[i][r]];
                if (q[r] == r) fp++;
            }
            if (fp != 1) continue;
            bool is_inv = true;
            for (int r = 0; r < 5; ++r) {
                if (q[q[r]] != r) { is_inv = false; break; }
            }
            if (is_inv) {
                T.adj_221[i].set(j);
                if (i < j) T.pairs_221.emplace_back(i, j);
            } else {
                T.adj_41[i].set(j);
            }
        }
    }
    return T;
}

inline void permute_221_to_diags(const TransversalTables& T, int i, int j,
                                 const int64_t g[25], int64_t out[25]) {
    const auto& p1 = T.perms[i];
    const auto& p2 = T.perms[j];
    int inv2[5];
    for (int r = 0; r < 5; ++r) inv2[p2[r]] = r;
    int q[5];
    for (int r = 0; r < 5; ++r) q[r] = inv2[p1[r]];

    int r_star = -1;
    int cyc_a[2], cyc_b[2], nc = 0;
    bool used[5] = {false};
    for (int r = 0; r < 5; ++r) {
        if (q[r] == r) {
            r_star = r;
            used[r] = true;
        } else if (!used[r]) {
            cyc_a[nc] = r;
            cyc_b[nc] = q[r];
            used[r] = true;
            used[q[r]] = true;
            nc++;
        }
    }
    int row_p[5] = {cyc_a[0], cyc_a[1], r_star, cyc_b[1], cyc_b[0]};
    int col_p[5];
    for (int r = 0; r < 5; ++r) col_p[r] = p1[row_p[r]];

    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c)
            out[r * 5 + c] = g[row_p[r] * 5 + col_p[c]];
}

struct TransversalEval {
    int best_matches = 20;   // out of 24 (assuming rows+cols are 20/20)
    int best_s1_matches = 10;
    int best_s2_matches = 10;
    int best_p1 = 0;
    int best_p2 = 0;
    int64_t min_s1_gap = (1LL << 60);
    int64_t min_s2_gap = (1LL << 60);
    bool has_41_ge23 = false;
    int best_41_matches = 20;
};

// Evaluate all 120 transversals on a 20/20 semi-bimagic square (rows+cols S1=0, S2=S2_target)
inline TransversalEval eval_120_transversals(const TransversalTables& T,
                                             const int64_t g[25],
                                             int64_t S2_target) {
    int64_t g2[25];
    for (int i = 0; i < 25; ++i) g2[i] = g[i] * g[i];

    int64_t ts1[120], ts2[120];
    Mask120 m_s1, m_s2, m_both;
    for (int t = 0; t < 120; ++t) {
        const auto& pm = T.perms[t];
        int64_t s1v = g[pm[0]] + g[5 + pm[1]] + g[10 + pm[2]] + g[15 + pm[3]] + g[20 + pm[4]];
        int64_t s2v = g2[pm[0]] + g2[5 + pm[1]] + g2[10 + pm[2]] + g2[15 + pm[3]] + g2[20 + pm[4]];
        ts1[t] = s1v;
        ts2[t] = s2v;
        if (s1v == 0) m_s1.set(t);
        if (s2v == S2_target) m_s2.set(t);
        if (s1v == 0 && s2v == S2_target) m_both.set(t);
    }

    TransversalEval res;
    int64_t best_score = (1LL << 60); // smaller is better: (24 - matches)*10^12 + s1_gap*10^6 + s2_gap

    for (const auto& pr : T.pairs_221) {
        int i = pr.first, j = pr.second;
        int m_s1_cnt = 10 + (ts1[i] == 0 ? 1 : 0) + (ts1[j] == 0 ? 1 : 0);
        int m_s2_cnt = 10 + (ts2[i] == S2_target ? 1 : 0) + (ts2[j] == S2_target ? 1 : 0);
        int tot = m_s1_cnt + m_s2_cnt;
        int64_t s1_gap = std::abs(ts1[i]) + std::abs(ts1[j]);
        int64_t s2_gap = std::abs(ts2[i] - S2_target) + std::abs(ts2[j] - S2_target);

        if (tot > res.best_matches ||
            (tot == res.best_matches && (s1_gap < res.min_s1_gap ||
             (s1_gap == res.min_s1_gap && s2_gap < res.min_s2_gap)))) {
            res.best_matches = tot;
            res.best_s1_matches = m_s1_cnt;
            res.best_s2_matches = m_s2_cnt;
            res.best_p1 = i;
            res.best_p2 = j;
            res.min_s1_gap = s1_gap;
            res.min_s2_gap = s2_gap;
        }
        (void)best_score;
    }

    // Check (4,1) 23/24 or 24/24 quickly via bitmasks
    for (int i = 0; i < 120; ++i) {
        if (!m_both.test(i)) continue;
        if (((m_s1.lo | m_s2.lo) & T.adj_41[i].lo) | ((m_s1.hi | m_s2.hi) & T.adj_41[i].hi)) {
            for (int j = 0; j < 120; ++j) {
                if ((m_s1.test(j) || m_s2.test(j)) && T.adj_41[i].test(j)) {
                    int m = 22 + (m_s1.test(j) ? 1 : 0) + (m_s2.test(j) ? 1 : 0);
                    if (m >= 23) {
                        res.has_41_ge23 = true;
                        if (m > res.best_41_matches) res.best_41_matches = m;
                    }
                }
            }
        }
    }
    return res;
}

inline std::string flat_grid_to_json(const int64_t g[25]) {
    std::ostringstream oss;
    oss << "[";
    for (int r = 0; r < 5; ++r) {
        oss << "[";
        for (int c = 0; c < 5; ++c) oss << g[r * 5 + c] << (c < 4 ? "," : "");
        oss << "]" << (r < 4 ? "," : "");
    }
    oss << "]";
    return oss.str();
}
