#include "transversals.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct Tuple5 {
    int16_t v[5];
};

static bool check_25_distinct_flat(const int64_t g[25]) {
    int64_t tmp[25];
    for (int i = 0; i < 25; ++i) tmp[i] = g[i];
    std::sort(tmp, tmp + 25);
    for (int i = 1; i < 25; ++i)
        if (tmp[i] == tmp[i - 1]) return false;
    return true;
}

static bool is_neg_sym_multiset(const int64_t g[25]) {
    int64_t a[25], b[25];
    for (int i = 0; i < 25; ++i) { a[i] = g[i]; b[i] = -g[i]; }
    std::sort(a, a + 25);
    std::sort(b, b + 25);
    for (int i = 0; i < 25; ++i) if (a[i] != b[i]) return false;
    return true;
}

static uint64_t canon_hash_s5(const int64_t g[25]) {
    int64_t a[25], b[25];
    for (int i = 0; i < 25; ++i) { a[i] = g[i]; b[i] = -g[i]; }
    std::sort(a, a + 25);
    std::sort(b, b + 25);
    const int64_t* p = std::lexicographical_compare(a, a + 25, b, b + 25) ? a : b;
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 25; ++i) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}

struct ExactSemiHit {
    int64_t S2;
    bool asym;
    int64_t gcd_val;
    int best_matches;
    int64_t s1_gap;
    int64_t s2_gap;
    std::array<int64_t, 25> permuted_grid;
    std::array<int64_t, 25> raw_grid;
};

int main(int argc, char** argv) {
    int64_t S2_MAX = 3000;
    if (argc >= 2) S2_MAX = std::stoll(argv[1]);
    std::string out_json = "semi_exact_all_results.json";
    if (argc >= 3) out_json = argv[2];

    auto t0 = std::chrono::steady_clock::now();
    const TransversalTables T = build_transversal_tables();

    std::vector<int32_t> sq_root(S2_MAX + 1, -1);
    for (int32_t r = 0; (int64_t)r * r <= S2_MAX; ++r) sq_root[(int64_t)r * r] = r;

    std::unordered_set<uint64_t> seen_canon;
    std::vector<ExactSemiHit> hits;
    int64_t raw_sols = 0;
    int64_t unique_canon = 0;
    int64_t asym_count = 0;
    int64_t hits_24 = 0, hits_23 = 0;
    int64_t best_22_gap = (1LL << 60);

    // Lower bound: sum_{k=-12}^{12} k^2 / 5 = 260
    for (int64_t c = 260; c <= S2_MAX; c += 2) {
        int lim = (int)std::sqrt((double)c);
        std::vector<Tuple5> ts;
        for (int a = -lim; a < 0; ++a) {
            int64_t a2 = (int64_t)a * a;
            for (int b = a + 1; b < lim; ++b) {
                int64_t s2_ab = a2 + (int64_t)b * b;
                if (s2_ab >= c) break;
                for (int cc = b + 1; cc < lim; ++cc) {
                    int64_t s2_abc = s2_ab + (int64_t)cc * cc;
                    if (s2_abc >= c) break;
                    int64_t S = -(a + b + cc);
                    int64_t Q = c - s2_abc;
                    int64_t diff2 = 2 * Q - S * S;
                    if (diff2 <= 0 || diff2 > S2_MAX) continue;
                    int32_t delv = sq_root[diff2];
                    if (delv <= 0) continue;
                    if (((S ^ delv) & 1) != 0) continue;
                    int64_t d = (S - delv) >> 1;
                    int64_t e = (S + delv) >> 1;
                    if (cc < d && d < e) {
                        ts.push_back({{(int16_t)a, (int16_t)b, (int16_t)cc, (int16_t)d, (int16_t)e}});
                    }
                }
            }
        }
        if (ts.size() < 10) continue;

        // Offset values by +lim to use fast flat arrays
        const int OFF = lim + 2;
        const int VAL_SZ = 2 * OFF + 1;
        std::vector<std::vector<int32_t>> by_elem(VAL_SZ);
        for (int32_t ti = 0; ti < (int32_t)ts.size(); ++ti) {
            for (int p = 0; p < 5; ++p) {
                by_elem[ts[ti].v[p] + OFF].push_back(ti);
            }
        }

        std::vector<uint8_t> used(VAL_SZ, 0);
        std::array<std::array<int, 4>, 5> col_rem{};
        std::array<std::vector<std::array<int, 4>>, 5> cands_rem;

        auto backtrack_cols = [&](auto& self, int j, int gmin) -> void {
            if (j == 5) {
                // Fast check: col_rem[0] has 4 sorted elements (rows 1..4)
                // Build fast lookup for col_rem[1..4]
                std::vector<int8_t> which_col(VAL_SZ, -1);
                for (int k = 1; k < 5; ++k)
                    for (int r = 0; r < 4; ++r)
                        which_col[col_rem[k][r] + OFF] = (int8_t)(k - 1);

                std::array<std::vector<std::array<int, 4>>, 4> row_cands;
                for (int r = 0; r < 4; ++r) {
                    int a = col_rem[0][r];
                    for (int32_t ti : by_elem[a + OFF]) {
                        if (ts[ti].v[0] < gmin) continue;
                        const auto& t = ts[ti].v;
                        std::array<int, 4> pos;
                        int mask = 0;
                        bool good = true;
                        for (int p = 0; p < 5; ++p) {
                            if (t[p] == a) continue;
                            int wc = which_col[t[p] + OFF];
                            if (wc < 0 || (mask & (1 << wc))) { good = false; break; }
                            mask |= (1 << wc);
                            pos[wc] = t[p];
                        }
                        if (good && mask == 15) row_cands[r].push_back(pos);
                    }
                    if (row_cands[r].empty()) return;
                }

                for (const auto& p0 : row_cands[0]) {
                    for (const auto& p1 : row_cands[1]) {
                        if (p1[0]==p0[0]||p1[1]==p0[1]||p1[2]==p0[2]||p1[3]==p0[3]) continue;
                        for (const auto& p2 : row_cands[2]) {
                            if (p2[0]==p0[0]||p2[1]==p0[1]||p2[2]==p0[2]||p2[3]==p0[3]||
                                p2[0]==p1[0]||p2[1]==p1[1]||p2[2]==p1[2]||p2[3]==p1[3]) continue;
                            for (const auto& p3 : row_cands[3]) {
                                if (p3[0]==p0[0]||p3[1]==p0[1]||p3[2]==p0[2]||p3[3]==p0[3]||
                                    p3[0]==p1[0]||p3[1]==p1[1]||p3[2]==p1[2]||p3[3]==p1[3]||
                                    p3[0]==p2[0]||p3[1]==p2[1]||p3[2]==p2[2]||p3[3]==p2[3]) continue;
                                // Found exact 25-distinct semi-bimagic square!
                                int64_t g[25] = {
                                    0, 0, 0, 0, 0, // fill R0 below
                                    col_rem[0][0], p0[0], p0[1], p0[2], p0[3],
                                    col_rem[0][1], p1[0], p1[1], p1[2], p1[3],
                                    col_rem[0][2], p2[0], p2[1], p2[2], p2[3],
                                    col_rem[0][3], p3[0], p3[1], p3[2], p3[3]
                                };
                                for (int cc = 0; cc < 5; ++cc) {
                                    g[cc] = -(g[5+cc] + g[10+cc] + g[15+cc] + g[20+cc]);
                                }
                                if (!check_25_distinct_flat(g)) continue;
                                raw_sols++;
                                uint64_t h = canon_hash_s5(g);
                                if (!seen_canon.insert(h).second) continue;
                                unique_canon++;
                                bool asym = !is_neg_sym_multiset(g);
                                if (asym) asym_count++;
                                int64_t ggcd = 0;
                                for (int idx = 0; idx < 25; ++idx) ggcd = std::gcd(ggcd, std::abs(g[idx]));

                                TransversalEval tev = eval_120_transversals(T, g, c);
                                if (tev.best_matches >= 24) hits_24++;
                                else if (tev.best_matches == 23) hits_23++;
                                if (tev.best_matches == 22 && tev.min_s2_gap < best_22_gap) best_22_gap = tev.min_s2_gap;

                                ExactSemiHit eh;
                                eh.S2 = c; eh.asym = asym; eh.gcd_val = ggcd;
                                eh.best_matches = tev.best_matches;
                                eh.s1_gap = tev.min_s1_gap; eh.s2_gap = tev.min_s2_gap;
                                for (int idx = 0; idx < 25; ++idx) eh.raw_grid[idx] = g[idx];
                                permute_221_to_diags(T, tev.best_p1, tev.best_p2, g, eh.permuted_grid.data());
                                hits.push_back(eh);

                                std::cout << "[EXACT_ALL] S2=" << c << " asym=" << (asym ? "Y" : "N")
                                          << " gcd=" << ggcd << " best=" << tev.best_matches << "/24"
                                          << " s2_gap=" << tev.min_s2_gap << std::endl;
                            }
                        }
                    }
                }
                return;
            }
            for (const auto& rem : cands_rem[j]) {
                if (used[rem[0]+OFF] || used[rem[1]+OFF] || used[rem[2]+OFF] || used[rem[3]+OFF]) continue;
                used[rem[0]+OFF] = used[rem[1]+OFF] = used[rem[2]+OFF] = used[rem[3]+OFF] = 1;
                col_rem[j] = rem;
                self(self, j + 1, gmin);
                used[rem[0]+OFF] = used[rem[1]+OFF] = used[rem[2]+OFF] = used[rem[3]+OFF] = 0;
            }
        };

        for (size_t r0_idx = 0; r0_idx < ts.size(); ++r0_idx) {
            const auto& R0 = ts[r0_idx];
            int gmin = R0.v[0];
            bool ok = true;
            for (int j = 0; j < 5; ++j) {
                cands_rem[j].clear();
                int x = R0.v[j];
                for (int32_t ti : by_elem[x + OFF]) {
                    if (ts[ti].v[0] < gmin) continue;
                    std::array<int, 4> rem;
                    int rp = 0;
                    bool conflict = false;
                    for (int p = 0; p < 5; ++p) {
                        int y = ts[ti].v[p];
                        if (y == x) continue;
                        if (y == R0.v[0] || y == R0.v[1] || y == R0.v[2] || y == R0.v[3] || y == R0.v[4]) {
                            conflict = true; break;
                        }
                        rem[rp++] = y;
                    }
                    if (!conflict && rp == 4) cands_rem[j].push_back(rem);
                }
                if (cands_rem[j].empty()) { ok = false; break; }
            }
            if (!ok) continue;
            for (int p = 0; p < 5; ++p) used[R0.v[p] + OFF] = 1;
            backtrack_cols(backtrack_cols, 0, gmin);
            for (int p = 0; p < 5; ++p) used[R0.v[p] + OFF] = 0;
        }
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "EXACT_ALL_DONE S2_MAX=" << S2_MAX << " elapsed=" << elapsed << "s"
              << " raw_sols=" << raw_sols << " unique_canon=" << unique_canon
              << " asym=" << asym_count << " hits_24=" << hits_24 << " hits_23=" << hits_23
              << " best_22_gap=" << best_22_gap << "\n";

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"S2_max\": " << S2_MAX << ",\n";
    ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
    ofs << "  \"raw_sols\": " << raw_sols << ",\n";
    ofs << "  \"unique_canon\": " << unique_canon << ",\n";
    ofs << "  \"asym_count\": " << asym_count << ",\n";
    ofs << "  \"hits_24_count\": " << hits_24 << ",\n";
    ofs << "  \"hits_23_count\": " << hits_23 << ",\n";
    ofs << "  \"best_22_gap\": " << best_22_gap << ",\n";
    ofs << "  \"hits\": [";
    for (size_t i = 0; i < hits.size(); ++i) {
        const auto& h = hits[i];
        ofs << (i ? "," : "") << "\n    {\"S2\":" << h.S2
            << ",\"asym\":" << (h.asym ? "true" : "false")
            << ",\"gcd\":" << h.gcd_val
            << ",\"best_matches\":" << h.best_matches
            << ",\"s1_gap\":" << h.s1_gap
            << ",\"s2_gap\":" << h.s2_gap
            << ",\"grid\":" << flat_grid_to_json(h.permuted_grid.data())
            << ",\"raw_grid\":" << flat_grid_to_json(h.raw_grid.data()) << "}";
    }
    ofs << (hits.empty() ? "" : "\n  ") << "]\n";
    ofs << "}\n";
    return 0;
}
