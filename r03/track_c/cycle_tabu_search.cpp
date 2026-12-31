// Round 3 Track C: Structured Move-Set Search (Elementary 2x2 / 6-Cell / 8-Cell Cycles
// & Semi-Bimagic-Guided Tabu / Late-Acceptance Search in 14D V0 and 16D S16).
#include "../../r02/track_c/transversals.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

static constexpr int MAGIC_LINES[12][5] = {
    {0, 1, 2, 3, 4},
    {5, 6, 7, 8, 9},
    {10, 11, 12, 13, 14},
    {15, 16, 17, 18, 19},
    {20, 21, 22, 23, 24},
    {0, 5, 10, 15, 20},
    {1, 6, 11, 16, 21},
    {2, 7, 12, 17, 22},
    {3, 8, 13, 18, 23},
    {4, 9, 14, 19, 24},
    {0, 6, 12, 18, 24},
    {4, 8, 12, 16, 20}
};

struct MoveVec {
    uint8_t weight = 0;
    uint8_t pos[8]{};
    int8_t val[8]{};
    uint16_t line_mask = 0;
};

static std::vector<MoveVec> build_s16_moves() {
    std::vector<MoveVec> moves;
    for (int r1 = 0; r1 < 5; ++r1) {
        for (int r2 = r1 + 1; r2 < 5; ++r2) {
            for (int c1 = 0; c1 < 5; ++c1) {
                for (int c2 = c1 + 1; c2 < 5; ++c2) {
                    MoveVec mv;
                    mv.weight = 4;
                    mv.pos[0] = (uint8_t)(5 * r1 + c1); mv.val[0] = 1;
                    mv.pos[1] = (uint8_t)(5 * r1 + c2); mv.val[1] = -1;
                    mv.pos[2] = (uint8_t)(5 * r2 + c1); mv.val[2] = -1;
                    mv.pos[3] = (uint8_t)(5 * r2 + c2); mv.val[3] = 1;
                    mv.line_mask = (uint16_t)((1u << r1) | (1u << r2) | (1u << (5 + c1)) | (1u << (5 + c2)));
                    moves.push_back(mv);
                }
            }
        }
    }
    return moves;
}

static bool try_add_v0_move(const int v[25], uint8_t target_w, std::vector<MoveVec>& out) {
    int s_d0 = v[0] + v[6] + v[12] + v[18] + v[24];
    int s_d1 = v[4] + v[8] + v[12] + v[16] + v[20];
    if (s_d0 != 0 || s_d1 != 0) return false;
    int first_nz = 0;
    for (int p = 0; p < 25; ++p) {
        if (v[p] != 0) { first_nz = v[p]; break; }
    }
    if (first_nz <= 0) return false;

    MoveVec mv;
    uint8_t k = 0;
    for (int p = 0; p < 25; ++p) {
        if (v[p] != 0) {
            mv.pos[k] = (uint8_t)p;
            mv.val[k] = (int8_t)v[p];
            ++k;
            int r = p / 5, c = p % 5;
            mv.line_mask |= (uint16_t)(1u << r);
            mv.line_mask |= (uint16_t)(1u << (5 + c));
            if (r == c) mv.line_mask |= (uint16_t)(1u << 10);
            if (r + c == 4) mv.line_mask |= (uint16_t)(1u << 11);
        }
    }
    if (k != target_w) return false;
    mv.weight = k;
    out.push_back(mv);
    return true;
}

static std::vector<MoveVec> build_v0_moves() {
    std::vector<std::array<int, 5>> rp2, rp4;
    auto gen_rp = [&](int a, int b, int c, int d, int e) {
        std::array<int, 5> arr = {a, b, c, d, e};
        int w = (a != 0) + (b != 0) + (c != 0) + (d != 0) + (e != 0);
        if (a + b + c + d + e == 0) {
            if (w == 2) rp2.push_back(arr);
            else if (w == 4) rp4.push_back(arr);
        }
    };
    for (int a = -1; a <= 1; ++a)
    for (int b = -1; b <= 1; ++b)
    for (int c = -1; c <= 1; ++c)
    for (int d = -1; d <= 1; ++d)
    for (int e = -1; e <= 1; ++e)
        gen_rp(a, b, c, d, e);

    std::vector<MoveVec> moves;
    // Weight 4: (2, 2)
    for (int r1 = 0; r1 < 5; ++r1) {
        for (int r2 = r1 + 1; r2 < 5; ++r2) {
            for (const auto& p1 : rp2) {
                int v[25]{};
                for (int c = 0; c < 5; ++c) { v[5 * r1 + c] = p1[c]; v[5 * r2 + c] = -p1[c]; }
                try_add_v0_move(v, 4, moves);
            }
        }
    }
    // Weight 6: (2, 2, 2)
    for (int r1 = 0; r1 < 5; ++r1)
    for (int r2 = r1 + 1; r2 < 5; ++r2)
    for (int r3 = r2 + 1; r3 < 5; ++r3) {
        for (const auto& p1 : rp2)
        for (const auto& p2 : rp2) {
            int p3[5];
            bool ok = true;
            for (int c = 0; c < 5; ++c) {
                p3[c] = -(p1[c] + p2[c]);
                if (p3[c] < -1 || p3[c] > 1) { ok = false; break; }
            }
            if (!ok) continue;
            int w3 = 0;
            for (int c = 0; c < 5; ++c) if (p3[c] != 0) ++w3;
            if (w3 != 2) continue;
            int v[25]{};
            for (int c = 0; c < 5; ++c) {
                v[5 * r1 + c] = p1[c]; v[5 * r2 + c] = p2[c]; v[5 * r3 + c] = p3[c];
            }
            try_add_v0_move(v, 6, moves);
        }
    }
    // Weight 8: (4, 4)
    for (int r1 = 0; r1 < 5; ++r1)
    for (int r2 = r1 + 1; r2 < 5; ++r2) {
        for (const auto& p1 : rp4) {
            int v[25]{};
            for (int c = 0; c < 5; ++c) { v[5 * r1 + c] = p1[c]; v[5 * r2 + c] = -p1[c]; }
            try_add_v0_move(v, 8, moves);
        }
    }
    // Weight 8: (4, 2, 2)
    for (int r4 = 0; r4 < 5; ++r4) {
        int oth[4], oi = 0;
        for (int r = 0; r < 5; ++r) if (r != r4) oth[oi++] = r;
        for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b) {
            int r1 = oth[a], r2 = oth[b];
            for (const auto& p4 : rp4)
            for (const auto& p1 : rp2) {
                int p2[5];
                bool ok = true;
                for (int c = 0; c < 5; ++c) {
                    p2[c] = -(p4[c] + p1[c]);
                    if (p2[c] < -1 || p2[c] > 1) { ok = false; break; }
                }
                if (!ok) continue;
                int w2 = 0;
                for (int c = 0; c < 5; ++c) if (p2[c] != 0) ++w2;
                if (w2 != 2) continue;
                int v[25]{};
                for (int c = 0; c < 5; ++c) {
                    v[5 * r4 + c] = p4[c]; v[5 * r1 + c] = p1[c]; v[5 * r2 + c] = p2[c];
                }
                try_add_v0_move(v, 8, moves);
            }
        }
    }
    // Weight 8: (2, 2, 2, 2)
    for (int r_skip = 0; r_skip < 5; ++r_skip) {
        int rs[4], ri = 0;
        for (int r = 0; r < 5; ++r) if (r != r_skip) rs[ri++] = r;
        for (const auto& p0 : rp2)
        for (const auto& p1 : rp2)
        for (const auto& p2 : rp2) {
            int p3[5];
            bool ok = true;
            for (int c = 0; c < 5; ++c) {
                p3[c] = -(p0[c] + p1[c] + p2[c]);
                if (p3[c] < -1 || p3[c] > 1) { ok = false; break; }
            }
            if (!ok) continue;
            int w3 = 0;
            for (int c = 0; c < 5; ++c) if (p3[c] != 0) ++w3;
            if (w3 != 2) continue;
            int v[25]{};
            for (int c = 0; c < 5; ++c) {
                v[5 * rs[0] + c] = p0[c]; v[5 * rs[1] + c] = p1[c];
                v[5 * rs[2] + c] = p2[c]; v[5 * rs[3] + c] = p3[c];
            }
            try_add_v0_move(v, 8, moves);
        }
    }
    return moves;
}

static inline int count_distinct_25(const int64_t x[25]) {
    int64_t tmp[25];
    for (int i = 0; i < 25; ++i) tmp[i] = x[i];
    std::sort(tmp, tmp + 25);
    int d = 1;
    for (int i = 1; i < 25; ++i) if (tmp[i] != tmp[i - 1]) ++d;
    return d;
}

static inline int mode_count_arr(const int64_t* arr, int n, int64_t& mode_val) {
    int64_t tmp[12];
    for (int i = 0; i < n; ++i) tmp[i] = arr[i];
    std::sort(tmp, tmp + n);
    int best = 1, cur = 1;
    mode_val = tmp[0];
    for (int i = 1; i < n; ++i) {
        if (tmp[i] == tmp[i - 1]) {
            ++cur;
            if (cur > best) { best = cur; mode_val = tmp[i]; }
        } else {
            cur = 1;
        }
    }
    return best;
}

static inline void compute_12_q(const int64_t x[25], int64_t q[12]) {
    for (int l = 0; l < 12; ++l) {
        int64_t s = 0;
        for (int k = 0; k < 5; ++k) {
            int64_t v = x[MAGIC_LINES[l][k]];
            s += v * v;
        }
        q[l] = s;
    }
}

struct V0Score {
    double obj;
    int distinct;
    int s2_matches;
    int rc_matches;
    int64_t s2_target;
    int64_t err11;
    int64_t err12;
    int64_t diag_gap;
};

static inline V0Score eval_v0_state(const int64_t x[25], const int64_t q[12]) {
    int64_t sum_q = 0;
    for (int l = 0; l < 12; ++l) sum_q += q[l];
    if (sum_q == 0) return {1e15, 1, 12, 10, 0, 0, 0, 1LL << 50};

    int distinct = count_distinct_25(x);
    int64_t target = 0, rc_target = 0;
    int s2_matches = mode_count_arr(q, 12, target);
    int rc_matches = mode_count_arr(q, 10, rc_target);

    int64_t err12 = 0, max_e = 0;
    for (int l = 0; l < 12; ++l) {
        int64_t e = std::abs(q[l] - target);
        err12 += e;
        if (e > max_e) max_e = e;
    }
    int64_t err11 = err12 - max_e;
    int64_t dgap = std::abs(q[10] - rc_target) + std::abs(q[11] - rc_target);

    double mean_q = (double)sum_q / 12.0;
    double obj = (double)(25 - distinct) * 1e9
               + (double)(12 - s2_matches) * 1e6
               + ((double)err11 / mean_q) * 1e3
               + ((double)err12 / mean_q);
    return {obj, distinct, s2_matches, rc_matches, target, err11, err12, dgap};
}

struct S16Score {
    double obj;
    int distinct;
    int rc_matches;
    int64_t rc_target;
    int64_t err9;
    int64_t err10;
};

static inline S16Score eval_s16_state(const int64_t x[25], const int64_t q[12]) {
    int64_t sum_q = 0;
    for (int l = 0; l < 10; ++l) sum_q += q[l];
    if (sum_q == 0) return {1e15, 1, 10, 0, 0, 0};

    int distinct = count_distinct_25(x);
    int64_t target = 0;
    int rc_matches = mode_count_arr(q, 10, target);

    int64_t err10 = 0, max_e = 0;
    for (int l = 0; l < 10; ++l) {
        int64_t e = std::abs(q[l] - target);
        err10 += e;
        if (e > max_e) max_e = e;
    }
    int64_t err9 = err10 - max_e;

    double mean_q = (double)sum_q / 10.0;
    double obj = (double)(25 - distinct) * 1e9
               + (double)(10 - rc_matches) * 1e6
               + ((double)err9 / mean_q) * 1e3
               + ((double)err10 / mean_q);
    return {obj, distinct, rc_matches, target, err9, err10};
}

struct SeedEntry {
    int64_t S2;
    int64_t gap;
    std::array<int64_t, 25> grid;
};

static std::vector<SeedEntry> load_seeds(const std::string& path) {
    std::vector<SeedEntry> res;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        SeedEntry se;
        iss >> se.S2 >> se.gap;
        for (int i = 0; i < 25; ++i) iss >> se.grid[i];
        if (iss) res.push_back(se);
    }
    return res;
}

static bool verify_all_s1_zero(const int64_t x[25]) {
    for (int l = 0; l < 12; ++l) {
        int64_t s = 0;
        for (int k = 0; k < 5; ++k) s += x[MAGIC_LINES[l][k]];
        if (s != 0) return false;
    }
    return true;
}

static uint64_t hash25(const int64_t x[25]) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 25; ++i) { h ^= (uint64_t)x[i]; h *= 1099511628211ULL; }
    return h;
}

struct SavedHit {
    int total_matches;
    int s2_matches;
    int64_t s2_target;
    int64_t err11;
    int64_t diag_gap;
    double rel_err12;
    std::string method;
    std::array<int64_t, 25> grid;
};

int main(int argc, char** argv) {
    std::string v0_seeds_path = "../../r02/track_c/v0_seeds_all.txt";
    std::string sa16_seeds_path = "../../r02/track_c/sa16_seeds.txt";
    double total_sec = 90.0;
    std::string out_json = "cycle_tabu_results.json";
    if (argc >= 2) total_sec = std::stod(argv[1]);
    if (argc >= 3) out_json = argv[2];
    if (argc >= 4) v0_seeds_path = argv[3];
    if (argc >= 5) sa16_seeds_path = argv[4];

    auto t_start = std::chrono::steady_clock::now();
    std::vector<MoveVec> v0_moves = build_v0_moves();
    std::vector<MoveVec> s16_moves = build_s16_moves();
    std::cout << "Built moves: V0=" << v0_moves.size() << " (w4/w6/w8), S16=" << s16_moves.size() << " (2x2)\n";

    auto v0_seeds_raw = load_seeds(v0_seeds_path);
    auto sa16_seeds_raw = load_seeds(sa16_seeds_path);
    if (v0_seeds_raw.empty()) { std::cerr << "Failed to load " << v0_seeds_path << "\n"; return 1; }
    std::cout << "Loaded seeds: V0=" << v0_seeds_raw.size() << ", S16=" << sa16_seeds_raw.size() << "\n";

    const TransversalTables T = build_transversal_tables();
    std::mt19937_64 rng(2026121307ULL);

    std::unordered_set<uint64_t> seen_hashes;
    std::vector<SavedHit> saved_hits;
    std::vector<std::array<int64_t, 25>> dynamic_v0_pool;
    for (const auto& s : v0_seeds_raw) dynamic_v0_pool.push_back(s.grid);

    int best_matches = 0;
    int64_t best_22_err11 = (1LL << 60);
    int64_t best_22_dgap = (1LL << 60);
    double best_22_rel_dgap = 1e9;
    uint64_t hits_24 = 0, hits_23 = 0, total_evals = 0, semi_20_found = 0;

    auto record_v0 = [&](const int64_t x[25], const V0Score& sc, const std::string& method) {
        if (sc.distinct != 25) return;
        int tot = 12 + sc.s2_matches;
        if (tot < 22 && sc.rc_matches < 10) return;

        if (sc.rc_matches == 10) {
            TransversalEval tev = eval_120_transversals(T, x, sc.s2_target);
            if (tev.best_matches >= 23 || (tev.best_matches == 22 && tev.min_s2_gap < sc.diag_gap)) {
                int64_t px[25], pq[12];
                permute_221_to_diags(T, tev.best_p1, tev.best_p2, x, px);
                compute_12_q(px, pq);
                V0Score psc = eval_v0_state(px, pq);
                if (psc.distinct == 25 && verify_all_s1_zero(px)) {
                    uint64_t ph = hash25(px);
                    if (seen_hashes.insert(ph).second) {
                        int ptot = 12 + psc.s2_matches;
                        if (ptot >= 23) {
                            if (ptot == 24) ++hits_24; else ++hits_23;
                            std::cout << "[CYCLE_TABU] TRANS_HIT_" << ptot << "/24 (" << method << ") S2=" << psc.s2_target
                                      << " grid=" << flat_grid_to_json(px) << std::endl;
                        }
                        if (ptot >= 22 && dynamic_v0_pool.size() < 500) {
                            std::array<int64_t, 25> arr;
                            for (int i = 0; i < 25; ++i) arr[i] = px[i];
                            dynamic_v0_pool.push_back(arr);
                        }
                        double rdg = (double)psc.diag_gap / std::max<double>(1.0, (double)psc.s2_target);
                        if (ptot > best_matches) best_matches = ptot;
                        if (ptot == 22 && psc.err11 < best_22_err11) best_22_err11 = psc.err11;
                        if (ptot == 22 && psc.diag_gap < best_22_dgap) best_22_dgap = psc.diag_gap;
                        if (ptot == 22 && rdg < best_22_rel_dgap) best_22_rel_dgap = rdg;
                        SavedHit sh{ptot, psc.s2_matches, psc.s2_target, psc.err11, psc.diag_gap, rdg, method + "+perm", {}};
                        for (int i = 0; i < 25; ++i) sh.grid[i] = px[i];
                        saved_hits.push_back(sh);
                    }
                }
            }
        }

        uint64_t h = hash25(x);
        if (!seen_hashes.insert(h).second) return;
        if (tot >= 23) {
            if (tot == 24) ++hits_24; else ++hits_23;
            std::cout << "[CYCLE_TABU] HIT_" << tot << "/24 (" << method << ") S2=" << sc.s2_target
                      << " err11=" << sc.err11 << " grid=" << flat_grid_to_json(x) << std::endl;
        }
        if (tot >= 22 && dynamic_v0_pool.size() < 500) {
            std::array<int64_t, 25> arr;
            for (int i = 0; i < 25; ++i) arr[i] = x[i];
            dynamic_v0_pool.push_back(arr);
        }
        double rdg = (double)sc.diag_gap / std::max<double>(1.0, (double)sc.s2_target);
        if (tot > best_matches) {
            best_matches = tot;
            std::cout << "[CYCLE_TABU] NEW_BEST matches=" << tot << "/24 S2=" << sc.s2_target
                      << " (" << method << ")" << std::endl;
        }
        if (tot == 22) {
            if (sc.err11 < best_22_err11) best_22_err11 = sc.err11;
            if (sc.diag_gap < best_22_dgap) best_22_dgap = sc.diag_gap;
            if (rdg < best_22_rel_dgap) best_22_rel_dgap = rdg;
        }
        SavedHit sh{tot, sc.s2_matches, sc.s2_target, sc.err11, sc.diag_gap, rdg, method, {}};
        for (int i = 0; i < 25; ++i) sh.grid[i] = x[i];
        saved_hits.push_back(sh);
        std::sort(saved_hits.begin(), saved_hits.end(), [](const SavedHit& a, const SavedHit& b) {
            if (a.total_matches != b.total_matches) return a.total_matches > b.total_matches;
            if (a.err11 != b.err11) return a.err11 < b.err11;
            return a.rel_err12 < b.rel_err12;
        });
        if (saved_hits.size() > 80) saved_hits.pop_back();
    };

    // Fast incremental move evaluator in V0 (uses q_cur and x_cur, tests move mv * d)
    auto eval_move_v0 = [&](const int64_t x[25], const int64_t q[12], const MoveVec& mv, int d,
                            int64_t x_tmp[25], int64_t q_tmp[12]) -> V0Score {
        for (int i = 0; i < 25; ++i) x_tmp[i] = x[i];
        for (int k = 0; k < mv.weight; ++k) x_tmp[mv.pos[k]] += (int64_t)d * mv.val[k];
        for (int l = 0; l < 12; ++l) {
            if ((mv.line_mask >> l) & 1u) {
                int64_t s = 0;
                for (int k = 0; k < 5; ++k) {
                    int64_t v = x_tmp[MAGIC_LINES[l][k]];
                    s += v * v;
                }
                q_tmp[l] = s;
            } else {
                q_tmp[l] = q[l];
            }
        }
        return eval_v0_state(x_tmp, q_tmp);
    };

    // Phase 1: Exact 1-move scan across all V0 seeds at scales {1, 6, 8} with d in {+-1, +-2}
    for (size_t si = 0; si < v0_seeds_raw.size(); ++si) {
        int64_t q0[12];
        compute_12_q(v0_seeds_raw[si].grid.data(), q0);
        record_v0(v0_seeds_raw[si].grid.data(), eval_v0_state(v0_seeds_raw[si].grid.data(), q0), "seed");

        int scales[3] = {1, 6, 8};
        int n_sc = (v0_seeds_raw[si].S2 > 100000) ? 1 : 3;
        for (int sci = 0; sci < n_sc; ++sci) {
            int64_t x0[25], q_base[12], x_tmp[25], q_tmp[12];
            for (int p = 0; p < 25; ++p) x0[p] = v0_seeds_raw[si].grid[p] * scales[sci];
            compute_12_q(x0, q_base);
            for (const auto& mv : v0_moves) {
                for (int d : {-2, -1, 1, 2}) {
                    V0Score sc = eval_move_v0(x0, q_base, mv, d, x_tmp, q_tmp);
                    ++total_evals;
                    if (sc.distinct == 25 && sc.s2_matches >= 10) record_v0(x_tmp, sc, "exact1_v0");
                }
            }
        }
    }
    double el1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "Phase 1 exact 1-move V0 scan complete in " << el1 << "s, evals=" << total_evals
              << ", best_matches=" << best_matches << ", best_err11=" << best_22_err11 << "\n";

    // Phase 2 (65% budget): Alternating 14D V0 Tabu Search and LAHC on w4/w6/w8 moves
    double phase2_end = total_sec * 0.65;
    uint64_t round_v0 = 0;
    const int scales_v0[] = {1, 2, 6, 8, 10};

    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < phase2_end) {
        size_t si = (rng() % 5 == 0) ? (rng() % std::min<size_t>(dynamic_v0_pool.size(), 5))
                                     : (rng() % dynamic_v0_pool.size());
        int mult = 1;
        int64_t x[25], q[12];
        for (int p = 0; p < 25; ++p) x[p] = dynamic_v0_pool[si][p];
        compute_12_q(x, q);
        if (q[0] < 36000) {
            mult = scales_v0[rng() % 5];
            for (int p = 0; p < 25; ++p) x[p] *= mult;
        } else if (rng() % 3 == 0) {
            mult = 2;
            for (int p = 0; p < 25; ++p) x[p] *= 2;
        }

        // Kick: apply 2..5 random w4/w6 moves (d in {+-1, +-2})
        int nkicks = (round_v0 % 4 == 0) ? 0 : (2 + (int)(rng() % 4));
        for (int k = 0; k < nkicks; ++k) {
            const auto& mv = v0_moves[rng() % 82]; // w4 + w6 moves for clean kicks
            int d = (rng() & 1) ? 1 : -1;
            if (mult >= 6 && (rng() & 1)) d *= 2;
            for (int j = 0; j < mv.weight; ++j) x[mv.pos[j]] += (int64_t)d * mv.val[j];
        }
        compute_12_q(x, q);
        V0Score cur = eval_v0_state(x, q);
        record_v0(x, cur, "v0_kick");

        if (round_v0 % 2 == 0) {
            // TABU SEARCH: best non-tabu move among all 82 w4+w6 moves + 120 sampled w8 moves (d=+-1, +-2)
            std::vector<uint64_t> tabu_until(v0_moves.size(), 0);
            const int TABU_STEPS = 500;
            const uint64_t TENURE = 18;
            double local_best_obj = cur.obj;
            int64_t x_cand[25]{}, q_cand[12]{}, x_best[25]{}, q_best[12]{};

            for (int step = 1; step <= TABU_STEPS; ++step) {
                if ((step & 31) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() >= phase2_end) break;

                double best_nb_obj = 1e30;
                int best_mi = -1;
                V0Score best_nb_sc{};
                bool found = false;

                // Evaluate all 82 w4+w6 moves + 100 random w8 moves
                for (int iter_m = 0; iter_m < 182; ++iter_m) {
                    int mi = (iter_m < 82) ? iter_m : (82 + (int)(rng() % (v0_moves.size() - 82)));
                    const auto& mv = v0_moves[mi];
                    for (int d : {-1, 1, -2, 2}) {
                        if (std::abs(d) == 2 && iter_m >= 82) continue;
                        V0Score sc = eval_move_v0(x, q, mv, d, x_cand, q_cand);
                        ++total_evals;
                        bool is_tabu = (tabu_until[mi] > (uint64_t)step);
                        bool aspire = (sc.obj < local_best_obj) || (sc.distinct == 25 && sc.s2_matches >= 11);
                        if (is_tabu && !aspire) continue;
                        if (sc.obj < best_nb_obj) {
                            best_nb_obj = sc.obj;
                            best_nb_sc = sc;
                            best_mi = mi;
                            found = true;
                            for (int p = 0; p < 25; ++p) x_best[p] = x_cand[p];
                            for (int l = 0; l < 12; ++l) q_best[l] = q_cand[l];
                        }
                    }
                }
                if (!found) break;
                for (int p = 0; p < 25; ++p) x[p] = x_best[p];
                for (int l = 0; l < 12; ++l) q[l] = q_best[l];
                cur = best_nb_sc;
                tabu_until[best_mi] = (uint64_t)step + TENURE + (rng() % 7);
                if (cur.obj < local_best_obj) local_best_obj = cur.obj;
                if (cur.distinct == 25 && cur.s2_matches >= 10) record_v0(x, cur, "v0_tabu");
                if (hits_24 > 0) break;
            }
        } else {
            // LAHC (Late-Acceptance Hill Climbing) over w4/w6/w8
            const int L = 400;
            std::vector<double> hist(L, cur.obj);
            const int LAHC_STEPS = 120000;
            int64_t x_cand[25], q_cand[12];
            int max_d = (mult >= 6) ? 3 : 2;

            for (int step = 0; step < LAHC_STEPS; ++step) {
                if ((step & 4095) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() >= phase2_end) break;
                int mi = (rng() % 10 < 7) ? (int)(rng() % 82) : (int)(rng() % v0_moves.size());
                int d = (int)(rng() % (2 * max_d + 1)) - max_d;
                if (d == 0) d = (rng() & 1) ? 1 : -1;

                V0Score nxt = eval_move_v0(x, q, v0_moves[mi], d, x_cand, q_cand);
                ++total_evals;
                int hidx = step % L;
                if (nxt.obj <= cur.obj || nxt.obj <= hist[hidx]) {
                    for (int p = 0; p < 25; ++p) x[p] = x_cand[p];
                    for (int l = 0; l < 12; ++l) q[l] = q_cand[l];
                    cur = nxt;
                    if (cur.distinct == 25 && cur.s2_matches >= 10) record_v0(x, cur, "v0_lahc");
                }
                if (cur.obj < hist[hidx]) hist[hidx] = cur.obj;
                if (hits_24 > 0) break;
            }
        }
        ++round_v0;
        if (hits_24 > 0) break;
    }

    double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "Phase 2 V0 Tabu/LAHC complete at " << el2 << "s, rounds=" << round_v0
              << " evals=" << total_evals << " hits24=" << hits_24 << " hits23=" << hits_23
              << " best_err11=" << best_22_err11 << " best_dgap=" << best_22_dgap << "\n";

    // Phase 3 (remaining budget): 16D S16 Elementary 2x2 Cycle Tabu/LAHC + 120-Transversal Lift
    std::vector<std::array<int64_t, 25>> s16_pool = dynamic_v0_pool;
    for (const auto& s : sa16_seeds_raw) s16_pool.push_back(s.grid);

    uint64_t round_s16 = 0;
    while (hits_24 == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() < total_sec) {
        size_t si = rng() % s16_pool.size();
        int64_t x[25], q[12];
        for (int p = 0; p < 25; ++p) x[p] = s16_pool[si][p];
        compute_12_q(x, q);
        int mult = (q[0] < 36000) ? ((rng() & 1) ? 1 : 6) : 1;
        for (int p = 0; p < 25; ++p) x[p] *= mult;

        // Kick with 2..4 random 2x2 cycles
        int nk = 2 + (int)(rng() % 3);
        for (int k = 0; k < nk; ++k) {
            const auto& mv = s16_moves[rng() % s16_moves.size()];
            int d = (rng() & 1) ? 1 : -1;
            for (int j = 0; j < 4; ++j) x[mv.pos[j]] += (int64_t)d * mv.val[j];
        }
        compute_12_q(x, q);
        S16Score cur = eval_s16_state(x, q);

        const int L = 300;
        std::vector<double> hist(L, cur.obj);
        const int S16_STEPS = 100000;
        int64_t x_cand[25], q_cand[12];

        for (int step = 0; step < S16_STEPS; ++step) {
            if ((step & 4095) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() >= total_sec) break;
            const auto& mv = s16_moves[rng() % s16_moves.size()];
            int d = (rng() % 4) - 2;
            if (d >= 0) ++d; // {-2, -1, 1, 2}

            for (int p = 0; p < 25; ++p) x_cand[p] = x[p];
            for (int j = 0; j < 4; ++j) x_cand[mv.pos[j]] += (int64_t)d * mv.val[j];
            for (int l = 0; l < 10; ++l) {
                if ((mv.line_mask >> l) & 1u) {
                    int64_t s = 0;
                    for (int k = 0; k < 5; ++k) {
                        int64_t v = x_cand[MAGIC_LINES[l][k]];
                        s += v * v;
                    }
                    q_cand[l] = s;
                } else {
                    q_cand[l] = q[l];
                }
            }
            S16Score nxt = eval_s16_state(x_cand, q_cand);
            ++total_evals;

            int hidx = step % L;
            if (nxt.obj <= cur.obj || nxt.obj <= hist[hidx]) {
                for (int p = 0; p < 25; ++p) x[p] = x_cand[p];
                for (int l = 0; l < 10; ++l) q[l] = q_cand[l];
                cur = nxt;

                if (cur.distinct == 25 && cur.rc_matches == 10) {
                    uint64_t h = hash25(x);
                    if (seen_hashes.insert(h).second) {
                        ++semi_20_found;
                        TransversalEval tev = eval_120_transversals(T, x, cur.rc_target);
                        if (tev.best_matches >= 22) {
                            int64_t px[25], pq[12];
                            permute_221_to_diags(T, tev.best_p1, tev.best_p2, x, px);
                            compute_12_q(px, pq);
                            V0Score psc = eval_v0_state(px, pq);
                            if (psc.distinct == 25 && verify_all_s1_zero(px)) {
                                record_v0(px, psc, "s16_cycle_perm");
                            }
                        }
                    }
                }
            }
            if (cur.obj < hist[hidx]) hist[hidx] = cur.obj;
            if (hits_24 > 0) break;
        }
        ++round_s16;
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "CYCLE_TABU_DONE elapsed=" << elapsed << "s v0_rounds=" << round_v0
              << " s16_rounds=" << round_s16 << " evals=" << total_evals
              << " semi20_unique=" << semi_20_found
              << " hits24=" << hits_24 << " hits23=" << hits_23
              << " best_matches=" << best_matches << " best_22_err11=" << best_22_err11
              << " best_22_dgap=" << best_22_dgap << " best_22_rel_dgap=" << best_22_rel_dgap << "\n";

    std::ofstream ofs(out_json);
    ofs << "{\n"
        << "  \"elapsed_sec\": " << elapsed << ",\n"
        << "  \"v0_moves_count\": " << v0_moves.size() << ",\n"
        << "  \"s16_moves_count\": " << s16_moves.size() << ",\n"
        << "  \"v0_rounds\": " << round_v0 << ",\n"
        << "  \"s16_rounds\": " << round_s16 << ",\n"
        << "  \"total_evals\": " << total_evals << ",\n"
        << "  \"semi20_unique_found\": " << semi_20_found << ",\n"
        << "  \"hits_24_count\": " << hits_24 << ",\n"
        << "  \"hits_23_count\": " << hits_23 << ",\n"
        << "  \"best_total_matches\": " << best_matches << ",\n"
        << "  \"best_22_err11\": " << best_22_err11 << ",\n"
        << "  \"best_22_dgap\": " << best_22_dgap << ",\n"
        << "  \"best_22_rel_dgap\": " << best_22_rel_dgap << ",\n"
        << "  \"best_hits\": [\n";
    for (size_t i = 0; i < saved_hits.size(); ++i) {
        const auto& h = saved_hits[i];
        ofs << (i ? ",\n" : "") << "    {\"total_matches\":" << h.total_matches
            << ",\"s2_matches\":" << h.s2_matches
            << ",\"s2_target\":" << h.s2_target
            << ",\"err11\":" << h.err11
            << ",\"diag_gap\":" << h.diag_gap
            << ",\"rel_err12\":" << h.rel_err12
            << ",\"method\":\"" << h.method << "\""
            << ",\"grid\":" << flat_grid_to_json(h.grid.data()) << "}";
    }
    ofs << "\n  ]\n}\n";
    return 0;
}
