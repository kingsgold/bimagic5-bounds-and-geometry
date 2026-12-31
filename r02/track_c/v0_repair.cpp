#include "bases_r02.hpp"
#include "transversals.hpp"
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

static inline int count_distinct_25(const int64_t x[25]) {
    int64_t tmp[25];
    for (int i = 0; i < 25; ++i) tmp[i] = x[i];
    std::sort(tmp, tmp + 25);
    int d = 1;
    for (int i = 1; i < 25; ++i)
        if (tmp[i] != tmp[i - 1]) ++d;
    return d;
}

struct V0Eval {
    double energy;
    int distinct;
    int s2_matches;
    int rc_matches;
    int64_t s2_target;
    int64_t rc_target;
    int64_t diag_gap;
    double rel_l2;
};

static inline int mode_count_arr(const int64_t* arr, int n, int64_t& mode_val) {
    int64_t tmp[12];
    for (int i = 0; i < n; ++i) tmp[i] = arr[i];
    std::sort(tmp, tmp + n);
    int best = 1, cur = 1;
    mode_val = tmp[0];
    for (int i = 1; i < n; ++i) {
        if (tmp[i] == tmp[i - 1]) {
            cur++;
            if (cur > best) { best = cur; mode_val = tmp[i]; }
        } else {
            cur = 1;
        }
    }
    return best;
}

static inline V0Eval eval_v0(const int64_t x[25], const int64_t q[12]) {
    int64_t sum_q = 0;
    for (int l = 0; l < 12; ++l) sum_q += q[l];
    if (sum_q == 0) return {1e9, 1, 12, 10, 0, 0, 1LL << 50, 1e9};

    int distinct = count_distinct_25(x);
    int64_t s2_target = 0, rc_target = 0;
    int s2_matches = mode_count_arr(q, 12, s2_target);
    int rc_matches = mode_count_arr(q, 10, rc_target);

    double mean_q = (double)sum_q / 12.0;
    double l2 = 0.0, l1 = 0.0;
    for (int l = 0; l < 12; ++l) {
        double dm = (double)q[l] - mean_q;
        l2 += dm * dm;
        l1 += std::abs((double)(q[l] - s2_target));
    }
    double rel_l2 = l2 / (12.0 * mean_q * mean_q);
    double rel_l1 = l1 / (12.0 * mean_q);

    int64_t qs[12];
    for (int l = 0; l < 12; ++l) qs[l] = q[l];
    std::sort(qs, qs + 12);
    double s11 = (double)std::min(qs[10] - qs[0], qs[11] - qs[1]) / mean_q;
    double s10 = (double)std::min({qs[9] - qs[0], qs[10] - qs[1], qs[11] - qs[2]}) / mean_q;

    int64_t dgap = std::abs(q[10] - rc_target) + std::abs(q[11] - rc_target);

    double energy = 25.0 * (25 - distinct) + 0.08 * (12 - s2_matches)
                  + 4.0 * s11 + 2.0 * s10 + 0.5 * rel_l1 + 0.5 * std::sqrt(rel_l2);
    return {energy, distinct, s2_matches, rc_matches, s2_target, rc_target, dgap, rel_l2};
}

static inline void compute_12_q(const int64_t x[25], int64_t q[12]) {
    for (int l = 0; l < 12; ++l) {
        const auto& idx = MAGIC_LINES[l];
        q[l] = x[idx[0]] * x[idx[0]] + x[idx[1]] * x[idx[1]] +
               x[idx[2]] * x[idx[2]] + x[idx[3]] * x[idx[3]] +
               x[idx[4]] * x[idx[4]];
    }
}

// Reconstruct exact 14D integer coordinates in full_v0 via least squares + rounding + verification
static bool grid_to_v0_coords(const SubspaceBasis& sb14, const int64_t x[25], int64_t c_out[14]) {
    const int d = 14;
    double A[14][15] = {{0.0}};
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double s = 0.0;
            for (int p = 0; p < 25; ++p) s += (double)sb14.basis[i][p] * sb14.basis[j][p];
            A[i][j] = s;
        }
        double b = 0.0;
        for (int p = 0; p < 25; ++p) b += (double)sb14.basis[i][p] * (double)x[p];
        A[i][d] = b;
    }
    for (int col = 0; col < d; ++col) {
        int piv = col;
        for (int r = col + 1; r < d; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        if (std::abs(A[piv][col]) < 1e-12) return false;
        for (int k = col; k <= d; ++k) std::swap(A[col][k], A[piv][k]);
        double inv = 1.0 / A[col][col];
        for (int k = col; k <= d; ++k) A[col][k] *= inv;
        for (int r = 0; r < d; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            for (int k = col; k <= d; ++k) A[r][k] -= f * A[col][k];
        }
    }
    for (int i = 0; i < d; ++i) c_out[i] = std::llround(A[i][d]);
    for (int p = 0; p < 25; ++p) {
        int64_t s = 0;
        for (int i = 0; i < d; ++i) s += c_out[i] * sb14.basis[i][p];
        if (s != x[p]) return false;
    }
    return true;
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

struct BestHit {
    int total_matches;
    int s2_matches;
    int64_t s2_target;
    int64_t diag_gap;
    double rel_l2;
    int seed_idx;
    std::string method;
    std::array<int64_t, 25> grid;
};

int main(int argc, char** argv) {
    std::string seeds_file = "v0_seeds.txt";
    double total_sec = 45.0;
    std::string out_json = "v0_repair_results.json";
    if (argc >= 2) seeds_file = argv[1];
    if (argc >= 3) total_sec = std::stod(argv[2]);
    if (argc >= 4) out_json = argv[3];

    auto spaces = get_r02_subspaces();
    const SubspaceBasis* sb14 = nullptr;
    for (const auto& s : spaces) if (s.name == "full_v0") sb14 = &s;
    if (!sb14) { std::cerr << "Missing full_v0\n"; return 1; }

    const TransversalTables T = build_transversal_tables();
    auto seeds = load_seeds(seeds_file);
    if (seeds.empty()) { std::cerr << "No seeds loaded from " << seeds_file << "\n"; return 1; }
    std::cout << "Loaded " << seeds.size() << " seeds from " << seeds_file << std::endl;

    std::mt19937_64 rng(20261213ULL);
    auto t_start = std::chrono::steady_clock::now();

    std::unordered_set<uint64_t> seen_hashes;
    std::vector<BestHit> saved_hits;
    const size_t MAX_SAVED = 60;
    int best_total_overall = 0;
    int64_t best_22_dgap = (1LL << 60);
    int64_t total_evals = 0;
    int64_t hits_23 = 0;
    int64_t hits_24 = 0;

    auto hash25 = [](const int64_t x[25]) {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < 25; ++i) { h ^= (uint64_t)x[i]; h *= 1099511628211ULL; }
        return h;
    };

    auto record_grid = [&](const int64_t x[25], const V0Eval& ev, int seed_idx, const std::string& method) {
        if (ev.distinct != 25) return;
        int tot = 12 + ev.s2_matches;
        if (tot < 22 && ev.rc_matches < 10) return;

        // If all 10 rows+cols match, check ALL 120 transversals!
        if (ev.rc_matches == 10) {
            TransversalEval tev = eval_120_transversals(T, x, ev.rc_target);
            if (tev.best_matches >= 23 || (tev.best_matches == 22 && tev.min_s2_gap < ev.diag_gap)) {
                int64_t perm_x[25];
                permute_221_to_diags(T, tev.best_p1, tev.best_p2, x, perm_x);
                int64_t pq[12];
                compute_12_q(perm_x, pq);
                V0Eval pev = eval_v0(perm_x, pq);
                uint64_t ph = hash25(perm_x);
                if (seen_hashes.insert(ph).second) {
                    int ptot = 12 + pev.s2_matches;
                    if (ptot >= 23) {
                        if (ptot == 24) hits_24++;
                        else hits_23++;
                        std::cout << "[V0_REPAIR] TRANS_HIT_" << ptot << "/24 (" << method << ", seed=" << seed_idx
                                  << ") S2=" << pev.s2_target << " dgap=" << pev.diag_gap
                                  << " grid=" << flat_grid_to_json(perm_x) << std::endl;
                    }
                    if (ptot > best_total_overall || (ptot == 22 && pev.diag_gap < best_22_dgap)) {
                        if (ptot > best_total_overall) best_total_overall = ptot;
                        if (ptot == 22 && pev.diag_gap < best_22_dgap) best_22_dgap = pev.diag_gap;
                        std::cout << "[V0_REPAIR] NEW_BEST matches=" << ptot << "/24 dgap=" << pev.diag_gap
                                  << " S2=" << pev.s2_target << " (" << method << ")" << std::endl;
                    }
                    BestHit bh{ptot, pev.s2_matches, pev.s2_target, pev.diag_gap, pev.rel_l2, seed_idx, method + "+perm", {}};
                    for (int i = 0; i < 25; ++i) bh.grid[i] = perm_x[i];
                    saved_hits.push_back(bh);
                }
            }
        }

        uint64_t h = hash25(x);
        if (!seen_hashes.insert(h).second) return;
        if (tot >= 23) {
            if (tot == 24) hits_24++;
            else hits_23++;
            std::cout << "[V0_REPAIR] HIT_" << tot << "/24 (" << method << ", seed=" << seed_idx
                      << ") S2=" << ev.s2_target << " dgap=" << ev.diag_gap
                      << " grid=" << flat_grid_to_json(x) << std::endl;
        }
        if (tot > best_total_overall || (tot == 22 && ev.diag_gap < best_22_dgap)) {
            if (tot > best_total_overall) best_total_overall = tot;
            if (tot == 22 && ev.diag_gap < best_22_dgap) best_22_dgap = ev.diag_gap;
            std::cout << "[V0_REPAIR] NEW_BEST matches=" << tot << "/24 dgap=" << ev.diag_gap
                      << " S2=" << ev.s2_target << " (" << method << ")" << std::endl;
        }
        BestHit bh{tot, ev.s2_matches, ev.s2_target, ev.diag_gap, ev.rel_l2, seed_idx, method, {}};
        for (int i = 0; i < 25; ++i) bh.grid[i] = x[i];
        saved_hits.push_back(bh);
        std::sort(saved_hits.begin(), saved_hits.end(), [](const BestHit& a, const BestHit& b) {
            if (a.total_matches != b.total_matches) return a.total_matches > b.total_matches;
            if (a.diag_gap != b.diag_gap) return a.diag_gap < b.diag_gap;
            return a.rel_l2 < b.rel_l2;
        });
        if (saved_hits.size() > MAX_SAVED) saved_hits.pop_back();
    };

    // Phase 1: Exact 1-coord, 2-coord, and 3-coord neighborhood scans around every seed (1x and 2x)
    std::vector<std::array<int64_t, 14>> seed_coords(seeds.size());
    for (size_t si = 0; si < seeds.size(); ++si) {
        if (!grid_to_v0_coords(*sb14, seeds[si].grid.data(), seed_coords[si].data())) {
            std::cerr << "Seed " << si << " NOT in full_v0!\n";
            return 1;
        }
        int64_t q[12];
        compute_12_q(seeds[si].grid.data(), q);
        record_grid(seeds[si].grid.data(), eval_v0(seeds[si].grid.data(), q), (int)si, "seed");

        for (int mult : {1, 2}) {
            int64_t x0[25];
            for (int p = 0; p < 25; ++p) x0[p] = seeds[si].grid[p] * mult;
            int64_t x[25];

            // 1-coord [-6..6]
            for (int i = 0; i < 14; ++i) {
                for (int d = -6; d <= 6; ++d) {
                    if (d == 0) continue;
                    for (int p = 0; p < 25; ++p) x[p] = x0[p] + d * sb14->basis[i][p];
                    compute_12_q(x, q);
                    total_evals++;
                    record_grid(x, eval_v0(x, q), (int)si, "scan1");
                }
            }
            // 2-coord [-2..2]
            for (int i = 0; i < 14; ++i) {
                for (int j = i + 1; j < 14; ++j) {
                    for (int d1 = -2; d1 <= 2; ++d1) {
                        if (d1 == 0) continue;
                        for (int d2 = -2; d2 <= 2; ++d2) {
                            if (d2 == 0) continue;
                            for (int p = 0; p < 25; ++p)
                                x[p] = x0[p] + d1 * sb14->basis[i][p] + d2 * sb14->basis[j][p];
                            compute_12_q(x, q);
                            total_evals++;
                            record_grid(x, eval_v0(x, q), (int)si, "scan2");
                        }
                    }
                }
            }
            // 3-coord {-1, +1}
            if (mult == 1) {
                for (int i = 0; i < 14; ++i) {
                    for (int j = i + 1; j < 14; ++j) {
                        for (int k = j + 1; k < 14; ++k) {
                            for (int s1 : {-1, 1}) {
                                for (int s2 : {-1, 1}) {
                                    for (int s3 : {-1, 1}) {
                                        for (int p = 0; p < 25; ++p)
                                            x[p] = x0[p] + s1 * sb14->basis[i][p] + s2 * sb14->basis[j][p] + s3 * sb14->basis[k][p];
                                        compute_12_q(x, q);
                                        total_evals++;
                                        record_grid(x, eval_v0(x, q), (int)si, "scan3");
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    double el1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "Phase 1 exact 1/2/3-coord scans complete in " << el1 << "s, evals=" << total_evals << std::endl;

    // Phase 2: 14D Basin Hopping + LNS + Multi-Scale SA from harvested seeds
    std::uniform_real_distribution<double> ur(0.0, 1.0);
    int64_t round_idx = 0;
    const int mults[] = {1, 2, 3, 4};

    while (true) {
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (el >= total_sec) break;

        int si = (int)(round_idx % seeds.size());
        int mult = mults[(round_idx / seeds.size()) % 4];
        round_idx++;

        int64_t x[25];
        for (int p = 0; p < 25; ++p) x[p] = seeds[si].grid[p] * mult;

        // LNS kick: perturb 3..6 random coordinates by +-1, +-2
        int nkicks = 3 + (int)(rng() % 4);
        for (int t = 0; t < nkicks; ++t) {
            int idx = (int)(rng() % 14);
            int d = (int)(rng() % 5) - 2;
            if (d == 0) d = (rng() & 1) ? 1 : -1;
            for (int p = 0; p < 25; ++p) x[p] += d * sb14->basis[idx][p];
        }

        int64_t q[12];
        compute_12_q(x, q);
        V0Eval cur = eval_v0(x, q);
        record_grid(x, cur, si, "lns_sa");

        const int STEPS = 80000;
        const double T0 = 0.04, T1 = 0.00005;
        const double log_ratio = std::log(T1 / T0);
        int max_d = (mult <= 2) ? 2 : 3;

        for (int step = 0; step < STEPS; ++step) {
            if ((step & 4095) == 0) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() >= total_sec) break;
            }
            total_evals++;
            double temp = T0 * std::exp(log_ratio * ((double)step / (double)STEPS));

            int64_t x_old[25];
            for (int p = 0; p < 25; ++p) x_old[p] = x[p];

            int m = (int)(rng() % 100);
            if (m < 70) {
                int idx = (int)(rng() % 14);
                int d = (int)(rng() % (2 * max_d + 1)) - max_d;
                if (d == 0) d = (rng() & 1) ? 1 : -1;
                for (int p = 0; p < 25; ++p) x[p] += d * sb14->basis[idx][p];
            } else if (m < 95) {
                int i1 = (int)(rng() % 14);
                int i2 = (int)(rng() % 14);
                int d1 = (rng() & 1) ? 1 : -1;
                int d2 = (rng() & 1) ? 1 : -1;
                for (int p = 0; p < 25; ++p) x[p] += d1 * sb14->basis[i1][p] + d2 * sb14->basis[i2][p];
            } else {
                for (int t = 0; t < 3; ++t) {
                    int idx = (int)(rng() % 14);
                    int d = (rng() & 1) ? 1 : -1;
                    for (int p = 0; p < 25; ++p) x[p] += d * sb14->basis[idx][p];
                }
            }

            compute_12_q(x, q);
            V0Eval nxt = eval_v0(x, q);
            double dE = nxt.energy - cur.energy;
            if (dE <= 0.0 || ur(rng) < std::exp(-dE / temp)) {
                cur = nxt;
                record_grid(x, cur, si, "lns_sa");
            } else {
                for (int p = 0; p < 25; ++p) x[p] = x_old[p];
            }
        }
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "V0_REPAIR_DONE elapsed=" << elapsed << "s rounds=" << round_idx
              << " evals=" << total_evals << " hits_24=" << hits_24 << " hits_23=" << hits_23
              << " best_total=" << best_total_overall << " best_22_dgap=" << best_22_dgap << "\n";

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
    ofs << "  \"seeds_count\": " << seeds.size() << ",\n";
    ofs << "  \"basin_rounds\": " << round_idx << ",\n";
    ofs << "  \"total_evals\": " << total_evals << ",\n";
    ofs << "  \"hits_24_count\": " << hits_24 << ",\n";
    ofs << "  \"hits_23_count\": " << hits_23 << ",\n";
    ofs << "  \"best_total_matches\": " << best_total_overall << ",\n";
    ofs << "  \"best_22_dgap\": " << best_22_dgap << ",\n";
    ofs << "  \"best_hits\": [";
    for (size_t i = 0; i < saved_hits.size(); ++i) {
        const auto& h = saved_hits[i];
        ofs << (i ? "," : "") << "\n    {\"total_matches\":" << h.total_matches
            << ",\"s2_matches\":" << h.s2_matches
            << ",\"s2_target\":" << h.s2_target
            << ",\"diag_gap\":" << h.diag_gap
            << ",\"rel_l2\":" << h.rel_l2
            << ",\"seed_idx\":" << h.seed_idx
            << ",\"method\":\"" << h.method << "\""
            << ",\"grid\":" << flat_grid_to_json(h.grid.data()) << "}";
    }
    ofs << (saved_hits.empty() ? "" : "\n  ") << "]\n";
    ofs << "}\n";
    return 0;
}
