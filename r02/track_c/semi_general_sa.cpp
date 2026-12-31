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

static inline void compute_rc_q(const int64_t x[25], int64_t q[10]) {
    for (int l = 0; l < 10; ++l) {
        const auto& idx = MAGIC_LINES[l];
        q[l] = x[idx[0]] * x[idx[0]] + x[idx[1]] * x[idx[1]] +
               x[idx[2]] * x[idx[2]] + x[idx[3]] * x[idx[3]] +
               x[idx[4]] * x[idx[4]];
    }
}

struct SemiEval {
    double energy;
    int distinct;
    int rc_matches;
    int64_t rc_target;
    double mean_q;
    double rel_l2;
};

static inline SemiEval evaluate_semi(const int64_t x[25], const int64_t q[10]) {
    int64_t sum_q = 0;
    for (int l = 0; l < 10; ++l) sum_q += q[l];
    if (sum_q == 0) return {1e9, 1, 10, 0, 0.0, 1e9};

    int distinct = count_distinct_25(x);
    int64_t qs[10];
    for (int l = 0; l < 10; ++l) qs[l] = q[l];
    std::sort(qs, qs + 10);

    int best_cnt = 1, cur_cnt = 1;
    int64_t mode_val = qs[0];
    for (int l = 1; l < 10; ++l) {
        if (qs[l] == qs[l - 1]) {
            cur_cnt++;
            if (cur_cnt > best_cnt) { best_cnt = cur_cnt; mode_val = qs[l]; }
        } else cur_cnt = 1;
    }

    double mean_q = (double)sum_q / 10.0;
    double l2 = 0.0, l1 = 0.0;
    for (int l = 0; l < 10; ++l) {
        double dm = (double)q[l] - mean_q;
        l2 += dm * dm;
        l1 += std::abs((double)(q[l] - mode_val));
    }
    double rel_l2 = l2 / (10.0 * mean_q * mean_q);
    double rel_l1 = l1 / (10.0 * mean_q);
    double s9 = (double)std::min(qs[8] - qs[0], qs[9] - qs[1]) / mean_q;
    double s8 = (double)std::min({qs[7] - qs[0], qs[8] - qs[1], qs[9] - qs[2]}) / mean_q;

    double energy = 30.0 * (25 - distinct) + 0.08 * (10 - best_cnt)
                  + 4.0 * s9 + 2.0 * s8 + 0.6 * rel_l1 + 0.5 * std::sqrt(rel_l2);
    return {energy, distinct, best_cnt, mode_val, mean_q, rel_l2};
}

static bool solve_damped_ls_16(int m, int d, const double J[11][16], const double rhs[11], double lambda, double dc[16]) {
    double A[16][17] = {{0.0}};
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            double s = (i == j) ? lambda : 0.0;
            for (int r = 0; r < m; ++r) s += J[r][i] * J[r][j];
            A[i][j] = s;
        }
        double b = 0.0;
        for (int r = 0; r < m; ++r) b += J[r][i] * rhs[r];
        A[i][d] = b;
    }
    for (int col = 0; col < d; ++col) {
        int piv = col;
        for (int r = col + 1; r < d; ++r)
            if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        if (std::abs(A[piv][col]) < 1e-14) return false;
        for (int c = col; c <= d; ++c) std::swap(A[col][c], A[piv][c]);
        double inv = 1.0 / A[col][col];
        for (int c = col; c <= d; ++c) A[col][c] *= inv;
        for (int r = 0; r < d; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            for (int c = col; c <= d; ++c) A[r][c] -= f * A[col][c];
        }
    }
    for (int i = 0; i < d; ++i) dc[i] = A[i][d];
    return true;
}

static bool sample_semi_real_seed(const SubspaceBasis& sb16, std::mt19937_64& rng,
                                  double target_s2, int64_t out_x[25]) {
    const int d = sb16.dim;
    std::normal_distribution<double> nd(0.0, 1.0);
    double c[16] = {0.0};
    double norm2 = 0.0;
    for (int i = 0; i < d; ++i) { c[i] = nd(rng); norm2 += c[i] * c[i]; }
    double inv_n = 1.0 / std::sqrt(norm2);
    for (int i = 0; i < d; ++i) c[i] *= inv_n;

    double final_mean_q = 1.0;
    for (int it = 0; it < 35; ++it) {
        double x[25] = {0.0};
        for (int i = 0; i < 25; ++i)
            for (int k = 0; k < d; ++k) x[i] += c[k] * sb16.basis[k][i];
        double q[10], mean_q = 0.0;
        for (int l = 0; l < 10; ++l) {
            const auto& idx = MAGIC_LINES[l];
            q[l] = x[idx[0]] * x[idx[0]] + x[idx[1]] * x[idx[1]] +
                   x[idx[2]] * x[idx[2]] + x[idx[3]] * x[idx[3]] +
                   x[idx[4]] * x[idx[4]];
            mean_q += q[l];
        }
        mean_q /= 10.0;
        if (mean_q < 1e-12) return false;
        final_mean_q = mean_q;

        double J[11][16] = {{0.0}};
        double rhs[11] = {0.0};
        double mean_j[16] = {0.0};
        for (int l = 0; l < 10; ++l) {
            const auto& idx = MAGIC_LINES[l];
            for (int k = 0; k < d; ++k) {
                double s = 0.0;
                for (int p = 0; p < 5; ++p) s += x[idx[p]] * sb16.basis[k][idx[p]];
                J[l][k] = 2.0 * s / mean_q;
                mean_j[k] += J[l][k] / 10.0;
            }
            rhs[l] = -(q[l] - mean_q) / mean_q;
        }
        for (int l = 0; l < 10; ++l)
            for (int k = 0; k < d; ++k) J[l][k] -= mean_j[k];
        double c2 = 0.0;
        for (int k = 0; k < d; ++k) { J[10][k] = 2.0 * c[k]; c2 += c[k] * c[k]; }
        rhs[10] = 1.0 - c2;

        double dc[16];
        if (!solve_damped_ls_16(11, d, J, rhs, 1e-6, dc)) return false;
        norm2 = 0.0;
        for (int k = 0; k < d; ++k) { c[k] += 0.7 * dc[k]; norm2 += c[k] * c[k]; }
        inv_n = 1.0 / std::sqrt(norm2);
        for (int k = 0; k < d; ++k) c[k] *= inv_n;
    }

    double scale = std::sqrt(target_s2 / final_mean_q);
    int64_t ic[16];
    for (int k = 0; k < d; ++k) ic[k] = std::llround(c[k] * scale);
    for (int i = 0; i < 25; ++i) {
        int64_t s = 0;
        for (int k = 0; k < d; ++k) s += ic[k] * sb16.basis[k][i];
        out_x[i] = s;
    }
    return true;
}

static uint64_t canonical_semi_hash(const int64_t x[25]) {
    int64_t a[25], b[25];
    for (int i = 0; i < 25; ++i) { a[i] = x[i]; b[i] = -x[i]; }
    std::sort(a, a + 25);
    std::sort(b, b + 25);
    const int64_t* p = std::lexicographical_compare(a, a + 25, b, b + 25) ? a : b;
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 25; ++i) { h ^= (uint64_t)p[i]; h *= 1099511628211ULL; }
    return h;
}

static bool is_negation_symmetric_multiset(const int64_t x[25]) {
    int64_t a[25], b[25];
    for (int i = 0; i < 25; ++i) { a[i] = x[i]; b[i] = -x[i]; }
    std::sort(a, a + 25);
    std::sort(b, b + 25);
    for (int i = 0; i < 25; ++i) if (a[i] != b[i]) return false;
    return true;
}

struct RectMove { int r1, r2, c1, c2; };

struct SavedSemiHit {
    int best_matches;
    int best_s1;
    int best_s2;
    int64_t s2_target;
    int64_t s1_gap;
    int64_t s2_gap;
    bool asym_multiset;
    int64_t gcd_val;
    std::string source_mode;
    std::array<int64_t, 25> permuted_grid;
    std::array<int64_t, 25> raw_grid;
};

static std::vector<std::array<int64_t, 25>> load_seeds_flat(const std::string& path) {
    std::vector<std::array<int64_t, 25>> res;
    std::ifstream ifs(path);
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        int64_t s2, gap;
        if (!(iss >> s2 >> gap)) continue;
        std::array<int64_t, 25> g;
        bool ok = true;
        for (int i = 0; i < 25; ++i) if (!(iss >> g[i])) { ok = false; break; }
        if (ok) res.push_back(g);
    }
    return res;
}

int main(int argc, char** argv) {
    double total_sec = 45.0;
    std::string seeds_file = "";
    std::string out_json = "semi_general_sa_results.json";
    if (argc >= 2) total_sec = std::stod(argv[1]);
    if (argc >= 3) out_json = argv[2];
    if (argc >= 4) seeds_file = argv[3];

    auto spaces = get_r02_subspaces();
    const SubspaceBasis* sb16 = nullptr;
    for (const auto& s : spaces) if (s.name == "rc_zero_16d") sb16 = &s;
    if (!sb16) { std::cerr << "Missing rc_zero_16d\n"; return 1; }

    const TransversalTables T = build_transversal_tables();
    std::vector<RectMove> rects;
    for (int r1 = 0; r1 < 5; ++r1)
        for (int r2 = r1 + 1; r2 < 5; ++r2)
            for (int c1 = 0; c1 < 5; ++c1)
                for (int c2 = c1 + 1; c2 < 5; ++c2)
                    rects.push_back({r1, r2, c1, c2});

    std::vector<std::array<int64_t, 25>> pool_seeds;
    if (!seeds_file.empty()) {
        pool_seeds = load_seeds_flat(seeds_file);
        std::cout << "Loaded " << pool_seeds.size() << " 16D basin seeds from " << seeds_file << std::endl;
    }

    std::mt19937_64 rng(20261216ULL);
    std::uniform_real_distribution<double> ur(0.0, 1.0);
    auto t_start = std::chrono::steady_clock::now();

    std::unordered_set<uint64_t> seen_semi_hashes;
    std::vector<SavedSemiHit> best_hits;
    const size_t MAX_SAVED = 100;

    int64_t total_steps = 0;
    int64_t total_restarts = 0;
    int64_t total_semi_hits_raw = 0;
    int64_t unique_semi_hits = 0;
    int64_t asym_semi_hits = 0;
    int best_matches_overall = 0;
    int64_t best_22_s2_gap = (1LL << 60);

    auto record_if_semi = [&](const int64_t x[25], const SemiEval& ev, const std::string& mode_name) {
        if (ev.distinct != 25 || ev.rc_matches != 10) return false;
        total_semi_hits_raw++;
        uint64_t h = canonical_semi_hash(x);
        if (!seen_semi_hashes.insert(h).second) return false;

        unique_semi_hits++;
        bool asym = !is_negation_symmetric_multiset(x);
        if (asym) asym_semi_hits++;
        int64_t g_gcd = 0;
        for (int i = 0; i < 25; ++i) g_gcd = std::gcd(g_gcd, std::abs(x[i]));

        if (g_gcd == 1 && pool_seeds.size() < 300) {
            std::array<int64_t, 25> arr;
            for (int i = 0; i < 25; ++i) arr[i] = x[i];
            pool_seeds.push_back(arr);
        }

        TransversalEval tev = eval_120_transversals(T, x, ev.rc_target);
        SavedSemiHit sh;
        sh.best_matches = tev.best_matches;
        sh.best_s1 = tev.best_s1_matches;
        sh.best_s2 = tev.best_s2_matches;
        sh.s2_target = ev.rc_target;
        sh.s1_gap = tev.min_s1_gap;
        sh.s2_gap = tev.min_s2_gap;
        sh.asym_multiset = asym;
        sh.gcd_val = g_gcd;
        sh.source_mode = mode_name;
        for (int i = 0; i < 25; ++i) sh.raw_grid[i] = x[i];
        permute_221_to_diags(T, tev.best_p1, tev.best_p2, x, sh.permuted_grid.data());

        if (tev.best_matches > best_matches_overall ||
            (tev.best_matches == 22 && tev.min_s2_gap < best_22_s2_gap)) {
            if (tev.best_matches > best_matches_overall) best_matches_overall = tev.best_matches;
            if (tev.best_matches == 22 && tev.min_s2_gap < best_22_s2_gap) best_22_s2_gap = tev.min_s2_gap;
            std::cout << "[SA16] NEW_BEST (" << mode_name << ") matches=" << tev.best_matches << "/24"
                      << " (" << tev.best_s1_matches << "S1+" << tev.best_s2_matches << "S2)"
                      << " S2=" << ev.rc_target << " s1_gap=" << tev.min_s1_gap
                      << " s2_gap=" << tev.min_s2_gap << " asym=" << (asym ? "Y" : "N")
                      << " gcd=" << g_gcd << std::endl;
        }
        if (tev.best_matches >= 23) {
            std::cout << "[SA16] HIT_" << tev.best_matches << ": "
                      << flat_grid_to_json(sh.permuted_grid.data()) << std::endl;
        }

        best_hits.push_back(sh);
        std::sort(best_hits.begin(), best_hits.end(), [](const SavedSemiHit& a, const SavedSemiHit& b) {
            if (a.best_matches != b.best_matches) return a.best_matches > b.best_matches;
            if (a.s1_gap != b.s1_gap) return a.s1_gap < b.s1_gap;
            return a.s2_gap < b.s2_gap;
        });
        if (best_hits.size() > MAX_SAVED) best_hits.pop_back();
        return true;
    };

    // First record all loaded seeds and do exact 1-rect / 2-rect scans around each 1x/2x seed
    for (size_t si = 0; si < pool_seeds.size(); ++si) {
        int64_t q[10];
        for (int mult : {1, 2}) {
            int64_t x0[25];
            for (int i = 0; i < 25; ++i) x0[i] = pool_seeds[si][i] * mult;
            compute_rc_q(x0, q);
            record_if_semi(x0, evaluate_semi(x0, q), mult == 1 ? "seed" : "seed_2x");
            // 1-rect scan
            for (const auto& rm : rects) {
                for (int d : {-3, -2, -1, 1, 2, 3}) {
                    int64_t nx[25];
                    for (int i = 0; i < 25; ++i) nx[i] = x0[i];
                    nx[rm.r1 * 5 + rm.c1] += d; nx[rm.r1 * 5 + rm.c2] -= d;
                    nx[rm.r2 * 5 + rm.c1] -= d; nx[rm.r2 * 5 + rm.c2] += d;
                    compute_rc_q(nx, q);
                    total_steps++;
                    record_if_semi(nx, evaluate_semi(nx, q), "scan1_rect");
                }
            }
        }
    }

    const double target_s2s[] = {1090.0, 1666.0, 2200.0, 2800.0, 3500.0, 4200.0};

    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (elapsed >= total_sec) break;
        total_restarts++;

        int64_t x[25] = {0};
        std::string mode_name;
        bool use_basin = (!pool_seeds.empty() && (total_restarts % 4 != 0));
        int mult = 1;
        if (use_basin) {
            const auto& base = pool_seeds[rng() % pool_seeds.size()];
            mult = 1 + (int)(rng() % 3); // 1x, 2x, 3x
            for (int i = 0; i < 25; ++i) x[i] = base[i] * mult;
            // Kick 2..5 random 16D rectangles/basis vectors
            int nk = 2 + (int)(rng() % 4);
            for (int t = 0; t < nk; ++t) {
                if (rng() & 1) {
                    const auto& rm = rects[rng() % 100];
                    int d = (rng() & 1) ? 1 : -1;
                    x[rm.r1 * 5 + rm.c1] += d; x[rm.r1 * 5 + rm.c2] -= d;
                    x[rm.r2 * 5 + rm.c1] -= d; x[rm.r2 * 5 + rm.c2] += d;
                } else {
                    int k = (int)(rng() % 16);
                    int d = (rng() & 1) ? 1 : -1;
                    for (int i = 0; i < 25; ++i) x[i] += d * sb16->basis[k][i];
                }
            }
            mode_name = "basin_16d";
        } else {
            double ts2 = target_s2s[total_restarts % 6];
            if (!sample_semi_real_seed(*sb16, rng, ts2, x)) continue;
            mode_name = "from_scratch_16d";
        }

        int64_t q[10];
        compute_rc_q(x, q);
        SemiEval cur = evaluate_semi(x, q);
        record_if_semi(x, cur, mode_name);

        const int STEPS = use_basin ? 80000 : 120000;
        const double T0 = use_basin ? 0.08 : 0.25;
        const double T1 = 0.00004;
        const double log_ratio = std::log(T1 / T0);

        for (int step = 0; step < STEPS; ++step) {
            if ((step & 4095) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() >= total_sec) break;
            total_steps++;
            double temp = T0 * std::exp(log_ratio * ((double)step / (double)STEPS));

            int64_t x_old[25];
            for (int i = 0; i < 25; ++i) x_old[i] = x[i];

            int m = (int)(rng() % 100);
            if (m < 70) {
                const auto& rm = rects[rng() % 100];
                int d = (rng() & 1) ? 1 : -1;
                if (mult > 1 && (rng() % 4 == 0)) d *= 2;
                x[rm.r1 * 5 + rm.c1] += d; x[rm.r1 * 5 + rm.c2] -= d;
                x[rm.r2 * 5 + rm.c1] -= d; x[rm.r2 * 5 + rm.c2] += d;
            } else if (m < 92) {
                int k = (int)(rng() % 16);
                int d = (rng() & 1) ? 1 : -1;
                for (int i = 0; i < 25; ++i) x[i] += d * sb16->basis[k][i];
            } else {
                for (int t = 0; t < 2; ++t) {
                    const auto& rm = rects[rng() % 100];
                    int d = (rng() & 1) ? 1 : -1;
                    x[rm.r1 * 5 + rm.c1] += d; x[rm.r1 * 5 + rm.c2] -= d;
                    x[rm.r2 * 5 + rm.c1] -= d; x[rm.r2 * 5 + rm.c2] += d;
                }
            }

            compute_rc_q(x, q);
            SemiEval nxt = evaluate_semi(x, q);
            double dE = nxt.energy - cur.energy;
            if (dE <= 0.0 || ur(rng) < std::exp(-dE / temp)) {
                cur = nxt;
                record_if_semi(x, cur, mode_name);
            } else {
                for (int i = 0; i < 25; ++i) x[i] = x_old[i];
            }
        }
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::cout << "SEMI_GENERAL_SA_DONE elapsed=" << elapsed << "s restarts=" << total_restarts
              << " steps=" << total_steps << " raw_semi=" << total_semi_hits_raw
              << " unique_semi=" << unique_semi_hits << " asym_semi=" << asym_semi_hits
              << " best_matches=" << best_matches_overall << " best_22_s2_gap=" << best_22_s2_gap << "\n";

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
    ofs << "  \"restarts\": " << total_restarts << ",\n";
    ofs << "  \"total_steps\": " << total_steps << ",\n";
    ofs << "  \"raw_semi_hits\": " << total_semi_hits_raw << ",\n";
    ofs << "  \"unique_semi_hits\": " << unique_semi_hits << ",\n";
    ofs << "  \"asym_semi_hits\": " << asym_semi_hits << ",\n";
    ofs << "  \"best_matches\": " << best_matches_overall << ",\n";
    ofs << "  \"best_22_s2_gap\": " << best_22_s2_gap << ",\n";
    ofs << "  \"best_hits\": [";
    for (size_t i = 0; i < best_hits.size(); ++i) {
        const auto& h = best_hits[i];
        ofs << (i ? "," : "") << "\n    {\"matches\":" << h.best_matches
            << ",\"s1_matches\":" << h.best_s1
            << ",\"s2_matches\":" << h.best_s2
            << ",\"S2\":" << h.s2_target
            << ",\"s1_gap\":" << h.s1_gap
            << ",\"s2_gap\":" << h.s2_gap
            << ",\"asym\":" << (h.asym_multiset ? "true" : "false")
            << ",\"gcd\":" << h.gcd_val
            << ",\"mode\":\"" << h.source_mode << "\""
            << ",\"grid\":" << flat_grid_to_json(h.permuted_grid.data())
            << ",\"raw_grid\":" << flat_grid_to_json(h.raw_grid.data()) << "}";
    }
    ofs << (best_hits.empty() ? "" : "\n  ") << "]\n";
    ofs << "}\n";
    return 0;
}
