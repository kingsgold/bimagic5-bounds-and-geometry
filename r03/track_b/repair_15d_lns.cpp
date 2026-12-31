// Round 3 Track B: Fast single-threaded 15D V_II (11/12 S1 automatic) SA/LNS repair
// targeting Type II 23/24 (11/12 S1 + 12/12 S2) and exact 24/24 squares.
// Seeded from benchmark 22/24 grids and random 15D V_II perturbations.

#include "b15_basis.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

static const int LINES[12][5] = {
    {0,1,2,3,4}, {5,6,7,8,9}, {10,11,12,13,14}, {15,16,17,18,19}, {20,21,22,23,24},
    {0,5,10,15,20}, {1,6,11,16,21}, {2,7,12,17,22}, {3,8,13,18,23}, {4,9,14,19,24},
    {0,6,12,18,24}, {4,8,12,16,20}
};

static inline int count_distinct_25(const int64_t x[25]) {
    int64_t tmp[25];
    for (int i = 0; i < 25; ++i) tmp[i] = x[i];
    std::sort(tmp, tmp + 25);
    int d = 1;
    for (int i = 1; i < 25; ++i) if (tmp[i] != tmp[i - 1]) ++d;
    return d;
}

static inline int mode_count_12(const int64_t arr[12], int64_t& mode_val) {
    int64_t tmp[12];
    for (int i = 0; i < 12; ++i) tmp[i] = arr[i];
    std::sort(tmp, tmp + 12);
    int best = 1, cur = 1;
    mode_val = tmp[0];
    for (int i = 1; i < 12; ++i) {
        if (tmp[i] == tmp[i - 1]) {
            ++cur;
            if (cur > best) { best = cur; mode_val = tmp[i]; }
        } else cur = 1;
    }
    return best;
}

static void eval_15d(const int64_t x[25], int& dist, int& s1_m, int& s2_m, int64_t& s2_mode, double& rel_err, double& energy) {
    dist = count_distinct_25(x);
    int64_t q[12];
    int64_t sum_q = 0;
    for (int l = 0; l < 12; ++l) {
        q[l] = 0;
        for (int k = 0; k < 5; ++k) q[l] += x[LINES[l][k]] * x[LINES[l][k]];
        sum_q += q[l];
    }
    int64_t s1_d1 = 0;
    for (int k = 0; k < 5; ++k) s1_d1 += x[LINES[11][k]];
    s1_m = (s1_d1 == 0) ? 12 : 11;
    s2_m = mode_count_12(q, s2_mode);
    if (sum_q == 0) { rel_err = 1e9; energy = 1e9; return; }
    double mean_q = (double)sum_q / 12.0;
    double l1 = 0.0;
    for (int l = 0; l < 12; ++l) l1 += std::abs((double)(q[l] - s2_mode));
    rel_err = l1 / (12.0 * mean_q);

    // Also include best 11-of-12 S2 error (in case Type I)
    int64_t qs[12];
    for (int l = 0; l < 12; ++l) qs[l] = q[l];
    std::sort(qs, qs + 12);
    double rel11 = (double)std::min(qs[10] - qs[0], qs[11] - qs[1]) / mean_q;

    energy = 20.0 * (25 - dist) + 0.15 * (12 - s2_m) + 4.0 * rel_err + 1.0 * rel11;
}

static bool solve_coords_15(const std::array<int64_t, 25>& x, std::array<int64_t, 15>& c_out) {
    double A[15][16]{};
    for (int i = 0; i < 15; ++i) {
        for (int j = 0; j < 15; ++j) {
            double s = 0;
            for (int k = 0; k < 25; ++k) s += B15[i][k] * B15[j][k];
            A[i][j] = s;
        }
        double b = 0;
        for (int k = 0; k < 25; ++k) b += B15[i][k] * (double)x[k];
        A[i][15] = b;
    }
    for (int col = 0; col < 15; ++col) {
        int piv = col;
        for (int r = col + 1; r < 15; ++r) if (std::abs(A[r][col]) > std::abs(A[piv][col])) piv = r;
        for (int k = col; k <= 15; ++k) std::swap(A[col][k], A[piv][k]);
        double inv = 1.0 / A[col][col];
        for (int k = col; k <= 15; ++k) A[col][k] *= inv;
        for (int r = 0; r < 15; ++r) {
            if (r == col) continue;
            double f = A[r][col];
            for (int k = col; k <= 15; ++k) A[r][k] -= f * A[col][k];
        }
    }
    for (int i = 0; i < 15; ++i) c_out[i] = (int64_t)std::llround(A[i][15]);
    for (int k = 0; k < 25; ++k) {
        int64_t s = 0;
        for (int i = 0; i < 15; ++i) s += c_out[i] * B15[i][k];
        if (s != x[k]) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    double max_secs = 35.0;
    if (argc >= 2) max_secs = std::atof(argv[1]);

    std::vector<std::array<int64_t, 25>> seed_grids = {
        {-20,-13,4,8,21, 13,20,-4,-21,-8, -16,16,0,17,-17, 12,-11,23,-14,-10, 11,-12,-23,10,14},
        {-27,-16,19,8,16, -14,35,-15,-2,-4, 14,0,-26,-13,25, 4,-11,2,30,-25, 23,-8,20,-23,-12},
        {-20,11,-43,33,19, -11,49,9,-31,-16, 23,-23,-4,-35,39, -33,-25,43,16,-1, 41,-12,-5,17,-41},
        {-732,-665,544,116,737, 665,732,-544,-737,-116, -676,676,0,677,-677, 127,-616,-787,610,666, 616,-127,787,-666,-610}
    };
    std::vector<std::array<int64_t, 15>> seed_coords;
    for (const auto& sg : seed_grids) {
        std::array<int64_t, 15> c;
        if (!solve_coords_15(sg, c)) {
            std::cerr << "Failed to decompose seed grid in B15!" << std::endl;
            return 1;
        }
        seed_coords.push_back(c);
    }

    std::mt19937_64 rng(987654321);
    auto t0 = std::chrono::steady_clock::now();

    long long evals = 0, restarts = 0, hits_23 = 0, hits_24 = 0;
    int best_sc = 0;
    double best_rel = 1e9;
    std::array<int64_t, 25> best_grid{};

    while (true) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= max_secs) break;
        ++restarts;

        std::array<int64_t, 15> c{};
        if (restarts % 5 != 0) {
            c = seed_coords[restarts % seed_coords.size()];
            int mult = (restarts % 3 == 0) ? 3 : 1;
            for (int i = 0; i < 15; ++i) c[i] = c[i] * mult + (int64_t)(rng() % 5) - 2;
        } else {
            for (int i = 0; i < 15; ++i) c[i] = (int64_t)(rng() % 41) - 20;
        }

        int64_t x[25]{};
        for (int k = 0; k < 25; ++k) for (int i = 0; i < 15; ++i) x[k] += c[i] * B15[i][k];

        int dist, s1m, s2m;
        int64_t s2mode;
        double rel, en;
        eval_15d(x, dist, s1m, s2m, s2mode, rel, en);

        for (int step = 0; step < 25000; ++step) {
            if ((step & 1023) == 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= max_secs) break;
            double temp = 0.4 * std::pow(0.002, (double)step / 25000.0);

            int nm = (rng() % 4 == 0) ? 2 : 1;
            int idx[2]; int64_t delta[2];
            int64_t x_try[25];
            for (int k = 0; k < 25; ++k) x_try[k] = x[k];

            bool ok_bounds = true;
            for (int m = 0; m < nm; ++m) {
                idx[m] = (int)(rng() % 15);
                delta[m] = (int64_t)(rng() % 11) - 5;
                if (delta[m] == 0) delta[m] = (rng() & 1) ? 1 : -1;
                if (std::abs(c[idx[m]] + delta[m]) > 2000) { ok_bounds = false; break; }
                for (int k = 0; k < 25; ++k) x_try[k] += delta[m] * B15[idx[m]][k];
            }
            if (!ok_bounds) continue;
            ++evals;

            int dist_t, s1m_t, s2m_t;
            int64_t s2mode_t;
            double rel_t, en_t;
            eval_15d(x_try, dist_t, s1m_t, s2m_t, s2mode_t, rel_t, en_t);

            bool accept = (en_t <= en) || (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < std::exp((en - en_t) / temp));
            if (accept) {
                for (int m = 0; m < nm; ++m) c[idx[m]] += delta[m];
                for (int k = 0; k < 25; ++k) x[k] = x_try[k];
                en = en_t;

                if (dist_t == 25) {
                    int tot = s1m_t + s2m_t;
                    if (tot >= 23) {
                        if (tot == 24) ++hits_24; else ++hits_23;
                        std::cout << "[15D HIT!] tot=" << tot << "/24 s1=" << s1m_t << " s2=" << s2m_t
                                  << " S2=" << s2mode_t << " grid:";
                        for (int k = 0; k < 25; ++k) std::cout << " " << x[k];
                        std::cout << std::endl;
                    }
                    if (tot > best_sc || (tot == best_sc && rel_t < best_rel)) {
                        best_sc = tot;
                        best_rel = rel_t;
                        for (int k = 0; k < 25; ++k) best_grid[k] = x[k];
                    }
                }
            }
        }
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "LNS_15D_SUMMARY restarts=" << restarts << " evals=" << evals
              << " hits_23=" << hits_23 << " hits_24=" << hits_24
              << " best_sc=" << best_sc << "/24 best_rel_err=" << best_rel
              << " dt=" << dt << "s" << std::endl;
    return 0;
}
