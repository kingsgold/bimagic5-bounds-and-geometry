#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <chrono>
#include <set>
#ifdef USE_SKEW
#include "skew_p4_data.hpp"
#else
#include "inv4_p15_data.hpp"
#endif

using namespace std;
using i128 = __int128_t;
using i64 = long long;

static i128 abs128(i128 x) { return x < 0 ? -x : x; }
static i128 gcd128(i128 a, i128 b) {
    a = abs128(a); b = abs128(b);
    while (b != 0) { i128 t = a % b; a = b; b = t; }
    return a;
}

static bool is_square128(i128 x, i128& root) {
    if (x < 0) return false;
    if (x == 0) { root = 0; return true; }
    // integer sqrt via Newton/binary search
    double approx = sqrt((double)x);
    i128 r = (i128)approx;
    if (r < 1) r = 1;
    // Newton steps
    for (int it = 0; it < 6; ++it) {
        r = (r + x / r) / 2;
    }
    while (r * r > x) --r;
    while ((r + 1) * (r + 1) <= x) ++r;
    if (r * r == x) { root = r; return true; }
    return false;
}

static i128 eval_q4(const i64 M[4][4], const array<i128, 4>& u, const array<i128, 4>& v) {
    i128 s = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            s += u[i] * (i128)M[i][j] * v[j];
    return s;
}

int main(int argc, char** argv) {
    auto t0 = chrono::steady_clock::now();
    int B = 20;
    if (argc >= 2) B = atoi(argv[1]);

    // Precompute all 120 transversals and 2700 1-intersecting pairs
    vector<array<int, 5>> trans;
    array<int, 5> perm = {0, 1, 2, 3, 4};
    do {
        array<int, 5> t;
        for (int r = 0; r < 5; ++r) t[r] = 5 * r + perm[r];
        trans.push_back(t);
    } while (next_permutation(perm.begin(), perm.end()));

    vector<pair<int, int>> pairs_1int;
    for (int i = 0; i < 120; ++i) {
        for (int j = i + 1; j < 120; ++j) {
            int ov = 0;
            for (int r = 0; r < 5; ++r) if (trans[i][r] == trans[j][r]) ++ov;
            if (ov == 1) pairs_1int.push_back({i, j});
        }
    }

    long long up_tested = 0;
    long long rat_hits = 0;
    long long hits_25 = 0;
    int best_pair_score = 20;
    set<array<i64, 25>> seen_25;

    for (int u0 = 0; u0 <= B; ++u0)
    for (int u1 = -B; u1 <= B; ++u1)
    for (int u2 = -B; u2 <= B; ++u2)
    for (int u3 = -B; u3 <= B; ++u3) {
        if (u0 == 0) {
            if (u1 < 0) continue;
            if (u1 == 0 && u2 < 0) continue;
            if (u1 == 0 && u2 == 0 && u3 <= 0) continue;
        }
        int g_up = std::gcd(abs(u0), std::gcd(abs(u1), std::gcd(abs(u2), abs(u3))));
        if (g_up != 1) continue;
        ++up_tested;

        array<i128, 4> up = {u0, u1, u2, u3};
        i128 A1 = eval_q4(E1_P, up, up);
        i128 A2 = eval_q4(E2_P, up, up);
        if (A1 == 0 && A2 == 0) continue;

        // Build 2x4 rows r0 = up * O1_PM, r1 = up * O2_PM
        i128 r0[4] = {0}, r1[4] = {0};
        for (int j = 0; j < 4; ++j) {
            for (int i = 0; i < 4; ++i) {
                r0[j] += up[i] * (i128)O1_PM[i][j];
                r1[j] += up[i] * (i128)O2_PM[i][j];
            }
        }
        // Find invertible 2x2 minor (p, q)
        int pi = -1, qi = -1;
        i128 det = 0;
        for (int i = 0; i < 4 && pi < 0; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                i128 d = r0[i] * r1[j] - r0[j] * r1[i];
                if (d != 0) { pi = i; qi = j; det = d; break; }
            }
        }
        if (pi < 0) continue; // only check generic 2D nullspace

        int free_cols[2], fc = 0;
        for (int k = 0; k < 4; ++k) if (k != pi && k != qi) free_cols[fc++] = k;

        array<i128, 4> ns[2];
        for (int b = 0; b < 2; ++b) {
            int fk = free_cols[b];
            ns[b] = {0, 0, 0, 0};
            ns[b][fk] = det;
            ns[b][pi] = -(r1[qi] * r0[fk] - r0[qi] * r1[fk]);
            ns[b][qi] = -(r0[pi] * r1[fk] - r1[pi] * r0[fk]);
            i128 g = gcd128(ns[b][0], gcd128(ns[b][1], gcd128(ns[b][2], ns[b][3])));
            if (g > 1) for (int k = 0; k < 4; ++k) ns[b][k] /= g;
        }
        const auto& a = ns[0];
        const auto& b = ns[1];

        i128 q1_ss = eval_q4(E1_M, a, a), q1_st = eval_q4(E1_M, a, b), q1_tt = eval_q4(E1_M, b, b);
        i128 q2_ss = eval_q4(E2_M, a, a), q2_st = eval_q4(E2_M, a, b), q2_tt = eval_q4(E2_M, b, b);

        i128 c2 = A2 * q1_ss - A1 * q2_ss;
        i128 c1 = 2 * (A2 * q1_st - A1 * q2_st);
        i128 c0 = A2 * q1_tt - A1 * q2_tt;

        i128 disc = c1 * c1 - 4 * c2 * c0;
        i128 sd = 0;
        if (!is_square128(disc, sd)) continue;

        pair<i128, i128> roots[2];
        int nr = 0;
        if (c2 == 0) {
            if (c1 != 0) roots[nr++] = {-c0, c1};
        } else {
            roots[nr++] = {-c1 + sd, 2 * c2};
            if (sd != 0) roots[nr++] = {-c1 - sd, 2 * c2};
        }

        for (int ri = 0; ri < nr; ++ri) {
            i128 sn = roots[ri].first, td = roots[ri].second;
            if (td == 0) continue;
            i128 g_rt = gcd128(sn, td);
            if (g_rt > 1) { sn /= g_rt; td /= g_rt; }

            array<i128, 4> um;
            for (int k = 0; k < 4; ++k) um[k] = sn * a[k] + td * b[k];
            i128 g_um = gcd128(um[0], gcd128(um[1], gcd128(um[2], um[3])));
            if (g_um > 1) for (int k = 0; k < 4; ++k) um[k] /= g_um;

            i128 num_l = (A1 != 0) ? -eval_q4(E1_M, um, um) : -eval_q4(E2_M, um, um);
            i128 den_l = (A1 != 0) ? A1 : A2;
            if (num_l == 0 || den_l == 0) continue;
            if ((num_l > 0) != (den_l > 0)) continue;
            num_l = abs128(num_l); den_l = abs128(den_l);
            i128 gl = gcd128(num_l, den_l);
            num_l /= gl; den_l /= gl;

            i128 lam_n = 0, lam_d = 0;
            if (!is_square128(num_l, lam_n) || !is_square128(den_l, lam_d)) continue;

            ++rat_hits;
            array<i128, 8> full8 = {
                lam_n * up[0], lam_n * up[1], lam_n * up[2], lam_n * up[3],
                lam_d * um[0], lam_d * um[1], lam_d * um[2], lam_d * um[3]
            };
            array<i128, 25> g128{};
            for (int k = 0; k < 25; ++k) {
                i128 s = 0;
                for (int r = 0; r < 8; ++r) s += full8[r] * (i128)B_PM_25[r][k];
                g128[k] = s;
            }
            i128 gg = 0;
            for (int k = 0; k < 25; ++k) gg = gcd128(gg, g128[k]);
            if (gg > 1) for (int k = 0; k < 25; ++k) g128[k] /= gg;
            // canonical sign: first nonzero > 0
            int fnz = 0;
            for (int k = 0; k < 25; ++k) if (g128[k] != 0) { fnz = (g128[k] > 0 ? 1 : -1); break; }
            if (fnz < 0) for (int k = 0; k < 25; ++k) g128[k] = -g128[k];

            array<i64, 25> grid{};
            for (int k = 0; k < 25; ++k) grid[k] = (i64)g128[k];
            array<i64, 25> gs = grid;
            sort(gs.begin(), gs.end());
            int dist = (int)(unique(gs.begin(), gs.end()) - gs.begin());
            if (dist != 25) continue;

            if (!seen_25.insert(grid).second) continue;
            ++hits_25;

            // Compute S2 (row 0) and check all 120 transversals!
            i128 s2_0 = 0;
            for (int c = 0; c < 5; ++c) s2_0 += (i128)grid[c] * grid[c];
            uint8_t t_s1[120] = {0}, t_s2[120] = {0};
            int n_s1 = 0, n_s2 = 0, n_both = 0;
            for (int ti = 0; ti < 120; ++ti) {
                i128 s1 = 0, s2 = 0;
                for (int r = 0; r < 5; ++r) {
                    i128 v = grid[trans[ti][r]];
                    s1 += v; s2 += v * v;
                }
                if (s1 == 0) { t_s1[ti] = 1; ++n_s1; }
                if (s2 == s2_0) { t_s2[ti] = 1; ++n_s2; }
                if (t_s1[ti] && t_s2[ti]) ++n_both;
            }
            int local_best = 20;
            pair<int,int> best_ij = {-1, -1};
            for (auto [i, j] : pairs_1int) {
                int sc = 20 + t_s1[i] + t_s1[j] + t_s2[i] + t_s2[j];
                if (sc > local_best) { local_best = sc; best_ij = {i, j}; }
            }
            if (local_best > best_pair_score || local_best >= 23 || n_both > 0 || hits_25 <= 10) {
                if (local_best > best_pair_score) best_pair_score = local_best;
                i64 ma = 0;
                for (i64 v : grid) ma = max(ma, abs(v));
                cout << "25-DIST #" << hits_25 << " max_abs=" << ma << " S2=" << (long long)s2_0
                     << " pair=" << local_best << "/24 (n_s1=" << n_s1 << ", n_s2=" << n_s2 << ", n_both=" << n_both << ")\n";
                if (local_best >= 23 || ma <= 50) {
                    cout << "  grid:";
                    for (i64 v : grid) cout << " " << v;
                    cout << "\n";
                }
            }
        }
    }
    auto t1 = chrono::steady_clock::now();
    double secs = chrono::duration<double>(t1 - t0).count();
    cout << "DONE B=" << B << ": up_tested=" << up_tested << " rat_hits=" << rat_hits
         << " unique_25_dist=" << hits_25 << " best_pair=" << best_pair_score << "/24 time=" << secs << "s\n";
    return 0;
}
