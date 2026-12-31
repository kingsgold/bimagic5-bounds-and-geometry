#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <chrono>
#include <random>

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
    double approx = sqrt((double)x);
    i128 r = (i128)approx;
    if (r < 1) r = 1;
    for (int it = 0; it < 6; ++it) r = (r + x / r) / 2;
    while (r * r > x) --r;
    while ((r + 1) * (r + 1) <= x) ++r;
    if (r * r == x) { root = r; return true; }
    return false;
}

// Compute X = 5*det(q*I+K)*U - det(q*I+K)*J_5 for K/q (scaled integer skew K, scalar q > 0)
static bool cayley_grid_exact(const array<i64, 6>& p, i64 q, array<i128, 25>& grid_out) {
    i128 K[5][5] = {};
    K[0][1] = p[0]; K[1][0] = -p[0];
    K[0][2] = p[1]; K[2][0] = -p[1];
    K[0][3] = p[2]; K[3][0] = -p[2];
    K[1][2] = p[3]; K[2][1] = -p[3];
    K[1][3] = p[4]; K[3][1] = -p[4];
    K[2][3] = p[5]; K[3][2] = -p[5];
    for (int i = 0; i < 4; ++i) {
        i128 s = -(K[i][0] + K[i][1] + K[i][2] + K[i][3]);
        K[i][4] = s; K[4][i] = -s;
    }
    i128 A[5][10];
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            i128 dq = (i == j) ? (i128)q : 0;
            A[i][j] = dq + K[i][j];
            A[i][5 + j] = dq - K[i][j];
        }
    }
    i128 prev = 1;
    for (int k = 0; k < 5; ++k) {
        i128 piv = A[k][k];
        if (piv == 0) return false;
        for (int i = 0; i < 5; ++i) {
            if (i == k) continue;
            for (int j = k + 1; j < 10; ++j) {
                A[i][j] = (A[i][j] * piv - A[i][k] * A[k][j]) / prev;
            }
            A[i][k] = 0;
        }
        prev = piv;
    }
    i128 det = A[4][4];
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c)
            grid_out[5 * r + c] = 5 * A[r][5 + c] - det;

    i128 g = 0;
    for (int k = 0; k < 25; ++k) g = gcd128(g, grid_out[k]);
    if (g > 1) for (int k = 0; k < 25; ++k) grid_out[k] /= g;
    return true;
}

// Compute unreduced X_raw = 5*det*U - det*J_5 (with q=1) so polynomial in t is exact degree 2!
static void cayley_grid_unreduced(const array<i64, 6>& p, array<i128, 25>& grid_out) {
    i128 K[5][5] = {};
    K[0][1] = p[0]; K[1][0] = -p[0];
    K[0][2] = p[1]; K[2][0] = -p[1];
    K[0][3] = p[2]; K[3][0] = -p[2];
    K[1][2] = p[3]; K[2][1] = -p[3];
    K[1][3] = p[4]; K[3][1] = -p[4];
    K[2][3] = p[5]; K[3][2] = -p[5];
    for (int i = 0; i < 4; ++i) {
        i128 s = -(K[i][0] + K[i][1] + K[i][2] + K[i][3]);
        K[i][4] = s; K[4][i] = -s;
    }
    i128 A[5][10];
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            i128 dq = (i == j) ? 1 : 0;
            A[i][j] = dq + K[i][j];
            A[i][5 + j] = dq - K[i][j];
        }
    }
    i128 prev = 1;
    for (int k = 0; k < 5; ++k) {
        i128 piv = A[k][k];
        for (int i = 0; i < 5; ++i) {
            if (i == k) continue;
            for (int j = k + 1; j < 10; ++j) {
                A[i][j] = (A[i][j] * piv - A[i][k] * A[k][j]) / prev;
            }
            A[i][k] = 0;
        }
        prev = piv;
    }
    i128 det = A[4][4];
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c)
            grid_out[5 * r + c] = 5 * A[r][5 + c] - det;
}

int main(int argc, char** argv) {
    int n_curves = 20000;
    if (argc >= 2) n_curves = atoi(argv[1]);
    auto t0 = chrono::steady_clock::now();
    vector<array<int, 5>> trans;
    array<int, 5> perm = {0, 1, 2, 3, 4};
    do {
        array<int, 5> t;
        for (int r = 0; r < 5; ++r) t[r] = 5 * r + perm[r];
        trans.push_back(t);
    } while (next_permutation(perm.begin(), perm.end()));

    vector<pair<int, int>> pairs_1int;
    for (int i = 0; i < 120; ++i)
        for (int j = i + 1; j < 120; ++j) {
            int ov = 0;
            for (int r = 0; r < 5; ++r) if (trans[i][r] == trans[j][r]) ++ov;
            if (ov == 1) pairs_1int.push_back({i, j});
        }

    auto eval_grid = [&](const array<i128, 25>& grid, int& best_pair, int& n_s1, int& n_s2, int& n_both) -> bool {
        array<i128, 25> gs = grid;
        sort(gs.begin(), gs.end());
        if (unique(gs.begin(), gs.end()) - gs.begin() != 25) return false;
        i128 s2_0 = 0;
        for (int c = 0; c < 5; ++c) s2_0 += grid[c] * grid[c];
        uint8_t ts1[120] = {0}, ts2[120] = {0};
        n_s1 = 0; n_s2 = 0; n_both = 0;
        for (int ti = 0; ti < 120; ++ti) {
            i128 s1 = 0, s2 = 0;
            for (int r = 0; r < 5; ++r) {
                i128 v = grid[trans[ti][r]];
                s1 += v; s2 += v * v;
            }
            if (s1 == 0) { ts1[ti] = 1; ++n_s1; }
            if (s2 == s2_0) { ts2[ti] = 1; ++n_s2; }
            if (ts1[ti] && ts2[ti]) ++n_both;
        }
        best_pair = 20;
        for (auto [i, j] : pairs_1int) {
            int sc = 20 + ts1[i] + ts1[j] + ts2[i] + ts2[j];
            if (sc > best_pair) best_pair = sc;
        }
        return true;
    };

    // Part 1: Exhaustive [-3, 3]^6 (7^6/2 = 58,824 grids)
    long long tested1 = 0, n25_1 = 0;
    int max_pair = 20, max_s1 = 0, max_s2 = 0, max_both = 0;
    int B = 3;
    for (int p0 = 0; p0 <= B; ++p0)
    for (int p1 = -B; p1 <= B; ++p1)
    for (int p2 = -B; p2 <= B; ++p2)
    for (int p3 = -B; p3 <= B; ++p3)
    for (int p4 = -B; p4 <= B; ++p4)
    for (int p5 = -B; p5 <= B; ++p5) {
        if (p0 == 0 && p1 < 0) continue;
        array<i64, 6> p = {p0, p1, p2, p3, p4, p5};
        array<i128, 25> g;
        if (!cayley_grid_exact(p, 1, g)) continue;
        ++tested1;
        int bp, ns1, ns2, nb;
        if (!eval_grid(g, bp, ns1, ns2, nb)) continue;
        ++n25_1;
        if (bp > max_pair || nb > max_both || ns2 > max_s2 || bp >= 22) {
            if (bp > max_pair) max_pair = bp;
            if (nb > max_both) max_both = nb;
            if (ns1 > max_s1) max_s1 = ns1;
            if (ns2 > max_s2) max_s2 = ns2;
            if (bp >= 22 || nb > 0) {
                cout << "[BOX] pair=" << bp << "/24 s1=" << ns1 << " s2=" << ns2 << " both=" << nb
                     << " p=(" << p0 << "," << p1 << "," << p2 << "," << p3 << "," << p4 << "," << p5 << ")\n";
            }
        }
    }
    cout << "Part 1 ([-3,3]^6): tested=" << tested1 << " n25=" << n25_1
         << " max_pair=" << max_pair << "/24 max_s1=" << max_s1 << " max_s2=" << max_s2 << " max_both=" << max_both << "\n";

    // Part 2: 20,000 random rank-2 Cayley curves K(t) = K0 + t * E01, solving S1(T_i)(t)=0!
    mt19937_64 rng(42);
    uniform_int_distribution<int> dist8(-8, 8);
    long long curve_roots = 0, curve_25 = 0;
    int printed_22 = 0;
    for (int tr = 0; tr < n_curves; ++tr) {
        array<i64, 6> p = {0, dist8(rng), dist8(rng), dist8(rng), dist8(rng), dist8(rng)};
        array<i128, 25> g0, g1, g2;
        cayley_grid_unreduced(p, g0);
        p[0] = 1; cayley_grid_unreduced(p, g1);
        p[0] = 2; cayley_grid_unreduced(p, g2);
        // Check S1(T_ti)(t) = 0 for ti in 0..119!
        for (int ti = 0; ti < 120; ++ti) {
            i128 y0 = 0, y1 = 0, y2 = 0;
            for (int r = 0; r < 5; ++r) {
                int idx = trans[ti][r];
                y0 += g0[idx]; y1 += g1[idx]; y2 += g2[idx];
            }
            // Fit a*t^2 + b*t + c: y(0)=c, y(1)=a+b+c, y(2)=4a+2b+c
            i128 c = y0;
            i128 a2 = y2 - 2 * y1 + y0; // = 2*a
            if (a2 % 2 != 0) continue;
            i128 a = a2 / 2;
            i128 b = y1 - y0 - a;
            i128 disc = b * b - 4 * a * c;
            i128 sd = 0;
            if (!is_square128(disc, sd)) continue;
            pair<i128, i128> rts[2];
            int nr = 0;
            if (a == 0) {
                if (b != 0) rts[nr++] = {-c, b};
            } else {
                rts[nr++] = {-b + sd, 2 * a};
                if (sd != 0) rts[nr++] = {-b - sd, 2 * a};
            }
            for (int ri = 0; ri < nr; ++ri) {
                i128 pn = rts[ri].first, qd = rts[ri].second;
                if (qd == 0) continue;
                if (qd < 0) { pn = -pn; qd = -qd; }
                i128 gr = gcd128(pn, qd);
                pn /= gr; qd /= gr;
                if (abs128(pn) > 1000000 || qd > 1000000) continue;
                array<i64, 6> p_scaled = {(i64)pn, p[1]*(i64)qd, p[2]*(i64)qd, p[3]*(i64)qd, p[4]*(i64)qd, p[5]*(i64)qd};
                array<i128, 25> gx;
                if (!cayley_grid_exact(p_scaled, (i64)qd, gx)) continue;
                ++curve_roots;
                int bp, ns1, ns2, nb;
                if (!eval_grid(gx, bp, ns1, ns2, nb)) continue;
                ++curve_25;
                if (bp > max_pair || nb > max_both || bp >= 22) {
                    if (bp > max_pair) max_pair = bp;
                    if (nb > max_both) max_both = nb;
                    if (bp >= 23 || nb > 0 || (bp == 22 && printed_22 < 2)) {
                        if (bp == 22) ++printed_22;
                        cout << "[CURVE HIT!] pair=" << bp << "/24 s1=" << ns1 << " s2=" << ns2 << " both=" << nb << "\n";
                        cout << "  grid:";
                        for (int k = 0; k < 25; ++k) cout << " " << (long long)gx[k];
                        cout << "\n";
                    }
                }
            }
        }
    }
    auto t1 = chrono::steady_clock::now();
    double secs = chrono::duration<double>(t1 - t0).count();
    cout << "Part 2 (20k curves): roots=" << curve_roots << " n25=" << curve_25
         << " overall_max_pair=" << max_pair << "/24 max_both=" << max_both << " time=" << secs << "s\n";
    return 0;
}
