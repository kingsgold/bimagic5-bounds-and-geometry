#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>

using namespace std;

// Exhaustive search for 5x5 grids with entries in [-M, M], row/col/diag S1=0, S2=target_S2.
// Single-threaded, exact integer arithmetic.

struct RowInfo {
    array<int, 5> v;
};

int main(int argc, char** argv) {
    int M = 1;
    int min_s2 = 1;
    int max_s2 = 5;
    long long max_print = 100000;
    if (argc >= 2) M = atoi(argv[1]);
    if (argc >= 3) min_s2 = atoi(argv[2]);
    if (argc >= 4) max_s2 = atoi(argv[3]);
    if (argc >= 5) max_print = atoll(argv[4]);

    // Enumerate all 5-tuples with entries in [-M, M] and sum=0, grouped by S2
    map<int, vector<array<int, 5>>> by_s2;
    for (int a = -M; a <= M; ++a)
    for (int b = -M; b <= M; ++b)
    for (int c = -M; c <= M; ++c)
    for (int d = -M; d <= M; ++d) {
        int e = -(a + b + c + d);
        if (e < -M || e > M) continue;
        int s2 = a*a + b*b + c*c + d*d + e*e;
        if (s2 >= min_s2 && s2 <= max_s2) {
            by_s2[s2].push_back({a, b, c, d, e});
        }
    }

    int max_sq = M * M;
    long long total_found = 0;

    for (auto& [S2, rows] : by_s2) {
        int n_rows = (int)rows.size();
        // Index rows by first element or just iterate?
        // Better: fill row 0, row 1, row 2, row 3, then row 4 is determined by col sums = 0!
        //Wait: with 5 columns, col_sum = 0 determines row 4 uniquely!
        //And we also have remaining col sum of squares and diag sum of squares bounds!
        long long found_s2 = 0;
        array<int, 5> c1{}, c2{};
        int d0_1 = 0, d0_2 = 0;
        int d1_1 = 0, d1_2 = 0;
        array<int, 5> chosen{};

        // Pre-group rows by nothing? Wait: for M=1, n_rows <= 30. For M=2, n_rows <= ~200.
        //Wait: if n_rows ~ 200, iterating r0, r1, r2, r3 is 200^4 = 1.6e9 if unpruned!
        // So let's prune strongly using column sums and partial S2!
        // Actually, if we put row 0, row 4? Better: after row 2 (3 rows), remaining 2 rows have sum = -c1[j] and sq sum = S2 - c2[j].
        // Even better: for each column j, after r rows, remaining (5-r) entries in column j must sum to -c1[j] and sq sum to S2 - c2[j].
        // Maximum possible sq sum of k entries in [-M,M] with sum s: we can precompute reachable(k, s, rem_s2)!
        // For k in 1..4, s in [-4M, 4M], rem_s2 in [0, 5*M*M]:
        static bool reach[5][25][105];
        static bool init_done = false;
        // Recompute reach for current M
        for (int k = 0; k <= 4; ++k)
            for (int s = 0; s < 25; ++s)
                for (int q = 0; q < 105; ++q)
                    reach[k][s][q] = false;
        int off = 4 * M;
        reach[0][off][0] = true;
        for (int k = 0; k < 4; ++k) {
            for (int s = -k*M; s <= k*M; ++s) {
                for (int q = 0; q <= k*M*M; ++q) {
                    if (!reach[k][s + off][q]) continue;
                    for (int x = -M; x <= M; ++x) {
                        reach[k + 1][s + x + off][q + x*x] = true;
                    }
                }
            }
        }

        // Also symmetry breaking? Wait: if we want ALL solutions or canonical representatives, let's check count first.
        // Wait: to make M=2 fast, notice after row 3 (4 rows), row 4 is UNIQUELY determined: row4[j] = -c1[j].
        // After row 2 (3 rows), row 3 and row 4 must satisfy:
        // for each col j, row3[j] + row4[j] = -c1[j], and row3[j]^2 + row4[j]^2 = S2 - c2[j]!
        // THAT UNIQUELY DETERMINES {row3[j], row4[j]} up to swap!!
        // Because x + y = A and x^2 + y^2 = B => x*y = (A^2 - B)/2, so {x, y} are roots of t^2 - A*t + (A^2-B)/2 = 0!
        // WHOA!! After 3 rows, for EACH column j, there are AT MOST 2 choices for row3[j]! (1 if x==y, 2 if x!=y, 0 if no integer roots in [-M,M]!)
        // That means we NEVER iterate row 3 over `rows` — we just branch on at most 2^5 = 32 combinations after row 2!
        // Wait: even better, we can branch on row 0, row 1, and row 2 (or D0/D1?), so complexity is n_rows^3 * tiny!
        // For n_rows = 200, 200^3 = 8e6, which with pruning takes < 0.05 seconds!!

        // Precompute pair lookup: given (A = -c1, B = S2 - c2), store valid (x, y) pairs in [-M, M]!
        int A_off = 3 * M;
        vector<vector<vector<pair<int,int>>>> pairs(6 * M + 1, vector<vector<pair<int,int>>>(S2 + 1));
        for (int x = -M; x <= M; ++x) {
            for (int y = -M; y <= M; ++y) {
                int A = x + y;
                int B = x*x + y*y;
                if (A >= -3*M && A <= 3*M && B <= S2) {
                    pairs[A + A_off][B].push_back({x, y});
                }
            }
        }

        // Also build a hash/set or sorted list of valid rows? No, we just check if row3 and row4 are in `by_s2` (sum==0 and sq_sum==S2)!
        auto valid_row = [&](const array<int, 5>& r) -> bool {
            int s1 = 0, s2 = 0;
            for (int j = 0; j < 5; ++j) { s1 += r[j]; s2 += r[j]*r[j]; }
            return s1 == 0 && s2 == S2;
        };

        // Iterate r0, r1, r2
        // Wait: to avoid huge output, print first few and count total, or save distinct G32-canonical or all?
        // Let's print count per S2 and save up to say 2000 grids or all if small.
        for (int i0 = 0; i0 < n_rows; ++i0) {
            const auto& r0 = rows[i0];
            for (int i1 = 0; i1 < n_rows; ++i1) {
                const auto& r1 = rows[i1];
                // Quick check on reachability for k=3 remaining rows
                bool ok1 = true;
                for (int j = 0; j < 5; ++j) {
                    int s = -(r0[j] + r1[j]);
                    int q = S2 - (r0[j]*r0[j] + r1[j]*r1[j]);
                    if (s < -3*M || s > 3*M || q < 0 || q > 3*M*M || !reach[3][s + off][q]) {
                        ok1 = false; break;
                    }
                }
                if (!ok1) continue;
                int d0_1_p = r0[0] + r1[1], d0_2_p = r0[0]*r0[0] + r1[1]*r1[1];
                int d1_1_p = r0[4] + r1[3], d1_2_p = r0[4]*r0[4] + r1[3]*r1[3];
                if (d0_1_p < -3*M || d0_1_p > 3*M || S2 - d0_2_p < 0 || S2 - d0_2_p > 3*M*M || !reach[3][-d0_1_p + off][S2 - d0_2_p]) continue;
                if (d1_1_p < -3*M || d1_1_p > 3*M || S2 - d1_2_p < 0 || S2 - d1_2_p > 3*M*M || !reach[3][-d1_1_p + off][S2 - d1_2_p]) continue;

                for (int i2 = 0; i2 < n_rows; ++i2) {
                    const auto& r2 = rows[i2];
                    int d0_1_2 = d0_1_p + r2[2], d0_2_2 = d0_2_p + r2[2]*r2[2];
                    int d1_1_2 = d1_1_p + r2[2], d1_2_2 = d1_2_p + r2[2]*r2[2];
                    if (d0_1_2 < -2*M || d0_1_2 > 2*M || S2 - d0_2_2 < 0 || S2 - d0_2_2 > 2*M*M) continue;
                    if (d1_1_2 < -2*M || d1_1_2 > 2*M || S2 - d1_2_2 < 0 || S2 - d1_2_2 > 2*M*M) continue;
                    if (pairs[-d0_1_2 + A_off][S2 - d0_2_2].empty()) continue;
                    if (pairs[-d1_1_2 + A_off][S2 - d1_2_2].empty()) continue;

                    bool ok2 = true;
                    array<const vector<pair<int,int>>*, 5> cand;
                    for (int j = 0; j < 5; ++j) {
                        int A = -(r0[j] + r1[j] + r2[j]);
                        int B = S2 - (r0[j]*r0[j] + r1[j]*r1[j] + r2[j]*r2[j]);
                        if (A < -2*M || A > 2*M || B < 0 || B > 2*M*M || pairs[A + A_off][B].empty()) {
                            ok2 = false; break;
                        }
                        cand[j] = &pairs[A + A_off][B];
                    }
                    if (!ok2) continue;

                    // Now iterate Cartesian product of cand[0..4] (at most 2^5 = 32)
                    for (auto [x0, y0] : *cand[0])
                    for (auto [x1, y1] : *cand[1])
                    for (auto [x2, y2] : *cand[2])
                    for (auto [x3, y3] : *cand[3])
                    for (auto [x4, y4] : *cand[4]) {
                        if (x0 + x1 + x2 + x3 + x4 != 0) continue;
                        if (x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 != S2) continue;
                        // Check y row automatically has sum=0 and sq_sum=S2! (Wait: let's verify!)
                        // Sum of y = -(sum r0+r1+r2 + sum x) = 0.
                        // Sum of y^2 = 5*S2 - sum(r0^2+r1^2+r2^2+x^2) = S2.
                        // Only need to check D0 and D1!
                        if (d0_1_2 + x3 + y4 != 0) continue;
                        if (d0_2_2 + x3*x3 + y4*y4 != S2) continue;
                        if (d1_1_2 + x1 + y0 != 0) continue;
                        if (d1_2_2 + x1*x1 + y0*y0 != S2) continue;

                        ++found_s2;
                        if (found_s2 <= max_print) {
                            // print grid on one line
                            cout << "SOL M=" << M << " S2=" << S2 << " :";
                            for (int v : r0) cout << " " << v;
                            for (int v : r1) cout << " " << v;
                            for (int v : r2) cout << " " << v;
                            cout << " " << x0 << " " << x1 << " " << x2 << " " << x3 << " " << x4;
                            cout << " " << y0 << " " << y1 << " " << y2 << " " << y3 << " " << y4 << "\n";
                        }
                    }
                }
            }
        }
        cerr << "M=" << M << " S2=" << S2 << " n_rows=" << n_rows << " found=" << found_s2 << "\n";
        total_found += found_s2;
    }
    cerr << "TOTAL M=" << M << " found=" << total_found << "\n";
    return 0;
}
