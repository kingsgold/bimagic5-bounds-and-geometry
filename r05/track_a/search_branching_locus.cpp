// Search ALL integer points A in (U_pi^+ cap V) for S2 <= S2_max (no distinctness filter!)
// and check det M(A) == 0 (branching locus where V_nondeg meets U_pi^+ cap V).
// Also supports F_p mode? Here we do exact Z search over S2 in [S2_min, S2_max].
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <unordered_map>
#include <vector>

// pi = [3, 0, 2, 4, 1], pi_inv = [1, 4, 2, 0, 3]
// S = P_pi * A is symmetric: S_{r,c} = A_{pi[r], c}
// Rows of S are rows of A; T = {S_{1,0}, S_{4,1}, S_{2,2}, S_{0,3}, S_{3,4}} has sum=0, sum_sq=S2.

static inline int isqrt_exact(int64_t x) {
    if (x < 0) return -1;
    int64_t r = (int64_t)std::llround(std::sqrt((double)x));
    while (r * r < x) ++r;
    while (r * r > x) --r;
    return (r * r == x) ? (int)r : -1;
}

// Evaluate det M(A) modulo 1000000007 and 1000000009 (and exact __int128 if needed)
// Actually we can compute M(A) directly from grid A[5][5]!
// Remember the 5 odd equations (R0-C1, R1-C4, R2-C2, R3-C0, D0-D1) on B in U_pi^-.
// Even simpler: compute M(A) directly in u_plus coords or 5x5 matrix from A!
// Let's embed the exact 9x25 and 5x5x9 tables or compute u_plus coords?
// Wait: A is in U_pi^+, we only need M(A) which has 5 rows (R0, R1, R2, R3, D0) dotted with the 5 basis vectors of U_pi^-!
static const int B_BASIS[5][25] = {
    {0, 0, -1, 1, 0,  0, 0, 0, 0, 0,  0, 1, 0, -1, 0,  0, 0, 0, 0, 0,  0, -1, 1, 0, 0},
    {-1, 0, 0, 1, 0,  1, 0, 0, -1, 0, 0, 0, 0, 0, 0,   0, 1, 0, 0, -1, 0, -1, 0, 0, 1},
    {0, 0, 0, 1, -1,  -1, 1, 0, 0, 0, 0, 0, 0, 0, 0,   0, 0, 0, -1, 1, 1, -1, 0, 0, 0},
    {0, 0, 0, 0, 0,   -1, 0, 1, 0, 0, 1, 0, 0, 0, -1,  0, 0, -1, 0, 1, 0, 0, 0, 0, 0},
    {0, 0, 1, -1, 0,  0, 0, -1, 1, 0, 1, -1, 0, -1, 1, 0, 0, -1, 1, 0, -1, 1, 1, 0, -1}
};
static const int ODD_LINES[5][5] = {
    {0, 1, 2, 3, 4},     // R0
    {5, 6, 7, 8, 9},     // R1
    {10, 11, 12, 13, 14},// R2
    {15, 16, 17, 18, 19},// R3
    {0, 6, 12, 18, 24}   // D0
};

// Exact determinant of 5x5 int64 matrix mod P (two primes, plus double check exact over Q via Bareiss)
int64_t det5_bareiss(int64_t M[5][5]) {
    // Fraction-free Bareiss with __int128
    __int128 a[5][5];
    for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) a[i][j] = M[i][j];
    __int128 prev = 1;
    int sign = 1;
    for (int k = 0; k < 4; ++k) {
        if (a[k][k] == 0) {
            int sw = -1;
            for (int r = k + 1; r < 5; ++r) if (a[r][k] != 0) { sw = r; break; }
            if (sw < 0) return 0;
            for (int c = k; c < 5; ++c) std::swap(a[k][c], a[sw][c]);
            sign = -sign;
        }
        for (int i = k + 1; i < 5; ++i) {
            for (int j = k + 1; j < 5; ++j) {
                a[i][j] = (a[i][j] * a[k][k] - a[i][k] * a[k][j]) / prev;
            }
        }
        prev = a[k][k];
    }
    return (int64_t)(sign * a[4][4]);
}

int main(int argc, char** argv) {
    int S2_min = (argc > 1) ? std::atoi(argv[1]) : 2;
    int S2_max = (argc > 2) ? std::atoi(argv[2]) : 5000;
    auto t0 = std::chrono::steady_clock::now();

    uint64_t total_sym_sols = 0;
    uint64_t prim_sym_sols = 0;
    uint64_t branching_hits = 0;
    int max_dist_branching = 0;

    for (int S2 = S2_min; S2 <= S2_max; S2 += 2) {
        // S2 must be even (sum of 5 ints = 0 => sum_sq is even)
        int max_x = (int)std::floor(std::sqrt((double)S2 * 0.8 + 1e-9));
        // Wait: max |x_i| given sum x_i = 0, sum x_i^2 = S2: x0^2 + (x0^2)/4 <= S2 => |x0| <= sqrt(4/5 * S2)
        // Generate all ordered 5-tuples? No! Generate unordered 5-multisets first, then index by first element!
        std::vector<std::array<int, 5>> multisets;
        for (int a0 = -max_x; a0 <= 0; ++a0) {
            for (int a1 = a0; a1 <= max_x; ++a1) {
                int s2 = a0 + a1;
                int q2 = a0 * a0 + a1 * a1;
                if (q2 > S2) continue;
                for (int a2 = a1; a2 <= max_x; ++a2) {
                    int s3 = s2 + a2;
                    int q3 = q2 + a2 * a2;
                    int64_t disc = 2LL * (S2 - q3) - (int64_t)s3 * s3;
                    if (disc < 0) continue;
                    int d = isqrt_exact(disc);
                    if (d < 0) continue;
                    if ((-s3 - d) & 1) continue;
                    int a3 = (-s3 - d) / 2;
                    int a4 = (-s3 + d) / 2;
                    if (a3 < a2) continue;
                    multisets.push_back({a0, a1, a2, a3, a4});
                }
            }
        }
        if (multisets.empty()) continue;

        // Expand all ordered 5-tuples and index by element x -> list of ordered 5-tuples starting with x,
        // and by ordered pair (x, y) -> list of remaining 3-tuples?
        // Actually, for Row 0 we iterate over all ordered 5-tuples (or just nonzero/canonical).
        // Let's build:
        // 1. all_tuples: all distinct permutations of each multiset
        // 2. by_first[x]: indices into all_tuples where t[0] == x
        // 3. by_pair013: map (t[0], t[1], t[3])? No, T is {S10, S41, S22, S03, S34}, so T has S10=S01, S03, S41=S14!
        //    So if we index all_tuples by (t[0], t[1], t[2]) for T (3 elements fixed -> 2 elements remaining (S22, S34))!
        std::vector<std::array<int, 5>> tuples;
        for (auto m : multisets) {
            std::sort(m.begin(), m.end());
            do {
                tuples.push_back(m);
            } while (std::next_permutation(m.begin(), m.end()));
        }

        // Offset by max_x
        int span = 2 * max_x + 1;
        std::vector<std::vector<int>> by_first(span);
        for (int idx = 0; idx < (int)tuples.size(); ++idx) {
            by_first[tuples[idx][0] + max_x].push_back(idx);
        }

        // Index unordered pairs? No, T is ordered as (S01, S14, S03, S22, S34) -> any permutation of a tuple in `tuples`!
        // Map key = pack(S01, S14, S03) -> list of (S22, S34) pairs!
        auto pack3 = [](int a, int b, int c) -> uint64_t {
            return ((uint64_t)(uint16_t)(a + 32768) << 32) |
                   ((uint64_t)(uint16_t)(b + 32768) << 16) |
                   (uint64_t)(uint16_t)(c + 32768);
        };
        std::unordered_map<uint64_t, std::vector<std::pair<int, int>>> t_map;
        t_map.reserve(tuples.size() * 4);
        for (const auto& t : tuples) {
            // (t[0], t[1], t[2]) -> (t[3], t[4])
            t_map[pack3(t[0], t[1], t[2])].push_back({t[3], t[4]});
        }

        // Also build quick lookup set or quadratic solver for remaining 2 entries in a row!
        // Given 3 entries (a, b, c) in a row: remaining 2 (u, v) satisfy u+v = -(a+b+c), u^2+v^2 = S2 - (a^2+b^2+c^2).
        // Iterate Row 0
        for (const auto& r0 : tuples) {
            int S00 = r0[0], S01 = r0[1], S02 = r0[2], S03 = r0[3], S04 = r0[4];
            // Row 1 has S10 = S01
            for (int r1_idx : by_first[S01 + max_x]) {
                const auto& r1 = tuples[r1_idx];
                int S11 = r1[1], S12 = r1[2], S13 = r1[3], S14 = r1[4];
                auto it = t_map.find(pack3(S01, S14, S03));
                if (it == t_map.end()) continue;
                for (const auto& [S22, S34] : it->second) {
                    // Row 2 has (S02, S12, S22, S23, S24)
                    int s3 = S02 + S12 + S22;
                    int q3 = S02 * S02 + S12 * S12 + S22 * S22;
                    int64_t disc = 2LL * (S2 - q3) - (int64_t)s3 * s3;
                    int d = isqrt_exact(disc);
                    if (d < 0) continue;
                    if ((-s3 - d) & 1) continue;
                    int u0 = (-s3 - d) / 2;
                    int v0 = (-s3 + d) / 2;
                    int cands = (u0 == v0) ? 1 : 2;
                    for (int ci = 0; ci < cands; ++ci) {
                        int S23 = (ci == 0) ? u0 : v0;
                        int S24 = (ci == 0) ? v0 : u0;
                        // Row 3 has (S03, S13, S23, S33, S34)
                        int S33 = -(S03 + S13 + S23 + S34);
                        if (S03*S03 + S13*S13 + S23*S23 + S33*S33 + S34*S34 != S2) continue;
                        // Row 4 has (S04, S14, S24, S34, S44)
                        int S44 = -(S04 + S14 + S24 + S34);
                        if (S04*S04 + S14*S14 + S24*S24 + S34*S34 + S44*S44 != S2) continue;

                        ++total_sym_sols;
                        int S[5][5] = {
                            {S00, S01, S02, S03, S04},
                            {S01, S11, S12, S13, S14},
                            {S02, S12, S22, S23, S24},
                            {S03, S13, S23, S33, S34},
                            {S04, S14, S24, S34, S44}
                        };
                        int g = 0;
                        for (int r = 0; r < 5; ++r) for (int c = 0; c < 5; ++c) g = std::gcd(g, std::abs(S[r][c]));
                        if (g != 1) continue;
                        // Canonical sign: first nonzero entry of S > 0
                        int fnz = 0;
                        for (int r = 0; r < 5 && fnz == 0; ++r)
                            for (int c = 0; c < 5 && fnz == 0; ++c)
                                if (S[r][c] != 0) fnz = S[r][c];
                        if (fnz <= 0) continue;
                        ++prim_sym_sols;

                        // Convert S to A = P_pi^{-1} S: pi = [3,0,2,4,1], pi_inv = [1,4,2,0,3]
                        // S[r][c] = A[pi[r]][c] => A[r][c] = S[pi_inv[r]][c]
                        static const int PI_INV[5] = {1, 4, 2, 0, 3};
                        int A[25];
                        for (int r = 0; r < 5; ++r)
                            for (int c = 0; c < 5; ++c)
                                A[r * 5 + c] = S[PI_INV[r]][c];

                        // Build M(A)
                        int64_t M[5][5];
                        for (int r = 0; r < 5; ++r) {
                            for (int b = 0; b < 5; ++b) {
                                int64_t s = 0;
                                for (int k = 0; k < 5; ++k) {
                                    int cell = ODD_LINES[r][k];
                                    s += (int64_t)A[cell] * B_BASIS[b][cell];
                                }
                                M[r][b] = s;
                            }
                        }
                        int64_t det = det5_bareiss(M);
                        if (det == 0) {
                            ++branching_hits;
                            std::vector<int> vals(A, A + 25);
                            std::sort(vals.begin(), vals.end());
                            int dist = (int)(std::unique(vals.begin(), vals.end()) - vals.begin());
                            if (dist > max_dist_branching) max_dist_branching = dist;
                            if (branching_hits <= 30) {
                                std::cout << "BRANCH_HIT S2=" << S2 << " dist=" << dist << " A=[";
                                for (int i = 0; i < 25; ++i) std::cout << A[i] << (i < 24 ? "," : "");
                                std::cout << "]\n";
                            }
                        }
                    }
                }
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "DONE S2=[" << S2_min << "," << S2_max << "] time=" << dt << "s"
              << " total_sym=" << total_sym_sols
              << " prim_sym=" << prim_sym_sols
              << " branching_hits=" << branching_hits
              << " max_dist_branching=" << max_dist_branching << "\n";
    return 0;
}
