// Fast exact search of (U_pi^+ cap V) for S2 in [S2_min, S2_max] (no distinctness restriction)
// using pair_data indexing on symmetric S = P_pi * A, to find all small integer points
// on the branching locus (U_pi^+ cap V) cap {det M(A) = 0}.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

static inline int isqrt_exact(int64_t x) {
    if (x < 0) return -1;
    int64_t r = (int64_t)std::llround(std::sqrt((double)x));
    while (r * r < x) ++r;
    while (r * r > x) --r;
    return (r * r == x) ? (int)r : -1;
}

static const int B_BASIS[5][25] = {
    {0, 0, -1, 1, 0,  0, 0, 0, 0, 0,  0, 1, 0, -1, 0,  0, 0, 0, 0, 0,  0, -1, 1, 0, 0},
    {-1, 0, 0, 1, 0,  1, 0, 0, -1, 0, 0, 0, 0, 0, 0,   0, 1, 0, 0, -1, 0, -1, 0, 0, 1},
    {0, 0, 0, 1, -1,  -1, 1, 0, 0, 0, 0, 0, 0, 0, 0,   0, 0, 0, -1, 1, 1, -1, 0, 0, 0},
    {0, 0, 0, 0, 0,   -1, 0, 1, 0, 0, 1, 0, 0, 0, -1,  0, 0, -1, 0, 1, 0, 0, 0, 0, 0},
    {0, 0, 1, -1, 0,  0, 0, -1, 1, 0, 1, -1, 0, -1, 1, 0, 0, -1, 1, 0, -1, 1, 1, 0, -1}
};
static const int ODD_LINES[5][5] = {
    {0, 1, 2, 3, 4},
    {5, 6, 7, 8, 9},
    {10, 11, 12, 13, 14},
    {15, 16, 17, 18, 19},
    {0, 6, 12, 18, 24}
};

__int128 det5_bareiss(int64_t M[5][5]) {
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
    return sign * a[4][4];
}

struct Rem3 { int a, b, c; };

int main(int argc, char** argv) {
    int S2_min = (argc > 1) ? std::atoi(argv[1]) : 2;
    int S2_max = (argc > 2) ? std::atoi(argv[2]) : 10000;
    auto t0 = std::chrono::steady_clock::now();

    uint64_t total_prim_sym = 0;
    uint64_t branching_hits = 0;
    uint64_t dist_hist[26]{};
    uint64_t branch_dist_hist[26]{};
    int max_dist_sym = 0;
    int max_dist_branch = 0;
    std::vector<std::pair<int, std::array<int, 25>>> top_branch_examples;

    for (int S2 = S2_min; S2 <= S2_max; S2 += 2) {
        int max_x = (int)std::floor(std::sqrt((double)S2 * 0.8 + 1e-9));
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
                    if (d < 0 || ((-s3 - d) & 1)) continue;
                    int a3 = (-s3 - d) / 2;
                    int a4 = (-s3 + d) / 2;
                    if (a3 < a2) continue;
                    multisets.push_back({a0, a1, a2, a3, a4});
                }
            }
        }
        if (multisets.empty()) continue;

        int span = 2 * max_x + 1;
        int num_pairs = span * (span + 1) / 2;
        auto pid = [&](int u, int v) -> int {
            u += max_x; v += max_x;
            if (u > v) std::swap(u, v);
            return u * (2 * span - u + 1) / 2 + (v - u);
        };
        std::vector<uint32_t> counts(num_pairs, 0);
        for (const auto& t : multisets) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t[j] == t[j - 1]) continue;
                    counts[pid(t[i], t[j])]++;
                }
            }
        }
        std::vector<uint32_t> off(num_pairs + 1, 0);
        for (int i = 0; i < num_pairs; ++i) off[i + 1] = off[i] + counts[i];
        std::vector<Rem3> pdata(off[num_pairs]);
        std::vector<uint32_t> wp = off;
        for (const auto& t : multisets) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t[j] == t[j - 1]) continue;
                    int rem[3], idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t[k];
                    pdata[wp[pid(t[i], t[j])]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }

        // Expand all ordered Row 0 tuples
        for (auto m : multisets) {
            std::sort(m.begin(), m.end());
            do {
                int S00 = m[0], S01 = m[1], S02 = m[2], S03 = m[3], S04 = m[4];
                // Canonical sign: first nonzero of Row 0 >= 0 (if Row 0 all 0, impossible for S2>=2)
                int fnz0 = 0;
                for (int k = 0; k < 5; ++k) if (m[k] != 0) { fnz0 = m[k]; break; }
                if (fnz0 <= 0) continue;

                // T contains (S01, S03) -> remainder (x, y, z) assigned to (S14, S22, S34)
                int tp = pid(S01, S03);
                uint32_t ts = off[tp], te = off[tp + 1];
                if (ts == te) continue;

                for (uint32_t it = ts; it < te; ++it) {
                    int vals[3] = {pdata[it].a, pdata[it].b, pdata[it].c};
                    int p3[3] = {0, 1, 2};
                    // distinct permutations of vals[3] -> (S14, S22, S34)
                    std::sort(p3, p3 + 3);
                    // actually vals is already sorted; just permute vals directly
                    int perm_vals[3] = {vals[0], vals[1], vals[2]};
                    do {
                        int S14 = perm_vals[0], S22 = perm_vals[1], S34 = perm_vals[2];
                        // Row 1 contains (S01, S14) -> remainder (S11, S12, S13)
                        int r1p = pid(S01, S14);
                        uint32_t r1s = off[r1p], r1e = off[r1p + 1];
                        if (r1s == r1e) continue;

                        for (uint32_t ir1 = r1s; ir1 < r1e; ++ir1) {
                            int r1v[3] = {pdata[ir1].a, pdata[ir1].b, pdata[ir1].c};
                            do {
                                int S11 = r1v[0], S12 = r1v[1], S13 = r1v[2];
                                // Row 2 has (S02, S12, S22, S23, S24)
                                int s3 = S02 + S12 + S22;
                                int q3 = S02 * S02 + S12 * S12 + S22 * S22;
                                int64_t disc = 2LL * (S2 - q3) - (int64_t)s3 * s3;
                                int d = isqrt_exact(disc);
                                if (d < 0 || ((-s3 - d) & 1)) continue;
                                int u0 = (-s3 - d) / 2, v0 = (-s3 + d) / 2;
                                int n2 = (u0 == v0) ? 1 : 2;
                                for (int c2 = 0; c2 < n2; ++c2) {
                                    int S23 = c2 ? v0 : u0;
                                    int S24 = c2 ? u0 : v0;
                                    int S33 = -(S03 + S13 + S23 + S34);
                                    if (S03*S03 + S13*S13 + S23*S23 + S33*S33 + S34*S34 != S2) continue;
                                    int S44 = -(S04 + S14 + S24 + S34);
                                    if (S04*S04 + S14*S14 + S24*S24 + S34*S34 + S44*S44 != S2) continue;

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
                                    ++total_prim_sym;

                                    static const int PI_INV[5] = {1, 4, 2, 0, 3};
                                    std::array<int, 25> A{};
                                    for (int r = 0; r < 5; ++r)
                                        for (int c = 0; c < 5; ++c)
                                            A[r * 5 + c] = S[PI_INV[r]][c];

                                    std::array<int, 25> tmp = A;
                                    std::sort(tmp.begin(), tmp.end());
                                    int dist = (int)(std::unique(tmp.begin(), tmp.end()) - tmp.begin());
                                    dist_hist[dist]++;
                                    if (dist > max_dist_sym) max_dist_sym = dist;

                                    int64_t M[5][5];
                                    for (int r = 0; r < 5; ++r) {
                                        for (int b = 0; b < 5; ++b) {
                                            int64_t s = 0;
                                            for (int k = 0; k < 5; ++k) s += (int64_t)A[ODD_LINES[r][k]] * B_BASIS[b][ODD_LINES[r][k]];
                                            M[r][b] = s;
                                        }
                                    }
                                    if (det5_bareiss(M) == 0) {
                                        ++branching_hits;
                                        branch_dist_hist[dist]++;
                                        if (dist > max_dist_branch) max_dist_branch = dist;
                                        if (dist >= 10 || (dist >= 6 && top_branch_examples.size() < 20)) {
                                            if (top_branch_examples.size() < 40) top_branch_examples.push_back({S2, A});
                                        }
                                    }
                                }
                            } while (std::next_permutation(r1v, r1v + 3));
                        }
                    } while (std::next_permutation(perm_vals, perm_vals + 3));
                }
            } while (std::next_permutation(m.begin(), m.end()));
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "DONE S2=[" << S2_min << "," << S2_max << "] time=" << dt << "s"
              << " prim_sym=" << total_prim_sym << " max_dist_sym=" << max_dist_sym
              << " branching_hits=" << branching_hits << " max_dist_branch=" << max_dist_branch << "\n";
    std::cout << "  sym_dist_hist:";
    for (int d = 1; d <= 15; ++d) if (dist_hist[d]) std::cout << " " << d << ":" << dist_hist[d];
    std::cout << "\n  branch_dist_hist:";
    for (int d = 1; d <= 15; ++d) if (branch_dist_hist[d]) std::cout << " " << d << ":" << branch_dist_hist[d];
    std::cout << "\n";
    for (size_t i = 0; i < top_branch_examples.size(); ++i) {
        std::cout << "  BRANCH_EX S2=" << top_branch_examples[i].first << " A=[";
        for (int k = 0; k < 25; ++k) std::cout << top_branch_examples[i].second[k] << (k < 24 ? "," : "");
        std::cout << "]\n";
    }
    return 0;
}
