// Round 2 Track D: Fast exact min(S2) search for 25-distinct semi-bimagic squares in inv_5_minus (7D, D0=D1=0).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <vector>

static inline int isqrt_exact(int64_t x) {
    if (x < 0) return -1;
    int64_t r = (int64_t)std::llround(std::sqrt((double)x));
    while (r * r > x) --r;
    while ((r + 1) * (r + 1) <= x) ++r;
    return (r * r == x) ? (int)r : -1;
}

static bool distinct_abs_12(const int vals[12]) {
    int a[12];
    for (int i = 0; i < 12; ++i) {
        a[i] = std::abs(vals[i]);
        if (a[i] == 0) return false;
    }
    std::sort(a, a + 12);
    for (int i = 1; i < 12; ++i) if (a[i] == a[i - 1]) return false;
    return true;
}

static bool verify_inv5_7d_semi(const std::array<int, 25>& g, int S2, int& d0_s2, int& d1_s2) {
    std::array<int, 25> s = g;
    std::sort(s.begin(), s.end());
    for (int i = 1; i < 25; ++i) if (s[i] == s[i - 1]) return false;
    for (int r = 0; r < 5; ++r) {
        int s1 = 0, s2 = 0;
        for (int c = 0; c < 5; ++c) { int v = g[5 * r + c]; s1 += v; s2 += v * v; }
        if (s1 != 0 || s2 != S2) return false;
    }
    for (int c = 0; c < 5; ++c) {
        int s1 = 0, s2 = 0;
        for (int r = 0; r < 5; ++r) { int v = g[5 * r + c]; s1 += v; s2 += v * v; }
        if (s1 != 0 || s2 != S2) return false;
    }
    int d0_1 = 0, d1_1 = 0;
    d0_s2 = 0; d1_s2 = 0;
    for (int i = 0; i < 5; ++i) {
        int v0 = g[5 * i + i], v1 = g[5 * i + (4 - i)];
        d0_1 += v0; d0_s2 += v0 * v0;
        d1_1 += v1; d1_s2 += v1 * v1;
    }
    return d0_1 == 0 && d1_1 == 0;
}

int main(int argc, char** argv) {
    int s2_max = 40000;
    if (argc >= 2) s2_max = std::atoi(argv[1]);
    int N_max = s2_max / 2;
    auto t0 = std::chrono::steady_clock::now();

    // Precompute sum-of-2-squares representations up to N_max
    std::vector<std::vector<std::pair<int, int>>> reps(N_max + 1);
    int lim = (int)std::sqrt((double)N_max) + 1;
    for (int u = 1; u <= lim; ++u) {
        for (int v = u + 1; ; ++v) {
            int64_t s = (int64_t)u * u + (int64_t)v * v;
            if (s > N_max) break;
            reps[s].push_back({u, v});
        }
    }

    int min_s2 = -1;
    uint64_t sol_cnt = 0;
    std::array<int, 25> best_g{};
    int best_d0 = 0, best_d1 = 0;

    // For a given N with >= 2 distinct pairs (0 < u < v, u^2+v^2=N):
    // R0 = (c0, c1, c2, c3, c4), R3 = (d0, d1, d2, d3, d4), R2 = (a, b, 0, -a, -b)
    // Need:
    //   c2^2 + d2^2 = N, a^2 + b^2 = N (distinct pairs)
    //   c0+c1+c2+c3+c4 = 0, sq = 2N
    //   d0+d1+d2+d3+d4 = 0, sq = 2N
    //   c0 - c3 + a + d0 - d3 = 0, c0^2 + c3^2 + a^2 + d0^2 + d3^2 = 2N
    //   c1 - c4 + b + d1 - d4 = 0, c1^2 + c4^2 + b^2 + d1^2 + d4^2 = 2N
    //   D0: c0 - c4 + d3 - d1 = 0  =>  c0 - c4 = d1 - d3
    // Wait: notice how fast we can solve this WITHOUT enumerating all 5-tuples first!
    // Actually, for N <= 20000 (S2 <= 40000, B <= 178), how many N have >= 2 sum-of-2-sq pairs?
    // About ~1600 values of N!
    // For each such N:
    // Fix (c2, d2) and (a, b) from reps[N] (usually ~2-6 choices of pairs * 16 sign/swap = ~32-96).
    // Wait: instead of fixing (c2, d2, a, b), for each c2 (say ~4-12 values), enumerate 5-tuples R0 with fixed middle c2!
    // How many unordered 4-sets {c0, c1, c3, c4} have sum = -c2 and sq = 2N - c2^2?
    // At N = 20000, S2 = 40000, roughly ~400 unordered 4-sets -> * 24 perms = ~10,000 ordered R0s per c2!
    // Index R3 by (d2, d1 - d3, d0 - d3, d1 - d4) -> O(1) hash lookup!!
    // Even better: only enumerate R0 and R3 ONCE per candidate (c2, d2) pair!
    for (int N = 130; N <= N_max; ++N) {
        if (reps[N].size() < 2) continue;
        int S2 = 2 * N;
        int B = (int)std::floor(std::sqrt(0.8 * (S2 - 5)) + 1e-9);

        // Collect all valid c2 values appearing in reps[N] (signed)
        std::vector<int> c2_vals;
        for (auto [u, v] : reps[N]) {
            c2_vals.push_back(u); c2_vals.push_back(-u);
            c2_vals.push_back(v); c2_vals.push_back(-v);
        }
        std::sort(c2_vals.begin(), c2_vals.end());
        c2_vals.erase(std::unique(c2_vals.begin(), c2_vals.end()), c2_vals.end());

        // Map c2_val -> all ordered 4-tuples (x0, x1, x3, x4) with distinct nonzero |xi| != |c2|
        // Wait: (x0, x1, x3, x4) can be generated directly!
        std::unordered_map<int, std::vector<std::array<int, 4>>> by_mid;
        for (int x2 : c2_vals) {
            int target_s = -x2;
            int target_q = S2 - x2 * x2;
            int abs_x2 = std::abs(x2);
            auto& vec = by_mid[x2];
            for (int a0 = -B; a0 <= B; ++a0) {
                if (a0 == 0 || std::abs(a0) == abs_x2) continue;
                for (int a1 = a0 + 1; a1 <= B; ++a1) {
                    if (a1 == 0 || std::abs(a1) == abs_x2 || a1 == -a0) continue;
                    int s2 = a0 + a1;
                    int q2 = a0 * a0 + a1 * a1;
                    if (q2 >= target_q) break;
                    int rem_s = target_s - s2;
                    int rem_q = target_q - q2;
                    int disc = 2 * rem_q - rem_s * rem_s;
                    int d = isqrt_exact(disc);
                    if (d <= 0 || ((rem_s ^ d) & 1) != 0) continue;
                    int a2 = (rem_s - d) / 2;
                    int a3 = (rem_s + d) / 2;
                    if (a2 <= a1 || a3 > B) continue;
                    if (a2 == 0 || a3 == 0 || std::abs(a2) == abs_x2 || std::abs(a3) == abs_x2) continue;
                    if (a2 == -a0 || a2 == -a1 || a3 == -a0 || a3 == -a1 || a3 == -a2) continue;
                    std::array<int, 4> base = {a0, a1, a2, a3};
                    std::array<int, 4> p = {0, 1, 2, 3};
                    do {
                        vec.push_back({base[p[0]], base[p[1]], base[p[2]], base[p[3]]});
                    } while (std::next_permutation(p.begin(), p.end()));
                }
            }
        }

        // Wait: instead of looping over all (a,b), notice a = d3 - d0 - c0 + c3 and b = d4 - d1 - c1 + c4!
        // Still, reps[N] is tiny (2..6), so looping (a, b) with dmap is very fast!
        // Build dmap keyed by (d2, d1 - d3, d0 - d3, d1 - d4) -> index in (d2, idx)
        struct Key {
            int d2, d13, d03, d14;
            bool operator==(const Key& o) const {
                return d2 == o.d2 && d13 == o.d13 && d03 == o.d03 && d14 == o.d14;
            }
        };
        struct KeyHash {
            size_t operator()(const Key& k) const {
                uint64_t h = (uint64_t)(k.d2 + 1000);
                h = h * 1000003ULL + (uint64_t)(k.d13 + 1000);
                h = h * 1000003ULL + (uint64_t)(k.d03 + 1000);
                h = h * 1000003ULL + (uint64_t)(k.d14 + 1000);
                return h;
            }
        };
        std::unordered_map<Key, std::vector<std::array<int, 5>>, KeyHash> dmap;
        for (int d2 : c2_vals) {
            for (const auto& t : by_mid[d2]) {
                // d0=t[0], d1=t[1], d3=t[2], d4=t[3]
                dmap[{d2, t[1] - t[2], t[0] - t[2], t[1] - t[3]}].push_back({t[0], t[1], d2, t[2], t[3]});
            }
        }
        if (dmap.empty()) continue;

        for (size_t ic = 0; ic < reps[N].size(); ++ic) {
            auto [cu, cv] = reps[N][ic];
            for (size_t ia = 0; ia < reps[N].size(); ++ia) {
                if (ia == ic) continue;
                auto [au, av] = reps[N][ia];
                int c_pairs[4][2] = {{cu, cv}, {cu, -cv}, {-cu, cv}, {-cu, -cv}};
                int c_pairs_sw[4][2] = {{cv, cu}, {cv, -cu}, {-cv, cu}, {-cv, -cu}};
                for (int swc = 0; swc < 2; ++swc) {
                    for (int sc = 0; sc < 4; ++sc) {
                        int c2 = swc ? c_pairs_sw[sc][0] : c_pairs[sc][0];
                        int d2 = swc ? c_pairs_sw[sc][1] : c_pairs[sc][1];
                        const auto& c_list = by_mid[c2];
                        if (c_list.empty()) continue;

                        int ab_list[8][2] = {
                            {au, av}, {au, -av}, {-au, av}, {-au, -av},
                            {av, au}, {av, -au}, {-av, au}, {-av, -au}
                        };
                        for (int sab = 0; sab < 8; ++sab) {
                            int a = ab_list[sab][0];
                            int b = ab_list[sab][1];
                            for (const auto& ct : c_list) {
                                int c0 = ct[0], c1 = ct[1], c3 = ct[2], c4 = ct[3];
                                // Need: d1 - d3 == c0 - c4
                                //       d0 - d3 == c3 - c0 - a
                                //       d1 - d4 == c4 - c1 - b
                                auto it = dmap.find({d2, c0 - c4, c3 - c0 - a, c4 - c1 - b});
                                if (it == dmap.end()) continue;
                                for (const auto& d : it->second) {
                                    if (c0*c0 + c3*c3 + a*a + d[0]*d[0] + d[3]*d[3] != S2) continue;
                                    if (c1*c1 + c4*c4 + b*b + d[1]*d[1] + d[4]*d[4] != S2) continue;
                                    int vals[12] = {c0, c1, c2, c3, c4, d[0], d[1], d[2], d[3], d[4], a, b};
                                    if (!distinct_abs_12(vals)) continue;
                                    std::array<int, 25> g = {
                                        c0, c1, c2, c3, c4,
                                        -c3, -c4, -c2, -c0, -c1,
                                        a, b, 0, -a, -b,
                                        d[0], d[1], d[2], d[3], d[4],
                                        -d[3], -d[4], -d[2], -d[0], -d[1]
                                    };
                                    int d0s = 0, d1s = 0;
                                    if (!verify_inv5_7d_semi(g, S2, d0s, d1s)) { std::cerr << "BUG\n"; return 1; }
                                    if (min_s2 == -1) {
                                        min_s2 = S2;
                                        best_g = g;
                                        best_d0 = d0s;
                                        best_d1 = d1s;
                                    }
                                    if (S2 == min_s2) sol_cnt++;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (min_s2 != -1) break;
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "inv_5_minus_7D_semi: min_S2=" << min_s2 << " (searched <= " << s2_max << ")"
              << " count_at_min=" << sol_cnt << " d0_s2=" << best_d0 << " d1_s2=" << best_d1
              << " time=" << dt << "s\n";
    if (min_s2 != -1) {
        std::cout << "grid=[";
        for (int r = 0; r < 5; ++r) {
            std::cout << "[";
            for (int c = 0; c < 5; ++c) std::cout << best_g[5 * r + c] << (c < 4 ? "," : "");
            std::cout << "]" << (r < 4 ? "," : "");
        }
        std::cout << "]\n";
    }
    return 0;
}
