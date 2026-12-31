// Round 2 Track D: Exact minimum S2 for 25-distinct zero-sum semi-bimagic 5x5 squares
// (all 5 rows & 5 cols have S1=0, S2=c) across:
//   1) inv_4_minus
//   2) V_skew (inv_15_minus)
//   3) inv_5_minus (both 7D with D0=D1=0 and 8D perm5-minus without D0=0)
//   4) General non-symmetric 16D (for S2 <= 1090, or until min S2 is found)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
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

static bool verify_semi_bimagic(const std::array<int, 25>& g, int S2, int& out_s2_matches) {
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
    int d0_1 = 0, d0_2 = 0, d1_1 = 0, d1_2 = 0;
    for (int i = 0; i < 5; ++i) {
        int v0 = g[5 * i + i], v1 = g[5 * i + (4 - i)];
        d0_1 += v0; d0_2 += v0 * v0;
        d1_1 += v1; d1_2 += v1 * v1;
    }
    out_s2_matches = 10 + (d0_2 == S2 ? 1 : 0) + (d1_2 == S2 ? 1 : 0);
    return true;
}

static std::string grid_json(const std::array<int, 25>& g) {
    std::ostringstream oss;
    oss << "[";
    for (int r = 0; r < 5; ++r) {
        oss << "[";
        for (int c = 0; c < 5; ++c) oss << g[5 * r + c] << (c < 4 ? "," : "");
        oss << "]" << (r < 4 ? "," : "");
    }
    oss << "]";
    return oss.str();
}

// Enumerate all ordered 5-tuples (x0,x1,x2,x3,x4) in [-B,B]\{0} with distinct nonzero |xi|, sum=0, sq=S2
static std::vector<std::array<int, 5>> gen_ordered_tuples_nonzero_abs(int S2, int B) {
    std::vector<std::array<int, 5>> res;
    std::vector<std::array<int, 5>> base;
    for (int a0 = -B; a0 <= B; ++a0) {
        if (a0 == 0) continue;
        for (int a1 = a0 + 1; a1 <= B; ++a1) {
            if (a1 == 0 || a1 == -a0) continue;
            for (int a2 = a1 + 1; a2 <= B; ++a2) {
                if (a2 == 0 || a2 == -a0 || a2 == -a1) continue;
                int s3 = a0 + a1 + a2;
                int q3 = a0 * a0 + a1 * a1 + a2 * a2;
                if (q3 >= S2) break;
                int disc = 2 * (S2 - q3) - s3 * s3;
                int d = isqrt_exact(disc);
                if (d <= 0 || (((-s3) ^ d) & 1) != 0) continue;
                int a3 = (-s3 - d) / 2;
                int a4 = (-s3 + d) / 2;
                if (a3 <= a2 || a4 > B) continue;
                if (a3 == 0 || a4 == 0) continue;
                if (a3 == -a0 || a3 == -a1 || a3 == -a2 ||
                    a4 == -a0 || a4 == -a1 || a4 == -a2 || a4 == -a3) continue;
                base.push_back({a0, a1, a2, a3, a4});
            }
        }
    }
    for (auto t : base) {
        std::array<int, 5> p = {0, 1, 2, 3, 4};
        do {
            res.push_back({t[p[0]], t[p[1]], t[p[2]], t[p[3]], t[p[4]]});
        } while (std::next_permutation(p.begin(), p.end()));
    }
    return res;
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

struct SubspaceResult {
    std::string name;
    int min_s2 = -1;
    int s2_max_searched = 0;
    int s2_matches = 0;
    uint64_t total_solutions_up_to_limit = 0;
    std::array<int, 25> first_sol{};
    double elapsed = 0.0;
};

SubspaceResult search_inv4_semi(int s2_max) {
    auto t0 = std::chrono::steady_clock::now();
    SubspaceResult out{"inv_4_minus", -1, s2_max, 0, 0, {}, 0.0};
    for (int S2 = 260; S2 <= s2_max; S2 += 2) {
        int N = S2 / 2;
        std::vector<std::pair<int, int>> ab;
        for (int a = 1; a * a < N; ++a) {
            int b = isqrt_exact(N - a * a);
            if (b > 0 && b != a) {
                ab.push_back({a, b});
                ab.push_back({a, -b});
                ab.push_back({-a, b});
                ab.push_back({-a, -b});
            }
        }
        if (ab.empty()) continue;
        int B = (int)std::floor(std::sqrt(0.8 * (S2 - 5)) + 1e-9);
        auto tuples = gen_ordered_tuples_nonzero_abs(S2, B);
        if (tuples.empty()) continue;

        // Index d by (d2, d0 - d1, d3 - d4)
        struct Key {
            int d2, diff01, diff34;
            bool operator==(const Key& o) const { return d2 == o.d2 && diff01 == o.diff01 && diff34 == o.diff34; }
        };
        struct KeyHash {
            size_t operator()(const Key& k) const {
                return ((uint64_t)(k.d2 + 1000) << 32) ^ ((uint64_t)(k.diff01 + 1000) << 16) ^ (uint64_t)(k.diff34 + 1000);
            }
        };
        std::unordered_map<Key, std::vector<int>, KeyHash> dmap;
        for (int idx = 0; idx < (int)tuples.size(); ++idx) {
            const auto& d = tuples[idx];
            if (d[2] * d[2] >= N) continue;
            dmap[{d[2], d[0] - d[1], d[3] - d[4]}].push_back(idx);
        }
        if (dmap.empty()) continue;

        for (const auto& c : tuples) {
            int d2_abs = isqrt_exact(N - c[2] * c[2]);
            if (d2_abs <= 0 || d2_abs == std::abs(c[2])) continue;
            for (int sd2 : {d2_abs, -d2_abs}) {
                for (auto [a, b] : ab) {
                    auto it = dmap.find({sd2, c[1] - c[0] - a, c[4] - c[3] - b});
                    if (it == dmap.end()) continue;
                    for (int didx : it->second) {
                        const auto& d = tuples[didx];
                        if (c[0]*c[0] + c[1]*c[1] + a*a + d[0]*d[0] + d[1]*d[1] != S2) continue;
                        if (c[3]*c[3] + c[4]*c[4] + b*b + d[3]*d[3] + d[4]*d[4] != S2) continue;
                        int vals[12] = {c[0], c[1], c[2], c[3], c[4], d[0], d[1], d[2], d[3], d[4], a, b};
                        if (!distinct_abs_12(vals)) continue;
                        std::array<int, 25> g = {
                            c[0], c[1], c[2], c[3], c[4],
                            -c[1], -c[0], -c[2], -c[4], -c[3],
                            a, -a, 0, b, -b,
                            d[0], d[1], d[2], d[3], d[4],
                            -d[1], -d[0], -d[2], -d[4], -d[3]
                        };
                        int m = 0;
                        if (!verify_semi_bimagic(g, S2, m)) { std::cerr << "BUG inv4\n"; std::exit(1); }
                        if (out.min_s2 == -1) {
                            out.min_s2 = S2;
                            out.s2_matches = m;
                            out.first_sol = g;
                        }
                        if (S2 == out.min_s2) out.total_solutions_up_to_limit++;
                    }
                }
            }
        }
        if (out.min_s2 != -1) break;
    }
    out.elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

SubspaceResult search_vskew_semi(int s2_max) {
    auto t0 = std::chrono::steady_clock::now();
    SubspaceResult out{"V_skew", -1, s2_max, 0, 0, {}, 0.0};
    for (int S2 = 260; S2 <= s2_max; S2 += 2) {
        int N = S2 / 2;
        std::vector<std::pair<int, int>> ab;
        for (int a = 1; a * a < N; ++a) {
            int b = isqrt_exact(N - a * a);
            if (b > 0 && b != a) {
                ab.push_back({a, b});
                ab.push_back({a, -b});
                ab.push_back({-a, b});
                ab.push_back({-a, -b});
            }
        }
        if (ab.empty()) continue;
        int B = (int)std::floor(std::sqrt(0.8 * (S2 - 5)) + 1e-9);
        auto tuples = gen_ordered_tuples_nonzero_abs(S2, B);
        if (tuples.empty()) continue;

        struct Key {
            int d2, diff04, diff13;
            bool operator==(const Key& o) const { return d2 == o.d2 && diff04 == o.diff04 && diff13 == o.diff13; }
        };
        struct KeyHash {
            size_t operator()(const Key& k) const {
                return ((uint64_t)(k.d2 + 1000) << 32) ^ ((uint64_t)(k.diff04 + 1000) << 16) ^ (uint64_t)(k.diff13 + 1000);
            }
        };
        std::unordered_map<Key, std::vector<int>, KeyHash> dmap;
        for (int idx = 0; idx < (int)tuples.size(); ++idx) {
            const auto& d = tuples[idx];
            if (d[2] * d[2] >= N) continue;
            dmap[{d[2], d[0] - d[4], d[1] - d[3]}].push_back(idx);
        }
        if (dmap.empty()) continue;

        for (const auto& c : tuples) {
            int d2_abs = isqrt_exact(N - c[2] * c[2]);
            if (d2_abs <= 0 || d2_abs == std::abs(c[2])) continue;
            for (int sd2 : {d2_abs, -d2_abs}) {
                for (auto [a, b] : ab) {
                    // C0: c0 + d0 + a - d4 - c4 = 0 => d0 - d4 = c4 - c0 - a
                    // C1: c1 + d1 + b - d3 - c3 = 0 => d1 - d3 = c3 - c1 - b
                    auto it = dmap.find({sd2, c[4] - c[0] - a, c[3] - c[1] - b});
                    if (it == dmap.end()) continue;
                    for (int didx : it->second) {
                        const auto& d = tuples[didx];
                        if (c[0]*c[0] + c[4]*c[4] + a*a + d[0]*d[0] + d[4]*d[4] != S2) continue;
                        if (c[1]*c[1] + c[3]*c[3] + b*b + d[1]*d[1] + d[3]*d[3] != S2) continue;
                        int vals[12] = {c[0], c[1], c[2], c[3], c[4], d[0], d[1], d[2], d[3], d[4], a, b};
                        if (!distinct_abs_12(vals)) continue;
                        std::array<int, 25> g = {
                            c[0], c[1], c[2], c[3], c[4],
                            d[0], d[1], d[2], d[3], d[4],
                            a, b, 0, -b, -a,
                            -d[4], -d[3], -d[2], -d[1], -d[0],
                            -c[4], -c[3], -c[2], -c[1], -c[0]
                        };
                        int m = 0;
                        if (!verify_semi_bimagic(g, S2, m)) { std::cerr << "BUG vskew\n"; std::exit(1); }
                        if (out.min_s2 == -1) {
                            out.min_s2 = S2;
                            out.s2_matches = m;
                            out.first_sol = g;
                        }
                        if (S2 == out.min_s2) out.total_solutions_up_to_limit++;
                    }
                }
            }
        }
        if (out.min_s2 != -1) break;
    }
    out.elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

SubspaceResult search_inv5_semi(int s2_max, bool require_diag_s1_zero) {
    auto t0 = std::chrono::steady_clock::now();
    SubspaceResult out{require_diag_s1_zero ? "inv_5_minus_7D" : "inv_5_minus_8D_semi", -1, s2_max, 0, 0, {}, 0.0};
    for (int S2 = 260; S2 <= s2_max; S2 += 2) {
        int N = S2 / 2;
        std::vector<std::pair<int, int>> ab;
        for (int a = 1; a * a < N; ++a) {
            int b = isqrt_exact(N - a * a);
            if (b > 0 && b != a) {
                ab.push_back({a, b});
                ab.push_back({a, -b});
                ab.push_back({-a, b});
                ab.push_back({-a, -b});
            }
        }
        if (ab.empty()) continue;
        int B = (int)std::floor(std::sqrt(0.8 * (S2 - 5)) + 1e-9);
        auto tuples = gen_ordered_tuples_nonzero_abs(S2, B);
        if (tuples.empty()) continue;

        struct Key {
            int d2, diff03, diff14, diff31;
            bool operator==(const Key& o) const {
                return d2 == o.d2 && diff03 == o.diff03 && diff14 == o.diff14 && diff31 == o.diff31;
            }
        };
        struct KeyHash {
            size_t operator()(const Key& k) const {
                return ((uint64_t)(k.d2 + 1000) << 45) ^ ((uint64_t)(k.diff03 + 1000) << 30) ^
                       ((uint64_t)(k.diff14 + 1000) << 15) ^ (uint64_t)(k.diff31 + 1000);
            }
        };
        std::unordered_map<Key, std::vector<int>, KeyHash> dmap;
        for (int idx = 0; idx < (int)tuples.size(); ++idx) {
            const auto& d = tuples[idx];
            if (d[2] * d[2] >= N) continue;
            int diag_term = require_diag_s1_zero ? (d[3] - d[1]) : 0;
            dmap[{d[2], d[0] - d[3], d[1] - d[4], diag_term}].push_back(idx);
        }
        if (dmap.empty()) continue;

        for (const auto& c : tuples) {
            int d2_abs = isqrt_exact(N - c[2] * c[2]);
            if (d2_abs <= 0 || d2_abs == std::abs(c[2])) continue;
            for (int sd2 : {d2_abs, -d2_abs}) {
                for (auto [a, b] : ab) {
                    // C0: c0 - c3 + a + d0 - d3 = 0 => d0 - d3 = c3 - c0 - a
                    // C1: c1 - c4 + b + d1 - d4 = 0 => d1 - d4 = c4 - c1 - b
                    // D0 (if 7D): c0 - c4 + d3 - d1 = 0 => d3 - d1 = c4 - c0
                    int diag_req = require_diag_s1_zero ? (c[4] - c[0]) : 0;
                    auto it = dmap.find({sd2, c[3] - c[0] - a, c[4] - c[1] - b, diag_req});
                    if (it == dmap.end()) continue;
                    for (int didx : it->second) {
                        const auto& d = tuples[didx];
                        if (c[0]*c[0] + c[3]*c[3] + a*a + d[0]*d[0] + d[3]*d[3] != S2) continue;
                        if (c[1]*c[1] + c[4]*c[4] + b*b + d[1]*d[1] + d[4]*d[4] != S2) continue;
                        int vals[12] = {c[0], c[1], c[2], c[3], c[4], d[0], d[1], d[2], d[3], d[4], a, b};
                        if (!distinct_abs_12(vals)) continue;
                        std::array<int, 25> g = {
                            c[0], c[1], c[2], c[3], c[4],
                            -c[3], -c[4], -c[2], -c[0], -c[1],
                            a, b, 0, -a, -b,
                            d[0], d[1], d[2], d[3], d[4],
                            -d[3], -d[4], -d[2], -d[0], -d[1]
                        };
                        int m = 0;
                        if (!verify_semi_bimagic(g, S2, m)) { std::cerr << "BUG inv5\n"; std::exit(1); }
                        if (out.min_s2 == -1) {
                            out.min_s2 = S2;
                            out.s2_matches = m;
                            out.first_sol = g;
                        }
                        if (S2 == out.min_s2) out.total_solutions_up_to_limit++;
                    }
                }
            }
        }
        if (out.min_s2 != -1) break;
    }
    out.elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

// General 16D semi-bimagic solver for small S2 <= 1090 (B <= 30 -> 64-bit bitmask!)
struct General16DSolver {
    int S2;
    int B;
    int off;
    int range;
    struct T5 {
        int8_t v[5];
        uint64_t mask;
    };
    std::vector<T5> tuples;
    std::vector<std::vector<int>> by_min; // tuples where v[0] == x
    std::vector<std::vector<std::array<int8_t, 4>>> by1; // ordered 4-tuples completing x
    std::vector<std::vector<std::array<int8_t, 3>>> by2; // ordered 3-tuples completing (x, y)

    uint64_t solutions = 0;
    std::array<int, 25> first_sol{};

    inline uint64_t bit_of(int x) const { return uint64_t(1) << (x + off); }
    inline bool in_box(int x) const { return x >= -B && x <= B; }

    General16DSolver(int s2) : S2(s2) {
        B = (int)std::floor(std::sqrt(0.8 * (S2 - 5)) + 1e-9);
        if (B > 30) { std::cerr << "B>30\n"; std::exit(2); }
        off = B;
        range = 2 * B + 1;
        by_min.resize(range);
        by1.resize(range);
        by2.resize(range * range);

        for (int a0 = -B; a0 <= B; ++a0) {
            for (int a1 = a0 + 1; a1 <= B; ++a1) {
                for (int a2 = a1 + 1; a2 <= B; ++a2) {
                    int s3 = a0 + a1 + a2;
                    int q3 = a0 * a0 + a1 * a1 + a2 * a2;
                    if (q3 >= S2) break;
                    int disc = 2 * (S2 - q3) - s3 * s3;
                    int d = isqrt_exact(disc);
                    if (d <= 0 || (((-s3) ^ d) & 1) != 0) continue;
                    int a3 = (-s3 - d) / 2;
                    int a4 = (-s3 + d) / 2;
                    if (a3 <= a2 || a4 > B) continue;
                    T5 t;
                    t.v[0] = a0; t.v[1] = a1; t.v[2] = a2; t.v[3] = a3; t.v[4] = a4;
                    t.mask = bit_of(a0) | bit_of(a1) | bit_of(a2) | bit_of(a3) | bit_of(a4);
                    int tid = (int)tuples.size();
                    tuples.push_back(t);
                    by_min[a0 + off].push_back(tid);

                    // Emit ordered completions for by1 and by2
                    std::array<int, 5> perm = {0, 1, 2, 3, 4};
                    do {
                        int8_t p0 = t.v[perm[0]], p1 = t.v[perm[1]], p2 = t.v[perm[2]], p3 = t.v[perm[3]], p4 = t.v[perm[4]];
                        // Wait: by1 only needs p1<p2<p3<p4? No, Row1/Col1 etc are ordered!
                        // Wait: 24 perms per fixed p0, 6 perms per fixed (p0,p1)!
                        by2[(p0 + off) * range + (p1 + off)].push_back({p2, p3, p4});
                    } while (std::next_permutation(perm.begin(), perm.end()));
                }
            }
        }
        // Build by1 (ordered 4-tuples)
        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                int8_t rem[4];
                int k = 0;
                for (int j = 0; j < 5; ++j) if (j != i) rem[k++] = t.v[j];
                std::array<int, 4> p = {0, 1, 2, 3};
                do {
                    by1[t.v[i] + off].push_back({rem[p[0]], rem[p[1]], rem[p[2]], rem[p[3]]});
                } while (std::next_permutation(p.begin(), p.end()));
            }
        }
    }

    void solve(bool stop_at_first = true) {
        int g[25]{};
        // Global min entry g[0] at (0,0) with g[0] < 0 and max entry <= -g[0]
        // Row 0 sorted: g[0]<g[1]<g[2]<g[3]<g[4]; Col 0 sorted: g[0]<g[5]<g[10]<g[15]<g[20]; Transpose: g[1]<g[5]
        for (int xmin = -B; xmin <= -1; ++xmin) {
            const auto& r0_cands = by_min[xmin + off];
            if (r0_cands.size() < 2) continue;
            g[0] = xmin;
            int xmax = -xmin;
            uint64_t bmin = bit_of(xmin);

            for (int tid0 : r0_cands) {
                const auto& t0 = tuples[tid0];
                if (t0.v[4] > xmax) continue;
                g[1] = t0.v[1]; g[2] = t0.v[2]; g[3] = t0.v[3]; g[4] = t0.v[4];
                uint64_t u_r0 = t0.mask;

                for (int tid1 : r0_cands) {
                    const auto& t1 = tuples[tid1];
                    if (t1.v[4] > xmax) continue;
                    if (t1.v[1] <= g[1]) continue; // g[1] < g[5]
                    if ((t1.mask ^ bmin) & u_r0) continue;
                    g[5] = t1.v[1]; g[10] = t1.v[2]; g[15] = t1.v[3]; g[20] = t1.v[4];
                    uint64_t u_c0 = u_r0 | t1.mask;

                    // Row 1: starts with g[5]
                    for (const auto& r1 : by1[g[5] + off]) {
                        if (r1[0] <= xmin || r1[1] <= xmin || r1[2] <= xmin || r1[3] <= xmin) continue;
                        if (r1[0] > xmax || r1[1] > xmax || r1[2] > xmax || r1[3] > xmax) continue;
                        uint64_t m_r1 = bit_of(r1[0]) | bit_of(r1[1]) | bit_of(r1[2]) | bit_of(r1[3]);
                        if (m_r1 & u_c0) continue;
                        g[6] = r1[0]; g[7] = r1[1]; g[8] = r1[2]; g[9] = r1[3];
                        uint64_t u_r1 = u_c0 | m_r1;

                        // Col 1: starts with (g[1], g[6])
                        for (const auto& c1 : by2[(g[1] + off) * range + (g[6] + off)]) {
                            if (c1[0] <= xmin || c1[1] <= xmin || c1[2] <= xmin) continue;
                            if (c1[0] > xmax || c1[1] > xmax || c1[2] > xmax) continue;
                            uint64_t m_c1 = bit_of(c1[0]) | bit_of(c1[1]) | bit_of(c1[2]);
                            if (m_c1 & u_r1) continue;
                            g[11] = c1[0]; g[16] = c1[1]; g[21] = c1[2];
                            uint64_t u_c1 = u_r1 | m_c1;

                            // Row 2: starts with (g[10], g[11])
                            for (const auto& r2 : by2[(g[10] + off) * range + (g[11] + off)]) {
                                if (r2[0] <= xmin || r2[1] <= xmin || r2[2] <= xmin) continue;
                                if (r2[0] > xmax || r2[1] > xmax || r2[2] > xmax) continue;
                                uint64_t m_r2 = bit_of(r2[0]) | bit_of(r2[1]) | bit_of(r2[2]);
                                if (m_r2 & u_c1) continue;
                                g[12] = r2[0]; g[13] = r2[1]; g[14] = r2[2];
                                uint64_t u_r2 = u_c1 | m_r2;

                                // Col 2: starts with (g[2], g[7]) and must contain g[12]
                                for (const auto& c2 : by2[(g[2] + off) * range + (g[7] + off)]) {
                                    if (c2[0] != g[12]) continue;
                                    int x32 = c2[1], x42 = c2[2];
                                    if (x32 <= xmin || x42 <= xmin || x32 > xmax || x42 > xmax) continue;
                                    uint64_t m_c2 = bit_of(x32) | bit_of(x42);
                                    if (m_c2 & u_r2) continue;
                                    g[17] = x32; g[22] = x42;
                                    uint64_t u_c2 = u_r2 | m_c2;

                                    // Row 3: starts with (g[15], g[16]) and must contain g[17]
                                    for (const auto& r3 : by2[(g[15] + off) * range + (g[16] + off)]) {
                                        if (r3[0] != g[17]) continue;
                                        int x33 = r3[1], x34 = r3[2];
                                        if (x33 <= xmin || x34 <= xmin || x33 > xmax || x34 > xmax) continue;
                                        uint64_t m_r3 = bit_of(x33) | bit_of(x34);
                                        if (m_r3 & u_c2) continue;
                                        g[18] = x33; g[19] = x34;
                                        uint64_t u_r3 = u_c2 | m_r3;

                                        // O(1) finish: Col 3 -> g[23], Col 4 -> g[24], then check Row 4!
                                        int x43 = -(g[3] + g[8] + g[13] + g[18]);
                                        if (x43 <= xmin || x43 > xmax || !in_box(x43)) continue;
                                        if (g[3]*g[3] + g[8]*g[8] + g[13]*g[13] + g[18]*g[18] + x43*x43 != S2) continue;
                                        uint64_t b43 = bit_of(x43);
                                        if (b43 & u_r3) continue;

                                        int x44 = -(g[4] + g[9] + g[14] + g[19]);
                                        if (x44 <= xmin || x44 > xmax || !in_box(x44)) continue;
                                        if (g[4]*g[4] + g[9]*g[9] + g[14]*g[14] + g[19]*g[19] + x44*x44 != S2) continue;
                                        uint64_t b44 = bit_of(x44);
                                        if (x44 == x43 || (b44 & u_r3)) continue;

                                        if (g[20] + g[21] + g[22] + x43 + x44 != 0) continue;
                                        if (g[20]*g[20] + g[21]*g[21] + g[22]*g[22] + x43*x43 + x44*x44 != S2) continue;

                                        g[23] = x43; g[24] = x44;
                                        std::array<int, 25> arr;
                                        for (int q = 0; q < 25; ++q) arr[q] = g[q];
                                        int m = 0;
                                        if (!verify_semi_bimagic(arr, S2, m)) { std::cerr << "BUG 16D\n"; std::exit(1); }
                                        if (solutions == 0) first_sol = arr;
                                        solutions++;
                                        if (stop_at_first) return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
};

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--count-1090") {
        General16DSolver s(1090);
        s.solve(false);
        std::cout << "general_16D at S2=1090: canonical_solutions=" << s.solutions << "\n";
        return 0;
    }
    int sub_max = 5000;
    int gen_max = 1090;
    if (argc >= 2) sub_max = std::atoi(argv[1]);
    if (argc >= 3) gen_max = std::atoi(argv[2]);

    auto r_inv4 = search_inv4_semi(sub_max);
    auto r_skew = search_vskew_semi(sub_max);
    auto r_inv5_7d = search_inv5_semi(sub_max, true);
    auto r_inv5_8d = search_inv5_semi(sub_max, false);

    for (const auto& r : {r_inv4, r_skew, r_inv5_7d, r_inv5_8d}) {
        std::cout << r.name << ": min_S2=" << r.min_s2
                  << " (searched <= " << r.s2_max_searched << ")"
                  << " s2_matches=" << r.s2_matches << "/12"
                  << " count_at_min=" << r.total_solutions_up_to_limit
                  << " time=" << r.elapsed << "s\n";
        if (r.min_s2 != -1) {
            std::cout << "  grid=" << grid_json(r.first_sol) << "\n";
        }
    }

    // General 16D search from S2=260 up to gen_max
    auto t0 = std::chrono::steady_clock::now();
    int gen_min_s2 = -1;
    int gen_s2_matches = 0;
    std::array<int, 25> gen_sol{};
    for (int S2 = 260; S2 <= gen_max; S2 += 2) {
        General16DSolver solver(S2);
        solver.solve(true);
        if (solver.solutions > 0) {
            gen_min_s2 = S2;
            verify_semi_bimagic(solver.first_sol, S2, gen_s2_matches);
            gen_sol = solver.first_sol;
            break;
        }
    }
    double dt_gen = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "general_16D: min_S2=" << gen_min_s2 << " (searched <= " << gen_max << ")"
              << " s2_matches=" << gen_s2_matches << "/12"
              << " time=" << dt_gen << "s\n";
    if (gen_min_s2 != -1) {
        std::cout << "  grid=" << grid_json(gen_sol) << "\n";
    }
    return 0;
}
