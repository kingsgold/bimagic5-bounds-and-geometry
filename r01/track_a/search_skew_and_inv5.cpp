#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <map>
#include <unordered_map>
#include <set>
#include <algorithm>
#include <cstdint>

using namespace std;

struct Tuple5 {
    array<int, 5> v;
};

static int distinct_count(const array<int, 25>& g) {
    array<int, 25> s = g;
    sort(s.begin(), s.end());
    return (int)(unique(s.begin(), s.end()) - s.begin());
}

static bool verify_grid(const array<int, 25>& g, int S2) {
    static const int lines[12][5] = {
        {0,1,2,3,4}, {5,6,7,8,9}, {10,11,12,13,14}, {15,16,17,18,19}, {20,21,22,23,24},
        {0,5,10,15,20}, {1,6,11,16,21}, {2,7,12,17,22}, {3,8,13,18,23}, {4,9,14,19,24},
        {0,6,12,18,24}, {4,8,12,16,20}
    };
    for (int m = 0; m < 12; ++m) {
        int s1 = 0, s2 = 0;
        for (int k = 0; k < 5; ++k) {
            int x = g[lines[m][k]];
            s1 += x;
            s2 += x * x;
        }
        if (s1 != 0 || s2 != S2) return false;
    }
    return true;
}

static int isqrt_exact(int n) {
    if (n < 0) return -1;
    int r = (int)llround(sqrt((double)n));
    if (r * r == n) return r;
    return -1;
}

int main(int argc, char** argv) {
    int M = 10;
    if (argc >= 2) M = atoi(argv[1]);

    // Enumerate all 5-tuples in [-M, M] with sum=0, grouped by S2 (must be even: S2 = 2*H)
    map<int, vector<array<int, 5>>> by_H;
    for (int a = -M; a <= M; ++a)
    for (int b = -M; b <= M; ++b)
    for (int c = -M; c <= M; ++c)
    for (int d = -M; d <= M; ++d) {
        int e = -(a + b + c + d);
        if (e < -M || e > M) continue;
        int s2 = a*a + b*b + c*c + d*d + e*e;
        if (s2 > 0 && (s2 % 2 == 0)) {
            by_H[s2 / 2].push_back({a, b, c, d, e});
        }
    }

    // Also precompute pairs (x, y) in [-M, M] by (sum, sq_sum) for V_skew
    // Max H = 2*M*M? Actually max S2 = 5*M*M, H <= (5*M*M)/2.
    map<pair<int,int>, vector<pair<int,int>>> pair_by_sum_sq;
    for (int x = -M; x <= M; ++x)
        for (int y = -M; y <= M; ++y)
            pair_by_sum_sq[{x + y, x*x + y*y}].push_back({x, y});

    // Map H -> (a, b) with a^2 + b^2 = H (break sign/swap symmetry? Keep all (a,b) or a>=0,b>=0? Keep all!)
    map<int, vector<pair<int,int>>> ab_by_H;
    for (int a = -M; a <= M; ++a)
        for (int b = -M; b <= M; ++b) {
            int H = a*a + b*b;
            if (H > 0) ab_by_H[H].push_back({a, b});
        }

    cout << "=== Searching V_skew up to M=" << M << " ===" << endl;
    int max_dist_skew = 0;
    long long count_skew = 0;
    for (auto& [H, abs_list] : ab_by_H) {
        auto it = by_H.find(H);
        if (it == by_H.end()) continue;
        const auto& rows = it->second;
        int S2 = 2 * H;

        // Filter rows where c0^2 <= H, c2^2 <= H, c4^2 <= H!
        vector<array<int, 5>> valid_r0;
        for (const auto& c : rows) {
            if (c[0]*c[0] <= H && c[2]*c[2] <= H && c[4]*c[4] <= H) {
                int r0 = isqrt_exact(H - c[0]*c[0]);
                int r2 = isqrt_exact(H - c[2]*c[2]);
                int r4 = isqrt_exact(H - c[4]*c[4]);
                if (r0 >= 0 && r2 >= 0 && r4 >= 0) {
                    valid_r0.push_back(c);
                }
            }
        }
        if (valid_r0.empty()) continue;

        for (const auto& c : valid_r0) {
            int r0 = isqrt_exact(H - c[0]*c[0]);
            int r2 = isqrt_exact(H - c[2]*c[2]);
            int r4 = isqrt_exact(H - c[4]*c[4]);
            int s0[2] = {r0, -r0}; int n0 = (r0 == 0) ? 1 : 2;
            int s2a[2] = {r2, -r2}; int n2 = (r2 == 0) ? 1 : 2;
            int s4[2] = {r4, -r4}; int n4 = (r4 == 0) ? 1 : 2;

            for (int i0 = 0; i0 < n0; ++i0)
            for (int i2 = 0; i2 < n2; ++i2)
            for (int i4 = 0; i4 < n4; ++i4) {
                int d1 = s0[i0], d2 = s2a[i2], d3 = s4[i4];
                int sum04 = -(d1 + d2 + d3);
                int sq04 = S2 - (d1*d1 + d2*d2 + d3*d3);
                auto pit = pair_by_sum_sq.find({sum04, sq04});
                if (pit == pair_by_sum_sq.end()) continue;
                for (auto [d0, d4] : pit->second) {
                    int a = -(c[0] - c[4] + d0 - d4);
                    int b = -(c[1] - c[3] + d1 - d3);
                    if (abs(a) > M || abs(b) > M || a*a + b*b != H) continue;
                    // Check C0 sq_sum = S2: c0^2 + c4^2 + d0^2 + d4^2 + a^2 == S2
                    if (c[0]*c[0] + c[4]*c[4] + d0*d0 + d4*d4 + a*a != S2) continue;
                    // Check C1 sq_sum = S2
                    if (c[1]*c[1] + c[3]*c[3] + d1*d1 + d3*d3 + b*b != S2) continue;

                    array<int, 25> g = {
                        c[0], c[1], c[2], c[3], c[4],
                        d0, d1, d2, d3, d4,
                        a, b, 0, -b, -a,
                        -d4, -d3, -d2, -d1, -d0,
                        -c[4], -c[3], -c[2], -c[1], -c[0]
                    };
                    if (!verify_grid(g, S2)) {
                        cerr << "BUG in skew verify!\n";
                        return 1;
                    }
                    ++count_skew;
                    int dc = distinct_count(g);
                    if (dc > max_dist_skew) max_dist_skew = dc;
                    if (dc >= 7) {
                        cout << "SKEW dist=" << dc << " S2=" << S2 << " :";
                        for (int x : g) cout << " " << x;
                        cout << "\n";
                    }
                }
            }
        }
    }
    cout << "V_skew total=" << count_skew << " max_distinct=" << max_dist_skew << endl;

    cout << "=== Searching inv_5_minus up to M=" << M << " ===" << endl;
    int max_dist_inv5 = 0;
    long long count_inv5 = 0;
    for (auto& [H, abs_list] : ab_by_H) {
        auto it = by_H.find(H);
        if (it == by_H.end()) continue;
        const auto& rows = it->second;
        int S2 = 2 * H;

        // Filter rows with d2^2 <= H and sqrt(H - d2^2) integer
        vector<array<int, 5>> cand_r;
        for (const auto& r : rows) {
            if (r[2]*r[2] <= H && isqrt_exact(H - r[2]*r[2]) >= 0) {
                cand_r.push_back(r);
            }
        }
        if (cand_r.empty()) continue;

        // Index Row 3 (d) by (d3 - d0, d4 - d1, d1 - d3, d2*d2)
        // Use uint64_t packed key
        unordered_map<uint64_t, vector<int>> d_map;
        auto pack = [](int x, int y, int z, int w) -> uint64_t {
            uint64_t a = (uint16_t)(x + 1000);
            uint64_t b = (uint16_t)(y + 1000);
            uint64_t c = (uint16_t)(z + 1000);
            uint64_t d = (uint16_t)(w);
            return (a << 48) | (b << 32) | (c << 16) | d;
        };
        for (int idx = 0; idx < (int)cand_r.size(); ++idx) {
            const auto& d = cand_r[idx];
            uint64_t k = pack(d[3] - d[0], d[4] - d[1], d[1] - d[3], d[2]*d[2]);
            d_map[k].push_back(idx);
        }

        for (auto [a, b] : abs_list) {
            for (const auto& c : cand_r) {
                int req_d2_sq = H - c[2]*c[2];
                uint64_t k = pack(c[0] - c[3] + a, c[1] - c[4] + b, c[0] - c[4], req_d2_sq);
                auto mit = d_map.find(k);
                if (mit == d_map.end()) continue;
                for (int d_idx : mit->second) {
                    const auto& d = cand_r[d_idx];
                    // Check C0 sq, C1 sq, D0 sq
                    if (c[0]*c[0] + c[3]*c[3] + a*a + d[0]*d[0] + d[3]*d[3] != S2) continue;
                    if (c[1]*c[1] + c[4]*c[4] + b*b + d[1]*d[1] + d[4]*d[4] != S2) continue;
                    if (c[0]*c[0] + c[4]*c[4] + d[3]*d[3] + d[1]*d[1] != S2) continue;

                    array<int, 25> g = {
                        c[0], c[1], c[2], c[3], c[4],
                        -c[3], -c[4], -c[2], -c[0], -c[1],
                        a, b, 0, -a, -b,
                        d[0], d[1], d[2], d[3], d[4],
                        -d[3], -d[4], -d[2], -d[0], -d[1]
                    };
                    if (!verify_grid(g, S2)) {
                        cerr << "BUG in inv5 verify!\n";
                        return 1;
                    }
                    ++count_inv5;
                    int dc = distinct_count(g);
                    if (dc > max_dist_inv5) max_dist_inv5 = dc;
                    if (dc >= 4) {
                        cout << "INV5 dist=" << dc << " S2=" << S2 << " :";
                        for (int x : g) cout << " " << x;
                        cout << "\n";
                    }
                }
            }
        }
    }
    cout << "inv_5_minus total=" << count_inv5 << " max_distinct=" << max_dist_inv5 << endl;
    return 0;
}
