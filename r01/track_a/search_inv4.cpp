#include <iostream>
#include <vector>
#include <array>
#include <cmath>
#include <map>
#include <unordered_map>
#include <algorithm>
#include <cstdint>

using namespace std;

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
    return (r * r == n) ? r : -1;
}

int main(int argc, char** argv) {
    int M = 12;
    if (argc >= 2) M = atoi(argv[1]);

    map<int, vector<array<int, 5>>> by_H;
    for (int a = -M; a <= M; ++a)
    for (int b = -M; b <= M; ++b)
    for (int c = -M; c <= M; ++c)
    for (int d = -M; d <= M; ++d) {
        int e = -(a + b + c + d);
        if (e < -M || e > M) continue;
        int s2 = a*a + b*b + c*c + d*d + e*e;
        if (s2 > 0 && (s2 % 2 == 0)) by_H[s2 / 2].push_back({a, b, c, d, e});
    }

    map<int, vector<pair<int,int>>> ab_by_H;
    for (int a = -M; a <= M; ++a)
        for (int b = -M; b <= M; ++b) {
            int H = a*a + b*b;
            if (H > 0) ab_by_H[H].push_back({a, b});
        }

    // In inv_4_minus: perm 4 = (0 1)(3 4)(2) on both rows and cols:
    // Row 0 = (c0, c1, c2, c3, c4)
    // Row 1 = (-c1, -c0, -c2, -c4, -c3)
    // Row 2 = (a, -a, 0, b, -b)
    // Row 3 = (d0, d1, d2, d3, d4)
    // Row 4 = (-d1, -d0, -d2, -d4, -d3)
    // Linear constraints:
    //   C0: (c0 - c1) + a + (d0 - d1) = 0  => d1 - d0 = c0 - c1 + a
    //   C3: (c3 - c4) + b + (d3 - d4) = 0  => d4 - d3 = c3 - c4 + b
    //   D0: (c0 - c0) + 0 + (d3 - d3) = 0 (automatic!)
    //   D1: (c4 - c4) + 0 + (d1 - d1) = 0 (automatic!)
    // Quadratic constraints:
    //   C2: c2^2 + d2^2 = H
    //   C0: c0^2 + c1^2 + a^2 + d0^2 + d1^2 = 2H
    //   C3: c3^2 + c4^2 + b^2 + d3^2 + d4^2 = 2H
    //   D0: 2*(c0^2 + d3^2) = 2H => c0^2 + d3^2 = H (Wait: D0 is (0,0)=c0, (1,1)=-c0, (2,2)=0, (3,3)=d3, (4,4)=-d3 -> 2(c0^2+d3^2) = 2H!)
    //   D1: (0,4)=c4, (1,3)=-c4, (2,2)=0, (3,1)=d1, (4,0)=-d1 -> c4^2 + d1^2 = H!
    // WHOA!! Look how constrained inv_4_minus is: c0^2 + d3^2 = H, c2^2 + d2^2 = H, c4^2 + d1^2 = H!

    long long count_inv4 = 0;
    int max_dist = 0;
    map<int, long long> dist_hist;

    auto pack = [](int x, int y, int z, int w, int u) -> uint64_t {
        uint64_t a = (uint16_t)(x + 500);
        uint64_t b = (uint16_t)(y + 500);
        uint64_t c = (uint16_t)(z);
        uint64_t d = (uint16_t)(w);
        uint64_t e = (uint16_t)(u);
        return (a << 48) ^ (b << 32) ^ (c << 20) ^ (d << 10) ^ e;
    };

    for (auto& [H, abs_list] : ab_by_H) {
        auto it = by_H.find(H);
        if (it == by_H.end()) continue;
        int S2 = 2 * H;
        vector<array<int, 5>> cand_r;
        for (const auto& r : it->second) {
            if (r[0]*r[0] <= H && r[2]*r[2] <= H && r[4]*r[4] <= H &&
                isqrt_exact(H - r[0]*r[0]) >= 0 &&
                isqrt_exact(H - r[2]*r[2]) >= 0 &&
                isqrt_exact(H - r[4]*r[4]) >= 0) {
                cand_r.push_back(r);
            }
        }
        if (cand_r.empty()) continue;

        // Note: d must satisfy d3^2 = H - c0^2, d2^2 = H - c2^2, d1^2 = H - c4^2,
        // wait: also d1^2 <= H, d2^2 <= H, d3^2 <= H!
        // Index d by (d1 - d0, d4 - d3, d3^2, d2^2, d1^2)
        unordered_map<uint64_t, vector<int>> d_map;
        for (int idx = 0; idx < (int)cand_r.size(); ++idx) {
            const auto& d = cand_r[idx];
            if (d[1]*d[1] > H || d[2]*d[2] > H || d[3]*d[3] > H) continue;
            uint64_t k = pack(d[1] - d[0], d[4] - d[3], d[3]*d[3], d[2]*d[2], d[1]*d[1]);
            d_map[k].push_back(idx);
        }
        if (d_map.empty()) continue;

        for (auto [a, b] : abs_list) {
            for (const auto& c : cand_r) {
                uint64_t k = pack(c[0] - c[1] + a, c[3] - c[4] + b, H - c[0]*c[0], H - c[2]*c[2], H - c[4]*c[4]);
                auto mit = d_map.find(k);
                if (mit == d_map.end()) continue;
                for (int d_idx : mit->second) {
                    const auto& d = cand_r[d_idx];
                    if (d[1] - d[0] != c[0] - c[1] + a) continue;
                    if (d[4] - d[3] != c[3] - c[4] + b) continue;
                    if (c[0]*c[0] + d[3]*d[3] != H) continue;
                    if (c[2]*c[2] + d[2]*d[2] != H) continue;
                    if (c[4]*c[4] + d[1]*d[1] != H) continue;
                    if (c[0]*c[0] + c[1]*c[1] + a*a + d[0]*d[0] + d[1]*d[1] != S2) continue;
                    if (c[3]*c[3] + c[4]*c[4] + b*b + d[3]*d[3] + d[4]*d[4] != S2) continue;

                    array<int, 25> g = {
                        c[0], c[1], c[2], c[3], c[4],
                        -c[1], -c[0], -c[2], -c[4], -c[3],
                        a, -a, 0, b, -b,
                        d[0], d[1], d[2], d[3], d[4],
                        -d[1], -d[0], -d[2], -d[4], -d[3]
                    };
                    if (!verify_grid(g, S2)) {
                        cerr << "BUG in inv4 verify!\n";
                        return 1;
                    }
                    ++count_inv4;
                    int dc = distinct_count(g);
                    dist_hist[dc]++;
                    if (dc > max_dist) max_dist = dc;
                    if (dc >= 7) {
                        cout << "INV4 dist=" << dc << " S2=" << S2 << " :";
                        for (int x : g) cout << " " << x;
                        cout << "\n";
                    }
                }
            }
        }
    }
    cout << "inv_4_minus (M<=" << M << ") total=" << count_inv4 << " max_distinct=" << max_dist << "\n";
    for (auto [dc, cnt] : dist_hist) cout << "  dist=" << dc << ": " << cnt << "\n";
    return 0;
}
