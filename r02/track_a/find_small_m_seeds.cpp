#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <cstdint>
#include <map>
#include <fstream>
#include <chrono>

using namespace std;

int main(int argc, char** argv) {
    auto t0 = chrono::steady_clock::now();
    int M = 5;
    int min_s2 = 2;
    int max_s2 = -1;
    string out_path = "";
    if (argc >= 2) M = atoi(argv[1]);
    if (argc >= 3) min_s2 = atoi(argv[2]);
    if (argc >= 4) max_s2 = atoi(argv[3]);
    if (argc >= 5) out_path = argv[4];
    if (max_s2 < 0) max_s2 = 4 * M * M;

    map<int, vector<array<int, 5>>> by_s2;
    for (int a = -M; a <= M; ++a)
    for (int b = -M; b <= M; ++b)
    for (int c = -M; c <= M; ++c)
    for (int d = -M; d <= M; ++d) {
        int e = -(a + b + c + d);
        if (e < -M || e > M) continue;
        int s2 = a*a + b*b + c*c + d*d + e*e;
        if (s2 >= min_s2 && s2 <= max_s2 && (s2 % 2 == 0)) {
            by_s2[s2].push_back({a, b, c, d, e});
        }
    }

    int off = 4 * M;
    int max_q = 4 * M * M;
    vector<vector<vector<uint8_t>>> reach(5, vector<vector<uint8_t>>(2 * off + 1, vector<uint8_t>(max_q + 1, 0)));
    reach[0][off][0] = 1;
    for (int k = 0; k < 4; ++k) {
        for (int s = -k*M; s <= k*M; ++s) {
            for (int q = 0; q <= k*M*M; ++q) {
                if (!reach[k][s + off][q]) continue;
                for (int x = -M; x <= M; ++x) {
                    reach[k + 1][s + x + off][q + x*x] = 1;
                }
            }
        }
    }

    int A_off = 2 * M;
    long long total_found = 0;
    long long dist_counts[26] = {0};
    int max_distinct_seen = 0;
    ofstream fout;
    if (!out_path.empty()) fout.open(out_path);

    for (auto& [S2, rows] : by_s2) {
        int n_rows = (int)rows.size();
        int maxB = min(S2, 2 * M * M);
        vector<vector<vector<pair<int,int>>>> pairs(4 * M + 1, vector<vector<pair<int,int>>>(maxB + 1));
        for (int x = -M; x <= M; ++x) {
            for (int y = -M; y <= M; ++y) {
                int A = x + y;
                int B = x*x + y*y;
                if (B <= maxB) {
                    pairs[A + A_off][B].push_back({x, y});
                }
            }
        }

        vector<vector<int>> rows_by_c0(2 * M + 1);
        for (int i = 0; i < n_rows; ++i) {
            rows_by_c0[rows[i][0] + M].push_back(i);
        }

        long long found_s2 = 0;
        for (int i0 = 0; i0 < n_rows; ++i0) {
            const auto& r0 = rows[i0];
            for (int i1 = 0; i1 < n_rows; ++i1) {
                const auto& r1 = rows[i1];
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

                int c0_s = r0[0] + r1[0], c0_q = r0[0]*r0[0] + r1[0]*r1[0];
                for (int v20 = -M; v20 <= M; ++v20) {
                    int A0 = -(c0_s + v20);
                    int B0 = S2 - (c0_q + v20*v20);
                    if (A0 < -2*M || A0 > 2*M || B0 < 0 || B0 > maxB || pairs[A0 + A_off][B0].empty()) continue;

                    for (int i2 : rows_by_c0[v20 + M]) {
                        const auto& r2 = rows[i2];
                        int d0_1_2 = d0_1_p + r2[2], d0_2_2 = d0_2_p + r2[2]*r2[2];
                        int d1_1_2 = d1_1_p + r2[2], d1_2_2 = d1_2_p + r2[2]*r2[2];
                        if (d0_1_2 < -2*M || d0_1_2 > 2*M || S2 - d0_2_2 < 0 || S2 - d0_2_2 > maxB) continue;
                        if (d1_1_2 < -2*M || d1_1_2 > 2*M || S2 - d1_2_2 < 0 || S2 - d1_2_2 > maxB) continue;
                        if (pairs[-d0_1_2 + A_off][S2 - d0_2_2].empty()) continue;
                        if (pairs[-d1_1_2 + A_off][S2 - d1_2_2].empty()) continue;

                        bool ok2 = true;
                        array<const vector<pair<int,int>>*, 5> cand;
                        cand[0] = &pairs[A0 + A_off][B0];
                        for (int j = 1; j < 5; ++j) {
                            int A = -(r0[j] + r1[j] + r2[j]);
                            int B = S2 - (r0[j]*r0[j] + r1[j]*r1[j] + r2[j]*r2[j]);
                            if (A < -2*M || A > 2*M || B < 0 || B > maxB || pairs[A + A_off][B].empty()) {
                                ok2 = false; break;
                            }
                            cand[j] = &pairs[A + A_off][B];
                        }
                        if (!ok2) continue;

                        for (auto [x0, y0] : *cand[0])
                        for (auto [x1, y1] : *cand[1])
                        for (auto [x2, y2] : *cand[2])
                        for (auto [x3, y3] : *cand[3])
                        for (auto [x4, y4] : *cand[4]) {
                            if (x0 + x1 + x2 + x3 + x4 != 0) continue;
                            if (x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 != S2) continue;
                            if (d0_1_2 + x3 + y4 != 0) continue;
                            if (d0_2_2 + x3*x3 + y4*y4 != S2) continue;
                            if (d1_1_2 + x1 + y0 != 0) continue;
                            if (d1_2_2 + x1*x1 + y0*y0 != S2) continue;

                            ++found_s2;
                            array<int, 25> g = {
                                r0[0], r0[1], r0[2], r0[3], r0[4],
                                r1[0], r1[1], r1[2], r1[3], r1[4],
                                r2[0], r2[1], r2[2], r2[3], r2[4],
                                x0, x1, x2, x3, x4,
                                y0, y1, y2, y3, y4
                            };
                            array<int, 25> gs = g;
                            sort(gs.begin(), gs.end());
                            int dist = (int)(unique(gs.begin(), gs.end()) - gs.begin());
                            dist_counts[dist]++;
                            if (dist > max_distinct_seen) max_distinct_seen = dist;
                            if (!out_path.empty() && dist >= 6) {
                                fout << S2 << " " << dist;
                                for (int z : g) fout << " " << z;
                                fout << "\n";
                            }
                        }
                    }
                }
            }
        }
        total_found += found_s2;
    }
    auto t1 = chrono::steady_clock::now();
    double secs = chrono::duration<double>(t1 - t0).count();
    cout << "TOTAL M<=" << M << " found=" << total_found << " max_distinct=" << max_distinct_seen << " time=" << secs << "s\n";
    for (int d = 1; d <= 25; ++d) {
        if (dist_counts[d] > 0) cout << "  dist=" << d << ": " << dist_counts[d] << "\n";
    }
    return 0;
}
