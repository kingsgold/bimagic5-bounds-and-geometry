#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

struct PairUV {
    int32_t u;
    int32_t v;
};

struct LhsItem {
    int64_t val; // 2*x00^2 + 2*x04^2
    int32_t p0;
    int32_t p1;
    int32_t x00;
    int32_t x11;
    int32_t x04;
    int32_t x13;
};

struct RhsItem {
    int64_t val; // 2*N - x02^2 + x21^2
    int32_t p2;
    int32_t p3;
    int32_t x02;
    int32_t x12;
    int32_t x20;
    int32_t x21;
};

static inline bool is_perfect_square(int64_t x, int64_t& root) {
    if (x < 0) return false;
    int64_t r = (int64_t)std::llround(std::sqrt((double)x));
    while (r * r > x) --r;
    while ((r + 1) * (r + 1) <= x) ++r;
    if (r * r == x) {
        root = r;
        return true;
    }
    return false;
}

static bool check_25_distinct(const int64_t g[5][5]) {
    int64_t vals[25];
    int idx = 0;
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c)
            vals[idx++] = g[r][c];
    std::sort(vals, vals + 25);
    for (int i = 1; i < 25; ++i)
        if (vals[i] == vals[i - 1]) return false;
    return true;
}

static void print_grid_json(std::ostream& os, const int64_t g[5][5]) {
    os << "[";
    for (int r = 0; r < 5; ++r) {
        os << "[";
        for (int c = 0; c < 5; ++c) {
            os << g[r][c] << (c < 4 ? "," : "");
        }
        os << "]" << (r < 4 ? "," : "");
    }
    os << "]";
}

int main(int argc, char** argv) {
    int64_t N_MAX = 10000000;
    if (argc >= 2) N_MAX = std::stoll(argv[1]);
    std::string out_json = "";
    if (argc >= 3) out_json = argv[2];

    auto t0 = std::chrono::steady_clock::now();

    const int64_t BLOCK = 2000000;
    int64_t total_n_ge4 = 0;
    int64_t total_cond1_hits = 0;
    int64_t total_r0_hits = 0;
    int64_t total_all12_quad_hits = 0;
    int64_t total_valid_25 = 0;

    std::vector<std::string> collision_solutions_json;
    std::vector<std::string> valid_solutions_json;

    std::vector<uint8_t> cnt(BLOCK, 0);
    std::vector<int32_t> n_to_idx(BLOCK, -1);

    for (int64_t L = 1; L <= N_MAX; L += BLOCK) {
        int64_t R = std::min(N_MAX + 1, L + BLOCK); // [L, R)
        int64_t len = R - L;
        std::fill(cnt.begin(), cnt.begin() + len, 0);

        int32_t u_max = (int32_t)std::sqrt((double)(R - 1) / 2.0) + 1;
        for (int32_t u = 1; u <= u_max; ++u) {
            int64_t u2 = (int64_t)u * u;
            if (2 * u2 >= R) break;
            int64_t rem_low = L - u2;
            int32_t v_min = u + 1;
            if (rem_low > (int64_t)v_min * v_min) {
                v_min = (int32_t)std::sqrt((double)rem_low);
                while ((int64_t)v_min * v_min < rem_low) ++v_min;
                if (v_min <= u) v_min = u + 1;
            }
            int64_t rem_high = (R - 1) - u2;
            int32_t v_max = (int32_t)std::sqrt((double)rem_high);
            while ((int64_t)(v_max + 1) * (v_max + 1) <= rem_high) ++v_max;
            while ((int64_t)v_max * v_max > rem_high) --v_max;

            for (int32_t v = v_min; v <= v_max; ++v) {
                int64_t s = u2 + (int64_t)v * v;
                uint8_t c = cnt[s - L];
                if (c < 255) cnt[s - L] = c + 1;
            }
        }

        std::vector<int64_t> cand_N;
        for (int64_t i = 0; i < len; ++i) {
            if (cnt[i] >= 4) {
                n_to_idx[i] = (int32_t)cand_N.size();
                cand_N.push_back(L + i);
            } else {
                n_to_idx[i] = -1;
            }
        }
        if (cand_N.empty()) continue;
        total_n_ge4 += (int64_t)cand_N.size();

        std::vector<std::vector<PairUV>> reps(cand_N.size());
        for (int32_t u = 1; u <= u_max; ++u) {
            int64_t u2 = (int64_t)u * u;
            if (2 * u2 >= R) break;
            int64_t rem_low = L - u2;
            int32_t v_min = u + 1;
            if (rem_low > (int64_t)v_min * v_min) {
                v_min = (int32_t)std::sqrt((double)rem_low);
                while ((int64_t)v_min * v_min < rem_low) ++v_min;
                if (v_min <= u) v_min = u + 1;
            }
            int64_t rem_high = (R - 1) - u2;
            int32_t v_max = (int32_t)std::sqrt((double)rem_high);
            while ((int64_t)(v_max + 1) * (v_max + 1) <= rem_high) ++v_max;
            while ((int64_t)v_max * v_max > rem_high) --v_max;

            for (int32_t v = v_min; v <= v_max; ++v) {
                int64_t s = u2 + (int64_t)v * v;
                int32_t idx = n_to_idx[s - L];
                if (idx >= 0) {
                    reps[idx].push_back({u, v});
                }
            }
        }

        std::vector<LhsItem> lhs;
        std::vector<RhsItem> rhs;

        for (size_t ci = 0; ci < cand_N.size(); ++ci) {
            int64_t N = cand_N[ci];
            const auto& pairs = reps[ci];
            int k = (int)pairs.size();
            if (k < 4) continue;

            lhs.clear();
            rhs.clear();
            lhs.reserve(k * (k - 1));
            rhs.reserve(2 * k * (k - 1));

            // Symmetry breaking:
            // p0 < p1 (hflip), x00 = u_{p0} (ring + neg)
            for (int p0 = 0; p0 < k; ++p0) {
                int32_t x00 = pairs[p0].u;
                int32_t x11 = pairs[p0].v;
                int64_t x00_2 = (int64_t)x00 * x00;
                for (int p1 = p0 + 1; p1 < k; ++p1) {
                    int32_t u1 = pairs[p1].u, v1 = pairs[p1].v;
                    lhs.push_back({2 * (x00_2 + (int64_t)u1 * u1), p0, p1, x00, x11, u1, v1});
                    lhs.push_back({2 * (x00_2 + (int64_t)v1 * v1), p0, p1, x00, x11, v1, u1});
                }
            }

            // p2 < p3 (transpose)
            for (int p2 = 0; p2 < k; ++p2) {
                int32_t u2 = pairs[p2].u, v2 = pairs[p2].v;
                for (int p3 = p2 + 1; p3 < k; ++p3) {
                    int32_t u3 = pairs[p3].u, v3 = pairs[p3].v;
                    rhs.push_back({2 * N - (int64_t)u2 * u2 + (int64_t)v3 * v3, p2, p3, u2, v2, u3, v3});
                    rhs.push_back({2 * N - (int64_t)u2 * u2 + (int64_t)u3 * u3, p2, p3, u2, v2, v3, u3});
                    rhs.push_back({2 * N - (int64_t)v2 * v2 + (int64_t)v3 * v3, p2, p3, v2, u2, u3, v3});
                    rhs.push_back({2 * N - (int64_t)v2 * v2 + (int64_t)u3 * u3, p2, p3, v2, u2, v3, u3});
                }
            }

            std::sort(lhs.begin(), lhs.end(), [](const LhsItem& a, const LhsItem& b) {
                return a.val < b.val;
            });
            std::sort(rhs.begin(), rhs.end(), [](const RhsItem& a, const RhsItem& b) {
                return a.val < b.val;
            });

            size_t i = 0, j = 0;
            while (i < lhs.size() && j < rhs.size()) {
                if (lhs[i].val < rhs[j].val) {
                    ++i;
                } else if (lhs[i].val > rhs[j].val) {
                    ++j;
                } else {
                    int64_t v = lhs[i].val;
                    size_t i_end = i;
                    while (i_end < lhs.size() && lhs[i_end].val == v) ++i_end;
                    size_t j_end = j;
                    while (j_end < rhs.size() && rhs[j_end].val == v) ++j_end;

                    for (size_t a = i; a < i_end; ++a) {
                        for (size_t b = j; b < j_end; ++b) {
                            const auto& Litem = lhs[a];
                            const auto& Ritem = rhs[b];
                            if (Litem.p0 == Ritem.p2 || Litem.p0 == Ritem.p3 ||
                                Litem.p1 == Ritem.p2 || Litem.p1 == Ritem.p3)
                                continue;

                            total_cond1_hits++;

                            int64_t x00 = Litem.x00; // > 0 fixed
                            int64_t a11 = Litem.x11;
                            int64_t a04 = Litem.x04;
                            int64_t a13 = Litem.x13;
                            int64_t a02 = Ritem.x02;
                            int64_t a12 = Ritem.x12;
                            int64_t a20 = Ritem.x20;
                            int64_t a21 = Ritem.x21;

                            int64_t target_r0_base = 4 * N - 2 * (x00 * x00 + a02 * a02 + a04 * a04);

                            // 4 signs for (x02, x04)
                            for (int s02 : {1, -1}) {
                                int64_t x02 = s02 * a02;
                                for (int s04 : {1, -1}) {
                                    int64_t x04 = s04 * a04;
                                    int64_t A = -(x00 + x02 + x04);
                                    int64_t B2 = target_r0_base - A * A;
                                    int64_t B_abs;
                                    if (!is_perfect_square(B2, B_abs)) continue;

                                    // Check 8 signs for (x11, x13, x21): B = -(x11 + x21 - x13)
                                    for (int s11 : {1, -1}) {
                                        int64_t x11 = s11 * a11;
                                        for (int s13 : {1, -1}) {
                                            int64_t x13 = s13 * a13;
                                            for (int s21 : {1, -1}) {
                                                int64_t x21 = s21 * a21;
                                                int64_t B = -(x11 + x21 - x13);
                                                if (std::abs(B) != B_abs) continue;

                                                total_r0_hits++;
                                                // Parity guaranteed by Cond1, but verify:
                                                if (((A ^ B) & 1) != 0) continue;
                                                int64_t x01 = (A + B) / 2;
                                                int64_t x03 = (A - B) / 2;

                                                int64_t target_r1 = 4 * N - 2 * (x11 * x11 + a12 * a12 + x13 * x13);
                                                // Check 4 signs for (x12, x20)
                                                for (int s12 : {1, -1}) {
                                                    int64_t x12 = s12 * a12;
                                                    int64_t C = -(x11 + x12 + x13);
                                                    int64_t D2_need = target_r1 - C * C;
                                                    if (D2_need < 0) continue;
                                                    for (int s20 : {1, -1}) {
                                                        int64_t x20 = s20 * a20;
                                                        int64_t D = -(x00 + x20 - x04);
                                                        if (D * D != D2_need) continue;
                                                        if (((C ^ D) & 1) != 0) continue;

                                                        int64_t x10 = (C + D) / 2;
                                                        int64_t x14 = (C - D) / 2;

                                                        // Build full 5x5 grid and verify everything!
                                                        int64_t g[5][5] = {};
                                                        g[0][0] = x00; g[0][1] = x01; g[0][2] = x02; g[0][3] = x03; g[0][4] = x04;
                                                        g[1][0] = x10; g[1][1] = x11; g[1][2] = x12; g[1][3] = x13; g[1][4] = x14;
                                                        g[2][0] = x20; g[2][1] = x21; g[2][2] = 0;   g[2][3] = -x21; g[2][4] = -x20;
                                                        for (int r = 3; r < 5; ++r)
                                                            for (int c = 0; c < 5; ++c)
                                                                g[r][c] = -g[4 - r][4 - c];

                                                        // Double check all 12 S1==0 and S2==2N
                                                        int64_t S2 = 2 * N;
                                                        bool ok_sums = true;
                                                        for (int r = 0; r < 5; ++r) {
                                                            int64_t s1 = 0, s2 = 0;
                                                            for (int c = 0; c < 5; ++c) { s1 += g[r][c]; s2 += g[r][c] * g[r][c]; }
                                                            if (s1 != 0 || s2 != S2) { ok_sums = false; break; }
                                                        }
                                                        for (int c = 0; c < 5 && ok_sums; ++c) {
                                                            int64_t s1 = 0, s2 = 0;
                                                            for (int r = 0; r < 5; ++r) { s1 += g[r][c]; s2 += g[r][c] * g[r][c]; }
                                                            if (s1 != 0 || s2 != S2) { ok_sums = false; break; }
                                                        }
                                                        if (ok_sums) {
                                                            int64_t d0_1 = 0, d0_2 = 0, d1_1 = 0, d1_2 = 0;
                                                            for (int idx = 0; idx < 5; ++idx) {
                                                                d0_1 += g[idx][idx]; d0_2 += g[idx][idx] * g[idx][idx];
                                                                d1_1 += g[idx][4 - idx]; d1_2 += g[idx][4 - idx] * g[idx][4 - idx];
                                                            }
                                                            if (d0_1 != 0 || d0_2 != S2 || d1_1 != 0 || d1_2 != S2) ok_sums = false;
                                                        }
                                                        if (!ok_sums) continue;

                                                        total_all12_quad_hits++;
                                                        bool dist = check_25_distinct(g);
                                                        std::ostringstream oss;
                                                        oss << "{\"N\":" << N << ",\"S2\":" << S2 << ",\"distinct25\":" << (dist ? "true" : "false") << ",\"grid\":";
                                                        print_grid_json(oss, g);
                                                        oss << "}";

                                                        if (dist) {
                                                            total_valid_25++;
                                                            valid_solutions_json.push_back(oss.str());
                                                            std::cout << "FOUND_VALID_25_BIMAGIC N=" << N << " S2=" << S2 << "\n";
                                                            std::cout << oss.str() << std::endl;
                                                        } else if (collision_solutions_json.size() < 20) {
                                                            collision_solutions_json.push_back(oss.str());
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    i = i_end;
                    j = j_end;
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "DONE N_MAX=" << N_MAX << " elapsed=" << elapsed << "s\n";
    std::cout << "n_ge4=" << total_n_ge4
              << " cond1_hits=" << total_cond1_hits
              << " r0_hits=" << total_r0_hits
              << " all12_quad_hits=" << total_all12_quad_hits
              << " valid_25=" << total_valid_25 << "\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n";
        ofs << "  \"N_max\": " << N_MAX << ",\n";
        ofs << "  \"S2_max\": " << 2 * N_MAX << ",\n";
        ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
        ofs << "  \"n_ge4_count\": " << total_n_ge4 << ",\n";
        ofs << "  \"cond1_hits\": " << total_cond1_hits << ",\n";
        ofs << "  \"r0_hits\": " << total_r0_hits << ",\n";
        ofs << "  \"all12_quad_hits\": " << total_all12_quad_hits << ",\n";
        ofs << "  \"valid_25_count\": " << total_valid_25 << ",\n";
        ofs << "  \"valid_solutions\": [";
        for (size_t i = 0; i < valid_solutions_json.size(); ++i) {
            ofs << (i ? "," : "") << "\n    " << valid_solutions_json[i];
        }
        ofs << (valid_solutions_json.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"sample_collision_24_of_24\": [";
        for (size_t i = 0; i < collision_solutions_json.size(); ++i) {
            ofs << (i ? "," : "") << "\n    " << collision_solutions_json[i];
        }
        ofs << (collision_solutions_json.empty() ? "" : "\n  ") << "]\n";
        ofs << "}\n";
    }
    return 0;
}
