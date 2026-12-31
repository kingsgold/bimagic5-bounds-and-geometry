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

    const int64_t BLOCK = 1000000;
    int64_t total_n_ge4 = 0;
    int64_t total_configs = 0;
    int64_t total_r0_hits = 0;
    int64_t total_all12_quad_hits = 0;
    int64_t total_valid_25 = 0;

    std::vector<std::string> collision_solutions_json;
    std::vector<std::string> valid_solutions_json;

    std::vector<uint8_t> cnt(BLOCK, 0);
    std::vector<int32_t> n_to_idx(BLOCK, -1);

    for (int64_t L = 1; L <= N_MAX; L += BLOCK) {
        int64_t R = std::min(N_MAX + 1, L + BLOCK);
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
                if (idx >= 0) reps[idx].push_back({u, v});
            }
        }

        for (size_t ci = 0; ci < cand_N.size(); ++ci) {
            int64_t N = cand_N[ci];
            const auto& P = reps[ci];
            int k = (int)P.size();
            if (k < 4) continue;

            // Symmetry breaking:
            // p0 < p1 (D0 < D1), p2 < p3 (C2 < R2), a = +u_{p0} (centrosym + neg)
            for (int p0 = 0; p0 < k; ++p0) {
                int64_t a = P[p0].u;
                int64_t ak = P[p0].v;
                for (int p1 = p0 + 1; p1 < k; ++p1) {
                    for (int sw1 = 0; sw1 < 2; ++sw1) {
                        int64_t ae = sw1 ? P[p1].v : P[p1].u;
                        int64_t ah = sw1 ? P[p1].u : P[p1].v;
                        for (int p2 = 0; p2 < k; ++p2) {
                            if (p2 == p0 || p2 == p1) continue;
                            for (int p3 = p2 + 1; p3 < k; ++p3) {
                                if (p3 == p0 || p3 == p1) continue;
                                for (int sw2 = 0; sw2 < 2; ++sw2) {
                                    int64_t ac = sw2 ? P[p2].v : P[p2].u;
                                    int64_t aj = sw2 ? P[p2].u : P[p2].v;
                                    for (int sw3 = 0; sw3 < 2; ++sw3) {
                                        int64_t af = sw3 ? P[p3].v : P[p3].u;
                                        int64_t ag = sw3 ? P[p3].u : P[p3].v;

                                        // Parity check: c + f - g + j == 0 (mod 2)
                                        if (((ac + af + ag + aj) & 1) != 0) continue;
                                        total_configs++;

                                        // 4 signs for (c, e) -> check Q(R0) == 2N
                                        for (int sc : {1, -1}) {
                                            int64_t c = sc * ac;
                                            for (int se : {1, -1}) {
                                                int64_t e = se * ae;
                                                int64_t Sbd = -(a + c + e);
                                                int64_t Qbd = 2 * N - (a * a + c * c + e * e);
                                                int64_t diff2 = 2 * Qbd - Sbd * Sbd;
                                                int64_t delta;
                                                if (!is_perfect_square(diff2, delta)) continue;
                                                if (((Sbd ^ delta) & 1) != 0) continue;

                                                total_r0_hits++;
                                                int64_t b_cand[2] = {(Sbd + delta) / 2, (Sbd - delta) / 2};
                                                int n_bd = (delta == 0) ? 1 : 2;
                                                for (int bi = 0; bi < n_bd; ++bi) {
                                                    int64_t b = b_cand[bi];
                                                    int64_t d = Sbd - b;
                                                    for (int sh : {1, -1}) {
                                                        int64_t h = sh * ah;
                                                        int64_t i2 = 2 * N - a * a - af * af - h * h - b * b;
                                                        int64_t I_abs;
                                                        if (!is_perfect_square(i2, I_abs)) continue;
                                                        int64_t i_cand[2] = {I_abs, -I_abs};
                                                        int ni = (I_abs == 0) ? 1 : 2;
                                                        for (int ii = 0; ii < ni; ++ii) {
                                                            int64_t iv = i_cand[ii];
                                                            int64_t l2 = 2 * N - h * h - aj * aj - ak * ak - iv * iv;
                                                            int64_t L_abs;
                                                            if (!is_perfect_square(l2, L_abs)) continue;
                                                            int64_t l_cand[2] = {L_abs, -L_abs};
                                                            int nl = (L_abs == 0) ? 1 : 2;
                                                            for (int li = 0; li < nl; ++li) {
                                                                int64_t l = l_cand[li];
                                                                // Check remaining 4 signs (f, g, j, k) against:
                                                                // C0: a - b + f + h - iv == 0 -> f = b + iv - a - h
                                                                // C3: d - e + g + k - l == 0 -> g + k = e + l - d
                                                                // R3: h + iv + j + k + l == 0 -> j + k = -(h + iv + l)
                                                                int64_t f_need = b + iv - a - h;
                                                                if (std::abs(f_need) != af) continue;
                                                                int64_t f = f_need;
                                                                for (int sk : {1, -1}) {
                                                                    int64_t k_val = sk * ak;
                                                                    int64_t g_need = e + l - d - k_val;
                                                                    int64_t j_need = -(h + iv + l + k_val);
                                                                    if (std::abs(g_need) != ag || std::abs(j_need) != aj) continue;
                                                                    int64_t g_val = g_need;
                                                                    int64_t j_val = j_need;

                                                                    int64_t grid[5][5] = {
                                                                        {a, b, c, d, e},
                                                                        {-b, -a, -c, -e, -d},
                                                                        {f, -f, 0, g_val, -g_val},
                                                                        {h, iv, j_val, k_val, l},
                                                                        {-iv, -h, -j_val, -l, -k_val}
                                                                    };

                                                                    int64_t S2 = 2 * N;
                                                                    bool ok_sums = true;
                                                                    for (int r = 0; r < 5; ++r) {
                                                                        int64_t s1 = 0, s2 = 0;
                                                                        for (int col = 0; col < 5; ++col) {
                                                                            s1 += grid[r][col];
                                                                            s2 += grid[r][col] * grid[r][col];
                                                                        }
                                                                        if (s1 != 0 || s2 != S2) { ok_sums = false; break; }
                                                                    }
                                                                    for (int col = 0; col < 5 && ok_sums; ++col) {
                                                                        int64_t s1 = 0, s2 = 0;
                                                                        for (int r = 0; r < 5; ++r) {
                                                                            s1 += grid[r][col];
                                                                            s2 += grid[r][col] * grid[r][col];
                                                                        }
                                                                        if (s1 != 0 || s2 != S2) { ok_sums = false; break; }
                                                                    }
                                                                    if (ok_sums) {
                                                                        int64_t d01=0, d02=0, d11=0, d12=0;
                                                                        for (int x = 0; x < 5; ++x) {
                                                                            d01 += grid[x][x]; d02 += grid[x][x]*grid[x][x];
                                                                            d11 += grid[x][4-x]; d12 += grid[x][4-x]*grid[x][4-x];
                                                                        }
                                                                        if (d01!=0||d02!=S2||d11!=0||d12!=S2) ok_sums = false;
                                                                    }
                                                                    if (!ok_sums) continue;

                                                                    total_all12_quad_hits++;
                                                                    bool dist = check_25_distinct(grid);
                                                                    std::ostringstream oss;
                                                                    oss << "{\"N\":" << N << ",\"S2\":" << S2 << ",\"distinct25\":" << (dist ? "true" : "false") << ",\"grid\":";
                                                                    print_grid_json(oss, grid);
                                                                    oss << "}";
                                                                    if (dist) {
                                                                        total_valid_25++;
                                                                        valid_solutions_json.push_back(oss.str());
                                                                        std::cout << "FOUND_VALID_25_INV4 N=" << N << " S2=" << S2 << "\n";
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
                            }
                        }
                    }
                }
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "INV4_DONE N_MAX=" << N_MAX << " elapsed=" << elapsed << "s\n";
    std::cout << "n_ge4=" << total_n_ge4 << " configs=" << total_configs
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
        ofs << "  \"configs\": " << total_configs << ",\n";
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
