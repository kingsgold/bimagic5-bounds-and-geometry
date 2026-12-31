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
    int64_t N_MAX = 50000;
    if (argc >= 2) N_MAX = std::stoll(argv[1]);
    std::string out_json = "";
    if (argc >= 3) out_json = argv[2];

    auto t0 = std::chrono::steady_clock::now();

    // Precompute all (u, v) with 0 <= u <= v, u^2 + v^2 <= 4 * N_MAX
    int64_t M_MAX = 4 * N_MAX;
    std::vector<uint16_t> cnt(M_MAX + 1, 0);
    int32_t lim = (int32_t)std::sqrt((double)M_MAX) + 1;
    for (int32_t u = 0; u <= lim; ++u) {
        int64_t u2 = (int64_t)u * u;
        for (int32_t v = u; ; ++v) {
            int64_t s = u2 + (int64_t)v * v;
            if (s > M_MAX) break;
            if (cnt[s] < 65535) cnt[s]++;
        }
    }

    std::vector<std::vector<PairUV>> reps(M_MAX + 1);
    for (int64_t m = 0; m <= M_MAX; ++m) {
        if (cnt[m] > 0) reps[m].reserve(cnt[m]);
    }
    for (int32_t u = 0; u <= lim; ++u) {
        int64_t u2 = (int64_t)u * u;
        for (int32_t v = u; ; ++v) {
            int64_t s = u2 + (int64_t)v * v;
            if (s > M_MAX) break;
            reps[s].push_back({u, v});
        }
    }

    int64_t total_n_ge2 = 0;
    int64_t total_aeik = 0;
    int64_t total_all12 = 0;
    int64_t total_valid_25 = 0;
    std::vector<std::string> collision_json, valid_json;

    for (int64_t N = 1; N <= N_MAX; ++N) {
        // Count strictly positive distinct pairs 0 < u < v with u^2 + v^2 = N
        std::vector<PairUV> pos_pairs;
        for (const auto& p : reps[N]) {
            if (p.u > 0 && p.u < p.v) pos_pairs.push_back(p);
        }
        if ((int)pos_pairs.size() < 2) continue;
        total_n_ge2++;

        // Collect all valid (a, e, i, k) with a + k = e + i = s >= 0 (negation sym) and a^2+e^2+i^2+k^2 = 2N
        // Using u = a - k, v = e - i, u^2 + v^2 = 4N - 2*s^2, u == v == s (mod 2)
        // Note: swapping D0 <-> D1? Wait: hflip/transpose? Keep all distinct (a, e, i, k) with distinct |a|,|e|,|i|,|k| > 0!
        struct AEIK { int64_t a, e, i, k; };
        std::vector<AEIK> aeik_list;
        int64_t s_max = (int64_t)std::sqrt((double)(2 * N));
        for (int64_t s = 0; s <= s_max; ++s) {
            int64_t rem = 4 * N - 2 * s * s;
            if (rem < 0) break;
            int spar = (int)(s & 1);
            for (const auto& p : reps[rem]) {
                if ((p.u & 1) != spar || (p.v & 1) != spar) continue;
                // Signs and swap of (u, v):
                int64_t u_cands[2] = {p.u, -p.u};
                int nu = (p.u == 0) ? 1 : 2;
                int64_t v_cands[2] = {p.v, -p.v};
                int nv = (p.v == 0) ? 1 : 2;
                int nsw = (p.u == p.v) ? 1 : 2;
                for (int sw = 0; sw < nsw; ++sw) {
                    for (int ui = 0; ui < nu; ++ui) {
                        for (int vi = 0; vi < nv; ++vi) {
                            int64_t u = sw ? v_cands[vi] : u_cands[ui];
                            int64_t v = sw ? u_cands[ui] : v_cands[vi];
                            int64_t a = (s + u) / 2;
                            int64_t k = (s - u) / 2;
                            int64_t e = (s + v) / 2;
                            int64_t iv = (s - v) / 2;
                            if (a == 0 || e == 0 || iv == 0 || k == 0) continue;
                            // Wait: check if all 4 are distinct in grid (D0 = {a, -e, 0, k, -i}, D1 = {e, -a, 0, i, -k})
                            // Actually we allow collisions in all12_quad_hits tracking, skip only if 0? No, keep non-zero or even all!
                            aeik_list.push_back({a, e, iv, k});
                        }
                    }
                }
            }
        }
        if (aeik_list.empty()) continue;
        total_aeik += (int64_t)aeik_list.size();

        int np = (int)pos_pairs.size();
        for (int p_r2 = 0; p_r2 < np; ++p_r2) {
            for (int p_c2 = 0; p_c2 < np; ++p_c2) {
                if (p_r2 == p_c2) continue;
                for (int sw_r = 0; sw_r < 2; ++sw_r) {
                    int64_t af = sw_r ? pos_pairs[p_r2].v : pos_pairs[p_r2].u;
                    int64_t ag = sw_r ? pos_pairs[p_r2].u : pos_pairs[p_r2].v;
                    for (int sw_c = 0; sw_c < 2; ++sw_c) {
                        int64_t ac = sw_c ? pos_pairs[p_c2].v : pos_pairs[p_c2].u;
                        int64_t aj = sw_c ? pos_pairs[p_c2].u : pos_pairs[p_c2].v;

                        for (const auto& q : aeik_list) {
                            int64_t a = q.a, e = q.e, iv = q.i, k = q.k;
                            // 2 signs for c:
                            for (int sc : {1, -1}) {
                                int64_t c = sc * ac;
                                int64_t Sbd = -(a + c + e);
                                int64_t Qbd = 2 * N - (a * a + c * c + e * e);
                                int64_t diff2 = 2 * Qbd - Sbd * Sbd;
                                int64_t delta;
                                if (!is_perfect_square(diff2, delta)) continue;
                                if (((Sbd ^ delta) & 1) != 0) continue;

                                int64_t b_cands[2] = {(Sbd + delta) / 2, (Sbd - delta) / 2};
                                int nb = (delta == 0) ? 1 : 2;
                                for (int bi = 0; bi < nb; ++bi) {
                                    int64_t b = b_cands[bi];
                                    int64_t d = Sbd - b;
                                    // C0: a - d + f + h - k = 0 => f + h = d + k - a
                                    // C1: b - e + g + i - l = 0 => g - l = e - i - b
                                    // R3: h + i + j + k + l = 0 => h + l = -(i + j + k)
                                    for (int sf : {1, -1}) {
                                        int64_t f = sf * af;
                                        int64_t h = d + k - a - f;
                                        // Check Q(C0) = a^2 + d^2 + f^2 + h^2 + k^2 == 2N!
                                        if (a * a + d * d + f * f + h * h + k * k != 2 * N) continue;
                                        for (int sj : {1, -1}) {
                                            int64_t j = sj * aj;
                                            int64_t l = -(iv + j + k + h);
                                            if (h * h + iv * iv + j * j + k * k + l * l != 2 * N) continue;
                                            int64_t g_need = e - iv - b + l;
                                            if (std::abs(g_need) != ag) continue;
                                            int64_t g = g_need;
                                            if (b * b + e * e + g * g + iv * iv + l * l != 2 * N) continue;

                                            int64_t grid[5][5] = {
                                                {a, b, c, d, e},
                                                {-d, -e, -c, -a, -b},
                                                {f, g, 0, -f, -g},
                                                {h, iv, j, k, l},
                                                {-k, -l, -j, -h, -iv}
                                            };

                                            // Full verification of all 12 S1==0 and S2==2N
                                            int64_t S2 = 2 * N;
                                            bool ok = true;
                                            for (int r = 0; r < 5; ++r) {
                                                int64_t s1 = 0, s2 = 0;
                                                for (int col = 0; col < 5; ++col) { s1 += grid[r][col]; s2 += grid[r][col]*grid[r][col]; }
                                                if (s1 != 0 || s2 != S2) { ok = false; break; }
                                            }
                                            for (int col = 0; col < 5 && ok; ++col) {
                                                int64_t s1 = 0, s2 = 0;
                                                for (int r = 0; r < 5; ++r) { s1 += grid[r][col]; s2 += grid[r][col]*grid[r][col]; }
                                                if (s1 != 0 || s2 != S2) { ok = false; break; }
                                            }
                                            if (ok) {
                                                int64_t d01=0,d02=0,d11=0,d12=0;
                                                for (int x=0;x<5;++x) {
                                                    d01+=grid[x][x]; d02+=grid[x][x]*grid[x][x];
                                                    d11+=grid[x][4-x]; d12+=grid[x][4-x]*grid[x][4-x];
                                                }
                                                if (d01!=0||d02!=S2||d11!=0||d12!=S2) ok = false;
                                            }
                                            if (!ok) continue;

                                            total_all12++;
                                            bool dist = check_25_distinct(grid);
                                            std::ostringstream oss;
                                            oss << "{\"N\":" << N << ",\"S2\":" << S2 << ",\"distinct25\":" << (dist ? "true" : "false") << ",\"grid\":";
                                            print_grid_json(oss, grid);
                                            oss << "}";
                                            if (dist) {
                                                total_valid_25++;
                                                valid_json.push_back(oss.str());
                                                std::cout << "FOUND_VALID_25_INV5 N=" << N << " S2=" << S2 << "\n" << oss.str() << std::endl;
                                            } else if (collision_json.size() < 20) {
                                                collision_json.push_back(oss.str());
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
    std::cout << "INV5_DONE N_MAX=" << N_MAX << " elapsed=" << elapsed << "s\n";
    std::cout << "n_ge2=" << total_n_ge2 << " aeik_total=" << total_aeik
              << " all12_quad_hits=" << total_all12 << " valid_25=" << total_valid_25 << "\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n";
        ofs << "  \"N_max\": " << N_MAX << ",\n";
        ofs << "  \"S2_max\": " << 2 * N_MAX << ",\n";
        ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
        ofs << "  \"n_ge2_count\": " << total_n_ge2 << ",\n";
        ofs << "  \"all12_quad_hits\": " << total_all12 << ",\n";
        ofs << "  \"valid_25_count\": " << total_valid_25 << ",\n";
        ofs << "  \"valid_solutions\": [";
        for (size_t i = 0; i < valid_json.size(); ++i) ofs << (i ? "," : "") << "\n    " << valid_json[i];
        ofs << (valid_json.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"sample_collision_24_of_24\": [";
        for (size_t i = 0; i < collision_json.size(); ++i) ofs << (i ? "," : "") << "\n    " << collision_json[i];
        ofs << (collision_json.empty() ? "" : "\n  ") << "]\n";
        ofs << "}\n";
    }
    return 0;
}
