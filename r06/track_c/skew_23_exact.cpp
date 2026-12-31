// Round 6 Track C: V_skew 2D-Surface Type I 23/24 & 24/24 Enumerator
// Drops Q(D1) = 2N inside V_skew (skew-centrosymmetric dim-8 subspace).
// On any 3 circles R2, C2, D0 = 2N (requiring >= 3 representations N = u^2 + v^2),
// Q(R0) = Q(C1) and Q(R1) = Q(C0) reduce identically to:
//   x04^2 - x13^2 = x11^2 + x21^2 - x00^2 - x02^2 = C.
// Strictly single-threaded C++20.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

struct PairUV {
    int32_t u;
    int32_t v;
};

struct FastSqrt {
    uint64_t qr64_mask = 0;
    uint64_t qr63_mask = 0;
    uint64_t qr55_mask = 0;

    FastSqrt() {
        for (int r = 0; r < 64; ++r) qr64_mask |= (1ULL << ((r * r) & 63));
        for (int r = 0; r < 63; ++r) qr63_mask |= (1ULL << ((r * r) % 63));
        for (int r = 0; r < 55; ++r) qr55_mask |= (1ULL << ((r * r) % 55));
    }

    inline bool is_square(int64_t x, int64_t& root) const {
        if (x < 0) return false;
        if (!((qr64_mask >> (x & 63)) & 1ULL)) return false;
        if (!((qr63_mask >> (x % 63)) & 1ULL)) return false;
        if (!((qr55_mask >> (x % 55)) & 1ULL)) return false;
        int64_t r = (int64_t)std::sqrt((double)x);
        while ((r + 1) * (r + 1) <= x) ++r;
        while (r * r > x) --r;
        if (r * r == x) {
            root = r;
            return true;
        }
        return false;
    }

    static inline int64_t floor_sqrt(int64_t x) {
        if (x < 0) return -1;
        int64_t r = (int64_t)std::sqrt((double)x);
        while ((r + 1) * (r + 1) <= x) ++r;
        while (r * r > x) --r;
        return r;
    }
};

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

static std::string grid_json(const int64_t g[5][5]) {
    std::ostringstream oss;
    oss << "[";
    for (int r = 0; r < 5; ++r) {
        oss << (r ? ",[" : "[");
        for (int c = 0; c < 5; ++c) oss << (c ? "," : "") << g[r][c];
        oss << "]";
    }
    oss << "]";
    return oss.str();
}

// Verify all 12 S1=0 and R0..R4, C0..C4, D0 S2=2N; returns 24 if D1 also = 2N, 23 if D1 != 2N, else 0.
static int verify_skew_grid(const int64_t g[5][5], int64_t S2, int64_t& d1_s2_out) {
    for (int r = 0; r < 5; ++r) {
        int64_t s1 = 0, s2 = 0;
        for (int c = 0; c < 5; ++c) {
            s1 += g[r][c];
            s2 += g[r][c] * g[r][c];
        }
        if (s1 != 0 || s2 != S2) return 0;
    }
    for (int c = 0; c < 5; ++c) {
        int64_t s1 = 0, s2 = 0;
        for (int r = 0; r < 5; ++r) {
            s1 += g[r][c];
            s2 += g[r][c] * g[r][c];
        }
        if (s1 != 0 || s2 != S2) return 0;
    }
    int64_t d01 = 0, d02 = 0, d11 = 0, d12 = 0;
    for (int i = 0; i < 5; ++i) {
        d01 += g[i][i];
        d02 += g[i][i] * g[i][i];
        d11 += g[i][4 - i];
        d12 += g[i][4 - i] * g[i][4 - i];
    }
    if (d01 != 0 || d02 != S2 || d11 != 0) return 0;
    d1_s2_out = d12;
    return (d12 == S2) ? 24 : 23;
}

// Odd-only smallest prime factor table up to max_val (stores spf <= sqrt(max_val), 0 if prime > sqrt)
struct OddSpf {
    int64_t max_val = 0;
    std::vector<uint16_t> spf;

    void init(int64_t mv) {
        max_val = mv;
        size_t sz = (size_t)(mv / 2) + 2;
        spf.assign(sz, 0);
        int64_t lim = FastSqrt::floor_sqrt(mv) + 1;
        for (int64_t p = 3; p <= lim; p += 2) {
            if (spf[p >> 1] == 0) {
                for (int64_t m = p * p; m <= mv; m += 2 * p) {
                    if (spf[m >> 1] == 0) spf[m >> 1] = (uint16_t)p;
                }
            }
        }
    }

    inline void factor_odd(int64_t n, std::pair<int64_t, int> pf[16], int& nf) const {
        nf = 0;
        while (n > 1) {
            uint16_t p = (n <= max_val) ? spf[n >> 1] : 0;
            if (p == 0) {
                // If n > max_val (shouldn't happen), fallback shouldn't be hit
                pf[nf++] = {n, 1};
                break;
            }
            int e = 0;
            while (n % p == 0) {
                n /= p;
                ++e;
            }
            pf[nf++] = {p, e};
        }
    }
};

static bool run_self_test() {
    FastSqrt fsq;
    OddSpf ospf;
    const int64_t N_TEST = 100;
    ospf.init(2 * N_TEST + 10);

    using GridT = std::array<std::array<int64_t, 5>, 5>;
    std::set<std::pair<int64_t, GridT>> bf_set, alg_set;

    auto try_build = [&](int64_t N, int64_t x00, int64_t x11, int64_t x02, int64_t x12,
                         int64_t x20, int64_t x21, int64_t x04, int64_t x13,
                         std::set<std::pair<int64_t, GridT>>& out_set) {
        int64_t n01 = -(x00 + x02 + x04 + x11 + x21 - x13);
        int64_t n03 = -(x00 + x02 + x04 - x11 - x21 + x13);
        int64_t n10 = -(x11 + x12 + x13 + x00 + x20 - x04);
        int64_t n14 = -(x11 + x12 + x13 - x00 - x20 + x04);
        if ((n01 & 1) || (n03 & 1) || (n10 & 1) || (n14 & 1)) return;
        int64_t g[5][5] = {
            {x00, n01 >> 1, x02, n03 >> 1, x04},
            {n10 >> 1, x11, x12, x13, n14 >> 1},
            {x20, x21, 0, -x21, -x20},
            {-(n14 >> 1), -x13, -x12, -x11, -(n10 >> 1)},
            {-x04, -(n03 >> 1), -x02, -(n01 >> 1), -x00}
        };
        int64_t d1s2 = 0;
        if (verify_skew_grid(g, 2 * N, d1s2) > 0) {
            GridT gt;
            for (int r = 0; r < 5; ++r)
                for (int c = 0; c < 5; ++c) gt[r][c] = g[r][c];
            out_set.insert({N, gt});
        }
    };

    for (int64_t N = 1; N < N_TEST; ++N) {
        std::vector<std::pair<int64_t, int64_t>> pts, d0_pts;
        int64_t lim = FastSqrt::floor_sqrt(N);
        for (int64_t x = -lim; x <= lim; ++x) {
            int64_t y = 0;
            if (fsq.is_square(N - x * x, y)) {
                pts.push_back({x, y});
                if (x >= 0 && std::abs(x) <= y) d0_pts.push_back({x, y});
                if (y > 0) {
                    pts.push_back({x, -y});
                    if (x >= 0 && std::abs(x) <= y) d0_pts.push_back({x, -y});
                }
            }
        }
        int64_t lim2 = FastSqrt::floor_sqrt(2 * N) + 1;
        for (auto [x00, x11] : d0_pts) {
            for (auto [x02, x12] : pts) {
                for (auto [x20, x21] : pts) {
                    for (int64_t x04 = -lim2; x04 <= lim2; ++x04) {
                        for (int64_t x13 = -lim2; x13 <= lim2; ++x13) {
                            try_build(N, x00, x11, x02, x12, x20, x21, x04, x13, bf_set);
                        }
                    }

                    int64_t C = x11 * x11 + x21 * x21 - x00 * x00 - x02 * x02;
                    if (C == 0) {
                        int64_t U0 = x00 + x02, V0 = x11 + x21;
                        if (((U0 - V0) & 1) == 0) {
                            for (int sig : {1, -1}) {
                                int64_t B = U0 - sig * V0;
                                int64_t C0 = (2 * (x00 * x00 + x02 * x02) + U0 * U0 + V0 * V0 - 4 * N) / 2;
                                int64_t sd = 0;
                                if (fsq.is_square(B * B - 8 * C0, sd)) {
                                    for (int sg : {1, -1}) {
                                        if (sg == -1 && sd == 0) continue;
                                        int64_t num = -B + sg * sd;
                                        if (num % 4 == 0) {
                                            int64_t t = num / 4;
                                            try_build(N, x00, x11, x02, x12, x20, x21, t, sig * t, alg_set);
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        int64_t M = std::abs(C);
                        if ((M & 3) != 2) {
                            bool is_even = ((M & 1) == 0);
                            int64_t M_eff = is_even ? (M >> 2) : M;
                            std::pair<int64_t, int> pf[16];
                            int nf = 0;
                            int64_t tmp = M_eff;
                            int twos = 0;
                            while ((tmp & 1) == 0) { tmp >>= 1; ++twos; }
                            if (twos > 0) pf[nf++] = {2, twos};
                            std::pair<int64_t, int> opf[16];
                            int onf = 0;
                            ospf.factor_odd(tmp, opf, onf);
                            for (int q = 0; q < onf; ++q) pf[nf++] = opf[q];

                            int64_t sq_eff = FastSqrt::floor_sqrt(M_eff);
                            auto dfs = [&](auto& self, int idx, int64_t cur) -> void {
                                if (idx == nf) {
                                    int64_t d2 = M_eff / cur;
                                    int64_t big = is_even ? (d2 + cur) : ((d2 + cur) >> 1);
                                    int64_t sml = is_even ? (d2 - cur) : ((d2 - cur) >> 1);
                                    int64_t a_abs = (C > 0) ? big : sml;
                                    int64_t b_abs = (C > 0) ? sml : big;
                                    for (int s04 : {1, -1}) {
                                        if (s04 == -1 && a_abs == 0) continue;
                                        for (int s13 : {1, -1}) {
                                            if (s13 == -1 && b_abs == 0) continue;
                                            try_build(N, x00, x11, x02, x12, x20, x21, s04 * a_abs, s13 * b_abs, alg_set);
                                        }
                                    }
                                    return;
                                }
                                int64_t p = pf[idx].first;
                                int e = pf[idx].second;
                                int64_t mul = 1;
                                for (int k = 0; k <= e; ++k) {
                                    if (cur * mul > sq_eff) break;
                                    self(self, idx + 1, cur * mul);
                                    mul *= p;
                                }
                            };
                            dfs(dfs, 0, 1);
                        }
                    }
                }
            }
        }
    }

    std::cout << "SELF_TEST V_skew brute-force vs algebraic (N<100, repeats allowed): bf="
              << bf_set.size() << " alg=" << alg_set.size() << "\n";
    if (bf_set != alg_set || bf_set.empty()) {
        std::cout << "SELF_TEST_FAIL\n";
        return false;
    }
    std::cout << "SELF_TEST_PASS\n";
    return true;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test() ? 0 : 1;
    }

    int64_t N_MAX = 10000000;
    if (argc >= 2) N_MAX = std::stoll(argv[1]);
    std::string out_json = "";
    if (argc >= 3) out_json = argv[2];

    auto t0 = std::chrono::steady_clock::now();

    FastSqrt fsq;
    OddSpf ospf;
    ospf.init(2 * N_MAX + 16);

    const int64_t BLOCK = 2000000;
    int64_t total_n_ge3 = 0;
    int64_t total_triples = 0;
    int64_t total_mod4_skip = 0;
    int64_t total_c0_cases = 0;
    int64_t total_div_cands = 0;
    int64_t total_r0_hits = 0;
    int64_t total_all11_quad_hits = 0;
    int64_t total_23_valid_25 = 0;
    int64_t total_24_valid_25 = 0;

    std::vector<std::string> hits_23_json;
    std::vector<std::string> hits_24_json;
    std::vector<std::string> collision_samples_json;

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
            if (cnt[i] >= 3) {
                n_to_idx[i] = (int32_t)cand_N.size();
                cand_N.push_back(L + i);
            } else {
                n_to_idx[i] = -1;
            }
        }
        if (cand_N.empty()) continue;
        total_n_ge3 += (int64_t)cand_N.size();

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
            if (k < 3) continue;
            int64_t S2 = 2 * N;

            // Symmetry breaking (order 8):
            // - p0 in 0..k-1: x00 = +u_{p0}, |x11| = v_{p0} (negation + ring-swap)
            // - p1 < p2 in 0..k-1 \ {p0}: (C2, R2) (transpose)
            for (int p0 = 0; p0 < k; ++p0) {
                int64_t x00 = P[p0].u;
                int64_t ax11 = P[p0].v;
                int64_t x00_2 = x00 * x00;
                int64_t ax11_2 = ax11 * ax11;

                for (int p1 = 0; p1 < k; ++p1) {
                    if (p1 == p0) continue;
                    for (int p2 = p1 + 1; p2 < k; ++p2) {
                        if (p2 == p0) continue;
                        for (int sw1 = 0; sw1 < 2; ++sw1) {
                            int64_t ax02 = sw1 ? P[p1].v : P[p1].u;
                            int64_t ax12 = sw1 ? P[p1].u : P[p1].v;
                            int64_t ax02_2 = ax02 * ax02;
                            int64_t ax12_2 = ax12 * ax12;

                            int64_t rem_a = S2 - x00_2 - ax02_2;
                            int64_t rem_b = S2 - ax11_2 - ax12_2;
                            int64_t a_max = FastSqrt::floor_sqrt(rem_a);
                            int64_t b_max = FastSqrt::floor_sqrt(rem_b);

                            for (int sw2 = 0; sw2 < 2; ++sw2) {
                                int64_t ax20 = sw2 ? P[p2].v : P[p2].u;
                                int64_t ax21 = sw2 ? P[p2].u : P[p2].v;
                                int64_t ax21_2 = ax21 * ax21;

                                total_triples++;
                                int64_t C = ax11_2 + ax21_2 - x00_2 - ax02_2;

                                auto test_abs_pair = [&](int64_t a04, int64_t a13, bool distinct_ok) {
                                    int64_t target_r0_base = 4 * N - 2 * (x00_2 + ax02_2 + a04 * a04);
                                    int64_t target_r1_base = 4 * N - 2 * (ax11_2 + ax12_2 + a13 * a13);

                                    for (int s02 : {1, -1}) {
                                        int64_t x02 = s02 * ax02;
                                        for (int s04 : {1, -1}) {
                                            if (s04 == -1 && a04 == 0) continue;
                                            int64_t x04 = s04 * a04;
                                            int64_t A = -(x00 + x02 + x04);
                                            int64_t B2 = target_r0_base - A * A;
                                            int64_t B_abs = 0;
                                            if (!fsq.is_square(B2, B_abs)) continue;

                                            for (int s11 : {1, -1}) {
                                                int64_t x11 = s11 * ax11;
                                                for (int s21 : {1, -1}) {
                                                    int64_t x21 = s21 * ax21;
                                                    for (int s13 : {1, -1}) {
                                                        if (s13 == -1 && a13 == 0) continue;
                                                        int64_t x13 = s13 * a13;
                                                        int64_t B = -(x11 + x21 - x13);
                                                        if (std::abs(B) != B_abs) continue;
                                                        if (((A ^ B) & 1) != 0) continue;
                                                        total_r0_hits++;

                                                        int64_t x01 = (A + B) >> 1;
                                                        int64_t x03 = (A - B) >> 1;

                                                        for (int s12 : {1, -1}) {
                                                            int64_t x12 = s12 * ax12;
                                                            int64_t C_r1 = -(x11 + x12 + x13);
                                                            int64_t D2_need = target_r1_base - C_r1 * C_r1;
                                                            if (D2_need < 0) continue;
                                                            for (int s20 : {1, -1}) {
                                                                int64_t x20 = s20 * ax20;
                                                                int64_t D_r1 = -(x00 + x20 - x04);
                                                                if (D_r1 * D_r1 != D2_need) continue;
                                                                if (((C_r1 ^ D_r1) & 1) != 0) continue;

                                                                int64_t x10 = (C_r1 + D_r1) >> 1;
                                                                int64_t x14 = (C_r1 - D_r1) >> 1;

                                                                int64_t g[5][5] = {};
                                                                g[0][0] = x00; g[0][1] = x01; g[0][2] = x02; g[0][3] = x03; g[0][4] = x04;
                                                                g[1][0] = x10; g[1][1] = x11; g[1][2] = x12; g[1][3] = x13; g[1][4] = x14;
                                                                g[2][0] = x20; g[2][1] = x21; g[2][2] = 0;   g[2][3] = -x21; g[2][4] = -x20;
                                                                for (int r = 3; r < 5; ++r)
                                                                    for (int c = 0; c < 5; ++c)
                                                                        g[r][c] = -g[4 - r][4 - c];

                                                                int64_t d1s2 = 0;
                                                                int score = verify_skew_grid(g, S2, d1s2);
                                                                if (score == 0) continue;

                                                                total_all11_quad_hits++;
                                                                bool dist = distinct_ok && check_25_distinct(g);
                                                                std::ostringstream oss;
                                                                oss << "{\"N\":" << N << ",\"S2\":" << S2
                                                                    << ",\"score\":" << score
                                                                    << ",\"d1_s2\":" << d1s2
                                                                    << ",\"distinct25\":" << (dist ? "true" : "false")
                                                                    << ",\"grid\":" << grid_json(g) << "}";
                                                                if (dist) {
                                                                    if (score == 24) {
                                                                        total_24_valid_25++;
                                                                        hits_24_json.push_back(oss.str());
                                                                        std::cout << "FOUND_24_24_SKEW N=" << N << " S2=" << S2 << " " << oss.str() << std::endl;
                                                                    } else {
                                                                        total_23_valid_25++;
                                                                        hits_23_json.push_back(oss.str());
                                                                        std::cout << "FOUND_23_24_SKEW N=" << N << " S2=" << S2 << " " << oss.str() << std::endl;
                                                                    }
                                                                } else if (collision_samples_json.size() < 20) {
                                                                    collision_samples_json.push_back(oss.str());
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                };

                                if (C == 0) {
                                    total_c0_cases++;
                                    // |x04| = |x13| = t (always collides in 25-distinct, but check for all11_quad_hits!)
                                    for (int s02 : {1, -1}) {
                                        int64_t x02 = s02 * ax02;
                                        int64_t U0 = x00 + x02;
                                        for (int s11 : {1, -1}) {
                                            int64_t x11 = s11 * ax11;
                                            for (int s21 : {1, -1}) {
                                                int64_t x21 = s21 * ax21;
                                                int64_t V0 = x11 + x21;
                                                if (((U0 - V0) & 1) != 0) continue;
                                                int64_t C0 = (2 * (x00_2 + ax02_2) + U0 * U0 + V0 * V0 - 4 * N) / 2;
                                                for (int sig : {1, -1}) {
                                                    int64_t B = U0 - sig * V0;
                                                    int64_t sd = 0;
                                                    if (!fsq.is_square(B * B - 8 * C0, sd)) continue;
                                                    for (int sg : {1, -1}) {
                                                        if (sg == -1 && sd == 0) continue;
                                                        int64_t num = -B + sg * sd;
                                                        if (num % 4 != 0) continue;
                                                        int64_t t = num / 4;
                                                        int64_t x04 = t, x13 = sig * t;
                                                        int64_t A = -(U0 + x04);
                                                        int64_t Bv = -(V0 - x13);
                                                        if (((A ^ Bv) & 1) != 0) continue;
                                                        int64_t x01 = (A + Bv) >> 1;
                                                        int64_t x03 = (A - Bv) >> 1;
                                                        int64_t target_r1 = 4 * N - 2 * (ax11_2 + ax12_2 + x13 * x13);
                                                        for (int s12 : {1, -1}) {
                                                            int64_t x12 = s12 * ax12;
                                                            int64_t Cr1 = -(x11 + x12 + x13);
                                                            int64_t D2_need = target_r1 - Cr1 * Cr1;
                                                            if (D2_need < 0) continue;
                                                            for (int s20 : {1, -1}) {
                                                                int64_t x20 = s20 * ax20;
                                                                int64_t Dr1 = -(x00 + x20 - x04);
                                                                if (Dr1 * Dr1 != D2_need) continue;
                                                                if (((Cr1 ^ Dr1) & 1) != 0) continue;
                                                                int64_t x10 = (Cr1 + Dr1) >> 1;
                                                                int64_t x14 = (Cr1 - Dr1) >> 1;
                                                                int64_t g[5][5] = {};
                                                                g[0][0] = x00; g[0][1] = x01; g[0][2] = x02; g[0][3] = x03; g[0][4] = x04;
                                                                g[1][0] = x10; g[1][1] = x11; g[1][2] = x12; g[1][3] = x13; g[1][4] = x14;
                                                                g[2][0] = x20; g[2][1] = x21; g[2][2] = 0;   g[2][3] = -x21; g[2][4] = -x20;
                                                                for (int r = 3; r < 5; ++r)
                                                                    for (int c = 0; c < 5; ++c)
                                                                        g[r][c] = -g[4 - r][4 - c];
                                                                int64_t d1s2 = 0;
                                                                int score = verify_skew_grid(g, S2, d1s2);
                                                                if (score > 0) {
                                                                    total_all11_quad_hits++;
                                                                    if (collision_samples_json.size() < 20) {
                                                                        std::ostringstream oss;
                                                                        oss << "{\"N\":" << N << ",\"S2\":" << S2
                                                                            << ",\"score\":" << score
                                                                            << ",\"d1_s2\":" << d1s2
                                                                            << ",\"distinct25\":false,\"C0\":true,\"grid\":" << grid_json(g) << "}";
                                                                        collision_samples_json.push_back(oss.str());
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    continue;
                                }

                                int64_t M = std::abs(C);
                                if ((M & 3) == 2) {
                                    total_mod4_skip++;
                                    continue;
                                }
                                if (C > 0 && a_max * a_max < M) continue;
                                if (C < 0 && b_max * b_max < M) continue;

                                bool is_even = ((M & 1) == 0);
                                int64_t M_eff = is_even ? (M >> 2) : M;

                                // Divisor bounds:
                                // d1_eff * d2_eff = M_eff, 1 <= d1_eff < d2_eff (since a04 != b13 for 25-distinct)
                                // Also big <= big_max, sml <= sml_max, so d2_eff <= (is_even ? (a_max + b_max)/2 : a_max + b_max)
                                int64_t sum_max = is_even ? ((a_max + b_max) >> 1) : (a_max + b_max);
                                if (sum_max <= 0) continue;
                                int64_t d1_min = (M_eff + sum_max - 1) / sum_max;
                                int64_t sq_eff = FastSqrt::floor_sqrt(M_eff);
                                if (d1_min > sq_eff) continue;

                                std::pair<int64_t, int> pf[16];
                                int nf = 0;
                                int64_t tmp = M_eff;
                                int twos = 0;
                                while ((tmp & 1) == 0) { tmp >>= 1; ++twos; }
                                if (twos > 0) pf[nf++] = {2, twos};
                                std::pair<int64_t, int> opf[16];
                                int onf = 0;
                                ospf.factor_odd(tmp, opf, onf);
                                for (int q = 0; q < onf; ++q) pf[nf++] = opf[q];

                                // Enumerate all d1_eff <= sq_eff with d1_eff >= d1_min
                                int64_t divs[1024];
                                int ndivs = 1;
                                divs[0] = 1;
                                for (int fi = 0; fi < nf; ++fi) {
                                    int64_t p = pf[fi].first;
                                    int e = pf[fi].second;
                                    int cur_n = ndivs;
                                    int64_t pmul = p;
                                    for (int kpow = 1; kpow <= e; ++kpow) {
                                        for (int di = 0; di < cur_n; ++di) {
                                            int64_t val = divs[di] * pmul;
                                            if (val <= sq_eff && ndivs < 1024) {
                                                divs[ndivs++] = val;
                                            }
                                        }
                                        if (pmul > sq_eff / p) break;
                                        pmul *= p;
                                    }
                                }

                                for (int di = 0; di < ndivs; ++di) {
                                    int64_t d1 = divs[di];
                                    if (d1 < d1_min) continue;
                                    int64_t d2 = M_eff / d1;
                                    if (d1 == d2) continue; // a04 == 0 or b13 == 0 collides with g[2][2]==0
                                    int64_t big = is_even ? (d2 + d1) : ((d2 + d1) >> 1);
                                    int64_t sml = is_even ? (d2 - d1) : ((d2 - d1) >> 1);
                                    int64_t a04 = (C > 0) ? big : sml;
                                    int64_t a13 = (C > 0) ? sml : big;
                                    if (a04 > a_max || a13 > b_max) continue;
                                    total_div_cands++;

                                    bool distinct_ok = (a04 != 0 && a13 != 0 && a04 != a13 &&
                                        a04 != x00 && a04 != ax11 && a04 != ax02 && a04 != ax12 && a04 != ax20 && a04 != ax21 &&
                                        a13 != x00 && a13 != ax11 && a13 != ax02 && a13 != ax12 && a13 != ax20 && a13 != ax21);
                                    if (!distinct_ok) continue;

                                    test_abs_pair(a04, a13, true);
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

    std::cout << "SKEW_23_DONE N_MAX=" << N_MAX << " elapsed=" << elapsed << "s\n";
    std::cout << "n_ge3=" << total_n_ge3
              << " triples=" << total_triples
              << " mod4_skip=" << total_mod4_skip
              << " c0_cases=" << total_c0_cases
              << " div_cands=" << total_div_cands
              << " r0_hits=" << total_r0_hits
              << " all11_quad_hits=" << total_all11_quad_hits
              << " valid_23=" << total_23_valid_25
              << " valid_24=" << total_24_valid_25 << "\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n";
        ofs << "  \"subspace\": \"V_skew\",\n";
        ofs << "  \"N_max\": " << N_MAX << ",\n";
        ofs << "  \"S2_max\": " << 2 * N_MAX << ",\n";
        ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
        ofs << "  \"n_ge3_count\": " << total_n_ge3 << ",\n";
        ofs << "  \"triples_checked\": " << total_triples << ",\n";
        ofs << "  \"mod4_skip\": " << total_mod4_skip << ",\n";
        ofs << "  \"c0_cases\": " << total_c0_cases << ",\n";
        ofs << "  \"div_cands\": " << total_div_cands << ",\n";
        ofs << "  \"r0_hits\": " << total_r0_hits << ",\n";
        ofs << "  \"all11_quad_hits\": " << total_all11_quad_hits << ",\n";
        ofs << "  \"valid_23_count\": " << total_23_valid_25 << ",\n";
        ofs << "  \"valid_24_count\": " << total_24_valid_25 << ",\n";
        ofs << "  \"hits_24\": [";
        for (size_t i = 0; i < hits_24_json.size(); ++i) ofs << (i ? "," : "") << "\n    " << hits_24_json[i];
        ofs << (hits_24_json.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"hits_23\": [";
        for (size_t i = 0; i < hits_23_json.size(); ++i) ofs << (i ? "," : "") << "\n    " << hits_23_json[i];
        ofs << (hits_23_json.empty() ? "" : "\n  ") << "],\n";
        ofs << "  \"collision_samples\": [";
        for (size_t i = 0; i < collision_samples_json.size(); ++i) ofs << (i ? "," : "") << "\n    " << collision_samples_json[i];
        ofs << (collision_samples_json.empty() ? "" : "\n  ") << "]\n";
        ofs << "}\n";
    }
    return 0;
}
