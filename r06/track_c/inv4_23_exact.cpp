// Round 6 Track C: inv_4_minus 2D-Surface Type I 23/24 & 24/24 Enumerator
// Drops Q(D1) = 2N inside inv_4_minus (dim-8 subspace).
// On any 3 circles D0, C2, R2 = 2N (requiring >= 3 representations N = u^2 + v^2),
// Q(R0) = Q(C0) is linear in (e, h) and Q(R0) = Q(C3) is hyperbolic X*Y = C1:
//   Ax * X + Ay * Y + R0 = 0,   X * Y = C1
// where X = 2e - g + c - k + a, Y = 2h + f + j + k + a.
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
#include <vector>

using i128 = __int128_t;
using u64 = uint64_t;

struct PairUV {
    int32_t u;
    int32_t v;
};

struct FastSqrt128 {
    u64 qr64_mask = 0;
    u64 qr63_mask = 0;
    u64 qr55_mask = 0;

    FastSqrt128() {
        for (int r = 0; r < 64; ++r) qr64_mask |= (1ULL << ((r * r) & 63));
        for (int r = 0; r < 63; ++r) qr63_mask |= (1ULL << ((r * r) % 63));
        for (int r = 0; r < 55; ++r) qr55_mask |= (1ULL << ((r * r) % 55));
    }

    inline bool is_square64(int64_t x, int64_t& root) const {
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

    inline bool is_square128(i128 x, i128& root) const {
        if (x < 0) return false;
        u64 lo = (u64)x;
        if (!((qr64_mask >> (lo & 63)) & 1ULL)) return false;
        if (!((qr63_mask >> (int)(x % 63)) & 1ULL)) return false;
        if (!((qr55_mask >> (int)(x % 55)) & 1ULL)) return false;
        // double has 53 bits; Newton step makes it exact up to 126 bits
        double dx = (double)x;
        i128 r = (i128)std::sqrt(dx);
        if (r > 0) {
            r = (r + x / r) >> 1;
            r = (r + x / r) >> 1;
        }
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
static int verify_inv4_grid(const int64_t g[5][5], int64_t S2, int64_t& d1_s2_out) {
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

template <typename Callback>
static void solve_eh_for_tuple(
    int64_t N, int64_t a, int64_t k, int64_t c, int64_t j, int64_t f, int64_t g,
    const FastSqrt128& fsq, Callback&& on_eh
) {
    // By circle parity c^2+j^2 = f^2+g^2 = N => c+j+f+g is always even.
    if (((c + j + f + g) & 1) != 0) return;

    int64_t ax2 = (g - f + j - c + 2 * k - 2 * a) >> 1;
    int64_t ay2 = (g + f + j + c + 2 * k + 2 * a) >> 1;
    int64_t r02 = (-4 * f * f + 4 * c * c + 2 * k * (g - j) - 2 * a * (f - c)) >> 1;
    int64_t C1 = -2 * N + f * f + c * c + 2 * a * a;

    auto try_xy = [&](int64_t X, int64_t Y) {
        int64_t num_e = X + g - c + k - a;
        int64_t num_h = Y - f - j - k - a;
        if ((num_e & 1) || (num_h & 1)) return;
        on_eh(num_e >> 1, num_h >> 1);
    };

    auto solve_e_given_h = [&](int64_t hv) {
        int64_t B = -2 * hv - g - f - j + c - 2 * k;
        int64_t C0 = 2 * hv * hv + (2 * g + 2 * f + 2 * j + 4 * k + 2 * a) * hv + N
                   + f * g + j * g + j * f + c * c + 2 * k * g + 2 * k * f + 2 * k * j
                   + a * g + a * f + a * j + a * c + 2 * a * k;
        int64_t sd = 0;
        if (!fsq.is_square64(B * B - 8 * C0, sd)) return;
        for (int sg : {1, -1}) {
            if (sg == -1 && sd == 0) continue;
            int64_t num = -B + sg * sd;
            if (num % 4 == 0) on_eh(num / 4, hv);
        }
    };

    auto solve_h_given_e = [&](int64_t ev) {
        int64_t B = -2 * ev + 2 * g + 2 * f + 2 * j + 4 * k + 2 * a;
        int64_t C0 = 2 * ev * ev + (-g - f - j + c - 2 * k) * ev + N
                   + f * g + j * g + j * f + c * c + 2 * k * g + 2 * k * f + 2 * k * j
                   + a * g + a * f + a * j + a * c + 2 * a * k;
        int64_t sd = 0;
        if (!fsq.is_square64(B * B - 8 * C0, sd)) return;
        for (int sg : {1, -1}) {
            if (sg == -1 && sd == 0) continue;
            int64_t num = -B + sg * sd;
            if (num % 4 == 0) on_eh(ev, num / 4);
        }
    };

    if (ax2 != 0 && ay2 != 0) {
        i128 disc = (i128)r02 * r02 - (i128)4 * ax2 * ay2 * C1;
        i128 sd = 0;
        if (!fsq.is_square128(disc, sd)) return;
        for (int sg : {1, -1}) {
            if (sg == -1 && sd == 0) continue;
            i128 numU = -(i128)r02 + sg * sd;
            if ((numU & 1) != 0) continue;
            i128 U = numU >> 1;
            i128 V = -(i128)r02 - U;
            if (U % ax2 == 0 && V % ay2 == 0) {
                try_xy((int64_t)(U / ax2), (int64_t)(V / ay2));
            }
        }
    } else if (ax2 == 0 && ay2 != 0) {
        if (r02 % ay2 != 0) return;
        int64_t Y = -r02 / ay2;
        if (Y != 0) {
            if (C1 % Y == 0) try_xy(C1 / Y, Y);
        } else if (C1 == 0) {
            int64_t num_h = -f - j - k - a;
            if ((num_h & 1) == 0) solve_e_given_h(num_h >> 1);
        }
    } else if (ay2 == 0 && ax2 != 0) {
        if (r02 % ax2 != 0) return;
        int64_t X = -r02 / ax2;
        if (X != 0) {
            if (C1 % X == 0) try_xy(X, C1 / X);
        } else if (C1 == 0) {
            int64_t num_e = g - c + k - a;
            if ((num_e & 1) == 0) solve_h_given_e(num_e >> 1);
        }
    } else {
        if (r02 != 0) return;
        if (C1 != 0) {
            int64_t M = std::abs(C1);
            int64_t sqM = FastSqrt128::floor_sqrt(M);
            for (int64_t d1 = 1; d1 <= sqM; ++d1) {
                if (M % d1 == 0) {
                    int64_t d2 = M / d1;
                    try_xy(d1, C1 / d1);
                    try_xy(-d1, -C1 / d1);
                    if (d1 != d2) {
                        try_xy(d2, C1 / d2);
                        try_xy(-d2, -C1 / d2);
                    }
                }
            }
        } else {
            int64_t num_e = g - c + k - a;
            if ((num_e & 1) == 0) solve_h_given_e(num_e >> 1);
            int64_t num_h = -f - j - k - a;
            if ((num_h & 1) == 0) solve_e_given_h(num_h >> 1);
        }
    }
}

static bool run_self_test() {
    FastSqrt128 fsq;
    const int64_t N_TEST = 100;
    using GridT = std::array<std::array<int64_t, 5>, 5>;
    std::set<std::pair<int64_t, GridT>> bf_set, alg_set;

    auto try_build = [&](int64_t N, int64_t a, int64_t k, int64_t c, int64_t j,
                         int64_t f, int64_t g, int64_t e, int64_t h,
                         std::set<std::pair<int64_t, GridT>>& out_set) {
        if (((c + j + f + g) & 1) != 0) return;
        int64_t b = k + h - e + ((-c + j + f + g) >> 1);
        int64_t d = -a - k - h + ((-c - j - f - g) >> 1);
        int64_t iv = a - k + e + ((c - j + f - g) >> 1);
        int64_t l = -a - e - h + ((-c - j - f + g) >> 1);
        int64_t gr[5][5] = {
            {a, b, c, d, e},
            {-b, -a, -c, -e, -d},
            {f, -f, 0, g, -g},
            {h, iv, j, k, l},
            {-iv, -h, -j, -l, -k}
        };
        int64_t d1s2 = 0;
        if (verify_inv4_grid(gr, 2 * N, d1s2) > 0) {
            GridT gt;
            for (int r = 0; r < 5; ++r)
                for (int col = 0; col < 5; ++col) gt[r][col] = gr[r][col];
            out_set.insert({N, gt});
        }
    };

    for (int64_t N = 1; N < N_TEST; ++N) {
        std::vector<std::pair<int64_t, int64_t>> pts, d0_pts;
        int64_t lim = FastSqrt128::floor_sqrt(N);
        for (int64_t x = -lim; x <= lim; ++x) {
            int64_t y = 0;
            if (fsq.is_square64(N - x * x, y)) {
                pts.push_back({x, y});
                if (x >= 0 && std::abs(x) <= y) d0_pts.push_back({x, y});
                if (y > 0) {
                    pts.push_back({x, -y});
                    if (x >= 0 && std::abs(x) <= y) d0_pts.push_back({x, -y});
                }
            }
        }
        int64_t lim2 = FastSqrt128::floor_sqrt(2 * N) + 1;
        for (auto [a, k] : d0_pts) {
            for (auto [c, j] : pts) {
                for (auto [f, g] : pts) {
                    for (int64_t e = -lim2; e <= lim2; ++e) {
                        for (int64_t h = -lim2; h <= lim2; ++h) {
                            try_build(N, a, k, c, j, f, g, e, h, bf_set);
                        }
                    }
                    solve_eh_for_tuple(N, a, k, c, j, f, g, fsq, [&](int64_t e, int64_t h) {
                        try_build(N, a, k, c, j, f, g, e, h, alg_set);
                    });
                }
            }
        }
    }

    std::cout << "SELF_TEST inv4_minus brute-force vs algebraic (N<100, repeats allowed): bf="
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
    FastSqrt128 fsq;

    const int64_t BLOCK = 2000000;
    int64_t total_n_ge3 = 0;
    int64_t total_triples = 0;
    int64_t total_sign_tuples = 0;
    int64_t total_eh_cands = 0;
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
            int kp = (int)P.size();
            if (kp < 3) continue;
            int64_t S2 = 2 * N;

            // Symmetry breaking (order 8):
            // - p0 in 0..kp-1: a = +u_{p0}, |k| = v_{p0}
            // - p1 < p2 in 0..kp-1 \ {p0}: (C2, R2)
            for (int p0 = 0; p0 < kp; ++p0) {
                int64_t a = P[p0].u;
                int64_t ak = P[p0].v;

                for (int p1 = 0; p1 < kp; ++p1) {
                    if (p1 == p0) continue;
                    for (int p2 = p1 + 1; p2 < kp; ++p2) {
                        if (p2 == p0) continue;
                        for (int sw1 = 0; sw1 < 2; ++sw1) {
                            int64_t ac = sw1 ? P[p1].v : P[p1].u;
                            int64_t aj = sw1 ? P[p1].u : P[p1].v;
                            for (int sw2 = 0; sw2 < 2; ++sw2) {
                                int64_t af = sw2 ? P[p2].v : P[p2].u;
                                int64_t ag = sw2 ? P[p2].u : P[p2].v;
                                total_triples++;

                                for (int sk : {1, -1}) {
                                    int64_t k = sk * ak;
                                    for (int sc : {1, -1}) {
                                        int64_t c = sc * ac;
                                        for (int sj : {1, -1}) {
                                            int64_t j = sj * aj;
                                            for (int sf : {1, -1}) {
                                                int64_t f = sf * af;
                                                for (int sg : {1, -1}) {
                                                    int64_t g = sg * ag;
                                                    total_sign_tuples++;

                                                    solve_eh_for_tuple(N, a, k, c, j, f, g, fsq, [&](int64_t e, int64_t h) {
                                                        total_eh_cands++;
                                                        int64_t ae = std::abs(e), ah = std::abs(h);
                                                        bool distinct_fast = (ae != 0 && ah != 0 && ae != ah &&
                                                            ae != a && ae != ak && ae != ac && ae != aj && ae != af && ae != ag &&
                                                            ah != a && ah != ak && ah != ac && ah != aj && ah != af && ah != ag);

                                                        int64_t b = k + h - e + ((-c + j + f + g) >> 1);
                                                        int64_t d = -a - k - h + ((-c - j - f - g) >> 1);
                                                        int64_t iv = a - k + e + ((c - j + f - g) >> 1);
                                                        int64_t l = -a - e - h + ((-c - j - f + g) >> 1);

                                                        int64_t gr[5][5] = {
                                                            {a, b, c, d, e},
                                                            {-b, -a, -c, -e, -d},
                                                            {f, -f, 0, g, -g},
                                                            {h, iv, j, k, l},
                                                            {-iv, -h, -j, -l, -k}
                                                        };
                                                        int64_t d1s2 = 0;
                                                        int score = verify_inv4_grid(gr, S2, d1s2);
                                                        if (score == 0) return;

                                                        total_all11_quad_hits++;
                                                        bool dist = distinct_fast && check_25_distinct(gr);
                                                        std::ostringstream oss;
                                                        oss << "{\"N\":" << N << ",\"S2\":" << S2
                                                            << ",\"score\":" << score
                                                            << ",\"d1_s2\":" << d1s2
                                                            << ",\"distinct25\":" << (dist ? "true" : "false")
                                                            << ",\"grid\":" << grid_json(gr) << "}";
                                                        if (dist) {
                                                            if (score == 24) {
                                                                total_24_valid_25++;
                                                                hits_24_json.push_back(oss.str());
                                                                std::cout << "FOUND_24_24_INV4 N=" << N << " S2=" << S2 << " " << oss.str() << std::endl;
                                                            } else {
                                                                total_23_valid_25++;
                                                                hits_23_json.push_back(oss.str());
                                                                std::cout << "FOUND_23_24_INV4 N=" << N << " S2=" << S2 << " " << oss.str() << std::endl;
                                                            }
                                                        } else if (collision_samples_json.size() < 20) {
                                                            collision_samples_json.push_back(oss.str());
                                                        }
                                                    });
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

    std::cout << "INV4_23_DONE N_MAX=" << N_MAX << " elapsed=" << elapsed << "s\n";
    std::cout << "n_ge3=" << total_n_ge3
              << " triples=" << total_triples
              << " sign_tuples=" << total_sign_tuples
              << " eh_cands=" << total_eh_cands
              << " all11_quad_hits=" << total_all11_quad_hits
              << " valid_23=" << total_23_valid_25
              << " valid_24=" << total_24_valid_25 << "\n";

    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << "{\n";
        ofs << "  \"subspace\": \"inv_4_minus\",\n";
        ofs << "  \"N_max\": " << N_MAX << ",\n";
        ofs << "  \"S2_max\": " << 2 * N_MAX << ",\n";
        ofs << "  \"elapsed_sec\": " << elapsed << ",\n";
        ofs << "  \"n_ge3_count\": " << total_n_ge3 << ",\n";
        ofs << "  \"triples_checked\": " << total_triples << ",\n";
        ofs << "  \"sign_tuples\": " << total_sign_tuples << ",\n";
        ofs << "  \"eh_cands\": " << total_eh_cands << ",\n";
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
