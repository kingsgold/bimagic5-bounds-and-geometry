// Round 2 Track D: Fast single-threaded exact C++20 enumerator for 25-distinct inv_5_minus bimagic squares
// Exploits:
//   1) Exact mod-24 congruence obstruction for primitive 25-distinct inv_5_minus: N mod 24 in {1, 2, 5, 10, 13, 17}
//      (proved exhaustively mod 8 and mod 9, and valid for 25-distinct solutions via gcd reduction).
//   2) Exact 16x symmetry breaking of N_{G32}(p5) x {-1}:
//      0 < c < |j|, c^2 < min(f^2, g^2), f + g > 0.
//   3) Elimination of (f, g) loop: f, g are uniquely linearly determined from (a,b,c,d,e,h,i,j,k,l).
//   4) CSR sum-of-2-squares table up to 2*N_max + L3-resident is_square bitset + mod-64 residue filter.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

struct PairUV {
    int32_t u, v;
};

static inline int64_t isqrt_exact(int64_t x) {
    if (x < 0) return -1;
    int64_t r = (int64_t)std::llround(std::sqrt((double)x));
    while (r * r > x) --r;
    while ((r + 1) * (r + 1) <= x) ++r;
    return (r * r == x) ? r : -1;
}

static bool check_25_distinct(const int64_t g[25]) {
    int64_t s[25];
    for (int i = 0; i < 25; ++i) s[i] = g[i];
    std::sort(s, s + 25);
    for (int i = 1; i < 25; ++i) if (s[i] == s[i - 1]) return false;
    return true;
}

static bool verify_grid_all12(const int64_t g[25], int64_t S2) {
    static constexpr int lines[12][5] = {
        {0,1,2,3,4}, {5,6,7,8,9}, {10,11,12,13,14}, {15,16,17,18,19}, {20,21,22,23,24},
        {0,5,10,15,20}, {1,6,11,16,21}, {2,7,12,17,22}, {3,8,13,18,23}, {4,9,14,19,24},
        {0,6,12,18,24}, {4,8,12,16,20}
    };
    for (int m = 0; m < 12; ++m) {
        int64_t s1 = 0, s2 = 0;
        for (int k = 0; k < 5; ++k) {
            int64_t x = g[lines[m][k]];
            s1 += x;
            s2 += x * x;
        }
        if (s1 != 0 || s2 != S2) return false;
    }
    return true;
}

int main(int argc, char** argv) {
    bool self_test = false;
    int64_t N_MAX = 5000000;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        self_test = true;
        N_MAX = 10;
    } else if (argc >= 2) {
        N_MAX = std::stoll(argv[1]);
    }

    auto t0 = std::chrono::steady_clock::now();

    // 1. Build CSR sum-of-2-squares table up to M_MAX = 2 * N_MAX
    const int64_t M_MAX = 2 * N_MAX;
    std::vector<uint32_t> counts(M_MAX + 1, 0);
    int32_t lim = (int32_t)std::sqrt((double)M_MAX) + 1;
    for (int32_t u = 0; u <= lim; ++u) {
        int64_t u2 = (int64_t)u * u;
        for (int32_t v = u; ; ++v) {
            int64_t s = u2 + (int64_t)v * v;
            if (s > M_MAX) break;
            counts[s]++;
        }
    }
    std::vector<uint32_t> off(M_MAX + 2, 0);
    for (int64_t i = 0; i <= M_MAX; ++i) off[i + 1] = off[i] + counts[i];
    std::vector<PairUV> reps(off[M_MAX + 1]);
    std::vector<uint32_t> wpos = off;
    for (int32_t u = 0; u <= lim; ++u) {
        int64_t u2 = (int64_t)u * u;
        for (int32_t v = u; ; ++v) {
            int64_t s = u2 + (int64_t)v * v;
            if (s > M_MAX) break;
            reps[wpos[s]++] = {u, v};
        }
    }

    // 2. Build is_square bitset up to 4 * N_MAX (or 2 * N_MAX? diff2 <= 4*N_MAX)
    const int64_t SQ_MAX = 4 * N_MAX;
    std::vector<uint64_t> is_sq_bits((SQ_MAX >> 6) + 2, 0);
    for (int64_t r = 0; r * r <= SQ_MAX; ++r) {
        int64_t q = r * r;
        is_sq_bits[q >> 6] |= (uint64_t(1) << (q & 63));
    }
    // Quadratic residues mod 64 mask
    uint64_t qr64_mask = 0;
    for (int r = 0; r < 64; ++r) qr64_mask |= (uint64_t(1) << ((r * r) & 63));

    auto fast_is_sq = [&](int64_t x, int64_t& root) -> bool {
        if (x < 0 || x > SQ_MAX) return false;
        if (!((qr64_mask >> (x & 63)) & 1ULL)) return false;
        if (!((is_sq_bits[x >> 6] >> (x & 63)) & 1ULL)) return false;
        root = isqrt_exact(x);
        return root >= 0;
    };

    auto t_prep = std::chrono::steady_clock::now();
    double dt_prep = std::chrono::duration<double>(t_prep - t0).count();
    std::cout << "PREP done in " << dt_prep << "s (M_MAX=" << M_MAX << ", pairs=" << reps.size() << ")\n";

    // Allowed N mod 24 for primitive 25-distinct inv_5_minus: {1, 2, 5, 10, 13, 17}
    bool allowed_mod24[24]{};
    for (int r : {1, 2, 5, 10, 13, 17}) allowed_mod24[r] = true;

    struct AEIK { int32_t a, e, i, k; };
    std::vector<AEIK> aeik_list;
    aeik_list.reserve(16384);

    int64_t n_tested = 0;
    int64_t total_aeik = 0;
    int64_t total_all12 = 0;
    int64_t total_valid25 = 0;

    for (int64_t N = 1; N <= N_MAX; ++N) {
        if (!self_test && !allowed_mod24[N % 24]) continue;

        // Collect strictly positive distinct pairs 0 < u < v with u^2 + v^2 = N (or 0 <= u <= v in self_test)
        uint32_t s_N = off[N], e_N = off[N + 1];
        if (e_N - s_N < (self_test ? 1U : 2U)) continue;
        std::vector<PairUV> pos_pairs;
        for (uint32_t idx = s_N; idx < e_N; ++idx) {
            const auto& p = reps[idx];
            if (self_test) {
                pos_pairs.push_back(p);
            } else {
                if (p.u > 0 && p.u < p.v) pos_pairs.push_back(p);
            }
        }
        if ((int)pos_pairs.size() < (self_test ? 1 : 2)) continue;
        n_tested++;

        // Generate all (a, e, i, k) with a+k = e+i = s >= 0 and a^2+e^2+i^2+k^2 = 2N
        aeik_list.clear();
        int64_t s_max = (int64_t)std::sqrt((double)(2 * N));
        for (int64_t s = 0; s <= s_max; ++s) {
            int64_t rem = 2 * N - s * s; // (u')^2 + (v')^2 = 2N - s^2, where u = u'+v', v = u'-v'
            if (rem < 0) break;
            uint32_t rs = off[rem], re = off[rem + 1];
            for (uint32_t idx = rs; idx < re; ++idx) {
                int64_t up = reps[idx].u;
                int64_t vp = reps[idx].v;
                // Generate all distinct signed permutations of (up, vp) -> (u, v) = (x+y, x-y)
                int64_t x_c[2] = {up, -up}; int nx = (up == 0) ? 1 : 2;
                int64_t y_c[2] = {vp, -vp}; int ny = (vp == 0) ? 1 : 2;
                int nsw = (up == vp) ? 1 : 2;
                for (int sw = 0; sw < nsw; ++sw) {
                    for (int xi = 0; xi < nx; ++xi) {
                        for (int yi = 0; yi < ny; ++yi) {
                            int64_t xx = sw ? y_c[yi] : x_c[xi];
                            int64_t yy = sw ? x_c[xi] : y_c[yi];
                            int64_t u = xx + yy;
                            int64_t v = xx - yy;
                            int64_t a = (s + u) / 2;
                            int64_t k = (s - u) / 2;
                            int64_t e = (s + v) / 2;
                            int64_t iv = (s - v) / 2;
                            if (!self_test) {
                                if (a == 0 || e == 0 || iv == 0 || k == 0) continue;
                                // In inv_5_minus D0 has {a, -e, 0, k, -i}, all 5 distinct -> |a|!=|e|? No, a != -e etc!
                                if (a == -e || a == k || a == -iv || -e == k || e == iv || k == -iv) continue;
                            }
                            aeik_list.push_back({(int32_t)a, (int32_t)e, (int32_t)iv, (int32_t)k});
                        }
                    }
                }
            }
        }
        if (aeik_list.empty()) continue;
        total_aeik += (int64_t)aeik_list.size();

        int np = (int)pos_pairs.size();
        // With 16x symmetry: (c, j) uses 0 < c < |j| and c^2 < max_{other pair} u^2 (so ic < np - 1!)
        int ic_limit = self_test ? np : (np - 1);
        for (int ic = 0; ic < ic_limit; ++ic) {
            int64_t c = pos_pairs[ic].u;
            int64_t j_abs = pos_pairs[ic].v;
            int64_t c2 = c * c;
            int64_t j2 = j_abs * j_abs;
            int j_signs[2] = {1, -1};
            int nj = (j_abs == 0) ? 1 : 2;
            for (const auto& q : aeik_list) {
                int64_t a = q.a, e = q.e, iv = q.i, k = q.k;
                int64_t ae2 = a * a + e * e;
                int64_t ik2 = iv * iv + k * k;
                // Check R0: b+d = -(a+c+e), b^2+d^2 = ik2 - c^2 (independent of j!)
                int64_t Sbd = -(a + c + e);
                int64_t diff_bd = 2 * (ik2 - c2) - Sbd * Sbd;
                int64_t delta_bd;
                if (!fast_is_sq(diff_bd, delta_bd)) continue;
                if (((Sbd ^ delta_bd) & 1) != 0) continue;

                int64_t b_cands[2] = {(Sbd + delta_bd) / 2, (Sbd - delta_bd) / 2};
                int nb = (delta_bd == 0) ? 1 : 2;

                for (int ji = 0; ji < nj; ++ji) {
                    int64_t j = j_signs[ji] * j_abs;
                    // Check R3: h+l = -(i+j+k), h^2+l^2 = ae2 - j^2
                    int64_t Shl = -(iv + j + k);
                    int64_t diff_hl = 2 * (ae2 - j2) - Shl * Shl;
                    int64_t delta_hl;
                    if (!fast_is_sq(diff_hl, delta_hl)) continue;
                    if (((Shl ^ delta_hl) & 1) != 0) continue;

                    int64_t h_cands[2] = {(Shl + delta_hl) / 2, (Shl - delta_hl) / 2};
                    int nh = (delta_hl == 0) ? 1 : 2;

                    for (int bi = 0; bi < nb; ++bi) {
                        int64_t b = b_cands[bi];
                        int64_t d = Sbd - b;
                        for (int hi = 0; hi < nh; ++hi) {
                            int64_t h = h_cands[hi];
                            int64_t l = Shl - h;
                            int64_t f = d + k - a - h;
                            int64_t g = l - b + e - iv;
                            if (f * f + g * g != N) continue;
                            if (a*a + d*d + f*f + h*h + k*k != 2 * N) continue;
                            if (b*b + e*e + g*g + iv*iv + l*l != 2 * N) continue;

                            int64_t grid[25] = {
                                a, b, c, d, e,
                                -d, -e, -c, -a, -b,
                                f, g, 0, -f, -g,
                                h, iv, j, k, l,
                                -k, -l, -j, -h, -iv
                            };
                            if (!verify_grid_all12(grid, 2 * N)) {
                                std::cerr << "BUG in verify_grid_all12!\n";
                                return 1;
                            }
                            total_all12++;
                            if (check_25_distinct(grid)) {
                                total_valid25++;
                                std::cout << "FOUND_VALID_25 N=" << N << " S2=" << 2 * N << "\n";
                                for (int r = 0; r < 5; ++r) {
                                    for (int col = 0; col < 5; ++col) std::cout << grid[5 * r + col] << " ";
                                    std::cout << "\n";
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (self_test) {
        std::cout << "SELF_TEST N<=10: n_tested=" << n_tested << " all12_hits=" << total_all12
                  << " valid25=" << total_valid25 << " time=" << dt << "s\n";
        return total_all12 > 0 ? 0 : 1;
    }
    std::cout << "INV5_EXHAUSTED N<=" << N_MAX << " (S2<=" << 2 * N_MAX << "): n_tested=" << n_tested
              << " aeik=" << total_aeik << " all12_hits=" << total_all12
              << " valid25=" << total_valid25 << " total_time=" << dt << "s\n";
    return 0;
}
