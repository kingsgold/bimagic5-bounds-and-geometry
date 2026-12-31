// Round 5 Track C: Measure Rank-3 density and distinct_entries distribution in V0(F_p)
// for p in {17, 19, 23, 29, 31, 37, 41}. Single-threaded C++20.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct Rem3 {
    uint8_t a, b, c;
};

struct FpRank3Solver {
    int p;
    int S2;
    int inv2;
    std::vector<int> inv_tbl;
    std::vector<std::array<int, 2>> sq_roots;
    std::vector<int> n_roots;

    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;
    std::vector<uint64_t> adj_mask;

    uint64_t skels_tested = 0;
    uint64_t sols_found = 0;
    uint64_t rank_counts[5]{};
    uint64_t dist_all[26]{};
    uint64_t dist_rk3[26]{}; // rank <= 3
    uint64_t rk3_nonsym_ge16 = 0;
    uint64_t rk3_d25 = 0;
    int max_dist_rk3 = 0;
    std::array<uint8_t, 25> ex_rk3_best{};
    std::vector<std::array<uint8_t, 25>> rk3_d25_samples;

    std::vector<std::array<int, 5>> s5_perms;

    inline int modp(int x) const {
        int r = x % p;
        return r < 0 ? r + p : r;
    }

    inline int pair_id(int u, int v) const {
        if (u > v) std::swap(u, v);
        return u * (2 * p - u + 1) / 2 + (v - u);
    }

    inline const Rem3* get_pair_begin(int u, int v, uint32_t& cnt) const {
        int pid = pair_id(u, v);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        cnt = e - s;
        return pair_data.data() + s;
    }

    FpRank3Solver(int p_, int s2_) : p(p_), S2(s2_) {
        inv2 = (p + 1) / 2;
        inv_tbl.assign(p, 0);
        for (int a = 1; a < p; ++a) {
            // Fermat's little theorem or simple loop since p <= 41
            for (int b = 1; b < p; ++b) {
                if ((a * b) % p == 1) { inv_tbl[a] = b; break; }
            }
        }
        sq_roots.assign(p, {0, 0});
        n_roots.assign(p, 0);
        for (int r = 0; r < p; ++r) {
            int q = (r * r) % p;
            if (n_roots[q] < 2) sq_roots[q][n_roots[q]++] = r;
        }

        adj_mask.assign(p, 0ULL);
        int num_pairs = p * (p + 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);
        std::vector<std::array<uint8_t, 5>> tuples;

        for (int a0 = 0; a0 < p; ++a0) {
            for (int a1 = a0; a1 < p; ++a1) {
                for (int a2 = a1; a2 < p; ++a2) {
                    int s3 = (a0 + a1 + a2) % p;
                    int q3 = (a0 * a0 + a1 * a1 + a2 * a2) % p;
                    int disc = modp(2 * (S2 - q3) - s3 * s3);
                    int nr = n_roots[disc];
                    for (int ir = 0; ir < nr; ++ir) {
                        int d = sq_roots[disc][ir];
                        int a3 = modp((-s3 - d) * inv2);
                        int a4 = modp((-s3 + d) * inv2);
                        if (a3 > a4 || a3 < a2) continue;
                        tuples.push_back({(uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3, (uint8_t)a4});
                    }
                }
            }
        }

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t[j] == t[j - 1]) continue;
                    counts[pair_id(t[i], t[j])]++;
                    adj_mask[t[i]] |= (1ULL << t[j]);
                    adj_mask[t[j]] |= (1ULL << t[i]);
                }
            }
        }

        pair_off.resize(num_pairs + 1, 0);
        for (int i = 0; i < num_pairs; ++i) pair_off[i + 1] = pair_off[i] + counts[i];
        pair_data.resize(pair_off[num_pairs]);
        std::vector<uint32_t> wp = pair_off;

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t[i] == t[i - 1]) continue;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t[j] == t[j - 1]) continue;
                    uint8_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t[k];
                    pair_data[wp[pair_id(t[i], t[j])]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }

        std::array<int, 5> perm = {0, 1, 2, 3, 4};
        do { s5_perms.push_back(perm); } while (std::next_permutation(perm.begin(), perm.end()));
    }

    inline int rank_mod_p(const uint8_t g[25]) const {
        // Since row sums and col sums are 0 mod p, the top-left 4x4 submatrix has the exact same rank as g!
        int M[4][4];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                M[r][c] = g[5 * r + c];

        int rk = 0;
        for (int c = 0; c < 4; ++c) {
            int piv = -1;
            for (int r = rk; r < 4; ++r) {
                if (M[r][c] != 0) { piv = r; break; }
            }
            if (piv < 0) continue;
            if (piv != rk) {
                for (int j = c; j < 4; ++j) std::swap(M[rk][j], M[piv][j]);
            }
            int inv = inv_tbl[M[rk][c]];
            for (int r = rk + 1; r < 4; ++r) {
                if (M[r][c] == 0) continue;
                int f = (M[r][c] * inv) % p;
                M[r][c] = 0;
                for (int j = c + 1; j < 4; ++j) {
                    int v = M[r][j] - f * M[rk][j];
                    v %= p;
                    if (v < 0) v += p;
                    M[r][j] = v;
                }
            }
            ++rk;
        }
        return rk;
    }

    inline bool is_permuted_sym(const uint8_t g[25]) const {
        for (const auto& pi : s5_perms) {
            bool ok = true;
            for (int i = 0; i < 5 && ok; ++i) {
                for (int j = i + 1; j < 5; ++j) {
                    if (g[pi[i] * 5 + j] != g[pi[j] * 5 + i]) { ok = false; break; }
                }
            }
            if (ok) return true;
        }
        return false;
    }

    inline uint64_t build_mask(const Rem3* ptr, uint32_t cnt) const {
        uint64_t m = 0;
        for (uint32_t k = 0; k < cnt; ++k) {
            m |= (1ULL << ptr[k].a) | (1ULL << ptr[k].b) | (1ULL << ptr[k].c);
        }
        return m;
    }

    inline void record_sol(const uint8_t g[25]) {
        uint64_t m = 0;
        for (int i = 0; i < 25; ++i) m |= (1ULL << g[i]);
        int dist = __builtin_popcountll(m);
        int rk = rank_mod_p(g);
        ++sols_found;
        ++rank_counts[rk];
        ++dist_all[dist];
        if (rk <= 3) {
            ++dist_rk3[dist];
            if (dist > max_dist_rk3) {
                max_dist_rk3 = dist;
                for (int i = 0; i < 25; ++i) ex_rk3_best[i] = g[i];
            }
            if (dist >= 16 && !is_permuted_sym(g)) ++rk3_nonsym_ge16;
            if (dist == 25) {
                ++rk3_d25;
                if (rk3_d25_samples.size() < 5) {
                    std::array<uint8_t, 25> arr{};
                    for (int i = 0; i < 25; ++i) arr[i] = g[i];
                    rk3_d25_samples.push_back(arr);
                }
            }
        }
    }

    void complete_x_skeleton(uint8_t g[25]) {
        ++skels_tested;
        uint32_t r0_cnt, r4_cnt, c0_cnt, c4_cnt, r1_cnt, r3_cnt, c1_cnt, c3_cnt;
        const Rem3* r0_ptr = get_pair_begin(g[0], g[4], r0_cnt);   if (!r0_cnt) return;
        const Rem3* r4_ptr = get_pair_begin(g[20], g[24], r4_cnt); if (!r4_cnt) return;
        const Rem3* c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);  if (!c0_cnt) return;
        const Rem3* c4_ptr = get_pair_begin(g[4], g[24], c4_cnt);  if (!c4_cnt) return;
        const Rem3* r1_ptr = get_pair_begin(g[6], g[8], r1_cnt);   if (!r1_cnt) return;
        const Rem3* r3_ptr = get_pair_begin(g[16], g[18], r3_cnt); if (!r3_cnt) return;
        const Rem3* c1_ptr = get_pair_begin(g[6], g[16], c1_cnt);  if (!c1_cnt) return;
        const Rem3* c3_ptr = get_pair_begin(g[8], g[18], c3_cnt);  if (!c3_cnt) return;

        uint64_t r1_mask = build_mask(r1_ptr, r1_cnt);
        uint64_t r3_mask = build_mask(r3_ptr, r3_cnt);
        uint64_t c0_mask = build_mask(c0_ptr, c0_cnt);
        uint64_t c1_mask = build_mask(c1_ptr, c1_cnt);
        uint64_t c3_mask = build_mask(c3_ptr, c3_cnt);
        uint64_t r4_mask = build_mask(r4_ptr, r4_cnt);
        uint64_t adj_x22 = adj_mask[g[12]];
        if (!(c0_mask & adj_x22)) return;

        int sum_6_16 = g[6] + g[16];
        int sq_6_16  = g[6] * g[6] + g[16] * g[16];

        for (uint32_t ir0 = 0; ir0 < r0_cnt; ++ir0) {
            const Rem3& r0 = r0_ptr[ir0];
            uint8_t r0v[3] = {r0.a, r0.b, r0.c};

            for (int idx1 = 0; idx1 < 3; ++idx1) {
                if (idx1 > 0 && r0v[idx1] == r0v[idx1 - 1]) continue;
                uint8_t x01 = r0v[idx1];
                if (!((c1_mask >> x01) & 1ULL)) continue;

                int idx_a = (idx1 + 1) % 3;
                int idx_b = (idx1 + 2) % 3;
                uint8_t va = r0v[idx_a], vb = r0v[idx_b];
                bool ab_ok = ((adj_x22 >> va) & 1ULL) && ((c3_mask >> vb) & 1ULL);
                bool ba_ok = (va != vb) && ((adj_x22 >> vb) & 1ULL) && ((c3_mask >> va) & 1ULL);
                if (!ab_ok && !ba_ok) continue;

                int s3 = (x01 + sum_6_16) % p;
                int q3 = (x01 * x01 + sq_6_16) % p;
                int disc = modp(2 * (S2 - q3) - s3 * s3);
                int nr = n_roots[disc];
                if (nr == 0) continue;

                for (int ir = 0; ir < nr; ++ir) {
                    int d = sq_roots[disc][ir];
                    uint8_t x21 = (uint8_t)modp((-s3 + d) * inv2);
                    uint8_t x11 = (uint8_t)modp((-s3 - d) * inv2);
                    if (!((r4_mask >> x21) & 1ULL)) continue;
                    if (!((adj_x22 >> x11) & 1ULL)) continue;

                    g[1] = x01; g[11] = x11; g[21] = x21;
                    uint32_t r2_cnt;
                    const Rem3* r2_ptr = get_pair_begin(x11, g[12], r2_cnt);
                    if (!r2_cnt) continue;

                    for (uint32_t ir4 = 0; ir4 < r4_cnt; ++ir4) {
                        const Rem3& r4 = r4_ptr[ir4];
                        uint8_t rem4[2];
                        if (r4.a == x21) { rem4[0] = r4.b; rem4[1] = r4.c; }
                        else if (r4.b == x21) { rem4[0] = r4.a; rem4[1] = r4.c; }
                        else if (r4.c == x21) { rem4[0] = r4.a; rem4[1] = r4.b; }
                        else continue;

                        bool r4_01 = ((adj_x22 >> rem4[0]) & 1ULL) && ((c3_mask >> rem4[1]) & 1ULL);
                        bool r4_10 = (rem4[0] != rem4[1]) && ((adj_x22 >> rem4[1]) & 1ULL) && ((c3_mask >> rem4[0]) & 1ULL);
                        if (!r4_01 && !r4_10) continue;

                        for (int sw0 = 0; sw0 < 2; ++sw0) {
                            if (sw0 ? !ba_ok : !ab_ok) continue;
                            g[2] = sw0 ? vb : va;
                            g[3] = sw0 ? va : vb;

                            uint32_t c2_cnt;
                            const Rem3* c2_ptr = get_pair_begin(g[2], g[12], c2_cnt);
                            if (!c2_cnt) continue;

                            for (int sw4 = 0; sw4 < 2; ++sw4) {
                                if (sw4 ? !r4_10 : !r4_01) continue;
                                g[22] = sw4 ? rem4[1] : rem4[0];
                                g[23] = sw4 ? rem4[0] : rem4[1];

                                uint8_t x13 = (uint8_t)modp(-(g[3] + g[8] + g[18] + g[23]));
                                if ((g[3]*g[3] + g[8]*g[8] + x13*x13 + g[18]*g[18] + g[23]*g[23]) % p != S2) continue;
                                g[13] = x13;

                                for (uint32_t ic2 = 0; ic2 < c2_cnt; ++ic2) {
                                    const Rem3& c2 = c2_ptr[ic2];
                                    uint8_t rc2[2];
                                    if (c2.a == g[22]) { rc2[0] = c2.b; rc2[1] = c2.c; }
                                    else if (c2.b == g[22]) { rc2[0] = c2.a; rc2[1] = c2.c; }
                                    else if (c2.c == g[22]) { rc2[0] = c2.a; rc2[1] = c2.b; }
                                    else continue;

                                    int n_c2 = (rc2[0] == rc2[1]) ? 1 : 2;
                                    for (int sc2 = 0; sc2 < n_c2; ++sc2) {
                                        uint8_t x7 = rc2[sc2], x17 = rc2[1 - sc2];
                                        if (!((r1_mask >> x7) & 1ULL) || !((r3_mask >> x17) & 1ULL)) continue;
                                        g[7] = x7; g[17] = x17;

                                        for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                                            const Rem3& r2 = r2_ptr[ir2];
                                            uint8_t rr2[2];
                                            if (r2.a == x13) { rr2[0] = r2.b; rr2[1] = r2.c; }
                                            else if (r2.b == x13) { rr2[0] = r2.a; rr2[1] = r2.c; }
                                            else if (r2.c == x13) { rr2[0] = r2.a; rr2[1] = r2.b; }
                                            else continue;

                                            int n_r2 = (rr2[0] == rr2[1]) ? 1 : 2;
                                            for (int sr2 = 0; sr2 < n_r2; ++sr2) {
                                                uint8_t x10 = rr2[sr2], x14 = rr2[1 - sr2];
                                                if (!((c0_mask >> x10) & 1ULL)) continue;
                                                g[10] = x10; g[14] = x14;

                                                for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                                                    const Rem3& c0 = c0_ptr[ic0];
                                                    uint8_t rc0[2];
                                                    if (c0.a == x10) { rc0[0] = c0.b; rc0[1] = c0.c; }
                                                    else if (c0.b == x10) { rc0[0] = c0.a; rc0[1] = c0.c; }
                                                    else if (c0.c == x10) { rc0[0] = c0.a; rc0[1] = c0.b; }
                                                    else continue;

                                                    int n_c0 = (rc0[0] == rc0[1]) ? 1 : 2;
                                                    for (int sc0 = 0; sc0 < n_c0; ++sc0) {
                                                        uint8_t x5 = rc0[sc0], x15 = rc0[1 - sc0];
                                                        if (!((r1_mask >> x5) & 1ULL) || !((r3_mask >> x15) & 1ULL)) continue;

                                                        uint8_t x9 = (uint8_t)modp(-(x5 + g[6] + x7 + g[8]));
                                                        if ((x5*x5 + g[6]*g[6] + x7*x7 + g[8]*g[8] + x9*x9) % p != S2) continue;

                                                        uint8_t x19 = (uint8_t)modp(-(x15 + g[16] + x17 + g[18]));
                                                        if ((x15*x15 + g[16]*g[16] + x17*x17 + g[18]*g[18] + x19*x19) % p != S2) continue;

                                                        if ((g[4] + x9 + x14 + x19 + g[24]) % p != 0) continue;
                                                        if ((g[4]*g[4] + x9*x9 + x14*x14 + x19*x19 + g[24]*g[24]) % p != S2) continue;

                                                        g[5] = x5; g[15] = x15;
                                                        g[9] = x9; g[19] = x19;
                                                        record_sol(g);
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

    void process_5params(int x12, int x00, int x06, int x04, int x08) {
        uint8_t g[25]{};
        g[12] = (uint8_t)x12; g[0] = (uint8_t)x00; g[6] = (uint8_t)x06;
        g[4] = (uint8_t)x04; g[8] = (uint8_t)x08;

        int s3_d0 = (x12 + x00 + x06) % p;
        int q3_d0 = (x12 * x12 + x00 * x00 + x06 * x06) % p;
        int disc0 = modp(2 * (S2 - q3_d0) - s3_d0 * s3_d0);
        int nr0 = n_roots[disc0];
        if (nr0 == 0) return;

        int s3_d1 = (x12 + x04 + x08) % p;
        int q3_d1 = (x12 * x12 + x04 * x04 + x08 * x08) % p;
        int disc1 = modp(2 * (S2 - q3_d1) - s3_d1 * s3_d1);
        int nr1 = n_roots[disc1];
        if (nr1 == 0) return;

        for (int i0 = 0; i0 < nr0; ++i0) {
            int d0 = sq_roots[disc0][i0];
            g[18] = (uint8_t)modp((-s3_d0 - d0) * inv2);
            g[24] = (uint8_t)modp((-s3_d0 + d0) * inv2);
            for (int i1 = 0; i1 < nr1; ++i1) {
                int d1 = sq_roots[disc1][i1];
                g[16] = (uint8_t)modp((-s3_d1 - d1) * inv2);
                g[20] = (uint8_t)modp((-s3_d1 + d1) * inv2);
                complete_x_skeleton(g);
            }
        }
    }

    void solve_exact() {
        for (int x12 = 0; x12 < p; ++x12) {
            for (int x00 = 0; x00 < p; ++x00) {
                for (int x06 = 0; x06 < p; ++x06) {
                    int s3_d0 = (x12 + x00 + x06) % p;
                    int q3_d0 = (x12 * x12 + x00 * x00 + x06 * x06) % p;
                    int disc0 = modp(2 * (S2 - q3_d0) - s3_d0 * s3_d0);
                    if (n_roots[disc0] == 0) continue;
                    for (int x04 = 0; x04 < p; ++x04) {
                        for (int x08 = 0; x08 < p; ++x08) {
                            process_5params(x12, x00, x06, x04, x08);
                        }
                    }
                }
            }
        }
    }

    void solve_sample(uint64_t n_samples, uint64_t seed) {
        std::mt19937_64 rng(seed);
        for (uint64_t it = 0; it < n_samples; ++it) {
            int x12 = (int)(rng() % p);
            int x00 = (int)(rng() % p);
            int x06 = (int)(rng() % p);
            int x04 = (int)(rng() % p);
            int x08 = (int)(rng() % p);
            process_5params(x12, x00, x06, x04, x08);
        }
    }
};

static int find_non_qr(int p) {
    for (int g = 2; g < p; ++g) {
        bool is_qr = false;
        for (int r = 0; r < p; ++r) {
            if ((r * r) % p == g) { is_qr = true; break; }
        }
        if (!is_qr) return g;
    }
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <p> <exact|sample> [n_samples]\n";
        return 2;
    }
    int p = std::atoi(argv[1]);
    std::string mode = argv[2];
    uint64_t n_samples = (argc >= 4) ? std::strtoull(argv[3], nullptr, 10) : 2000000ULL;

    int nqr = find_non_qr(p);
    int s2_classes[3] = {0, 1, nqr};
    int s2_weights[3] = {1, (p - 1) / 2, (p - 1) / 2};

    auto t0 = std::chrono::steady_clock::now();
    uint64_t w_sols = 0, w_ranks[5]{}, w_dist_all[26]{}, w_dist_rk3[26]{};
    uint64_t w_rk3_d25 = 0, w_rk3_nonsym16 = 0;
    int max_d_rk3 = 0;
    std::array<uint8_t, 25> best_rk3_grid{};
    std::vector<std::array<uint8_t, 25>> d25_examples;

    for (int ci = 0; ci < 3; ++ci) {
        int s2 = s2_classes[ci];
        int w = s2_weights[ci];
        FpRank3Solver solver(p, s2);
        if (mode == "exact") solver.solve_exact();
        else solver.solve_sample(n_samples, 987654321ULL + (uint64_t)p * 1000ULL + (uint64_t)ci);

        w_sols += (uint64_t)w * solver.sols_found;
        for (int r = 0; r <= 4; ++r) w_ranks[r] += (uint64_t)w * solver.rank_counts[r];
        for (int d = 1; d <= 25; ++d) {
            w_dist_all[d] += (uint64_t)w * solver.dist_all[d];
            w_dist_rk3[d] += (uint64_t)w * solver.dist_rk3[d];
        }
        w_rk3_d25 += (uint64_t)w * solver.rk3_d25;
        w_rk3_nonsym16 += (uint64_t)w * solver.rk3_nonsym_ge16;
        if (solver.max_dist_rk3 > max_d_rk3) {
            max_d_rk3 = solver.max_dist_rk3;
            best_rk3_grid = solver.ex_rk3_best;
        }
        for (const auto& ex : solver.rk3_d25_samples) {
            if (d25_examples.size() < 5) d25_examples.push_back(ex);
        }
        std::cout << "  p=" << p << " S2=" << s2 << " (w=" << w << "): sols=" << solver.sols_found
                  << " rk<=3=" << (solver.rank_counts[0]+solver.rank_counts[1]+solver.rank_counts[2]+solver.rank_counts[3])
                  << " rk3_d25=" << solver.rk3_d25 << " max_d_rk3=" << solver.max_dist_rk3 << "\n";
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    uint64_t w_rk_le3 = w_ranks[0] + w_ranks[1] + w_ranks[2] + w_ranks[3];
    std::cout << "SUMMARY p=" << p << " mode=" << mode << " w_sols=" << w_sols
              << " rk0=" << w_ranks[0] << " rk1=" << w_ranks[1] << " rk2=" << w_ranks[2]
              << " rk3=" << w_ranks[3] << " rk4=" << w_ranks[4]
              << " rk<=3_frac=" << (w_sols ? (double)w_rk_le3 / w_sols : 0.0)
              << " d25_all=" << w_dist_all[25]
              << " rk3_d25=" << w_rk3_d25
              << " rk3_d25_over_d25=" << (w_dist_all[25] ? (double)w_rk3_d25 / w_dist_all[25] : 0.0)
              << " rk3_nonsym16=" << w_rk3_nonsym16
              << " max_dist_rk3=" << max_d_rk3
              << " time=" << dt << "s\n";
    for (int d = 1; d <= 25; ++d) {
        if (w_dist_rk3[d] > 0) {
            std::cout << "  rk<=3 dist=" << d << ": w_cnt=" << w_dist_rk3[d] << "\n";
        }
    }
    if (max_d_rk3 > 0) {
        std::cout << "BEST_RK3_GRID:";
        for (int i = 0; i < 25; ++i) std::cout << " " << (int)best_rk3_grid[i];
        std::cout << "\n";
    }
    for (size_t k = 0; k < d25_examples.size(); ++k) {
        std::cout << "RK3_D25_EX_" << k << ":";
        for (int i = 0; i < 25; ++i) std::cout << " " << (int)d25_examples[k][i];
        std::cout << "\n";
    }
    return 0;
}
