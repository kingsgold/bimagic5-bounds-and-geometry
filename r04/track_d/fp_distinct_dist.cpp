// Round 4 Track D: Exact & Unbiased Monte Carlo distribution of distinct_entries
// among exact 24/24 V0(F_p) solutions for p in {17, 19, 23, 29, 31, 37, 41}.
// Also checks whether any dist >= 16 solution over F_p is non-permuted-symmetric.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct Rem3 {
    uint8_t a, b, c;
};

struct FpSolver {
    int p;
    int S2;
    int inv2;
    std::vector<std::array<int, 2>> sq_roots;
    std::vector<int> n_roots;

    // For unordered pair (u <= v), CSR of unordered Rem3 {a <= b <= c}
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;
    std::vector<uint64_t> adj_mask; // adj_mask[u] has bit v iff pair (u,v) has >=1 Rem3

    uint64_t skels_tested = 0;
    uint64_t skels_passed = 0;
    uint64_t sols_found = 0;
    uint64_t dist_hist[26]{};
    uint64_t non_sym_ge16 = 0;
    uint64_t sym_ge16 = 0;
    bool has_ex_ge16 = false;
    std::array<uint8_t, 25> ex_ge16_grid{};
    bool has_ex_nonsym_ge16 = false;
    std::array<uint8_t, 25> ex_nonsym_ge16_grid{};

    // Precomputed 120 S5 permutations for permuted-symmetric check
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

    FpSolver(int p_, int s2_) : p(p_), S2(s2_) {
        inv2 = (p + 1) / 2;
        sq_roots.assign(p, {0, 0});
        n_roots.assign(p, 0);
        for (int r = 0; r < p; ++r) {
            int q = (r * r) % p;
            if (n_roots[q] < 2) {
                sq_roots[q][n_roots[q]++] = r;
            }
        }

        // Build all unordered 5-multisets (a0 <= a1 <= a2 <= a3 <= a4) in F_p
        // with sum == 0 and sum_sq == S2 (mod p).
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
                        if (a3 > a4) continue; // avoid duplicate (d and p-d)
                        if (a3 < a2) continue;
                        tuples.push_back({(uint8_t)a0, (uint8_t)a1, (uint8_t)a2, (uint8_t)a3, (uint8_t)a4});
                    }
                }
            }
        }

        // Deduplicate unordered pairs inside each 5-multiset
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
                    int pid = pair_id(t[i], t[j]);
                    pair_data[wp[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }

        std::array<int, 5> perm = {0, 1, 2, 3, 4};
        do {
            s5_perms.push_back(perm);
        } while (std::next_permutation(perm.begin(), perm.end()));
    }

    inline bool is_permuted_sym(const uint8_t g[25]) const {
        for (const auto& pi : s5_perms) {
            bool ok = true;
            for (int i = 0; i < 5 && ok; ++i) {
                for (int j = i + 1; j < 5; ++j) {
                    if (g[pi[i] * 5 + j] != g[pi[j] * 5 + i]) {
                        ok = false;
                        break;
                    }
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
        ++sols_found;
        ++dist_hist[dist];
        if (dist >= 16) {
            if (!has_ex_ge16) {
                has_ex_ge16 = true;
                for (int i = 0; i < 25; ++i) ex_ge16_grid[i] = g[i];
            }
            if (is_permuted_sym(g)) {
                ++sym_ge16;
            } else {
                ++non_sym_ge16;
                if (!has_ex_nonsym_ge16) {
                    has_ex_nonsym_ge16 = true;
                    for (int i = 0; i < 25; ++i) ex_nonsym_ge16_grid[i] = g[i];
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

        ++skels_passed;

        int sum_6_16 = g[6] + g[16];
        int sq_6_16  = g[6] * g[6] + g[16] * g[16];

        // Iterate ordered assignments of R0: (g[1], g[2], g[3]) from unordered Rem3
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

                // Solve C1 for (g[11], g[21])
                int s3 = (x01 + sum_6_16) % p;
                int q3 = (x01 * x01 + sq_6_16) % p;
                int disc = modp(2 * (S2 - q3) - s3 * s3);
                int nr = n_roots[disc];
                if (nr == 0) continue;

                for (int ir = 0; ir < nr; ++ir) {
                    int d = sq_roots[disc][ir];
                    // If d == 0 (nr == 1), x11 == x21; if d != 0 (nr == 2), sq_roots gives both signs!
                    uint8_t x21 = (uint8_t)modp((-s3 + d) * inv2);
                    uint8_t x11 = (uint8_t)modp((-s3 - d) * inv2);
                    if (!((r4_mask >> x21) & 1ULL)) continue;
                    if (!((adj_x22 >> x11) & 1ULL)) continue;

                    g[1] = x01;
                    g[11] = x11;
                    g[21] = x21;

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

                                // Iterate C2 matching g[22] -> (g[7], g[17])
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
                                        g[7] = x7;
                                        g[17] = x17;

                                        // Iterate R2 matching x13 -> (g[10], g[14])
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
                                                g[10] = x10;
                                                g[14] = x14;

                                                // Iterate C0 matching x10 -> (g[5], g[15])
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

                                                        uint8_t x9  = (uint8_t)modp(-(x5 + g[6] + x7 + g[8]));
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
        g[12] = (uint8_t)x12;
        g[0]  = (uint8_t)x00;
        g[6]  = (uint8_t)x06;
        g[4]  = (uint8_t)x04;
        g[8]  = (uint8_t)x08;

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
            uint8_t x18 = (uint8_t)modp((-s3_d0 - d0) * inv2);
            uint8_t x24 = (uint8_t)modp((-s3_d0 + d0) * inv2);
            g[18] = x18;
            g[24] = x24;

            for (int i1 = 0; i1 < nr1; ++i1) {
                int d1 = sq_roots[disc1][i1];
                uint8_t x16 = (uint8_t)modp((-s3_d1 - d1) * inv2);
                uint8_t x20 = (uint8_t)modp((-s3_d1 + d1) * inv2);
                g[16] = x16;
                g[20] = x20;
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
    // Usage: ./fp_distinct_dist <p> <mode: exact|sample> <n_samples> <out_json_or_txt>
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
    uint64_t weighted_dist[26]{};
    uint64_t weighted_sols = 0;
    uint64_t total_raw_sols = 0;
    uint64_t total_sym_ge16 = 0;
    uint64_t total_nonsym_ge16 = 0;
    int max_dist_seen = 0;

    std::cout << "FP_SOLVER p=" << p << " mode=" << mode << " n_samples_per_class=" << n_samples << " nqr=" << nqr << std::endl;

    for (int ci = 0; ci < 3; ++ci) {
        int s2 = s2_classes[ci];
        int w = s2_weights[ci];
        FpSolver solver(p, s2);
        if (mode == "exact") {
            solver.solve_exact();
        } else {
            solver.solve_sample(n_samples, 123456789ULL + (uint64_t)p * 1000ULL + (uint64_t)ci);
        }
        total_raw_sols += solver.sols_found;
        weighted_sols += (uint64_t)w * solver.sols_found;
        total_sym_ge16 += (uint64_t)w * solver.sym_ge16;
        total_nonsym_ge16 += (uint64_t)w * solver.non_sym_ge16;

        std::cout << "  S2=" << s2 << " (weight=" << w << "): raw_sols=" << solver.sols_found
                  << " skels_tested=" << solver.skels_tested << " skels_passed=" << solver.skels_passed
                  << " sym_ge16=" << solver.sym_ge16 << " nonsym_ge16=" << solver.non_sym_ge16 << std::endl;

        for (int d = 1; d <= 25; ++d) {
            if (solver.dist_hist[d] > 0) {
                weighted_dist[d] += (uint64_t)w * solver.dist_hist[d];
                if (d > max_dist_seen) max_dist_seen = d;
            }
        }
        if (solver.has_ex_nonsym_ge16) {
            std::cout << "  EX_NONSYM_GE16_S2_" << s2 << ":";
            for (int q = 0; q < 25; ++q) std::cout << " " << (int)solver.ex_nonsym_ge16_grid[q];
            std::cout << std::endl;
        } else if (solver.has_ex_ge16) {
            std::cout << "  EX_SYM_GE16_S2_" << s2 << ":";
            for (int q = 0; q < 25; ++q) std::cout << " " << (int)solver.ex_ge16_grid[q];
            std::cout << std::endl;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "SUMMARY p=" << p << " total_raw_sols=" << total_raw_sols
              << " weighted_sols=" << weighted_sols << " max_dist=" << max_dist_seen
              << " weighted_sym_ge16=" << total_sym_ge16
              << " weighted_nonsym_ge16=" << total_nonsym_ge16
              << " time=" << dt << "s" << std::endl;
    for (int d = 1; d <= 25; ++d) {
        if (weighted_dist[d] > 0) {
            double pct = weighted_sols > 0 ? (100.0 * (double)weighted_dist[d] / (double)weighted_sols) : 0.0;
            std::cout << "  dist=" << d << ": weighted_cnt=" << weighted_dist[d] << " (" << pct << "%)" << std::endl;
        }
    }
    return 0;
}
