// Track D Mission 4: Exact single-threaded C++ solver for general (non-symmetric) 5x5 zero-sum bimagic squares.
// Exhausts all S2 from S2_start to S2_end (even integers >= 260), proving exact lower bound on min(S2).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

struct Tuple5 {
    int8_t v[5];
    uint64_t mask;
};

struct Rem3 {
    int8_t a, b, c;
    uint64_t mask;
};

struct Rem2 {
    int8_t a, b;
    uint64_t mask;
};

struct SolverS2 {
    int S2;
    int B;
    int offset;
    int range;
    bool require_distinct25;

    std::vector<Tuple5> tuples;
    // by1[x] -> indices in tuples containing x
    std::vector<std::vector<int>> by1;
    // by2[x * range + y] -> list of Rem3 (remaining 3 elements when x, y are fixed)
    std::vector<std::vector<Rem3>> by2;

    uint64_t nodes = 0;
    uint64_t solutions = 0;
    std::array<int8_t, 25> first_sol{};

    inline uint64_t bit_of(int x) const {
        return uint64_t(1) << (x + offset);
    }

    inline bool in_box(int x) const {
        return x >= -B && x <= B;
    }

    SolverS2(int s2, bool distinct25 = true) : S2(s2), require_distinct25(distinct25) {
        // Exact line bound: for any entry M in a 5-tuple of distinct integers with sum=0, sum_sq=S2,
        // the other 4 distinct integers sum to -M, so their sum of squares >= (-M)^2/4 + 5.
        // Thus 5/4 * M^2 + 5 <= S2 => M^2 <= 4/5 * (S2 - 5).
        double max_m2 = 0.8 * (S2 - 5);
        B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
        if (B > 30) {
            std::cerr << "Error: B=" << B << " exceeds 64-bit bitmask capacity (30)." << std::endl;
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;

        by1.resize(range);
        by2.resize(range * range);

        // Enumerate all sorted 5-tuples a0 < a1 < a2 < a3 < a4 in [-B, B] with sum=0, sum_sq=S2
        for (int a0 = -B; a0 <= B; ++a0) {
            for (int a1 = a0 + 1; a1 <= B; ++a1) {
                for (int a2 = a1 + 1; a2 <= B; ++a2) {
                    int s3 = a0 + a1 + a2;
                    int q3 = a0 * a0 + a1 * a1 + a2 * a2;
                    if (q3 >= S2) break;
                    // Need a3 < a4, a3 > a2, a3 + a4 = -s3, a3^2 + a4^2 = S2 - q3
                    int target_s = -s3;
                    int target_q = S2 - q3;
                    // 2*a3^2 + 2*s3*a3 + s3^2 - target_q = 0
                    // (a4 - a3)^2 = 2*target_q - target_s^2
                    int disc = 2 * target_q - target_s * target_s;
                    if (disc <= 0) continue;
                    int d = (int)std::llround(std::sqrt((double)disc));
                    if (d * d != disc) continue;
                    if (((target_s - d) & 1) != 0) continue;
                    int a3 = (target_s - d) / 2;
                    int a4 = (target_s + d) / 2;
                    if (a3 <= a2 || a4 > B) continue;
                    Tuple5 t;
                    t.v[0] = (int8_t)a0;
                    t.v[1] = (int8_t)a1;
                    t.v[2] = (int8_t)a2;
                    t.v[3] = (int8_t)a3;
                    t.v[4] = (int8_t)a4;
                    t.mask = bit_of(a0) | bit_of(a1) | bit_of(a2) | bit_of(a3) | bit_of(a4);
                    int tid = (int)tuples.size();
                    tuples.push_back(t);

                    for (int i = 0; i < 5; ++i) {
                        by1[t.v[i] + offset].push_back(tid);
                    }
                    for (int i = 0; i < 5; ++i) {
                        for (int j = i + 1; j < 5; ++j) {
                            int8_t rem[3];
                            int idx = 0;
                            for (int k = 0; k < 5; ++k) {
                                if (k != i && k != j) rem[idx++] = t.v[k];
                            }
                            uint64_t rmask = bit_of(rem[0]) | bit_of(rem[1]) | bit_of(rem[2]);
                            int x = t.v[i] + offset;
                            int y = t.v[j] + offset;
                            by2[x * range + y].push_back({rem[0], rem[1], rem[2], rmask});
                            by2[y * range + x].push_back({rem[0], rem[1], rem[2], rmask});
                        }
                    }
                }
            }
        }
    }

    // Check if (a, b) with remaining 3rd fixed element c is valid from by2[x][y]
    void solve() {
        if (tuples.empty()) return;
        int8_t g[25]{};

        // Symmetry breaking (exact 64x reduction via G32 x {+1,-1}):
        // 1. x22 >= 0
        // 2. x00 = min(Orbit 1), where Orbit 1 = {x00, x04, x11, x13, x31, x33, x40, x44}
        // 3. x11 < x33 (via swap 1 <-> 3 in Stab(0,0))
        // 4. x04 < x40 (via transpose in Stab(0,0))
        // Note: if !require_distinct25 (self-test), allow <= instead of < for Orbit 1 ties.

        for (int x22 = 0; x22 <= B; ++x22) {
            uint64_t b22 = bit_of(x22);
            g[12] = (int8_t)x22;

            const auto& d0_cands = by1[x22 + offset];
            for (int tid0 : d0_cands) {
                const auto& t0 = tuples[tid0];
                // Extract the 4 entries other than x22
                int8_t rem0[4];
                int ri = 0;
                for (int k = 0; k < 5; ++k) {
                    if (t0.v[k] != x22) rem0[ri++] = t0.v[k];
                }
                // rem0 is sorted: rem0[0] < rem0[1] < rem0[2] < rem0[3]
                // Since x00 = min(Orbit 1), x00 MUST be rem0[0]!
                int8_t x00 = rem0[0];
                g[0] = x00;
                uint64_t used_d0 = t0.mask;

                // Remaining 3 entries rem0[1..3] go to (1,1), (3,3), (4,4) with x11 < x33:
                // 3 choices out of 6!
                static constexpr int perm3_lt[3][3] = {
                    {1, 2, 3}, // x11=rem0[1], x33=rem0[2], x44=rem0[3]
                    {1, 3, 2}, // x11=rem0[1], x33=rem0[3], x44=rem0[2]
                    {2, 3, 1}, // x11=rem0[2], x33=rem0[3], x44=rem0[1]
                };

                for (int p0 = 0; p0 < 3; ++p0) {
                    g[6]  = rem0[perm3_lt[p0][0]];
                    g[18] = rem0[perm3_lt[p0][1]];
                    g[24] = rem0[perm3_lt[p0][2]];

                    // Step 2: D1 containing x22, disjoint from rem0 (if distinct25)
                    for (int tid1 : d0_cands) {
                        const auto& t1 = tuples[tid1];
                        if (require_distinct25 && ((t1.mask & (used_d0 ^ b22)) != 0)) continue;
                        int8_t rem1[4];
                        int rj = 0;
                        for (int k = 0; k < 5; ++k) {
                            if (t1.v[k] != x22) rem1[rj++] = t1.v[k];
                        }
                        // Since x00 = min(Orbit 1), rem1[0] > x00 (or >= if !distinct25)
                        if (require_distinct25 ? (rem1[0] <= x00) : (rem1[0] < x00)) continue;

                        uint64_t used_d01 = used_d0 | t1.mask;

                        // Assign rem1[0..3] to (0,4)=g[4], (4,0)=g[20], (1,3)=g[8], (3,1)=g[16]
                        // with g[4] < g[20] (or <= if !distinct25): 12 permutations!
                        for (int i04 = 0; i04 < 4; ++i04) {
                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                // Note: rem1 is sorted, so i04 < i40 guarantees rem1[i04] < rem1[i40]!
                                g[4] = rem1[i04];
                                g[20] = rem1[i40];
                                int other[2], ok_idx = 0;
                                for (int q = 0; q < 4; ++q) {
                                    if (q != i04 && q != i40) other[ok_idx++] = q;
                                }
                                for (int sw = 0; sw < 2; ++sw) {
                                    g[8]  = rem1[other[sw]];
                                    g[16] = rem1[other[1 - sw]];
                                    ++nodes;

                                    // Step 3: R0 has g[0]=(0,0) and g[4]=(0,4) fixed
                                    const auto& r0_list = by2[(g[0] + offset) * range + (g[4] + offset)];
                                    for (const auto& r0 : r0_list) {
                                        if (require_distinct25 && ((r0.mask & used_d01) != 0)) continue;
                                        uint64_t used_r0 = used_d01 | r0.mask;
                                        int8_t cand_r0[3] = {r0.a, r0.b, r0.c};
                                        static constexpr int p3[6][3] = {
                                            {0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}
                                        };
                                        for (int pr0 = 0; pr0 < 6; ++pr0) {
                                            g[1] = cand_r0[p3[pr0][0]];
                                            g[2] = cand_r0[p3[pr0][1]];
                                            g[3] = cand_r0[p3[pr0][2]];

                                            // Step 4: C2 has g[2]=(0,2) and g[12]=(2,2) fixed
                                            if (g[2] == g[12]) continue;
                                            const auto& c2_list = by2[(g[2] + offset) * range + (g[12] + offset)];
                                            for (const auto& c2 : c2_list) {
                                                if (require_distinct25 && ((c2.mask & used_r0) != 0)) continue;
                                                uint64_t used_c2 = used_r0 | c2.mask;
                                                int8_t cand_c2[3] = {c2.a, c2.b, c2.c};
                                                for (int pc2 = 0; pc2 < 6; ++pc2) {
                                                    g[7]  = cand_c2[p3[pc2][0]];
                                                    g[17] = cand_c2[p3[pc2][1]];
                                                    g[22] = cand_c2[p3[pc2][2]];

                                                    // Step 5: R4 has g[20]=(4,0), g[24]=(4,4), AND g[22]=(4,2) fixed!
                                                    const auto& r4_list = by2[(g[20] + offset) * range + (g[24] + offset)];
                                                    uint64_t b22_r4 = bit_of(g[22]);
                                                    for (const auto& r4 : r4_list) {
                                                        if ((r4.mask & b22_r4) == 0) continue;
                                                        uint64_t rem2_mask = r4.mask ^ b22_r4;
                                                        if (require_distinct25 && ((rem2_mask & used_c2) != 0)) continue;
                                                        uint64_t used_r4 = used_c2 | rem2_mask;
                                                        int8_t rem_r4[2];
                                                        int r4i = 0;
                                                        if (r4.a != g[22]) rem_r4[r4i++] = r4.a;
                                                        if (r4.b != g[22]) rem_r4[r4i++] = r4.b;
                                                        if (r4.c != g[22]) rem_r4[r4i++] = r4.c;

                                                        for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                            g[21] = rem_r4[sw4];
                                                            g[23] = rem_r4[1 - sw4];

                                                            // Step 6: C1 has g[1], g[6], g[16], g[21] fixed -> g[11]=(2,1) forced!
                                                            int x21 = -(g[1] + g[6] + g[16] + g[21]);
                                                            if (!in_box(x21)) continue;
                                                            if (g[1]*g[1] + g[6]*g[6] + x21*x21 + g[16]*g[16] + g[21]*g[21] != S2) continue;
                                                            uint64_t b_x21 = bit_of(x21);
                                                            if (require_distinct25 && ((used_r4 & b_x21) != 0)) continue;
                                                            // Also check distinctness within C1 if !require_distinct25
                                                            if (x21 == g[1] || x21 == g[6] || x21 == g[16] || x21 == g[21]) continue;
                                                            g[11] = (int8_t)x21;
                                                            uint64_t used_c1 = used_r4 | b_x21;

                                                            // Step 7: C3 has g[3], g[8], g[18], g[23] fixed -> g[13]=(2,3) forced!
                                                            int x23 = -(g[3] + g[8] + g[18] + g[23]);
                                                            if (!in_box(x23)) continue;
                                                            if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) continue;
                                                            uint64_t b_x23 = bit_of(x23);
                                                            if (require_distinct25 && ((used_c1 & b_x23) != 0)) continue;
                                                            if (x23 == g[3] || x23 == g[8] || x23 == g[18] || x23 == g[23]) continue;
                                                            g[13] = (int8_t)x23;
                                                            uint64_t used_c3 = used_c1 | b_x23;

                                                            // Step 8: R2 has g[11], g[12], g[13] fixed!
                                                            if (g[11] == g[12]) continue;
                                                            const auto& r2_list = by2[(g[11] + offset) * range + (g[12] + offset)];
                                                            uint64_t b_g13 = bit_of(g[13]);
                                                            for (const auto& r2 : r2_list) {
                                                                if ((r2.mask & b_g13) == 0) continue;
                                                                uint64_t rem_r2_mask = r2.mask ^ b_g13;
                                                                if (require_distinct25 && ((rem_r2_mask & used_c3) != 0)) continue;
                                                                uint64_t used_r2 = used_c3 | rem_r2_mask;
                                                                int8_t rem_r2[2];
                                                                int r2i = 0;
                                                                if (r2.a != g[13]) rem_r2[r2i++] = r2.a;
                                                                if (r2.b != g[13]) rem_r2[r2i++] = r2.b;
                                                                if (r2.c != g[13]) rem_r2[r2i++] = r2.c;

                                                                for (int sw2 = 0; sw2 < 2; ++sw2) {
                                                                    g[10] = rem_r2[sw2];
                                                                    g[14] = rem_r2[1 - sw2];

                                                                    // Step 9: C0 has g[0], g[10], g[20] fixed!
                                                                    const auto& c0_list = by2[(g[0] + offset) * range + (g[20] + offset)];
                                                                    uint64_t b_g10 = bit_of(g[10]);
                                                                    for (const auto& c0 : c0_list) {
                                                                        if ((c0.mask & b_g10) == 0) continue;
                                                                        uint64_t rem_c0_mask = c0.mask ^ b_g10;
                                                                        if (require_distinct25 && ((rem_c0_mask & used_r2) != 0)) continue;
                                                                        uint64_t used_c0 = used_r2 | rem_c0_mask;
                                                                        int8_t rem_c0[2];
                                                                        int c0i = 0;
                                                                        if (c0.a != g[10]) rem_c0[c0i++] = c0.a;
                                                                        if (c0.b != g[10]) rem_c0[c0i++] = c0.b;
                                                                        if (c0.c != g[10]) rem_c0[c0i++] = c0.c;

                                                                        for (int swc = 0; swc < 2; ++swc) {
                                                                            g[5]  = rem_c0[swc];
                                                                            g[15] = rem_c0[1 - swc];

                                                                            // Step 10: R1 forces g[9] = (1,4)
                                                                            int x14 = -(g[5] + g[6] + g[7] + g[8]);
                                                                            if (!in_box(x14)) continue;
                                                                            if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x14*x14 != S2) continue;
                                                                            uint64_t b_x14 = bit_of(x14);
                                                                            if (require_distinct25 && ((used_c0 & b_x14) != 0)) continue;
                                                                            if (x14 == g[5] || x14 == g[6] || x14 == g[7] || x14 == g[8]) continue;
                                                                            g[9] = (int8_t)x14;
                                                                            uint64_t used_r1 = used_c0 | b_x14;

                                                                            // Step 11: R3 forces g[19] = (3,4)
                                                                            int x34 = -(g[15] + g[16] + g[17] + g[18]);
                                                                            if (!in_box(x34)) continue;
                                                                            if (g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x34*x34 != S2) continue;
                                                                            uint64_t b_x34 = bit_of(x34);
                                                                            if (require_distinct25 && ((used_r1 & b_x34) != 0)) continue;
                                                                            if (x34 == g[15] || x34 == g[16] || x34 == g[17] || x34 == g[18]) continue;
                                                                            g[19] = (int8_t)x34;

                                                                            // Step 12: Check C4 (g[4], g[9], g[14], g[19], g[24])
                                                                            if (g[4] + g[9] + g[14] + g[19] + g[24] != 0) continue;
                                                                            if (g[4]*g[4] + g[9]*g[9] + g[14]*g[14] + g[19]*g[19] + g[24]*g[24] != S2) continue;

                                                                            // Solution found!
                                                                            if (solutions == 0) {
                                                                                for (int q = 0; q < 25; ++q) first_sol[q] = g[q];
                                                                            }
                                                                            ++solutions;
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
    }
};

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        // Test at S2=10 with repeats allowed: must find diagonal Latin square on {-2,-1,0,1,2}!
        SolverS2 test(10, false);
        test.solve();
        std::cout << "SELF_TEST S2=10 (repeats allowed): tuples=" << test.tuples.size()
                  << " nodes=" << test.nodes << " solutions=" << test.solutions << std::endl;
        if (test.solutions == 0) {
            std::cerr << "SELF_TEST FAILED!" << std::endl;
            return 1;
        }
        std::cout << "Sample S2=10 grid:" << std::endl;
        for (int r = 0; r < 5; ++r) {
            for (int c = 0; c < 5; ++c) std::cout << (int)test.first_sol[5*r+c] << " ";
            std::cout << std::endl;
        }
        return 0;
    }

    int s2_start = 260;
    int s2_end = 340;
    if (argc >= 3) {
        s2_start = std::atoi(argv[1]);
        s2_end = std::atoi(argv[2]);
    }
    if (s2_start % 2 != 0) ++s2_start;

    auto t_all0 = std::chrono::steady_clock::now();
    for (int s2 = s2_start; s2 <= s2_end; s2 += 2) {
        auto t0 = std::chrono::steady_clock::now();
        SolverS2 solver(s2, true);
        solver.solve();
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "S2=" << s2 << " B=" << solver.B
                  << " tuples=" << solver.tuples.size()
                  << " nodes=" << solver.nodes
                  << " sols=" << solver.solutions
                  << " time=" << dt << "s" << std::endl;
        if (solver.solutions > 0) {
            std::cout << "FOUND_SOLUTION_GRID:" << std::endl;
            for (int r = 0; r < 5; ++r) {
                for (int c = 0; c < 5; ++c) std::cout << (int)solver.first_sol[5*r+c] << " ";
                std::cout << std::endl;
            }
            return 0;
        }
    }
    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "EXHAUSTED_ALL S2 in [" << s2_start << ", " << s2_end << "] (even): 0 solutions, total_time=" << dt_all << "s" << std::endl;
    return 0;
}
