// Round 3 Track D: Fast exact C++17 enumerator for V0 (repeats allowed) to climb the distinctness ladder beyond D12.
// Uses unordered 5-multiset indexing + lossless G32x{+-1} symmetry breaking + 64-bit distinctness pruning.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Tuple5 {
    int16_t v[5];
};

struct Rem3 {
    int16_t a, b, c;
};

struct V0DistinctSolver {
    int M;
    int S2;
    int min_dist;
    int range;
    int offset;

    std::vector<Tuple5> tuples;
    std::vector<std::vector<int>> by1;
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;
    std::vector<uint64_t> adj_mask; // works for M <= 31 (range <= 63)

    uint64_t nodes = 0;
    uint64_t solutions = 0;
    uint64_t dist_counts[26]{};
    int max_dist_seen = 0;
    std::array<int16_t, 25> best_grid{};
    int best_s2 = 0;
    std::vector<std::pair<int, std::array<int16_t, 25>>> hits;

    inline bool in_box(int x) const { return x >= -M && x <= M; }

    inline int pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        // Symmetric half-table WITH diagonal (px <= py):
        // row px has (range - px) entries: py in [px, range - 1]
        return px * (2 * range - px + 1) / 2 + (py - px);
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        int pid = pair_id(x + offset, y + offset);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        count = e - s;
        return pair_data.data() + s;
    }

    inline uint64_t bit(int x) const { return uint64_t(1) << (x + offset); }

    V0DistinctSolver(int m, int s2, int min_d) : M(m), S2(s2), min_dist(min_d) {
        offset = M;
        range = 2 * M + 1;
        by1.resize(range);
        adj_mask.assign(range, 0ULL);

        int num_pairs = range * (range + 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);

        for (int a0 = -M; a0 <= 0; ++a0) {
            for (int a1 = a0; a1 <= M; ++a1) {
                int q1 = a0 * a0 + a1 * a1;
                if (q1 > S2) { if (a1 >= 0) break; continue; }
                for (int a2 = a1; a2 <= M; ++a2) {
                    int s3 = a0 + a1 + a2;
                    int q3 = q1 + a2 * a2;
                    if (q3 > S2) { if (a2 >= 0) break; continue; }
                    int disc = 2 * (S2 - q3) - s3 * s3;
                    if (disc < 0) continue;
                    int d = (int)std::llround(std::sqrt((double)disc));
                    if (d * d != disc) continue;
                    if ((((-s3) - d) & 1) != 0) continue;
                    int a3 = (-s3 - d) / 2;
                    int a4 = (-s3 + d) / 2;
                    if (a3 < a2 || a4 > M) continue;

                    Tuple5 t{{(int16_t)a0, (int16_t)a1, (int16_t)a2, (int16_t)a3, (int16_t)a4}};
                    int tid = (int)tuples.size();
                    tuples.push_back(t);

                    for (int i = 0; i < 5; ++i) {
                        if (i > 0 && t.v[i] == t.v[i - 1]) continue;
                        by1[t.v[i] + offset].push_back(tid);
                    }
                    for (int i = 0; i < 5; ++i) {
                        if (i > 0 && t.v[i] == t.v[i - 1]) continue;
                        int pi = t.v[i] + offset;
                        for (int j = i + 1; j < 5; ++j) {
                            if (j > i + 1 && t.v[j] == t.v[j - 1]) continue;
                            int pj = t.v[j] + offset;
                            counts[pair_id(pi, pj)]++;
                            adj_mask[pi] |= (uint64_t(1) << pj);
                            adj_mask[pj] |= (uint64_t(1) << pi);
                        }
                    }
                }
            }
        }

        pair_off.resize(num_pairs + 1, 0);
        for (int i = 0; i < num_pairs; ++i) pair_off[i + 1] = pair_off[i] + counts[i];
        pair_data.resize(pair_off[num_pairs]);
        std::vector<uint32_t> write_pos = pair_off;

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t.v[i] == t.v[i - 1]) continue;
                int pi = t.v[i] + offset;
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && t.v[j] == t.v[j - 1]) continue;
                    int pj = t.v[j] + offset;
                    int16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t.v[k];
                    int pid = pair_id(pi, pj);
                    pair_data[write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline void check_middle_and_finish(int16_t g[25], uint64_t m17, const Rem3* c0_ptr, uint32_t c0_cnt) {
        uint32_t c2_cnt;
        const Rem3* c2_ptr = get_pair_begin(g[2], g[12], c2_cnt);
        if (c2_cnt == 0) return;

        uint32_t r2_cnt;
        const Rem3* r2_ptr = get_pair_begin(g[11], g[12], r2_cnt);
        if (r2_cnt == 0) return;

        for (uint32_t ic2 = 0; ic2 < c2_cnt; ++ic2) {
            const Rem3& c2 = c2_ptr[ic2];
            int16_t rem_c2[2];
            if (c2.a == g[22]) { rem_c2[0] = c2.b; rem_c2[1] = c2.c; }
            else if (c2.b == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.c; }
            else if (c2.c == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.b; }
            else continue;

            uint64_t m19 = m17 | bit(rem_c2[0]) | bit(rem_c2[1]);
            if (__builtin_popcountll(m19) + 6 < min_dist) continue;

            int n_sw_c2 = (rem_c2[0] == rem_c2[1]) ? 1 : 2;
            for (int sw_c2 = 0; sw_c2 < n_sw_c2; ++sw_c2) {
                g[7]  = rem_c2[sw_c2];
                g[17] = rem_c2[1 - sw_c2];

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    int16_t rem_r2[2];
                    if (r2.a == g[13]) { rem_r2[0] = r2.b; rem_r2[1] = r2.c; }
                    else if (r2.b == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.c; }
                    else if (r2.c == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.b; }
                    else continue;

                    uint64_t m21 = m19 | bit(rem_r2[0]) | bit(rem_r2[1]);
                    if (__builtin_popcountll(m21) + 4 < min_dist) continue;

                    int n_sw_r2 = (rem_r2[0] == rem_r2[1]) ? 1 : 2;
                    for (int sw_r2 = 0; sw_r2 < n_sw_r2; ++sw_r2) {
                        g[10] = rem_r2[sw_r2];
                        g[14] = rem_r2[1 - sw_r2];

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            int16_t rem_c0[2];
                            if (c0.a == g[10]) { rem_c0[0] = c0.b; rem_c0[1] = c0.c; }
                            else if (c0.b == g[10]) { rem_c0[0] = c0.a; rem_c0[1] = c0.c; }
                            else if (c0.c == g[10]) { rem_c0[0] = c0.a; rem_c0[1] = c0.b; }
                            else continue;

                            uint64_t m23 = m21 | bit(rem_c0[0]) | bit(rem_c0[1]);
                            if (__builtin_popcountll(m23) + 2 < min_dist) continue;

                            int n_sw_c0 = (rem_c0[0] == rem_c0[1]) ? 1 : 2;
                            for (int sw_c0 = 0; sw_c0 < n_sw_c0; ++sw_c0) {
                                g[5]  = rem_c0[sw_c0];
                                g[15] = rem_c0[1 - sw_c0];

                                int x14 = -(g[5] + g[6] + g[7] + g[8]);
                                if (!in_box(x14)) continue;
                                if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x14*x14 != S2) continue;
                                uint64_t m24 = m23 | bit(x14);
                                if (__builtin_popcountll(m24) + 1 < min_dist) continue;

                                int x34 = -(g[15] + g[16] + g[17] + g[18]);
                                if (!in_box(x34)) continue;
                                if (g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x34*x34 != S2) continue;
                                uint64_t m25 = m24 | bit(x34);
                                int dist = __builtin_popcountll(m25);
                                if (dist < min_dist) continue;

                                if (g[4] + x14 + g[14] + x34 + g[24] != 0) continue;
                                if (g[4]*g[4] + x14*x14 + g[14]*g[14] + x34*x34 + g[24]*g[24] != S2) continue;

                                g[9] = (int16_t)x14;
                                g[19] = (int16_t)x34;
                                ++solutions;
                                dist_counts[dist]++;
                                if (dist > max_dist_seen) {
                                    max_dist_seen = dist;
                                    for (int q = 0; q < 25; ++q) best_grid[q] = g[q];
                                    best_s2 = S2;
                                }
                                if (dist >= min_dist) {
                                    std::array<int16_t, 25> arr;
                                    for (int q = 0; q < 25; ++q) arr[q] = g[q];
                                    hits.push_back({dist, arr});
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    void solve() {
        if (tuples.empty()) return;
        int16_t g[25]{};

        struct CandD {
            int16_t rem[4];
            uint64_t mask;
        };
        std::vector<CandD> cands;

        for (int x22 = 0; x22 <= M; ++x22) {
            g[12] = (int16_t)x22;
            const auto& d0_cands = by1[x22 + offset];
            if (d0_cands.empty()) continue;
            uint64_t adj_x22 = adj_mask[x22 + offset];

            cands.resize(d0_cands.size());
            for (size_t i = 0; i < d0_cands.size(); ++i) {
                const auto& t = tuples[d0_cands[i]];
                int ri = 0;
                bool skipped = false;
                uint64_t m = 0;
                for (int k = 0; k < 5; ++k) {
                    if (!skipped && t.v[k] == x22) { skipped = true; continue; }
                    cands[i].rem[ri++] = t.v[k];
                    m |= bit(t.v[k]);
                }
                cands[i].mask = m;
            }
            std::sort(cands.begin(), cands.end(), [](const CandD& a, const CandD& b) {
                return a.rem[0] < b.rem[0];
            });

            size_t nc = cands.size();
            size_t start_i1 = 0;
            for (size_t i0 = 0; i0 < nc; ++i0) {
                const CandD& c0 = cands[i0];
                int16_t x00 = c0.rem[0];
                g[0] = x00;
                while (start_i1 < nc && cands[start_i1].rem[0] < x00) ++start_i1;

                uint64_t adj_x00 = adj_mask[x00 + offset];

                // Deduplicate (g[6], g[18], g[24]) with g[6] <= g[18] from c0.rem[1..3]
                int16_t d0_triples[3][3];
                int n_d0_triples = 0;
                static constexpr int perm3_le[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};
                for (int p0 = 0; p0 < 3; ++p0) {
                    int16_t a = c0.rem[perm3_le[p0][0]];
                    int16_t b = c0.rem[perm3_le[p0][1]];
                    int16_t c = c0.rem[perm3_le[p0][2]];
                    bool dup = false;
                    for (int q = 0; q < n_d0_triples; ++q) {
                        if (d0_triples[q][0] == a && d0_triples[q][1] == b && d0_triples[q][2] == c) {
                            dup = true; break;
                        }
                    }
                    if (!dup) {
                        d0_triples[n_d0_triples][0] = a;
                        d0_triples[n_d0_triples][1] = b;
                        d0_triples[n_d0_triples][2] = c;
                        n_d0_triples++;
                    }
                }

                for (size_t i1 = start_i1; i1 < nc; ++i1) {
                    const CandD& c1 = cands[i1];
                    // Quick check: at least 2 indices in c1.rem[0..3] must be adjacent to x00
                    uint32_t m0 = 0;
                    for (int j = 0; j < 4; ++j) if (adj_x00 & bit(c1.rem[j])) m0 |= (1u << j);
                    if (__builtin_popcount(m0) < 2) continue;

                    uint64_t m9 = c0.mask | c1.mask | bit(x22);
                    if (__builtin_popcountll(m9) + 16 < min_dist) continue;

                    for (int it = 0; it < n_d0_triples; ++it) {
                        g[6]  = d0_triples[it][0];
                        g[18] = d0_triples[it][1];
                        g[24] = d0_triples[it][2];
                        uint64_t adj_x44 = adj_mask[g[24] + offset];

                        // Deduplicate (i04, i40) with i04 < i40
                        int16_t seen_pairs[6][2];
                        int n_seen_pairs = 0;

                        for (int i04 = 0; i04 < 3; ++i04) {
                            if (!(m0 & (1u << i04))) continue;
                            g[4] = c1.rem[i04];
                            if (!(adj_x44 & bit(g[4]))) continue;

                            uint32_t r0_cnt, c4_cnt;
                            const Rem3* r0_ptr = get_pair_begin(g[0], g[4], r0_cnt);
                            if (r0_cnt == 0) continue;
                            const Rem3* c4_ptr = get_pair_begin(g[4], g[24], c4_cnt);
                            if (c4_cnt == 0) continue;

                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                if (!(m0 & (1u << i40))) continue;
                                g[20] = c1.rem[i40];
                                if (!(adj_x44 & bit(g[20]))) continue;

                                bool pdup = false;
                                for (int q = 0; q < n_seen_pairs; ++q) {
                                    if (seen_pairs[q][0] == g[4] && seen_pairs[q][1] == g[20]) { pdup = true; break; }
                                }
                                if (pdup) continue;
                                seen_pairs[n_seen_pairs][0] = g[4];
                                seen_pairs[n_seen_pairs][1] = g[20];
                                n_seen_pairs++;

                                uint32_t r4_cnt, c0_cnt;
                                const Rem3* r4_ptr = get_pair_begin(g[20], g[24], r4_cnt);
                                if (r4_cnt == 0) continue;
                                const Rem3* c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);
                                if (c0_cnt == 0) continue;

                                int other[2], ok_idx = 0;
                                for (int q = 0; q < 4; ++q) if (q != i04 && q != i40) other[ok_idx++] = q;
                                int n_sw = (c1.rem[other[0]] == c1.rem[other[1]]) ? 1 : 2;

                                uint64_t r4_elem_mask = 0;
                                for (uint32_t k = 0; k < r4_cnt; ++k) {
                                    r4_elem_mask |= bit(r4_ptr[k].a) | bit(r4_ptr[k].b) | bit(r4_ptr[k].c);
                                }

                                for (int sw = 0; sw < n_sw; ++sw) {
                                    g[8]  = c1.rem[other[sw]];
                                    g[16] = c1.rem[other[1 - sw]];
                                    ++nodes;

                                    int sum_6_16 = g[6] + g[16];
                                    int sq_6_16  = g[6]*g[6] + g[16]*g[16];

                                    for (uint32_t ir0 = 0; ir0 < r0_cnt; ++ir0) {
                                        const Rem3& r0 = r0_ptr[ir0];
                                        int16_t r0v[3] = {r0.a, r0.b, r0.c};
                                        uint64_t m12 = m9 | bit(r0.a) | bit(r0.b) | bit(r0.c);
                                        if (__builtin_popcountll(m12) + 13 < min_dist) continue;

                                        for (int idx1 = 0; idx1 < 3; ++idx1) {
                                            if (idx1 > 0 && r0v[idx1] == r0v[idx1 - 1]) continue;
                                            int idx_a = (idx1 + 1) % 3;
                                            int idx_b = (idx1 + 2) % 3;
                                            bool a_adj = (adj_x22 & bit(r0v[idx_a])) != 0;
                                            bool b_adj = (adj_x22 & bit(r0v[idx_b])) != 0;
                                            if (!a_adj && !b_adj) continue;

                                            int16_t x01 = r0v[idx1];
                                            int s3 = x01 + sum_6_16;
                                            int q3 = x01*x01 + sq_6_16;
                                            int disc = 2 * (S2 - q3) - s3 * s3;
                                            if (disc < 0) continue;
                                            int d = (int)std::llround(std::sqrt((double)disc));
                                            if (d * d != disc) continue;
                                            if ((((-s3) - d) & 1) != 0) continue;
                                            int x_lo = (-s3 - d) / 2;
                                            int x_hi = (-s3 + d) / 2;
                                            int n_dir = (x_lo == x_hi) ? 1 : 2;

                                            for (int dir = 0; dir < n_dir; ++dir) {
                                                int cand21 = dir ? x_hi : x_lo;
                                                int cand11 = dir ? x_lo : x_hi;
                                                if (!in_box(cand21) || !in_box(cand11)) continue;
                                                if (!(r4_elem_mask & bit(cand21))) continue;

                                                uint64_t m14 = m12 | bit(cand11) | bit(cand21);
                                                if (__builtin_popcountll(m14) + 11 < min_dist) continue;

                                                g[1]  = x01;
                                                g[21] = (int16_t)cand21;
                                                g[11] = (int16_t)cand11;

                                                for (uint32_t ir4 = 0; ir4 < r4_cnt; ++ir4) {
                                                    const Rem3& r4 = r4_ptr[ir4];
                                                    int16_t rem4[2];
                                                    if (r4.a == cand21) { rem4[0] = r4.b; rem4[1] = r4.c; }
                                                    else if (r4.b == cand21) { rem4[0] = r4.a; rem4[1] = r4.c; }
                                                    else if (r4.c == cand21) { rem4[0] = r4.a; rem4[1] = r4.b; }
                                                    else continue;

                                                    bool r4a_adj = (adj_x22 & bit(rem4[0])) != 0;
                                                    bool r4b_adj = (adj_x22 & bit(rem4[1])) != 0;
                                                    if (!r4a_adj && !r4b_adj) continue;

                                                    uint64_t m16 = m14 | bit(rem4[0]) | bit(rem4[1]);
                                                    if (__builtin_popcountll(m16) + 9 < min_dist) continue;

                                                    int n_sw0 = (r0v[idx_a] == r0v[idx_b]) ? 1 : 2;
                                                    int n_sw4 = (rem4[0] == rem4[1]) ? 1 : 2;
                                                    for (int sw0 = 0; sw0 < n_sw0; ++sw0) {
                                                        if (sw0 ? !b_adj : !a_adj) continue;
                                                        g[2] = sw0 ? r0v[idx_b] : r0v[idx_a];
                                                        g[3] = sw0 ? r0v[idx_a] : r0v[idx_b];

                                                        for (int sw4 = 0; sw4 < n_sw4; ++sw4) {
                                                            if (sw4 ? !r4b_adj : !r4a_adj) continue;
                                                            g[22] = sw4 ? rem4[1] : rem4[0];
                                                            g[23] = sw4 ? rem4[0] : rem4[1];

                                                            int x23 = -(g[3] + g[8] + g[18] + g[23]);
                                                            if (!in_box(x23)) continue;
                                                            if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) continue;

                                                            uint64_t m17 = m16 | bit(x23);
                                                            if (__builtin_popcountll(m17) + 8 < min_dist) continue;
                                                            g[13] = (int16_t)x23;
                                                            check_middle_and_finish(g, m17, c0_ptr, c0_cnt);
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
    int M = 16;
    int s2_start = 126;
    int s2_end = 350;
    int min_dist = 13;
    std::string out_path;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        // Check M=9, S2=124, min_dist=12 (must recover D12) and M=5, S2=2..100, min_dist=6 (must recover all dist>=6)
        V0DistinctSolver d12_test(9, 124, 12);
        d12_test.solve();
        uint64_t m5_sols = 0, m5_d8 = 0;
        for (int s2 = 2; s2 <= 100; s2 += 2) {
            V0DistinctSolver m5(5, s2, 6);
            m5.solve();
            m5_sols += m5.solutions;
            m5_d8 += m5.dist_counts[8];
        }
        std::cout << "SELF_TEST D12(M=9,S2=124,d>=12): sols=" << d12_test.solutions
                  << " max_dist=" << d12_test.max_dist_seen
                  << " | M<=5(d>=6): sols=" << m5_sols << " d8=" << m5_d8 << std::endl;
        return (d12_test.max_dist_seen == 12 && d12_test.solutions >= 1 && m5_d8 >= 1) ? 0 : 1;
    }

    if (argc >= 5) {
        M = std::atoi(argv[1]);
        s2_start = std::atoi(argv[2]);
        s2_end = std::atoi(argv[3]);
        min_dist = std::atoi(argv[4]);
    }
    if (argc >= 6) out_path = argv[5];
    if (s2_start % 2 != 0) ++s2_start;

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total_nodes = 0, total_sols = 0;
    uint64_t total_dist[26]{};
    int global_max_dist = 0;
    int first_s2_by_dist[26]{};
    std::array<int16_t, 25> best_by_dist[26]{};

    std::ofstream fout;
    if (!out_path.empty()) fout.open(out_path);

    for (int s2 = s2_start; s2 <= s2_end; s2 += 2) {
        V0DistinctSolver solver(M, s2, min_dist);
        solver.solve();
        total_nodes += solver.nodes;
        total_sols += solver.solutions;
        for (int d = min_dist; d <= 25; ++d) total_dist[d] += solver.dist_counts[d];
        for (const auto& h : solver.hits) {
            int d = h.first;
            if (first_s2_by_dist[d] == 0) {
                first_s2_by_dist[d] = s2;
                best_by_dist[d] = h.second;
                std::cout << "NEW_DIST_RECORD dist=" << d << " at S2=" << s2 << ":";
                for (int q = 0; q < 25; ++q) std::cout << " " << h.second[q];
                std::cout << std::endl;
            }
            if (!out_path.empty()) {
                fout << s2 << " " << d;
                for (int q = 0; q < 25; ++q) fout << " " << h.second[q];
                fout << "\n";
            }
        }
        if (solver.max_dist_seen > global_max_dist) global_max_dist = solver.max_dist_seen;
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "DONE M<=" << M << " S2 in [" << s2_start << ", " << s2_end << "] min_dist=" << min_dist
              << " nodes=" << total_nodes << " sols=" << total_sols
              << " max_dist=" << global_max_dist << " time=" << dt << "s" << std::endl;
    for (int d = min_dist; d <= 25; ++d) {
        if (total_dist[d] > 0) {
            std::cout << "  dist=" << d << ": count=" << total_dist[d] << " first_S2=" << first_s2_by_dist[d] << std::endl;
        }
    }
    return 0;
}
