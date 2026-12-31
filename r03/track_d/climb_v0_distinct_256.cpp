// Round 3 Track D: Fast exact C++17 enumerator for V0 (repeats allowed) up to M <= 127 (S2 <= 20000+).
// Uses Bitset256 (four uint64_t words, range <= 255), unordered 5-multiset indexing,
// lossless G32x{+-1} symmetry breaking, and popcount distinctness pruning.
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

struct Bitset256 {
    uint64_t w[4];
    static inline Bitset256 zero() { return {{0, 0, 0, 0}}; }
    inline void set(int pos) { w[pos >> 6] |= (uint64_t(1) << (pos & 63)); }
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline Bitset256 operator|(const Bitset256& o) const {
        return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3]}};
    }
    inline int popcount() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
               __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
    }
};

struct Tuple5 {
    int16_t v[5];
};

struct Rem3 {
    int16_t a, b, c;
};

struct V0DistinctSolver256 {
    int M;
    int S2;
    int min_dist;
    int range;
    int offset;

    std::vector<Tuple5> tuples;
    std::vector<std::vector<int>> by1;
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;
    std::vector<Bitset256> adj_mask;

    uint64_t nodes = 0;
    uint64_t solutions = 0;
    uint64_t dist_counts[26]{};
    int max_dist_seen = 0;
    std::array<int16_t, 25> best_grid{};
    std::vector<std::pair<int, std::array<int16_t, 25>>> hits;

    inline bool in_box(int x) const { return x >= -M && x <= M; }

    inline int pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        return px * (2 * range - px + 1) / 2 + (py - px);
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        int pid = pair_id(x + offset, y + offset);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        count = e - s;
        return pair_data.data() + s;
    }

    V0DistinctSolver256(int m, int s2, int min_d) : M(m), S2(s2), min_dist(min_d) {
        if (m > 127) {
            std::cerr << "Error: M=" << m << " exceeds Bitset256 capacity (127)." << std::endl;
            std::exit(2);
        }
        offset = M;
        range = 2 * M + 1;
        by1.resize(range);
        adj_mask.assign(range, Bitset256::zero());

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
                            adj_mask[pi].set(pj);
                            adj_mask[pj].set(pi);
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

    inline void check_middle_and_finish(int16_t g[25], const Bitset256& m17, const Rem3* c0_ptr, uint32_t c0_cnt) {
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

            Bitset256 m19 = m17;
            m19.set(rem_c2[0] + offset);
            m19.set(rem_c2[1] + offset);
            if (m19.popcount() + 6 < min_dist) continue;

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

                    Bitset256 m21 = m19;
                    m21.set(rem_r2[0] + offset);
                    m21.set(rem_r2[1] + offset);
                    if (m21.popcount() + 4 < min_dist) continue;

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

                            Bitset256 m23 = m21;
                            m23.set(rem_c0[0] + offset);
                            m23.set(rem_c0[1] + offset);
                            if (m23.popcount() + 2 < min_dist) continue;

                            int n_sw_c0 = (rem_c0[0] == rem_c0[1]) ? 1 : 2;
                            for (int sw_c0 = 0; sw_c0 < n_sw_c0; ++sw_c0) {
                                g[5]  = rem_c0[sw_c0];
                                g[15] = rem_c0[1 - sw_c0];

                                int x14 = -(g[5] + g[6] + g[7] + g[8]);
                                if (!in_box(x14)) continue;
                                if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x14*x14 != S2) continue;
                                Bitset256 m24 = m23;
                                m24.set(x14 + offset);
                                if (m24.popcount() + 1 < min_dist) continue;

                                int x34 = -(g[15] + g[16] + g[17] + g[18]);
                                if (!in_box(x34)) continue;
                                if (g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x34*x34 != S2) continue;
                                Bitset256 m25 = m24;
                                m25.set(x34 + offset);
                                int dist = m25.popcount();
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
            Bitset256 mask;
        };
        std::vector<CandD> cands;

        for (int x22 = 0; x22 <= M; ++x22) {
            g[12] = (int16_t)x22;
            const auto& d0_cands = by1[x22 + offset];
            if (d0_cands.empty()) continue;
            const Bitset256& adj_x22 = adj_mask[x22 + offset];

            cands.resize(d0_cands.size());
            for (size_t i = 0; i < d0_cands.size(); ++i) {
                const auto& t = tuples[d0_cands[i]];
                int ri = 0;
                bool skipped = false;
                Bitset256 m = Bitset256::zero();
                for (int k = 0; k < 5; ++k) {
                    if (!skipped && t.v[k] == x22) { skipped = true; continue; }
                    cands[i].rem[ri++] = t.v[k];
                    m.set(t.v[k] + offset);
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

                const Bitset256& adj_x00 = adj_mask[x00 + offset];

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
                    uint32_t m0 = 0;
                    for (int j = 0; j < 4; ++j) if (adj_x00.has(c1.rem[j] + offset)) m0 |= (1u << j);
                    if (__builtin_popcount(m0) < 2) continue;

                    Bitset256 m9 = c0.mask | c1.mask;
                    m9.set(x22 + offset);
                    if (m9.popcount() + 16 < min_dist) continue;

                    for (int it = 0; it < n_d0_triples; ++it) {
                        g[6]  = d0_triples[it][0];
                        g[18] = d0_triples[it][1];
                        g[24] = d0_triples[it][2];
                        const Bitset256& adj_x44 = adj_mask[g[24] + offset];

                        int16_t seen_pairs[6][2];
                        int n_seen_pairs = 0;

                        for (int i04 = 0; i04 < 3; ++i04) {
                            if (!(m0 & (1u << i04))) continue;
                            g[4] = c1.rem[i04];
                            if (!adj_x44.has(g[4] + offset)) continue;

                            uint32_t r0_cnt, c4_cnt;
                            const Rem3* r0_ptr = get_pair_begin(g[0], g[4], r0_cnt);
                            if (r0_cnt == 0) continue;
                            const Rem3* c4_ptr = get_pair_begin(g[4], g[24], c4_cnt);
                            if (c4_cnt == 0) continue;

                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                if (!(m0 & (1u << i40))) continue;
                                g[20] = c1.rem[i40];
                                if (!adj_x44.has(g[20] + offset)) continue;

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

                                Bitset256 r4_elem_mask = Bitset256::zero();
                                for (uint32_t k = 0; k < r4_cnt; ++k) {
                                    r4_elem_mask.set(r4_ptr[k].a + offset);
                                    r4_elem_mask.set(r4_ptr[k].b + offset);
                                    r4_elem_mask.set(r4_ptr[k].c + offset);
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
                                        Bitset256 m12 = m9;
                                        m12.set(r0.a + offset);
                                        m12.set(r0.b + offset);
                                        m12.set(r0.c + offset);
                                        if (m12.popcount() + 13 < min_dist) continue;

                                        for (int idx1 = 0; idx1 < 3; ++idx1) {
                                            if (idx1 > 0 && r0v[idx1] == r0v[idx1 - 1]) continue;
                                            int idx_a = (idx1 + 1) % 3;
                                            int idx_b = (idx1 + 2) % 3;
                                            bool a_adj = adj_x22.has(r0v[idx_a] + offset);
                                            bool b_adj = adj_x22.has(r0v[idx_b] + offset);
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
                                                if (!r4_elem_mask.has(cand21 + offset)) continue;

                                                Bitset256 m14 = m12;
                                                m14.set(cand11 + offset);
                                                m14.set(cand21 + offset);
                                                if (m14.popcount() + 11 < min_dist) continue;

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

                                                    bool r4a_adj = adj_x22.has(rem4[0] + offset);
                                                    bool r4b_adj = adj_x22.has(rem4[1] + offset);
                                                    if (!r4a_adj && !r4b_adj) continue;

                                                    Bitset256 m16 = m14;
                                                    m16.set(rem4[0] + offset);
                                                    m16.set(rem4[1] + offset);
                                                    if (m16.popcount() + 9 < min_dist) continue;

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

                                                            Bitset256 m17 = m16;
                                                            m17.set(x23 + offset);
                                                            if (m17.popcount() + 8 < min_dist) continue;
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
    int M = 127;
    int s2_start = 5002;
    int s2_end = 10000;
    int min_dist = 16;
    std::string out_path;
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

    std::ofstream fout;
    if (!out_path.empty()) fout.open(out_path);

    for (int s2 = s2_start; s2 <= s2_end; s2 += 2) {
        int B_s2 = (int)std::floor(std::sqrt(0.8 * s2) + 1e-9);
        int m_eff = std::min(M, B_s2);
        V0DistinctSolver256 solver(m_eff, s2, min_dist);
        solver.solve();
        total_nodes += solver.nodes;
        total_sols += solver.solutions;
        for (int d = min_dist; d <= 25; ++d) total_dist[d] += solver.dist_counts[d];
        for (const auto& h : solver.hits) {
            int d = h.first;
            if (first_s2_by_dist[d] == 0) {
                first_s2_by_dist[d] = s2;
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
