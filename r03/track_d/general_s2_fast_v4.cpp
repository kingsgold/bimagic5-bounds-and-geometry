// Round 3 Track D: v4 optimized exact single-threaded C++20 solver for general (non-symmetric) 5x5 zero-sum bimagic squares.
// Supports B <= 255 (512-bit bitmask, S2 <= 81286).
// Optimizations over v3:
//  - Stack-allocated Rem3 buffers r0_buf[3][256], r4_buf[4][256] (zero heap ops in solve()).
//  - Index bounds tightening: i04 in {0,1,2}, i40 in {1,2,3}.
//  - Lazy Bitset512 copy (used_r0 / used_r4 only constructed after cand21/cand01 passes O(1) quad + mask checks).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

struct Bitset512 {
    uint64_t w[8];
    static inline Bitset512 zero() { return {{0, 0, 0, 0, 0, 0, 0, 0}}; }
    inline void set(int pos) { w[pos >> 6] |= (uint64_t(1) << (pos & 63)); }
    inline void clear(int pos) { w[pos >> 6] &= ~(uint64_t(1) << (pos & 63)); }
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline bool overlaps(const Bitset512& o) const {
        return ((w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]) | (w[3] & o.w[3]) |
                (w[4] & o.w[4]) | (w[5] & o.w[5]) | (w[6] & o.w[6]) | (w[7] & o.w[7])) != 0;
    }
    inline Bitset512 operator|(const Bitset512& o) const {
        return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3],
                 w[4] | o.w[4], w[5] | o.w[5], w[6] | o.w[6], w[7] | o.w[7]}};
    }
};

struct Tuple5 {
    int16_t v[5];
    Bitset512 mask;
};

struct Rem3 {
    int16_t a, b, c;
};

struct CandD {
    int16_t rem[4];
    Bitset512 rem_mask;
};

struct SqTable {
    int max_val = 0;
    uint64_t qr64_mask = 0;
    std::vector<uint64_t> bits;
    std::vector<int16_t> root_tbl;

    void init(int m) {
        max_val = m;
        qr64_mask = 0;
        for (int r = 0; r < 64; ++r) qr64_mask |= (uint64_t(1) << ((r * r) & 63));
        bits.assign((m >> 6) + 2, 0);
        root_tbl.assign(m + 1, -1);
        for (int r = 0; r * r <= m; ++r) {
            int q = r * r;
            bits[q >> 6] |= (uint64_t(1) << (q & 63));
            root_tbl[q] = (int16_t)r;
        }
    }

    inline int isqrt_pos(int x) const {
        if (x <= 0 || x > max_val) return -1;
        if (!((qr64_mask >> (x & 63)) & 1ULL)) return -1;
        if (!((bits[x >> 6] >> (x & 63)) & 1ULL)) return -1;
        return root_tbl[x];
    }
};

struct SolverS2 {
    int S2;
    int B;
    int offset;
    int range;
    bool require_distinct25;
    const SqTable& sq;

    std::vector<Tuple5> tuples;
    std::vector<std::vector<int>> by1;
    std::vector<uint32_t> pair_off;
    std::vector<int32_t> row_off;
    std::vector<Rem3> pair_data;
    std::vector<Bitset512> adj_mask;

    uint64_t nodes = 0;
    uint64_t solutions = 0;
    std::array<int16_t, 25> first_sol{};

    inline bool in_box(int x) const { return x >= -B && x <= B; }

    inline int pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        return row_off[px] + py;
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        if (x == y) { count = 0; return nullptr; }
        int pid = pair_id(x + offset, y + offset);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        count = e - s;
        return pair_data.data() + s;
    }

    SolverS2(int s2, const SqTable& sq_ref, bool distinct25 = true)
        : S2(s2), require_distinct25(distinct25), sq(sq_ref) {
        double max_m2 = 0.8 * (S2 - 5);
        B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
        if (B > 255) {
            std::cerr << "Error: B=" << B << " exceeds 512-bit bitmask capacity (255)." << std::endl;
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
        by1.resize(range);
        adj_mask.assign(range, Bitset512::zero());
        row_off.resize(range);
        for (int px = 0; px < range; ++px) {
            row_off[px] = px * (2 * range - px - 1) / 2 - px - 1;
        }

        int num_pairs = range * (range - 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);

        auto floor_div = [](int a, int b) -> int {
            int q = a / b;
            int r = a % b;
            if (r != 0 && ((r < 0) != (b < 0))) --q;
            return q;
        };

        for (int a0 = -B; a0 <= -2; ++a0) {
            int a1_max = std::min(B - 3, floor_div(-a0 - 6, 4));
            int q0 = a0 * a0;
            for (int a1 = a0 + 1; a1 <= a1_max; ++a1) {
                int q1 = q0 + a1 * a1;
                if (q1 >= S2) {
                    if (a1 >= 0) break;
                    continue;
                }
                int s2_sum = a0 + a1;
                int a2_min = std::max(a1 + 1, -(s2_sum + 2 * B - 1));
                int a2_max = std::min(B - 2, floor_div(-(s2_sum + 3), 3));
                for (int a2 = a2_min; a2 <= a2_max; ++a2) {
                    int s3 = s2_sum + a2;
                    int q3 = q1 + a2 * a2;
                    if (q3 >= S2) {
                        if (a2 >= 0) break;
                        continue;
                    }
                    int disc = 2 * (S2 - q3) - s3 * s3;
                    int d = sq.isqrt_pos(disc);
                    if (d <= 0) continue;
                    if ((((-s3) - d) & 1) != 0) continue;
                    int a3 = (-s3 - d) / 2;
                    int a4 = (-s3 + d) / 2;
                    if (a3 <= a2 || a4 > B) continue;

                    Tuple5 t;
                    t.v[0] = (int16_t)a0;
                    t.v[1] = (int16_t)a1;
                    t.v[2] = (int16_t)a2;
                    t.v[3] = (int16_t)a3;
                    t.v[4] = (int16_t)a4;
                    t.mask = Bitset512::zero();
                    for (int i = 0; i < 5; ++i) t.mask.set(t.v[i] + offset);

                    int tid = (int)tuples.size();
                    tuples.push_back(t);
                    for (int i = 0; i < 5; ++i) by1[t.v[i] + offset].push_back(tid);
                    for (int i = 0; i < 5; ++i) {
                        int pi = t.v[i] + offset;
                        for (int j = i + 1; j < 5; ++j) {
                            int pj = t.v[j] + offset;
                            counts[row_off[pi] + pj]++;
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
                int pi = t.v[i] + offset;
                for (int j = i + 1; j < 5; ++j) {
                    int pj = t.v[j] + offset;
                    int16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t.v[k];
                    int pid = row_off[pi] + pj;
                    pair_data[write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline bool rem3_disjoint(const Rem3& r, const Bitset512& used) const {
        return !used.has(r.a + offset) && !used.has(r.b + offset) && !used.has(r.c + offset);
    }

    inline bool rem3_has_adj(const Rem3& r, const Bitset512& adj) const {
        return adj.has(r.a + offset) || adj.has(r.b + offset) || adj.has(r.c + offset);
    }

    inline void mark_rem3(Bitset512& used, const Rem3& r) const {
        used.set(r.a + offset);
        used.set(r.b + offset);
        used.set(r.c + offset);
    }

    inline void check_middle_and_finish(
        int16_t g[25], const Bitset512& used_r04,
        const Rem3* c0_ptr, uint32_t c0_cnt
    ) {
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

            if (require_distinct25 && (used_r04.has(rem_c2[0] + offset) || used_r04.has(rem_c2[1] + offset))) continue;
            Bitset512 used_c2 = used_r04;
            used_c2.set(rem_c2[0] + offset);
            used_c2.set(rem_c2[1] + offset);

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                g[7]  = rem_c2[sw_c2];
                g[17] = rem_c2[1 - sw_c2];

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    int16_t rem_r2[2];
                    if (r2.a == g[13]) { rem_r2[0] = r2.b; rem_r2[1] = r2.c; }
                    else if (r2.b == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.c; }
                    else if (r2.c == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.b; }
                    else continue;

                    if (require_distinct25 && (used_c2.has(rem_r2[0] + offset) || used_c2.has(rem_r2[1] + offset))) continue;
                    Bitset512 used_r2 = used_c2;
                    used_r2.set(rem_r2[0] + offset);
                    used_r2.set(rem_r2[1] + offset);

                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        g[10] = rem_r2[sw_r2];
                        g[14] = rem_r2[1 - sw_r2];

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            int16_t rem_c0[2];
                            if (c0.a == g[10]) { rem_c0[0] = c0.b; rem_c0[1] = c0.c; }
                            else if (c0.b == g[10]) { rem_c0[0] = c0.a; rem_c0[1] = c0.c; }
                            else if (c0.c == g[10]) { rem_c0[0] = c0.a; rem_c0[1] = c0.b; }
                            else continue;

                            if (require_distinct25 && (used_r2.has(rem_c0[0] + offset) || used_r2.has(rem_c0[1] + offset))) continue;
                            Bitset512 used_c0 = used_r2;
                            used_c0.set(rem_c0[0] + offset);
                            used_c0.set(rem_c0[1] + offset);

                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                g[5]  = rem_c0[sw_c0];
                                g[15] = rem_c0[1 - sw_c0];

                                int x14 = -(g[5] + g[6] + g[7] + g[8]);
                                if (!in_box(x14)) continue;
                                if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x14*x14 != S2) continue;
                                if (x14 == g[5] || x14 == g[6] || x14 == g[7] || x14 == g[8]) continue;
                                if (require_distinct25 && used_c0.has(x14 + offset)) continue;
                                g[9] = (int16_t)x14;

                                int x34 = -(g[15] + g[16] + g[17] + g[18]);
                                if (!in_box(x34)) continue;
                                if (g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x34*x34 != S2) continue;
                                if (x34 == g[15] || x34 == g[16] || x34 == g[17] || x34 == g[18]) continue;
                                if (require_distinct25 && (x34 == x14 || used_c0.has(x34 + offset))) continue;
                                g[19] = (int16_t)x34;

                                if (g[4] + g[9] + g[14] + g[19] + g[24] != 0) continue;
                                if (g[4]*g[4] + g[9]*g[9] + g[14]*g[14] + g[19]*g[19] + g[24]*g[24] != S2) continue;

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

    inline void finish_from_r0_r4(
        int16_t g[25], const Bitset512& used_r04,
        int16_t cand11,
        const Rem3* c0_ptr, uint32_t c0_cnt
    ) {
        g[11] = cand11;
        int x23 = -(g[3] + g[8] + g[18] + g[23]);
        if (!in_box(x23)) return;
        if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) return;
        if (x23 == g[3] || x23 == g[8] || x23 == g[18] || x23 == g[23]) return;
        if (x23 == g[11] || x23 == g[12]) return;
        if (require_distinct25 && used_r04.has(x23 + offset)) return;

        g[13] = (int16_t)x23;
        Bitset512 used_all = used_r04;
        used_all.set(x23 + offset);

        check_middle_and_finish(g, used_all, c0_ptr, c0_cnt);
    }

    void solve() {
        if (tuples.empty()) return;
        int16_t g[25]{};

        std::vector<CandD> cands;
        Rem3 r0_stack[3][256];
        Rem3 r4_stack[4][256];
        std::vector<Rem3> r0_heap[3], r4_heap[4];
        const Rem3* r0_ptrs[3]{};
        uint32_t r0_cnts[3]{};
        const Rem3* r4_ptrs[4]{};
        uint32_t r4_cnts[4]{};

        for (int x22 = 0; x22 <= B; ++x22) {
            g[12] = (int16_t)x22;
            const auto& d0_cands = by1[x22 + offset];
            if (require_distinct25 && d0_cands.size() < 2) continue;
            if (d0_cands.empty()) continue;

            const Bitset512& adj_x22 = adj_mask[x22 + offset];

            cands.resize(d0_cands.size());
            for (size_t i = 0; i < d0_cands.size(); ++i) {
                const auto& t = tuples[d0_cands[i]];
                int ri = 0;
                for (int k = 0; k < 5; ++k) {
                    if (t.v[k] != x22) cands[i].rem[ri++] = t.v[k];
                }
                cands[i].rem_mask = t.mask;
                cands[i].rem_mask.clear(x22 + offset);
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

                if (require_distinct25) {
                    while (start_i1 < nc && cands[start_i1].rem[0] <= x00) ++start_i1;
                } else {
                    while (start_i1 < nc && cands[start_i1].rem[0] < x00) ++start_i1;
                }
                if (start_i1 >= nc) break;

                const Bitset512& adj_x00 = adj_mask[x00 + offset];
                const Bitset512& adj_p1  = adj_mask[c0.rem[1] + offset];
                const Bitset512& adj_p2  = adj_mask[c0.rem[2] + offset];
                const Bitset512& adj_p3  = adj_mask[c0.rem[3] + offset];

                for (size_t i1 = start_i1; i1 < nc; ++i1) {
                    const CandD& c1 = cands[i1];
                    if (require_distinct25 && c1.rem_mask.overlaps(c0.rem_mask)) continue;

                    uint32_t m0 = 0;
                    for (int j = 0; j < 4; ++j) {
                        if (adj_x00.has(c1.rem[j] + offset)) m0 |= (1u << j);
                    }
                    if (__builtin_popcount(m0) < 2) continue;

                    uint32_t mk[4] = {0, 0, 0, 0};
                    for (int j = 0; j < 4; ++j) {
                        if (!(m0 & (1u << j))) continue;
                        int p = c1.rem[j] + offset;
                        if (adj_p1.has(p)) mk[1] |= (1u << j);
                        if (adj_p2.has(p)) mk[2] |= (1u << j);
                        if (adj_p3.has(p)) mk[3] |= (1u << j);
                    }
                    uint32_t m_union = mk[1] | mk[2] | mk[3];
                    if (__builtin_popcount(m_union) < 2) continue;
                    if (__builtin_popcount(mk[1]) < 2 && __builtin_popcount(mk[2]) < 2 && __builtin_popcount(mk[3]) < 2) continue;

                    Bitset512 used_d01 = c0.rem_mask | c1.rem_mask;
                    used_d01.set(x22 + offset);

                    uint32_t r0_ok_mask = 0;
                    uint32_t c0_ok_mask = 0;
                    const Rem3* c0_ptrs[4]{};
                    uint32_t c0_cnts[4]{};

                    for (int j = 0; j < 4; ++j) {
                        if (!(m_union & (1u << j))) continue;
                        uint32_t cnt;
                        const Rem3* ptr = get_pair_begin(x00, c1.rem[j], cnt);
                        if (j >= 1) {
                            c0_ptrs[j] = ptr;
                            c0_cnts[j] = cnt;
                        }

                        if (j < 3) {
                            uint32_t n_valid = 0;
                            bool any_c0 = false;
                            if (cnt <= 256) {
                                Rem3* dst = r0_stack[j];
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_disjoint(ptr[k], used_d01)) {
                                            any_c0 = true;
                                            if (rem3_has_adj(ptr[k], adj_x22)) dst[n_valid++] = ptr[k];
                                        }
                                    }
                                } else {
                                    any_c0 = (cnt > 0);
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22)) dst[n_valid++] = ptr[k];
                                    }
                                }
                                r0_ptrs[j] = dst;
                            } else {
                                r0_heap[j].clear();
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_disjoint(ptr[k], used_d01)) {
                                            any_c0 = true;
                                            if (rem3_has_adj(ptr[k], adj_x22)) r0_heap[j].push_back(ptr[k]);
                                        }
                                    }
                                } else {
                                    any_c0 = (cnt > 0);
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22)) r0_heap[j].push_back(ptr[k]);
                                    }
                                }
                                n_valid = (uint32_t)r0_heap[j].size();
                                r0_ptrs[j] = r0_heap[j].data();
                            }
                            r0_cnts[j] = n_valid;
                            if (j >= 1 && any_c0) c0_ok_mask |= (1u << j);
                            if (n_valid > 0) r0_ok_mask |= (1u << j);
                        } else {
                            // j == 3: only needed for C0 (i40)
                            bool any_c0 = false;
                            if (require_distinct25) {
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    if (rem3_disjoint(ptr[k], used_d01)) { any_c0 = true; break; }
                                }
                            } else {
                                any_c0 = (cnt > 0);
                            }
                            if (any_c0) c0_ok_mask |= (1u << 3);
                        }
                    }
                    if (!r0_ok_mask || !c0_ok_mask) continue;

                    static constexpr int k24_g6[4]  = {0, 2, 1, 1};
                    static constexpr int k24_g18[4] = {0, 3, 3, 2};

                    for (int k24 = 3; k24 >= 1; --k24) {
                        uint32_t m_k = mk[k24];
                        uint32_t m_r0_k = m_k & r0_ok_mask;
                        uint32_t m_c0_k = m_k & c0_ok_mask;
                        if (!m_r0_k || !m_c0_k || __builtin_popcount(m_r0_k | m_c0_k) < 2) continue;

                        int16_t x44 = c0.rem[k24];
                        g[24] = x44;
                        g[6]  = c0.rem[k24_g6[k24]];
                        g[18] = c0.rem[k24_g18[k24]];

                        uint32_t valid_i04_mask = 0;
                        uint32_t valid_i40_mask = 0;
                        for (int j = 0; j < 4; ++j) {
                            if (!(m_k & (1u << j))) continue;
                            bool need_c4 = (m_r0_k & (1u << j)) != 0;
                            bool need_r4 = (m_c0_k & (1u << j)) != 0;
                            if (!need_c4 && !need_r4) continue;

                            uint32_t cnt;
                            const Rem3* ptr = get_pair_begin(c1.rem[j], x44, cnt);

                            if (need_c4) {
                                bool c4_ok = false;
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_disjoint(ptr[k], used_d01)) { c4_ok = true; break; }
                                    }
                                } else {
                                    c4_ok = (cnt > 0);
                                }
                                if (c4_ok) valid_i04_mask |= (1u << j);
                            }
                            if (need_r4) {
                                uint32_t n_valid = 0;
                                if (cnt <= 256) {
                                    Rem3* dst = r4_stack[j];
                                    if (require_distinct25) {
                                        for (uint32_t k = 0; k < cnt; ++k) {
                                            if (rem3_disjoint(ptr[k], used_d01) && rem3_has_adj(ptr[k], adj_x22)) {
                                                dst[n_valid++] = ptr[k];
                                            }
                                        }
                                    } else {
                                        for (uint32_t k = 0; k < cnt; ++k) {
                                            if (rem3_has_adj(ptr[k], adj_x22)) dst[n_valid++] = ptr[k];
                                        }
                                    }
                                    r4_ptrs[j] = dst;
                                } else {
                                    r4_heap[j].clear();
                                    if (require_distinct25) {
                                        for (uint32_t k = 0; k < cnt; ++k) {
                                            if (rem3_disjoint(ptr[k], used_d01) && rem3_has_adj(ptr[k], adj_x22)) {
                                                r4_heap[j].push_back(ptr[k]);
                                            }
                                        }
                                    } else {
                                        for (uint32_t k = 0; k < cnt; ++k) {
                                            if (rem3_has_adj(ptr[k], adj_x22)) r4_heap[j].push_back(ptr[k]);
                                        }
                                    }
                                    n_valid = (uint32_t)r4_heap[j].size();
                                    r4_ptrs[j] = r4_heap[j].data();
                                }
                                r4_cnts[j] = n_valid;
                                if (n_valid > 0) valid_i40_mask |= (1u << j);
                            }
                        }
                        if (!valid_i04_mask || !valid_i40_mask) continue;

                        for (int i04 = 0; i04 < 3; ++i04) {
                            if (!(valid_i04_mask & (1u << i04))) continue;
                            g[4] = c1.rem[i04];
                            const Rem3* r0_valid_ptr = r0_ptrs[i04];
                            uint32_t r0_n = r0_cnts[i04];

                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                if (!(valid_i40_mask & (1u << i40))) continue;
                                g[20] = c1.rem[i40];
                                const Rem3* r4_valid_ptr = r4_ptrs[i40];
                                uint32_t r4_n = r4_cnts[i40];

                                const Rem3* c0_ptr = c0_ptrs[i40];
                                uint32_t c0_cnt = c0_cnts[i40];

                                int other[2], ok_idx = 0;
                                for (int q = 0; q < 4; ++q) if (q != i04 && q != i40) other[ok_idx++] = q;

                                bool r0_first = (r0_n <= r4_n);
                                Bitset512 other_elem_mask = Bitset512::zero();
                                if (r0_first) {
                                    for (uint32_t k = 0; k < r4_n; ++k) {
                                        other_elem_mask.set(r4_valid_ptr[k].a + offset);
                                        other_elem_mask.set(r4_valid_ptr[k].b + offset);
                                        other_elem_mask.set(r4_valid_ptr[k].c + offset);
                                    }
                                } else {
                                    for (uint32_t k = 0; k < r0_n; ++k) {
                                        other_elem_mask.set(r0_valid_ptr[k].a + offset);
                                        other_elem_mask.set(r0_valid_ptr[k].b + offset);
                                        other_elem_mask.set(r0_valid_ptr[k].c + offset);
                                    }
                                }

                                int sum_6_16_base = g[6];
                                int sq_6_16_base  = g[6] * g[6];

                                for (int sw = 0; sw < 2; ++sw) {
                                    g[8]  = c1.rem[other[sw]];
                                    g[16] = c1.rem[other[1 - sw]];
                                    ++nodes;

                                    int sum_6_16 = sum_6_16_base + g[16];
                                    int sq_6_16  = sq_6_16_base + g[16] * g[16];

                                    if (r0_first) {
                                        for (uint32_t ir0 = 0; ir0 < r0_n; ++ir0) {
                                            const Rem3& r0 = r0_valid_ptr[ir0];
                                            int16_t r0v[3] = {r0.a, r0.b, r0.c};

                                            for (int idx1 = 0; idx1 < 3; ++idx1) {
                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;
                                                bool a_adj = adj_x22.has(r0v[idx_a] + offset);
                                                bool b_adj = adj_x22.has(r0v[idx_b] + offset);
                                                if (!a_adj && !b_adj) continue;

                                                int16_t x01 = r0v[idx1];
                                                int s3 = x01 + sum_6_16;
                                                int q3 = x01 * x01 + sq_6_16;
                                                int disc = 2 * (S2 - q3) - s3 * s3;
                                                int d = sq.isqrt_pos(disc);
                                                if (d <= 0) continue;
                                                if ((((-s3) - d) & 1) != 0) continue;
                                                int x_lo = (-s3 - d) / 2;
                                                int x_hi = (-s3 + d) / 2;

                                                for (int dir = 0; dir < 2; ++dir) {
                                                    int cand21 = dir ? x_hi : x_lo;
                                                    int cand11 = dir ? x_lo : x_hi;
                                                    if (!in_box(cand21) || !in_box(cand11)) continue;
                                                    if (!other_elem_mask.has(cand21 + offset)) continue;
                                                    if (cand11 == x01 || cand11 == g[6] || cand11 == g[16] || cand11 == cand21) continue;
                                                    if (cand21 == x01 || cand21 == g[6] || cand21 == g[16]) continue;
                                                    if (require_distinct25) {
                                                        if (used_d01.has(cand11 + offset) || used_d01.has(cand21 + offset)) continue;
                                                        if (cand11 == r0.a || cand11 == r0.b || cand11 == r0.c) continue;
                                                        if (cand21 == r0.a || cand21 == r0.b || cand21 == r0.c) continue;
                                                    }

                                                    Bitset512 used_r0 = used_d01;
                                                    mark_rem3(used_r0, r0);
                                                    g[1]  = x01;
                                                    g[21] = (int16_t)cand21;

                                                    for (uint32_t ir4 = 0; ir4 < r4_n; ++ir4) {
                                                        const Rem3& r4 = r4_valid_ptr[ir4];
                                                        int16_t rem4[2];
                                                        if (r4.a == cand21) { rem4[0] = r4.b; rem4[1] = r4.c; }
                                                        else if (r4.b == cand21) { rem4[0] = r4.a; rem4[1] = r4.c; }
                                                        else if (r4.c == cand21) { rem4[0] = r4.a; rem4[1] = r4.b; }
                                                        else continue;

                                                        bool r4a_adj = adj_x22.has(rem4[0] + offset);
                                                        bool r4b_adj = adj_x22.has(rem4[1] + offset);
                                                        if (!r4a_adj && !r4b_adj) continue;

                                                        if (require_distinct25) {
                                                            if (used_r0.has(r4.a + offset) || used_r0.has(r4.b + offset) || used_r0.has(r4.c + offset)) continue;
                                                            if (cand11 == r4.a || cand11 == r4.b || cand11 == r4.c) continue;
                                                        }
                                                        Bitset512 used_r04 = used_r0;
                                                        mark_rem3(used_r04, r4);
                                                        used_r04.set(cand11 + offset);

                                                        for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                            if (sw0 ? !b_adj : !a_adj) continue;
                                                            g[2] = sw0 ? r0v[idx_b] : r0v[idx_a];
                                                            g[3] = sw0 ? r0v[idx_a] : r0v[idx_b];

                                                            for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                                if (sw4 ? !r4b_adj : !r4a_adj) continue;
                                                                g[22] = sw4 ? rem4[1] : rem4[0];
                                                                g[23] = sw4 ? rem4[0] : rem4[1];
                                                                if (g[22] == g[2]) continue;
                                                                finish_from_r0_r4(g, used_r04, (int16_t)cand11, c0_ptr, c0_cnt);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        for (uint32_t ir4 = 0; ir4 < r4_n; ++ir4) {
                                            const Rem3& r4 = r4_valid_ptr[ir4];
                                            int16_t r4v[3] = {r4.a, r4.b, r4.c};

                                            for (int idx1 = 0; idx1 < 3; ++idx1) {
                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;
                                                bool a_adj = adj_x22.has(r4v[idx_a] + offset);
                                                bool b_adj = adj_x22.has(r4v[idx_b] + offset);
                                                if (!a_adj && !b_adj) continue;

                                                int16_t x41 = r4v[idx1];
                                                int s3 = x41 + sum_6_16;
                                                int q3 = x41 * x41 + sq_6_16;
                                                int disc = 2 * (S2 - q3) - s3 * s3;
                                                int d = sq.isqrt_pos(disc);
                                                if (d <= 0) continue;
                                                if ((((-s3) - d) & 1) != 0) continue;
                                                int x_lo = (-s3 - d) / 2;
                                                int x_hi = (-s3 + d) / 2;

                                                for (int dir = 0; dir < 2; ++dir) {
                                                    int cand01 = dir ? x_hi : x_lo;
                                                    int cand11 = dir ? x_lo : x_hi;
                                                    if (!in_box(cand01) || !in_box(cand11)) continue;
                                                    if (!other_elem_mask.has(cand01 + offset)) continue;
                                                    if (cand11 == x41 || cand11 == g[6] || cand11 == g[16] || cand11 == cand01) continue;
                                                    if (cand01 == x41 || cand01 == g[6] || cand01 == g[16]) continue;
                                                    if (require_distinct25) {
                                                        if (used_d01.has(cand11 + offset) || used_d01.has(cand01 + offset)) continue;
                                                        if (cand11 == r4.a || cand11 == r4.b || cand11 == r4.c) continue;
                                                        if (cand01 == r4.a || cand01 == r4.b || cand01 == r4.c) continue;
                                                    }

                                                    Bitset512 used_r4 = used_d01;
                                                    mark_rem3(used_r4, r4);
                                                    g[21] = x41;
                                                    g[1]  = (int16_t)cand01;

                                                    for (uint32_t ir0 = 0; ir0 < r0_n; ++ir0) {
                                                        const Rem3& r0 = r0_valid_ptr[ir0];
                                                        int16_t rem0_2[2];
                                                        if (r0.a == cand01) { rem0_2[0] = r0.b; rem0_2[1] = r0.c; }
                                                        else if (r0.b == cand01) { rem0_2[0] = r0.a; rem0_2[1] = r0.c; }
                                                        else if (r0.c == cand01) { rem0_2[0] = r0.a; rem0_2[1] = r0.b; }
                                                        else continue;

                                                        bool r0a_adj = adj_x22.has(rem0_2[0] + offset);
                                                        bool r0b_adj = adj_x22.has(rem0_2[1] + offset);
                                                        if (!r0a_adj && !r0b_adj) continue;

                                                        if (require_distinct25) {
                                                            if (used_r4.has(r0.a + offset) || used_r4.has(r0.b + offset) || used_r4.has(r0.c + offset)) continue;
                                                            if (cand11 == r0.a || cand11 == r0.b || cand11 == r0.c) continue;
                                                        }
                                                        Bitset512 used_r04 = used_r4;
                                                        mark_rem3(used_r04, r0);
                                                        used_r04.set(cand11 + offset);

                                                        for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                            if (sw4 ? !b_adj : !a_adj) continue;
                                                            g[22] = sw4 ? r4v[idx_b] : r4v[idx_a];
                                                            g[23] = sw4 ? r4v[idx_a] : r4v[idx_b];

                                                            for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                                if (sw0 ? !r0b_adj : !r0a_adj) continue;
                                                                g[2] = sw0 ? rem0_2[1] : rem0_2[0];
                                                                g[3] = sw0 ? rem0_2[0] : rem0_2[1];
                                                                if (g[22] == g[2]) continue;
                                                                finish_from_r0_r4(g, used_r04, (int16_t)cand11, c0_ptr, c0_cnt);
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
    SqTable sq;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        sq.init(200);
        SolverS2 test(10, sq, false);
        test.solve();
        std::cout << "SELF_TEST S2=10 (repeats allowed): tuples=" << test.tuples.size()
                  << " nodes=" << test.nodes << " solutions=" << test.solutions << std::endl;
        return test.solutions == 36 ? 0 : 1;
    }

    int s2_start = 36002;
    int s2_end = 42000;
    int print_every = 500;
    if (argc >= 3) {
        s2_start = std::atoi(argv[1]);
        s2_end = std::atoi(argv[2]);
    }
    if (argc >= 4) print_every = std::atoi(argv[3]);
    if (s2_start % 2 != 0) ++s2_start;

    sq.init(2 * s2_end + 100);

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t total_nodes = 0;
    uint64_t total_tuples = 0;
    for (int s2 = s2_start; s2 <= s2_end; s2 += 2) {
        auto t0 = std::chrono::steady_clock::now();
        SolverS2 solver(s2, sq, true);
        solver.solve();
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        total_nodes += solver.nodes;
        total_tuples += solver.tuples.size();
        if (((s2 - s2_start) / 2) % print_every == 0 || s2 == s2_end || solver.solutions > 0) {
            std::cout << "S2=" << s2 << " B=" << solver.B
                      << " tuples=" << solver.tuples.size()
                      << " nodes=" << solver.nodes
                      << " sols=" << solver.solutions
                      << " time=" << dt << "s" << std::endl;
        }
        if (solver.solutions > 0) {
            std::cout << "FOUND_SOLUTION_GRID:" << std::endl;
            for (int r = 0; r < 5; ++r) {
                for (int c = 0; c < 5; ++c) std::cout << (int)solver.first_sol[5 * r + c] << " ";
                std::cout << std::endl;
            }
            return 0;
        }
    }
    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "EXHAUSTED_ALL S2 in [" << s2_start << ", " << s2_end << "] (even): 0 solutions, total_nodes="
              << total_nodes << ", total_tuples=" << total_tuples << ", total_time=" << dt_all << "s" << std::endl;
    return 0;
}
