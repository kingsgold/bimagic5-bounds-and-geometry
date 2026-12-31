// Round 4 Track D: v5 lossless X-skeleton upgraded exact single-threaded C++20 solver
// for general (non-symmetric) 5x5 zero-sum bimagic squares.
// Adaptive BitsetN<NWORDS>:
//   NWORDS=8  (512-bit,  B <= 255, S2 <=  81,924)
//   NWORDS=12 (768-bit,  B <= 383, S2 <= 184,324)
//   NWORDS=16 (1024-bit, B <= 511, S2 <= 327,684)
// Features:
//   - Batch tuple generation across S2 windows (eliminates redundant (a0,a1,a2) loops)
//   - Stack buffers, pre-k24 R0/C0 caching, dynamic min(r0,r4) quadratic solve
//   - Exact 8-line X-skeleton pruning (R0, R4, C0, C4, R1, R3, C1, C3) + bitmask filters
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

template <int NWORDS>
struct BitsetN {
    uint64_t w[NWORDS];
    static inline BitsetN zero() {
        BitsetN b{};
        return b;
    }
    inline void set(int pos) { w[pos >> 6] |= (uint64_t(1) << (pos & 63)); }
    inline void clear(int pos) { w[pos >> 6] &= ~(uint64_t(1) << (pos & 63)); }
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline bool overlaps(const BitsetN& o) const {
        uint64_t acc = 0;
        for (int i = 0; i < NWORDS; ++i) acc |= (w[i] & o.w[i]);
        return acc != 0;
    }
    inline BitsetN operator|(const BitsetN& o) const {
        BitsetN r;
        for (int i = 0; i < NWORDS; ++i) r.w[i] = w[i] | o.w[i];
        return r;
    }
};

struct Tuple5 {
    int16_t v[5];
};

struct Rem3 {
    int16_t a, b, c;
};

static inline int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

static inline int compute_B(int s2) {
    double max_m2 = 0.8 * (s2 - 5);
    return max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
}

// Generate exact Tuple5 lists for all even s2 in [s2_lo, s2_hi] in a single (a0,a1,a2) sweep.
static void generate_batch_tuples(int s2_lo, int s2_hi, std::vector<std::vector<Tuple5>>& out_tuples) {
    int n_s2 = (s2_hi - s2_lo) / 2 + 1;
    out_tuples.assign(n_s2, {});
    int B_max = compute_B(s2_hi);

    std::vector<int> B_tbl(n_s2);
    for (int i = 0; i < n_s2; ++i) B_tbl[i] = compute_B(s2_lo + 2 * i);

    for (int a0 = -B_max; a0 <= -2; ++a0) {
        int a1_max = std::min(B_max - 3, floor_div(-a0 - 6, 4));
        int q0 = a0 * a0;
        for (int a1 = a0 + 1; a1 <= a1_max; ++a1) {
            int q1 = q0 + a1 * a1;
            if (q1 >= s2_hi) {
                if (a1 >= 0) break;
                continue;
            }
            int s2_sum = a0 + a1;
            int a2_min = std::max(a1 + 1, -(s2_sum + 2 * B_max - 1));
            int a2_max = std::min(B_max - 2, floor_div(-(s2_sum + 3), 3));
            for (int a2 = a2_min; a2 <= a2_max; ++a2) {
                int s3 = s2_sum + a2;
                int q3 = q1 + a2 * a2;
                if (q3 >= s2_hi) {
                    if (a2 >= 0) break;
                    continue;
                }
                int disc_hi = 2 * (s2_hi - q3) - s3 * s3;
                if (disc_hi <= 0) continue;

                // Bounds on d = a4 - a3 > 0:
                // a3 = (-s3 - d)/2 >= a2 + 1  => d <= -s3 - 2*a2 - 2
                // a4 = (-s3 + d)/2 <= B_max   => d <= 2*B_max + s3
                int d_cap = std::min(-s3 - 2 * a2 - 2, 2 * B_max + s3);
                if (d_cap < 1) continue;

                int d_max = (int)std::floor(std::sqrt((double)disc_hi) + 1e-9);
                if ((int64_t)(d_max + 1) * (d_max + 1) <= disc_hi) ++d_max;
                while ((int64_t)d_max * d_max > disc_hi) --d_max;
                if (d_max > d_cap) d_max = d_cap;
                if (d_max < 1) continue;

                int disc_lo = 2 * (s2_lo - q3) - s3 * s3;
                int d_min = 1;
                if (disc_lo > 1) {
                    d_min = (int)std::ceil(std::sqrt((double)disc_lo) - 1e-9);
                    while ((int64_t)(d_min - 1) * (d_min - 1) >= disc_lo) --d_min;
                    while ((int64_t)d_min * d_min < disc_lo) ++d_min;
                }
                if (d_min > d_max) continue;

                int par = (-s3) & 1;
                if ((d_min & 1) != par) ++d_min;
                for (int d = d_min; d <= d_max; d += 2) {
                    int a3 = (-s3 - d) / 2;
                    int a4 = (-s3 + d) / 2;
                    int s2 = q3 + a3 * a3 + a4 * a4;
                    int idx = (s2 - s2_lo) >> 1;
                    int Bi = B_tbl[idx];
                    if (a0 >= -Bi && a4 <= Bi) {
                        out_tuples[idx].push_back({{(int16_t)a0, (int16_t)a1, (int16_t)a2, (int16_t)a3, (int16_t)a4}});
                    }
                }
            }
        }
    }
}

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

template <int NWORDS>
struct SolverS2 {
    using BS = BitsetN<NWORDS>;
    struct CandD {
        int16_t rem[4];
        BS rem_mask;
    };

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
    std::vector<BS> adj_mask;

    uint64_t nodes = 0;
    uint64_t skels_checked = 0;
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

    SolverS2(int s2, const SqTable& sq_ref, std::vector<Tuple5>&& pre_tuples, bool distinct25 = true)
        : S2(s2), require_distinct25(distinct25), sq(sq_ref), tuples(std::move(pre_tuples)) {
        B = compute_B(S2);
        int max_b = NWORDS * 32 - 1;
        if (B > max_b) {
            std::cerr << "Error: B=" << B << " exceeds Bitset" << (NWORDS * 64)
                      << " capacity (" << max_b << ")." << std::endl;
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
        by1.resize(range);
        adj_mask.assign(range, BS::zero());
        row_off.resize(range);
        for (int px = 0; px < range; ++px) {
            row_off[px] = px * (2 * range - px - 1) / 2 - px - 1;
        }

        int num_pairs = range * (range - 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);

        for (int tid = 0; tid < (int)tuples.size(); ++tid) {
            const auto& t = tuples[tid];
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

    inline bool rem3_disjoint(const Rem3& r, const BS& used) const {
        return !used.has(r.a + offset) && !used.has(r.b + offset) && !used.has(r.c + offset);
    }

    inline bool rem3_has_adj(const Rem3& r, const BS& adj) const {
        return adj.has(r.a + offset) || adj.has(r.b + offset) || adj.has(r.c + offset);
    }

    inline void mark_rem3(BS& used, const Rem3& r) const {
        used.set(r.a + offset);
        used.set(r.b + offset);
        used.set(r.c + offset);
    }

    inline bool rem3_matches_3masks(const Rem3& r, const BS& m1, const BS& m2, const BS& m3) const {
        int pa = r.a + offset, pb = r.b + offset, pc = r.c + offset;
        if (m1.has(pa) && ((m2.has(pb) && m3.has(pc)) || (m2.has(pc) && m3.has(pb)))) return true;
        if (m1.has(pb) && ((m2.has(pa) && m3.has(pc)) || (m2.has(pc) && m3.has(pa)))) return true;
        if (m1.has(pc) && ((m2.has(pa) && m3.has(pb)) || (m2.has(pb) && m3.has(pa)))) return true;
        return false;
    }

    inline bool build_line_mask(const Rem3* ptr, uint32_t cnt, const BS& used, const BS& adj_x22, BS& out_mask) const {
        out_mask = BS::zero();
        bool any = false;
        if (require_distinct25) {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& r = ptr[k];
                if (rem3_disjoint(r, used) && rem3_has_adj(r, adj_x22)) {
                    out_mask.set(r.a + offset);
                    out_mask.set(r.b + offset);
                    out_mask.set(r.c + offset);
                    any = true;
                }
            }
        } else {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& r = ptr[k];
                if (rem3_has_adj(r, adj_x22)) {
                    out_mask.set(r.a + offset);
                    out_mask.set(r.b + offset);
                    out_mask.set(r.c + offset);
                    any = true;
                }
            }
        }
        return any;
    }

    inline void check_middle_and_finish(
        int16_t g[25], const BS& used_r04,
        const BS& r1_mask, const BS& r3_mask, const BS& c0_mask,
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

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                int16_t x7 = rem_c2[sw_c2];
                int16_t x17 = rem_c2[1 - sw_c2];
                if (!r1_mask.has(x7 + offset) || !r3_mask.has(x17 + offset)) continue;

                g[7] = x7;
                g[17] = x17;
                BS used_c2 = used_r04;
                used_c2.set(x7 + offset);
                used_c2.set(x17 + offset);

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    int16_t rem_r2[2];
                    if (r2.a == g[13]) { rem_r2[0] = r2.b; rem_r2[1] = r2.c; }
                    else if (r2.b == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.c; }
                    else if (r2.c == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.b; }
                    else continue;

                    if (require_distinct25 && (used_c2.has(rem_r2[0] + offset) || used_c2.has(rem_r2[1] + offset))) continue;

                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        int16_t x10 = rem_r2[sw_r2];
                        int16_t x14 = rem_r2[1 - sw_r2];
                        if (!c0_mask.has(x10 + offset)) continue;

                        g[10] = x10;
                        g[14] = x14;
                        BS used_r2 = used_c2;
                        used_r2.set(x10 + offset);
                        used_r2.set(x14 + offset);

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            int16_t rem_c0[2];
                            if (c0.a == x10) { rem_c0[0] = c0.b; rem_c0[1] = c0.c; }
                            else if (c0.b == x10) { rem_c0[0] = c0.a; rem_c0[1] = c0.c; }
                            else if (c0.c == x10) { rem_c0[0] = c0.a; rem_c0[1] = c0.b; }
                            else continue;

                            if (require_distinct25 && (used_r2.has(rem_c0[0] + offset) || used_r2.has(rem_c0[1] + offset))) continue;

                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                int16_t x5 = rem_c0[sw_c0];
                                int16_t x15 = rem_c0[1 - sw_c0];
                                if (!r1_mask.has(x5 + offset) || !r3_mask.has(x15 + offset)) continue;

                                g[5] = x5;
                                g[15] = x15;

                                int x9 = -(x5 + g[6] + x7 + g[8]);
                                if (!in_box(x9)) continue;
                                if (x5*x5 + g[6]*g[6] + x7*x7 + g[8]*g[8] + x9*x9 != S2) continue;
                                if (x9 == x5 || x9 == g[6] || x9 == x7 || x9 == g[8]) continue;
                                if (require_distinct25 && (x9 == x15 || used_r2.has(x9 + offset))) continue;
                                g[9] = (int16_t)x9;

                                int x19 = -(x15 + g[16] + x17 + g[18]);
                                if (!in_box(x19)) continue;
                                if (x15*x15 + g[16]*g[16] + x17*x17 + g[18]*g[18] + x19*x19 != S2) continue;
                                if (x19 == x15 || x19 == g[16] || x19 == x17 || x19 == g[18]) continue;
                                if (require_distinct25 && (x19 == x9 || x19 == x5 || used_r2.has(x19 + offset))) continue;
                                g[19] = (int16_t)x19;

                                if (g[4] + x9 + x14 + x19 + g[24] != 0) continue;
                                if (g[4]*g[4] + x9*x9 + x14*x14 + x19*x19 + g[24]*g[24] != S2) continue;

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
        int16_t g[25], const BS& used_r04,
        int16_t cand11,
        const BS& adj_x22,
        const BS& r1_mask, const BS& r3_mask, const BS& c0_mask,
        const Rem3* c0_ptr, uint32_t c0_cnt
    ) {
        g[11] = cand11;
        int x23 = -(g[3] + g[8] + g[18] + g[23]);
        if (!in_box(x23)) return;
        if (!adj_x22.has(x23 + offset)) return;
        if (!adj_mask[cand11 + offset].has(x23 + offset)) return;
        if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) return;
        if (x23 == g[3] || x23 == g[8] || x23 == g[18] || x23 == g[23]) return;
        if (x23 == g[11] || x23 == g[12]) return;
        if (require_distinct25 && used_r04.has(x23 + offset)) return;

        g[13] = (int16_t)x23;
        BS used_all = used_r04;
        used_all.set(x23 + offset);

        check_middle_and_finish(g, used_all, r1_mask, r3_mask, c0_mask, c0_ptr, c0_cnt);
    }

    void solve() {
        if (tuples.empty()) return;
        int16_t g[25]{};

        std::vector<CandD> cands;
        Rem3 r0_stack[3][256];
        Rem3 r4_stack[4][256];
        Rem3 c0_stack[256];
        Rem3 r0_skel_stack[256];
        Rem3 r4_skel_stack[256];
        std::vector<Rem3> r0_heap[3], r4_heap[4], c0_heap, r0_skel_heap, r4_skel_heap;
        const Rem3* r0_ptrs[3]{};
        uint32_t r0_cnts[3]{};
        const Rem3* r4_ptrs[4]{};
        uint32_t r4_cnts[4]{};

        for (int x22 = 0; x22 <= B; ++x22) {
            g[12] = (int16_t)x22;
            const auto& d0_cands = by1[x22 + offset];
            if (require_distinct25 && d0_cands.size() < 2) continue;
            if (d0_cands.empty()) continue;

            const BS& adj_x22 = adj_mask[x22 + offset];

            cands.resize(d0_cands.size());
            for (size_t i = 0; i < d0_cands.size(); ++i) {
                const auto& t = tuples[d0_cands[i]];
                int ri = 0;
                BS rm = BS::zero();
                for (int k = 0; k < 5; ++k) {
                    if (t.v[k] != x22) {
                        cands[i].rem[ri++] = t.v[k];
                        rm.set(t.v[k] + offset);
                    }
                }
                cands[i].rem_mask = rm;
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

                const BS& adj_p0 = adj_mask[c0.rem[0] + offset];
                const BS& adj_p1 = adj_mask[c0.rem[1] + offset];
                const BS& adj_p2 = adj_mask[c0.rem[2] + offset];
                const BS& adj_p3 = adj_mask[c0.rem[3] + offset];

                for (size_t i1 = start_i1; i1 < nc; ++i1) {
                    const CandD& c1 = cands[i1];
                    if (require_distinct25 && c1.rem_mask.overlaps(c0.rem_mask)) continue;

                    uint32_t mk[4] = {0, 0, 0, 0};
                    for (int j = 0; j < 4; ++j) {
                        int p = c1.rem[j] + offset;
                        if (adj_p0.has(p)) mk[0] |= (1u << j);
                    }
                    if (__builtin_popcount(mk[0]) < 2) continue;

                    for (int j = 0; j < 4; ++j) {
                        int p = c1.rem[j] + offset;
                        if (adj_p1.has(p)) mk[1] |= (1u << j);
                        if (adj_p2.has(p)) mk[2] |= (1u << j);
                        if (adj_p3.has(p)) mk[3] |= (1u << j);
                    }

                    uint32_t m_corners = mk[0] & (mk[1] | mk[2] | mk[3]);
                    if (__builtin_popcount(m_corners) < 2) continue;

                    BS used_d01 = c0.rem_mask | c1.rem_mask;
                    used_d01.set(x22 + offset);

                    uint32_t r0_ok_mask = 0;
                    uint32_t c0_ok_mask = 0;
                    const Rem3* c0_ptrs[4]{};
                    uint32_t c0_cnts[4]{};

                    for (int j = 0; j < 4; ++j) {
                        if (!(m_corners & (1u << j))) continue;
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
                                        if (rem3_disjoint(ptr[k], used_d01) && rem3_has_adj(ptr[k], adj_x22)) {
                                            any_c0 = true;
                                            dst[n_valid++] = ptr[k];
                                        }
                                    }
                                } else {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22)) {
                                            any_c0 = true;
                                            dst[n_valid++] = ptr[k];
                                        }
                                    }
                                }
                                r0_ptrs[j] = dst;
                            } else {
                                r0_heap[j].clear();
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_disjoint(ptr[k], used_d01) && rem3_has_adj(ptr[k], adj_x22)) {
                                            any_c0 = true;
                                            r0_heap[j].push_back(ptr[k]);
                                        }
                                    }
                                } else {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22)) {
                                            any_c0 = true;
                                            r0_heap[j].push_back(ptr[k]);
                                        }
                                    }
                                }
                                n_valid = (uint32_t)r0_heap[j].size();
                                r0_ptrs[j] = r0_heap[j].data();
                            }
                            r0_cnts[j] = n_valid;
                            if (j >= 1 && any_c0) c0_ok_mask |= (1u << j);
                            if (n_valid > 0) r0_ok_mask |= (1u << j);
                        } else {
                            bool any_c0 = false;
                            if (require_distinct25) {
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    if (rem3_disjoint(ptr[k], used_d01) && rem3_has_adj(ptr[k], adj_x22)) {
                                        any_c0 = true;
                                        break;
                                    }
                                }
                            } else {
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    if (rem3_has_adj(ptr[k], adj_x22)) {
                                        any_c0 = true;
                                        break;
                                    }
                                }
                            }
                            if (any_c0) c0_ok_mask |= (1u << 3);
                        }
                    }
                    if (!r0_ok_mask || !c0_ok_mask) continue;

                    static constexpr int k24_g6[4]  = {0, 2, 1, 1};
                    static constexpr int k24_g18[4] = {0, 3, 3, 2};

                    for (int k24 = 3; k24 >= 1; --k24) {
                        int ka = k24_g6[k24];
                        int kb = k24_g18[k24];
                        uint32_t m_k = mk[0] & mk[k24];
                        uint32_t m_in = mk[ka] & mk[kb];
                        if (__builtin_popcount(m_k) < 2 || __builtin_popcount(m_in) < 2) continue;
                        if ((m_k | m_in) != 0xFu) continue;

                        uint32_t m_r0_k = m_k & r0_ok_mask;
                        uint32_t m_c0_k = m_k & c0_ok_mask;
                        if (!m_r0_k || !m_c0_k || __builtin_popcount(m_r0_k | m_c0_k) < 2) continue;

                        int16_t x44 = c0.rem[k24];
                        g[24] = x44;
                        g[6]  = c0.rem[ka];
                        g[18] = c0.rem[kb];

                        uint32_t valid_i04_mask = 0;
                        uint32_t valid_i40_mask = 0;
                        const Rem3* c4_ptrs[3]{};
                        uint32_t c4_cnts[3]{};

                        for (int j = 0; j < 4; ++j) {
                            if (!(m_k & (1u << j))) continue;
                            bool need_c4 = (m_r0_k & (1u << j)) != 0;
                            bool need_r4 = (m_c0_k & (1u << j)) != 0;
                            if (!need_c4 && !need_r4) continue;

                            uint32_t cnt;
                            const Rem3* ptr = get_pair_begin(c1.rem[j], x44, cnt);

                            if (need_c4) {
                                c4_ptrs[j] = ptr;
                                c4_cnts[j] = cnt;
                                bool c4_ok = false;
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_disjoint(ptr[k], used_d01) && rem3_has_adj(ptr[k], adj_x22)) {
                                            c4_ok = true;
                                            break;
                                        }
                                    }
                                } else {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22)) {
                                            c4_ok = true;
                                            break;
                                        }
                                    }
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
                            const Rem3* r0_base_ptr = r0_ptrs[i04];
                            uint32_t r0_base_n = r0_cnts[i04];
                            const Rem3* c4_ptr = c4_ptrs[i04];
                            uint32_t c4_cnt = c4_cnts[i04];

                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                if (!(valid_i40_mask & (1u << i40))) continue;
                                int other[2], ok_idx = 0;
                                for (int q = 0; q < 4; ++q) if (q != i04 && q != i40) other[ok_idx++] = q;
                                if (!(m_in & (1u << other[0])) || !(m_in & (1u << other[1]))) continue;

                                g[20] = c1.rem[i40];
                                const Rem3* r4_base_ptr = r4_ptrs[i40];
                                uint32_t r4_base_n = r4_cnts[i40];
                                const Rem3* c0_base_ptr = c0_ptrs[i40];
                                uint32_t c0_base_cnt = c0_cnts[i40];

                                for (int sw = 0; sw < 2; ++sw) {
                                    g[8]  = c1.rem[other[sw]];
                                    g[16] = c1.rem[other[1 - sw]];
                                    ++skels_checked;

                                    uint32_t c1_cnt, c3_cnt, r1_cnt, r3_cnt;
                                    const Rem3* c1_ptr = get_pair_begin(g[6], g[16], c1_cnt);
                                    if (c1_cnt == 0) continue;
                                    const Rem3* c3_ptr = get_pair_begin(g[8], g[18], c3_cnt);
                                    if (c3_cnt == 0) continue;
                                    const Rem3* r1_ptr = get_pair_begin(g[6], g[8], r1_cnt);
                                    if (r1_cnt == 0) continue;
                                    const Rem3* r3_ptr = get_pair_begin(g[16], g[18], r3_cnt);
                                    if (r3_cnt == 0) continue;

                                    BS c1_mask, c3_mask, r1_mask, r3_mask;
                                    if (!build_line_mask(c1_ptr, c1_cnt, used_d01, adj_x22, c1_mask)) continue;
                                    if (!build_line_mask(c3_ptr, c3_cnt, used_d01, adj_x22, c3_mask)) continue;
                                    if (!build_line_mask(r1_ptr, r1_cnt, used_d01, adj_x22, r1_mask)) continue;
                                    if (!build_line_mask(r3_ptr, r3_cnt, used_d01, adj_x22, r3_mask)) continue;

                                    BS c0_mask = BS::zero();
                                    uint32_t c0_n = 0;
                                    const Rem3* c0_ptr = nullptr;
                                    if (c0_base_cnt <= 256) {
                                        for (uint32_t k = 0; k < c0_base_cnt; ++k) {
                                            const Rem3& r = c0_base_ptr[k];
                                            if (require_distinct25 && !rem3_disjoint(r, used_d01)) continue;
                                            if (rem3_matches_3masks(r, adj_x22, r1_mask, r3_mask)) {
                                                c0_stack[c0_n++] = r;
                                                c0_mask.set(r.a + offset);
                                                c0_mask.set(r.b + offset);
                                                c0_mask.set(r.c + offset);
                                            }
                                        }
                                        c0_ptr = c0_stack;
                                    } else {
                                        c0_heap.clear();
                                        for (uint32_t k = 0; k < c0_base_cnt; ++k) {
                                            const Rem3& r = c0_base_ptr[k];
                                            if (require_distinct25 && !rem3_disjoint(r, used_d01)) continue;
                                            if (rem3_matches_3masks(r, adj_x22, r1_mask, r3_mask)) {
                                                c0_heap.push_back(r);
                                                c0_mask.set(r.a + offset);
                                                c0_mask.set(r.b + offset);
                                                c0_mask.set(r.c + offset);
                                            }
                                        }
                                        c0_n = (uint32_t)c0_heap.size();
                                        c0_ptr = c0_heap.data();
                                    }
                                    if (c0_n == 0) continue;

                                    bool c4_ok = false;
                                    for (uint32_t k = 0; k < c4_cnt; ++k) {
                                        const Rem3& r = c4_ptr[k];
                                        if (require_distinct25 && !rem3_disjoint(r, used_d01)) continue;
                                        if (rem3_matches_3masks(r, adj_x22, r1_mask, r3_mask)) {
                                            c4_ok = true;
                                            break;
                                        }
                                    }
                                    if (!c4_ok) continue;

                                    uint32_t r0_n = 0;
                                    const Rem3* r0_valid_ptr = nullptr;
                                    if (r0_base_n <= 256) {
                                        for (uint32_t k = 0; k < r0_base_n; ++k) {
                                            if (rem3_matches_3masks(r0_base_ptr[k], c1_mask, adj_x22, c3_mask)) {
                                                r0_skel_stack[r0_n++] = r0_base_ptr[k];
                                            }
                                        }
                                        r0_valid_ptr = r0_skel_stack;
                                    } else {
                                        r0_skel_heap.clear();
                                        for (uint32_t k = 0; k < r0_base_n; ++k) {
                                            if (rem3_matches_3masks(r0_base_ptr[k], c1_mask, adj_x22, c3_mask)) {
                                                r0_skel_heap.push_back(r0_base_ptr[k]);
                                            }
                                        }
                                        r0_n = (uint32_t)r0_skel_heap.size();
                                        r0_valid_ptr = r0_skel_heap.data();
                                    }
                                    if (r0_n == 0) continue;

                                    uint32_t r4_n = 0;
                                    const Rem3* r4_valid_ptr = nullptr;
                                    if (r4_base_n <= 256) {
                                        for (uint32_t k = 0; k < r4_base_n; ++k) {
                                            if (rem3_matches_3masks(r4_base_ptr[k], c1_mask, adj_x22, c3_mask)) {
                                                r4_skel_stack[r4_n++] = r4_base_ptr[k];
                                            }
                                        }
                                        r4_valid_ptr = r4_skel_stack;
                                    } else {
                                        r4_skel_heap.clear();
                                        for (uint32_t k = 0; k < r4_base_n; ++k) {
                                            if (rem3_matches_3masks(r4_base_ptr[k], c1_mask, adj_x22, c3_mask)) {
                                                r4_skel_heap.push_back(r4_base_ptr[k]);
                                            }
                                        }
                                        r4_n = (uint32_t)r4_skel_heap.size();
                                        r4_valid_ptr = r4_skel_heap.data();
                                    }
                                    if (r4_n == 0) continue;

                                    ++nodes;

                                    bool r0_first = (r0_n <= r4_n);
                                    BS other_elem_mask = BS::zero();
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

                                    int sum_6_16 = g[6] + g[16];
                                    int sq_6_16  = g[6] * g[6] + g[16] * g[16];

                                    if (r0_first) {
                                        for (uint32_t ir0 = 0; ir0 < r0_n; ++ir0) {
                                            const Rem3& r0 = r0_valid_ptr[ir0];
                                            int16_t r0v[3] = {r0.a, r0.b, r0.c};

                                            for (int idx1 = 0; idx1 < 3; ++idx1) {
                                                int16_t x01 = r0v[idx1];
                                                if (!c1_mask.has(x01 + offset)) continue;

                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;
                                                int16_t va = r0v[idx_a], vb = r0v[idx_b];
                                                bool ab_ok = adj_x22.has(va + offset) && c3_mask.has(vb + offset);
                                                bool ba_ok = adj_x22.has(vb + offset) && c3_mask.has(va + offset);
                                                if (!ab_ok && !ba_ok) continue;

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
                                                    if (!adj_x22.has(cand11 + offset)) continue;
                                                    if (cand11 == x01 || cand11 == g[6] || cand11 == g[16] || cand11 == cand21) continue;
                                                    if (cand21 == x01 || cand21 == g[6] || cand21 == g[16]) continue;
                                                    if (require_distinct25) {
                                                        if (used_d01.has(cand11 + offset) || used_d01.has(cand21 + offset)) continue;
                                                        if (cand11 == r0.a || cand11 == r0.b || cand11 == r0.c) continue;
                                                        if (cand21 == r0.a || cand21 == r0.b || cand21 == r0.c) continue;
                                                    }

                                                    BS used_r0 = used_d01;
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

                                                        bool r4_01 = adj_x22.has(rem4[0] + offset) && c3_mask.has(rem4[1] + offset);
                                                        bool r4_10 = adj_x22.has(rem4[1] + offset) && c3_mask.has(rem4[0] + offset);
                                                        if (!r4_01 && !r4_10) continue;

                                                        if (require_distinct25) {
                                                            if (used_r0.has(r4.a + offset) || used_r0.has(r4.b + offset) || used_r0.has(r4.c + offset)) continue;
                                                            if (cand11 == r4.a || cand11 == r4.b || cand11 == r4.c) continue;
                                                        }
                                                        BS used_r04 = used_r0;
                                                        mark_rem3(used_r04, r4);
                                                        used_r04.set(cand11 + offset);

                                                        for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                            if (sw0 ? !ba_ok : !ab_ok) continue;
                                                            g[2] = sw0 ? vb : va;
                                                            g[3] = sw0 ? va : vb;

                                                            for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                                if (sw4 ? !r4_10 : !r4_01) continue;
                                                                g[22] = sw4 ? rem4[1] : rem4[0];
                                                                g[23] = sw4 ? rem4[0] : rem4[1];
                                                                if (g[22] == g[2]) continue;
                                                                finish_from_r0_r4(g, used_r04, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n);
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
                                                int16_t x41 = r4v[idx1];
                                                if (!c1_mask.has(x41 + offset)) continue;

                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;
                                                int16_t va = r4v[idx_a], vb = r4v[idx_b];
                                                bool ab_ok = adj_x22.has(va + offset) && c3_mask.has(vb + offset);
                                                bool ba_ok = adj_x22.has(vb + offset) && c3_mask.has(va + offset);
                                                if (!ab_ok && !ba_ok) continue;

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
                                                    if (!adj_x22.has(cand11 + offset)) continue;
                                                    if (cand11 == x41 || cand11 == g[6] || cand11 == g[16] || cand11 == cand01) continue;
                                                    if (cand01 == x41 || cand01 == g[6] || cand01 == g[16]) continue;
                                                    if (require_distinct25) {
                                                        if (used_d01.has(cand11 + offset) || used_d01.has(cand01 + offset)) continue;
                                                        if (cand11 == r4.a || cand11 == r4.b || cand11 == r4.c) continue;
                                                        if (cand01 == r4.a || cand01 == r4.b || cand01 == r4.c) continue;
                                                    }

                                                    BS used_r4 = used_d01;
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

                                                        bool r0_01 = adj_x22.has(rem0_2[0] + offset) && c3_mask.has(rem0_2[1] + offset);
                                                        bool r0_10 = adj_x22.has(rem0_2[1] + offset) && c3_mask.has(rem0_2[0] + offset);
                                                        if (!r0_01 && !r0_10) continue;

                                                        if (require_distinct25) {
                                                            if (used_r4.has(r0.a + offset) || used_r4.has(r0.b + offset) || used_r4.has(r0.c + offset)) continue;
                                                            if (cand11 == r0.a || cand11 == r0.b || cand11 == r0.c) continue;
                                                        }
                                                        BS used_r04 = used_r4;
                                                        mark_rem3(used_r04, r0);
                                                        used_r04.set(cand11 + offset);

                                                        for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                            if (sw4 ? !ba_ok : !ab_ok) continue;
                                                            g[22] = sw4 ? vb : va;
                                                            g[23] = sw4 ? va : vb;

                                                            for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                                if (sw0 ? !r0_10 : !r0_01) continue;
                                                                g[2] = sw0 ? rem0_2[1] : rem0_2[0];
                                                                g[3] = sw0 ? rem0_2[0] : rem0_2[1];
                                                                if (g[22] == g[2]) continue;
                                                                finish_from_r0_r4(g, used_r04, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n);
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

template <int NWORDS>
static bool run_one_s2(
    int s2, const SqTable& sq, std::vector<Tuple5>&& pre_tuples, bool log_it,
    uint64_t& total_nodes, uint64_t& total_skels, uint64_t& total_tuples
) {
    auto t0 = std::chrono::steady_clock::now();
    SolverS2<NWORDS> solver(s2, sq, std::move(pre_tuples), true);
    solver.solve();
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    total_nodes += solver.nodes;
    total_skels += solver.skels_checked;
    total_tuples += solver.tuples.size();
    if (log_it || solver.solutions > 0) {
        std::cout << "S2=" << s2 << " B=" << solver.B
                  << " tuples=" << solver.tuples.size()
                  << " skels=" << solver.skels_checked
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
        return true;
    }
    return false;
}

int main(int argc, char** argv) {
    SqTable sq;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        sq.init(200);
        std::vector<std::vector<Tuple5>> batch;
        generate_batch_tuples(10, 10, batch);
        SolverS2<8> test(10, sq, std::move(batch[0]), false);
        test.solve();
        std::cout << "SELF_TEST S2=10 (repeats allowed): tuples=" << test.tuples.size()
                  << " skels=" << test.skels_checked
                  << " nodes=" << test.nodes << " solutions=" << test.solutions << std::endl;
        return test.solutions == 36 ? 0 : 1;
    }

    int s2_start = 67802;
    int s2_end = 75000;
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
    uint64_t total_skels = 0;
    uint64_t total_tuples = 0;

    static constexpr int BATCH_SPAN = 1000; // 501 even S2 per batch
    std::vector<std::vector<Tuple5>> batch;

    for (int blo = s2_start; blo <= s2_end; blo += BATCH_SPAN + 2) {
        int bhi = std::min(s2_end, blo + BATCH_SPAN);
        generate_batch_tuples(blo, bhi, batch);

        for (int s2 = blo; s2 <= bhi; s2 += 2) {
            int idx = (s2 - blo) >> 1;
            bool log_it = (((s2 - s2_start) / 2) % print_every == 0 || s2 == s2_end);
            int B = compute_B(s2);
            bool found = false;
            if (B <= 255) {
                found = run_one_s2<8>(s2, sq, std::move(batch[idx]), log_it, total_nodes, total_skels, total_tuples);
            } else if (B <= 383) {
                found = run_one_s2<12>(s2, sq, std::move(batch[idx]), log_it, total_nodes, total_skels, total_tuples);
            } else if (B <= 511) {
                found = run_one_s2<16>(s2, sq, std::move(batch[idx]), log_it, total_nodes, total_skels, total_tuples);
            } else {
                std::cerr << "Error: B=" << B << " exceeds Bitset1024 capacity (511)." << std::endl;
                return 2;
            }
            if (found) return 0;
        }
    }

    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "EXHAUSTED_ALL S2 in [" << s2_start << ", " << s2_end << "] (even): 0 solutions, total_skels="
              << total_skels << ", total_nodes=" << total_nodes
              << ", total_tuples=" << total_tuples << ", total_time=" << dt_all << "s" << std::endl;
    return 0;
}
