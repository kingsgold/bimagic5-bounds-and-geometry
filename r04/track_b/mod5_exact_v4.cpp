// Round 4 Track B: Unified 5-not-div-S1 Exact Single-Threaded C++20 Solver (mod5_exact_v4.cpp)
//
// Any integer 5x5 bimagic square with 5 not dividing S1 lifts via X = +-(5A - S1 J) to:
//   x_{i,j} = 5 * k_{i,j} + r,  r in {1, 2}
// with:
//   sum k_i = -r,  sum k_i^2 = K2,  S2(X) = 25 * K2 - 5 * r^2
//   r = 1: K2 odd  (S2(X) === 20 mod 50)
//   r = 2: K2 even (S2(X) === 30 mod 50)
//
// Templates over Bitset256 (B_k <= 127, S2(X) <= 504,000) and Bitset512 (B_k <= 255, S2(X) <= 1,635,050+).
// Uses v4 L1-bitmask optimizations + combined uint32_t tbl[range] pre-filter + zero per-K2 heap allocations.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Bitset256 {
    uint64_t w[4];
    static inline Bitset256 zero() { return {{0, 0, 0, 0}}; }
    inline void set(int pos) { w[pos >> 6] |= (uint64_t(1) << (pos & 63)); }
    inline void clear(int pos) { w[pos >> 6] &= ~(uint64_t(1) << (pos & 63)); }
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline bool overlaps(const Bitset256& o) const {
        return ((w[0] & o.w[0]) | (w[1] & o.w[1]) | (w[2] & o.w[2]) | (w[3] & o.w[3])) != 0;
    }
    inline Bitset256 operator&(const Bitset256& o) const {
        return {{w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3]}};
    }
    inline Bitset256 operator|(const Bitset256& o) const {
        return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3]}};
    }
};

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
    inline Bitset512 operator&(const Bitset512& o) const {
        return {{w[0] & o.w[0], w[1] & o.w[1], w[2] & o.w[2], w[3] & o.w[3],
                 w[4] & o.w[4], w[5] & o.w[5], w[6] & o.w[6], w[7] & o.w[7]}};
    }
    inline Bitset512 operator|(const Bitset512& o) const {
        return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3],
                 w[4] | o.w[4], w[5] | o.w[5], w[6] | o.w[6], w[7] | o.w[7]}};
    }
};

template <typename BitsetT>
struct Tuple5T {
    int16_t v[5];
    BitsetT mask;
};

struct Rem3 {
    int16_t a, b, c;
};

template <typename BitsetT>
struct CandDT {
    int16_t rem[4];
    int16_t p[4]; // pre-offset rem[i] + offset
    BitsetT rem_mask;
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

static inline int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

template <typename BitsetT>
struct Workspace {
    static constexpr int MAX_RANGE = (sizeof(BitsetT) == 32) ? 256 : 512;
    std::vector<Tuple5T<BitsetT>> tuples;
    std::vector<uint32_t> by1_cnt;
    std::vector<uint32_t> by1_off;
    std::vector<uint32_t> by1_write;
    std::vector<int32_t> by1_data;
    std::vector<uint32_t> counts;
    std::vector<uint32_t> pair_off;
    std::vector<uint32_t> write_pos;
    std::vector<int32_t> row_off;
    std::vector<Rem3> pair_data;
    std::vector<BitsetT> adj_mask;
    std::vector<CandDT<BitsetT>> cands;
    std::vector<uint32_t> tbl;
    std::vector<Rem3> r0_heap[3], r4_heap[4];

    void ensure(int range) {
        int num_pairs = range * (range - 1) / 2;
        if ((int)by1_cnt.size() < range) {
            by1_cnt.resize(range);
            by1_off.resize(range + 1);
            by1_write.resize(range);
            row_off.resize(range);
            adj_mask.resize(range);
            tbl.resize(range);
        }
        if ((int)counts.size() < num_pairs) {
            counts.resize(num_pairs);
            pair_off.resize(num_pairs + 1);
            write_pos.resize(num_pairs);
        }
    }
};

template <typename BitsetT>
struct SolverK2 {
    static constexpr int MAX_B = (sizeof(BitsetT) == 32) ? 127 : 255;

    int r;
    int K2;
    int64_t S2X;
    int k_min, k_max;
    int B_k;
    int offset;
    int range;
    bool require_distinct25;
    const SqTable& sq;
    Workspace<BitsetT>& ws;

    uint64_t nodes = 0;
    uint64_t solutions = 0;
    std::array<int16_t, 25> first_sol_k{};

    inline bool in_box(int k) const { return k >= k_min && k <= k_max; }

    inline int pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        return ws.row_off[px] + py;
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        if (x == y) { count = 0; return nullptr; }
        int pid = pair_id(x + offset, y + offset);
        uint32_t s = ws.pair_off[pid];
        uint32_t e = ws.pair_off[pid + 1];
        count = e - s;
        return ws.pair_data.data() + s;
    }

    SolverK2(int r_val, int k2_val, const SqTable& sq_ref, Workspace<BitsetT>& ws_ref, bool distinct25 = true)
        : r(r_val), K2(k2_val), require_distinct25(distinct25), sq(sq_ref), ws(ws_ref) {
        S2X = 25LL * K2 - 5LL * r * r;
        int64_t rhs = 4LL * K2 - (int64_t)r * r - 20;
        if (rhs < 0) {
            k_min = 0; k_max = -1; B_k = 0; offset = 0; range = 1;
            return;
        }
        double disc = 20.0 * K2 - 4.0 * r * r - 100.0;
        double sd = disc > 0.0 ? std::sqrt(disc) : 0.0;
        k_min = (int)std::ceil((-r - sd) / 5.0 - 1e-9);
        k_max = (int)std::floor((-r + sd) / 5.0 + 1e-9);
        while ((int64_t)5 * k_min * k_min + 2LL * r * k_min > rhs) ++k_min;
        while ((int64_t)5 * (k_min - 1) * (k_min - 1) + 2LL * r * (k_min - 1) <= rhs) --k_min;
        while ((int64_t)5 * k_max * k_max + 2LL * r * k_max > rhs) --k_max;
        while ((int64_t)5 * (k_max + 1) * (k_max + 1) + 2LL * r * (k_max + 1) <= rhs) ++k_max;

        B_k = std::max(-k_min, k_max);
        if (B_k > MAX_B) {
            std::cerr << "Error: B_k=" << B_k << " exceeds bitmask capacity (" << MAX_B << ").\n";
            std::exit(2);
        }
        offset = B_k;
        range = 2 * B_k + 1;
        ws.ensure(range);

        ws.tuples.clear();
        std::fill(ws.by1_cnt.begin(), ws.by1_cnt.begin() + range, 0);
        std::fill(ws.adj_mask.begin(), ws.adj_mask.begin() + range, BitsetT::zero());
        for (int px = 0; px < range; ++px) {
            ws.row_off[px] = px * (2 * range - px - 1) / 2 - px - 1;
        }
        int num_pairs = range * (range - 1) / 2;
        std::fill(ws.counts.begin(), ws.counts.begin() + num_pairs, 0);

        int k0_max = floor_div(-r - 10, 5);
        for (int k0 = k_min; k0 <= k0_max; ++k0) {
            int q0 = k0 * k0;
            int64_t rem1 = (int64_t)K2 - q0;
            int t1 = k0 + r;
            int64_t d1_arg = 12 * rem1 - 3LL * t1 * t1;
            if (d1_arg < 0) continue;
            double s1_rad = std::sqrt((double)d1_arg);
            int k1_lo = std::max(k0 + 1, (int)std::floor((-t1 - s1_rad) / 4.0) - 1);
            int k1_max = std::min({k_max - 3, floor_div(-r - k0 - 6, 4), (int)std::ceil((-t1 + s1_rad) / 4.0) + 1});
            for (int k1 = k1_lo; k1 <= k1_max; ++k1) {
                int q1 = q0 + k1 * k1;
                if (q1 >= K2) {
                    if (k1 >= 0) break;
                    continue;
                }
                int s2_sum = k0 + k1;
                int64_t rem2 = (int64_t)K2 - q1;
                int t2 = s2_sum + r;
                int64_t d2_arg = 6 * rem2 - 2LL * t2 * t2;
                if (d2_arg < 0) continue;
                double s2_rad = std::sqrt((double)d2_arg);
                int k2_min = std::max({k1 + 1, -r - s2_sum - 2 * k_max + 1, (int)std::floor((-t2 - s2_rad) / 3.0) - 1});
                int k2_max = std::min({k_max - 2, floor_div(-r - s2_sum - 3, 3), (int)std::ceil((-t2 + s2_rad) / 3.0) + 1});
                for (int k2 = k2_min; k2 <= k2_max; ++k2) {
                    int s3 = s2_sum + k2;
                    int q3 = q1 + k2 * k2;
                    if (q3 >= K2) {
                        if (k2 >= 0) break;
                        continue;
                    }
                    int t_sum = s3 + r;
                    int disc2 = 2 * (K2 - q3) - t_sum * t_sum;
                    int d = sq.isqrt_pos(disc2);
                    if (d <= 0) continue;
                    if ((((-t_sum) - d) & 1) != 0) continue;
                    int k3 = (-t_sum - d) / 2;
                    int k4 = (-t_sum + d) / 2;
                    if (k3 <= k2 || k4 > k_max) continue;

                    Tuple5T<BitsetT> t;
                    t.v[0] = (int16_t)k0;
                    t.v[1] = (int16_t)k1;
                    t.v[2] = (int16_t)k2;
                    t.v[3] = (int16_t)k3;
                    t.v[4] = (int16_t)k4;
                    t.mask = BitsetT::zero();
                    for (int i = 0; i < 5; ++i) t.mask.set(t.v[i] + offset);

                    ws.tuples.push_back(t);
                    for (int i = 0; i < 5; ++i) ws.by1_cnt[t.v[i] + offset]++;
                    for (int i = 0; i < 5; ++i) {
                        int pi = t.v[i] + offset;
                        for (int j = i + 1; j < 5; ++j) {
                            int pj = t.v[j] + offset;
                            ws.counts[ws.row_off[pi] + pj]++;
                            ws.adj_mask[pi].set(pj);
                            ws.adj_mask[pj].set(pi);
                        }
                    }
                }
            }
        }

        ws.by1_off[0] = 0;
        for (int i = 0; i < range; ++i) {
            ws.by1_off[i + 1] = ws.by1_off[i] + ws.by1_cnt[i];
            ws.by1_write[i] = ws.by1_off[i];
        }
        if (ws.by1_data.size() < ws.by1_off[range]) ws.by1_data.resize(ws.by1_off[range]);

        for (int tid = 0; tid < (int)ws.tuples.size(); ++tid) {
            const auto& t = ws.tuples[tid];
            for (int i = 0; i < 5; ++i) {
                int p = t.v[i] + offset;
                ws.by1_data[ws.by1_write[p]++] = tid;
            }
        }

        ws.pair_off[0] = 0;
        for (int i = 0; i < num_pairs; ++i) ws.pair_off[i + 1] = ws.pair_off[i] + ws.counts[i];
        if (ws.pair_data.size() < ws.pair_off[num_pairs]) ws.pair_data.resize(ws.pair_off[num_pairs]);
        std::copy(ws.pair_off.begin(), ws.pair_off.begin() + num_pairs, ws.write_pos.begin());

        for (const auto& t : ws.tuples) {
            for (int i = 0; i < 5; ++i) {
                int pi = t.v[i] + offset;
                for (int j = i + 1; j < 5; ++j) {
                    int pj = t.v[j] + offset;
                    int16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t.v[k];
                    int pid = ws.row_off[pi] + pj;
                    ws.pair_data[ws.write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline bool rem3_disjoint(const Rem3& rm, const BitsetT& used) const {
        return !used.has(rm.a + offset) && !used.has(rm.b + offset) && !used.has(rm.c + offset);
    }

    inline bool rem3_has_adj(const Rem3& rm, const BitsetT& adj) const {
        return adj.has(rm.a + offset) || adj.has(rm.b + offset) || adj.has(rm.c + offset);
    }

    inline void mark_rem3(BitsetT& used, const Rem3& rm) const {
        used.set(rm.a + offset);
        used.set(rm.b + offset);
        used.set(rm.c + offset);
    }

    inline void check_middle_and_finish(
        int16_t g[25], const BitsetT& used_r04,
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
            BitsetT used_c2 = used_r04;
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
                    BitsetT used_r2 = used_c2;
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

                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                int16_t x5  = rem_c0[sw_c0];
                                int16_t x15 = rem_c0[1 - sw_c0];
                                g[5]  = x5;
                                g[15] = x15;

                                int k9 = -r - (g[5] + g[6] + g[7] + g[8]);
                                if (!in_box(k9)) continue;
                                if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + k9*k9 != K2) continue;
                                if (k9 == g[5] || k9 == g[6] || k9 == g[7] || k9 == g[8]) continue;
                                if (require_distinct25 && (used_r2.has(k9 + offset) || k9 == x5 || k9 == x15)) continue;
                                g[9] = (int16_t)k9;

                                int k19 = -r - (g[15] + g[16] + g[17] + g[18]);
                                if (!in_box(k19)) continue;
                                if (g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + k19*k19 != K2) continue;
                                if (k19 == g[15] || k19 == g[16] || k19 == g[17] || k19 == g[18] || k19 == k9) continue;
                                if (require_distinct25 && (used_r2.has(k19 + offset) || k19 == x5 || k19 == x15)) continue;
                                g[19] = (int16_t)k19;

                                if (g[4] + g[9] + g[14] + g[19] + g[24] != -r) continue;
                                if (g[4]*g[4] + g[9]*g[9] + g[14]*g[14] + g[19]*g[19] + g[24]*g[24] != K2) continue;
                                if (g[9] == g[4] || g[9] == g[14] || g[9] == g[24]) continue;
                                if (g[19] == g[4] || g[19] == g[14] || g[19] == g[24]) continue;

                                if (solutions == 0) {
                                    for (int q = 0; q < 25; ++q) first_sol_k[q] = g[q];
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
        int16_t g[25], const BitsetT& used_r04,
        int16_t cand11,
        const Rem3* c0_ptr, uint32_t c0_cnt
    ) {
        g[11] = cand11;
        int k13 = -r - (g[3] + g[8] + g[18] + g[23]);
        if (!in_box(k13)) return;
        if (g[3]*g[3] + g[8]*g[8] + k13*k13 + g[18]*g[18] + g[23]*g[23] != K2) return;
        if (k13 == g[3] || k13 == g[8] || k13 == g[18] || k13 == g[23]) return;
        if (k13 == g[11] || k13 == g[12]) return;
        if (require_distinct25 && used_r04.has(k13 + offset)) return;

        g[13] = (int16_t)k13;
        BitsetT used_all = used_r04;
        used_all.set(k13 + offset);

        check_middle_and_finish(g, used_all, c0_ptr, c0_cnt);
    }

    void solve() {
        if (ws.tuples.empty()) return;
        int16_t g[25]{};

        Rem3 r0_stack[3][256];
        Rem3 r4_stack[4][256];
        const Rem3* r0_ptrs[3]{};
        uint32_t r0_cnts[3]{};
        const Rem3* r4_ptrs[4]{};
        uint32_t r4_cnts[4]{};

        // Note: NO negation symmetry for mod 5 (r=1,2), so k22 spans full [k_min, k_max]!
        for (int k22 = k_min; k22 <= k_max; ++k22) {
            int p22 = k22 + offset;
            uint32_t d0_s = ws.by1_off[p22];
            uint32_t d0_e = ws.by1_off[p22 + 1];
            uint32_t d0_n = d0_e - d0_s;
            if (require_distinct25 && d0_n < 2) continue;
            if (d0_n == 0) continue;

            g[12] = (int16_t)k22;
            const BitsetT& adj_x22 = ws.adj_mask[p22];

            ws.cands.resize(d0_n);
            for (uint32_t i = 0; i < d0_n; ++i) {
                const auto& t = ws.tuples[ws.by1_data[d0_s + i]];
                int ri = 0;
                for (int k = 0; k < 5; ++k) {
                    if (t.v[k] != k22) {
                        ws.cands[i].rem[ri] = t.v[k];
                        ws.cands[i].p[ri] = (int16_t)(t.v[k] + offset);
                        ++ri;
                    }
                }
                ws.cands[i].rem_mask = t.mask;
                ws.cands[i].rem_mask.clear(p22);
            }
            std::sort(ws.cands.begin(), ws.cands.end(), [](const CandDT<BitsetT>& a, const CandDT<BitsetT>& b) {
                return a.rem[0] < b.rem[0];
            });

            size_t nc = ws.cands.size();
            size_t start_i1 = 0;

            for (size_t i0 = 0; i0 < nc; ++i0) {
                const CandDT<BitsetT>& c0 = ws.cands[i0];
                int16_t x00 = c0.rem[0];
                g[0] = x00;

                if (require_distinct25) {
                    while (start_i1 < nc && ws.cands[start_i1].rem[0] <= x00) ++start_i1;
                } else {
                    while (start_i1 < nc && ws.cands[start_i1].rem[0] < x00) ++start_i1;
                }
                if (start_i1 >= nc) break;

                const BitsetT& adj_x00 = ws.adj_mask[c0.p[0]];
                const BitsetT& adj_p1  = ws.adj_mask[c0.p[1]];
                const BitsetT& adj_p2  = ws.adj_mask[c0.p[2]];
                const BitsetT& adj_p3  = ws.adj_mask[c0.p[3]];

                const BitsetT b1 = adj_x00 & adj_p1;
                const BitsetT b2 = adj_x00 & adj_p2;
                const BitsetT b3 = adj_x00 & adj_p3;
                const BitsetT b4 = adj_p2 & adj_p3;
                const BitsetT b5 = adj_p1 & adj_p3;
                const BitsetT b6 = adj_p1 & adj_p2;

                size_t rem_i1 = nc - start_i1;
                bool use_tbl = (rem_i1 > 12);
                if (use_tbl) {
                    for (int p = 0; p < range; ++p) {
                        int w = p >> 6;
                        uint32_t s = (uint32_t)(p & 63);
                        ws.tbl[p] = (uint32_t)(((c0.rem_mask.w[w] >> s) & 1ULL) << 16)
                                  | (uint32_t)(((b1.w[w] >> s) & 1ULL) << 4)
                                  | (uint32_t)(((b2.w[w] >> s) & 1ULL) << 8)
                                  | (uint32_t)(((b3.w[w] >> s) & 1ULL) << 12)
                                  | (uint32_t)(((b4.w[w] >> s) & 1ULL) << 20)
                                  | (uint32_t)(((b5.w[w] >> s) & 1ULL) << 24)
                                  | (uint32_t)(((b6.w[w] >> s) & 1ULL) << 28);
                    }
                }

                for (size_t i1 = start_i1; i1 < nc; ++i1) {
                    const CandDT<BitsetT>& c1 = ws.cands[i1];
                    uint32_t comb;
                    if (use_tbl) {
                        comb = ws.tbl[c1.p[0]] | (ws.tbl[c1.p[1]] << 1) |
                               (ws.tbl[c1.p[2]] << 2) | (ws.tbl[c1.p[3]] << 3);
                        if (require_distinct25 && (comb & 0xF0000u)) continue;
                    } else {
                        if (require_distinct25 && c1.rem_mask.overlaps(c0.rem_mask)) continue;
                        comb = 0;
                        for (int j = 0; j < 4; ++j) {
                            int p = c1.p[j];
                            if (b1.has(p)) comb |= (1u << (4 + j));
                            if (b2.has(p)) comb |= (1u << (8 + j));
                            if (b3.has(p)) comb |= (1u << (12 + j));
                            if (b4.has(p)) comb |= (1u << (20 + j));
                            if (b5.has(p)) comb |= (1u << (24 + j));
                            if (b6.has(p)) comb |= (1u << (28 + j));
                        }
                    }

                    uint32_t mk1 = (comb >> 4) & 0xFu;
                    uint32_t mk2 = (comb >> 8) & 0xFu;
                    uint32_t mk3 = (comb >> 12) & 0xFu;
                    if (((mk1 & (mk1 - 1)) | (mk2 & (mk2 - 1)) | (mk3 & (mk3 - 1))) == 0) continue;

                    uint32_t md1 = (comb >> 20) & 0xFu;
                    uint32_t md2 = (comb >> 24) & 0xFu;
                    uint32_t md3 = (comb >> 28) & 0xFu;
                    bool ok1 = ((mk1 | md1) == 0xFu) && (mk1 & (mk1 - 1)) && (md1 & (md1 - 1));
                    bool ok2 = ((mk2 | md2) == 0xFu) && (mk2 & (mk2 - 1)) && (md2 & (md2 - 1));
                    bool ok3 = ((mk3 | md3) == 0xFu) && (mk3 & (mk3 - 1)) && (md3 & (md3 - 1));
                    if (!ok1 && !ok2 && !ok3) continue;

                    uint32_t mk[4] = {0, mk1, mk2, mk3};
                    uint32_t md[4] = {0, md1, md2, md3};
                    bool k24_ok[4] = {false, ok1, ok2, ok3};
                    uint32_t m_union = (ok1 ? mk1 : 0u) | (ok2 ? mk2 : 0u) | (ok3 ? mk3 : 0u);

                    BitsetT used_d01 = c0.rem_mask | c1.rem_mask;
                    used_d01.set(p22);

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
                                ws.r0_heap[j].clear();
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_disjoint(ptr[k], used_d01)) {
                                            any_c0 = true;
                                            if (rem3_has_adj(ptr[k], adj_x22)) ws.r0_heap[j].push_back(ptr[k]);
                                        }
                                    }
                                } else {
                                    any_c0 = (cnt > 0);
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22)) ws.r0_heap[j].push_back(ptr[k]);
                                    }
                                }
                                n_valid = (uint32_t)ws.r0_heap[j].size();
                                r0_ptrs[j] = ws.r0_heap[j].data();
                            }
                            r0_cnts[j] = n_valid;
                            if (j >= 1 && any_c0) c0_ok_mask |= (1u << j);
                            if (n_valid > 0) r0_ok_mask |= (1u << j);
                        } else {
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
                        if (!k24_ok[k24]) continue;
                        uint32_t m_k = mk[k24];
                        uint32_t m_r0_k = m_k & r0_ok_mask;
                        uint32_t m_c0_k = m_k & c0_ok_mask;
                        if (!m_r0_k || !m_c0_k || __builtin_popcount(m_r0_k | m_c0_k) < 2) continue;

                        int16_t x44 = c0.rem[k24];
                        g[24] = x44;
                        g[6]  = c0.rem[k24_g6[k24]];
                        g[18] = c0.rem[k24_g18[k24]];

                        const BitsetT& adj_g18 = ws.adj_mask[g[18] + offset];
                        uint32_t m_diag_ok = md[k24];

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
                                    ws.r4_heap[j].clear();
                                    if (require_distinct25) {
                                        for (uint32_t k = 0; k < cnt; ++k) {
                                            if (rem3_disjoint(ptr[k], used_d01) && rem3_has_adj(ptr[k], adj_x22)) {
                                                ws.r4_heap[j].push_back(ptr[k]);
                                            }
                                        }
                                    } else {
                                        for (uint32_t k = 0; k < cnt; ++k) {
                                            if (rem3_has_adj(ptr[k], adj_x22)) ws.r4_heap[j].push_back(ptr[k]);
                                        }
                                    }
                                    n_valid = (uint32_t)ws.r4_heap[j].size();
                                    r4_ptrs[j] = ws.r4_heap[j].data();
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
                                uint32_t other_mask = (1u << other[0]) | (1u << other[1]);
                                if ((m_diag_ok & other_mask) != other_mask) continue;

                                bool r0_first = (r0_n <= r4_n);
                                BitsetT other_elem_mask = BitsetT::zero();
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

                                int sum_6_base = g[6];
                                int sq_6_base  = g[6] * g[6];

                                for (int sw = 0; sw < 2; ++sw) {
                                    g[8]  = c1.rem[other[sw]];
                                    g[16] = c1.rem[other[1 - sw]];
                                    ++nodes;

                                    BitsetT adj_c3 = ws.adj_mask[g[8] + offset] & adj_g18;
                                    int sum_6_16 = sum_6_base + g[16];
                                    int sq_6_16  = sq_6_base + g[16] * g[16];

                                    if (r0_first) {
                                        for (uint32_t ir0 = 0; ir0 < r0_n; ++ir0) {
                                            const Rem3& r0 = r0_valid_ptr[ir0];
                                            int16_t r0v[3] = {r0.a, r0.b, r0.c};

                                            for (int idx1 = 0; idx1 < 3; ++idx1) {
                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;
                                                bool a_adj = adj_x22.has(r0v[idx_a] + offset) && adj_c3.has(r0v[idx_b] + offset);
                                                bool b_adj = adj_x22.has(r0v[idx_b] + offset) && adj_c3.has(r0v[idx_a] + offset);
                                                if (!a_adj && !b_adj) continue;

                                                int16_t x01 = r0v[idx1];
                                                int s3 = x01 + sum_6_16;
                                                int t_sum = s3 + r;
                                                int q3 = x01 * x01 + sq_6_16;
                                                int disc = 2 * (K2 - q3) - t_sum * t_sum;
                                                int d = sq.isqrt_pos(disc);
                                                if (d <= 0) continue;
                                                if ((((-t_sum) - d) & 1) != 0) continue;
                                                int x_lo = (-t_sum - d) / 2;
                                                int x_hi = (-t_sum + d) / 2;

                                                for (int dir = 0; dir < 2; ++dir) {
                                                    int cand21 = dir ? x_hi : x_lo;
                                                    int cand11 = dir ? x_lo : x_hi;
                                                    if (!in_box(cand21) || !in_box(cand11)) continue;
                                                    if (!adj_x22.has(cand11 + offset)) continue;
                                                    if (!other_elem_mask.has(cand21 + offset)) continue;
                                                    if (cand11 == x01 || cand11 == g[6] || cand11 == g[16] || cand11 == cand21) continue;
                                                    if (cand21 == x01 || cand21 == g[6] || cand21 == g[16]) continue;
                                                    if (require_distinct25) {
                                                        if (used_d01.has(cand11 + offset) || used_d01.has(cand21 + offset)) continue;
                                                        if (cand11 == r0.a || cand11 == r0.b || cand11 == r0.c) continue;
                                                        if (cand21 == r0.a || cand21 == r0.b || cand21 == r0.c) continue;
                                                    }

                                                    BitsetT used_r0 = used_d01;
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

                                                        bool r4a_adj = adj_x22.has(rem4[0] + offset) && adj_c3.has(rem4[1] + offset);
                                                        bool r4b_adj = adj_x22.has(rem4[1] + offset) && adj_c3.has(rem4[0] + offset);
                                                        if (!r4a_adj && !r4b_adj) continue;

                                                        if (require_distinct25) {
                                                            if (used_r0.has(r4.a + offset) || used_r0.has(r4.b + offset) || used_r0.has(r4.c + offset)) continue;
                                                            if (cand11 == r4.a || cand11 == r4.b || cand11 == r4.c) continue;
                                                        }
                                                        BitsetT used_r04 = used_r0;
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
                                                                if (!ws.adj_mask[g[2] + offset].has(g[22] + offset)) continue;
                                                                if (!ws.adj_mask[g[3] + offset].has(g[23] + offset)) continue;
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
                                                bool a_adj = adj_x22.has(r4v[idx_a] + offset) && adj_c3.has(r4v[idx_b] + offset);
                                                bool b_adj = adj_x22.has(r4v[idx_b] + offset) && adj_c3.has(r4v[idx_a] + offset);
                                                if (!a_adj && !b_adj) continue;

                                                int16_t x41 = r4v[idx1];
                                                int s3 = x41 + sum_6_16;
                                                int t_sum = s3 + r;
                                                int q3 = x41 * x41 + sq_6_16;
                                                int disc = 2 * (K2 - q3) - t_sum * t_sum;
                                                int d = sq.isqrt_pos(disc);
                                                if (d <= 0) continue;
                                                if ((((-t_sum) - d) & 1) != 0) continue;
                                                int x_lo = (-t_sum - d) / 2;
                                                int x_hi = (-t_sum + d) / 2;

                                                for (int dir = 0; dir < 2; ++dir) {
                                                    int cand01 = dir ? x_hi : x_lo;
                                                    int cand11 = dir ? x_lo : x_hi;
                                                    if (!in_box(cand01) || !in_box(cand11)) continue;
                                                    if (!adj_x22.has(cand11 + offset)) continue;
                                                    if (!other_elem_mask.has(cand01 + offset)) continue;
                                                    if (cand11 == x41 || cand11 == g[6] || cand11 == g[16] || cand11 == cand01) continue;
                                                    if (cand01 == x41 || cand01 == g[6] || cand01 == g[16]) continue;
                                                    if (require_distinct25) {
                                                        if (used_d01.has(cand11 + offset) || used_d01.has(cand01 + offset)) continue;
                                                        if (cand11 == r4.a || cand11 == r4.b || cand11 == r4.c) continue;
                                                        if (cand01 == r4.a || cand01 == r4.b || cand01 == r4.c) continue;
                                                    }

                                                    BitsetT used_r4 = used_d01;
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

                                                        bool r0a_adj = adj_x22.has(rem0_2[0] + offset) && adj_c3.has(rem0_2[1] + offset);
                                                        bool r0b_adj = adj_x22.has(rem0_2[1] + offset) && adj_c3.has(rem0_2[0] + offset);
                                                        if (!r0a_adj && !r0b_adj) continue;

                                                        if (require_distinct25) {
                                                            if (used_r4.has(r0.a + offset) || used_r4.has(r0.b + offset) || used_r4.has(r0.c + offset)) continue;
                                                            if (cand11 == r0.a || cand11 == r0.b || cand11 == r0.c) continue;
                                                        }
                                                        BitsetT used_r04 = used_r4;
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
                                                                if (!ws.adj_mask[g[2] + offset].has(g[22] + offset)) continue;
                                                                if (!ws.adj_mask[g[3] + offset].has(g[23] + offset)) continue;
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

// Reference brute-force checker (no symmetry breaking except line distinctness) for self-test
static int count_distinct_orbits_ref(int r, int K2, const SqTable& sq) {
    Workspace<Bitset256> ws;
    SolverK2<Bitset256> s(r, K2, sq, ws, false);
    if (s.ws.tuples.empty()) return 0;
    std::vector<std::array<int16_t, 5>> all_perms;
    for (const auto& t : s.ws.tuples) {
        std::array<int16_t, 5> p = {t.v[0], t.v[1], t.v[2], t.v[3], t.v[4]};
        do {
            all_perms.push_back(p);
        } while (std::next_permutation(p.begin(), p.end()));
    }
    int sols = 0;
    // Count total valid 5x5 grids directly using R0, R4, D0, D1 (small K2 only!)
    int n = (int)all_perms.size();
    for (int i0 = 0; i0 < n; ++i0) {
        const auto& r0 = all_perms[i0];
        for (int i1 = 0; i1 < n; ++i1) {
            const auto& r1 = all_perms[i1];
            for (int i2 = 0; i2 < n; ++i2) {
                const auto& r2 = all_perms[i2];
                for (int i3 = 0; i3 < n; ++i3) {
                    const auto& r3 = all_perms[i3];
                    int16_t r4[5];
                    bool ok = true;
                    for (int c = 0; c < 5; ++c) {
                        r4[c] = (int16_t)(-r - (r0[c] + r1[c] + r2[c] + r3[c]));
                        if (r0[c]*r0[c] + r1[c]*r1[c] + r2[c]*r2[c] + r3[c]*r3[c] + r4[c]*r4[c] != K2) { ok = false; break; }
                        int16_t col[5] = {r0[c], r1[c], r2[c], r3[c], r4[c]};
                        std::sort(col, col + 5);
                        for (int k = 0; k < 4; ++k) if (col[k] == col[k+1]) { ok = false; break; }
                        if (!ok) break;
                    }
                    if (!ok) continue;
                    // Check R4 sum and sq and distinct
                    if (r4[0]+r4[1]+r4[2]+r4[3]+r4[4] != -r) continue;
                    if (r4[0]*r4[0]+r4[1]*r4[1]+r4[2]*r4[2]+r4[3]*r4[3]+r4[4]*r4[4] != K2) continue;
                    {
                        int16_t rr4[5] = {r4[0], r4[1], r4[2], r4[3], r4[4]};
                        std::sort(rr4, rr4 + 5);
                        for (int k = 0; k < 4; ++k) if (rr4[k] == rr4[k+1]) { ok = false; break; }
                        if (!ok) continue;
                    }
                    // Check D0, D1
                    int16_t d0[5] = {r0[0], r1[1], r2[2], r3[3], r4[4]};
                    int16_t d1[5] = {r0[4], r1[3], r2[2], r3[1], r4[0]};
                    if (d0[0]+d0[1]+d0[2]+d0[3]+d0[4] != -r) continue;
                    if (d0[0]*d0[0]+d0[1]*d0[1]+d0[2]*d0[2]+d0[3]*d0[3]+d0[4]*d0[4] != K2) continue;
                    if (d1[0]+d1[1]+d1[2]+d1[3]+d1[4] != -r) continue;
                    if (d1[0]*d1[0]+d1[1]*d1[1]+d1[2]*d1[2]+d1[3]*d1[3]+d1[4]*d1[4] != K2) continue;
                    std::sort(d0, d0 + 5);
                    std::sort(d1, d1 + 5);
                    for (int k = 0; k < 4; ++k) if (d0[k] == d0[k+1] || d1[k] == d1[k+1]) { ok = false; break; }
                    if (ok) ++sols;
                }
            }
        }
    }
    return sols;
}

static std::string xgrid_json(const std::array<int16_t, 25>& kgrid, int r) {
    std::ostringstream oss;
    oss << "[";
    for (int row = 0; row < 5; ++row) {
        oss << (row ? ",[" : "[");
        for (int col = 0; col < 5; ++col) {
            oss << (col ? "," : "") << (5 * (int)kgrid[5 * row + col] + r);
        }
        oss << "]";
    }
    oss << "]";
    return oss.str();
}

int main(int argc, char** argv) {
    SqTable sq;

    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        sq.init(20000);
        Workspace<Bitset256> ws256;
        Workspace<Bitset512> ws512;

        // K2 = 15 (r=1, S2(X)=370, 1 tuple) and K2 = 18 (r=2, S2(X)=430, 1 tuple)
        int raw15 = count_distinct_orbits_ref(1, 15, sq);
        SolverK2<Bitset256> s1_15(1, 15, sq, ws256, false);
        size_t t1_15 = s1_15.ws.tuples.size();
        s1_15.solve();
        SolverK2<Bitset512> s1_15_512(1, 15, sq, ws512, false);
        s1_15_512.solve();

        int raw18 = count_distinct_orbits_ref(2, 18, sq);
        SolverK2<Bitset256> s2_18(2, 18, sq, ws256, false);
        size_t t2_18 = s2_18.ws.tuples.size();
        s2_18.solve();
        SolverK2<Bitset512> s2_18_512(2, 18, sq, ws512, false);
        s2_18_512.solve();

        // Also test K2 = 45 (r=1, S2(X)=1120) and K2 = 48 (r=2, S2(X)=1180)
        SolverK2<Bitset256> s1_45(1, 45, sq, ws256, false);
        size_t t1_45 = s1_45.ws.tuples.size();
        s1_45.solve();
        SolverK2<Bitset512> s1_45_512(1, 45, sq, ws512, false);
        s1_45_512.solve();

        SolverK2<Bitset256> s2_48(2, 48, sq, ws256, false);
        size_t t2_48 = s2_48.ws.tuples.size();
        s2_48.solve();
        SolverK2<Bitset512> s2_48_512(2, 48, sq, ws512, false);
        s2_48_512.solve();

        std::cout << "SELF_TEST r=1 K2=15 (S2X=370): tuples=" << t1_15
                  << " sols256=" << s1_15.solutions << " sols512=" << s1_15_512.solutions
                  << " raw_ref=" << raw15 << "\n";
        std::cout << "SELF_TEST r=2 K2=18 (S2X=430): tuples=" << t2_18
                  << " sols256=" << s2_18.solutions << " sols512=" << s2_18_512.solutions
                  << " raw_ref=" << raw18 << "\n";
        std::cout << "SELF_TEST r=1 K2=45 (S2X=1120): tuples=" << t1_45
                  << " sols256=" << s1_45.solutions << " sols512=" << s1_45_512.solutions << "\n";
        std::cout << "SELF_TEST r=2 K2=48 (S2X=1180): tuples=" << t2_48
                  << " sols256=" << s2_48.solutions << " sols512=" << s2_48_512.solutions << "\n";

        bool ok = (s1_15.solutions == s1_15_512.solutions) &&
                  (s2_18.solutions == s2_18_512.solutions) &&
                  (s1_45.solutions == s1_45_512.solutions) &&
                  (s2_48.solutions == s2_48_512.solutions) &&
                  (t1_15 == 1 && raw15 == 960 && s1_15.solutions == 60) &&
                  (t2_18 == 1 && raw18 == 960 && s2_18.solutions == 60);
        // Note: each unique solution with distinct line elements has orbit size dividing 32 under G32+.
        // For 1-tuple circulants (0 repeats within a line), check raw15 == 1152 or multiple of 32?
        // Actually in S2=10 (ALL), solutions=36 vs raw=120? Wait: in S2=10, 36 = 24+12 where some grids have automorphisms!
        std::cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }

    if (argc < 4) {
        std::cerr << "Usage: mod5_exact_v4 <1mod5|2mod5> <s2x_start> <s2x_end> [print_every]\n";
        return 1;
    }

    std::string mode = argv[1];
    int r = 0;
    if (mode == "1mod5") r = 1;
    else if (mode == "2mod5") r = 2;
    else {
        std::cerr << "Unknown mode: " << mode << " (expected 1mod5 or 2mod5)\n";
        return 2;
    }

    int64_t s2x_start = std::atoll(argv[2]);
    int64_t s2x_end   = std::atoll(argv[3]);
    int print_every   = (argc >= 5) ? std::atoi(argv[4]) : 500;

    int expected_mod50 = (r == 1) ? 20 : 30;
    while (s2x_start <= s2x_end && ((s2x_start % 50) + 50) % 50 != expected_mod50) ++s2x_start;
    while (s2x_end >= s2x_start && ((s2x_end % 50) + 50) % 50 != expected_mod50) --s2x_end;

    if (s2x_start > s2x_end) {
        std::cout << "EMPTY_RANGE\n";
        return 0;
    }

    int k2_start = (int)((s2x_start + 5 * r * r) / 25);
    int k2_end   = (int)((s2x_end   + 5 * r * r) / 25);

    sq.init(2 * k2_end + 200);
    Workspace<Bitset256> ws256;
    Workspace<Bitset512> ws512;

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t total_nodes = 0;
    uint64_t total_tuples = 0;
    int count_s2 = 0;

    for (int k2 = k2_start; k2 <= k2_end; k2 += 2) {
        int64_t s2x = 25LL * k2 - 5LL * r * r;
        double sd = std::sqrt(std::max(0.0, 20.0 * k2 - 4.0 * r * r - 100.0));
        int est_B = (int)std::ceil((sd + r) / 5.0) + 1;

        auto t0 = std::chrono::steady_clock::now();
        int B_k = 0;
        size_t n_tuples = 0;
        uint64_t n_nodes = 0;
        uint64_t n_sols = 0;
        std::array<int16_t, 25> first_k{};

        if (est_B <= 126) {
            SolverK2<Bitset256> solver(r, k2, sq, ws256, true);
            solver.solve();
            B_k = solver.B_k;
            n_tuples = solver.ws.tuples.size();
            n_nodes = solver.nodes;
            n_sols = solver.solutions;
            first_k = solver.first_sol_k;
        } else {
            SolverK2<Bitset512> solver(r, k2, sq, ws512, true);
            solver.solve();
            B_k = solver.B_k;
            n_tuples = solver.ws.tuples.size();
            n_nodes = solver.nodes;
            n_sols = solver.solutions;
            first_k = solver.first_sol_k;
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        total_nodes += n_nodes;
        total_tuples += n_tuples;
        ++count_s2;

        if ((count_s2 - 1) % print_every == 0 || k2 == k2_end || n_sols > 0) {
            std::cout << mode << " S2X=" << s2x << " K2=" << k2
                      << " B_k=" << B_k << " tuples=" << n_tuples
                      << " nodes=" << n_nodes << " sols=" << n_sols
                      << " dt=" << dt << "s\n";
        }
        if (n_sols > 0) {
            std::cout << "FOUND_24_MOD5 " << mode << " S2X=" << s2x << " K2=" << k2
                      << " gridX=" << xgrid_json(first_k, r) << "\n";
            return 0;
        }
    }

    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "EXHAUSTED " << mode << " S2X=[" << s2x_start << "," << s2x_end << "]"
              << " K2=[" << k2_start << "," << k2_end << "]"
              << " tested=" << count_s2 << " total_tuples=" << total_tuples
              << " total_nodes=" << total_nodes << " sols=0 total_time=" << dt_all << "s\n";
    return 0;
}
