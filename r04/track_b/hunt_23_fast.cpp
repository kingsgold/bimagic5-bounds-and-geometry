// Round 4 Track B: Fast Upgraded Single-Threaded C++20 Enumerator for
// Exact 25-distinct 23/24 (Type I & Type II) and 24/24 5x5 Bimagic Squares.
//
// Modes:
//   all   : 5 | S1 (zero-sum x in [-B, B], S2 even, x22 >= 0 by negation symmetry)
//   1mod5 : 5 not| S1, x = 5k + 1 (sum k = -1, sum k^2 = K2 odd, S2X === 20 mod 50, k22 in [k_min, k_max])
//   2mod5 : 5 not| S1, x = 5k + 2 (sum k = -2, sum k^2 = K2 even, S2X === 30 mod 50, k22 in [k_min, k_max])
//
// Type I  (12/12 S1 + 11/12 S2): R0..R4, C0..C4, D0 valid; D1 has S1(D1)=target, Q(D1)!=target.
// Type II (11/12 S1 + 12/12 S2): R0..R4, C0..C4, D0 valid; D1 has Q(D1)=target, S1(D1)!=target.
// Exact 24/24: both hold.
//
// Upgrades over r03/track_b/exact_23_search.cpp:
//   - Zero per-S2 heap allocations via reusable Workspace + flat CSR by1 / pair_data
//   - L1-resident adj_mask + row_off O(1) pair lookup
//   - Lifted D0/R0/R4 extraction out of p0/k24 loop (eliminates 3x redundant R0/R4 filtering)
//   - uint32_t tbl[range] vectorized R4 candidate filter (c0/c1/c2/c3/used_r0 in one pass)
//   - R1/R2/R3 adjacency + early R2 isqrt outside C2 loop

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
struct CandR4T {
    int16_t rem[4];
    int16_t p[4];
    uint8_t m0, m1, m2, m3;
    BitsetT mask; // full 5-element mask (including g[24])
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

static std::array<int16_t, 25> canonicalize_g32(const std::array<int16_t, 25>& g, bool allow_neg) {
    static constexpr int perms[8][5] = {
        {0, 1, 2, 3, 4},
        {4, 1, 2, 3, 0},
        {0, 3, 2, 1, 4},
        {4, 3, 2, 1, 0},
        {1, 0, 2, 4, 3},
        {3, 0, 2, 4, 1},
        {1, 4, 2, 0, 3},
        {3, 4, 2, 0, 1}
    };
    std::array<int16_t, 25> best = g;
    bool first = true;
    int sgn_list[2] = {1, -1};
    int n_sgn = allow_neg ? 2 : 1;
    for (int si = 0; si < n_sgn; ++si) {
        int sgn = sgn_list[si];
        for (int tr = 0; tr < 2; ++tr) {
            for (int p = 0; p < 8; ++p) {
                std::array<int16_t, 25> cand{};
                for (int r = 0; r < 5; ++r) {
                    for (int c = 0; c < 5; ++c) {
                        int rr = perms[p][tr ? c : r];
                        int cc = perms[p][tr ? r : c];
                        cand[5 * r + c] = (int16_t)(sgn * g[5 * rr + cc]);
                    }
                }
                if (first || cand < best) {
                    best = cand;
                    first = false;
                }
            }
        }
    }
    return best;
}

struct Hit23 {
    int type; // 0 = 22/24 (D0 valid, D1 free), 1 = Type I, 2 = Type II, 3 = 24/24
    int r_mode; // 0 = all (5|S1), 1 = 1mod5, 2 = 2mod5
    int64_t S2; // S2 for all, S2(X) for mod5
    int K2;     // S2 for all, K2 for mod5
    int s1_d1;  // S1(D1) in X-space (0 for all, 5*sum_k + 5r for mod5)
    int64_t q_d1; // Q(D1) in X-space
    int64_t err24;
    std::array<int16_t, 25> grid; // X-space grid (5*k + r for mod5)
};

template <typename BitsetT>
struct Workspace23 {
    std::vector<Tuple5T<BitsetT>> tuples;
    std::vector<uint32_t> by1_cnt, by1_off, by1_write;
    std::vector<int32_t> by1_data;
    std::vector<uint32_t> counts, pair_off, write_pos;
    std::vector<int32_t> row_off;
    std::vector<Rem3> pair_data;
    std::vector<BitsetT> adj_mask;
    std::vector<uint32_t> tbl;
    std::vector<CandR4T<BitsetT>> valid_r4;
    std::vector<Rem3> c1_arr[4], c2_arr[4], c3_arr[4], c0_buf;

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
struct Solver23Fast {
    static constexpr int MAX_B = (sizeof(BitsetT) == 32) ? 127 : 255;

    int r; // 0 = all (5|S1), 1 = 1mod5, 2 = 2mod5
    int K2; // S2 (if r==0), or K2 = sum k_i^2 (if r in {1,2})
    int64_t S2X;
    int k_min, k_max;
    int B;
    int offset;
    int range;
    bool require_distinct25;
    bool allow_d1_free;
    const SqTable& sq;
    Workspace23<BitsetT>& ws;

    uint64_t nodes_r0 = 0;
    uint64_t nodes_r4 = 0;
    uint64_t raw_type1 = 0;
    uint64_t raw_type2 = 0;
    uint64_t raw_24 = 0;
    uint64_t raw_22_d0 = 0;
    std::set<std::array<int16_t, 25>> seen_t1, seen_t2, seen_24, seen_22_d0;
    std::vector<Hit23> hits;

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

    Solver23Fast(int r_val, int k2_val, const SqTable& sq_ref, Workspace23<BitsetT>& ws_ref,
                 bool distinct25 = true, bool d1_free = false)
        : r(r_val), K2(k2_val), require_distinct25(distinct25), allow_d1_free(d1_free), sq(sq_ref), ws(ws_ref) {
        if (r == 0) {
            S2X = K2;
            int64_t rhs = 4LL * K2 - 20;
            if (rhs < 0) { k_min = 0; k_max = -1; B = 0; offset = 0; range = 1; return; }
            double max_m2 = 0.8 * (K2 - 5);
            B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
            k_min = -B;
            k_max = B;
        } else {
            S2X = 25LL * K2 - 5LL * r * r;
            int64_t rhs = 4LL * K2 - (int64_t)r * r - 20;
            if (rhs < 0) { k_min = 0; k_max = -1; B = 0; offset = 0; range = 1; return; }
            double disc = 20.0 * K2 - 4.0 * r * r - 100.0;
            double sd = disc > 0.0 ? std::sqrt(disc) : 0.0;
            k_min = (int)std::ceil((-r - sd) / 5.0 - 1e-9);
            k_max = (int)std::floor((-r + sd) / 5.0 + 1e-9);
            while ((int64_t)5 * k_min * k_min + 2LL * r * k_min > rhs) ++k_min;
            while ((int64_t)5 * (k_min - 1) * (k_min - 1) + 2LL * r * (k_min - 1) <= rhs) --k_min;
            while ((int64_t)5 * k_max * k_max + 2LL * r * k_max > rhs) --k_max;
            while ((int64_t)5 * (k_max + 1) * (k_max + 1) + 2LL * r * (k_max + 1) <= rhs) ++k_max;
            B = std::max(-k_min, k_max);
        }

        if (B > MAX_B) {
            std::cerr << "Error: B=" << B << " exceeds bitmask capacity (" << MAX_B << ").\n";
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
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
                    int disc = 2 * (K2 - q3) - t_sum * t_sum;
                    int d = sq.isqrt_pos(disc);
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
                ws.by1_data[ws.by1_write[t.v[i] + offset]++] = tid;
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

    inline uint32_t filter_rem3(const Rem3* src, uint32_t cnt, const BitsetT& used,
                                std::vector<Rem3>& dst, BitsetT& elem_mask) const {
        elem_mask = BitsetT::zero();
        dst.clear();
        for (uint32_t k = 0; k < cnt; ++k) {
            if (!require_distinct25 || rem3_disjoint(src[k], used)) {
                dst.push_back(src[k]);
                elem_mask.set(src[k].a + offset);
                elem_mask.set(src[k].b + offset);
                elem_mask.set(src[k].c + offset);
            }
        }
        return (uint32_t)dst.size();
    }

    inline void record_solution(const int16_t gk[25], int s1_d1_k, int q_d1_k) {
        std::array<int16_t, 25> arr;
        if (r == 0) {
            for (int i = 0; i < 25; ++i) arr[i] = gk[i];
        } else {
            for (int i = 0; i < 25; ++i) arr[i] = (int16_t)(5 * gk[i] + r);
        }
        auto canon = canonicalize_g32(arr, r == 0);

        int s1_d1_x = (r == 0) ? s1_d1_k : (5 * s1_d1_k + 5 * r);
        int64_t q_d1_x = (r == 0) ? q_d1_k : (25LL * q_d1_k + 10LL * r * s1_d1_k + 5LL * r * r);

        bool s1_ok = (s1_d1_k == -r);
        bool q_ok  = (q_d1_k == K2);

        if (s1_ok && q_ok) {
            ++raw_24;
            if (seen_24.insert(canon).second) {
                hits.push_back({3, r, S2X, K2, 0, S2X, 0, canon});
            }
        } else if (s1_ok) {
            ++raw_type1;
            if (seen_t1.insert(canon).second) {
                hits.push_back({1, r, S2X, K2, 0, q_d1_x, std::abs(q_d1_x - S2X), canon});
            }
        } else if (q_ok) {
            ++raw_type2;
            if (seen_t2.insert(canon).second) {
                hits.push_back({2, r, S2X, K2, s1_d1_x, S2X, std::abs((int64_t)s1_d1_x), canon});
            }
        } else if (allow_d1_free) {
            ++raw_22_d0;
            if (seen_22_d0.insert(canon).second) {
                hits.push_back({0, r, S2X, K2, s1_d1_x, q_d1_x, std::abs(q_d1_x - S2X), canon});
            }
        }
    }

    inline void finish_middle(
        int16_t g[25], const BitsetT& used_after_c1c3,
        const Rem3* c2_valid, uint32_t c2_n,
        const Rem3* c0_valid, uint32_t c0_n,
        int s1_d1_k, int q_d1_k
    ) {
        // Pre-solve R2 from g[11], g[12], g[13] BEFORE looping over c2_valid!
        int s3_r2 = g[11] + g[12] + g[13];
        int t_r2  = s3_r2 + r;
        int q3_r2 = g[11]*g[11] + g[12]*g[12] + g[13]*g[13];
        int disc_r2 = 2 * (K2 - q3_r2) - t_r2 * t_r2;
        int d_r2 = sq.isqrt_pos(disc_r2);
        if (d_r2 <= 0) return;
        if ((((-t_r2) - d_r2) & 1) != 0) return;
        int x10_lo = (-t_r2 - d_r2) / 2;
        int x10_hi = (-t_r2 + d_r2) / 2;
        if (!in_box(x10_lo) || !in_box(x10_hi)) return;
        if (x10_lo == g[11] || x10_lo == g[12] || x10_lo == g[13]) return;
        if (x10_hi == g[11] || x10_hi == g[12] || x10_hi == g[13]) return;
        if (require_distinct25 && (used_after_c1c3.has(x10_lo + offset) || used_after_c1c3.has(x10_hi + offset))) return;

        // Check R2 endpoints against C4 (g[4], g[24]) and C0 (c0_valid)
        const BitsetT& adj_g6  = ws.adj_mask[g[6] + offset];
        const BitsetT& adj_g18 = ws.adj_mask[g[18] + offset];
        const BitsetT& adj_g8  = ws.adj_mask[g[8] + offset];
        const BitsetT& adj_g16 = ws.adj_mask[g[16] + offset];
        const BitsetT adj_r1 = adj_g6 & adj_g8;
        const BitsetT adj_r3 = adj_g18 & adj_g16;

        BitsetT used_r2 = used_after_c1c3;
        used_r2.set(x10_lo + offset);
        used_r2.set(x10_hi + offset);

        for (uint32_t ic2 = 0; ic2 < c2_n; ++ic2) {
            const Rem3& c2 = c2_valid[ic2];
            int16_t rem_c2[2];
            if (c2.a == g[22]) { rem_c2[0] = c2.b; rem_c2[1] = c2.c; }
            else if (c2.b == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.c; }
            else if (c2.c == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.b; }
            else continue;

            if (require_distinct25 && (used_r2.has(rem_c2[0] + offset) || used_r2.has(rem_c2[1] + offset))) continue;

            bool c2_0_ok = adj_r1.has(rem_c2[0] + offset) && adj_r3.has(rem_c2[1] + offset);
            bool c2_1_ok = adj_r1.has(rem_c2[1] + offset) && adj_r3.has(rem_c2[0] + offset);
            if (!c2_0_ok && !c2_1_ok) continue;

            BitsetT used_c2 = used_r2;
            used_c2.set(rem_c2[0] + offset);
            used_c2.set(rem_c2[1] + offset);

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                if (sw_c2 ? !c2_1_ok : !c2_0_ok) continue;
                g[7]  = rem_c2[sw_c2];
                g[17] = rem_c2[1 - sw_c2];

                for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                    g[10] = (int16_t)(sw_r2 ? x10_hi : x10_lo);
                    g[14] = (int16_t)(sw_r2 ? x10_lo : x10_hi);

                    for (uint32_t ic0 = 0; ic0 < c0_n; ++ic0) {
                        const Rem3& c0 = c0_valid[ic0];
                        int16_t rem_c0[2];
                        if (c0.a == g[10]) { rem_c0[0] = c0.b; rem_c0[1] = c0.c; }
                        else if (c0.b == g[10]) { rem_c0[0] = c0.a; rem_c0[1] = c0.c; }
                        else if (c0.c == g[10]) { rem_c0[0] = c0.a; rem_c0[1] = c0.b; }
                        else continue;

                        if (require_distinct25 && (used_c2.has(rem_c0[0] + offset) || used_c2.has(rem_c0[1] + offset))) continue;

                        bool c0_0_ok = adj_r1.has(rem_c0[0] + offset) && adj_r3.has(rem_c0[1] + offset);
                        bool c0_1_ok = adj_r1.has(rem_c0[1] + offset) && adj_r3.has(rem_c0[0] + offset);
                        if (!c0_0_ok && !c0_1_ok) continue;

                        for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                            if (sw_c0 ? !c0_1_ok : !c0_0_ok) continue;
                            g[5]  = rem_c0[sw_c0];
                            g[15] = rem_c0[1 - sw_c0];

                            int x14 = -r - (g[5] + g[6] + g[7] + g[8]);
                            if (!in_box(x14)) continue;
                            if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x14*x14 != K2) continue;
                            if (x14 == g[5] || x14 == g[6] || x14 == g[7] || x14 == g[8]) continue;
                            if (require_distinct25 && (used_c2.has(x14 + offset) || x14 == g[5] || x14 == g[15])) continue;
                            g[9] = (int16_t)x14;

                            int x34 = -r - (g[15] + g[16] + g[17] + g[18]);
                            if (!in_box(x34)) continue;
                            if (g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x34*x34 != K2) continue;
                            if (x34 == g[15] || x34 == g[16] || x34 == g[17] || x34 == g[18]) continue;
                            if (x34 == x14) continue;
                            if (require_distinct25 && (used_c2.has(x34 + offset) || x34 == g[5] || x34 == g[15])) continue;
                            g[19] = (int16_t)x34;

                            if (g[4] + g[9] + g[14] + g[19] + g[24] != -r) continue;
                            if (g[4]*g[4] + g[9]*g[9] + g[14]*g[14] + g[19]*g[19] + g[24]*g[24] != K2) continue;
                            if (g[9] == g[4] || g[9] == g[14] || g[9] == g[24]) continue;
                            if (g[19] == g[4] || g[19] == g[14] || g[19] == g[24]) continue;

                            record_solution(g, s1_d1_k, q_d1_k);
                        }
                    }
                }
            }
        }
    }

    void solve() {
        if (ws.tuples.empty()) return;
        int16_t g[25]{};

        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};
        static constexpr int perm3_all[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };

        BitsetT c1_msk[4], c2_msk[4], c3_msk[4];
        bool c4_ok_arr[4];

        int x22_lo = (r == 0) ? 0 : k_min;
        for (int x22 = x22_lo; x22 <= k_max; ++x22) {
            int p22 = x22 + offset;
            uint32_t d0_s = ws.by1_off[p22];
            uint32_t d0_e = ws.by1_off[p22 + 1];
            if (d0_s == d0_e) continue;

            g[12] = (int16_t)x22;
            const BitsetT& adj_x22 = ws.adj_mask[p22];

            for (uint32_t id0 = d0_s; id0 < d0_e; ++id0) {
                const auto& t0 = ws.tuples[ws.by1_data[id0]];
                int16_t rem0[4];
                int ri = 0;
                for (int k = 0; k < 5; ++k) if (t0.v[k] != x22) rem0[ri++] = t0.v[k];
                int16_t x00 = rem0[0];
                g[0] = x00;
                int p00 = x00 + offset;
                const BitsetT& adj_x00 = ws.adj_mask[p00];

                uint32_t r0_s = ws.by1_off[p00];
                uint32_t r0_e = ws.by1_off[p00 + 1];
                if (r0_s == r0_e) continue;

                BitsetT used_d0 = t0.mask;
                BitsetT used_d0_no00 = used_d0;
                used_d0_no00.clear(p00);

                for (int p0 = 0; p0 < 3; ++p0) {
                    g[6]  = rem0[perm3_lt[p0][0]];
                    g[18] = rem0[perm3_lt[p0][1]];
                    g[24] = rem0[perm3_lt[p0][2]];

                    int pg6  = g[6] + offset;
                    int pg18 = g[18] + offset;
                    int pg24 = g[24] + offset;

                    uint32_t r4_s = ws.by1_off[pg24];
                    uint32_t r4_e = ws.by1_off[pg24 + 1];
                    if (r4_s == r4_e) continue;

                    const BitsetT& adj_g6  = ws.adj_mask[pg6];
                    const BitsetT& adj_g18 = ws.adj_mask[pg18];
                    const BitsetT& adj_g24 = ws.adj_mask[pg24];

                    // Pre-extract valid R4 candidates ONCE per (t0, p0)!
                    BitsetT used_d0_no24 = used_d0;
                    used_d0_no24.clear(pg24);

                    ws.valid_r4.clear();
                    BitsetT r4_c0_mask = BitsetT::zero();
                    BitsetT r4_c1_mask = BitsetT::zero();
                    BitsetT r4_c2_mask = BitsetT::zero();
                    BitsetT r4_c3_mask = BitsetT::zero();
                    int16_t max_r4_c0 = (int16_t)(k_min - 1);

                    for (uint32_t ir4 = r4_s; ir4 < r4_e; ++ir4) {
                        const auto& tr4 = ws.tuples[ws.by1_data[ir4]];
                        if (require_distinct25 && tr4.mask.overlaps(used_d0_no24)) continue;
                        CandR4T<BitsetT> cr4;
                        int rr4 = 0;
                        uint8_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                        for (int k = 0; k < 5; ++k) {
                            if (tr4.v[k] != g[24]) {
                                int16_t v = tr4.v[k];
                                int pv = v + offset;
                                cr4.rem[rr4] = v;
                                cr4.p[rr4] = (int16_t)pv;
                                if (adj_x00.has(pv)) m0 |= (uint8_t)(1u << rr4);
                                if (adj_g6.has(pv))  m1 |= (uint8_t)(1u << rr4);
                                if (adj_x22.has(pv)) m2 |= (uint8_t)(1u << rr4);
                                if (adj_g18.has(pv)) m3 |= (uint8_t)(1u << rr4);
                                ++rr4;
                            }
                        }
                        if (!m0 || !m1 || !m2 || !m3 || ((m0 | m1 | m2 | m3) != 0xFu)) continue;
                        cr4.m0 = m0;
                        cr4.m1 = m1;
                        cr4.m2 = m2;
                        cr4.m3 = m3;
                        cr4.mask = tr4.mask;
                        ws.valid_r4.push_back(cr4);
                        for (int k = 0; k < 4; ++k) {
                            int pv = cr4.p[k];
                            if (m0 & (1u << k)) {
                                r4_c0_mask.set(pv);
                                if (cr4.rem[k] > max_r4_c0) max_r4_c0 = cr4.rem[k];
                            }
                            if (m1 & (1u << k)) r4_c1_mask.set(pv);
                            if (m2 & (1u << k)) r4_c2_mask.set(pv);
                            if (m3 & (1u << k)) r4_c3_mask.set(pv);
                        }
                    }
                    if (ws.valid_r4.empty()) continue;

                    for (uint32_t ir0 = r0_s; ir0 < r0_e; ++ir0) {
                        const auto& tr0 = ws.tuples[ws.by1_data[ir0]];
                        if (require_distinct25 && tr0.mask.overlaps(used_d0_no00)) continue;

                        int16_t rem_r0[4];
                        int rr0 = 0;
                        for (int k = 0; k < 5; ++k) if (tr0.v[k] != x00) rem_r0[rr0++] = tr0.v[k];

                        // Quick L1 adj_mask check on rem_r0 before touching Rem3 tables
                        uint32_t mr0_1 = 0, mr0_2 = 0, mr0_3 = 0, mr0_4 = 0;
                        for (int k = 0; k < 4; ++k) {
                            int pk = rem_r0[k] + offset;
                            if (adj_g6.has(pk))  mr0_1 |= (1u << k);
                            if (adj_x22.has(pk)) mr0_2 |= (1u << k);
                            if (adj_g18.has(pk)) mr0_3 |= (1u << k);
                            if (adj_g24.has(pk) && (require_distinct25 ? (rem_r0[k] < max_r4_c0) : (rem_r0[k] <= max_r4_c0))) {
                                mr0_4 |= (1u << k);
                            }
                        }
                        if (!mr0_1 || !mr0_2 || !mr0_3 || !mr0_4) continue;
                        if ((mr0_1 | mr0_2 | mr0_3 | mr0_4) != 0xFu) continue;

                        // Pre-filter ws.valid_r4 disjoint from tr0.mask BEFORE touching Rem3 tables!
                        int local_r4_idx[512];
                        uint32_t local_r4_n = 0;
                        std::vector<int> local_r4_heap;
                        bool use_heap_r4 = (ws.valid_r4.size() > 512);
                        BitsetT loc_r4_c1 = BitsetT::zero();
                        BitsetT loc_r4_c2 = BitsetT::zero();
                        BitsetT loc_r4_c3 = BitsetT::zero();
                        int16_t loc_max_c0 = (int16_t)(k_min - 1);

                        for (uint32_t ir4_i = 0; ir4_i < (uint32_t)ws.valid_r4.size(); ++ir4_i) {
                            const auto& cr4 = ws.valid_r4[ir4_i];
                            if (require_distinct25 && cr4.mask.overlaps(tr0.mask)) continue;
                            if (use_heap_r4) local_r4_heap.push_back((int)ir4_i);
                            else local_r4_idx[local_r4_n] = (int)ir4_i;
                            ++local_r4_n;
                            for (int k = 0; k < 4; ++k) {
                                int pv = cr4.p[k];
                                if ((cr4.m0 & (1u << k)) && cr4.rem[k] > loc_max_c0) loc_max_c0 = cr4.rem[k];
                                if (cr4.m1 & (1u << k)) loc_r4_c1.set(pv);
                                if (cr4.m2 & (1u << k)) loc_r4_c2.set(pv);
                                if (cr4.m3 & (1u << k)) loc_r4_c3.set(pv);
                            }
                        }
                        if (local_r4_n == 0) continue;
                        const int* loc_r4_ptr = use_heap_r4 ? local_r4_heap.data() : local_r4_idx;

                        // Tighten mr0_4 using loc_max_c0
                        mr0_4 = 0;
                        for (int k = 0; k < 4; ++k) {
                            int pk = rem_r0[k] + offset;
                            if (adj_g24.has(pk) && (require_distinct25 ? (rem_r0[k] < loc_max_c0) : (rem_r0[k] <= loc_max_c0))) {
                                mr0_4 |= (1u << k);
                            }
                        }
                        if (!mr0_4 || (mr0_1 | mr0_2 | mr0_3 | mr0_4) != 0xFu) continue;

                        BitsetT used_r0 = used_d0 | tr0.mask;

                        auto check_other2 = [&](int16_t u, int16_t w, const BitsetT& adjA, const BitsetT& adjB) -> bool {
                            int pu = u + offset, pw = w + offset;
                            return (adjA.has(pu) && adjB.has(pw)) || (adjA.has(pw) && adjB.has(pu));
                        };

                        auto filter_col_rem3 = [&](const Rem3* src, uint32_t cnt, const BitsetT& r4_col_mask,
                                                   const BitsetT& adjA, const BitsetT& adjB,
                                                   std::vector<Rem3>& dst, BitsetT& out_mask) {
                            dst.clear();
                            out_mask = BitsetT::zero();
                            for (uint32_t q = 0; q < cnt; ++q) {
                                const Rem3& rm = src[q];
                                bool ha = r4_col_mask.has(rm.a + offset);
                                bool hb = r4_col_mask.has(rm.b + offset);
                                bool hc = r4_col_mask.has(rm.c + offset);
                                if (!ha && !hb && !hc) continue;
                                if (require_distinct25 && !rem3_disjoint(rm, used_r0)) continue;
                                bool keep = false;
                                if (ha && check_other2(rm.b, rm.c, adjA, adjB)) {
                                    out_mask.set(rm.a + offset); keep = true;
                                }
                                if (hb && check_other2(rm.a, rm.c, adjA, adjB)) {
                                    out_mask.set(rm.b + offset); keep = true;
                                }
                                if (hc && check_other2(rm.a, rm.b, adjA, adjB)) {
                                    out_mask.set(rm.c + offset); keep = true;
                                }
                                if (keep) dst.push_back(rm);
                            }
                        };

                        bool any_c4 = false;
                        uint32_t c4_bits = 0;
                        for (int k = 0; k < 4; ++k) {
                            bool ok4 = false;
                            if (mr0_4 & (1u << k)) {
                                int16_t v = rem_r0[k];
                                uint32_t cnt;
                                const Rem3* ptr = get_pair_begin(v, g[24], cnt);
                                for (uint32_t q = 0; q < cnt; ++q) {
                                    const Rem3& rm = ptr[q];
                                    if (require_distinct25 && !rem3_disjoint(rm, used_r0)) continue;
                                    int pa = rm.a + offset, pb = rm.b + offset, pc = rm.c + offset;
                                    if ((adj_g6.has(pa) && check_other2(rm.b, rm.c, adj_x22, adj_g18)) ||
                                        (adj_g6.has(pb) && check_other2(rm.a, rm.c, adj_x22, adj_g18)) ||
                                        (adj_g6.has(pc) && check_other2(rm.a, rm.b, adj_x22, adj_g18))) {
                                        ok4 = true;
                                        break;
                                    }
                                }
                            }
                            c4_ok_arr[k] = ok4;
                            if (ok4) { any_c4 = true; c4_bits |= (1u << k); }
                        }
                        if (!any_c4) continue;

                        // Check if any valid assignment (i04, k1, k2, k3) exists in adj_mask!
                        bool any_assign = false;
                        uint32_t need_k1 = 0, need_k2 = 0, need_k3 = 0;
                        for (int i04 = 0; i04 < 4; ++i04) {
                            if (!(c4_bits & (1u << i04))) continue;
                            uint32_t rest = 0xFu ^ (1u << i04);
                            uint32_t m1 = mr0_1 & rest;
                            uint32_t m2 = mr0_2 & rest;
                            uint32_t m3 = mr0_3 & rest;
                            if (!m1 || !m2 || !m3) continue;
                            if ((m1 | m2 | m3) != rest) continue;
                            if (__builtin_popcount(m1 | m2) < 2 || __builtin_popcount(m1 | m3) < 2 || __builtin_popcount(m2 | m3) < 2) continue;
                            any_assign = true;
                            need_k1 |= m1;
                            need_k2 |= m2;
                            need_k3 |= m3;
                        }
                        if (!any_assign) continue;

                        uint32_t c1_bits = 0, c2_bits = 0, c3_bits = 0;
                        for (int k = 0; k < 4; ++k) {
                            int16_t v = rem_r0[k];
                            if (need_k1 & (1u << k)) {
                                uint32_t cnt1;
                                const Rem3* p1 = get_pair_begin(v, g[6], cnt1);
                                filter_col_rem3(p1, cnt1, loc_r4_c1, adj_x22, adj_g18, ws.c1_arr[k], c1_msk[k]);
                                if (!ws.c1_arr[k].empty()) c1_bits |= (1u << k);
                            } else {
                                ws.c1_arr[k].clear();
                            }
                            if (need_k2 & (1u << k)) {
                                uint32_t cnt2;
                                const Rem3* p2 = get_pair_begin(v, g[12], cnt2);
                                filter_col_rem3(p2, cnt2, loc_r4_c2, adj_g6, adj_g18, ws.c2_arr[k], c2_msk[k]);
                                if (!ws.c2_arr[k].empty()) c2_bits |= (1u << k);
                            } else {
                                ws.c2_arr[k].clear();
                            }
                            if (need_k3 & (1u << k)) {
                                uint32_t cnt3;
                                const Rem3* p3 = get_pair_begin(v, g[18], cnt3);
                                filter_col_rem3(p3, cnt3, loc_r4_c3, adj_g6, adj_x22, ws.c3_arr[k], c3_msk[k]);
                                if (!ws.c3_arr[k].empty()) c3_bits |= (1u << k);
                            } else {
                                ws.c3_arr[k].clear();
                            }
                        }
                        if (!c1_bits || !c2_bits || !c3_bits) continue;

                        for (int i04 = 0; i04 < 4; ++i04) {
                            if (!c4_ok_arr[i04]) continue;
                            g[4] = rem_r0[i04];

                            int o_idx[3];
                            int oi = 0;
                            for (int k = 0; k < 4; ++k) if (k != i04) o_idx[oi++] = k;

                            for (int pr0 = 0; pr0 < 6; ++pr0) {
                                int k1 = o_idx[perm3_all[pr0][0]];
                                if (ws.c1_arr[k1].empty()) continue;
                                int k2 = o_idx[perm3_all[pr0][1]];
                                if (ws.c2_arr[k2].empty()) continue;
                                int k3 = o_idx[perm3_all[pr0][2]];
                                if (ws.c3_arr[k3].empty()) continue;

                                g[1] = rem_r0[k1];
                                g[2] = rem_r0[k2];
                                g[3] = rem_r0[k3];

                                const BitsetT& c1_mask = c1_msk[k1];
                                const BitsetT& c2_mask = c2_msk[k2];
                                const BitsetT& c3_mask = c3_msk[k3];
                                const auto& c1_valid = ws.c1_arr[k1];
                                const auto& c2_valid = ws.c2_arr[k2];
                                const auto& c3_valid = ws.c3_arr[k3];
                                uint32_t c1_n = (uint32_t)c1_valid.size();
                                uint32_t c2_n = (uint32_t)c2_valid.size();
                                uint32_t c3_n = (uint32_t)c3_valid.size();

                                ++nodes_r0;

                                for (uint32_t li = 0; li < local_r4_n; ++li) {
                                    const auto& cr4 = ws.valid_r4[loc_r4_ptr[li]];
                                    if (!cr4.mask.overlaps(c1_mask) || !cr4.mask.overlaps(c2_mask) || !cr4.mask.overlaps(c3_mask)) continue;

                                    uint32_t m1 = 0, m2 = 0, m3 = 0;
                                    for (int k = 0; k < 4; ++k) {
                                        int pk = cr4.p[k];
                                        if (c1_mask.has(pk)) m1 |= (1u << k);
                                        if (c2_mask.has(pk)) m2 |= (1u << k);
                                        if (c3_mask.has(pk)) m3 |= (1u << k);
                                    }
                                    uint32_t m0 = cr4.m0;
                                    if ((m0 | m1 | m2 | m3) != 0xFu) continue;

                                    BitsetT used_r04 = used_r0 | cr4.mask;

                                    for (int i40 = 0; i40 < 4; ++i40) {
                                        if (!(m0 & (1u << i40))) continue;
                                        g[20] = cr4.rem[i40];
                                        if (require_distinct25 ? (g[20] <= g[4]) : (g[20] < g[4])) continue;

                                        int16_t r4_other[3];
                                        int idx_4 = 0;
                                        uint32_t om_map[3];
                                        for (int k = 0; k < 4; ++k) if (k != i40) {
                                            r4_other[idx_4] = cr4.rem[k];
                                            om_map[idx_4] = (1u << k);
                                            ++idx_4;
                                        }

                                        uint32_t c0_cnt = 0;
                                        const Rem3* c0_ptr = nullptr;
                                        bool c0_loaded = false;
                                        uint32_t c0_n = 0;

                                        for (int pr4 = 0; pr4 < 6; ++pr4) {
                                            int p4_1 = perm3_all[pr4][0];
                                            if (!(m1 & om_map[p4_1])) continue;
                                            int p4_2 = perm3_all[pr4][1];
                                            if (!(m2 & om_map[p4_2])) continue;
                                            int p4_3 = perm3_all[pr4][2];
                                            if (!(m3 & om_map[p4_3])) continue;

                                            g[21] = r4_other[p4_1];
                                            g[22] = r4_other[p4_2];
                                            g[23] = r4_other[p4_3];

                                            if (!c0_loaded) {
                                                c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);
                                                c0_loaded = true;
                                                if (c0_cnt == 0) break;
                                                BitsetT c0_mask;
                                                c0_n = filter_rem3(c0_ptr, c0_cnt, used_r04, ws.c0_buf, c0_mask);
                                                if (c0_n == 0) break;
                                            }
                                            if (c0_n == 0) break;

                                            ++nodes_r4;

                                            for (uint32_t ic1 = 0; ic1 < c1_n; ++ic1) {
                                                const Rem3& c1 = c1_valid[ic1];
                                                int16_t rem_c1[2];
                                                if (c1.a == g[21]) { rem_c1[0] = c1.b; rem_c1[1] = c1.c; }
                                                else if (c1.b == g[21]) { rem_c1[0] = c1.a; rem_c1[1] = c1.c; }
                                                else if (c1.c == g[21]) { rem_c1[0] = c1.a; rem_c1[1] = c1.b; }
                                                else continue;

                                                if (require_distinct25 && (cr4.mask.has(rem_c1[0] + offset) || cr4.mask.has(rem_c1[1] + offset))) continue;

                                                bool c1_0_ok = adj_x22.has(rem_c1[0] + offset) && adj_g18.has(rem_c1[1] + offset);
                                                bool c1_1_ok = adj_x22.has(rem_c1[1] + offset) && adj_g18.has(rem_c1[0] + offset);
                                                if (!c1_0_ok && !c1_1_ok) continue;

                                                BitsetT used_c1 = used_r04;
                                                used_c1.set(rem_c1[0] + offset);
                                                used_c1.set(rem_c1[1] + offset);

                                                for (uint32_t ic3 = 0; ic3 < c3_n; ++ic3) {
                                                    const Rem3& c3 = c3_valid[ic3];
                                                    int16_t rem_c3[2];
                                                    if (c3.a == g[23]) { rem_c3[0] = c3.b; rem_c3[1] = c3.c; }
                                                    else if (c3.b == g[23]) { rem_c3[0] = c3.a; rem_c3[1] = c3.c; }
                                                    else if (c3.c == g[23]) { rem_c3[0] = c3.a; rem_c3[1] = c3.b; }
                                                    else continue;

                                                    if (require_distinct25 && (used_c1.has(rem_c3[0] + offset) || used_c1.has(rem_c3[1] + offset))) continue;

                                                    bool c3_0_ok = adj_g6.has(rem_c3[0] + offset) && adj_x22.has(rem_c3[1] + offset);
                                                    bool c3_1_ok = adj_g6.has(rem_c3[1] + offset) && adj_x22.has(rem_c3[0] + offset);
                                                    if (!c3_0_ok && !c3_1_ok) continue;

                                                    BitsetT used_c13 = used_c1;
                                                    used_c13.set(rem_c3[0] + offset);
                                                    used_c13.set(rem_c3[1] + offset);

                                                    int d1_base_s = g[4] + g[12] + g[20];
                                                    int d1_base_q = g[4]*g[4] + g[12]*g[12] + g[20]*g[20];

                                                    for (int sw1 = 0; sw1 < 2; ++sw1) {
                                                        if (sw1 ? !c1_1_ok : !c1_0_ok) continue;
                                                        g[11] = rem_c1[sw1];
                                                        g[16] = rem_c1[1 - sw1];

                                                        for (int sw3 = 0; sw3 < 2; ++sw3) {
                                                            if (sw3 ? !c3_1_ok : !c3_0_ok) continue;
                                                            g[8]  = rem_c3[sw3];
                                                            g[13] = rem_c3[1 - sw3];

                                                            int s1_d1 = d1_base_s + g[8] + g[16];
                                                            int q_d1  = d1_base_q + g[8]*g[8] + g[16]*g[16];
                                                            if (!allow_d1_free && s1_d1 != -r && q_d1 != K2) continue;

                                                            finish_middle(g, used_c13, c2_valid.data(), c2_n, ws.c0_buf.data(), c0_n, s1_d1, q_d1);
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

static std::string grid_json(const std::array<int16_t, 25>& g) {
    std::ostringstream oss;
    oss << "[";
    for (int r = 0; r < 5; ++r) {
        oss << (r ? ",[" : "[");
        for (int c = 0; c < 5; ++c) oss << (c ? "," : "") << (int)g[5 * r + c];
        oss << "]";
    }
    oss << "]";
    return oss.str();
}

int main(int argc, char** argv) {
    SqTable sq;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        sq.init(2000);
        Workspace23<Bitset256> ws256;
        Workspace23<Bitset512> ws512;

        Solver23Fast<Bitset256> test10(0, 10, sq, ws256, false, false);
        test10.solve();
        Solver23Fast<Bitset256> test30(0, 30, sq, ws256, false, false);
        test30.solve();
        Solver23Fast<Bitset256> test34(0, 34, sq, ws256, false, false);
        test34.solve();

        Solver23Fast<Bitset512> test34_512(0, 34, sq, ws512, false, false);
        test34_512.solve();

        Solver23Fast<Bitset256> test_m1(1, 15, sq, ws256, false, false);
        test_m1.solve();
        Solver23Fast<Bitset256> test_m2(2, 18, sq, ws256, false, false);
        test_m2.solve();

        std::cout << "SELF_TEST all S2=10: t1=" << test10.seen_t1.size() << " t2=" << test10.seen_t2.size() << " e24=" << test10.seen_24.size() << "\n";
        std::cout << "SELF_TEST all S2=30: t1=" << test30.seen_t1.size() << " t2=" << test30.seen_t2.size() << " e24=" << test30.seen_24.size() << "\n";
        std::cout << "SELF_TEST all S2=34: t1=" << test34.seen_t1.size() << " t2=" << test34.seen_t2.size() << " e24=" << test34.seen_24.size() << "\n";
        std::cout << "SELF_TEST 1mod5 K2=15 (S2X=370): t1=" << test_m1.seen_t1.size() << " t2=" << test_m1.seen_t2.size() << " e24=" << test_m1.seen_24.size() << "\n";
        std::cout << "SELF_TEST 2mod5 K2=18 (S2X=430): t1=" << test_m2.seen_t1.size() << " t2=" << test_m2.seen_t2.size() << " e24=" << test_m2.seen_24.size() << "\n";

        bool ok = (test10.seen_t1.size() == 29 && test10.seen_t2.size() == 10 && test10.seen_24.size() == 34 &&
                   test30.seen_t1.size() == 23 && test30.seen_t2.size() == 0  && test30.seen_24.size() == 60 &&
                   test34.seen_t1.size() == 36 && test34.seen_t2.size() == 16 && test34.seen_24.size() == 94 &&
                   test34_512.seen_t1.size() == 36 && test34_512.seen_t2.size() == 16 && test34_512.seen_24.size() == 94 &&
                   test_m1.seen_24.size() > 0 && test_m2.seen_24.size() > 0);
        std::cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }

    if (argc < 4) {
        std::cerr << "Usage: hunt_23_fast <all|1mod5|2mod5> <s2_start> <s2_end> [out_jsonl] [print_every] [--allow-d1-free]\n";
        return 1;
    }

    bool allow_d1_free = false;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--allow-d1-free") allow_d1_free = true;
        else pos.push_back(a);
    }

    std::string mode = pos[0];
    int r = 0;
    if (mode == "all") r = 0;
    else if (mode == "1mod5") r = 1;
    else if (mode == "2mod5") r = 2;
    else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 2;
    }

    int64_t s2_start = std::atoll(pos[1].c_str());
    int64_t s2_end   = std::atoll(pos[2].c_str());
    std::string out_jsonl = (pos.size() >= 4) ? pos[3] : "";
    int print_every       = (pos.size() >= 5) ? std::atoi(pos[4].c_str()) : 250;

    int k2_start, k2_end, k2_step;
    if (r == 0) {
        if (s2_start % 2 != 0) ++s2_start;
        if (s2_end % 2 != 0) --s2_end;
        k2_start = (int)s2_start;
        k2_end   = (int)s2_end;
        k2_step  = 2;
    } else {
        int expected_mod50 = (r == 1) ? 20 : 30;
        while (s2_start <= s2_end && ((s2_start % 50) + 50) % 50 != expected_mod50) ++s2_start;
        while (s2_end >= s2_start && ((s2_end % 50) + 50) % 50 != expected_mod50) --s2_end;
        k2_start = (int)((s2_start + 5 * r * r) / 25);
        k2_end   = (int)((s2_end   + 5 * r * r) / 25);
        k2_step  = 2;
    }

    if (k2_start > k2_end) {
        std::cout << "EMPTY_RANGE\n";
        return 0;
    }

    sq.init(2 * k2_end + 200);

    std::ofstream fout;
    if (!out_jsonl.empty() && out_jsonl != "-") {
        fout.open(out_jsonl, std::ios::out | std::ios::trunc);
        if (!fout) {
            std::cerr << "Failed to open output file: " << out_jsonl << "\n";
            return 2;
        }
    }

    Workspace23<Bitset256> ws256;
    Workspace23<Bitset512> ws512;

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t tot_nodes_r0 = 0, tot_nodes_r4 = 0;
    uint64_t tot_t1 = 0, tot_t2 = 0, tot_24 = 0, tot_22_d0 = 0;
    int tested = 0;

    for (int k2 = k2_start; k2 <= k2_end; k2 += k2_step) {
        int64_t s2x = (r == 0) ? k2 : (25LL * k2 - 5LL * r * r);
        int est_B = (r == 0)
            ? (int)std::ceil(std::sqrt(std::max(0.0, 0.8 * (k2 - 5)))) + 1
            : (int)std::ceil((std::sqrt(std::max(0.0, 20.0 * k2 - 4.0 * r * r - 100.0)) + r) / 5.0) + 1;

        auto t0 = std::chrono::steady_clock::now();
        int B_used = 0;
        size_t n_tuples = 0;
        uint64_t nr0 = 0, nr4 = 0;
        size_t nt1 = 0, nt2 = 0, ne24 = 0, n22 = 0;
        std::vector<Hit23> hits;

        if (est_B <= 126) {
            Solver23Fast<Bitset256> solver(r, k2, sq, ws256, true, allow_d1_free);
            solver.solve();
            B_used = solver.B;
            n_tuples = solver.ws.tuples.size();
            nr0 = solver.nodes_r0;
            nr4 = solver.nodes_r4;
            nt1 = solver.seen_t1.size();
            nt2 = solver.seen_t2.size();
            ne24 = solver.seen_24.size();
            n22 = solver.seen_22_d0.size();
            hits = std::move(solver.hits);
        } else {
            Solver23Fast<Bitset512> solver(r, k2, sq, ws512, true, allow_d1_free);
            solver.solve();
            B_used = solver.B;
            n_tuples = solver.ws.tuples.size();
            nr0 = solver.nodes_r0;
            nr4 = solver.nodes_r4;
            nt1 = solver.seen_t1.size();
            nt2 = solver.seen_t2.size();
            ne24 = solver.seen_24.size();
            n22 = solver.seen_22_d0.size();
            hits = std::move(solver.hits);
        }
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        tot_nodes_r0 += nr0;
        tot_nodes_r4 += nr4;
        tot_t1 += nt1;
        tot_t2 += nt2;
        tot_24 += ne24;
        tot_22_d0 += n22;
        ++tested;

        if (!hits.empty() && fout.is_open()) {
            for (const auto& h : hits) {
                fout << "{\"type\":" << h.type
                     << ",\"mode\":\"" << mode << "\""
                     << ",\"S2\":" << h.S2
                     << ",\"K2\":" << h.K2
                     << ",\"s1_d1\":" << h.s1_d1
                     << ",\"q_d1\":" << h.q_d1
                     << ",\"err24\":" << h.err24
                     << ",\"grid\":" << grid_json(h.grid) << "}\n";
            }
            fout.flush();
        }

        if ((tested - 1) % print_every == 0 || k2 == k2_end || !nt1 || !nt2 || !ne24) {
            if ((tested - 1) % print_every == 0 || k2 == k2_end || nt1 > 0 || nt2 > 0 || ne24 > 0) {
                std::cout << mode << " S2=" << s2x << " K2=" << k2 << " B=" << B_used
                          << " tuples=" << n_tuples
                          << " nr0=" << nr0 << " nr4=" << nr4
                          << " t1=" << nt1 << " t2=" << nt2 << " e24=" << ne24;
                if (allow_d1_free) std::cout << " d0_22=" << n22;
                std::cout << " dt=" << dt << "s\n";
            }
        }
        if (nt1 > 0 || nt2 > 0 || ne24 > 0) {
            for (const auto& h : hits) {
                if (h.type >= 1) {
                    std::cout << "FOUND_HIT type=" << h.type << " mode=" << mode
                              << " S2=" << h.S2 << " err24=" << h.err24
                              << " grid=" << grid_json(h.grid) << "\n";
                }
            }
        }
    }

    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "SUMMARY mode=" << mode << " S2=[" << s2_start << "," << s2_end << "]"
              << " tested=" << tested
              << " tot_nr0=" << tot_nodes_r0 << " tot_nr4=" << tot_nodes_r4
              << " tot_t1_orbits=" << tot_t1 << " tot_t2_orbits=" << tot_t2
              << " tot_24_orbits=" << tot_24;
    if (allow_d1_free) std::cout << " tot_22_d0_orbits=" << tot_22_d0;
    std::cout << " total_time=" << dt_all << "s\n";
    return 0;
}
