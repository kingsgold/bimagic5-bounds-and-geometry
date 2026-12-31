// Round 13 Track B: Unified 5-not-div-S1 Exact Single-Threaded C++20 Solver (mod5_exact_v13.cpp)
//
// Lossless v13 upgrades over r12/track_b/mod5_exact_v12.cpp (ported from r12/track_d/general_s2_fast_v13.cpp):
//   - Branchless OK_LUT_T accumulation + BMI2 _pext_u32 4x4 bit transpose for ok_m16 in i1
//   - Hoisted __restrict__ workspace pointers in SolverK2 constructor (and ik loop)
//   - Saved first valid Rem3 index r0_first_k[0..2] in r0c0 to avoid duplicate scan and dead !r0_any check in i04
//   - Hoisted __restrict__ elem_st_ptr check_line_hit_fast lambda + paired L3 prefetches in i40
//
// Lossless v12 upgrades over r11/track_b/mod5_exact_v11.cpp (ported from r11/track_d/general_s2_fast_v12.cpp):
//   - Hoisted __restrict__ workspace pointers (elem_st_ptr, adj4_ptr, row_off_ptr, pair_off_ptr,
//     pair_data_ptr, adj_mask_ptr, cands_ptr, ok_i1_ptr, ok_bits_ptr, ok_m16_ptr) in solve()
//   - Removed redundant elem_st bit-2 check in ik when require_distinct25 == true (already killed by adj4[c0.p[0..3]] = 0)
//   - Early (!hit_6_o0 && !hit_o0_18) short-circuit in bmask before p_6_o1 / p_o1_18 lookups
//   - Lazy-zero r0_union + early if (!r0_any) continue; in i04
//   - Seamless NWORDS=20 (Bitset1280, B_k <= 639, lossless up to K2 <= 510,000) above B_k > 511,
//     keeping NWORDS=16 (Bitset1024, B_k <= 511) up to B_k <= 511
//   - Added --force-nwords <4|8|10|12|16|20> CLI flag for cross-width parity verification
//
// Any integer 5x5 bimagic square with 5 not dividing S1 lifts via X = +-(5A - S1 J) to:
//   x_{i,j} = 5 * k_{i,j} + r,  r in {1, 2}
// with:
//   sum k_i = -r,  sum k_i^2 = K2,  S2(X) = 25 * K2 - 5 * r^2
//   r = 1: K2 odd  (S2(X) === 20 mod 50)
//   r = 2: K2 even (S2(X) === 30 mod 50)
//
// Adaptive BitsetN<NWORDS>:
//   NWORDS=4  ( 256-bit, B_k <= 127)
//   NWORDS=8  ( 512-bit, B_k <= 255)
//   NWORDS=10 ( 640-bit, B_k <= 319)
//   NWORDS=12 ( 768-bit, B_k <= 383)
//   NWORDS=16 (1024-bit, B_k <= 511, lossless up to K2 <= 327,172 [2mod5] / 327,429 [1mod5]; covering K2 <= 326,000)
//   NWORDS=20 (1280-bit, B_k <= 639, lossless up to K2 <= 510,000 [B_k(1,509999)=638, B_k(2,510000)=639])

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <immintrin.h>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

template <int NWORDS>
struct alignas(32) BitsetN {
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
    inline BitsetN operator&(const BitsetN& o) const {
        BitsetN r;
        for (int i = 0; i < NWORDS; ++i) r.w[i] = w[i] & o.w[i];
        return r;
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

// Stores element indices pre-shifted by +offset in [0, 2*B_k]
struct Rem3 {
    uint16_t pa, pb, pc;
};

static consteval std::array<uint8_t, 512> make_match3_lut() {
    std::array<uint8_t, 512> lut{};
    for (int f1 = 1; f1 < 8; ++f1) {
        for (int f2 = 1; f2 < 8; ++f2) {
            for (int f3 = 1; f3 < 8; ++f3) {
                bool ok = false;
                for (int i = 0; i < 3 && !ok; ++i) {
                    if (!((f1 >> i) & 1)) continue;
                    for (int j = 0; j < 3 && !ok; ++j) {
                        if (j == i || !((f2 >> j) & 1)) continue;
                        int k = 3 - i - j;
                        if ((f3 >> k) & 1) ok = true;
                    }
                }
                lut[(f1 << 6) | (f2 << 3) | f3] = ok ? 1 : 0;
            }
        }
    }
    return lut;
}
static constexpr auto MATCH3_LUT = make_match3_lut();

// Transposed k24 LUT: index = col0 | (col1<<4) | (col2<<8) | (col3<<12),
// where bit r of col_j (r in 0..3) is adj(c0.p[r], c1.p[j]).
// Value bits: bit 0 = ok1, bit 1 = ok2, bit 2 = ok3.
static consteval std::array<uint8_t, 65536> make_ok_lut_t() {
    std::array<uint8_t, 65536> lut{};
    for (uint32_t c0 = 0; c0 < 16; ++c0) {
        if (__builtin_popcount(c0) < 2) continue;
        for (uint32_t c1 = 0; c1 < 16; ++c1) {
            if (__builtin_popcount(c1) < 2) continue;
            for (uint32_t c2 = 0; c2 < 16; ++c2) {
                if (__builtin_popcount(c2) < 2) continue;
                for (uint32_t c3 = 0; c3 < 16; ++c3) {
                    if (__builtin_popcount(c3) < 2) continue;
                    uint32_t col[4] = {c0, c1, c2, c3};
                    uint32_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                    for (int j = 0; j < 4; ++j) {
                        m0 |= ((col[j] >> 0) & 1u) << j;
                        m1 |= ((col[j] >> 1) & 1u) << j;
                        m2 |= ((col[j] >> 2) & 1u) << j;
                        m3 |= ((col[j] >> 3) & 1u) << j;
                    }
                    uint32_t mk3 = m0 & m3, in3 = m1 & m2;
                    uint32_t mk2 = m0 & m2, in2 = m1 & m3;
                    uint32_t mk1 = m0 & m1, in1 = m2 & m3;
                    uint8_t ok = 0;
                    if (__builtin_popcount(mk1) >= 2 && __builtin_popcount(in1) >= 2 && ((mk1 | in1) == 0xFu)) ok |= 1;
                    if (__builtin_popcount(mk2) >= 2 && __builtin_popcount(in2) >= 2 && ((mk2 | in2) == 0xFu)) ok |= 2;
                    if (__builtin_popcount(mk3) >= 2 && __builtin_popcount(in3) >= 2 && ((mk3 | in3) == 0xFu)) ok |= 4;
                    lut[c0 | (c1 << 4) | (c2 << 8) | (c3 << 12)] = ok;
                }
            }
        }
    }
    return lut;
}
static const auto OK_LUT_T = make_ok_lut_t();

static consteval std::array<uint8_t, 1024> make_k24_usable_lut() {
    std::array<uint8_t, 1024> lut{};
    for (uint32_t u04_in = 0; u04_in < 8; ++u04_in) {
        for (uint32_t u40_sh = 0; u40_sh < 8; ++u40_sh) {
            uint32_t u40_in = u40_sh << 1;
            for (uint32_t m_in = 0; m_in < 16; ++m_in) {
                uint32_t u04 = 0, u40 = 0;
                for (int i04 = 0; i04 < 3; ++i04) {
                    if (!(u04_in & (1u << i04))) continue;
                    for (int i40 = i04 + 1; i40 < 4; ++i40) {
                        if (!(u40_in & (1u << i40))) continue;
                        uint32_t other_m = 0xFu ^ (1u << i04) ^ (1u << i40);
                        if ((m_in & other_m) == other_m) {
                            u04 |= (1u << i04);
                            u40 |= (1u << i40);
                        }
                    }
                }
                lut[(u04_in << 7) | (u40_sh << 4) | m_in] = (uint8_t)(u04 | (u40 << 4));
            }
        }
    }
    return lut;
}
static const auto K24_USABLE_LUT = make_k24_usable_lut();

static inline int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

static inline void compute_k_bounds(int r, int K2, int& k_min, int& k_max, int& B_k) {
    int64_t rhs = 4LL * K2 - (int64_t)r * r - 20;
    if (rhs < 0) {
        k_min = 0;
        k_max = -1;
        B_k = 0;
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
}

// Generate exact Tuple5 lists for all valid K2 in [K2_lo, K2_hi] (step 2, K2 === r mod 2)
// in a single (k0, k1, k2) sweep.
static void generate_batch_tuples_mod5(
    int r, int K2_lo, int K2_hi, std::vector<std::vector<Tuple5>>& out_tuples
) {
    int n_k2 = (K2_hi - K2_lo) / 2 + 1;
    out_tuples.resize(n_k2);
    for (auto& v : out_tuples) v.clear();

    std::vector<int> kmin_tbl(n_k2), kmax_tbl(n_k2);
    for (int i = 0; i < n_k2; ++i) {
        int b_tmp = 0;
        compute_k_bounds(r, K2_lo + 2 * i, kmin_tbl[i], kmax_tbl[i], b_tmp);
    }

    int k_min_hi = kmin_tbl.back();
    int k_max_hi = kmax_tbl.back();
    if (k_min_hi > k_max_hi) return;

    int k0_max = floor_div(-r - 10, 5);
    for (int k0 = k_min_hi; k0 <= k0_max; ++k0) {
        int64_t q0 = (int64_t)k0 * k0;
        int64_t rem1 = (int64_t)K2_hi - q0;
        int t1 = k0 + r;
        int64_t d1_arg = 12 * rem1 - 3LL * t1 * t1;
        if (d1_arg < 0) continue;
        double s1_rad = std::sqrt((double)d1_arg);
        int k1_lo = std::max(k0 + 1, (int)std::floor((-t1 - s1_rad) / 4.0) - 1);
        int k1_max = std::min({k_max_hi - 3, floor_div(-r - k0 - 6, 4), (int)std::ceil((-t1 + s1_rad) / 4.0) + 1});

        for (int k1 = k1_lo; k1 <= k1_max; ++k1) {
            int64_t q1 = q0 + (int64_t)k1 * k1;
            if (q1 >= K2_hi) {
                if (k1 >= 0) break;
                continue;
            }
            int s2_sum = k0 + k1;
            int64_t rem2 = (int64_t)K2_hi - q1;
            int t2 = s2_sum + r;
            int64_t d2_arg = 6 * rem2 - 2LL * t2 * t2;
            if (d2_arg < 0) continue;
            double s2_rad = std::sqrt((double)d2_arg);
            int k2_min = std::max({k1 + 1, -r - s2_sum - 2 * k_max_hi + 1, (int)std::floor((-t2 - s2_rad) / 3.0) - 1});
            int k2_max = std::min({k_max_hi - 2, floor_div(-r - s2_sum - 3, 3), (int)std::ceil((-t2 + s2_rad) / 3.0) + 1});

            for (int k2 = k2_min; k2 <= k2_max; ++k2) {
                int s3 = s2_sum + k2;
                int64_t q3 = q1 + (int64_t)k2 * k2;
                if (q3 >= K2_hi) {
                    if (k2 >= 0) break;
                    continue;
                }
                int t_sum = s3 + r;
                int64_t disc_hi = 2LL * (K2_hi - q3) - (int64_t)t_sum * t_sum;
                if (disc_hi <= 0) continue;

                int d_cap = std::min(-t_sum - 2 * k2 - 2, 2 * k_max_hi + t_sum);
                if (d_cap < 1) continue;

                int d_max = (int)std::floor(std::sqrt((double)disc_hi) + 1e-9);
                if ((int64_t)(d_max + 1) * (d_max + 1) <= disc_hi) ++d_max;
                while ((int64_t)d_max * d_max > disc_hi) --d_max;
                if (d_max > d_cap) d_max = d_cap;
                if (d_max < 1) continue;

                int64_t disc_lo = 2LL * (K2_lo - q3) - (int64_t)t_sum * t_sum;
                int d_min = 1;
                if (disc_lo > 1) {
                    d_min = (int)std::ceil(std::sqrt((double)disc_lo) - 1e-9);
                    while ((int64_t)(d_min - 1) * (d_min - 1) >= disc_lo) --d_min;
                    while ((int64_t)d_min * d_min < disc_lo) ++d_min;
                }
                if (d_min > d_max) continue;

                int par = (-t_sum) & 1;
                if ((d_min & 1) != par) ++d_min;
                for (int d = d_min; d <= d_max; d += 2) {
                    int k3 = (-t_sum - d) / 2;
                    int k4 = (-t_sum + d) / 2;
                    int64_t k2_val = q3 + (int64_t)k3 * k3 + (int64_t)k4 * k4;
                    if (k2_val < K2_lo || k2_val > K2_hi) continue;
                    int idx = (int)((k2_val - K2_lo) >> 1);
                    if (k0 >= kmin_tbl[idx] && k4 <= kmax_tbl[idx]) {
                        out_tuples[idx].push_back({{(int16_t)k0, (int16_t)k1, (int16_t)k2, (int16_t)k3, (int16_t)k4}});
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
struct Workspace {
    using BS = BitsetN<NWORDS>;
    struct CandHot {
        uint16_t p[4];
    };

    std::vector<Tuple5> tuples;
    std::vector<uint32_t> by1_cnt, by1_off, by1_data;
    std::vector<int32_t> row_off;
    std::vector<uint16_t> counts;
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;
    std::vector<BS> adj_mask;
    std::vector<CandHot> cands;
    int last_range = -1;
    std::vector<Rem3> c0_heap, r0_skel_heap, r4_skel_heap;
    std::vector<uint16_t> ok_i1, ok_m16;
    std::vector<uint8_t> ok_bits;
    alignas(32) uint8_t elem_st[NWORDS * 64 + 32];
    alignas(32) uint8_t adj4[NWORDS * 64 + 32];
};

template <int NWORDS>
struct SolverK2 {
    using BS = BitsetN<NWORDS>;
    using CandHot = typename Workspace<NWORDS>::CandHot;
    static constexpr int MAX_B = NWORDS * 32 - 1;

    int r;
    int K2;
    int64_t S2X;
    int k_min, k_max;
    int B_k;
    int offset;
    int range;
    bool require_distinct25;
    const SqTable& sq;
    Workspace<NWORDS>& ws;

    uint64_t nodes = 0;
    uint64_t skels_checked = 0;
    uint64_t solutions = 0;
    std::array<int16_t, 25> first_sol_k{};

    inline bool in_box(int k) const { return k >= k_min && k <= k_max; }

    inline int pair_id_p(int px, int py) const {
        if (px > py) std::swap(px, py);
        return ws.row_off[px] + py;
    }

    inline const Rem3* get_pair_begin_p(int px, int py, uint32_t& count) const {
        if (px == py) { count = 0; return nullptr; }
        int pid = pair_id_p(px, py);
        uint32_t s = ws.pair_off[pid];
        uint32_t e = ws.pair_off[pid + 1];
        count = e - s;
        return ws.pair_data.data() + s;
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        return get_pair_begin_p(x + offset, y + offset, count);
    }

    SolverK2(int r_val, int k2_val, const SqTable& sq_ref, Workspace<NWORDS>& ws_ref,
             std::vector<Tuple5>&& pre_tuples, bool distinct25 = true)
        : r(r_val), K2(k2_val), require_distinct25(distinct25), sq(sq_ref), ws(ws_ref) {
        S2X = 25LL * K2 - 5LL * r * r;
        compute_k_bounds(r, K2, k_min, k_max, B_k);
        if (k_min > k_max) {
            offset = 0;
            range = 1;
            ws.tuples.clear();
            return;
        }
        if (B_k > MAX_B) {
            std::cerr << "Error: B_k=" << B_k << " exceeds Bitset" << (NWORDS * 64)
                      << " capacity (" << MAX_B << ").\n";
            std::exit(2);
        }
        offset = B_k;
        range = 2 * B_k + 1;

        ws.tuples = std::move(pre_tuples);
        if ((int)ws.by1_cnt.size() < range) ws.by1_cnt.assign(range, 0);
        if ((int)ws.by1_off.size() < range + 1) ws.by1_off.resize(range + 1);
        if ((int)ws.adj_mask.size() < range) ws.adj_mask.resize(range);
        std::fill(ws.adj_mask.begin(), ws.adj_mask.begin() + range, BS::zero());

        if (ws.last_range != range) {
            ws.row_off.resize(range);
            for (int px = 0; px < range; ++px) {
                ws.row_off[px] = px * (2 * range - px - 1) / 2 - px - 1;
            }
            ws.last_range = range;
        }

        int num_pairs = range * (range - 1) / 2;
        if ((int)ws.counts.size() < num_pairs) ws.counts.assign(num_pairs, 0);

        uint32_t* __restrict__ by1_cnt_p = ws.by1_cnt.data();
        const int32_t* __restrict__ row_off_p = ws.row_off.data();
        uint16_t* __restrict__ counts_p = ws.counts.data();
        BS* __restrict__ adj_mask_p = ws.adj_mask.data();
        const int n_tuples = (int)ws.tuples.size();
        const Tuple5* __restrict__ tup_p = ws.tuples.data();

        for (int tid = 0; tid < n_tuples; ++tid) {
            const auto& t = tup_p[tid];
            const int p0 = t.v[0] + offset, p1 = t.v[1] + offset, p2 = t.v[2] + offset, p3 = t.v[3] + offset, p4 = t.v[4] + offset;
            by1_cnt_p[p0]++; by1_cnt_p[p1]++; by1_cnt_p[p2]++; by1_cnt_p[p3]++; by1_cnt_p[p4]++;
            const int32_t r0 = row_off_p[p0], r1 = row_off_p[p1], r2 = row_off_p[p2], r3 = row_off_p[p3];
            counts_p[r0 + p1]++; counts_p[r0 + p2]++; counts_p[r0 + p3]++; counts_p[r0 + p4]++;
            counts_p[r1 + p2]++; counts_p[r1 + p3]++; counts_p[r1 + p4]++;
            counts_p[r2 + p3]++; counts_p[r2 + p4]++;
            counts_p[r3 + p4]++;
            adj_mask_p[p0].set(p1); adj_mask_p[p0].set(p2); adj_mask_p[p0].set(p3); adj_mask_p[p0].set(p4);
            adj_mask_p[p1].set(p0); adj_mask_p[p1].set(p2); adj_mask_p[p1].set(p3); adj_mask_p[p1].set(p4);
            adj_mask_p[p2].set(p0); adj_mask_p[p2].set(p1); adj_mask_p[p2].set(p3); adj_mask_p[p2].set(p4);
            adj_mask_p[p3].set(p0); adj_mask_p[p3].set(p1); adj_mask_p[p3].set(p2); adj_mask_p[p3].set(p4);
            adj_mask_p[p4].set(p0); adj_mask_p[p4].set(p1); adj_mask_p[p4].set(p2); adj_mask_p[p4].set(p3);
        }

        ws.by1_off[0] = 0;
        uint32_t* __restrict__ by1_off_p = ws.by1_off.data();
        for (int p = 0; p < range; ++p) by1_off_p[p + 1] = by1_off_p[p] + by1_cnt_p[p];
        if (ws.by1_data.size() < by1_off_p[range]) ws.by1_data.resize(by1_off_p[range]);
        uint32_t* __restrict__ by1_data_p = ws.by1_data.data();
        for (int tid = 0; tid < n_tuples; ++tid) {
            const auto& t = tup_p[tid];
            for (int i = 0; i < 5; ++i) {
                int p = t.v[i] + offset;
                by1_data_p[by1_off_p[p] + (--by1_cnt_p[p])] = (uint32_t)tid;
            }
        }

        if ((int)ws.pair_off.size() < num_pairs + 1) ws.pair_off.resize(num_pairs + 1);
        uint32_t* __restrict__ pair_off_p = ws.pair_off.data();
        pair_off_p[0] = 0;
        for (int i = 0; i < num_pairs; ++i) pair_off_p[i + 1] = pair_off_p[i] + counts_p[i];
        if (ws.pair_data.size() < pair_off_p[num_pairs]) ws.pair_data.resize(pair_off_p[num_pairs]);
        Rem3* __restrict__ pair_data_p = ws.pair_data.data();

        for (int tid = 0; tid < n_tuples; ++tid) {
            const auto& t = tup_p[tid];
            const uint16_t p0 = (uint16_t)(t.v[0] + offset);
            const uint16_t p1 = (uint16_t)(t.v[1] + offset);
            const uint16_t p2 = (uint16_t)(t.v[2] + offset);
            const uint16_t p3 = (uint16_t)(t.v[3] + offset);
            const uint16_t p4 = (uint16_t)(t.v[4] + offset);
            const int32_t r0 = row_off_p[p0], r1 = row_off_p[p1], r2 = row_off_p[p2], r3 = row_off_p[p3];
            int pid;
            pid = r0 + p1; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p2, p3, p4};
            pid = r0 + p2; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p1, p3, p4};
            pid = r0 + p3; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p1, p2, p4};
            pid = r0 + p4; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p1, p2, p3};
            pid = r1 + p2; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p0, p3, p4};
            pid = r1 + p3; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p0, p2, p4};
            pid = r1 + p4; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p0, p2, p3};
            pid = r2 + p3; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p0, p1, p4};
            pid = r2 + p4; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p0, p1, p3};
            pid = r3 + p4; pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {p0, p1, p2};
        }
    }

    inline bool rem3_ok_dist(const Rem3& rm) const {
        return ((ws.elem_st[rm.pa] | ws.elem_st[rm.pb] | ws.elem_st[rm.pc]) & 3u) == 1u;
    }

    inline bool rem3_ok_nodist(const Rem3& rm) const {
        return ((ws.elem_st[rm.pa] | ws.elem_st[rm.pb] | ws.elem_st[rm.pc]) & 1u) != 0u;
    }

    inline void mark_rem3(BS& used, const Rem3& rm) const {
        used.set(rm.pa);
        used.set(rm.pb);
        used.set(rm.pc);
    }

    inline bool rem3_matches_3masks_dist(const Rem3& rm, const BS& m1, const BS& m2) const {
        uint8_t sa = ws.elem_st[rm.pa], sb = ws.elem_st[rm.pb], sc = ws.elem_st[rm.pc];
        if (((sa | sb | sc) & 3u) != 1u) return false;
        uint32_t f3 = (uint32_t)(sa & 1u) | ((uint32_t)(sb & 1u) << 1) | ((uint32_t)(sc & 1u) << 2);
        uint32_t f1 = (uint32_t)m1.has(rm.pa) | ((uint32_t)m1.has(rm.pb) << 1) | ((uint32_t)m1.has(rm.pc) << 2);
        if (!f1) return false;
        uint32_t f2 = (uint32_t)m2.has(rm.pa) | ((uint32_t)m2.has(rm.pb) << 1) | ((uint32_t)m2.has(rm.pc) << 2);
        if (!f2) return false;
        return MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3] != 0;
    }

    inline bool rem3_matches_3masks(const Rem3& rm, const BS& m1, const BS& m2) const {
        uint32_t f3 = (uint32_t)(ws.elem_st[rm.pa] & 1u)
                    | ((uint32_t)(ws.elem_st[rm.pb] & 1u) << 1)
                    | ((uint32_t)(ws.elem_st[rm.pc] & 1u) << 2);
        if (!f3) return false;
        uint32_t f1 = (uint32_t)m1.has(rm.pa) | ((uint32_t)m1.has(rm.pb) << 1) | ((uint32_t)m1.has(rm.pc) << 2);
        if (!f1) return false;
        uint32_t f2 = (uint32_t)m2.has(rm.pa) | ((uint32_t)m2.has(rm.pb) << 1) | ((uint32_t)m2.has(rm.pc) << 2);
        if (!f2) return false;
        return MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3] != 0;
    }

    inline bool check_line_hit(const Rem3* ptr, uint32_t cnt, const BS& r0_union, bool& out_hit) const {
        bool any_ok = false;
        if (require_distinct25) {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& rm = ptr[k];
                if (rem3_ok_dist(rm)) {
                    any_ok = true;
                    if (r0_union.has(rm.pa) || r0_union.has(rm.pb) || r0_union.has(rm.pc)) {
                        out_hit = true;
                        return true;
                    }
                }
            }
        } else {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& rm = ptr[k];
                if (rem3_ok_nodist(rm)) {
                    any_ok = true;
                    if (r0_union.has(rm.pa) || r0_union.has(rm.pb) || r0_union.has(rm.pc)) {
                        out_hit = true;
                        return true;
                    }
                }
            }
        }
        out_hit = false;
        return any_ok;
    }

    inline bool build_line_mask(const Rem3* ptr, uint32_t cnt, BS& out_mask) const {
        if (require_distinct25) {
            uint32_t k = 0;
            for (; k < cnt; ++k) {
                if (rem3_ok_dist(ptr[k])) break;
            }
            if (k == cnt) return false;
            out_mask = BS::zero();
            out_mask.set(ptr[k].pa); out_mask.set(ptr[k].pb); out_mask.set(ptr[k].pc);
            for (++k; k < cnt; ++k) {
                const Rem3& rm = ptr[k];
                if (rem3_ok_dist(rm)) {
                    out_mask.set(rm.pa); out_mask.set(rm.pb); out_mask.set(rm.pc);
                }
            }
            return true;
        } else {
            uint32_t k = 0;
            for (; k < cnt; ++k) {
                if (rem3_ok_nodist(ptr[k])) break;
            }
            if (k == cnt) return false;
            out_mask = BS::zero();
            out_mask.set(ptr[k].pa); out_mask.set(ptr[k].pb); out_mask.set(ptr[k].pc);
            for (++k; k < cnt; ++k) {
                const Rem3& rm = ptr[k];
                if (rem3_ok_nodist(rm)) {
                    out_mask.set(rm.pa); out_mask.set(rm.pb); out_mask.set(rm.pc);
                }
            }
            return true;
        }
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

        uint16_t p_g22 = (uint16_t)(g[22] + offset);
        uint16_t p_g13 = (uint16_t)(g[13] + offset);

        for (uint32_t ic2 = 0; ic2 < c2_cnt; ++ic2) {
            const Rem3& c2 = c2_ptr[ic2];
            uint16_t rem_c2[2];
            if (c2.pa == p_g22) { rem_c2[0] = c2.pb; rem_c2[1] = c2.pc; }
            else if (c2.pb == p_g22) { rem_c2[0] = c2.pa; rem_c2[1] = c2.pc; }
            else if (c2.pc == p_g22) { rem_c2[0] = c2.pa; rem_c2[1] = c2.pb; }
            else continue;

            if (require_distinct25 && (used_r04.has(rem_c2[0]) || used_r04.has(rem_c2[1]))) continue;

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                uint16_t pk7 = rem_c2[sw_c2];
                uint16_t pk17 = rem_c2[1 - sw_c2];
                if (!r1_mask.has(pk7) || !r3_mask.has(pk17)) continue;

                int16_t k7 = (int16_t)pk7 - offset;
                int16_t k17 = (int16_t)pk17 - offset;
                g[7] = k7;
                g[17] = k17;
                BS used_c2 = used_r04;
                used_c2.set(pk7);
                used_c2.set(pk17);

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    uint16_t rem_r2[2];
                    if (r2.pa == p_g13) { rem_r2[0] = r2.pb; rem_r2[1] = r2.pc; }
                    else if (r2.pb == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pc; }
                    else if (r2.pc == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pb; }
                    else continue;

                    if (require_distinct25 && (used_c2.has(rem_r2[0]) || used_c2.has(rem_r2[1]))) continue;

                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        uint16_t pk10 = rem_r2[sw_r2];
                        uint16_t pk14 = rem_r2[1 - sw_r2];
                        if (!c0_mask.has(pk10)) continue;

                        int16_t k10 = (int16_t)pk10 - offset;
                        int16_t k14 = (int16_t)pk14 - offset;
                        g[10] = k10;
                        g[14] = k14;
                        BS used_r2 = used_c2;
                        used_r2.set(pk10);
                        used_r2.set(pk14);

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            uint16_t rem_c0[2];
                            if (c0.pa == pk10) { rem_c0[0] = c0.pb; rem_c0[1] = c0.pc; }
                            else if (c0.pb == pk10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pc; }
                            else if (c0.pc == pk10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pb; }
                            else continue;

                            if (require_distinct25 && (used_r2.has(rem_c0[0]) || used_r2.has(rem_c0[1]))) continue;

                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                uint16_t pk5 = rem_c0[sw_c0];
                                uint16_t pk15 = rem_c0[1 - sw_c0];
                                if (!r1_mask.has(pk5) || !r3_mask.has(pk15)) continue;

                                int16_t k5 = (int16_t)pk5 - offset;
                                int16_t k15 = (int16_t)pk15 - offset;
                                g[5] = k5;
                                g[15] = k15;

                                int k9 = -r - (k5 + g[6] + k7 + g[8]);
                                if (!in_box(k9)) continue;
                                if (k5*k5 + g[6]*g[6] + k7*k7 + g[8]*g[8] + k9*k9 != K2) continue;
                                if (k9 == k5 || k9 == g[6] || k9 == k7 || k9 == g[8]) continue;
                                if (require_distinct25 && (k9 == k15 || used_r2.has(k9 + offset))) continue;
                                g[9] = (int16_t)k9;

                                int k19 = -r - (k15 + g[16] + k17 + g[18]);
                                if (!in_box(k19)) continue;
                                if (k15*k15 + g[16]*g[16] + k17*k17 + g[18]*g[18] + k19*k19 != K2) continue;
                                if (k19 == k15 || k19 == g[16] || k19 == k17 || k19 == g[18]) continue;
                                if (require_distinct25 && (k19 == k9 || k19 == k5 || used_r2.has(k19 + offset))) continue;
                                g[19] = (int16_t)k19;

                                if (g[4] + k9 + k14 + k19 + g[24] != -r) continue;
                                if (g[4]*g[4] + k9*k9 + k14*k14 + k19*k19 + g[24]*g[24] != K2) continue;
                                if (k9 == g[4] || k9 == k14 || k9 == g[24] || k9 == k19) continue;
                                if (k19 == g[4] || k19 == k14 || k19 == g[24]) continue;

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
        int16_t g[25], const BS& used_r04,
        int16_t cand11,
        const BS& adj_x22,
        const BS& r1_mask, const BS& r3_mask, const BS& c0_mask,
        const Rem3* c0_ptr, uint32_t c0_cnt
    ) {
        g[11] = cand11;
        int k13 = -r - (g[3] + g[8] + g[18] + g[23]);
        if (!in_box(k13)) return;
        uint16_t pk13 = (uint16_t)(k13 + offset);
        if (!adj_x22.has(pk13)) return;
        if (!ws.adj_mask[cand11 + offset].has(pk13)) return;
        if (g[3]*g[3] + g[8]*g[8] + k13*k13 + g[18]*g[18] + g[23]*g[23] != K2) return;
        if (k13 == g[3] || k13 == g[8] || k13 == g[18] || k13 == g[23]) return;
        if (k13 == g[11] || k13 == g[12]) return;
        if (require_distinct25 && used_r04.has(pk13)) return;

        g[13] = (int16_t)k13;
        BS used_all = used_r04;
        used_all.set(pk13);

        check_middle_and_finish(g, used_all, r1_mask, r3_mask, c0_mask, c0_ptr, c0_cnt);
    }

    static inline void expand_adj1_avx2(const BS& b0, uint8_t* dst, int range) {
        const __m256i shuf = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
        );
        const __m256i bmask = _mm256_setr_epi8(
            1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
            1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128
        );
        const __m256i v1 = _mm256_set1_epi8(1);
        const uint32_t* p0 = (const uint32_t*)b0.w;
        int nchunks = (range + 31) >> 5;
        for (int i = 0; i < nchunks; ++i) {
            __m256i t0 = _mm256_min_epu8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p0[i]), shuf), bmask), v1);
            _mm256_store_si256((__m256i*)(dst + i * 32), t0);
        }
    }

    static inline void expand_adj4_avx2(const BS& b0, const BS& b1, const BS& b2, const BS& b3, uint8_t* dst, int chunk_lo, int chunk_hi) {
        const __m256i shuf = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3
        );
        const __m256i bmask = _mm256_setr_epi8(
            1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
            1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128
        );
        const __m256i v1 = _mm256_set1_epi8(1);
        const __m256i v2 = _mm256_set1_epi8(2);
        const __m256i v4 = _mm256_set1_epi8(4);
        const __m256i v8 = _mm256_set1_epi8(8);
        // Fused low-nibble + k24-compatibility bits for col in 0..15:
        //   bits 0..3: original col
        //   bit 4 (0x10): valid for k24=3 ((col&9)==9 || (col&6)==6)
        //   bit 5 (0x20): valid for k24=2 ((col&5)==5 || (col&10)==10)
        //   bit 6 (0x40): valid for k24=1 ((col&3)==3 || (col&12)==12)
        const __m256i v_klut = _mm256_setr_epi8(
            0x00, 0x01, 0x02, 0x43, 0x04, 0x25, 0x16, 0x77,
            0x08, 0x19, 0x2A, 0x7B, 0x4C, 0x7D, 0x7E, 0x7F,
            0x00, 0x01, 0x02, 0x43, 0x04, 0x25, 0x16, 0x77,
            0x08, 0x19, 0x2A, 0x7B, 0x4C, 0x7D, 0x7E, 0x7F
        );

        const uint32_t* p0 = (const uint32_t*)b0.w;
        const uint32_t* p1 = (const uint32_t*)b1.w;
        const uint32_t* p2 = (const uint32_t*)b2.w;
        const uint32_t* p3 = (const uint32_t*)b3.w;
        for (int i = chunk_lo; i < chunk_hi; ++i) {
            __m256i t0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p0[i]), shuf), bmask), bmask), v1);
            __m256i t1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p1[i]), shuf), bmask), bmask), v2);
            __m256i t2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p2[i]), shuf), bmask), bmask), v4);
            __m256i t3 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p3[i]), shuf), bmask), bmask), v8);
            __m256i res = _mm256_or_si256(_mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3));
            res = _mm256_shuffle_epi8(v_klut, res);
            _mm256_store_si256((__m256i*)(dst + i * 32), res);
        }
    }

    void solve() {
        if (ws.tuples.empty()) return;
        int16_t g[25]{};

        uint8_t* __restrict__ elem_st_ptr = ws.elem_st;
        uint8_t* __restrict__ adj4_ptr = ws.adj4;
        const int32_t* __restrict__ row_off_ptr = ws.row_off.data();
        const uint32_t* __restrict__ pair_off_ptr = ws.pair_off.data();
        const Rem3* __restrict__ pair_data_ptr = ws.pair_data.data();
        const BS* __restrict__ adj_mask_ptr = ws.adj_mask.data();
        auto get_pair_fast = [&](int px, int py, uint32_t& count) -> const Rem3* {
            if (px == py) { count = 0; return nullptr; }
            if (px > py) std::swap(px, py);
            int pid = row_off_ptr[px] + py;
            uint32_t st = pair_off_ptr[pid];
            count = pair_off_ptr[pid + 1] - st;
            return pair_data_ptr + st;
        };
        auto rem3_dist_fast = [&](const Rem3& rm) -> bool {
            return ((elem_st_ptr[rm.pa] | elem_st_ptr[rm.pb] | elem_st_ptr[rm.pc]) & 3u) == 1u;
        };
        auto check_line_hit_fast = [&](const Rem3* ptr, uint32_t cnt, const BS& r0_union, bool& out_hit) -> bool {
            bool any_ok = false;
            if (require_distinct25) {
                for (uint32_t k = 0; k < cnt; ++k) {
                    const Rem3& rm = ptr[k];
                    if (((elem_st_ptr[rm.pa] | elem_st_ptr[rm.pb] | elem_st_ptr[rm.pc]) & 3u) == 1u) {
                        any_ok = true;
                        if (r0_union.has(rm.pa) || r0_union.has(rm.pb) || r0_union.has(rm.pc)) {
                            out_hit = true;
                            return true;
                        }
                    }
                }
            } else {
                for (uint32_t k = 0; k < cnt; ++k) {
                    const Rem3& rm = ptr[k];
                    if (((elem_st_ptr[rm.pa] | elem_st_ptr[rm.pb] | elem_st_ptr[rm.pc]) & 1u) != 0u) {
                        any_ok = true;
                        if (r0_union.has(rm.pa) || r0_union.has(rm.pb) || r0_union.has(rm.pc)) {
                            out_hit = true;
                            return true;
                        }
                    }
                }
            }
            out_hit = false;
            return any_ok;
        };

        Rem3 c0_stack[256];
        Rem3 r0_skel_stack[256];
        Rem3 r4_skel_stack[256];
        const Rem3* r0_ptrs[3]{};
        uint32_t r0_cnts[3]{};
        const Rem3* r4_ptrs[4]{};
        uint32_t r4_cnts[4]{};

        if (ws.ok_i1.size() < 2048) {
            ws.ok_i1.resize(2048);
            ws.ok_bits.resize(2048);
            ws.ok_m16.resize(2048);
        }

        // No negation symmetry for mod 5 (r=1,2), so k22 spans full [k_min, k_max].
        for (int k22 = k_min; k22 <= k_max; ++k22) {
            uint16_t p22 = (uint16_t)(k22 + offset);
            uint32_t d0_s = ws.by1_off[p22];
            uint32_t d0_e = ws.by1_off[p22 + 1];
            uint32_t nc = d0_e - d0_s;
            if (require_distinct25 && nc < 2) continue;
            if (nc == 0) continue;
            if (nc > 65535u) {
                std::cerr << "Error: nc=" << nc << " exceeds uint16_t ok_i1 capacity.\n";
                std::exit(2);
            }

            g[12] = (int16_t)k22;
            const BS& adj_x22 = adj_mask_ptr[p22];
            expand_adj1_avx2(adj_x22, elem_st_ptr, range);
            if (require_distinct25) elem_st_ptr[p22] |= 2u;

            ws.cands.resize(nc);
            for (uint32_t i = 0; i < nc; ++i) {
                const auto& t = ws.tuples[ws.by1_data[d0_s + i]];
                int ri = 0;
                for (int k = 0; k < 5; ++k) {
                    if (t.v[k] != k22) {
                        ws.cands[i].p[ri++] = (uint16_t)(t.v[k] + offset);
                    }
                }
            }
            std::sort(ws.cands.begin(), ws.cands.end(), [](const CandHot& a, const CandHot& b) {
                return a.p[0] < b.p[0];
            });
            int max_p = 0;
            for (size_t i = 0; i < nc; ++i) if (ws.cands[i].p[3] > max_p) max_p = ws.cands[i].p[3];
            int chunk_hi = (max_p >> 5) + 1;

            if (nc + 16 > ws.ok_i1.size()) {
                ws.ok_i1.resize(nc + 16);
                ws.ok_bits.resize(nc + 16);
                ws.ok_m16.resize(nc + 16);
            }

            const CandHot* __restrict__ cands_ptr = ws.cands.data();
            uint16_t* __restrict__ ok_i1_ptr = ws.ok_i1.data();
            uint8_t* __restrict__ ok_bits_ptr = ws.ok_bits.data();
            uint16_t* __restrict__ ok_m16_ptr = ws.ok_m16.data();

            size_t start_i1 = 0;

            for (size_t i0 = 0; i0 < nc; ++i0) {
                const CandHot c0 = cands_ptr[i0];
                uint16_t px00 = c0.p[0];
                g[0] = (int16_t)px00 - offset;

                if (require_distinct25) {
                    while (start_i1 < nc && cands_ptr[start_i1].p[0] <= px00) ++start_i1;
                } else {
                    while (start_i1 < nc && cands_ptr[start_i1].p[0] < px00) ++start_i1;
                }
                if (start_i1 >= nc) break;

                int chunk_lo = cands_ptr[start_i1].p[0] >> 5;
                if (chunk_lo < chunk_hi) {
                    expand_adj4_avx2(
                        adj_mask_ptr[c0.p[0]], adj_mask_ptr[c0.p[1]],
                        adj_mask_ptr[c0.p[2]], adj_mask_ptr[c0.p[3]],
                        adj4_ptr, chunk_lo, chunk_hi
                    );
                }
                if (require_distinct25) {
                    adj4_ptr[c0.p[0]] = 0;
                    adj4_ptr[c0.p[1]] = 0;
                    adj4_ptr[c0.p[2]] = 0;
                    adj4_ptr[c0.p[3]] = 0;
                }
                const uint8_t* __restrict__ a4 = adj4_ptr;
                int n_ok = 0;

                for (size_t i1 = start_i1; i1 < nc; ++i1) {
                    const CandHot& c1 = cands_ptr[i1];
                    uint32_t col0 = a4[c1.p[0]];
                    uint32_t col1 = a4[c1.p[1]];
                    uint32_t col2 = a4[c1.p[2]];
                    uint32_t col3 = a4[c1.p[3]];
                    if (__builtin_expect(((col0 & col1 & col2 & col3) & 0x70u) == 0, 1)) continue;
                    uint32_t c0x = col0 & 0xFu, c1x = col1 & 0xFu, c2x = col2 & 0xFu, c3x = col3 & 0xFu;
                    uint32_t tkey = c0x | (c1x << 4) | (c2x << 8) | (c3x << 12);
                    uint8_t ok = OK_LUT_T[tkey];
                    ok_i1_ptr[n_ok] = (uint16_t)i1;
                    ok_bits_ptr[n_ok] = ok;
                    uint32_t m0 = _pext_u32(tkey, 0x1111u);
                    uint32_t m1 = _pext_u32(tkey, 0x2222u);
                    uint32_t m2 = _pext_u32(tkey, 0x4444u);
                    uint32_t m3 = _pext_u32(tkey, 0x8888u);
                    ok_m16_ptr[n_ok] = (uint16_t)(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12));
                    n_ok += (ok != 0);
                }
                if (n_ok == 0) continue;

                if (require_distinct25) {
                    elem_st_ptr[c0.p[0]] |= 2u;
                    elem_st_ptr[c0.p[1]] |= 2u;
                    elem_st_ptr[c0.p[2]] |= 2u;
                    elem_st_ptr[c0.p[3]] |= 2u;
                }

                for (int ik = 0; ik < n_ok; ++ik) {
                    size_t i1 = ok_i1_ptr[ik];
                    uint8_t ok_b = ok_bits_ptr[ik];
                    uint16_t m16 = ok_m16_ptr[ik];
                    const CandHot& c1 = cands_ptr[i1];
                    const uint16_t p0 = c1.p[0], p1 = c1.p[1], p2 = c1.p[2], p3 = c1.p[3];

                    uint32_t mk0 = m16 & 0xFu;
                    uint32_t mk1 = (m16 >> 4) & 0xFu;
                    uint32_t mk2 = (m16 >> 8) & 0xFu;
                    uint32_t mk3 = (m16 >> 12) & 0xFu;
                    bool ok1 = (ok_b & 1) != 0, ok2 = (ok_b & 2) != 0, ok3 = (ok_b & 4) != 0;
                    uint32_t needed_corners = (ok3 ? (mk0 & mk3) : 0u) | (ok2 ? (mk0 & mk2) : 0u) | (ok1 ? (mk0 & mk1) : 0u);

                    if (require_distinct25) {
                        elem_st_ptr[p0] |= 2u;
                        elem_st_ptr[p1] |= 2u;
                        elem_st_ptr[p2] |= 2u;
                        elem_st_ptr[p3] |= 2u;
                    }

                    uint32_t r0_ok_mask = 0;
                    uint32_t c0_ok_mask = 0;
                    const Rem3* c0_ptrs[4]{};
                    uint32_t c0_cnts[4]{};
                    bool c0_is_filtered[4]{};
                    uint32_t r0_first_k[3]{};

                    if (require_distinct25) {
                        const int32_t rpx00 = row_off_ptr[px00];
                        for (int j = 0; j < 4; ++j) {
                            if (needed_corners & (1u << j)) {
                                __builtin_prefetch(&pair_off_ptr[rpx00 + c1.p[j]], 0, 1);
                            }
                        }
                    }

                    for (int j = 0; j < 4; ++j) {
                        if (!(needed_corners & (1u << j))) continue;
                        uint32_t cnt;
                        const Rem3* ptr;
                        if (require_distinct25) {
                            int pid = row_off_ptr[px00] + c1.p[j];
                            uint32_t s = pair_off_ptr[pid];
                            cnt = pair_off_ptr[pid + 1] - s;
                            ptr = pair_data_ptr + s;
                        } else {
                            ptr = get_pair_fast(px00, c1.p[j], cnt);
                        }

                        if (j < 3) {
                            bool any_ok = false;
                            uint32_t first_k = 0;
                            if (require_distinct25) {
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    if (rem3_dist_fast(ptr[k])) { any_ok = true; first_k = k; break; }
                                }
                            } else {
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    if (rem3_ok_nodist(ptr[k])) { any_ok = true; first_k = k; break; }
                                }
                            }
                            if (any_ok) {
                                r0_ptrs[j] = ptr;
                                r0_cnts[j] = cnt;
                                r0_first_k[j] = first_k;
                                r0_ok_mask |= (1u << j);
                                if (j >= 1) {
                                    c0_ok_mask |= (1u << j);
                                    c0_ptrs[j] = ptr;
                                    c0_cnts[j] = cnt;
                                    c0_is_filtered[j] = false;
                                }
                            }
                        } else {
                            if (!r0_ok_mask) break;
                            c0_ptrs[3] = ptr;
                            c0_cnts[3] = cnt;
                            bool any_c0 = false;
                            if (require_distinct25) {
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    if (rem3_dist_fast(ptr[k])) { any_c0 = true; break; }
                                }
                            } else {
                                for (uint32_t k = 0; k < cnt; ++k) {
                                    if (rem3_ok_nodist(ptr[k])) { any_c0 = true; break; }
                                }
                            }
                            if (any_c0) c0_ok_mask |= (1u << 3);
                        }
                    }

                    if (r0_ok_mask && c0_ok_mask) {
                        static constexpr int k24_g6[4]  = {0, 2, 1, 1};
                        static constexpr int k24_g18[4] = {0, 3, 3, 2};
                        uint32_t mk_arr[4] = {mk0, mk1, mk2, mk3};
                        bool ok_arr[4] = {false, ok1, ok2, ok3};

                        for (int k24 = 3; k24 >= 1; --k24) {
                            if (!ok_arr[k24]) continue;
                            int ka = k24_g6[k24];
                            int kb = k24_g18[k24];
                            uint32_t m_k = mk0 & mk_arr[k24];
                            uint32_t m_in = mk_arr[ka] & mk_arr[kb];

                            uint32_t m_r0_k = m_k & r0_ok_mask;
                            uint32_t m_c0_k = m_k & c0_ok_mask;
                            if (!m_r0_k || !m_c0_k || __builtin_popcount(m_r0_k | m_c0_k) < 2) continue;

                            uint32_t u_packed = K24_USABLE_LUT[((m_r0_k & 0x7u) << 7) | (((m_c0_k >> 1) & 0x7u) << 4) | m_in];
                            uint32_t usable_i04 = u_packed & 0xFu;
                            uint32_t usable_i40 = u_packed >> 4;
                            if (!usable_i04 || !usable_i40) continue;

                            uint16_t px44 = c0.p[k24];
                            uint16_t pg6  = c0.p[ka];
                            uint16_t pg18 = c0.p[kb];
                            g[24] = (int16_t)px44 - offset;
                            g[6]  = (int16_t)pg6 - offset;
                            g[18] = (int16_t)pg18 - offset;

                            uint32_t valid_i04_mask = 0;
                            uint32_t valid_i40_mask = 0;
                            const Rem3* c4_ptrs[3]{};
                            uint32_t c4_cnts[3]{};
                            bool c4_is_filtered[3]{};

                            for (int j = 0; j < 4; ++j) {
                                if (j == 3 && !valid_i04_mask) break;
                                bool need_c4 = (usable_i04 & (1u << j)) != 0;
                                bool need_r4 = (usable_i40 & (1u << j)) != 0;
                                if (!need_c4 && !need_r4) continue;

                                uint32_t cnt;
                                const Rem3* ptr = get_pair_fast(c1.p[j], px44, cnt);
                                bool any_ok = false;
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_dist_fast(ptr[k])) { any_ok = true; break; }
                                    }
                                } else {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_ok_nodist(ptr[k])) { any_ok = true; break; }
                                    }
                                }
                                if (any_ok) {
                                    if (need_r4) {
                                        r4_ptrs[j] = ptr;
                                        r4_cnts[j] = cnt;
                                        valid_i40_mask |= (1u << j);
                                    }
                                    if (need_c4) {
                                        c4_ptrs[j] = ptr;
                                        c4_cnts[j] = cnt;
                                        c4_is_filtered[j] = false;
                                        valid_i04_mask |= (1u << j);
                                    }
                                } else {
                                    uint32_t rem = 0xFu << (j + 1);
                                    if (!(valid_i04_mask | (usable_i04 & rem))) break;
                                    if (!(valid_i40_mask | (usable_i40 & rem))) break;
                                }
                            }
                            if (!valid_i04_mask || !valid_i40_mask) continue;

                            for (int i04 = 0; i04 < 3; ++i04) {
                                if (!(valid_i04_mask & (1u << i04))) continue;
                                g[4] = (int16_t)c1.p[i04] - offset;
                                const Rem3* r0_base_ptr = r0_ptrs[i04];
                                uint32_t r0_base_n = r0_cnts[i04];
                                const Rem3* c4_ptr = c4_ptrs[i04];
                                uint32_t c4_cnt = c4_cnts[i04];
                                bool c4_filt = c4_is_filtered[i04];

                                BS r0_union = BS::zero();
                                uint32_t k0 = r0_first_k[i04];
                                {
                                    const Rem3& rm = r0_base_ptr[k0];
                                    r0_union.set(rm.pa); r0_union.set(rm.pb); r0_union.set(rm.pc);
                                }
                                if (require_distinct25) {
                                    for (uint32_t k = k0 + 1; k < r0_base_n; ++k) {
                                        const Rem3& rm = r0_base_ptr[k];
                                        if (rem3_dist_fast(rm)) {
                                            r0_union.set(rm.pa); r0_union.set(rm.pb); r0_union.set(rm.pc);
                                        }
                                    }
                                } else {
                                    for (uint32_t k = k0 + 1; k < r0_base_n; ++k) {
                                        const Rem3& rm = r0_base_ptr[k];
                                        if (rem3_ok_nodist(rm)) {
                                            r0_union.set(rm.pa); r0_union.set(rm.pb); r0_union.set(rm.pc);
                                        }
                                    }
                                }

                                for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                    if (!(valid_i40_mask & (1u << i40))) continue;
                                    int other[2], ok_idx = 0;
                                    for (int q = 0; q < 4; ++q) if (q != i04 && q != i40) other[ok_idx++] = q;
                                    if (!(m_in & (1u << other[0])) || !(m_in & (1u << other[1]))) continue;

                                    g[20] = (int16_t)c1.p[i40] - offset;
                                    const Rem3* r4_base_ptr = r4_ptrs[i40];
                                    uint32_t r4_base_n = r4_cnts[i40];
                                    const Rem3* c0_base_ptr = c0_ptrs[i40];
                                    uint32_t c0_base_cnt = c0_cnts[i40];
                                    bool c0_filt = c0_is_filtered[i40];

                                    skels_checked += 2;
                                    uint16_t po0 = c1.p[other[0]];
                                    uint16_t po1 = c1.p[other[1]];
                                    int16_t o0 = (int16_t)po0 - offset;
                                    int16_t o1 = (int16_t)po1 - offset;

                                    uint32_t n_6_o0, n_6_o1, n_o0_18, n_o1_18;
                                    const Rem3* p_6_o0 = get_pair_fast(pg6, po0, n_6_o0);
                                    const Rem3* p_o0_18 = get_pair_fast(po0, pg18, n_o0_18);
                                    __builtin_prefetch(p_6_o0, 0, 1);
                                    __builtin_prefetch(p_o0_18, 0, 1);

                                    bool hit_6_o0 = false;
                                    if (!check_line_hit_fast(p_6_o0, n_6_o0, r0_union, hit_6_o0)) continue;

                                    bool hit_o0_18 = false;
                                    if (!check_line_hit_fast(p_o0_18, n_o0_18, r0_union, hit_o0_18)) continue;

                                    if (!hit_6_o0 && !hit_o0_18) continue;

                                    const Rem3* p_6_o1 = get_pair_fast(pg6, po1, n_6_o1);
                                    const Rem3* p_o1_18 = get_pair_fast(po1, pg18, n_o1_18);
                                    __builtin_prefetch(p_6_o1, 0, 1);
                                    __builtin_prefetch(p_o1_18, 0, 1);

                                    bool hit_6_o1 = false;
                                    if (!check_line_hit_fast(p_6_o1, n_6_o1, r0_union, hit_6_o1)) continue;

                                    bool can_sw0 = hit_6_o1 && hit_o0_18;
                                    if (!can_sw0 && !hit_6_o0) continue;

                                    bool hit_o1_18 = false;
                                    if (!check_line_hit_fast(p_o1_18, n_o1_18, r0_union, hit_o1_18)) continue;

                                    bool can_sw1 = hit_6_o0 && hit_o1_18;
                                    if (!can_sw0 && !can_sw1) continue;

                                    BS m_6_o0, m_6_o1, m_o0_18, m_o1_18;
                                    build_line_mask(p_6_o0, n_6_o0, m_6_o0);
                                    build_line_mask(p_o0_18, n_o0_18, m_o0_18);
                                    build_line_mask(p_6_o1, n_6_o1, m_6_o1);
                                    build_line_mask(p_o1_18, n_o1_18, m_o1_18);

                                    for (int sw = 0; sw < 2; ++sw) {
                                        if (sw ? !can_sw1 : !can_sw0) continue;
                                        g[8]  = sw ? o1 : o0;
                                        g[16] = sw ? o0 : o1;

                                        const BS& c1_mask = sw ? m_6_o0 : m_6_o1;
                                        const BS& r1_mask = sw ? m_6_o1 : m_6_o0;
                                        const BS& c3_mask = sw ? m_o1_18 : m_o0_18;
                                        const BS& r3_mask = sw ? m_o0_18 : m_o1_18;

                                        uint32_t r0_n = 0;
                                        const Rem3* r0_valid_ptr = nullptr;
                                        if (r0_base_n <= 256) {
                                            if (require_distinct25) {
                                                for (uint32_t k = 0; k < r0_base_n; ++k) {
                                                    if (rem3_matches_3masks_dist(r0_base_ptr[k], c1_mask, c3_mask)) {
                                                        r0_skel_stack[r0_n++] = r0_base_ptr[k];
                                                    }
                                                }
                                            } else {
                                                for (uint32_t k = 0; k < r0_base_n; ++k) {
                                                    if (rem3_matches_3masks(r0_base_ptr[k], c1_mask, c3_mask)) {
                                                        r0_skel_stack[r0_n++] = r0_base_ptr[k];
                                                    }
                                                }
                                            }
                                            r0_valid_ptr = r0_skel_stack;
                                        } else {
                                            ws.r0_skel_heap.clear();
                                            if (require_distinct25) {
                                                for (uint32_t k = 0; k < r0_base_n; ++k) {
                                                    if (rem3_matches_3masks_dist(r0_base_ptr[k], c1_mask, c3_mask)) {
                                                        ws.r0_skel_heap.push_back(r0_base_ptr[k]);
                                                    }
                                                }
                                            } else {
                                                for (uint32_t k = 0; k < r0_base_n; ++k) {
                                                    if (rem3_matches_3masks(r0_base_ptr[k], c1_mask, c3_mask)) {
                                                        ws.r0_skel_heap.push_back(r0_base_ptr[k]);
                                                    }
                                                }
                                            }
                                            r0_n = (uint32_t)ws.r0_skel_heap.size();
                                            r0_valid_ptr = ws.r0_skel_heap.data();
                                        }
                                        if (r0_n == 0) continue;

                                        uint32_t r4_n = 0;
                                        const Rem3* r4_valid_ptr = nullptr;
                                        if (r4_base_n <= 256) {
                                            for (uint32_t k = 0; k < r4_base_n; ++k) {
                                                const Rem3& rm = r4_base_ptr[k];
                                                if (rem3_matches_3masks(rm, c1_mask, c3_mask)) {
                                                    if (require_distinct25 && !rem3_dist_fast(rm)) continue;
                                                    r4_skel_stack[r4_n++] = rm;
                                                }
                                            }
                                            r4_valid_ptr = r4_skel_stack;
                                        } else {
                                            ws.r4_skel_heap.clear();
                                            for (uint32_t k = 0; k < r4_base_n; ++k) {
                                                const Rem3& rm = r4_base_ptr[k];
                                                if (rem3_matches_3masks(rm, c1_mask, c3_mask)) {
                                                    if (require_distinct25 && !rem3_dist_fast(rm)) continue;
                                                    ws.r4_skel_heap.push_back(rm);
                                                }
                                            }
                                            r4_n = (uint32_t)ws.r4_skel_heap.size();
                                            r4_valid_ptr = ws.r4_skel_heap.data();
                                        }
                                        if (r4_n == 0) continue;

                                        bool c4_ok = false;
                                        for (uint32_t k = 0; k < c4_cnt; ++k) {
                                            const Rem3& rm = c4_ptr[k];
                                            if (rem3_matches_3masks(rm, r1_mask, r3_mask)) {
                                                if (c4_filt || !require_distinct25 || rem3_dist_fast(rm)) {
                                                    c4_ok = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (!c4_ok) continue;

                                        BS c0_mask = BS::zero();
                                        uint32_t c0_n = 0;
                                        const Rem3* c0_ptr = nullptr;
                                        if (c0_base_cnt <= 256) {
                                            for (uint32_t k = 0; k < c0_base_cnt; ++k) {
                                                const Rem3& rm = c0_base_ptr[k];
                                                if (rem3_matches_3masks(rm, r1_mask, r3_mask)) {
                                                    if (!c0_filt && require_distinct25 && !rem3_dist_fast(rm)) continue;
                                                    c0_stack[c0_n++] = rm;
                                                    c0_mask.set(rm.pa);
                                                    c0_mask.set(rm.pb);
                                                    c0_mask.set(rm.pc);
                                                }
                                            }
                                            c0_ptr = c0_stack;
                                        } else {
                                            ws.c0_heap.clear();
                                            for (uint32_t k = 0; k < c0_base_cnt; ++k) {
                                                const Rem3& rm = c0_base_ptr[k];
                                                if (rem3_matches_3masks(rm, r1_mask, r3_mask)) {
                                                    if (!c0_filt && require_distinct25 && !rem3_dist_fast(rm)) continue;
                                                    ws.c0_heap.push_back(rm);
                                                    c0_mask.set(rm.pa);
                                                    c0_mask.set(rm.pb);
                                                    c0_mask.set(rm.pc);
                                                }
                                            }
                                            c0_n = (uint32_t)ws.c0_heap.size();
                                            c0_ptr = ws.c0_heap.data();
                                        }
                                        if (c0_n == 0) continue;

                                        ++nodes;

                                        BS used_d01 = BS::zero();
                                        used_d01.set(p22);
                                        used_d01.set(c0.p[0]); used_d01.set(c0.p[1]);
                                        used_d01.set(c0.p[2]); used_d01.set(c0.p[3]);
                                        used_d01.set(p0); used_d01.set(p1);
                                        used_d01.set(p2); used_d01.set(p3);

                                        bool r0_first = (r0_n <= r4_n);
                                        BS other_elem_mask = BS::zero();
                                        if (r0_first) {
                                            for (uint32_t k = 0; k < r4_n; ++k) {
                                                other_elem_mask.set(r4_valid_ptr[k].pa);
                                                other_elem_mask.set(r4_valid_ptr[k].pb);
                                                other_elem_mask.set(r4_valid_ptr[k].pc);
                                            }
                                        } else {
                                            for (uint32_t k = 0; k < r0_n; ++k) {
                                                other_elem_mask.set(r0_valid_ptr[k].pa);
                                                other_elem_mask.set(r0_valid_ptr[k].pb);
                                                other_elem_mask.set(r0_valid_ptr[k].pc);
                                            }
                                        }

                                        int sum_6_16 = g[6] + g[16];
                                        int sq_6_16  = g[6] * g[6] + g[16] * g[16];

                                        if (r0_first) {
                                            for (uint32_t ir0 = 0; ir0 < r0_n; ++ir0) {
                                                const Rem3& r0 = r0_valid_ptr[ir0];
                                                uint16_t r0p[3] = {r0.pa, r0.pb, r0.pc};

                                                for (int idx1 = 0; idx1 < 3; ++idx1) {
                                                    uint16_t px01 = r0p[idx1];
                                                    if (!c1_mask.has(px01)) continue;

                                                    int idx_a = (idx1 + 1) % 3;
                                                    int idx_b = (idx1 + 2) % 3;
                                                    uint16_t pva = r0p[idx_a], pvb = r0p[idx_b];
                                                    bool ab_ok = adj_x22.has(pva) && c3_mask.has(pvb);
                                                    bool ba_ok = adj_x22.has(pvb) && c3_mask.has(pva);
                                                    if (!ab_ok && !ba_ok) continue;

                                                    int16_t x01 = (int16_t)px01 - offset;
                                                    int s3 = x01 + sum_6_16;
                                                    int t_sum = s3 + r;
                                                    int q3 = x01 * x01 + sq_6_16;
                                                    int disc = 2 * (K2 - q3) - t_sum * t_sum;
                                                    int d = sq.isqrt_pos(disc);
                                                    if (d <= 0) continue;
                                                    if ((((-t_sum) - d) & 1) != 0) continue;
                                                    int x_lo = (-t_sum - d) / 2;
                                                    int x_hi = (-t_sum + d) / 2;

                                                    int16_t r0a = (int16_t)r0.pa - offset;
                                                    int16_t r0b = (int16_t)r0.pb - offset;
                                                    int16_t r0c = (int16_t)r0.pc - offset;

                                                    for (int dir = 0; dir < 2; ++dir) {
                                                        int cand21 = dir ? x_hi : x_lo;
                                                        int cand11 = dir ? x_lo : x_hi;
                                                        if (!in_box(cand21) || !in_box(cand11)) continue;
                                                        uint16_t pcand21 = (uint16_t)(cand21 + offset);
                                                        uint16_t pcand11 = (uint16_t)(cand11 + offset);
                                                        if (!other_elem_mask.has(pcand21)) continue;
                                                        if (!adj_x22.has(pcand11)) continue;
                                                        if (cand11 == x01 || cand11 == g[6] || cand11 == g[16] || cand11 == cand21) continue;
                                                        if (cand21 == x01 || cand21 == g[6] || cand21 == g[16]) continue;
                                                        if (require_distinct25) {
                                                            if (used_d01.has(pcand11) || used_d01.has(pcand21)) continue;
                                                            if (cand11 == r0a || cand11 == r0b || cand11 == r0c) continue;
                                                            if (cand21 == r0a || cand21 == r0b || cand21 == r0c) continue;
                                                        }

                                                        BS used_r0 = used_d01;
                                                        mark_rem3(used_r0, r0);
                                                        g[1]  = x01;
                                                        g[21] = (int16_t)cand21;

                                                        for (uint32_t ir4 = 0; ir4 < r4_n; ++ir4) {
                                                            const Rem3& r4 = r4_valid_ptr[ir4];
                                                            uint16_t rem4[2];
                                                            if (r4.pa == pcand21) { rem4[0] = r4.pb; rem4[1] = r4.pc; }
                                                            else if (r4.pb == pcand21) { rem4[0] = r4.pa; rem4[1] = r4.pc; }
                                                            else if (r4.pc == pcand21) { rem4[0] = r4.pa; rem4[1] = r4.pb; }
                                                            else continue;

                                                            bool r4_01 = adj_x22.has(rem4[0]) && c3_mask.has(rem4[1]);
                                                            bool r4_10 = adj_x22.has(rem4[1]) && c3_mask.has(rem4[0]);
                                                            if (!r4_01 && !r4_10) continue;

                                                            if (require_distinct25) {
                                                                if (used_r0.has(r4.pa) || used_r0.has(r4.pb) || used_r0.has(r4.pc)) continue;
                                                                if (pcand11 == r4.pa || pcand11 == r4.pb || pcand11 == r4.pc) continue;
                                                            }
                                                            BS used_r04 = used_r0;
                                                            mark_rem3(used_r04, r4);
                                                            used_r04.set(pcand11);

                                                            for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                                if (sw0 ? !ba_ok : !ab_ok) continue;
                                                                uint16_t pg2 = sw0 ? pvb : pva;
                                                                uint16_t pg3 = sw0 ? pva : pvb;
                                                                g[2] = (int16_t)pg2 - offset;
                                                                g[3] = (int16_t)pg3 - offset;

                                                                for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                                    if (sw4 ? !r4_10 : !r4_01) continue;
                                                                    uint16_t pg22 = sw4 ? rem4[1] : rem4[0];
                                                                    uint16_t pg23 = sw4 ? rem4[0] : rem4[1];
                                                                    if (pg22 == pg2) continue;
                                                                    if (!adj_mask_ptr[pg2].has(pg22)) continue;
                                                                    if (!adj_mask_ptr[pg3].has(pg23)) continue;
                                                                    g[22] = (int16_t)pg22 - offset;
                                                                    g[23] = (int16_t)pg23 - offset;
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
                                                uint16_t r4p[3] = {r4.pa, r4.pb, r4.pc};

                                                for (int idx1 = 0; idx1 < 3; ++idx1) {
                                                    uint16_t px41 = r4p[idx1];
                                                    if (!c1_mask.has(px41)) continue;

                                                    int idx_a = (idx1 + 1) % 3;
                                                    int idx_b = (idx1 + 2) % 3;
                                                    uint16_t pva = r4p[idx_a], pvb = r4p[idx_b];
                                                    bool ab_ok = adj_x22.has(pva) && c3_mask.has(pvb);
                                                    bool ba_ok = adj_x22.has(pvb) && c3_mask.has(pva);
                                                    if (!ab_ok && !ba_ok) continue;

                                                    int16_t x41 = (int16_t)px41 - offset;
                                                    int s3 = x41 + sum_6_16;
                                                    int t_sum = s3 + r;
                                                    int q3 = x41 * x41 + sq_6_16;
                                                    int disc = 2 * (K2 - q3) - t_sum * t_sum;
                                                    int d = sq.isqrt_pos(disc);
                                                    if (d <= 0) continue;
                                                    if ((((-t_sum) - d) & 1) != 0) continue;
                                                    int x_lo = (-t_sum - d) / 2;
                                                    int x_hi = (-t_sum + d) / 2;

                                                    int16_t r4a = (int16_t)r4.pa - offset;
                                                    int16_t r4b = (int16_t)r4.pb - offset;
                                                    int16_t r4c = (int16_t)r4.pc - offset;

                                                    for (int dir = 0; dir < 2; ++dir) {
                                                        int cand01 = dir ? x_hi : x_lo;
                                                        int cand11 = dir ? x_lo : x_hi;
                                                        if (!in_box(cand01) || !in_box(cand11)) continue;
                                                        uint16_t pcand01 = (uint16_t)(cand01 + offset);
                                                        uint16_t pcand11 = (uint16_t)(cand11 + offset);
                                                        if (!other_elem_mask.has(pcand01)) continue;
                                                        if (!adj_x22.has(pcand11)) continue;
                                                        if (cand11 == x41 || cand11 == g[6] || cand11 == g[16] || cand11 == cand01) continue;
                                                        if (cand01 == x41 || cand01 == g[6] || cand01 == g[16]) continue;
                                                        if (require_distinct25) {
                                                            if (used_d01.has(pcand11) || used_d01.has(pcand01)) continue;
                                                            if (cand11 == r4a || cand11 == r4b || cand11 == r4c) continue;
                                                            if (cand01 == r4a || cand01 == r4b || cand01 == r4c) continue;
                                                        }

                                                        BS used_r4 = used_d01;
                                                        mark_rem3(used_r4, r4);
                                                        g[21] = x41;
                                                        g[1]  = (int16_t)cand01;

                                                        for (uint32_t ir0 = 0; ir0 < r0_n; ++ir0) {
                                                            const Rem3& r0 = r0_valid_ptr[ir0];
                                                            uint16_t rem0_2[2];
                                                            if (r0.pa == pcand01) { rem0_2[0] = r0.pb; rem0_2[1] = r0.pc; }
                                                            else if (r0.pb == pcand01) { rem0_2[0] = r0.pa; rem0_2[1] = r0.pc; }
                                                            else if (r0.pc == pcand01) { rem0_2[0] = r0.pa; rem0_2[1] = r0.pb; }
                                                            else continue;

                                                            bool r0_01 = adj_x22.has(rem0_2[0]) && c3_mask.has(rem0_2[1]);
                                                            bool r0_10 = adj_x22.has(rem0_2[1]) && c3_mask.has(rem0_2[0]);
                                                            if (!r0_01 && !r0_10) continue;

                                                            if (require_distinct25) {
                                                                if (used_r4.has(r0.pa) || used_r4.has(r0.pb) || used_r4.has(r0.pc)) continue;
                                                                if (pcand11 == r0.pa || pcand11 == r0.pb || pcand11 == r0.pc) continue;
                                                            }
                                                            BS used_r04 = used_r4;
                                                            mark_rem3(used_r04, r0);
                                                            used_r04.set(pcand11);

                                                            for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                                if (sw4 ? !ba_ok : !ab_ok) continue;
                                                                uint16_t pg22 = sw4 ? pvb : pva;
                                                                uint16_t pg23 = sw4 ? pva : pvb;
                                                                g[22] = (int16_t)pg22 - offset;
                                                                g[23] = (int16_t)pg23 - offset;

                                                                for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                                    if (sw0 ? !r0_10 : !r0_01) continue;
                                                                    uint16_t pg2 = sw0 ? rem0_2[1] : rem0_2[0];
                                                                    uint16_t pg3 = sw0 ? rem0_2[0] : rem0_2[1];
                                                                    if (pg22 == pg2) continue;
                                                                    if (!adj_mask_ptr[pg2].has(pg22)) continue;
                                                                    if (!adj_mask_ptr[pg3].has(pg23)) continue;
                                                                    g[2] = (int16_t)pg2 - offset;
                                                                    g[3] = (int16_t)pg3 - offset;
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

                    if (require_distinct25) {
                        elem_st_ptr[p0] &= ~2u;
                        elem_st_ptr[p1] &= ~2u;
                        elem_st_ptr[p2] &= ~2u;
                        elem_st_ptr[p3] &= ~2u;
                    }
                }

                if (require_distinct25) {
                    elem_st_ptr[c0.p[0]] &= ~2u;
                    elem_st_ptr[c0.p[1]] &= ~2u;
                    elem_st_ptr[c0.p[2]] &= ~2u;
                    elem_st_ptr[c0.p[3]] &= ~2u;
                }
            }
        }
    }
};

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

template <int NWORDS>
static bool run_one_k2(
    const std::string& mode, int r, int k2, const SqTable& sq, Workspace<NWORDS>& ws,
    std::vector<Tuple5>&& pre_tuples, bool log_it, bool distinct25,
    uint64_t& total_skels, uint64_t& total_nodes, uint64_t& total_tuples
) {
    int64_t s2x = 25LL * k2 - 5LL * r * r;
    auto t0 = std::chrono::steady_clock::now();
    SolverK2<NWORDS> solver(r, k2, sq, ws, std::move(pre_tuples), distinct25);
    solver.solve();
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();

    total_skels += solver.skels_checked;
    total_nodes += solver.nodes;
    total_tuples += solver.ws.tuples.size();

    if (log_it || solver.solutions > 0) {
        std::cout << mode << " S2X=" << s2x << " K2=" << k2
                  << " B_k=" << solver.B_k << " tuples=" << solver.ws.tuples.size()
                  << " skels=" << solver.skels_checked
                  << " nodes=" << solver.nodes << " sols=" << solver.solutions
                  << " dt=" << dt << "s\n";
    }
    if (solver.solutions > 0) {
        std::cout << "FOUND_24_MOD5 " << mode << " S2X=" << s2x << " K2=" << k2
                  << " gridX=" << xgrid_json(solver.first_sol_k, r) << "\n";
        return true;
    }
    return false;
}

int main(int argc, char** argv) {
    SqTable sq;

    int force_nwords = 0;
    std::vector<std::string> args;
    args.reserve(argc);
    args.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--force-nwords") {
            if (i + 1 >= argc) {
                std::cerr << "Error: --force-nwords requires an integer.\n";
                return 2;
            }
            force_nwords = std::atoi(argv[++i]);
            if (force_nwords != 4 && force_nwords != 8 && force_nwords != 10 &&
                force_nwords != 12 && force_nwords != 16 && force_nwords != 20) {
                std::cerr << "Error: unsupported --force-nwords=" << force_nwords << " (expected 4,8,10,12,16,20).\n";
                return 2;
            }
        } else {
            args.push_back(std::move(a));
        }
    }

    if (args.size() >= 2 && args[1] == "--self-test") {
        sq.init(20000);
        Workspace<4> ws256;
        Workspace<8> ws512;
        Workspace<10> ws640;
        Workspace<12> ws768;
        Workspace<16> ws1024;
        Workspace<20> ws1280;

        auto run_test = [&](int r, int k2) {
            std::vector<std::vector<Tuple5>> b1, b2, b3, b4, b5, b6;
            generate_batch_tuples_mod5(r, k2, k2, b1);
            generate_batch_tuples_mod5(r, k2, k2, b2);
            generate_batch_tuples_mod5(r, k2, k2, b3);
            generate_batch_tuples_mod5(r, k2, k2, b4);
            generate_batch_tuples_mod5(r, k2, k2, b5);
            generate_batch_tuples_mod5(r, k2, k2, b6);
            SolverK2<4> s4(r, k2, sq, ws256, std::move(b1[0]), false);
            s4.solve();
            SolverK2<8> s8(r, k2, sq, ws512, std::move(b2[0]), false);
            s8.solve();
            SolverK2<10> s10(r, k2, sq, ws640, std::move(b3[0]), false);
            s10.solve();
            SolverK2<12> s12(r, k2, sq, ws768, std::move(b4[0]), false);
            s12.solve();
            SolverK2<16> s16(r, k2, sq, ws1024, std::move(b5[0]), false);
            s16.solve();
            SolverK2<20> s20(r, k2, sq, ws1280, std::move(b6[0]), false);
            s20.solve();
            return std::tuple<size_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t>{
                s4.ws.tuples.size(), s4.solutions, s8.solutions, s10.solutions, s12.solutions, s16.solutions, s20.solutions
            };
        };

        auto [t1_15, sol1_15_4, sol1_15_8, sol1_15_10, sol1_15_12, sol1_15_16, sol1_15_20] = run_test(1, 15);
        auto [t2_18, sol2_18_4, sol2_18_8, sol2_18_10, sol2_18_12, sol2_18_16, sol2_18_20] = run_test(2, 18);
        auto [t1_45, sol1_45_4, sol1_45_8, sol1_45_10, sol1_45_12, sol1_45_16, sol1_45_20] = run_test(1, 45);
        auto [t2_48, sol2_48_4, sol2_48_8, sol2_48_10, sol2_48_12, sol2_48_16, sol2_48_20] = run_test(2, 48);

        std::cout << "SELF_TEST r=1 K2=15 (S2X=370): tuples=" << t1_15
                  << " sols256=" << sol1_15_4 << " sols512=" << sol1_15_8
                  << " sols640=" << sol1_15_10 << " sols768=" << sol1_15_12
                  << " sols1024=" << sol1_15_16 << " sols1280=" << sol1_15_20 << "\n";
        std::cout << "SELF_TEST r=2 K2=18 (S2X=430): tuples=" << t2_18
                  << " sols256=" << sol2_18_4 << " sols512=" << sol2_18_8
                  << " sols640=" << sol2_18_10 << " sols768=" << sol2_18_12
                  << " sols1024=" << sol2_18_16 << " sols1280=" << sol2_18_20 << "\n";
        std::cout << "SELF_TEST r=1 K2=45 (S2X=1120): tuples=" << t1_45
                  << " sols256=" << sol1_45_4 << " sols512=" << sol1_45_8
                  << " sols640=" << sol1_45_10 << " sols768=" << sol1_45_12
                  << " sols1024=" << sol1_45_16 << " sols1280=" << sol1_45_20 << "\n";
        std::cout << "SELF_TEST r=2 K2=48 (S2X=1180): tuples=" << t2_48
                  << " sols256=" << sol2_48_4 << " sols512=" << sol2_48_8
                  << " sols640=" << sol2_48_10 << " sols768=" << sol2_48_12
                  << " sols1024=" << sol2_48_16 << " sols1280=" << sol2_48_20 << "\n";

        int b_325999 = 0, b_326000 = 0, b_360000 = 0, b_509999 = 0, b_510000 = 0, tmp_lo = 0, tmp_hi = 0;
        compute_k_bounds(1, 325999, tmp_lo, tmp_hi, b_325999);
        compute_k_bounds(2, 326000, tmp_lo, tmp_hi, b_326000);
        compute_k_bounds(2, 360000, tmp_lo, tmp_hi, b_360000);
        compute_k_bounds(1, 509999, tmp_lo, tmp_hi, b_509999);
        compute_k_bounds(2, 510000, tmp_lo, tmp_hi, b_510000);
        std::cout << "CAPACITY_CHECK Bitset1024 MAX_B=" << SolverK2<16>::MAX_B
                  << " B_k(1,325999)=" << b_325999
                  << " B_k(2,326000)=" << b_326000
                  << " | Bitset1280 MAX_B=" << SolverK2<20>::MAX_B
                  << " B_k(2,360000)=" << b_360000
                  << " B_k(1,509999)=" << b_509999
                  << " B_k(2,510000)=" << b_510000 << "\n";

        bool ok = (t1_15 == 1 && sol1_15_4 == 60 && sol1_15_8 == 60 && sol1_15_10 == 60 && sol1_15_12 == 60 && sol1_15_16 == 60 && sol1_15_20 == 60) &&
                  (t2_18 == 1 && sol2_18_4 == 60 && sol2_18_8 == 60 && sol2_18_10 == 60 && sol2_18_12 == 60 && sol2_18_16 == 60 && sol2_18_20 == 60) &&
                  (sol1_45_4 == 60 && sol1_45_8 == 60 && sol1_45_10 == 60 && sol1_45_12 == 60 && sol1_45_16 == 60 && sol1_45_20 == 60) &&
                  (sol2_48_4 == 60 && sol2_48_8 == 60 && sol2_48_10 == 60 && sol2_48_12 == 60 && sol2_48_16 == 60 && sol2_48_20 == 60) &&
                  (b_325999 <= SolverK2<16>::MAX_B && b_326000 <= SolverK2<16>::MAX_B &&
                   b_360000 <= SolverK2<20>::MAX_B && b_509999 <= SolverK2<20>::MAX_B && b_510000 <= SolverK2<20>::MAX_B);
        std::cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }

    if (args.size() < 4) {
        std::cerr << "Usage: mod5_exact_v13 [--force-nwords N] <1mod5|2mod5> <s2x_start> <s2x_end> [print_every]\n";
        return 1;
    }

    std::string mode = args[1];
    int r = 0;
    if (mode == "1mod5") r = 1;
    else if (mode == "2mod5") r = 2;
    else {
        std::cerr << "Unknown mode: " << mode << " (expected 1mod5 or 2mod5)\n";
        return 2;
    }

    int64_t s2x_start = std::atoll(args[2].c_str());
    int64_t s2x_end   = std::atoll(args[3].c_str());
    int print_every   = (args.size() >= 5) ? std::atoi(args[4].c_str()) : 500;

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
    Workspace<4> ws256;
    Workspace<8> ws512;
    Workspace<10> ws640;
    Workspace<12> ws768;
    Workspace<16> ws1024;
    Workspace<20> ws1280;

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t total_skels = 0;
    uint64_t total_nodes = 0;
    uint64_t total_tuples = 0;
    int count_s2 = 0;

    static constexpr int BATCH_K2_SPAN = 1000; // 501 K2 values per batch
    std::vector<std::vector<Tuple5>> batch;

    for (int blo = k2_start; blo <= k2_end; blo += BATCH_K2_SPAN + 2) {
        int bhi = std::min(k2_end, blo + BATCH_K2_SPAN);
        generate_batch_tuples_mod5(r, blo, bhi, batch);

        for (int k2 = blo; k2 <= bhi; k2 += 2) {
            int idx = (k2 - blo) >> 1;
            int k_min = 0, k_max = -1, B_k = 0;
            compute_k_bounds(r, k2, k_min, k_max, B_k);

            bool log_it = (count_s2 % print_every == 0 || k2 == k2_end);
            ++count_s2;

            bool found = false;
            int nw = force_nwords;
            if (nw == 0) {
                if (B_k <= 127) nw = 4;
                else if (B_k <= 255) nw = 8;
                else if (B_k <= 319) nw = 10;
                else if (B_k <= 383) nw = 12;
                else if (B_k <= 511) nw = 16;
                else if (B_k <= 639) nw = 20;
                else {
                    std::cerr << "Error: B_k=" << B_k << " exceeds Bitset1280 capacity (639).\n";
                    return 2;
                }
            }
            if (nw == 4) {
                found = run_one_k2<4>(mode, r, k2, sq, ws256, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (nw == 8) {
                found = run_one_k2<8>(mode, r, k2, sq, ws512, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (nw == 10) {
                found = run_one_k2<10>(mode, r, k2, sq, ws640, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (nw == 12) {
                found = run_one_k2<12>(mode, r, k2, sq, ws768, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (nw == 16) {
                found = run_one_k2<16>(mode, r, k2, sq, ws1024, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (nw == 20) {
                found = run_one_k2<20>(mode, r, k2, sq, ws1280, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            }
            if (found) return 0;
        }
    }

    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "EXHAUSTED " << mode << " S2X=[" << s2x_start << "," << s2x_end << "]"
              << " K2=[" << k2_start << "," << k2_end << "]"
              << " tested=" << count_s2 << " total_tuples=" << total_tuples
              << " total_skels=" << total_skels << " total_nodes=" << total_nodes
              << " sols=0 total_time=" << dt_all << "s\n";
    return 0;
}
