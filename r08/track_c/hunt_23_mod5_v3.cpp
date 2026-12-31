// Round 8 Track C: v7/AVX2-Speed Exact Single-Threaded C++20 Enumerator for
// Exact 25-distinct 23/24 (Type I & Type II) and 24/24 5x5 Bimagic Squares (hunt_23_mod5_v3.cpp).
//
// Extends r07/track_c/hunt_23_v3.cpp with:
//   - Batch tuple generation for both r=0 (all) and r in {1, 2} (1mod5 / 2mod5)
//   - AVX2 bit-to-byte expansion (expand_adj4_raw_avx2) for valid_r4 & valid_r0 mr0 checks
//   - Byte-array disjointness filtering (r0_used[range], d0_used[range]) replacing bit-shift loops
//   - R4 bit-parallel incidence up to 1024 entries (W=1,2,4,8,16) + fallback
//   - Banded --s2-list support and full compatibility with all / 1mod5 / 2mod5 CLI modes
//
// Strictly single-threaded C++20.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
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

struct CandHot {
    uint16_t p[4];
};

struct Rem3 {
    uint16_t pa, pb, pc;
};

struct FiltRem3 {
    uint16_t pa, pb, pc;
    uint8_t hmask;
};

struct Pair2 {
    uint16_t pa, pb;
};

struct CandR4Hot {
    uint16_t p[4];
    uint8_t m0, m1, m2, m3;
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

static inline void compute_k_bounds(int r, int K2, int& k_min, int& k_max, int& B) {
    if (r == 0) {
        int64_t rhs = 4LL * K2 - 20;
        if (rhs < 0) { k_min = 0; k_max = -1; B = 0; return; }
        double max_m2 = 0.8 * (K2 - 5);
        B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
        k_min = -B;
        k_max = B;
    } else {
        int64_t rhs = 4LL * K2 - (int64_t)r * r - 20;
        if (rhs < 0) { k_min = 0; k_max = -1; B = 0; return; }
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
}

static void generate_tuples_single(int r, int K2, const SqTable& sq, std::vector<Tuple5>& out) {
    out.clear();
    int k_min, k_max, B;
    compute_k_bounds(r, K2, k_min, k_max, B);
    if (k_min > k_max) return;

    int k0_max = floor_div(-r - 10, 5);
    for (int k0 = k_min; k0 <= k0_max; ++k0) {
        int64_t q0 = (int64_t)k0 * k0;
        int64_t rem1 = (int64_t)K2 - q0;
        int t1 = k0 + r;
        int64_t d1_arg = 12 * rem1 - 3LL * t1 * t1;
        if (d1_arg < 0) continue;
        double s1_rad = std::sqrt((double)d1_arg);
        int k1_lo = std::max(k0 + 1, (int)std::floor((-t1 - s1_rad) / 4.0) - 1);
        int k1_max = std::min({k_max - 3, floor_div(-r - k0 - 6, 4), (int)std::ceil((-t1 + s1_rad) / 4.0) + 1});
        for (int k1 = k1_lo; k1 <= k1_max; ++k1) {
            int64_t q1 = q0 + (int64_t)k1 * k1;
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
                int64_t q3 = q1 + (int64_t)k2 * k2;
                if (q3 >= K2) {
                    if (k2 >= 0) break;
                    continue;
                }
                int t_sum = s3 + r;
                int64_t disc = 2LL * (K2 - q3) - (int64_t)t_sum * t_sum;
                if (disc <= 0 || disc > sq.max_val) continue;
                int d = sq.isqrt_pos((int)disc);
                if (d <= 0) continue;
                if ((((-t_sum) - d) & 1) != 0) continue;
                int k3 = (-t_sum - d) / 2;
                int k4 = (-t_sum + d) / 2;
                if (k3 <= k2 || k4 > k_max) continue;
                out.push_back({{(int16_t)k0, (int16_t)k1, (int16_t)k2, (int16_t)k3, (int16_t)k4}});
            }
        }
    }
}

// Batch tuple generator for consecutive K2 values (step 2) in any congruence mode r in {0, 1, 2}.
static void generate_batch_tuples_any(int r, int k2_lo, int k2_hi, std::vector<std::vector<Tuple5>>& out_tuples) {
    int n_k2 = (k2_hi - k2_lo) / 2 + 1;
    out_tuples.assign(n_k2, {});
    if (n_k2 <= 0) return;

    int k_min_hi, k_max_hi, B_hi;
    compute_k_bounds(r, k2_hi, k_min_hi, k_max_hi, B_hi);
    if (k_min_hi > k_max_hi) return;

    std::vector<int> k_min_tbl(n_k2), k_max_tbl(n_k2);
    for (int i = 0; i < n_k2; ++i) {
        int km1, km2, Bi;
        compute_k_bounds(r, k2_lo + 2 * i, km1, km2, Bi);
        k_min_tbl[i] = km1;
        k_max_tbl[i] = km2;
    }

    int k0_max = floor_div(-r - 10, 5);
    for (int k0 = k_min_hi; k0 <= k0_max; ++k0) {
        int64_t q0 = (int64_t)k0 * k0;
        int64_t rem1 = (int64_t)k2_hi - q0;
        int t1 = k0 + r;
        int64_t d1_arg = 12 * rem1 - 3LL * t1 * t1;
        if (d1_arg < 0) continue;
        double s1_rad = std::sqrt((double)d1_arg);
        int k1_lo = std::max(k0 + 1, (int)std::floor((-t1 - s1_rad) / 4.0) - 1);
        int k1_max = std::min({k_max_hi - 3, floor_div(-r - k0 - 6, 4), (int)std::ceil((-t1 + s1_rad) / 4.0) + 1});
        for (int k1 = k1_lo; k1 <= k1_max; ++k1) {
            int64_t q1 = q0 + (int64_t)k1 * k1;
            if (q1 >= k2_hi) {
                if (k1 >= 0) break;
                continue;
            }
            int s2_sum = k0 + k1;
            int64_t rem2 = (int64_t)k2_hi - q1;
            int t2 = s2_sum + r;
            int64_t d2_arg = 6 * rem2 - 2LL * t2 * t2;
            if (d2_arg < 0) continue;
            double s2_rad = std::sqrt((double)d2_arg);
            int a2_min = std::max({k1 + 1, -r - s2_sum - 2 * k_max_hi + 1, (int)std::floor((-t2 - s2_rad) / 3.0) - 1});
            int a2_max = std::min({k_max_hi - 2, floor_div(-r - s2_sum - 3, 3), (int)std::ceil((-t2 + s2_rad) / 3.0) + 1});
            for (int a2 = a2_min; a2 <= a2_max; ++a2) {
                int s3 = s2_sum + a2;
                int64_t q3 = q1 + (int64_t)a2 * a2;
                if (q3 >= k2_hi) {
                    if (a2 >= 0) break;
                    continue;
                }
                int t_sum = s3 + r;
                int64_t disc_hi = 2LL * ((int64_t)k2_hi - q3) - (int64_t)t_sum * t_sum;
                if (disc_hi <= 0) continue;

                int d_cap = std::min(-t_sum - 2 * a2 - 2, 2 * k_max_hi + t_sum);
                if (d_cap < 1) continue;

                int d_max = (int)std::floor(std::sqrt((double)disc_hi) + 1e-9);
                if ((int64_t)(d_max + 1) * (d_max + 1) <= disc_hi) ++d_max;
                while ((int64_t)d_max * d_max > disc_hi) --d_max;
                if (d_max > d_cap) d_max = d_cap;
                if (d_max < 1) continue;

                int64_t disc_lo = 2LL * ((int64_t)k2_lo - q3) - (int64_t)t_sum * t_sum;
                int d_min = 1;
                if (disc_lo > 1) {
                    d_min = (int)std::ceil(std::sqrt((double)disc_lo) - 1e-9);
                    while (d_min > 1 && (int64_t)(d_min - 1) * (d_min - 1) >= disc_lo) --d_min;
                    while ((int64_t)d_min * d_min < disc_lo) ++d_min;
                }
                if (d_min > d_max) continue;

                int par = (-t_sum) & 1;
                if ((d_min & 1) != par) ++d_min;
                for (int d = d_min; d <= d_max; d += 2) {
                    int k3 = (-t_sum - d) / 2;
                    int k4 = (-t_sum + d) / 2;
                    int64_t k2_val = q3 + (int64_t)k3 * k3 + (int64_t)k4 * k4;
                    if (k2_val < k2_lo || k2_val > k2_hi || (((int)k2_val - k2_lo) & 1) != 0) continue;
                    int idx = (int)((k2_val - k2_lo) >> 1);
                    if (k0 >= k_min_tbl[idx] && k4 <= k_max_tbl[idx]) {
                        out_tuples[idx].push_back({{(int16_t)k0, (int16_t)k1, (int16_t)a2, (int16_t)k3, (int16_t)k4}});
                    }
                }
            }
        }
    }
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
    int type;
    int r_mode;
    int64_t S2;
    int K2;
    int s1_d1;
    int64_t q_d1;
    int64_t err24;
    std::array<int16_t, 25> grid;
};

template <int W>
struct R4Bits {
    uint64_t w[W];
    static inline R4Bits zero() { R4Bits r{}; return r; }
    inline bool any() const {
        uint64_t acc = 0;
        for (int i = 0; i < W; ++i) acc |= w[i];
        return acc != 0;
    }
    inline void set(int idx) { w[idx >> 6] |= (1ULL << (idx & 63)); }
    inline R4Bits operator&(const R4Bits& o) const {
        R4Bits r;
        for (int i = 0; i < W; ++i) r.w[i] = w[i] & o.w[i];
        return r;
    }
    inline void operator|=(const R4Bits& o) {
        for (int i = 0; i < W; ++i) w[i] |= o.w[i];
    }
    inline R4Bits and_not(const R4Bits& o) const {
        R4Bits r;
        for (int i = 0; i < W; ++i) r.w[i] = w[i] & ~o.w[i];
        return r;
    }
};

template <int NWORDS>
struct Workspace23 {
    using BS = BitsetN<NWORDS>;
    std::vector<Tuple5> tuples;
    std::vector<uint32_t> by1_cnt, by1_off, by1_write;
    std::vector<CandHot> by1_flat;
    std::vector<uint32_t> counts, pair_off, write_pos;
    std::vector<int32_t> row_off;
    std::vector<Rem3> pair_data;
    std::vector<BS> adj_mask;
    std::vector<CandR4Hot> valid_r4;
    std::vector<Rem3> c1_arr[4], c2_arr[4], c3_arr[4], c0_buf;
    std::vector<Pair2> c1_pairs, c3_pairs, c2_pairs;

    std::vector<uint32_t> pv_c4_stamp, pv_c1_stamp, pv_c2_stamp, pv_c3_stamp;
    std::vector<uint32_t> pv_c4_off, pv_c4_len;
    std::vector<uint32_t> pv_c1_off, pv_c1_len;
    std::vector<uint32_t> pv_c2_off, pv_c2_len;
    std::vector<uint32_t> pv_c3_off, pv_c3_len;
    std::vector<Rem3> c4_arena;
    std::vector<FiltRem3> c1_arena, c2_arena, c3_arena;
    std::vector<uint64_t> c1_w_arena, c2_w_arena, c3_w_arena;
    std::vector<uint64_t> pv_c1_union, pv_c2_union, pv_c3_union;

    std::vector<uint32_t> who_stamp;
    std::vector<uint64_t> r4_elem_flat, r4_c1_flat, r4_c2_flat, r4_c3_flat;

    alignas(32) uint8_t adj4_r4[NWORDS * 64 + 32];
    alignas(32) uint8_t adj4_r0[NWORDS * 64 + 32];
    alignas(32) uint8_t r4_col_st[NWORDS * 64 + 32];
    alignas(32) uint8_t x22_adj_st[NWORDS * 64 + 32];
    alignas(32) uint8_t d0_used_st[NWORDS * 64 + 32];
    alignas(32) uint8_t r0_used_st[NWORDS * 64 + 32];

    void ensure(int range) {
        int num_pairs = range * (range - 1) / 2;
        if ((int)by1_cnt.size() < range) {
            by1_cnt.resize(range);
            by1_off.resize(range + 1);
            by1_write.resize(range);
            row_off.resize(range);
            adj_mask.resize(range);
            pv_c4_stamp.assign(range, 0);
            pv_c1_stamp.assign(range, 0);
            pv_c2_stamp.assign(range, 0);
            pv_c3_stamp.assign(range, 0);
            pv_c4_off.resize(range); pv_c4_len.resize(range);
            pv_c1_off.resize(range); pv_c1_len.resize(range);
            pv_c2_off.resize(range); pv_c2_len.resize(range);
            pv_c3_off.resize(range); pv_c3_len.resize(range);
            who_stamp.assign(range, 0);
        }
        if ((int)counts.size() < num_pairs || (int)pair_off.size() < num_pairs + 1) {
            counts.resize(num_pairs);
            pair_off.resize(num_pairs + 1);
            write_pos.resize(num_pairs);
        }
    }

    void ensure_who_stride(int range, int stride) {
        size_t need = (size_t)range * stride;
        if (r4_elem_flat.size() < need) {
            r4_elem_flat.resize(need);
            r4_c1_flat.resize(need);
            r4_c2_flat.resize(need);
            r4_c3_flat.resize(need);
            pv_c1_union.resize(need);
            pv_c2_union.resize(need);
            pv_c3_union.resize(need);
        }
    }
};

template <int NWORDS>
struct Solver23Mod5V3 {
    using BS = BitsetN<NWORDS>;
    static constexpr int MAX_B = NWORDS * 32 - 1;

    int r;
    int K2;
    int64_t S2X;
    int k_min, k_max;
    int B;
    int offset;
    int range;
    bool require_distinct25;
    bool allow_d1_free;
    const SqTable& sq;
    Workspace23<NWORDS>& ws;

    uint64_t nodes_r0 = 0;
    uint64_t nodes_r4 = 0;
    uint64_t raw_type1 = 0;
    uint64_t raw_type2 = 0;
    uint64_t raw_24 = 0;
    uint64_t raw_22_d0 = 0;
    std::set<std::array<int16_t, 25>> seen_t1, seen_t2, seen_24, seen_22_d0;
    std::vector<Hit23> hits;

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

    Solver23Mod5V3(int r_val, int k2_val, const SqTable& sq_ref, Workspace23<NWORDS>& ws_ref,
                   bool distinct25 = true, bool d1_free = false,
                   std::vector<Tuple5>* pre_tuples = nullptr)
        : r(r_val), K2(k2_val), require_distinct25(distinct25), allow_d1_free(d1_free), sq(sq_ref), ws(ws_ref) {
        S2X = (r == 0) ? (int64_t)K2 : (25LL * K2 - 5LL * r * r);
        compute_k_bounds(r, K2, k_min, k_max, B);
        if (k_min > k_max) {
            offset = 0;
            range = 1;
            ws.tuples.clear();
            return;
        }
        if (B > MAX_B) {
            std::cerr << "Error: B=" << B << " exceeds Bitset" << (NWORDS * 64)
                      << " capacity (" << MAX_B << ").\n";
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
        ws.ensure(range);

        if (pre_tuples) {
            ws.tuples = std::move(*pre_tuples);
        } else {
            generate_tuples_single(r, K2, sq, ws.tuples);
        }
        if (ws.tuples.empty()) return;

        std::fill(ws.by1_cnt.begin(), ws.by1_cnt.begin() + range, 0);
        std::fill(ws.adj_mask.begin(), ws.adj_mask.begin() + range, BS::zero());
        for (int px = 0; px < range; ++px) {
            ws.row_off[px] = px * (2 * range - px - 1) / 2 - px - 1;
        }
        int num_pairs = range * (range - 1) / 2;
        std::fill(ws.counts.begin(), ws.counts.begin() + num_pairs, 0);

        for (size_t tid = 0; tid < ws.tuples.size(); ++tid) {
            const auto& t = ws.tuples[tid];
            for (int i = 0; i < 5; ++i) {
                int pi = t.v[i] + offset;
                ws.by1_cnt[pi]++;
                for (int j = i + 1; j < 5; ++j) {
                    int pj = t.v[j] + offset;
                    ws.counts[ws.row_off[pi] + pj]++;
                    ws.adj_mask[pi].set(pj);
                    ws.adj_mask[pj].set(pi);
                }
            }
        }

        ws.by1_off[0] = 0;
        for (int i = 0; i < range; ++i) {
            ws.by1_off[i + 1] = ws.by1_off[i] + ws.by1_cnt[i];
            ws.by1_write[i] = ws.by1_off[i];
        }
        if (ws.by1_flat.size() < ws.by1_off[range]) ws.by1_flat.resize(ws.by1_off[range]);
        for (const auto& t : ws.tuples) {
            for (int i = 0; i < 5; ++i) {
                int pi = t.v[i] + offset;
                CandHot ch;
                int ri = 0;
                for (int k = 0; k < 5; ++k) if (k != i) ch.p[ri++] = (uint16_t)(t.v[k] + offset);
                ws.by1_flat[ws.by1_write[pi]++] = ch;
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
                    uint16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = (uint16_t)(t.v[k] + offset);
                    int pid = ws.row_off[pi] + pj;
                    ws.pair_data[ws.write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    static inline void expand_adj4_raw_avx2(const BS& b0, const BS& b1, const BS& b2, const BS& b3, uint8_t* dst, int range) {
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

        const uint32_t* p0 = (const uint32_t*)b0.w;
        const uint32_t* p1 = (const uint32_t*)b1.w;
        const uint32_t* p2 = (const uint32_t*)b2.w;
        const uint32_t* p3 = (const uint32_t*)b3.w;
        int nchunks = (range + 31) >> 5;
        for (int i = 0; i < nchunks; ++i) {
            __m256i t0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p0[i]), shuf), bmask), bmask), v1);
            __m256i t1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p1[i]), shuf), bmask), bmask), v2);
            __m256i t2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p2[i]), shuf), bmask), bmask), v4);
            __m256i t3 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p3[i]), shuf), bmask), bmask), v8);
            __m256i res = _mm256_or_si256(_mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3));
            _mm256_store_si256((__m256i*)(dst + i * 32), res);
        }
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
            __m256i t0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(p0[i]), shuf), bmask), bmask), v1);
            _mm256_store_si256((__m256i*)(dst + i * 32), t0);
        }
    }

    inline bool rem3_disjoint(const Rem3& rm, const BS& used) const {
        return !used.has(rm.pa) && !used.has(rm.pb) && !used.has(rm.pc);
    }

    inline bool rem3_disjoint4(const Rem3& rm, uint16_t q0, uint16_t q1, uint16_t q2, uint16_t q3) const {
        return rm.pa != q0 && rm.pa != q1 && rm.pa != q2 && rm.pa != q3 &&
               rm.pb != q0 && rm.pb != q1 && rm.pb != q2 && rm.pb != q3 &&
               rm.pc != q0 && rm.pc != q1 && rm.pc != q2 && rm.pc != q3;
    }

    inline bool rem3_matches_3masks(const Rem3& rm, const BS& m1, const BS& m2, const BS& m3) const {
        uint32_t f1 = (uint32_t)m1.has(rm.pa) | ((uint32_t)m1.has(rm.pb) << 1) | ((uint32_t)m1.has(rm.pc) << 2);
        if (!f1) return false;
        uint32_t f2 = (uint32_t)m2.has(rm.pa) | ((uint32_t)m2.has(rm.pb) << 1) | ((uint32_t)m2.has(rm.pc) << 2);
        if (!f2) return false;
        uint32_t f3 = (uint32_t)m3.has(rm.pa) | ((uint32_t)m3.has(rm.pb) << 1) | ((uint32_t)m3.has(rm.pc) << 2);
        if (!f3) return false;
        return MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3] != 0;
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
        int16_t g[25], const BS& used_after_c1c3,
        const Pair2* c2_pairs_ptr, uint32_t c2_pairs_n,
        const Rem3* c0_valid, uint32_t c0_n,
        int s1_d1_k, int q_d1_k
    ) {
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
        int px10_lo = x10_lo + offset, px10_hi = x10_hi + offset;
        if (require_distinct25 && (used_after_c1c3.has(px10_lo) || used_after_c1c3.has(px10_hi))) return;

        const BS& adj_g6  = ws.adj_mask[g[6] + offset];
        const BS& adj_g18 = ws.adj_mask[g[18] + offset];
        const BS& adj_g8  = ws.adj_mask[g[8] + offset];
        const BS& adj_g16 = ws.adj_mask[g[16] + offset];
        const BS adj_r1 = adj_g6 & adj_g8;
        const BS adj_r3 = adj_g18 & adj_g16;

        BS used_r2 = used_after_c1c3;
        used_r2.set(px10_lo);
        used_r2.set(px10_hi);

        for (uint32_t ic2 = 0; ic2 < c2_pairs_n; ++ic2) {
            uint16_t px7  = c2_pairs_ptr[ic2].pa;
            uint16_t px17 = c2_pairs_ptr[ic2].pb;
            if (!adj_r1.has(px7) || !adj_r3.has(px17)) continue;
            if (require_distinct25 && (used_r2.has(px7) || used_r2.has(px17))) continue;

            g[7]  = (int16_t)px7 - offset;
            g[17] = (int16_t)px17 - offset;
            BS used_c2 = used_r2;
            used_c2.set(px7);
            used_c2.set(px17);

            for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                uint16_t px10 = (uint16_t)(sw_r2 ? px10_hi : px10_lo);
                g[10] = (int16_t)(sw_r2 ? x10_hi : x10_lo);
                g[14] = (int16_t)(sw_r2 ? x10_lo : x10_hi);

                for (uint32_t ic0 = 0; ic0 < c0_n; ++ic0) {
                    const Rem3& c0 = c0_valid[ic0];
                    uint16_t rem_c0[2];
                    if (c0.pa == px10) { rem_c0[0] = c0.pb; rem_c0[1] = c0.pc; }
                    else if (c0.pb == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pc; }
                    else if (c0.pc == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pb; }
                    else continue;

                    bool c0_0_ok = adj_r1.has(rem_c0[0]) && adj_r3.has(rem_c0[1]);
                    bool c0_1_ok = adj_r1.has(rem_c0[1]) && adj_r3.has(rem_c0[0]);
                    if (!c0_0_ok && !c0_1_ok) continue;
                    if (require_distinct25 && (used_c2.has(rem_c0[0]) || used_c2.has(rem_c0[1]))) continue;

                    for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                        if (sw_c0 ? !c0_1_ok : !c0_0_ok) continue;
                        g[5]  = (int16_t)rem_c0[sw_c0] - offset;
                        g[15] = (int16_t)rem_c0[1 - sw_c0] - offset;

                        int x14 = -r - (g[5] + g[6] + g[7] + g[8]);
                        if (!in_box(x14)) continue;
                        if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x14*x14 != K2) continue;
                        if (x14 == g[5] || x14 == g[6] || x14 == g[7] || x14 == g[8]) continue;
                        if (require_distinct25 && (used_c2.has(x14 + offset) || x14 == g[15])) continue;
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

    template <int W>
    void process_p0_bitparallel(
        int16_t g[25], uint16_t p00, uint16_t p22, uint16_t pg6, uint16_t pg18, uint16_t pg24,
        const BS& used_d0, const BS& adj_x22, const BS& adj_g6, const BS& adj_g18, const BS& adj_g24,
        const std::vector<CandHot>& valid_r0, uint32_t& d0_stamp,
        const BS& r4_all_c1, const BS& r4_all_c2, const BS& r4_all_c3, uint16_t max_r4_c0
    ) {
        static constexpr int perm3_all[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };
        using RM = R4Bits<W>;
        uint32_t n_vr4 = (uint32_t)ws.valid_r4.size();
        ws.ensure_who_stride(range, W);

        ++d0_stamp;
        ws.c4_arena.clear();
        ws.c1_arena.clear();
        ws.c2_arena.clear();
        ws.c3_arena.clear();
        ws.c1_w_arena.clear();
        ws.c2_w_arena.clear();
        ws.c3_w_arena.clear();

        expand_adj4_raw_avx2(adj_g6, adj_x22, adj_g18, adj_g24, ws.adj4_r0, range);
        expand_adj4_raw_avx2(r4_all_c1, r4_all_c2, r4_all_c3, BS::zero(), ws.r4_col_st, range);
        const uint8_t* a4_r0 = ws.adj4_r0;
        const uint8_t* r4_cst = ws.r4_col_st;
        const uint8_t* d0_used = ws.d0_used_st;
        uint8_t* r0_used = ws.r0_used_st;

        RM all_r4_mask = RM::zero();
        for (uint32_t j = 0; j < n_vr4; ++j) all_r4_mask.set(j);

        auto touch_who = [&](uint16_t pv) {
            if (ws.who_stamp[pv] != d0_stamp) {
                ws.who_stamp[pv] = d0_stamp;
                size_t base = (size_t)pv * W;
                for (int w = 0; w < W; ++w) {
                    ws.r4_elem_flat[base + w] = 0;
                    ws.r4_c1_flat[base + w] = 0;
                    ws.r4_c2_flat[base + w] = 0;
                    ws.r4_c3_flat[base + w] = 0;
                }
            }
        };

        RM max_c0_who = RM::zero();
        for (uint32_t j = 0; j < n_vr4; ++j) {
            const CandR4Hot& cr4 = ws.valid_r4[j];
            int jw = j >> 6;
            uint64_t jbit = 1ULL << (j & 63);
            for (int k = 0; k < 4; ++k) {
                uint16_t pv = cr4.p[k];
                touch_who(pv);
                size_t idx = (size_t)pv * W + jw;
                ws.r4_elem_flat[idx] |= jbit;
                if (cr4.m1 & (1u << k)) ws.r4_c1_flat[idx] |= jbit;
                if (cr4.m2 & (1u << k)) ws.r4_c2_flat[idx] |= jbit;
                if (cr4.m3 & (1u << k)) ws.r4_c3_flat[idx] |= jbit;
                if ((cr4.m0 & (1u << k)) && pv == max_r4_c0) max_c0_who.w[jw] |= jbit;
            }
        }

        auto get_c4_d0 = [&](uint16_t pv, uint32_t& out_off, uint32_t& out_len) {
            if (ws.pv_c4_stamp[pv] != d0_stamp) {
                ws.pv_c4_stamp[pv] = d0_stamp;
                uint32_t off = (uint32_t)ws.c4_arena.size();
                uint32_t cnt;
                const Rem3* ptr = get_pair_begin_p(pv, pg24, cnt);
                if (require_distinct25) {
                    for (uint32_t q = 0; q < cnt; ++q) {
                        const Rem3& rm = ptr[q];
                        if ((d0_used[rm.pa] | d0_used[rm.pb] | d0_used[rm.pc]) != 0) continue;
                        uint32_t xa = a4_r0[rm.pa], xb = a4_r0[rm.pb], xc = a4_r0[rm.pc];
                        uint32_t f1 = (xa & 1u) | ((xb & 1u) << 1) | ((xc & 1u) << 2);
                        if (!f1) continue;
                        uint32_t f2 = ((xa >> 1) & 1u) | (((xb >> 1) & 1u) << 1) | (((xc >> 1) & 1u) << 2);
                        if (!f2) continue;
                        uint32_t f3 = ((xa >> 2) & 1u) | (((xb >> 2) & 1u) << 1) | (((xc >> 2) & 1u) << 2);
                        if (f3 && MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3]) {
                            ws.c4_arena.push_back(rm);
                        }
                    }
                } else {
                    for (uint32_t q = 0; q < cnt; ++q) {
                        const Rem3& rm = ptr[q];
                        uint32_t xa = a4_r0[rm.pa], xb = a4_r0[rm.pb], xc = a4_r0[rm.pc];
                        uint32_t f1 = (xa & 1u) | ((xb & 1u) << 1) | ((xc & 1u) << 2);
                        if (!f1) continue;
                        uint32_t f2 = ((xa >> 1) & 1u) | (((xb >> 1) & 1u) << 1) | (((xc >> 1) & 1u) << 2);
                        if (!f2) continue;
                        uint32_t f3 = ((xa >> 2) & 1u) | (((xb >> 2) & 1u) << 1) | (((xc >> 2) & 1u) << 2);
                        if (f3 && MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3]) {
                            ws.c4_arena.push_back(rm);
                        }
                    }
                }
                ws.pv_c4_off[pv] = off;
                ws.pv_c4_len[pv] = (uint32_t)ws.c4_arena.size() - off;
            }
            out_off = ws.pv_c4_off[pv];
            out_len = ws.pv_c4_len[pv];
        };

        auto load_who = [&](const std::vector<uint64_t>& flat, uint16_t pv) -> RM {
            RM r = RM::zero();
            if (ws.who_stamp[pv] == d0_stamp) {
                const uint64_t* src = flat.data() + (size_t)pv * W;
                for (int w = 0; w < W; ++w) r.w[w] = src[w];
            }
            return r;
        };

        auto get_col_d0 = [&](uint16_t pv, uint16_t p_diag,
                              uint8_t r4_bit, uint8_t bitA, uint8_t bitB,
                              const std::vector<uint64_t>& who_flat,
                              std::vector<uint32_t>& stamps, std::vector<uint32_t>& offs,
                              std::vector<uint32_t>& lens, std::vector<FiltRem3>& arena,
                              std::vector<uint64_t>& w_arena, std::vector<uint64_t>& pv_union,
                              uint32_t& out_off, uint32_t& out_len) {
            if (stamps[pv] != d0_stamp) {
                stamps[pv] = d0_stamp;
                uint32_t off = (uint32_t)arena.size();
                uint32_t cnt;
                const Rem3* ptr = get_pair_begin_p(pv, p_diag, cnt);
                RM u = RM::zero();
                uint8_t needAB = bitA | bitB;
                auto push_rm = [&](const Rem3& rm, uint8_t hm) {
                    arena.push_back({rm.pa, rm.pb, rm.pc, hm});
                    RM rh = RM::zero();
                    if (hm & 1) rh |= load_who(who_flat, rm.pa);
                    if (hm & 2) rh |= load_who(who_flat, rm.pb);
                    if (hm & 4) rh |= load_who(who_flat, rm.pc);
                    for (int w = 0; w < W; ++w) w_arena.push_back(rh.w[w]);
                    u |= rh;
                };
                if (require_distinct25) {
                    for (uint32_t q = 0; q < cnt; ++q) {
                        const Rem3& rm = ptr[q];
                        if ((d0_used[rm.pa] | d0_used[rm.pb] | d0_used[rm.pc]) != 0) continue;
                        uint8_t ra = r4_cst[rm.pa] & r4_bit;
                        uint8_t rb = r4_cst[rm.pb] & r4_bit;
                        uint8_t rc = r4_cst[rm.pc] & r4_bit;
                        if ((ra | rb | rc) == 0) continue;
                        uint8_t aa = a4_r0[rm.pa] & needAB;
                        uint8_t ab = a4_r0[rm.pb] & needAB;
                        uint8_t ac = a4_r0[rm.pc] & needAB;
                        uint8_t hm = 0;
                        if (ra && ((ab | ac) == needAB) && (ab != 0) && (ac != 0)) hm |= 1;
                        if (rb && ((aa | ac) == needAB) && (aa != 0) && (ac != 0)) hm |= 2;
                        if (rc && ((aa | ab) == needAB) && (aa != 0) && (ab != 0)) hm |= 4;
                        if (hm) push_rm(rm, hm);
                    }
                } else {
                    for (uint32_t q = 0; q < cnt; ++q) {
                        const Rem3& rm = ptr[q];
                        uint8_t ra = r4_cst[rm.pa] & r4_bit;
                        uint8_t rb = r4_cst[rm.pb] & r4_bit;
                        uint8_t rc = r4_cst[rm.pc] & r4_bit;
                        if ((ra | rb | rc) == 0) continue;
                        uint8_t aa = a4_r0[rm.pa] & needAB;
                        uint8_t ab = a4_r0[rm.pb] & needAB;
                        uint8_t ac = a4_r0[rm.pc] & needAB;
                        uint8_t hm = 0;
                        if (ra && ((ab | ac) == needAB) && (ab != 0) && (ac != 0)) hm |= 1;
                        if (rb && ((aa | ac) == needAB) && (aa != 0) && (ac != 0)) hm |= 2;
                        if (rc && ((aa | ab) == needAB) && (aa != 0) && (ab != 0)) hm |= 4;
                        if (hm) push_rm(rm, hm);
                    }
                }
                offs[pv] = off;
                lens[pv] = (uint32_t)arena.size() - off;
                uint64_t* pu = pv_union.data() + (size_t)pv * W;
                for (int w = 0; w < W; ++w) pu[w] = u.w[w];
            }
            out_off = offs[pv];
            out_len = lens[pv];
        };

        RM c1_hits[4], c2_hits[4], c3_hits[4];
        bool c1_built[4], c2_built[4], c3_built[4];
        bool c4_ok_arr[4];
        BS c1_msk[4], c2_msk[4], c3_msk[4];

        for (const auto& cr0 : valid_r0) {
            const uint16_t q0 = cr0.p[0], q1 = cr0.p[1], q2 = cr0.p[2], q3 = cr0.p[3];

            uint32_t c0 = a4_r0[q0], c1 = a4_r0[q1], c2 = a4_r0[q2], c3 = a4_r0[q3];
            if (!c0 || !c1 || !c2 || !c3 || ((c0 | c1 | c2 | c3) != 0xFu)) continue;

            uint32_t mr0_1 = (c0 & 1u) | ((c1 & 1u) << 1) | ((c2 & 1u) << 2) | ((c3 & 1u) << 3);
            uint32_t mr0_2 = ((c0 >> 1) & 1u) | (((c1 >> 1) & 1u) << 1) | (((c2 >> 1) & 1u) << 2) | (((c3 >> 1) & 1u) << 3);
            uint32_t mr0_3 = ((c0 >> 2) & 1u) | (((c1 >> 2) & 1u) << 1) | (((c2 >> 2) & 1u) << 2) | (((c3 >> 2) & 1u) << 3);
            uint32_t mr0_4_raw = ((c0 >> 3) & 1u) | (((c1 >> 3) & 1u) << 1) | (((c2 >> 3) & 1u) << 2) | (((c3 >> 3) & 1u) << 3);
            uint32_t mr0_4 = 0;
            for (int k = 0; k < 4; ++k) {
                if ((mr0_4_raw & (1u << k)) && (require_distinct25 ? (cr0.p[k] < max_r4_c0) : (cr0.p[k] <= max_r4_c0))) {
                    mr0_4 |= (1u << k);
                }
            }
            if (!mr0_4) continue;

            // Pure-register Hall check
            uint32_t pre_i04_mask = 0;
            for (int i04 = 0; i04 < 4; ++i04) {
                if (!(mr0_4 & (1u << i04))) continue;
                uint32_t rest = 0xFu ^ (1u << i04);
                uint32_t m1 = mr0_1 & rest;
                uint32_t m2 = mr0_2 & rest;
                uint32_t m3 = mr0_3 & rest;
                if (!m1 || !m2 || !m3 || (m1 | m2 | m3) != rest) continue;
                if (__builtin_popcount(m1 | m2) < 2 || __builtin_popcount(m1 | m3) < 2 || __builtin_popcount(m2 | m3) < 2) continue;
                pre_i04_mask |= (1u << i04);
            }
            if (!pre_i04_mask) continue;

            RM loc_r4_mask = all_r4_mask;
            if (require_distinct25) {
                RM excl = load_who(ws.r4_elem_flat, q0);
                excl |= load_who(ws.r4_elem_flat, q1);
                excl |= load_who(ws.r4_elem_flat, q2);
                excl |= load_who(ws.r4_elem_flat, q3);
                loc_r4_mask = all_r4_mask.and_not(excl);
                if (!loc_r4_mask.any()) continue;
            }

            uint16_t loc_max_c0 = max_r4_c0;
            if (require_distinct25 && !(loc_r4_mask & max_c0_who).any()) {
                uint16_t best_c0 = 0;
                bool found_c0 = false;
                for (int w = 0; w < W; ++w) {
                    uint64_t m = loc_r4_mask.w[w];
                    while (m) {
                        int bit = __builtin_ctzll(m);
                        m &= m - 1;
                        const CandR4Hot& cr4 = ws.valid_r4[(w << 6) + bit];
                        for (int k = 0; k < 4; ++k) {
                            if ((cr4.m0 & (1u << k)) && (!found_c0 || cr4.p[k] > best_c0)) {
                                best_c0 = cr4.p[k];
                                found_c0 = true;
                            }
                        }
                    }
                }
                if (!found_c0) continue;
                loc_max_c0 = best_c0;
            }

            uint32_t loc_i04_mask = 0;
            for (int k = 0; k < 4; ++k) {
                if (!(pre_i04_mask & (1u << k))) continue;
                if (require_distinct25 ? (cr0.p[k] < loc_max_c0) : (cr0.p[k] <= loc_max_c0)) {
                    loc_i04_mask |= (1u << k);
                }
            }
            if (!loc_i04_mask) continue;

            if (require_distinct25) {
                r0_used[q0] = 1; r0_used[q1] = 1; r0_used[q2] = 1; r0_used[q3] = 1;
            }

            uint32_t c4_bits = 0;
            for (int k = 0; k < 4; ++k) {
                bool ok4 = false;
                if (loc_i04_mask & (1u << k)) {
                    uint32_t off4, len4;
                    get_c4_d0(cr0.p[k], off4, len4);
                    if (len4 > 0) {
                        if (!require_distinct25) {
                            ok4 = true;
                        } else {
                            const Rem3* ptr4 = ws.c4_arena.data() + off4;
                            for (uint32_t q = 0; q < len4; ++q) {
                                const Rem3& rm = ptr4[q];
                                if ((r0_used[rm.pa] | r0_used[rm.pb] | r0_used[rm.pc]) == 0) {
                                    ok4 = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                c4_ok_arr[k] = ok4;
                if (ok4) c4_bits |= (1u << k);
            }
            if (!c4_bits) {
                if (require_distinct25) { r0_used[q0] = 0; r0_used[q1] = 0; r0_used[q2] = 0; r0_used[q3] = 0; }
                continue;
            }

            uint32_t need_k1 = 0, need_k2 = 0, need_k3 = 0;
            bool any_assign = false;
            for (int i04 = 0; i04 < 4; ++i04) {
                if (!(c4_bits & (1u << i04))) continue;
                uint32_t rest = 0xFu ^ (1u << i04);
                uint32_t m1 = mr0_1 & rest;
                uint32_t m2 = mr0_2 & rest;
                uint32_t m3 = mr0_3 & rest;
                if (!m1 || !m2 || !m3 || (m1 | m2 | m3) != rest) continue;
                if (__builtin_popcount(m1 | m2) < 2 || __builtin_popcount(m1 | m3) < 2 || __builtin_popcount(m2 | m3) < 2) continue;
                any_assign = true;
                need_k1 |= m1;
                need_k2 |= m2;
                need_k3 |= m3;
            }
            if (!any_assign) {
                if (require_distinct25) { r0_used[q0] = 0; r0_used[q1] = 0; r0_used[q2] = 0; r0_used[q3] = 0; }
                continue;
            }

            uint32_t c1_off_arr[4]{}, c1_len_arr[4]{};
            uint32_t c2_off_arr[4]{}, c2_len_arr[4]{};
            uint32_t c3_off_arr[4]{}, c3_len_arr[4]{};

            auto compute_col_hits = [&](uint16_t pv, const FiltRem3* src, const uint64_t* w_src,
                                        uint32_t len, const std::vector<uint64_t>& pv_union, RM& out_hits) -> bool {
                const uint64_t* pu = pv_union.data() + (size_t)pv * W;
                uint64_t u_acc = 0;
                for (int w = 0; w < W; ++w) u_acc |= (pu[w] & loc_r4_mask.w[w]);
                if (!u_acc) return false;
                out_hits = RM::zero();
                if (require_distinct25) {
                    if constexpr (W == 1) {
                        const uint64_t lm = loc_r4_mask.w[0];
                        for (uint32_t q = 0; q < len; ++q) {
                            const uint64_t m = w_src[q] & lm;
                            if (!m) continue;
                            const FiltRem3& rm = src[q];
                            if ((r0_used[rm.pa] | r0_used[rm.pb] | r0_used[rm.pc]) != 0) continue;
                            out_hits.w[0] |= m;
                        }
                    } else {
                        for (uint32_t q = 0; q < len; ++q) {
                            const uint64_t* rw = w_src + (size_t)q * W;
                            uint64_t acc = 0;
                            for (int w = 0; w < W; ++w) acc |= (rw[w] & loc_r4_mask.w[w]);
                            if (!acc) continue;
                            const FiltRem3& rm = src[q];
                            if ((r0_used[rm.pa] | r0_used[rm.pb] | r0_used[rm.pc]) != 0) continue;
                            for (int w = 0; w < W; ++w) out_hits.w[w] |= (rw[w] & loc_r4_mask.w[w]);
                        }
                    }
                } else {
                    for (uint32_t q = 0; q < len; ++q) {
                        const uint64_t* rw = w_src + (size_t)q * W;
                        for (int w = 0; w < W; ++w) out_hits.w[w] |= (rw[w] & loc_r4_mask.w[w]);
                    }
                }
                return out_hits.any();
            };

            uint32_t c1_bits = 0;
            for (int k = 0; k < 4; ++k) {
                if (!(need_k1 & (1u << k))) continue;
                uint16_t pv = cr0.p[k];
                get_col_d0(pv, pg6, 1, 2, 4, ws.r4_c1_flat,
                           ws.pv_c1_stamp, ws.pv_c1_off, ws.pv_c1_len, ws.c1_arena,
                           ws.c1_w_arena, ws.pv_c1_union, c1_off_arr[k], c1_len_arr[k]);
                if (c1_len_arr[k] > 0 && compute_col_hits(pv, ws.c1_arena.data() + c1_off_arr[k],
                                                          ws.c1_w_arena.data() + (size_t)c1_off_arr[k] * W,
                                                          c1_len_arr[k], ws.pv_c1_union, c1_hits[k])) {
                    c1_bits |= (1u << k);
                }
            }
            if (!c1_bits) {
                if (require_distinct25) { r0_used[q0] = 0; r0_used[q1] = 0; r0_used[q2] = 0; r0_used[q3] = 0; }
                continue;
            }

            uint32_t c2_bits = 0;
            for (int k = 0; k < 4; ++k) {
                if (!(need_k2 & (1u << k))) continue;
                uint16_t pv = cr0.p[k];
                get_col_d0(pv, p22, 2, 1, 4, ws.r4_c2_flat,
                           ws.pv_c2_stamp, ws.pv_c2_off, ws.pv_c2_len, ws.c2_arena,
                           ws.c2_w_arena, ws.pv_c2_union, c2_off_arr[k], c2_len_arr[k]);
                if (c2_len_arr[k] > 0 && compute_col_hits(pv, ws.c2_arena.data() + c2_off_arr[k],
                                                          ws.c2_w_arena.data() + (size_t)c2_off_arr[k] * W,
                                                          c2_len_arr[k], ws.pv_c2_union, c2_hits[k])) {
                    c2_bits |= (1u << k);
                }
            }
            if (!c2_bits) {
                if (require_distinct25) { r0_used[q0] = 0; r0_used[q1] = 0; r0_used[q2] = 0; r0_used[q3] = 0; }
                continue;
            }

            uint32_t c3_bits = 0;
            for (int k = 0; k < 4; ++k) {
                if (!(need_k3 & (1u << k))) continue;
                uint16_t pv = cr0.p[k];
                get_col_d0(pv, pg18, 4, 1, 2, ws.r4_c3_flat,
                           ws.pv_c3_stamp, ws.pv_c3_off, ws.pv_c3_len, ws.c3_arena,
                           ws.c3_w_arena, ws.pv_c3_union, c3_off_arr[k], c3_len_arr[k]);
                if (c3_len_arr[k] > 0 && compute_col_hits(pv, ws.c3_arena.data() + c3_off_arr[k],
                                                          ws.c3_w_arena.data() + (size_t)c3_off_arr[k] * W,
                                                          c3_len_arr[k], ws.pv_c3_union, c3_hits[k])) {
                    c3_bits |= (1u << k);
                }
            }
            if (!c3_bits) {
                if (require_distinct25) { r0_used[q0] = 0; r0_used[q1] = 0; r0_used[q2] = 0; r0_used[q3] = 0; }
                continue;
            }

            BS used_r0 = used_d0;
            used_r0.set(q0); used_r0.set(q1); used_r0.set(q2); used_r0.set(q3);

            for (int k = 0; k < 4; ++k) {
                c1_built[k] = c2_built[k] = c3_built[k] = false;
            }

            auto ensure_col_mat = [&](uint32_t off, uint32_t len, const std::vector<FiltRem3>& arena,
                                      const std::vector<uint64_t>& who_flat,
                                      std::vector<Rem3>& dst, BS& out_mask, bool& flag) {
                if (flag) return;
                flag = true;
                dst.clear();
                out_mask = BS::zero();
                const FiltRem3* src = arena.data() + off;
                for (uint32_t q = 0; q < len; ++q) {
                    const FiltRem3& rm = src[q];
                    if (require_distinct25 && ((r0_used[rm.pa] | r0_used[rm.pb] | r0_used[rm.pc]) != 0)) continue;
                    bool ha = (rm.hmask & 1) && (load_who(who_flat, rm.pa) & loc_r4_mask).any();
                    bool hb = (rm.hmask & 2) && (load_who(who_flat, rm.pb) & loc_r4_mask).any();
                    bool hc = (rm.hmask & 4) && (load_who(who_flat, rm.pc) & loc_r4_mask).any();
                    if (!ha && !hb && !hc) continue;
                    if (ha) out_mask.set(rm.pa);
                    if (hb) out_mask.set(rm.pb);
                    if (hc) out_mask.set(rm.pc);
                    dst.push_back({rm.pa, rm.pb, rm.pc});
                }
            };

            for (int i04 = 0; i04 < 4; ++i04) {
                if (!c4_ok_arr[i04]) continue;
                uint16_t pg4 = cr0.p[i04];
                g[4] = (int16_t)pg4 - offset;

                int o_idx[3];
                int oi = 0;
                for (int k = 0; k < 4; ++k) if (k != i04) o_idx[oi++] = k;

                for (int pr0 = 0; pr0 < 6; ++pr0) {
                    int k1 = o_idx[perm3_all[pr0][0]];
                    if (!(c1_bits & (1u << k1))) continue;
                    int k2 = o_idx[perm3_all[pr0][1]];
                    if (!(c2_bits & (1u << k2))) continue;
                    int k3 = o_idx[perm3_all[pr0][2]];
                    if (!(c3_bits & (1u << k3))) continue;

                    g[1] = (int16_t)cr0.p[k1] - offset;
                    g[2] = (int16_t)cr0.p[k2] - offset;
                    g[3] = (int16_t)cr0.p[k3] - offset;

                    ++nodes_r0;

                    RM hit = c1_hits[k1] & c2_hits[k2] & c3_hits[k3];
                    if (!hit.any()) continue;

                    ensure_col_mat(c1_off_arr[k1], c1_len_arr[k1], ws.c1_arena, ws.r4_c1_flat, ws.c1_arr[k1], c1_msk[k1], c1_built[k1]);
                    ensure_col_mat(c2_off_arr[k2], c2_len_arr[k2], ws.c2_arena, ws.r4_c2_flat, ws.c2_arr[k2], c2_msk[k2], c2_built[k2]);
                    ensure_col_mat(c3_off_arr[k3], c3_len_arr[k3], ws.c3_arena, ws.r4_c3_flat, ws.c3_arr[k3], c3_msk[k3], c3_built[k3]);

                    const BS& c1_mask = c1_msk[k1];
                    const BS& c2_mask = c2_msk[k2];
                    const BS& c3_mask = c3_msk[k3];
                    const Rem3* c1_valid = ws.c1_arr[k1].data();
                    const Rem3* c2_valid = ws.c2_arr[k2].data();
                    const Rem3* c3_valid = ws.c3_arr[k3].data();
                    uint32_t c1_n = (uint32_t)ws.c1_arr[k1].size();
                    uint32_t c2_n = (uint32_t)ws.c2_arr[k2].size();
                    uint32_t c3_n = (uint32_t)ws.c3_arr[k3].size();

                    for (int w = 0; w < W; ++w) {
                        uint64_t hw = hit.w[w];
                        while (hw) {
                            int bit = __builtin_ctzll(hw);
                            hw &= hw - 1;
                            const CandR4Hot& cr4 = ws.valid_r4[(w << 6) + bit];

                            uint32_t m1 = (uint32_t)c1_mask.has(cr4.p[0])
                                        | ((uint32_t)c1_mask.has(cr4.p[1]) << 1)
                                        | ((uint32_t)c1_mask.has(cr4.p[2]) << 2)
                                        | ((uint32_t)c1_mask.has(cr4.p[3]) << 3);
                            if (!m1) continue;
                            uint32_t m2 = (uint32_t)c2_mask.has(cr4.p[0])
                                        | ((uint32_t)c2_mask.has(cr4.p[1]) << 1)
                                        | ((uint32_t)c2_mask.has(cr4.p[2]) << 2)
                                        | ((uint32_t)c2_mask.has(cr4.p[3]) << 3);
                            if (!m2) continue;
                            uint32_t m3 = (uint32_t)c3_mask.has(cr4.p[0])
                                        | ((uint32_t)c3_mask.has(cr4.p[1]) << 1)
                                        | ((uint32_t)c3_mask.has(cr4.p[2]) << 2)
                                        | ((uint32_t)c3_mask.has(cr4.p[3]) << 3);
                            if (!m3) continue;

                            uint32_t m0 = cr4.m0;
                            if ((m0 | m1 | m2 | m3) != 0xFu) continue;

                            BS used_r04 = used_r0;
                            used_r04.set(cr4.p[0]);
                            used_r04.set(cr4.p[1]);
                            used_r04.set(cr4.p[2]);
                            used_r04.set(cr4.p[3]);

                            for (int i40 = 0; i40 < 4; ++i40) {
                                if (!(m0 & (1u << i40))) continue;
                                uint16_t pg20 = cr4.p[i40];
                                if (require_distinct25 ? (pg20 <= pg4) : (pg20 < pg4)) continue;
                                g[20] = (int16_t)pg20 - offset;

                                uint16_t r4_other[3];
                                int idx_4 = 0;
                                uint32_t om_map[3];
                                for (int k = 0; k < 4; ++k) if (k != i40) {
                                    r4_other[idx_4] = cr4.p[k];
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

                                    uint16_t pg21 = r4_other[p4_1];
                                    uint16_t pg22 = r4_other[p4_2];
                                    uint16_t pg23 = r4_other[p4_3];
                                    g[21] = (int16_t)pg21 - offset;
                                    g[22] = (int16_t)pg22 - offset;
                                    g[23] = (int16_t)pg23 - offset;

                                    if (!c0_loaded) {
                                        c0_ptr = get_pair_begin_p(p00, pg20, c0_cnt);
                                        c0_loaded = true;
                                        if (c0_cnt == 0) break;
                                        ws.c0_buf.clear();
                                        if (require_distinct25) {
                                            for (uint32_t q = 0; q < c0_cnt; ++q) {
                                                const Rem3& rm = c0_ptr[q];
                                                if (rem3_matches_3masks(rm, adj_x22, adj_g6, adj_g18) && rem3_disjoint(rm, used_r04)) {
                                                    ws.c0_buf.push_back(rm);
                                                }
                                            }
                                        } else {
                                            for (uint32_t q = 0; q < c0_cnt; ++q) {
                                                if (rem3_matches_3masks(c0_ptr[q], adj_x22, adj_g6, adj_g18)) {
                                                    ws.c0_buf.push_back(c0_ptr[q]);
                                                }
                                            }
                                        }
                                        c0_n = (uint32_t)ws.c0_buf.size();
                                        if (c0_n == 0) break;
                                    }
                                    if (c0_n == 0) break;

                                    ++nodes_r4;

                                    ws.c1_pairs.clear();
                                    for (uint32_t ic1 = 0; ic1 < c1_n; ++ic1) {
                                        const Rem3& c1 = c1_valid[ic1];
                                        uint16_t rem_c1[2];
                                        if (c1.pa == pg21) { rem_c1[0] = c1.pb; rem_c1[1] = c1.pc; }
                                        else if (c1.pb == pg21) { rem_c1[0] = c1.pa; rem_c1[1] = c1.pc; }
                                        else if (c1.pc == pg21) { rem_c1[0] = c1.pa; rem_c1[1] = c1.pb; }
                                        else continue;
                                        bool o0 = adj_x22.has(rem_c1[0]) && adj_g18.has(rem_c1[1]);
                                        bool o1 = adj_x22.has(rem_c1[1]) && adj_g18.has(rem_c1[0]);
                                        if (!o0 && !o1) continue;
                                        if (require_distinct25 && (used_r04.has(rem_c1[0]) || used_r04.has(rem_c1[1]))) continue;
                                        if (o0) ws.c1_pairs.push_back({rem_c1[0], rem_c1[1]});
                                        if (o1) ws.c1_pairs.push_back({rem_c1[1], rem_c1[0]});
                                    }
                                    if (ws.c1_pairs.empty()) continue;

                                    ws.c3_pairs.clear();
                                    for (uint32_t ic3 = 0; ic3 < c3_n; ++ic3) {
                                        const Rem3& c3 = c3_valid[ic3];
                                        uint16_t rem_c3[2];
                                        if (c3.pa == pg23) { rem_c3[0] = c3.pb; rem_c3[1] = c3.pc; }
                                        else if (c3.pb == pg23) { rem_c3[0] = c3.pa; rem_c3[1] = c3.pc; }
                                        else if (c3.pc == pg23) { rem_c3[0] = c3.pa; rem_c3[1] = c3.pb; }
                                        else continue;
                                        bool o0 = adj_g6.has(rem_c3[0]) && adj_x22.has(rem_c3[1]);
                                        bool o1 = adj_g6.has(rem_c3[1]) && adj_x22.has(rem_c3[0]);
                                        if (!o0 && !o1) continue;
                                        if (require_distinct25 && (used_r04.has(rem_c3[0]) || used_r04.has(rem_c3[1]))) continue;
                                        if (o0) ws.c3_pairs.push_back({rem_c3[0], rem_c3[1]});
                                        if (o1) ws.c3_pairs.push_back({rem_c3[1], rem_c3[0]});
                                    }
                                    if (ws.c3_pairs.empty()) continue;

                                    ws.c2_pairs.clear();
                                    for (uint32_t ic2 = 0; ic2 < c2_n; ++ic2) {
                                        const Rem3& c2 = c2_valid[ic2];
                                        uint16_t rem_c2[2];
                                        if (c2.pa == pg22) { rem_c2[0] = c2.pb; rem_c2[1] = c2.pc; }
                                        else if (c2.pb == pg22) { rem_c2[0] = c2.pa; rem_c2[1] = c2.pc; }
                                        else if (c2.pc == pg22) { rem_c2[0] = c2.pa; rem_c2[1] = c2.pb; }
                                        else continue;
                                        bool o0 = adj_g6.has(rem_c2[0]) && adj_g18.has(rem_c2[1]);
                                        bool o1 = adj_g6.has(rem_c2[1]) && adj_g18.has(rem_c2[0]);
                                        if (!o0 && !o1) continue;
                                        if (require_distinct25 && (used_r04.has(rem_c2[0]) || used_r04.has(rem_c2[1]))) continue;
                                        if (o0) ws.c2_pairs.push_back({rem_c2[0], rem_c2[1]});
                                        if (o1) ws.c2_pairs.push_back({rem_c2[1], rem_c2[0]});
                                    }
                                    if (ws.c2_pairs.empty()) continue;

                                    int d1_base_s = g[4] + g[12] + g[20];
                                    int d1_base_q = g[4]*g[4] + g[12]*g[12] + g[20]*g[20];

                                    for (const auto& p1 : ws.c1_pairs) {
                                        g[11] = (int16_t)p1.pa - offset;
                                        g[16] = (int16_t)p1.pb - offset;
                                        const BS& adj_g11 = ws.adj_mask[p1.pa];
                                        BS used_c1 = used_r04;
                                        used_c1.set(p1.pa);
                                        used_c1.set(p1.pb);

                                        for (const auto& p3 : ws.c3_pairs) {
                                            if (!adj_g11.has(p3.pb)) continue;
                                            if (require_distinct25 && (used_c1.has(p3.pa) || used_c1.has(p3.pb))) continue;
                                            g[8]  = (int16_t)p3.pa - offset;
                                            g[13] = (int16_t)p3.pb - offset;

                                            int s1_d1 = d1_base_s + g[8] + g[16];
                                            int q_d1  = d1_base_q + g[8]*g[8] + g[16]*g[16];
                                            if (!allow_d1_free && s1_d1 != -r && q_d1 != K2) continue;

                                            BS used_c13 = used_c1;
                                            used_c13.set(p3.pa);
                                            used_c13.set(p3.pb);

                                            finish_middle(g, used_c13, ws.c2_pairs.data(), (uint32_t)ws.c2_pairs.size(), ws.c0_buf.data(), c0_n, s1_d1, q_d1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (require_distinct25) { r0_used[q0] = 0; r0_used[q1] = 0; r0_used[q2] = 0; r0_used[q3] = 0; }
        }
    }

    void process_p0_fallback(
        int16_t g[25], uint16_t p00, uint16_t p22, uint16_t pg6, uint16_t pg18, uint16_t pg24,
        const BS& used_d0, const BS& adj_x22, const BS& adj_g6, const BS& adj_g18, const BS& adj_g24,
        const std::vector<CandHot>& valid_r0, uint32_t& d0_stamp,
        const BS& r4_all_c1, const BS& r4_all_c2, const BS& r4_all_c3, uint16_t max_r4_c0
    ) {
        static constexpr int perm3_all[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };
        ++d0_stamp;
        ws.c4_arena.clear();
        ws.c1_arena.clear();
        ws.c2_arena.clear();
        ws.c3_arena.clear();
        ws.c1_w_arena.clear();
        ws.c2_w_arena.clear();
        ws.c3_w_arena.clear();
        std::vector<CandR4Hot> local_r4;
        BS c1_msk[4], c2_msk[4], c3_msk[4];
        bool c4_ok_arr[4];

        auto check_other2 = [&](uint16_t pu, uint16_t pw, const BS& adjA, const BS& adjB) -> bool {
            return (adjA.has(pu) && adjB.has(pw)) || (adjA.has(pw) && adjB.has(pu));
        };

        for (const auto& cr0 : valid_r0) {
            const uint16_t q0 = cr0.p[0], q1 = cr0.p[1], q2 = cr0.p[2], q3 = cr0.p[3];
            uint32_t mr0_1 = (uint32_t)adj_g6.has(q0)  | ((uint32_t)adj_g6.has(q1) << 1) | ((uint32_t)adj_g6.has(q2) << 2) | ((uint32_t)adj_g6.has(q3) << 3);
            uint32_t mr0_2 = (uint32_t)adj_x22.has(q0) | ((uint32_t)adj_x22.has(q1) << 1) | ((uint32_t)adj_x22.has(q2) << 2) | ((uint32_t)adj_x22.has(q3) << 3);
            uint32_t mr0_3 = (uint32_t)adj_g18.has(q0) | ((uint32_t)adj_g18.has(q1) << 1) | ((uint32_t)adj_g18.has(q2) << 2) | ((uint32_t)adj_g18.has(q3) << 3);
            uint32_t mr0_4 = 0;
            for (int k = 0; k < 4; ++k) {
                if (adj_g24.has(cr0.p[k]) && (require_distinct25 ? (cr0.p[k] < max_r4_c0) : (cr0.p[k] <= max_r4_c0))) mr0_4 |= (1u << k);
            }
            if (!mr0_1 || !mr0_2 || !mr0_3 || !mr0_4 || (mr0_1 | mr0_2 | mr0_3 | mr0_4) != 0xFu) continue;

            BS tr0_mask = BS::zero();
            tr0_mask.set(q0); tr0_mask.set(q1); tr0_mask.set(q2); tr0_mask.set(q3);
            BS used_r0 = used_d0 | tr0_mask;

            local_r4.clear();
            BS loc_r4_c1 = BS::zero(), loc_r4_c2 = BS::zero(), loc_r4_c3 = BS::zero();
            uint16_t loc_max_c0 = 0;
            bool has_loc_c0 = false;
            for (const auto& cr4 : ws.valid_r4) {
                if (require_distinct25 && (tr0_mask.has(cr4.p[0]) || tr0_mask.has(cr4.p[1]) || tr0_mask.has(cr4.p[2]) || tr0_mask.has(cr4.p[3]))) continue;
                local_r4.push_back(cr4);
                for (int k = 0; k < 4; ++k) {
                    if ((cr4.m0 & (1u << k)) && (!has_loc_c0 || cr4.p[k] > loc_max_c0)) { loc_max_c0 = cr4.p[k]; has_loc_c0 = true; }
                    if (cr4.m1 & (1u << k)) loc_r4_c1.set(cr4.p[k]);
                    if (cr4.m2 & (1u << k)) loc_r4_c2.set(cr4.p[k]);
                    if (cr4.m3 & (1u << k)) loc_r4_c3.set(cr4.p[k]);
                }
            }
            if (local_r4.empty() || !has_loc_c0) continue;

            uint32_t c4_bits = 0;
            for (int k = 0; k < 4; ++k) {
                bool ok4 = false;
                if (adj_g24.has(cr0.p[k]) && (require_distinct25 ? (cr0.p[k] < loc_max_c0) : (cr0.p[k] <= loc_max_c0))) {
                    uint32_t cnt;
                    const Rem3* ptr = get_pair_begin_p(cr0.p[k], pg24, cnt);
                    for (uint32_t q = 0; q < cnt; ++q) {
                        if (rem3_matches_3masks(ptr[q], adj_g6, adj_x22, adj_g18) && (!require_distinct25 || rem3_disjoint(ptr[q], used_r0))) { ok4 = true; break; }
                    }
                }
                c4_ok_arr[k] = ok4;
                if (ok4) c4_bits |= (1u << k);
            }
            if (!c4_bits) continue;

            uint32_t need_k1 = 0, need_k2 = 0, need_k3 = 0;
            bool any_assign = false;
            for (int i04 = 0; i04 < 4; ++i04) {
                if (!(c4_bits & (1u << i04))) continue;
                uint32_t rest = 0xFu ^ (1u << i04);
                uint32_t m1 = mr0_1 & rest, m2 = mr0_2 & rest, m3 = mr0_3 & rest;
                if (!m1 || !m2 || !m3 || (m1 | m2 | m3) != rest) continue;
                if (__builtin_popcount(m1 | m2) < 2 || __builtin_popcount(m1 | m3) < 2 || __builtin_popcount(m2 | m3) < 2) continue;
                any_assign = true;
                need_k1 |= m1; need_k2 |= m2; need_k3 |= m3;
            }
            if (!any_assign) continue;

            auto filter_col = [&](uint16_t pv, uint16_t pd, const BS& r4c, const BS& adjA, const BS& adjB, std::vector<Rem3>& dst, BS& out_m) {
                dst.clear(); out_m = BS::zero();
                uint32_t cnt; const Rem3* ptr = get_pair_begin_p(pv, pd, cnt);
                for (uint32_t q = 0; q < cnt; ++q) {
                    const Rem3& rm = ptr[q];
                    bool ha = r4c.has(rm.pa) && check_other2(rm.pb, rm.pc, adjA, adjB);
                    bool hb = r4c.has(rm.pb) && check_other2(rm.pa, rm.pc, adjA, adjB);
                    bool hc = r4c.has(rm.pc) && check_other2(rm.pa, rm.pb, adjA, adjB);
                    if ((!ha && !hb && !hc) || (require_distinct25 && !rem3_disjoint(rm, used_r0))) continue;
                    if (ha) out_m.set(rm.pa);
                    if (hb) out_m.set(rm.pb);
                    if (hc) out_m.set(rm.pc);
                    dst.push_back(rm);
                }
            };
            uint32_t c1_bits = 0, c2_bits = 0, c3_bits = 0;
            for (int k = 0; k < 4; ++k) {
                if (need_k1 & (1u << k)) { filter_col(cr0.p[k], pg6, loc_r4_c1, adj_x22, adj_g18, ws.c1_arr[k], c1_msk[k]); if (!ws.c1_arr[k].empty()) c1_bits |= (1u << k); } else ws.c1_arr[k].clear();
                if (need_k2 & (1u << k)) { filter_col(cr0.p[k], p22, loc_r4_c2, adj_g6, adj_g18, ws.c2_arr[k], c2_msk[k]); if (!ws.c2_arr[k].empty()) c2_bits |= (1u << k); } else ws.c2_arr[k].clear();
                if (need_k3 & (1u << k)) { filter_col(cr0.p[k], pg18, loc_r4_c3, adj_g6, adj_x22, ws.c3_arr[k], c3_msk[k]); if (!ws.c3_arr[k].empty()) c3_bits |= (1u << k); } else ws.c3_arr[k].clear();
            }
            if (!c1_bits || !c2_bits || !c3_bits) continue;

            for (int i04 = 0; i04 < 4; ++i04) {
                if (!c4_ok_arr[i04]) continue;
                uint16_t pg4 = cr0.p[i04];
                g[4] = (int16_t)pg4 - offset;
                int o_idx[3]; int oi = 0;
                for (int k = 0; k < 4; ++k) if (k != i04) o_idx[oi++] = k;
                for (int pr0 = 0; pr0 < 6; ++pr0) {
                    int k1 = o_idx[perm3_all[pr0][0]], k2 = o_idx[perm3_all[pr0][1]], k3 = o_idx[perm3_all[pr0][2]];
                    if (ws.c1_arr[k1].empty() || ws.c2_arr[k2].empty() || ws.c3_arr[k3].empty()) continue;
                    g[1] = (int16_t)cr0.p[k1] - offset; g[2] = (int16_t)cr0.p[k2] - offset; g[3] = (int16_t)cr0.p[k3] - offset;
                    ++nodes_r0;
                    const BS& c1_mask = c1_msk[k1], &c2_mask = c2_msk[k2], &c3_mask = c3_msk[k3];
                    const Rem3* c1_valid = ws.c1_arr[k1].data(); uint32_t c1_n = (uint32_t)ws.c1_arr[k1].size();
                    const Rem3* c2_valid = ws.c2_arr[k2].data(); uint32_t c2_n = (uint32_t)ws.c2_arr[k2].size();
                    const Rem3* c3_valid = ws.c3_arr[k3].data(); uint32_t c3_n = (uint32_t)ws.c3_arr[k3].size();

                    for (const auto& cr4 : local_r4) {
                        uint32_t m1 = (uint32_t)c1_mask.has(cr4.p[0]) | ((uint32_t)c1_mask.has(cr4.p[1]) << 1) | ((uint32_t)c1_mask.has(cr4.p[2]) << 2) | ((uint32_t)c1_mask.has(cr4.p[3]) << 3);
                        if (!m1) continue;
                        uint32_t m2 = (uint32_t)c2_mask.has(cr4.p[0]) | ((uint32_t)c2_mask.has(cr4.p[1]) << 1) | ((uint32_t)c2_mask.has(cr4.p[2]) << 2) | ((uint32_t)c2_mask.has(cr4.p[3]) << 3);
                        if (!m2) continue;
                        uint32_t m3 = (uint32_t)c3_mask.has(cr4.p[0]) | ((uint32_t)c3_mask.has(cr4.p[1]) << 1) | ((uint32_t)c3_mask.has(cr4.p[2]) << 2) | ((uint32_t)c3_mask.has(cr4.p[3]) << 3);
                        if (!m3 || (cr4.m0 | m1 | m2 | m3) != 0xFu) continue;
                        BS used_r04 = used_r0;
                        used_r04.set(cr4.p[0]); used_r04.set(cr4.p[1]); used_r04.set(cr4.p[2]); used_r04.set(cr4.p[3]);
                        for (int i40 = 0; i40 < 4; ++i40) {
                            if (!(cr4.m0 & (1u << i40))) continue;
                            uint16_t pg20 = cr4.p[i40];
                            if (require_distinct25 ? (pg20 <= pg4) : (pg20 < pg4)) continue;
                            g[20] = (int16_t)pg20 - offset;
                            uint16_t r4_other[3]; int idx_4 = 0; uint32_t om_map[3];
                            for (int k = 0; k < 4; ++k) if (k != i40) { r4_other[idx_4] = cr4.p[k]; om_map[idx_4] = (1u << k); ++idx_4; }
                            bool c0_loaded = false; uint32_t c0_n = 0;
                            for (int pr4 = 0; pr4 < 6; ++pr4) {
                                int p4_1 = perm3_all[pr4][0], p4_2 = perm3_all[pr4][1], p4_3 = perm3_all[pr4][2];
                                if (!(m1 & om_map[p4_1]) || !(m2 & om_map[p4_2]) || !(m3 & om_map[p4_3])) continue;
                                uint16_t pg21 = r4_other[p4_1], pg22 = r4_other[p4_2], pg23 = r4_other[p4_3];
                                g[21] = (int16_t)pg21 - offset; g[22] = (int16_t)pg22 - offset; g[23] = (int16_t)pg23 - offset;
                                if (!c0_loaded) {
                                    uint32_t c0_cnt; const Rem3* c0_ptr = get_pair_begin_p(p00, pg20, c0_cnt);
                                    c0_loaded = true; ws.c0_buf.clear();
                                    for (uint32_t q = 0; q < c0_cnt; ++q) {
                                        if (rem3_matches_3masks(c0_ptr[q], adj_x22, adj_g6, adj_g18) && (!require_distinct25 || rem3_disjoint(c0_ptr[q], used_r04))) ws.c0_buf.push_back(c0_ptr[q]);
                                    }
                                    c0_n = (uint32_t)ws.c0_buf.size();
                                    if (c0_n == 0) break;
                                }
                                if (c0_n == 0) break;
                                ++nodes_r4;
                                ws.c1_pairs.clear();
                                for (uint32_t ic1 = 0; ic1 < c1_n; ++ic1) {
                                    const Rem3& c1 = c1_valid[ic1]; uint16_t rr[2];
                                    if (c1.pa == pg21) { rr[0] = c1.pb; rr[1] = c1.pc; } else if (c1.pb == pg21) { rr[0] = c1.pa; rr[1] = c1.pc; } else if (c1.pc == pg21) { rr[0] = c1.pa; rr[1] = c1.pb; } else continue;
                                    bool o0 = adj_x22.has(rr[0]) && adj_g18.has(rr[1]), o1 = adj_x22.has(rr[1]) && adj_g18.has(rr[0]);
                                    if ((o0 || o1) && (!require_distinct25 || (!used_r04.has(rr[0]) && !used_r04.has(rr[1])))) { if (o0) ws.c1_pairs.push_back({rr[0], rr[1]}); if (o1) ws.c1_pairs.push_back({rr[1], rr[0]}); }
                                }
                                if (ws.c1_pairs.empty()) continue;
                                ws.c3_pairs.clear();
                                for (uint32_t ic3 = 0; ic3 < c3_n; ++ic3) {
                                    const Rem3& c3 = c3_valid[ic3]; uint16_t rr[2];
                                    if (c3.pa == pg23) { rr[0] = c3.pb; rr[1] = c3.pc; } else if (c3.pb == pg23) { rr[0] = c3.pa; rr[1] = c3.pc; } else if (c3.pc == pg23) { rr[0] = c3.pa; rr[1] = c3.pb; } else continue;
                                    bool o0 = adj_g6.has(rr[0]) && adj_x22.has(rr[1]), o1 = adj_g6.has(rr[1]) && adj_x22.has(rr[0]);
                                    if ((o0 || o1) && (!require_distinct25 || (!used_r04.has(rr[0]) && !used_r04.has(rr[1])))) { if (o0) ws.c3_pairs.push_back({rr[0], rr[1]}); if (o1) ws.c3_pairs.push_back({rr[1], rr[0]}); }
                                }
                                if (ws.c3_pairs.empty()) continue;
                                ws.c2_pairs.clear();
                                for (uint32_t ic2 = 0; ic2 < c2_n; ++ic2) {
                                    const Rem3& c2 = c2_valid[ic2]; uint16_t rr[2];
                                    if (c2.pa == pg22) { rr[0] = c2.pb; rr[1] = c2.pc; } else if (c2.pb == pg22) { rr[0] = c2.pa; rr[1] = c2.pc; } else if (c2.pc == pg22) { rr[0] = c2.pa; rr[1] = c2.pb; } else continue;
                                    bool o0 = adj_g6.has(rr[0]) && adj_g18.has(rr[1]), o1 = adj_g6.has(rr[1]) && adj_g18.has(rr[0]);
                                    if ((o0 || o1) && (!require_distinct25 || (!used_r04.has(rr[0]) && !used_r04.has(rr[1])))) { if (o0) ws.c2_pairs.push_back({rr[0], rr[1]}); if (o1) ws.c2_pairs.push_back({rr[1], rr[0]}); }
                                }
                                if (ws.c2_pairs.empty()) continue;
                                int d1_base_s = g[4] + g[12] + g[20], d1_base_q = g[4]*g[4] + g[12]*g[12] + g[20]*g[20];
                                for (const auto& p1 : ws.c1_pairs) {
                                    g[11] = (int16_t)p1.pa - offset; g[16] = (int16_t)p1.pb - offset;
                                    const BS& adj_g11 = ws.adj_mask[p1.pa];
                                    BS used_c1 = used_r04; used_c1.set(p1.pa); used_c1.set(p1.pb);
                                    for (const auto& p3 : ws.c3_pairs) {
                                        if (!adj_g11.has(p3.pb) || (require_distinct25 && (used_c1.has(p3.pa) || used_c1.has(p3.pb)))) continue;
                                        g[8] = (int16_t)p3.pa - offset; g[13] = (int16_t)p3.pb - offset;
                                        int s1_d1 = d1_base_s + g[8] + g[16], q_d1 = d1_base_q + g[8]*g[8] + g[16]*g[16];
                                        if (!allow_d1_free && s1_d1 != -r && q_d1 != K2) continue;
                                        BS used_c13 = used_c1; used_c13.set(p3.pa); used_c13.set(p3.pb);
                                        finish_middle(g, used_c13, ws.c2_pairs.data(), (uint32_t)ws.c2_pairs.size(), ws.c0_buf.data(), c0_n, s1_d1, q_d1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (void)r4_all_c1; (void)r4_all_c2; (void)r4_all_c3;
    }

    void solve() {
        if (ws.tuples.empty()) return;
        int16_t g[25]{};

        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};
        std::vector<CandHot> valid_r0;
        std::fill(ws.pv_c4_stamp.begin(), ws.pv_c4_stamp.begin() + range, 0);
        std::fill(ws.pv_c1_stamp.begin(), ws.pv_c1_stamp.begin() + range, 0);
        std::fill(ws.pv_c2_stamp.begin(), ws.pv_c2_stamp.begin() + range, 0);
        std::fill(ws.pv_c3_stamp.begin(), ws.pv_c3_stamp.begin() + range, 0);
        std::fill(ws.who_stamp.begin(), ws.who_stamp.begin() + range, 0);
        std::fill(ws.d0_used_st, ws.d0_used_st + range, 0);
        std::fill(ws.r0_used_st, ws.r0_used_st + range, 0);
        uint32_t d0_stamp = 0;

        int x22_lo = (r == 0) ? 0 : k_min;
        for (int x22 = x22_lo; x22 <= k_max; ++x22) {
            uint16_t p22 = (uint16_t)(x22 + offset);
            uint32_t d0_s = ws.by1_off[p22];
            uint32_t d0_e = ws.by1_off[p22 + 1];
            if (d0_s == d0_e) continue;

            g[12] = (int16_t)x22;
            const BS& adj_x22 = ws.adj_mask[p22];
            expand_adj1_avx2(adj_x22, ws.x22_adj_st, range);

            for (uint32_t id0 = d0_s; id0 < d0_e; ++id0) {
                const CandHot& t0 = ws.by1_flat[id0];
                BS used_d0 = BS::zero();
                used_d0.set(p22);
                uint16_t p_rem0[4];
                int16_t rem0[4];
                for (int k = 0; k < 4; ++k) {
                    p_rem0[k] = t0.p[k];
                    rem0[k] = (int16_t)t0.p[k] - offset;
                    used_d0.set(t0.p[k]);
                }
                int16_t x00 = rem0[0];
                g[0] = x00;
                uint16_t p00 = p_rem0[0];
                const BS& adj_x00 = ws.adj_mask[p00];

                uint32_t r0_s = ws.by1_off[p00];
                uint32_t r0_e = ws.by1_off[p00 + 1];
                if (r0_s == r0_e) continue;

                if (require_distinct25) {
                    ws.d0_used_st[p22] = 1;
                    ws.d0_used_st[p_rem0[0]] = 1;
                    ws.d0_used_st[p_rem0[1]] = 1;
                    ws.d0_used_st[p_rem0[2]] = 1;
                    ws.d0_used_st[p_rem0[3]] = 1;

                    ws.r0_used_st[p22] = 1;
                    ws.r0_used_st[p_rem0[0]] = 1;
                    ws.r0_used_st[p_rem0[1]] = 1;
                    ws.r0_used_st[p_rem0[2]] = 1;
                    ws.r0_used_st[p_rem0[3]] = 1;
                }

                valid_r0.clear();
                for (uint32_t ir0 = r0_s; ir0 < r0_e; ++ir0) {
                    const CandHot& tr0 = ws.by1_flat[ir0];
                    if (require_distinct25 &&
                        ((ws.d0_used_st[tr0.p[0]] | ws.d0_used_st[tr0.p[1]] |
                          ws.d0_used_st[tr0.p[2]] | ws.d0_used_st[tr0.p[3]]) != 0)) continue;
                    if ((ws.x22_adj_st[tr0.p[0]] | ws.x22_adj_st[tr0.p[1]] |
                         ws.x22_adj_st[tr0.p[2]] | ws.x22_adj_st[tr0.p[3]]) == 0) continue;
                    valid_r0.push_back(tr0);
                }
                if (valid_r0.empty()) {
                    if (require_distinct25) {
                        ws.d0_used_st[p22] = 0; ws.r0_used_st[p22] = 0;
                        for (int k = 0; k < 4; ++k) { ws.d0_used_st[p_rem0[k]] = 0; ws.r0_used_st[p_rem0[k]] = 0; }
                    }
                    continue;
                }

                for (int p0 = 0; p0 < 3; ++p0) {
                    g[6]  = rem0[perm3_lt[p0][0]];
                    g[18] = rem0[perm3_lt[p0][1]];
                    g[24] = rem0[perm3_lt[p0][2]];

                    uint16_t pg6  = (uint16_t)(g[6] + offset);
                    uint16_t pg18 = (uint16_t)(g[18] + offset);
                    uint16_t pg24 = (uint16_t)(g[24] + offset);

                    uint32_t r4_s = ws.by1_off[pg24];
                    uint32_t r4_e = ws.by1_off[pg24 + 1];
                    if (r4_s == r4_e) continue;

                    const BS& adj_g6  = ws.adj_mask[pg6];
                    const BS& adj_g18 = ws.adj_mask[pg18];
                    const BS& adj_g24 = ws.adj_mask[pg24];

                    expand_adj4_raw_avx2(adj_x00, adj_g6, adj_x22, adj_g18, ws.adj4_r4, range);
                    const uint8_t* a4_r4 = ws.adj4_r4;

                    ws.valid_r4.clear();
                    uint16_t max_r4_c0 = 0;
                    bool has_r4_c0 = false;
                    BS r4_all_c1 = BS::zero();
                    BS r4_all_c2 = BS::zero();
                    BS r4_all_c3 = BS::zero();

                    for (uint32_t ir4 = r4_s; ir4 < r4_e; ++ir4) {
                        const CandHot& tr4 = ws.by1_flat[ir4];
                        const uint16_t rp0 = tr4.p[0], rp1 = tr4.p[1], rp2 = tr4.p[2], rp3 = tr4.p[3];
                        uint32_t c0 = a4_r4[rp0], c1 = a4_r4[rp1], c2 = a4_r4[rp2], c3 = a4_r4[rp3];
                        if (!c0 || !c1 || !c2 || !c3 || ((c0 | c1 | c2 | c3) != 0xFu)) continue;
                        if (require_distinct25 &&
                            ((ws.d0_used_st[rp0] | ws.d0_used_st[rp1] | ws.d0_used_st[rp2] | ws.d0_used_st[rp3]) != 0)) continue;

                        uint8_t m0 = (uint8_t)((c0 & 1u) | ((c1 & 1u) << 1) | ((c2 & 1u) << 2) | ((c3 & 1u) << 3));
                        uint8_t m1 = (uint8_t)(((c0 >> 1) & 1u) | (((c1 >> 1) & 1u) << 1) | (((c2 >> 1) & 1u) << 2) | (((c3 >> 1) & 1u) << 3));
                        uint8_t m2 = (uint8_t)(((c0 >> 2) & 1u) | (((c1 >> 2) & 1u) << 1) | (((c2 >> 2) & 1u) << 2) | (((c3 >> 2) & 1u) << 3));
                        uint8_t m3 = (uint8_t)(((c0 >> 3) & 1u) | (((c1 >> 3) & 1u) << 1) | (((c2 >> 3) & 1u) << 2) | (((c3 >> 3) & 1u) << 3));

                        CandR4Hot cr4{{rp0, rp1, rp2, rp3}, m0, m1, m2, m3};
                        ws.valid_r4.push_back(cr4);
                        for (int k = 0; k < 4; ++k) {
                            uint16_t pv = cr4.p[k];
                            if ((m0 & (1u << k)) && (!has_r4_c0 || pv > max_r4_c0)) {
                                max_r4_c0 = pv;
                                has_r4_c0 = true;
                            }
                            if (m1 & (1u << k)) r4_all_c1.set(pv);
                            if (m2 & (1u << k)) r4_all_c2.set(pv);
                            if (m3 & (1u << k)) r4_all_c3.set(pv);
                        }
                    }
                    if (ws.valid_r4.empty()) continue;

                    size_t n_vr4 = ws.valid_r4.size();
                    if (n_vr4 <= 64) {
                        process_p0_bitparallel<1>(g, p00, p22, pg6, pg18, pg24, used_d0, adj_x22, adj_g6, adj_g18, adj_g24,
                                                  valid_r0, d0_stamp, r4_all_c1, r4_all_c2, r4_all_c3, max_r4_c0);
                    } else if (n_vr4 <= 128) {
                        process_p0_bitparallel<2>(g, p00, p22, pg6, pg18, pg24, used_d0, adj_x22, adj_g6, adj_g18, adj_g24,
                                                  valid_r0, d0_stamp, r4_all_c1, r4_all_c2, r4_all_c3, max_r4_c0);
                    } else if (n_vr4 <= 256) {
                        process_p0_bitparallel<4>(g, p00, p22, pg6, pg18, pg24, used_d0, adj_x22, adj_g6, adj_g18, adj_g24,
                                                  valid_r0, d0_stamp, r4_all_c1, r4_all_c2, r4_all_c3, max_r4_c0);
                    } else if (n_vr4 <= 512) {
                        process_p0_bitparallel<8>(g, p00, p22, pg6, pg18, pg24, used_d0, adj_x22, adj_g6, adj_g18, adj_g24,
                                                  valid_r0, d0_stamp, r4_all_c1, r4_all_c2, r4_all_c3, max_r4_c0);
                    } else if (n_vr4 <= 1024) {
                        process_p0_bitparallel<16>(g, p00, p22, pg6, pg18, pg24, used_d0, adj_x22, adj_g6, adj_g18, adj_g24,
                                                   valid_r0, d0_stamp, r4_all_c1, r4_all_c2, r4_all_c3, max_r4_c0);
                    } else {
                        process_p0_fallback(g, p00, p22, pg6, pg18, pg24, used_d0, adj_x22, adj_g6, adj_g18, adj_g24,
                                            valid_r0, d0_stamp, r4_all_c1, r4_all_c2, r4_all_c3, max_r4_c0);
                    }
                }

                if (require_distinct25) {
                    ws.d0_used_st[p22] = 0; ws.r0_used_st[p22] = 0;
                    for (int k = 0; k < 4; ++k) { ws.d0_used_st[p_rem0[k]] = 0; ws.r0_used_st[p_rem0[k]] = 0; }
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

template <int NWORDS>
static void run_one_k2(
    int r, const std::string& mode, int k2, const SqTable& sq, Workspace23<NWORDS>& ws,
    bool distinct25, bool allow_d1_free, std::vector<Tuple5>* pre_tuples,
    int& B_used, size_t& n_tuples, uint64_t& nr0, uint64_t& nr4,
    size_t& nt1, size_t& nt2, size_t& ne24, size_t& n22, std::vector<Hit23>& hits
) {
    Solver23Mod5V3<NWORDS> solver(r, k2, sq, ws, distinct25, allow_d1_free, pre_tuples);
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
    (void)mode;
}

int main(int argc, char** argv) {
    SqTable sq;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        sq.init(5000);
        Workspace23<4> ws256;
        Workspace23<8> ws512;
        Workspace23<12> ws768;

        Solver23Mod5V3<4> test10(0, 10, sq, ws256, false, false);
        test10.solve();
        Solver23Mod5V3<4> test30(0, 30, sq, ws256, false, false);
        test30.solve();
        Solver23Mod5V3<4> test34(0, 34, sq, ws256, false, false);
        test34.solve();
        Solver23Mod5V3<8> test34_512(0, 34, sq, ws512, false, false);
        test34_512.solve();
        Solver23Mod5V3<12> test34_768(0, 34, sq, ws768, false, false);
        test34_768.solve();

        Solver23Mod5V3<4> test_m1(1, 15, sq, ws256, false, false);
        test_m1.solve();
        Solver23Mod5V3<8> test_m1_512(1, 15, sq, ws512, false, false);
        test_m1_512.solve();
        Solver23Mod5V3<4> test_m2(2, 18, sq, ws256, false, false);
        test_m2.solve();
        Solver23Mod5V3<8> test_m2_512(2, 18, sq, ws512, false, false);
        test_m2_512.solve();

        // Verify batch tuple generation matches single tuple generation for r=0,1,2
        bool batch_ok = true;
        for (int rr = 0; rr <= 2 && batch_ok; ++rr) {
            int lo = (rr == 0) ? 10 : ((rr == 1) ? 15 : 18);
            int hi = lo + 400;
            std::vector<std::vector<Tuple5>> batch;
            generate_batch_tuples_any(rr, lo, hi, batch);
            for (int k2 = lo; k2 <= hi; k2 += 2) {
                std::vector<Tuple5> single;
                generate_tuples_single(rr, k2, sq, single);
                auto& bvec = batch[(k2 - lo) >> 1];
                std::sort(single.begin(), single.end(), [](const Tuple5& a, const Tuple5& b) {
                    return std::lexicographical_compare(a.v, a.v + 5, b.v, b.v + 5);
                });
                std::sort(bvec.begin(), bvec.end(), [](const Tuple5& a, const Tuple5& b) {
                    return std::lexicographical_compare(a.v, a.v + 5, b.v, b.v + 5);
                });
                if (single.size() != bvec.size()) { batch_ok = false; break; }
                for (size_t i = 0; i < single.size(); ++i) {
                    if (std::memcmp(single[i].v, bvec[i].v, sizeof(Tuple5)) != 0) { batch_ok = false; break; }
                }
            }
        }

        std::cout << "SELF_TEST all S2=10: t1=" << test10.seen_t1.size() << " t2=" << test10.seen_t2.size() << " e24=" << test10.seen_24.size() << "\n";
        std::cout << "SELF_TEST all S2=30: t1=" << test30.seen_t1.size() << " t2=" << test30.seen_t2.size() << " e24=" << test30.seen_24.size() << "\n";
        std::cout << "SELF_TEST all S2=34: t1=" << test34.seen_t1.size() << " t2=" << test34.seen_t2.size() << " e24=" << test34.seen_24.size() << "\n";
        std::cout << "SELF_TEST 1mod5 K2=15 (S2X=370): t1=" << test_m1.seen_t1.size() << " t2=" << test_m1.seen_t2.size() << " e24=" << test_m1.seen_24.size() << "\n";
        std::cout << "SELF_TEST 2mod5 K2=18 (S2X=430): t1=" << test_m2.seen_t1.size() << " t2=" << test_m2.seen_t2.size() << " e24=" << test_m2.seen_24.size() << "\n";
        std::cout << "SELF_TEST batch_tuple_parity=" << (batch_ok ? "OK" : "FAIL") << "\n";

        bool ok = batch_ok &&
                   (test10.seen_t1.size() == 29 && test10.seen_t2.size() == 10 && test10.seen_24.size() == 34 &&
                    test30.seen_t1.size() == 23 && test30.seen_t2.size() == 0  && test30.seen_24.size() == 60 &&
                    test34.seen_t1.size() == 36 && test34.seen_t2.size() == 16 && test34.seen_24.size() == 94 &&
                    test34_512.seen_t1.size() == 36 && test34_512.seen_t2.size() == 16 && test34_512.seen_24.size() == 94 &&
                    test34_768.seen_t1.size() == 36 && test34_768.seen_t2.size() == 16 && test34_768.seen_24.size() == 94 &&
                    test_m1.seen_t1.size() == 26 && test_m1.seen_t2.size() == 6 && test_m1.seen_24.size() == 60 &&
                    test_m1_512.seen_t1.size() == 26 && test_m1_512.seen_t2.size() == 6 && test_m1_512.seen_24.size() == 60 &&
                    test_m2.seen_t1.size() == 20 && test_m2.seen_t2.size() == 6 && test_m2.seen_24.size() == 60 &&
                    test_m2_512.seen_t1.size() == 20 && test_m2_512.seen_t2.size() == 6 && test_m2_512.seen_24.size() == 60);
        std::cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }

    bool allow_d1_free = false;
    std::string s2_list_path;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--allow-d1-free") allow_d1_free = true;
        else if (a == "--s2-list" && i + 1 < argc) s2_list_path = argv[++i];
        else pos.push_back(a);
    }

    if (pos.empty() || (s2_list_path.empty() && pos.size() < 3)) {
        std::cerr << "Usage: hunt_23_mod5_v3 <all|1mod5|2mod5> <s2_start> <s2_end> [out_jsonl] [print_every] [--allow-d1-free]\n";
        std::cerr << "   or: hunt_23_mod5_v3 <all|1mod5|2mod5> --s2-list <file> [out_jsonl] [print_every] [--allow-d1-free]\n";
        return 1;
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

    std::vector<int> k2_list;
    std::string out_jsonl;
    int print_every = 250;
    int64_t s2_lo_disp = 0, s2_hi_disp = 0;
    bool is_consecutive = false;

    if (!s2_list_path.empty()) {
        out_jsonl = (pos.size() >= 2) ? pos[1] : "";
        print_every = (pos.size() >= 3) ? std::atoi(pos[2].c_str()) : 1;
        std::ifstream fin(s2_list_path);
        if (!fin) {
            std::cerr << "Failed to open s2-list: " << s2_list_path << "\n";
            return 2;
        }
        int64_t val;
        while (fin >> val) {
            if (r == 0) {
                if (val % 2 != 0) continue;
                k2_list.push_back((int)val);
            } else {
                int expected_mod50 = (r == 1) ? 20 : 30;
                if (((val % 50) + 50) % 50 != expected_mod50) continue;
                k2_list.push_back((int)((val + 5 * r * r) / 25));
            }
        }
        if (k2_list.empty()) { std::cout << "EMPTY_LIST\n"; return 0; }
        s2_lo_disp = (r == 0) ? k2_list.front() : (25LL * k2_list.front() - 5LL * r * r);
        s2_hi_disp = (r == 0) ? k2_list.back()  : (25LL * k2_list.back()  - 5LL * r * r);
    } else {
        int64_t s2_start = std::atoll(pos[1].c_str());
        int64_t s2_end   = std::atoll(pos[2].c_str());
        out_jsonl = (pos.size() >= 4) ? pos[3] : "";
        print_every = (pos.size() >= 5) ? std::atoi(pos[4].c_str()) : 250;

        int k2_start, k2_end;
        if (r == 0) {
            if (s2_start % 2 != 0) ++s2_start;
            if (s2_end % 2 != 0) --s2_end;
            k2_start = (int)s2_start;
            k2_end   = (int)s2_end;
        } else {
            int expected_mod50 = (r == 1) ? 20 : 30;
            while (s2_start <= s2_end && ((s2_start % 50) + 50) % 50 != expected_mod50) ++s2_start;
            while (s2_end >= s2_start && ((s2_end % 50) + 50) % 50 != expected_mod50) --s2_end;
            k2_start = (int)((s2_start + 5 * r * r) / 25);
            k2_end   = (int)((s2_end   + 5 * r * r) / 25);
        }
        if (k2_start > k2_end) { std::cout << "EMPTY_RANGE\n"; return 0; }
        for (int k2 = k2_start; k2 <= k2_end; k2 += 2) k2_list.push_back(k2);
        is_consecutive = ((k2_end - k2_start) >= 20);
        s2_lo_disp = s2_start;
        s2_hi_disp = s2_end;
    }

    int max_k2 = *std::max_element(k2_list.begin(), k2_list.end());
    sq.init(2 * max_k2 + 200);

    std::ofstream fout;
    if (!out_jsonl.empty() && out_jsonl != "-") {
        fout.open(out_jsonl, std::ios::out | std::ios::trunc);
        if (!fout) {
            std::cerr << "Failed to open output file: " << out_jsonl << "\n";
            return 2;
        }
    }

    Workspace23<4> ws256;
    Workspace23<8> ws512;
    Workspace23<12> ws768;
    Workspace23<16> ws1024;

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t tot_nodes_r0 = 0, tot_nodes_r4 = 0;
    uint64_t tot_t1 = 0, tot_t2 = 0, tot_24 = 0, tot_22_d0 = 0;
    int tested = 0;

    static constexpr size_t BATCH_SPAN = 500;
    std::vector<std::vector<Tuple5>> batch_tuples;
    size_t batch_base_idx = 0;

    for (size_t idx = 0; idx < k2_list.size(); ++idx) {
        if (is_consecutive && (idx == 0 || idx - batch_base_idx >= batch_tuples.size())) {
            batch_base_idx = idx;
            size_t end_idx = std::min(k2_list.size() - 1, idx + BATCH_SPAN);
            generate_batch_tuples_any(r, k2_list[idx], k2_list[end_idx], batch_tuples);
        }

        int k2 = k2_list[idx];
        int64_t s2x = (r == 0) ? k2 : (25LL * k2 - 5LL * r * r);
        int k_min = 0, k_max = -1, B_est = 0;
        compute_k_bounds(r, k2, k_min, k_max, B_est);

        std::vector<Tuple5>* pre_ptr = is_consecutive ? &batch_tuples[idx - batch_base_idx] : nullptr;

        auto t0 = std::chrono::steady_clock::now();
        int B_used = 0;
        size_t n_tuples = 0;
        uint64_t nr0 = 0, nr4 = 0;
        size_t nt1 = 0, nt2 = 0, ne24 = 0, n22 = 0;
        std::vector<Hit23> hits;

        if (B_est <= 127) {
            run_one_k2<4>(r, mode, k2, sq, ws256, true, allow_d1_free, pre_ptr, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
        } else if (B_est <= 255) {
            run_one_k2<8>(r, mode, k2, sq, ws512, true, allow_d1_free, pre_ptr, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
        } else if (B_est <= 383) {
            run_one_k2<12>(r, mode, k2, sq, ws768, true, allow_d1_free, pre_ptr, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
        } else {
            run_one_k2<16>(r, mode, k2, sq, ws1024, true, allow_d1_free, pre_ptr, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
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

        if ((tested - 1) % print_every == 0 || idx + 1 == k2_list.size() || nt1 > 0 || nt2 > 0 || ne24 > 0) {
            std::cout << mode << " S2=" << s2x << " K2=" << k2 << " B=" << B_used
                      << " tuples=" << n_tuples
                      << " nr0=" << nr0 << " nr4=" << nr4
                      << " t1=" << nt1 << " t2=" << nt2 << " e24=" << ne24;
            if (allow_d1_free) std::cout << " d0_22=" << n22;
            std::cout << " dt=" << dt << "s" << std::endl;
        }
        if (nt1 > 0 || nt2 > 0 || ne24 > 0) {
            for (const auto& h : hits) {
                if (h.type >= 1) {
                    std::cout << "FOUND_HIT type=" << h.type << " mode=" << mode
                              << " S2=" << h.S2 << " err24=" << h.err24
                              << " grid=" << grid_json(h.grid) << std::endl;
                }
            }
        }
    }

    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "SUMMARY mode=" << mode << " S2=[" << s2_lo_disp << "," << s2_hi_disp << "]"
              << " tested=" << tested
              << " tot_nr0=" << tot_nodes_r0 << " tot_nr4=" << tot_nodes_r4
              << " tot_t1_orbits=" << tot_t1 << " tot_t2_orbits=" << tot_t2
              << " tot_24_orbits=" << tot_24;
    if (allow_d1_free) std::cout << " tot_22_d0_orbits=" << tot_22_d0;
    std::cout << " total_time=" << dt_all << "s" << std::endl;
    return 0;
}
