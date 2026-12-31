// Round 13 Track C: v13_w160 lossless exact single-threaded C++20 solver (v13 + NWORDS<=160 + sq.isqrt_pos + dump/load + x22-range)
// Lossless upgrades over v12 (1.073x faster on NWORDS=24 [519002, 520000] with exact parity):
//   - Branchless OK_LUT_T accumulation + BMI2 _pext_u32 4x4 bit transpose for ok_m16 in i1
//   - Hoisted __restrict__ ok_i1_ptr/ok_bits_ptr/ok_m16_ptr/cands_ptr in ik loop
//   - Hoisted __restrict__ workspace pointers in SolverS2 constructor
//   - Saved first valid Rem3 index r0_first_k[0..2] in r0c0 to avoid duplicate scan and dead !r0_any check in r0u
//   - Hoisted __restrict__ elem_st_ptr check_line_hit_fast lambda + paired L3 prefetch in i40
//
// for general (non-symmetric) 5x5 zero-sum bimagic squares.
// Lossless upgrades over v11 (~1.10x faster on NWORDS=24 [513002, 513600]):
//   - NWORDS=24 (Bitset1536, B <= 767, lossless up to S2 <= 737,284) dispatch for B > 639
//   - Expanded --self-test (NWORDS=8, 16, 20, 24) and --force-nwords 24 support
//   - Hoisted __restrict__ workspace pointers (cands, ok_*, elem_st, adj4, adj_mask, row_off,
//     pair_off, pair_data) in solve(), eliminating per-iteration vector/reference reloads in i1/ik
//   - Removed redundant elem_st bit-2 check in ik when require_distinct25=true (already killed in adj4)
//   - Early (!hit_6_o0 && !hit_o0_18) short-circuit in bmask before p_6_o1/p_o1_18 lookups
//   - Lazy-zero r0_union + early (!r0_any) skip in i04 when all r0 tuples are invalidated by d1
// Lossless upgrades over v10 (1.0382x faster on NWORDS=20 [399002, 400000]):
//   - Early c0-disjointness filter in adj4 (zeroing adj4[c0.p[0..3]] when require_distinct25=true,
//     rejecting ~19.2% of OK_LUT_T survivors directly in the i1 filter)
//   - Lazy r0_union pre-filter + lazy get_pair_begin_p + lazy 4x160B BS line-mask construction
//     in skel (skipping p_o1_18 lookup and 640B BS zeroing/build whenever r0_n==0 is guaranteed)
//   - Lazy zero-copy r0c0/r4c4 validation (eliminating r0_stack[3][256], r4_stack[4][256],
//     r0_heap, r4_heap copies until post-mask survival; 99.9%+ r4 copies eliminated)
//   - Consteval 1 KiB K24_USABLE_LUT[1024] replacing nested i04/i40 bitmask loop
//   - Early mask-exhaustion break in r4c4 j=0..3 loop + invariant row_off[px00] in r0c0
//   - Dead n_==0 check removal and direct get_pair_begin_p in skel + branch-free build_line_mask
//   - Tighter chunk_lo = cands[start_i1].p[0] >> 5 and _mm256_min_epu8 in expand_adj1_avx2
//   - Pre-offset unrolled 10-pair constructor indexing
//   - Expanded --self-test (NWORDS=8, 16, 20) and --force-nwords CLI for cross-width parity
// Adaptive BitsetN<NWORDS>:
//   NWORDS=8  (512-bit,  B <= 255, S2 <=  81,924)
//   NWORDS=10 (640-bit,  B <= 319, S2 <= 127,204)
//   NWORDS=12 (768-bit,  B <= 383, S2 <= 184,324)
//   NWORDS=16 (1024-bit, B <= 511, S2 <= 327,684)
//   NWORDS=20 (1280-bit, B <= 639, S2 <= 512,004)
//   NWORDS=24 (1536-bit, B <= 767, S2 <= 737,284)
// Lossless upgrades over v7:
//   - AVX2 bit-to-byte expansion of c0's 4 adjacency masks into 8-bit adj4[range] with
//     precomputed 0x70 k24-compatibility bits (VPSHUFB), turning the inner i1 loop into
//     4 byte loads + 3 ANDs + single branchless test against 0x70, plus consteval OK_LUT_T[65536]
//   - Unified byte state elem_st[range] (bit 0 = adj_x22 via AVX2 expand_adj1, bit 1 = used_d01),
//     replacing 3-bit-shift rem3_has_adj + rem3_disjoint and eliminating cand_masks & used_d01 bitsets
//     prior to ++nodes
//   - Persistent Workspace<NWORDS> with flat CSR by1 and uint16_t pair counts (zero per-S2 heap churn)
//   - Zero-rescan reuse of filtered r0_ptrs[1..2] for c0 and r4_ptrs[j] for c4 when need_r4=true
//   - Pre-filter usable_i04/usable_i40 against m_in before c4/r4 pair scans when popcount(m_k) >= 3
//   - Lazy-zero out_mask in build_line_mask
//   - Banded --s2-list <file> [start_idx] [count] [print_every] mode for sparse high-density hunts

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <immintrin.h>
#include <iostream>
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
    inline int popcount() const {
        int c = 0;
        for (int i = 0; i < NWORDS; ++i) c += __builtin_popcountll(w[i]);
        return c;
    }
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

// Stores element indices shifted by +offset in [0, 2*B]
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

struct SqTable {
    int max_val = 0;
    uint64_t qr64_mask = 0;
    uint64_t qr63_mask = 0;
    uint64_t qr55_mask = 0;
    std::vector<uint64_t> bits;
    std::vector<int16_t> root_tbl;

    void init(int m) {
        max_val = m;
        qr64_mask = 0;
        qr63_mask = 0;
        qr55_mask = 0;
        for (int r = 0; r < 64; ++r) qr64_mask |= (uint64_t(1) << ((r * r) & 63));
        for (int r = 0; r < 63; ++r) qr63_mask |= (uint64_t(1) << ((r * r) % 63));
        for (int r = 0; r < 55; ++r) qr55_mask |= (uint64_t(1) << ((r * r) % 55));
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
        if (!((qr63_mask >> ((uint32_t)x % 63u)) & 1ULL)) return -1;
        if (!((qr55_mask >> ((uint32_t)x % 55u)) & 1ULL)) return -1;
        if (!((bits[x >> 6] >> (x & 63)) & 1ULL)) return -1;
        return root_tbl[x];
    }
};

static inline int compute_B(int s2) {
    double max_m2 = 0.8 * (s2 - 5);
    return max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
}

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

// Generate tuples only for selected even S2 values in [s2_lo, s2_hi] (sorted ascending)
static void generate_selected_tuples(
    const std::vector<int>& s2_sub,
    const SqTable& sq,
    std::vector<std::vector<Tuple5>>& out_tuples,
    int a0_range_lo = 1,
    int a0_range_hi = -1
) {
    out_tuples.assign(s2_sub.size(), {});
    if (s2_sub.empty()) return;
    int s2_lo = s2_sub.front();
    int s2_hi = s2_sub.back();
    int span = (s2_hi - s2_lo) / 2 + 1;
    std::vector<int32_t> s2_to_idx(span, -1);
    std::vector<int> B_tbl(s2_sub.size());
    std::vector<int> two_s2(s2_sub.size());
    for (size_t i = 0; i < s2_sub.size(); ++i) {
        s2_to_idx[(s2_sub[i] - s2_lo) >> 1] = (int32_t)i;
        B_tbl[i] = compute_B(s2_sub[i]);
        two_s2[i] = 2 * s2_sub[i];
    }
    int B_max = B_tbl.back();
    int n_sub = (int)s2_sub.size();

    if (n_sub <= 32) {
        int a0_lo = (a0_range_lo <= a0_range_hi) ? std::max(-B_max, a0_range_lo) : -B_max;
        int a0_hi = (a0_range_lo <= a0_range_hi) ? std::min(-2, a0_range_hi) : -2;
        for (int a0 = a0_lo; a0 <= a0_hi; ++a0) {
            int64_t q0 = (int64_t)a0 * a0;
            int64_t rem1 = (int64_t)s2_hi - q0;
            int64_t d1_arg = 12LL * rem1 - 3LL * q0;
            if (d1_arg < 0) continue;
            double s1_rad = std::sqrt((double)d1_arg);
            int a1_lo = std::max(a0 + 1, (int)std::floor((-a0 - s1_rad) / 4.0) - 1);
            int a1_max = std::min({B_max - 3, floor_div(-a0 - 6, 4), (int)std::ceil((-a0 + s1_rad) / 4.0) + 1});
            for (int a1 = a1_lo; a1 <= a1_max; ++a1) {
                int64_t q1 = q0 + (int64_t)a1 * a1;
                if (q1 >= s2_hi) {
                    if (a1 >= 0) break;
                    continue;
                }
                int s2_sum = a0 + a1;
                int64_t rem2 = (int64_t)s2_hi - q1;
                int64_t d2_arg = 6LL * rem2 - 2LL * s2_sum * s2_sum;
                if (d2_arg <= 0) continue;
                double s2_rad = std::sqrt((double)d2_arg);
                int a2_min = std::max({a1 + 1, -(s2_sum + 2 * B_max - 1), (int)std::floor((-s2_sum - s2_rad) / 3.0) - 1});
                int a2_max = std::min({B_max - 2, floor_div(-(s2_sum + 3), 3), (int)std::ceil((-s2_sum + s2_rad) / 3.0) + 1});
                for (int a2 = a2_min; a2 <= a2_max; ++a2) {
                    int s3 = s2_sum + a2;
                    int d_cap = std::min(-s3 - 2 * a2 - 2, 2 * B_max + s3);
                    if (d_cap <= 0) continue;
                    int q3 = (int)q1 + a2 * a2;
                    int base_q = 2 * q3 + s3 * s3;
                    int64_t d_cap_sq = (int64_t)d_cap * d_cap;
                    if ((int64_t)two_s2[0] - base_q > d_cap_sq) continue;
                    int req_mod = (s3 & 1) ? 1 : 0;
                    int req_mask = (s3 & 1) ? 7 : 3;
                    for (int i = n_sub - 1; i >= 0; --i) {
                        int disc = two_s2[i] - base_q;
                        if (disc <= 0) break;
                        if ((int64_t)disc > d_cap_sq) continue;
                        if ((disc & req_mask) != req_mod) continue;
                        int d = sq.isqrt_pos(disc);
                        if (d <= 0) continue;
                        if ((((-s3) ^ d) & 1) != 0) continue;
                        int a3 = (-s3 - d) / 2;
                        if (a3 <= a2) continue;
                        int a4 = (-s3 + d) / 2;
                        int Bi = B_tbl[i];
                        if (a0 >= -Bi && a4 <= Bi) {
                            out_tuples[i].push_back({{(int16_t)a0, (int16_t)a1, (int16_t)a2, (int16_t)a3, (int16_t)a4}});
                        }
                    }
                }
            }
        }
        return;
    }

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
                    int32_t idx = s2_to_idx[(s2 - s2_lo) >> 1];
                    if (idx >= 0) {
                        int Bi = B_tbl[idx];
                        if (a0 >= -Bi && a4 <= Bi) {
                            out_tuples[idx].push_back({{(int16_t)a0, (int16_t)a1, (int16_t)a2, (int16_t)a3, (int16_t)a4}});
                        }
                    }
                }
            }
        }
    }
}


template <int NWORDS>
struct Workspace {
    using BS = BitsetN<NWORDS>;
    struct CandHot {
        uint16_t p[4];
    };

    std::vector<uint32_t> by1_cnt, by1_off, by1_data, bpos;
    std::vector<int32_t> row_off;
    std::vector<uint16_t> counts;
    std::vector<uint32_t> pair_off, write_pos;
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
struct SolverS2 {
    using BS = BitsetN<NWORDS>;
    using WS = Workspace<NWORDS>;
    using CandHot = typename WS::CandHot;

    int S2;
    int B;
    int offset;
    int range;
    bool require_distinct25;
    int x22_lo = 0;
    int x22_hi = -1;
    const SqTable& sq;
    WS& ws;
    std::vector<Tuple5> tuples;

    uint64_t nodes = 0;
    uint64_t skels_checked = 0;
    uint64_t solutions = 0;
    std::array<int16_t, 25> first_sol{};
    std::ofstream* surv_log = nullptr;
    struct SurvTrace {
        int best_match = 4;
        int best_dist = 9;
        int implied_match = 4;
        int implied_dist = 9;
        const char* stage = "X_SKEL";
        std::array<int16_t, 25> best_grid{};
    };
    static inline int count_distinct_arr(const int16_t* g, int n) {
        int16_t tmp[25];
        for (int i = 0; i < n; ++i) tmp[i] = g[i];
        std::sort(tmp, tmp + n);
        int d = (n > 0) ? 1 : 0;
        for (int i = 1; i < n; ++i) if (tmp[i] != tmp[i - 1]) ++d;
        return d;
    }
    inline void eval_full_grid_24(const int16_t g[25], int& out_match, int& out_dist) const {
        int m = 0;
        for (int r = 0; r < 5; ++r) {
            int s1 = 0, s2 = 0;
            for (int c = 0; c < 5; ++c) { int v = g[5 * r + c]; s1 += v; s2 += v * v; }
            if (s1 == 0) ++m;
            if (s2 == S2) ++m;
        }
        for (int c = 0; c < 5; ++c) {
            int s1 = 0, s2 = 0;
            for (int r = 0; r < 5; ++r) { int v = g[5 * r + c]; s1 += v; s2 += v * v; }
            if (s1 == 0) ++m;
            if (s2 == S2) ++m;
        }
        int d0s1 = 0, d0s2 = 0, d1s1 = 0, d1s2 = 0;
        for (int i = 0; i < 5; ++i) {
            int v0 = g[5 * i + i], v1 = g[5 * i + (4 - i)];
            d0s1 += v0; d0s2 += v0 * v0;
            d1s1 += v1; d1s2 += v1 * v1;
        }
        if (d0s1 == 0) ++m;
        if (d0s2 == S2) ++m;
        if (d1s1 == 0) ++m;
        if (d1s2 == S2) ++m;
        out_match = m;
        out_dist = count_distinct_arr(g, 25);
    }
    inline void record_surv(SurvTrace& tr, int match, int dist, const char* st, const int16_t g[25], int imp_m = -1, int imp_d = -1) const {
        if (imp_m < 0) imp_m = match;
        if (imp_d < 0) imp_d = dist;
        if (match > tr.best_match || (match == tr.best_match && dist > tr.best_dist) ||
            (match == tr.best_match && dist == tr.best_dist && imp_m > tr.implied_match)) {
            tr.best_match = match;
            tr.best_dist = dist;
            tr.implied_match = imp_m;
            tr.implied_dist = imp_d;
            tr.stage = st;
            for (int i = 0; i < 25; ++i) tr.best_grid[i] = g[i];
        }
    }
    inline void flush_surv(const SurvTrace& tr, uint64_t node_id) const {
        if (!surv_log) return;
        *surv_log << "{\"s2\":" << S2 << ",\"b\":" << B << ",\"node\":" << node_id
                  << ",\"match\":" << tr.best_match << ",\"dist\":" << tr.best_dist
                  << ",\"implied_match\":" << tr.implied_match << ",\"implied_dist\":" << tr.implied_dist
                  << ",\"stage\":\"" << tr.stage << "\"";
        if (tr.best_match >= 22 || tr.best_dist >= 20 || tr.implied_match >= 22) {
            *surv_log << ",\"grid\":[";
            for (int i = 0; i < 25; ++i) {
                if (i) *surv_log << ',';
                *surv_log << (int)tr.best_grid[i];
            }
            *surv_log << "]";
        }
        *surv_log << "}\n";
    }
    __attribute__((noinline)) void check_middle_and_finish_logged(
        int16_t g[25], const BS& used_r04,
        const BS& r1_mask, const BS& r3_mask, const BS& c0_mask,
        const Rem3* c0_ptr, uint32_t c0_cnt, SurvTrace& tr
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
                uint16_t px7 = rem_c2[sw_c2];
                uint16_t px17 = rem_c2[1 - sw_c2];
                if (!r1_mask.has(px7) || !r3_mask.has(px17)) continue;
                g[7] = (int16_t)px7 - offset;
                g[17] = (int16_t)px17 - offset;
                record_surv(tr, 14, 19, "C2", g);
                BS used_c2 = used_r04;
                used_c2.set(px7);
                used_c2.set(px17);
                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    uint16_t rem_r2[2];
                    if (r2.pa == p_g13) { rem_r2[0] = r2.pb; rem_r2[1] = r2.pc; }
                    else if (r2.pb == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pc; }
                    else if (r2.pc == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pb; }
                    else continue;
                    if (require_distinct25 && (used_c2.has(rem_r2[0]) || used_c2.has(rem_r2[1]))) continue;
                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        uint16_t px10 = rem_r2[sw_r2];
                        uint16_t px14 = rem_r2[1 - sw_r2];
                        if (!c0_mask.has(px10)) continue;
                        g[10] = (int16_t)px10 - offset;
                        g[14] = (int16_t)px14 - offset;
                        record_surv(tr, 16, 21, "R2", g);
                        BS used_r2 = used_c2;
                        used_r2.set(px10);
                        used_r2.set(px14);
                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            uint16_t rem_c0[2];
                            if (c0.pa == px10) { rem_c0[0] = c0.pb; rem_c0[1] = c0.pc; }
                            else if (c0.pb == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pc; }
                            else if (c0.pc == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pb; }
                            else continue;
                            if (require_distinct25 && (used_r2.has(rem_c0[0]) || used_r2.has(rem_c0[1]))) continue;
                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                uint16_t px5 = rem_c0[sw_c0];
                                uint16_t px15 = rem_c0[1 - sw_c0];
                                if (!r1_mask.has(px5) || !r3_mask.has(px15)) continue;
                                int16_t x5 = (int16_t)px5 - offset;
                                int16_t x15 = (int16_t)px15 - offset;
                                g[5] = x5;
                                g[15] = x15;
                                { int16_t tg[25]; for (int q=0;q<25;++q) tg[q]=g[q]; tg[9]=(int16_t)(-(x5+g[6]+g[7]+g[8])); tg[19]=(int16_t)(-(x15+g[16]+g[17]+g[18])); int im,id; eval_full_grid_24(tg,im,id); record_surv(tr,18,23,"C0",tg,im,id); }
                                int x9 = -(x5 + g[6] + g[7] + g[8]);
                                if (!in_box(x9)) continue;
                                if (x5*x5 + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x9*x9 != S2) continue;
                                if (x9 == x5 || x9 == g[6] || x9 == g[7] || x9 == g[8]) continue;
                                if (require_distinct25 && (x9 == x15 || used_r2.has(x9 + offset))) continue;
                                g[9] = (int16_t)x9;
                                { int16_t tg[25]; for (int q=0;q<25;++q) tg[q]=g[q]; tg[19]=(int16_t)(-(x15+g[16]+g[17]+g[18])); int im,id; eval_full_grid_24(tg,im,id); record_surv(tr,20,24,"R1",tg,im,id); }
                                int x19 = -(x15 + g[16] + g[17] + g[18]);
                                if (!in_box(x19)) continue;
                                if (x15*x15 + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x19*x19 != S2) continue;
                                if (x19 == x15 || x19 == g[16] || x19 == g[17] || x19 == g[18]) continue;
                                if (require_distinct25 && (x19 == x9 || x19 == x5 || used_r2.has(x19 + offset))) continue;
                                g[19] = (int16_t)x19;
                                int c4_s1 = (g[4] + x9 + g[14] + x19 + g[24] == 0) ? 1 : 0;
                                int c4_s2 = (g[4]*g[4] + x9*x9 + g[14]*g[14] + x19*x19 + g[24]*g[24] == S2) ? 1 : 0;
                                record_surv(tr, 22 + c4_s1 + c4_s2, 25, "C4_FINAL", g);
                                if (!c4_s1 || !c4_s2) continue;
                                if (solutions == 0) { for (int q = 0; q < 25; ++q) first_sol[q] = g[q]; }
                                ++solutions;
                            }
                        }
                    }
                }
            }
        }
    }
    __attribute__((noinline)) void finish_from_r0_r4_logged(
        int16_t g[25], const BS& used_r04,
        int16_t cand11,
        const BS& adj_x22,
        const BS& r1_mask, const BS& r3_mask, const BS& c0_mask,
        const Rem3* c0_ptr, uint32_t c0_cnt, SurvTrace& tr
    ) {
        g[11] = cand11;
        record_surv(tr, 10, 16, "R0_R4", g);
        int x23 = -(g[3] + g[8] + g[18] + g[23]);
        if (!in_box(x23)) return;
        int px23 = x23 + offset;
        if (!adj_x22.has(px23)) return;
        if (!ws.adj_mask[cand11 + offset].has(px23)) return;
        if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) return;
        if (x23 == g[3] || x23 == g[8] || x23 == g[18] || x23 == g[23]) return;
        if (x23 == g[11] || x23 == g[12]) return;
        if (require_distinct25 && used_r04.has(px23)) return;
        g[13] = (int16_t)x23;
        record_surv(tr, 12, 17, "C3", g);
        BS used_all = used_r04;
        used_all.set(px23);
        check_middle_and_finish_logged(g, used_all, r1_mask, r3_mask, c0_mask, c0_ptr, c0_cnt, tr);
    }


    inline bool in_box(int x) const { return x >= -B && x <= B; }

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

    SolverS2(int s2, const SqTable& sq_ref, WS& ws_ref, std::vector<Tuple5>&& pre_tuples, bool distinct25 = true, std::ofstream* surv_ofs = nullptr, int xlo = 0, int xhi = -1)
        : S2(s2), require_distinct25(distinct25), x22_lo(xlo), x22_hi(xhi), sq(sq_ref), ws(ws_ref), tuples(std::move(pre_tuples)), surv_log(surv_ofs) {
        B = compute_B(S2);
        int max_b = NWORDS * 32 - 1;
        if (B > max_b) {
            std::cerr << "Error: B=" << B << " exceeds Bitset" << (NWORDS * 64)
                      << " capacity (" << max_b << ")." << std::endl;
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;

        if ((int)ws.by1_cnt.size() < range) ws.by1_cnt.assign(range, 0);
        ws.by1_off.resize(range + 1);
        ws.adj_mask.assign(range, BS::zero());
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
        const int n_tuples = (int)tuples.size();
        const Tuple5* __restrict__ tup_p = tuples.data();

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
        ws.by1_data.resize(by1_off_p[range]);
        uint32_t* __restrict__ by1_data_p = ws.by1_data.data();
        for (int tid = 0; tid < n_tuples; ++tid) {
            const auto& t = tup_p[tid];
            for (int i = 0; i < 5; ++i) {
                int p = t.v[i] + offset;
                by1_data_p[by1_off_p[p] + (--by1_cnt_p[p])] = (uint32_t)tid;
            }
        }

        ws.pair_off.resize(num_pairs + 1);
        uint32_t* __restrict__ pair_off_p = ws.pair_off.data();
        pair_off_p[0] = 0;
        for (int i = 0; i < num_pairs; ++i) pair_off_p[i + 1] = pair_off_p[i] + counts_p[i];
        ws.pair_data.resize(pair_off_p[num_pairs]);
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

    inline bool rem3_ok_dist(const Rem3& r) const {
        return ((ws.elem_st[r.pa] | ws.elem_st[r.pb] | ws.elem_st[r.pc]) & 3u) == 1u;
    }

    inline bool rem3_ok_nodist(const Rem3& r) const {
        return ((ws.elem_st[r.pa] | ws.elem_st[r.pb] | ws.elem_st[r.pc]) & 1u) != 0u;
    }

    inline void mark_rem3(BS& used, const Rem3& r) const {
        used.set(r.pa);
        used.set(r.pb);
        used.set(r.pc);
    }

    inline bool rem3_matches_3masks_dist(const Rem3& r, const BS& m1, const BS& m2) const {
        uint8_t sa = ws.elem_st[r.pa], sb = ws.elem_st[r.pb], sc = ws.elem_st[r.pc];
        if (((sa | sb | sc) & 3u) != 1u) return false;
        uint32_t f3 = (uint32_t)(sa & 1u) | ((uint32_t)(sb & 1u) << 1) | ((uint32_t)(sc & 1u) << 2);
        uint32_t f1 = (uint32_t)m1.has(r.pa) | ((uint32_t)m1.has(r.pb) << 1) | ((uint32_t)m1.has(r.pc) << 2);
        if (!f1) return false;
        uint32_t f2 = (uint32_t)m2.has(r.pa) | ((uint32_t)m2.has(r.pb) << 1) | ((uint32_t)m2.has(r.pc) << 2);
        if (!f2) return false;
        return MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3] != 0;
    }

    inline bool rem3_matches_3masks(const Rem3& r, const BS& m1, const BS& m2) const {
        uint32_t f3 = (uint32_t)(ws.elem_st[r.pa] & 1u)
                    | ((uint32_t)(ws.elem_st[r.pb] & 1u) << 1)
                    | ((uint32_t)(ws.elem_st[r.pc] & 1u) << 2);
        if (!f3) return false;
        uint32_t f1 = (uint32_t)m1.has(r.pa) | ((uint32_t)m1.has(r.pb) << 1) | ((uint32_t)m1.has(r.pc) << 2);
        if (!f1) return false;
        uint32_t f2 = (uint32_t)m2.has(r.pa) | ((uint32_t)m2.has(r.pb) << 1) | ((uint32_t)m2.has(r.pc) << 2);
        if (!f2) return false;
        return MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3] != 0;
    }

    inline bool check_line_hit(const Rem3* ptr, uint32_t cnt, const BS& r0_union, bool& out_hit) const {
        bool any_ok = false;
        if (require_distinct25) {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& r = ptr[k];
                if (rem3_ok_dist(r)) {
                    any_ok = true;
                    if (r0_union.has(r.pa) || r0_union.has(r.pb) || r0_union.has(r.pc)) {
                        out_hit = true;
                        return true;
                    }
                }
            }
        } else {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& r = ptr[k];
                if (rem3_ok_nodist(r)) {
                    any_ok = true;
                    if (r0_union.has(r.pa) || r0_union.has(r.pb) || r0_union.has(r.pc)) {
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
                const Rem3& r = ptr[k];
                if (rem3_ok_dist(r)) {
                    out_mask.set(r.pa); out_mask.set(r.pb); out_mask.set(r.pc);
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
                const Rem3& r = ptr[k];
                if (rem3_ok_nodist(r)) {
                    out_mask.set(r.pa); out_mask.set(r.pb); out_mask.set(r.pc);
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
                uint16_t px7 = rem_c2[sw_c2];
                uint16_t px17 = rem_c2[1 - sw_c2];
                if (!r1_mask.has(px7) || !r3_mask.has(px17)) continue;

                g[7] = (int16_t)px7 - offset;
                g[17] = (int16_t)px17 - offset;
                BS used_c2 = used_r04;
                used_c2.set(px7);
                used_c2.set(px17);

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    uint16_t rem_r2[2];
                    if (r2.pa == p_g13) { rem_r2[0] = r2.pb; rem_r2[1] = r2.pc; }
                    else if (r2.pb == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pc; }
                    else if (r2.pc == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pb; }
                    else continue;

                    if (require_distinct25 && (used_c2.has(rem_r2[0]) || used_c2.has(rem_r2[1]))) continue;

                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        uint16_t px10 = rem_r2[sw_r2];
                        uint16_t px14 = rem_r2[1 - sw_r2];
                        if (!c0_mask.has(px10)) continue;

                        g[10] = (int16_t)px10 - offset;
                        g[14] = (int16_t)px14 - offset;
                        BS used_r2 = used_c2;
                        used_r2.set(px10);
                        used_r2.set(px14);

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            uint16_t rem_c0[2];
                            if (c0.pa == px10) { rem_c0[0] = c0.pb; rem_c0[1] = c0.pc; }
                            else if (c0.pb == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pc; }
                            else if (c0.pc == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pb; }
                            else continue;

                            if (require_distinct25 && (used_r2.has(rem_c0[0]) || used_r2.has(rem_c0[1]))) continue;

                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                uint16_t px5 = rem_c0[sw_c0];
                                uint16_t px15 = rem_c0[1 - sw_c0];
                                if (!r1_mask.has(px5) || !r3_mask.has(px15)) continue;

                                int16_t x5 = (int16_t)px5 - offset;
                                int16_t x15 = (int16_t)px15 - offset;
                                g[5] = x5;
                                g[15] = x15;

                                int x9 = -(x5 + g[6] + g[7] + g[8]);
                                if (!in_box(x9)) continue;
                                if (x5*x5 + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x9*x9 != S2) continue;
                                if (x9 == x5 || x9 == g[6] || x9 == g[7] || x9 == g[8]) continue;
                                if (require_distinct25 && (x9 == x15 || used_r2.has(x9 + offset))) continue;
                                g[9] = (int16_t)x9;

                                int x19 = -(x15 + g[16] + g[17] + g[18]);
                                if (!in_box(x19)) continue;
                                if (x15*x15 + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x19*x19 != S2) continue;
                                if (x19 == x15 || x19 == g[16] || x19 == g[17] || x19 == g[18]) continue;
                                if (require_distinct25 && (x19 == x9 || x19 == x5 || used_r2.has(x19 + offset))) continue;
                                g[19] = (int16_t)x19;

                                if (g[4] + x9 + g[14] + x19 + g[24] != 0) continue;
                                if (g[4]*g[4] + x9*x9 + g[14]*g[14] + x19*x19 + g[24]*g[24] != S2) continue;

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
        int px23 = x23 + offset;
        if (!adj_x22.has(px23)) return;
        if (!ws.adj_mask[cand11 + offset].has(px23)) return;
        if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) return;
        if (x23 == g[3] || x23 == g[8] || x23 == g[18] || x23 == g[23]) return;
        if (x23 == g[11] || x23 == g[12]) return;
        if (require_distinct25 && used_r04.has(px23)) return;

        g[13] = (int16_t)x23;
        BS used_all = used_r04;
        used_all.set(px23);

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
        // For col in 0..15:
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
        if (tuples.empty()) return;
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
        auto rem3_dist_fast = [&](const Rem3& r) -> bool {
            return ((elem_st_ptr[r.pa] | elem_st_ptr[r.pb] | elem_st_ptr[r.pc]) & 3u) == 1u;
        };
        auto check_line_hit_fast = [&](const Rem3* ptr, uint32_t cnt, const BS& r0_union, bool& out_hit) -> bool {
            bool any_ok = false;
            if (require_distinct25) {
                for (uint32_t k = 0; k < cnt; ++k) {
                    const Rem3& r = ptr[k];
                    if (((elem_st_ptr[r.pa] | elem_st_ptr[r.pb] | elem_st_ptr[r.pc]) & 3u) == 1u) {
                        any_ok = true;
                        if (r0_union.has(r.pa) || r0_union.has(r.pb) || r0_union.has(r.pc)) {
                            out_hit = true;
                            return true;
                        }
                    }
                }
            } else {
                for (uint32_t k = 0; k < cnt; ++k) {
                    const Rem3& r = ptr[k];
                    if (((elem_st_ptr[r.pa] | elem_st_ptr[r.pb] | elem_st_ptr[r.pc]) & 1u) != 0u) {
                        any_ok = true;
                        if (r0_union.has(r.pa) || r0_union.has(r.pb) || r0_union.has(r.pc)) {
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

        int x_start = std::max(0, x22_lo);
        int x_end = (x22_hi >= 0) ? std::min(B, x22_hi) : B;
        for (int x22 = x_start; x22 <= x_end; ++x22) {
            g[12] = (int16_t)x22;
            uint16_t px22 = (uint16_t)(x22 + offset);
            uint32_t d0_s = ws.by1_off[px22];
            uint32_t d0_e = ws.by1_off[px22 + 1];
            uint32_t nc = d0_e - d0_s;
            if (require_distinct25 && nc < 2) continue;
            if (nc == 0) continue;

            const BS& adj_x22 = adj_mask_ptr[px22];
            expand_adj1_avx2(adj_x22, elem_st_ptr, range);
            if (require_distinct25) elem_st_ptr[px22] |= 2u;

            ws.cands.resize(nc);
            for (uint32_t i = 0; i < nc; ++i) {
                const auto& t = tuples[ws.by1_data[d0_s + i]];
                int ri = 0;
                for (int k = 0; k < 5; ++k) {
                    if (t.v[k] != x22) {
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

            if (nc > 65535u) {
                std::cerr << "Error: nc=" << nc << " exceeds uint16_t ok_i1 capacity.\n";
                std::exit(2);
            }
            if (nc + 16 > ws.ok_i1.size()) {
                ws.ok_i1.resize(nc + 16);
                ws.ok_bits.resize(nc + 16);
                ws.ok_m16.resize(nc + 16);
            }

            size_t start_i1 = 0;

            for (size_t i0 = 0; i0 < nc; ++i0) {
                const CandHot& c0 = ws.cands[i0];
                uint16_t px00 = c0.p[0];
                g[0] = (int16_t)px00 - offset;

                if (require_distinct25) {
                    while (start_i1 < nc && ws.cands[start_i1].p[0] <= px00) ++start_i1;
                } else {
                    while (start_i1 < nc && ws.cands[start_i1].p[0] < px00) ++start_i1;
                }
                if (start_i1 >= nc) break;

                int chunk_lo = ws.cands[start_i1].p[0] >> 5;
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
                const CandHot* __restrict__ cands_ptr = ws.cands.data();
                uint16_t* __restrict__ ok_i1_ptr = ws.ok_i1.data();
                uint8_t* __restrict__ ok_bits_ptr = ws.ok_bits.data();
                uint16_t* __restrict__ ok_m16_ptr = ws.ok_m16.data();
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
                            g[24] = (int16_t)px44 - offset;
                            g[6]  = (int16_t)c0.p[ka] - offset;
                            g[18] = (int16_t)c0.p[kb] - offset;

                            uint32_t valid_i04_mask = 0;
                            uint32_t valid_i40_mask = 0;
                            const Rem3* c4_ptrs[3]{};
                            uint32_t c4_cnts[3]{};
                            bool c4_is_filtered[3]{};

                            for (int j = 0; j < 4; ++j) {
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
                                    const Rem3& r = r0_base_ptr[k0];
                                    r0_union.set(r.pa); r0_union.set(r.pb); r0_union.set(r.pc);
                                }
                                if (require_distinct25) {
                                    for (uint32_t k = k0 + 1; k < r0_base_n; ++k) {
                                        const Rem3& r = r0_base_ptr[k];
                                        if (rem3_dist_fast(r)) {
                                            r0_union.set(r.pa); r0_union.set(r.pb); r0_union.set(r.pc);
                                        }
                                    }
                                } else {
                                    for (uint32_t k = k0 + 1; k < r0_base_n; ++k) {
                                        const Rem3& r = r0_base_ptr[k];
                                        if (rem3_ok_nodist(r)) {
                                            r0_union.set(r.pa); r0_union.set(r.pb); r0_union.set(r.pc);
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
                                    uint16_t px_o0 = c1.p[other[0]];
                                    uint16_t px_o1 = c1.p[other[1]];
                                    uint16_t px6 = c0.p[ka];
                                    uint16_t px18 = c0.p[kb];
                                    int16_t o0 = (int16_t)px_o0 - offset;
                                    int16_t o1 = (int16_t)px_o1 - offset;

                                    uint32_t n_6_o0, n_6_o1, n_o0_18, n_o1_18;
                                    const Rem3* p_6_o0 = get_pair_fast(px6, px_o0, n_6_o0);
                                    const Rem3* p_o0_18 = get_pair_fast(px_o0, px18, n_o0_18);
                                    __builtin_prefetch(p_6_o0, 0, 1);
                                    __builtin_prefetch(p_o0_18, 0, 1);

                                    bool hit_6_o0 = false;
                                    if (!check_line_hit_fast(p_6_o0, n_6_o0, r0_union, hit_6_o0)) continue;

                                    bool hit_o0_18 = false;
                                    if (!check_line_hit_fast(p_o0_18, n_o0_18, r0_union, hit_o0_18)) continue;

                                    if (!hit_6_o0 && !hit_o0_18) continue;

                                    const Rem3* p_6_o1 = get_pair_fast(px6, px_o1, n_6_o1);
                                    const Rem3* p_o1_18 = get_pair_fast(px_o1, px18, n_o1_18);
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
                                                const Rem3& r = r4_base_ptr[k];
                                                if (rem3_matches_3masks(r, c1_mask, c3_mask)) {
                                                    if (require_distinct25 && !rem3_dist_fast(r)) continue;
                                                    r4_skel_stack[r4_n++] = r;
                                                }
                                            }
                                            r4_valid_ptr = r4_skel_stack;
                                        } else {
                                            ws.r4_skel_heap.clear();
                                            for (uint32_t k = 0; k < r4_base_n; ++k) {
                                                const Rem3& r = r4_base_ptr[k];
                                                if (rem3_matches_3masks(r, c1_mask, c3_mask)) {
                                                    if (require_distinct25 && !rem3_dist_fast(r)) continue;
                                                    ws.r4_skel_heap.push_back(r);
                                                }
                                            }
                                            r4_n = (uint32_t)ws.r4_skel_heap.size();
                                            r4_valid_ptr = ws.r4_skel_heap.data();
                                        }
                                        if (r4_n == 0) continue;

                                        bool c4_ok = false;
                                        for (uint32_t k = 0; k < c4_cnt; ++k) {
                                            const Rem3& r = c4_ptr[k];
                                            if (rem3_matches_3masks(r, r1_mask, r3_mask)) {
                                                if (c4_filt || !require_distinct25 || rem3_dist_fast(r)) {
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
                                                const Rem3& r = c0_base_ptr[k];
                                                if (rem3_matches_3masks(r, r1_mask, r3_mask)) {
                                                    if (!c0_filt && require_distinct25 && !rem3_dist_fast(r)) continue;
                                                    c0_stack[c0_n++] = r;
                                                    c0_mask.set(r.pa);
                                                    c0_mask.set(r.pb);
                                                    c0_mask.set(r.pc);
                                                }
                                            }
                                            c0_ptr = c0_stack;
                                        } else {
                                            ws.c0_heap.clear();
                                            for (uint32_t k = 0; k < c0_base_cnt; ++k) {
                                                const Rem3& r = c0_base_ptr[k];
                                                if (rem3_matches_3masks(r, r1_mask, r3_mask)) {
                                                    if (!c0_filt && require_distinct25 && !rem3_dist_fast(r)) continue;
                                                    ws.c0_heap.push_back(r);
                                                    c0_mask.set(r.pa);
                                                    c0_mask.set(r.pb);
                                                    c0_mask.set(r.pc);
                                                }
                                            }
                                            c0_n = (uint32_t)ws.c0_heap.size();
                                            c0_ptr = ws.c0_heap.data();
                                        }
                                        if (c0_n == 0) continue;

                                        ++nodes;
                                        SurvTrace surv_tr;
                                        if (__builtin_expect(surv_log != nullptr, 0)) { surv_tr.best_match = 4; surv_tr.best_dist = 9; surv_tr.implied_match = 4; surv_tr.implied_dist = 9; surv_tr.stage = "X_SKEL"; for (int q = 0; q < 25; ++q) surv_tr.best_grid[q] = g[q]; }

                                        BS used_d01 = BS::zero();
                                        used_d01.set(px22);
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
                                                    int q3 = x01 * x01 + sq_6_16;
                                                    int disc = 2 * (S2 - q3) - s3 * s3;
                                                    int d = sq.isqrt_pos(disc);
                                                    if (d <= 0 || (((-s3 - d) & 1) != 0)) continue;
                                                    int x_lo = (-s3 - d) / 2;
                                                    int x_hi = (-s3 + d) / 2;

                                                    int16_t r0a = (int16_t)r0.pa - offset;
                                                    int16_t r0b = (int16_t)r0.pb - offset;
                                                    int16_t r0c = (int16_t)r0.pc - offset;

                                                    for (int dir = 0; dir < 2; ++dir) {
                                                        int cand21 = dir ? x_hi : x_lo;
                                                        int cand11 = dir ? x_lo : x_hi;
                                                        if (!in_box(cand21) || !in_box(cand11)) continue;
                                                        uint16_t pcand21 = (uint16_t)(cand21 + offset);
                                                        uint16_t pcand11 = (uint16_t)(cand11 + offset);
                                                        if (!other_elem_mask.has(pcand21) || !adj_x22.has(pcand11)) continue;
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
                                                                g[2] = (int16_t)(sw0 ? pvb : pva) - offset;
                                                                g[3] = (int16_t)(sw0 ? pva : pvb) - offset;

                                                                for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                                    if (sw4 ? !r4_10 : !r4_01) continue;
                                                                    g[22] = (int16_t)(sw4 ? rem4[1] : rem4[0]) - offset;
                                                                    g[23] = (int16_t)(sw4 ? rem4[0] : rem4[1]) - offset;
                                                                    if (g[22] == g[2]) continue;
                                                                    if (__builtin_expect(surv_log != nullptr, 0)) finish_from_r0_r4_logged(g, used_r04, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n, surv_tr); else finish_from_r0_r4(g, used_r04, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n);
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
                                                    int q3 = x41 * x41 + sq_6_16;
                                                    int disc = 2 * (S2 - q3) - s3 * s3;
                                                    int d = sq.isqrt_pos(disc);
                                                    if (d <= 0 || (((-s3 - d) & 1) != 0)) continue;
                                                    int x_lo = (-s3 - d) / 2;
                                                    int x_hi = (-s3 + d) / 2;

                                                    int16_t r4a = (int16_t)r4.pa - offset;
                                                    int16_t r4b = (int16_t)r4.pb - offset;
                                                    int16_t r4c = (int16_t)r4.pc - offset;

                                                    for (int dir = 0; dir < 2; ++dir) {
                                                        int cand01 = dir ? x_hi : x_lo;
                                                        int cand11 = dir ? x_lo : x_hi;
                                                        if (!in_box(cand01) || !in_box(cand11)) continue;
                                                        uint16_t pcand01 = (uint16_t)(cand01 + offset);
                                                        uint16_t pcand11 = (uint16_t)(cand11 + offset);
                                                        if (!other_elem_mask.has(pcand01) || !adj_x22.has(pcand11)) continue;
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
                                                                g[22] = (int16_t)(sw4 ? pvb : pva) - offset;
                                                                g[23] = (int16_t)(sw4 ? pva : pvb) - offset;

                                                                for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                                    if (sw0 ? !r0_10 : !r0_01) continue;
                                                                    g[2] = (int16_t)(sw0 ? rem0_2[1] : rem0_2[0]) - offset;
                                                                    g[3] = (int16_t)(sw0 ? rem0_2[0] : rem0_2[1]) - offset;
                                                                    if (g[22] == g[2]) continue;
                                                                    if (__builtin_expect(surv_log != nullptr, 0)) finish_from_r0_r4_logged(g, used_r04, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n, surv_tr); else finish_from_r0_r4(g, used_r04, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n);
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        if (__builtin_expect(surv_log != nullptr, 0)) { flush_surv(surv_tr, nodes); }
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

struct AllWorkspaces {
    Workspace<8> ws8;
    Workspace<10> ws10;
    Workspace<12> ws12;
    Workspace<16> ws16;
    Workspace<20> ws20;
    Workspace<24> ws24;
    Workspace<28> ws28;
    Workspace<32> ws32;
    Workspace<40> ws40;
    Workspace<48> ws48;
    Workspace<56> ws56;
    Workspace<64> ws64;
    Workspace<72> ws72;
    Workspace<80> ws80;
    Workspace<96> ws96;
    Workspace<112> ws112;
    Workspace<128> ws128;
    Workspace<144> ws144;
    Workspace<160> ws160;
};

template <int NWORDS>
static bool run_one_s2(
    int s2, const SqTable& sq, Workspace<NWORDS>& ws, std::vector<Tuple5>&& pre_tuples, bool log_it,
    uint64_t& total_nodes, uint64_t& total_skels, uint64_t& total_tuples, std::ofstream* surv_ofs,
    int x22_lo = 0, int x22_hi = -1
) {
    auto t0 = std::chrono::steady_clock::now();
    SolverS2<NWORDS> solver(s2, sq, ws, std::move(pre_tuples), true, surv_ofs, x22_lo, x22_hi);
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

static bool dispatch_one_s2(
    int s2, const SqTable& sq, AllWorkspaces& aws, std::vector<Tuple5>&& pre_tuples, bool log_it,
    uint64_t& total_nodes, uint64_t& total_skels, uint64_t& total_tuples, std::ofstream* surv_ofs,
    int force_nwords = 0, int x22_lo = 0, int x22_hi = -1
) {
    int B = compute_B(s2);
    if (force_nwords == 8) return run_one_s2<8>(s2, sq, aws.ws8, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 10) return run_one_s2<10>(s2, sq, aws.ws10, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 12) return run_one_s2<12>(s2, sq, aws.ws12, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 16) return run_one_s2<16>(s2, sq, aws.ws16, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 20) return run_one_s2<20>(s2, sq, aws.ws20, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 24) return run_one_s2<24>(s2, sq, aws.ws24, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 28) return run_one_s2<28>(s2, sq, aws.ws28, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 32) return run_one_s2<32>(s2, sq, aws.ws32, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 40) return run_one_s2<40>(s2, sq, aws.ws40, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 48) return run_one_s2<48>(s2, sq, aws.ws48, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 56) return run_one_s2<56>(s2, sq, aws.ws56, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 64) return run_one_s2<64>(s2, sq, aws.ws64, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 72) return run_one_s2<72>(s2, sq, aws.ws72, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 80) return run_one_s2<80>(s2, sq, aws.ws80, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 96) return run_one_s2<96>(s2, sq, aws.ws96, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 112) return run_one_s2<112>(s2, sq, aws.ws112, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 128) return run_one_s2<128>(s2, sq, aws.ws128, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 144) return run_one_s2<144>(s2, sq, aws.ws144, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (force_nwords == 160) return run_one_s2<160>(s2, sq, aws.ws160, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    if (B <= 255) {
        return run_one_s2<8>(s2, sq, aws.ws8, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 319) {
        return run_one_s2<10>(s2, sq, aws.ws10, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 383) {
        return run_one_s2<12>(s2, sq, aws.ws12, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 511) {
        return run_one_s2<16>(s2, sq, aws.ws16, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 639) {
        return run_one_s2<20>(s2, sq, aws.ws20, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 767) {
        return run_one_s2<24>(s2, sq, aws.ws24, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 895) {
        return run_one_s2<28>(s2, sq, aws.ws28, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 1023) {
        return run_one_s2<32>(s2, sq, aws.ws32, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 1279) {
        return run_one_s2<40>(s2, sq, aws.ws40, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 1535) {
        return run_one_s2<48>(s2, sq, aws.ws48, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 1791) {
        return run_one_s2<56>(s2, sq, aws.ws56, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 2047) {
        return run_one_s2<64>(s2, sq, aws.ws64, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 2303) {
        return run_one_s2<72>(s2, sq, aws.ws72, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 2559) {
        return run_one_s2<80>(s2, sq, aws.ws80, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 3071) {
        return run_one_s2<96>(s2, sq, aws.ws96, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 3583) {
        return run_one_s2<112>(s2, sq, aws.ws112, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 4095) {
        return run_one_s2<128>(s2, sq, aws.ws128, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 4607) {
        return run_one_s2<144>(s2, sq, aws.ws144, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else if (B <= 5119) {
        return run_one_s2<160>(s2, sq, aws.ws160, std::move(pre_tuples), log_it, total_nodes, total_skels, total_tuples, surv_ofs, x22_lo, x22_hi);
    } else {
        std::cerr << "Error: B=" << B << " exceeds Bitset10240 capacity (5119)." << std::endl;
        std::exit(2);
    }
}

int main(int argc, char** argv) {
    SqTable sq;
    AllWorkspaces aws;

    std::string surv_path;
    std::string dump_tuples_path;
    std::string load_tuples_path;
    int force_nwords = 0;
    int x22_lo = 0, x22_hi = -1;
    int a0_lo = 1, a0_hi = -1;
    std::vector<std::string> args;
    args.reserve(argc);
    args.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--log-survivors" && i + 1 < argc) {
            surv_path = argv[++i];
        } else if (a == "--force-nwords" && i + 1 < argc) {
            force_nwords = std::atoi(argv[++i]);
        } else if (a == "--dump-tuples" && i + 1 < argc) {
            dump_tuples_path = argv[++i];
        } else if (a == "--load-tuples" && i + 1 < argc) {
            load_tuples_path = argv[++i];
        } else if (a == "--x22-range" && i + 2 < argc) {
            x22_lo = std::atoi(argv[++i]);
            x22_hi = std::atoi(argv[++i]);
        } else if (a == "--a0-range" && i + 2 < argc) {
            a0_lo = std::atoi(argv[++i]);
            a0_hi = std::atoi(argv[++i]);
        } else {
            args.push_back(std::move(a));
        }
    }
    std::ofstream surv_ofs_obj;
    std::ofstream* surv_ofs = nullptr;
    if (!surv_path.empty()) {
        surv_ofs_obj.open(surv_path);
        if (!surv_ofs_obj) {
            std::cerr << "Error: cannot open survivor log: " << surv_path << std::endl;
            return 2;
        }
        surv_ofs = &surv_ofs_obj;
    }

    if (args.size() >= 2 && args[1] == "--self-test") {
        sq.init(200);
        std::vector<std::vector<Tuple5>> batch;
        generate_batch_tuples(10, 10, batch);
        auto t_copy16 = batch[0];
        auto t_copy20 = batch[0];
        auto t_copy24 = batch[0];
        auto t_copy112 = batch[0];
        auto t_copy160 = batch[0];
        SolverS2<8> test8(10, sq, aws.ws8, std::move(batch[0]), false);
        test8.solve();
        SolverS2<16> test16(10, sq, aws.ws16, std::move(t_copy16), false);
        test16.solve();
        SolverS2<20> test20(10, sq, aws.ws20, std::move(t_copy20), false);
        test20.solve();
        SolverS2<24> test24(10, sq, aws.ws24, std::move(t_copy24), false);
        test24.solve();
        SolverS2<112> test112(10, sq, aws.ws112, std::move(t_copy112), false);
        test112.solve();
        SolverS2<160> test160(10, sq, aws.ws160, std::move(t_copy160), false);
        test160.solve();
        std::cout << "SELF_TEST_NWORDS8 S2=10 (repeats allowed): tuples=" << test8.tuples.size()
                  << " skels=" << test8.skels_checked
                  << " nodes=" << test8.nodes << " solutions=" << test8.solutions << std::endl;
        std::cout << "SELF_TEST_NWORDS16 S2=10 (repeats allowed): tuples=" << test16.tuples.size()
                  << " skels=" << test16.skels_checked
                  << " nodes=" << test16.nodes << " solutions=" << test16.solutions << std::endl;
        std::cout << "SELF_TEST_NWORDS20 S2=10 (repeats allowed): tuples=" << test20.tuples.size()
                  << " skels=" << test20.skels_checked
                  << " nodes=" << test20.nodes << " solutions=" << test20.solutions << std::endl;
        std::cout << "SELF_TEST_NWORDS24 S2=10 (repeats allowed): tuples=" << test24.tuples.size()
                  << " skels=" << test24.skels_checked
                  << " nodes=" << test24.nodes << " solutions=" << test24.solutions << std::endl;
        std::cout << "SELF_TEST_NWORDS112 S2=10 (repeats allowed): tuples=" << test112.tuples.size()
                  << " skels=" << test112.skels_checked
                  << " nodes=" << test112.nodes << " solutions=" << test112.solutions << std::endl;
        std::cout << "SELF_TEST_NWORDS160 S2=10 (repeats allowed): tuples=" << test160.tuples.size()
                  << " skels=" << test160.skels_checked
                  << " nodes=" << test160.nodes << " solutions=" << test160.solutions << std::endl;
        bool ok = (test8.solutions == 36 && test16.solutions == 36 && test20.solutions == 36 &&
                   test24.solutions == 36 && test112.solutions == 36 && test160.solutions == 36 &&
                   test8.skels_checked == test16.skels_checked && test16.skels_checked == test20.skels_checked &&
                   test20.skels_checked == test24.skels_checked && test24.skels_checked == test112.skels_checked &&
                   test112.skels_checked == test160.skels_checked &&
                   test8.nodes == test16.nodes && test16.nodes == test20.nodes &&
                   test20.nodes == test24.nodes && test24.nodes == test112.nodes &&
                   test112.nodes == test160.nodes);
        if (ok) std::cout << "SELF_TEST_PASS" << std::endl;
        return ok ? 0 : 1;
    }

    if (args.size() >= 3 && args[1] == "--s2-list") {
        std::string list_path = args[2];
        size_t start_idx = (args.size() >= 4) ? (size_t)std::stoul(args[3]) : 0;
        size_t count = (args.size() >= 5) ? (size_t)std::stoul(args[4]) : (size_t)-1;
        int print_every = (args.size() >= 6) ? std::atoi(args[5].c_str()) : 1;

        std::ifstream ifs(list_path);
        if (!ifs) {
            std::cerr << "Error: cannot open s2 list file: " << list_path << std::endl;
            return 2;
        }
        std::vector<int> all_s2;
        std::string line;
        while (std::getline(ifs, line)) {
            auto hash_pos = line.find('#');
            if (hash_pos != std::string::npos) line.resize(hash_pos);
            std::istringstream iss(line);
            int val;
            while (iss >> val) {
                if (val <= 0 || (val & 1) != 0) {
                    std::cerr << "Error: invalid even S2=" << val << std::endl;
                    return 2;
                }
                all_s2.push_back(val);
            }
        }
        if (start_idx >= all_s2.size()) {
            std::cerr << "Error: start_idx=" << start_idx << " >= list size=" << all_s2.size() << std::endl;
            return 2;
        }
        size_t end_idx = std::min(all_s2.size(), start_idx + count);
        std::vector<int> targets(all_s2.begin() + start_idx, all_s2.begin() + end_idx);
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

        int max_s2 = targets.back();
        if (compute_B(max_s2) > 5119) {
            std::cerr << "Error: max_s2=" << max_s2 << " B=" << compute_B(max_s2) << " > 5119" << std::endl;
            return 2;
        }
        sq.init(2 * max_s2 + 100);

        auto t_all0 = std::chrono::steady_clock::now();
        uint64_t total_nodes = 0, total_skels = 0, total_tuples = 0;

        if (!dump_tuples_path.empty()) {
            std::vector<std::vector<Tuple5>> batch;
            generate_selected_tuples(targets, sq, batch, a0_lo, a0_hi);
            std::ofstream bofs(dump_tuples_path, std::ios::binary);
            if (!bofs) { std::cerr << "Error opening dump file\n"; return 2; }
            uint64_t n_tgt = targets.size();
            bofs.write((const char*)&n_tgt, sizeof(n_tgt));
            uint64_t sum_t = 0;
            for (size_t i = 0; i < targets.size(); ++i) {
                int32_t s2v = targets[i];
                uint64_t nt = batch[i].size();
                sum_t += nt;
                bofs.write((const char*)&s2v, sizeof(s2v));
                bofs.write((const char*)&nt, sizeof(nt));
                bofs.write((const char*)batch[i].data(), nt * sizeof(Tuple5));
            }
            double dt_dump = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
            std::cout << "DUMPED_TUPLES targets=" << n_tgt << " total_tuples=" << sum_t << " time=" << dt_dump << "s" << std::endl;
            return 0;
        }

        if (!load_tuples_path.empty()) {
            std::ifstream bifs(load_tuples_path, std::ios::binary);
            if (!bifs) { std::cerr << "Error opening load file\n"; return 2; }
            uint64_t n_tgt = 0;
            bifs.read((char*)&n_tgt, sizeof(n_tgt));
            size_t found = 0;
            for (uint64_t j = 0; j < n_tgt && found < targets.size(); ++j) {
                int32_t s2v = 0;
                uint64_t nt = 0;
                bifs.read((char*)&s2v, sizeof(s2v));
                bifs.read((char*)&nt, sizeof(nt));
                if (s2v == targets[found]) {
                    std::vector<Tuple5> tvec(nt);
                    bifs.read((char*)tvec.data(), nt * sizeof(Tuple5));
                    bool log_it = (found % print_every == 0 || found + 1 == targets.size());
                    if (dispatch_one_s2(s2v, sq, aws, std::move(tvec), log_it, total_nodes, total_skels, total_tuples, surv_ofs, force_nwords, x22_lo, x22_hi)) {
                        return 0;
                    }
                    ++found;
                } else {
                    bifs.seekg((std::streamoff)(nt * sizeof(Tuple5)), std::ios::cur);
                }
            }
            if (found != targets.size()) {
                std::cerr << "Error: loaded " << found << " of " << targets.size() << " targets\n";
                return 2;
            }
        } else {
            static constexpr int BAND_SPAN = 25000;
            size_t pos = 0;
            while (pos < targets.size()) {
                int blo = targets[pos];
                size_t pos_end = pos + 1;
                while (pos_end < targets.size() && targets[pos_end] - blo <= BAND_SPAN) ++pos_end;
                std::vector<int> sub(targets.begin() + pos, targets.begin() + pos_end);
                std::vector<std::vector<Tuple5>> batch;
                generate_selected_tuples(sub, sq, batch);
                for (size_t i = 0; i < sub.size(); ++i) {
                    size_t global_i = pos + i;
                    bool log_it = (global_i % print_every == 0 || global_i + 1 == targets.size());
                    if (dispatch_one_s2(sub[i], sq, aws, std::move(batch[i]), log_it, total_nodes, total_skels, total_tuples, surv_ofs, force_nwords, x22_lo, x22_hi)) {
                        return 0;
                    }
                }
                pos = pos_end;
            }
        }
        double dt_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all0).count();
        std::cout << "EXHAUSTED_LIST file=" << list_path
                  << " slice=[" << start_idx << "," << end_idx << ")"
                  << " count=" << targets.size()
                  << " s2_min=" << targets.front() << " s2_max=" << targets.back()
                  << ": 0 solutions, total_skels=" << total_skels
                  << ", total_nodes=" << total_nodes
                  << ", total_tuples=" << total_tuples
                  << ", total_time=" << dt_all << "s" << std::endl;
        return 0;
    }

    int s2_start = 181602;
    int s2_end = 185000;
    int print_every = 500;
    if (args.size() >= 3) {
        s2_start = std::atoi(args[1].c_str());
        s2_end = std::atoi(args[2].c_str());
    }
    if (args.size() >= 4) print_every = std::atoi(args[3].c_str());
    if (s2_start % 2 != 0) ++s2_start;

    sq.init(2 * s2_end + 100);

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t total_nodes = 0;
    uint64_t total_skels = 0;
    uint64_t total_tuples = 0;

    static constexpr int BATCH_SPAN = 1000;
    std::vector<std::vector<Tuple5>> batch;

    for (int blo = s2_start; blo <= s2_end; blo += BATCH_SPAN + 2) {
        int bhi = std::min(s2_end, blo + BATCH_SPAN);
        generate_batch_tuples(blo, bhi, batch);

        for (int s2 = blo; s2 <= bhi; s2 += 2) {
            int idx = (s2 - blo) >> 1;
            bool log_it = (((s2 - s2_start) / 2) % print_every == 0 || s2 == s2_end);
            if (dispatch_one_s2(s2, sq, aws, std::move(batch[idx]), log_it, total_nodes, total_skels, total_tuples, surv_ofs, force_nwords)) {
                return 0;
            }
        }
    }

    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "EXHAUSTED_ALL S2 in [" << s2_start << ", " << s2_end << "] (even): 0 solutions, total_skels="
              << total_skels << ", total_nodes=" << total_nodes
              << ", total_tuples=" << total_tuples << ", total_time=" << dt_all << "s" << std::endl;
    return 0;
}
