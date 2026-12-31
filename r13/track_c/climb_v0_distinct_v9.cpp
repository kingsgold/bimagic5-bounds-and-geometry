// Round 13 Track C: v9-AVX2 Exact C++20 Enumerator for V0 (repeats allowed, min_dist >= 16)
// Ported v13 lossless upgrades into v8:
//   - Branchless OK_LUT_T accumulation + BMI2 _pext_u32 4x4 bit transpose for ok_m16 in i1
//   - Hoisted __restrict__ workspace pointers in constructor and solve()
//   - Prefetch pair_off_ptr[r_px00 + c1.p[j]] in ik loop
// Built from r10/track_c/climb_v0_distinct_v6.cpp (WITHOUT r0_union, since R11 proved r0_union
// adds net overhead when 49.45% of skels survive to nodes):
//   - Ported v12's hoisted __restrict__ workspace pointers (elem_adj, adj4, row_off, pair_off,
//     pair_data, adj_mask, cands, ok_i1, ok_bits, ok_m16, cand_masks) in solve()
//   - Lazy get_pair_fast + early bmask short-circuit in line-mask construction
//   - Added NWORDS=14 (Bitset896, M <= 447, lossless up to S2 <= 250,878, covering S2 <= 249,760)
//   - Added --force-nwords CLI flag and NWORDS=4, 12, 14 in --self-test
//
// Strictly single-threaded C++20.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <immintrin.h>
#include <iostream>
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
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline BitsetN operator|(const BitsetN& o) const {
        BitsetN r;
        for (int i = 0; i < NWORDS; ++i) r.w[i] = w[i] | o.w[i];
        return r;
    }
    inline int popcount() const {
        int c = 0;
        for (int i = 0; i < NWORDS; ++i) c += __builtin_popcountll(w[i]);
        return c;
    }
};

struct Tuple5 {
    int16_t v[5];
};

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

static inline int compute_B_repeats(int s2) {
    double max_m2 = 0.8 * s2;
    return max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
}

static void generate_batch_tuples_repeats(int s2_lo, int s2_hi, int M_cap, std::vector<std::vector<Tuple5>>& out_tuples) {
    int n_s2 = (s2_hi - s2_lo) / 2 + 1;
    out_tuples.assign(n_s2, {});
    int B_max = std::min(M_cap, compute_B_repeats(s2_hi));

    std::vector<int> B_tbl(n_s2);
    for (int i = 0; i < n_s2; ++i) {
        B_tbl[i] = std::min(M_cap, compute_B_repeats(s2_lo + 2 * i));
    }

    for (int a0 = -B_max; a0 <= 0; ++a0) {
        int a1_max = std::min(B_max, floor_div(-a0, 4));
        int q0 = a0 * a0;
        for (int a1 = a0; a1 <= a1_max; ++a1) {
            int q1 = q0 + a1 * a1;
            if (q1 > s2_hi) {
                if (a1 >= 0) break;
                continue;
            }
            int s2_sum = a0 + a1;
            int a2_min = std::max(a1, -(s2_sum + 2 * B_max));
            int a2_max = std::min(B_max, floor_div(-s2_sum, 3));
            for (int a2 = a2_min; a2 <= a2_max; ++a2) {
                int s3 = s2_sum + a2;
                int q3 = q1 + a2 * a2;
                if (q3 > s2_hi) {
                    if (a2 >= 0) break;
                    continue;
                }
                int disc_hi = 2 * (s2_hi - q3) - s3 * s3;
                if (disc_hi < 0) continue;

                int d_cap = std::min(-s3 - 2 * a2, 2 * B_max + s3);
                if (d_cap < 0) continue;

                int d_max = (int)std::floor(std::sqrt((double)disc_hi) + 1e-9);
                if ((int64_t)(d_max + 1) * (d_max + 1) <= disc_hi) ++d_max;
                while ((int64_t)d_max * d_max > disc_hi) --d_max;
                if (d_max > d_cap) d_max = d_cap;
                if (d_max < 0) continue;

                int disc_lo = 2 * (s2_lo - q3) - s3 * s3;
                int d_min = 0;
                if (disc_lo > 0) {
                    d_min = (int)std::ceil(std::sqrt((double)disc_lo) - 1e-9);
                    while (d_min > 0 && (int64_t)(d_min - 1) * (d_min - 1) >= disc_lo) --d_min;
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

    inline int isqrt_nonneg(int x) const {
        if (x < 0 || x > max_val) return -1;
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

    std::vector<uint32_t> by1_cnt, by1_off, by1_data;
    std::vector<int32_t> row_off;
    std::vector<uint32_t> counts, pair_off;
    std::vector<Rem3> pair_data;
    std::vector<BS> adj_mask;
    std::vector<CandHot> cands;
    std::vector<BS> cand_masks;
    int last_range = -1;
    std::vector<Rem3> c0_heap, r0_skel_heap, r4_skel_heap;
    std::vector<uint16_t> ok_i1, ok_m16;
    std::vector<uint8_t> ok_bits;
    alignas(32) uint8_t elem_adj[NWORDS * 64 + 32];
    alignas(32) uint8_t adj4[NWORDS * 64 + 32];
};

template <int NWORDS>
struct V0DistinctSolverV9 {
    using BS = BitsetN<NWORDS>;
    using WS = Workspace<NWORDS>;
    using CandHot = typename WS::CandHot;

    int M;
    int S2;
    int min_dist;
    int range;
    int offset;
    const SqTable& sq;
    WS& ws;
    std::vector<Tuple5> tuples;

    uint64_t skels = 0;
    uint64_t nodes = 0;
    uint64_t solutions = 0;
    uint64_t dist_counts[26]{};
    int max_dist_seen = 0;
    std::array<int16_t, 25> best_grid{};
    std::vector<std::pair<int, std::array<int16_t, 25>>> hits;

    inline bool in_box(int x) const { return x >= -M && x <= M; }

    inline const Rem3* get_pair_begin_p(int px, int py, uint32_t& count) const {
        if (px > py) std::swap(px, py);
        int pid = ws.row_off[px] + py;
        uint32_t s = ws.pair_off[pid];
        uint32_t e = ws.pair_off[pid + 1];
        count = e - s;
        return ws.pair_data.data() + s;
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        return get_pair_begin_p(x + offset, y + offset, count);
    }

    V0DistinctSolverV9(int m, int s2, int min_d, const SqTable& sq_ref, WS& ws_ref, std::vector<Tuple5>&& pre_tuples)
        : M(m), S2(s2), min_dist(min_d), sq(sq_ref), ws(ws_ref), tuples(std::move(pre_tuples)) {
        int max_m = NWORDS * 32 - 1;
        if (m > max_m) {
            std::cerr << "Error: M=" << m << " exceeds Bitset" << (NWORDS * 64) << " capacity (" << max_m << ").\n";
            std::exit(2);
        }
        offset = M;
        range = 2 * M + 1;

        if ((int)ws.by1_cnt.size() < range) ws.by1_cnt.assign(range, 0);
        ws.by1_off.resize(range + 1);
        ws.adj_mask.assign(range, BS::zero());
        if (ws.last_range != range) {
            ws.row_off.resize(range);
            for (int px = 0; px < range; ++px) {
                ws.row_off[px] = px * (2 * range - px + 1) / 2 - px;
            }
            ws.last_range = range;
        }

        int num_pairs = range * (range + 1) / 2;
        if ((int)ws.counts.size() < num_pairs) ws.counts.assign(num_pairs, 0);

        uint32_t* __restrict__ by1_cnt_p = ws.by1_cnt.data();
        const int32_t* __restrict__ row_off_p = ws.row_off.data();
        uint32_t* __restrict__ counts_p = ws.counts.data();
        BS* __restrict__ adj_mask_p = ws.adj_mask.data();
        const int n_tuples = (int)tuples.size();
        const Tuple5* __restrict__ tup_p = tuples.data();

        for (int tid = 0; tid < n_tuples; ++tid) {
            const auto& t = tup_p[tid];
            const uint16_t pv[5] = {
                (uint16_t)(t.v[0] + offset), (uint16_t)(t.v[1] + offset),
                (uint16_t)(t.v[2] + offset), (uint16_t)(t.v[3] + offset),
                (uint16_t)(t.v[4] + offset)
            };
            by1_cnt_p[pv[0]]++;
            if (pv[1] != pv[0]) by1_cnt_p[pv[1]]++;
            if (pv[2] != pv[1]) by1_cnt_p[pv[2]]++;
            if (pv[3] != pv[2]) by1_cnt_p[pv[3]]++;
            if (pv[4] != pv[3]) by1_cnt_p[pv[4]]++;
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && pv[i] == pv[i - 1]) continue;
                int pi = pv[i];
                int32_t ri = row_off_p[pi];
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && pv[j] == pv[j - 1]) continue;
                    int pj = pv[j];
                    counts_p[ri + pj]++;
                    adj_mask_p[pi].set(pj);
                    adj_mask_p[pj].set(pi);
                }
            }
        }

        uint32_t* __restrict__ by1_off_p = ws.by1_off.data();
        by1_off_p[0] = 0;
        for (int p = 0; p < range; ++p) by1_off_p[p + 1] = by1_off_p[p] + by1_cnt_p[p];
        ws.by1_data.resize(by1_off_p[range]);
        uint32_t* __restrict__ by1_data_p = ws.by1_data.data();
        for (int tid = 0; tid < n_tuples; ++tid) {
            const auto& t = tup_p[tid];
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && t.v[i] == t.v[i - 1]) continue;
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
            const uint16_t pv[5] = {
                (uint16_t)(t.v[0] + offset), (uint16_t)(t.v[1] + offset),
                (uint16_t)(t.v[2] + offset), (uint16_t)(t.v[3] + offset),
                (uint16_t)(t.v[4] + offset)
            };
            for (int i = 0; i < 5; ++i) {
                if (i > 0 && pv[i] == pv[i - 1]) continue;
                int pi = pv[i];
                int32_t ri = row_off_p[pi];
                for (int j = i + 1; j < 5; ++j) {
                    if (j > i + 1 && pv[j] == pv[j - 1]) continue;
                    int pj = pv[j];
                    uint16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = pv[k];
                    int pid = ri + pj;
                    pair_data_p[pair_off_p[pid] + (--counts_p[pid])] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline void check_middle_and_finish(
        int16_t g[25], const BS& m17, int d17,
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

            bool c2_01 = r1_mask.has(rem_c2[0]) && r3_mask.has(rem_c2[1]);
            bool c2_10 = (rem_c2[0] != rem_c2[1]) && r1_mask.has(rem_c2[1]) && r3_mask.has(rem_c2[0]);
            if (!c2_01 && !c2_10) continue;

            BS m19 = m17;
            m19.set(rem_c2[0]);
            m19.set(rem_c2[1]);
            int d19 = (d17 + 6 >= min_dist) ? d17 : m19.popcount();
            if (d19 + 6 < min_dist) continue;

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                if (sw_c2 ? !c2_10 : !c2_01) continue;
                uint16_t px7  = rem_c2[sw_c2];
                uint16_t px17 = rem_c2[1 - sw_c2];
                int16_t x7  = (int16_t)px7 - offset;
                int16_t x17 = (int16_t)px17 - offset;
                g[7]  = x7;
                g[17] = x17;

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    uint16_t rem_r2[2];
                    if (r2.pa == p_g13) { rem_r2[0] = r2.pb; rem_r2[1] = r2.pc; }
                    else if (r2.pb == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pc; }
                    else if (r2.pc == p_g13) { rem_r2[0] = r2.pa; rem_r2[1] = r2.pb; }
                    else continue;

                    bool r2_01 = c0_mask.has(rem_r2[0]);
                    bool r2_10 = (rem_r2[0] != rem_r2[1]) && c0_mask.has(rem_r2[1]);
                    if (!r2_01 && !r2_10) continue;

                    BS m21 = m19;
                    m21.set(rem_r2[0]);
                    m21.set(rem_r2[1]);
                    int d21 = (d19 + 4 >= min_dist) ? d19 : m21.popcount();
                    if (d21 + 4 < min_dist) continue;

                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        if (sw_r2 ? !r2_10 : !r2_01) continue;
                        uint16_t px10 = rem_r2[sw_r2];
                        uint16_t px14 = rem_r2[1 - sw_r2];
                        int16_t x10 = (int16_t)px10 - offset;
                        int16_t x14 = (int16_t)px14 - offset;
                        g[10] = x10;
                        g[14] = x14;

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            uint16_t rem_c0[2];
                            if (c0.pa == px10) { rem_c0[0] = c0.pb; rem_c0[1] = c0.pc; }
                            else if (c0.pb == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pc; }
                            else if (c0.pc == px10) { rem_c0[0] = c0.pa; rem_c0[1] = c0.pb; }
                            else continue;

                            bool c0_01 = r1_mask.has(rem_c0[0]) && r3_mask.has(rem_c0[1]);
                            bool c0_10 = (rem_c0[0] != rem_c0[1]) && r1_mask.has(rem_c0[1]) && r3_mask.has(rem_c0[0]);
                            if (!c0_01 && !c0_10) continue;

                            BS m23 = m21;
                            m23.set(rem_c0[0]);
                            m23.set(rem_c0[1]);
                            int d23 = (d21 + 2 >= min_dist) ? d21 : m23.popcount();
                            if (d23 + 2 < min_dist) continue;

                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                if (sw_c0 ? !c0_10 : !c0_01) continue;
                                int16_t x5  = (int16_t)rem_c0[sw_c0] - offset;
                                int16_t x15 = (int16_t)rem_c0[1 - sw_c0] - offset;

                                int x9 = -(x5 + g[6] + x7 + g[8]);
                                if (!in_box(x9)) continue;
                                if (x5*x5 + g[6]*g[6] + x7*x7 + g[8]*g[8] + x9*x9 != S2) continue;

                                int x19 = -(x15 + g[16] + x17 + g[18]);
                                if (!in_box(x19)) continue;
                                if (x15*x15 + g[16]*g[16] + x17*x17 + g[18]*g[18] + x19*x19 != S2) continue;

                                if (g[4] + x9 + x14 + x19 + g[24] != 0) continue;
                                if (g[4]*g[4] + x9*x9 + x14*x14 + x19*x19 + g[24]*g[24] != S2) continue;

                                BS m25 = m23;
                                m25.set(x9 + offset);
                                m25.set(x19 + offset);
                                int dist = m25.popcount();
                                if (dist < min_dist) continue;

                                g[5] = x5; g[15] = x15;
                                g[9] = (int16_t)x9;
                                g[19] = (int16_t)x19;
                                ++solutions;
                                dist_counts[dist]++;
                                if (dist > max_dist_seen) {
                                    max_dist_seen = dist;
                                    for (int q = 0; q < 25; ++q) best_grid[q] = g[q];
                                }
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

    inline void finish_from_r0_r4(
        int16_t g[25], const BS& m16, int d16,
        int16_t cand11,
        const BS& adj_x22,
        const BS& r1_mask, const BS& r3_mask, const BS& c0_mask,
        const Rem3* c0_ptr, uint32_t c0_cnt
    ) {
        int x23 = -(g[3] + g[8] + g[18] + g[23]);
        if (!in_box(x23)) return;
        uint16_t px23 = (uint16_t)(x23 + offset);
        if (!adj_x22.has(px23)) return;
        if (!ws.adj_mask[cand11 + offset].has(px23)) return;
        if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) return;

        BS m17 = m16;
        m17.set(px23);
        int d17 = (d16 + 8 >= min_dist) ? d16 : m17.popcount();
        if (d17 + 8 < min_dist) return;

        g[11] = cand11;
        g[13] = (int16_t)x23;
        check_middle_and_finish(g, m17, d17, r1_mask, r3_mask, c0_mask, c0_ptr, c0_cnt);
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

        uint8_t* __restrict__ elem_adj_ptr = ws.elem_adj;
        uint8_t* __restrict__ adj4_ptr = ws.adj4;
        const int32_t* __restrict__ row_off_ptr = ws.row_off.data();
        const uint32_t* __restrict__ pair_off_ptr = ws.pair_off.data();
        const Rem3* __restrict__ pair_data_ptr = ws.pair_data.data();
        const BS* __restrict__ adj_mask_ptr = ws.adj_mask.data();
        const uint32_t* __restrict__ by1_off_ptr = ws.by1_off.data();
        const uint32_t* __restrict__ by1_data_ptr = ws.by1_data.data();
        const Tuple5* __restrict__ tuples_ptr = tuples.data();

        auto get_pair_fast = [&](int px, int py, uint32_t& count) -> const Rem3* {
            if (px > py) std::swap(px, py);
            int pid = row_off_ptr[px] + py;
            uint32_t st = pair_off_ptr[pid];
            count = pair_off_ptr[pid + 1] - st;
            return pair_data_ptr + st;
        };

        auto rem3_has_adj_fast = [&](const Rem3& r) -> bool {
            return (elem_adj_ptr[r.pa] | elem_adj_ptr[r.pb] | elem_adj_ptr[r.pc]) != 0;
        };

        auto rem3_matches_3masks_fast = [&](const Rem3& r, const BS& m1, const BS& m2) -> bool {
            uint32_t f3 = (uint32_t)elem_adj_ptr[r.pa]
                        | ((uint32_t)elem_adj_ptr[r.pb] << 1)
                        | ((uint32_t)elem_adj_ptr[r.pc] << 2);
            if (!f3) return false;
            uint32_t f1 = (uint32_t)m1.has(r.pa) | ((uint32_t)m1.has(r.pb) << 1) | ((uint32_t)m1.has(r.pc) << 2);
            if (!f1) return false;
            uint32_t f2 = (uint32_t)m2.has(r.pa) | ((uint32_t)m2.has(r.pb) << 1) | ((uint32_t)m2.has(r.pc) << 2);
            if (!f2) return false;
            return MATCH3_LUT[(f1 << 6) | (f2 << 3) | f3] != 0;
        };

        auto build_line_mask_fast = [&](const Rem3* ptr, uint32_t cnt, BS& out_mask) -> bool {
            uint32_t k = 0;
            for (; k < cnt; ++k) {
                if (rem3_has_adj_fast(ptr[k])) break;
            }
            if (k == cnt) return false;
            out_mask = BS::zero();
            out_mask.set(ptr[k].pa); out_mask.set(ptr[k].pb); out_mask.set(ptr[k].pc);
            for (++k; k < cnt; ++k) {
                const Rem3& r = ptr[k];
                if (rem3_has_adj_fast(r)) {
                    out_mask.set(r.pa); out_mask.set(r.pb); out_mask.set(r.pc);
                }
            }
            return true;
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

        for (int x22 = 0; x22 <= M; ++x22) {
            g[12] = (int16_t)x22;
            uint16_t px22 = (uint16_t)(x22 + offset);
            uint32_t d0_s = by1_off_ptr[px22];
            uint32_t d0_e = by1_off_ptr[px22 + 1];
            uint32_t nc = d0_e - d0_s;
            if (nc == 0) continue;

            const BS& adj_x22 = adj_mask_ptr[px22];
            expand_adj1_avx2(adj_x22, elem_adj_ptr, range);

            ws.cands.resize(nc);
            CandHot* __restrict__ cands_mut_ptr = ws.cands.data();
            for (uint32_t i = 0; i < nc; ++i) {
                const auto& t = tuples_ptr[by1_data_ptr[d0_s + i]];
                int ri = 0;
                bool skipped = false;
                for (int k = 0; k < 5; ++k) {
                    if (!skipped && t.v[k] == x22) { skipped = true; continue; }
                    cands_mut_ptr[i].p[ri++] = (uint16_t)(t.v[k] + offset);
                }
            }
            std::sort(ws.cands.begin(), ws.cands.end(), [](const CandHot& a, const CandHot& b) {
                if (a.p[0] != b.p[0]) return a.p[0] < b.p[0];
                if (a.p[1] != b.p[1]) return a.p[1] < b.p[1];
                if (a.p[2] != b.p[2]) return a.p[2] < b.p[2];
                return a.p[3] < b.p[3];
            });
            int max_p = 0;
            for (size_t i = 0; i < nc; ++i) if (ws.cands[i].p[3] > max_p) max_p = ws.cands[i].p[3];
            int chunk_hi = (max_p >> 5) + 1;

            ws.cand_masks.resize(nc);
            for (size_t i = 0; i < nc; ++i) {
                BS rm = BS::zero();
                rm.set(ws.cands[i].p[0]);
                rm.set(ws.cands[i].p[1]);
                rm.set(ws.cands[i].p[2]);
                rm.set(ws.cands[i].p[3]);
                ws.cand_masks[i] = rm;
            }

            if (nc + 16 > ws.ok_i1.size()) {
                ws.ok_i1.resize(nc + 16);
                ws.ok_bits.resize(nc + 16);
                ws.ok_m16.resize(nc + 16);
            }

            const CandHot* __restrict__ cands_ptr = ws.cands.data();
            const BS* __restrict__ cand_masks_ptr = ws.cand_masks.data();
            uint16_t* __restrict__ ok_i1_ptr = ws.ok_i1.data();
            uint8_t* __restrict__ ok_bits_ptr = ws.ok_bits.data();
            uint16_t* __restrict__ ok_m16_ptr = ws.ok_m16.data();

            size_t start_i1 = 0;

            for (size_t i0 = 0; i0 < nc; ++i0) {
                const CandHot& c0 = cands_ptr[i0];
                uint16_t px00 = c0.p[0];
                g[0] = (int16_t)px00 - offset;

                while (start_i1 < nc && cands_ptr[start_i1].p[0] < px00) ++start_i1;
                if (start_i1 >= nc) break;

                int chunk_lo = cands_ptr[start_i1].p[0] >> 5;
                if (chunk_lo < chunk_hi) {
                    expand_adj4_avx2(
                        adj_mask_ptr[c0.p[0]], adj_mask_ptr[c0.p[1]],
                        adj_mask_ptr[c0.p[2]], adj_mask_ptr[c0.p[3]],
                        adj4_ptr, chunk_lo, chunk_hi
                    );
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

                const BS& c0_mask = cand_masks_ptr[i0];
                const int32_t r_px00 = row_off_ptr[px00];

                for (int ik = 0; ik < n_ok; ++ik) {
                    size_t i1 = ok_i1_ptr[ik];
                    uint8_t ok_b = ok_bits_ptr[ik];
                    uint16_t m16 = ok_m16_ptr[ik];
                    const CandHot& c1 = cands_ptr[i1];

                    BS m9 = c0_mask | cand_masks_ptr[i1];
                    m9.set(px22);
                    int d9 = m9.popcount();
                    if (d9 + 16 < min_dist) continue;

                    uint32_t mk0 = m16 & 0xFu;
                    uint32_t mk1 = (m16 >> 4) & 0xFu;
                    uint32_t mk2 = (m16 >> 8) & 0xFu;
                    uint32_t mk3 = (m16 >> 12) & 0xFu;
                    bool ok1 = (ok_b & 1) != 0, ok2 = (ok_b & 2) != 0, ok3 = (ok_b & 4) != 0;
                    uint32_t needed_corners = (ok3 ? (mk0 & mk3) : 0u) | (ok2 ? (mk0 & mk2) : 0u) | (ok1 ? (mk0 & mk1) : 0u);

                    uint32_t r0_ok_mask = 0;
                    uint32_t c0_ok_mask = 0;
                    const Rem3* c0_ptrs[4]{};
                    uint32_t c0_cnts[4]{};

                    for (int j = 0; j < 4; ++j) {
                        if (needed_corners & (1u << j)) {
                            __builtin_prefetch(&pair_off_ptr[r_px00 + c1.p[j]], 0, 1);
                        }
                    }

                    for (int j = 0; j < 4; ++j) {
                        if (!(needed_corners & (1u << j))) continue;
                        int pid = r_px00 + c1.p[j];
                        uint32_t s = pair_off_ptr[pid];
                        uint32_t cnt = pair_off_ptr[pid + 1] - s;
                        const Rem3* ptr = pair_data_ptr + s;

                        if (j < 3) {
                            bool any_ok = false;
                            for (uint32_t k = 0; k < cnt; ++k) {
                                if (rem3_has_adj_fast(ptr[k])) { any_ok = true; break; }
                            }
                            if (any_ok) {
                                r0_ptrs[j] = ptr;
                                r0_cnts[j] = cnt;
                                r0_ok_mask |= (1u << j);
                                if (j >= 1) {
                                    c0_ok_mask |= (1u << j);
                                    c0_ptrs[j] = ptr;
                                    c0_cnts[j] = cnt;
                                }
                            }
                        } else {
                            if (!r0_ok_mask) break;
                            c0_ptrs[3] = ptr;
                            c0_cnts[3] = cnt;
                            bool any_c0 = false;
                            for (uint32_t k = 0; k < cnt; ++k) {
                                if (rem3_has_adj_fast(ptr[k])) { any_c0 = true; break; }
                            }
                            if (any_c0) c0_ok_mask |= (1u << 3);
                        }
                    }
                    if (!r0_ok_mask || !c0_ok_mask) continue;

                    static constexpr int k24_g6[4]  = {0, 2, 1, 1};
                    static constexpr int k24_g18[4] = {0, 3, 3, 2};
                    uint32_t mk_arr[4] = {mk0, mk1, mk2, mk3};
                    bool ok_arr[4] = {false, ok1, ok2, ok3};

                    uint16_t seen_d0[3][3]{};
                    int n_seen_d0 = 0;

                    for (int k24 = 3; k24 >= 1; --k24) {
                        if (!ok_arr[k24]) continue;
                        int ka = k24_g6[k24];
                        int kb = k24_g18[k24];

                        uint16_t px44 = c0.p[k24];
                        uint16_t pg6_p = c0.p[ka];
                        uint16_t pg18_p = c0.p[kb];

                        bool d0_dup = false;
                        for (int q = 0; q < n_seen_d0; ++q) {
                            if (seen_d0[q][0] == pg6_p && seen_d0[q][1] == pg18_p && seen_d0[q][2] == px44) {
                                d0_dup = true; break;
                            }
                        }
                        if (d0_dup) continue;
                        seen_d0[n_seen_d0][0] = pg6_p;
                        seen_d0[n_seen_d0][1] = pg18_p;
                        seen_d0[n_seen_d0][2] = px44;
                        n_seen_d0++;

                        uint32_t m_k = mk0 & mk_arr[k24];
                        uint32_t m_in = mk_arr[ka] & mk_arr[kb];

                        uint32_t m_r0_k = m_k & r0_ok_mask;
                        uint32_t m_c0_k = m_k & c0_ok_mask;
                        if (!m_r0_k || !m_c0_k || __builtin_popcount(m_r0_k | m_c0_k) < 2) continue;

                        uint32_t u_packed = K24_USABLE_LUT[((m_r0_k & 0x7u) << 7) | (((m_c0_k >> 1) & 0x7u) << 4) | m_in];
                        uint32_t usable_i04 = u_packed & 0xFu;
                        uint32_t usable_i40 = u_packed >> 4;
                        if (!usable_i04 || !usable_i40) continue;

                        g[24] = (int16_t)px44 - offset;
                        g[6]  = (int16_t)pg6_p - offset;
                        g[18] = (int16_t)pg18_p - offset;

                        uint32_t valid_i04_mask = 0;
                        uint32_t valid_i40_mask = 0;
                        const Rem3* c4_ptrs[3]{};
                        uint32_t c4_cnts[3]{};

                        for (int j = 0; j < 4; ++j) {
                            bool need_c4 = (usable_i04 & (1u << j)) != 0;
                            bool need_r4 = (usable_i40 & (1u << j)) != 0;
                            if (!need_c4 && !need_r4) continue;

                            uint32_t cnt;
                            const Rem3* ptr = get_pair_fast(c1.p[j], px44, cnt);
                            bool any_ok = false;
                            for (uint32_t k = 0; k < cnt; ++k) {
                                if (rem3_has_adj_fast(ptr[k])) { any_ok = true; break; }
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
                                    valid_i04_mask |= (1u << j);
                                }
                            } else {
                                uint32_t rem = 0xFu << (j + 1);
                                if (!(valid_i04_mask | (usable_i04 & rem))) break;
                                if (!(valid_i40_mask | (usable_i40 & rem))) break;
                            }
                        }
                        if (!valid_i04_mask || !valid_i40_mask) continue;

                        uint16_t seen_pairs[6][2]{};
                        int n_seen_pairs = 0;

                        for (int i04 = 0; i04 < 3; ++i04) {
                            if (!(valid_i04_mask & (1u << i04))) continue;
                            g[4] = (int16_t)c1.p[i04] - offset;
                            const Rem3* r0_base_ptr = r0_ptrs[i04];
                            uint32_t r0_base_n = r0_cnts[i04];
                            const Rem3* c4_ptr = c4_ptrs[i04];
                            uint32_t c4_cnt = c4_cnts[i04];

                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                if (!(valid_i40_mask & (1u << i40))) continue;
                                int other[2], ok_idx = 0;
                                for (int q = 0; q < 4; ++q) if (q != i04 && q != i40) other[ok_idx++] = q;
                                if (!(m_in & (1u << other[0])) || !(m_in & (1u << other[1]))) continue;

                                uint16_t p4 = c1.p[i04];
                                uint16_t p20 = c1.p[i40];
                                bool pdup = false;
                                for (int q = 0; q < n_seen_pairs; ++q) {
                                    if (seen_pairs[q][0] == p4 && seen_pairs[q][1] == p20) { pdup = true; break; }
                                }
                                if (pdup) continue;
                                seen_pairs[n_seen_pairs][0] = p4;
                                seen_pairs[n_seen_pairs][1] = p20;
                                n_seen_pairs++;

                                g[20] = (int16_t)p20 - offset;
                                const Rem3* r4_base_ptr = r4_ptrs[i40];
                                uint32_t r4_base_n = r4_cnts[i40];
                                const Rem3* c0_base_ptr = c0_ptrs[i40];
                                uint32_t c0_base_cnt = c0_cnts[i40];

                                uint16_t px_o0 = c1.p[other[0]];
                                uint16_t px_o1 = c1.p[other[1]];
                                int16_t o0 = (int16_t)px_o0 - offset;
                                int16_t o1 = (int16_t)px_o1 - offset;
                                int n_sw_in = (px_o0 == px_o1) ? 1 : 2;
                                skels += n_sw_in;

                                // Lazy get_pair_fast + early bmask short-circuit
                                BS m_6_o0, m_o0_18, m_6_o1, m_o1_18;
                                uint32_t n_6_o0, n_o0_18;
                                const Rem3* p_6_o0 = get_pair_fast(pg6_p, px_o0, n_6_o0);
                                if (!build_line_mask_fast(p_6_o0, n_6_o0, m_6_o0)) continue;
                                const Rem3* p_o0_18 = get_pair_fast(px_o0, pg18_p, n_o0_18);
                                if (!build_line_mask_fast(p_o0_18, n_o0_18, m_o0_18)) continue;

                                if (n_sw_in == 2) {
                                    uint32_t n_6_o1, n_o1_18;
                                    const Rem3* p_6_o1 = get_pair_fast(pg6_p, px_o1, n_6_o1);
                                    if (!build_line_mask_fast(p_6_o1, n_6_o1, m_6_o1)) continue;
                                    const Rem3* p_o1_18 = get_pair_fast(px_o1, pg18_p, n_o1_18);
                                    if (!build_line_mask_fast(p_o1_18, n_o1_18, m_o1_18)) continue;
                                } else {
                                    m_6_o1 = m_6_o0;
                                    m_o1_18 = m_o0_18;
                                }

                                for (int sw = 0; sw < n_sw_in; ++sw) {
                                    g[8]  = sw ? o1 : o0;
                                    g[16] = sw ? o0 : o1;

                                    const BS& c1_mask = sw ? m_6_o0 : m_6_o1;
                                    const BS& r1_mask = sw ? m_6_o1 : m_6_o0;
                                    const BS& c3_mask = sw ? m_o1_18 : m_o0_18;
                                    const BS& r3_mask = sw ? m_o0_18 : m_o1_18;

                                    uint32_t r0_n = 0;
                                    const Rem3* r0_valid_ptr = nullptr;
                                    if (r0_base_n <= 256) {
                                        for (uint32_t k = 0; k < r0_base_n; ++k) {
                                            if (rem3_matches_3masks_fast(r0_base_ptr[k], c1_mask, c3_mask)) {
                                                r0_skel_stack[r0_n++] = r0_base_ptr[k];
                                            }
                                        }
                                        r0_valid_ptr = r0_skel_stack;
                                    } else {
                                        ws.r0_skel_heap.clear();
                                        for (uint32_t k = 0; k < r0_base_n; ++k) {
                                            if (rem3_matches_3masks_fast(r0_base_ptr[k], c1_mask, c3_mask)) {
                                                ws.r0_skel_heap.push_back(r0_base_ptr[k]);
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
                                            if (rem3_matches_3masks_fast(r4_base_ptr[k], c1_mask, c3_mask)) {
                                                r4_skel_stack[r4_n++] = r4_base_ptr[k];
                                            }
                                        }
                                        r4_valid_ptr = r4_skel_stack;
                                    } else {
                                        ws.r4_skel_heap.clear();
                                        for (uint32_t k = 0; k < r4_base_n; ++k) {
                                            if (rem3_matches_3masks_fast(r4_base_ptr[k], c1_mask, c3_mask)) {
                                                ws.r4_skel_heap.push_back(r4_base_ptr[k]);
                                            }
                                        }
                                        r4_n = (uint32_t)ws.r4_skel_heap.size();
                                        r4_valid_ptr = ws.r4_skel_heap.data();
                                    }
                                    if (r4_n == 0) continue;

                                    bool c4_ok = false;
                                    for (uint32_t k = 0; k < c4_cnt; ++k) {
                                        if (rem3_matches_3masks_fast(c4_ptr[k], r1_mask, r3_mask)) {
                                            c4_ok = true;
                                            break;
                                        }
                                    }
                                    if (!c4_ok) continue;

                                    BS c0_mask = BS::zero();
                                    uint32_t c0_n = 0;
                                    const Rem3* c0_ptr = nullptr;
                                    if (c0_base_cnt <= 256) {
                                        for (uint32_t k = 0; k < c0_base_cnt; ++k) {
                                            const Rem3& r = c0_base_ptr[k];
                                            if (rem3_matches_3masks_fast(r, r1_mask, r3_mask)) {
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
                                            if (rem3_matches_3masks_fast(r, r1_mask, r3_mask)) {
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
                                                if (idx1 > 0 && r0p[idx1] == r0p[idx1 - 1]) continue;
                                                uint16_t px01 = r0p[idx1];
                                                if (!c1_mask.has(px01)) continue;

                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;
                                                uint16_t pva = r0p[idx_a], pvb = r0p[idx_b];
                                                bool ab_ok = (elem_adj_ptr[pva] != 0) && c3_mask.has(pvb);
                                                bool ba_ok = (pva != pvb) && (elem_adj_ptr[pvb] != 0) && c3_mask.has(pva);
                                                if (!ab_ok && !ba_ok) continue;

                                                int16_t x01 = (int16_t)px01 - offset;
                                                int s3 = x01 + sum_6_16;
                                                int q3 = x01 * x01 + sq_6_16;
                                                int disc = 2 * (S2 - q3) - s3 * s3;
                                                int d = sq.isqrt_nonneg(disc);
                                                if (d < 0) continue;
                                                if ((((-s3) - d) & 1) != 0) continue;
                                                int x_lo = (-s3 - d) / 2;
                                                int x_hi = (-s3 + d) / 2;
                                                int n_dir = (x_lo == x_hi) ? 1 : 2;

                                                for (int dir = 0; dir < n_dir; ++dir) {
                                                    int cand21 = dir ? x_hi : x_lo;
                                                    int cand11 = dir ? x_lo : x_hi;
                                                    if (!in_box(cand21) || !in_box(cand11)) continue;
                                                    uint16_t pcand21 = (uint16_t)(cand21 + offset);
                                                    uint16_t pcand11 = (uint16_t)(cand11 + offset);
                                                    if (!other_elem_mask.has(pcand21)) continue;
                                                    if (!elem_adj_ptr[pcand11]) continue;

                                                    BS m14 = m9;
                                                    m14.set(r0.pa); m14.set(r0.pb); m14.set(r0.pc);
                                                    m14.set(pcand11);
                                                    m14.set(pcand21);
                                                    int d14 = (d9 + 11 >= min_dist) ? d9 : m14.popcount();
                                                    if (d14 + 11 < min_dist) continue;

                                                    g[1]  = x01;
                                                    g[21] = (int16_t)cand21;

                                                    for (uint32_t ir4 = 0; ir4 < r4_n; ++ir4) {
                                                        const Rem3& r4 = r4_valid_ptr[ir4];
                                                        uint16_t rem4[2];
                                                        if (r4.pa == pcand21) { rem4[0] = r4.pb; rem4[1] = r4.pc; }
                                                        else if (r4.pb == pcand21) { rem4[0] = r4.pa; rem4[1] = r4.pc; }
                                                        else if (r4.pc == pcand21) { rem4[0] = r4.pa; rem4[1] = r4.pb; }
                                                        else continue;

                                                        bool r4_01 = (elem_adj_ptr[rem4[0]] != 0) && c3_mask.has(rem4[1]);
                                                        bool r4_10 = (rem4[0] != rem4[1]) && (elem_adj_ptr[rem4[1]] != 0) && c3_mask.has(rem4[0]);
                                                        if (!r4_01 && !r4_10) continue;

                                                        BS m16 = m14;
                                                        m16.set(rem4[0]);
                                                        m16.set(rem4[1]);
                                                        int d16 = (d14 + 9 >= min_dist) ? d14 : m16.popcount();
                                                        if (d16 + 9 < min_dist) continue;

                                                        for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                            if (sw0 ? !ba_ok : !ab_ok) continue;
                                                            g[2] = (int16_t)(sw0 ? pvb : pva) - offset;
                                                            g[3] = (int16_t)(sw0 ? pva : pvb) - offset;

                                                            for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                                if (sw4 ? !r4_10 : !r4_01) continue;
                                                                g[22] = (int16_t)(sw4 ? rem4[1] : rem4[0]) - offset;
                                                                g[23] = (int16_t)(sw4 ? rem4[0] : rem4[1]) - offset;
                                                                finish_from_r0_r4(g, m16, d16, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n);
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
                                                if (idx1 > 0 && r4p[idx1] == r4p[idx1 - 1]) continue;
                                                uint16_t px41 = r4p[idx1];
                                                if (!c1_mask.has(px41)) continue;

                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;
                                                uint16_t pva = r4p[idx_a], pvb = r4p[idx_b];
                                                bool ab_ok = (elem_adj_ptr[pva] != 0) && c3_mask.has(pvb);
                                                bool ba_ok = (pva != pvb) && (elem_adj_ptr[pvb] != 0) && c3_mask.has(pva);
                                                if (!ab_ok && !ba_ok) continue;

                                                int16_t x41 = (int16_t)px41 - offset;
                                                int s3 = x41 + sum_6_16;
                                                int q3 = x41 * x41 + sq_6_16;
                                                int disc = 2 * (S2 - q3) - s3 * s3;
                                                int d = sq.isqrt_nonneg(disc);
                                                if (d < 0) continue;
                                                if ((((-s3) - d) & 1) != 0) continue;
                                                int x_lo = (-s3 - d) / 2;
                                                int x_hi = (-s3 + d) / 2;
                                                int n_dir = (x_lo == x_hi) ? 1 : 2;

                                                for (int dir = 0; dir < n_dir; ++dir) {
                                                    int cand01 = dir ? x_hi : x_lo;
                                                    int cand11 = dir ? x_lo : x_hi;
                                                    if (!in_box(cand01) || !in_box(cand11)) continue;
                                                    uint16_t pcand01 = (uint16_t)(cand01 + offset);
                                                    uint16_t pcand11 = (uint16_t)(cand11 + offset);
                                                    if (!other_elem_mask.has(pcand01)) continue;
                                                    if (!elem_adj_ptr[pcand11]) continue;

                                                    BS m14 = m9;
                                                    m14.set(r4.pa); m14.set(r4.pb); m14.set(r4.pc);
                                                    m14.set(pcand11);
                                                    m14.set(pcand01);
                                                    int d14 = (d9 + 11 >= min_dist) ? d9 : m14.popcount();
                                                    if (d14 + 11 < min_dist) continue;

                                                    g[21] = x41;
                                                    g[1]  = (int16_t)cand01;

                                                    for (uint32_t ir0 = 0; ir0 < r0_n; ++ir0) {
                                                        const Rem3& r0 = r0_valid_ptr[ir0];
                                                        uint16_t rem0_2[2];
                                                        if (r0.pa == pcand01) { rem0_2[0] = r0.pb; rem0_2[1] = r0.pc; }
                                                        else if (r0.pb == pcand01) { rem0_2[0] = r0.pa; rem0_2[1] = r0.pc; }
                                                        else if (r0.pc == pcand01) { rem0_2[0] = r0.pa; rem0_2[1] = r0.pb; }
                                                        else continue;

                                                        bool r0_01 = (elem_adj_ptr[rem0_2[0]] != 0) && c3_mask.has(rem0_2[1]);
                                                        bool r0_10 = (rem0_2[0] != rem0_2[1]) && (elem_adj_ptr[rem0_2[1]] != 0) && c3_mask.has(rem0_2[0]);
                                                        if (!r0_01 && !r0_10) continue;

                                                        BS m16 = m14;
                                                        m16.set(rem0_2[0]);
                                                        m16.set(rem0_2[1]);
                                                        int d16 = (d14 + 9 >= min_dist) ? d14 : m16.popcount();
                                                        if (d16 + 9 < min_dist) continue;

                                                        for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                            if (sw4 ? !ba_ok : !ab_ok) continue;
                                                            g[22] = (int16_t)(sw4 ? pvb : pva) - offset;
                                                            g[23] = (int16_t)(sw4 ? pva : pvb) - offset;

                                                            for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                                if (sw0 ? !r0_10 : !r0_01) continue;
                                                                g[2] = (int16_t)(sw0 ? rem0_2[1] : rem0_2[0]) - offset;
                                                                g[3] = (int16_t)(sw0 ? rem0_2[0] : rem0_2[1]) - offset;
                                                                finish_from_r0_r4(g, m16, d16, (int16_t)cand11, adj_x22, r1_mask, r3_mask, c0_mask, c0_ptr, c0_n);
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

struct AllWorkspaces {
    Workspace<4> ws4;
    Workspace<8> ws8;
    Workspace<10> ws10;
    Workspace<12> ws12;
    Workspace<14> ws14;
};

template <int NWORDS>
static void run_s2_step(
    int m_eff, int s2, int min_dist, const SqTable& sq, Workspace<NWORDS>& ws, std::vector<Tuple5>&& pre_tuples,
    uint64_t& total_skels, uint64_t& total_nodes, uint64_t& total_sols,
    uint64_t total_dist[26], int first_s2_by_dist[26], int& global_max_dist,
    std::ofstream& fout, bool write_out
) {
    V0DistinctSolverV9<NWORDS> solver(m_eff, s2, min_dist, sq, ws, std::move(pre_tuples));
    solver.solve();
    total_skels += solver.skels;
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
        if (write_out) {
            fout << s2 << " " << d;
            for (int q = 0; q < 25; ++q) fout << " " << h.second[q];
            fout << "\n";
        }
    }
    if (solver.max_dist_seen > global_max_dist) global_max_dist = solver.max_dist_seen;
}

int main(int argc, char** argv) {
    AllWorkspaces aws;
    int force_nwords = 0;
    std::vector<std::string> args;
    args.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--force-nwords" && i + 1 < argc) {
            force_nwords = std::atoi(argv[++i]);
        } else {
            args.push_back(a);
        }
    }

    if (args.size() >= 2 && args[1] == "--self-test") {
        SqTable sq;
        sq.init(5000);

        // Test 1: S2=10, min_dist=1 (36 solutions) on NWORDS=4, 12, and 14
        {
            std::vector<std::vector<Tuple5>> batch;
            generate_batch_tuples_repeats(10, 10, 10, batch);
            V0DistinctSolverV9<4> s10(10, 10, 1, sq, aws.ws4, std::move(batch[0]));
            s10.solve();
            std::cout << "SELF_TEST S2=10 NWORDS=4 min_dist=1: tuples=" << s10.tuples.size()
                      << " skels=" << s10.skels << " nodes=" << s10.nodes << " sols=" << s10.solutions << "\n";
            if (s10.solutions != 36) { std::cout << "SELF_TEST_FAIL\n"; return 1; }

            std::vector<std::vector<Tuple5>> batch12;
            generate_batch_tuples_repeats(10, 10, 383, batch12);
            V0DistinctSolverV9<12> s10_w12(383, 10, 1, sq, aws.ws12, std::move(batch12[0]));
            s10_w12.solve();
            std::cout << "SELF_TEST S2=10 NWORDS=12 min_dist=1: tuples=" << s10_w12.tuples.size()
                      << " skels=" << s10_w12.skels << " nodes=" << s10_w12.nodes << " sols=" << s10_w12.solutions << "\n";
            if (s10_w12.solutions != 36 || s10_w12.skels != s10.skels || s10_w12.nodes != s10.nodes) {
                std::cout << "SELF_TEST_FAIL\n"; return 1;
            }

            std::vector<std::vector<Tuple5>> batch14;
            generate_batch_tuples_repeats(10, 10, 447, batch14);
            V0DistinctSolverV9<14> s10_w14(447, 10, 1, sq, aws.ws14, std::move(batch14[0]));
            s10_w14.solve();
            std::cout << "SELF_TEST S2=10 NWORDS=14 min_dist=1: tuples=" << s10_w14.tuples.size()
                      << " skels=" << s10_w14.skels << " nodes=" << s10_w14.nodes << " sols=" << s10_w14.solutions << "\n";
            if (s10_w14.solutions != 36 || s10_w14.skels != s10.skels || s10_w14.nodes != s10.nodes) {
                std::cout << "SELF_TEST_FAIL\n"; return 1;
            }
        }

        // Test 2: S2 in [1202, 2000], min_dist=15 (exact match to v6: skels=1434122, nodes=751484, sols=2, first_15=1346)
        {
            std::vector<std::vector<Tuple5>> batch;
            generate_batch_tuples_repeats(1202, 2000, 63, batch);
            uint64_t ts = 0, tn = 0, tsol = 0, tdist[26]{};
            int first[26]{}, gmax = 0;
            std::ofstream dummy;
            for (int s2 = 1202; s2 <= 2000; s2 += 2) {
                int m_eff = std::min(63, compute_B_repeats(s2));
                run_s2_step<4>(m_eff, s2, 15, sq, aws.ws4, std::move(batch[(s2 - 1202) >> 1]), ts, tn, tsol, tdist, first, gmax, dummy, false);
            }
            std::cout << "SELF_TEST [1202, 2000] min_dist=15: skels=" << ts << " nodes=" << tn
                      << " sols=" << tsol << " first_15=" << first[15] << " max_dist=" << gmax << "\n";
            if (first[15] != 1346 || gmax != 15 || tsol != 2 || tn != 751484 || ts != 1434122) {
                std::cout << "SELF_TEST_FAIL\n";
                return 1;
            }
        }

        std::cout << "SELF_TEST_PASS\n";
        return 0;
    }

    int M = 447;
    int s2_start = 175002;
    int s2_end = 177000;
    int min_dist = 16;
    std::string out_path;
    if (args.size() >= 5) {
        M = std::atoi(args[1].c_str());
        s2_start = std::atoi(args[2].c_str());
        s2_end = std::atoi(args[3].c_str());
        min_dist = std::atoi(args[4].c_str());
    }
    if (args.size() >= 6) out_path = args[5];
    if (s2_start % 2 != 0) ++s2_start;

    SqTable sq;
    sq.init(2 * s2_end + 100);

    auto t0 = std::chrono::steady_clock::now();
    uint64_t total_skels = 0, total_nodes = 0, total_sols = 0;
    uint64_t total_dist[26]{};
    int global_max_dist = 0;
    int first_s2_by_dist[26]{};

    std::ofstream fout;
    bool write_out = !out_path.empty();
    if (write_out) fout.open(out_path);

    static constexpr int BATCH_SPAN = 1000;
    std::vector<std::vector<Tuple5>> batch;

    for (int blo = s2_start; blo <= s2_end; blo += BATCH_SPAN + 2) {
        int bhi = std::min(s2_end, blo + BATCH_SPAN);
        generate_batch_tuples_repeats(blo, bhi, M, batch);

        for (int s2 = blo; s2 <= bhi; s2 += 2) {
            int idx = (s2 - blo) >> 1;
            int B_s2 = compute_B_repeats(s2);
            int m_eff = std::min(M, B_s2);
            int nw = force_nwords;
            if (nw == 0) {
                if (m_eff <= 127) nw = 4;
                else if (m_eff <= 255) nw = 8;
                else if (m_eff <= 319) nw = 10;
                else if (m_eff <= 383) nw = 12;
                else if (m_eff <= 447) nw = 14;
                else {
                    std::cerr << "Error: m_eff=" << m_eff << " exceeds Bitset896 (447)\n";
                    return 2;
                }
            }
            if (nw == 4) {
                run_s2_step<4>(m_eff, s2, min_dist, sq, aws.ws4, std::move(batch[idx]), total_skels, total_nodes, total_sols,
                               total_dist, first_s2_by_dist, global_max_dist, fout, write_out);
            } else if (nw == 8) {
                run_s2_step<8>(m_eff, s2, min_dist, sq, aws.ws8, std::move(batch[idx]), total_skels, total_nodes, total_sols,
                               total_dist, first_s2_by_dist, global_max_dist, fout, write_out);
            } else if (nw == 10) {
                run_s2_step<10>(m_eff, s2, min_dist, sq, aws.ws10, std::move(batch[idx]), total_skels, total_nodes, total_sols,
                                total_dist, first_s2_by_dist, global_max_dist, fout, write_out);
            } else if (nw == 12) {
                run_s2_step<12>(m_eff, s2, min_dist, sq, aws.ws12, std::move(batch[idx]), total_skels, total_nodes, total_sols,
                                total_dist, first_s2_by_dist, global_max_dist, fout, write_out);
            } else if (nw == 14) {
                run_s2_step<14>(m_eff, s2, min_dist, sq, aws.ws14, std::move(batch[idx]), total_skels, total_nodes, total_sols,
                                total_dist, first_s2_by_dist, global_max_dist, fout, write_out);
            } else {
                std::cerr << "Error: unsupported --force-nwords=" << nw << "\n";
                return 2;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "DONE M<=" << M << " S2 in [" << s2_start << ", " << s2_end << "] min_dist=" << min_dist
              << " skels=" << total_skels << " nodes=" << total_nodes << " sols=" << total_sols
              << " max_dist=" << global_max_dist << " time=" << dt << "s" << std::endl;
    for (int d = min_dist; d <= 25; ++d) {
        if (total_dist[d] > 0) {
            std::cout << "  dist=" << d << ": count=" << total_dist[d] << " first_S2=" << first_s2_by_dist[d] << std::endl;
        }
    }
    return 0;
}
