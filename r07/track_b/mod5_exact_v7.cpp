// Round 7 Track B: Unified 5-not-div-S1 Exact Single-Threaded C++20 Solver (mod5_exact_v7.cpp)
//
// Any integer 5x5 bimagic square with 5 not dividing S1 lifts via X = +-(5A - S1 J) to:
//   x_{i,j} = 5 * k_{i,j} + r,  r in {1, 2}
// with:
//   sum k_i = -r,  sum k_i^2 = K2,  S2(X) = 25 * K2 - 5 * r^2
//   r = 1: K2 odd  (S2(X) === 20 mod 50)
//   r = 2: K2 even (S2(X) === 30 mod 50)
//
// Lossless upgrades over r06/track_b/mod5_exact_v6.cpp (ported from r06/track_d/general_s2_fast_v7.cpp):
//   - Compact 8-byte CandHot { uint16_t p[4] } separated from cold BitsetN cand_masks
//   - Reordered i1 filter: 4-bit k24-first pre-check (ok3 | ok2 | ok1) BEFORE distinctness
//     check, used_d01 construction, and r0/c0 pair lookups
//   - needed_corners restriction + direct get_pair_begin_p on pre-shifted indices
//   - rem3_has_adj-first filter in r0/c0/r4/c4 and build_line_mask; sparse-first 3-mask check
//     before disjointness in c4/c0
//   - Adaptive BitsetN<NWORDS>: Bitset256/512/640/768 (NWORDS=12, B_k <= 383 covering K2 <= 181,604
//     where B_k <= 381) + Bitset1024 (NWORDS=16, B_k <= 511)

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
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
    std::vector<uint32_t> by1_cnt, by1_off, by1_write;
    std::vector<int32_t> by1_data;
    std::vector<uint32_t> counts, pair_off, write_pos;
    std::vector<int32_t> row_off;
    std::vector<Rem3> pair_data;
    std::vector<BS> adj_mask;
    std::vector<CandHot> cands;
    std::vector<BS> cand_masks;
    std::vector<Rem3> r0_heap[3], r4_heap[4], c0_heap, r0_skel_heap, r4_skel_heap;

    void ensure(int range) {
        int num_pairs = range * (range - 1) / 2;
        if ((int)by1_cnt.size() < range) {
            by1_cnt.resize(range);
            by1_off.resize(range + 1);
            by1_write.resize(range);
            row_off.resize(range);
            adj_mask.resize(range);
        }
        if ((int)counts.size() < num_pairs) {
            counts.resize(num_pairs);
            pair_off.resize(num_pairs + 1);
            write_pos.resize(num_pairs);
        }
    }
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
        ws.ensure(range);

        ws.tuples = std::move(pre_tuples);
        std::fill(ws.by1_cnt.begin(), ws.by1_cnt.begin() + range, 0);
        std::fill(ws.adj_mask.begin(), ws.adj_mask.begin() + range, BS::zero());
        for (int px = 0; px < range; ++px) {
            ws.row_off[px] = px * (2 * range - px - 1) / 2 - px - 1;
        }
        int num_pairs = range * (range - 1) / 2;
        std::fill(ws.counts.begin(), ws.counts.begin() + num_pairs, 0);

        for (const auto& t : ws.tuples) {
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
                    uint16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = (uint16_t)(t.v[k] + offset);
                    int pid = ws.row_off[pi] + pj;
                    ws.pair_data[ws.write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline bool rem3_disjoint(const Rem3& rm, const BS& used) const {
        return !used.has(rm.pa) && !used.has(rm.pb) && !used.has(rm.pc);
    }

    inline bool rem3_has_adj(const Rem3& rm, const BS& adj) const {
        return adj.has(rm.pa) || adj.has(rm.pb) || adj.has(rm.pc);
    }

    inline void mark_rem3(BS& used, const Rem3& rm) const {
        used.set(rm.pa);
        used.set(rm.pb);
        used.set(rm.pc);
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

    inline bool build_line_mask(const Rem3* ptr, uint32_t cnt, const BS& used, const BS& adj_x22, BS& out_mask) const {
        out_mask = BS::zero();
        bool any = false;
        if (require_distinct25) {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& rm = ptr[k];
                if (rem3_has_adj(rm, adj_x22) && rem3_disjoint(rm, used)) {
                    out_mask.set(rm.pa);
                    out_mask.set(rm.pb);
                    out_mask.set(rm.pc);
                    any = true;
                }
            }
        } else {
            for (uint32_t k = 0; k < cnt; ++k) {
                const Rem3& rm = ptr[k];
                if (rem3_has_adj(rm, adj_x22)) {
                    out_mask.set(rm.pa);
                    out_mask.set(rm.pb);
                    out_mask.set(rm.pc);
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

    void solve() {
        if (ws.tuples.empty()) return;
        int16_t g[25]{};

        Rem3 r0_stack[3][256];
        Rem3 r4_stack[4][256];
        Rem3 c0_stack[256];
        Rem3 r0_skel_stack[256];
        Rem3 r4_skel_stack[256];
        const Rem3* r0_ptrs[3]{};
        uint32_t r0_cnts[3]{};
        const Rem3* r4_ptrs[4]{};
        uint32_t r4_cnts[4]{};

        // No negation symmetry for mod 5 (r=1,2), so k22 spans full [k_min, k_max].
        for (int k22 = k_min; k22 <= k_max; ++k22) {
            uint16_t p22 = (uint16_t)(k22 + offset);
            uint32_t d0_s = ws.by1_off[p22];
            uint32_t d0_e = ws.by1_off[p22 + 1];
            uint32_t d0_n = d0_e - d0_s;
            if (require_distinct25 && d0_n < 2) continue;
            if (d0_n == 0) continue;

            g[12] = (int16_t)k22;
            const BS& adj_x22 = ws.adj_mask[p22];

            ws.cands.resize(d0_n);
            for (uint32_t i = 0; i < d0_n; ++i) {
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

            size_t nc = ws.cands.size();
            ws.cand_masks.resize(nc);
            for (size_t i = 0; i < nc; ++i) {
                BS rm = BS::zero();
                rm.set(ws.cands[i].p[0]);
                rm.set(ws.cands[i].p[1]);
                rm.set(ws.cands[i].p[2]);
                rm.set(ws.cands[i].p[3]);
                ws.cand_masks[i] = rm;
            }

            size_t start_i1 = 0;

            for (size_t i0 = 0; i0 < nc; ++i0) {
                const CandHot c0 = ws.cands[i0];
                uint16_t px00 = c0.p[0];
                g[0] = (int16_t)px00 - offset;

                if (require_distinct25) {
                    while (start_i1 < nc && ws.cands[start_i1].p[0] <= px00) ++start_i1;
                } else {
                    while (start_i1 < nc && ws.cands[start_i1].p[0] < px00) ++start_i1;
                }
                if (start_i1 >= nc) break;

                const BS& c0_mask = ws.cand_masks[i0];
                const BS& adj_p0 = ws.adj_mask[px00];
                const BS& adj_p1 = ws.adj_mask[c0.p[1]];
                const BS& adj_p2 = ws.adj_mask[c0.p[2]];
                const BS& adj_p3 = ws.adj_mask[c0.p[3]];

                for (size_t i1 = start_i1; i1 < nc; ++i1) {
                    const CandHot c1 = ws.cands[i1];
                    const uint16_t p0 = c1.p[0], p1 = c1.p[1], p2 = c1.p[2], p3 = c1.p[3];

                    if (require_distinct25 &&
                        (c0_mask.has(p0) || c0_mask.has(p1) || c0_mask.has(p2) || c0_mask.has(p3))) continue;

                    uint32_t mk0 = (uint32_t)adj_p0.has(p0)
                                 | ((uint32_t)adj_p0.has(p1) << 1)
                                 | ((uint32_t)adj_p0.has(p2) << 2)
                                 | ((uint32_t)adj_p0.has(p3) << 3);
                    if ((mk0 & (mk0 - 1)) == 0) continue;

                    uint32_t mk1 = (uint32_t)adj_p1.has(p0)
                                 | ((uint32_t)adj_p1.has(p1) << 1)
                                 | ((uint32_t)adj_p1.has(p2) << 2)
                                 | ((uint32_t)adj_p1.has(p3) << 3);
                    uint32_t mk2 = (uint32_t)adj_p2.has(p0)
                                 | ((uint32_t)adj_p2.has(p1) << 1)
                                 | ((uint32_t)adj_p2.has(p2) << 2)
                                 | ((uint32_t)adj_p2.has(p3) << 3);
                    uint32_t mk3 = (uint32_t)adj_p3.has(p0)
                                 | ((uint32_t)adj_p3.has(p1) << 1)
                                 | ((uint32_t)adj_p3.has(p2) << 2)
                                 | ((uint32_t)adj_p3.has(p3) << 3);

                    uint32_t m_k3 = mk0 & mk3, m_in3 = mk1 & mk2;
                    uint32_t m_k2 = mk0 & mk2, m_in2 = mk1 & mk3;
                    uint32_t m_k1 = mk0 & mk1, m_in1 = mk2 & mk3;

                    bool ok3 = ((m_k3 | m_in3) == 0xFu) && (m_k3 & (m_k3 - 1)) && (m_in3 & (m_in3 - 1));
                    bool ok2 = ((m_k2 | m_in2) == 0xFu) && (m_k2 & (m_k2 - 1)) && (m_in2 & (m_in2 - 1));
                    bool ok1 = ((m_k1 | m_in1) == 0xFu) && (m_k1 & (m_k1 - 1)) && (m_in1 & (m_in1 - 1));
                    if (!(ok3 | ok2 | ok1)) continue;

                    uint32_t needed_corners = (ok3 ? m_k3 : 0u) | (ok2 ? m_k2 : 0u) | (ok1 ? m_k1 : 0u);

                    BS used_d01 = c0_mask | ws.cand_masks[i1];
                    used_d01.set(p22);

                    uint32_t r0_ok_mask = 0;
                    uint32_t c0_ok_mask = 0;
                    const Rem3* c0_ptrs[4]{};
                    uint32_t c0_cnts[4]{};

                    for (int j = 0; j < 4; ++j) {
                        if (!(needed_corners & (1u << j))) continue;
                        uint32_t cnt;
                        const Rem3* ptr = get_pair_begin_p(px00, c1.p[j], cnt);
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
                                        if (rem3_has_adj(ptr[k], adj_x22) && rem3_disjoint(ptr[k], used_d01)) {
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
                                ws.r0_heap[j].clear();
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22) && rem3_disjoint(ptr[k], used_d01)) {
                                            any_c0 = true;
                                            ws.r0_heap[j].push_back(ptr[k]);
                                        }
                                    }
                                } else {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22)) {
                                            any_c0 = true;
                                            ws.r0_heap[j].push_back(ptr[k]);
                                        }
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
                                    if (rem3_has_adj(ptr[k], adj_x22) && rem3_disjoint(ptr[k], used_d01)) {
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

                        for (int j = 0; j < 4; ++j) {
                            if (!(m_k & (1u << j))) continue;
                            bool need_c4 = (m_r0_k & (1u << j)) != 0;
                            bool need_r4 = (m_c0_k & (1u << j)) != 0;
                            if (!need_c4 && !need_r4) continue;

                            uint32_t cnt;
                            const Rem3* ptr = get_pair_begin_p(c1.p[j], px44, cnt);

                            if (need_c4) {
                                c4_ptrs[j] = ptr;
                                c4_cnts[j] = cnt;
                                bool c4_ok = false;
                                if (require_distinct25) {
                                    for (uint32_t k = 0; k < cnt; ++k) {
                                        if (rem3_has_adj(ptr[k], adj_x22) && rem3_disjoint(ptr[k], used_d01)) {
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
                                            if (rem3_has_adj(ptr[k], adj_x22) && rem3_disjoint(ptr[k], used_d01)) {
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
                                            if (rem3_has_adj(ptr[k], adj_x22) && rem3_disjoint(ptr[k], used_d01)) {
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

                                g[20] = (int16_t)c1.p[i40] - offset;
                                const Rem3* r4_base_ptr = r4_ptrs[i40];
                                uint32_t r4_base_n = r4_cnts[i40];
                                const Rem3* c0_base_ptr = c0_ptrs[i40];
                                uint32_t c0_base_cnt = c0_cnts[i40];

                                skels_checked += 2;
                                uint16_t po0 = c1.p[other[0]];
                                uint16_t po1 = c1.p[other[1]];
                                int16_t o0 = (int16_t)po0 - offset;
                                int16_t o1 = (int16_t)po1 - offset;

                                uint32_t n_6_o0, n_6_o1, n_o0_18, n_o1_18;
                                const Rem3* p_6_o0 = get_pair_begin_p(pg6, po0, n_6_o0);
                                if (n_6_o0 == 0) continue;
                                const Rem3* p_o0_18 = get_pair_begin_p(po0, pg18, n_o0_18);
                                if (n_o0_18 == 0) continue;
                                const Rem3* p_6_o1 = get_pair_begin_p(pg6, po1, n_6_o1);
                                if (n_6_o1 == 0) continue;
                                const Rem3* p_o1_18 = get_pair_begin_p(po1, pg18, n_o1_18);
                                if (n_o1_18 == 0) continue;

                                BS m_6_o0, m_6_o1, m_o0_18, m_o1_18;
                                if (!build_line_mask(p_6_o0, n_6_o0, used_d01, adj_x22, m_6_o0)) continue;
                                if (!build_line_mask(p_o0_18, n_o0_18, used_d01, adj_x22, m_o0_18)) continue;
                                if (!build_line_mask(p_6_o1, n_6_o1, used_d01, adj_x22, m_6_o1)) continue;
                                if (!build_line_mask(p_o1_18, n_o1_18, used_d01, adj_x22, m_o1_18)) continue;

                                for (int sw = 0; sw < 2; ++sw) {
                                    g[8]  = sw ? o1 : o0;
                                    g[16] = sw ? o0 : o1;

                                    const BS& c1_mask = sw ? m_6_o0 : m_6_o1;
                                    const BS& r1_mask = sw ? m_6_o1 : m_6_o0;
                                    const BS& c3_mask = sw ? m_o1_18 : m_o0_18;
                                    const BS& r3_mask = sw ? m_o0_18 : m_o1_18;

                                    // 1. Pre-filtered r0 (sparse masks checked first)
                                    uint32_t r0_n = 0;
                                    const Rem3* r0_valid_ptr = nullptr;
                                    if (r0_base_n <= 256) {
                                        for (uint32_t k = 0; k < r0_base_n; ++k) {
                                            if (rem3_matches_3masks(r0_base_ptr[k], c1_mask, c3_mask, adj_x22)) {
                                                r0_skel_stack[r0_n++] = r0_base_ptr[k];
                                            }
                                        }
                                        r0_valid_ptr = r0_skel_stack;
                                    } else {
                                        ws.r0_skel_heap.clear();
                                        for (uint32_t k = 0; k < r0_base_n; ++k) {
                                            if (rem3_matches_3masks(r0_base_ptr[k], c1_mask, c3_mask, adj_x22)) {
                                                ws.r0_skel_heap.push_back(r0_base_ptr[k]);
                                            }
                                        }
                                        r0_n = (uint32_t)ws.r0_skel_heap.size();
                                        r0_valid_ptr = ws.r0_skel_heap.data();
                                    }
                                    if (r0_n == 0) continue;

                                    // 2. Pre-filtered r4
                                    uint32_t r4_n = 0;
                                    const Rem3* r4_valid_ptr = nullptr;
                                    if (r4_base_n <= 256) {
                                        for (uint32_t k = 0; k < r4_base_n; ++k) {
                                            if (rem3_matches_3masks(r4_base_ptr[k], c1_mask, c3_mask, adj_x22)) {
                                                r4_skel_stack[r4_n++] = r4_base_ptr[k];
                                            }
                                        }
                                        r4_valid_ptr = r4_skel_stack;
                                    } else {
                                        ws.r4_skel_heap.clear();
                                        for (uint32_t k = 0; k < r4_base_n; ++k) {
                                            if (rem3_matches_3masks(r4_base_ptr[k], c1_mask, c3_mask, adj_x22)) {
                                                ws.r4_skel_heap.push_back(r4_base_ptr[k]);
                                            }
                                        }
                                        r4_n = (uint32_t)ws.r4_skel_heap.size();
                                        r4_valid_ptr = ws.r4_skel_heap.data();
                                    }
                                    if (r4_n == 0) continue;

                                    // 3. Early-exit c4 check (sparse 3-masks before disjointness)
                                    bool c4_ok = false;
                                    for (uint32_t k = 0; k < c4_cnt; ++k) {
                                        const Rem3& rm = c4_ptr[k];
                                        if (rem3_matches_3masks(rm, r1_mask, r3_mask, adj_x22)) {
                                            if (!require_distinct25 || rem3_disjoint(rm, used_d01)) {
                                                c4_ok = true;
                                                break;
                                            }
                                        }
                                    }
                                    if (!c4_ok) continue;

                                    // 4. Build c0_mask and c0_ptr (sparse 3-masks before disjointness)
                                    BS c0_mask = BS::zero();
                                    uint32_t c0_n = 0;
                                    const Rem3* c0_ptr = nullptr;
                                    if (c0_base_cnt <= 256) {
                                        for (uint32_t k = 0; k < c0_base_cnt; ++k) {
                                            const Rem3& rm = c0_base_ptr[k];
                                            if (rem3_matches_3masks(rm, r1_mask, r3_mask, adj_x22)) {
                                                if (require_distinct25 && !rem3_disjoint(rm, used_d01)) continue;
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
                                            if (rem3_matches_3masks(rm, r1_mask, r3_mask, adj_x22)) {
                                                if (require_distinct25 && !rem3_disjoint(rm, used_d01)) continue;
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
                                                                if (!ws.adj_mask[pg2].has(pg22)) continue;
                                                                if (!ws.adj_mask[pg3].has(pg23)) continue;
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
                                                                if (!ws.adj_mask[pg2].has(pg22)) continue;
                                                                if (!ws.adj_mask[pg3].has(pg23)) continue;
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

    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        sq.init(20000);
        Workspace<4> ws256;
        Workspace<8> ws512;
        Workspace<10> ws640;
        Workspace<12> ws768;
        Workspace<16> ws1024;

        auto run_test = [&](int r, int k2) {
            std::vector<std::vector<Tuple5>> b1, b2, b3, b4, b5;
            generate_batch_tuples_mod5(r, k2, k2, b1);
            generate_batch_tuples_mod5(r, k2, k2, b2);
            generate_batch_tuples_mod5(r, k2, k2, b3);
            generate_batch_tuples_mod5(r, k2, k2, b4);
            generate_batch_tuples_mod5(r, k2, k2, b5);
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
            return std::tuple<size_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t>{
                s4.ws.tuples.size(), s4.solutions, s8.solutions, s10.solutions, s12.solutions, s16.solutions
            };
        };

        auto [t1_15, sol1_15_4, sol1_15_8, sol1_15_10, sol1_15_12, sol1_15_16] = run_test(1, 15);
        auto [t2_18, sol2_18_4, sol2_18_8, sol2_18_10, sol2_18_12, sol2_18_16] = run_test(2, 18);
        auto [t1_45, sol1_45_4, sol1_45_8, sol1_45_10, sol1_45_12, sol1_45_16] = run_test(1, 45);
        auto [t2_48, sol2_48_4, sol2_48_8, sol2_48_10, sol2_48_12, sol2_48_16] = run_test(2, 48);

        std::cout << "SELF_TEST r=1 K2=15 (S2X=370): tuples=" << t1_15
                  << " sols256=" << sol1_15_4 << " sols512=" << sol1_15_8
                  << " sols640=" << sol1_15_10 << " sols768=" << sol1_15_12
                  << " sols1024=" << sol1_15_16 << "\n";
        std::cout << "SELF_TEST r=2 K2=18 (S2X=430): tuples=" << t2_18
                  << " sols256=" << sol2_18_4 << " sols512=" << sol2_18_8
                  << " sols640=" << sol2_18_10 << " sols768=" << sol2_18_12
                  << " sols1024=" << sol2_18_16 << "\n";
        std::cout << "SELF_TEST r=1 K2=45 (S2X=1120): tuples=" << t1_45
                  << " sols256=" << sol1_45_4 << " sols512=" << sol1_45_8
                  << " sols640=" << sol1_45_10 << " sols768=" << sol1_45_12
                  << " sols1024=" << sol1_45_16 << "\n";
        std::cout << "SELF_TEST r=2 K2=48 (S2X=1180): tuples=" << t2_48
                  << " sols256=" << sol2_48_4 << " sols512=" << sol2_48_8
                  << " sols640=" << sol2_48_10 << " sols768=" << sol2_48_12
                  << " sols1024=" << sol2_48_16 << "\n";

        bool ok = (t1_15 == 1 && sol1_15_4 == 60 && sol1_15_8 == 60 && sol1_15_10 == 60 && sol1_15_12 == 60 && sol1_15_16 == 60) &&
                  (t2_18 == 1 && sol2_18_4 == 60 && sol2_18_8 == 60 && sol2_18_10 == 60 && sol2_18_12 == 60 && sol2_18_16 == 60) &&
                  (sol1_45_4 == sol1_45_8 && sol1_45_8 == sol1_45_10 && sol1_45_10 == sol1_45_12 && sol1_45_12 == sol1_45_16 && sol1_45_4 == 60) &&
                  (sol2_48_4 == sol2_48_8 && sol2_48_8 == sol2_48_10 && sol2_48_10 == sol2_48_12 && sol2_48_12 == sol2_48_16 && sol2_48_4 == 60);
        std::cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }

    if (argc < 4) {
        std::cerr << "Usage: mod5_exact_v7 <1mod5|2mod5> <s2x_start> <s2x_end> [print_every]\n";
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
    Workspace<4> ws256;
    Workspace<8> ws512;
    Workspace<10> ws640;
    Workspace<12> ws768;
    Workspace<16> ws1024;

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
            if (B_k <= 127) {
                found = run_one_k2<4>(mode, r, k2, sq, ws256, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (B_k <= 255) {
                found = run_one_k2<8>(mode, r, k2, sq, ws512, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (B_k <= 319) {
                found = run_one_k2<10>(mode, r, k2, sq, ws640, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (B_k <= 383) {
                found = run_one_k2<12>(mode, r, k2, sq, ws768, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else if (B_k <= 511) {
                found = run_one_k2<16>(mode, r, k2, sq, ws1024, std::move(batch[idx]), log_it, true, total_skels, total_nodes, total_tuples);
            } else {
                std::cerr << "Error: B_k=" << B_k << " exceeds Bitset1024 capacity (511).\n";
                return 2;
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
