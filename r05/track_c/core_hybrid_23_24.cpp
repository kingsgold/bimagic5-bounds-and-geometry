// Round 5 Track C: High-S2 True-Diagonal-Miss 23/24 (Type I & Type II) & 24/24 Exact-Core Hunter.
// Uses exact 11-line (R0..R4, C0..C4, D0) pruning from hunt_23_fast inside a beam-guided /
// randomized exact-core hunter with BitsetN<24> (1536-bit, B <= 767).
// Strictly single-threaded C++20.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

template <int NWORDS>
struct BitsetN {
    uint64_t w[NWORDS];
    static inline BitsetN zero() { BitsetN b{}; return b; }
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

using BS = BitsetN<24>; // 1536 bits => MAX_B = 767

struct Tuple5 {
    int16_t v[5];
    BS mask;
};

struct Rem3 {
    int16_t a, b, c;
};

struct CandR4 {
    int16_t rem[4];
    int16_t p[4];
    uint8_t m0, m1, m2, m3;
    BS mask;
};

struct SqTable {
    int max_val = 0;
    uint64_t qr64_mask = 0;
    std::vector<uint64_t> bits;
    std::vector<int32_t> root_tbl;

    void init(int m) {
        max_val = m;
        qr64_mask = 0;
        for (int r = 0; r < 64; ++r) qr64_mask |= (uint64_t(1) << ((r * r) & 63));
        bits.assign((m >> 6) + 2, 0);
        root_tbl.assign(m + 1, -1);
        for (int r = 0; r * r <= m; ++r) {
            int q = r * r;
            bits[q >> 6] |= (uint64_t(1) << (q & 63));
            root_tbl[q] = r;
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
        {0, 1, 2, 3, 4}, {4, 1, 2, 3, 0}, {0, 3, 2, 1, 4}, {4, 3, 2, 1, 0},
        {1, 0, 2, 4, 3}, {3, 0, 2, 4, 1}, {1, 4, 2, 0, 3}, {3, 4, 2, 0, 1}
    };
    std::array<int16_t, 25> best = g;
    bool first = true;
    int n_sgn = allow_neg ? 2 : 1;
    for (int si = 0; si < n_sgn; ++si) {
        int sgn = (si == 0) ? 1 : -1;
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
                if (first || cand < best) { best = cand; first = false; }
            }
        }
    }
    return best;
}

struct Hit23 {
    int type; // 0 = 22/24 D0-valid near-miss, 1 = Type I, 2 = Type II, 3 = 24/24
    int r_mode;
    int64_t S2;
    int K2;
    int s1_d1;
    int64_t q_d1;
    int64_t err24;
    std::array<int16_t, 25> grid;
};

struct Workspace {
    std::vector<Tuple5> tuples;
    std::vector<uint32_t> by1_cnt, by1_off, by1_write;
    std::vector<int32_t> by1_data;
    std::vector<uint32_t> counts, pair_off, write_pos;
    std::vector<int32_t> row_off;
    std::vector<Rem3> pair_data;
    std::vector<BS> adj_mask;
    std::vector<CandR4> valid_r4;
    std::vector<Rem3> c1_arr[4], c2_arr[4], c3_arr[4], c0_buf;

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

struct SolverCore {
    static constexpr int MAX_B = 24 * 32 - 1; // 767
    int r;
    int K2;
    int64_t S2X;
    int k_min, k_max;
    int B, offset, range;
    bool require_distinct25;
    const SqTable& sq;
    Workspace& ws;

    uint64_t d0_sampled = 0;
    uint64_t d0_expanded = 0;
    uint64_t nodes_r0 = 0;
    uint64_t nodes_r4 = 0;
    uint64_t d1_checks = 0;
    uint64_t d1_s1_hits = 0;
    uint64_t d1_q_hits = 0;
    uint64_t finish_calls = 0;
    uint64_t raw_t1 = 0, raw_t2 = 0, raw_24 = 0;
    std::set<std::array<int16_t, 25>> seen_t1, seen_t2, seen_24;
    std::vector<Hit23> hits;

    // Best 22/24 D0-valid near-miss (if finish_middle completes on near-miss)
    bool has_best_22 = false;
    int64_t best_22_q_err = (1LL << 60);
    Hit23 best_22{};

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

    SolverCore(int r_val, int k2_val, const SqTable& sq_ref, Workspace& ws_ref, bool distinct25 = true)
        : r(r_val), K2(k2_val), require_distinct25(distinct25), sq(sq_ref), ws(ws_ref) {
        if (r == 0) {
            S2X = K2;
            int64_t rhs = 4LL * K2 - 20;
            if (rhs < 0) { k_min = 0; k_max = -1; B = 0; offset = 0; range = 1; return; }
            double max_m2 = 0.8 * (K2 - 5);
            B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
            k_min = -B; k_max = B;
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
            std::cerr << "Error: B=" << B << " exceeds Bitset capacity (" << MAX_B << ").\n";
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
        ws.ensure(range);

        ws.tuples.clear();
        std::fill(ws.by1_cnt.begin(), ws.by1_cnt.begin() + range, 0);
        std::fill(ws.adj_mask.begin(), ws.adj_mask.begin() + range, BS::zero());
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
                if (q1 >= K2) { if (k1 >= 0) break; continue; }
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
                    if (q3 >= K2) { if (k2 >= 0) break; continue; }
                    int t_sum = s3 + r;
                    int disc = 2 * (K2 - q3) - t_sum * t_sum;
                    int d = sq.isqrt_pos(disc);
                    if (d <= 0) continue;
                    if ((((-t_sum) - d) & 1) != 0) continue;
                    int k3 = (-t_sum - d) / 2;
                    int k4 = (-t_sum + d) / 2;
                    if (k3 <= k2 || k4 > k_max) continue;

                    Tuple5 t;
                    t.v[0] = (int16_t)k0; t.v[1] = (int16_t)k1; t.v[2] = (int16_t)k2;
                    t.v[3] = (int16_t)k3; t.v[4] = (int16_t)k4;
                    t.mask = BS::zero();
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
            for (int i = 0; i < 5; ++i) ws.by1_data[ws.by1_write[t.v[i] + offset]++] = tid;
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

    inline bool rem3_disjoint(const Rem3& rm, const BS& used) const {
        return !used.has(rm.a + offset) && !used.has(rm.b + offset) && !used.has(rm.c + offset);
    }

    inline uint32_t filter_rem3(const Rem3* src, uint32_t cnt, const BS& used,
                                std::vector<Rem3>& dst, BS& elem_mask) const {
        elem_mask = BS::zero();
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
        int s1_d1_x = (r == 0) ? s1_d1_k : (5 * s1_d1_k + 5 * r);
        int64_t q_d1_x = (r == 0) ? q_d1_k : (25LL * q_d1_k + 10LL * r * s1_d1_k + 5LL * r * r);
        bool s1_ok = (s1_d1_k == -r);
        bool q_ok  = (q_d1_k == K2);

        if (s1_ok && q_ok) {
            ++raw_24;
            auto canon = canonicalize_g32(arr, r == 0);
            if (seen_24.insert(canon).second) {
                hits.push_back({3, r, S2X, K2, 0, S2X, 0, canon});
                std::cout << "FOUND_24_24 mode_r=" << r << " S2=" << S2X << "\n";
                std::cout.flush();
            }
        } else if (s1_ok) {
            ++raw_t1;
            auto canon = canonicalize_g32(arr, r == 0);
            if (seen_t1.insert(canon).second) {
                hits.push_back({1, r, S2X, K2, 0, q_d1_x, std::abs(q_d1_x - S2X), canon});
                std::cout << "FOUND_23_TYPE1 mode_r=" << r << " S2=" << S2X << " err24=" << std::abs(q_d1_x - S2X) << "\n";
                std::cout.flush();
            }
        } else if (q_ok) {
            ++raw_t2;
            auto canon = canonicalize_g32(arr, r == 0);
            if (seen_t2.insert(canon).second) {
                hits.push_back({2, r, S2X, K2, s1_d1_x, S2X, std::abs((int64_t)s1_d1_x), canon});
                std::cout << "FOUND_23_TYPE2 mode_r=" << r << " S2=" << S2X << " err24=" << std::abs((int64_t)s1_d1_x) << "\n";
                std::cout.flush();
            }
        } else {
            int64_t q_err = std::abs(q_d1_x - S2X);
            if (!has_best_22 || q_err < best_22_q_err) {
                has_best_22 = true;
                best_22_q_err = q_err;
                best_22 = {0, r, S2X, K2, s1_d1_x, q_d1_x, q_err, canonicalize_g32(arr, r == 0)};
            }
        }
    }

    inline void finish_middle(
        int16_t g[25], const BS& used_after_c1c3,
        const Rem3* c2_valid, uint32_t c2_n,
        const Rem3* c0_valid, uint32_t c0_n,
        int s1_d1_k, int q_d1_k
    ) {
        ++finish_calls;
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

        const BS& adj_g6  = ws.adj_mask[g[6] + offset];
        const BS& adj_g18 = ws.adj_mask[g[18] + offset];
        const BS& adj_g8  = ws.adj_mask[g[8] + offset];
        const BS& adj_g16 = ws.adj_mask[g[16] + offset];
        const BS adj_r1 = adj_g6 & adj_g8;
        const BS adj_r3 = adj_g18 & adj_g16;

        BS used_r2 = used_after_c1c3;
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

            BS used_c2 = used_r2;
            used_c2.set(rem_c2[0] + offset);
            used_c2.set(rem_c2[1] + offset);

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                if (sw_c2 ? !c2_1_ok : !c2_0_ok) continue;
                g[7] = rem_c2[sw_c2]; g[17] = rem_c2[1 - sw_c2];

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
                            g[5] = rem_c0[sw_c0]; g[15] = rem_c0[1 - sw_c0];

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

    // Score and expand a single (t0_idx, idx22, p0) D0 core.
    // If max_r0_cap <= 0, expands exhaustively (for self-test).
    void expand_d0_core(
        int t0_idx, int idx22, int p0, int max_r0_cap, int max_r4_cap,
        std::mt19937_64* rng, bool allow_near22
    ) {
        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};
        static constexpr int perm3_all[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };

        const auto& t0 = ws.tuples[t0_idx];
        int16_t x22 = t0.v[idx22];
        int p22 = x22 + offset;
        int16_t rem0[4];
        int ri = 0;
        for (int k = 0; k < 5; ++k) if (k != idx22) rem0[ri++] = t0.v[k];
        int16_t x00 = rem0[0];
        int p00 = x00 + offset;
        uint32_t r0_s = ws.by1_off[p00], r0_e = ws.by1_off[p00 + 1];
        if (r0_s == r0_e) return;

        int16_t g[25]{};
        g[12] = x22;
        g[0] = x00;
        g[6]  = rem0[perm3_lt[p0][0]];
        g[18] = rem0[perm3_lt[p0][1]];
        g[24] = rem0[perm3_lt[p0][2]];

        int pg6 = g[6] + offset, pg18 = g[18] + offset, pg24 = g[24] + offset;
        uint32_t r4_s = ws.by1_off[pg24], r4_e = ws.by1_off[pg24 + 1];
        if (r4_s == r4_e) return;

        const BS& adj_x22 = ws.adj_mask[p22];
        const BS& adj_x00 = ws.adj_mask[p00];
        const BS& adj_g6  = ws.adj_mask[pg6];
        const BS& adj_g18 = ws.adj_mask[pg18];
        const BS& adj_g24 = ws.adj_mask[pg24];

        BS used_d0 = t0.mask;
        BS used_d0_no00 = used_d0; used_d0_no00.clear(p00);
        BS used_d0_no24 = used_d0; used_d0_no24.clear(pg24);

        ws.valid_r4.clear();
        int16_t max_r4_c0 = (int16_t)(k_min - 1);
        for (uint32_t ir4 = r4_s; ir4 < r4_e; ++ir4) {
            const auto& tr4 = ws.tuples[ws.by1_data[ir4]];
            if (require_distinct25 && tr4.mask.overlaps(used_d0_no24)) continue;
            CandR4 cr4;
            int rr4 = 0;
            uint8_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
            for (int k = 0; k < 5; ++k) {
                if (tr4.v[k] != g[24]) {
                    int16_t v = tr4.v[k];
                    int pv = v + offset;
                    cr4.rem[rr4] = v; cr4.p[rr4] = (int16_t)pv;
                    if (adj_x00.has(pv)) m0 |= (uint8_t)(1u << rr4);
                    if (adj_g6.has(pv))  m1 |= (uint8_t)(1u << rr4);
                    if (adj_x22.has(pv)) m2 |= (uint8_t)(1u << rr4);
                    if (adj_g18.has(pv)) m3 |= (uint8_t)(1u << rr4);
                    ++rr4;
                }
            }
            if (!m0 || !m1 || !m2 || !m3 || ((m0 | m1 | m2 | m3) != 0xFu)) continue;
            cr4.m0 = m0; cr4.m1 = m1; cr4.m2 = m2; cr4.m3 = m3; cr4.mask = tr4.mask;
            ws.valid_r4.push_back(cr4);
            for (int k = 0; k < 4; ++k) {
                if ((m0 & (1u << k)) && cr4.rem[k] > max_r4_c0) max_r4_c0 = cr4.rem[k];
            }
        }
        if (ws.valid_r4.empty()) return;

        ++d0_expanded;

        std::vector<uint32_t> ir0_list;
        ir0_list.reserve(r0_e - r0_s);
        for (uint32_t ir0 = r0_s; ir0 < r0_e; ++ir0) ir0_list.push_back(ir0);
        if (rng && max_r0_cap > 0 && (int)ir0_list.size() > max_r0_cap) {
            std::shuffle(ir0_list.begin(), ir0_list.end(), *rng);
            ir0_list.resize(max_r0_cap);
        }

        BS c1_msk[4], c2_msk[4], c3_msk[4];
        bool c4_ok_arr[4];

        for (uint32_t ir0 : ir0_list) {
            const auto& tr0 = ws.tuples[ws.by1_data[ir0]];
            if (require_distinct25 && tr0.mask.overlaps(used_d0_no00)) continue;

            int16_t rem_r0[4];
            int rr0 = 0;
            for (int k = 0; k < 5; ++k) if (tr0.v[k] != x00) rem_r0[rr0++] = tr0.v[k];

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
            if (!mr0_1 || !mr0_2 || !mr0_3 || !mr0_4 || (mr0_1 | mr0_2 | mr0_3 | mr0_4) != 0xFu) continue;

            std::vector<int> local_r4;
            local_r4.reserve(ws.valid_r4.size());
            BS loc_r4_c1 = BS::zero(), loc_r4_c2 = BS::zero(), loc_r4_c3 = BS::zero();
            int16_t loc_max_c0 = (int16_t)(k_min - 1);

            for (int ir4_i = 0; ir4_i < (int)ws.valid_r4.size(); ++ir4_i) {
                const auto& cr4 = ws.valid_r4[ir4_i];
                if (require_distinct25 && cr4.mask.overlaps(tr0.mask)) continue;
                local_r4.push_back(ir4_i);
                for (int k = 0; k < 4; ++k) {
                    int pv = cr4.p[k];
                    if ((cr4.m0 & (1u << k)) && cr4.rem[k] > loc_max_c0) loc_max_c0 = cr4.rem[k];
                    if (cr4.m1 & (1u << k)) loc_r4_c1.set(pv);
                    if (cr4.m2 & (1u << k)) loc_r4_c2.set(pv);
                    if (cr4.m3 & (1u << k)) loc_r4_c3.set(pv);
                }
            }
            if (local_r4.empty()) continue;

            mr0_4 = 0;
            for (int k = 0; k < 4; ++k) {
                int pk = rem_r0[k] + offset;
                if (adj_g24.has(pk) && (require_distinct25 ? (rem_r0[k] < loc_max_c0) : (rem_r0[k] <= loc_max_c0))) {
                    mr0_4 |= (1u << k);
                }
            }
            if (!mr0_4 || (mr0_1 | mr0_2 | mr0_3 | mr0_4) != 0xFu) continue;

            BS used_r0 = used_d0 | tr0.mask;
            auto check_other2 = [&](int16_t u, int16_t w, const BS& adjA, const BS& adjB) -> bool {
                int pu = u + offset, pw = w + offset;
                return (adjA.has(pu) && adjB.has(pw)) || (adjA.has(pw) && adjB.has(pu));
            };
            auto filter_col_rem3 = [&](const Rem3* src, uint32_t cnt, const BS& r4_col_mask,
                                       const BS& adjA, const BS& adjB,
                                       std::vector<Rem3>& dst, BS& out_mask) {
                dst.clear();
                out_mask = BS::zero();
                for (uint32_t q = 0; q < cnt; ++q) {
                    const Rem3& rm = src[q];
                    bool ha = r4_col_mask.has(rm.a + offset);
                    bool hb = r4_col_mask.has(rm.b + offset);
                    bool hc = r4_col_mask.has(rm.c + offset);
                    if (!ha && !hb && !hc) continue;
                    if (require_distinct25 && !rem3_disjoint(rm, used_r0)) continue;
                    bool keep = false;
                    if (ha && check_other2(rm.b, rm.c, adjA, adjB)) { out_mask.set(rm.a + offset); keep = true; }
                    if (hb && check_other2(rm.a, rm.c, adjA, adjB)) { out_mask.set(rm.b + offset); keep = true; }
                    if (hc && check_other2(rm.a, rm.b, adjA, adjB)) { out_mask.set(rm.c + offset); keep = true; }
                    if (keep) dst.push_back(rm);
                }
            };

            bool any_c4 = false;
            uint32_t c4_bits = 0;
            for (int k = 0; k < 4; ++k) {
                bool ok4 = false;
                if (mr0_4 & (1u << k)) {
                    uint32_t cnt;
                    const Rem3* ptr = get_pair_begin(rem_r0[k], g[24], cnt);
                    for (uint32_t q = 0; q < cnt; ++q) {
                        const Rem3& rm = ptr[q];
                        if (require_distinct25 && !rem3_disjoint(rm, used_r0)) continue;
                        int pa = rm.a + offset, pb = rm.b + offset, pc = rm.c + offset;
                        if ((adj_g6.has(pa) && check_other2(rm.b, rm.c, adj_x22, adj_g18)) ||
                            (adj_g6.has(pb) && check_other2(rm.a, rm.c, adj_x22, adj_g18)) ||
                            (adj_g6.has(pc) && check_other2(rm.a, rm.b, adj_x22, adj_g18))) {
                            ok4 = true; break;
                        }
                    }
                }
                c4_ok_arr[k] = ok4;
                if (ok4) { any_c4 = true; c4_bits |= (1u << k); }
            }
            if (!any_c4) continue;

            bool any_assign = false;
            uint32_t need_k1 = 0, need_k2 = 0, need_k3 = 0;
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

            uint32_t c1_bits = 0, c2_bits = 0, c3_bits = 0;
            for (int k = 0; k < 4; ++k) {
                int16_t v = rem_r0[k];
                if (need_k1 & (1u << k)) {
                    uint32_t cnt1; const Rem3* p1 = get_pair_begin(v, g[6], cnt1);
                    filter_col_rem3(p1, cnt1, loc_r4_c1, adj_x22, adj_g18, ws.c1_arr[k], c1_msk[k]);
                    if (!ws.c1_arr[k].empty()) c1_bits |= (1u << k);
                } else ws.c1_arr[k].clear();
                if (need_k2 & (1u << k)) {
                    uint32_t cnt2; const Rem3* p2 = get_pair_begin(v, g[12], cnt2);
                    filter_col_rem3(p2, cnt2, loc_r4_c2, adj_g6, adj_g18, ws.c2_arr[k], c2_msk[k]);
                    if (!ws.c2_arr[k].empty()) c2_bits |= (1u << k);
                } else ws.c2_arr[k].clear();
                if (need_k3 & (1u << k)) {
                    uint32_t cnt3; const Rem3* p3 = get_pair_begin(v, g[18], cnt3);
                    filter_col_rem3(p3, cnt3, loc_r4_c3, adj_g6, adj_x22, ws.c3_arr[k], c3_msk[k]);
                    if (!ws.c3_arr[k].empty()) c3_bits |= (1u << k);
                } else ws.c3_arr[k].clear();
            }
            if (!c1_bits || !c2_bits || !c3_bits) continue;

            if (rng && max_r4_cap > 0 && (int)local_r4.size() > max_r4_cap) {
                std::shuffle(local_r4.begin(), local_r4.end(), *rng);
                local_r4.resize(max_r4_cap);
            }

            for (int i04 = 0; i04 < 4; ++i04) {
                if (!c4_ok_arr[i04]) continue;
                g[4] = rem_r0[i04];
                int o_idx[3], oi = 0;
                for (int k = 0; k < 4; ++k) if (k != i04) o_idx[oi++] = k;

                for (int pr0 = 0; pr0 < 6; ++pr0) {
                    int k1 = o_idx[perm3_all[pr0][0]]; if (ws.c1_arr[k1].empty()) continue;
                    int k2 = o_idx[perm3_all[pr0][1]]; if (ws.c2_arr[k2].empty()) continue;
                    int k3 = o_idx[perm3_all[pr0][2]]; if (ws.c3_arr[k3].empty()) continue;

                    g[1] = rem_r0[k1]; g[2] = rem_r0[k2]; g[3] = rem_r0[k3];
                    const BS& c1_mask = c1_msk[k1];
                    const BS& c2_mask = c2_msk[k2];
                    const BS& c3_mask = c3_msk[k3];
                    const auto& c1_valid = ws.c1_arr[k1];
                    const auto& c2_valid = ws.c2_arr[k2];
                    const auto& c3_valid = ws.c3_arr[k3];
                    uint32_t c1_n = (uint32_t)c1_valid.size();
                    uint32_t c2_n = (uint32_t)c2_valid.size();
                    uint32_t c3_n = (uint32_t)c3_valid.size();
                    ++nodes_r0;

                    for (int lr_idx : local_r4) {
                        const auto& cr4 = ws.valid_r4[lr_idx];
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
                        BS used_r04 = used_r0 | cr4.mask;

                        for (int i40 = 0; i40 < 4; ++i40) {
                            if (!(m0 & (1u << i40))) continue;
                            g[20] = cr4.rem[i40];
                            if (require_distinct25 ? (g[20] <= g[4]) : (g[20] < g[4])) continue;

                            int16_t r4_other[3]; int idx_4 = 0; uint32_t om_map[3];
                            for (int k = 0; k < 4; ++k) if (k != i40) {
                                r4_other[idx_4] = cr4.rem[k]; om_map[idx_4] = (1u << k); ++idx_4;
                            }
                            uint32_t c0_cnt = 0; const Rem3* c0_ptr = nullptr;
                            bool c0_loaded = false; uint32_t c0_n = 0;

                            for (int pr4 = 0; pr4 < 6; ++pr4) {
                                int p4_1 = perm3_all[pr4][0]; if (!(m1 & om_map[p4_1])) continue;
                                int p4_2 = perm3_all[pr4][1]; if (!(m2 & om_map[p4_2])) continue;
                                int p4_3 = perm3_all[pr4][2]; if (!(m3 & om_map[p4_3])) continue;
                                g[21] = r4_other[p4_1]; g[22] = r4_other[p4_2]; g[23] = r4_other[p4_3];

                                if (!c0_loaded) {
                                    c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);
                                    c0_loaded = true;
                                    if (c0_cnt == 0) break;
                                    BS c0_mask;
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

                                    BS used_c1 = used_r04;
                                    used_c1.set(rem_c1[0] + offset); used_c1.set(rem_c1[1] + offset);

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

                                        BS used_c13 = used_c1;
                                        used_c13.set(rem_c3[0] + offset); used_c13.set(rem_c3[1] + offset);

                                        int d1_base_s = g[4] + g[12] + g[20];
                                        int d1_base_q = g[4]*g[4] + g[12]*g[12] + g[20]*g[20];

                                        for (int sw1 = 0; sw1 < 2; ++sw1) {
                                            if (sw1 ? !c1_1_ok : !c1_0_ok) continue;
                                            g[11] = rem_c1[sw1]; g[16] = rem_c1[1 - sw1];

                                            for (int sw3 = 0; sw3 < 2; ++sw3) {
                                                if (sw3 ? !c3_1_ok : !c3_0_ok) continue;
                                                g[8] = rem_c3[sw3]; g[13] = rem_c3[1 - sw3];

                                                int s1_d1 = d1_base_s + g[8] + g[16];
                                                int q_d1  = d1_base_q + g[8]*g[8] + g[16]*g[16];
                                                ++d1_checks;
                                                if (s1_d1 == -r) ++d1_s1_hits;
                                                if (q_d1 == K2) ++d1_q_hits;
                                                bool call_fin = (s1_d1 == -r || q_d1 == K2);
                                                if (!call_fin && allow_near22 && std::abs(s1_d1 + r) <= 1) call_fin = true;
                                                if (!call_fin) continue;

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

    void solve_exact_all() {
        int x22_lo = (r == 0) ? 0 : k_min;
        for (int x22 = x22_lo; x22 <= k_max; ++x22) {
            int p22 = x22 + offset;
            for (uint32_t id0 = ws.by1_off[p22]; id0 < ws.by1_off[p22 + 1]; ++id0) {
                int tid = ws.by1_data[id0];
                const auto& t0 = ws.tuples[tid];
                int idx22 = -1;
                for (int k = 0; k < 5; ++k) if (t0.v[k] == x22) { idx22 = k; break; }
                for (int p0 = 0; p0 < 3; ++p0) {
                    ++d0_sampled;
                    expand_d0_core(tid, idx22, p0, -1, -1, nullptr, false);
                }
            }
        }
    }

    // Score a (t0_idx, idx22, p0) core by valid_r4.size() * r0_degree for beam selection
    int score_d0_core(int tid, int idx22, int p0) const {
        const auto& t0 = ws.tuples[tid];
        int16_t x22 = t0.v[idx22];
        int16_t rem0[4]; int ri = 0;
        for (int k = 0; k < 5; ++k) if (k != idx22) rem0[ri++] = t0.v[k];
        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};
        int16_t x00 = rem0[0];
        int16_t g6 = rem0[perm3_lt[p0][0]], g18 = rem0[perm3_lt[p0][1]], g24 = rem0[perm3_lt[p0][2]];
        int p00 = x00 + offset, pg24 = g24 + offset;
        int c00 = (int)(ws.by1_off[p00 + 1] - ws.by1_off[p00]);
        int c24 = (int)(ws.by1_off[pg24 + 1] - ws.by1_off[pg24]);
        if (c00 == 0 || c24 == 0) return 0;
        // Quick adj check count
        int r4_est = 0;
        const BS& ax22 = ws.adj_mask[x22 + offset];
        const BS& ax00 = ws.adj_mask[p00];
        const BS& ag6  = ws.adj_mask[g6 + offset];
        const BS& ag18 = ws.adj_mask[g18 + offset];
        BS used_no24 = t0.mask; used_no24.clear(pg24);
        for (uint32_t ir4 = ws.by1_off[pg24]; ir4 < ws.by1_off[pg24 + 1]; ++ir4) {
            const auto& tr4 = ws.tuples[ws.by1_data[ir4]];
            if (tr4.mask.overlaps(used_no24)) continue;
            uint8_t m0 = 0, m1 = 0, m2 = 0, m3 = 0;
            int rr = 0;
            for (int k = 0; k < 5; ++k) {
                if (tr4.v[k] == g24) continue;
                int pv = tr4.v[k] + offset;
                if (ax00.has(pv)) m0 |= (1u << rr);
                if (ag6.has(pv))  m1 |= (1u << rr);
                if (ax22.has(pv)) m2 |= (1u << rr);
                if (ag18.has(pv)) m3 |= (1u << rr);
                ++rr;
            }
            if (m0 && m1 && m2 && m3 && ((m0 | m1 | m2 | m3) == 0xFu)) ++r4_est;
        }
        return r4_est * c00;
    }

    void solve_beam_hunter(double budget_sec, uint64_t seed) {
        if (ws.tuples.empty()) return;
        std::mt19937_64 rng(seed);
        auto t_start = std::chrono::steady_clock::now();
        int n_tup = (int)ws.tuples.size();

        struct D0Cand { int tid, idx22, p0, score; };
        std::vector<D0Cand> pool;
        pool.reserve(32);

        while (true) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= budget_sec) break;

            // Sample 32 candidate D0 cores, score by valid_r4 * r0_deg, keep top 8 beam + 2 random
            pool.clear();
            for (int s = 0; s < 32; ++s) {
                int tid = (int)(rng() % n_tup);
                int idx22 = (int)(rng() % 5);
                if (r == 0 && ws.tuples[tid].v[idx22] < 0) continue;
                int p0 = (int)(rng() % 3);
                ++d0_sampled;
                int sc = score_d0_core(tid, idx22, p0);
                if (sc > 0) pool.push_back({tid, idx22, p0, sc});
            }
            if (pool.empty()) continue;

            std::sort(pool.begin(), pool.end(), [](const D0Cand& a, const D0Cand& b) {
                return a.score > b.score;
            });
            int keep = std::min((int)pool.size(), 8);
            for (int bi = 0; bi < keep; ++bi) {
                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (el2 >= budget_sec) break;
                expand_d0_core(pool[bi].tid, pool[bi].idx22, pool[bi].p0, -1, -1, &rng, true);
            }
            // Plus 2 diverse random cores from tail of pool
            for (int di = 0; di < 2 && keep + di < (int)pool.size(); ++di) {
                double el2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (el2 >= budget_sec) break;
                int ridx = keep + (int)(rng() % (pool.size() - keep));
                expand_d0_core(pool[ridx].tid, pool[ridx].idx22, pool[ridx].p0, -1, -1, &rng, true);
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
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        SqTable sq;
        sq.init(2000);
        Workspace ws;
        SolverCore s10(0, 10, sq, ws, false); s10.solve_exact_all();
        SolverCore s30(0, 30, sq, ws, false); s30.solve_exact_all();
        SolverCore s34(0, 34, sq, ws, false); s34.solve_exact_all();
        bool ok = (s10.seen_t1.size() == 29 && s10.seen_t2.size() == 10 && s10.seen_24.size() == 34 &&
                   s30.seen_t1.size() == 23 && s30.seen_t2.size() == 0  && s30.seen_24.size() == 60 &&
                   s34.seen_t1.size() == 36 && s34.seen_t2.size() == 16 && s34.seen_24.size() == 94);
        std::cout << "SELF_TEST s10=(" << s10.seen_t1.size() << "," << s10.seen_t2.size() << "," << s10.seen_24.size() << ") "
                  << "s30=(" << s30.seen_t1.size() << "," << s30.seen_t2.size() << "," << s30.seen_24.size() << ") "
                  << "s34=(" << s34.seen_t1.size() << "," << s34.seen_t2.size() << "," << s34.seen_24.size() << ")\n";
        std::cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << "\n";
        return ok ? 0 : 1;
    }

    if (argc < 4) {
        std::cerr << "Usage:\n"
                  << "  core_hybrid_23_24 --tuple-count <all|1mod5|2mod5> <s2_1> [s2_2 ...]\n"
                  << "  core_hybrid_23_24 --hunt <all|1mod5|2mod5> <budget_sec> <seed> <out_jsonl> <s2_1> [s2_2 ...]\n";
        return 1;
    }

    std::string cmd = argv[1];
    std::string mode = argv[2];
    int r = (mode == "all") ? 0 : (mode == "1mod5" ? 1 : (mode == "2mod5" ? 2 : -1));
    if (r < 0) { std::cerr << "Unknown mode: " << mode << "\n"; return 2; }

    auto to_k2 = [&](int64_t s2x) -> int {
        if (r == 0) return (int)s2x;
        return (int)((s2x + 5LL * r * r) / 25LL);
    };

    if (cmd == "--tuple-count") {
        std::vector<int64_t> s2s;
        int max_k2 = 0;
        for (int i = 3; i < argc; ++i) {
            int64_t s2x = std::atoll(argv[i]);
            s2s.push_back(s2x);
            max_k2 = std::max(max_k2, to_k2(s2x));
        }
        SqTable sq; sq.init(2 * max_k2 + 200);
        Workspace ws;
        for (int64_t s2x : s2s) {
            int k2 = to_k2(s2x);
            SolverCore sc(r, k2, sq, ws, true);
            std::cout << "TUPLE_COUNT mode=" << mode << " S2=" << s2x << " K2=" << k2
                      << " B=" << sc.B << " tuples=" << ws.tuples.size() << "\n";
        }
        return 0;
    }

    if (cmd == "--hunt" && argc >= 7) {
        double budget = std::atof(argv[3]);
        uint64_t seed = std::strtoull(argv[4], nullptr, 10);
        std::string out_jsonl = argv[5];
        std::vector<int64_t> s2s;
        int max_k2 = 0;
        for (int i = 6; i < argc; ++i) {
            int64_t s2x = std::atoll(argv[i]);
            s2s.push_back(s2x);
            max_k2 = std::max(max_k2, to_k2(s2x));
        }

        SqTable sq; sq.init(2 * max_k2 + 200);
        Workspace ws;
        std::ofstream fout;
        if (out_jsonl != "-") fout.open(out_jsonl, std::ios::out | std::ios::app);

        uint64_t tot_t1 = 0, tot_t2 = 0, tot_24 = 0, tot_r0 = 0, tot_r4 = 0, tot_d1 = 0, tot_fin = 0;
        for (size_t idx = 0; idx < s2s.size(); ++idx) {
            int64_t s2x = s2s[idx];
            int k2 = to_k2(s2x);
            auto t0 = std::chrono::steady_clock::now();
            SolverCore sc(r, k2, sq, ws, true);
            double build_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            sc.solve_beam_hunter(budget, seed + idx * 10007ULL);
            double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            tot_t1 += sc.seen_t1.size(); tot_t2 += sc.seen_t2.size(); tot_24 += sc.seen_24.size();
            tot_r0 += sc.nodes_r0; tot_r4 += sc.nodes_r4; tot_d1 += sc.d1_checks; tot_fin += sc.finish_calls;

            if (fout.is_open()) {
                for (const auto& h : sc.hits) {
                    fout << "{\"type\":" << h.type << ",\"mode\":\"" << mode << "\",\"S2\":" << h.S2
                         << ",\"K2\":" << h.K2 << ",\"s1_d1\":" << h.s1_d1 << ",\"q_d1\":" << h.q_d1
                         << ",\"err24\":" << h.err24 << ",\"grid\":" << grid_json(h.grid) << "}\n";
                }
                if (sc.has_best_22) {
                    const auto& h = sc.best_22;
                    fout << "{\"type\":0,\"mode\":\"" << mode << "\",\"S2\":" << h.S2
                         << ",\"K2\":" << h.K2 << ",\"s1_d1\":" << h.s1_d1 << ",\"q_d1\":" << h.q_d1
                         << ",\"err24\":" << h.err24 << ",\"grid\":" << grid_json(h.grid) << "}\n";
                }
                fout.flush();
            }

            std::cout << "HUNT mode=" << mode << " S2=" << s2x << " K2=" << k2 << " B=" << sc.B
                      << " tuples=" << ws.tuples.size() << " build=" << build_sec << "s"
                      << " d0_samp=" << sc.d0_sampled << " d0_exp=" << sc.d0_expanded
                      << " nr0=" << sc.nodes_r0 << " nr4=" << sc.nodes_r4
                      << " d1_chk=" << sc.d1_checks << " d1_s1=" << sc.d1_s1_hits << " d1_q=" << sc.d1_q_hits
                      << " fin=" << sc.finish_calls
                      << " t1=" << sc.seen_t1.size() << " t2=" << sc.seen_t2.size() << " e24=" << sc.seen_24.size();
            if (sc.has_best_22) std::cout << " best22_qerr=" << sc.best_22_q_err << "(s1=" << sc.best_22.s1_d1 << ")";
            std::cout << " dt=" << total_sec << "s\n";
        }
        std::cout << "HUNT_SUMMARY mode=" << mode << " targets=" << s2s.size()
                  << " tot_nr0=" << tot_r0 << " tot_nr4=" << tot_r4
                  << " tot_d1=" << tot_d1 << " tot_fin=" << tot_fin
                  << " tot_t1=" << tot_t1 << " tot_t2=" << tot_t2 << " tot_24=" << tot_24 << "\n";
        return 0;
    }

    return 1;
}
