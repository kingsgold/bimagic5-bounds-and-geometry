// Round 5 Track B: Upgraded Single-Threaded C++20 Enumerator for
// Exact 25-distinct 23/24 (Type I & Type II) and 24/24 5x5 Bimagic Squares (hunt_23_v2.cpp).
//
// Modes:
//   all   : 5 | S1 (zero-sum x in [-B, B], S2 even, x22 >= 0 by negation symmetry)
//   1mod5 : 5 not| S1, x = 5k + 1 (sum k = -1, sum k^2 = K2 odd, S2X === 20 mod 50, k22 in [k_min, k_max])
//   2mod5 : 5 not| S1, x = 5k + 2 (sum k = -2, sum k^2 = K2 even, S2X === 30 mod 50, k22 in [k_min, k_max])
//
// Supports either range <s2_start> <s2_end> OR --s2-list <file> (one S2 per line).
// Adaptive BitsetN<NWORDS>: Bitset256 (B<=127), Bitset512 (B<=255), Bitset768 (B<=383, S2<=184k), Bitset1024 (B<=511).
//
// Upgrades over r04/track_b/hunt_23_fast.cpp:
//   - Pre-filtered g[20] candidates via C0 (adj_x22, adj_g6, adj_g18) ONCE per (D0, R0)
//   - Precomputed col_tbl[range] & (m1,m2,m3) byte tables per (D0, R0) eliminating 3x Bitset::overlaps + 12x has() inside (i04, pr0)
//   - Pre-filtered C0, C1, C2, C3 candidate pairs at nr4 entry + R2 adjacency check on (g[11], g[13])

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

template <int NWORDS>
struct Tuple5T {
    int16_t v[5];
    BitsetN<NWORDS> mask;
};

struct Rem3 {
    int16_t a, b, c;
};

struct Pair2 {
    int16_t a, b;
};

template <int NWORDS>
struct CandR4T {
    int16_t rem[4];
    int16_t p[4];
    uint8_t m0, m1, m2, m3;
    BitsetN<NWORDS> mask; // full 5-element mask (including g[24])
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

template <int NWORDS>
static void generate_tuples_single(int r, int K2, int offset, const SqTable& sq, std::vector<Tuple5T<NWORDS>>& out) {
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
                Tuple5T<NWORDS> t;
                t.v[0] = (int16_t)k0;
                t.v[1] = (int16_t)k1;
                t.v[2] = (int16_t)k2;
                t.v[3] = (int16_t)k3;
                t.v[4] = (int16_t)k4;
                t.mask = BitsetN<NWORDS>::zero();
                for (int i = 0; i < 5; ++i) t.mask.set(t.v[i] + offset);
                out.push_back(t);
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
    int type; // 0 = 22/24 (D0 valid, D1 free), 1 = Type I, 2 = Type II, 3 = 24/24
    int r_mode;
    int64_t S2;
    int K2;
    int s1_d1;
    int64_t q_d1;
    int64_t err24;
    std::array<int16_t, 25> grid;
};

template <int NWORDS>
struct Workspace23 {
    using BS = BitsetN<NWORDS>;
    std::vector<Tuple5T<NWORDS>> tuples;
    std::vector<uint32_t> by1_cnt, by1_off, by1_write;
    std::vector<int32_t> by1_data;
    std::vector<uint32_t> counts, pair_off, write_pos;
    std::vector<int32_t> row_off;
    std::vector<Rem3> pair_data;
    std::vector<BS> adj_mask;
    std::vector<CandR4T<NWORDS>> valid_r4;
    std::vector<Rem3> c1_arr[4], c2_arr[4], c3_arr[4], c0_buf;
    std::vector<Pair2> c1_pairs, c3_pairs, c2_pairs;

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
struct Solver23V2 {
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

    Solver23V2(int r_val, int k2_val, const SqTable& sq_ref, Workspace23<NWORDS>& ws_ref,
               bool distinct25 = true, bool d1_free = false)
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

        generate_tuples_single<NWORDS>(r, K2, offset, sq, ws.tuples);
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

    inline bool rem3_disjoint(const Rem3& rm, const BS& used) const {
        return !used.has(rm.a + offset) && !used.has(rm.b + offset) && !used.has(rm.c + offset);
    }

    inline bool rem3_matches_3masks(const Rem3& rm, const BS& m1, const BS& m2, const BS& m3) const {
        int pa = rm.a + offset, pb = rm.b + offset, pc = rm.c + offset;
        if (m1.has(pa) && ((m2.has(pb) && m3.has(pc)) || (m2.has(pc) && m3.has(pb)))) return true;
        if (m1.has(pb) && ((m2.has(pa) && m3.has(pc)) || (m2.has(pc) && m3.has(pa)))) return true;
        if (m1.has(pc) && ((m2.has(pa) && m3.has(pb)) || (m2.has(pb) && m3.has(pa)))) return true;
        return false;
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

        for (uint32_t ic2 = 0; ic2 < c2_pairs_n; ++ic2) {
            int16_t x7 = c2_pairs_ptr[ic2].a;
            int16_t x17 = c2_pairs_ptr[ic2].b;
            if (require_distinct25 && (used_r2.has(x7 + offset) || used_r2.has(x17 + offset))) continue;
            if (!adj_r1.has(x7 + offset) || !adj_r3.has(x17 + offset)) continue;

            g[7] = x7;
            g[17] = x17;
            BS used_c2 = used_r2;
            used_c2.set(x7 + offset);
            used_c2.set(x17 + offset);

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

    void solve() {
        if (ws.tuples.empty()) return;
        int16_t g[25]{};

        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};
        static constexpr int perm3_all[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };

        BS c1_msk[4], c2_msk[4], c3_msk[4];
        bool c4_ok_arr[4];

        int x22_lo = (r == 0) ? 0 : k_min;
        for (int x22 = x22_lo; x22 <= k_max; ++x22) {
            int p22 = x22 + offset;
            uint32_t d0_s = ws.by1_off[p22];
            uint32_t d0_e = ws.by1_off[p22 + 1];
            if (d0_s == d0_e) continue;

            g[12] = (int16_t)x22;
            const BS& adj_x22 = ws.adj_mask[p22];

            for (uint32_t id0 = d0_s; id0 < d0_e; ++id0) {
                const auto& t0 = ws.tuples[ws.by1_data[id0]];
                const BS& used_d0 = t0.mask;
                int16_t rem0[4];
                int ri = 0;
                for (int k = 0; k < 5; ++k) if (t0.v[k] != x22) rem0[ri++] = t0.v[k];
                int16_t x00 = rem0[0];
                g[0] = x00;
                int p00 = x00 + offset;
                const BS& adj_x00 = ws.adj_mask[p00];

                uint32_t r0_s = ws.by1_off[p00];
                uint32_t r0_e = ws.by1_off[p00 + 1];
                if (r0_s == r0_e) continue;

                BS used_d0_no00 = used_d0;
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

                    const BS& adj_g6  = ws.adj_mask[pg6];
                    const BS& adj_g18 = ws.adj_mask[pg18];
                    const BS& adj_g24 = ws.adj_mask[pg24];

                    BS used_d0_no24 = used_d0;
                    used_d0_no24.clear(pg24);

                    ws.valid_r4.clear();
                    int16_t max_r4_c0 = (int16_t)(k_min - 1);

                    for (uint32_t ir4 = r4_s; ir4 < r4_e; ++ir4) {
                        const auto& tr4 = ws.tuples[ws.by1_data[ir4]];
                        if (require_distinct25 && tr4.mask.overlaps(used_d0_no24)) continue;
                        CandR4T<NWORDS> cr4;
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
                            if ((m0 & (1u << k)) && cr4.rem[k] > max_r4_c0) max_r4_c0 = cr4.rem[k];
                        }
                    }
                    if (ws.valid_r4.empty()) continue;

                    for (uint32_t ir0 = r0_s; ir0 < r0_e; ++ir0) {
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
                        if (!mr0_1 || !mr0_2 || !mr0_3 || !mr0_4) continue;
                        if ((mr0_1 | mr0_2 | mr0_3 | mr0_4) != 0xFu) continue;

                        int local_r4_idx[512];
                        uint32_t local_r4_n = 0;
                        std::vector<int> local_r4_heap;
                        bool use_heap_r4 = (ws.valid_r4.size() > 512);
                        BS loc_r4_c1 = BS::zero();
                        BS loc_r4_c2 = BS::zero();
                        BS loc_r4_c3 = BS::zero();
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

                        BS used_r0 = used_d0 | tr0.mask;

                        mr0_4 = 0;
                        for (int k = 0; k < 4; ++k) {
                            int pk = rem_r0[k] + offset;
                            if (adj_g24.has(pk) && (require_distinct25 ? (rem_r0[k] < loc_max_c0) : (rem_r0[k] <= loc_max_c0))) {
                                mr0_4 |= (1u << k);
                            }
                        }
                        if (!mr0_4 || (mr0_1 | mr0_2 | mr0_3 | mr0_4) != 0xFu) continue;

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
                                c1_msk[k] = BS::zero();
                            }
                            if (need_k2 & (1u << k)) {
                                uint32_t cnt2;
                                const Rem3* p2 = get_pair_begin(v, g[12], cnt2);
                                filter_col_rem3(p2, cnt2, loc_r4_c2, adj_g6, adj_g18, ws.c2_arr[k], c2_msk[k]);
                                if (!ws.c2_arr[k].empty()) c2_bits |= (1u << k);
                            } else {
                                ws.c2_arr[k].clear();
                                c2_msk[k] = BS::zero();
                            }
                            if (need_k3 & (1u << k)) {
                                uint32_t cnt3;
                                const Rem3* p3 = get_pair_begin(v, g[18], cnt3);
                                filter_col_rem3(p3, cnt3, loc_r4_c3, adj_g6, adj_x22, ws.c3_arr[k], c3_msk[k]);
                                if (!ws.c3_arr[k].empty()) c3_bits |= (1u << k);
                            } else {
                                ws.c3_arr[k].clear();
                                c3_msk[k] = BS::zero();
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

                                    BS used_r04 = used_r0 | cr4.mask;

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
                                                ws.c0_buf.clear();
                                                for (uint32_t q = 0; q < c0_cnt; ++q) {
                                                    const Rem3& rm = c0_ptr[q];
                                                    if (require_distinct25 && !rem3_disjoint(rm, used_r04)) continue;
                                                    if (rem3_matches_3masks(rm, adj_x22, adj_g6, adj_g18)) {
                                                        ws.c0_buf.push_back(rm);
                                                    }
                                                }
                                                c0_n = (uint32_t)ws.c0_buf.size();
                                                if (c0_n == 0) break;
                                            }
                                            if (c0_n == 0) break;

                                            ++nodes_r4;

                                            // Pre-extract C1, C3, C2 pairs for fixed g[21], g[23], g[22]!
                                            ws.c1_pairs.clear();
                                            for (uint32_t ic1 = 0; ic1 < c1_n; ++ic1) {
                                                const Rem3& c1 = c1_valid[ic1];
                                                int16_t rem_c1[2];
                                                if (c1.a == g[21]) { rem_c1[0] = c1.b; rem_c1[1] = c1.c; }
                                                else if (c1.b == g[21]) { rem_c1[0] = c1.a; rem_c1[1] = c1.c; }
                                                else if (c1.c == g[21]) { rem_c1[0] = c1.a; rem_c1[1] = c1.b; }
                                                else continue;
                                                if (require_distinct25 && (cr4.mask.has(rem_c1[0] + offset) || cr4.mask.has(rem_c1[1] + offset))) continue;
                                                if (adj_x22.has(rem_c1[0] + offset) && adj_g18.has(rem_c1[1] + offset)) {
                                                    ws.c1_pairs.push_back({rem_c1[0], rem_c1[1]});
                                                }
                                                if (adj_x22.has(rem_c1[1] + offset) && adj_g18.has(rem_c1[0] + offset)) {
                                                    ws.c1_pairs.push_back({rem_c1[1], rem_c1[0]});
                                                }
                                            }
                                            if (ws.c1_pairs.empty()) continue;

                                            ws.c3_pairs.clear();
                                            for (uint32_t ic3 = 0; ic3 < c3_n; ++ic3) {
                                                const Rem3& c3 = c3_valid[ic3];
                                                int16_t rem_c3[2];
                                                if (c3.a == g[23]) { rem_c3[0] = c3.b; rem_c3[1] = c3.c; }
                                                else if (c3.b == g[23]) { rem_c3[0] = c3.a; rem_c3[1] = c3.c; }
                                                else if (c3.c == g[23]) { rem_c3[0] = c3.a; rem_c3[1] = c3.b; }
                                                else continue;
                                                if (require_distinct25 && (used_r04.has(rem_c3[0] + offset) || used_r04.has(rem_c3[1] + offset))) continue;
                                                if (adj_g6.has(rem_c3[0] + offset) && adj_x22.has(rem_c3[1] + offset)) {
                                                    ws.c3_pairs.push_back({rem_c3[0], rem_c3[1]});
                                                }
                                                if (adj_g6.has(rem_c3[1] + offset) && adj_x22.has(rem_c3[0] + offset)) {
                                                    ws.c3_pairs.push_back({rem_c3[1], rem_c3[0]});
                                                }
                                            }
                                            if (ws.c3_pairs.empty()) continue;

                                            ws.c2_pairs.clear();
                                            for (uint32_t ic2 = 0; ic2 < c2_n; ++ic2) {
                                                const Rem3& c2 = c2_valid[ic2];
                                                int16_t rem_c2[2];
                                                if (c2.a == g[22]) { rem_c2[0] = c2.b; rem_c2[1] = c2.c; }
                                                else if (c2.b == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.c; }
                                                else if (c2.c == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.b; }
                                                else continue;
                                                if (require_distinct25 && (used_r04.has(rem_c2[0] + offset) || used_r04.has(rem_c2[1] + offset))) continue;
                                                if (adj_g6.has(rem_c2[0] + offset) && adj_g18.has(rem_c2[1] + offset)) {
                                                    ws.c2_pairs.push_back({rem_c2[0], rem_c2[1]});
                                                }
                                                if (adj_g6.has(rem_c2[1] + offset) && adj_g18.has(rem_c2[0] + offset)) {
                                                    ws.c2_pairs.push_back({rem_c2[1], rem_c2[0]});
                                                }
                                            }
                                            if (ws.c2_pairs.empty()) continue;

                                            int d1_base_s = g[4] + g[12] + g[20];
                                            int d1_base_q = g[4]*g[4] + g[12]*g[12] + g[20]*g[20];

                                            for (const auto& p1 : ws.c1_pairs) {
                                                g[11] = p1.a;
                                                g[16] = p1.b;
                                                const BS& adj_g11 = ws.adj_mask[g[11] + offset];
                                                BS used_c1 = used_r04;
                                                used_c1.set(g[11] + offset);
                                                used_c1.set(g[16] + offset);

                                                for (const auto& p3 : ws.c3_pairs) {
                                                    if (require_distinct25 && (used_c1.has(p3.a + offset) || used_c1.has(p3.b + offset))) continue;
                                                    if (!adj_g11.has(p3.b + offset)) continue; // R2 adjacency (g[11], g[13])
                                                    g[8]  = p3.a;
                                                    g[13] = p3.b;

                                                    int s1_d1 = d1_base_s + g[8] + g[16];
                                                    int q_d1  = d1_base_q + g[8]*g[8] + g[16]*g[16];
                                                    if (!allow_d1_free && s1_d1 != -r && q_d1 != K2) continue;

                                                    BS used_c13 = used_c1;
                                                    used_c13.set(g[8] + offset);
                                                    used_c13.set(g[13] + offset);

                                                    finish_middle(g, used_c13, ws.c2_pairs.data(), (uint32_t)ws.c2_pairs.size(), ws.c0_buf.data(), c0_n, s1_d1, q_d1);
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

template <int NWORDS>
static void run_one_k2(
    int r, const std::string& mode, int k2, const SqTable& sq, Workspace23<NWORDS>& ws,
    bool distinct25, bool allow_d1_free,
    int& B_used, size_t& n_tuples, uint64_t& nr0, uint64_t& nr4,
    size_t& nt1, size_t& nt2, size_t& ne24, size_t& n22, std::vector<Hit23>& hits
) {
    Solver23V2<NWORDS> solver(r, k2, sq, ws, distinct25, allow_d1_free);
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
        sq.init(2000);
        Workspace23<4> ws256;
        Workspace23<8> ws512;
        Workspace23<12> ws768;

        Solver23V2<4> test10(0, 10, sq, ws256, false, false);
        test10.solve();
        Solver23V2<4> test30(0, 30, sq, ws256, false, false);
        test30.solve();
        Solver23V2<4> test34(0, 34, sq, ws256, false, false);
        test34.solve();
        Solver23V2<8> test34_512(0, 34, sq, ws512, false, false);
        test34_512.solve();
        Solver23V2<12> test34_768(0, 34, sq, ws768, false, false);
        test34_768.solve();

        Solver23V2<4> test_m1(1, 15, sq, ws256, false, false);
        test_m1.solve();
        Solver23V2<4> test_m2(2, 18, sq, ws256, false, false);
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
                   test34_768.seen_t1.size() == 36 && test34_768.seen_t2.size() == 16 && test34_768.seen_24.size() == 94 &&
                   test_m1.seen_t1.size() == 26 && test_m1.seen_t2.size() == 6 && test_m1.seen_24.size() == 60 &&
                   test_m2.seen_t1.size() == 20 && test_m2.seen_t2.size() == 6 && test_m2.seen_24.size() == 60);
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
        std::cerr << "Usage: hunt_23_v2 <all|1mod5|2mod5> <s2_start> <s2_end> [out_jsonl] [print_every] [--allow-d1-free]\n";
        std::cerr << "   or: hunt_23_v2 <all|1mod5|2mod5> --s2-list <file> [out_jsonl] [print_every] [--allow-d1-free]\n";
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

    for (size_t idx = 0; idx < k2_list.size(); ++idx) {
        int k2 = k2_list[idx];
        int64_t s2x = (r == 0) ? k2 : (25LL * k2 - 5LL * r * r);
        int k_min = 0, k_max = -1, B_est = 0;
        compute_k_bounds(r, k2, k_min, k_max, B_est);

        auto t0 = std::chrono::steady_clock::now();
        int B_used = 0;
        size_t n_tuples = 0;
        uint64_t nr0 = 0, nr4 = 0;
        size_t nt1 = 0, nt2 = 0, ne24 = 0, n22 = 0;
        std::vector<Hit23> hits;

        if (B_est <= 127) {
            run_one_k2<4>(r, mode, k2, sq, ws256, true, allow_d1_free, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
        } else if (B_est <= 255) {
            run_one_k2<8>(r, mode, k2, sq, ws512, true, allow_d1_free, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
        } else if (B_est <= 383) {
            run_one_k2<12>(r, mode, k2, sq, ws768, true, allow_d1_free, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
        } else {
            run_one_k2<16>(r, mode, k2, sq, ws1024, true, allow_d1_free, B_used, n_tuples, nr0, nr4, nt1, nt2, ne24, n22, hits);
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
