// Round 3 Track B: Fast exhaustive single-threaded C++17 enumerator for exact 25-distinct
// 23/24 (and 24/24) zero-sum 5x5 bimagic squares (Type I and Type II).
//
// Type I  (12/12 S1 + 11/12 S2): all 5 rows, 5 cols, D0 have S1=0, S2=c; D1 has S1=0, Q(D1) unrestricted.
// Type II (11/12 S1 + 12/12 S2): all 5 rows, 5 cols, D0 have S1=0, S2=c; D1 has S2=c, S1(D1) unrestricted.
// (If both S1(D1)=0 and Q(D1)=c hold, it is an exact 24/24 bimagic square!)
//
// Optional flag --allow-d1-free also records 22/24 grids where D0 is valid (S1=0, S2=c)
// and D1 fails both S1 and S2 (i.e. 11/12 S1 + 11/12 S2).
//
// Supports B <= 255 (512-bit bitmask, S2 <= 81286).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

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
    inline Bitset512 operator|(const Bitset512& o) const {
        return {{w[0] | o.w[0], w[1] | o.w[1], w[2] | o.w[2], w[3] | o.w[3],
                 w[4] | o.w[4], w[5] | o.w[5], w[6] | o.w[6], w[7] | o.w[7]}};
    }
};

struct Tuple5 {
    int16_t v[5];
    Bitset512 mask;
};

struct Rem3 {
    int16_t a, b, c;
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

static std::array<int16_t, 25> canonicalize_g32(const std::array<int16_t, 25>& g) {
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
    for (int sgn : {1, -1}) {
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
    int S2;
    int s1_d1;
    int q_d1;
    int64_t err24;
    std::array<int16_t, 25> grid;
};

struct Solver23 {
    int S2;
    int B;
    int offset;
    int range;
    bool require_distinct25;
    bool allow_d1_free;
    const SqTable& sq;

    std::vector<Tuple5> tuples;
    std::vector<std::vector<int>> by1;
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;
    std::vector<Bitset512> cooccurs;

    uint64_t nodes_r0 = 0;
    uint64_t nodes_r4 = 0;
    uint64_t raw_type1 = 0;
    uint64_t raw_type2 = 0;
    uint64_t raw_24 = 0;
    uint64_t raw_22_d0 = 0;
    std::set<std::array<int16_t, 25>> seen_t1, seen_t2, seen_24, seen_22_d0;
    std::vector<Hit23> hits;

    inline bool in_box(int x) const { return x >= -B && x <= B; }

    inline int pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        return px * (2 * range - px - 1) / 2 + (py - px - 1);
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        if (x == y) { count = 0; return nullptr; }
        int pid = pair_id(x + offset, y + offset);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        count = e - s;
        return pair_data.data() + s;
    }

    Solver23(int s2, const SqTable& sq_ref, bool distinct25 = true, bool d1_free = false)
        : S2(s2), require_distinct25(distinct25), allow_d1_free(d1_free), sq(sq_ref) {
        double max_m2 = 0.8 * (S2 - 5);
        B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
        if (B > 255) {
            std::cerr << "Error: B=" << B << " exceeds 512-bit bitmask capacity (255)." << std::endl;
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
        by1.resize(range);
        cooccurs.assign(range, Bitset512::zero());

        int num_pairs = range * (range - 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);

        auto floor_div = [](int a, int b) -> int {
            int q = a / b;
            int r = a % b;
            if (r != 0 && ((r < 0) != (b < 0))) --q;
            return q;
        };

        for (int a0 = -B; a0 <= -2; ++a0) {
            int a1_max = std::min(B - 3, floor_div(-a0 - 6, 4));
            int q0 = a0 * a0;
            for (int a1 = a0 + 1; a1 <= a1_max; ++a1) {
                int q1 = q0 + a1 * a1;
                if (q1 >= S2) {
                    if (a1 >= 0) break;
                    continue;
                }
                int s2_sum = a0 + a1;
                int a2_min = std::max(a1 + 1, -(s2_sum + 2 * B - 1));
                int a2_max = std::min(B - 2, floor_div(-(s2_sum + 3), 3));
                for (int a2 = a2_min; a2 <= a2_max; ++a2) {
                    int s3 = s2_sum + a2;
                    int q3 = q1 + a2 * a2;
                    if (q3 >= S2) {
                        if (a2 >= 0) break;
                        continue;
                    }
                    int disc = 2 * (S2 - q3) - s3 * s3;
                    int d = sq.isqrt_pos(disc);
                    if (d <= 0) continue;
                    if ((((-s3) - d) & 1) != 0) continue;
                    int a3 = (-s3 - d) / 2;
                    int a4 = (-s3 + d) / 2;
                    if (a3 <= a2 || a4 > B) continue;

                    Tuple5 t;
                    t.v[0] = (int16_t)a0;
                    t.v[1] = (int16_t)a1;
                    t.v[2] = (int16_t)a2;
                    t.v[3] = (int16_t)a3;
                    t.v[4] = (int16_t)a4;
                    t.mask = Bitset512::zero();
                    for (int i = 0; i < 5; ++i) t.mask.set(t.v[i] + offset);

                    int tid = (int)tuples.size();
                    tuples.push_back(t);
                    for (int i = 0; i < 5; ++i) by1[t.v[i] + offset].push_back(tid);
                    for (int i = 0; i < 5; ++i) {
                        for (int j = i + 1; j < 5; ++j) {
                            counts[pair_id(t.v[i] + offset, t.v[j] + offset)]++;
                            cooccurs[t.v[i] + offset].set(t.v[j] + offset);
                            cooccurs[t.v[j] + offset].set(t.v[i] + offset);
                        }
                    }
                }
            }
        }

        pair_off.resize(num_pairs + 1, 0);
        for (int i = 0; i < num_pairs; ++i) pair_off[i + 1] = pair_off[i] + counts[i];
        pair_data.resize(pair_off[num_pairs]);
        std::vector<uint32_t> write_pos = pair_off;

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                for (int j = i + 1; j < 5; ++j) {
                    int16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) if (k != i && k != j) rem[idx++] = t.v[k];
                    int pid = pair_id(t.v[i] + offset, t.v[j] + offset);
                    pair_data[write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline bool rem3_disjoint(const Rem3& r, const Bitset512& used) const {
        return !used.has(r.a + offset) && !used.has(r.b + offset) && !used.has(r.c + offset);
    }

    inline uint32_t filter_rem3(const Rem3* src, uint32_t cnt, const Bitset512& used, std::vector<Rem3>& dst, Bitset512& elem_mask) const {
        elem_mask = Bitset512::zero();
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

    inline void record_solution(const int16_t g[25], int s1_d1, int q_d1) {
        std::array<int16_t, 25> arr;
        for (int i = 0; i < 25; ++i) arr[i] = g[i];
        auto canon = canonicalize_g32(arr);

        if (s1_d1 == 0 && q_d1 == S2) {
            ++raw_24;
            if (seen_24.insert(canon).second) {
                hits.push_back({3, S2, s1_d1, q_d1, 0, canon});
            }
        } else if (s1_d1 == 0) {
            ++raw_type1;
            if (seen_t1.insert(canon).second) {
                hits.push_back({1, S2, s1_d1, q_d1, std::abs((int64_t)q_d1 - (int64_t)S2), canon});
            }
        } else if (q_d1 == S2) {
            ++raw_type2;
            if (seen_t2.insert(canon).second) {
                hits.push_back({2, S2, s1_d1, q_d1, std::abs((int64_t)s1_d1), canon});
            }
        } else if (allow_d1_free) {
            ++raw_22_d0;
            if (seen_22_d0.insert(canon).second) {
                hits.push_back({0, S2, s1_d1, q_d1, std::abs((int64_t)q_d1 - (int64_t)S2), canon});
            }
        }
    }

    inline void finish_middle(
        int16_t g[25], const Bitset512& used_after_c1c3,
        const Rem3* c2_valid, uint32_t c2_n,
        const Rem3* c0_valid, uint32_t c0_n,
        int s1_d1, int q_d1
    ) {
        for (uint32_t ic2 = 0; ic2 < c2_n; ++ic2) {
            const Rem3& c2 = c2_valid[ic2];
            int16_t rem_c2[2];
            if (c2.a == g[22]) { rem_c2[0] = c2.b; rem_c2[1] = c2.c; }
            else if (c2.b == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.c; }
            else if (c2.c == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.b; }
            else continue;

            if (require_distinct25 && (used_after_c1c3.has(rem_c2[0] + offset) || used_after_c1c3.has(rem_c2[1] + offset))) continue;
            Bitset512 used_c2 = used_after_c1c3;
            used_c2.set(rem_c2[0] + offset);
            used_c2.set(rem_c2[1] + offset);

            int s3_r2 = g[11] + g[12] + g[13];
            int q3_r2 = g[11] * g[11] + g[12] * g[12] + g[13] * g[13];
            int disc_r2 = 2 * (S2 - q3_r2) - s3_r2 * s3_r2;
            int d_r2 = sq.isqrt_pos(disc_r2);
            if (d_r2 <= 0) continue;
            if ((((-s3_r2) - d_r2) & 1) != 0) continue;
            int x10_lo = (-s3_r2 - d_r2) / 2;
            int x10_hi = (-s3_r2 + d_r2) / 2;
            if (!in_box(x10_lo) || !in_box(x10_hi)) continue;
            if (x10_lo == g[11] || x10_lo == g[12] || x10_lo == g[13]) continue;
            if (x10_hi == g[11] || x10_hi == g[12] || x10_hi == g[13]) continue;
            if (require_distinct25 && (used_c2.has(x10_lo + offset) || used_c2.has(x10_hi + offset))) continue;

            Bitset512 used_r2 = used_c2;
            used_r2.set(x10_lo + offset);
            used_r2.set(x10_hi + offset);

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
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

                        if (require_distinct25 && (used_r2.has(rem_c0[0] + offset) || used_r2.has(rem_c0[1] + offset))) continue;
                        Bitset512 used_c0 = used_r2;
                        used_c0.set(rem_c0[0] + offset);
                        used_c0.set(rem_c0[1] + offset);

                        for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                            g[5]  = rem_c0[sw_c0];
                            g[15] = rem_c0[1 - sw_c0];

                            int x14 = -(g[5] + g[6] + g[7] + g[8]);
                            if (!in_box(x14)) continue;
                            if (g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + x14*x14 != S2) continue;
                            if (x14 == g[5] || x14 == g[6] || x14 == g[7] || x14 == g[8]) continue;
                            if (require_distinct25 && used_c0.has(x14 + offset)) continue;
                            g[9] = (int16_t)x14;

                            int x34 = -(g[15] + g[16] + g[17] + g[18]);
                            if (!in_box(x34)) continue;
                            if (g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + x34*x34 != S2) continue;
                            if (x34 == g[15] || x34 == g[16] || x34 == g[17] || x34 == g[18]) continue;
                            if (require_distinct25 && (x34 == x14 || used_c0.has(x34 + offset))) continue;
                            g[19] = (int16_t)x34;

                            if (g[4] + g[9] + g[14] + g[19] + g[24] != 0) continue;
                            if (g[4]*g[4] + g[9]*g[9] + g[14]*g[14] + g[19]*g[19] + g[24]*g[24] != S2) continue;
                            if (g[9] == g[4] || g[9] == g[14] || g[9] == g[19] || g[9] == g[24]) continue;
                            if (g[19] == g[4] || g[19] == g[14] || g[19] == g[24]) continue;

                            record_solution(g, s1_d1, q_d1);
                        }
                    }
                }
            }
        }
    }

    void solve() {
        if (tuples.empty()) return;
        int16_t g[25]{};

        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};
        static constexpr int perm3_all[6][3] = {
            {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
        };

        std::vector<Rem3> c1_arr[4], c2_arr[4], c3_arr[4], c0_buf;
        Bitset512 c1_msk[4], c2_msk[4], c3_msk[4];
        bool c4_ok_arr[4];
        std::vector<int> valid_r4_tids;
        valid_r4_tids.reserve(128);

        for (int x22 = 0; x22 <= B; ++x22) {
            g[12] = (int16_t)x22;
            const auto& d0_cands = by1[x22 + offset];
            if (d0_cands.empty()) continue;

            for (int tid0 : d0_cands) {
                const auto& t0 = tuples[tid0];
                int16_t rem0[4];
                int ri = 0;
                for (int k = 0; k < 5; ++k) if (t0.v[k] != x22) rem0[ri++] = t0.v[k];
                int16_t x00 = rem0[0];
                g[0] = x00;
                Bitset512 used_d0 = t0.mask;
                Bitset512 used_d0_no00 = used_d0;
                used_d0_no00.clear(x00 + offset);

                const auto& r0_cands = by1[x00 + offset];
                if (r0_cands.empty()) continue;

                for (int p0 = 0; p0 < 3; ++p0) {
                    g[6]  = rem0[perm3_lt[p0][0]];
                    g[18] = rem0[perm3_lt[p0][1]];
                    g[24] = rem0[perm3_lt[p0][2]];

                    const auto& r4_cands = by1[g[24] + offset];
                    if (r4_cands.empty()) continue;

                    for (int tid_r0 : r0_cands) {
                        const auto& tr0 = tuples[tid_r0];
                        if (require_distinct25 && tr0.mask.overlaps(used_d0_no00)) continue;

                        Bitset512 used_r0 = used_d0 | tr0.mask;
                        Bitset512 used_r0_no24 = used_r0;
                        used_r0_no24.clear(g[24] + offset);

                        int16_t rem_r0[4];
                        int rr0 = 0;
                        for (int k = 0; k < 5; ++k) if (tr0.v[k] != x00) rem_r0[rr0++] = tr0.v[k];

                        // Precompute c4_ok, c1, c2, c3 for all 4 elements of rem_r0 ONCE!
                        bool any_c4 = false;
                        for (int k = 0; k < 4; ++k) {
                            int16_t v = rem_r0[k];
                            bool ok4 = false;
                            if (cooccurs[g[24] + offset].has(v + offset)) {
                                uint32_t cnt;
                                const Rem3* ptr = get_pair_begin(v, g[24], cnt);
                                if (require_distinct25) {
                                    for (uint32_t q = 0; q < cnt; ++q) {
                                        if (rem3_disjoint(ptr[q], used_r0)) { ok4 = true; break; }
                                    }
                                } else ok4 = (cnt > 0);
                            }
                            c4_ok_arr[k] = ok4;
                            if (ok4) any_c4 = true;

                            uint32_t cnt1, cnt2, cnt3;
                            const Rem3* p1 = get_pair_begin(v, g[6], cnt1);
                            filter_rem3(p1, cnt1, used_r0, c1_arr[k], c1_msk[k]);
                            const Rem3* p2 = get_pair_begin(v, g[12], cnt2);
                            filter_rem3(p2, cnt2, used_r0, c2_arr[k], c2_msk[k]);
                            const Rem3* p3 = get_pair_begin(v, g[18], cnt3);
                            filter_rem3(p3, cnt3, used_r0, c3_arr[k], c3_msk[k]);
                        }
                        if (!any_c4) continue;

                        // Pre-filter r4_cands for tr0!
                        valid_r4_tids.clear();
                        for (int tid_r4 : r4_cands) {
                            const auto& tr4 = tuples[tid_r4];
                            if (require_distinct25 && tr4.mask.overlaps(used_r0_no24)) continue;
                            if (!tr4.mask.overlaps(cooccurs[g[0] + offset])) continue;
                            valid_r4_tids.push_back(tid_r4);
                        }
                        if (valid_r4_tids.empty()) continue;

                        for (int i04 = 0; i04 < 4; ++i04) {
                            if (!c4_ok_arr[i04]) continue;
                            g[4] = rem_r0[i04];

                            int o_idx[3];
                            int oi = 0;
                            for (int k = 0; k < 4; ++k) if (k != i04) o_idx[oi++] = k;

                            for (int pr0 = 0; pr0 < 6; ++pr0) {
                                int k1 = o_idx[perm3_all[pr0][0]];
                                if (c1_arr[k1].empty()) continue;
                                int k2 = o_idx[perm3_all[pr0][1]];
                                if (c2_arr[k2].empty()) continue;
                                int k3 = o_idx[perm3_all[pr0][2]];
                                if (c3_arr[k3].empty()) continue;

                                g[1] = rem_r0[k1];
                                g[2] = rem_r0[k2];
                                g[3] = rem_r0[k3];

                                const Bitset512& c1_mask = c1_msk[k1];
                                const Bitset512& c2_mask = c2_msk[k2];
                                const Bitset512& c3_mask = c3_msk[k3];
                                const auto& c1_valid = c1_arr[k1];
                                const auto& c2_valid = c2_arr[k2];
                                const auto& c3_valid = c3_arr[k3];
                                uint32_t c1_n = (uint32_t)c1_valid.size();
                                uint32_t c2_n = (uint32_t)c2_valid.size();
                                uint32_t c3_n = (uint32_t)c3_valid.size();

                                ++nodes_r0;

                                for (int tid_r4 : valid_r4_tids) {
                                    const auto& tr4 = tuples[tid_r4];
                                    if (!tr4.mask.overlaps(c1_mask) || !tr4.mask.overlaps(c2_mask) || !tr4.mask.overlaps(c3_mask)) continue;

                                    Bitset512 used_r04 = used_r0 | tr4.mask;
                                    int16_t rem_r4[4];
                                    int rr4 = 0;
                                    for (int k = 0; k < 5; ++k) if (tr4.v[k] != g[24]) rem_r4[rr4++] = tr4.v[k];

                                    for (int i40 = 0; i40 < 4; ++i40) {
                                        g[20] = rem_r4[i40];
                                        if (require_distinct25 ? (g[20] <= g[4]) : (g[20] < g[4])) continue;
                                        if (!cooccurs[g[0] + offset].has(g[20] + offset)) continue;

                                        int16_t r4_other[3];
                                        int idx_4 = 0;
                                        for (int k = 0; k < 4; ++k) if (k != i40) r4_other[idx_4++] = rem_r4[k];

                                        for (int pr4 = 0; pr4 < 6; ++pr4) {
                                            g[21] = r4_other[perm3_all[pr4][0]];
                                            if (!c1_mask.has(g[21] + offset)) continue;
                                            g[22] = r4_other[perm3_all[pr4][1]];
                                            if (!c2_mask.has(g[22] + offset)) continue;
                                            g[23] = r4_other[perm3_all[pr4][2]];
                                            if (!c3_mask.has(g[23] + offset)) continue;

                                            uint32_t c0_cnt;
                                            const Rem3* c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);
                                            if (c0_cnt == 0) continue;
                                            Bitset512 c0_mask;
                                            uint32_t c0_n = filter_rem3(c0_ptr, c0_cnt, used_r04, c0_buf, c0_mask);
                                            if (c0_n == 0) continue;

                                            ++nodes_r4;

                                            for (uint32_t ic1 = 0; ic1 < c1_n; ++ic1) {
                                                const Rem3& c1 = c1_valid[ic1];
                                                int16_t rem_c1[2];
                                                if (c1.a == g[21]) { rem_c1[0] = c1.b; rem_c1[1] = c1.c; }
                                                else if (c1.b == g[21]) { rem_c1[0] = c1.a; rem_c1[1] = c1.c; }
                                                else if (c1.c == g[21]) { rem_c1[0] = c1.a; rem_c1[1] = c1.b; }
                                                else continue;

                                                if (require_distinct25 && (tr4.mask.has(rem_c1[0] + offset) || tr4.mask.has(rem_c1[1] + offset))) continue;
                                                Bitset512 used_c1 = used_r04;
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
                                                    Bitset512 used_c13 = used_c1;
                                                    used_c13.set(rem_c3[0] + offset);
                                                    used_c13.set(rem_c3[1] + offset);

                                                    int d1_base_s = g[4] + g[12] + g[20];
                                                    int d1_base_q = g[4]*g[4] + g[12]*g[12] + g[20]*g[20];

                                                    for (int sw1 = 0; sw1 < 2; ++sw1) {
                                                        g[11] = rem_c1[sw1];
                                                        g[16] = rem_c1[1 - sw1];

                                                        for (int sw3 = 0; sw3 < 2; ++sw3) {
                                                            g[8]  = rem_c3[sw3];
                                                            g[13] = rem_c3[1 - sw3];

                                                            int s1_d1 = d1_base_s + g[8] + g[16];
                                                            int q_d1  = d1_base_q + g[8]*g[8] + g[16]*g[16];
                                                            if (!allow_d1_free && s1_d1 != 0 && q_d1 != S2) continue;

                                                            finish_middle(g, used_c13, c2_valid.data(), c2_n, c0_buf.data(), c0_n, s1_d1, q_d1);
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

int main(int argc, char** argv) {
    SqTable sq;
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        sq.init(200);
        Solver23 test10(10, sq, false, false);
        test10.solve();
        Solver23 test30(30, sq, false, false);
        test30.solve();
        Solver23 test34(34, sq, false, false);
        test34.solve();
        std::cout << "SELF_TEST S2=10: t1=" << test10.seen_t1.size() << " t2=" << test10.seen_t2.size() << " e24=" << test10.seen_24.size() << std::endl;
        std::cout << "SELF_TEST S2=30: t1=" << test30.seen_t1.size() << " t2=" << test30.seen_t2.size() << " e24=" << test30.seen_24.size() << std::endl;
        std::cout << "SELF_TEST S2=34: t1=" << test34.seen_t1.size() << " t2=" << test34.seen_t2.size() << " e24=" << test34.seen_24.size() << std::endl;
        bool ok = (test10.seen_t1.size() == 29 && test10.seen_t2.size() == 10 && test10.seen_24.size() == 34 &&
                   test30.seen_t1.size() == 23 && test30.seen_t2.size() == 0  && test30.seen_24.size() == 60 &&
                   test34.seen_t1.size() == 36 && test34.seen_t2.size() == 16 && test34.seen_24.size() == 94);
        std::cout << (ok ? "SELF_TEST_PASS" : "SELF_TEST_FAIL") << std::endl;
        return ok ? 0 : 1;
    }

    int s2_start = 1090;
    int s2_end = 6000;
    std::string out_jsonl = "";
    int print_every = 250;
    bool allow_d1_free = false;
    std::vector<std::string> pos;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--allow-d1-free") allow_d1_free = true;
        else pos.push_back(a);
    }
    if (pos.size() >= 2) {
        s2_start = std::atoi(pos[0].c_str());
        s2_end = std::atoi(pos[1].c_str());
    }
    if (pos.size() >= 3) out_jsonl = pos[2];
    if (pos.size() >= 4) print_every = std::atoi(pos[3].c_str());
    if (s2_start % 2 != 0) ++s2_start;

    sq.init(2 * s2_end + 100);

    std::ofstream fout;
    if (!out_jsonl.empty() && out_jsonl != "-") {
        fout.open(out_jsonl, std::ios::out | std::ios::trunc);
        if (!fout) {
            std::cerr << "Failed to open output file: " << out_jsonl << std::endl;
            return 2;
        }
    }

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t tot_nodes_r0 = 0, tot_nodes_r4 = 0;
    uint64_t tot_t1 = 0, tot_t2 = 0, tot_24 = 0, tot_22_d0 = 0;

    for (int s2 = s2_start; s2 <= s2_end; s2 += 2) {
        auto t0 = std::chrono::steady_clock::now();
        Solver23 solver(s2, sq, true, allow_d1_free);
        solver.solve();
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();

        tot_nodes_r0 += solver.nodes_r0;
        tot_nodes_r4 += solver.nodes_r4;
        tot_t1 += solver.seen_t1.size();
        tot_t2 += solver.seen_t2.size();
        tot_24 += solver.seen_24.size();
        tot_22_d0 += solver.seen_22_d0.size();

        if (!solver.hits.empty() && fout.is_open()) {
            for (const auto& h : solver.hits) {
                fout << "{\"type\":" << h.type
                     << ",\"S2\":" << h.S2
                     << ",\"s1_d1\":" << h.s1_d1
                     << ",\"q_d1\":" << h.q_d1
                     << ",\"err24\":" << h.err24
                     << ",\"grid\":[";
                for (int r = 0; r < 5; ++r) {
                    fout << (r ? ",[" : "[");
                    for (int c = 0; c < 5; ++c) {
                        fout << (c ? "," : "") << (int)h.grid[5 * r + c];
                    }
                    fout << "]";
                }
                fout << "]}\n";
            }
            fout.flush();
        }

        if (((s2 - s2_start) / 2) % print_every == 0 || s2 == s2_end || !solver.seen_t1.empty() || !solver.seen_t2.empty() || !solver.seen_24.empty()) {
            std::cout << "S2=" << s2 << " B=" << solver.B
                      << " tuples=" << solver.tuples.size()
                      << " nr0=" << solver.nodes_r0
                      << " nr4=" << solver.nodes_r4
                      << " t1=" << solver.seen_t1.size()
                      << " t2=" << solver.seen_t2.size()
                      << " e24=" << solver.seen_24.size();
            if (allow_d1_free) std::cout << " d0_22=" << solver.seen_22_d0.size();
            std::cout << " dt=" << dt << "s" << std::endl;
        }
        if (solver.seen_24.size() > 0) {
            std::cout << "FOUND_24_24_SOLUTION at S2=" << s2 << "!" << std::endl;
            for (const auto& h : solver.hits) {
                if (h.type == 3) {
                    for (int r = 0; r < 5; ++r) {
                        for (int c = 0; c < 5; ++c) std::cout << (int)h.grid[5 * r + c] << " ";
                        std::cout << std::endl;
                    }
                }
            }
            return 0;
        }
    }

    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "SUMMARY S2=[" << s2_start << "," << s2_end << "] "
              << "tot_nr0=" << tot_nodes_r0 << " tot_nr4=" << tot_nodes_r4
              << " tot_t1_orbits=" << tot_t1 << " tot_t2_orbits=" << tot_t2
              << " tot_24_orbits=" << tot_24;
    if (allow_d1_free) std::cout << " tot_22_d0_orbits=" << tot_22_d0;
    std::cout << " total_time=" << dt_all << "s" << std::endl;
    return 0;
}
