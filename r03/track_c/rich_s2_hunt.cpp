// Round 3 Track C: Rich-S2 Targeted Exact & Beam-Guided Tuple-Completion Hunter.
// Upgraded from r02/track_d/general_s2_fast_v2.cpp:
//   - Bitset2048 supports B <= 1023 (S2 <= 1,308,165)
//   - Compact 10-byte Tuple5 + 6-byte Rem3 CSR tables
//   - Exact 7/8-line X-skeleton pruning (R0, R4, C0, R1, R3, C1, C3, optional C4)
//   - Logs BOTH 24/24 and 23/24 near-misses (with C4 gap)
//   - Exact A4-lattice Eisenstein sieve for S2 tuple-density ranking
//   - Subset-restricted search (all, 1mod5, 2mod5, 014mod5, 023mod5, 015mod6, not0mod3)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

struct Bitset2048 {
    uint64_t w[32];
    static inline Bitset2048 zero() {
        Bitset2048 b{};
        return b;
    }
    inline void set(int pos) { w[pos >> 6] |= (uint64_t(1) << (pos & 63)); }
    inline void clear(int pos) { w[pos >> 6] &= ~(uint64_t(1) << (pos & 63)); }
    inline bool has(int pos) const { return ((w[pos >> 6] >> (pos & 63)) & 1ULL) != 0; }
    inline Bitset2048 operator|(const Bitset2048& o) const {
        Bitset2048 r;
        for (int i = 0; i < 32; ++i) r.w[i] = w[i] | o.w[i];
        return r;
    }
};

struct Tuple5 {
    int16_t v[5];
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

enum class SubsetType {
    ALL,
    MOD5_1,     // x == 1 (mod 5)
    MOD5_2,     // x == 2 (mod 5)
    MOD5_014,   // x in {0, 1, 4} (mod 5)
    MOD5_023,   // x in {0, 2, 3} (mod 5)
    MOD6_015,   // x in {0, 1, 5} (mod 6)
    MOD3_NZ     // x != 0 (mod 3)
};

static SubsetType parse_subset(const std::string& s) {
    if (s == "all") return SubsetType::ALL;
    if (s == "1mod5") return SubsetType::MOD5_1;
    if (s == "2mod5") return SubsetType::MOD5_2;
    if (s == "014mod5") return SubsetType::MOD5_014;
    if (s == "023mod5") return SubsetType::MOD5_023;
    if (s == "015mod6") return SubsetType::MOD6_015;
    if (s == "not0mod3") return SubsetType::MOD3_NZ;
    std::cerr << "Unknown subset: " << s << "\n";
    std::exit(2);
}

static std::string subset_name(SubsetType st) {
    switch (st) {
        case SubsetType::ALL: return "all";
        case SubsetType::MOD5_1: return "1mod5";
        case SubsetType::MOD5_2: return "2mod5";
        case SubsetType::MOD5_014: return "014mod5";
        case SubsetType::MOD5_023: return "023mod5";
        case SubsetType::MOD6_015: return "015mod6";
        case SubsetType::MOD3_NZ: return "not0mod3";
    }
    return "all";
}

static inline int pos_mod(int x, int m) {
    int r = x % m;
    return r < 0 ? r + m : r;
}

static bool is_allowed_val(int x, SubsetType st) {
    switch (st) {
        case SubsetType::ALL: return true;
        case SubsetType::MOD5_1: return pos_mod(x, 5) == 1;
        case SubsetType::MOD5_2: return pos_mod(x, 5) == 2;
        case SubsetType::MOD5_014: { int r = pos_mod(x, 5); return r == 0 || r == 1 || r == 4; }
        case SubsetType::MOD5_023: { int r = pos_mod(x, 5); return r == 0 || r == 2 || r == 3; }
        case SubsetType::MOD6_015: { int r = pos_mod(x, 6); return r == 0 || r == 1 || r == 5; }
        case SubsetType::MOD3_NZ: return pos_mod(x, 3) != 0;
    }
    return true;
}

static inline int floor_div(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

struct Hit23 {
    int64_t c4_gap;
    int64_t q_c4;
    std::array<int16_t, 25> grid;
};

struct SolverS2 {
    int S2;
    int B;
    int offset;
    int range;
    bool require_distinct25;
    bool require_c4_ok;
    SubsetType subset;
    const SqTable& sq;

    std::vector<uint8_t> allowed;
    int allowed_count = 0;
    std::vector<Tuple5> tuples;
    std::vector<std::vector<int>> by1;
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;

    uint64_t skeletons_checked = 0;
    uint64_t nodes = 0;
    uint64_t solutions_24 = 0;
    uint64_t solutions_23 = 0;
    std::array<int16_t, 25> first_sol_24{};
    std::vector<Hit23> best_23;

    // Reusable buffers for X-skeleton completion
    std::vector<Rem3> r0_buf, r4_buf, c0_buf, r1_buf, r3_buf, c1_buf, c3_buf;

    inline bool in_box_allowed(int x) const {
        return x >= -B && x <= B && allowed[x + offset] != 0;
    }

    inline int pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        return (int)((int64_t)px * (2 * range - px - 1) / 2 + (py - px - 1));
    }

    inline uint32_t get_pair_cnt(int x, int y) const {
        if (x == y) return 0;
        int pid = pair_id(x + offset, y + offset);
        return pair_off[pid + 1] - pair_off[pid];
    }

    inline const Rem3* get_pair_begin(int x, int y, uint32_t& count) const {
        if (x == y) { count = 0; return nullptr; }
        int pid = pair_id(x + offset, y + offset);
        uint32_t s = pair_off[pid];
        uint32_t e = pair_off[pid + 1];
        count = e - s;
        return pair_data.data() + s;
    }

    SolverS2(int s2, const SqTable& sq_ref, bool distinct25 = true, SubsetType st = SubsetType::ALL, bool only24 = false)
        : S2(s2), require_distinct25(distinct25), require_c4_ok(only24), subset(st), sq(sq_ref) {
        double max_m2 = 0.8 * (S2 - 5);
        B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
        if (B > 1023) {
            std::cerr << "Error: B=" << B << " exceeds Bitset2048 capacity (1023).\n";
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
        allowed.assign(range, 0);
        for (int x = -B; x <= B; ++x) {
            if (is_allowed_val(x, subset)) {
                allowed[x + offset] = 1;
                ++allowed_count;
            }
        }
        by1.resize(range);

        int64_t num_pairs = (int64_t)range * (range - 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);

        for (int a0 = -B; a0 <= -2; ++a0) {
            if (!allowed[a0 + offset]) continue;
            int a1_max = std::min(B - 3, floor_div(-a0 - 6, 4));
            int q0 = a0 * a0;
            for (int a1 = a0 + 1; a1 <= a1_max; ++a1) {
                if (!allowed[a1 + offset]) continue;
                int q1 = q0 + a1 * a1;
                if (q1 >= S2) {
                    if (a1 >= 0) break;
                    continue;
                }
                int s2_sum = a0 + a1;
                int a2_min = std::max(a1 + 1, -(s2_sum + 2 * B - 1));
                int a2_max = std::min(B - 2, floor_div(-(s2_sum + 3), 3));
                for (int a2 = a2_min; a2 <= a2_max; ++a2) {
                    if (!allowed[a2 + offset]) continue;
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
                    if (!allowed[a3 + offset] || !allowed[a4 + offset]) continue;

                    Tuple5 t{{(int16_t)a0, (int16_t)a1, (int16_t)a2, (int16_t)a3, (int16_t)a4}};
                    int tid = (int)tuples.size();
                    tuples.push_back(t);
                    for (int i = 0; i < 5; ++i) by1[t.v[i] + offset].push_back(tid);
                    for (int i = 0; i < 5; ++i) {
                        for (int j = i + 1; j < 5; ++j) {
                            counts[pair_id(t.v[i] + offset, t.v[j] + offset)]++;
                        }
                    }
                }
            }
        }

        pair_off.resize(num_pairs + 1, 0);
        for (int64_t i = 0; i < num_pairs; ++i) pair_off[i + 1] = pair_off[i] + counts[i];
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

    inline bool rem3_disjoint(const Rem3& r, const Bitset2048& used) const {
        return !used.has(r.a + offset) && !used.has(r.b + offset) && !used.has(r.c + offset);
    }

    inline void mark_rem3(Bitset2048& used, const Rem3& r) const {
        used.set(r.a + offset);
        used.set(r.b + offset);
        used.set(r.c + offset);
    }

    void filter_rem3(const Rem3* ptr, uint32_t cnt, const Bitset2048& used,
                     std::vector<Rem3>& out, Bitset2048& elem_mask) {
        out.clear();
        elem_mask = Bitset2048::zero();
        for (uint32_t k = 0; k < cnt; ++k) {
            if (!require_distinct25 || rem3_disjoint(ptr[k], used)) {
                out.push_back(ptr[k]);
                elem_mask.set(ptr[k].a + offset);
                elem_mask.set(ptr[k].b + offset);
                elem_mask.set(ptr[k].c + offset);
            }
        }
    }

    void record_23(const int16_t g[25], int64_t q_c4) {
        ++solutions_23;
        int64_t gap = std::abs(q_c4 - (int64_t)S2);
        if (best_23.size() < 20 || gap < best_23.back().c4_gap) {
            Hit23 h;
            h.c4_gap = gap;
            h.q_c4 = q_c4;
            for (int i = 0; i < 25; ++i) h.grid[i] = g[i];
            best_23.push_back(h);
            std::sort(best_23.begin(), best_23.end(), [](const Hit23& a, const Hit23& b) {
                return a.c4_gap < b.c4_gap;
            });
            if (best_23.size() > 20) best_23.pop_back();
        }
    }

    void check_middle_and_finish(
        int16_t g[25], const Bitset2048& used_r04,
        const Bitset2048& r1_mask, const Bitset2048& r3_mask, const Bitset2048& c0_mask,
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

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                int16_t x7 = rem_c2[sw_c2];
                int16_t x17 = rem_c2[1 - sw_c2];
                if (!r1_mask.has(x7 + offset) || !r3_mask.has(x17 + offset)) continue;
                g[7] = x7;
                g[17] = x17;

                Bitset2048 used_c2 = used_r04;
                used_c2.set(x7 + offset);
                used_c2.set(x17 + offset);

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    int16_t rem_r2[2];
                    if (r2.a == g[13]) { rem_r2[0] = r2.b; rem_r2[1] = r2.c; }
                    else if (r2.b == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.c; }
                    else if (r2.c == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.b; }
                    else continue;

                    if (require_distinct25 && (used_c2.has(rem_r2[0] + offset) || used_c2.has(rem_r2[1] + offset))) continue;

                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        int16_t x10 = rem_r2[sw_r2];
                        int16_t x14 = rem_r2[1 - sw_r2];
                        if (!c0_mask.has(x10 + offset)) continue;
                        g[10] = x10;
                        g[14] = x14;

                        Bitset2048 used_r2 = used_c2;
                        used_r2.set(x10 + offset);
                        used_r2.set(x14 + offset);

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
                            int16_t rem_c0[2];
                            if (c0.a == x10) { rem_c0[0] = c0.b; rem_c0[1] = c0.c; }
                            else if (c0.b == x10) { rem_c0[0] = c0.a; rem_c0[1] = c0.c; }
                            else if (c0.c == x10) { rem_c0[0] = c0.a; rem_c0[1] = c0.b; }
                            else continue;

                            if (require_distinct25 && (used_r2.has(rem_c0[0] + offset) || used_r2.has(rem_c0[1] + offset))) continue;

                            for (int sw_c0 = 0; sw_c0 < 2; ++sw_c0) {
                                int16_t x5 = rem_c0[sw_c0];
                                int16_t x15 = rem_c0[1 - sw_c0];
                                if (!r1_mask.has(x5 + offset) || !r3_mask.has(x15 + offset)) continue;
                                g[5] = x5;
                                g[15] = x15;

                                int x9 = -(g[5] + g[6] + g[7] + g[8]);
                                if (!in_box_allowed(x9)) continue;
                                if ((int64_t)g[5]*g[5] + g[6]*g[6] + g[7]*g[7] + g[8]*g[8] + (int64_t)x9*x9 != S2) continue;
                                if (x9 == g[5] || x9 == g[6] || x9 == g[7] || x9 == g[8]) continue;
                                if (require_distinct25 && (used_r2.has(x9 + offset) || x9 == x5 || x9 == x15)) continue;
                                g[9] = (int16_t)x9;

                                int x19 = -(g[15] + g[16] + g[17] + g[18]);
                                if (!in_box_allowed(x19)) continue;
                                if ((int64_t)g[15]*g[15] + g[16]*g[16] + g[17]*g[17] + g[18]*g[18] + (int64_t)x19*x19 != S2) continue;
                                if (x19 == g[15] || x19 == g[16] || x19 == g[17] || x19 == g[18]) continue;
                                if (require_distinct25 && (x19 == x9 || used_r2.has(x19 + offset) || x19 == x5 || x19 == x15)) continue;
                                g[19] = (int16_t)x19;

                                // At this point: if require_distinct25, all 25 entries are distinct,
                                // 12/12 lines have S1=0, and 11/12 lines have S2=S2 (all except C4)!
                                if (g[4] + g[9] + g[14] + g[19] + g[24] != 0) continue;
                                int64_t q_c4 = (int64_t)g[4]*g[4] + (int64_t)g[9]*g[9] + (int64_t)g[14]*g[14]
                                             + (int64_t)g[19]*g[19] + (int64_t)g[24]*g[24];
                                if (q_c4 == S2) {
                                    if (solutions_24 == 0) {
                                        for (int q = 0; q < 25; ++q) first_sol_24[q] = g[q];
                                    }
                                    ++solutions_24;
                                } else if (require_distinct25) {
                                    record_23(g, q_c4);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Complete a single X-skeleton: g[0],g[6],g[12],g[18],g[24], g[4],g[8],g[16],g[20] are already set!
    bool complete_x_skeleton(int16_t g[25], const Bitset2048& used_d01) {
        uint32_t r0_cnt, r4_cnt, c0_cnt, c4_cnt, r1_cnt, r3_cnt, c1_cnt, c3_cnt;
        const Rem3* r0_ptr = get_pair_begin(g[0], g[4], r0_cnt);   if (r0_cnt == 0) return false;
        const Rem3* r4_ptr = get_pair_begin(g[20], g[24], r4_cnt); if (r4_cnt == 0) return false;
        const Rem3* c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);  if (c0_cnt == 0) return false;
        const Rem3* r1_ptr = get_pair_begin(g[6], g[8], r1_cnt);   if (r1_cnt == 0) return false;
        const Rem3* r3_ptr = get_pair_begin(g[16], g[18], r3_cnt); if (r3_cnt == 0) return false;
        const Rem3* c1_ptr = get_pair_begin(g[6], g[16], c1_cnt);  if (c1_cnt == 0) return false;
        const Rem3* c3_ptr = get_pair_begin(g[8], g[18], c3_cnt);  if (c3_cnt == 0) return false;
        const Rem3* c4_ptr = get_pair_begin(g[4], g[24], c4_cnt);
        if (require_c4_ok && c4_cnt == 0) return false;

        Bitset2048 r0_mask, r4_mask, c0_mask, r1_mask, r3_mask, c1_mask, c3_mask;
        filter_rem3(r0_ptr, r0_cnt, used_d01, r0_buf, r0_mask); if (r0_buf.empty()) return false;
        filter_rem3(r4_ptr, r4_cnt, used_d01, r4_buf, r4_mask); if (r4_buf.empty()) return false;
        filter_rem3(c0_ptr, c0_cnt, used_d01, c0_buf, c0_mask); if (c0_buf.empty()) return false;
        filter_rem3(r1_ptr, r1_cnt, used_d01, r1_buf, r1_mask); if (r1_buf.empty()) return false;
        filter_rem3(r3_ptr, r3_cnt, used_d01, r3_buf, r3_mask); if (r3_buf.empty()) return false;
        filter_rem3(c1_ptr, c1_cnt, used_d01, c1_buf, c1_mask); if (c1_buf.empty()) return false;
        filter_rem3(c3_ptr, c3_cnt, used_d01, c3_buf, c3_mask); if (c3_buf.empty()) return false;

        if (require_c4_ok) {
            bool c4_ok = false;
            for (uint32_t k = 0; k < c4_cnt; ++k) {
                if (!require_distinct25 || rem3_disjoint(c4_ptr[k], used_d01)) { c4_ok = true; break; }
            }
            if (!c4_ok) return false;
        }

        ++skeletons_checked;
        ++nodes;

        for (size_t ir0 = 0; ir0 < r0_buf.size(); ++ir0) {
            const Rem3& r0 = r0_buf[ir0];
            int16_t r0v[3] = {r0.a, r0.b, r0.c};
            Bitset2048 used_r0 = used_d01;
            mark_rem3(used_r0, r0);

            for (int idx1 = 0; idx1 < 3; ++idx1) {
                int16_t x01 = r0v[idx1];
                if (!c1_mask.has(x01 + offset)) continue;

                int idx_a = (idx1 + 1) % 3;
                int idx_b = (idx1 + 2) % 3;
                int16_t cand_a = r0v[idx_a];
                int16_t cand_b = r0v[idx_b];
                if (!c3_mask.has(cand_a + offset) && !c3_mask.has(cand_b + offset)) continue;

                for (size_t ic1 = 0; ic1 < c1_buf.size(); ++ic1) {
                    const Rem3& c1 = c1_buf[ic1];
                    int16_t rem_c1[2];
                    if (c1.a == x01) { rem_c1[0] = c1.b; rem_c1[1] = c1.c; }
                    else if (c1.b == x01) { rem_c1[0] = c1.a; rem_c1[1] = c1.c; }
                    else if (c1.c == x01) { rem_c1[0] = c1.a; rem_c1[1] = c1.b; }
                    else continue;

                    if (require_distinct25 && (used_r0.has(rem_c1[0] + offset) || used_r0.has(rem_c1[1] + offset))) continue;

                    for (int dir = 0; dir < 2; ++dir) {
                        int16_t x21 = rem_c1[dir];
                        int16_t x11 = rem_c1[1 - dir];
                        if (!r4_mask.has(x21 + offset)) continue;

                        g[1] = x01;
                        g[11] = x11;
                        g[21] = x21;

                        Bitset2048 used_r0c1 = used_r0;
                        used_r0c1.set(x11 + offset);
                        used_r0c1.set(x21 + offset);

                        for (size_t ir4 = 0; ir4 < r4_buf.size(); ++ir4) {
                            const Rem3& r4 = r4_buf[ir4];
                            int16_t rem4[2];
                            if (r4.a == x21) { rem4[0] = r4.b; rem4[1] = r4.c; }
                            else if (r4.b == x21) { rem4[0] = r4.a; rem4[1] = r4.c; }
                            else if (r4.c == x21) { rem4[0] = r4.a; rem4[1] = r4.b; }
                            else continue;

                            if (require_distinct25 && (used_r0c1.has(rem4[0] + offset) || used_r0c1.has(rem4[1] + offset))) continue;
                            Bitset2048 used_r04 = used_r0c1;
                            used_r04.set(rem4[0] + offset);
                            used_r04.set(rem4[1] + offset);

                            for (int sw0 = 0; sw0 < 2; ++sw0) {
                                g[2] = sw0 ? cand_b : cand_a;
                                g[3] = sw0 ? cand_a : cand_b;
                                if (g[2] == g[12] || !c3_mask.has(g[3] + offset)) continue;

                                for (int sw4 = 0; sw4 < 2; ++sw4) {
                                    g[22] = sw4 ? rem4[1] : rem4[0];
                                    g[23] = sw4 ? rem4[0] : rem4[1];
                                    if (g[22] == g[12] || g[22] == g[2] || !c3_mask.has(g[23] + offset)) continue;

                                    int x23 = -(g[3] + g[8] + g[18] + g[23]);
                                    if (!in_box_allowed(x23)) continue;
                                    if ((int64_t)g[3]*g[3] + g[8]*g[8] + (int64_t)x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) continue;
                                    if (x23 == g[3] || x23 == g[8] || x23 == g[18] || x23 == g[23]) continue;
                                    if (x23 == g[11] || x23 == g[12]) continue;
                                    if (require_distinct25 && used_r04.has(x23 + offset)) continue;

                                    g[13] = (int16_t)x23;
                                    Bitset2048 used_all = used_r04;
                                    used_all.set(x23 + offset);

                                    check_middle_and_finish(g, used_all, r1_mask, r3_mask, c0_mask, c0_buf.data(), (uint32_t)c0_buf.size());
                                    if (solutions_24 > 0 && require_distinct25) return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        return true;
    }

    void solve_exact() {
        if (tuples.empty()) return;
        int16_t g[25]{};
        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};

        int x22_lo = (subset == SubsetType::ALL || subset == SubsetType::MOD5_014 ||
                      subset == SubsetType::MOD5_023 || subset == SubsetType::MOD6_015 ||
                      subset == SubsetType::MOD3_NZ) ? 0 : -B;
        // Note: MOD5_1 / MOD5_2 are NOT negation-symmetric, so x22 must span [-B, B]!

        for (int x22 = x22_lo; x22 <= B; ++x22) {
            if (!allowed[x22 + offset]) continue;
            g[12] = (int16_t)x22;
            const auto& d0_cands = by1[x22 + offset];
            if (require_distinct25 && d0_cands.size() < 2) continue;

            for (int tid0 : d0_cands) {
                const auto& t0 = tuples[tid0];
                int16_t rem0[4];
                int ri = 0;
                for (int k = 0; k < 5; ++k) if (t0.v[k] != x22) rem0[ri++] = t0.v[k];
                int16_t x00 = rem0[0];
                g[0] = x00;
                Bitset2048 used_d0 = Bitset2048::zero();
                for (int k = 0; k < 5; ++k) used_d0.set(t0.v[k] + offset);

                for (int tid1 : d0_cands) {
                    const auto& t1 = tuples[tid1];
                    int16_t rem1[4];
                    int rj = 0;
                    for (int k = 0; k < 5; ++k) if (t1.v[k] != x22) rem1[rj++] = t1.v[k];
                    if (require_distinct25 ? (rem1[0] <= x00) : (rem1[0] < x00)) continue;
                    if (require_distinct25) {
                        bool ov = false;
                        for (int k = 0; k < 4; ++k) if (used_d0.has(rem1[k] + offset)) { ov = true; break; }
                        if (ov) continue;
                    }

                    Bitset2048 used_d01 = used_d0;
                    for (int k = 0; k < 4; ++k) used_d01.set(rem1[k] + offset);

                    for (int p0 = 0; p0 < 3; ++p0) {
                        g[6]  = rem0[perm3_lt[p0][0]];
                        g[18] = rem0[perm3_lt[p0][1]];
                        g[24] = rem0[perm3_lt[p0][2]];

                        for (int i04 = 0; i04 < 4; ++i04) {
                            g[4] = rem1[i04];
                            if (get_pair_cnt(g[0], g[4]) == 0) continue;
                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                g[20] = rem1[i40];
                                if (get_pair_cnt(g[20], g[24]) == 0 || get_pair_cnt(g[0], g[20]) == 0) continue;
                                int other[2], ok_idx = 0;
                                for (int q = 0; q < 4; ++q) if (q != i04 && q != i40) other[ok_idx++] = q;
                                for (int sw = 0; sw < 2; ++sw) {
                                    g[8] = rem1[other[sw]];
                                    g[16] = rem1[other[1 - sw]];
                                    complete_x_skeleton(g, used_d01);
                                    if (!require_distinct25) continue;
                                    if (solutions_24 > 0 && require_c4_ok) return;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Beam + Randomized X-skeleton search for large S2 within a time budget
    void solve_beam_random(double max_sec, std::mt19937_64& rng) {
        if (tuples.empty()) return;
        auto t0_run = std::chrono::steady_clock::now();

        // Rank x22 >= 0 by candidate density
        std::vector<std::pair<size_t, int>> centers;
        for (int x22 = 0; x22 <= B; ++x22) {
            if (!allowed[x22 + offset]) continue;
            if (by1[x22 + offset].size() >= 2) {
                centers.push_back({by1[x22 + offset].size(), x22});
            }
        }
        if (centers.empty()) return;
        std::sort(centers.rbegin(), centers.rend());

        // Score every tid0 by sum of log(1 + by1[v].size()) for its elements
        struct D0Cand {
            double score;
            int x22;
            int tid0;
            int p0;
        };
        static constexpr int perm3_lt[3][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1}};

        std::vector<D0Cand> beam;
        size_t top_centers = std::min<size_t>(centers.size(), 40);
        for (size_t ci = 0; ci < top_centers; ++ci) {
            int x22 = centers[ci].second;
            const auto& d0_cands = by1[x22 + offset];
            for (int tid0 : d0_cands) {
                const auto& t0 = tuples[tid0];
                int16_t rem0[4];
                int ri = 0;
                for (int k = 0; k < 5; ++k) if (t0.v[k] != x22) rem0[ri++] = t0.v[k];
                double sc_base = 0.0;
                for (int k = 0; k < 4; ++k) sc_base += std::log(1.0 + (double)by1[rem0[k] + offset].size());
                // Prefer g[6], g[18] having highest degree (since they constrain 2 internal lines each!)
                for (int p0 = 0; p0 < 3; ++p0) {
                    int g6 = rem0[perm3_lt[p0][0]];
                    int g18 = rem0[perm3_lt[p0][1]];
                    double sc = sc_base + 0.5 * std::log(1.0 + (double)by1[g6 + offset].size())
                                        + 0.5 * std::log(1.0 + (double)by1[g18 + offset].size());
                    beam.push_back({sc, x22, tid0, p0});
                }
            }
        }
        std::sort(beam.begin(), beam.end(), [](const D0Cand& a, const D0Cand& b) {
            return a.score > b.score;
        });

        struct Skel {
            double score;
            std::array<int16_t, 25> g;
            Bitset2048 used_d01;
        };

        auto process_d0 = [&](int x22, int tid0, int p0) {
            const auto& d0_cands = by1[x22 + offset];
            const auto& t0 = tuples[tid0];
            int16_t rem0[4];
            int ri = 0;
            for (int k = 0; k < 5; ++k) if (t0.v[k] != x22) rem0[ri++] = t0.v[k];

            int16_t g[25]{};
            g[12] = (int16_t)x22;
            g[0]  = rem0[0];
            g[6]  = rem0[perm3_lt[p0][0]];
            g[18] = rem0[perm3_lt[p0][1]];
            g[24] = rem0[perm3_lt[p0][2]];

            Bitset2048 used_d0 = Bitset2048::zero();
            for (int k = 0; k < 5; ++k) used_d0.set(t0.v[k] + offset);

            // Scan all tid1 in d0_cands (or sample up to 1500 if huge)
            size_t n_cands = d0_cands.size();
            size_t step = (n_cands > 2500) ? (n_cands / 2500) : 1;
            size_t start_off = (step > 1) ? (rng() % step) : 0;

            std::vector<Skel> skels;
            for (size_t idx = start_off; idx < n_cands; idx += step) {
                int tid1 = d0_cands[idx];
                const auto& t1 = tuples[tid1];
                int16_t rem1[4];
                int rj = 0;
                for (int k = 0; k < 5; ++k) if (t1.v[k] != x22) rem1[rj++] = t1.v[k];
                if (rem1[0] <= g[0]) continue;
                bool ov = false;
                for (int k = 0; k < 4; ++k) if (used_d0.has(rem1[k] + offset)) { ov = true; break; }
                if (ov) continue;

                Bitset2048 used_d01 = used_d0;
                for (int k = 0; k < 4; ++k) used_d01.set(rem1[k] + offset);

                for (int i04 = 0; i04 < 4; ++i04) {
                    int16_t x04 = rem1[i04];
                    uint32_t c_r0 = get_pair_cnt(g[0], x04);
                    if (c_r0 == 0) continue;
                    for (int i40 = i04 + 1; i40 < 4; ++i40) {
                        int16_t x40 = rem1[i40];
                        uint32_t c_r4 = get_pair_cnt(x40, g[24]);
                        if (c_r4 == 0) continue;
                        uint32_t c_c0 = get_pair_cnt(g[0], x40);
                        if (c_c0 == 0) continue;

                        int other[2], ok_idx = 0;
                        for (int q = 0; q < 4; ++q) if (q != i04 && q != i40) other[ok_idx++] = q;
                        for (int sw = 0; sw < 2; ++sw) {
                            int16_t x13 = rem1[other[sw]];
                            int16_t x31 = rem1[other[1 - sw]];
                            uint32_t c_r1 = get_pair_cnt(g[6], x13);   if (c_r1 == 0) continue;
                            uint32_t c_c1 = get_pair_cnt(g[6], x31);   if (c_c1 == 0) continue;
                            uint32_t c_r3 = get_pair_cnt(x31, g[18]);  if (c_r3 == 0) continue;
                            uint32_t c_c3 = get_pair_cnt(x13, g[18]);  if (c_c3 == 0) continue;
                            uint32_t c_c4 = get_pair_cnt(x04, g[24]);

                            double sc = std::log(1.0 + c_r0) + std::log(1.0 + c_r4) + std::log(1.0 + c_c0)
                                      + std::log(1.0 + c_r1) + std::log(1.0 + c_r3) + std::log(1.0 + c_c1) + std::log(1.0 + c_c3)
                                      + (c_c4 > 0 ? 2.0 + std::log(1.0 + c_c4) : 0.0);

                            Skel sk;
                            sk.score = sc;
                            for (int p = 0; p < 25; ++p) sk.g[p] = g[p];
                            sk.g[4] = x04; sk.g[20] = x40; sk.g[8] = x13; sk.g[16] = x31;
                            sk.used_d01 = used_d01;
                            skels.push_back(sk);
                        }
                    }
                }
            }

            std::sort(skels.begin(), skels.end(), [](const Skel& a, const Skel& b) {
                return a.score > b.score;
            });
            for (auto& sk : skels) {
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_run).count() >= max_sec) return;
                complete_x_skeleton(sk.g.data(), sk.used_d01);
                if (solutions_24 > 0) return;
            }
        };

        // 70% time on top beam D0s, 30% time on randomized D0s across centers
        size_t beam_idx = 0;
        uint64_t iter = 0;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_run).count() < max_sec) {
            if ((iter % 10 < 7) && beam_idx < beam.size()) {
                const auto& b = beam[beam_idx++];
                process_d0(b.x22, b.tid0, b.p0);
            } else {
                // Random center weighted toward denser centers
                size_t ci = rng() % std::min<size_t>(centers.size(), 120);
                int x22 = centers[ci].second;
                const auto& d0_cands = by1[x22 + offset];
                int tid0 = d0_cands[rng() % d0_cands.size()];
                int p0 = (int)(rng() % 3);
                process_d0(x22, tid0, p0);
            }
            if (solutions_24 > 0) return;
            ++iter;
        }
    }
};

// Exact A4 theta series formula: r_A4(2n)/120 = (25 * eb[n] - 5 * ea[n]) / 120
static inline int chi5(int x) {
    int r = x % 5;
    if (r == 0) return 0;
    return (r == 1 || r == 4) ? 1 : -1;
}

struct RankedS2 {
    int s2;
    int64_t pred_tuples;
    double ratio;
};

static std::vector<RankedS2> sieve_s2_ranks(int max_s2) {
    int N = max_s2 / 2;
    std::vector<int64_t> ea(N + 1, 0), eb(N + 1, 0);
    for (int d = 1; d <= N; ++d) {
        int cd = chi5(d);
        if (cd != 0) {
            for (int m = d; m <= N; m += d) ea[m] += (int64_t)d * cd;
        }
        int max_q = N / d;
        for (int q = 1; q <= max_q; ++q) {
            int cq = chi5(q);
            if (cq != 0) eb[d * q] += (int64_t)d * cq;
        }
    }
    std::vector<RankedS2> res(N + 1);
    for (int n = 1; n <= N; ++n) {
        int64_t pred = (25 * eb[n] - 5 * ea[n]) / 120;
        res[n] = {2 * n, pred, (double)pred / (double)(2 * n)};
    }
    return res;
}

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
    if (argc < 2) {
        std::cerr << "Usage:\n"
                  << "  rich_s2_hunt --self-test\n"
                  << "  rich_s2_hunt --rank <max_s2> <out_json>\n"
                  << "  rich_s2_hunt --exact <s2> [subset] [only24=0|1]\n"
                  << "  rich_s2_hunt --exact-range <s2_lo> <s2_hi> <step> [subset] [max_sec]\n"
                  << "  rich_s2_hunt --beam <s2_lo> <s2_hi> <top_k> <sec_per_s2> [subset] [out_json]\n";
        return 1;
    }

    std::string mode = argv[1];
    SqTable sq;

    if (mode == "--self-test") {
        sq.init(20000);
        SolverS2 t10(10, sq, false, SubsetType::ALL, true);
        t10.solve_exact();
        std::cout << "SELF_TEST S2=10 (repeats): tuples=" << t10.tuples.size()
                  << " nodes=" << t10.nodes << " sols=" << t10.solutions_24 << "\n";
        if (t10.solutions_24 != 36) return 1;

        SolverS2 t2000(2000, sq, true, SubsetType::ALL, false);
        t2000.solve_exact();
        std::cout << "SELF_TEST S2=2000 (distinct25): tuples=" << t2000.tuples.size()
                  << " skels=" << t2000.skeletons_checked << " nodes=" << t2000.nodes
                  << " sols24=" << t2000.solutions_24 << " sols23=" << t2000.solutions_23 << "\n";
        if (t2000.solutions_24 != 0) return 1;
        return 0;
    }

    if (mode == "--rank") {
        int max_s2 = (argc >= 3) ? std::atoi(argv[2]) : 1000000;
        std::string out_json = (argc >= 4) ? argv[3] : "s2_ranking.json";
        auto t0 = std::chrono::steady_clock::now();
        auto ranks = sieve_s2_ranks(max_s2);
        double dt_sieve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        sq.init(2 * max_s2 + 100);

        struct Band { std::string name; int lo, hi; };
        std::vector<Band> bands = {
            {"band_36k_100k", 36002, 100000},
            {"band_100k_300k", 100002, 300000},
            {"band_300k_500k", 300002, 500000},
            {"band_500k_1M", 500002, 1000000}
        };

        std::ofstream ofs(out_json);
        ofs << "{\n  \"sieve_time_sec\": " << dt_sieve << ",\n  \"bands\": {\n";
        for (size_t bi = 0; bi < bands.size(); ++bi) {
            const auto& b = bands[bi];
            if (b.hi > max_s2) continue;
            std::vector<RankedS2> in_band, mult60, mult840;
            for (int s2 = b.lo; s2 <= b.hi; s2 += 2) {
                const auto& r = ranks[s2 / 2];
                in_band.push_back(r);
                if (s2 % 60 == 0) mult60.push_back(r);
                if (s2 % 840 == 0) mult840.push_back(r);
            }
            auto cmp_cnt = [](const RankedS2& a, const RankedS2& c) { return a.pred_tuples > c.pred_tuples; };
            auto cmp_rat = [](const RankedS2& a, const RankedS2& c) { return a.ratio > c.ratio; };
            std::sort(in_band.begin(), in_band.end(), cmp_cnt);
            std::vector<RankedS2> by_rat = in_band;
            std::sort(by_rat.begin(), by_rat.end(), cmp_rat);
            std::sort(mult60.begin(), mult60.end(), cmp_cnt);
            std::sort(mult840.begin(), mult840.end(), cmp_cnt);

            std::cout << "Band " << b.name << ": top_cnt S2=" << in_band[0].s2 << " (pred=" << in_band[0].pred_tuples
                      << ", ratio=" << in_band[0].ratio << "), top_mult840 S2=" << mult840[0].s2
                      << " (pred=" << mult840[0].pred_tuples << ", ratio=" << mult840[0].ratio << ")\n";

            ofs << (bi ? ",\n" : "") << "    \"" << b.name << "\": {\n";
            auto dump_vec = [&](const char* key, const std::vector<RankedS2>& v, size_t lim) {
                ofs << "      \"" << key << "\": [";
                size_t n = std::min(lim, v.size());
                for (size_t i = 0; i < n; ++i) {
                    SolverS2 tmp(v[i].s2, sq, true, SubsetType::ALL, true);
                    ofs << (i ? "," : "") << "{\"s2\":" << v[i].s2 << ",\"B\":" << tmp.B
                        << ",\"pred_tuples\":" << v[i].pred_tuples
                        << ",\"exact_tuples\":" << tmp.tuples.size()
                        << ",\"ratio\":" << std::fixed << std::setprecision(5) << ((double)tmp.tuples.size() / v[i].s2) << "}";
                }
                ofs << "]";
            };
            dump_vec("top_count", in_band, 8); ofs << ",\n";
            dump_vec("top_ratio", by_rat, 8); ofs << ",\n";
            dump_vec("top_mult60", mult60, 4); ofs << ",\n";
            dump_vec("top_mult840", mult840, 4); ofs << "\n    }";
        }
        ofs << "\n  }\n}\n";
        std::cout << "Saved " << out_json << " (sieve " << dt_sieve << "s)\n";
        return 0;
    }

    if (mode == "--exact") {
        int s2 = std::atoi(argv[2]);
        SubsetType st = (argc >= 4) ? parse_subset(argv[3]) : SubsetType::ALL;
        bool only24 = (argc >= 5) ? (std::atoi(argv[4]) != 0) : false;
        sq.init(2 * s2 + 100);
        auto t0 = std::chrono::steady_clock::now();
        SolverS2 solver(s2, sq, true, st, only24);
        solver.solve_exact();
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "EXACT S2=" << s2 << " subset=" << subset_name(st) << " B=" << solver.B
                  << " |box|=" << solver.allowed_count << " tuples=" << solver.tuples.size()
                  << " skels=" << solver.skeletons_checked << " nodes=" << solver.nodes
                  << " sols24=" << solver.solutions_24 << " sols23=" << solver.solutions_23
                  << " time=" << dt << "s\n";
        if (solver.solutions_24 > 0) {
            std::cout << "FOUND_24_GRID: " << grid_json(solver.first_sol_24) << "\n";
        }
        if (!solver.best_23.empty()) {
            std::cout << "BEST_23_GAP=" << solver.best_23[0].c4_gap
                      << " grid=" << grid_json(solver.best_23[0].grid) << "\n";
        }
        return 0;
    }

    if (mode == "--exact-range") {
        int s2_lo = std::atoi(argv[2]);
        int s2_hi = std::atoi(argv[3]);
        int step = std::atoi(argv[4]);
        SubsetType st = (argc >= 6) ? parse_subset(argv[5]) : SubsetType::ALL;
        double max_sec = (argc >= 7) ? std::stod(argv[6]) : 120.0;
        sq.init(2 * s2_hi + 100);

        auto t0 = std::chrono::steady_clock::now();
        uint64_t tot_nodes = 0, tot_skels = 0, tot_24 = 0, tot_23 = 0;
        int count_s2 = 0;
        Hit23 best23{1LL << 60, 0, {}};
        int best23_s2 = -1;

        for (int s2 = s2_lo; s2 <= s2_hi; s2 += step) {
            if (s2 % 2 != 0) continue;
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= max_sec) break;
            SolverS2 solver(s2, sq, true, st, false);
            solver.solve_exact();
            ++count_s2;
            tot_nodes += solver.nodes;
            tot_skels += solver.skeletons_checked;
            tot_24 += solver.solutions_24;
            tot_23 += solver.solutions_23;
            if (!solver.best_23.empty() && solver.best_23[0].c4_gap < best23.c4_gap) {
                best23 = solver.best_23[0];
                best23_s2 = s2;
            }
            if (solver.solutions_24 > 0) {
                std::cout << "FOUND_24 S2=" << s2 << " grid=" << grid_json(solver.first_sol_24) << "\n";
                return 0;
            }
            if (!solver.best_23.empty()) {
                std::cout << "FOUND_23 S2=" << s2 << " gap=" << solver.best_23[0].c4_gap
                          << " grid=" << grid_json(solver.best_23[0].grid) << "\n";
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "EXACT_RANGE [" << s2_lo << "," << s2_hi << "] step=" << step
                  << " subset=" << subset_name(st) << " tested=" << count_s2
                  << " skels=" << tot_skels << " nodes=" << tot_nodes
                  << " sols24=" << tot_24 << " sols23=" << tot_23
                  << " best23_s2=" << best23_s2 << " time=" << dt << "s\n";
        return 0;
    }

    if (mode == "--beam") {
        int s2_lo = std::atoi(argv[2]);
        int s2_hi = std::atoi(argv[3]);
        int top_k = std::atoi(argv[4]);
        double sec_per = std::stod(argv[5]);
        SubsetType st = (argc >= 7) ? parse_subset(argv[6]) : SubsetType::ALL;
        std::string out_json = (argc >= 8) ? argv[7] : "";

        auto ranks = sieve_s2_ranks(s2_hi);
        std::vector<RankedS2> cands;
        for (int s2 = s2_lo; s2 <= s2_hi; s2 += 2) {
            if (s2 % 2 != 0) continue;
            if (st == SubsetType::MOD5_1 && pos_mod(s2, 25) != 20) continue;
            if (st == SubsetType::MOD5_2 && pos_mod(s2, 25) != 5) continue;
            if (st == SubsetType::MOD5_014 && (s2 % 5 != 0) && (s2 % 5 != 1) && (s2 % 5 != 2) && (s2 % 5 != 3) && (s2 % 5 != 4)) continue;
            if (st == SubsetType::MOD3_NZ && pos_mod(s2, 3) != 2) continue; // 5 * 1 = 2 mod 3
            cands.push_back(ranks[s2 / 2]);
        }
        std::sort(cands.begin(), cands.end(), [](const RankedS2& a, const RankedS2& b) {
            return a.pred_tuples > b.pred_tuples;
        });
        if ((int)cands.size() > top_k) cands.resize(top_k);

        sq.init(2 * s2_hi + 100);
        std::mt19937_64 rng(2026121301ULL ^ (uint64_t)s2_lo);

        std::ofstream ofs;
        if (!out_json.empty()) {
            ofs.open(out_json);
            ofs << "{\n  \"band\": [" << s2_lo << "," << s2_hi << "],\n"
                << "  \"subset\": \"" << subset_name(st) << "\",\n"
                << "  \"runs\": [\n";
        }

        uint64_t tot_24 = 0, tot_23 = 0, tot_skels = 0, tot_nodes = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            int s2 = cands[i].s2;
            auto t0 = std::chrono::steady_clock::now();
            SolverS2 solver(s2, sq, true, st, false);
            double build_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            solver.solve_beam_random(sec_per, rng);
            double run_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

            tot_24 += solver.solutions_24;
            tot_23 += solver.solutions_23;
            tot_skels += solver.skeletons_checked;
            tot_nodes += solver.nodes;

            std::cout << "BEAM [" << (i+1) << "/" << cands.size() << "] S2=" << s2
                      << " subset=" << subset_name(st) << " B=" << solver.B
                      << " tuples=" << solver.tuples.size() << " build=" << std::fixed << std::setprecision(2) << build_dt
                      << "s skels=" << solver.skeletons_checked << " nodes=" << solver.nodes
                      << " sols24=" << solver.solutions_24 << " sols23=" << solver.solutions_23
                      << " total_dt=" << run_dt << "s\n";
            if (solver.solutions_24 > 0) {
                std::cout << "FOUND_24_GRID: " << grid_json(solver.first_sol_24) << "\n";
            }
            if (!solver.best_23.empty()) {
                std::cout << "FOUND_23_GRID gap=" << solver.best_23[0].c4_gap
                          << " grid=" << grid_json(solver.best_23[0].grid) << "\n";
            }
            if (ofs.is_open()) {
                ofs << (i ? ",\n" : "") << "    {\"s2\":" << s2 << ",\"B\":" << solver.B
                    << ",\"allowed\":" << solver.allowed_count
                    << ",\"tuples\":" << solver.tuples.size()
                    << ",\"skeletons\":" << solver.skeletons_checked
                    << ",\"nodes\":" << solver.nodes
                    << ",\"sols24\":" << solver.solutions_24
                    << ",\"sols23\":" << solver.solutions_23
                    << ",\"time_sec\":" << std::setprecision(4) << run_dt;
                if (solver.solutions_24 > 0) ofs << ",\"sol24_grid\":" << grid_json(solver.first_sol_24);
                if (!solver.best_23.empty()) ofs << ",\"best23_gap\":" << solver.best_23[0].c4_gap << ",\"best23_grid\":" << grid_json(solver.best_23[0].grid);
                ofs << "}";
            }
        }
        if (ofs.is_open()) {
            ofs << "\n  ],\n  \"total_skeletons\": " << tot_skels
                << ",\n  \"total_nodes\": " << tot_nodes
                << ",\n  \"total_24\": " << tot_24
                << ",\n  \"total_23\": " << tot_23 << "\n}\n";
        }
        std::cout << "BEAM_SUMMARY band=[" << s2_lo << "," << s2_hi << "] subset=" << subset_name(st)
                  << " skels=" << tot_skels << " nodes=" << tot_nodes
                  << " sols24=" << tot_24 << " sols23=" << tot_23 << "\n";
        return 0;
    }

    return 1;
}
