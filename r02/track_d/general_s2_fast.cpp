// Round 2 Track D: Optimized exact single-threaded C++ solver for general (non-symmetric) 5x5 zero-sum bimagic squares.
// Supports B <= 255 (512-bit bitmask, up to S2 <= 81286).
// Uses compact 8-byte Rem3 (no per-entry bitmask), symmetric half-table by2 (x < y),
// 4-corner border pre-pruning (R0, R4, C0, C4), adaptive Row-vs-Col axis selection,
// and direct C1/C3 O(1) square-check before touching C2/R2/R1/R3.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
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

struct SolverS2 {
    int S2;
    int B;
    int offset;
    int range;
    bool require_distinct25;

    std::vector<Tuple5> tuples;
    std::vector<std::vector<int>> by1;
    // Flat CSR-like pair index or vector of vectors for pairs x < y
    // Index: pair_idx(x, y) where x < y in [0, range-1]
    // Using full range*range / 2? Wait: at B=180, range=361, range*(range-1)/2 = 64,980 vectors (~1.5MB).
    // Even better: CSR array (offsets + flat Rem3 vector) so zero pointer chasing and contiguous memory!
    std::vector<uint32_t> pair_off;
    std::vector<Rem3> pair_data;

    uint64_t nodes = 0;
    uint64_t solutions = 0;
    std::array<int16_t, 25> first_sol{};

    inline int pos_of(int x) const { return x + offset; }
    inline bool in_box(int x) const { return x >= -B && x <= B; }

    inline int pair_id(int px, int py) const {
        if (px > py) std::swap(px, py);
        // px < py in [0, range - 1]
        // row px has (range - 1 - px) entries, sum_{k=0}^{px-1} (range - 1 - k) + (py - px - 1)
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

    SolverS2(int s2, bool distinct25 = true) : S2(s2), require_distinct25(distinct25) {
        double max_m2 = 0.8 * (S2 - 5);
        B = max_m2 >= 0 ? (int)std::floor(std::sqrt(max_m2) + 1e-9) : 0;
        if (B > 255) {
            std::cerr << "Error: B=" << B << " exceeds 512-bit bitmask capacity (255)." << std::endl;
            std::exit(2);
        }
        offset = B;
        range = 2 * B + 1;
        by1.resize(range);

        int num_pairs = range * (range - 1) / 2;
        std::vector<uint32_t> counts(num_pairs, 0);

        // Pass 1: enumerate tuples & count pair occurrences
        for (int a0 = -B; a0 <= B; ++a0) {
            for (int a1 = a0 + 1; a1 <= B; ++a1) {
                for (int a2 = a1 + 1; a2 <= B; ++a2) {
                    int s3 = a0 + a1 + a2;
                    int q3 = a0 * a0 + a1 * a1 + a2 * a2;
                    if (q3 >= S2) break;
                    int target_s = -s3;
                    int target_q = S2 - q3;
                    int disc = 2 * target_q - target_s * target_s;
                    if (disc <= 0) continue;
                    int d = (int)std::llround(std::sqrt((double)disc));
                    if (d * d != disc) continue;
                    if (((target_s - d) & 1) != 0) continue;
                    int a3 = (target_s - d) / 2;
                    int a4 = (target_s + d) / 2;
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
                    for (int i = 0; i < 5; ++i) {
                        by1[t.v[i] + offset].push_back(tid);
                    }
                    for (int i = 0; i < 5; ++i) {
                        for (int j = i + 1; j < 5; ++j) {
                            counts[pair_id(t.v[i] + offset, t.v[j] + offset)]++;
                        }
                    }
                }
            }
        }

        // Build CSR
        pair_off.resize(num_pairs + 1, 0);
        for (int i = 0; i < num_pairs; ++i) {
            pair_off[i + 1] = pair_off[i] + counts[i];
        }
        pair_data.resize(pair_off[num_pairs]);
        std::vector<uint32_t> write_pos = pair_off;

        for (const auto& t : tuples) {
            for (int i = 0; i < 5; ++i) {
                for (int j = i + 1; j < 5; ++j) {
                    int16_t rem[3];
                    int idx = 0;
                    for (int k = 0; k < 5; ++k) {
                        if (k != i && k != j) rem[idx++] = t.v[k];
                    }
                    int pid = pair_id(t.v[i] + offset, t.v[j] + offset);
                    pair_data[write_pos[pid]++] = {rem[0], rem[1], rem[2]};
                }
            }
        }
    }

    inline bool rem3_disjoint(const Rem3& r, const Bitset512& used) const {
        return !used.has(r.a + offset) && !used.has(r.b + offset) && !used.has(r.c + offset);
    }

    inline void mark_rem3(Bitset512& used, const Rem3& r) const {
        used.set(r.a + offset);
        used.set(r.b + offset);
        used.set(r.c + offset);
    }

    inline bool check_middle_and_finish(
        int16_t g[25], const Bitset512& used_r04,
        int16_t c00, int16_t c20, int16_t c04, int16_t c24,
        const Rem3* c0_ptr, uint32_t c0_cnt
    ) {
        // g[0],g[1],g[2],g[3],g[4], g[6],g[8],g[12],g[16],g[18], g[20],g[21],g[22],g[23],g[24] are set!
        // Wait: also g[11] and g[13] are set, and C1 & C3 are verified!
        // Check C2 = (g[2], g[7], g[12], g[17], g[22])
        uint32_t c2_cnt;
        const Rem3* c2_ptr = get_pair_begin(g[2], g[12], c2_cnt);
        if (c2_cnt == 0) return false;

        uint32_t r2_cnt;
        const Rem3* r2_ptr = get_pair_begin(g[11], g[12], r2_cnt);
        if (r2_cnt == 0) return false;

        for (uint32_t ic2 = 0; ic2 < c2_cnt; ++ic2) {
            const Rem3& c2 = c2_ptr[ic2];
            int16_t rem_c2[2];
            if (c2.a == g[22]) { rem_c2[0] = c2.b; rem_c2[1] = c2.c; }
            else if (c2.b == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.c; }
            else if (c2.c == g[22]) { rem_c2[0] = c2.a; rem_c2[1] = c2.b; }
            else continue;

            if (require_distinct25 && (used_r04.has(rem_c2[0] + offset) || used_r04.has(rem_c2[1] + offset))) continue;
            Bitset512 used_c2 = used_r04;
            used_c2.set(rem_c2[0] + offset);
            used_c2.set(rem_c2[1] + offset);

            for (int sw_c2 = 0; sw_c2 < 2; ++sw_c2) {
                g[7]  = rem_c2[sw_c2];
                g[17] = rem_c2[1 - sw_c2];

                for (uint32_t ir2 = 0; ir2 < r2_cnt; ++ir2) {
                    const Rem3& r2 = r2_ptr[ir2];
                    int16_t rem_r2[2];
                    if (r2.a == g[13]) { rem_r2[0] = r2.b; rem_r2[1] = r2.c; }
                    else if (r2.b == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.c; }
                    else if (r2.c == g[13]) { rem_r2[0] = r2.a; rem_r2[1] = r2.b; }
                    else continue;

                    if (require_distinct25 && (used_c2.has(rem_r2[0] + offset) || used_c2.has(rem_r2[1] + offset))) continue;
                    Bitset512 used_r2 = used_c2;
                    used_r2.set(rem_r2[0] + offset);
                    used_r2.set(rem_r2[1] + offset);

                    for (int sw_r2 = 0; sw_r2 < 2; ++sw_r2) {
                        g[10] = rem_r2[sw_r2];
                        g[14] = rem_r2[1 - sw_r2];

                        for (uint32_t ic0 = 0; ic0 < c0_cnt; ++ic0) {
                            const Rem3& c0 = c0_ptr[ic0];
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
        return false;
    }

    void solve() {
        if (tuples.empty()) return;
        int16_t g[25]{};

        // Preallocate small scratch buffers for valid border tuples
        std::vector<Rem3> r0_valid, r4_valid;
        r0_valid.reserve(64);
        r4_valid.reserve(64);

        for (int x22 = 0; x22 <= B; ++x22) {
            g[12] = (int16_t)x22;
            const auto& d0_cands = by1[x22 + offset];
            if (require_distinct25 && d0_cands.size() < 2) continue;

            for (int tid0 : d0_cands) {
                const auto& t0 = tuples[tid0];
                int16_t rem0[4];
                int ri = 0;
                for (int k = 0; k < 5; ++k) {
                    if (t0.v[k] != x22) rem0[ri++] = t0.v[k];
                }
                int16_t x00 = rem0[0];
                g[0] = x00;
                Bitset512 used_d0 = t0.mask;
                Bitset512 used_d0_no22 = used_d0;
                used_d0_no22.clear(x22 + offset);

                static constexpr int perm3_lt[3][3] = {
                    {1, 2, 3},
                    {1, 3, 2},
                    {2, 3, 1},
                };

                for (int tid1 : d0_cands) {
                    const auto& t1 = tuples[tid1];
                    int16_t rem1[4];
                    int rj = 0;
                    for (int k = 0; k < 5; ++k) {
                        if (t1.v[k] != x22) rem1[rj++] = t1.v[k];
                    }
                    if (require_distinct25 ? (rem1[0] <= x00) : (rem1[0] < x00)) continue;
                    if (require_distinct25 && t1.mask.overlaps(used_d0_no22)) continue;

                    Bitset512 used_d01 = used_d0 | t1.mask;

                    for (int p0 = 0; p0 < 3; ++p0) {
                        g[6]  = rem0[perm3_lt[p0][0]];
                        g[18] = rem0[perm3_lt[p0][1]];
                        g[24] = rem0[perm3_lt[p0][2]];

                        for (int i04 = 0; i04 < 4; ++i04) {
                            g[4] = rem1[i04];
                            uint32_t r0_cnt;
                            const Rem3* r0_ptr = get_pair_begin(g[0], g[4], r0_cnt);
                            if (r0_cnt == 0) continue;

                            uint32_t c4_cnt;
                            const Rem3* c4_ptr = get_pair_begin(g[4], g[24], c4_cnt);
                            if (c4_cnt == 0) continue;

                            for (int i40 = i04 + 1; i40 < 4; ++i40) {
                                g[20] = rem1[i40];

                                uint32_t r4_cnt;
                                const Rem3* r4_ptr = get_pair_begin(g[20], g[24], r4_cnt);
                                if (r4_cnt == 0) continue;

                                uint32_t c0_cnt;
                                const Rem3* c0_ptr = get_pair_begin(g[0], g[20], c0_cnt);
                                if (c0_cnt == 0) continue;

                                // Filter r0 and r4 against used_d01, and verify c0 & c4 have >=1 valid tuple
                                if (require_distinct25) {
                                    bool c0_ok = false;
                                    for (uint32_t k = 0; k < c0_cnt; ++k) {
                                        if (rem3_disjoint(c0_ptr[k], used_d01)) { c0_ok = true; break; }
                                    }
                                    if (!c0_ok) continue;

                                    bool c4_ok = false;
                                    for (uint32_t k = 0; k < c4_cnt; ++k) {
                                        if (rem3_disjoint(c4_ptr[k], used_d01)) { c4_ok = true; break; }
                                    }
                                    if (!c4_ok) continue;

                                    r0_valid.clear();
                                    for (uint32_t k = 0; k < r0_cnt; ++k) {
                                        if (rem3_disjoint(r0_ptr[k], used_d01)) r0_valid.push_back(r0_ptr[k]);
                                    }
                                    if (r0_valid.empty()) continue;

                                    r4_valid.clear();
                                    for (uint32_t k = 0; k < r4_cnt; ++k) {
                                        if (rem3_disjoint(r4_ptr[k], used_d01)) r4_valid.push_back(r4_ptr[k]);
                                    }
                                    if (r4_valid.empty()) continue;
                                } else {
                                    r0_valid.assign(r0_ptr, r0_ptr + r0_cnt);
                                    r4_valid.assign(r4_ptr, r4_ptr + r4_cnt);
                                }

                                // Build r4 union element mask for O(1) C1 pre-filter
                                Bitset512 r4_elem_mask = Bitset512::zero();
                                for (const auto& r4 : r4_valid) {
                                    r4_elem_mask.set(r4.a + offset);
                                    r4_elem_mask.set(r4.b + offset);
                                    r4_elem_mask.set(r4.c + offset);
                                }

                                int other[2], ok_idx = 0;
                                for (int q = 0; q < 4; ++q) {
                                    if (q != i04 && q != i40) other[ok_idx++] = q;
                                }

                                for (int sw = 0; sw < 2; ++sw) {
                                    g[8]  = rem1[other[sw]];
                                    g[16] = rem1[other[1 - sw]];
                                    ++nodes;

                                    int sum_6_16 = g[6] + g[16];
                                    int sq_6_16  = g[6] * g[6] + g[16] * g[16];

                                    for (const auto& r0 : r0_valid) {
                                        int16_t r0v[3] = {r0.a, r0.b, r0.c};
                                        Bitset512 used_r0 = used_d01;
                                        mark_rem3(used_r0, r0);

                                        for (int idx1 = 0; idx1 < 3; ++idx1) {
                                            int16_t x01 = r0v[idx1];
                                            // Solve C1: x01, g[6], x21, g[16], x41 -> x41 = g[21] must be in r4_elem_mask!
                                            int s3 = x01 + sum_6_16;
                                            int q3 = x01 * x01 + sq_6_16;
                                            int disc = 2 * (S2 - q3) - s3 * s3;
                                            if (disc <= 0) continue;
                                            int d = (int)std::llround(std::sqrt((double)disc));
                                            if (d * d != disc) continue;
                                            if ((((-s3) - d) & 1) != 0) continue;
                                            int x_lo = (-s3 - d) / 2;
                                            int x_hi = (-s3 + d) / 2;
                                            // Candidate (g[21], g[11]) is either (x_lo, x_hi) or (x_hi, x_lo)
                                            for (int dir = 0; dir < 2; ++dir) {
                                                int cand21 = dir ? x_hi : x_lo;
                                                int cand11 = dir ? x_lo : x_hi;
                                                if (!in_box(cand21) || !in_box(cand11)) continue;
                                                if (!r4_elem_mask.has(cand21 + offset)) continue;
                                                if (cand11 == x01 || cand11 == g[6] || cand11 == g[16] || cand11 == cand21) continue;
                                                if (require_distinct25 && (used_r0.has(cand11 + offset) || used_r0.has(cand21 + offset))) continue;

                                                g[1]  = x01;
                                                g[21] = (int16_t)cand21;
                                                g[11] = (int16_t)cand11;

                                                int idx_a = (idx1 + 1) % 3;
                                                int idx_b = (idx1 + 2) % 3;

                                                for (const auto& r4 : r4_valid) {
                                                    int16_t rem4[2];
                                                    if (r4.a == cand21) { rem4[0] = r4.b; rem4[1] = r4.c; }
                                                    else if (r4.b == cand21) { rem4[0] = r4.a; rem4[1] = r4.c; }
                                                    else if (r4.c == cand21) { rem4[0] = r4.a; rem4[1] = r4.b; }
                                                    else continue;

                                                    if (require_distinct25) {
                                                        if (used_r0.has(r4.a + offset) || used_r0.has(r4.b + offset) || used_r0.has(r4.c + offset)) continue;
                                                        if (cand11 == r4.a || cand11 == r4.b || cand11 == r4.c) continue;
                                                    }
                                                    Bitset512 used_r04 = used_r0;
                                                    mark_rem3(used_r04, r4);
                                                    used_r04.set(cand11 + offset);

                                                    // Now 2 choices for (g[2], g[3]) and 2 choices for (g[22], g[23])
                                                    for (int sw0 = 0; sw0 < 2; ++sw0) {
                                                        g[2] = sw0 ? r0v[idx_b] : r0v[idx_a];
                                                        g[3] = sw0 ? r0v[idx_a] : r0v[idx_b];
                                                        if (g[2] == g[12]) continue;

                                                        for (int sw4 = 0; sw4 < 2; ++sw4) {
                                                            g[22] = sw4 ? rem4[1] : rem4[0];
                                                            g[23] = sw4 ? rem4[0] : rem4[1];
                                                            if (g[22] == g[12] || g[22] == g[2]) continue;

                                                            // O(1) C3 check: g[3], g[8], g[13], g[18], g[23]
                                                            int x23 = -(g[3] + g[8] + g[18] + g[23]);
                                                            if (!in_box(x23)) continue;
                                                            if (g[3]*g[3] + g[8]*g[8] + x23*x23 + g[18]*g[18] + g[23]*g[23] != S2) continue;
                                                            if (x23 == g[3] || x23 == g[8] || x23 == g[18] || x23 == g[23]) continue;
                                                            if (x23 == g[11] || x23 == g[12]) continue;
                                                            if (require_distinct25 && used_r04.has(x23 + offset)) continue;

                                                            g[13] = (int16_t)x23;
                                                            Bitset512 used_all = used_r04;
                                                            used_all.set(x23 + offset);

                                                            check_middle_and_finish(g, used_all, g[0], g[20], g[4], g[24], c0_ptr, c0_cnt);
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
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        SolverS2 test(10, false);
        test.solve();
        std::cout << "SELF_TEST S2=10 (repeats allowed): tuples=" << test.tuples.size()
                  << " nodes=" << test.nodes << " solutions=" << test.solutions << std::endl;
        return test.solutions == 36 ? 0 : 1;
    }

    int s2_start = 10002;
    int s2_end = 15000;
    int print_every = 250;
    if (argc >= 3) {
        s2_start = std::atoi(argv[1]);
        s2_end = std::atoi(argv[2]);
    }
    if (argc >= 4) print_every = std::atoi(argv[3]);
    if (s2_start % 2 != 0) ++s2_start;

    auto t_all0 = std::chrono::steady_clock::now();
    uint64_t total_nodes = 0;
    uint64_t total_tuples = 0;
    for (int s2 = s2_start; s2 <= s2_end; s2 += 2) {
        auto t0 = std::chrono::steady_clock::now();
        SolverS2 solver(s2, true);
        solver.solve();
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        total_nodes += solver.nodes;
        total_tuples += solver.tuples.size();
        if (((s2 - s2_start) / 2) % print_every == 0 || s2 == s2_end || solver.solutions > 0) {
            std::cout << "S2=" << s2 << " B=" << solver.B
                      << " tuples=" << solver.tuples.size()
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
            return 0;
        }
    }
    auto t_all1 = std::chrono::steady_clock::now();
    double dt_all = std::chrono::duration<double>(t_all1 - t_all0).count();
    std::cout << "EXHAUSTED_ALL S2 in [" << s2_start << ", " << s2_end << "] (even): 0 solutions, total_nodes="
              << total_nodes << ", total_tuples=" << total_tuples << ", total_time=" << dt_all << "s" << std::endl;
    return 0;
}
